//! Hessians of the energies of functionals without exact exchange, `ks.hess.exact` and `ks.hess.df`, and with fitted J and
//! K on a grid of its own, `ks.hybrid.hess.snk`: J is made as in the energy. (Where the integrals of J give K, too:
//! `hybrid_hess.rs`. Exact J next to K on a grid is no alternative: from water to penicillin, in minimal to triple zeta,
//! it takes 1.4 to 7 times as long as the best of the others.)
//!
//! The derivatives at fixed orbitals are those of the one-electron part, of J (from quartets, `hf/derivs.rs`, or from
//! three-index integrals, `fitted_second.rs`) and of the functional with its grid (`xc/derivs.rs`). The response of the
//! orbitals is solved for all coordinates together (`hf/cphf_block.rs`) but those of the last atom, which follow from the
//! others: a molecule moved as a whole responds to nothing, and its grid moves along. Every step takes J of many densities
//! from one pass over the integrals, and the answers of the functional from one kernel, by the algorithm planned for it.
//!
//! Nothing is made for exchange with J: there is one density of all electrons whatever the reference, and no integral meets
//! single orbitals. K on a grid comes on top (`hf/hess_snk.rs`): its derivatives, with that grid's points and weights, and
//! in the response, of which that of the solution is made again on the finer grid.

use faer::{Mat, Scale};

use super::fitted_second;
use super::integrals::hermite_shape;
use super::xc::second_derivatives;
use crate::hf::cphf_block::{self, Last};
use crate::hf::derivs::{eri_fock_derivatives, eri_hessian, eri_hessian_and_fock};
use crate::hf::dipole_derivs::{self, Response};
use crate::hf::grad::{DERIV_SCREEN, FIRST_FACTOR, SECOND_FACTOR, SECOND_FACTOR_FITTED, all_densities, work_bytes};
use crate::hf::hess_cphf::{OPEN_FACTOR_BLOCK, block_builds, one_electron, residual, shape_of, vectors};
use crate::hf::hess_snk::{self, Room};
use crate::hf::hess_solvent;
use crate::hf::orbitals::{Orbitals, dot};
use crate::hf::snk_fused_second::with_last_atom;
use crate::input::Reference;
use crate::integrals::one_deriv;
use crate::integrals::{
    SECONDS_PER_FLOP, SECONDS_PER_WORK2, SECONDS_PER_WORK3, coulomb, fit_densities, fitted_coulomb,
};
use crate::planner::{
    Accuracy, Edge, Eri, EriLayout, EriShape, Estimate, Kind, PlanCtx, Repulsion, RunCtx, Shape, Value,
};
use crate::xc::matrices::Held;

pub struct Hessian {
    pub fitted: bool,
    /// With K on a grid, next to fitted J.
    pub hybrid: bool,
}

/// What the memory of a Hessian depends on.
#[derive(Clone, Copy)]
struct Sizes {
    n: u64,
    /// 0: J is exact.
    naux: u64,
    /// Values of a density in Hermite functions, for exact J.
    hermite: u64,
    natm: u64,
    /// nmo × occupied orbitals of all channels.
    rotations: u64,
    /// Of an overlap derivative over the orbitals.
    overlap: u64,
    cores: u64,
    /// What a core needs for the derivatives of four-index integrals.
    work: u64,
    /// For K on a grid.
    exchange: Option<Room>,
}

/// How the work is split to fit in memory.
#[derive(Debug, PartialEq)]
struct Layout {
    /// Atoms whose derivatives of J come from one pass over the quartets; all of them where J is fitted.
    atoms: usize,
    /// Densities whose J comes from one pass over the integrals.
    densities: usize,
    /// Atoms whose derivatives of K come from one pass over the points.
    exchange_atoms: usize,
    memory_bytes: u64,
}

/// The largest passes that fit in `memory` next to what is there anyway (`kept`), with `before` for the functional's
/// derivatives at the start and `response` for its answers later on.
fn layout(z: &Sizes, kept: u64, [before, response]: [u64; 2], memory: u64) -> Option<Layout> {
    let (n2, nx, cores) = (8 * z.n * z.n, 3 * z.natm, z.cores);
    let limit = (memory - memory / 10).checked_sub(kept)?;
    // The derivatives of the Fock matrices and of the overlap over the orbitals, and D and W.
    let start = nx * 8 * (z.rotations + z.overlap) + 4 * n2;
    let mut first = start + before.max(2 * nx * n2);
    let mut exchange_atoms = z.natm;
    let (mut in_response, mut of_exchange) = (0, 0);
    if let Some(k) = z.exchange {
        // K comes first, from the overlap's derivatives between functions, and is kept over the orbitals.
        let fixed = nx * (n2 + 2 * 8 * z.rotations) + 4 * n2 + k.fixed;
        exchange_atoms = (limit.checked_sub(fixed)? / k.atom.max(1)).min(z.natm);
        if exchange_atoms == 0 {
            return None;
        }
        exchange_atoms = z.natm.div_ceil(z.natm.div_ceil(exchange_atoms));
        first = first.max(fixed + exchange_atoms * k.atom);
        (in_response, of_exchange) = (k.response, k.density);
    }
    let free = limit.checked_sub(start)?;
    // Per density: itself, J, and the sums of all cores, over pairs of functions or in Hermite functions.
    let (sums, of_density) =
        if z.naux > 0 { ((cores + 2) * n2 / 2, 2 * n2) } else { (8 * (cores + 2) * z.hermite, 2 * n2) };
    let per_density = (sums + of_density).max(of_exchange);
    let (atoms, integrals) = if z.naux > 0 {
        let of = |together: u64| fitted_second::bytes(z.n, z.naux, nx, together, cores);
        (z.natm, of(1))
    } else {
        // Per atom: J of three coordinates on every core and the results.
        let one = 3 * n2 * (cores + 1);
        let atoms = (free.checked_sub(z.work)? / one).min(z.natm);
        (atoms, z.work + atoms * one)
    };
    let solver = (vectors(true) - 2) * nx * 8 * z.rotations + in_response;
    let densities = (free.checked_sub(solver + response)? / per_density).min(nx);
    if first > limit || integrals > free || atoms == 0 || densities == 0 {
        return None;
    }
    // Passes of equal size.
    let equal = |all: u64, most: u64| all.div_ceil(all.div_ceil(most));
    let (atoms, mut densities) = (equal(z.natm, atoms), equal(nx, densities));
    let mut integrals = if z.naux > 0 { integrals } else { z.work + atoms * 3 * n2 * (cores + 1) };
    if z.naux > 0 {
        // (J of the derivatives of the fit comes in passes of the same size.)
        let of = |together: u64| fitted_second::bytes(z.n, z.naux, nx, together, cores);
        while of(densities) > free && densities > 1 {
            densities -= 1;
        }
        integrals = of(densities);
    }
    let peak = first.max(start + integrals).max(start + solver + response + densities * per_density);
    Some(Layout {
        atoms: atoms as usize,
        densities: densities as usize,
        exchange_atoms: exchange_atoms as usize,
        memory_bytes: kept + peak,
    })
}

/// Occupied orbitals of every channel.
pub(super) fn occupied(reference: Reference, nocc: usize, nelec: usize) -> Vec<usize> {
    if reference == Reference::Restricted { vec![nocc] } else { vec![nocc, nelec - nocc] }
}

impl Sizes {
    #[allow(clippy::too_many_arguments)]
    fn of(
        eri: &EriShape,
        natm: usize,
        nmo: usize,
        occupied: &[usize],
        reference: Reference,
        lmax: usize,
        cores: usize,
    ) -> Sizes {
        let no: usize = occupied.iter().sum();
        // (Where spins share orbitals but not their number, the empty ones' block matters, too.)
        let overlap = if reference == Reference::RestrictedOpen { nmo * nmo } else { nmo * no };
        Sizes {
            n: eri.nbf as u64,
            naux: eri.aux as u64,
            hermite: (2.0 * eri.screened_pair_work) as u64,
            natm: natm as u64,
            rotations: (nmo * no) as u64,
            overlap: overlap as u64,
            cores: cores as u64,
            work: if eri.aux > 0 { 0 } else { work_bytes(lmax, 2, cores) },
            exchange: None,
        }
    }
}

/// Of these only hybrids need the last.
const INPUTS: &[Kind] =
    &[Kind::Molecule, Kind::Basis, Kind::XcGrid, Kind::Functional, Kind::Scf, Kind::Eri, Kind::ExchangeGrid];

impl Edge for Hessian {
    fn id(&self) -> &'static str {
        match (self.hybrid, self.fitted) {
            (false, false) => "ks.hess.exact",
            (false, true) => "ks.hess.df",
            (true, _) => "ks.hybrid.hess.snk",
        }
    }

    fn takes(&self, f: &crate::xc::Functional) -> bool {
        self.hybrid == (f.exact_exchange != 0.0)
    }

    fn inputs(&self) -> &'static [Kind] {
        &INPUTS[..INPUTS.len() - usize::from(!self.hybrid)]
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        // (The solution has the solvent.)
        Some(self.inputs())
    }

    fn output(&self) -> Kind {
        Kind::Hessian
    }

    fn inner(&self) -> &'static [Kind] {
        &[Kind::XcResponse]
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [
            molecule @ Shape::Molecule { natm, nelec, .. },
            basis @ Shape::Basis { nbf, lmax, screened_pair_work: work, screened_pair_functions: pairs, .. },
            grid @ Shape::XcGrid(points, _),
            Shape::Functional(f),
            Shape::Scf { nmo, nocc, model, reference, field, .. },
            eri @ Shape::Eri(e),
            exchange @ ..,
        ] = inputs
        else {
            return None;
        };
        let (natm, nbf, nmo) = (*natm, *nbf, *nmo);
        let (repulsion, suits) = if self.fitted {
            (Repulsion::Fitted, matches!(e.layout, EriLayout::DfCoulomb | EriLayout::DfDirect))
        } else {
            (Repulsion::Exact, e.layout == EriLayout::Hermite)
        };
        let on_grid = match exchange {
            [Shape::ExchangeGrid(g)] => Some(g),
            _ => None,
        };
        let repulsion = if self.hybrid { super::exchange::repulsion(repulsion) } else { repulsion };
        if !suits || model.repulsion != repulsion || model.functional != Some(*f) || !self.takes(f) {
            return None;
        }
        // (The grid of energies is too coarse for derivatives.)
        if on_grid.is_some_and(|g| !g.derivatives) || on_grid.is_none() && self.hybrid {
            return None;
        }
        if (self.fitted || self.hybrid) && ctx.accuracy() == Accuracy::Spectroscopic {
            return None;
        }
        let (memory, cores, nx) = (ctx.memory_bytes(), ctx.cores(), 3 * natm);
        let occupied = occupied(*reference, *nocc, *nelec);
        // Responses to make, one for each direction of a step. (The last atom moves against all others.)
        let solved = (nx - 3).max(1) as f64;
        let open = if *reference == Reference::Restricted { 1.0 } else { OPEN_FACTOR_BLOCK / 2.0 };
        let each = if self.hybrid { open * block_builds(ctx.accuracy()) } else { builds(ctx.accuracy()) };
        let iterations = (each * solved).ceil();
        // (The last response of the solution is made anew if K has two grids.)
        let builds = iterations + if on_grid.is_some_and(|g| g.points[0] != g.points[1]) { solved } else { 0.0 };
        let given = [
            (Kind::Functional, Shape::Functional(f)),
            (Kind::XcGrid, (*grid).clone()),
            (
                Kind::Electrons,
                Shape::Electrons { nbf, occupied: occupied.clone(), builds: builds as usize, together: nx },
            ),
        ];
        let xc = ctx.subplan(Kind::XcResponse, &given, 1)?;
        let (second, before) = second_derivatives(points, f, occupied.len(), (nbf, natm), memory, cores);
        let field = field.as_ref();
        let around = hess_solvent::bytes(field, natm, cores, hess_solvent::MARGIN);
        let kept = eri.bytes() + grid.bytes() + exchange.iter().map(|g| g.bytes()).sum::<u64>();
        let room = on_grid.map(|g| Room::of(nbf, &occupied, natm, g.screened_pair_work, cores));
        let z = Sizes { exchange: room, ..Sizes::of(e, natm, nmo, &occupied, *reference, *lmax, cores) };
        let l = layout(&z, kept + around.next_to, [before, xc.memory_bytes], memory)?;
        let passes = (builds / l.densities as f64).max(builds / solved + 1.0);
        let j = if self.fitted {
            fitted_time(*work, e.aux as f64, e.aux_work, natm, cores)
                + response_fitted(e, pairs * e.aux as f64, passes, builds + nx as f64, cores)
        } else {
            exact_time(*work, natm.div_ceil(l.atoms), cores) + response_exact(e, passes, builds, cores)
        };
        let k = match on_grid {
            Some(g) => {
                let (passes, together) = (natm.div_ceil(l.exchange_atoms), l.densities + 3 >= nx);
                let counts = [iterations, solved];
                hess_snk::exchange_time([molecule, basis], g, occupied.len(), passes, counts, together, ctx)?
            }
            None => 0.0,
        };
        let no: usize = occupied.iter().sum();
        let (n, no, m, o) = (nbf as f64, no as f64, nx as f64, nmo as f64);
        // From functions to orbitals and back, and the products of all vectors with each other.
        let dense = (builds + 3.0 * m) * (6.0 * n * n * no + 6.0 * n * o * no)
            + 2.0 * builds * n * n * *nocc as f64
            + 12.0 * builds * m * o * no;
        let dense = crate::par::wall_time(SECONDS_PER_FLOP * dense, cores, EFFICIENCY_DENSE);
        let cost = Estimate {
            time_s: one_electron_time(*work, natm, cores)
                + second
                + j
                + k
                + dense
                + xc.time_s
                + hess_solvent::time(field, natm, builds / nx as f64, cores),
            memory_bytes: hess_solvent::total(l.memory_bytes, kept, &around, field, memory)?,
            disk_bytes: 0,
        };
        Some((cost, Shape::Hessian { natm, model: *model }))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, grid, functional, Value::Scf(r), eri_value @ Value::Eri(eri), exchange @ ..] = inputs else {
            unreachable!()
        };
        let (mol, basis) = (mol.molecule(), basis.basis());
        let (natm, nmo) = (mol.natm(), r.mo_coeff.ncols());
        let integrals = match eri {
            // (The values do not say how large they are in Hermite functions.)
            Eri::Hermite(_) => Shape::Eri(hermite_shape(basis.nbf, basis.screened_pair_work(), basis.hermite_work())),
            _ => eri_value.shape(),
        };
        let (Shape::Eri(e), Shape::XcGrid(points, _)) = (&integrals, grid.shape()) else { unreachable!() };
        let threshold = ctx.accuracy().integral_threshold();
        let screen = DERIV_SCREEN * threshold;
        let start = std::time::Instant::now();
        let electrons: Vec<Mat<f64>> = r.channels().iter().map(|&(c, n)| c.subcols(0, n).to_owned()).collect();
        let occupied: Vec<usize> = electrons.iter().map(|c| c.ncols()).collect();
        let f = r.xc.as_ref().expect("a functional").field.functional();
        let (memory, cores) = (ctx.memory_bytes(), ctx.cores());
        let (_, before) = second_derivatives(&points, f, occupied.len(), (basis.nbf, natm), memory, cores);
        let planned = ctx.inner_bytes(Kind::XcResponse);
        let around = hess_solvent::bytes(shape_of(r).as_ref(), natm, cores, 1.0);
        let of_exchange: u64 = exchange.iter().map(|g| g.shape().bytes()).sum();
        let kept = integrals.bytes() + grid.shape().bytes() + of_exchange + around.next_to;
        let work = basis.screened_pair_work();
        let room = self.hybrid.then(|| Room::of(basis.nbf, &occupied, natm, work, cores));
        let z = Sizes { exchange: room, ..Sizes::of(e, natm, nmo, &occupied, r.reference, basis.lmax(), cores) };
        // (The grid may be a little larger than expected.)
        let l = layout(&z, kept, [before, planned], memory + memory / 20)
            .ok_or("planner bug: the Hessian does not fit in memory")?;

        // At fixed orbitals: first solvent and functional, then the rest.
        let (d, mut w, _) = all_densities(r);
        let o = Orbitals::unanswered(r);
        let fixed = hess_solvent::at_fixed_density(r, &o, &d)?;
        ctx.progress(&format!("  derivatives of the functional {:.2} s", start.elapsed().as_secs_f64()));
        let mut exchange = match exchange {
            [Value::ExchangeGrid(t)] => Some(hess_snk::Exchange::new(t, f.exact_exchange, ctx.accuracy())),
            _ => None,
        };
        let start = std::time::Instant::now();
        let of_exchange = exchange.as_ref().map(|k| {
            let (s1, _) = one_deriv::first(mol, basis);
            k.at_fixed_orbitals(&o, &s1, l.exchange_atoms)
        });
        if let Some(k) = &of_exchange {
            w += &k.energy_weighted;
            ctx.progress(&format!(
                "  exchange derivatives {:.2} s ({} atoms per pass)",
                start.elapsed().as_secs_f64(),
                l.exchange_atoms
            ));
        }
        let start = std::time::Instant::now();
        let (mut hess, s1, mut f1) = one_electron(mol, basis, &o, &d, &w);
        fixed.into_iter().for_each(|s| s.add_to(&mut hess, &mut f1));
        if let Some(k) = of_exchange {
            hess += k.hessian;
            f1.iter_mut().flatten().zip(k.fock.into_iter().flatten()).for_each(|(f1, k)| *f1 += k);
        }
        ctx.progress(&format!("  one-electron derivatives {:.2} s", start.elapsed().as_secs_f64()));
        let start = std::time::Instant::now();
        let mut add = |x: usize, j: &Mat<f64>| {
            f1[x].iter_mut().enumerate().for_each(|(c, f1)| *f1 += o.occupied_columns(c, j));
        };
        match eri {
            Eri::DfCoulomb(t) | Eri::DfDirect(t) => {
                hess += fitted_second::second_derivatives(t, &d, natm, screen, l.densities, &mut add);
            }
            _ if l.atoms == natm => {
                let (h, j) = eri_hessian_and_fock(basis, &d, None, 0.0, natm, screen);
                hess += h;
                j.iter().enumerate().for_each(|(x, j)| add(x, j));
            }
            _ => {
                hess += eri_hessian(basis, &d, None, 0.0, natm, screen);
                for a in (0..natm).step_by(l.atoms) {
                    let atoms = a..(a + l.atoms).min(natm);
                    let j = eri_fock_derivatives(basis, &d, None, 0.0, atoms, screen);
                    j.iter().enumerate().for_each(|(x, j)| add(3 * a + x, j));
                }
            }
        }
        ctx.progress(&format!(
            "  Coulomb derivatives {:.2} s ({} atoms per pass)",
            start.elapsed().as_secs_f64(),
            l.atoms
        ));

        // (The kernel, which may be the largest thing in memory, not before it is needed.)
        let start = std::time::Instant::now();
        let electrons = Value::Electrons(Held::Orbitals(electrons));
        let given = [(Kind::Functional, *functional), (Kind::XcGrid, *grid), (Kind::Electrons, &electrons)];
        let Value::XcResponse(kernel) = ctx.run_sub(Kind::XcResponse, &given)? else { unreachable!() };
        let o = o.answered_by(kernel);
        let coulomb = |ds: &[&Mat<f64>]| match eri {
            Eri::DfCoulomb(t) | Eri::DfDirect(t) => fitted_coulomb(t, &fit_densities(t, ds)),
            Eri::Hermite(t) => t.build_many(ds, threshold),
            _ => unreachable!(),
        };
        let two_grids = exchange.as_mut().is_some_and(|k| k.before_response(mol, ctx.accuracy()));
        // The occupied columns of J of all electrons, for every channel.
        let of_coulomb = |us: &[Vec<Mat<f64>>]| -> Vec<Vec<Mat<f64>>> {
            let total = |u: &Vec<Mat<f64>>| {
                let mut d = Mat::<f64>::zeros(basis.nbf, basis.nbf);
                o.densities(u).iter().flatten().for_each(|x| d += x * Scale(o.weight));
                d
            };
            let totals: Vec<Mat<f64>> = us.iter().map(total).collect();
            let js = coulomb(&totals.iter().collect::<Vec<_>>());
            drop(totals);
            js.iter().map(|j| (0..occupied.len()).map(|c| o.occupied_columns(c, j)).collect()).collect()
        };
        let vresp = |us: &[Vec<Mat<f64>>], quality| -> Result<Vec<Vec<Mat<f64>>>, String> {
            let mut out = of_coulomb(us);
            if let Some(k) = &exchange {
                k.add_response(&o, us, quality, &mut out);
            }
            o.add_response(us, &mut out);
            Ok(out)
        };
        // w Σ_c 2 U_c · v_c[U'] of the solution.
        let mut forms = |us: &[Vec<Mat<f64>>]| -> Result<Mat<f64>, String> {
            let js = of_coulomb(us);
            let mut out = Mat::from_fn(us.len(), us.len(), |i, j| 2.0 * o.weight * dot(&us[i], &js[j]));
            drop(js);
            if let Some(k) = &exchange {
                out += k.forms(&o, us);
            }
            if let Some(more) = o.forms_around(us) {
                out += more;
            }
            Ok(out)
        };
        let (nx, solved) = (3 * natm, 3 * natm - 3);
        let last = match (two_grids, l.densities >= solved) {
            (false, _) => Last::Kept,
            (true, true) => Last::Forms(&mut forms),
            (true, false) => Last::Again,
        };
        let moments = dipole_derivs::occupied(mol, basis, &o);
        let Response { hessian: response, dipole, builds } = cphf_block::hessian_response(
            &o,
            &f1[..solved],
            &s1[..solved],
            &moments,
            residual(ctx),
            l.densities,
            last,
            vresp,
        )?;
        let known = |x: usize, y: usize| if x.max(y) < solved { response[(x, y)] } else { 0.0 };
        hess += with_last_atom(&Mat::from_fn(nx, nx, known));
        ctx.progress(&format!(
            "  response {:.2} s ({builds:.1} builds for {solved} coordinates in passes of {})",
            start.elapsed().as_secs_f64(),
            l.densities
        ));
        let dipole = dipole_derivs::total(mol, basis, &d, &dipole);
        Ok(Value::Hessian { energy: r.energy, hessian: hess, dipole, model: r.model })
    }
}

/// Responses to expect, for each coordinate but those of the last atom: 2.8 to 3.4 at chemical accuracy (3 to 20 atoms).
/// Fewer than with exact exchange, without which the matrix is nearly the differences of the energies alone.
fn builds(accuracy: Accuracy) -> f64 {
    match accuracy {
        Accuracy::Screening => 2.7,
        Accuracy::Chemical => 3.1,
        Accuracy::Spectroscopic => 4.2,
    }
}

/// Wall time of the derivatives of the one-electron part, first and second.
fn one_electron_time(work: f64, natm: usize, cores: usize) -> f64 {
    crate::par::wall_time(SECONDS_PER_NUCLEUS * work * natm as f64, cores, EFFICIENCY)
}

/// Wall time of the derivatives of exact J, those of its matrix in so many `passes`.
fn exact_time(work: f64, passes: usize, cores: usize) -> f64 {
    let first = if passes == 1 { FIRST_FACTOR } else { FIRST_FACTOR * (passes as f64).min(2.5) + 0.1 * SECOND_FACTOR };
    crate::par::wall_time((SECOND_FACTOR + first) * SECONDS_PER_WORK2 * work * work / 2.0, cores, EFFICIENCY)
}

/// The same of fitted J.
fn fitted_time(work: f64, naux: f64, aux_work: f64, natm: usize, cores: usize) -> f64 {
    let integrals = SECOND_FACTOR_FITTED * SECONDS_PER_WORK3 * aux_work * (work + aux_work / 2.0);
    crate::par::wall_time(integrals + SECONDS_PER_FLOP * 6.0 * naux * naux * natm as f64, cores, EFFICIENCY)
}

/// Exact J of `count` densities in so many `passes`.
fn response_exact(eri: &EriShape, passes: f64, count: f64, cores: usize) -> f64 {
    coulomb::build_time(eri.hermite_work, cores) * (SHARED * passes + (1.0 - SHARED) * count)
}

/// Fitted J of `count` densities in so many `passes`, from so many three-index integrals.
fn response_fitted(eri: &EriShape, values: f64, passes: f64, count: f64, cores: usize) -> f64 {
    let anew = 2.0 * SECONDS_PER_WORK3 * eri.screened_pair_work * eri.aux_work * (1.0 - eri.cached_fraction);
    crate::par::wall_time(passes * anew, cores, EFFICIENCY)
        + crate::par::wall_time(count * SECONDS_PER_VALUE * values, cores, EFFICIENCY_VALUES)
}

/// Share of the time of exact J of one density that several have in common: that of the integrals.
const SHARED: f64 = 0.68;
/// Seconds per three-index integral and density.
const SECONDS_PER_VALUE: f64 = 2.4e-9;
/// Seconds per pair work and nucleus, with overlap and kinetic energy (3 to 20 atoms).
const SECONDS_PER_NUCLEUS: f64 = 6.2e-6;
/// Shares of every further core put to use.
const EFFICIENCY: f64 = 0.8;
const EFFICIENCY_VALUES: f64 = 0.9;
const EFFICIENCY_DENSE: f64 = 0.6;

#[cfg(test)]
mod tests {
    use super::*;

    /// With less memory come more passes, up to one atom and one density each, and what they take fits.
    #[test]
    fn passes_shrink_with_the_memory() {
        let exact = Sizes {
            n: 500,
            naux: 0,
            hermite: 1_000_000,
            natm: 20,
            rotations: 50_000,
            overlap: 50_000,
            cores: 4,
            work: 1 << 24,
            exchange: None,
        };
        let fitted = Sizes { naux: 2500, hermite: 0, work: 0, ..exact };
        let on_grid = Sizes { exchange: Some(Room::of(500, &[100], 20, 0.0, 4)), ..fitted };
        for z in [exact, fitted, on_grid] {
            let (kept, inner) = (100 << 20, [50 << 20, 50 << 20]);
            let of = |memory: u64| layout(&z, kept, inner, memory);
            let mut before = of(100 << 30).unwrap();
            assert_eq!((before.atoms, before.densities), (20, 60));
            for memory in (1..100).map(|i| (4 << 30) / 100 * (100 - i)) {
                let Some(l) = of(memory) else { break };
                assert!(l.atoms <= before.atoms && l.densities <= before.densities, "{l:?} after {before:?}");
                assert!(l.memory_bytes <= memory, "{l:?} in {memory}");
                before = l;
            }
            assert!(before.densities <= 4 && (z.naux > 0 || before.atoms <= 10), "{before:?}");
        }
    }
}
