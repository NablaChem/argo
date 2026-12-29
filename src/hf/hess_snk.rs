//! `hf.hess.snk`: Hessians of the seminumerical energy, of every reference.
//!
//! The derivatives at fixed orbitals are those of the energy on the SCF's fine grid, as in the gradient:
//! J from the derivatives of the three-index integrals (`df_derivs.rs`), K with the points and the
//! weights moving (`snk_second.rs`). The orbital response is solved iteratively (`cphf.rs`), each
//! iteration a J and K build per coordinate as in the SCF, of many densities in a pass over the
//! three-index integrals and over the coarse grid. The response of the
//! solution is made on the fine grid of energies, which leaves an error quadratic in the difference of the two.
//! (It is not differentiated along with the grid, so the finer grid of the derivatives, with more than twice the
//! points, changes the Hessian by only 5e-6: glycine and diglycine, cc-pVDZ.) Nothing
//! larger than functions × occupied orbitals is kept per coordinate, apart from the overlap's
//! derivatives; the passes are as large as the memory allows.
//!
//! `hf.hess.snk.block` has the derivatives at fixed orbitals of `hf.hess.snk.fused` and another response: solved for
//! all coordinates together (`cphf_block.rs`), with exchange of all densities at once (`snk_points.rs`), and on the
//! fine grid only its products with the solutions, if memory holds all coordinates in one pass.

use faer::linalg::matmul::matmul;
use faer::linalg::triangular_solve::solve_upper_triangular_in_place;
use faer::{Accum, Mat, MatRef, Scale};

use super::cphf::{Quality, hessian_response};
use super::cphf_block::{self, Last};
use super::dipole_derivs::{self, Response};
use super::hess_cphf::{
    OPEN_FACTOR, OPEN_FACTOR_BLOCK, block_builds, channels, residual, response_builds, shape_of, vectors,
};
use super::hess_solvent;
use super::jk_snk;
use super::orbitals::Orbitals;
use super::snk_second::Second;
use super::{snk_derivs, snk_fused, snk_fused_second, snk_points};
use crate::input::{Molecule, Reference};
use crate::integrals::eri_grid::{ExchangeGrid, Fitted, expected_points, grid_time, near};
use crate::integrals::one_deriv;
use crate::planner::{
    Accuracy, Edge, Eri, EriLayout, Estimate, ExchangeGridShape, Kind, PlanCtx, Repulsion, RunCtx, Shape, Value,
};

/// Times relative to a K build of one density on the same grid (water to benzene, ZnCl₂; double and triple
/// zeta): at fixed orbitals once per channel, again for every further pass over the atoms, and per
/// coordinate for a molecule in which all atoms are near each other; and K of one of the many densities
/// of a response.
const SECOND_FACTOR: f64 = 36.0;
const PASS_FACTOR: f64 = 15.0;
const COORDINATE_FACTOR: f64 = 0.4;
/// The first three for `hf.hess.snk.fused` (glycine to tetraglycine).
const FUSED: [f64; 3] = [25.0, 9.0, 0.3];
const RESPONSE_FACTOR: f64 = 0.36;
/// The last for `hf.hess.snk.block`: K, and its products with the densities (glycine to tetraglycine).
const BLOCK: [f64; 2] = [0.2, 0.1];
const EFFICIENCY: f64 = 0.88;

/// How the work is split to fit in memory.
#[derive(Debug, PartialEq)]
struct Layout {
    /// Atoms whose Fock derivatives are made in one pass over the points and over the integrals.
    atoms: usize,
    /// Coordinates whose J is made in one pass over the integrals.
    coordinates: usize,
    memory_bytes: u64,
}

#[derive(Clone, Copy)]
struct Sizes {
    n: u64,
    naux: u64,
    nmo: u64,
    nocc: u64,
    channels: u64,
    natm: u64,
    cores: u64,
    /// Of the pairs of derived shells.
    pairs: u64,
    /// Of a batch of points on a core.
    batch: u64,
    /// Whether the response is solved for all coordinates together.
    block: bool,
}

/// The largest passes that fit in `memory` next to the integrals (`kept`).
fn layout(z: Sizes, kept: u64, memory: u64) -> Option<Layout> {
    let Sizes { n, naux, nmo, nocc, channels, natm, cores, pairs, batch, block } = z;
    let (nx, n2) = (3 * natm, n * n * 8);
    let (po, no) = (channels * nmo * nocc * 8, channels * n * nocc * 8);
    let limit = (memory - memory / 10).checked_sub(kept)?;
    // The one-electron derivatives; later those of the overlap, and h1 and s1 over the orbitals.
    let one = 2 * nx * n2 + 2 * nx * po;
    let fixed = nx * n2 + 2 * nx * po;
    // Exchange: B, W and the result; K̃, D Q and helpers; per core the sums of a pass.
    let k = fixed + 3 * nx * no + (8 + 5 * channels) * n2 + pairs + cores * (nx * nx * 8 + batch);
    let k_atom = 9 * no * (cores + 1);
    // Coulomb: per core the derivatives of an auxiliary shell and the occupied blocks of all atoms.
    let per_core = 33 * n2 + nx * nx * 8 + natm * channels * nocc * nocc * 8;
    let j = fixed + 5 * naux * naux * 8 + nx * naux * 8 + cores * per_core;
    let j_atom = 3 * no * (cores + 1);
    let atoms = (limit.checked_sub(k)? / k_atom).min(limit.checked_sub(j)? / j_atom).min(natm);
    // Response: the solver's vectors; per coordinate its densities, J and K, and J on every core.
    // (And the correction Q of the grid of the last one.)
    let each = if block { vectors(true) + 2 } else { 12 };
    let forms = if block { cores * nx * nx * 12 } else { 0 };
    let response = each * nx * po + 5 * n2 + cores * (n2 + batch) + forms;
    let coulomb = n2 * (channels + 2) + n2 * (cores + 1) / 2;
    // (Together: X, Qᵀ X, both in single precision, too, and the K of every channel; on every core its sums.)
    let together = (4 + channels) * no / channels + cores * snk_points::bytes_per_density(n, nocc);
    let coordinate = if block { coulomb.max(together) } else { coulomb };
    let coordinates = (limit.checked_sub(response)? / coordinate).min(nx);
    if one > limit || atoms == 0 || coordinates == 0 {
        return None;
    }
    // Passes of equal size.
    let equal = |all: u64, most: u64| all.div_ceil(all.div_ceil(most));
    let (atoms, coordinates) = (equal(natm, atoms), equal(nx, coordinates));
    // (The second part of J's Fock derivatives is made in passes of the response's size.)
    let peak = one.max(k + atoms * k_atom).max(j + atoms * j_atom).max(response + coordinates * coordinate);
    Some(Layout { atoms: atoms as usize, coordinates: coordinates as usize, memory_bytes: kept + peak })
}

/// Two edges that differ in how the exchange is made; the derivatives are the same.
pub struct HessSnk {
    /// `hf.hess.snk.fused`: by `snk_fused_second.rs`, not `snk_second.rs`, and the response is solved for
    /// all atoms but the last.
    pub fused: bool,
    /// `hf.hess.snk.block`: as `fused`, with the response solved for all coordinates together.
    pub block: bool,
}

impl HessSnk {
    fn fused(&self) -> bool {
        self.fused || self.block
    }

    fn batch_bytes(&self, n: usize, natm: usize) -> u64 {
        // For z^y of all atoms, and F and G in single precision.
        let more = if self.fused() { near(natm as f64) as usize / 2 + jk_snk::TOGETHER } else { 0 };
        snk_derivs::batch_bytes(n, natm, 2, jk_snk::TOGETHER + more)
    }
}

impl Edge for HessSnk {
    fn id(&self) -> &'static str {
        match (self.block, self.fused) {
            (true, _) => "hf.hess.snk.block",
            (_, true) => "hf.hess.snk.fused",
            _ => "hf.hess.snk",
        }
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis, Kind::Scf, Kind::Eri]
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        // (The solution has the solvent.)
        Some(self.inputs())
    }

    fn output(&self) -> Kind {
        Kind::Hessian
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [
            molecule @ Shape::Molecule { natm, .. },
            basis @ Shape::Basis { nbf, screened_pair_work: w, .. },
            Shape::Scf { nmo, nocc, model, reference, field, .. },
            eri @ Shape::Eri(e),
        ] = inputs
        else {
            return None;
        };
        if model.repulsion != Repulsion::Seminumerical || e.layout != EriLayout::DfGrid || !e.derivatives {
            return None;
        }
        let ch = channels(*reference);
        let z = Sizes {
            n: *nbf as u64,
            naux: e.aux as u64,
            nmo: *nmo as u64,
            nocc: *nocc as u64,
            channels: ch as u64,
            natm: *natm as u64,
            cores: ctx.cores() as u64,
            pairs: super::snk_derivs::pair_bytes(*w, 2),
            batch: self.batch_bytes(*nbf, *natm),
            block: self.block,
        };
        let field = field.as_ref();
        let around = hess_solvent::bytes(field, *natm, ctx.cores(), hess_solvent::MARGIN);
        let l = layout(z, eri.bytes() + around.next_to, ctx.memory_bytes())?;
        let (n, na, no, atoms) = (*nbf as f64, e.aux as f64, *nocc as f64, *natm as f64);
        let (nx, passes) = (3.0 * atoms, natm.div_ceil(l.atoms) as f64);
        let [coarse, fine] = e.points.map(|p| jk_snk::exchange_time(p as f64, n, atoms, *w));
        let w3 = crate::integrals::SECONDS_PER_WORK3 * w * e.aux_work;
        let near = near(atoms) / atoms;
        let solved = if self.fused() { nx - 3.0 } else { nx };
        let [second, pass, coordinate] =
            if self.fused() { FUSED } else { [SECOND_FACTOR, PASS_FACTOR, COORDINATE_FACTOR] };
        let k = ch as f64 * fine * (second + pass * (passes - 1.0) + coordinate * nx * near);
        let j = (super::grad::SECOND_FACTOR_FITTED + super::grad::FIRST_FACTOR * passes) * w3
            + crate::integrals::SECONDS_PER_FLOP * passes * na * 6.0 * n * n * no * ch as f64;
        // Of the builds of the response the last is on the fine grid of energies, which is set up for it, if there
        // is a coarse one. (The iterations of open shells: more.)
        let open = |factor: f64| if *reference == Reference::Restricted { 1.0 } else { factor / 2.0 };
        let iterations = if self.block {
            open(OPEN_FACTOR_BLOCK) * block_builds(ctx.accuracy())
        } else {
            open(OPEN_FACTOR) * (response_builds(ctx.accuracy()) - 1.0)
        };
        let jpasses = (3 * natm).div_ceil(l.coordinates) as f64;
        let build = 2.0 * jpasses * w3 * (1.0 - e.cached_fraction);
        let (last, setup) = if e.points[0] == e.points[1] {
            (fine, 0.0)
        } else {
            let ([_, points], _) = expected_points(ctx.accuracy(), false, molecule, basis)?;
            (jk_snk::exchange_time(points as f64, n, atoms, *w), grid_time(points, n, atoms))
        };
        let [columns, of_last] = match (self.block, l.coordinates >= solved as usize) {
            (true, true) => BLOCK,
            (true, false) => [BLOCK[0]; 2],
            _ => [RESPONSE_FACTOR; 2],
        };
        let response =
            solved * ch as f64 * (iterations * columns * coarse + of_last * last) + (iterations + 1.0) * build + setup;
        let cost = Estimate {
            time_s: crate::par::wall_time(k + response, ctx.cores(), EFFICIENCY)
                + crate::par::wall_time(j, ctx.cores(), super::grad::EFFICIENCY_FITTED)
                + hess_solvent::time(field, *natm, iterations + 1.0, ctx.cores()),
            memory_bytes: hess_solvent::total(l.memory_bytes, eri.bytes(), &around, field, ctx.memory_bytes())?,
            disk_bytes: 0,
        };
        Some((cost, Shape::Hessian { natm: *natm, model: *model }))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, Value::Scf(r), eri @ Value::Eri(Eri::DfGrid(t))] = inputs else { unreachable!() };
        let (mol, basis) = (mol.molecule(), basis.basis());
        let (natm, nx) = (mol.natm(), 3 * mol.natm());
        let z = Sizes {
            n: basis.nbf as u64,
            naux: t.df.naux as u64,
            nmo: r.mo_coeff.ncols() as u64,
            nocc: r.nocc as u64,
            channels: channels(r.reference) as u64,
            natm: natm as u64,
            cores: ctx.cores() as u64,
            pairs: super::snk_derivs::pair_bytes(basis.screened_pair_work(), 2),
            batch: self.batch_bytes(basis.nbf, natm),
            block: self.block,
        };
        let around = hess_solvent::bytes(shape_of(r).as_ref(), natm, ctx.cores(), 1.0);
        #[cfg_attr(not(test), allow(unused_mut))]
        let mut l = layout(z, eri.shape().bytes() + around.next_to, ctx.memory_bytes())
            .ok_or("planner bug: the seminumerical Hessian does not fit in memory")?;
        #[cfg(test)]
        if let atoms @ 1.. = super::hess_cphf::TEST_ATOMS_PER_PASS.load(std::sync::atomic::Ordering::Relaxed) {
            l.atoms = atoms;
            l.coordinates = 2 * atoms;
        }
        let o = Orbitals::of(r)?;
        let cs = o.channels();
        let par = faer::get_global_parallelism();
        let start = std::time::Instant::now();
        let (d, w, _) = super::grad::all_densities(r);
        let fixed = hess_solvent::at_fixed_density(r, &o, &d)?;
        let (s1, h1) = one_deriv::first(mol, basis);
        // F_c^(x) = h^x + J^x − K^x[D_c] on the occupied columns of every channel.
        let mut f1: Vec<Vec<Mat<f64>>> =
            h1.into_iter().map(|h| (0..cs.len()).map(|c| o.occupied_columns(c, &h)).collect()).collect();

        let screen = super::grad::DERIV_SCREEN * ctx.accuracy().integral_threshold();
        let c = crate::integrals::fit_densities(&t.df, &[&d]);
        let mut hess = Mat::<f64>::zeros(nx, nx);
        fixed.into_iter().for_each(|s| s.add_to(&mut hess, &mut f1));
        let mut u = Mat::<f64>::zeros(t.df.naux, nx);
        for a0 in (0..natm).step_by(l.atoms) {
            let atoms = a0..(a0 + l.atoms).min(natm);
            let (x0, m) = (3 * a0, 3 * atoms.len());
            let part = t.df.coulomb_part(c.col_as_slice(0), &cs, &d, natm, atoms, a0 == 0, screen);
            hess += part.hess;
            for (i, g) in part.g.into_iter().enumerate() {
                f1[x0 + i % m][i / m] += g;
            }
            u.as_mut().subcols_mut(x0, m).copy_from(MatRef::from_column_major_slice(&part.u, t.df.naux, m));
        }
        matmul(hess.as_mut(), Accum::Add, u.transpose(), &u, 1.0, par);
        solve_upper_triangular_in_place(t.df.l.transpose(), u.as_mut(), par);
        for x0 in (0..nx).step_by(l.coordinates) {
            let part = u.subcols(x0, l.coordinates.min(nx - x0)).to_owned();
            for (x, j) in crate::integrals::fitted_coulomb(&t.df, &part).iter().enumerate() {
                for (c, f1) in f1[x0 + x].iter_mut().enumerate() {
                    *f1 += o.occupied_columns(c, j);
                }
            }
        }
        drop(u);
        ctx.progress(&format!("  one-electron and Coulomb derivatives {:.2} s", start.elapsed().as_secs_f64()));

        let start = std::time::Instant::now();
        let threshold = jk_snk::threshold(ctx.accuracy());
        let share = o.exchange();
        let mut w = w;
        if share != 0.0 {
            let Second { hessian, energy_weighted, fock } = if self.fused() {
                snk_fused::Exchange::new(&t.k, threshold).second(&cs, &s1, l.atoms)
            } else {
                snk_derivs::Exchange::new(&t.k, threshold).second(&cs, &s1, l.atoms)
            };
            hess += hessian * Scale(share);
            w += energy_weighted * Scale(share);
            for (f1, k) in f1.iter_mut().zip(fock) {
                for ((f1, k), (c, _)) in f1.iter_mut().zip(k).zip(&cs) {
                    *f1 -= c.transpose() * k * Scale(share);
                }
            }
        }
        hess += super::grad::one_electron_hessian(mol, basis, &d, &w);
        let s1: Vec<Vec<Mat<f64>>> = s1.into_iter().map(|s| o.overlap(&s)).collect();
        ctx.progress(&format!(
            "  exchange derivatives {:.2} s ({} atoms per pass)",
            start.elapsed().as_secs_f64(),
            l.atoms
        ));

        let start = std::time::Instant::now();
        let two_grids = t.k.grids.len() > 1;
        let of_energies = if two_grids { t.k.of_energies(mol, ctx.accuracy()) } else { None };
        let last = of_energies.as_ref().unwrap_or(t.k.grid(false));
        let vresp = |us: &[Vec<Mat<f64>>], quality: Quality| -> Result<Vec<Vec<Mat<f64>>>, String> {
            let grid = if quality == Quality::Iteration { t.k.grid(true) } else { last };
            let ds: Vec<Vec<Option<Mat<f64>>>> = us.iter().map(|u| o.densities(u)).collect();
            let total = |ds: &Vec<Option<Mat<f64>>>| {
                let mut d = Mat::<f64>::zeros(basis.nbf, basis.nbf);
                ds.iter().flatten().for_each(|x| d += x * Scale(o.weight));
                d
            };
            let totals: Vec<Mat<f64>> = ds.iter().map(total).collect();
            let c = crate::integrals::fit_densities(&t.df, &totals.iter().collect::<Vec<_>>());
            drop(totals);
            let js = crate::integrals::fitted_coulomb(&t.df, &c);
            let mut out: Vec<Vec<Mat<f64>>> =
                js.iter().map(|j| (0..cs.len()).map(|c| o.occupied_columns(c, j)).collect()).collect();
            drop((ds, js));
            for (ic, &(c, no)) in cs.iter().enumerate().filter(|_| share != 0.0) {
                let xs: Vec<Mat<f64>> = us.iter().map(|u| c * &u[ic]).collect();
                let co = c.subcols(0, no).to_owned();
                let columns = if self.block { snk_points::exchange_columns } else { jk_snk::exchange_columns };
                let ks = columns(&t.k, grid, &co, &xs, threshold);
                out.iter_mut().zip(ks).for_each(|(out, k)| out[ic] -= c.transpose() * k * Scale(share));
            }
            o.add_response(us, &mut out);
            Ok(out)
        };
        // The molecule moved as a whole responds to nothing: the last atom's response is minus the others'.
        let solved = if self.fused() { nx - 3 } else { nx };
        let (f1, s1) = (&f1[..solved], &s1[..solved]);
        // w Σ_c 2 U_c · v_c[U'] = ⟨D|J|D'⟩ − w Σ_c ⟨D_c|K|D'_c⟩, D of both spins.
        let mut forms = |us: &[Vec<Mat<f64>>]| -> Result<Mat<f64>, String> {
            let total = |u: &Vec<Mat<f64>>| {
                let mut d = Mat::<f64>::zeros(basis.nbf, basis.nbf);
                o.densities(u).iter().flatten().for_each(|x| d += x * Scale(o.weight));
                d
            };
            let totals: Vec<Mat<f64>> = us.iter().map(total).collect();
            let mut out = snk_points::coulomb_forms(t, &totals.iter().collect::<Vec<_>>());
            drop(totals);
            for (ic, &(c, no)) in cs.iter().enumerate().filter(|_| share != 0.0) {
                let xs: Vec<Mat<f64>> = us.iter().map(|u| c * &u[ic]).collect();
                let co = c.subcols(0, no).to_owned();
                out -= snk_points::exchange_forms(&t.k, last, &co, &xs, threshold) * Scale(o.weight * share);
            }
            if let Some(more) = o.forms_around(us) {
                out += more;
            }
            Ok(out)
        };
        let moments = dipole_derivs::occupied(mol, basis, &o);
        let Response { hessian: response, dipole, builds } = if self.block {
            let last = match (two_grids, l.coordinates >= solved) {
                (false, _) => Last::Kept,
                (true, true) => Last::Forms(&mut forms),
                (true, false) => Last::Again,
            };
            cphf_block::hessian_response(&o, f1, s1, &moments, residual(ctx), l.coordinates, last, vresp)?
        } else {
            let tol = residual(ctx);
            hessian_response(&o, f1, s1, &moments, tol, l.coordinates, two_grids, vresp)?
        };
        hess += if self.fused() {
            let part = |x: usize, y: usize| if x.max(y) < solved { response[(x, y)] } else { 0.0 };
            snk_fused_second::with_last_atom(&Mat::from_fn(nx, nx, part))
        } else {
            response
        };
        ctx.progress(&format!(
            "  response {:.2} s ({builds:.1} J/K builds, grids {:?}, for {solved} coordinates in passes of {})",
            start.elapsed().as_secs_f64(),
            [t.k.points()[0], last.grid.points],
            l.coordinates
        ));
        let dipole = dipole_derivs::total(mol, basis, &d, &dipole);
        Ok(Value::Hessian { energy: r.energy, hessian: hess, dipole, model: r.model })
    }
}

/// The exchange part of a Hessian by itself, next to a J made elsewhere (`ks.hybrid.hess.snk`): as in
/// `hf.hess.snk.block`, scaled by a `share`.
pub(crate) struct Exchange<'a> {
    grids: &'a ExchangeGrid,
    /// For the response of the solution, unless that is the fine grid.
    of_energies: Option<Fitted>,
    threshold: f64,
    share: f64,
}

impl<'a> Exchange<'a> {
    pub fn new(grids: &'a ExchangeGrid, share: f64, accuracy: Accuracy) -> Self {
        Exchange { grids, of_energies: None, threshold: jk_snk::threshold(accuracy), share }
    }

    /// Derivatives at fixed orbitals, from those of the overlap between functions: what comes to the Hessian and to W, and
    /// the change of every channel's Fock matrix on its occupied columns, over the orbitals.
    pub fn at_fixed_orbitals(&self, o: &Orbitals, s1: &[Mat<f64>], atoms: usize) -> Second {
        let cs = o.channels();
        let share = Scale(self.share);
        let Second { hessian, energy_weighted, fock } =
            snk_fused::Exchange::new(self.grids, self.threshold).second(&cs, s1, atoms);
        let over = |k: Vec<Mat<f64>>| k.iter().zip(&cs).map(|(k, (c, _))| -(c.transpose() * k) * share).collect();
        Second {
            hessian: hessian * share,
            energy_weighted: energy_weighted * share,
            fock: fock.into_iter().map(over).collect(),
        }
    }

    /// What at the solution comes to the gradient and to W.
    #[cfg(test)]
    pub fn gradient(&self, r: &super::ScfResult) -> (Vec<f64>, Mat<f64>) {
        let k = snk_fused::Exchange::new(self.grids, self.threshold).gradient(&r.channels(), self.grids.shape().natm);
        (k.gradient.iter().map(|g| self.share * g).collect(), k.energy_weighted * Scale(self.share))
    }

    /// Set up the grid for the response of the solution. Whether that is another than the iterations'.
    pub fn before_response(&mut self, mol: &Molecule, accuracy: Accuracy) -> bool {
        let two = self.grids.grids.len() > 1;
        self.of_energies = if two { self.grids.of_energies(mol, accuracy) } else { None };
        two
    }

    fn last(&self) -> &Fitted {
        self.of_energies.as_ref().unwrap_or(self.grids.grid(false))
    }

    /// Add the response to changes `us` of the orbitals to `out`.
    pub fn add_response(&self, o: &Orbitals, us: &[Vec<Mat<f64>>], quality: Quality, out: &mut [Vec<Mat<f64>>]) {
        let grid = if quality == Quality::Iteration { self.grids.grid(true) } else { self.last() };
        for (ic, (c, no)) in o.channels().into_iter().enumerate() {
            let xs: Vec<Mat<f64>> = us.iter().map(|u| c * &u[ic]).collect();
            let ks = snk_points::exchange_columns(self.grids, grid, &c.subcols(0, no).to_owned(), &xs, self.threshold);
            out.iter_mut().zip(ks).for_each(|(out, k)| out[ic] -= c.transpose() * k * Scale(self.share));
        }
    }

    /// The products w Σ_c 2 U_c · v_c[U'] of that response, the solution's, with all of `us`.
    pub fn forms(&self, o: &Orbitals, us: &[Vec<Mat<f64>>]) -> Mat<f64> {
        let mut out = Mat::<f64>::zeros(us.len(), us.len());
        for (ic, (c, no)) in o.channels().into_iter().enumerate() {
            let xs: Vec<Mat<f64>> = us.iter().map(|u| c * &u[ic]).collect();
            let co = c.subcols(0, no).to_owned();
            let forms = snk_points::exchange_forms(self.grids, self.last(), &co, &xs, self.threshold);
            out -= forms * Scale(o.weight * self.share);
        }
        out
    }
}

/// What [`Exchange`] needs next to the grids, the overlap's derivatives and the results over the orbitals.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Room {
    /// At fixed orbitals, and for each atom of a pass.
    pub fixed: u64,
    pub atom: u64,
    /// In the response, and for each density of a pass.
    pub response: u64,
    pub density: u64,
}

impl Room {
    pub fn of(n: usize, occupied: &[usize], natm: usize, pair_work: f64, cores: usize) -> Room {
        let batch = HessSnk { fused: true, block: true }.batch_bytes(n, natm);
        let pairs = snk_derivs::pair_bytes(pair_work, 2);
        let (n, nx, cores, channels) = (n as u64, 3 * natm as u64, cores as u64, occupied.len() as u64);
        let (no, most) = (occupied.iter().sum::<usize>() as u64, occupied.iter().copied().max().unwrap_or(0) as u64);
        let (n2, all) = (8 * n * n, 8 * n * no);
        Room {
            fixed: 3 * nx * all + (8 + 5 * channels) * n2 + pairs + cores * (nx * nx * 8 + batch),
            atom: 9 * all * (cores + 1),
            response: 5 * n2 + cores * (n2 + batch + nx * nx * 12),
            density: 4 * 8 * n * most + all + cores * snk_points::bytes_per_density(n, most),
        }
    }
}

/// Wall time of [`Exchange`]: at fixed orbitals in `passes` over the atoms, and for `builds` densities of a response in
/// iterations and `solved` of the solution, whose products are made if `together`.
pub(crate) fn exchange_time(
    [molecule, basis]: [&Shape; 2],
    grids: &ExchangeGridShape,
    channels: usize,
    passes: usize,
    [builds, solved]: [f64; 2],
    together: bool,
    ctx: &PlanCtx,
) -> Option<f64> {
    let (n, natm) = (grids.nbf as f64, grids.natm as f64);
    let build = |points: usize| jk_snk::exchange_time(points as f64, n, natm, grids.screened_pair_work);
    let [second, pass, coordinate] = FUSED;
    let fixed = build(grids.points[1]) * (second + pass * (passes as f64 - 1.0) + coordinate * 3.0 * near(natm));
    let (last, setup) = if grids.points[0] == grids.points[1] {
        (0.0, 0.0)
    } else {
        let ([_, points], _) = expected_points(ctx.accuracy(), false, molecule, basis)?;
        (BLOCK[together as usize] * build(points), grid_time(points, n, natm))
    };
    let response = builds * BLOCK[0] * build(grids.points[0]) + solved * last;
    Some(crate::par::wall_time(channels as f64 * (fixed + response) + setup, ctx.cores(), EFFICIENCY))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passes_shrink_with_memory_and_vanish_when_nothing_fits() {
        let z = Sizes {
            n: 200,
            naux: 800,
            nmo: 200,
            nocc: 20,
            channels: 1,
            natm: 20,
            cores: 4,
            pairs: 0,
            batch: 1 << 24,
            block: false,
        };
        let ample = layout(z, 0, 1 << 34).unwrap();
        assert_eq!((ample.atoms, ample.coordinates), (20, 60));
        let least = (1..200).map(|i| i * 10_000_000).find(|&m| layout(z, 0, m).is_some()).unwrap();
        let small = layout(z, 0, least).unwrap();
        assert!(small.atoms < 20 && small.memory_bytes <= least, "{small:?}");
        assert!(small.memory_bytes < ample.memory_bytes);
    }
}
