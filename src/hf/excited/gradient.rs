//! The gradient of an excited state, in two steps that are chosen on their own:
//!
//! | edge                     | inputs                                                   | output        |
//! |--------------------------|----------------------------------------------------------|---------------|
//! | `hf.exc.relaxed.direct`  | Followed, Molecule, Basis, Scf, Eri, ExcitedStates       | RelaxedState  |
//! | `hf.exc.relaxed.df`      | the same                                                 | RelaxedState  |
//! | `hf.exc.relaxed.jk`      | the same                                                 | RelaxedState  |
//! | `hf.exc.grad.exact`      | Molecule, Basis, Scf, RelaxedState                       | StateGradient |
//! | `hf.exc.grad.df`         | Molecule, Basis, AuxBasis, Scf, RelaxedState             | StateGradient |
//! | `hf.exc.grad.snk`        | Molecule, Basis, Scf, Eri, RelaxedState                  | StateGradient |
//! | `hf.exc.grad.snk.fused`  | Molecule, Basis, Scf, Eri, RelaxedState                  | StateGradient |
//!
//! The first finds the state asked for (`follow.rs`) and its densities (`relaxed.rs`), from the same products as the
//! states: one pass over the exact integrals, products with kept fitted integrals, or any J/K build. The second
//! contracts them with derivative integrals, as the ground state's gradients (`../grad.rs`) do. In a solvent both have its
//! part from the same lines whatever the integrals (`solvent.rs`), with the states of [`Speed::Static`]: energy, response
//! and gradient have to belong to one surface.

use faer::{Mat, Scale};

use super::follow::{Chosen, Reference};
use super::iterative::{Space, fitted, inner_jk, single};
use super::relaxed::{Pair, Relaxed, plus_from, relax, response_spin, turns};
use super::solvent::{self, Around};
use super::{Excited, Method, Spin, davidson, model};
use crate::hf::df_derivs::Fitting;
use crate::hf::grad::{
    self, DERIV_SCREEN, FIRST_FACTOR, SECONDS_SETUP, all_densities, cores_within, one_electron_bytes,
    with_one_electron, work_bytes,
};
use crate::hf::jk_direct::{Symmetry, jk_direct_mixed};
use crate::hf::{ScfResult, derivs, jk_snk, snk_derivs, snk_fused};
use crate::input::Reference as Orbitals;
use crate::integrals::eri_grid::FINE_BUILDS;
use crate::integrals::{SECONDS_PER_FLOP, SECONDS_PER_WORK2, SECONDS_PER_WORK3, one_deriv};
use crate::par::wall_time;
use crate::planner::{Edge, Eri, EriLayout, Estimate, Kind, Model, PlanCtx, RunCtx, Shape, Value};
use crate::prop::Property;
use crate::solvent::Speed;
use crate::solvent::field::FieldShape;

/// The densities of a state, and which one it is.
pub struct RelaxedState {
    pub relaxed: Relaxed,
    /// Of the state: the ground state's and the excitation energy.
    pub energy: f64,
    pub chosen: Chosen,
    /// To find the state again at other geometries.
    pub reference: Reference,
    pub model: Model,
}

/// The sizes for the estimates.
struct Sizes {
    nbf: f64,
    nocc: f64,
    empty: f64,
    channels: f64,
    model: Model,
    field: Option<FieldShape>,
}

impl Sizes {
    fn of(scf: &Shape) -> Option<Sizes> {
        let Shape::Scf { nbf, nmo, nocc, model, reference, field, .. } = scf else { return None };
        Some(Sizes {
            nbf: *nbf as f64,
            nocc: *nocc as f64,
            empty: (*nmo - *nocc) as f64,
            channels: if *reference == Orbitals::Restricted { 1.0 } else { 2.0 },
            model: *model,
            field: *field,
        })
    }

    /// Products of matrices over functions, the model of A and the overlaps with the old state.
    fn algebra(&self, cores: usize) -> f64 {
        let (n, size) = (self.nbf, self.modelled());
        let made = 2.0 * n * n * (n / 3.0) * (self.nocc + self.empty).min(100.0) * self.channels;
        let matrices = self.channels * (30.0 + 4.0 * ITERATIONS) * n * n * n + 25.0 * n * n * n;
        wall_time(SECONDS_PER_FLOP * (made + matrices + 25.0 * size.powi(3)), cores, 0.4) + 2e-3
    }

    /// Excitations in the model of A.
    fn modelled(&self) -> f64 {
        (self.channels * self.nocc * self.empty).min(model::SIZE as f64)
    }

    /// The matrices of a channel over functions and orbitals, with room for those being made, and the model with that
    /// for its solution.
    fn matrices(&self) -> f64 {
        self.nbf * self.nbf * (10.0 + 24.0 * self.channels) + 6.0 * self.modelled().powi(2)
    }

    fn shape(&self) -> Shape {
        let (nbf, nocc) = (self.nbf as usize, self.nocc as usize);
        Shape::RelaxedState { nbf, nocc, channels: self.channels as usize, model: self.model }
    }
}

/// Products with A + B to solve for the response of the orbitals (molecules of 10 to 20 atoms: 7 to 13).
const ITERATIONS: f64 = 10.0;

/// Where the matrices J and K come from.
#[derive(Clone, Copy, PartialEq)]
pub enum Source {
    /// One pass over the exact integrals for all of them.
    Direct,
    /// The J/K builds for kept fitted integrals, and products over orbitals for A + B (`iterative.rs`).
    Kept,
    /// The J/K builds the plan has.
    Builds,
}

pub struct RelaxedEdge(pub Source);

impl Edge for RelaxedEdge {
    fn id(&self) -> &'static str {
        match self.0 {
            Source::Direct => "hf.exc.relaxed.direct",
            Source::Kept => "hf.exc.relaxed.df",
            Source::Builds => "hf.exc.relaxed.jk",
        }
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Followed, Kind::Molecule, Kind::Basis, Kind::Scf, Kind::Eri, Kind::ExcitedStates]
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        // (The solution has the solvent.)
        Some(self.inputs())
    }

    fn output(&self) -> Kind {
        Kind::RelaxedState
    }

    fn inner(&self) -> &'static [Kind] {
        if self.0 == Source::Direct { &[] } else { &[Kind::Jk] }
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [
            _,
            _,
            Shape::Basis { screened_pair_work: w, screened_pair_functions: spf, .. },
            scf,
            eri @ Shape::Eri(e),
            _,
        ] = inputs
        else {
            return None;
        };
        let z = Sizes::of(scf)?;
        if (self.0 == Source::Direct && e.layout != EriLayout::Direct)
            || (self.0 == Source::Kept) != (e.layout == EriLayout::Df)
        {
            return None;
        }
        let bytes = 8.0 * z.matrices();
        let around = solvent::of_relaxation(z.field.as_ref(), ITERATIONS, ctx.cores());
        if self.0 == Source::Direct {
            // A pass for the first matrices, one for each product, one for the last.
            let integrals = (1.0 - e.cached_fraction) * SECONDS_PER_WORK2 * w * w / 2.0;
            // (Matrices are fast to add to only when a pass has several.)
            let pass = |matrices: f64| {
                spf * spf / 2.0
                    * (matrices * crate::hf::hess_cphf::SECONDS_PER_DIGEST).max(crate::hf::jk_direct::SECONDS_PER_VALUE)
            };
            let digest = pass(3.0 * z.channels) + (1.0 + ITERATIONS) * pass(z.channels);
            let serial = (2.0 + ITERATIONS) * integrals + digest;
            let buffers = 3.0 * z.channels * 2.0 * ctx.cores() as f64 * z.nbf * z.nbf * 8.0;
            let cost = Estimate {
                time_s: z.algebra(ctx.cores()) + wall_time(serial, ctx.cores(), grad::EFFICIENCY) + around.time_s,
                // (The solvent's part is made when the buffers are gone.)
                memory_bytes: bytes as u64 + (buffers as u64).max(around.bytes),
                disk_bytes: 0,
            };
            return Some((cost, z.shape()));
        }
        // Three even matrices and an odd one. Fitted, an even one is the difference of two densities, and an odd one
        // takes the time of two.
        let is_fitted = matches!(e.layout, EriLayout::Df | EriLayout::DfDirect);
        let products = if self.0 == Source::Kept { 0.0 } else { ITERATIONS };
        let builds = z.channels * (4.0 + products) * if is_fitted { 2.0 } else { 1.0 };
        let nocc = z.nocc as usize;
        // (On grids all are made on the fine one.)
        let iterations = FINE_BUILDS;
        let density = Shape::Density { nbf: e.nbf, nocc, rank: 3 * nocc, scf_iterations: iterations.max(4) };
        let density = match (density, is_fitted) {
            (Shape::Density { nbf, nocc, rank, .. }, false) => {
                Shape::Density { nbf, nocc, rank, scf_iterations: iterations }
            }
            (d, true) => d,
            _ => unreachable!("a density"),
        };
        let jk =
            ctx.subplan(Kind::Jk, &[(Kind::Eri, (*eri).clone()), (Kind::Density, density)], builds.round() as usize)?;
        let mut time_s = z.algebra(ctx.cores()) + around.time_s;
        let mut own_bytes = bytes;
        if self.0 == Source::Kept {
            let (n, no, nv) = (z.nbf, z.nocc, z.empty);
            let part = if single(ctx.accuracy()) { 0.5 } else { 1.0 };
            let each = 4.0 * (n * n * no + n * nv * no) + 6.0 * nv * no * no;
            let read = match (e.disk_values, ctx.disk_speed()) {
                (0, _) => 0.0,
                (_, None) => return None,
                (values, Some(speed)) => values as f64 * 8.0 * speed.read_s_per_byte,
            };
            let serial = SECONDS_PER_FLOP * part * e.aux as f64 * z.channels * ITERATIONS * each;
            time_s += wall_time(serial, ctx.cores(), super::iterative::EFFICIENCY_FITTED).max(ITERATIONS * read);
            own_bytes += 8.0 * ctx.cores() as f64 * (n * n + z.channels * (4.0 * n * no + 4.0 * nv * no));
            own_bytes += if e.disk_values > 0 { 2.0 * crate::integrals::eri_df::PIECE_BYTES as f64 } else { 0.0 };
        }
        let own =
            Estimate { time_s, memory_bytes: jk.memory_bytes.max(around.bytes) + own_bytes as u64, disk_bytes: 0 };
        Some((jk.then(own), z.shape()))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [Value::Followed(followed), mol, basis, Value::Scf(r), eri, Value::Property(Property::Excited(found), _)] =
            inputs
        else {
            unreachable!()
        };
        r.without_functional()?;
        let start = std::time::Instant::now();
        let (mol, basis) = (mol.molecule(), basis.basis());
        if r.solvent.is_some() && found.speed != Speed::Static {
            return Err(
                "the gradient of an excited state is that in equilibrium with the solvent: its states have to be, too"
                    .into(),
            );
        }
        let around = Around::at_rest(r);
        let around = around.as_ref();
        let chosen = followed.choose(basis, r, found)?;
        let space = Space::of(r);
        let energies: Vec<&[f64]> =
            std::iter::once(&r.mo_energy[..]).chain(r.beta.as_ref().map(|b| &b.0[..])).collect();
        let spin = response_spin(&chosen.state);
        let solved = model::Model::new(mol, basis, &space)?.solve(spin);
        let tol = davidson::residual(ctx.accuracy());
        let turns = turns(&space, mol, basis);
        let state = &chosen.state;
        let mut products = 0;
        let relaxed = match (self.0, eri) {
            (Source::Direct, Value::Eri(Eri::Direct(eri))) => {
                let threshold = ctx.accuracy().integral_threshold();
                let build = |pairs: &[Pair]| {
                    let of = |(u, v, symmetry): &Pair| {
                        let d = u * v.transpose();
                        let sign = if *symmetry == Symmetry::Even { 1.0 } else { -1.0 };
                        (&d + d.transpose() * Scale(sign), *symmetry)
                    };
                    let ds: Vec<_> = pairs.iter().map(of).collect();
                    let refs: Vec<_> = ds.iter().map(|(d, s)| (d, *s)).collect();
                    Ok(jk_direct_mixed(eri, &refs, threshold))
                };
                let mut plus = |b: &Mat<f64>| {
                    products += 1;
                    plus_from(&space, spin, b, &mut { build })
                };
                relax(&space, &energies, state, &solved, tol, around, &turns, &mut { build }, &mut plus)?
            }
            (Source::Kept, Value::Eri(Eri::Df(t))) => {
                let low = single(ctx.accuracy());
                let mut plus = |b: &Mat<f64>| {
                    products += 1;
                    let [plus, _] = if low {
                        fitted::<f32>(t, None, &space, Method::Tdhf, spin, b)?
                    } else {
                        fitted::<f64>(t, None, &space, Method::Tdhf, spin, b)?
                    };
                    Ok(plus)
                };
                let mut build = |pairs: &[Pair]| inner_all(ctx, eri, pairs);
                relax(&space, &energies, state, &solved, tol, around, &turns, &mut build, &mut plus)?
            }
            (Source::Builds, _) => {
                let ctx = std::cell::RefCell::new(&mut *ctx);
                let build = |pairs: &[Pair]| inner_all(&mut ctx.borrow_mut(), eri, pairs);
                let mut plus = |b: &Mat<f64>| {
                    products += 1;
                    plus_from(&space, spin, b, &mut { build })
                };
                relax(&space, &energies, state, &solved, tol, around, &turns, &mut { build }, &mut plus)?
            }
            _ => unreachable!("not estimated"),
        };
        let seconds = start.elapsed().as_secs_f64();
        ctx.progress(&format!("  state {}: densities from {products} products {seconds:.2} s", chosen.number));
        let reference = Reference::new(basis, r, &chosen.state);
        let energy = r.energy + chosen.state.energy;
        Ok(Value::RelaxedState(Box::new(RelaxedState { relaxed, energy, chosen, reference, model: r.model })))
    }
}

/// J and K of pairs from the inner plan, one after the other; on grids the fine one, that of the energy.
fn inner_all(ctx: &mut RunCtx, eri: &Value, pairs: &[Pair]) -> Result<Vec<(Mat<f64>, Mat<f64>)>, String> {
    pairs.iter().map(|(u, v, symmetry)| inner_jk(ctx, eri, u, v, *symmetry, true)).collect()
}

/// Which derivative integrals the densities are contracted with.
#[derive(Clone, Copy, PartialEq)]
pub enum Integrals {
    Exact,
    Fitted,
    Seminumerical { fused: bool },
}

pub struct StateGradient(pub Integrals);

/// Time of the contraction with four-index derivatives relative to the ground state's, whose Γ has two terms.
const FORMS: f64 = 1.1;

impl Edge for StateGradient {
    fn id(&self) -> &'static str {
        match self.0 {
            Integrals::Exact => "hf.exc.grad.exact",
            Integrals::Fitted => "hf.exc.grad.df",
            Integrals::Seminumerical { fused: false } => "hf.exc.grad.snk",
            Integrals::Seminumerical { fused: true } => "hf.exc.grad.snk.fused",
        }
    }

    fn inputs(&self) -> &'static [Kind] {
        match self.0 {
            Integrals::Exact => &[Kind::Molecule, Kind::Basis, Kind::Scf, Kind::RelaxedState],
            Integrals::Fitted => &[Kind::Molecule, Kind::Basis, Kind::Scf, Kind::RelaxedState, Kind::AuxBasis],
            Integrals::Seminumerical { .. } => &[Kind::Molecule, Kind::Basis, Kind::Scf, Kind::RelaxedState, Kind::Eri],
        }
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        // (The solution has the solvent.)
        Some(self.inputs())
    }

    fn output(&self) -> Kind {
        Kind::StateGradient
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [
            Shape::Molecule { natm, .. },
            Shape::Basis { nbf, lmax, screened_pair_work: w, .. },
            Shape::Scf { field, .. },
            Shape::RelaxedState { nocc, channels, .. },
            ..,
        ] = inputs
        else {
            return None;
        };
        let (n, no, ch) = (*nbf as f64, *nocc as f64, *channels as f64);
        let one = one_electron_bytes(*natm, *nbf);
        let (model, cores, time_s, memory_bytes) = match (self.0, inputs.get(4)) {
            (Integrals::Exact, _) => {
                let serial = FORMS * FIRST_FACTOR * SECONDS_PER_WORK2 * w * w / 2.0;
                // The forms, row by row too.
                let forms = (2.0 * (3.0 + 4.0 * ch) * n * n * 8.0) as u64;
                let (cores, bytes) = cores_within(ctx, |c| one + forms + work_bytes(*lmax, 1, c));
                (Model::HF_EXACT, cores, wall_time(serial, cores, grad::EFFICIENCY), bytes)
            }
            (Integrals::Fitted, Some(Shape::Basis { nbf: naux, work: aux_work, .. })) => {
                let na = *naux as f64;
                let ints = (FIRST_FACTOR + 1.0) * SECONDS_PER_WORK3 * w * aux_work;
                // Per auxiliary function (P|μν) L and Γ3, and the metric's solution and Γ2 over six blocks.
                let blocks = 6.0 * ch * no * no;
                let flops = ch * na * (14.0 * n * n * no + 10.0 * n * no * no) + 4.0 * na * na * blocks;
                let arrays = (8.0 * (2.0 * na * blocks + 2.0 * na * na + 7.0 * n * n)) as u64;
                let (cores, bytes) = cores_within(ctx, |c| arrays + one + (c * 20 * nbf * nbf * 8) as u64);
                (
                    Model::HF_FITTED,
                    cores,
                    wall_time(ints + SECONDS_PER_FLOP * flops, cores, grad::EFFICIENCY_FITTED),
                    bytes,
                )
            }
            (Integrals::Seminumerical { fused }, Some(Shape::Eri(e))) => {
                if e.layout != EriLayout::DfGrid {
                    return None;
                }
                let factor = if fused { grad::FIRST_FACTOR_FUSED } else { grad::FIRST_FACTOR_GRID };
                let forms = 4 * channels;
                let k = factor * forms as f64 * jk_snk::exchange_time(e.points[1] as f64, n, *natm as f64, *w);
                let j = (FIRST_FACTOR + 1.0) * SECONDS_PER_WORK3 * w * e.aux_work;
                let n2 = (nbf * nbf * 8) as u64;
                let fixed =
                    one + (12 + 6 * forms) as u64 * n2 + (e.aux * e.aux * 8) as u64 + snk_derivs::pair_bytes(*w, 1);
                let batch = snk_derivs::batch_bytes(*nbf, *natm, 1, 1);
                let (cores, bytes) = cores_within(ctx, |c| fixed + c as u64 * (9 * n2).max(forms as u64 * n2 + batch));
                let time = wall_time(j, cores, grad::EFFICIENCY_FITTED) + wall_time(k, cores, grad::EFFICIENCY_GRID);
                (Model::HF_SEMINUMERICAL, cores, time, bytes)
            }
            _ => return None,
        };
        // (The solvent's part is made first, and its work space gone after that.)
        let (around, bytes) = solvent::of_gradient(field.as_ref(), cores);
        let time_s = SECONDS_SETUP[0] + time_s + around;
        let cost = Estimate { time_s, memory_bytes: memory_bytes.max(bytes), disk_bytes: 0 };
        Some((cost, Shape::Gradient { natm: *natm, model }))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, Value::Scf(r), Value::RelaxedState(state), ..] = inputs else { unreachable!() };
        r.without_functional()?;
        let (mol, basis, natm) = (mol.molecule(), basis.basis(), mol.molecule().natm());
        let threshold = ctx.accuracy().integral_threshold();
        let relaxed = &state.relaxed;
        let mut extra = None;
        let around = solvent::gradient(r, relaxed);
        let mut two = match (self.0, inputs.get(4)) {
            (Integrals::Exact, _) => {
                let forms = relaxed.forms();
                derivs::eri_gradient_of_forms(basis, &forms.coulomb, &forms.exchange, natm, DERIV_SCREEN * threshold)
            }
            (Integrals::Fitted, Some(aux)) => {
                Fitting::new(basis, aux.basis(), threshold).excited_gradient(relaxed, natm, DERIV_SCREEN * threshold)
            }
            (Integrals::Seminumerical { fused }, Some(Value::Eri(Eri::DfGrid(t)))) => {
                let forms = relaxed.forms();
                let coulomb: Vec<(&Mat<f64>, f64)> = forms.coulomb.iter().map(|(a, f)| (a, *f)).collect();
                let c = crate::integrals::fit_densities(&t.df, &coulomb.iter().map(|f| f.0).collect::<Vec<_>>());
                let mut two = t.df.coulomb_gradient_of_forms(&c, &coulomb, natm, DERIV_SCREEN * threshold);
                let threshold = jk_snk::threshold(ctx.accuracy());
                let k = if fused {
                    let forms = relaxed.exchange_factors();
                    snk_fused::Exchange::new(&t.k, threshold).gradient_of_forms(&forms, natm)
                } else {
                    // (Its energy is −½ Σ f X.)
                    let forms: Vec<(Mat<f64>, f64)> = forms.exchange.into_iter().map(|(b, f)| (b, -2.0 * f)).collect();
                    snk_derivs::Exchange::new(&t.k, threshold).gradient_of_forms(&forms, 1.0, natm)
                };
                crate::par::add_into(&mut two, &k.gradient);
                extra = Some(k.energy_weighted);
                two
            }
            _ => unreachable!("not estimated"),
        };
        crate::par::add_into(&mut two, &around);
        let (d, w, _) = all_densities(r);
        let d = relaxed.channels.iter().fold(d, |d, c| d + &c.difference);
        let mut w = w + &relaxed.energy_weighted;
        if let Some(extra) = extra {
            w += extra;
        }
        let (s1, h1) = one_deriv::first(mol, basis);
        let gradient = with_one_electron(mol, &d, &w, &s1, &h1, &two);
        Ok(Value::Gradient { energy: state.energy, gradient, model: state.model })
    }
}

/// The state of `reference` among those `found` on the solution `r` at another geometry.
pub fn find_again(
    reference: &Reference,
    basis: &crate::integrals::Basis,
    r: &ScfResult,
    found: &Excited,
) -> Result<Chosen, String> {
    super::follow::Followed::From(Box::new(reference.clone())).choose(basis, r, found)
}

/// How the output names a state's spin.
pub fn spin_name(spin: Spin) -> &'static str {
    match spin {
        Spin::Singlet => "singlet ",
        Spin::Triplet => "triplet ",
        Spin::Mixed => "",
    }
}
