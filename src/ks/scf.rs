//! The SCFs of functionals without exact exchange. They are the iteration of `hf/scf.rs`; what is planned here is how J
//! and the functional are built in it, each by the algorithm that is the fastest for it.

use std::sync::Arc;

use faer::Mat;

use super::KohnSham;
use super::coarse::{MORE, fine_builds};
use super::coulomb;
use super::integrals::{Costs, fitted};
use super::xc::{responses, with_functional};
use crate::hf::determinant::{Jk, Jks, Known, Surroundings, each};
use crate::hf::linalg::{dot, eigh, max_abs};
use crate::hf::scf::{Analysis, First, commutator, iterate, matrices_bytes};
use crate::hf::second_order::{self, Integrals, Sizes, soft_convergence};
use crate::hf::{ScfResult, dense_time, solvent_time, split_field, split_reaction};
use crate::input::{Molecule, Reference};
use crate::planner::{
    Accuracy, Edge, EriLayout, Estimate, Kept, Kind, Model, PlanCtx, Repulsion, RunCtx, Shape, Value,
};
use crate::solvent::field::{FieldShape, ReactionField};
use crate::xc::Functional;
use crate::xc::plan::Work;

/// `ks.scf`: J from changes of the density, exact or fitted, the functional always from the whole density.
pub struct Scf;

pub(super) const INPUTS: &[Kind] = &[
    Kind::Molecule,
    Kind::Basis,
    Kind::Overlap,
    Kind::Hcore,
    Kind::Eri,
    Kind::XcGrid,
    Kind::Orthogonalizer,
    Kind::Density,
    Kind::Functional,
    Kind::ReactionField,
];

/// The same with the basis set of a fit in front.
const REFINED: &[Kind] = &[
    Kind::AuxBasis,
    Kind::Molecule,
    Kind::Basis,
    Kind::Overlap,
    Kind::Hcore,
    Kind::Eri,
    Kind::XcGrid,
    Kind::Orthogonalizer,
    Kind::Density,
    Kind::Functional,
    Kind::ReactionField,
];

pub(super) fn in_gas_phase(kinds: &'static [Kind]) -> &'static [Kind] {
    &kinds[..kinds.len() - 1]
}

pub(super) const INNER: &[Kind] = &[Kind::Coulomb, Kind::Xc];

impl Edge for Scf {
    fn id(&self) -> &'static str {
        "ks.scf"
    }

    fn inputs(&self) -> &'static [Kind] {
        in_gas_phase(INPUTS)
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        Some(INPUTS)
    }

    fn output(&self) -> Kind {
        Kind::Scf
    }

    fn takes(&self, f: &Functional) -> bool {
        f.exact_exchange == 0.0
    }

    fn inner(&self) -> &'static [Kind] {
        INNER
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let p = Problem::of(inputs)?;
        let products = (p.likely() * second_order::BUILDS as f64).round() as usize;
        let j = p.coulomb(p.iterations + products, ctx)?;
        let xc = p.potentials(p.iterations, fine_builds(ctx.accuracy()), ctx)?;
        let own = |c: usize| p.own(p.iterations, ctx.memory_bytes(), c);
        let (cores, _) = crate::par::best_cores(ctx.cores(), |c| own(c).time_s);
        let mut cost = own(cores);
        ctx.use_cores(cores);
        cost.memory_bytes += j.memory_bytes.max(xc.memory_bytes);
        cost.time_s += j.time_s + xc.time_s;
        Some((cost, p.solution(p.eri.layout.repulsion())))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let s = Setting::of(inputs, ctx);
        let first = First::of(s.guess);
        let analysis = first.analysis(Some(s.functional));
        let conv = ctx.scf_gradient();
        let mut r = s.with_functional(|xc| {
            s.iterate(ctx, xc, &first, conv, Integrals::Exact, analysis, |ctx, d| s.coulomb(ctx, d))
        })?;
        let Shape::Eri(shape) = s.eri.shape() else { unreachable!() };
        r.model.repulsion = shape.layout.repulsion();
        Ok(Value::Scf(Box::new(r)))
    }
}

/// `ks.scf.df_refined`: the solution with exact J by way of that with fitted J. J is linear in the density and the fit
/// is good to a few parts in a thousand, so of the exact J at the fitted solution on, fitted J of the change is enough:
/// the energy has only an error of second order in it (`Determinant::energy`). An exact build at the end, of that small
/// change, tells whether it was, or starts the next round,
/// for which it corrects the fit ([`Missed`]).
pub struct DfRefined;

/// The first solution, with fitted J alone, is converged to this commutator: it is off by the error of the fit anyway.
const FIRST: f64 = 1e-5;
/// Exact builds to expect, and iterations with fitted J after the first solution. (Small molecules of `tests/ks`: 2 and
/// 3 to 6; at spectroscopic accuracy 3 and 6 to 9.)
fn expected_rounds(accuracy: Accuracy) -> [usize; 2] {
    if accuracy == Accuracy::Spectroscopic { [3, 8] } else { [2, 4] }
}

/// The solution is accepted if the fit of the last change adds this share of the threshold to the commutator at most.
const SHARE: f64 = 0.3;
/// Exact builds at most.
const ROUNDS: usize = 12;
/// Share of the plan's memory for three-index integrals.
const MEMORY_SHARE: f64 = 0.3;

impl Edge for DfRefined {
    fn id(&self) -> &'static str {
        "ks.scf.df_refined"
    }

    fn inputs(&self) -> &'static [Kind] {
        in_gas_phase(REFINED)
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        Some(REFINED)
    }

    fn output(&self) -> Kind {
        Kind::Scf
    }

    fn takes(&self, f: &Functional) -> bool {
        f.exact_exchange == 0.0
    }

    fn inner(&self) -> &'static [Kind] {
        INNER
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [aux, others @ ..] = inputs else { return None };
        let basis = others.get(1)?;
        let p = Problem::of(others)?;
        if p.eri.layout.repulsion() != Repulsion::Exact {
            return None;
        }
        let [exact_builds, further] = expected_rounds(ctx.accuracy());
        let iterations = p.iterations + further;
        let products = p.likely() * second_order::BUILDS as f64;
        let j = p.coulomb(exact_builds, ctx)?;
        let xc = p.potentials(iterations, fine_builds(ctx.accuracy()) + exact_builds - 2, ctx)?;
        let fit = Costs::of(basis, aux, MEMORY_SHARE * ctx.memory_bytes() as f64)?;
        // Fitted J is built on this step's cores.
        let own = |c: usize| {
            let builds = coulomb::fitted(&fit.shape, c);
            let mut own = p.own(iterations, ctx.memory_bytes(), c);
            own.time_s += fit.setup(c).time_s + (iterations as f64 + products) * builds.time_s;
            // (And what the fit misses for the change before every exact build but the first.)
            own.memory_bytes += fit.setup(c).memory_bytes + ((exact_builds - 1) * p.nbf * p.nbf * 8) as u64;
            (own, builds.memory_bytes)
        };
        let (cores, _) = crate::par::best_cores(ctx.cores(), |c| own(c).0.time_s);
        let (mut cost, build) = own(cores);
        ctx.use_cores(cores);
        cost.memory_bytes += j.memory_bytes.max(xc.memory_bytes).max(build);
        cost.time_s += j.time_s + xc.time_s;
        Some((cost, p.solution(Repulsion::Exact)))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [aux, others @ ..] = inputs else { unreachable!() };
        let s = Setting::of(others, ctx);
        let stored = (MEMORY_SHARE * ctx.memory_bytes() as f64 / 8.0) as usize;
        let t = fitted(s.basis, aux.basis(), stored, ctx);
        s.with_functional(|xc| DfRefined::refine(&s, ctx, &t, xc))
    }
}

impl DfRefined {
    /// The refinement with the fitted integrals `t`.
    fn refine(s: &Setting, ctx: &mut RunCtx, t: &crate::integrals::DfDirect, xc: KohnSham) -> Result<Value, String> {
        let mut missed = Missed::nothing();
        let approximate = |missed: &Missed, d: &Mat<f64>| missed.add_to(coulomb::build(t, d), d);
        let first = First::of(s.guess);
        let analysis = first.analysis(Some(s.functional));
        let mut conv = ctx.scf_gradient();
        let mut r = s.iterate(ctx, xc, &first, conv.max(FIRST), Integrals::Exact, analysis, |_, d| {
            Ok(approximate(&missed, d))
        })?;
        // (Whether it is a minimum is known now. A soft one has to be converged further, as in `hf/scf.rs`.)
        let soft = r.soft;
        if soft {
            conv = soft_convergence(conv);
        }
        let n = r.mo_coeff.nrows();
        let mut iterations = r.iterations;
        let mut exact = Known::nothing(n, r.channels().len());
        for round in 1..=ROUNDS {
            let d = r.densities();
            let total = d.iter().zip(&exact.d).fold(Mat::zeros(n, n), |sum, (d, d0)| sum + (d - d0));
            let j = s.coulomb(ctx, &total)?;
            if round > 1 {
                // What the fit was off by for the change of the density, in the commutator.
                let fitted = coulomb::build(t, &total);
                let off = &j - missed.add_to(fitted.clone(), &total);
                let err = d.iter().map(|d| max_abs(&commutator(&off, d, s.s, s.x))).fold(0.0, f64::max);
                ctx.progress(&format!("  exact J {round}: the fit of the change was off by {err:.1e}"));
                if err < SHARE * conv {
                    (r.soft, r.iterations) = (soft, iterations);
                    return Ok(Value::Scf(Box::new(r)));
                }
                missed.learn(&j - fitted, &total);
            }
            let mut change = Known::nothing(n, d.len()).jk;
            change.channels[0].0 = j;
            exact.advance(d, Jks { solvent: s.solvent(&total), ..change }, None);
            let known = Arc::new(exact);
            r = s.iterate(ctx, xc, &first, conv, Integrals::Changes(&known), Analysis::Skip, |_, d| {
                Ok(approximate(&missed, d))
            })?;
            iterations += r.iterations;
            exact = Arc::unwrap_or_clone(known);
        }
        Err(format!("refined SCF did not converge in {ROUNDS} exact builds"))
    }
}

/// What the fit misses of J, R = J − J_fit, as far as exact builds have told: R δ of the changes δ of the density between
/// them. Along a soft mode the energy curves less than the fit is off by; with fitted J alone every round goes the wrong
/// distance along it, and the rounds do not end (issue #66). With Σ R δᵢ (δ R δ)⁻¹ᵢⱼ (R δⱼ)ᵀ in place of R, J is exact for
/// all changes there were, and still a symmetric operator, that is the derivative of an energy. (R has no negative
/// eigenvalues, and this is never more than R.)
struct Missed {
    /// R δ, scaled to δ R δ = 1.
    parts: Vec<Mat<f64>>,
    /// δᵢ R δⱼ for j < i, and the pseudoinverse of the whole matrix.
    products: Vec<Vec<f64>>,
    inverse: Mat<f64>,
}

/// Changes whose δ R δ depends on that of others but for this share say nothing new.
const DEPENDENT: f64 = 1e-8;

impl Missed {
    fn nothing() -> Missed {
        Missed { parts: Vec::new(), products: Vec::new(), inverse: Mat::new() }
    }

    /// `part` is R `change`.
    fn learn(&mut self, part: Mat<f64>, change: &Mat<f64>) {
        let own = dot(&part, change);
        // (Nothing but rounding.)
        if own <= 0.0 {
            return;
        }
        let scale = faer::Scale(1.0 / own.sqrt());
        let change = change * scale;
        self.products.push(self.parts.iter().map(|p| dot(p, &change)).collect());
        self.parts.push(part * scale);
        let m = self.parts.len();
        let all = Mat::from_fn(m, m, |i, j| if i == j { 1.0 } else { self.products[i.max(j)][i.min(j)] });
        let (e, u) = eigh(&all);
        let kept = Mat::from_fn(m, m, |i, k| if e[k] > DEPENDENT { u[(i, k)] / e[k].sqrt() } else { 0.0 });
        self.inverse = &kept * kept.transpose();
    }

    /// `j` + R `d`, as far as it is known.
    fn add_to(&self, mut j: Mat<f64>, d: &Mat<f64>) -> Mat<f64> {
        let along = Mat::from_fn(self.parts.len(), 1, |i, _| dot(&self.parts[i], d));
        let weights = &self.inverse * along;
        for (i, part) in self.parts.iter().enumerate() {
            j += part * faer::Scale(weights[(i, 0)]);
        }
        j
    }
}

/// What an SCF is planned for.
pub(super) struct Problem<'a> {
    natm: usize,
    reference: Reference,
    pub eri: &'a crate::planner::EriShape,
    work: &'a Work,
    /// The work on the coarse grid, if there is one.
    coarse: Option<Work>,
    nmo: usize,
    nbf: usize,
    pub density: &'a Shape,
    functional: &'static Functional,
    field: Option<&'a FieldShape>,
    /// Occupied orbitals of every channel.
    pub occupied: Vec<usize>,
    /// SCF iterations to expect of a closed shell, and of this one.
    pub first: usize,
    pub iterations: usize,
}

impl<'a> Problem<'a> {
    pub fn of(inputs: &[&'a Shape]) -> Option<Problem<'a>> {
        let (inputs, field, functional) = split_field(inputs);
        let [
            Shape::Molecule { natm, nelec, reference, .. },
            _,
            _,
            _,
            Shape::Eri(eri),
            Shape::XcGrid(work, coarse),
            Shape::Orthogonalizer { nbf, nmo },
            density @ Shape::Density { nocc, scf_iterations, .. },
        ] = inputs
        else {
            return None;
        };
        // Open shells take about half as many iterations again.
        let open = *reference != Reference::Restricted;
        let more = if coarse.is_some() { MORE } else { 0 };
        Some(Problem {
            natm: *natm,
            reference: *reference,
            eri,
            work,
            coarse: *coarse,
            nmo: *nmo,
            nbf: *nbf,
            density,
            functional: functional?,
            field,
            occupied: if open { vec![*nocc, nelec - nocc] } else { vec![*nocc] },
            first: scf_iterations + more,
            iterations: if open { scf_iterations * 3 / 2 } else { *scf_iterations } + more,
        })
    }

    /// How likely the stability is analysed: of open shells always, of closed ones where the gap is small.
    pub fn likely(&self) -> f64 {
        if self.occupied.len() > 1 { 1.0 } else { second_order::likelihood(self.natm, self.functional.exact_exchange) }
    }

    /// So many builds of J, the first for a whole density and the others for its changes.
    pub fn coulomb(&self, builds: usize, ctx: &mut PlanCtx) -> Option<Estimate> {
        let given = [(Kind::Eri, Shape::Eri(self.eri.clone())), (Kind::Density, self.density.clone())];
        let mut cost = ctx.subplan(Kind::Coulomb, &given, builds)?;
        // (Fitted J takes the same time for every density.)
        if self.eri.layout == EriLayout::Hermite {
            cost.time_s *= (1.0 + CHANGE * (builds - 1) as f64) / builds as f64;
        }
        Some(cost)
    }

    /// So many evaluations of the functional, and of these `fine` on the fine grid if there is a coarse one.
    pub fn potentials(&self, builds: usize, fine: usize, ctx: &mut PlanCtx) -> Option<Estimate> {
        // (Times are linear in the work. The two ask for both grids at the same density.)
        let builds = if self.coarse.is_some() { builds + fine } else { builds };
        let fine = fine as f64 / builds as f64;
        let work = self.coarse.map_or(*self.work, |c| self.work.mean(&c, fine));
        let electrons = Shape::Electrons { nbf: self.nbf, occupied: self.occupied.clone(), builds, together: 1 };
        let given = [
            (Kind::Functional, Shape::Functional(self.functional)),
            (Kind::XcGrid, Shape::XcGrid(work, None)),
            (Kind::Electrons, electrons),
        ];
        ctx.subplan(Kind::Xc, &given, builds)
    }

    /// All but J and the functional's potentials: dense linear algebra, the solvent, and what the functional does in the
    /// stability analysis. `memory`: that of the plan.
    pub fn own(&self, iterations: usize, memory: u64, cores: usize) -> Estimate {
        let (likely, channels) = (self.likely(), self.occupied.len());
        let analysis = self.analysis(memory, cores);
        let sizes = Sizes { nbf: self.nbf, nmo: self.nmo, nocc: self.occupied[0], channels };
        Estimate {
            time_s: iterations as f64 * dense_time(self.nbf, cores)
                + solvent_time(self.field, iterations as f64, likely, cores)
                + likely * analysis.time_s,
            memory_bytes: matrices_bytes(self.nbf, channels)
                + sizes.vectors_bytes()
                + analysis.memory_bytes
                + cores as u64 * 2_000_000,
            disk_bytes: 0,
        }
    }

    /// What the functional does in a stability analysis.
    pub fn analysis(&self, memory: u64, cores: usize) -> Estimate {
        let products = [second_order::BUILDS, TOGETHER];
        responses(self.work, self.functional, self.nbf, &self.occupied, products, memory, cores)
    }

    pub fn solution(&self, repulsion: Repulsion) -> Shape {
        Shape::Scf {
            nbf: self.nbf,
            nmo: self.nmo,
            nocc: self.occupied[0],
            model: Model { functional: Some(self.functional), repulsion },
            reference: self.reference,
            kept: Kept::Nothing,
            field: self.field.copied(),
        }
    }
}

/// Time of exact J for the change of the density in an iteration, relative to that for the density.
const CHANGE: f64 = 0.65;

/// Products of the stability analysis in a pass over the grid.
const TOGETHER: usize = 3;

/// What an SCF is run for.
pub(super) struct Setting<'a> {
    pub mol: &'a Molecule,
    pub basis: &'a crate::integrals::Basis,
    pub s: &'a Mat<f64>,
    pub h: &'a Mat<f64>,
    pub eri: &'a Value,
    pub grid: &'a Value,
    pub x: &'a Mat<f64>,
    pub guess: &'a Value,
    pub functional: &'static Functional,
    pub field: Option<&'a Arc<ReactionField>>,
    memory: u64,
}

impl<'a> Setting<'a> {
    pub fn of(inputs: &[&'a Value], ctx: &mut RunCtx) -> Setting<'a> {
        let (inputs, field, functional) = split_reaction(inputs);
        let [mol, basis, s, h, eri, grid, x, guess] = inputs else { unreachable!() };
        let (x, functional) = (x.mat(), functional.expect("a functional"));
        if x.ncols() < x.nrows() {
            ctx.warn(&format!("removed {} near-linearly dependent functions", x.nrows() - x.ncols()));
        }
        Setting {
            mol: mol.molecule(),
            basis: basis.basis(),
            s: s.mat(),
            h: h.mat(),
            eri,
            grid,
            x,
            guess,
            functional,
            field,
            memory: ctx.memory_bytes(),
        }
    }

    /// `run` with the functional.
    pub fn with_functional<T>(&self, run: impl FnOnce(KohnSham) -> T) -> T {
        with_functional(self.functional, self.grid, self.memory, run)
    }

    /// J of `d` by the planned algorithm.
    pub fn coulomb(&self, ctx: &mut RunCtx, d: &Mat<f64>) -> Result<Mat<f64>, String> {
        match ctx.run_sub(Kind::Coulomb, &[(Kind::Eri, self.eri), (Kind::Density, &Value::Mat(d.clone()))])? {
            Value::Mat(j) => Ok(j),
            _ => unreachable!(),
        }
    }

    /// The part of the solvent in the potential of the density `d` of all electrons.
    fn solvent(&self, d: &Mat<f64>) -> Option<Mat<f64>> {
        self.field.map(|f| f.response(&[d], crate::solvent::Speed::Static).remove(0))
    }

    fn iterate(
        &self,
        ctx: &mut RunCtx,
        xc: KohnSham,
        first: &First,
        conv: f64,
        ints: Integrals,
        analysis: Analysis,
        j: impl Fn(&mut RunCtx, &Mat<f64>) -> Result<Mat<f64>, String>,
    ) -> Result<ScfResult, String> {
        // (The first change from a known density is none.)
        let jk = each(|ctx, d| -> Result<Jk, String> {
            let none = d.col_iter().all(|c| c.iter().all(|x| *x == 0.0));
            Ok((if none { d.clone() } else { j(ctx, d)? }, None))
        });
        let around = Surroundings::new(self.h, self.field, Some(xc));
        iterate(ctx, self.mol, self.basis, self.s, &around, self.x, first, conv, ints, analysis, jk)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What is missed is exact for every change learned and their sums, symmetric for all, and never more than the whole.
    #[test]
    fn what_the_fit_misses_is_exact_for_the_changes_learned() {
        let n = 5;
        // A symmetric operator on matrices without negative eigenvalues: R d = A d A.
        let a = Mat::from_fn(n, n, |i, j| 1.0 / (1 + i + j) as f64);
        let r = |d: &Mat<f64>| &a * d * &a;
        let change = |k: usize| Mat::from_fn(n, n, |i, j| ((1 + k) as f64 * (i + j) as f64 + (i * j) as f64).sin());
        let mut missed = Missed::nothing();
        let of = |missed: &Missed, d: &Mat<f64>| missed.add_to(Mat::zeros(n, n), d);
        assert_eq!(max_abs(&of(&missed, &change(0))), 0.0);
        // (Changes get small, and one says nothing new.)
        let changes = [change(0), change(1) * faer::Scale(1e-6), change(1) * faer::Scale(2e-6)];
        changes.iter().for_each(|d| missed.learn(r(d), d));
        let sum = change(0) + change(1);
        assert!(max_abs(&(of(&missed, &sum) - r(&sum))) < 1e-9 * max_abs(&r(&sum)));
        let (x, y) = (change(2), change(3));
        assert!((dot(&x, &of(&missed, &y)) - dot(&y, &of(&missed, &x))).abs() < 1e-12);
        let (part, whole) = (dot(&x, &of(&missed, &x)), dot(&x, &r(&x)));
        assert!(0.0 < part && part < whole);
    }
}
