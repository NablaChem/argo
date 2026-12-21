//! Closed-shell restricted Hartree-Fock.
//!
//! Hartree-Fock is a set of edges in the planner graph (see `src/planner/intent.md`). This file
//! lists them and contains the core algorithm, the SCF iteration. Every other routine is an edge in
//! its own file:
//!
//! | edge                 | inputs                                        | output          | file               |
//! |----------------------|-----------------------------------------------|-----------------|--------------------|
//! | `hf.orth.canonical`  | Overlap                                       | Orthogonalizer  | `orthogonalize.rs` |
//! | `hf.guess.core`      | Molecule, Hcore, Orthogonalizer               | Density         | `guess_core.rs`    |
//! | `hf.guess.sad`       | Molecule, Basis, Orthogonalizer               | Density         | `guess_sad.rs`     |
//! | `hf.jk.s8`           | Eri, Density                                  | Jk              | `jk_s8.rs`         |
//! | `hf.jk.direct`       | Eri, Density                                  | Jk              | `jk_direct.rs`     |
//! | `hf.jk.df`           | Eri, Density                                  | Jk              | `jk_df.rs`         |
//! | `hf.scf`             | Molecule, Overlap, Hcore, Eri, Orthogonalizer, Density | Scf    | this file          |
//! | `hf.scf.df_refined`  | Molecule, Basis, AuxBasis, Overlap, Hcore, Eri, Orthogonalizer | Scf | `scf_df_refined.rs` |
//! | `hf.grad.exact`      | Molecule, Basis, Scf                          | Gradient        | `grad.rs`          |
//! | `hf.hess.exact`      | Molecule, Basis, Scf                          | Hessian         | `grad.rs`          |
//! | `hf.grad.df`         | Molecule, Basis, AuxBasis, Scf                | Gradient        | `grad.rs`          |
//! | `hf.hess.df`         | Molecule, Basis, AuxBasis, Scf                | Hessian         | `grad.rs`          |
//! | `hf.hess.exact.cphf` | Molecule, Basis, Scf, Eri                     | Hessian         | `hess_cphf.rs`     |
//! | `hf.hess.df.cphf`    | Molecule, Basis, AuxBasis, Scf, Eri           | Hessian         | `hess_cphf.rs`     |
//!
//! `hf.scf` is a composite edge: its J/K builds are a sub-problem (Eri + Density → Jk) that the
//! planner solves with whichever J/K edge is cheapest for the given integral shape, so screening or
//! a different integral layout upstream changes the J/K choice inside the loop.
//!
//! To add an algorithm from a paper: write a new file with a type that implements `Edge`, declare
//! the module below and add it to [`edges`].

#[cfg(test)]
mod deriv_tests;
mod derivs;
mod df_derivs;
mod diis;
mod grad;
mod guess_core;
mod guess_sad;
mod hess_cphf;
mod jk_df;
mod jk_df_direct;
mod jk_direct;
mod jk_s8;
mod linalg;
mod mo_ints;
mod open_response;
mod open_shell;
mod orthogonalize;
#[cfg(test)]
mod reference_tests;
mod response;
mod scf_df_refined;
mod second_order;
#[cfg(test)]
mod tests;

use faer::{Mat, Scale};

use crate::input::{Molecule, Reference};
use crate::planner::{Edge, Eri, Estimate, Kind, Model, PlanCtx, RunCtx, Shape, Value};
use diis::Diis;
use linalg::{dot, max_abs};

/// Every edge that can take part in Hartree-Fock. The planner decides which are used.
pub fn edges() -> Vec<Box<dyn Edge>> {
    vec![
        Box::new(orthogonalize::Canonical),
        Box::new(guess_core::CoreGuess),
        Box::new(guess_sad::SadGuess),
        Box::new(jk_s8::S8Packed),
        Box::new(jk_direct::JkDirect),
        Box::new(jk_df::JkDf),
        Box::new(jk_df_direct::JkDfDirect),
        Box::new(Scf),
        Box::new(scf_df_refined::DfRefined),
        Box::new(grad::GradExact),
        Box::new(grad::HessExact),
        Box::new(grad::GradDf),
        Box::new(grad::HessDf),
        Box::new(hess_cphf::HessExactCphf),
        Box::new(hess_cphf::HessDfCphf),
    ]
}

/// Converged SCF solution.
#[derive(Clone, Debug)]
pub struct ScfResult {
    pub energy: f64,
    pub e_one: f64,
    pub e_two: f64,
    pub enuc: f64,
    /// Orbital energies (ascending) and orbitals (columns): of the α electrons for UHF; for ROHF
    /// the eigenvalues of Roothaan's effective Fock matrix (see `open_shell.rs`).
    pub mo_energy: Vec<f64>,
    pub mo_coeff: Mat<f64>,
    /// UHF: orbital energies and orbitals of the β electrons.
    pub beta: Option<(Vec<f64>, Mat<f64>)>,
    pub iterations: usize,
    /// Occupied orbitals: doubly occupied ones of a closed shell, those of the α electrons in an
    /// open shell.
    pub nocc: usize,
    pub nalpha: usize,
    pub nbeta: usize,
    pub reference: Reference,
    /// Open shells: the Fock matrices of the α and β electrons (AO basis) at the solution.
    pub focks: Option<[Mat<f64>; 2]>,
    /// ⟨S²⟩ of the determinant.
    pub s2: f64,
    /// A soft minimum: the stability analysis found an eigenvalue of the orbital Hessian near zero
    /// (`second_order::SOFT`; a zero mode of broken symmetry), so response equations are singular
    /// or nearly so along it.
    pub soft: bool,
    /// The energy this solution belongs to.
    pub model: crate::planner::Model,
}

impl ScfResult {
    /// Orbitals and occupied count of the electrons of spin `s` (0: α, 1: β). Restricted
    /// references share their orbitals between the spins.
    pub fn spin(&self, s: usize) -> (&Mat<f64>, usize) {
        match (s, &self.beta) {
            (0, _) => (&self.mo_coeff, self.nalpha),
            (_, Some((_, c))) => (c, self.nbeta),
            (_, None) => (&self.mo_coeff, self.nbeta),
        }
    }

    /// A closed-shell solution: no β orbitals or spin Fock matrices of its own.
    #[allow(clippy::too_many_arguments)]
    fn closed(
        energy: f64,
        e_one: f64,
        e_two: f64,
        enuc: f64,
        mo_energy: Vec<f64>,
        mo_coeff: Mat<f64>,
        iterations: usize,
        nocc: usize,
    ) -> ScfResult {
        ScfResult {
            energy,
            e_one,
            e_two,
            enuc,
            mo_energy,
            mo_coeff,
            beta: None,
            iterations,
            nocc,
            nalpha: nocc,
            nbeta: nocc,
            reference: Reference::Restricted,
            focks: None,
            s2: 0.0,
            soft: false,
            model: Model::Exact,
        }
    }
}

pub(crate) const MAX_ITER: usize = 128;
/// Stability analyses of converged solutions at most (each unstable one is left and the SCF goes
/// on; the last one found is kept). Ozone's cation (ROHF) leaves three saddle points before its
/// minimum.
pub(crate) const MAX_STABILITY_CHECKS: usize = 8;
/// J and K are built from the density change since the previous iteration (they are linear in
/// the density), which lets integral screening tighten as the SCF converges; every REBUILD
/// iterations they are rebuilt from the full density to stop screening errors accumulating.
pub(crate) const REBUILD: usize = 8;
const DIIS_SPACE: usize = 8;

/// J and K may be built with an error of this share of the previous iteration's commutator.
const TOLERANCE_SHARE: f64 = 0.01;

/// Dense linear algebra per iteration (Fock, commutator, DIIS, diagonalization): seconds per n³.
/// Rough; to be calibrated.
pub(crate) const SECONDS_PER_N3: f64 = 1.0e-9;

/// Wall time of the dense linear algebra of one iteration on `cores`. faer splits it evenly over
/// the cores, and every further core costs synchronization: measured, the best is one core below
/// n ≈ 60 and the performance cores above (Apple M4, n = 30 to 1000).
pub(crate) fn dense_time(n: usize, cores: usize) -> f64 {
    let n = n as f64;
    let capacity = crate::machine::capacity_evenly_split(cores);
    SECONDS_PER_N3 * n.powi(3) / (1.0 + 0.7 * (capacity - 1.0)) + (cores - 1) as f64 * (5e-5 + 1e-9 * n * n)
}

/// The SCF iteration: DIIS on the orthogonalized commutator Xᵀ(FDS − SDF)X, incremental J/K.
///
/// Converged when the largest commutator element is below the orbital-gradient threshold of the
/// accuracy level. The energy error is quadratic in this error, so there is no separate energy
/// criterion.
pub struct Scf;

impl Edge for Scf {
    fn id(&self) -> &'static str {
        "hf.scf"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Overlap, Kind::Hcore, Kind::Eri, Kind::Orthogonalizer, Kind::Density]
    }

    fn output(&self) -> Kind {
        Kind::Scf
    }

    fn inner(&self) -> &'static [Kind] {
        &[Kind::Jk]
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [Shape::Molecule { reference, .. }, _, _, Shape::Eri(eri), Shape::Orthogonalizer { nbf, nmo }, density] =
            inputs
        else {
            return None;
        };
        let Shape::Density { nocc, scf_iterations, .. } = **density else { return None };
        // Open shells: J and K of the α and of the β density in every iteration.
        // Open shells also get a stability analysis (see `second_order.rs`).
        let (spins, stability) = if *reference == Reference::Restricted { (1, 0) } else { (2, second_order::BUILDS) };
        let jk = ctx.subplan(
            Kind::Jk,
            &[(Kind::Eri, Shape::Eri(eri.clone())), (Kind::Density, (*density).clone())],
            spins * (scf_iterations + stability),
        )?;
        let n = *nbf as f64;
        let (cores, time) = crate::par::best_cores(ctx.cores(), |c| scf_iterations as f64 * dense_time(*nbf, c));
        ctx.use_cores(cores);
        // UHF's stability analysis keeps the fitted integrals in the orbitals' basis where that
        // pays and fits (the rule of `second_order::mo_tensor`; nocc is that of the α electrons,
        // which the β ones have one less of, here immaterial).
        let mo = if *reference == Reference::Unrestricted && eri.layout == crate::planner::EriLayout::Df {
            let bytes = jk_df::mo_bytes(*nmo, eri.aux, 2);
            let fits = (bytes + eri.values as u64 * 8) as f64 <= 0.8 * ctx.memory_bytes() as f64;
            if fits && jk_df::mo_pays(*nbf, nocc, second_order::BUILDS) { bytes } else { 0 }
        } else {
            0
        };
        let dense = Estimate {
            disk_bytes: 0,
            time_s: time,
            memory_bytes: ((2 * DIIS_SPACE + 8) as f64 * n * n * 8.0) as u64 + mo,
        };
        let fitted = matches!(eri.layout, crate::planner::EriLayout::Df | crate::planner::EriLayout::DfDirect);
        let model = if fitted { Model::Fitted } else { Model::Exact };
        Some((jk.then(dense), Shape::Scf { nbf: *nbf, nmo: *nmo, nocc, model, reference: *reference }))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, s, h, eri, x, d0] = inputs else { unreachable!() };
        let x = x.mat();
        if x.ncols() < x.nrows() {
            ctx.warn(&format!("removed {} near-linearly dependent functions", x.nrows() - x.ncols()));
        }
        // Fitted J/K cost the same for any density and need a positive semidefinite one: no
        // incremental builds.
        let ints = match eri {
            Value::Eri(Eri::Df(t)) => second_order::Integrals::Fitted(t),
            Value::Eri(Eri::DfDirect(_)) => second_order::Integrals::FittedDirect,
            _ => second_order::Integrals::Exact,
        };
        let incremental = matches!(ints, second_order::Integrals::Exact);
        let conv = ctx.accuracy().scf_gradient();
        let jk = |ctx: &mut RunCtx, dv: &Mat<f64>| match ctx
            .run_sub(Kind::Jk, &[(Kind::Eri, eri), (Kind::Density, &Value::Mat(dv.clone()))])?
        {
            Value::Jk { j, k } => Ok((j, k)),
            _ => unreachable!(),
        };
        let mol = mol.molecule();
        let mut r = if mol.reference == Reference::Restricted {
            iterate(ctx, mol, s.mat(), h.mat(), x, d0.mat(), conv, ints, jk)?
        } else {
            open_shell::iterate(ctx, mol, s.mat(), h.mat(), x, d0.mat(), conv, ints, jk)?
        };
        r.model = if incremental { Model::Exact } else { Model::Fitted };
        Ok(Value::Scf(Box::new(r)))
    }
}

/// The SCF iteration from density `d0` until the largest commutator element is below `conv`.
/// `jk` builds J and K for a density or, with exact integrals, for the change of the density since
/// the previous build.
#[allow(clippy::too_many_arguments)]
fn iterate(
    ctx: &mut RunCtx,
    mol: &Molecule,
    s: &Mat<f64>,
    h: &Mat<f64>,
    x: &Mat<f64>,
    d0: &Mat<f64>,
    mut conv: f64,
    ints: second_order::Integrals,
    mut jk: impl FnMut(&mut RunCtx, &Mat<f64>) -> Result<(Mat<f64>, Mat<f64>), String>,
) -> Result<ScfResult, String> {
    let enuc = mol.nuclear_repulsion();
    let incremental = matches!(ints, second_order::Integrals::Exact);
    let nocc = mol.nelec() / 2;
    let mut d = d0.clone();
    let n = d.nrows();
    let mut diis = Diis::new(DIIS_SPACE);
    let mut e_old = 0.0;
    let (mut d_built, mut j, mut k) = (Mat::zeros(n, n), Mat::zeros(n, n), Mat::zeros(n, n));
    let mut err_max = f64::INFINITY;
    // Stability analyses run, whether the solution converging is a minimum already (only
    // converged more tightly), a soft one (see `second_order::SOFT`), and converged more tightly.
    let (mut checks, mut stable, mut soft, mut converged_soft) = (0, false, false, false);
    let mut errors = Vec::new();
    // MAX_ITER iterations from the start and from every restart (rotation, second-order steps).
    for iter in 1..=MAX_ITER * (MAX_STABILITY_CHECKS + 2) {
        let t_iter = std::time::Instant::now();
        if !incremental || (iter - 1) % REBUILD == 0 {
            (d_built, j, k) = (Mat::zeros(n, n), Mat::zeros(n, n), Mat::zeros(n, n));
        }
        // J/K errors well below the current commutator do not slow convergence. Builds that use
        // this (lower precision) are not accumulated incrementally, and convergence is only
        // accepted from a build accurate to a tenth of the threshold.
        let tolerance = if incremental { 0.0 } else { (TOLERANCE_SHARE * err_max).min(1.0) };
        ctx.set_tolerance(tolerance);
        let (dj, dk) = jk(ctx, &(&d - &d_built))?;
        ctx.set_tolerance(0.0);
        j += dj;
        k += dk;
        d_built = d.clone();

        let g = &j - &k * Scale(0.5);
        let f = h + &g;
        let e_one = dot(&d, h);
        let e_two = 0.5 * dot(&d, &g);
        let e = e_one + e_two + enuc;
        let fds = &f * &d * s;
        let err = x.transpose() * (&fds - fds.transpose()) * x;
        err_max = max_abs(&err);
        ctx.progress(&format!(
            "  it {iter:>3}  E={e:.12}  dE={:+.2e}  err={err_max:.2e}  {:.2} s",
            e - e_old,
            t_iter.elapsed().as_secs_f64()
        ));
        e_old = e;

        if iter > 1 && err_max < conv && tolerance < 0.1 * conv {
            let (mo_energy, mo_coeff) = orthogonalize::solve(x, &f);
            // A minimum, or the way down from a saddle point (see `second_order.rs`).
            let gap = match (nocc.checked_sub(1), mo_energy.get(nocc)) {
                (Some(h), Some(l)) => l - mo_energy[h],
                _ => f64::INFINITY,
            };
            // Once a saddle point was left, the gap says nothing: the next solution (stretched N₂, a
            // gap of 0.5 and a zero mode) is checked too.
            let check = !stable && (gap < second_order::CLOSED_GAP || checks > 0);
            if check && checks == MAX_STABILITY_CHECKS {
                ctx.warn(&format!("stability not checked: {MAX_STABILITY_CHECKS} unstable solutions left already"));
            }
            let mut lowest = f64::INFINITY;
            if check && checks < MAX_STABILITY_CHECKS {
                checks += 1;
                let focks = [f.clone(), f.clone()];
                let o = open_response::OpenOrbitals::from_parts(vec![&mo_coeff], nocc, nocc, &focks);
                let rotation;
                (lowest, rotation) = second_order::instability(ctx, &o, true, ints, &mut jk)?;
                if let Some(k) = rotation {
                    let det = second_order::Determinant { h, enuc, na: nocc, nb: nocc, closed: true, ints };
                    let c = second_order::descend(ctx, &det, &[&mo_coeff], &k, &mut jk)?.pop().expect("one set");
                    d = density(&c, nocc);
                    (diis, errors) = (Diis::new(DIIS_SPACE), Vec::new());
                    continue;
                }
                stable = true;
            }
            let tight = second_order::soft_convergence(conv);
            soft |= lowest < second_order::SOFT;
            if !soft || converged_soft {
                let mut r = ScfResult::closed(e, e_one, e_two, enuc, mo_energy, mo_coeff, iter, nocc);
                r.soft = soft;
                return Ok(r);
            }
            ctx.progress(&format!("  soft minimum: converging to {tight:.0e}"));
            (conv, converged_soft) = (tight, true);
        }

        // DIIS stalled: second-order steps to convergence, then the final DIIS iteration.
        errors.push((err_max, e));
        if errors.len() >= MAX_ITER {
            break;
        }
        if second_order::stalled(&errors, enuc) {
            ctx.progress("  DIIS stalled: second-order steps");
            let det = second_order::Determinant { h, enuc, na: nocc, nb: nocc, closed: true, ints };
            let (_, c) = orthogonalize::solve(x, &f);
            let c = second_order::newton(ctx, &det, vec![c], 0.1 * conv, &mut jk)?.pop().expect("one set");
            // The next build is of a converged solution: exact (see `open_shell.rs`).
            err_max = 0.0;
            d = density(&c, nocc);
            (diis, errors) = (Diis::new(DIIS_SPACE), Vec::new());
            continue;
        }
        // ADIIS takes no guess density (see `diis.rs`): it is that of the first iteration only.
        let f = diis.extrapolate(f, err, (iter > 1).then(|| d.clone()));
        let (_, c) = orthogonalize::solve(x, &f);
        d = density(&c, nocc);
    }
    Err(format!("SCF did not converge: {MAX_ITER} iterations without convergence"))
}

/// Closed-shell density D = 2 C_occ C_occᵀ.
fn density(c: &Mat<f64>, nocc: usize) -> Mat<f64> {
    let cocc = c.subcols(0, nocc);
    cocc * cocc.transpose() * Scale(2.0)
}

/// Density of one spin, C_occ C_occᵀ over the first `nocc` orbitals.
pub(crate) fn spin_density(c: &Mat<f64>, nocc: usize) -> Mat<f64> {
    let cocc = c.subcols(0, nocc);
    cocc * cocc.transpose()
}
