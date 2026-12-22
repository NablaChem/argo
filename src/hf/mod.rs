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
//! | `hf.jk.df.direct`    | Eri, Density                                  | Jk              | `jk_df_direct.rs`  |
//! | `hf.jk.snk`          | Eri, Density                                  | Jk              | `jk_snk.rs`        |
//! | `hf.scf`             | Molecule, Overlap, Hcore, Eri, Orthogonalizer, Density | Scf    | this file          |
//! | `hf.scf.df_refined`  | Molecule, Basis, AuxBasis, Overlap, Hcore, Eri, Orthogonalizer | Scf | `scf_df_refined.rs` |
//! | `hf.scf.df_refined.grid` | Molecule, Basis, AuxBasis, Overlap, Hcore, Eri, Orthogonalizer | Scf | `scf_grid_refined.rs` |
//! | `hf.scf.grid_refined` | Molecule, Basis, Overlap, Hcore, Eri, Orthogonalizer, Density | Scf | `scf_grid_refined.rs` |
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
mod dependent_tests;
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
mod jk_snk;
mod linalg;
mod mo_ints;
mod open_response;
mod open_shell;
mod orthogonalize;
#[cfg(test)]
mod reference_tests;
mod response;
mod scf_df_refined;
mod scf_grid_refined;
mod second_order;
#[cfg(test)]
mod snk_tests;
#[cfg(test)]
mod stability_tests;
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
        Box::new(jk_snk::JkSnk),
        Box::new(Scf),
        Box::new(scf_df_refined::DfRefined),
        Box::new(scf_grid_refined::DfGridRefined),
        Box::new(scf_grid_refined::GridRefined),
        Box::new(grad::GradExact),
        Box::new(grad::HessExact),
        Box::new(grad::GradDf),
        Box::new(grad::HessDf),
        Box::new(hess_cphf::HessExactCphf),
        Box::new(hess_cphf::HessDfCphf),
    ]
}

/// J and K of `d` from all four-index integrals, for tests.
#[cfg(test)]
pub(crate) fn exact_jk(basis: &crate::integrals::Basis, d: &Mat<f64>) -> (Mat<f64>, Mat<f64>) {
    jk_direct::jk_direct(&crate::integrals::Direct::new(basis), d, 1e-14)
}

/// The atoms' superposition density, for tests.
#[cfg(test)]
pub(crate) fn sad_density(mol: &Molecule, basis: &crate::integrals::Basis) -> Mat<f64> {
    guess_sad::sad(mol, basis).unwrap()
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

/// Dense linear algebra per iteration (Fock, commutator, DIIS, diagonalization): seconds per n³
/// and per n² (n = 58 to 308, Ryzen 5 3600).
const SECONDS_PER_N3: f64 = 1.6e-10;
const SECONDS_PER_N2: f64 = 1.3e-7;

/// Wall time of the dense linear algebra of one iteration on `cores`. faer splits the
/// n³ part evenly over the cores, and every further core costs synchronization.
pub(crate) fn dense_time(n: usize, cores: usize) -> f64 {
    let n = n as f64;
    let capacity = crate::machine::capacity_evenly_split(cores);
    SECONDS_PER_N3 * n.powi(3) / (1.0 + 0.7 * (capacity - 1.0)) + SECONDS_PER_N2 * n * n + (cores - 1) as f64 * 1e-4
}

/// The energy model of an SCF on integrals of this layout.
fn model(layout: crate::planner::EriLayout) -> Model {
    use crate::planner::EriLayout::*;
    match layout {
        S8Packed | Direct => Model::Exact,
        Df | DfDirect => Model::Fitted,
        DfGrid => Model::Seminumerical,
    }
}

/// How the next J/K build of an SCF is made.
struct Build {
    /// From the full density, not from the change since the previous build.
    full: bool,
    tolerance: f64,
    /// Accurate enough to accept convergence at the threshold asked about.
    accurate: bool,
}

/// Which builds an SCF makes from full densities, and how accurately:
///
/// - exact integrals: changes of the density, with a full build every [`REBUILD`] iterations;
/// - fitted integrals: full builds, less accurate far from convergence (J/K errors well below the
///   current commutator do not slow convergence; such builds are not accumulated);
/// - seminumerical K: changes of the density, on the coarse grid as long as what they add up to
///   since the last full build on the fine grid is within the error budget (`change`). That full
///   build is made as soon as the density's last step was that small, so the rest of the way is
///   likely to stay within it, and again if it did not. With a single grid it is the first.
struct Builds {
    kind: BuildKind,
    /// Densities of the last build on the fine grid.
    fine: Option<Vec<Mat<f64>>>,
    /// Densities of the previous iteration.
    previous: Option<Vec<Mat<f64>>>,
}

#[derive(PartialEq)]
enum BuildKind {
    Exact,
    Fitted,
    Seminumerical { change: f64 },
}

impl Builds {
    fn new(ints: second_order::Integrals) -> Builds {
        let kind = match ints {
            second_order::Integrals::Exact => BuildKind::Exact,
            second_order::Integrals::Seminumerical { change, .. } => BuildKind::Seminumerical { change },
            _ => BuildKind::Fitted,
        };
        let mut builds = Builds { kind, fine: None, previous: None };
        if let Some(known) = ints.known() {
            builds.resume(&known.d);
        }
        builds
    }

    /// Goes on from densities `d` whose J and K are known, on the fine grid.
    fn resume(&mut self, d: &[Mat<f64>]) {
        (self.fine, self.previous) = (Some(d.to_vec()), Some(d.to_vec()));
    }

    /// The build of `d` (per spin) in iteration `iter`, after a commutator of `err`.
    fn next(&mut self, iter: usize, err: f64, conv: f64, d: &[Mat<f64>]) -> Build {
        match self.kind {
            BuildKind::Exact => Build { full: (iter - 1) % REBUILD == 0, tolerance: 0.0, accurate: true },
            BuildKind::Fitted => {
                let tolerance = (TOLERANCE_SHARE * err).min(1.0);
                Build { full: true, tolerance, accurate: tolerance < 0.1 * conv }
            }
            BuildKind::Seminumerical { change } => {
                let within = |from: &Option<Vec<Mat<f64>>>| match from {
                    Some(from) => from.iter().zip(d).all(|(f, d)| max_abs(&(d - f)) <= change),
                    None => change == f64::INFINITY,
                };
                let near = self.fine.is_some() && within(&self.fine);
                let refine = !near && within(&self.previous);
                self.previous = Some(d.to_vec());
                if refine {
                    self.fine = Some(d.to_vec());
                }
                let tolerance = if refine { 0.0 } else { jk_snk::COARSE_TOLERANCE };
                Build { full: refine, tolerance, accurate: near || refine }
            }
        }
    }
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
        let [
            Shape::Molecule { reference, natm, .. },
            _,
            _,
            Shape::Eri(eri),
            Shape::Orthogonalizer { nbf, nmo },
            density,
        ] = inputs
        else {
            return None;
        };
        let Shape::Density { nocc, scf_iterations, .. } = **density else { return None };
        // Open shells: J and K of the α and of the β density in every iteration.
        // They also take about half as many iterations again.
        let open = *reference != Reference::Restricted;
        let scf_iterations = if open { scf_iterations * 3 / 2 } else { scf_iterations };
        // The stability analysis (see `second_order.rs`): open shells always get one, closed shells
        // if their gap is small.
        let (spins, stability) =
            if open { (2, second_order::BUILDS) } else { (1, second_order::expected_builds(*natm, eri.layout)) };
        let jk = ctx.subplan(
            Kind::Jk,
            &[(Kind::Eri, Shape::Eri(eri.clone())), (Kind::Density, (*density).clone())],
            spins * (scf_iterations + stability),
        )?;
        let n = *nbf as f64;
        let (cores, time) = crate::par::best_cores(ctx.cores(), |c| scf_iterations as f64 * dense_time(*nbf, c));
        ctx.use_cores(cores);
        // The stability analysis of UHF and of closed shells keeps the fitted integrals in the
        // orbitals' basis where that pays and fits (the rule of `second_order::mo_tensor`; nocc is
        // that of the α electrons, which the β ones have one less of, here immaterial).
        let kept = *reference != Reference::RestrictedOpen && stability > 0;
        let mo = if kept && eri.layout == crate::planner::EriLayout::Df {
            let bytes = jk_df::mo_bytes(*nmo, eri.aux, spins);
            let fits = (bytes + eri.values as u64 * 8) as f64 <= 0.8 * ctx.memory_bytes() as f64;
            if fits && jk_df::mo_pays(*nbf, nocc, second_order::BUILDS) { bytes } else { 0 }
        } else {
            0
        };
        let dense = Estimate {
            disk_bytes: 0,
            time_s: time,
            memory_bytes: ((2 * DIIS_SPACE + 8) as f64 * n * n * 8.0) as u64
                + mo
                + jk.memory_bytes
                + ctx.cores() as u64 * 2_000_000,
        };
        let model = model(eri.layout);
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
            Value::Eri(Eri::DfGrid(t)) => second_order::Integrals::Seminumerical {
                change: t.k.change,
                fine: false,
                start: second_order::Start::Nothing,
            },
            _ => second_order::Integrals::Exact,
        };
        let conv = ctx.accuracy().scf_gradient();
        let jk = |ctx: &mut RunCtx, dv: &Mat<f64>| match ctx
            .run_sub(Kind::Jk, &[(Kind::Eri, eri), (Kind::Density, &Value::Mat(dv.clone()))])?
        {
            Value::Jk { j, k } => Ok((j, k)),
            _ => unreachable!(),
        };
        let mol = mol.molecule();
        let mut r = if mol.reference == Reference::Restricted {
            iterate(ctx, mol, s.mat(), h.mat(), x, d0.mat(), conv, ints, true, jk)?
        } else {
            open_shell::iterate(ctx, mol, s.mat(), h.mat(), x, d0.mat(), conv, ints, true, jk)?
        };
        let Shape::Eri(shape) = eri.shape() else { unreachable!() };
        r.model = model(shape.layout);
        Ok(Value::Scf(Box::new(r)))
    }
}

/// The SCF iteration from density `d0` until the largest commutator element is below `conv`.
/// `jk` builds J and K for a density or, with exact integrals, for the change of the density since
/// the previous build. `analyse`: the solution's stability is analysed, which an SCF that starts at an
/// analysed solution, or whose solution another one goes on from, leaves out.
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
    analyse: bool,
    mut jk: impl FnMut(&mut RunCtx, &Mat<f64>) -> Result<(Mat<f64>, Mat<f64>), String>,
) -> Result<ScfResult, String> {
    let enuc = mol.nuclear_repulsion();
    let mut builds = Builds::new(ints);
    let nocc = mol.nelec() / 2;
    let mut d = ints.known().map_or(d0, |known| &known.d[0]).clone();
    let n = d.nrows();
    let mut diis = Diis::new(DIIS_SPACE);
    let mut e_old = 0.0;
    // What builds of the whole density start from.
    let start = || match ints.known() {
        Some(known) => (known.d[0].clone(), known.jk[0].0.clone(), known.jk[0].1.clone()),
        None => (Mat::zeros(n, n), Mat::zeros(n, n), Mat::zeros(n, n)),
    };
    let (mut d_built, mut j, mut k) = start();
    let mut err_max = f64::INFINITY;
    // Stability analyses run, whether the solution converging is a minimum already (only
    // converged more tightly), a soft one (see `second_order::SOFT`), and converged more tightly.
    let (mut checks, mut stable, mut soft, mut converged_soft) = (0, false, false, false);
    let mut errors = Vec::new();
    // The densities are those second-order steps on grids converged to (by their own measure, see
    // `second_order::newton`), J and K included.
    let mut settled = false;
    // MAX_ITER iterations from the start and from every restart (rotation, second-order steps).
    for iter in 1..=MAX_ITER * (MAX_STABILITY_CHECKS + 2) {
        let t_iter = std::time::Instant::now();
        let build = builds.next(iter, err_max, conv, std::slice::from_ref(&d));
        if build.full {
            (d_built, j, k) = start();
        }
        ctx.set_tolerance(build.tolerance);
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

        if iter > 1 && (err_max < conv || settled) && build.accurate {
            settled = false;
            let (mo_energy, mo_coeff) = orthogonalize::solve(x, &f);
            // A minimum, or the way down from a saddle point (see `second_order.rs`).
            let gap = match (nocc.checked_sub(1), mo_energy.get(nocc)) {
                (Some(h), Some(l)) => l - mo_energy[h],
                _ => f64::INFINITY,
            };
            // Once a saddle point was left, the gap says nothing: the next solution (stretched N₂, a
            // gap of 0.5 and a zero mode) is checked too.
            let check = analyse && !stable && (gap < second_order::CLOSED_GAP || checks > 0);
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

        settled = false;

        // DIIS stalled: second-order steps to convergence, then the final DIIS iteration.
        errors.push((err_max, e));
        if errors.len() >= MAX_ITER {
            break;
        }
        if second_order::stalled(&errors, enuc) {
            ctx.progress("  DIIS stalled: second-order steps");
            let det = second_order::Determinant { h, enuc, na: nocc, nb: nocc, closed: true, ints };
            let (_, c) = orthogonalize::solve(x, &f);
            let (mut c, built) = second_order::newton(ctx, &det, vec![c], 0.1 * conv, &mut jk)?;
            let c = c.pop().expect("one set");
            if let Some(b) = built {
                let total = |m: &Mat<f64>| m * Scale(2.0);
                (d_built, j, k) = (total(&b.d[0]), total(&b.jk[0].0), total(&b.jk[0].1));
                builds.resume(std::slice::from_ref(&d_built));
                settled = true;
            }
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
