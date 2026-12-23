//! Hartree-Fock: closed shells (RHF), UHF and ROHF.
//!
//! Hartree-Fock is a set of edges in the planner graph (see `src/planner/intent.md`). This file
//! lists them and holds the edge `hf.scf`. Every other routine is an edge in its own file:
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
//! What the edges share, each in its own file: the SCF iteration (`scf.rs`), what it does differently
//! for each reference (`reference.rs`), density, Fock matrix and energy (`determinant.rs`), orbitals and
//! their rotations (`orbitals.rs`), stability analysis and second-order steps (`second_order.rs`), and
//! the response to displaced nuclei, iterative (`cphf.rs`) or dense (`response.rs`). None of them asks for
//! the reference except `reference.rs`: the others work on channels.
//!
//! To add an algorithm from a paper: write a new file with a type that implements `Edge`, declare
//! the module below and add it to [`edges`].

mod cphf;
#[cfg(test)]
mod dependent_tests;
#[cfg(test)]
mod deriv_tests;
mod derivs;
mod determinant;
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
mod orbitals;
mod orthogonalize;
mod reference;
#[cfg(test)]
mod reference_tests;
mod response;
#[cfg(test)]
mod routes;
mod scf;
mod scf_df_refined;
mod scf_grid_refined;
mod second_order;
#[cfg(test)]
mod snk_tests;
#[cfg(test)]
mod stability_tests;
#[cfg(test)]
mod tests;

use faer::Mat;

use determinant::{Energy, density};
use orbitals::{Channel, weight};
use reference::{Occupation, Solved};
use scf::DIIS_SPACE;

use crate::input::Reference;
use crate::planner::{Edge, Eri, Estimate, Kind, Model, PlanCtx, RunCtx, Shape, Value};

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
pub(crate) fn sad_density(mol: &crate::input::Molecule, basis: &crate::integrals::Basis) -> Mat<f64> {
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
    /// the eigenvalues of Roothaan's effective Fock matrix (see `reference.rs`).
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
    /// Largest element of the last commutator: above the threshold where second-order steps on grids
    /// left the gradient along a zero mode (`second_order::newton`).
    commutator: f64,
    /// The energy this solution belongs to.
    pub model: crate::planner::Model,
}

impl ScfResult {
    /// Orbitals and occupied count of every channel (see `orbitals.rs`): one of a closed shell,
    /// else those of the α and β electrons.
    pub fn channels(&self) -> Vec<Channel<'_>> {
        let alpha = (&self.mo_coeff, self.nalpha);
        match (self.reference, &self.beta) {
            (Reference::Restricted, _) => vec![alpha],
            (_, Some((_, c))) => vec![alpha, (c, self.nbeta)],
            (_, None) => vec![alpha, (&self.mo_coeff, self.nbeta)],
        }
    }

    /// The density of every channel: the total one of a closed shell or those of both spins.
    fn densities(&self) -> Vec<Mat<f64>> {
        let channels = self.channels();
        channels.iter().map(|&(c, n)| density(c, n, weight(channels.len()))).collect()
    }

    /// The solution of orbitals `solved` (per set) with the Fock matrices `focks` (per channel).
    fn new(
        occupation: &Occupation,
        energy: Energy,
        enuc: f64,
        solved: Vec<Solved>,
        focks: Vec<Mat<f64>>,
        s: &Mat<f64>,
        iterations: usize,
    ) -> ScfResult {
        let s2 = occupation.s2(&solved, s);
        let (nalpha, nbeta) = (occupation.nocc[0], *occupation.nocc.last().expect("a channel"));
        let mut solved = solved.into_iter();
        let (mo_energy, mo_coeff) = solved.next().expect("a set of orbitals");
        ScfResult {
            energy: energy.one + energy.two + enuc,
            e_one: energy.one,
            e_two: energy.two,
            enuc,
            mo_energy,
            mo_coeff,
            beta: solved.next(),
            iterations,
            nocc: nalpha,
            nalpha,
            nbeta,
            reference: occupation.reference,
            // (A pair for open shells only.)
            focks: focks.try_into().ok(),
            s2,
            soft: false,
            commutator: 0.0,
            model: Model::Exact,
        }
    }
}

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
                whole: ctx.accuracy().scf_gradient(),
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
        let mut r = scf::iterate(ctx, mol, s.mat(), h.mat(), x, d0.mat(), conv, ints, scf::Analysis::Run, jk)?;
        let Shape::Eri(shape) = eri.shape() else { unreachable!() };
        r.model = model(shape.layout);
        Ok(Value::Scf(Box::new(r)))
    }
}
