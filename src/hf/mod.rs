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
//! | `hf.scf.df_refined`  | Molecule, Basis, AuxBasis, Overlap, Hcore, Eri, Orthogonalizer, Density | Scf | `scf_df_refined.rs` |
//! | `hf.scf.df_refined.grid` | Molecule, Basis, AuxBasis, Overlap, Hcore, Eri, Orthogonalizer, Density | Scf | `scf_grid_refined.rs` |
//! | `hf.scf.grid_refined` | Molecule, Basis, Overlap, Hcore, Eri, Orthogonalizer, Density | Scf | `scf_grid_refined.rs` |
//! | `hf.grad.exact`      | Molecule, Basis, Scf                          | Gradient        | `grad.rs`          |
//! | `hf.hess.exact`      | Molecule, Basis, Scf                          | Hessian         | `grad.rs`          |
//! | `hf.grad.df`         | Molecule, Basis, AuxBasis, Scf                | Gradient        | `grad.rs`          |
//! | `hf.grad.snk`        | Molecule, Basis, Scf, Eri                     | Gradient        | `grad.rs`          |
//! | `hf.grad.snk.fused`  | Molecule, Basis, Scf, Eri                     | Gradient        | `grad.rs`          |
//! | `hf.hess.df`         | Molecule, Basis, AuxBasis, Scf                | Hessian         | `grad.rs`          |
//! | `hf.hess.exact.cphf` | Molecule, Basis, Scf, Eri                     | Hessian         | `hess_cphf.rs`     |
//! | `hf.hess.exact.block` | Molecule, Basis, Scf, Eri                    | Hessian         | `hess_cphf.rs`     |
//! | `hf.hess.df.cphf`    | Molecule, Basis, AuxBasis, Scf, Eri           | Hessian         | `hess_cphf.rs`     |
//! | `hf.hess.df.block`   | Molecule, Basis, AuxBasis, Scf, Eri           | Hessian         | `hess_cphf.rs`     |
//! | `hf.hess.snk`        | Molecule, Basis, Scf, Eri                     | Hessian         | `hess_snk.rs`      |
//! | `hf.hess.snk.fused`  | Molecule, Basis, Scf, Eri                     | Hessian         | `hess_snk.rs`      |
//! | `hf.hess.snk.block`  | Molecule, Basis, Scf, Eri                     | Hessian         | `hess_snk.rs`      |
//! | `hf.magnetic.*`      | see `magnetic.rs`    | MagneticField | |
//! | `hf.resp.magnetic.*` | see `excited/magnetic_response.rs` | MagneticResponse | |
//! | `hf.dynamic.*`       | see `excited/dynamic.rs` | DynamicResponse | |
//! | `hf.exc.*`           | see `excited/mod.rs` and `excited/gradient.rs` | ExcitedStates, RelaxedState, StateGradient | |
//! | `hf.resp.field.jk`, `.direct`, `.df` | Molecule, Basis, Scf, Eri      | FieldResponse   | `field.rs`         |
//! | `hf.dpol.exact`      | Molecule, Basis, Scf, FieldResponse           | PolarizabilityDerivatives | `polarizability_derivs.rs` |
//! | `hf.dpol.df`         | Molecule, Basis, AuxBasis, Scf, FieldResponse | PolarizabilityDerivatives | `polarizability_derivs.rs` |
//! | `hf.dpol.snk`        | Molecule, Basis, Scf, Eri, FieldResponse      | PolarizabilityDerivatives | `polarizability_derivs.rs` |
//! | `hf.dpol.snk.potential` | Molecule, Basis, Scf, Eri, FieldResponse   | PolarizabilityDerivatives | `polarizability_derivs.rs` |
//!
//! In a solvent the SCF edges also take the ReactionField, as their last input: an energy, a matrix and a response of the
//! solvent to the density of all electrons, whatever makes J and K (`determinant.rs`, `orbitals.rs`). [`ScfResult`]
//! carries it to everything that is made of the solution.
//!
//! `hf.scf` is a composite edge: its J/K builds are a sub-problem (Eri + Density → Jk) that the
//! planner solves with whichever J/K edge is cheapest for the given integral shape, so screening or
//! a different integral layout upstream changes the J/K choice inside the loop.
//!
//! Every SCF starts from a Density: a guess, or the solutions at other geometries (`restart.rs`), which
//! are given to the plan.
//!
//! What the edges share, each in its own file: the SCF iteration (`scf.rs`), what it does differently
//! for each reference (`reference.rs`), density, Fock matrix and energy (`determinant.rs`), orbitals and
//! their rotations (`orbitals.rs`), stability analysis and second-order steps (`second_order.rs`), and
//! the response to displaced nuclei, iterative (`cphf.rs`) or dense (`response.rs`). None of them asks for
//! the reference except `reference.rs`: the others work on channels.
//!
//! To add an algorithm from a paper: write a new file with a type that implements `Edge`, declare
//! the module below and add it to [`edges`].

pub(crate) mod cphf;
pub(crate) mod cphf_block;
#[cfg(test)]
mod dependent_tests;
#[cfg(test)]
mod deriv_tests;
pub(crate) mod derivs;
pub(crate) mod determinant;
mod df_derivs;
mod diis;
pub(crate) mod dipole_derivs;
pub mod excited;
pub(crate) mod field;
#[cfg(test)]
mod functional_tests;
pub(crate) mod grad;
#[cfg(test)]
mod grid_tests;
pub(crate) mod guess_core;
pub(crate) mod guess_sad;
pub(crate) mod hess_cphf;
pub(crate) mod hess_snk;
pub(crate) mod hess_solvent;
#[cfg(test)]
mod hess_solvent_tests;
pub(crate) mod jk_df;
pub(crate) mod jk_df_direct;
pub(crate) mod jk_direct;
pub(crate) mod jk_s8;
pub(crate) mod jk_snk;
pub(crate) mod linalg;
pub mod magnetic;
#[cfg(test)]
mod magnetic_solvent_tests;
mod mo_ints;
pub(crate) mod orbitals;
pub(crate) mod orthogonalize;
mod pair_repulsion;
mod polarizability_derivs;
mod reference;
#[cfg(test)]
mod reference_tests;
mod response;
mod restart;
#[cfg(test)]
mod restart_tests;
#[cfg(test)]
pub(crate) mod routes;
pub(crate) mod scf;
pub(crate) mod scf_df_refined;
pub(crate) mod scf_grid_refined;
pub(crate) mod second_order;
pub(crate) mod snk_derivs;
mod snk_field;
pub(crate) mod snk_fused;
pub(crate) mod snk_fused_second;
mod snk_points;
mod snk_second;
mod snk_stacked;
#[cfg(test)]
mod snk_tests;
#[cfg(test)]
mod solvent_tests;
#[cfg(test)]
mod stability_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod zero_mode_tests;

use faer::Mat;

use determinant::{Determinant, Known, Surroundings, density};
use orbitals::{Channel, weight};
use reference::{Occupation, Solved};
pub use restart::{Guess, Restart};
#[cfg(test)]
pub(crate) use routes::Route;

use crate::input::Reference;
use crate::ks::{InFunctional, KohnSham};
use crate::planner::{Edge, Eri, Estimate, Kept, Kind, Model, PlanCtx, RunCtx, Shape, Value};
use crate::solvent::field::{FieldShape, ReactionField};
use crate::xc::Functional;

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
        Box::new(grad::GradSnk { fused: false }),
        Box::new(grad::GradSnk { fused: true }),
        Box::new(hess_cphf::HessExactCphf { block: false }),
        Box::new(hess_cphf::HessExactCphf { block: true }),
        Box::new(hess_cphf::HessDfCphf { block: false }),
        Box::new(hess_cphf::HessDfCphf { block: true }),
        Box::new(hess_snk::HessSnk { fused: false, block: false }),
        Box::new(hess_snk::HessSnk { fused: true, block: false }),
        Box::new(hess_snk::HessSnk { fused: true, block: true }),
        Box::new(excited::dense::Dense { fitting: false }),
        Box::new(excited::dense::Dense { fitting: true }),
        Box::new(excited::iterative::ExcDirect),
        Box::new(excited::iterative::ExcDf),
        Box::new(excited::iterative::ExcJk),
        Box::new(excited::gradient::RelaxedEdge(excited::gradient::Source::Direct)),
        Box::new(excited::gradient::RelaxedEdge(excited::gradient::Source::Kept)),
        Box::new(excited::gradient::RelaxedEdge(excited::gradient::Source::Builds)),
        Box::new(excited::gradient::StateGradient(excited::gradient::Integrals::Exact)),
        Box::new(excited::gradient::StateGradient(excited::gradient::Integrals::Fitted)),
        Box::new(excited::gradient::StateGradient(excited::gradient::Integrals::Seminumerical { fused: false })),
        Box::new(excited::gradient::StateGradient(excited::gradient::Integrals::Seminumerical { fused: true })),
        Box::new(magnetic::Exact),
        Box::new(magnetic::FittedField),
        Box::new(magnetic::GridField),
        Box::new(excited::dynamic::Dense { fitting: false }),
        Box::new(excited::dynamic::Dense { fitting: true }),
        Box::new(excited::dynamic::Direct),
        Box::new(excited::dynamic::Kept),
        Box::new(excited::dynamic::Builds),
        Box::new(excited::magnetic_response::Dense { fitting: false }),
        Box::new(excited::magnetic_response::Dense { fitting: true }),
        Box::new(excited::magnetic_response::Direct),
        Box::new(excited::magnetic_response::Kept),
        Box::new(excited::magnetic_response::Builds),
        Box::new(field::FieldJk),
        Box::new(field::FieldDirect),
        Box::new(field::FieldDf),
        Box::new(polarizability_derivs::Exact),
        Box::new(polarizability_derivs::Fitted),
        Box::new(polarizability_derivs::Seminumerical { potential: false }),
        Box::new(polarizability_derivs::Seminumerical { potential: true }),
    ]
}

/// J and K of `d` from all four-index integrals, for tests.
#[cfg(test)]
pub(crate) fn exact_jk(basis: &crate::integrals::Basis, d: &Mat<f64>) -> (Mat<f64>, Mat<f64>) {
    jk_direct::jk_direct(&crate::integrals::Direct::new(basis), d, 1e-14)
}

/// J and K of `d` from fitted integrals in memory, for tests.
#[cfg(test)]
pub(crate) fn fitted_jk(t: &crate::integrals::DfTensor, d: &Mat<f64>) -> (Mat<f64>, Mat<f64>) {
    jk_df::jk_df(t, d, false).unwrap()
}

/// The density matrix of a channel's occupied orbitals, if there are this many channels.
pub(crate) fn density_of(occupied: &Mat<f64>, channels: usize) -> Mat<f64> {
    density(occupied, occupied.ncols(), weight(channels))
}

/// The densities of the free neutral atoms, a block for each.
pub(crate) fn free_atoms(mol: &crate::input::Molecule, basis: &crate::integrals::Basis) -> Result<Mat<f64>, String> {
    guess_sad::free_atoms(mol, basis)
}

/// The atoms' superposition density, for tests.
#[cfg(test)]
pub(crate) fn sad_density(mol: &crate::input::Molecule, basis: &crate::integrals::Basis) -> Mat<f64> {
    guess_sad::sad(mol, basis).unwrap()
}

/// SCF iterations from the density of solutions at nearby geometries (see `restart.rs`).
pub const RESTARTED_ITERATIONS: usize = 10;

/// The inputs of an edge, and what is around the molecule among them: the reaction field and the functional, which are
/// the last ones, in any order, where there are any.
pub(crate) type SplitInputs<'a, 'b, T, F> = (&'a [&'b T], Option<&'b F>, Option<&'static Functional>);

pub(crate) fn split_field<'a, 'b>(mut inputs: &'a [&'b Shape]) -> SplitInputs<'a, 'b, Shape, FieldShape> {
    let (mut field, mut functional) = (None, None);
    while let Some((last, others)) = inputs.split_last() {
        match last {
            Shape::ReactionField(f) => field = Some(f),
            Shape::Functional(f) => functional = Some(*f),
            _ => break,
        }
        inputs = others;
    }
    (inputs, field, functional)
}

/// [`split_field`] of the values.
pub(crate) fn split_reaction<'a, 'b>(
    mut inputs: &'a [&'b Value],
) -> SplitInputs<'a, 'b, Value, std::sync::Arc<ReactionField>> {
    let (mut field, mut functional) = (None, None);
    while let Some((last, others)) = inputs.split_last() {
        match last {
            Value::ReactionField(f) => field = Some(f),
            Value::Functional(f) => functional = Some(*f),
            _ => break,
        }
        inputs = others;
    }
    (inputs, field, functional)
}

/// What makes the functional `f` of a plan at run time: an error of the caller if there is none for it.
fn same_functional(f: Option<&'static Functional>, xc: Option<&KohnSham>) {
    assert_eq!(f, xc.map(|xc| xc.field.functional()), "the functional of the plan");
}

/// The solvent of an SCF solution.
#[derive(Clone, Debug)]
pub struct InSolvent {
    /// The energy of the charges in the solvent with nuclei and electrons, what it took to polarize it included
    /// (hartree). The rest is `field.cds`.
    pub electrostatic: f64,
    /// For the responses and derivatives of the solution.
    pub field: std::sync::Arc<ReactionField>,
}

/// Converged SCF solution.
#[derive(Clone, Debug)]
pub struct ScfResult {
    /// The sum of the next three, and of the parts of solvent and functional.
    pub energy: f64,
    pub e_one: f64,
    pub e_two: f64,
    pub enuc: f64,
    pub solvent: Option<InSolvent>,
    /// With a functional only.
    pub xc: Option<InFunctional>,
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

    /// For what is written for Hartree-Fock alone: an error for the solution of a functional.
    pub(crate) fn without_functional(&self) -> Result<(), String> {
        match self.model.functional {
            None => Ok(()),
            Some(f) => Err(format!("planner bug: an algorithm for Hartree-Fock alone, not for {f}")),
        }
    }

    /// Orbital energies of every channel. ROHF orbitals have none of a single spin: the diagonal of its Fock matrix.
    pub fn channel_energies(&self) -> Vec<Vec<f64>> {
        match (self.reference, &self.beta, &self.focks) {
            (Reference::RestrictedOpen, _, Some(f)) => {
                let c = &self.mo_coeff;
                let of = |f: &Mat<f64>| {
                    let fc = f * c;
                    (0..c.ncols()).map(|p| c.col(p).transpose() * fc.col(p)).collect()
                };
                f.iter().map(of).collect()
            }
            (_, Some((e, _)), _) => vec![self.mo_energy.clone(), e.clone()],
            _ => vec![self.mo_energy.clone()],
        }
    }

    /// The difference of the densities of α and β electrons.
    pub(crate) fn spin_density(&self) -> Mat<f64> {
        match &self.densities()[..] {
            [a, b] => a - b,
            _ => Mat::zeros(self.mo_coeff.nrows(), self.mo_coeff.nrows()),
        }
    }

    /// The density of every channel: the total one of a closed shell or those of both spins.
    pub(crate) fn densities(&self) -> Vec<Mat<f64>> {
        let channels = self.channels();
        channels.iter().map(|&(c, n)| density(c, n, weight(channels.len()))).collect()
    }

    /// The density of all electrons.
    pub(crate) fn density(&self) -> Mat<f64> {
        self.densities().into_iter().reduce(|a, b| a + b).expect("a channel")
    }

    /// The solution `known` of orbitals `solved` (per set) with the Fock matrices `focks` (per channel).
    fn new(
        occupation: &Occupation,
        det: &Determinant,
        known: &Known,
        solved: Vec<Solved>,
        focks: Vec<Mat<f64>>,
        s: &Mat<f64>,
        iterations: usize,
    ) -> ScfResult {
        let s2 = occupation.s2(&solved, s);
        let (all, solvent) = (det.energy(known, &focks), det.of_solvent(known));
        let (nalpha, nbeta) = (occupation.nocc[0], *occupation.nocc.last().expect("a channel"));
        let mut solved = solved.into_iter();
        let (mo_energy, mo_coeff) = solved.next().expect("a set of orbitals");
        ScfResult {
            energy: det.total(known, &focks),
            e_one: all.one - solvent.one,
            e_two: all.two - solvent.two,
            enuc: det.enuc,
            solvent: det
                .around
                .field
                .map(|f| InSolvent { electrostatic: f.nuclear_energy + solvent.one + solvent.two, field: f.clone() }),
            xc: det.around.xc.map(|xc| InFunctional {
                energy: all.xc,
                fine_builds: xc.coarse.map(|c| c.fine_builds()),
                field: xc.field.clone(),
            }),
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
            model: Model { functional: det.around.functional(), repulsion: crate::planner::Repulsion::Exact },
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

/// Seconds that the solvent adds to an SCF of so many builds and an analysis of the stability that is `likely`: what
/// it does to the core Hamiltonian, and its response to one density at a time.
pub(crate) fn solvent_time(field: Option<&FieldShape>, builds: f64, likely: f64, cores: usize) -> f64 {
    let products = second_order::BUILDS as f64 * likely;
    field.map_or(0.0, |f| f.contraction(1, cores) + (builds + products) * f.response(1, cores))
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
        &[Kind::Molecule, Kind::Basis, Kind::Overlap, Kind::Hcore, Kind::Eri, Kind::Orthogonalizer, Kind::Density]
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        Some(&[
            Kind::Molecule,
            Kind::Basis,
            Kind::Overlap,
            Kind::Hcore,
            Kind::Eri,
            Kind::Orthogonalizer,
            Kind::Density,
            Kind::ReactionField,
        ])
    }

    fn output(&self) -> Kind {
        Kind::Scf
    }

    fn inner(&self) -> &'static [Kind] {
        &[Kind::Jk]
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        self.variants(inputs, ctx).into_iter().next()
    }

    fn variants(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Vec<(Estimate, Shape)> {
        Scf::variants_of(inputs, ctx)
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        Scf::run_with(inputs, ctx, None)
    }
}

impl Scf {
    /// The SCF with and without a functional among the inputs, whose own work and memory are not in the estimate. With
    /// kept fitted integrals: what is kept for the stability analysis.
    pub(crate) fn variants_of(inputs: &[&Shape], ctx: &mut PlanCtx) -> Vec<(Estimate, Shape)> {
        let (inputs, field, functional) = split_field(inputs);
        let [
            Shape::Molecule { reference, natm, .. },
            _,
            _,
            _,
            Shape::Eri(eri),
            Shape::Orthogonalizer { nbf, nmo },
            density,
        ] = inputs
        else {
            return Vec::new();
        };
        let Shape::Density { nocc, scf_iterations, .. } = **density else { return Vec::new() };
        // Open shells: J and K of the α and of the β density in every iteration.
        // They also take about half as many iterations again.
        let open = *reference != Reference::Restricted;
        let (spins, scf_iterations) = if open { (2, scf_iterations * 3 / 2) } else { (1, scf_iterations) };
        let exchange = functional.map_or(1.0, |f| f.exact_exchange);
        // The stability analysis (see `second_order.rs`): open shells always get one, closed shells
        // if their gap is small. With kept fitted integrals it makes its products itself, on the
        // cores of this step, else from J/K builds.
        let sizes = second_order::Sizes { nbf: *nbf, nmo: *nmo, nocc, channels: spins };
        let kept = eri.layout == crate::planner::EriLayout::Df;
        let builds = match (kept, open) {
            (true, _) => 0,
            (false, true) => second_order::BUILDS,
            (false, false) => second_order::expected_builds(*natm, eri.layout, exchange),
        };
        let likely = if open { 1.0 } else { second_order::likelihood(*natm, exchange) };
        let ways = |c: usize| match kept {
            true => sizes.ways(eri.aux, *reference != Reference::RestrictedOpen, c),
            false => vec![(Kept::Nothing, 0.0, 0)],
        };
        let Some(jk) = ctx.subplan(
            Kind::Jk,
            &[(Kind::Eri, Shape::Eri(eri.clone())), (Kind::Density, (*density).clone())],
            spins * (scf_iterations + builds),
        ) else {
            return Vec::new();
        };
        // The solvent follows the electrons in every iteration, and in every product of the analysis.
        let solvent = |c: usize| solvent_time(field, scf_iterations as f64, likely, c);
        let dense = |c: usize| scf_iterations as f64 * dense_time(*nbf, c) + solvent(c);
        let (cores, _) = crate::par::best_cores(ctx.cores(), |c| dense(c) + likely * ways(c)[0].1);
        ctx.use_cores(cores);
        let model = Model { functional, repulsion: eri.layout.repulsion() };
        let variant = |(kept, time, bytes): (Kept, f64, u64)| {
            let own = Estimate {
                disk_bytes: 0,
                time_s: dense(cores) + likely * time,
                memory_bytes: scf::matrices_bytes(*nbf, spins)
                    + sizes.vectors_bytes()
                    + bytes
                    + jk.memory_bytes
                    + ctx.cores() as u64 * 2_000_000,
            };
            let field = field.copied();
            (jk.then(own), Shape::Scf { nbf: *nbf, nmo: *nmo, nocc, model, reference: *reference, kept, field })
        };
        ways(cores).into_iter().map(variant).collect()
    }

    /// The SCF, with the functional `xc` if there is one among the inputs.
    pub(crate) fn run_with(inputs: &[&Value], ctx: &mut RunCtx, xc: Option<KohnSham>) -> Result<Value, String> {
        let (inputs, field, functional) = split_reaction(inputs);
        same_functional(functional, xc.as_ref());
        let [mol, basis, s, h, eri, x, d0] = inputs else { unreachable!() };
        let x = x.mat();
        if x.ncols() < x.nrows() {
            ctx.warn(&format!("removed {} near-linearly dependent functions", x.nrows() - x.ncols()));
        }
        // Fitted J/K cost the same for any density and need a positive semidefinite one: no
        // incremental builds.
        let ints = match eri {
            Value::Eri(Eri::Df(t)) => {
                let Shape::Scf { kept, .. } = *ctx.shape() else { unreachable!() };
                second_order::Integrals::Fitted { t, kept }
            }
            Value::Eri(Eri::DfDirect(_)) => second_order::Integrals::FittedDirect,
            Value::Eri(Eri::DfGrid(t)) => second_order::Integrals::Seminumerical {
                change: t.k.change(ctx.scf_gradient()),
                fine: false,
                whole: ctx.scf_gradient(),
                start: second_order::Start::Nothing,
            },
            _ => second_order::Integrals::Exact,
        };
        let conv = ctx.scf_gradient();
        let around = Surroundings::new(h.mat(), field, xc);
        let exchange = around.exchange() != 0.0;
        let jk = determinant::each(|ctx, d| {
            match ctx.run_sub(Kind::Jk, &[(Kind::Eri, *eri), (Kind::Density, &Value::Mat(d.clone()))])? {
                Value::Jk { j, k } => Ok((j, exchange.then_some(k))),
                _ => unreachable!(),
            }
        });
        let mol = mol.molecule();
        let first = scf::First::of(d0);
        let analysis = first.analysis(around.functional());
        let mut r = scf::iterate(ctx, mol, basis.basis(), s.mat(), &around, x, &first, conv, ints, analysis, jk)?;
        let Shape::Eri(shape) = eri.shape() else { unreachable!() };
        r.model.repulsion = shape.layout.repulsion();
        Ok(Value::Scf(Box::new(r)))
    }
}
