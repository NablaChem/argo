//! Kohn-Sham: the edges that take the place of those of `hf` where the energy has a functional of the density, and what
//! the code they share with Hartree-Fock asks of a functional ([`XcField`], [`XcKernel`]).
//!
//! | edge                 | inputs                                        | output          | file               |
//! |----------------------|-----------------------------------------------|-----------------|--------------------|
//! | `ks.orth.canonical`, `ks.guess.core`, `ks.guess.sad` | those of `hf` | Orthogonalizer, Density | `hf` |
//! | `ks.ints.hermite`    | Basis                                         | Eri             | `integrals.rs`     |
//! | `ks.ints.df`         | Basis, AuxBasis                               | Eri             | `integrals.rs`     |
//! | `ks.j.exact`, `ks.j.df`, `ks.j.df.direct` | Eri, Density             | Coulomb         | `coulomb.rs`       |
//! | `ks.grid`, `ks.grid.coarse` | Molecule, Basis                        | XcGrid          | `xc.rs`, `coarse.rs` |
//! | `ks.xc.density`, `ks.xc.orbitals` | Functional, XcGrid, Electrons    | Xc              | `xc.rs`            |
//! | `ks.scf`             | Molecule, Overlap, Hcore, Eri, XcGrid, Orthogonalizer, Density, Functional | Scf | `scf.rs` |
//! | `ks.scf.df_refined`  | the same, Basis, AuxBasis                     | Scf             | `scf.rs`           |
//! | `ks.xc.grad.density`, `ks.xc.grad.orbitals` | Functional, XcGrid, Electrons | XcGradient | `grad.rs`  |
//! | `ks.grad.exact`      | Molecule, Basis, XcGrid, Functional, Scf      | Gradient        | `grad.rs`          |
//! | `ks.grad.exact.hermite` | the same                                   | Gradient        | `grad.rs`          |
//! | `ks.grad.df`         | the same, AuxBasis                            | Gradient        | `grad.rs`          |
//! | `ks.xc.response.density`, `ks.xc.response.orbitals` | Functional, XcGrid, Electrons | XcResponse | `xc.rs` |
//! | `ks.xc.response.density.coarse`, `.orbitals.coarse` | the same               | XcResponse      | `xc.rs`            |
//! | `ks.hess.exact`, `ks.hess.df` | Molecule, Basis, XcGrid, Functional, Scf, Eri | Hessian | `hess.rs`           |
//! | `ks.free_energy`     | see `solvent/free_energy.rs`                  | SolvationFreeEnergy | |
//!
//! The SCFs, `ks.grad.*` and Hessians above are for functionals without exact exchange, J, the grid and the potentials of the
//! functional for all. With exact exchange there are:
//!
//! | edge                 | inputs                                        | output          | file               |
//! |----------------------|-----------------------------------------------|-----------------|--------------------|
//! | `ks.hybrid.jk.s8`, `.direct`, `.df`, `.df.direct` | Eri, Density     | Jk              | `hf/jk_*.rs`       |
//! | `ks.hybrid.grid`     | Molecule, Basis                               | ExchangeGrid    | `exchange.rs`      |
//! | `ks.hybrid.k.snk`    | ExchangeGrid, Density                         | Exchange        | `exchange.rs`      |
//! | `ks.hybrid.scf`      | XcGrid, those of `hf.scf`, Functional         | Scf             | `hybrid.rs`        |
//! | `ks.hybrid.scf.df_refined`, `.df_refined.grid`, `.grid_refined` | the same of `hf.scf.*` | Scf | `hybrid.rs` |
//! | `ks.hybrid.scf.snk`  | those of `ks.scf`, ExchangeGrid               | Scf             | `hybrid.rs`        |
//! | `ks.hybrid.grad.exact` | Molecule, Basis, XcGrid, Functional, Scf    | Gradient        | `grad.rs`          |
//! | `ks.hybrid.grad.df`  | the same, AuxBasis                            | Gradient        | `grad.rs`          |
//! | `ks.hybrid.grad.snk` | ExchangeGrid, those of `.exact`               | Gradient        | `grad.rs`          |
//! | `ks.hybrid.grad.snk.hermite` | the same                              | Gradient        | `grad.rs`          |
//! | `ks.hybrid.grad.snk.df` | ExchangeGrid, those of `.df`               | Gradient        | `grad.rs`          |
//! | `ks.hybrid.k.grad.snk`, `.fused` | ExchangeGrid, Electrons           | ExchangeGradient | `exchange.rs`     |
//! | `ks.hybrid.hess.exact`, `ks.hybrid.hess.df` | XcGrid, those of `hf.hess.*.block`, Functional | Hessian | `hybrid_hess.rs` |
//! | `ks.hybrid.hess.snk` | those of `ks.hess.*`, ExchangeGrid | Hessian | `hess.rs` |
//! | `ks.hybrid.free_energy` | see `solvent/free_energy.rs`               | SolvationFreeEnergy | |
//!
//! In a solvent the SCFs take the ReactionField, too.

use std::fmt::Debug;
use std::sync::Arc;

use faer::Mat;

use crate::hf::{guess_core, guess_sad, jk_df, jk_df_direct, jk_direct, jk_s8, orthogonalize};
use crate::planner::{Edge, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};
use crate::xc::Functional;
use crate::xc::matrices::{Change, Electrons, Xc};

mod coarse;
#[cfg(test)]
mod coarse_tests;
#[cfg(test)]
mod calibration_tests;
mod coulomb;
mod exchange;
mod fitted_second;
mod grad;
#[cfg(test)]
mod grad_tests;
mod hess;
#[cfg(test)]
mod hess_tests;
mod hybrid;
mod hybrid_hess;
#[cfg(test)]
mod hybrid_tests;
pub mod integrals;
mod scf;
#[cfg(test)]
mod tests;
mod xc;

pub use coarse::Coarse;

/// Every edge of Kohn-Sham alone.
pub fn edges() -> Vec<Box<dyn Edge>> {
    let mut edges: Vec<Box<dyn Edge>> = vec![
        Box::new(Shared { id: "ks.orth.canonical", edge: &orthogonalize::Canonical, hybrid: false }),
        Box::new(Shared { id: "ks.guess.core", edge: &guess_core::CoreGuess, hybrid: false }),
        Box::new(Shared { id: "ks.guess.sad", edge: &guess_sad::SadGuess, hybrid: false }),
        Box::new(integrals::Hermite),
        Box::new(integrals::Fitted),
        Box::new(coulomb::Exact),
        Box::new(coulomb::Fitted { stored: true }),
        Box::new(coulomb::Fitted { stored: false }),
        Box::new(xc::Grid { coarse: false }),
        Box::new(xc::Grid { coarse: true }),
        Box::new(xc::Potential { orbitals: false }),
        Box::new(xc::Potential { orbitals: true }),
        Box::new(scf::Scf),
        Box::new(scf::DfRefined),
        Box::new(grad::Functional { orbitals: false }),
        Box::new(grad::Functional { orbitals: true }),
        Box::new(grad::Gradient { coulomb: grad::Coulomb::Quartets, exchange: grad::Exchange::Nothing }),
        Box::new(grad::Gradient { coulomb: grad::Coulomb::Hermite, exchange: grad::Exchange::Nothing }),
        Box::new(grad::Gradient { coulomb: grad::Coulomb::Fitted, exchange: grad::Exchange::Nothing }),
        Box::new(xc::Responses { orbitals: false, coarse: false }),
        Box::new(xc::Responses { orbitals: true, coarse: false }),
        Box::new(xc::Responses { orbitals: false, coarse: true }),
        Box::new(xc::Responses { orbitals: true, coarse: true }),
        Box::new(hess::Hessian { fitted: false, hybrid: false }),
        Box::new(hess::Hessian { fitted: true, hybrid: false }),
        Box::new(hybrid_hess::Hessian { fitted: false }),
        Box::new(hybrid_hess::Hessian { fitted: true }),
        Box::new(hess::Hessian { fitted: true, hybrid: true }),
        Box::new(Shared { id: "ks.hybrid.jk.s8", edge: &jk_s8::S8Packed, hybrid: true }),
        Box::new(Shared { id: "ks.hybrid.jk.direct", edge: &jk_direct::JkDirect, hybrid: true }),
        Box::new(Shared { id: "ks.hybrid.jk.df", edge: &jk_df::JkDf, hybrid: true }),
        Box::new(Shared { id: "ks.hybrid.jk.df.direct", edge: &jk_df_direct::JkDfDirect, hybrid: true }),
        Box::new(exchange::Grid),
        Box::new(exchange::Seminumerical),
        Box::new(hybrid::Separate),
        Box::new(grad::Gradient { coulomb: grad::Coulomb::Quartets, exchange: grad::Exchange::WithCoulomb }),
        Box::new(grad::Gradient { coulomb: grad::Coulomb::Fitted, exchange: grad::Exchange::WithCoulomb }),
        Box::new(grad::Gradient { coulomb: grad::Coulomb::Quartets, exchange: grad::Exchange::OnGrid }),
        Box::new(grad::Gradient { coulomb: grad::Coulomb::Hermite, exchange: grad::Exchange::OnGrid }),
        Box::new(grad::Gradient { coulomb: grad::Coulomb::Fitted, exchange: grad::Exchange::OnGrid }),
        Box::new(exchange::Derivatives { fused: false }),
        Box::new(exchange::Derivatives { fused: true }),
    ];
    edges.extend(hybrid::SCFS.map(|e| Box::new(e) as Box<dyn Edge>));
    edges
}

/// An edge of `hf` that knows nothing of functionals.
struct Shared {
    id: &'static str,
    edge: &'static dyn Edge,
    /// Whether it makes K: for functionals with exact exchange only.
    hybrid: bool,
}

impl Edge for Shared {
    fn id(&self) -> &'static str {
        self.id
    }

    fn inputs(&self) -> &'static [Kind] {
        self.edge.inputs()
    }

    fn output(&self) -> Kind {
        self.edge.output()
    }

    fn takes(&self, f: &Functional) -> bool {
        !self.hybrid || f.exact_exchange != 0.0
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        self.edge.estimate(inputs, ctx)
    }

    fn variants(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Vec<(Estimate, Shape)> {
        self.edge.variants(inputs, ctx)
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        self.edge.run(inputs, ctx)
    }
}

/// A functional of the density for a molecule and its basis set, without the exact exchange it may have a share of.
///
/// The electrons are those of every channel (`hf/orbitals.rs`): one of all electrons for a closed shell, else α and β.
/// Energy, potentials and derivatives have to be those of one function of the density, on one grid.
pub trait XcField: Debug + Send + Sync {
    fn functional(&self) -> &'static Functional;

    /// How the potentials change with the density, at the density of `electrons`; for a closed shell also with a difference
    /// of its spins ([`Change::Spin`]), as triplets have it.
    fn kernel(&self, electrons: Electrons, change: Change) -> Result<Arc<dyn XcKernel>, String>;

    /// ∂E_xc/∂x at fixed density matrices, for every coordinate x of the nuclei: what the functions and the grid that
    /// move with them change.
    fn gradient(&self, electrons: Electrons) -> Result<Vec<f64>, String>;

    /// The second derivatives ∂²E_xc/∂x∂y, also at fixed density matrices. `fock` gets the derivatives of the potentials
    /// of every channel, coordinate by coordinate.
    fn second_derivatives(
        &self,
        electrons: Electrons,
        fock: &mut dyn FnMut(usize, Vec<Mat<f64>>),
    ) -> Result<Mat<f64>, String>;
}

/// The second derivatives of E_xc with respect to the density, at one density. Linear, and symmetric to rounding.
pub trait XcKernel: Send + Sync {
    /// The changes of the potentials of every channel with those of the density matrices of every channel, for each of
    /// `changes`.
    fn of_matrices(&self, changes: &[Vec<Mat<f64>>]) -> Vec<Vec<Mat<f64>>>;

    /// The same for the changes X Cᵀ + C Xᵀ of the densities, with the occupied orbitals `c` of every channel and an X
    /// of their shape for each change and channel, and of the potentials V only V C.
    fn of_orbitals(&self, c: &[Mat<f64>], xs: &[Vec<Mat<f64>>]) -> Vec<Vec<Mat<f64>>>;

    /// If the answers above are approximate, what they lack in tr δP_i v[δP_j], summed over the channels, for all pairs of
    /// such changes.
    fn missing(&self, _c: &[Mat<f64>], _xs: &[Vec<Mat<f64>>]) -> Option<Mat<f64>> {
        None
    }

    /// Whether they are.
    fn approximate(&self) -> bool {
        false
    }
}

/// Energy and potentials for the electrons of an SCF iteration, however the plan makes them.
pub type XcFn<'a> = dyn Fn(&mut RunCtx, Electrons) -> Result<Xc, String> + 'a;

/// The functional an SCF is done with.
#[derive(Clone, Copy)]
pub struct KohnSham<'a> {
    pub field: &'a Arc<dyn XcField>,
    pub build: &'a XcFn<'a>,
    /// On a coarser grid, for the way to the solution, if there is one.
    pub coarse: Option<&'a Coarse<'a>>,
}

/// The functional of a solution.
#[derive(Clone, Debug)]
pub struct InFunctional {
    /// E_xc, without exact exchange (hartree).
    pub energy: f64,
    /// Evaluations on the grid of `field`, if a coarser one served for the others.
    pub fine_builds: Option<usize>,
    /// For the responses and derivatives of the solution.
    pub field: Arc<dyn XcField>,
}
