//! Kohn-Sham: the edges that take the place of those of `hf` where the energy has a functional of the density, and what
//! the code they share with Hartree-Fock asks of a functional ([`XcField`], [`XcKernel`]).
//!
//! There are no edges yet: every calculation with a functional has no plan and says so.

use std::fmt::Debug;
use std::sync::Arc;

use faer::Mat;

use crate::planner::{Edge, RunCtx};
use crate::xc::Functional;
use crate::xc::matrices::{Electrons, Xc};

/// Every edge of Kohn-Sham alone.
pub fn edges() -> Vec<Box<dyn Edge>> {
    Vec::new()
}

/// A functional of the density for a molecule and its basis set, without the exact exchange it may have a share of.
///
/// The electrons are those of every channel (`hf/orbitals.rs`): one of all electrons for a closed shell, else α and β.
/// Energy, potentials and derivatives have to be those of one function of the density, on one grid.
pub trait XcField: Debug + Send + Sync {
    fn functional(&self) -> &'static Functional;

    /// How the potentials change with the density, at the density of `electrons`.
    fn kernel(&self, electrons: Electrons) -> Result<Arc<dyn XcKernel>, String>;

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
}

/// Energy and potentials for the electrons of an SCF iteration, however the plan makes them.
pub type XcFn<'a> = dyn Fn(&mut RunCtx, Electrons) -> Result<Xc, String> + 'a;

/// The functional an SCF is done with.
#[derive(Clone, Copy)]
pub struct KohnSham<'a> {
    pub field: &'a Arc<dyn XcField>,
    pub build: &'a XcFn<'a>,
}

/// The functional of a solution.
#[derive(Clone, Debug)]
pub struct InFunctional {
    /// E_xc, without exact exchange (hartree).
    pub energy: f64,
    /// For the responses and derivatives of the solution.
    pub field: Arc<dyn XcField>,
}
