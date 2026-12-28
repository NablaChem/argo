//! argo: fastest quantum chemistry within the resources provided. See `docs/specs.md`.
//!
//! Modules:
//! - `opt`       — geometry optimization on any energy surface
//! - `geometry`  — optimization of the geometry of a request, on the surface of its method
//! - `planner`   — nodes (information), edges (algorithms), the solver and the executor
//! - `input`     — reading the input file into a request
//! - `output`    — the summary, the arrays and the log of events of a calculation
//! - `manual`    — the documentation of input and output, made from their declarations
//! - `integrals` — edges that produce overlap, core Hamiltonian and two-electron integrals
//! - `grid`      — molecular integration grids
//! - `hf`        — Hartree-Fock edges
//! - `ks`        — Kohn-Sham edges, in place of those of `hf`
//! - `prop`      — edges from a solution and its derivatives to properties
//! - `machine`   — resources of the machine we run on
//! - `papers`    — the papers behind the algorithms and basis sets, and which of them a run used
//! - `par`       — the few parallel loops the heavy edges are built from
//! - `solvent`   — the SMD solvent model: its solvents, the cavity, its polarization and what remains
//! - `xc`        — exchange-correlation functionals at the points of a grid
//! - `scratch`   — nameless scratch files in the current directory, for data beyond memory

#[cfg(all(target_arch = "x86_64", not(target_feature = "fma")))]
compile_error!("argo requires FMA: build for x86-64-v3 or newer (see .cargo/config.toml)");

pub mod geometry;
pub mod grid;
pub mod hf;
pub mod input;
pub mod integrals;
pub mod ks;
pub mod machine;
pub mod manual;
pub mod opt;
pub mod output;
pub mod papers;
pub mod par;
pub mod planner;
pub mod prop;
#[cfg(test)]
mod reference;
pub mod scratch;
pub mod solvent;
pub mod xc;

use input::Theory;
use planner::Edge;

/// Every edge that calculations with this theory can use, the planner decides which: those that do not depend on it, and
/// its own.
pub fn edges(theory: Theory) -> Vec<Box<dyn Edge>> {
    let mut all = integrals::edges();
    all.extend(match theory {
        Theory::HartreeFock => hf::edges(),
        Theory::KohnSham => ks::edges(),
    });
    all.extend(solvent::edges(theory));
    all.extend(prop::edges());
    all
}
