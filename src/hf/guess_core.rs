//! `hf.guess.core`: initial density from the core Hamiltonian (electron repulsion ignored).
//!
//! Cheap but far from the solution, so the SCF needs more iterations than from better guesses. The
//! predicted iteration count is part of the output shape, which lets the planner weigh a cheap
//! guess against a better one.

use super::{density, orthogonalize};
use crate::planner::{Edge, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

/// Typical SCF iterations from this guess.
const SCF_ITERATIONS: usize = 18;

/// One diagonalization: seconds per n³. Rough; to be calibrated.
const SECONDS_PER_N3: f64 = 3.0e-9;

pub struct CoreGuess;

impl Edge for CoreGuess {
    fn id(&self) -> &'static str {
        "hf.guess.core"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Hcore, Kind::Orthogonalizer]
    }

    fn output(&self) -> Kind {
        Kind::Density
    }

    fn estimate(&self, inputs: &[&Shape], _: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [Shape::Molecule { nelec, multiplicity, .. }, _, Shape::Orthogonalizer { nbf, nmo }] = inputs else {
            return None;
        };
        // Closed shell (singlet) only, and the occupied orbitals must fit.
        if *multiplicity != 1 || nelec % 2 != 0 || nelec / 2 > *nmo {
            return None;
        }
        let n = *nbf as f64;
        let cost =
            Estimate { disk_bytes: 0, time_s: SECONDS_PER_N3 * n.powi(3), memory_bytes: (4.0 * n * n * 8.0) as u64 };
        Some((cost, Shape::Density { nbf: *nbf, nocc: nelec / 2, scf_iterations: SCF_ITERATIONS }))
    }

    fn run(&self, inputs: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
        let [mol, h, x] = inputs else { unreachable!() };
        let (_, c) = orthogonalize::solve(x.mat(), h.mat());
        Ok(Value::Mat(density(&c, mol.molecule().nelec() / 2)))
    }
}
