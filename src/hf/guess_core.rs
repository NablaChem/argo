//! `hf.guess.core`: initial density from the core Hamiltonian (electron repulsion ignored): its
//! lowest orbitals occupied by the α and β electrons.
//!
//! Cheap but far from the solution, so the SCF needs more iterations than from better guesses. The
//! predicted iteration count is part of the output shape, which lets the planner weigh a cheap
//! guess against a better one.

use super::{orthogonalize, spin_density};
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
        // The occupied orbitals (of the α electrons) must fit.
        let nalpha = (nelec + *multiplicity as usize - 1) / 2;
        if nalpha > *nmo {
            return None;
        }
        let n = *nbf as f64;
        let cost =
            Estimate { disk_bytes: 0, time_s: SECONDS_PER_N3 * n.powi(3), memory_bytes: (4.0 * n * n * 8.0) as u64 };
        Some((cost, Shape::Density { nbf: *nbf, nocc: nalpha, scf_iterations: SCF_ITERATIONS }))
    }

    fn run(&self, inputs: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
        let [mol, h, x] = inputs else { unreachable!() };
        let mol = mol.molecule();
        let (_, c) = orthogonalize::solve(x.mat(), h.mat());
        Ok(Value::Mat(spin_density(&c, mol.nalpha()) + spin_density(&c, mol.nbeta())))
    }
}
