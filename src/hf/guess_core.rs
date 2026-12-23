//! `hf.guess.core`: initial density from the core Hamiltonian (electron repulsion ignored): its
//! lowest orbitals occupied by the α and β electrons.
//!
//! Cheap but far from the solution, so the SCF needs more iterations than from better guesses. The
//! predicted iteration count is part of the output shape, which lets the planner weigh a cheap
//! guess against a better one.
//!
//! Closed shells only: from it open shells converge to excited states. NH₂ (6-31G*) lands 0.08 Eh
//! up in ²A₁ instead of ²B₁, as ROHF from the density shared evenly by the spins and as UHF from
//! the spin densities, and PySCF does the same from the evenly shared density. The superposed
//! atomic densities find the ground states (and PySCF's default guess is of that kind).

use super::determinant::density;
use super::orthogonalize;
use crate::input::Reference;
use crate::planner::{Edge, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

/// SCF iterations from this guess beyond those from superposed atomic densities.
const MORE_ITERATIONS: usize = 4;

/// One diagonalization: seconds per n³. Measured on a Ryzen 5 3600.
const SECONDS_PER_N3: f64 = 1.5e-9;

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

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [Shape::Molecule { nelec, multiplicity, reference, .. }, _, Shape::Orthogonalizer { nbf, nmo }] = inputs
        else {
            return None;
        };
        if *reference != Reference::Restricted {
            return None;
        }
        // The occupied orbitals (of the α electrons) must fit.
        let nalpha = (nelec + *multiplicity as usize - 1) / 2;
        if nalpha > *nmo {
            return None;
        }
        let n = *nbf as f64;
        let cost =
            Estimate { disk_bytes: 0, time_s: SECONDS_PER_N3 * n.powi(3), memory_bytes: (4.0 * n * n * 8.0) as u64 };
        Some((
            cost,
            Shape::Density {
                nbf: *nbf,
                nocc: nalpha,
                rank: nalpha,
                scf_iterations: super::guess_sad::scf_iterations(ctx.accuracy()) + MORE_ITERATIONS,
            },
        ))
    }

    fn run(&self, inputs: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
        let [mol, h, x] = inputs else { unreachable!() };
        let mol = mol.molecule();
        let (_, c) = orthogonalize::solve(x.mat(), h.mat());
        Ok(Value::Mat(density(&c, mol.nalpha(), 1.0) + density(&c, mol.nbeta(), 1.0)))
    }
}
