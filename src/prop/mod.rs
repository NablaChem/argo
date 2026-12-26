//! Properties made of a solution and its derivatives. Each is a node of the planner of its own, and each file holds
//! the edges to a few of them.
//!
//! | edge                    | inputs                        | output            | file            |
//! |-------------------------|-------------------------------|-------------------|-----------------|
//! | `prop.dipole`           | Molecule, Basis, Scf          | Dipole            | `multipoles.rs` |
//! | `prop.quadrupole`       | Molecule, Basis, Scf          | Quadrupole        | `multipoles.rs` |
//! | `prop.charges.mulliken` | Molecule, Basis, Overlap, Scf | MullikenCharges   | `populations.rs` |
//! | `prop.bonds.mayer`      | Molecule, Basis, Overlap, Scf | MayerBondOrders   | `populations.rs` |
//! | `prop.bonds.wiberg`     | Molecule, Basis, Overlap, Scf | WibergBondOrders  | `populations.rs` |
//! | `prop.frequencies`      | Molecule, Gradient, Hessian   | Frequencies       | `vibrations.rs` |
//! | `prop.thermochemistry`  | Molecule, Conditions, Scf, Frequencies | Thermochemistry | `thermochemistry.rs` |
//! | `prop.ir.harmonic`      | Frequencies, Hessian | InfraredSpectrum | `infrared.rs` |
//!
//! Conventions:
//! - Moments refer to the centre of the nuclear charge ([`charge_centre`]): they move with the molecule, and do
//!   not depend on its isotopes. (The dipole of an ion and the quadrupole of most molecules depend on the origin.)
//! - The quadrupole is the plain second moment Σ q r r, its trace included.
//! - Properties carry the energy model of what they are made of.

mod infrared;
mod multipoles;
mod populations;
#[cfg(test)]
mod tests;
mod thermochemistry;
mod vibrations;

use faer::Mat;

pub use infrared::Infrared;
pub use thermochemistry::{Conditions, Thermochemistry};
pub use vibrations::Vibrations;

use crate::input::Molecule;
use crate::planner::{Edge, Estimate, Model, Shape};

/// Every edge to a property. The planner decides which are used.
pub fn edges() -> Vec<Box<dyn Edge>> {
    vec![
        Box::new(multipoles::Dipole),
        Box::new(multipoles::Quadrupole),
        Box::new(populations::Mulliken),
        Box::new(populations::BondOrders { wiberg: false }),
        Box::new(populations::BondOrders { wiberg: true }),
        Box::new(vibrations::Frequencies),
        Box::new(thermochemistry::IdealGas),
        Box::new(infrared::Harmonic),
    ]
}

/// The value of a property, in atomic units.
#[derive(Clone, Debug)]
pub enum Property {
    /// About `origin` (bohr).
    Dipole {
        value: [f64; 3],
        origin: [f64; 3],
    },
    /// About `origin` (bohr); rows and columns x, y, z.
    Quadrupole {
        value: [[f64; 3]; 3],
        origin: [f64; 3],
    },
    /// Per atom.
    Charges(Vec<f64>),
    /// Atoms × atoms, 0 on the diagonal.
    BondOrders(Mat<f64>),
    Vibrations(Vibrations),
    Thermochemistry(Thermochemistry),
    Infrared(Infrared),
}

/// The centre of the nuclear charge (bohr), which moments refer to.
pub fn charge_centre(m: &Molecule) -> [f64; 3] {
    let z = m.charges();
    let total: f64 = z.iter().map(|&z| f64::from(z)).sum();
    std::array::from_fn(|k| z.iter().zip(&m.coords_bohr).map(|(&z, r)| f64::from(z) * r[k]).sum::<f64>() / total)
}

/// What is known of a property before it is computed: `numbers` values of the energy `model`.
fn shape(numbers: usize, model: Model) -> Shape {
    Shape::Property { numbers, model }
}

/// Dense products over the basis take about as long as in an iteration of the SCF.
fn dense(nbf: usize, matrices: u64, cores: usize) -> Estimate {
    Estimate {
        time_s: crate::hf::dense_time(nbf, cores),
        memory_bytes: matrices * (nbf * nbf * 8) as u64,
        disk_bytes: 0,
    }
}
