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
//! | `prop.polarizability`   | FieldResponse | Polarizability | `polarizabilities.rs` |
//! | `prop.hyperpolarizability` | Molecule, Basis, Scf, FieldResponse | Hyperpolarizability | the same |
//! | `prop.charges.hirshfeld` | Molecule, Basis, Scf | HirshfeldCharges | `hirshfeld.rs` |
//! | `prop.potential`        | Molecule, Basis, Scf, Points | ElectrostaticPotential | `potentials.rs` |
//! | `prop.field_gradients`  | Molecule, Basis, Scf | FieldGradients | `potentials.rs` |
//! | `prop.raman.geometries`, `.df` | Molecule, Basis, Scf, Frequencies (AuxBasis); inside: polarizabilities | RamanSpectrum | `raman.rs` |
//! | `prop.raman.field`, `.df` | the same and the SCF's matrices and integrals; inside: SCFs and gradients | RamanSpectrum | `raman.rs` |
//! | `prop.optical_rotation` | Light, Molecule, Basis, Scf, MagneticField, DynamicResponse | OpticalRotation | `rotation.rs` |
//! | `prop.nmr.shieldings`   | NmrStandards, Molecule, Basis, Scf, MagneticField, MagneticResponse | NmrShieldings | `shieldings.rs` |
//! | `prop.raman.analytic`   | Molecule, Frequencies, PolarizabilityDerivatives | RamanSpectrum | `raman.rs` |
//!
//! Conventions:
//! - Moments refer to the centre of the nuclear charge ([`charge_centre`]): they move with the molecule, and do
//!   not depend on its isotopes. (The dipole of an ion and the quadrupole of most molecules depend on the origin.)
//! - The quadrupole is the plain second moment Σ q r r, its trace included.
//! - Properties carry the energy model of what they are made of.

mod hirshfeld;
pub(crate) mod infrared;
mod multipoles;
mod polarizabilities;
pub(crate) mod populations;
mod potentials;
mod raman;
mod rotation;
mod shieldings;
#[cfg(test)]
pub(crate) mod tests;
mod thermochemistry;
pub(crate) mod vibrations;

use faer::Mat;

pub use infrared::Infrared;
pub use raman::Raman;
pub use rotation::{Light, OpticalRotation, SODIUM, VISIBLE};
pub use shieldings::{Shieldings, Signal, Standards};
pub use thermochemistry::{Conditions, Thermochemistry, pressure_of_one_molar};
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
        Box::new(hirshfeld::Hirshfeld),
        Box::new(potentials::Potential),
        Box::new(potentials::FieldGradients),
        Box::new(vibrations::Frequencies),
        Box::new(thermochemistry::IdealGas),
        Box::new(infrared::Harmonic),
        Box::new(polarizabilities::Polarizability),
        Box::new(polarizabilities::Hyperpolarizability),
        Box::new(raman::Geometries { fitting: false }),
        Box::new(raman::Geometries { fitting: true }),
        Box::new(raman::Fields { fitting: false }),
        Box::new(raman::Fields { fitting: true }),
        Box::new(raman::Analytic),
        Box::new(rotation::Rotation),
        Box::new(shieldings::Nmr),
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
    /// ∂μ_i/∂F_j.
    Polarizability([[f64; 3]; 3]),
    /// ∂²μ_i/∂F_j∂x (rows: 3·atom + direction; columns: ij = xx, xy, xz, yy, yz, zz).
    PolarizabilityDerivatives(Mat<f64>),
    /// ∂²μ_i/∂F_j∂F_k.
    Hyperpolarizability([[[f64; 3]; 3]; 3]),
    Raman(Raman),
    OpticalRotation(OpticalRotation),
    Shieldings(Shieldings),
    Solvation(crate::solvent::Solvation),
    Excited(crate::hf::excited::Excited),
    /// Per point, hartree/e.
    Potential(Vec<f64>),
    /// Per atom, without the trace.
    FieldGradients(Vec<[[f64; 3]; 3]>),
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
