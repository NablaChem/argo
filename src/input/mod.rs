//! Input: reads the input file into a [`Request`]. The format is described in `intent.md`.

mod molecule;
mod parse;
#[cfg(test)]
mod tests;

use std::path::Path;

pub use molecule::{Molecule, Reference, atomic_number};
pub use parse::{ANGSTROM_PER_BOHR, parse};

use crate::opt::{Constraint, Convergence};
use crate::planner::{Accuracy, Kind, Steering, Value};

/// Methods (overall physical models) that can be requested: Hartree-Fock, restricted for closed
/// shells and unrestricted for open ones (`hf`), or the reference named (see [`Reference::of`]).
pub const METHODS: &[&str] = &["hf", "rhf", "uhf", "rohf"];

/// Properties and their optional flavors (treatments).
pub const PROPERTIES: &[(&str, &[&str])] =
    &[("energy", &[]), ("forces", &[]), ("hessian", &[]), ("ir_spectrum", &["harmonic", "anharmonic"])];

/// Property that asks for the minimum of the energy: all others are those of the geometry found.
pub const GEOMETRY: &str = "geometry";

/// Its flavors: when it is converged.
pub const CONVERGENCE: &[(&str, Convergence)] =
    &[("loose", Convergence::Loose), ("tight", Convergence::Tight), ("verytight", Convergence::VeryTight)];

/// Always computed, whether requested or not.
pub const DEFAULT_PROPERTY: &str = "energy";

/// A requested property, e.g. `ir_spectrum.harmonic`.
#[derive(Clone, Debug, PartialEq)]
pub struct Property {
    pub name: String,
    /// `None` lets the code choose the treatment.
    pub flavor: Option<String>,
}

impl Property {
    /// The node of the planner graph that holds this property.
    pub fn target(&self, method: &str) -> Result<Kind, String> {
        match (method, self.name.as_str()) {
            ("hf" | "rhf" | "uhf" | "rohf", "energy") => Ok(Kind::Scf),
            ("hf" | "rhf" | "uhf" | "rohf", "forces") => Ok(Kind::Gradient),
            ("hf" | "rhf" | "uhf" | "rohf", "hessian") => Ok(Kind::Hessian),
            (m, p) => Err(format!("{p} with {m} is not available yet")),
        }
    }
}

/// A requested optimization of the geometry.
#[derive(Clone, Debug, PartialEq)]
pub struct Geometry {
    pub convergence: Convergence,
    pub constraints: Vec<Constraint>,
}

/// Everything the planner needs from the user.
#[derive(Clone, Debug)]
pub struct Request {
    pub method: String,
    pub basis: String,
    pub accuracy: Accuracy,
    pub properties: Vec<Property>,
    /// Optimize the geometry first.
    pub geometry: Option<Geometry>,
    pub molecule: Molecule,
    pub steering: Steering,
}

impl Request {
    /// The given nodes of the plan: the molecule, its basis functions and, where the fitting set
    /// covers every element, the auxiliary basis for density fitting.
    pub fn given(&self) -> Result<Vec<(Kind, Value)>, String> {
        use crate::integrals::{Basis, aux_name};
        let basis = Basis::new(&self.molecule, &self.basis)?;
        let mut given =
            vec![(Kind::Molecule, Value::Molecule(self.molecule.clone())), (Kind::Basis, Value::Basis(basis))];
        if let Ok(aux) = Basis::new(&self.molecule, &aux_name(&self.basis)) {
            given.push((Kind::AuxBasis, Value::Basis(aux)));
        }
        Ok(given)
    }

    /// Planner targets, one per property.
    pub fn targets(&self) -> Result<Vec<Kind>, String> {
        self.properties.iter().map(|p| p.target(&self.method)).collect()
    }
}

/// Read and validate an input file. A basis set file is found relative to the input file.
pub fn read(path: &Path) -> Result<Request, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut request = parse(&text)?;
    let (file, cart) = match request.basis.strip_suffix(crate::integrals::CARTESIAN) {
        Some(f) => (f, crate::integrals::CARTESIAN),
        None => (request.basis.as_str(), ""),
    };
    if crate::integrals::is_file(file) {
        let file = path.parent().unwrap_or(Path::new("")).join(file);
        request.basis = format!("{}{cart}", file.display());
        request.molecule.basis = request.basis.clone();
    }
    Ok(request)
}
