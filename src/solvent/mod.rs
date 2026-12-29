//! Solvents as a continuum: the SMD model of Marenich, Cramer and Truhlar, J. Phys. Chem. B 113, 6378 (2009).
//!
//! - this file: the solvents (`data/solvents.txt`)
//! - `cavity.rs`: the points on the surface of the cavity
//! - `orientation.rs`: how these turn with the molecule
//! - `surface.rs`: the charges that potentials induce there
//! - `cds.rs`: cavity, dispersion and structure, and the radii of the atoms
//! - `field.rs`: the reaction field, what everything else uses, and its routes
//! - `gradient.rs`: derivatives with respect to the nuclei
//! - `hessian.rs`: second derivatives, and how the solvent's part of the Fock matrix changes with the nuclei
//! - `free_energy.rs`: the free energy of solvation
//!
//! Why it is like this: `intent.md`.

pub mod cavity;
pub mod cds;
pub mod field;
mod free_energy;
pub mod gradient;

#[cfg(test)]
mod gradient_tests;
pub mod hessian;
pub mod orientation;
#[cfg(test)]
pub(crate) mod orientation_tests;
#[cfg(test)]
mod refusal_tests;
pub mod surface;

pub use free_energy::Solvation;

use std::sync::OnceLock;

use crate::input::Theory;
use crate::planner::Edge;

/// Every edge that is about the solvent itself.
pub fn edges(theory: Theory) -> Vec<Box<dyn Edge>> {
    let mut all = field::edges();
    for fitting in [false, true] {
        all.push(Box::new(free_energy::FreeEnergy { theory, fitting, exchange_grid: false }));
    }
    if theory == Theory::KohnSham {
        all.push(Box::new(free_energy::FreeEnergy { theory, fitting: false, exchange_grid: true }));
    }
    all
}

/// A solvent, by its descriptors in the Minnesota Solvent Descriptor Database.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Solvent {
    pub name: &'static str,
    /// Refractive index at 293 K.
    pub n: f64,
    /// Acidity and basicity in hydrogen bonds (Abraham's Σα₂ and Σβ₂).
    pub alpha: f64,
    pub beta: f64,
    /// Surface tension at 298 K (cal/mol/Å²).
    pub gamma: f64,
    /// Dielectric constant at 298 K.
    pub epsilon: f64,
    /// Share of aromatic carbon, and of F, Cl and Br, among the atoms other than hydrogen.
    pub phi: f64,
    pub psi: f64,
}

/// Whether the solvent has time to follow the electrons with its molecules, or only with its own electrons.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Speed {
    /// In equilibrium: the ground state, static fields, moved nuclei.
    Static,
    /// As fast as light: vertical excitations and oscillating fields.
    Optical,
}

impl Solvent {
    pub fn dielectric(&self, speed: Speed) -> f64 {
        match speed {
            Speed::Static => self.epsilon,
            Speed::Optical => self.n * self.n,
        }
    }

    /// Water has parameters of its own in SMD.
    pub fn is_water(&self) -> bool {
        self.name == "water"
    }
}

const DATA: &str = include_str!("../../data/solvents.txt");

struct Table {
    solvents: Vec<Solvent>,
    /// Other names of solvents, by their place in `solvents`.
    others: Vec<(&'static str, usize)>,
}

fn table() -> &'static Table {
    static TABLE: OnceLock<Table> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = Table { solvents: Vec::new(), others: Vec::new() };
        for line in DATA.lines().filter(|l| !l.starts_with('#')) {
            if let Some((name, values)) = line.split_once('|') {
                let v: Vec<f64> = values.split_whitespace().map(|x| x.parse().expect("a number")).collect();
                let [n, alpha, beta, gamma, epsilon, phi, psi] = v[..] else { panic!("{line}: not 7 numbers") };
                t.solvents.push(Solvent { name: name.trim(), n, alpha, beta, gamma, epsilon, phi, psi });
            } else {
                let (other, name) = line.split_once(" = ").expect("another name of a solvent");
                t.others.push((other, t.solvents.iter().position(|s| s.name == name).expect(name)));
            }
        }
        t
    })
}

/// Every solvent.
pub fn all() -> &'static [Solvent] {
    &table().solvents
}

/// Every name of a solvent: those of [`all`], then the other ones, `(name, solvent)`.
pub fn names() -> impl Iterator<Item = (&'static str, &'static Solvent)> {
    let t = table();
    t.solvents.iter().map(|s| (s.name, s)).chain(t.others.iter().map(|&(n, i)| (n, &t.solvents[i])))
}

/// The solvent of this name, whatever its case, spaces and hyphens.
pub fn named(name: &str) -> Option<&'static Solvent> {
    let bare = |s: &str| -> String { s.chars().filter(|c| !" -".contains(*c)).flat_map(char::to_lowercase).collect() };
    let name = bare(name);
    names().find(|(n, _)| bare(n) == name).map(|(_, s)| s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solvents_are_read_and_plausible() {
        // The database's own numbers of a few.
        for (name, values) in [
            ("water", [1.3328, 0.82, 0.35, 103.62, 78.355, 0.0, 0.0]),
            ("chloroform", [1.4459, 0.15, 0.02, 38.39, 4.7113, 0.0, 0.75]),
            ("toluene", [1.4961, 0.0, 0.14, 40.2, 2.3741, 0.857, 0.0]),
            ("nitromethane", [1.3817, 0.06, 0.31, 52.58, 36.562, 0.0, 0.0]),
            ("n-methylaniline", [1.5684, 0.17, 0.43, 53.11, 5.96, 0.75, 0.0]),
        ] {
            let s = named(name).expect(name);
            assert_eq!([s.n, s.alpha, s.beta, s.gamma, s.epsilon, s.phi, s.psi], values, "{name}");
        }
        assert_eq!(all().len(), 179);
        for s in all() {
            assert!((1.2..1.8).contains(&s.n) && s.epsilon > 1.0 && (20.0..110.0).contains(&s.gamma), "{s:?}");
            assert!((0.0..=1.0).contains(&s.phi) && (0.0..=0.8).contains(&s.psi) && s.phi + s.psi <= 1.0, "{s:?}");
            assert!((0.0..1.0).contains(&s.alpha) && (0.0..1.3).contains(&s.beta), "{s:?}");
            // Above the dielectric constant of its electrons alone, but for noise in nonpolar ones.
            assert!(s.epsilon > 0.85 * s.n * s.n, "{s:?}");
        }
    }

    #[test]
    fn names_are_found_in_any_spelling_and_mean_one_solvent() {
        assert_eq!(named("DMSO").unwrap().name, "dimethylsulfoxide");
        assert_eq!(named("Diethylether").unwrap().name, "diethyl ether");
        assert_eq!(named("n hexane"), named("Hexane"));
        assert_eq!(named("wine"), None);
        for (name, s) in names() {
            assert_eq!(named(name).unwrap().name, s.name, "{name}");
            assert_eq!(name, name.to_ascii_lowercase());
        }
    }
}
