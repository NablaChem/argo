//! Molecule: atoms, positions (bohr), charge, multiplicity, basis set name and the kind of
//! determinant the SCF solves for.

use crate::solvent::orientation::Frame;

/// The kind of Slater determinant the SCF solves for: part of the physical model, like the basis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reference {
    /// Closed shell, every spatial orbital doubly occupied (RHF).
    Restricted,
    /// Spatial orbitals of their own for α and β electrons (UHF).
    Unrestricted,
    /// One set of spatial orbitals, doubly occupied, singly occupied (α) and empty (ROHF).
    RestrictedOpen,
}

/// What the energy is made of besides the kinetic energy, the nuclei and J.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Theory {
    /// Exact exchange.
    HartreeFock,
    /// A functional of the density.
    KohnSham,
}

impl Theory {
    pub const ALL: [Theory; 2] = [Theory::HartreeFock, Theory::KohnSham];

    /// The theory of a method (see [`Reference::of`]).
    pub fn of(method: &str) -> Theory {
        if method.ends_with("ks") || method == "dft" { Theory::KohnSham } else { Theory::HartreeFock }
    }

    pub fn name(self) -> &'static str {
        match self {
            Theory::HartreeFock => "hf",
            Theory::KohnSham => "ks",
        }
    }
}

impl Reference {
    /// The reference a method asks for: `hf` is restricted for closed shells and unrestricted for
    /// open ones (PySCF's `scf.HF`); `rhf` and `rohf` are restricted, open-shell where the
    /// multiplicity asks for it; `uhf` is unrestricted even for closed shells. `ks` (or `dft`), `rks`, `roks` and `uks`
    /// are the same with a functional.
    pub fn of(method: &str, multiplicity: u32) -> Option<Reference> {
        let closed = multiplicity == 1;
        match method {
            "hf" | "ks" | "dft" if closed => Some(Reference::Restricted),
            "hf" | "ks" | "dft" => Some(Reference::Unrestricted),
            "rhf" | "rohf" | "rks" | "roks" if closed => Some(Reference::Restricted),
            "rhf" | "rohf" | "rks" | "roks" => Some(Reference::RestrictedOpen),
            "uhf" | "uks" => Some(Reference::Unrestricted),
            _ => None,
        }
    }

    /// Its name in this theory.
    pub fn name(&self, theory: Theory) -> &'static str {
        match (theory, self) {
            (Theory::HartreeFock, Reference::Restricted) => "rhf",
            (Theory::HartreeFock, Reference::Unrestricted) => "uhf",
            (Theory::HartreeFock, Reference::RestrictedOpen) => "rohf",
            (Theory::KohnSham, Reference::Restricted) => "rks",
            (Theory::KohnSham, Reference::Unrestricted) => "uks",
            (Theory::KohnSham, Reference::RestrictedOpen) => "roks",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Molecule {
    pub symbols: Vec<String>,
    /// Mass number of every atom; none for the most abundant isotope.
    pub isotopes: Vec<Option<u32>>,
    pub coords_bohr: Vec<[f64; 3]>,
    pub charge: i32,
    pub multiplicity: u32,
    pub basis: String,
    pub reference: Reference,
    /// The geometry that says how grids on the surface of a cavity stand (`solvent/orientation.rs`).
    pub frame: Frame,
}

impl Molecule {
    /// Validates element symbols, charge and multiplicity. The reference is that of `hf`:
    /// restricted for closed shells, unrestricted for open ones.
    pub fn new(
        symbols: Vec<String>,
        coords_bohr: Vec<[f64; 3]>,
        charge: i32,
        multiplicity: u32,
        basis: String,
    ) -> Result<Self, String> {
        if symbols.len() != coords_bohr.len() {
            return Err(format!("{} symbols but {} positions", symbols.len(), coords_bohr.len()));
        }
        for s in &symbols {
            atomic_number(s).ok_or_else(|| format!("unknown element '{s}'"))?;
        }
        let reference = Reference::of("hf", multiplicity).expect("hf has a reference for every multiplicity");
        let isotopes = vec![None; symbols.len()];
        let m = Self { symbols, isotopes, coords_bohr, charge, multiplicity, basis, reference, frame: Frame::Own };
        let protons: i64 = m.charges().iter().map(|&z| z as i64).sum();
        let nelec = protons - charge as i64;
        if nelec < 0 {
            return Err(format!("charge {charge} leaves {nelec} electrons"));
        }
        if multiplicity == 0 || !(nelec as u32 + multiplicity - 1).is_multiple_of(2) || multiplicity as i64 > nelec + 1
        {
            return Err(format!("multiplicity {multiplicity} impossible with {nelec} electrons"));
        }
        Ok(m)
    }

    /// The same molecule with the reference of `method` (see [`Reference::of`]).
    pub fn with_method(self, method: &str) -> Result<Self, String> {
        let reference = Reference::of(method, self.multiplicity).ok_or_else(|| format!("unknown method '{method}'"))?;
        Ok(Self { reference, ..self })
    }

    /// The same molecule with the isotopes given by mass number, which are known ones.
    pub fn with_isotopes(self, isotopes: Vec<Option<u32>>) -> Self {
        Self { isotopes, ..self }
    }

    /// From here on grids on a cavity follow the atoms from where they are now: for displacements whose energies and
    /// properties are compared, as they are then on one smooth surface.
    pub fn keep_frame(&mut self) {
        if self.frame == Frame::Own {
            self.frame = Frame::At(self.coords_bohr.clone().into());
        }
    }

    /// The mass of every atom (dalton).
    pub fn masses(&self) -> Vec<f64> {
        let mass = |(s, a): (&String, &Option<u32>)| super::isotopes::mass(s, *a).expect("validated");
        self.symbols.iter().zip(&self.isotopes).map(mass).collect()
    }

    /// As an XYZ file (Ångström) with `comment` in its second line.
    pub fn xyz(&self, comment: &str) -> String {
        let mut out = format!("{}\n{comment}\n", self.natm());
        for (s, r) in self.symbols.iter().zip(&self.coords_bohr) {
            let [x, y, z] = r.map(|x| x * super::ANGSTROM_PER_BOHR);
            out += &format!("{s:<2} {x:>16.10} {y:>16.10} {z:>16.10}\n");
        }
        out
    }

    pub fn natm(&self) -> usize {
        self.symbols.len()
    }

    /// Electrons of spin α: the majority spin (multiplicity 2S + 1, S = (nα − nβ)/2).
    pub fn nalpha(&self) -> usize {
        (self.nelec() + self.multiplicity as usize - 1) / 2
    }

    /// Electrons of spin β.
    pub fn nbeta(&self) -> usize {
        self.nelec() - self.nalpha()
    }

    /// Nuclear charges.
    pub fn charges(&self) -> Vec<u32> {
        self.symbols.iter().map(|s| atomic_number(s).expect("validated")).collect()
    }

    pub fn nelec(&self) -> usize {
        (self.charges().iter().map(|&z| z as i64).sum::<i64>() - self.charge as i64) as usize
    }

    pub fn nuclear_repulsion(&self) -> f64 {
        let z = self.charges();
        let r = &self.coords_bohr;
        let mut e = 0.0;
        for i in 0..r.len() {
            for j in 0..i {
                let d =
                    ((r[i][0] - r[j][0]).powi(2) + (r[i][1] - r[j][1]).powi(2) + (r[i][2] - r[j][2]).powi(2)).sqrt();
                e += (z[i] * z[j]) as f64 / d;
            }
        }
        e
    }
}

const ELEMENTS: [&str; 54] = [
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",
    "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe",
];

/// Atomic number of an element symbol (case-insensitive), H to Xe.
pub fn atomic_number(symbol: &str) -> Option<u32> {
    ELEMENTS.iter().position(|e| e.eq_ignore_ascii_case(symbol)).map(|i| i as u32 + 1)
}

/// The symbol of an element, H to Xe.
#[cfg(test)]
pub fn symbol(z: usize) -> &'static str {
    ELEMENTS[z - 1]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn water() {
        let m = Molecule::new(
            vec!["O".into(), "h".into(), "H".into()],
            vec![[0.0, 0.0, 0.0], [0.0, 1.43, 1.1], [0.0, -1.43, 1.1]],
            0,
            1,
            "cc-pvdz".into(),
        )
        .unwrap();
        assert_eq!(m.nelec(), 10);
        assert_eq!((m.nalpha(), m.nbeta(), m.reference), (5, 5, Reference::Restricted));
        assert!(m.nuclear_repulsion() > 9.0);
        assert!(Molecule::new(vec!["Xx".into()], vec![[0.0; 3]], 0, 1, "x".into()).is_err());
        assert!(Molecule::new(vec!["H".into()], vec![[0.0; 3]], 0, 1, "x".into()).is_err());
    }

    /// Triplet O₂: 9 α and 7 β electrons. `hf` and `uhf` solve for an unrestricted determinant,
    /// `rhf` and `rohf` for a restricted open-shell one; a closed shell is restricted unless
    /// `uhf` asks otherwise.
    #[test]
    fn methods_choose_the_reference_by_multiplicity() {
        let o2 =
            Molecule::new(vec!["O".into(), "O".into()], vec![[0.0; 3], [0.0, 0.0, 2.28]], 0, 3, "x".into()).unwrap();
        assert_eq!((o2.nalpha(), o2.nbeta()), (9, 7));
        let r = |method: &str, m: &Molecule| m.clone().with_method(method).unwrap().reference;
        assert_eq!(r("hf", &o2), Reference::Unrestricted);
        assert_eq!(r("uhf", &o2), Reference::Unrestricted);
        assert_eq!(r("rhf", &o2), Reference::RestrictedOpen);
        assert_eq!(r("rohf", &o2), Reference::RestrictedOpen);
        let h2 =
            Molecule::new(vec!["H".into(), "H".into()], vec![[0.0; 3], [0.0, 0.0, 1.4]], 0, 1, "x".into()).unwrap();
        assert_eq!(r("hf", &h2), Reference::Restricted);
        assert_eq!(r("rohf", &h2), Reference::Restricted);
        assert_eq!(r("uhf", &h2), Reference::Unrestricted);
        assert!(h2.with_method("mp2").is_err());
    }
}
