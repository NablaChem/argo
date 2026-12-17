//! Molecule: atoms, positions (bohr), charge, multiplicity and basis set name.

#[derive(Clone, Debug, PartialEq)]
pub struct Molecule {
    pub symbols: Vec<String>,
    pub coords_bohr: Vec<[f64; 3]>,
    pub charge: i32,
    pub multiplicity: u32,
    pub basis: String,
}

impl Molecule {
    /// Validates element symbols, charge and multiplicity.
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
        let m = Self { symbols, coords_bohr, charge, multiplicity, basis };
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

    pub fn natm(&self) -> usize {
        self.symbols.len()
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

const ELEMENTS: [&str; 36] = [
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr",
];

/// Atomic number of an element symbol (case-insensitive), H to Kr.
pub fn atomic_number(symbol: &str) -> Option<u32> {
    ELEMENTS.iter().position(|e| e.eq_ignore_ascii_case(symbol)).map(|i| i as u32 + 1)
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
        assert!(m.nuclear_repulsion() > 9.0);
        assert!(Molecule::new(vec!["Xx".into()], vec![[0.0; 3]], 0, 1, "x".into()).is_err());
        assert!(Molecule::new(vec!["H".into()], vec![[0.0; 3]], 0, 1, "x".into()).is_err());
    }
}
