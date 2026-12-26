//! How the properties of `src/prop` are written.

use serde_json::json;

use super::npz::Data;
use super::{Report, rows};
use crate::input::ANGSTROM_PER_BOHR;
use crate::planner::Kind;
use crate::prop::Property;

impl Report {
    pub(super) fn property(&mut self, kind: Kind, p: &Property) {
        let position = |r: &[f64; 3]| json!(r.map(|x| x * ANGSTROM_PER_BOHR));
        match (kind, p) {
            (_, Property::Dipole { value, origin }) => {
                self.set("properties.dipole.value", json!(value));
                self.set("properties.dipole.unit", "e·bohr");
                self.set("properties.dipole.origin", position(origin));
            }
            (_, Property::Quadrupole { value, origin }) => {
                self.set("properties.quadrupole.value", json!(value));
                self.set("properties.quadrupole.unit", "e·bohr²");
                self.set("properties.quadrupole.origin", position(origin));
            }
            (_, Property::Charges(q)) => {
                self.set("properties.atomic_charges.mulliken.array", "mulliken_charges");
                self.set("properties.atomic_charges.mulliken.unit", "e");
                self.array("mulliken_charges", vec![q.len()], Data::F64(q.clone()));
            }
            (_, Property::Vibrations(v)) => {
                let n = v.wavenumbers.len();
                self.set("properties.ir_frequencies.array", "ir_frequencies");
                self.set("properties.ir_frequencies.unit", "cm⁻¹");
                self.set("properties.ir_frequencies.imaginary", v.imaginary());
                self.set("properties.ir_frequencies.lowest", v.wavenumbers.first().copied());
                self.array("ir_frequencies", vec![n], Data::F64(v.wavenumbers.clone()));
                let (modes, masses) = v.cartesian();
                self.array("normal_modes", vec![n, v.modes.nrows() / 3, 3], Data::F64(modes));
                self.array("reduced_masses", vec![n], Data::F64(masses));
            }
            (_, Property::Infrared(s)) => {
                let n = s.wavenumbers.len();
                self.set("properties.ir_spectrum.harmonic.array", "ir_intensities");
                self.set("properties.ir_spectrum.harmonic.unit", "km/mol");
                self.array("ir_frequencies", vec![n], Data::F64(s.wavenumbers.clone()));
                self.array("ir_intensities", vec![n], Data::F64(s.intensities.clone()));
            }
            (_, Property::Thermochemistry(t)) => {
                for (field, value) in [
                    ("temperature", t.conditions.temperature),
                    ("pressure", t.conditions.pressure),
                    ("zero_point_energy", t.zero_point_energy),
                    ("internal_energy", t.internal_energy),
                    ("enthalpy", t.enthalpy),
                    ("free_energy", t.free_energy),
                    ("entropy", t.entropy),
                    ("heat_capacity", t.heat_capacity),
                ] {
                    self.set(&format!("properties.thermochemistry.{field}"), value);
                }
                self.set("properties.thermochemistry.symmetry_number", t.symmetry_number);
                self.set("properties.thermochemistry.unit", "hartree");
            }
            (_, Property::BondOrders(b)) => {
                let (field, array) = match kind {
                    Kind::MayerBondOrders => ("properties.bond_orders.mayer.array", "mayer_bond_orders"),
                    _ => ("properties.bond_orders.wiberg.array", "wiberg_bond_orders"),
                };
                self.set(field, array);
                self.array(array, vec![b.nrows(), b.ncols()], Data::F64(rows(b)));
            }
        }
    }
}
