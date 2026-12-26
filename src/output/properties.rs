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
