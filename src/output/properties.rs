//! How the properties of `src/prop` are written.

use serde_json::json;

use super::npz::Data;
use super::{Report, rows};
use crate::hf::excited::{Spin, State, Transition};
use crate::input::ANGSTROM_PER_BOHR;
use crate::planner::Kind;
use crate::prop::{Property, SODIUM, Signal};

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
            (Kind::HirshfeldCharges, Property::Charges(q)) => {
                self.set("properties.atomic_charges.hirshfeld.array", "hirshfeld_charges");
                self.set("properties.atomic_charges.hirshfeld.unit", "e");
                self.array("hirshfeld_charges", vec![q.len()], Data::F64(q.clone()));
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
            (_, Property::Potential(v)) => {
                self.set("properties.electrostatic_potential.array", "electrostatic_potential");
                self.set("properties.electrostatic_potential.unit", "hartree/e");
                self.array("electrostatic_potential", vec![v.len()], Data::F64(v.clone()));
            }
            (_, Property::FieldGradients(g)) => {
                self.set("properties.electric_field_gradients.array", "electric_field_gradients");
                self.set("properties.electric_field_gradients.unit", "hartree/(e·bohr²)");
                let flat = g.as_flattened().as_flattened().to_vec();
                self.array("electric_field_gradients", vec![g.len(), 3, 3], Data::F64(flat));
            }
            (_, Property::Raman(s)) => {
                let n = s.wavenumbers.len();
                self.set("properties.raman_spectrum.array", "raman_activities");
                self.set("properties.raman_spectrum.unit", "Å⁴/dalton");
                self.array("ir_frequencies", vec![n], Data::F64(s.wavenumbers.clone()));
                self.array("raman_activities", vec![n], Data::F64(s.activities.clone()));
                self.array("depolarization_ratios", vec![n], Data::F64(s.depolarization.clone()));
            }
            (_, Property::OpticalRotation(o)) => {
                let n = o.light.wavelengths.len();
                self.set("properties.optical_rotation.array", "optical_rotations");
                self.set("properties.optical_rotation.unit", "deg/(dm·g/mL)");
                self.set("properties.optical_rotation.broadening_ev", o.light.broadening);
                self.set("properties.optical_rotation.origin", position(&o.origin));
                let sodium = o.light.wavelengths.iter().position(|l| (l - SODIUM).abs() < 0.5);
                self.set("properties.optical_rotation.sodium_d", sodium.map(|k| o.specific()[k]));
                self.array("wavelengths", vec![n], Data::F64(o.light.wavelengths.clone()));
                self.array("optical_rotations", vec![n], Data::F64(o.specific()));
                self.array("circular_dichroism", vec![n], Data::F64(o.dichroism()));
                self.array("optical_rotation_beta", vec![n, 2], {
                    Data::F64(o.beta(0).into_iter().zip(o.beta(1)).flat_map(|(re, im)| [re, im]).collect())
                });
                let tensors = o.tensors.iter().flat_map(|g| g.as_flattened().as_flattened().to_vec()).collect();
                self.array("optical_rotation_tensors", vec![n, 2, 3, 3], Data::F64(tensors));
            }
            (_, Property::Shieldings(s)) => {
                let n = s.tensors.len();
                self.set("properties.nmr.shieldings.array", "nmr_shieldings");
                self.set("properties.nmr.shieldings.unit", "ppm");
                let signal = |x: &Signal| {
                    json!({
                        "element": x.element, "atoms": x.atoms, "intensity": x.atoms.len(),
                        "shielding": x.shielding, "shift": x.shift, "reference": x.reference,
                        "reference_medium": x.medium,
                    })
                };
                self.set("properties.nmr.shieldings.signals", s.signals.iter().map(signal).collect::<Vec<_>>());
                self.array("nmr_shieldings", vec![n], Data::F64(s.isotropic()));
                let tensors = s.tensors.as_flattened().as_flattened().to_vec();
                self.array("nmr_shielding_tensors", vec![n, 3, 3], Data::F64(tensors));
                if let Some((spin, temperature)) = &s.spin {
                    self.set("properties.nmr.shieldings.temperature", *temperature);
                    let spin = spin.as_flattened().as_flattened().to_vec();
                    self.array("nmr_spin_shielding_tensors", vec![n, 3, 3], Data::F64(spin));
                }
            }
            (_, Property::Solvation(s)) => {
                self.set("properties.solvation_free_energy.value", s.free_energy);
                self.set("properties.solvation_free_energy.unit", "hartree");
                self.set("properties.solvation_free_energy.electrostatic", s.free_energy - s.cds);
                self.set("properties.solvation_free_energy.cds", s.cds);
                self.set("properties.solvation_free_energy.gas_phase_energy", s.gas);
            }
            (_, Property::Polarizability(a)) => {
                self.set("properties.polarizability.static.value", a.to_vec());
                self.set("properties.polarizability.static.isotropic", (a[0][0] + a[1][1] + a[2][2]) / 3.0);
                self.set("properties.polarizability.static.unit", "e²·bohr²/hartree");
            }
            (_, Property::Hyperpolarizability(b)) => {
                self.set("properties.hyperpolarizability.value", b.to_vec());
                self.set("properties.hyperpolarizability.unit", "e³·bohr³/hartree²");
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
            (_, Property::Excited(e)) => {
                self.set("excited_states.method", format!("{:?}", e.method).to_lowercase());
                self.set("excited_states.energy_unit", "hartree");
                self.set("excited_states.rotatory_strength_unit", "10⁻⁴⁰ erg·esu·cm/G");
                if e.states.iter().any(|s| s.spin == Spin::Triplet) || e.unstable > 0 {
                    self.set("excited_states.triplets_without_energy", e.unstable);
                }
                let states: Vec<_> = e.states.iter().enumerate().map(|(i, s)| state(i + 1, s)).collect();
                self.set("excited_states.states", states);
                for (name, of) in [
                    ("transition_dipoles_length", (|t| t.length) as fn(&Transition) -> [f64; 3]),
                    ("transition_dipoles_velocity", |t| t.velocity),
                    ("transition_dipoles_magnetic", |t| t.rotation),
                ] {
                    let numbers = e.states.iter().flat_map(|s| of(&s.transition)).collect();
                    self.array(name, vec![e.states.len(), 3], Data::F64(numbers));
                }
            }
            (_, Property::PolarizabilityDerivatives(_)) => unreachable!("never asked for"),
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

/// Hartree in eV, and the wavelength (nm) of light of one hartree (CODATA 2018).
const EV: f64 = 27.211386245988;
const NM: f64 = 45.563352529;
/// The atomic unit of rotatory strengths, e·bohr · eħ/mₑ, in 10⁻⁴⁰ erg·esu·cm/G.
const ROTATORY: f64 = 471.4436;
/// Excitations of at least this share of a state are written.
const LEAST: f64 = 0.05;

/// The state of this number.
fn state(number: usize, s: &State) -> serde_json::Value {
    let mut out = json!({
        "number": number,
        "energy": s.energy,
        "energy_ev": s.energy * EV,
        "wavelength_nm": NM / s.energy,
        "oscillator_strength_length": s.oscillator_length(),
        "oscillator_strength_velocity": s.oscillator_velocity(),
        "rotatory_strength_length": ROTATORY * s.rotatory_length(),
        "rotatory_strength_velocity": ROTATORY * s.rotatory_velocity(),
    });
    match s.spin {
        Spin::Mixed => out["s_squared"] = s.s2.into(),
        spin => out["spin"] = format!("{spin:?}").to_lowercase().into(),
    }
    let excitation = |c: &crate::hf::excited::Contribution| {
        let mut out = json!({ "from": c.from, "to": c.to, "weight": c.weight });
        if s.spin == Spin::Mixed {
            out["electron"] = ["alpha", "beta"][c.channel].into();
        }
        out
    };
    out["excitations"] = s.contributions(LEAST).iter().map(excitation).collect();
    out
}
