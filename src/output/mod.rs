//! Output: the summary (JSON) and the arrays (NPZ) of a calculation. What they are meant to be is described
//! in `intent.md`; every name in them is declared here, once, for the code and the documentation.

pub mod events;
pub mod npz;
mod properties;

use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::{Value as Json, json};

use crate::geometry::Optimized;
use crate::input::{ANGSTROM_PER_BOHR, Geometry, Molecule, Request, atomic_number};
use crate::papers;
use crate::planner::{Kind, Value};
use crate::xc::Mix;
use npz::Data;

/// The log of events in the archive.
pub const EVENTS: &str = "events.jsonl";

/// Everything in the summary: path, unit, meaning. `[]` is any item of a list, `*` any name.
pub const FIELDS: &[(&str, &str, &str)] = &[
    ("status", "", "`running`, `converged` or `failed`. Look here first."),
    ("errors[]", "", "why it failed; empty if it did not"),
    ("warnings[]", "", "what may be wrong with the result"),
    ("recommendations[]", "", "what to do better next time"),
    ("version", "", "version of argo"),
    ("wall_s", "s", "time taken so far"),
    ("input.method", "", "as asked for"),
    ("input.functional", "", "as asked for: a shorthand, or a table of weights; with Kohn-Sham methods"),
    ("input.functional_components.*", "", "what it means: the weight of each functional by its name in libxc"),
    ("input.exact_exchange", "", "share of exact exchange in it"),
    ("input.libxc", "", "release of libxc whose definitions these are"),
    ("input.basis", "", "as asked for"),
    ("input.accuracy", "", "as asked for, or the default"),
    ("input.solvent", "", "its name; missing without one"),
    ("input.solvent_parameters.epsilon", "", "its static dielectric constant"),
    ("input.solvent_parameters.refractive_index", "", "of the solvent"),
    ("input.solvent_parameters.acidity", "", "in hydrogen bonds, Abraham's Σα₂"),
    ("input.solvent_parameters.basicity", "", "in hydrogen bonds, Abraham's Σβ₂"),
    ("input.solvent_parameters.surface_tension", "cal/(mol·Å²)", "of the liquid"),
    ("input.solvent_parameters.aromaticity", "", "share of aromatic carbon among its atoms other than hydrogen"),
    ("input.solvent_parameters.halogenicity", "", "share of F, Cl and Br among them"),
    ("input.charge", "", "total charge"),
    ("input.multiplicity", "", "2S + 1"),
    ("input.assumed[]", "", "fields that were not given and whose default is a guess"),
    ("limits.memory_bytes", "byte", "memory argo plans with"),
    ("limits.disk_bytes", "byte", "disk space argo plans with"),
    ("limits.cores", "", "threads"),
    ("system.atoms", "", "number of atoms"),
    ("system.electrons", "", "number of electrons"),
    ("system.basis_functions", "", "size of the basis set"),
    ("scf.reference", "", "`rhf`, `uhf` or `rohf`, or `rks`, `uks` or `roks`: what was solved"),
    (
        "scf.energy_model",
        "",
        "`exact` integrals, `fitted` or `seminumerical` ones (J fitted, K on a grid), or `exact_seminumerical` (J exact)",
    ),
    ("scf.iterations", "", "iterations of the last SCF"),
    ("scf.alpha_electrons", "", "electrons of the majority spin"),
    ("scf.beta_electrons", "", "electrons of the other spin"),
    ("scf.s_squared", "", "expectation value of S²; for open shells"),
    ("properties.energy.value", "hartree", "total energy"),
    ("properties.energy.unit", "", "unit of the numbers here"),
    ("properties.energy.one_electron", "hartree", "kinetic energy and attraction to the nuclei"),
    ("properties.energy.two_electron", "hartree", "Coulomb and exact exchange energy"),
    ("properties.energy.exchange_correlation", "hartree", "energy of the functional, without exact exchange"),
    ("properties.energy.nuclear_repulsion", "hartree", "repulsion of the nuclei"),
    (
        "properties.energy.solvent_electrostatic",
        "hartree",
        "of the polarized solvent with nuclei and electrons, what its polarization costs included; in a solvent",
    ),
    (
        "properties.energy.solvent_cds",
        "hartree",
        "of the cavity, dispersion and changes of the solvent's structure; in a solvent. All these parts add up to the value",
    ),
    (
        "properties.solvation_free_energy.value",
        "hartree",
        "energy in the solvent less that in the gas phase, at the same geometry; from 1 mol/L of gas to 1 mol/L of solution",
    ),
    ("properties.solvation_free_energy.unit", "", "unit of the numbers here"),
    (
        "properties.solvation_free_energy.electrostatic",
        "hartree",
        "its part from the polarization of solvent and molecule",
    ),
    (
        "properties.solvation_free_energy.cds",
        "hartree",
        "its part from cavity, dispersion and structure of the solvent",
    ),
    ("properties.solvation_free_energy.gas_phase_energy", "hartree", "total energy in the gas phase"),
    ("properties.forces.array", "", "name of the array"),
    ("properties.forces.unit", "", "unit of the numbers here"),
    ("properties.forces.largest", "hartree/bohr", "largest component of all forces"),
    ("properties.hessian.array", "", "name of the array"),
    ("properties.hessian.unit", "", "unit of the array"),
    ("properties.orbital_energies.array", "", "name of the array; with `_beta` added for the β orbitals of UHF"),
    ("properties.orbital_energies.unit", "", "unit of the numbers here"),
    ("properties.orbital_energies.highest_occupied", "hartree", "of either spin"),
    ("properties.orbital_energies.lowest_unoccupied", "hartree", "of either spin; `null` if all are occupied"),
    ("properties.dipole.value[]", "e·bohr", "x, y, z; from negative to positive charge"),
    ("properties.dipole.unit", "", "unit of the value"),
    ("properties.dipole.origin[]", "Å", "what it refers to: the centre of the nuclear charge"),
    ("properties.quadrupole.value[][]", "e·bohr²", "Σ q r r of all charges, with its trace; rows and columns x, y, z"),
    ("properties.quadrupole.unit", "", "unit of the value"),
    ("properties.quadrupole.origin[]", "Å", "what it refers to: the centre of the nuclear charge"),
    ("properties.atomic_charges.hirshfeld.array", "", "name of the array"),
    ("properties.atomic_charges.hirshfeld.unit", "", "unit of the array"),
    ("properties.electrostatic_potential.array", "", "name of the array"),
    ("properties.electrostatic_potential.unit", "", "unit of the array"),
    ("properties.electric_field_gradients.array", "", "name of the array"),
    ("properties.electric_field_gradients.unit", "", "unit of the array"),
    ("properties.atomic_charges.mulliken.array", "", "name of the array"),
    ("properties.atomic_charges.mulliken.unit", "", "unit of the array"),
    ("properties.bond_orders.mayer.array", "", "name of the array"),
    ("properties.bond_orders.wiberg.array", "", "name of the array"),
    ("properties.ir_spectrum.harmonic.array", "", "name of the array"),
    ("properties.ir_spectrum.harmonic.unit", "", "unit of the array"),
    ("properties.ir_frequencies.array", "", "name of the array"),
    ("properties.ir_frequencies.unit", "", "unit of the array"),
    ("properties.ir_frequencies.imaginary", "", "how many are imaginary: 0 at a minimum, 1 at a transition state"),
    ("properties.ir_frequencies.lowest", "cm⁻¹", "the lowest one, negative if imaginary; `null` for an atom"),
    ("properties.thermochemistry.temperature", "K", "as asked for, or the default"),
    ("properties.thermochemistry.pressure", "atm", "as asked for, or the default: 1, in a solvent that of 1 mol/L"),
    (
        "properties.thermochemistry.symmetry_number",
        "",
        "rotations that leave the molecule as it is (atoms within 0.02 bohr), from geometry and isotopes",
    ),
    ("properties.thermochemistry.unit", "", "unit of the energies"),
    ("properties.thermochemistry.zero_point_energy", "hartree", "of the vibrations"),
    (
        "properties.thermochemistry.internal_energy",
        "hartree",
        "this and the next energies include that of the electrons",
    ),
    ("properties.thermochemistry.enthalpy", "hartree", "internal energy + k T"),
    ("properties.thermochemistry.free_energy", "hartree", "Gibbs energy, enthalpy − T · entropy"),
    ("properties.thermochemistry.entropy", "hartree/K", "of translation, rotation, vibrations and the spin"),
    ("properties.thermochemistry.heat_capacity", "hartree/K", "at constant volume"),
    ("properties.polarizability.static.value[][]", "", "∂μ/∂F, rows and columns x, y, z"),
    ("properties.polarizability.static.isotropic", "", "a third of its trace"),
    ("properties.polarizability.static.unit", "", "unit of these"),
    (
        "properties.hyperpolarizability.value[][][]",
        "",
        "∂²μ/∂F∂F of a static field, each index x, y, z: the dipole's first",
    ),
    ("properties.hyperpolarizability.unit", "", "unit of it"),
    ("properties.raman_spectrum.array", "", "name of the array"),
    ("properties.raman_spectrum.unit", "", "unit of the array"),
    ("properties.optical_rotation.array", "", "name of the array; circular dichroism and tensors are in others"),
    ("properties.optical_rotation.unit", "", "unit of the array"),
    ("properties.optical_rotation.sodium_d", "deg/(dm·g/mL)", "that at the sodium D line, or `null`"),
    ("properties.optical_rotation.broadening_ev", "eV", "half the width of the lines at half their height"),
    ("properties.optical_rotation.origin[]", "Å", "centre of the nuclear charge, which the tensors depend on"),
    ("properties.nmr.shieldings.array", "", "name of the array; the tensors are in another"),
    ("properties.nmr.shieldings.unit", "", "unit of the shieldings and shifts"),
    ("properties.nmr.shieldings.signals[].element", "", "of the nuclei"),
    (
        "properties.nmr.shieldings.signals[].atoms[]",
        "",
        "atoms, from 0, whose signals coincide: of equal shieldings, or in a methyl group, which turns fast",
    ),
    (
        "properties.nmr.shieldings.signals[].intensity",
        "",
        "how many nuclei they are: relative area of the signal among those of the element; couplings split it further",
    ),
    ("properties.nmr.shieldings.signals[].shielding", "ppm", "isotropic, their average"),
    ("properties.nmr.shieldings.signals[].shift", "ppm", "from the reference of the element, or `null` without one"),
    (
        "properties.nmr.shieldings.signals[].reference",
        "",
        "compound the shift is counted from, calculated in the same basis set; `given` in the input; or `null`",
    ),
    (
        "properties.nmr.shieldings.signals[].reference_medium",
        "",
        "what that compound is in, whatever solvent this calculation is in: `vacuum`, or for calculations in a solvent the \
         name of the reference's own; `null` for a reference given",
    ),
    ("properties.nmr.shieldings.temperature", "K", "of the unpaired electrons; for open shells"),
    ("excited_states.method", "", "as asked for"),
    ("excited_states.energy_unit", "", "unit of the energies"),
    ("excited_states.rotatory_strength_unit", "", "unit of the rotatory strengths"),
    (
        "excited_states.triplets_without_energy",
        "",
        "TD-HF triplets left out: the restricted ground state is unstable towards unrestricted orbitals",
    ),
    ("excited_states.states[].number", "", "from the bottom, singlets and triplets together; the lowest is 1"),
    ("excited_states.states[].spin", "", "`singlet` or `triplet`; for closed shells of restricted orbitals"),
    ("excited_states.states[].s_squared", "", "expectation value of S²; for unrestricted orbitals"),
    ("excited_states.states[].energy", "hartree", "excitation energy, from the ground state at the same geometry"),
    ("excited_states.states[].energy_ev", "eV", "the same"),
    ("excited_states.states[].wavelength_nm", "nm", "of light of this energy"),
    ("excited_states.states[].oscillator_strength_length", "", "in the length gauge; 0 for triplets"),
    ("excited_states.states[].oscillator_strength_velocity", "", "in the velocity gauge: close to it in a good basis"),
    (
        "excited_states.states[].rotatory_strength_length",
        "10⁻⁴⁰ erg·esu·cm/G",
        "for ECD, in the length gauge, about the centre of the nuclear charge, which it depends on",
    ),
    (
        "excited_states.states[].rotatory_strength_velocity",
        "10⁻⁴⁰ erg·esu·cm/G",
        "the same in the velocity gauge, which depends on no centre",
    ),
    ("excited_states.states[].excitations[].from", "", "occupied orbital, from 0; those of at least 5 %"),
    ("excited_states.states[].excitations[].to", "", "empty orbital, from 0"),
    ("excited_states.states[].excitations[].electron", "", "`alpha` or `beta`; for unrestricted orbitals"),
    ("excited_states.states[].excitations[].weight", "", "share of the state; all shares add up to 1"),
    ("optimization.target", "", "as asked for"),
    ("optimization.state", "", "the excited state optimized: its number at the start; `null` for the ground state"),
    (
        "optimization.final_state",
        "",
        "its number at the end, where states may have crossed; `null` if it is not clearly one of `excited_states`",
    ),
    ("optimization.state_overlap", "", "overlap of that state with the one followed; 1 is the same"),
    (
        "optimization.excitation_energy",
        "hartree",
        "of the state optimized above the ground state, at the final geometry. In a solvent it is that in equilibrium, \
         which `optimization.energy` includes, and lower than the vertical one of the same state in `excited_states`",
    ),
    ("optimization.convergence", "", "as asked for, or the default"),
    ("optimization.geometries", "", "geometries computed so far, without those of the check"),
    (
        "optimization.energy",
        "hartree",
        "energy of the last geometry, of the state optimized; at the end that of the best one",
    ),
    ("optimization.largest_gradient", "hartree/bohr", "largest component there"),
    ("optimization.geometries_of_check", "", "geometries computed to tell a minimum from a saddle point"),
    ("optimization.stationary_point", "", "`minimum`, or what else it ended at; `null` if it was not checked"),
    ("optimization.lowest_curvature", "hartree/bohr²", "lowest curvature found by the check, or `null`"),
    ("optimization.saddle_points_left", "", "saddle points it came to and left"),
    ("optimization.scf_iterations", "", "SCF iterations of all geometries"),
    ("optimization.coordinates", "", "the coordinates it ended in: `internal` or `cartesian`"),
    ("optimization.broken_bonds[][]", "", "pairs of atoms bonded only at the start"),
    ("optimization.formed_bonds[][]", "", "pairs of atoms bonded only at the end"),
    ("optimization.constraints[].coordinate", "", "`distance`, `angle`, `dihedral`, `x`, `y` or `z`"),
    ("optimization.constraints[].atoms[]", "", "its atoms, from 0"),
    ("optimization.constraints[].value", "Å or degree", "value at the end"),
    ("optimization.constraints[].force", "hartree per bohr or radian", "slope of the energy along it"),
    ("array_file", "", "name of the file with the arrays"),
    ("arrays.*.shape[]", "", "its dimensions"),
    ("arrays.*.unit", "", "its unit"),
    ("arrays.*.about", "", "what it is"),
];

/// Every array: name, dimensions, unit, meaning.
pub const ARRAYS: &[(&str, &str, &str, &str)] = &[
    ("papers", "papers", "", "DOIs of the papers whose algorithms and basis sets the calculation used so far; to cite"),
    ("forces", "atoms, 3", "hartree/bohr", "forces on the atoms"),
    ("hessian", "3 atoms, 3 atoms", "hartree/bohr²", "second derivatives; x, y, z of atom 0, then of atom 1, …"),
    ("orbital_energies", "orbitals", "hartree", "energies of the orbitals, ascending; those of α electrons for UHF"),
    ("orbital_energies_beta", "orbitals", "hartree", "energies of the orbitals of β electrons; for UHF"),
    ("mulliken_charges", "atoms", "e", "Mulliken charges"),
    ("mayer_bond_orders", "atoms, atoms", "", "Mayer bond orders; 0 on the diagonal"),
    ("wiberg_bond_orders", "atoms, atoms", "", "Wiberg bond orders; 0 on the diagonal"),
    ("ir_frequencies", "modes", "cm⁻¹", "harmonic frequencies, ascending; imaginary ones as negative numbers"),
    ("hirshfeld_charges", "atoms", "e", "Hirshfeld charges"),
    (
        "electrostatic_potential",
        "points",
        "hartree/e",
        "electrostatic potential at the points asked for, in their order",
    ),
    (
        "electric_field_gradients",
        "atoms, 3, 3",
        "hartree/(e·bohr²)",
        "second derivatives of the electrostatic potential at the nuclei, each without its own part and the trace",
    ),
    ("ir_intensities", "modes", "km/mol", "integrated infrared absorption of each of `ir_frequencies`"),
    (
        "raman_activities",
        "modes",
        "Å⁴/dalton",
        "Raman activity of each of `ir_frequencies`, 45 a′² + 7 γ′² of the static polarizability",
    ),
    ("depolarization_ratios", "modes", "", "3 γ′² / (45 a′² + 4 γ′²), for linearly polarized light"),
    ("normal_modes", "modes, atoms, 3", "", "displacements of the atoms in each mode, x, y, z; each normalized to 1"),
    ("reduced_masses", "modes", "dalton", "of the normal modes"),
    (
        "transition_dipoles_length",
        "states, 3",
        "e·bohr",
        "⟨0|r|n⟩ of the excited states; their sign is arbitrary, but the same in the three arrays",
    ),
    ("transition_dipoles_velocity", "states, 3", "1/bohr", "⟨0|∇|n⟩"),
    ("transition_dipoles_magnetic", "states, 3", "", "⟨0|r × ∇|n⟩ about the centre of the nuclear charge"),
    ("wavelengths", "wavelengths", "nm", "of the light of the next four arrays"),
    (
        "optical_rotations",
        "wavelengths",
        "deg/(dm·g/mL)",
        "specific rotation of an isotropic sample: of the molecule in its solvent if there is one, else of the molecule \
         alone; without a factor for the field of light in a medium, such as Lorentz's",
    ),
    ("circular_dichroism", "wavelengths", "L/(mol·cm)", "electronic circular dichroism Δε = ε_L − ε_R"),
    (
        "optical_rotation_beta",
        "wavelengths, 2",
        "atomic units",
        "β, a third of the trace of the tensor, real and imaginary part; both arrays above are proportional to it",
    ),
    (
        "optical_rotation_tensors",
        "wavelengths, 2, 3, 3",
        "atomic units",
        "G, real and imaginary part: rows electric, columns magnetic field; about the centre of the nuclear charge, \
         which its elements depend on, unlike its trace",
    ),
    ("nmr_shieldings", "atoms", "ppm", "isotropic NMR shieldings: a third of the trace of the tensors"),
    ("nmr_shielding_tensors", "atoms, 3, 3", "ppm", "rows: direction of the field; columns: of the nuclear moment"),
    ("nmr_spin_shielding_tensors", "atoms, 3, 3", "ppm", "the part of the unpaired electrons in them; for open shells"),
    ("atomic_numbers", "atoms", "", "the elements, with [optimize]"),
    ("positions", "atoms, 3", "Å", "the last geometry, with [optimize]; at the end the best one"),
    ("trajectory_positions", "geometries, atoms, 3", "Å", "every geometry on the way, with [optimize]"),
    ("trajectory_energies", "geometries", "hartree", "their energies"),
    ("trajectory_forces", "geometries, atoms, 3", "hartree/bohr", "their forces"),
];

/// The result files of a calculation while it runs.
pub struct Report {
    summary: Json,
    arrays: Vec<(&'static str, Vec<usize>, Data)>,
    path: PathBuf,
    start: Instant,
}

impl Report {
    /// The summary goes to `path`, the arrays next to it. Starts the log of events and the list of papers.
    pub fn new(path: &Path) -> Report {
        events::start();
        papers::clear();
        let mut r = Report { summary: json!({}), arrays: Vec::new(), path: path.into(), start: Instant::now() };
        r.set("status", "running");
        r.set("errors", json!([]));
        r.set("version", env!("CARGO_PKG_VERSION"));
        r
    }

    /// The file next to the summary with another extension.
    pub fn beside(&self, extension: &str) -> PathBuf {
        self.path.with_extension(extension)
    }

    /// Sets the field at `path` (`scf.iterations`).
    pub fn set(&mut self, path: &str, value: impl Into<Json>) {
        let known =
            |f: &str| f == path || f.strip_prefix(path).is_some_and(|rest| rest.starts_with("[]") || rest == ".*");
        assert!(FIELDS.iter().any(|f| known(f.0)), "{path} is not declared");
        let mut at = &mut self.summary;
        for key in path.split('.') {
            at = &mut at[key];
        }
        *at = value.into();
    }

    pub fn array(&mut self, name: &str, shape: Vec<usize>, data: Data) {
        let declared = ARRAYS.iter().find(|a| a.0 == name).unwrap_or_else(|| panic!("array {name} is not declared"));
        self.arrays.retain(|a| a.0 != name);
        self.arrays.push((declared.0, shape, data));
    }

    /// The model, the molecule and the limits (memory, disk, cores).
    pub fn request(&mut self, r: &Request, basis_functions: usize, limits: (u64, u64, usize)) {
        self.set("input.method", r.method.as_str());
        if let (Some(given), Some(f)) = (&r.functional_given, r.functional) {
            let table =
                |parts: Vec<(&str, f64)>| Json::Object(parts.iter().map(|p| (p.0.into(), p.1.into())).collect());
            self.set(
                "input.functional",
                match given {
                    Mix::Shorthand(name) => name.as_str().into(),
                    Mix::Weights(parts) => table(parts.iter().map(|p| (p.0.as_str(), p.1)).collect()),
                },
            );
            self.set("input.functional_components", table(f.components.iter().map(|c| (c.0.name, c.1)).collect()));
            self.set("input.exact_exchange", f.exact_exchange);
            self.set("input.libxc", crate::xc::RELEASE);
        }
        self.set("input.basis", r.basis.as_str());
        self.set("input.accuracy", r.accuracy_name());
        if let Some(s) = r.solvent {
            self.set("input.solvent", s.name);
            for (name, x) in [
                ("epsilon", s.epsilon),
                ("refractive_index", s.n),
                ("acidity", s.alpha),
                ("basicity", s.beta),
                ("surface_tension", s.gamma),
                ("aromaticity", s.phi),
                ("halogenicity", s.psi),
            ] {
                self.set(&format!("input.solvent_parameters.{name}"), x);
            }
        }
        self.set("input.charge", r.molecule.charge);
        self.set("input.multiplicity", r.molecule.multiplicity);
        self.set("input.assumed", json!(r.assumed));
        self.set("limits.memory_bytes", limits.0);
        self.set("limits.disk_bytes", limits.1);
        self.set("limits.cores", limits.2);
        self.set("system.atoms", r.molecule.natm());
        self.set("system.electrons", r.molecule.nelec());
        self.set("system.basis_functions", basis_functions);
        if let Some(g) = &r.geometry {
            self.set("optimization.target", "minimum");
            self.set("optimization.convergence", g.convergence_name());
            self.set("optimization.state", g.state);
            let numbers = r.molecule.symbols.iter().map(|s| atomic_number(s).expect("validated").into());
            self.array("atomic_numbers", vec![r.molecule.natm()], Data::I64(numbers.collect()));
        }
    }

    /// The requested properties, from the values of their nodes of the plan.
    pub fn properties(&mut self, r: &Request, values: &[(Kind, Value)]) {
        for p in &r.properties {
            let value = values.iter().find(|(k, _)| Some(*k) == p.target).map(|(_, v)| v);
            match (p.name, value) {
                ("energy", Some(Value::Scf(s))) => {
                    self.set("scf.reference", s.reference.name(r.theory()));
                    self.set("scf.energy_model", s.model.repulsion.name());
                    self.set("scf.iterations", s.iterations);
                    self.set("scf.alpha_electrons", r.molecule.nalpha());
                    self.set("scf.beta_electrons", r.molecule.nbeta());
                    if s.reference != crate::input::Reference::Restricted {
                        self.set("scf.s_squared", s.s2);
                    }
                    self.set("properties.energy.value", s.energy);
                    self.set("properties.energy.unit", "hartree");
                    self.set("properties.energy.one_electron", s.e_one);
                    if let Some(xc) = &s.xc {
                        self.set("properties.energy.exchange_correlation", xc.energy);
                    }
                    self.set("properties.energy.two_electron", s.e_two);
                    self.set("properties.energy.nuclear_repulsion", s.enuc);
                    if let Some(solvent) = &s.solvent {
                        self.set("properties.energy.solvent_electrostatic", solvent.electrostatic);
                        self.set("properties.energy.solvent_cds", solvent.field.cds);
                    }
                }
                ("forces", Some(Value::Gradient { gradient, .. })) => {
                    self.set("properties.forces.array", "forces");
                    self.set("properties.forces.unit", "hartree/bohr");
                    self.set("properties.forces.largest", largest(gradient.as_flattened()));
                    let forces = gradient.as_flattened().iter().map(|g| -g).collect();
                    self.array("forces", vec![gradient.len(), 3], Data::F64(forces));
                }
                ("hessian", Some(Value::Hessian { hessian, .. })) => {
                    self.set("properties.hessian.array", "hessian");
                    self.set("properties.hessian.unit", "hartree/bohr²");
                    let n = hessian.nrows();
                    self.array("hessian", vec![n, n], Data::F64(rows(hessian)));
                }
                ("orbital_energies", Some(Value::Scf(s))) => {
                    let (a, b) = (&s.mo_energy, s.beta.as_ref().map(|b| &b.0));
                    let (na, nb) = (r.molecule.nalpha(), r.molecule.nbeta());
                    // ROHF has one set, of which the first nα are occupied.
                    let sets = [(Some(a), na), (b, nb)];
                    let of = |k: fn(usize) -> Option<usize>| {
                        sets.iter().filter_map(move |(e, n)| e.and_then(|e| e.get(k(*n)?).copied()))
                    };
                    self.set("properties.orbital_energies.array", "orbital_energies");
                    self.set("properties.orbital_energies.unit", "hartree");
                    self.set("properties.orbital_energies.highest_occupied", of(|n| n.checked_sub(1)).reduce(f64::max));
                    self.set("properties.orbital_energies.lowest_unoccupied", of(Some).reduce(f64::min));
                    self.array("orbital_energies", vec![a.len()], Data::F64(a.clone()));
                    if let Some(b) = b {
                        self.array("orbital_energies_beta", vec![b.len()], Data::F64(b.clone()));
                    }
                }
                (_, Some(Value::Property(value, _))) => self.property(p.target.expect("requested"), value),
                (name, _) => unreachable!("{name} has no output"),
            }
        }
        if let Some((_, Value::Property(value, _))) = values.iter().find(|(k, _)| *k == Kind::ExcitedStates) {
            self.property(Kind::ExcitedStates, value);
        }
    }

    /// Adds a geometry on the way of an optimization, and writes the files.
    pub fn step(&mut self, m: &Molecule, energy: f64, gradient: &[f64]) -> Result<(), String> {
        let mut add = |name: &str, each: Vec<usize>, numbers: Vec<f64>| {
            let (n, mut all) = match self.arrays.iter().position(|a| a.0 == name).map(|i| self.arrays.remove(i)) {
                Some((_, shape, Data::F64(all))) => (shape[0], all),
                _ => (0, Vec::new()),
            };
            all.extend(numbers);
            self.array(name, [&[n + 1][..], &each].concat(), Data::F64(all));
            n + 1
        };
        let natm = m.natm();
        add("trajectory_positions", vec![natm, 3], angstrom(m));
        add("trajectory_forces", vec![natm, 3], gradient.iter().map(|g| -g).collect());
        let n = add("trajectory_energies", vec![], vec![energy]);
        self.array("positions", vec![natm, 3], Data::F64(angstrom(m)));
        self.set("optimization.geometries", n);
        self.set("optimization.energy", energy);
        self.set("optimization.largest_gradient", largest(gradient));
        self.save()
    }

    /// The end of an optimization.
    pub fn optimized(&mut self, found: &Optimized, asked: &Geometry) {
        let o = &found.outcome;
        self.array("positions", vec![found.molecule.natm(), 3], Data::F64(angstrom(&found.molecule)));
        self.set("optimization.geometries", o.evaluations);
        self.set("optimization.energy", o.energy);
        self.set("optimization.largest_gradient", largest(&o.gradient));
        self.set("optimization.geometries_of_check", o.check_evaluations);
        self.set("optimization.stationary_point", o.minimum.map(|m| format!("{:?}", m.nature).to_lowercase()));
        self.set("optimization.lowest_curvature", o.minimum.map(|m| m.curvature));
        self.set("optimization.saddle_points_left", o.saddles_left);
        if let Some(state) = &found.state {
            self.set("optimization.final_state", state.number);
            self.set("optimization.state_overlap", state.overlap);
            self.set("optimization.excitation_energy", state.energy);
        }
        self.set("optimization.scf_iterations", found.scf_iterations.iter().sum::<usize>());
        self.set("optimization.coordinates", format!("{:?}", o.coordinates).to_lowercase());
        self.set("optimization.broken_bonds", json!(o.broken));
        self.set("optimization.formed_bonds", json!(o.formed));
        let constraints: Vec<Json> = asked
            .constraints
            .iter()
            .zip(&o.constraints)
            .map(|(c, (value, force))| {
                json!({ "coordinate": c.what.name(), "atoms": c.what.atoms(),
                        "value": value * c.what.unit().0, "force": force })
            })
            .collect();
        self.set("optimization.constraints", constraints);
    }

    pub fn fail(&mut self, errors: Vec<String>) {
        self.set("status", "failed");
        self.set("errors", errors);
    }

    /// Writes both files as they are now: each appears complete, the arrays before the summary that names them.
    pub fn save(&mut self) -> Result<(), String> {
        let events = events::all();
        let of = |kind: &str| -> Vec<Json> {
            events.iter().filter(|e| e["event"] == kind).map(|e| e["message"].clone()).collect()
        };
        self.set("warnings", of("warning"));
        self.set("recommendations", of("recommendation"));
        self.set("wall_s", self.start.elapsed().as_secs_f64());
        let dois: Vec<String> = papers::all_used().iter().map(|p| p.doi().to_string()).collect();
        self.array("papers", vec![dois.len()], Data::Text(dois));
        let archive = self.beside("npz");
        self.set("array_file", archive.file_name().map(|n| n.to_string_lossy().into_owned()));
        self.summary["arrays"] = json!({});
        for (name, shape, _) in &self.arrays {
            let (_, _, unit, about) = ARRAYS.iter().find(|a| a.0 == *name).expect("declared");
            self.summary["arrays"][*name] = json!({ "shape": shape, "unit": unit, "about": about });
        }
        let mut files: Vec<(String, Vec<u8>)> =
            self.arrays.iter().map(|(name, shape, data)| (format!("{name}.npy"), npz::npy(shape, data))).collect();
        files.push((EVENTS.into(), events.iter().flat_map(|e| format!("{e}\n").into_bytes()).collect()));
        replace(&archive, &npz::zip(&files)?)?;
        replace(&self.path, format!("{:#}\n", self.summary).as_bytes())
    }
}

/// The numbers of a matrix, row by row.
fn rows(m: &faer::Mat<f64>) -> Vec<f64> {
    (0..m.nrows()).flat_map(|i| (0..m.ncols()).map(move |j| m[(i, j)])).collect()
}

/// Writes a file so that it is never seen half-written.
fn replace(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut partial = path.as_os_str().to_owned();
    partial.push(".partial");
    let written = std::fs::write(&partial, bytes).and_then(|_| std::fs::rename(&partial, path));
    written.map_err(|e| format!("cannot write {}: {e}", path.display()))
}

fn largest(numbers: &[f64]) -> f64 {
    numbers.iter().fold(0f64, |m, g| m.max(g.abs()))
}

fn angstrom(m: &Molecule) -> Vec<f64> {
    m.coords_bohr.as_flattened().iter().map(|x| x * ANGSTROM_PER_BOHR).collect()
}
