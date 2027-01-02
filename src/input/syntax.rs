//! The syntax: every section, field, value and property of the input, declared once. The reader, the messages
//! and the documentation are made from this file. Why it is so: `intent.md`.

use super::field::{About, Checked, Field, Later, Named, section};
use super::values::{
    Angle, AtLeast, Atom, Atoms, Basis, Count, Distance, Functional, Multiplicity, Nothing, Points, Position, Positive,
    Range, ReferenceShieldings, Requested, Share, Solvent, SolventName, System, Torsion, Xyz,
};
use crate::hf::excited::{Method as Excitation, Spins};
use crate::opt::Convergence;
use crate::planner::{Accuracy, Kind};

/// An input in the documentation.
pub const EXAMPLE: &str = r#"method = "hf"
basis = "cc-pvdz"

[optimize]                       # leave out to keep the geometry as given
distances = [{ atoms = [0, 1], value = 0.98 }]

[properties]                     # the energy is always computed
forces = true
orbital_energies = true

[molecule]
xyz = """
O   0.000000   0.000000   0.117300
H   0.000000   0.757200  -0.469200
H   0.000000  -0.757200  -0.469200
"""
"#;

section! {
    /// The whole input.
    Input in Nothing {
        /// The model of the electrons.
        method: Checked<Method>;
        /// The exchange-correlation functional: for the Kohn-Sham methods, which need one, and for no other. A shorthand,
        /// which means what it does in PySCF: `"svwn"` (exchange of the uniform electron gas, with the correlation VWN5),
        /// `"pbe"` or `"pbe0"`. Or a table of functionals by their names in libxc, each with its weight:
        /// `{ gga_x_pbe = 0.75, gga_c_pbe = 1.0, hf = 0.25 }`, where `hf` is exact exchange. So far there are energies,
        /// forces, Hessians, optimizations of the geometry, vibrational frequencies with infrared intensities and
        /// thermochemistry, in the gas phase and in solvents.
        functional: Option<Functional> = None, "none";
        /// The basis set. Append `:cart` for Cartesian functions. Files are found from the input.
        basis: Checked<Basis>;
        /// How accurate the results have to be. Every threshold follows from it.
        accuracy: Checked<Accuracy> = Checked(Some(Accuracy::Chemical)), "\"chemical\"";
        /// The molecule.
        molecule: Checked<Molecule>;
        /// What surrounds the molecule.
        environment: Checked<Environment> = Checked(Some(Environment { solvent: None })), "";
        /// Moves the atoms first. The properties are then those of the final geometry.
        optimize: Option<Later<System, Optimize>> = None, "";
        /// Electronically excited states, at the final geometry. In a solvent, whose molecules have no time to move: the
        /// orbitals are those of the ground state in the solvent, and to the excitation it answers with its electrons
        /// alone, by linear response with the square of its refractive index as dielectric constant. (Triplets of closed
        /// shells get no such answer.)
        excited_states: Option<Checked<ExcitedStates>> = None, "none";
        /// What to compute besides the energy.
        properties: Checked<Requested> = Checked(Some(Requested::default())), "";
    }
}

section! {
    /// The molecule.
    Molecule in Nothing {
        /// The atoms, one per line, or an XYZ file, found from the input. The first two lines of an XYZ
        /// file (number of atoms, comment) can be left out here. `2H` in place of `H` is an isotope; without a
        /// number it is the most abundant one.
        xyz: Checked<Xyz>;
        /// The total charge.
        charge: Checked<i32> = Checked(Some(0)), "0";
        /// 2S + 1: 1 is a singlet, 2 a doublet, 3 a triplet.
        multiplicity: Option<Checked<Multiplicity>> = None, "the lowest possible: 1 or 2";
    }
}

section! {
    /// What surrounds the molecule. Without it, nothing does: it is a gas at low pressure.
    Environment in Nothing {
        /// The solvent, by one of the names below. It is a continuum around the molecule, as in the SMD model: the
        /// charge it is polarized to, and what it costs to make room in it, count in every energy and its derivatives.
        /// All properties are available. The solvent answers with its static dielectric constant to nuclei, electrons,
        /// moving atoms, uniform fields and states that are optimized, and with the square of its refractive index to light
        /// and vertical excitations.
        ///
        /// A solvent argo does not know, such as a mixture, is given by its parameters in place of the name.
        solvent: Option<Solvent> = None, "none";
    }
}

section! {
    /// A solvent by its parameters in the SMD model.
    SolventParameters in Nothing {
        /// What results call it. Not the name of a solvent argo knows.
        name: SolventName = SolventName("custom".into()), "\"custom\"";
        /// The static dielectric constant.
        epsilon: AtLeast<1>;
        /// The refractive index. Its square is the dielectric constant for light and vertical excitations.
        refractive_index: AtLeast<1>;
        /// Acidity in hydrogen bonds, Abraham's Σα₂: 0 for a solvent that donates none.
        acidity: AtLeast<0>;
        /// Basicity in hydrogen bonds, Abraham's Σβ₂: 0 for a solvent that accepts none.
        basicity: AtLeast<0>;
        /// The surface tension of the liquid in cal/(mol·Å²): 1.4393 times that in mN/m.
        surface_tension: AtLeast<0>;
        /// The share of aromatic carbon among the atoms other than hydrogen.
        aromaticity: Share = Share(0.0), "0";
        /// The share of F, Cl and Br among the atoms other than hydrogen.
        halogenicity: Share = Share(0.0), "0";
    }
}

section! {
    /// An optimization of the geometry. Coordinates in the lists keep their value, or are driven to a given one.
    Optimize in System {
        /// What to look for.
        target: Target = Target::Minimum, "\"minimum\"";
        /// The excited state to optimize: its number at the start geometry, from 1 for the lowest, singlets and triplets
        /// counted together. `[excited_states]` says how it is computed, with a `count` of at least this number. From
        /// there the optimization follows the kind of excitation, so the number may be another one at the end.
        /// `[properties]` are still those of the ground state, at the final geometry. In a solvent, that is in equilibrium
        /// with the state on the way (linear response with the static dielectric constant, in energies and gradients
        /// alike); the states listed at the end are vertical ones again.
        state: Option<Count> = None, "the ground state";
        /// How well the geometry has to be converged.
        convergence: Convergence = Convergence::Tight, "\"tight\"";
        /// Atoms that stay where they are.
        fixed_atoms: Vec<Atom> = Vec::new(), "[]";
        /// Positions of atoms along an axis.
        positions: Vec<FixedPosition> = Vec::new(), "[]";
        /// Distances between two atoms.
        distances: Vec<FixedDistance> = Vec::new(), "[]";
        /// Angles i-j-k at atom j.
        angles: Vec<FixedAngle> = Vec::new(), "[]";
        /// Torsion angles i-j-k-l about the bond j-k.
        dihedrals: Vec<FixedDihedral> = Vec::new(), "[]";
    }
}

section! {
    FixedPosition in System {
        /// The atom.
        atom: Atom;
        /// The axis.
        axis: Axis;
        /// Where to move it.
        value: Option<Position> = None, "the present one";
    }
}

section! {
    FixedDistance in System {
        /// The two atoms.
        atoms: Atoms<2>;
        /// The distance to go to.
        value: Option<Distance> = None, "the present one";
    }
}

section! {
    FixedAngle in System {
        /// The three atoms.
        atoms: Atoms<3>;
        /// The angle to go to.
        value: Option<Angle> = None, "the present one";
    }
}

section! {
    FixedDihedral in System {
        /// The four atoms.
        atoms: Atoms<4>;
        /// The torsion angle to go to.
        value: Option<Torsion> = None, "the present one";
    }
}

section! {
    /// Excited states of the Hartree-Fock solution, those of lowest energy.
    ExcitedStates in Nothing {
        /// How they are computed.
        method: Excitation;
        /// How many: of each spin, where singlets and triplets are apart. States of the same energy as the last one
        /// come in addition.
        count: Count;
        /// Which spins, for closed shells with restricted orbitals. (States of unrestricted ones have no definite
        /// spin.)
        spin: Option<Spins> = None, "\"singlet\"";
    }
}

section! {
    /// Temperature and pressure of the thermochemistry. The number of rotations that leave the molecule as it is
    /// follows from its geometry and isotopes. The free energy depends on the pressure by the entropy of the translation:
    /// in a solvent, that of an ideal gas at 1 mol/L is the usual standard state of solutions.
    Conditions in Nothing {
        /// The temperature (K).
        temperature: Positive = Positive(298.15), "298.15";
        /// The pressure (atm).
        pressure: Option<Positive> = None, "1; in a solvent that of 1 mol/L, c R T (24.47 at 298.15 K)";
    }
}

section! {
    /// Where the electrostatic potential is wanted.
    Potential in Nothing {
        /// The points.
        points: Points;
    }
}

section! {
    /// The light of the optical rotation and the circular dichroism.
    Rotation in Nothing {
        /// The wavelengths (nm), in place of a range.
        wavelengths_nm: Option<Vec<Positive>> = None, "";
        /// The first and last wavelength and the step between them (nm).
        range_nm: Option<Range> = None, "the visible, [380, 780, 10], and the sodium D line, 589.3";
        /// The width of the lines of the excitations (eV): half of that at half their height. It keeps the rotation finite
        /// where the molecule absorbs.
        broadening_ev: Positive = Positive(0.1), "0.1";
    }
}

section! {
    /// What NMR shifts are counted from.
    Shieldings in Nothing {
        /// Shieldings (ppm) of the nuclei of reference compounds, such as H and C of tetramethylsilane, from a calculation
        /// with the same method and basis. Elements without one get no shifts, only shieldings. Those argo has are for
        /// geometries from HF/def2-TZVP in the gas phase: without a solvent for each compound in vacuum; with any
        /// solvent for tetramethylsilane (H, C, Si) and trichlorofluoromethane (F) in chloroform, water (O) and phosphoric
        /// acid (P) in water, and nitromethane (N) in itself.
        reference_ppm: ReferenceShieldings = Default::default(), "those argo has for the basis set";
        /// Temperature (K) of the unpaired electrons of open shells, whose spins the field aligns.
        temperature: Positive = Positive(298.15), "298.15";
    }
}

/// Fields and sections agreed on that do not exist yet, by their place in the input.
pub const PLANNED: &[(&str, &str)] = &[("optimize.product", "the end of a reaction path")];

/// The method, as the rest of argo knows it by its name (see [`super::Reference::of`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Method(pub &'static str);

impl Named for Method {
    const NAMES: &'static [(&'static str, Option<Self>, &'static str)] = &[
        ("hf", Some(Method("hf")), "Hartree-Fock: restricted for closed shells, unrestricted for open ones"),
        ("rhf", Some(Method("rhf")), "restricted Hartree-Fock, open-shell (ROHF) where the multiplicity asks for it"),
        ("uhf", Some(Method("uhf")), "unrestricted Hartree-Fock, also for closed shells"),
        ("rohf", Some(Method("rohf")), "the same as `rhf`"),
        (
            "ks",
            Some(Method("ks")),
            "Kohn-Sham, with the `functional` given: restricted for closed shells, unrestricted for open ones",
        ),
        ("dft", Some(Method("dft")), "the same as `ks`"),
        ("rks", Some(Method("rks")), "restricted Kohn-Sham, open-shell (ROKS) where the multiplicity asks for it"),
        ("uks", Some(Method("uks")), "unrestricted Kohn-Sham, also for closed shells"),
        ("roks", Some(Method("roks")), "the same as `rks`"),
    ];
}

impl Named for Accuracy {
    const NAMES: &'static [(&'static str, Option<Self>, &'static str)] = &[
        (
            "screening",
            Some(Accuracy::Screening),
            "to rank many candidates quickly by their energies; other properties may be rougher",
        ),
        ("chemical", Some(Accuracy::Chemical), "for reaction and conformer energies"),
        ("spectroscopic", Some(Accuracy::Spectroscopic), "tight, for frequencies and spectra"),
    ];
}

impl Named for Excitation {
    const NAMES: &'static [(&'static str, Option<Self>, &'static str)] = &[
        ("tdhf", Some(Excitation::Tdhf), "time-dependent Hartree-Fock (the random-phase approximation)"),
        (
            "cis",
            Some(Excitation::Cis),
            "configuration interaction of single excitations: TD-HF in the Tamm-Dancoff approximation",
        ),
        ("tddft", None, "time-dependent density functional theory"),
        ("tddft-tda", None, "the same in the Tamm-Dancoff approximation"),
    ];
}

impl Named for Spins {
    const NAMES: &'static [(&'static str, Option<Self>, &'static str)] = &[
        ("singlet", Some(Spins::Singlet), "singlets"),
        ("triplet", Some(Spins::Triplet), "triplets"),
        ("both", Some(Spins::Both), "singlets and triplets"),
    ];
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Target {
    Minimum,
}

impl Named for Target {
    const NAMES: &'static [(&'static str, Option<Self>, &'static str)] = &[
        ("minimum", Some(Target::Minimum), "the nearest minimum of the energy"),
        ("transition_state", None, "the nearest saddle point of first order"),
        ("reaction_path", None, "the path of least energy to a product"),
    ];
}

impl Named for Convergence {
    const NAMES: &'static [(&'static str, Option<Self>, &'static str)] = &[
        ("loose", Some(Convergence::Loose), "for screening"),
        ("tight", Some(Convergence::Tight), "the usual choice"),
        ("verytight", Some(Convergence::VeryTight), "before a Hessian"),
    ];
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Axis {
    X,
    Y,
    Z,
}

impl Named for Axis {
    const NAMES: &'static [(&'static str, Option<Self>, &'static str)] =
        &[("x", Some(Axis::X), ""), ("y", Some(Axis::Y), ""), ("z", Some(Axis::Z), "")];
}

/// Properties that take a table of parameters in place of `true`, whether they need it, and its fields.
pub const PARAMETERS: &[(&str, bool, fn() -> Vec<About>)] = &[
    ("thermochemistry", false, <Conditions as Field<Nothing>>::fields),
    ("electrostatic_potential", true, <Potential as Field<Nothing>>::fields),
    ("optical_rotation", false, <Rotation as Field<Nothing>>::fields),
    ("nmr.shieldings", false, <Shieldings as Field<Nothing>>::fields),
];

/// A property, or one flavour of it.
#[derive(Debug, PartialEq)]
pub struct Property {
    pub name: &'static str,
    pub flavour: Option<&'static str>,
    /// The planner's node that holds it; none if it is planned.
    pub target: Option<Kind>,
    pub about: &'static str,
}

const fn property(name: &'static str, flavour: &'static str, target: Option<Kind>, about: &'static str) -> Property {
    Property { name, flavour: if flavour.is_empty() { None } else { Some(flavour) }, target, about }
}

/// All properties. Of those with flavours, the first one is the default.
pub const PROPERTIES: &[Property] = &[
    property("energy", "", Some(Kind::Scf), "Total energy and its parts. Always computed, asked for or not."),
    property("forces", "", Some(Kind::Gradient), "Forces on the atoms."),
    property("hessian", "", Some(Kind::Hessian), "Second derivatives of the energy with respect to the positions."),
    property("orbital_energies", "", Some(Kind::Scf), "Energies of all orbitals."),
    property(
        "solvation_free_energy",
        "",
        Some(Kind::SolvationFreeEnergy),
        "Free energy of solvation, by a second calculation in the gas phase; needs `environment.solvent`.",
    ),
    property(
        "dipole",
        "",
        Some(Kind::Dipole),
        "Dipole moment about the centre of the nuclear charge (matters for ions).",
    ),
    property(
        "quadrupole",
        "",
        Some(Kind::Quadrupole),
        "Second moments of the charge about its nuclear centre, with their trace.",
    ),
    property(
        "polarizability",
        "static",
        Some(Kind::Polarizability),
        "Polarizability at frequency zero. In a solvent: of the dipole of the molecule in a field that acts on the molecule \
         alone, with the solvent fully relaxed at its static dielectric constant and without a correction for the \
         field in the cavity.",
    ),
    property("polarizability", "dynamic", None, "Polarizability at given wavelengths."),
    property(
        "hyperpolarizability",
        "",
        Some(Kind::Hyperpolarizability),
        "First hyperpolarizability at frequency zero, in a solvent as `polarizability.static`.",
    ),
    property("ir_frequencies", "", Some(Kind::Frequencies), "Harmonic vibrational frequencies and normal modes."),
    property(
        "ir_spectrum",
        "harmonic",
        Some(Kind::InfraredSpectrum),
        "Vibrational frequencies and infrared intensities.",
    ),
    property("ir_spectrum", "anharmonic", None, "The same with anharmonic corrections."),
    property(
        "raman_spectrum",
        "",
        Some(Kind::RamanSpectrum),
        "Raman activities and depolarization ratios of the harmonic frequencies, in a solvent from polarizabilities \
             as those of `polarizability.static`.",
    ),
    property(
        "thermochemistry",
        "",
        Some(Kind::Thermochemistry),
        "Zero-point energy, enthalpy, entropy and free energy of the ideal gas.",
    ),
    property(
        "nmr",
        "shieldings",
        Some(Kind::NmrShieldings),
        "NMR shieldings of all nuclei, and the signals they give: shifts and intensities.",
    ),
    property("nmr", "couplings", None, "Spin-spin couplings of all nuclei."),
    property("atomic_charges", "hirshfeld", Some(Kind::HirshfeldCharges), "Hirshfeld charges."),
    property("atomic_charges", "mulliken", Some(Kind::MullikenCharges), "Mulliken charges."),
    property("bond_orders", "mayer", Some(Kind::MayerBondOrders), "Mayer bond orders."),
    property(
        "bond_orders",
        "wiberg",
        Some(Kind::WibergBondOrders),
        "Wiberg bond orders, over symmetrically orthogonalized functions.",
    ),
    property(
        "electrostatic_potential",
        "",
        Some(Kind::ElectrostaticPotential),
        "Electrostatic potential at given points (a table, see below).",
    ),
    property(
        "electric_field_gradients",
        "",
        Some(Kind::FieldGradients),
        "Electric field gradients at all nuclei, without their trace.",
    ),
    property(
        "optical_rotation",
        "",
        Some(Kind::OpticalRotation),
        "Optical rotation and electronic circular dichroism of TD-HF over the visible, or at given wavelengths. In a \
         solvent: of the molecule in equilibrium with it, while only the solvent's electrons follow the light (the square \
         of its refractive index as dielectric constant).",
    ),
    property("magnetizability", "", None, "Magnetizability."),
];
