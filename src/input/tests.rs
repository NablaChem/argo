//! What the input means, and what is said about wrong ones (see `intent.md` and docs/specs.md, law 15).

use super::*;
use crate::manual::markdown;

/// An input with these lines instead of `forces = true`.
fn with(lines: &str) -> String {
    format!(
        "method = \"hf\"\nbasis = \"sto-3g\"\n{lines}\n[molecule]\nxyz = \"\"\"\n\
         H 0.9 0.8 0.4\nO 0 0.7 0\nO 0 -0.7 0\nH -0.9 -0.8 0.4\n\"\"\"\n"
    )
}

/// Every problem as `line:column: key: message`.
fn problems(text: &str) -> Vec<String> {
    match parse(text) {
        Ok(_) => Vec::new(),
        Err(p) => p.lines("").iter().map(|l| l.trim_start_matches(':').to_string()).collect(),
    }
}

/// The only problem of an input.
fn problem(text: &str) -> String {
    let all = problems(text);
    assert_eq!(all.len(), 1, "{all:#?}\nin\n{text}");
    all[0].clone()
}

fn names(r: &Request) -> Vec<&'static str> {
    r.properties.iter().map(|p| p.name).collect()
}

#[test]
fn the_example_of_the_documentation() {
    let r = parse(EXAMPLE).unwrap();
    assert_eq!((r.method.as_str(), r.basis.as_str(), r.accuracy), ("hf", "cc-pvdz", Accuracy::Chemical));
    assert_eq!(names(&r), ["energy", "forces", "orbital_energies"]);
    assert_eq!(r.targets(), [Kind::Scf, Kind::Gradient]);
    assert_eq!(r.molecule.symbols, ["O", "H", "H"]);
    assert_eq!((r.molecule.charge, r.molecule.multiplicity, r.molecule.nelec()), (0, 1, 10));
    assert_eq!(r.assumed, ["molecule.charge", "molecule.multiplicity"]);
    let target = Some(0.98 / ANGSTROM_PER_BOHR);
    let constraints = vec![Constraint { what: Internal::Distance(0, 1), target }];
    assert_eq!(r.geometry, Some(Geometry { convergence: Convergence::Tight, constraints, state: None }));
}

#[test]
fn the_energy_is_always_computed_and_first() {
    for (lines, expected) in [
        ("", &["energy"][..]),
        ("properties.energy = true", &["energy"]),
        ("properties = { hessian = true, energy = true }", &["energy", "hessian"]),
    ] {
        assert_eq!(names(&parse(&with(lines)).unwrap()), expected, "{lines}");
    }
}

#[test]
fn accuracy_and_method_by_name() {
    for (name, accuracy) in [
        ("screening", Accuracy::Screening),
        ("chemical", Accuracy::Chemical),
        ("spectroscopic", Accuracy::Spectroscopic),
    ] {
        assert_eq!(parse(&with(&format!("accuracy = \"{name}\""))).unwrap().accuracy, accuracy);
    }
    assert!(problem(&with("accuracy = \"sloppy\"")).contains("known: screening, chemical, spectroscopic"));
    let method = |m: &str| with("").replace("\"hf\"", m);
    assert_eq!(parse(&method("\"UHF\"")).unwrap().molecule.reference, Reference::Unrestricted);
    assert!(problem(&method("\"uhff\"")).contains("did you mean 'uhf'?"));
    assert!(problem(&method("1")).contains("method: expected \"hf\" or"));
}

/// What is left out gets the documented default: writing it out changes nothing.
#[test]
fn documented_defaults_are_the_real_ones() {
    let explicit = "accuracy = \"chemical\"\n[optimize]\ntarget = \"minimum\"\nconvergence = \"tight\"\n\
                    fixed_atoms = []\npositions = []\ndistances = []\nangles = []\ndihedrals = []\n\
                    [excited_states]\nmethod = \"cis\"\ncount = 1\nspin = \"singlet\"\n\
                    [environment.solvent]\nepsilon = 9\nrefractive_index = 1.4\nacidity = 0\nbasicity = 0\n\
                    surface_tension = 30\nname = \"custom\"\naromaticity = 0\nhalogenicity = 0\n";
    let short = "[environment.solvent]\nepsilon = 9\nrefractive_index = 1.4\nacidity = 0\nbasicity = 0\n\
                 surface_tension = 30\n[optimize]\n[excited_states]\nmethod = \"cis\"\ncount = 1";
    let (a, b) = (parse(&with(explicit)).unwrap(), parse(&with(short)).unwrap());
    assert_eq!((a.accuracy, a.geometry, a.excited, a.solvent), (b.accuracy, b.geometry, b.excited, b.solvent));
    fn check(fields: &[field::About], text: &str) {
        for f in fields.iter().filter(|f| f.default.is_some_and(|d| d.starts_with(['"', '[']))) {
            let line = format!("{} = {}", f.name, f.default.unwrap());
            assert!(text.contains(&line), "{line}");
        }
        fields.iter().for_each(|f| check(&f.fields, text));
    }
    check(&fields(), explicit);
}

#[test]
fn charge_and_multiplicity_are_assumed_if_not_given_and_checked_if_so() {
    let oh = |lines: &str| {
        format!("method = \"hf\"\nbasis = \"sto-3g\"\n[molecule]\n{lines}\nxyz = \"\"\"\nO 0 0 0\nH 0 0 0.97\"\"\"\n")
    };
    for (lines, charge, multiplicity, assumed) in [
        ("", 0, 2, &["molecule.charge", "molecule.multiplicity"][..]),
        ("charge = -1", -1, 1, &["molecule.multiplicity"]),
        ("multiplicity = 4", 0, 4, &["molecule.charge"]),
        ("charge = -1\nmultiplicity = 3", -1, 3, &[]),
    ] {
        let r = parse(&oh(lines)).unwrap();
        assert_eq!((r.molecule.charge, r.molecule.multiplicity), (charge, multiplicity), "{lines}");
        assert_eq!(r.assumed, assumed, "{lines}");
    }
    let e = problem(&oh("multiplicity = 1"));
    assert!(e.starts_with("4:16: molecule.multiplicity: multiplicity 1 impossible with 9 electrons"), "{e}");
    let e = problem(&oh("charge = 10"));
    assert!(e.starts_with("4:10: molecule.charge: charge 10 leaves -1 electrons"), "{e}");
    assert!(problem(&oh("multiplicity = 0")).contains("0 is no multiplicity"));
    assert!(problem(&oh("charge = 0.5")).contains("molecule.charge: expected an integer, not a number"));
}

#[test]
fn positions_are_in_angstrom_and_errors_name_their_line() {
    let r = parse(&with("").replace("O 0 0.7 0", "o 0 0.529177210903 0")).unwrap();
    assert!((r.molecule.coords_bohr[1][1] - 1.0).abs() < 1e-15);
    let wrong = with("").replace("O 0 0.7 0", "O 0 0.7").replace("O 0 -0.7 0", "Xx 0 -0.7 0");
    let all = problems(&wrong);
    assert_eq!(all.len(), 2, "{all:?}");
    assert!(all[0].starts_with("7:1: molecule.xyz: expected 'symbol x y z' (Å), not 'O 0 0.7'"), "{all:?}");
    assert!(all[1].starts_with("8:1: molecule.xyz: unknown element 'Xx'"), "{all:?}");
    assert!(problem(&with("").replace("O 0 0.7 0", "O 0 nan 0")).contains("symbol x y z"));
    assert!(problem(&with("").replace("O 0 0.7 0", "O 0 -0.7 0")).contains("this atom (2) is where atom 1 is"));
}

/// A directory of its own under the system's temporary directory, removed when dropped.
struct TempDir(std::path::PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("argo-input-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        TempDir(dir)
    }

    fn write(&self, name: &str, text: &str) -> std::path::PathBuf {
        std::fs::write(self.0.join(name), text).unwrap();
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn a_geometry_file_is_found_from_the_input() {
    let dir = TempDir::new("xyz");
    let text = "method = \"hf\"\nbasis = \"sto-3g\"\nmolecule.xyz = \"H2.xyz\"\n";
    let input = dir.write("h2.toml", text);
    let e = read(&input).unwrap_err().to_string();
    assert!(e.contains("3:16: molecule.xyz: cannot read ") && e.contains("H2.xyz"), "{e}");
    for content in ["H 0 0 0\nH 0 0 0.74\n", "2\n0 0 0 0\nH 0 0 0\nH 0 0 0.74\n", "\n2\n\nH 0 0 0\nH 0 0 0.74"] {
        dir.write("H2.xyz", content);
        assert_eq!(read(&input).unwrap().molecule.natm(), 2, "{content}");
        // The same lines in the input itself.
        let inline = text.replace("\"H2.xyz\"", &format!("\"\"\"\n{content}\"\"\""));
        assert_eq!(parse(&inline).unwrap().molecule.natm(), 2, "{content}");
    }
    dir.write("H2.xyz", "3\n\nH 0 0 0\nH 0 0 0.74\n");
    let e = read(&input).unwrap_err().to_string();
    assert!(e.contains("line 1: 3 atoms announced, 2 found"), "{e}");
    dir.write("H2.xyz", "2\n\nH 0 0 0\nH 0 0\n");
    let e = read(&input).unwrap_err().to_string();
    assert!(e.contains("H2.xyz, line 4: expected 'symbol x y z'"), "{e}");
}

const STO3G: &str = include_str!("../../data/basis/sto-3g.nw");

#[test]
fn a_basis_set_file_is_found_from_the_input() {
    use crate::integrals::Basis;
    let dir = TempDir::new("basis");
    dir.write("My-Basis.nw", STO3G);
    for (suffix, pure) in [("", true), (":cart", false)] {
        let input = dir.write("a.toml", &EXAMPLE.replace("cc-pvdz", &format!("My-Basis.nw{suffix}")));
        let r = read(&input).unwrap();
        assert_eq!(r.basis, format!("{}{suffix}", dir.0.join("My-Basis.nw").display()));
        let file = Basis::new(&r.molecule, &r.basis).unwrap();
        let library = Basis::new(&r.molecule, &format!("sto-3g{suffix}")).unwrap();
        assert_eq!(file.nbf, library.nbf);
        for (a, b) in file.shells.iter().zip(&library.shells) {
            assert_eq!((a.l, a.atom, a.pure, &a.exps, &a.coefs), (b.l, b.atom, pure, &b.exps, &b.coefs));
        }
    }
    dir.write("bad.nw", "H S\n  3.4  0.15\nH X\n  1.0  1.0\n");
    let e = read(&dir.write("b.toml", &EXAMPLE.replace("cc-pvdz", "bad.nw"))).unwrap_err().to_string();
    assert!(e.contains("2:9: basis: ") && e.contains("bad.nw: line 3") && e.contains("'Element L'"), "{e}");
    let e = read(&dir.write("c.toml", &EXAMPLE.replace("cc-pvdz", "missing.nw"))).unwrap_err().to_string();
    assert!(e.contains("cannot read basis set file"), "{e}");
}

#[test]
fn the_basis_set_has_to_exist_and_cover_the_molecule() {
    let basis = |b: &str| with("").replace("sto-3g", b);
    assert_eq!(parse(&basis("CC-pVDZ")).unwrap().basis, "cc-pvdz");
    assert!(problem(&basis("cc-pvxz")).contains("2:9: basis: unknown basis set 'cc-pvxz'; known: sto-3g"));
    let e = problem(&basis("cc-pvdz").replace("O 0 0.7 0", "Xe 0 0.7 0"));
    assert!(e.starts_with("2:9: basis: ") && e.contains("no functions for Xe"), "{e}");
}

#[test]
fn coordinates_can_be_held_or_driven() {
    let constraints =
        |lines: &str| parse(&with(&format!("[optimize]\n{lines}"))).unwrap().geometry.unwrap().constraints;
    let hold = |what| Constraint { what, target: None };
    let drive = |what, target| Constraint { what, target: Some(target) };
    let bohr = |r: f64| r / ANGSTROM_PER_BOHR;
    for (line, expected) in [
        ("distances = [{ atoms = [0, 1] }]", hold(Internal::Distance(0, 1))),
        ("distances = [{ atoms = [1, 2], value = 1.5 }]", drive(Internal::Distance(1, 2), bohr(1.5))),
        ("[[optimize.distances]]\natoms = [1, 2]\nvalue = 2", drive(Internal::Distance(1, 2), bohr(2.0))),
        ("angles = [{ atoms = [0, 1, 2], value = 100 }]", drive(Internal::Angle(0, 1, 2), 100f64.to_radians())),
        (
            "dihedrals = [{ atoms = [0, 1, 2, 3], value = -60 }]",
            drive(Internal::Dihedral(0, 1, 2, 3), (-60f64).to_radians()),
        ),
        ("positions = [{ atom = 3, axis = \"z\", value = 0.5 }]", drive(Internal::Component(3, 2), bohr(0.5))),
        ("positions = [{ atom = 0, axis = \"x\" }]", hold(Internal::Component(0, 0))),
    ] {
        assert_eq!(constraints(line), [expected], "{line}");
    }
    assert_eq!(constraints("fixed_atoms = [1]"), [0, 1, 2].map(|d| hold(Internal::Component(1, d))));
    for (name, convergence) in
        [("loose", Convergence::Loose), ("tight", Convergence::Tight), ("verytight", Convergence::VeryTight)]
    {
        let r = parse(&with(&format!("optimize.convergence = \"{name}\""))).unwrap();
        assert_eq!(r.geometry.unwrap().convergence, convergence);
    }
}

#[test]
fn wrong_constraints() {
    for (line, message) in [
        ("fixed_atoms = [4]", "4:16: optimize.fixed_atoms[0]: there is no atom 4: the molecule has atoms 0 to 3"),
        ("fixed_atoms = [-1]", "atoms count from 0"),
        ("fixed_atoms = [\"O\"]", "expected the index of an atom, from 0, not a string"),
        ("fixed_atoms = 1", "expected a list, each the index of an atom, from 0, not an integer"),
        ("fixed_atoms = [0, 1, 2, 3]", "nothing is left to optimize"),
        ("distances = [{ atoms = [0] }]", "optimize.distances[0].atoms: expected 2 atoms, not 1"),
        ("distances = [{ atoms = [0, 0] }]", "atom 0 given twice"),
        ("distances = [{ value = 1.0 }]", "optimize.distances[0].atoms: missing: expected a list of 2 atoms"),
        ("distances = [{ atoms = [0, 1], value = -1 }]", "a distance is positive, not -1"),
        ("distances = [{ atoms = [0, 1], value = inf }]", "must be finite"),
        (
            "distances = [{ atoms = [0, 1], target = 1 }]",
            "distances[0].target: unknown key 'target'; known: atoms, value",
        ),
        ("distances = [{ atoms = [0, 1] }, { atoms = [1, 0] }]", "distance of [1, 0] constrained twice"),
        ("angles = [{ atoms = [0, 1, 2], value = 200 }]", "an angle is between 0 and 180 degrees, not 200"),
        ("positions = [{ atom = 0, axis = \"w\" }]", "unknown value 'w'"),
        ("target = \"transition_state\"", "'transition_state' is not available yet"),
        ("state = 0", "optimize.state: must be at least 1, not 0"),
        ("state = 1", "4:9: optimize.state: say in [excited_states] how the state is computed"),
        (
            "state = 3\n[excited_states]\nmethod = \"cis\"\ncount = 2",
            "4:9: optimize.state: only the 2 lowest states are asked for: raise excited_states.count to at least 3",
        ),
        ("max_steps = 3", "unknown key 'max_steps'; known: target, state, convergence"),
    ] {
        let e = problem(&with(&format!("[optimize]\n{line}")));
        assert!(e.contains(message), "{line}: {e}");
    }
}

#[test]
fn wrong_properties() {
    for (line, message) in [
        ("force = true", "4:1: properties.force: unknown property 'force'; did you mean 'forces'?"),
        ("banana = true", "unknown property 'banana'; known: energy, forces"),
        ("forces = false", "4:10: properties.forces: expected true (leave out what is not wanted)"),
        ("forces = { a = 1 }", "expected true"),
        ("magnetizability = true", "properties.magnetizability: not available yet"),
        ("electrostatic_potential = true", "properties.electrostatic_potential: say where"),
        (
            "electrostatic_potential = { points = [[0, 1]] }",
            "electrostatic_potential.points: point 1: expected three numbers",
        ),
        ("electrostatic_potential = { points = [] }", "no points"),
        ("electrostatic_potential = { points = \"none.txt\" }", "cannot read"),
        ("nmr.couplings = true", "properties.nmr.couplings: not available yet"),
        ("atomic_charges.muliken = true", "unknown flavour 'muliken'; did you mean 'mulliken'?"),
        ("polarizability.dynamic = { wavelengths_nm = [589] }", "properties.polarizability.dynamic: not available yet"),
        ("atomic_charges = {}", "expected true"),
    ] {
        let e = problem(&with(&format!("[properties]\n{line}")));
        assert!(e.contains(message), "{line}: {e}");
    }
    assert!(problem(&with("properties = [\"forces\"]")).contains("expected a table 'name = true', not a list"));
}

/// Excited states: the method and how many are said, the spin only where states have one.
#[test]
fn excited_states() {
    use crate::hf::excited::{Method, Spins, Wanted};
    use crate::solvent::Speed;
    let of = |method: &str, lines: &str| {
        with(&format!("[excited_states]\n{lines}")).replace("method = \"hf\"", &format!("method = \"{method}\""))
    };
    let read = |method: &str, lines: &str| parse(&of(method, lines)).unwrap_or_else(|e| panic!("{e}"));
    let r = read("hf", "method = \"tdhf\"\ncount = 3");
    assert_eq!(
        r.excited,
        Some(Wanted { method: Method::Tdhf, count: 3, spins: Spins::Singlet, speed: Speed::Optical })
    );
    assert!(r.targets().contains(&crate::planner::Kind::ExcitedStates));
    let r = read("rhf", "method = \"cis\"\ncount = 2\nspin = \"both\"");
    assert_eq!(r.excited, Some(Wanted { method: Method::Cis, count: 2, spins: Spins::Both, speed: Speed::Optical }));
    let r = read("uhf", "method = \"cis\"\ncount = 2");
    assert_eq!(r.excited, Some(Wanted { method: Method::Cis, count: 2, spins: Spins::Mixed, speed: Speed::Optical }));
    for (method, lines, message) in [
        ("hf", "count = 3", "excited_states.method: missing"),
        ("hf", "method = \"cis\"", "excited_states.count: missing"),
        ("hf", "method = \"cis\"\ncount = 0", "excited_states.count: "),
        ("hf", "method = \"tddft\"\ncount = 1", "not available yet"),
        ("uhf", "method = \"cis\"\ncount = 1\nspin = \"triplet\"", "excited_states.spin: "),
    ] {
        let e = problem(&of(method, lines));
        assert!(e.contains(message), "{method}, {lines}: {e}");
    }
    let open = of("rohf", "method = \"cis\"\ncount = 1").replace("[molecule]", "[molecule]\nmultiplicity = 3");
    assert!(problem(&open).contains("excited_states: ") && problem(&open).contains("uhf"), "{}", problem(&open));
}

/// Everything wrong is said at once, in the order of the text, each mistake once.
#[test]
fn all_problems_at_once() {
    let text = "\
methode = \"hf\"
basis = def2-svp
accuracy = \"chemcal\"

[optimize]
fixed_atoms = [7]
distances = [{ atoms = [0, 9], value = -1 }]

[properties]
forces = 1
gradient = true

[molecule]
charge = \"0\"
xyz = \"\"\"
O 0 0 0
H 0 0
H 0 0 1
\"\"\"
";
    let all = problems(text);
    let starts = [
        "1:1: methode: unknown key 'methode'; did you mean 'method'?",
        "2:9: 'def2-svp' needs quotes",
        "3:12: accuracy: unknown value 'chemcal'; did you mean 'chemical'?",
        "7:40: optimize.distances[0].value: a distance is positive",
        "10:10: properties.forces: expected true",
        "11:1: properties.gradient: unknown property 'gradient'",
        "14:10: molecule.charge: expected an integer, not a string",
        "17:1: molecule.xyz: expected 'symbol x y z' (Å), not 'H 0 0'",
    ];
    assert_eq!(all.len(), starts.len(), "{all:#?}");
    for (found, start) in all.iter().zip(starts) {
        assert!(found.starts_with(start), "{found}\ninstead of\n{start}");
    }
    // Without the mistakes in the TOML, what is missing is said, too.
    let all = problems("[molecule]\ncharge = 0\n");
    let missing = ["1:1: method: missing", "1:1: basis: missing", "1:2: molecule.xyz: missing"];
    assert!(all.len() == 3 && all.iter().zip(missing).all(|(a, m)| a.starts_with(m)), "{all:#?}");
    assert_eq!(problems("").len(), 3);
}

#[test]
fn a_shorthand_for_tests_goes_through_the_same_reader() {
    let r = request_of("uhf/6-31g", "1 2", "O 0 0 0\nH 0 0 0.97\nH 0 0.9 -0.2\n");
    assert_eq!(
        (r.method.as_str(), r.basis.as_str(), r.molecule.charge, r.molecule.multiplicity),
        ("uhf", "6-31g", 1, 2)
    );
}

/// The documentation names everything there is.
#[test]
fn documentation_is_complete() {
    let page = markdown();
    fn check(fields: &[field::About], page: &str) {
        for f in fields {
            assert!(page.contains(&format!("| `{}` |", f.name)), "{} is not in the documentation", f.name);
            assert!(!f.about.is_empty(), "{} has no description", f.name);
            for c in &f.choices {
                assert!(page.contains(&format!("`\"{}\"`", c.name)), "{}", c.name);
            }
            check(&f.fields, page);
        }
    }
    check(&fields(), &page);
    for p in PROPERTIES {
        let name = p.flavour.map_or(p.name.to_string(), |f| format!("{}.{f}", p.name));
        assert!(page.contains(&format!("| `{name}` |")), "{name}");
    }
    for (name, _) in PLANNED {
        assert!(page.contains(&format!("| `{name}` |")), "{name}");
    }
    for basis in crate::integrals::basis_names() {
        assert!(page.contains(&format!("`{basis}`")), "{basis}");
    }
    assert!(page.contains(EXAMPLE));
}

/// `2H` is deuterium, for the masses only; an isotope that does not exist is an error of its line.
#[test]
fn isotopes_by_label() {
    let m = request_of("hf/sto-3g", "0 1", "O 0 0 0\n2H 0 0 1\nH 0 1 0").molecule;
    assert_eq!((m.symbols[1].as_str(), m.isotopes[1], m.nelec()), ("H", Some(2), 10));
    assert!((m.masses()[1] - 2.014).abs() < 1e-3 && (m.masses()[2] - 1.008).abs() < 1e-3);
    let e = problem("method = \"hf\"\nbasis = \"sto-3g\"\n[molecule]\nxyz = \"\"\"\n99H 0 0 0\n\"\"\"\n");
    assert!(e.contains("5:1: molecule.xyz: unknown isotope '99H'"), "{e}");
}

/// Thermochemistry has customary conditions, which a table changes; what is no condition is an error.
#[test]
fn conditions_of_the_thermochemistry() {
    let of = |line: &str| parse(&with(&format!("[properties]\nthermochemistry = {line}"))).unwrap();
    let r = of("true");
    assert_eq!((r.conditions.temperature, r.conditions.pressure), (298.15, 1.0));
    let r = of("{ temperature = 350 }");
    assert_eq!((r.conditions.temperature, r.conditions.pressure), (350.0, 1.0));
    assert!(names(&r).contains(&"thermochemistry"));
    // In a solvent 1 mol/L at the temperature asked for, unless a pressure is given.
    let wet = |line: &str| {
        let text = format!("[environment]\nsolvent = \"water\"\n[properties]\nthermochemistry = {line}");
        parse(&with(&text)).unwrap().conditions
    };
    assert!((wet("true").pressure - 24.465).abs() < 1e-3 && wet("true").temperature == 298.15);
    assert!((wet("{ temperature = 350 }").pressure - 24.465 * 350.0 / 298.15).abs() < 1e-3);
    assert_eq!(wet("{ pressure = 1 }").pressure, 1.0);
    for (line, message) in [
        ("{ temperature = -1 }", "properties.thermochemistry.temperature: must be positive"),
        ("{ symmetry_number = 2 }", "unknown key 'symmetry_number'; known: temperature, pressure"),
        ("false", "properties.thermochemistry: expected true"),
    ] {
        let e = problem(&with(&format!("[properties]\nthermochemistry = {line}")));
        assert!(e.contains(message), "{line}: {e}");
    }
}

/// The light of the optical rotation: the visible, a list or a range.
#[test]
fn light_of_the_optical_rotation() {
    let text = |line: &str| with(&format!("[properties]\noptical_rotation = {line}"));
    let of = |line: &str| parse(&text(line)).unwrap();
    assert_eq!(of("true").light, crate::prop::Light::default());
    assert_eq!(of("{ broadening_ev = 0.2 }").light.broadening, 0.2);
    assert_eq!(of("{ wavelengths_nm = [589.3, 365] }").light.wavelengths, [589.3, 365.0]);
    let r = of("{ range_nm = [400, 420, 10] }");
    assert_eq!(r.light.wavelengths, [400.0, 410.0, 420.0]);
    assert!(names(&r).contains(&"optical_rotation"));
    for (line, message) in [
        ("{ wavelengths_nm = [400], range_nm = [400, 500, 10] }", "not both"),
        ("{ wavelengths_nm = [] }", "no wavelengths"),
        ("{ wavelengths_nm = [-1] }", "must be positive"),
        ("{ range_nm = [500, 400, 10] }", "is below the first"),
        ("{ range_nm = [400, 500] }", "expected three numbers"),
        ("{ range_nm = [400, 500, 0] }", "must be positive"),
        ("{ broadening_ev = 0 }", "must be positive"),
        ("false", "expected true"),
    ] {
        let e = problem(&text(line));
        assert!(e.contains(message), "{line}: {e}");
    }
    let open = |method: &str| {
        text("true").replace("\"hf\"", &format!("\"{method}\"")).replace("[molecule]\n", "[molecule]\ncharge = 1\n")
    };
    assert!(parse(&open("uhf")).is_ok());
    assert!(problem(&open("rohf")).contains("use method \"uhf\""));
}

/// NMR shieldings, with or without those of the reference compounds that shifts are counted from.
#[test]
fn reference_shieldings_of_the_nmr_shifts() {
    let text = |line: &str| with(&format!("[properties]\n{line}"));
    let of = |line: &str| parse(&text(line)).unwrap();
    for line in ["nmr = true", "nmr.shieldings = true"] {
        let r = of(line);
        assert!(
            names(&r).contains(&"nmr") && r.standards.given.is_empty() && r.standards.temperature == 298.15,
            "{line}"
        );
    }
    let r = of("nmr.shieldings = { reference_ppm = { H = 32.1, c = 195 } }");
    assert_eq!(r.standards.of("H"), Some(32.1));
    assert_eq!(r.standards.of("C"), Some(195.0));
    assert_eq!(r.standards.of("O"), None);
    assert_eq!(of("nmr.shieldings = { temperature = 310 }").standards.temperature, 310.0);
    // Those of the basis set take the place of what is not given.
    for in_solvents in [false, true] {
        let all = r.standards.with_table("cc-pvdz", in_solvents);
        assert_eq!(all.of("H"), Some(32.1));
        assert!(all.of("O").is_some() && r.standards.with_table("mine.nw", in_solvents).of("O").is_none());
    }
    for (line, message) in [
        ("nmr.shieldings = { reference_ppm = { Xx = 1 } }", "unknown element"),
        ("nmr.shieldings = { reference_ppm = { H = 1, h = 2 } }", "given twice"),
        ("nmr.shieldings = { reference_ppm = { H = \"a\" } }", "expected a number"),
        ("nmr.shieldings = { reference_ppm = 3 }", "expected a table"),
        ("nmr.shieldings = { reference = 3 }", "reference_ppm"),
        ("nmr.shieldings = false", "expected true"),
    ] {
        let e = problem(&text(line));
        assert!(e.contains(message), "{line}: {e}");
    }
    let open = |method: &str| {
        text("nmr = true")
            .replace("\"hf\"", &format!("\"{method}\""))
            .replace("[molecule]\n", "[molecule]\ncharge = 1\n")
    };
    assert!(parse(&open("uhf")).is_ok());
    assert!(parse(&open("rohf")).is_ok());
}

/// The solvent, by any of its names.
#[test]
fn solvents_are_named_in_the_environment() {
    let of = |line: &str| parse(&with(&format!("[environment]\n{line}")));
    let solvent = |line: &str| of(line).unwrap().solvent.map(|s| s.name);
    assert_eq!(parse(&with("")).unwrap().solvent, None);
    assert_eq!(solvent(""), None);
    for name in ["water", "Water", " H2O"] {
        assert_eq!(solvent(&format!("solvent = \"{name}\"")), Some("water"), "{name}");
    }
    assert_eq!(solvent("solvent = \"DMSO\""), Some("dimethylsulfoxide"));
    for (line, message) in [
        ("solvent = \"watr\"", "environment.solvent: unknown solvent 'watr'; did you mean 'water'?"),
        ("solvent = \"wine\"", "environment.solvent: unknown solvent 'wine'; `argo docs` lists those known"),
        ("solvent = 78.4", "environment.solvent: expected the name of a solvent such as \"water\" or a table with"),
        ("solvents = \"water\"", "environment.solvents: unknown key 'solvents'; did you mean 'solvent'?"),
    ] {
        let e = problem(&with(&format!("[environment]\n{line}")));
        assert!(e.contains(message), "{line}: {e}");
    }
    // What a solvent does to the energy cannot be asked for without one.
    let free = "[properties]\nsolvation_free_energy = true\n";
    let e = problem(&with(free));
    assert!(e.contains("properties.solvation_free_energy: say in environment.solvent"), "{e}");
    let asked = parse(&with(&format!("{free}[environment]\nsolvent = \"water\""))).unwrap();
    assert!(asked.targets().contains(&Kind::SolvationFreeEnergy));
    // It is a given node of the plan, and only then.
    let given = |line: &str| of(line).unwrap().given().unwrap().iter().any(|(k, _)| *k == Kind::Solvent);
    assert!(given("solvent = \"toluene\"") && !given(""));
    assert!(of("solvent = \"thf\"").unwrap().summary().contains("\n  in tetrahydrofuran"));
    // The manual has all of them.
    let manual = markdown();
    for (name, _) in crate::solvent::names() {
        assert!(manual.contains(&format!("`{name}`")), "{name}");
    }
}

/// A solvent argo does not know, by its parameters in SMD.
#[test]
fn solvents_can_be_given_by_their_parameters() {
    let of = |line: &str| parse(&with(&format!("[environment]\n{line}")));
    let numbers = "epsilon = 35.7, refractive_index = 1.3442, acidity = 0.07, basicity = 0.32, surface_tension = 41.25";
    let s = *of(&format!("solvent = {{ {numbers} }}")).unwrap().solvent.unwrap();
    assert_eq!([s.epsilon, s.n, s.alpha, s.beta, s.gamma, s.phi, s.psi], [35.7, 1.3442, 0.07, 0.32, 41.25, 0.0, 0.0]);
    assert_eq!(s.name, "custom");
    let more = "name = \"my mixture\", aromaticity = 0.5, halogenicity = 0.25";
    let request = of(&format!("solvent = {{ {numbers}, {more} }}")).unwrap();
    let s = request.solvent.unwrap();
    assert_eq!((s.name, s.phi, s.psi), ("my mixture", 0.5, 0.25));
    assert!(request.summary().contains("\n  in my mixture"));
    // As a section of its own.
    let section = format!("[environment.solvent]\n{}", numbers.replace(", ", "\n"));
    assert_eq!(parse(&with(&section)).unwrap().solvent.unwrap().epsilon, 35.7);
    let without = |name: &str| numbers.split(", ").filter(|x| !x.starts_with(name)).collect::<Vec<_>>().join(", ");
    for (table, message) in [
        (without("basicity"), "environment.solvent.basicity: missing: expected a number from 0"),
        (format!("{}, epsilon = 0.5", without("epsilon")), "solvent.epsilon: must be at least 1, not 0.5"),
        (format!("{}, acidity = -1", without("acidity")), "solvent.acidity: must be at least 0, not -1"),
        (format!("{numbers}, aromaticity = 1.5"), "solvent.aromaticity: must be from 0 to 1, not 1.5"),
        (
            format!("{numbers}, aromaticity = 0.6, halogenicity = 0.6"),
            "environment.solvent: aromaticity and halogenicity",
        ),
        (format!("{numbers}, viscosity = 1"), "environment.solvent.viscosity: unknown key 'viscosity'"),
        // SMD has coefficients of its own for water, and results name their solvent.
        (format!("{numbers}, name = \"H2O\""), "solvent.name: argo knows a solvent of this name"),
        (format!("{numbers}, name = \" \""), "solvent.name: must not be empty"),
    ] {
        let e = problem(&with(&format!("[environment]\nsolvent = {{ {table} }}")));
        assert!(e.contains(message), "{table}: {e}");
    }
    assert!(markdown().contains("### `[environment.solvent]`"));
}

/// An input of Kohn-Sham: the method and the lines after it.
fn ks(method: &str, lines: &str) -> String {
    with(lines).replacen("\"hf\"", &format!("\"{method}\""), 1)
}

#[test]
fn functionals_by_shorthand_or_by_their_parts() {
    for (lines, same) in [
        ("functional = \"svwn\"", "functional = { lda_x = 1, lda_c_vwn = 1.0 }"),
        ("functional = \"pbe0\"", "functional = { gga_x_pbe = 0.75, hf = 0.25, gga_c_pbe = 1.0 }"),
        ("functional = \"PBE\"", "[functional]\ngga_c_pbe = 1.0\ngga_x_pbe = 1.0"),
    ] {
        let (a, b) = (parse(&ks("ks", lines)).unwrap(), parse(&ks("ks", same)).unwrap());
        assert_eq!(a.theory(), Theory::KohnSham);
        assert_eq!(a.functional, b.functional, "{lines}");
        assert!(a.functional.is_some());
        assert!(matches!(a.functional_given, Some(crate::xc::Mix::Shorthand(_))));
        assert!(matches!(b.functional_given, Some(crate::xc::Mix::Weights(w)) if w.len() >= 2));
        // It is among what the planner is given.
        assert!(a.given().unwrap().iter().any(|(k, _)| *k == Kind::Functional));
    }
    let hf = parse(&with("")).unwrap();
    assert_eq!((hf.theory(), hf.functional), (Theory::HartreeFock, None));
    assert!(!hf.given().unwrap().iter().any(|(k, _)| *k == Kind::Functional));
}

#[test]
fn methods_of_kohn_sham_are_those_of_hartree_fock_with_a_functional() {
    let open = |method: &str| {
        let text = ks(method, "functional = \"pbe\"").replacen("[molecule]\n", "[molecule]\nmultiplicity = 3\n", 1);
        parse(&text).unwrap().molecule.reference
    };
    let closed = |method: &str| parse(&ks(method, "functional = \"pbe\"")).unwrap().molecule.reference;
    for (method, of_closed, of_open) in [
        ("ks", Reference::Restricted, Reference::Unrestricted),
        ("dft", Reference::Restricted, Reference::Unrestricted),
        ("rks", Reference::Restricted, Reference::RestrictedOpen),
        ("roks", Reference::Restricted, Reference::RestrictedOpen),
        ("uks", Reference::Unrestricted, Reference::Unrestricted),
    ] {
        assert_eq!((closed(method), open(method)), (of_closed, of_open), "{method}");
        assert_eq!(Theory::of(method), Theory::KohnSham);
    }
    assert!(["hf", "rhf", "uhf", "rohf"].iter().all(|m| Theory::of(m) == Theory::HartreeFock));
}

#[test]
fn wrong_functionals() {
    for (method, lines, expected) in [
        ("ks", "", "1:10: functional: missing"),
        ("hf", "functional = \"pbe\"", "3:14: functional: Hartree-Fock has none"),
        ("ks", "functional = \"pbee\"", "3:14: functional: "),
        ("ks", "functional = 3", "3:14: functional: "),
        ("ks", "functional = {}", "3:14: functional: "),
        ("ks", "functional = { gga_x_pbee = 1.0 }", "3:14: functional: "),
        ("ks", "functional = { gga_x_pbe = \"all\" }", "3:28: functional.gga_x_pbe: "),
        ("ks", "functional = { hf = 0.0 }", "3:14: functional: "),
    ] {
        let said = problem(&ks(method, lines));
        assert!(said.starts_with(expected), "{method}, {lines}: {said}");
    }
}

/// Shieldings of standards that Hartree-Fock gave are no reference for those of a functional.
#[test]
fn standards_of_the_nmr_shifts_are_of_the_same_method() {
    let table = |text: String| {
        let given = parse(&text).unwrap().given().unwrap();
        given.into_iter().find_map(|(_, v)| if let Value::NmrStandards(s) = v { Some(format!("{s:?}")) } else { None })
    };
    let lines = "basis = \"cc-pvdz\"\nproperties.nmr = true";
    let of =
        |method: &str, more: &str| table(ks(method, &format!("{more}{lines}")).replacen("basis = \"sto-3g\"\n", "", 1));
    let (hf, pbe) = (of("hf", ""), of("ks", "functional = \"pbe\"\n"));
    assert!(hf.is_some() && pbe.is_some());
    assert_ne!(hf, pbe);
}
