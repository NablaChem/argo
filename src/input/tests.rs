//! Input format behaviour pinned by tests (see `intent.md` and docs/specs.md, rule 15).

use super::*;
use crate::opt::Internal;
use crate::planner::Accuracy;

const WATER: &str = "\
hf/cc-pvdz spectroscopic
- energy
- ir_spectrum.harmonic
0 1
O   0.000000   0.000000   0.117300
H   0.000000   0.757200  -0.469200
H   0.000000  -0.757200  -0.469200
";

fn err(text: &str) -> String {
    parse(text).unwrap_err()
}

#[test]
fn full_example() {
    let r = parse(WATER).unwrap();
    assert_eq!(r.method, "hf");
    assert_eq!(r.basis, "cc-pvdz");
    assert_eq!(r.accuracy, Accuracy::Spectroscopic);
    assert_eq!(
        r.properties,
        [
            Property { name: "energy".into(), flavor: None },
            Property { name: "ir_spectrum".into(), flavor: Some("harmonic".into()) },
        ]
    );
    assert_eq!(r.molecule.symbols, ["O", "H", "H"]);
    assert_eq!((r.molecule.charge, r.molecule.multiplicity), (0, 1));
    assert_eq!(r.molecule.nelec(), 10);
}

#[test]
fn first_line_is_method_slash_basis_then_accuracy() {
    for (word, acc) in [
        ("spectroscopic", Accuracy::Spectroscopic),
        ("chemical", Accuracy::Chemical),
        ("screening", Accuracy::Screening),
    ] {
        let r = parse(&format!("hf/sto-3g {word}\n- energy\n0 1\nH 0 0 0\nH 0 0 0.74\n")).unwrap();
        assert_eq!(r.accuracy, acc);
    }
    assert!(err("hf/sto-3g sloppy\n- energy\n0 1\nH 0 0 0\nH 0 0 0.74\n").contains("unknown accuracy"));
    assert!(err("hf sto-3g\n- energy\n0 1\nH 0 0 0\nH 0 0 0.74\n").contains("method/basis"));
    assert!(err("ccsdx/sto-3g\n- energy\n0 1\nH 0 0 0\nH 0 0 0.74\n").contains("unknown method"));
    assert!(err("hf/\n- energy\n0 1\nH 0 0 0\nH 0 0 0.74\n").contains("missing basis"));
}

#[test]
fn accuracy_defaults_to_chemical() {
    let r = parse("hf/sto-3g\n- energy\n0 1\nH 0 0 0\nH 0 0 0.74\n").unwrap();
    assert_eq!(r.accuracy, Accuracy::Chemical);
}

#[test]
fn properties_are_dash_space_lines_with_optional_flavor() {
    let r = parse("hf/sto-3g\n- ir_spectrum\n- energy\n0 1\nH 0 0 0\nH 0 0 0.74\n").unwrap();
    assert_eq!(r.properties[0], Property { name: "ir_spectrum".into(), flavor: None });
    assert_eq!(r.properties.len(), 2);
    assert!(err("hf/sto-3g\n- dipole\n0 1\nH 0 0 0\n").contains("unknown property"));
    assert!(err("hf/sto-3g\n- ir_spectrum.quartic\n0 1\nH 0 0 0\n").contains("unknown flavor"));
    assert!(err("hf/sto-3g\n- energy.harmonic\n0 1\nH 0 0 0\n").contains("no flavors"));
    assert!(err("hf/sto-3g\n- energy\n- energy\n0 1\nH 0 0 0\n").contains("twice"));
}

#[test]
fn energy_is_always_computed() {
    let none = parse("hf/sto-3g\n0 1\nH 0 0 0\nH 0 0 0.74\n").unwrap();
    assert_eq!(none.properties, [Property { name: "energy".into(), flavor: None }]);
    let other = parse("hf/sto-3g\n- ir_spectrum\n0 1\nH 0 0 0\nH 0 0 0.74\n").unwrap();
    assert_eq!(other.properties[0].name, "energy");
    assert_eq!(other.properties[1].name, "ir_spectrum");
    let explicit = parse("hf/sto-3g\n- energy\n0 1\nH 0 0 0\nH 0 0 0.74\n").unwrap();
    assert_eq!(explicit.properties.len(), 1);
}

#[test]
fn dash_without_space_is_a_helpful_error() {
    assert!(err("hf/sto-3g\n-energy\n0 1\nH 0 0 0\n").contains("dash, space"));
}

#[test]
fn negative_charge_is_not_a_property() {
    // OH⁻: charge −1 starts with a dash but is the charge line.
    let r = parse("hf/sto-3g\n- energy\n-1 1\nO 0 0 0\nH 0 0 0.97\n").unwrap();
    assert_eq!((r.molecule.charge, r.molecule.multiplicity), (-1, 1));
    assert_eq!(r.molecule.nelec(), 10);
}

#[test]
fn geometry_starts_with_charge_then_multiplicity() {
    // Charge first, then multiplicity: H2O⁺ is a doublet.
    let r = parse("hf/sto-3g\n- energy\n1 2\nO 0 0 0\nH 0 0.76 0.59\nH 0 -0.76 0.59\n").unwrap();
    assert_eq!((r.molecule.charge, r.molecule.multiplicity), (1, 2));
    // The second number is the multiplicity, so 0 is impossible.
    assert!(err("hf/sto-3g\n- energy\n2 0\nO 0 0 0\n").contains("multiplicity"));
    assert!(err("hf/sto-3g\n- energy\n0\nH 0 0 0\n").contains("charge multiplicity"));
    assert!(err("hf/sto-3g\n- energy\n0 1\n").contains("no atoms"));
    assert!(err("hf/sto-3g\n- energy\n").contains("no geometry"));
}

#[test]
fn coordinates_are_in_angstrom() {
    let r = parse("hf/sto-3g\n- energy\n0 1\nH 0 0 0\nH 0 0 0.529177210903\n").unwrap();
    assert!((r.molecule.coords_bohr[1][2] - 1.0).abs() < 1e-15);
    assert!(err("hf/sto-3g\n- energy\n0 1\nH 0 0\n").contains("symbol x y z"));
    assert!(err("hf/sto-3g\n- energy\n0 1\nH 0 0 x\n").contains("symbol x y z"));
    assert!(err("hf/sto-3g\n- energy\n0 1\nXx 0 0 0\n").contains("unknown element"));
}

#[test]
fn properties_must_come_before_the_geometry() {
    assert!(err("hf/sto-3g\n0 1\nH 0 0 0\n- energy\n").contains("before the geometry"));
}

#[test]
fn comments_blank_lines_and_case_are_ignored() {
    let text = "# water\n\nHF/CC-pVDZ  Spectroscopic  # header\n\n- Energy\n0 1 # neutral\nO 0 0 0.1173\nh 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n";
    let r = parse(text).unwrap();
    assert_eq!((r.method.as_str(), r.basis.as_str()), ("hf", "cc-pvdz"));
    assert_eq!(r.properties[0].name, "energy");
}

#[test]
fn errors_name_the_line() {
    assert!(err("hf/sto-3g\n- energy\n0 1\nH 0 0 0\nH 0 0\n").starts_with("line 5:"));
}

#[test]
fn properties_map_to_planner_targets() {
    let r = parse(WATER).unwrap();
    assert!(r.targets().unwrap_err().contains("ir_spectrum with hf is not available yet"));
    let r = parse("hf/sto-3g\n- energy\n0 1\nH 0 0 0\nH 0 0 0.74\n").unwrap();
    assert_eq!(r.targets().unwrap(), [crate::planner::Kind::Scf]);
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
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const STO3G: &str = include_str!("../../data/basis/sto-3g.nw");

#[test]
fn a_basis_set_file_is_read_relative_to_the_input_file() {
    use crate::integrals::Basis;
    let dir = TempDir::new("basis-file");
    std::fs::create_dir_all(dir.0.join("case")).unwrap();
    std::fs::write(dir.0.join("case/My-Basis.nw"), STO3G).unwrap();
    for (suffix, pure) in [("", true), (":cart", false)] {
        let input = dir.0.join("case/argo.inp");
        std::fs::write(&input, WATER.replace("hf/cc-pvdz", &format!("hf/My-Basis.nw{suffix}"))).unwrap();
        let r = read(&input).unwrap();
        assert_eq!(r.basis, format!("{}{suffix}", dir.0.join("case/My-Basis.nw").display()));
        let file = Basis::new(&r.molecule, &r.basis).unwrap();
        let library = Basis::new(&r.molecule, &format!("sto-3g{suffix}")).unwrap();
        assert_eq!(file.nbf, library.nbf);
        for (a, b) in file.shells.iter().zip(&library.shells) {
            assert_eq!((a.l, a.atom, a.pure, &a.exps, &a.coefs), (b.l, b.atom, pure, &b.exps, &b.coefs));
        }
    }
}

#[test]
fn a_malformed_basis_set_file_is_reported_with_its_line() {
    let dir = TempDir::new("bad-basis-file");
    std::fs::write(dir.0.join("bad.nw"), "H S\n  3.4  0.15\nH X\n  1.0  1.0\n").unwrap();
    let input = dir.0.join("argo.inp");
    std::fs::write(&input, WATER.replace("hf/cc-pvdz", "hf/bad.nw")).unwrap();
    let Err(e) = read(&input).unwrap().given() else { panic!("accepted") };
    assert!(e.contains("bad.nw") && e.contains("line 3") && e.contains("'Element L'"), "{e}");
    std::fs::write(&input, WATER.replace("hf/cc-pvdz", "hf/missing.nw")).unwrap();
    let Err(e) = read(&input).unwrap().given() else { panic!("accepted") };
    assert!(e.contains("cannot read basis set file"), "{e}");
}

const PEROXIDE: &str = "0 1\nH 0.9 0.8 0.4\nO 0 0.7 0\nO 0 -0.7 0\nH -0.9 -0.8 0.4\n";

fn geometry(lines: &str) -> Result<Option<Geometry>, String> {
    parse(&format!("hf/sto-3g\n{lines}\n{PEROXIDE}")).map(|r| r.geometry)
}

#[test]
fn geometry_asks_for_an_optimization() {
    assert_eq!(geometry("- energy").unwrap(), None);
    for (line, convergence) in [
        ("- geometry", Convergence::Tight),
        ("- geometry.loose", Convergence::Loose),
        ("- geometry.tight", Convergence::Tight),
        ("- Geometry.VeryTight", Convergence::VeryTight),
    ] {
        assert_eq!(geometry(line).unwrap(), Some(Geometry { convergence, constraints: vec![] }));
    }
    // It is not a property of the plan; the energy is still there.
    let r = parse(&format!("hf/sto-3g\n- geometry\n- forces\n{PEROXIDE}")).unwrap();
    assert_eq!(r.properties.iter().map(|p| p.name.as_str()).collect::<Vec<_>>(), ["energy", "forces"]);
    assert!(geometry("- geometry.sloppy").unwrap_err().contains("known: loose, tight, verytight"));
    assert!(
        geometry("- geometry\n- geometry.loose").unwrap_err().contains("line 3: property 'geometry.loose' given twice")
    );
}

/// Atoms count from 1; a value after `=` is a target in Ångström or degrees.
#[test]
fn coordinates_can_be_fixed_or_driven() {
    let fix = |lines: &str| Ok::<_, String>(geometry(&format!("- geometry\n{lines}"))?.unwrap().constraints);
    let hold = |what| Constraint { what, target: None };
    let drive = |what, target| Constraint { what, target: Some(target) };
    let bohr = |r: f64| r / ANGSTROM_PER_BOHR;
    let cases = [
        ("- fix distance 1 2", hold(Internal::Distance(0, 1))),
        ("- fix distance 2 3 = 1.5", drive(Internal::Distance(1, 2), bohr(1.5))),
        ("- fix angle 1 2 3 = 100", drive(Internal::Angle(0, 1, 2), 100f64.to_radians())),
        ("- fix dihedral 1 2 3 4 = -60", drive(Internal::Dihedral(0, 1, 2, 3), (-60f64).to_radians())),
        ("- fix z 4 = 0.5", drive(Internal::Component(3, 2), bohr(0.5))),
        ("- FIX x 1", hold(Internal::Component(0, 0))),
    ];
    for (line, expected) in cases {
        assert_eq!(fix(line).unwrap(), [expected], "{line}");
    }
    assert_eq!(fix("- fix xyz 2").unwrap(), [0, 1, 2].map(|d| hold(Internal::Component(1, d))));
    assert_eq!(fix("- fix x 1\n- fix distance 1 2").unwrap().len(), 2);
    for (line, message) in [
        ("- fix distance 1", "line 3: expected 'fix distance i j"),
        ("- fix distance 1 5", "line 3: there is no atom 5"),
        ("- fix distance 0 1", "line 3: atoms count from 1"),
        ("- fix angle 1 2 1", "line 3: atom 1 twice"),
        ("- fix distance 1 2 = long", "line 3: 'long' is not a number"),
        ("- fix distance 1 2 = -1", "line 3: a distance is positive"),
        ("- fix angle 1 2 3 = 200", "line 3: an angle is between 0 and 180 degrees"),
        ("- fix xyz 1 = 2", "line 3: 'fix xyz' takes no value"),
        ("- fix colour 1", "line 3: unknown coordinate 'colour'; known: distance, angle, dihedral, x, y, z, xyz"),
    ] {
        let e = fix(line).unwrap_err();
        assert!(e.contains(message), "{line}: {e}");
    }
    assert!(geometry("- fix x 1").unwrap_err().contains("line 2: 'fix' needs '- geometry'"));
}
