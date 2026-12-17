//! Input format behaviour pinned by tests (see `intent.md` and docs/specs.md, rule 15).

use super::*;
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
