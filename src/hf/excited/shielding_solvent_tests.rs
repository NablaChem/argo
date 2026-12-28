//! NMR shieldings in a solvent, on every route of the planner to the first-order equations and to their solution. No other
//! program has them for SMD, so what has to hold is checked: independence of the origin, a solvent that hardly is one,
//! closed shells by every method, the routes among each other, a known shift from one solvent to another.

use std::collections::BTreeSet;

use crate::hf::ScfResult;
use crate::hf::magnetic;
use crate::hf::magnetic_solvent_tests::*;
use crate::input::{PROPERTIES, Reference, Request, request_of};
use crate::integrals::Basis;
use crate::planner::{Accuracy, Kind, Model, Value};
use crate::prop::{Property, Shieldings, charge_centre};
use crate::solvent::{Solvent, named};

/// Closed and open shells, neutral and charged, water and a solvent without a dipole, and an open shell with one set of
/// orbitals.
const EVERY: [Case; 5] = [CASES[0], CASES[1], CASES[2], CASES[3], ("rohf/6-31g", "0 2", RADICAL, "water")];

fn asked((model, state, atoms, solvent): (&str, &str, &str, &str)) -> Request {
    let mut request = request_of(model, state, atoms);
    request.solvent = named(solvent);
    request.properties.extend(PROPERTIES.iter().filter(|p| p.flavour == Some("shieldings")));
    request
}

fn shieldings(
    request: &Request,
    accuracy: Accuracy,
    force: &[&str],
    known: Vec<(Kind, Value)>,
) -> Option<(Shieldings, Model)> {
    match make(request, accuracy, force, known, Kind::NmrShieldings)? {
        Value::Property(Property::Shieldings(s), model) => Some((s, model)),
        _ => unreachable!(),
    }
}

/// Of the orbitals: without the part of the unpaired spins.
fn numbers(s: &Shieldings) -> Vec<f64> {
    let spin = s.spin.iter().flat_map(|x| x.0.as_flattened().as_flattened());
    let all = s.tensors.as_flattened().as_flattened();
    all.iter().zip(spin.chain(std::iter::repeat(&0.0))).map(|(t, s)| t - s).collect()
}

/// ppm.
fn apart(a: &Shieldings, b: &Shieldings) -> f64 {
    let (a, b) = (numbers(a), numbers(b));
    assert_eq!(a.len(), b.len());
    a.iter().zip(&b).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
}

fn scf(request: &Request, accuracy: Accuracy, force: &[&str]) -> ScfResult {
    match make(request, accuracy, force, Vec::new(), Kind::Scf).expect("a plan") {
        Value::Scf(r) => *r,
        _ => unreachable!(),
    }
}

/// The first-order equations have the solvent's charges in them: about another origin of the field these differ, the
/// shieldings do not. Without that part they do. So does a molecule elsewhere, whose surface moves along.
#[test]
fn shieldings_in_a_solvent_do_not_depend_on_the_origin() {
    for case in EVERY {
        let request = asked(case);
        let r = scf(&request, Accuracy::Spectroscopic, &["hf.jk.s8"]);
        let (mol, basis) = (&request.molecule, Basis::new(&request.molecule, &request.basis).unwrap());
        let centre = charge_centre(mol);
        let far = [centre[0] + 3.0, centre[1] - 5.0, centre[2] + 4.0];
        let about = |r: &ScfResult, origin| {
            let field = magnetic::exactly((mol, &basis, r), origin, 1e-13);
            let known = vec![
                (Kind::Scf, Value::Scf(Box::new(r.clone()))),
                (Kind::MagneticField, Value::MagneticField(Box::new(field))),
            ];
            shieldings(&request, Accuracy::Spectroscopic, &["hf.resp.magnetic.dense"], known).expect("a plan").0
        };
        let here = about(&r, centre);
        let off = apart(&about(&r, far), &here);
        println!("RESULT {case:?}: off by {off:.1e} ppm about another origin");
        assert!(off < 1e-4, "{case:?}: {off:e}");
        let dry = ScfResult { solvent: None, ..r.clone() };
        let without = apart(&about(&dry, far), &about(&dry, centre));
        println!("RESULT {case:?}: off by {without:.1e} ppm without the solvent's part");
        assert!(without > 1e-2, "{case:?}: {without:e}");
        let moved = mapped(case.2, |[x, y, z]| [x + 7.0, y - 5.0, z + 11.0]);
        let moved = shieldings(&asked((case.0, case.1, &moved, case.3)), Accuracy::Spectroscopic, &[], Vec::new());
        let off = apart(&moved.unwrap().0, &here);
        println!("RESULT {case:?}: off by {off:.1e} ppm elsewhere");
        assert!(off < 1e-3, "{case:?}: {off:e}");
    }
}

/// The change of the density with a magnetic field has no potential, so no solvent answers to it: every edge gives, from
/// one solution and its first-order equations, the same with the solvent of that solution and without.
#[test]
fn no_solvent_answers_to_a_magnetic_field() {
    check_responses(&[CASES[2], EVERY[4]]);
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn no_solvent_answers_to_a_magnetic_field_in_every_case() {
    check_responses(&EVERY);
}

fn check_responses(cases: &[Case]) {
    let mut used = BTreeSet::new();
    for &case in cases {
        let request = asked(case);
        let gas = Request { solvent: None, ..request.clone() };
        for (accuracy, jk) in [(Accuracy::Spectroscopic, "hf.jk.s8"), (Accuracy::Chemical, "hf.jk.df")] {
            let r = scf(&request, accuracy, &["hf.scf", jk]);
            let scf_of = |r: &ScfResult| (Kind::Scf, Value::Scf(Box::new(r.clone())));
            let field = || {
                let made = make(&request, accuracy, &[], vec![scf_of(&r)], Kind::MagneticField);
                (Kind::MagneticField, made.expect("a field"))
            };
            let dry = ScfResult { solvent: None, ..r.clone() };
            for id in ids(Kind::MagneticResponse) {
                let of = |request: &Request, r: &ScfResult| {
                    let known = vec![scf_of(r), field()];
                    match make(request, accuracy, &[id], known, Kind::MagneticResponse)? {
                        Value::MagneticResponse(x) => Some(x.u),
                        _ => unreachable!(),
                    }
                };
                let Some(without) = of(&gas, &dry) else { continue };
                let with = of(&request, &r).unwrap_or_else(|| panic!("{id} refuses solvents"));
                used.insert(id);
                let off = (&with - &without).norm_max() / without.norm_max();
                println!("RESULT {id} {case:?} {accuracy:?}: {off:.1e}");
                assert!(off < 1e-9 && without.norm_max() > 1e-3, "{id} {case:?}: {off:e}");
            }
        }
    }
    assert_eq!(used.len(), ids(Kind::MagneticResponse).len(), "{used:?}");
}

/// Every edge to the field, to the response and to J and K, together.
#[test]
fn every_route_gives_the_shieldings_in_a_solvent() {
    check_routes(&CASES[2..3], &[(Accuracy::Chemical, 2)]);
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn every_route_gives_the_shieldings_of_every_case_in_a_solvent() {
    check_routes(&EVERY, &[(Accuracy::Spectroscopic, 1), (Accuracy::Chemical, 3), (Accuracy::Screening, 3)]);
}

/// At every level of accuracy with so many edges to the field, against the exact one of the same level, whose surface has
/// the same points.
fn check_routes(cases: &[Case], levels: &[(Accuracy, usize)]) {
    let mut used = BTreeSet::new();
    let mut failures = Vec::new();
    for &case in cases {
        let request = asked(case);
        for &(accuracy, fields) in levels {
            let how = ["hf.magnetic.exact", "hf.resp.magnetic.dense", "hf.jk.s8"];
            let exact = shieldings(&request, accuracy, &how, Vec::new()).expect("a plan").0;
            for field in ids(Kind::MagneticField).into_iter().take(fields) {
                for response in ids(Kind::MagneticResponse) {
                    for jk in ids(Kind::Jk) {
                        let force = [field, response, jk];
                        let Some((s, model)) = shieldings(&request, accuracy, &force, Vec::new()) else { continue };
                        used.insert(response);
                        let tolerance = match (model, accuracy) {
                            (Model::HF_EXACT, Accuracy::Spectroscopic) => 1e-3,
                            (Model::HF_EXACT, Accuracy::Chemical) => 1e-2,
                            (Model::HF_EXACT, _) => 1e-1,
                            (_, Accuracy::Chemical) => 2e-1,
                            _ => 1.0,
                        };
                        let off = apart(&s, &exact);
                        let line = format!("{force:?} {case:?} {accuracy:?}: {off:.1e} (tolerance {tolerance:.0e})");
                        println!("RESULT {line}");
                        if off > tolerance {
                            failures.push(line);
                        }
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
    assert_eq!(used.len(), ids(Kind::MagneticResponse).len(), "{used:?}");
}

/// A dielectric constant of nearly 1 gives the shieldings of the gas phase, on every edge to the response.
#[test]
fn a_solvent_that_is_nearly_none_gives_the_shieldings_of_the_gas_phase() {
    let nothing: &'static Solvent =
        Box::leak(Box::new(Solvent { epsilon: 1.0 + 2e-8, n: 1.0 + 1e-8, ..*named("n-hexane").unwrap() }));
    let mut used = BTreeSet::new();
    for case in [CASES[2], EVERY[4]] {
        let request = Request { solvent: Some(nothing), ..asked(case) };
        let gas = Request { solvent: None, ..request.clone() };
        for id in ids(Kind::MagneticResponse) {
            let Some((dry, _)) = shieldings(&gas, Accuracy::Chemical, &[id], Vec::new()) else { continue };
            let (wet, _) = shieldings(&request, Accuracy::Chemical, &[id], Vec::new()).expect("a plan in the solvent");
            used.insert(id);
            let off = apart(&wet, &dry);
            println!("RESULT {id} {}: {off:.1e} ppm", case.0);
            assert!(off < 1e-2, "{id} {case:?}: {off:e}");
        }
        // And one that is one does not.
        let request = Request { solvent: named("water"), ..request };
        let water = shieldings(&request, Accuracy::Chemical, &[], Vec::new()).unwrap().0;
        let dry = shieldings(&gas, Accuracy::Chemical, &[], Vec::new()).unwrap().0;
        assert!(apart(&water, &dry) > 1.0, "{case:?}");
    }
    assert_eq!(used.len(), ids(Kind::MagneticResponse).len(), "{used:?}");
}

/// Orbitals of their own for either spin, or of an open shell without unpaired electrons, change nothing.
#[test]
fn closed_shells_have_the_same_shieldings_by_every_method_in_a_solvent() {
    for (accuracy, tolerance) in [(Accuracy::Spectroscopic, 1e-3), (Accuracy::Chemical, 2e-1)] {
        for (state, atoms, solvent) in [("0 1", PEROXIDE, "n-hexane"), ("1 1", CATION, "water")] {
            let of = |method: &str| {
                let mut request = asked((&format!("{method}/6-31g*"), state, atoms, solvent));
                if method == "rohf" {
                    // (Without this it would be the same calculation.)
                    request.molecule.reference = Reference::RestrictedOpen;
                }
                shieldings(&request, accuracy, &[], Vec::new()).expect("a plan").0
            };
            let rhf = of("rhf");
            for method in ["uhf", "rohf"] {
                let other = of(method);
                let off = apart(&other, &rhf);
                println!("RESULT {method} {accuracy:?} {solvent}: {off:.1e} ppm");
                assert!(off < tolerance && other.spin.is_none(), "{method} {accuracy:?}: {off:e}");
            }
        }
    }
}

/// The nitrogen of acetonitrile and of pyridine is shielded more in polar solvents (measured and calculated: Mennucci, Martínez,
/// Tomasi, J. Phys. Chem. A 105, 7287 (2001)); a continuum gives a part of that, hydrogen bonds are the rest.
#[test]
fn nitrogen_with_a_lone_pair_is_shielded_more_in_polar_solvents() {
    let acetonitrile = "C 0 0 0\nC 0 0 1.46\nN 0 0 2.61\nH 1.02 0 -0.38\nH -0.51 0.8833 -0.38\nH -0.51 -0.8833 -0.38\n";
    let of = |solvent: &str| {
        let request = asked(("rhf/6-31g*", "0 1", acetonitrile, solvent));
        shieldings(&request, Accuracy::Chemical, &[], Vec::new()).expect("a plan").0.isotropic()[2]
    };
    let [gas, cyclohexane, water] = ["", "cyclohexane", "water"].map(of);
    println!("RESULT nitrogen of acetonitrile: {gas:.2} {cyclohexane:.2} {water:.2} ppm");
    assert!(gas + 1.0 < cyclohexane && cyclohexane + 1.0 < water && water < gas + 40.0);
}

/// Shifts are counted from compounds in solvents of their own, whatever solvent the molecule is in, by the formula of the gas
/// phase, whose references stay as they are.
#[test]
fn shifts_in_a_solvent_are_counted_from_references_in_theirs() {
    for (solvent, medium) in
        [("", ["vacuum"; 2]), ("n-hexane", ["water", "chloroform"]), ("water", ["water", "chloroform"])]
    {
        let request = asked(("rhf/6-31g*", "0 1", PEROXIDE, solvent));
        let s = shieldings(&request, Accuracy::Chemical, &[], Vec::new()).expect("a plan").0;
        let table = request.standards.with_table("6-31g*", !solvent.is_empty()).table;
        for x in &s.signals {
            let reference = table.iter().find(|r| r.element == x.element).unwrap();
            assert_eq!(x.medium, Some(medium[usize::from(x.element == "H")]), "{solvent}");
            assert_eq!((x.reference, x.medium), (Some(reference.compound), Some(reference.medium)));
            let expected = (reference.shielding - x.shielding) / (1.0 - 1e-6 * reference.shielding);
            assert!((x.shift.unwrap() - expected).abs() < 1e-10);
        }
        println!("RESULT {solvent}: {:?}", s.signals);
    }
}

const TETRAHEDRON: [[f64; 3]; 4] = [[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]];

fn around(centre: &str, length: f64, places: &[[f64; 3]], symbol: &str) -> String {
    let line = |x: &[f64; 3]| {
        let norm = x.iter().map(|x| x * x).sum::<f64>().sqrt();
        let [x, y, z] = x.map(|x| x * length / norm);
        format!("{symbol} {x:.9} {y:.9} {z:.9}\n")
    };
    format!("{centre} 0 0 0\n{}", places.iter().map(line).collect::<String>())
}

/// About no axis in particular.
fn turned(atoms: &str) -> String {
    let turn = |[x, y, z]: [f64; 3]| {
        let (x, y) = (0.6 * x - 0.8 * y, 0.8 * x + 0.6 * y);
        let (a, b) = (0.28, 0.96);
        [x, a * y - b * z, b * y + a * z]
    };
    mapped(atoms, turn)
}

/// The points on the surface have at most the symmetry of a cube, not that of every molecule. Equivalent nuclei get slightly different
/// shieldings, and still one signal; others keep their own.
#[test]
fn equivalent_nuclei_make_one_signal_in_a_solvent() {
    check_signals(&["nitrate", "ethanol"], &[Accuracy::Screening], &["n-hexane"]);
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn equivalent_nuclei_make_one_signal_in_a_solvent_at_every_accuracy() {
    let levels = [Accuracy::Screening, Accuracy::Chemical, Accuracy::Spectroscopic];
    check_signals(&[], &levels, &["n-hexane", "water"]);
}

/// Of the cases with these names, or all.
fn check_signals(only: &[&str], levels: &[Accuracy], solvents: &[&str]) {
    let third = 0.75f64.sqrt();
    let cases = [
        // (The worst ones: oxygen with low excitations.)
        ("nitrate", "-1 1", around("N", 1.225, &[[1.0, 0.0, 0.0], [-0.5, third, 0.0], [-0.5, -third, 0.0]], "O"), 2),
        ("nitrite", "-1 1", "N 0 0 0\nO 0 1.07 0.60\nO 0 -1.07 0.60\n".to_string(), 2),
        ("sulfate", "-2 1", around("S", 1.48, &TETRAHEDRON, "O"), 2),
        ("glyoxal", "0 1", "C 0.64 0.40 0\nC -0.64 -0.40 0\nO 1.70 -0.14 0\nO -1.70 0.14 0\nH 0.52 1.49 0\nH -0.52 -1.49 0\n".to_string(), 3),
        ("tetrafluoromethane", "0 1", around("C", 1.302, &TETRAHEDRON, "F"), 2),
        ("ammonium", "1 1", around("N", 1.01, &TETRAHEDRON, "H"), 2),
        // Six kinds of nuclei, of which three are carbon atoms and two pairs of hydrogen atoms, besides a methyl group.
        ("ethanol", "0 1", "C 1.17 -0.40 0\nC 0 0.55 0\nO -1.19 -0.21 0\nH 2.12 0.14 0\nH 1.13 -1.04 0.88\nH 1.13 -1.04 -0.88\nH 0.04 1.19 0.88\nH 0.04 1.19 -0.88\nH -1.94 0.38 0\n".to_string(), 6),
    ];
    let mut failures = Vec::new();
    for (name, state, atoms, signals) in cases.iter().filter(|c| only.is_empty() || only.contains(&c.0)) {
        for atoms in [atoms.clone(), turned(atoms)] {
            for solvent in solvents {
                for &accuracy in levels {
                    let request = asked(("rhf/6-31g*", state, &atoms, solvent));
                    let s = shieldings(&request, accuracy, &[], Vec::new()).expect("a plan").0;
                    let isotropic = s.isotropic();
                    // (Those of a methyl group are far apart, as they do not turn here.)
                    let spread = |atoms: &[usize]| {
                        let of = atoms.iter().map(|&a| isotropic[a]);
                        of.clone().fold(f64::MIN, f64::max) - of.fold(f64::MAX, f64::min)
                    };
                    let wide: Vec<_> =
                        s.signals.iter().map(|x| format!("{} {:.4}", x.element, spread(&x.atoms))).collect();
                    let line = format!(
                        "{name} {solvent} {accuracy:?}: {} signals of {signals}, {}",
                        s.signals.len(),
                        wide.join(", ")
                    );
                    println!("RESULT {line}");
                    if s.signals.len() != *signals {
                        failures.push(line);
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}
