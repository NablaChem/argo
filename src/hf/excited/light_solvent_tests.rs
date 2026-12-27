//! Light in a solvent on every route of the planner, and the optical rotation made of the response to it and to a magnetic
//! field. No other program has it for SMD, so what has to hold is checked: independence of the origin, the sum over all
//! states, mirror images, a solvent that hardly is one, and the routes among each other.

use faer::Mat;

use super::iterative::Space;
use super::{Excited, Method, Spins, Wanted};
use crate::hf::ScfResult;
use crate::hf::magnetic::{self, MagneticField};
use crate::hf::magnetic_solvent_tests::*;
use crate::input::{PROPERTIES, Reference, Request};
use crate::integrals::{Basis, JKFIT, london, moments};
use crate::planner::{Accuracy, Kind, Model, Planner, Shape, Steering, Value};
use crate::prop::{OpticalRotation, Property, charge_centre};
use crate::solvent::{Solvent, Speed, named};

/// H₃⁺ and H₂, twisted.
const HYDROGEN: &str = "H 0 0 0\nH 0.87 0 0\nH 0.43 0.76 0\nH 0.2 0.3 1.5\nH 0.75 0.55 1.75\n";

fn rotation(request: &Request, accuracy: Accuracy, force: &[&str]) -> Option<(OpticalRotation, Model)> {
    match make(request, accuracy, force, Vec::new(), Kind::OpticalRotation)? {
        Value::Property(Property::OpticalRotation(o), model) => Some((o, model)),
        _ => unreachable!(),
    }
}

/// The rotation that the edge of the property makes of a solution and its first-order equations about any origin.
fn rotation_of(request: &Request, r: &ScfResult, field: MagneticField) -> OpticalRotation {
    let known = vec![
        (Kind::Scf, Value::Scf(Box::new(r.clone()))),
        (Kind::MagneticField, Value::MagneticField(Box::new(field))),
    ];
    match make(request, Accuracy::Spectroscopic, &["hf.dynamic.dense"], known, Kind::OpticalRotation).expect("a plan") {
        Value::Property(Property::OpticalRotation(o), _) => o,
        _ => unreachable!(),
    }
}

fn scf(request: &Request, accuracy: Accuracy, force: &[&str]) -> ScfResult {
    match make(request, accuracy, force, Vec::new(), Kind::Scf).expect("a plan") {
        Value::Scf(r) => *r,
        _ => unreachable!(),
    }
}

fn numbers(o: &OpticalRotation) -> Vec<f64> {
    o.tensors.iter().flat_map(|g| g.as_flattened().as_flattened().to_vec()).collect()
}

fn betas(o: &OpticalRotation) -> Vec<f64> {
    [o.beta(0), o.beta(1)].concat()
}

/// The largest difference, over the largest number (or 1).
fn apart(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let largest = b.iter().fold(1.0, |m: f64, x| m.max(x.abs()));
    a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) / largest
}

fn mapped(atoms: &str, f: impl Fn([f64; 3]) -> [f64; 3]) -> String {
    let line = |l: &str| {
        let w: Vec<&str> = l.split_whitespace().collect();
        let [x, y, z] = f([1, 2, 3].map(|k| w[k].parse().unwrap()));
        format!("{} {x:.12} {y:.12} {z:.12}\n", w[0])
    };
    atoms.lines().map(line).collect()
}

/// The first-order equations in the solvent about another origin of the field have other elements, and the same rotation:
/// the ground state in equilibrium and a response as fast as light go together. So does a molecule elsewhere, whose
/// surface moves along.
#[test]
fn rotation_in_a_solvent_does_not_depend_on_the_origin() {
    for case in CASES {
        let request = wet(case, &[589.3, 120.0]);
        let r = scf(&request, Accuracy::Spectroscopic, &["hf.jk.s8"]);
        let (mol, basis) = (&request.molecule, Basis::new(&request.molecule, &request.basis).unwrap());
        let centre = charge_centre(mol);
        let about = |origin| rotation_of(&request, &r, magnetic::exactly((mol, &basis, &r), origin, 1e-13));
        let (here, there) = (about(centre), about([centre[0] + 3.0, centre[1] - 5.0, centre[2] + 4.0]));
        assert!(betas(&here).iter().all(|b| b.abs() > 1e-4), "{case:?}: {:?}", betas(&here));
        assert!(apart(&numbers(&here), &numbers(&there)) > 1e-3, "{case:?}: the elements depend on the origin");
        let off = apart(&betas(&there), &betas(&here));
        println!("RESULT {case:?}: β off by {off:.1e} about another origin");
        // (As far as the solution is converged, times the distance.)
        assert!(off < 1e-7, "{case:?}: {:?} {:?}", betas(&here), betas(&there));
        let moved = mapped(case.2, |[x, y, z]| [x + 7.0, y - 5.0, z + 11.0]);
        let moved = rotation(&wet((case.0, case.1, &moved, case.3), &[589.3, 120.0]), Accuracy::Spectroscopic, &[]);
        let off = apart(&numbers(&moved.unwrap().0), &numbers(&here));
        println!("RESULT {case:?}: all elements off by {off:.1e} elsewhere");
        assert!(off < 1e-5, "{case:?}: {off:e}");
    }
}

/// The rotation from all TD-HF states of `states`, each with the vector of its excitations, and the first-order equations
/// `field`: G = f Σ_n (r·z_n) [w_n·b − ω_n z_n·s]/(ω_n² − z²), z_n = X + Y, w_n = X − Y.
fn sum_over_states(request: &Request, r: &ScfResult, states: &Excited, field: &MagneticField) -> Vec<f64> {
    let basis = Basis::new(&request.molecule, &request.basis).unwrap();
    let space = Space::of(r);
    let over = |m: &dyn Fn(usize) -> Mat<f64>| -> Vec<Vec<Mat<f64>>> {
        let block = |k: usize| {
            let m = m(k);
            let of =
                |&(c, no): &(&Mat<f64>, usize)| c.subcols(no, c.ncols() - no).transpose() * (&m * c.subcols(0, no));
            space.channels.iter().map(of).collect()
        };
        (0..3).map(block).collect()
    };
    let r_ai = over(&|k| moments::dipole(&basis, charge_centre(&request.molecule))[k].clone());
    let s_ai = over(&|k| london::moving(&basis, field.origin)[k].clone() * faer::Scale(-1.0));
    let dot = |a: &[Mat<f64>], b: &dyn Fn(usize) -> Mat<f64>| -> f64 {
        a.iter()
            .enumerate()
            .map(|(c, a)| {
                let b = b(c);
                (0..a.ncols()).map(|i| a.col(i).transpose() * b.col(i)).sum::<f64>()
            })
            .sum()
    };
    let f = if space.channels.len() == 1 { 4.0 } else { 2.0 };
    let mut out = Vec::new();
    for (w, g) in request.light.frequencies() {
        let mut tensor = [[[0.0; 3]; 3]; 2];
        for state in &states.states {
            let e = state.energy;
            // 1/(e² − (w + ig)²).
            let (a, b) = (e * e - w * w + g * g, 2.0 * w * g);
            let resolvent = [a / (a * a + b * b), b / (a * a + b * b)];
            for k in 0..3 {
                let light = dot(&state.plus, &|c| r_ai[k][c].clone());
                for l in 0..3 {
                    let magnetic = dot(&state.minus, &|c| field.right[c][l].clone())
                        - e * dot(&state.plus, &|c| s_ai[l][c].clone());
                    (0..2).for_each(|x| tensor[x][k][l] += f * light * magnetic * resolvent[x]);
                }
            }
        }
        out.extend(tensor.as_flattened().as_flattened());
    }
    out
}

/// All excited states of the plan's solution.
fn all_states(request: &Request, r: &ScfResult, accuracy: Accuracy, route: &str) -> Excited {
    let spins = if r.reference == Reference::Restricted { Spins::Singlet } else { Spins::Mixed };
    let count = Space::of(r).gaps.len();
    let excited = Some(Wanted { method: Method::Tdhf, count, spins, speed: Speed::Optical });
    let known = vec![(Kind::Scf, Value::Scf(Box::new(r.clone())))];
    match make(&Request { excited, ..request.clone() }, accuracy, &[route], known, Kind::ExcitedStates).unwrap() {
        Value::Property(Property::Excited(e), _) => e,
        _ => unreachable!(),
    }
}

/// The response to light and the excited states have the same solvent: on every edge the rotation is the sum over all
/// states that the vertical excitations have, far from the absorption and in it.
#[test]
fn rotation_in_a_solvent_is_the_sum_over_all_states() {
    check_sums_over_states(&CASES[2..3]);
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn rotation_of_every_case_in_a_solvent_is_the_sum_over_all_states() {
    check_sums_over_states(&CASES);
}

fn check_sums_over_states(cases: &[Case]) {
    let mut used = std::collections::BTreeSet::new();
    for case in cases {
        let request = wet(*case, &[589.3, 200.0, 110.0]);
        for (accuracy, jk, route, tolerance) in [
            (Accuracy::Spectroscopic, "hf.jk.s8", "hf.exc.dense", 1e-6),
            (Accuracy::Chemical, "hf.jk.df", "hf.exc.dense.df", 1e-4),
        ] {
            let r = scf(&request, accuracy, &["hf.scf", jk]);
            let states = all_states(&request, &r, accuracy, route);
            for id in ids(Kind::DynamicResponse) {
                let known = || vec![(Kind::Scf, Value::Scf(Box::new(r.clone())))];
                let Some(field) = make(&request, accuracy, &[], known(), Kind::MagneticField) else {
                    panic!("no field")
                };
                let Value::MagneticField(field) = field else { unreachable!() };
                let expected = sum_over_states(&request, &r, &states, &field);
                let mut known = known();
                known.push((Kind::MagneticField, Value::MagneticField(field)));
                let Some(found) = make(&request, accuracy, &[id], known, Kind::OpticalRotation) else { continue };
                let Value::Property(Property::OpticalRotation(found), _) = found else { unreachable!() };
                used.insert(id);
                let off = apart(&numbers(&found), &expected);
                println!("RESULT {id} {case:?} {accuracy:?}: {off:.1e}");
                assert!(off < tolerance, "{id} {case:?}: {off:e}");
            }
        }
    }
    assert_eq!(used.len(), ids(Kind::DynamicResponse).len(), "{used:?}");
}

/// Rosenfeld's sum over rotatory strengths about one origin, without phases of the functions, comes to the same in the
/// limit of a complete basis, in the solvent as in the gas phase, for a charged molecule at whose surface the potential
/// is large: what the solvent does to the phases makes up for it.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn rotation_in_a_solvent_goes_to_rosenfelds_sum_with_the_basis() {
    for solvent in ["", "water", "n-hexane"] {
        let mut last = f64::INFINITY;
        for basis in ["cc-pvdz", "cc-pvtz", "cc-pvqz"] {
            let request = wet((&format!("rhf/{basis}"), "1 1", HYDROGEN, solvent), &[400.0, 90.0]);
            let r = scf(&request, Accuracy::Spectroscopic, &[]);
            let states = all_states(&request, &r, Accuracy::Spectroscopic, "hf.exc.dense");
            let mut sum = vec![0.0; 4];
            for state in &states.states {
                for (l, (w, g)) in request.light.frequencies().into_iter().enumerate() {
                    let (a, b) = (state.energy.powi(2) - w * w + g * g, 2.0 * w * g);
                    let strength = 2.0 / 3.0 * state.rotatory_length() / (a * a + b * b);
                    sum[l] += strength * a;
                    sum[2 + l] += strength * b;
                }
            }
            let found = betas(&rotation(&request, Accuracy::Spectroscopic, &[]).unwrap().0);
            let largest = found.iter().fold(0.0, |m: f64, x| m.max(x.abs()));
            let off = found.iter().zip(&sum).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) / largest;
            println!("RESULT {solvent} {basis}: {off:.1e} {found:.6?} {sum:.6?}");
            assert!(off < 0.7 * last, "{solvent} {basis}: {off} {last}");
            last = off;
            // Without its part of the first-order equations the two stay apart.
            if solvent == "water" && basis == "cc-pvqz" {
                let dry = ScfResult { solvent: None, ..r.clone() };
                let basis = Basis::new(&request.molecule, basis).unwrap();
                let centre = charge_centre(&request.molecule);
                let field = magnetic::exactly((&request.molecule, &basis, &dry), centre, 1e-13);
                let without = betas(&rotation_of(&request, &r, field));
                let off = without.iter().zip(&sum).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) / largest;
                println!("RESULT {solvent} without the magnetic term: {off:.1e}");
                assert!(off > 3.0 * last, "{off} {last}");
            }
        }
        assert!(last < 0.05, "{solvent}: {last}");
    }
}

/// Dielectric constants of nearly 1 give the rotation of the gas phase, on every edge to the field and to the response.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn a_solvent_that_is_nearly_none_gives_the_rotation_of_the_gas_phase() {
    let nothing: &'static Solvent =
        Box::leak(Box::new(Solvent { epsilon: 1.0 + 2e-8, n: 1.0 + 1e-8, ..*named("n-hexane").unwrap() }));
    let mut used = std::collections::BTreeSet::new();
    for case in [CASES[2], CASES[1]] {
        let request = Request { solvent: Some(nothing), ..wet(case, &[589.3, 150.0]) };
        let gas = Request { solvent: None, ..request.clone() };
        for (field, response) in pairs() {
            let Some((dry, _)) = rotation(&gas, Accuracy::Chemical, &[field, response]) else { continue };
            let (wet, _) = rotation(&request, Accuracy::Chemical, &[field, response]).expect("a plan in the solvent");
            used.extend([field, response]);
            let off = apart(&numbers(&wet), &numbers(&dry));
            println!("RESULT {field} {response} {}: {off:.1e}", case.0);
            assert!(off < 2e-5, "{field} {response} {case:?}: {off:e}");
        }
        // And one that is one does not.
        let (wet, dry) = [Some(named("water").unwrap()), None]
            .map(|solvent| rotation(&Request { solvent, ..request.clone() }, Accuracy::Chemical, &[]).unwrap().0)
            .into();
        assert!(apart(&numbers(&wet), &numbers(&dry)) > 1e-2, "{case:?}");
    }
    let all = ids(Kind::MagneticField).len() + ids(Kind::DynamicResponse).len();
    assert_eq!(used.len(), all, "{used:?}");
}

/// Edges to the field with edges to the response, every one of either at least once.
fn pairs() -> Vec<(&'static str, &'static str)> {
    let (fields, responses) = (ids(Kind::MagneticField), ids(Kind::DynamicResponse));
    fields.iter().flat_map(|f| responses.iter().map(move |r| (*f, *r))).collect()
}

/// The mirror image turns light the other way, and shows the opposite circular dichroism, on every edge to the field. In
/// the planes of the axes the points on the surface are mirrored, too, and nothing is left but the solution's accuracy.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn mirror_images_turn_light_the_other_way_in_a_solvent() {
    for (model, state, atoms, solvent) in CASES {
        let of = |atoms: &str, field: &str| {
            let request = wet((model, state, atoms, solvent), &[400.0, 120.0]);
            betas(&rotation(&request, Accuracy::Screening, &[field]).expect("a plan").0)
        };
        for (field, tolerance) in ids(Kind::MagneticField).into_iter().zip([1e-7, 1e-7, 1e-3]) {
            let here = of(atoms, field);
            let there: Vec<f64> = of(&mapped(atoms, |[x, y, z]| [x, y, -z]), field).iter().map(|b| -b).collect();
            let off = apart(&there, &here);
            println!("RESULT {field} {model} {solvent}: mirrored {off:.1e}");
            assert!(off < tolerance, "{field}: {here:?} {there:?}");
        }
    }
}

/// In any other plane, and for the molecule turned, the points on the surface change: what is left is the error of the
/// surface's grid, here against the largest β.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn turned_molecules_and_mirror_images_agree_within_the_error_of_the_surface() {
    let (c, s) = (0.6, 0.8);
    let turn = |[x, y, z]: [f64; 3]| [c * x - s * y, 0.8 * (s * x + c * y) - 0.6 * z, 0.6 * (s * x + c * y) + 0.8 * z];
    for (model, state, atoms, solvent) in CASES {
        for (accuracy, tolerance) in
            [(Accuracy::Screening, 0.03), (Accuracy::Chemical, 0.01), (Accuracy::Spectroscopic, 0.006)]
        {
            let of = |atoms: &str| {
                let request = wet((model, state, atoms, solvent), &[400.0, 120.0]);
                betas(&rotation(&request, accuracy, &["hf.magnetic.exact"]).expect("a plan").0)
            };
            let here = of(atoms);
            let largest = here.iter().fold(0.0, |m: f64, x| m.max(x.abs()));
            let off = |sign: f64, atoms: &str| {
                of(atoms).iter().zip(&here).map(|(a, b)| (sign * a - b).abs()).fold(0.0, f64::max) / largest
            };
            let turned = off(1.0, &mapped(atoms, turn));
            let both = off(-1.0, &mapped(&mapped(atoms, |[x, y, z]| [x, y, -z]), turn));
            println!(
                "RESULT {model} {state} {solvent} {accuracy:?}: turned {turned:.1e}, mirrored and turned {both:.1e}"
            );
            assert!(turned.max(both) < tolerance, "{model} {solvent} {accuracy:?}: {turned} {both}");
        }
    }
}

/// Every reaction field gives the rotation of the first one.
#[test]
fn rotations_agree_for_every_reaction_field() {
    let request = wet(CASES[2], &[589.3, 150.0]);
    for response in ["hf.dynamic.dense", "hf.dynamic.direct"] {
        let mut first: Option<Vec<f64>> = None;
        for field in ids(Kind::ReactionField) {
            let found = numbers(&rotation(&request, Accuracy::Screening, &[response, field]).expect("a plan").0);
            let off = apart(&found, first.get_or_insert_with(|| found.clone()));
            println!("RESULT {response} {field}: {off:.1e}");
            assert!(off < 1e-4, "{response} {field}: {off:e}");
        }
    }
}

/// Every edge to the field, to the response and to J and K, together, against the exact ones of the same level, which has
/// the same surface.
fn check_routes(cases: &[Case], levels: &[Accuracy], jks: &[&'static str]) {
    let mut failures = Vec::new();
    let mut applied = std::collections::BTreeSet::new();
    for case in cases {
        let request = wet(*case, &[589.3, 200.0, 110.0]);
        for &accuracy in levels {
            let exact = rotation(&request, accuracy, &["hf.magnetic.exact", "hf.dynamic.dense"]).unwrap().0;
            for (field, response) in pairs() {
                for jk in jks {
                    let force = [field, response, jk];
                    let Some((o, model)) = rotation(&request, accuracy, &force) else { continue };
                    applied.extend(force);
                    // (As in the gas phase, `prop/rotation.rs`.)
                    let tolerance = match (model, accuracy) {
                        (Model::Exact, Accuracy::Spectroscopic) => 1e-5,
                        (Model::Exact, Accuracy::Chemical) => 1e-4,
                        (Model::Exact, _) => 1e-3,
                        (_, Accuracy::Chemical) => 1e-2,
                        _ => 2e-2,
                    };
                    let worst = apart(&numbers(&o), &numbers(&exact));
                    let line = format!("{force:?} {case:?} {accuracy:?}: {worst:.1e} (tolerance {tolerance:.0e})");
                    println!("RESULT {line}");
                    if worst > tolerance {
                        failures.push(line);
                    }
                }
            }
        }
    }
    for kind in [Kind::MagneticField, Kind::DynamicResponse] {
        failures.extend(ids(kind).into_iter().filter(|r| !applied.contains(r)).map(|r| format!("{r}: never applies")));
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

#[test]
fn every_route_gives_the_rotation_in_a_solvent() {
    check_routes(
        &[("rhf/6-31g", "1 1", CATION, "water")],
        &[Accuracy::Chemical],
        &["hf.jk.s8", "hf.jk.direct", "hf.jk.df", "hf.jk.snk"],
    );
}

/// Closed and open shells, neutral and charged, a polar and a nonpolar solvent, all levels, and all ways to make J and K.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn every_route_gives_the_rotation_of_every_case_in_a_solvent() {
    check_routes(&CASES, &[Accuracy::Spectroscopic, Accuracy::Chemical, Accuracy::Screening], &ids(Kind::Jk));
}

/// A hole that can turn at no cost, in a solvent whose dielectric constant is that of its electrons alone: the rotation of
/// the hole is no excitation, whatever the points of the surface make of it, and every edge has a finite response.
#[test]
fn a_turning_hole_does_not_disturb_the_response_in_a_solvent() {
    let mut used = std::collections::BTreeSet::new();
    for turn in [0.0, 0.7, 1.9] {
        let (s, c) = f64::sin_cos(turn);
        let atoms = mapped("O 0 0 0\nH 0 0 0.97\n", |[x, y, z]| [x, c * y - s * z, s * y + c * z]);
        let request = wet(("uhf/6-31g", "0 2", &atoms, "n-hexane"), &[589.3, 150.0]);
        // (Where the hole is, is chance: every edge gets the same solution.)
        for (jk, dense) in [("hf.jk.s8", "hf.dynamic.dense"), ("hf.jk.df", "hf.dynamic.dense.df")] {
            let r = scf(&request, Accuracy::Chemical, &["hf.scf", jk]);
            let of = |id: &str| {
                let known = vec![(Kind::Scf, Value::Scf(Box::new(r.clone())))];
                match make(&request, Accuracy::Chemical, &[id], known, Kind::OpticalRotation)? {
                    Value::Property(Property::OpticalRotation(o), _) => Some(numbers(&o)),
                    _ => unreachable!(),
                }
            };
            let first = of(dense).expect("a plan");
            assert!(first.iter().all(|x| x.abs() < 100.0), "{first:?}");
            for id in ids(Kind::DynamicResponse) {
                let Some(found) = of(id) else { continue };
                used.insert(id);
                let off = apart(&found, &first);
                println!("RESULT {id} {turn}: {off:.1e}");
                assert!(off < 1e-4, "{id} {turn}: {off:e}");
            }
        }
    }
    assert_eq!(used.len(), ids(Kind::DynamicResponse).len(), "{used:?}");
}

/// The estimate of every edge to the field and to the response counts the solvent.
#[test]
fn estimates_of_light_and_magnetic_fields_count_the_solvent() {
    let edges = crate::edges();
    let text =
        include_str!("../../../tests/perf/acenes/naphthalene-cc-pvtz-energy/argo.toml").replace("cc-pvtz", "6-31g");
    let mut dry = Request { solvent: None, ..crate::input::parse(&text).unwrap() };
    dry.properties.extend(PROPERTIES.iter().filter(|p| p.name == "optical_rotation"));
    let water = Request { solvent: named("water"), ..dry.clone() };
    for kind in [Kind::MagneticField, Kind::DynamicResponse] {
        for id in ids(kind) {
            let step = |request: &Request| {
                let mut force: Vec<String> = vec![id.into()];
                force.extend(request.solvent.map(|_| "solvent.dense.kept".to_string()));
                let steering = Steering { force, ..Default::default() };
                let planner = Planner::new(&edges, Accuracy::Chemical, 8 << 30, &steering).unwrap().with_cores(1);
                let mut given = request.given().unwrap();
                if !given.iter().any(|(k, _)| *k == Kind::AuxBasis) {
                    given.push((Kind::AuxBasis, Value::Basis(Basis::new(&request.molecule, JKFIT).unwrap())));
                }
                let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
                let plan = planner.solve(&shapes, &[Kind::OpticalRotation]).unwrap();
                let field =
                    plan.steps.iter().find_map(|s| if let Shape::Scf { field, .. } = &s.shape { *field } else { None });
                (plan.steps.into_iter().find(|s| s.kind == kind).unwrap().estimate, field)
            };
            let ((gas, _), (wet, field)) = (step(&dry), step(&water));
            let field = field.expect("a field");
            println!("RESULT {id}: {:.2} s, in water {:.2} s", gas.time_s, wet.time_s);
            let least = match (kind, id.contains("dense")) {
                (Kind::MagneticField, _) => field.charges(1, 1) + 2.0 * field.contraction(1, 1),
                (_, true) => field.optical_setup(1) + field.products(24, 34, 1),
                _ => field.optical_setup(1) + 5.0 * field.response(4, 1),
            };
            let more = wet.time_s - gas.time_s;
            assert!(
                more > least && more < 60.0 * least && wet.memory_bytes >= gas.memory_bytes,
                "{id}: {more} {least}"
            );
        }
    }
}
