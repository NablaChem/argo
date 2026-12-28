//! Excited states in a solvent on every route of the planner: against PySCF (`tests/exc_solvent/`), the routes among each
//! other, degenerate states that the surface splits, unstable triplets, and estimates that count the solvent.

use super::tests::{check_routes_of, compare, ids};
use super::{Excited, Method, Spin, Spins, Wanted};
use crate::hf::Route;
use crate::input::Request;
use crate::planner::{Accuracy, Kind, Planner, Shape, Steering, Value};
use crate::prop::Property;
use crate::reference::{Case, Report};
use crate::solvent::Speed;

fn cases() -> Vec<Case> {
    let mut cases = crate::reference::load("exc_solvent");
    // (Energies of ground states: `hf/solvent_tests.rs`.)
    cases.iter_mut().for_each(|c| c.values.retain(|p, _| p != "energy_in_solvent"));
    cases
}

/// TD-HF and CIS in water and nonpolar solvents, neutral and charged, singlets, triplets and unrestricted orbitals: energies,
/// oscillator and rotatory strengths, with a solvent that follows as fast as light, exact and fitted, and with one that
/// has all the time it needs.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn states_in_solvents_match_pyscf() {
    let cases = cases();
    let mut report = Report::new("exc_solvent", &cases);
    for case in &cases {
        let exact = Route { force: &["hf.exc.dense"], ..Route::at(Accuracy::Spectroscopic) };
        compare(&mut report, case, exact, Speed::Optical, "");
        compare(&mut report, case, exact, Speed::Static, "_static");
        let fitted = Route { force: &["hf.exc.dense.df"], fitting: true, ..Route::at(Accuracy::Chemical) };
        compare(&mut report, case, fitted, Speed::Optical, "_df");
    }
    report.finish();
}

#[test]
fn every_route_gives_the_states_in_a_solvent() {
    check_routes_of(&cases(), &["water-in-water-rhf"], Accuracy::Chemical, &[3]);
}

/// Unrestricted orbitals, a nonpolar solvent, ions, and all levels of accuracy.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn every_route_gives_the_states_of_every_case_in_a_solvent() {
    let cases = cases();
    let all: Vec<&str> = cases.iter().map(|c| c.name.as_str()).collect();
    check_routes_of(&cases, &all, Accuracy::Chemical, &[1, 12]);
    check_routes_of(&cases, &all, Accuracy::Screening, &[4]);
    check_routes_of(&cases, &["water-in-water-rhf", "amidogen-in-toluene-uhf"], Accuracy::Spectroscopic, &[4]);
}

/// A molecule in a solvent with `count` states of each spin.
fn wet(method: &str, state: &str, atoms: &str, solvent: &str, count: usize) -> Request {
    let spins = if method.starts_with("rhf") { Spins::Both } else { Spins::Mixed };
    let excited = Some(Wanted { method: Method::Tdhf, count, spins, speed: Speed::Optical });
    Request { solvent: crate::solvent::named(solvent), excited, ..crate::input::request_of(method, state, atoms) }
}

fn states(request: &Request, accuracy: Accuracy, force: &[&str]) -> Option<Excited> {
    let route = Route { force, fitting: true, memory: 4 << 30, ..Route::at(accuracy) };
    match route.solve(request, Kind::ExcitedStates)?.unwrap_or_else(|e| panic!("{force:?}: {e}")).value {
        Value::Property(Property::Excited(e), _) => Some(e),
        _ => unreachable!(),
    }
}

/// Every reaction field gives the states of the first one, at both speeds of the solvent, from the whole matrices and
/// from products with trial vectors. Triplets do not feel the speed; singlets are lower the more the solvent follows.
#[test]
fn states_agree_for_every_reaction_field() {
    let request = wet("rhf/6-31g", "0 1", crate::hf::solvent_tests::WATER, "water", 3);
    let of = |e: &Excited, spin: Spin| -> Vec<f64> {
        e.states.iter().filter(|s| s.spin == spin).map(|s| s.energy).collect()
    };
    for route in ["hf.exc.dense", "hf.exc.direct"] {
        let at = |speed: Speed, field: &str| {
            let excited = request.excited.map(|w| Wanted { speed, ..w });
            states(&Request { excited, ..request.clone() }, Accuracy::Chemical, &[route, field]).expect("a plan")
        };
        let mut first: Vec<Excited> = Vec::new();
        for field in ids(Kind::ReactionField) {
            let found = [Speed::Static, Speed::Optical].map(|s| at(s, field));
            for (a, b) in first.iter().zip(&found) {
                for spin in [Spin::Singlet, Spin::Triplet] {
                    for (a, b) in of(a, spin).iter().zip(of(b, spin)) {
                        assert!((a - b).abs() < 1e-6, "{route} {field} {spin:?}: {a} {b}");
                    }
                }
            }
            for (slow, fast) in of(&found[0], Spin::Singlet).iter().zip(of(&found[1], Spin::Singlet)) {
                assert!(*slow < fast - 1e-6, "{route} {field}: {slow} {fast}");
            }
            for (slow, fast) in of(&found[0], Spin::Triplet).iter().zip(of(&found[1], Spin::Triplet)) {
                assert!((slow - fast).abs() < 1e-7, "{route} {field}: {slow} {fast}");
            }
            if first.is_empty() {
                first.extend(found);
            }
        }
    }
}

/// Molecules with degenerate states: method, charge and multiplicity, atoms (Å).
const SYMMETRIC: [(&str, &str, &str); 4] = [
    ("rhf", "0 1", "N 0 0 0\nN 0 0 1.1"),
    ("rhf", "1 1", "N 0 0 0\nH 0.59 0.59 0.59\nH 0.59 -0.59 -0.59\nH -0.59 0.59 -0.59\nH -0.59 -0.59 0.59"),
    ("rhf", "0 1", "N 0 0 0.1\nH 0.94 0 -0.27\nH -0.47 0.8140638795573 -0.27\nH -0.47 -0.8140638795573 -0.27"),
    ("uhf", "0 3", "N 0 0 0\nH 0 0 1.04"),
];

/// The molecule turned, so that the points of the surface have none of its symmetry.
fn turned(mut request: Request, by: f64) -> Request {
    let (s, c) = by.sin_cos();
    for x in &mut request.molecule.coords_bohr {
        let [x0, y0, z0] = *x;
        let (y1, z1) = (c * y0 - s * z0, s * y0 + c * z0);
        *x = [c * x0 - s * y1, s * x0 + c * y1, z1];
    }
    request
}

/// How many states of each spin belong together, from the lowest up.
fn sets(found: &Excited, spin: Spin) -> Vec<usize> {
    let mut sets = Vec::new();
    let mut last = f64::NEG_INFINITY;
    for s in found.states.iter().filter(|s| s.spin == spin) {
        if s.energy - last < found.same {
            *sets.last_mut().unwrap() += 1;
        } else {
            sets.push(1);
        }
        last = s.energy;
    }
    sets
}

/// The surface of a solvent splits degenerate states a little. They still count as degenerate: the sets are those of the
/// gas phase, and whatever the number of states asked for, no set is cut, on any route.
#[test]
fn degenerate_states_come_together_in_a_solvent() {
    check_degenerate(&SYMMETRIC[1..2], &[Accuracy::Chemical]);
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn degenerate_states_come_together_in_a_solvent_at_every_accuracy() {
    check_degenerate(&SYMMETRIC, &[Accuracy::Screening, Accuracy::Chemical, Accuracy::Spectroscopic]);
}

fn check_degenerate(molecules: &[(&str, &str, &str)], levels: &[Accuracy]) {
    let mut cut = 0;
    for (method, state, atoms) in molecules {
        let request = |count| turned(wet(&format!("{method}/6-31g"), state, atoms, "water", count), 0.7);
        let gas = Request { solvent: None, ..request(6) };
        let gas = states(&gas, Accuracy::Spectroscopic, &["hf.exc.dense"]).expect("a plan");
        for &accuracy in levels {
            for route in ids(Kind::ExcitedStates) {
                for count in [1, 2, 3, 4] {
                    let Some(found) = states(&request(count), accuracy, &[route]) else {
                        assert!(accuracy == Accuracy::Spectroscopic && route.contains("df"), "{route}");
                        continue;
                    };
                    for spin in [Spin::Singlet, Spin::Triplet, Spin::Mixed] {
                        let (all, got) = (sets(&gas, spin), sets(&found, spin));
                        assert_eq!(got, all[..got.len()], "{atoms} {accuracy:?} {route} {count} {spin:?}");
                        let (states, before) = (got.iter().sum::<usize>(), got.iter().rev().skip(1).sum::<usize>());
                        assert!(
                            got.is_empty() || (states >= count && before < count),
                            "{atoms} {route} {count}: {got:?}"
                        );
                        cut += usize::from(states > count);
                    }
                }
            }
        }
    }
    assert!(cut >= 10 * molecules.len(), "only {cut} sets were longer than asked for");
}

/// Stretched hydrogen in water, unstable towards orbitals that differ between the spins: one triplet has no real energy, on
/// every route, and the singlets are there. (The solvent's answer to an excitation is weaker than that to the ground
/// state, at whose minimum the singlets' A + B is positive definite.)
#[test]
fn an_unstable_triplet_is_left_out_in_a_solvent() {
    let request = wet("rhf/cc-pvdz", "0 1", "H 0 0 0\nH 0 0 1.6", "water", 2);
    for route in ids(Kind::ExcitedStates) {
        for speed in [Speed::Static, Speed::Optical] {
            let excited = request.excited.map(|w| Wanted { speed, ..w });
            let found = states(&Request { excited, ..request.clone() }, Accuracy::Chemical, &[route]).expect("a plan");
            assert_eq!((found.unstable, found.states.len()), (1, 4), "{route} {speed:?}");
        }
    }
}

/// The estimate of every route counts the solvent where it takes part: the more iterations the more, and not at all for
/// triplets of closed shells.
#[test]
fn estimates_of_excited_states_count_the_solvent() {
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    let text =
        include_str!("../../../tests/perf/acenes/naphthalene-cc-pvtz-energy/argo.toml").replace("cc-pvtz", "6-31g");
    let dry = Request { solvent: None, ..crate::input::parse(&text).unwrap() };
    let water = Request { solvent: crate::solvent::named("water"), ..dry.clone() };
    for id in ids(Kind::ExcitedStates) {
        let step = |request: &Request, spins, speed| {
            let excited = Some(Wanted { method: Method::Tdhf, count: 3, spins, speed });
            let request = Request { excited, ..request.clone() };
            let steering = Steering { force: vec![id.into(), "solvent.dense.kept".into()], ..Default::default() };
            let steering = if request.solvent.is_some() {
                steering
            } else {
                Steering { force: vec![id.into()], ..Default::default() }
            };
            let planner = Planner::new(&edges, Accuracy::Chemical, 8 << 30, &steering).unwrap().with_cores(1);
            let mut given = request.given().unwrap();
            if !given.iter().any(|(k, _)| *k == Kind::AuxBasis) {
                let aux = crate::integrals::Basis::new(&request.molecule, crate::integrals::JKFIT).unwrap();
                given.push((Kind::AuxBasis, Value::Basis(aux)));
            }
            let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
            let plan = planner.solve(&shapes, &[Kind::ExcitedStates]).unwrap();
            let field =
                plan.steps.iter().find_map(|s| if let Shape::Scf { field, .. } = &s.shape { *field } else { None });
            (plan.steps.into_iter().find(|s| s.kind == Kind::ExcitedStates).unwrap().estimate, field)
        };
        let more = |spins, speed| {
            let ((gas, _), (wet, field)) = (step(&dry, spins, speed), step(&water, spins, speed));
            println!("RESULT {id} {spins:?} {speed:?}: {:.2} s, in water {:.2} s", gas.time_s, wet.time_s);
            assert!(wet.memory_bytes >= gas.memory_bytes);
            (wet.time_s - gas.time_s, field.expect("a field"))
        };
        let (slow, field) = more(Spins::Singlet, Speed::Static);
        let least = if id.contains("dense") { field.products(24, 34, 1) } else { 5.0 * field.response(4, 1) };
        assert!(slow > least, "{id}: {slow} {least}");
        let (fast, _) = more(Spins::Singlet, Speed::Optical);
        assert!((fast - slow - field.optical_setup(1)).abs() < 1e-6 * fast, "{id}: {fast} {slow}");
        assert!((more(Spins::Both, Speed::Optical).0 - fast).abs() < 1e-6 * fast, "{id}");
        assert!(more(Spins::Triplet, Speed::Optical).0.abs() < 1e-9, "{id}");
    }
}

/// Time and memory of every route with and without water, estimated and as they are, with the products and iterations of
/// the searches: p-nitroaniline, whose lowest strong state is a transfer of charge.
#[test]
#[ignore = "a measurement"]
fn timings() {
    let atoms = "C 0 1.21 0.69\nC 0 1.21 -0.69\nC 0 0 -1.41\nC 0 -1.21 -0.69\nC 0 -1.21 0.69\nC 0 0 1.39\nN 0 0 2.84\n\
                 O 0 1.08 3.42\nO 0 -1.08 3.42\nN 0 0 -2.78\nH 0 0.86 -3.28\nH 0 -0.86 -3.28\nH 0 2.13 1.25\n\
                 H 0 2.14 -1.25\nH 0 -2.14 -1.25\nH 0 -2.13 1.25";
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    for basis in ["6-31g", "6-31g*"] {
        for (cores, field) in [(1, "solvent.dense.kept"), (6, "solvent.dense.kept"), (6, "solvent.iterative.direct")] {
            for id in ids(Kind::ExcitedStates) {
                for solvent in ["", "water"] {
                    let request = wet(&format!("rhf/{basis}"), "0 1", atoms, "water", 3);
                    let request = Request { solvent: crate::solvent::named(solvent), ..request };
                    let mut force: Vec<String> = vec![id.into()];
                    force.extend(request.solvent.map(|_| field.to_string()));
                    let steering = Steering { force, ..Default::default() };
                    let planner = Planner::new(&edges, Accuracy::Chemical, 16 << 30, &steering).unwrap();
                    let planner = planner.with_cores(cores);
                    let mut given = request.given().unwrap();
                    let aux = crate::integrals::Basis::new(&request.molecule, crate::integrals::JKFIT).unwrap();
                    given.push((Kind::AuxBasis, Value::Basis(aux)));
                    let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
                    let plan = planner.solve(&shapes, &[Kind::ExcitedStates]).unwrap();
                    let step = plan.steps.iter().find(|s| s.id == id).unwrap().estimate;
                    println!("RESULT {basis} {cores} cores {field} {id} {solvent}: {:.2} s planned", step.time_s);
                    planner.execute(&plan, given).unwrap();
                }
            }
        }
    }
}
