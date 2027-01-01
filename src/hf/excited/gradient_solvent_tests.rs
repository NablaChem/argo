//! Gradients of excited states in a solvent that is in equilibrium with them, on every route of the planner: against
//! differences of the states' own energies, the reaction fields among each other, and estimates that count the solvent.

use std::collections::{BTreeMap, BTreeSet};

use super::tests::{APPROXIMATE_GRADIENTS, StateOf, ids, state_gradient, try_state_gradient};
use super::{Method, Spins, Wanted};
use crate::hf::routes::{routes_to, unused};
use crate::hf::solvent_tests::{WATER, sums, wet};
use crate::input::Request;
use crate::planner::{Accuracy, Kind, Planner, Shape, Steering, Value};
use crate::solvent::Speed;

/// Reference orbitals, charge and multiplicity, atoms (Å), solvent, method and spin; the lowest state of these.
type Case<'a> = (&'a str, &'a str, &'a str, &'a str, Method, Spins);

const HYDRONIUM: &str = "O 0 0 0.05\nH 0 0.95 -0.2\nH 0.80 -0.47 -0.25\nH -0.82 -0.46 -0.22";
const HYDROXYL: &str = "O 0 0 0\nH 0.31 0.52 0.757";
const AMIDOGEN: &str = "N 0 0 0.05\nH 0 0.80 -0.55\nH 0 -0.78 -0.57";

fn request(&(reference, state, atoms, solvent, method, spins): &Case) -> Request {
    let excited = Some(Wanted { method, count: 1, spins, speed: Speed::Static });
    Request { excited, ..wet(&format!("{reference}/6-31g"), state, atoms, solvent) }
}

/// Every pair of an edge that makes the densities of a state and one that contracts them.
fn routes() -> Vec<[&'static str; 2]> {
    let pairs = |g| ids(Kind::RelaxedState).into_iter().map(move |r| [g, r]);
    ids(Kind::StateGradient).into_iter().flat_map(pairs).collect()
}

/// Step of the differences (bohr): longer ones feel the jumps in the third derivatives of the surface.
const STEP: f64 = 1e-3;
/// Coordinates that are moved.
const MOVED: [usize; 4] = [1, 2, 4, 5];

/// The gradients of every route are the slopes of the states' energies, and the forces add up to zero.
fn check(cases: &[Case], levels: &[Accuracy]) {
    crate::integrals::eri_grid::SINGLE_GRID.set(true);
    crate::hf::jk_snk::TIGHT.set(true);
    let (mut wrong, mut used) = (Vec::new(), BTreeSet::new());
    for case in cases {
        let request = request(case);
        for &accuracy in levels {
            // (The energies depend on the model of the integrals alone.)
            let mut slopes: BTreeMap<String, Vec<f64>> = BTreeMap::new();
            for force in routes() {
                let Some(got) = state_gradient(&request, 1, accuracy, &force) else { continue };
                assert!(got.ids.iter().any(|i| i.starts_with("solvent.")), "{:?}", got.ids);
                used.extend(force);
                let want = slopes.entry(format!("{:?}", got.model)).or_insert_with(|| {
                    let at = |x: usize, h: f64| {
                        let mut r = request.clone();
                        r.molecule.keep_frame();
                        r.molecule.coords_bohr[x / 3][x % 3] += h;
                        state_gradient(&r, 1, accuracy, &force).expect("a plan").energy
                    };
                    MOVED.iter().map(|&x| (at(x, STEP) - at(x, -STEP)) / (2.0 * STEP)).collect()
                });
                let off = |(x, want): (&usize, &f64)| (got.gradient[*x] - want).abs();
                let worst = MOVED.iter().zip(want.iter()).map(off).fold(0.0, f64::max);
                let allowed = if accuracy == Accuracy::Spectroscopic { 1e-6 } else { 1e-5 };
                let line = format!("{case:?} {accuracy:?} {force:?}: {worst:.1e}, sum {:.1e}", sums(&got.gradient));
                println!("RESULT {line}");
                if !(worst < allowed) || sums(&got.gradient) > 1e-6 {
                    wrong.push(line);
                }
            }
        }
    }
    crate::integrals::eri_grid::SINGLE_GRID.set(false);
    crate::hf::jk_snk::TIGHT.set(false);
    let except = if levels.contains(&Accuracy::Chemical) { &[] } else { APPROXIMATE_GRADIENTS };
    wrong.extend(unused(&routes_to(&[Kind::StateGradient, Kind::RelaxedState]), &used, except));
    assert!(wrong.is_empty(), "{} failures:\n{}", wrong.len(), wrong.join("\n"));
}

#[test]
fn gradients_of_states_are_slopes_in_a_solvent() {
    let cases = [
        ("rhf", "0 1", WATER, "water", Method::Tdhf, Spins::Singlet),
        ("uhf", "0 2", HYDROXYL, "water", Method::Tdhf, Spins::Mixed),
    ];
    check(&cases, &[Accuracy::Spectroscopic]);
}

/// Singlets, triplets and unrestricted orbitals, TD-HF and CIS, neutral and charged, water and a nonpolar solvent.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn gradients_of_all_kinds_of_states_are_slopes_in_a_solvent() {
    use Method::{Cis, Tdhf};
    use Spins::{Mixed, Singlet, Triplet};
    let cases = [
        ("rhf", "0 1", WATER, "water", Tdhf, Singlet),
        ("rhf", "0 1", WATER, "n-hexane", Tdhf, Triplet),
        ("rhf", "1 1", HYDRONIUM, "water", Tdhf, Triplet),
        ("rhf", "1 1", HYDRONIUM, "n-hexane", Cis, Singlet),
        ("rhf", "0 1", WATER, "water", Cis, Triplet),
        ("uhf", "0 2", AMIDOGEN, "water", Tdhf, Mixed),
        ("uhf", "0 2", AMIDOGEN, "n-hexane", Cis, Mixed),
        ("uhf", "1 2", WATER, "water", Cis, Mixed),
        ("uhf", "1 2", WATER, "n-hexane", Tdhf, Mixed),
    ];
    check(&cases, &[Accuracy::Spectroscopic, Accuracy::Chemical]);
}

/// Whatever makes the reaction field, and whatever J and K, the gradient is the same.
#[test]
fn gradients_of_states_agree_for_every_reaction_field() {
    let request = request(&("uhf", "0 2", AMIDOGEN, "water", Method::Tdhf, Spins::Mixed));
    for relaxed in ["hf.exc.relaxed.direct", "hf.exc.relaxed.df"] {
        let mut first: Option<StateOf> = None;
        for field in ids(Kind::ReactionField) {
            let got = state_gradient(&request, 1, Accuracy::Chemical, &[relaxed, field]).expect("a plan");
            let first = first
                .get_or_insert_with(|| state_gradient(&request, 1, Accuracy::Chemical, &[relaxed, field]).unwrap());
            let off = first.gradient.iter().zip(&got.gradient).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
            println!("RESULT {relaxed} {field}: {off:.1e}");
            assert!(off < 1e-5 && (first.energy - got.energy).abs() < 1e-6, "{relaxed} {field}: {off:e}");
        }
    }
}

/// States that the solvent answers to with its electrons alone are not those of the relaxed surface: no gradient is made
/// of them.
#[test]
fn states_out_of_equilibrium_have_no_gradient() {
    let mut request = request(&("rhf", "0 1", WATER, "water", Method::Tdhf, Spins::Singlet));
    request.excited = request.excited.map(|w| Wanted { speed: Speed::Optical, ..w });
    for relaxed in ids(Kind::RelaxedState) {
        let made = std::panic::catch_unwind(|| state_gradient(&request, 1, Accuracy::Chemical, &[relaxed]).is_some());
        let message = made.expect_err(relaxed).downcast::<String>().unwrap();
        assert!(message.contains("equilibrium"), "{relaxed}: {message}");
    }
}

/// The estimate of every edge counts the solvent, in time and memory.
#[test]
fn estimates_of_gradients_of_states_count_the_solvent() {
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    let text =
        include_str!("../../../tests/perf/acenes/naphthalene-cc-pvtz-energy/argo.toml").replace("cc-pvtz", "6-31g");
    let excited = Some(Wanted { method: Method::Cis, count: 1, spins: Spins::Singlet, speed: Speed::Static });
    let dry = Request { solvent: None, excited, ..crate::input::parse(&text).unwrap() };
    let water = Request { solvent: crate::solvent::named("water"), ..dry.clone() };
    for kind in [Kind::RelaxedState, Kind::StateGradient] {
        for id in ids(kind) {
            let step = |request: &Request| {
                let steering = Steering { force: vec![id.into()], ..Default::default() };
                let planner = Planner::new(&edges, Accuracy::Chemical, 8 << 30, &steering).unwrap().with_cores(1);
                let mut given = request.given().unwrap();
                let aux = crate::integrals::Basis::new(&request.molecule, crate::integrals::JKFIT).unwrap();
                given.retain(|(k, _)| *k != Kind::AuxBasis);
                given.push((Kind::AuxBasis, Value::Basis(aux)));
                let mut shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
                shapes.push((Kind::Followed, Shape::Followed));
                let plan = planner.solve(&shapes, &[Kind::StateGradient]).unwrap();
                let field =
                    plan.steps.iter().find_map(|s| if let Shape::Scf { field, .. } = &s.shape { *field } else { None });
                (plan.steps.into_iter().find(|s| s.kind == kind).unwrap().estimate, field)
            };
            let ((gas, _), (wet, field)) = (step(&dry), step(&water));
            let (more, field) = (wet.time_s - gas.time_s, field.expect("a field"));
            println!("RESULT {id}: {:.2} s, {more:.2} s more in water", gas.time_s);
            let (least, bytes) = if kind == Kind::RelaxedState {
                (8.0 * field.response(1, 1), field.response_bytes(2))
            } else {
                (field.derivatives(3, 3, 1), field.derivative_bytes(3, 3))
            };
            assert!(more > 0.99 * least && more < 3.0 * least, "{id}: {more} {least}");
            assert!(wet.memory_bytes >= gas.memory_bytes.max(bytes), "{id}");
        }
    }
}

/// Atoms on a line: where along it (Å).
type Line = &'static [(&'static str, f64)];

/// Linear molecules whose electrons can turn about the axis: holes in one of two orbitals of the same energy, and a bond so
/// long that the density is no longer round. Charge and multiplicity.
const TURNING: [(&str, Line); 8] = [
    ("0 2", &[("O", 0.0), ("H", 0.97)]),
    ("0 2", &[("S", 0.0), ("H", 1.34)]),
    ("0 2", &[("C", 0.0), ("H", 1.12)]),
    ("0 2", &[("N", 0.0), ("O", 1.15)]),
    ("0 3", &[("N", 0.0), ("N", 1.6)]),
    ("0 2", &[("Cl", 0.0), ("O", 1.57)]),
    ("1 2", &[("O", -1.18), ("C", 0.0), ("O", 1.18)]),
    ("1 2", &[("H", -1.68), ("C", -0.61), ("C", 0.61), ("H", 1.68)]),
];

/// The solution has a rotation that costs nothing in equilibrium but for what the points of the surface do, of either sign.
/// It is no state, and nothing that the orbitals answer with: the lowest state is the same one whatever the orientation,
/// with forces along the axis. Whether noise gets into the answer depends on the order in which threads add up (issue #62:
/// in up to a third of the runs), so all is done several times.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn electrons_that_can_turn_about_the_axis_are_no_state_and_no_response() {
    let (mut wrong, mut used) = (Vec::new(), BTreeSet::new());
    let solvents = [("water", Accuracy::Screening, 6), ("n-hexane", Accuracy::Spectroscopic, 1)];
    for (state, line) in TURNING {
        let name: String = line.iter().map(|(element, _)| *element).collect();
        for (solvent, accuracy, repeats) in solvents {
            let mut first: Option<(f64, Vec<f64>)> = None;
            for k in 0..8 {
                let (t, f) = (0.13 + 0.26 * k as f64, 0.7 * k as f64);
                let axis = [t.sin() * f.cos(), t.sin() * f.sin(), t.cos()];
                let place = |(element, at): &(&str, f64)| {
                    let [x, y, z] = axis.map(|x| at * x);
                    format!("{element} {x} {y} {z}\n")
                };
                let atoms: String = line.iter().map(place).collect();
                let request = request(&("uhf", state, &atoms, solvent, Method::Tdhf, Spins::Mixed));
                for relaxed in ids(Kind::RelaxedState) {
                    for _ in 0..repeats {
                        let label = format!("{name} {solvent} {k} {relaxed}");
                        let got = match try_state_gradient(&request, 1, accuracy, &[relaxed]) {
                            // (Fitted integrals are refused at the highest level.)
                            None => break,
                            Some(Ok(got)) => got,
                            // (All are counted before the test fails.)
                            Some(Err(why)) => {
                                println!("RESULT {label}: {why}");
                                wrong.push(format!("{label}: {why}"));
                                continue;
                            }
                        };
                        used.insert(relaxed);
                        let forces = got.gradient.chunks(3);
                        let along: Vec<f64> = forces.clone().map(|g| (0..3).map(|x| axis[x] * g[x]).sum()).collect();
                        let of = |(g, a): (&[f64], &f64)| (0..3).fold(0.0f64, |m, x| m.max((g[x] - a * axis[x]).abs()));
                        let across = forces.zip(&along).map(of).fold(0.0, f64::max);
                        println!("RESULT {label}: {:.6} {along:.5?} {across:.1e}", got.energy);
                        let (energy, slopes) = first.get_or_insert_with(|| (got.energy, along.clone()));
                        let change = along.iter().zip(slopes.iter()).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
                        if (got.energy - *energy).abs() > 1e-4 || change > 1e-4 || across > 1e-6 {
                            wrong.push(format!("{label}: {} {along:?} {across:.1e}", got.energy));
                        }
                    }
                }
            }
        }
    }
    wrong.extend(unused(&ids(Kind::RelaxedState), &used, &[]));
    assert!(wrong.is_empty(), "{} failures:\n{}", wrong.len(), wrong.join("\n"));
}

/// Helium off the axis of stretched N₂: no rotation costs nothing exactly, but one of the electrons almost, with a curvature
/// of noise below zero. The response is there all the same, and the same one on every route and every time. (The SCF ends
/// with the electrons turned a little differently from run to run, which the energy of the state shows, by up to 4e-5:
/// runs that ended alike are compared.)
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn electrons_that_can_almost_turn_have_a_response() {
    let mut wrong = Vec::new();
    for angle in [1e-4, 1e-2, 0.1, 0.3] {
        let (x, z) = (3.0 * f64::sin(angle), 1.6 + 3.0 * f64::cos(angle));
        let atoms = format!("N 0 0 0\nN 0 0 1.6\nHe {x} 0 {z}");
        let request = request(&("uhf", "0 3", &atoms, "water", Method::Tdhf, Spins::Mixed));
        let mut before: Vec<(f64, Vec<f64>)> = Vec::new();
        for relaxed in ids(Kind::RelaxedState) {
            for _ in 0..8 {
                let label = format!("{angle} {relaxed}");
                let got = try_state_gradient(&request, 1, Accuracy::Screening, &[relaxed]).expect("a plan");
                match got {
                    Err(why) => wrong.push(format!("{label}: {why}")),
                    Ok(got) => {
                        let alike = before.iter().filter(|(energy, _)| (energy - got.energy).abs() < 1e-6);
                        let off = alike.flat_map(|(_, g)| g.iter().zip(&got.gradient));
                        let worst = off.fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
                        println!("RESULT {label}: {:.6} {worst:.1e}", got.energy);
                        if !(worst < 1e-4) {
                            wrong.push(format!("{label}: {worst:.1e}"));
                        }
                        before.push((got.energy, got.gradient));
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{} failures:\n{}", wrong.len(), wrong.join("\n"));
}
