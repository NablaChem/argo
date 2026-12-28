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

/// A radical whose hole can turn among two orbitals of the same energy: the solution has a rotation that costs nothing in
/// equilibrium but for what the points of the surface do, of either sign (ω² up to 2e-7). It is no state, and no reason to
/// refuse a gradient: the lowest state is the same one whatever the orientation, with a force along the bond.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn a_hole_that_can_turn_is_no_state() {
    let not_converged = format!("second-order SCF did not converge in {} steps", crate::hf::second_order::NEWTON_STEPS);
    let (mut wrong, mut without, mut used) = (Vec::new(), 0, BTreeSet::new());
    let (water, hexane) = (("water", Accuracy::Screening), ("n-hexane", Accuracy::Spectroscopic));
    let cases = [("O", 0.97, water), ("S", 1.34, water), ("C", 1.12, water), ("O", 0.97, hexane), ("C", 1.12, hexane)];
    for (heavy, length, (solvent, accuracy)) in cases {
        let mut found: Vec<(f64, f64)> = Vec::new();
        for k in 0..8 {
            let (t, f) = (0.13 + 0.26 * k as f64, 0.7 * k as f64);
            let axis = [t.sin() * f.cos(), t.sin() * f.sin(), t.cos()];
            let [x, y, z] = axis.map(|x| length * x);
            let atoms = format!("{heavy} 0 0 0\nH {x} {y} {z}");
            let request = request(&("uhf", "0 2", &atoms, solvent, Method::Tdhf, Spins::Mixed));
            let ground = crate::hf::Route { memory: 4 << 30, ..crate::hf::Route::at(accuracy) };
            let ground = ground.scf(&request).0.energy;
            for relaxed in ids(Kind::RelaxedState) {
                let got = match try_state_gradient(&request, 1, accuracy, &[relaxed]) {
                    // (Fitted integrals are refused at the highest level.)
                    None => continue,
                    Some(Ok(got)) => got,
                    // (https://github.com/NablaChem/argo/issues/54. All are counted before the test fails.)
                    Some(Err(why)) if why == not_converged => {
                        println!("RESULT {heavy}H {solvent} {k} {relaxed}: {why}");
                        without += 1;
                        continue;
                    }
                    Some(Err(why)) => panic!("{why}"),
                };
                used.insert(relaxed);
                let along: f64 = (0..3).map(|x| axis[x] * got.gradient[3 + x]).sum();
                let across = (0..3).fold(0.0f64, |m, x| m.max((got.gradient[3 + x] - along * axis[x]).abs()));
                let energy = got.energy - ground;
                println!("RESULT {heavy}H {solvent} {k} {relaxed}: {energy:.6} {along:.5} {across:.1e}");
                found.push((energy, along));
                let (e, g) = found[0];
                if (energy - e).abs() > 1e-4 || (along - g).abs() > 1e-4 || across > 1e-6 {
                    wrong.push(format!("{heavy}H {solvent} {k} {relaxed}: {energy} {along} {across}"));
                }
            }
        }
    }
    wrong.extend(unused(&ids(Kind::RelaxedState), &used, &[]));
    assert!(without == 0, "{without} have no solution");
    assert!(wrong.is_empty(), "{wrong:#?}");
}
