//! Optimizations of a small molecule on every Hartree-Fock route of the planner's edge list: whatever
//! algorithm the planner chooses, its energies and gradients must be good enough to converge.

use super::*;
use crate::hf::routes::Route;

/// Water, or its cation, away from the minimum.
fn water(method: &str, state: &str, accuracy: Accuracy) -> Request {
    let mut r = crate::input::request_of(
        &format!("{method}/6-31g"),
        state,
        "O 0 0.05 0.10\nH 0 0.85 -0.45\nH 0.05 -0.70 -0.50",
    );
    r.properties.extend(crate::input::PROPERTIES.iter().filter(|p| p.name == "forces"));
    r.geometry = Some(Geometry { convergence: Convergence::Tight, constraints: vec![], state: None });
    r.accuracy = accuracy;
    r
}

/// Energy, bond lengths and angle (bohr, radian) at the minimum; `None` if there is no plan with `force`.
fn minimum(mut request: Request, force: &[&str]) -> Option<Result<[f64; 4], String>> {
    request.steering.force = force.iter().map(|s| s.to_string()).collect();
    let edges = crate::edges(request.theory());
    let plans = || Planner::new(&edges, request.accuracy, 4 << 30, &request.steering);
    model(&request, &plans).ok()?;
    let geometry = request.geometry.clone().unwrap();
    let mut geometries = 0;
    let found = optimize(&request, &geometry, &plans, &mut |_, _| geometries += 1);
    Some(found.and_then(|f| {
        let o = &f.outcome;
        match (&o.failure, o.minimum.map(|m| m.nature)) {
            (Some(why), _) => return Err(why.clone()),
            (None, Some(opt::Nature::Minimum)) => {}
            (None, other) => return Err(format!("not a minimum: {other:?}")),
        }
        if geometries > 25 {
            return Err(format!("{geometries} geometries"));
        }
        let to = |i: usize| -> Vec<f64> { (0..3).map(|k| o.x[3 * i + k] - o.x[k]).collect() };
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let (a, b) = (to(1), to(2));
        let (ra, rb) = (dot(&a, &a).sqrt(), dot(&b, &b).sqrt());
        Ok([o.energy, ra, rb, (dot(&a, &b) / ra / rb).acos()])
    }))
}

/// Every route that makes an SCF, its integrals, its Coulomb and exchange matrices or a gradient ends at the
/// minimum of exact integrals, within the errors of its energy model.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn every_route_optimizes_a_small_molecule() {
    let kinds = [Kind::Scf, Kind::Jk, Kind::Eri, Kind::Gradient];
    let mut wrong = Vec::new();
    for (method, state) in [("rhf", "0 1"), ("uhf", "1 2"), ("rohf", "1 2")] {
        let exact = minimum(water(method, state, Accuracy::Spectroscopic), &["hf.grad.exact"]).unwrap().unwrap();
        for edge in crate::edges(crate::input::Theory::HartreeFock).iter().filter(|e| kinds.contains(&e.output())) {
            // The first accuracy at which the route is offered.
            let found = [Accuracy::Chemical, Accuracy::Screening, Accuracy::Spectroscopic]
                .into_iter()
                .find_map(|a| Some((a, minimum(water(method, state, a), &[edge.id()])?)));
            let line = format!("{} {method}: {found:?}", edge.id());
            println!("RESULT {line}");
            let fine = match &found {
                None => method != "rhf",
                Some((_, Err(_))) => false,
                Some((_, Ok(f))) => (f[0] - exact[0]).abs() < 3e-4 && (1..4).all(|k| (f[k] - exact[k]).abs() < 3e-3),
            };
            if !fine {
                wrong.push(line);
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The largest component of the gradient among `values`.
fn slope(values: &[(Kind, Value)]) -> f64 {
    let of = |v: &Value| match v {
        Value::Gradient { gradient, .. } => Some(gradient.as_flattened().iter().fold(0.0f64, |m, x| m.max(x.abs()))),
        _ => None,
    };
    values.iter().find_map(|(_, v)| of(v)).expect("a gradient")
}

/// In a solvent: every geometry on the way is in the same one, its SCF started from the earlier ones; the end is a
/// stationary point of the energy in the solvent, and the properties there are in it too; coordinates can be held.
#[test]
fn a_molecule_is_optimized_in_a_solvent() {
    let mut wet = water("rhf", "0 1", Accuracy::Chemical);
    wet.solvent = crate::solvent::named("water");
    let wanted = ["dipole", "ir_frequencies"];
    wet.properties.extend(crate::input::PROPERTIES.iter().filter(|p| wanted.contains(&p.name)));
    let gas = Request { solvent: None, ..wet.clone() };
    let bond = |x: &[f64], i: usize| (0..3).map(|k| (x[3 * i + k] - x[k]).powi(2)).sum::<f64>().sqrt();
    let run = |request: &Request| {
        let edges = crate::edges(crate::input::Theory::HartreeFock);
        let plans = || Planner::new(&edges, request.accuracy, 4 << 30, &request.steering);
        let mut way: Vec<(Molecule, f64)> = Vec::new();
        let geometry = request.geometry.clone().unwrap();
        let found = optimize(request, &geometry, &plans, &mut |m, p| way.push((m.clone(), p.energy))).unwrap();
        assert!(found.outcome.failure.is_none(), "{:?}", found.outcome.failure);
        (found, way)
    };
    let dipole = |values: &[(Kind, Value)]| {
        let of = |v: &Value| match v {
            Value::Property(p, _) => crate::prop::tests::numbers(Kind::Dipole, p).first().map(|p| p.1.clone()),
            _ => None,
        };
        let d = values.iter().find_map(|(_, v)| of(v)).expect("a dipole moment");
        d.iter().map(|x| x * x).sum::<f64>().sqrt()
    };
    let energy = |r: &Request| Route::at(Accuracy::Spectroscopic).scf(r).0.energy;
    let at = |m: &Molecule| Request { molecule: m.clone(), ..wet.clone() };
    let ((free, way), (dry, _)) = (run(&wet), run(&gas));
    assert_eq!(free.outcome.minimum.unwrap().nature, opt::Nature::Minimum);
    assert!(slope(&free.values) < 1e-4, "{}", slope(&free.values));
    let vibrations = free.values.iter().find_map(|(_, v)| match v {
        Value::Property(crate::prop::Property::Vibrations(v), _) => Some(v.wavenumbers.clone()),
        _ => None,
    });
    let vibrations = vibrations.expect("vibrations");
    assert!(vibrations.len() == 3 && vibrations.iter().all(|w| *w > 1000.0), "{vibrations:?}");
    // The energies on the way are those of the solvent (110 points apart by less than 1e-4 hartree from 590).
    for (m, e) in &way {
        assert!((energy(&at(m)) - e).abs() < 1e-4, "{e}");
    }
    assert!(free.scf_iterations.last().unwrap() < &free.scf_iterations[0], "{:?}", free.scf_iterations);
    let Some((_, Value::Scf(r))) = free.values.iter().find(|(k, _)| *k == Kind::Scf) else { panic!("an SCF") };
    assert_eq!(r.solvent.as_ref().unwrap().field.solvent.name, "water");
    // Water in water is more polar, its bonds are longer; and it gains more than the vertical free energy.
    let (d, d0) = (dipole(&free.values), dipole(&dry.values));
    let (b, b0) = (bond(&free.outcome.x, 1), bond(&dry.outcome.x, 1));
    println!("RESULT dipole {d:.4} {d0:.4}, bond {b:.4} {b0:.4}, {} geometries", way.len());
    assert!(d > d0 + 0.05 && b > b0 + 1e-3);
    assert!(free.outcome.energy < energy(&at(&dry.molecule)) + 2e-5);

    let held = Request {
        geometry: Some(Geometry {
            constraints: vec![opt::Constraint { what: opt::Internal::Distance(0, 1), target: Some(1.9) }],
            ..wet.geometry.clone().unwrap()
        }),
        ..wet.clone()
    };
    let (held, _) = run(&held);
    assert!((bond(&held.outcome.x, 1) - 1.9).abs() < 1e-5);
    let Some((_, Value::Gradient { gradient: g, .. })) = held.values.iter().find(|(k, _)| *k == Kind::Gradient) else {
        panic!("a gradient")
    };
    // What force is left is along the bond.
    let x = &held.outcome.x;
    let along: Vec<f64> = (0..3).map(|k| (x[3 + k] - x[k]) / 1.9).collect();
    let force: f64 = (0..3).map(|k| g[1][k] * along[k]).sum();
    assert!(force.abs() > 1e-3);
    for k in 0..3 {
        assert!(g[2][k].abs() < 1e-4 && (g[1][k] - force * along[k]).abs() < 1e-4, "{g:?}");
    }
}

/// The points on the cavity turn with the molecule: it ends at the same minimum however it is turned, and that is one of a
/// molecule that is given with this geometry, for which the points stand anew. So it is, too, for a molecule that was linear
/// at the start or stays so, where points cannot follow the atoms from there.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn an_optimization_in_a_solvent_does_not_depend_on_the_orientation() {
    use crate::solvent::orientation_tests::{rotation, turned};
    let cases = [
        ("0 1", "O 0 0.72 -0.05\nO 0 -0.72 -0.05\nH 0.70 0.90 0.45\nH -0.60 -0.95 0.40"),
        ("0 1", "O 0 0 0\nH 0 0 0.98\nH 0 0 -0.95"),
        ("-1 1", "O 0 0 0\nH 0 0 1.10"),
        ("0 1", "H 0 0 -1.0\nC 0 0 0\nN 0 0 1.25"),
    ];
    for (state, atoms) in cases {
        let mut first = None;
        for seed in 0..3 {
            let mut request = water("rhf", "0 1", Accuracy::Screening);
            request.molecule = crate::input::request_of("rhf/6-31g", state, atoms).molecule;
            request.solvent = crate::solvent::named("water");
            if seed > 0 {
                request.molecule.coords_bohr = turned(&rotation(seed), &request.molecule.coords_bohr);
            }
            let edges = crate::edges(crate::input::Theory::HartreeFock);
            let plans = || Planner::new(&edges, request.accuracy, 4 << 30, &request.steering);
            let mut geometries = 0;
            let geometry = request.geometry.clone().unwrap();
            let found = optimize(&request, &geometry, &plans, &mut |_, _| geometries += 1).unwrap();
            assert!(found.outcome.failure.is_none(), "{:?}", found.outcome.failure);
            assert_eq!(found.outcome.minimum.unwrap().nature, opt::Nature::Minimum, "{atoms}");
            // The molecule as it is written, given again.
            let mut again = Request { molecule: found.molecule.clone(), ..request.clone() };
            assert!(again.molecule.frame == Frame::Own);
            again.geometry = None;
            let energy = found.outcome.energy;
            let given = Route::at(Accuracy::Screening).solve(&again, Kind::Gradient).unwrap().unwrap().value;
            let (slope, given) = (slope(&found.values), slope(&[(Kind::Gradient, given)]));
            println!(
                "RESULT {state} {seed}: {energy:.9}, slope {slope:.1e}, given again {given:.1e}, {geometries} geometries"
            );
            assert!(slope.max(given) < 1e-4, "{atoms} {seed}: {slope} {given}");
            let first = *first.get_or_insert(energy);
            assert!((energy - first).abs() < 1e-7, "{atoms} {seed}: {energy} {first}");
            assert!(geometries < 40, "{geometries}");
        }
    }
}

/// So it is by every route to a gradient, for every reference.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn every_gradient_route_optimizes_in_a_solvent() {
    let mut wrong = Vec::new();
    for (method, state, solvent) in [("rhf", "0 1", "water"), ("uhf", "1 2", "n-hexane"), ("rohf", "1 2", "water")] {
        let of = |accuracy| Request { solvent: crate::solvent::named(solvent), ..water(method, state, accuracy) };
        // (Of the same accuracy, whose cavity has the same points.)
        let exact = minimum(of(Accuracy::Chemical), &["hf.grad.exact"]).unwrap().unwrap();
        for edge in crate::edges(crate::input::Theory::HartreeFock).iter().filter(|e| e.output() == Kind::Gradient) {
            let found = minimum(of(Accuracy::Chemical), &[edge.id()]);
            let line = format!("{} {method}: {found:?}", edge.id());
            println!("RESULT {line}");
            let fine = |f: &[f64; 4]| (f[0] - exact[0]).abs() < 3e-4 && (1..4).all(|k| (f[k] - exact[k]).abs() < 3e-3);
            if !matches!(&found, Some(Ok(f)) if fine(f)) {
                wrong.push(line);
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A request to optimize state `state` of a molecule.
fn of_state(head: &str, state: usize, states: &str, atoms: &str) -> Request {
    let text = format!(
        "{head}\n[optimize]\nstate = {state}\n[excited_states]\n{states}\n[molecule]\nxyz = \"\"\"\n{atoms}\n\"\"\"\n"
    );
    crate::input::parse(&text).unwrap_or_else(|e| panic!("{e}\nin\n{text}"))
}

fn optimized(request: &Request, force: &[&str]) -> Option<Result<Optimized, String>> {
    let mut request = request.clone();
    request.steering.force = force.iter().map(|s| s.to_string()).collect();
    let edges = crate::edges(request.theory());
    let plans = || Ok(Planner::new(&edges, request.accuracy, 4 << 30, &request.steering)?.with_cores(2));
    model(&request, &plans).ok()?;
    let geometry = request.geometry.clone().unwrap();
    Some(optimize(&request, &geometry, &plans, &mut |_, _| {}))
}

/// The energy (ground state and excitation) of state `number` of what an optimization computed at its end.
fn energy_of(found: &Optimized, number: usize) -> f64 {
    let mut energy = 0.0;
    for (_, v) in &found.values {
        match v {
            Value::Scf(r) => energy += r.energy,
            Value::Property(crate::prop::Property::Excited(e), _) => energy += e.states[number - 1].energy,
            _ => {}
        }
    }
    energy
}

/// The request, and those of `optimized`, in this solvent.
fn within(request: Request, solvent: &str) -> Request {
    Request { solvent: crate::solvent::named(solvent), ..request }
}

/// Energy of state `number` of the molecule of `request`, ground state included, with a solvent of this speed.
fn calculated(request: &Request, molecule: &Molecule, speed: crate::solvent::Speed, number: usize) -> f64 {
    let excited = request.excited.map(|w| Wanted { speed, ..w });
    let request = Request { molecule: molecule.clone(), excited, ..request.clone() };
    let route = Route { memory: 4 << 30, ..Route::at(request.accuracy) };
    let found = route.solve(&request, Kind::ExcitedStates).expect("a plan").unwrap();
    let Value::Property(crate::prop::Property::Excited(e), _) = found.value else { panic!("states") };
    route.scf(&request).0.energy + e.states[number - 1].energy
}

/// In a solvent the surface is that of the state in equilibrium with it, and the spectrum at the end that of a solvent whose
/// electrons alone follow: both energies are given, and the state is found again in the spectrum. The end is a stationary
/// point of the former.
#[test]
fn an_excited_state_is_optimized_in_a_solvent() {
    use crate::solvent::Speed;
    let request = of_state("method = \"rhf\"\nbasis = \"6-31g\"", 1, "method = \"tdhf\"\ncount = 2", FORMALDEHYDE);
    let wet = within(request.clone(), "water");
    let (gas, found) = (optimized(&request, &[]).unwrap().unwrap(), optimized(&wet, &[]).unwrap().unwrap());
    let o = &found.outcome;
    assert!(o.failure.is_none(), "{:?}", o.failure);
    assert_eq!(o.minimum.unwrap().nature, opt::Nature::Minimum);
    assert!(o.gradient.iter().all(|g| g.abs() < 1e-4), "{:?}", o.gradient);
    let state = found.state.as_ref().unwrap();
    assert!((state.start, state.number) == (1, Some(1)) && state.overlap > 0.99, "{state:?}");
    let ground = found.values.iter().find_map(|(_, v)| if let Value::Scf(r) = v { Some(r.energy) } else { None });
    assert!((ground.unwrap() + state.energy - o.energy).abs() < 1e-7, "{} {}", state.energy, o.energy);
    let [slow, fast] = [Speed::Static, Speed::Optical].map(|speed| calculated(&wet, &found.molecule, speed, 1));
    println!("RESULT {:.6}: {slow:.6}, vertical {fast:.6}; in the gas phase {:.6}", o.energy, gas.outcome.energy);
    assert!((o.energy - slow).abs() < 1e-5 && (energy_of(&found, 1) - fast).abs() < 1e-5);
    assert!(slow < fast - 1e-5, "the solvent answers to this state");
    // Lower than at the geometry of the gas phase.
    assert!(o.energy < calculated(&wet, &gas.molecule, Speed::Static, 1) + 1e-7);
    // (Without a solvent the energies are the same.)
    assert!((energy_of(&gas, 1) - gas.outcome.energy).abs() < 1e-5);
}

/// A radical whose hole can turn: with the solvent in equilibrium that is no state, but in the spectrum at the end, where the
/// solvent's molecules stand still, it is the lowest one, and the optimized one the next.
#[test]
fn a_state_is_found_again_above_one_the_optimization_did_not_have() {
    let text = "method = \"uhf\"\nbasis = \"6-31g\"\naccuracy = \"screening\"";
    let atoms = "O 0 0 0\nH 0.096 0.549 0.794";
    let request = within(of_state(text, 1, "method = \"tdhf\"\ncount = 1", atoms), "water");
    let found = optimized(&request, &[]).unwrap().unwrap();
    let state = found.state.unwrap();
    println!("RESULT {state:?} {:.6}", found.outcome.energy);
    assert!(found.outcome.failure.is_none(), "{:?}", found.outcome.failure);
    assert_eq!((state.start, state.number), (1, Some(2)));
    assert!(state.overlap > 0.99 && state.energy > 0.1);
}

/// The states of a solvent in equilibrium are found again among the vertical ones, whatever their order.
#[test]
fn states_in_equilibrium_are_found_in_the_spectrum() {
    use crate::hf::excited::follow::Reference;
    use crate::solvent::Speed;
    for atoms in
        [FORMALDEHYDE, "C 0 0 0.67\nC 0 0 -0.67\nH 0 0.92 1.24\nH 0 -0.92 1.24\nH 0 0.92 -1.24\nH 0 -0.92 -1.24"]
    {
        let head = "method = \"rhf\"\nbasis = \"6-31g*\"";
        let request = within(of_state(head, 1, "method = \"tdhf\"\ncount = 6\nspin = \"both\"", atoms), "water");
        let basis = crate::integrals::Basis::new(&request.molecule, &request.basis).unwrap();
        let of = |speed| {
            let excited = request.excited.map(|w| Wanted { speed, ..w });
            let route = Route::at(Accuracy::Spectroscopic);
            match route.solve(&Request { excited, ..request.clone() }, Kind::ExcitedStates).unwrap().unwrap().value {
                Value::Property(crate::prop::Property::Excited(e), _) => e,
                _ => panic!("states"),
            }
        };
        let r = Route::at(Accuracy::Spectroscopic).scf(&request).0;
        let (slow, fast) = (of(Speed::Static), of(Speed::Optical));
        for s in &slow.states[..10] {
            let found = find_again(&Reference::new(&basis, &r, s), &basis, &r, &fast).unwrap();
            println!("RESULT {:.5} {:.5} number {}: {:?}", s.energy, found.state.energy, found.number, found.overlaps);
            assert!(!found.doubtful() && found.state.energy > s.energy - 1e-5);
        }
    }
}

const FORMALDEHYDE: &str = "C 0 0 -0.53\nO 0 0 0.67\nH 0 0.94 -1.11\nH 0 -0.94 -1.11";

/// The lowest singlet of formaldehyde (n→π*) is pyramidal with a long bond: from the plane, a saddle point, to its
/// minimum, where a calculation of its own has the energy of the optimized state.
#[test]
fn an_excited_state_is_optimized() {
    let request = of_state(
        "method = \"rhf\"\nbasis = \"6-31g*\"",
        1,
        "method = \"cis\"\ncount = 2",
        "C 0 0 -0.53\nO 0 0 0.67\nH 0.1 0.94 -1.11\nH 0.1 -0.94 -1.11",
    );
    let found = optimized(&request, &[]).unwrap().unwrap();
    let o = &found.outcome;
    assert!(o.failure.is_none(), "{:?}", o.failure);
    assert_eq!(o.minimum.unwrap().nature, opt::Nature::Minimum);
    let x = &o.x;
    let bond = (0..3).map(|k| (x[3 + k] - x[k]).powi(2)).sum::<f64>().sqrt() * crate::input::ANGSTROM_PER_BOHR;
    // (Foresman, Head-Gordon, Pople, Frisch, J. Phys. Chem. 96, 135 (1992) with 6-31+G*: 1.258 Å.)
    assert!((1.24..1.27).contains(&bond), "{bond}");
    let state = found.state.as_ref().unwrap();
    assert_eq!((state.start, state.number), (1, Some(1)));
    assert!((o.energy - energy_of(&found, 1)).abs() < 1e-5);
}

/// States are followed through crossings: one that starts as the third of all ends as the first. Where another state is
/// close all along (the fourth singlet), steps that end on that one, and are taken back, do not change which is followed.
#[test]
fn a_state_is_followed_through_crossings() {
    let of = |state, spin: &str| {
        let states = format!("method = \"cis\"\ncount = 4\nspin = \"{spin}\"");
        let atoms = "O 0 0 0.6\nC 0 0 -0.6\nH 0 0.93 -1.18\nH 0 -0.93 -1.18";
        optimized(&of_state("method = \"rhf\"\nbasis = \"6-31g\"", state, &states, atoms), &[]).unwrap().unwrap()
    };
    let crossed = of(3, "both");
    let state = crossed.state.as_ref().unwrap();
    assert_eq!((state.start, state.number), (3, Some(1)));
    assert!(state.overlap > 0.99 && crossed.outcome.failure.is_none());
    assert!((crossed.outcome.energy - energy_of(&crossed, 1)).abs() < 1e-5);
    let close = of(4, "singlet");
    assert!(close.outcome.failure.is_none(), "{:?}", close.outcome.failure);
}

/// Of a degenerate pair one component is followed, always the same: the molecule distorts, and the pair is one no more.
#[test]
fn a_degenerate_state_is_optimized() {
    let ammonia = "N 0 0 0.116\nH 0 0.9377 -0.2706\nH 0.812072 -0.46885 -0.2706\nH -0.812072 -0.46885 -0.2706";
    let of = || {
        let request = of_state("method = \"rhf\"\nbasis = \"6-31g\"", 2, "method = \"cis\"\ncount = 3", ammonia);
        optimized(&request, &[]).unwrap().unwrap()
    };
    let (one, two) = (of(), of());
    for o in [&one, &two] {
        assert!(o.outcome.failure.is_none(), "{:?}", o.outcome.failure);
    }
    println!("RESULT {:?} {}", one.state.as_ref().unwrap().number, one.outcome.energy);
    assert!((one.outcome.energy - two.outcome.energy).abs() < 1e-7);
    assert_eq!(one.state.unwrap().number, two.state.unwrap().number);
}

/// Every edge that makes the states, the densities of one or its gradient leads to the same minimum.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn every_route_optimizes_an_excited_state() {
    optimize_states("", &[Accuracy::Chemical, Accuracy::Screening, Accuracy::Spectroscopic]);
}

/// So they do in a solvent. (Levels of accuracy have different points on its surface: only one is compared.)
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn every_route_optimizes_an_excited_state_in_a_solvent() {
    optimize_states("water", &[Accuracy::Chemical]);
}

fn optimize_states(solvent: &str, levels: &[Accuracy]) {
    let mut wrong = Vec::new();
    for (head, state, states, atoms) in [
        ("method = \"rhf\"\nbasis = \"6-31g\"", 2, "method = \"tdhf\"\ncount = 3\nspin = \"both\"", FORMALDEHYDE),
        (
            "method = \"uhf\"\nbasis = \"6-31g\"",
            1,
            "method = \"cis\"\ncount = 2",
            "N 0 0 0.05\nH 0 0.80 -0.55\nH 0 -0.78 -0.57",
        ),
    ] {
        let mut exact = of_state(head, state, states, atoms);
        exact.accuracy = if solvent.is_empty() { Accuracy::Spectroscopic } else { levels[0] };
        let exact = optimized(&within(exact, solvent), &["hf.exc.grad.exact"]).unwrap().unwrap().outcome.energy;
        let kinds = [Kind::StateGradient, Kind::RelaxedState, Kind::ExcitedStates];
        for edge in crate::edges(crate::input::Theory::HartreeFock).iter().filter(|e| kinds.contains(&e.output())) {
            let mut applied = false;
            for &accuracy in levels {
                let mut request = within(of_state(head, state, states, atoms), solvent);
                request.accuracy = accuracy;
                let Some(found) = optimized(&request, &[edge.id()]) else { continue };
                applied = true;
                let line = match &found {
                    Err(e) => format!("{e}"),
                    Ok(f) => {
                        format!("{:?} {:.6} {} geometries", f.outcome.failure, f.outcome.energy, f.outcome.evaluations)
                    }
                };
                let line = format!("{} {accuracy:?} {head:?}: {line} (exact {exact:.6})", edge.id());
                println!("RESULT {line}");
                let fine = found.is_ok_and(|f| {
                    let state = f.state.as_ref().unwrap();
                    let ground =
                        f.values.iter().find_map(|(_, v)| if let Value::Scf(r) = v { Some(r.energy) } else { None });
                    // (In a solvent the spectrum has another energy.)
                    let own = state
                        .number
                        .map(|n| if solvent.is_empty() { energy_of(&f, n) } else { ground.unwrap() + state.energy });
                    f.outcome.failure.is_none()
                        && (f.outcome.energy - exact).abs() < 1e-3
                        && own.is_some_and(|e| (e - f.outcome.energy).abs() < 1e-4)
                });
                if !fine {
                    wrong.push(line);
                }
            }
            if !applied {
                wrong.push(format!("{}: never applies", edge.id()));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A molecule to optimize with a functional.
fn of_functional(method: &str, functional: &str, basis: &str, state: &str, atoms: &str) -> Request {
    let text = crate::input::text_of(&format!("{method}/{basis}"), state, atoms);
    let mut r = crate::input::parse(&format!("functional = \"{functional}\"\n{text}")).unwrap();
    r.properties.extend(crate::input::PROPERTIES.iter().filter(|p| p.name == "forces"));
    r.geometry = Some(Geometry { convergence: Convergence::Tight, constraints: vec![], state: None });
    r
}

/// The distances between all atoms.
fn distances(x: &[f64]) -> Vec<f64> {
    let n = x.len() / 3;
    let of = |i: usize, j: usize| (0..3).map(|k| (x[3 * i + k] - x[3 * j + k]).powi(2)).sum::<f64>().sqrt();
    (0..n).flat_map(|i| (0..i).map(move |j| (i, j))).map(|(i, j)| of(i, j)).collect()
}

/// Every route to a gradient of a functional ends at the same minimum, for every reference, and starts its SCFs from the
/// solutions before.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn every_route_of_a_functional_optimizes_a_small_molecule() {
    let kinds = [
        Kind::Scf,
        Kind::Coulomb,
        Kind::Jk,
        Kind::Exchange,
        Kind::ExchangeGrid,
        Kind::Xc,
        Kind::Gradient,
        Kind::XcGradient,
    ];
    let atoms = "O 0 0.05 0.10\nH 0 0.85 -0.45\nH 0.05 -0.70 -0.50";
    let mut wrong = Vec::new();
    for (method, functional, state) in [
        ("rks", "pbe", "0 1"),
        ("uks", "svwn", "1 2"),
        ("roks", "pbe", "1 2"),
        ("rks", "pbe0", "0 1"),
        ("roks", "pbe0", "1 2"),
    ] {
        let request = of_functional(method, functional, "6-31g", state, atoms);
        let of = |accuracy| Request { accuracy, ..request.clone() };
        let exact = minimum(of(Accuracy::Spectroscopic), &[]).unwrap().unwrap();
        // (Refinements of fitted J and K are for closed shells.)
        let applies = |id: &&str| state == "0 1" || !id.starts_with("ks.hybrid.scf.df_refined");
        for id in crate::hf::routes::routes_with(request.functional.unwrap(), &kinds).into_iter().filter(applies) {
            for accuracy in [Accuracy::Chemical, Accuracy::Screening] {
                let found = minimum(of(accuracy), &[id]);
                let line = format!("{id} {method} {accuracy:?}: {found:?}");
                println!("RESULT {line}");
                let fine =
                    |f: &[f64; 4]| (f[0] - exact[0]).abs() < 4e-4 && (1..4).all(|k| (f[k] - exact[k]).abs() < 3e-3);
                if !matches!(&found, Some(Ok(f)) if fine(f)) {
                    wrong.push(line);
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Molecules from elsewhere end where the forces of PySCF vanish: these cases of `tests/ks` are such minima.
#[test]
fn the_minimum_of_a_functional_is_that_of_pyscf() {
    ends_at_the_minima_of_pyscf(&["water-minimum-cc-pvdz"]);
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn minima_of_functionals_are_those_of_pyscf() {
    ends_at_the_minima_of_pyscf(&["in-water", "peroxide", "oxygen"]);
}

/// For the cases whose names have one of `words`.
fn ends_at_the_minima_of_pyscf(words: &[&str]) {
    let peroxide = "O 0.05 0.70 -0.05\nO 0 -0.72 -0.05\nH 0.70 0.95 0.45\nH -0.60 -0.95 0.50";
    let starts = [
        ("water-minimum-cc-pvdz-pbe-rks", "O 0 0.05 0.10\nH 0 0.85 -0.45\nH 0.05 -0.70 -0.50"),
        ("hydrogen-peroxide-minimum-6-31gs-svwn-rks", peroxide),
        ("oxygen-triplet-minimum-cc-pvdz-pbe-uks", "O 0 0 0\nO 0.1 0.2 1.3"),
        ("oxygen-triplet-minimum-cc-pvdz-svwn-roks", "O 0 0 0\nO 0.1 0.2 1.1"),
        ("water-minimum-in-water-cc-pvdz-pbe-rks", "O 0 0.05 0.10\nH 0 0.85 -0.45\nH 0.05 -0.70 -0.50"),
    ];
    for (name, start) in starts.into_iter().filter(|s| words.iter().any(|w| s.0.contains(w))) {
        let case = crate::reference::load("ks").into_iter().find(|c| c.name == name);
        let given = case.as_ref().map(|c| c.request());
        let given = given.unwrap_or_else(|| panic!("{name}: no such case"));
        let functional = given.functional_given.as_ref().unwrap();
        let crate::xc::Mix::Shorthand(functional) = functional else { panic!("a shorthand") };
        let m = &given.molecule;
        let (state, method) = (format!("{} {}", m.charge, m.multiplicity), m.reference.name(given.theory()));
        let request = of_functional(method, functional, &given.basis, &state, start);
        let mut request = Request { solvent: given.solvent, accuracy: Accuracy::Spectroscopic, ..request };
        let convergence = Convergence::VeryTight;
        request.geometry.as_mut().unwrap().convergence = convergence;
        // (The points on the cavity do not turn in PySCF: here that shifts the forces by up to 4e-5.)
        request.molecule.frame = given.molecule.frame.clone();
        let found = optimized(&request, &[]).unwrap().unwrap();
        let o = &found.outcome;
        assert!(o.failure.is_none(), "{name}: {:?}", o.failure);
        assert_eq!(o.minimum.unwrap().nature, opt::Nature::Minimum, "{name}");
        for (s, x) in m.symbols.iter().zip(o.x.chunks(3)) {
            println!("GEOMETRY {name} {s} {}", [0, 1, 2].map(|k| format!("{:.6}", x[k] * 0.529177210903)).join(" "));
        }
        let case = case.unwrap();
        let property = if given.solvent.is_some() { "energy_in_solvent" } else { "energy" };
        let forces = (0..o.x.len()).map(|x| case.value(&format!("gradient_{x}"), "pyscf").abs()).fold(0.0, f64::max);
        let (at, expected) = (distances(&o.x), distances(&m.coords_bohr.concat()));
        let off = at.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        let energy = o.energy - case.value(property, "pyscf");
        let (first, later) = (found.scf_iterations[0], &found.scf_iterations[1..]);
        println!("RESULT {name}: {energy:+.1e}, distances {off:.1e}, there {forces:.1e}, {:?}", found.scf_iterations);
        assert!(energy.abs() < m.natm() as f64 * crate::reference::functional_tolerance(request.accuracy), "{name}");
        // By PySCF's forces the optimization would have ended there, too.
        assert!(off < 1e-4 && forces < convergence.thresholds().max_gradient, "{name}: {off:e} {forces:e}");
        assert!(later.iter().sum::<usize>() < first * later.len(), "{name}: {first}, {later:?}");
        assert!(found.values.iter().all(|(_, v)| v.model().is_none_or(|m| m.functional == request.functional)));
    }
}
