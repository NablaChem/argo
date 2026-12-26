//! Optimizations of a small molecule on every Hartree-Fock route of the planner's edge list: whatever
//! algorithm the planner chooses, its energies and gradients must be good enough to converge.

use super::*;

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
    let edges = crate::edges();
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
        for edge in crate::edges().iter().filter(|e| kinds.contains(&e.output())) {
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
    let edges = crate::edges();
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
        exact.accuracy = Accuracy::Spectroscopic;
        let exact = optimized(&exact, &["hf.exc.grad.exact"]).unwrap().unwrap().outcome.energy;
        let kinds = [Kind::StateGradient, Kind::RelaxedState, Kind::ExcitedStates];
        for edge in crate::edges().iter().filter(|e| kinds.contains(&e.output())) {
            let mut applied = false;
            for accuracy in [Accuracy::Chemical, Accuracy::Screening, Accuracy::Spectroscopic] {
                let mut request = of_state(head, state, states, atoms);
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
                    let own = f.state.as_ref().unwrap().number.map(|n| energy_of(&f, n));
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
