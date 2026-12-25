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
    r.geometry = Some(Geometry { convergence: Convergence::Tight, constraints: vec![] });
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
