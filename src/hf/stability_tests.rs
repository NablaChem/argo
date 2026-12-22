//! The stability analysis finds the lowest eigenvalue of the orbital Hessian on every route of the
//! planner that makes J/K or solves the SCF. The solutions here break the symmetry of a linear
//! molecule, so they have a zero mode (the rotation about the bond), which an analysis that settles
//! on the eigenvalues above it misses: it then says nothing of a zero mode (`ScfResult::soft`), and
//! the dense Hessian routes fail (issue #2). The routes differ in the signs and rounding of the
//! orbitals, on which it depends whether the mode is found.

use crate::planner::{Accuracy, Kind, Planner, Steering, Value};

/// Method and basis, charge and multiplicity, element, bond length (Å). Chosen because the analysis
/// missed the mode in 25–65% of trials with random signs of the orbitals.
const CASES: [(&str, &str, &str, f64); 4] = [
    ("rhf/cc-pvdz", "0 1", "N", 2.0),
    ("rohf/6-31g*", "0 3", "O", 1.8),
    ("rohf/def2-svp", "0 3", "N", 2.15),
    ("rhf/cc-pvdz", "0 1", "N", 2.6),
];

/// `target` of a case with `force`; `None` if the route does not apply to it.
fn run(
    case: (&str, &str, &str, f64),
    accuracy: Accuracy,
    force: &[&str],
    target: Kind,
) -> Option<Result<Value, String>> {
    let (method, state, x, r) = case;
    let request = crate::input::parse(&format!("{method}\n- energy\n{state}\n{x} 0 0 0\n{x} 0 0 {r}\n")).unwrap();
    let edges = crate::edges();
    let steering = Steering { force: force.iter().map(|s| s.to_string()).collect(), ..Steering::default() };
    let planner = Planner::new(&edges, accuracy, 4 << 30, &steering).unwrap();
    let mut given = request.given().unwrap();
    if !given.iter().any(|(k, _)| *k == Kind::AuxBasis) {
        let aux = crate::integrals::Basis::new(&request.molecule, crate::integrals::JKFIT).unwrap();
        given.push((Kind::AuxBasis, Value::Basis(aux)));
    }
    let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
    let plan = planner.solve(&shapes, &[target]).ok()?;
    Some(planner.execute(&plan, given).map(|mut out| out.remove(0).1))
}

#[test]
fn zero_modes_are_found_on_every_route() {
    let mut failures = Vec::new();
    for edge in crate::edges().iter().filter(|e| [Kind::Jk, Kind::Scf].contains(&e.output())) {
        let mut applies = false;
        for case in CASES {
            for accuracy in [Accuracy::Spectroscopic, Accuracy::Chemical] {
                let Some(out) = run(case, accuracy, &[edge.id()], Kind::Scf) else { continue };
                applies = true;
                let (ok, found) = match out {
                    Ok(Value::Scf(r)) => (r.soft, format!("soft={} E={:.8}", r.soft, r.energy)),
                    Ok(_) => unreachable!(),
                    Err(e) => (false, e),
                };
                let line = format!("{} {accuracy:?} {case:?}: {found}", edge.id());
                println!("RESULT {line}");
                if !ok {
                    failures.push(line);
                }
            }
        }
        if !applies {
            failures.push(format!("{}: applies to no case", edge.id()));
        }
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// Issue #2: the Hessian of stretched N₂ on every route, whatever the planner would choose.
#[test]
fn hessians_with_a_zero_mode_agree_on_every_route() {
    let mut found: Vec<(String, faer::Mat<f64>)> = Vec::new();
    let mut failures = Vec::new();
    for edge in crate::edges().iter().filter(|e| e.output() == Kind::Hessian) {
        for accuracy in [Accuracy::Spectroscopic, Accuracy::Chemical] {
            match run(CASES[0], accuracy, &[edge.id()], Kind::Hessian) {
                None => {}
                Some(Ok(Value::Hessian { hessian, .. })) => {
                    found.push((format!("{} {accuracy:?}", edge.id()), hessian))
                }
                Some(Ok(_)) => unreachable!(),
                Some(Err(e)) => failures.push(format!("{} {accuracy:?}: {e}", edge.id())),
            }
        }
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
    assert!(found.len() >= 4, "only {} routes apply", found.len());
    for (name, h) in &found[1..] {
        let worst = (h - &found[0].1).norm_max();
        println!("RESULT {name} against {}: {worst:.1e}", found[0].0);
        // Fitting changes the Hessian by about 1e-4.
        assert!(worst < 1e-3, "{name} against {}: {worst:.1e}", found[0].0);
    }
}
