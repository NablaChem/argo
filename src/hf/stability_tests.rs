//! The stability analysis finds the lowest eigenvalue of the orbital Hessian on every route of the
//! planner that makes J/K or solves the SCF. The solutions here break the symmetry of a linear
//! molecule, so they have a zero mode (the rotation about the bond), which an analysis that settles
//! on the eigenvalues above it misses: it then says nothing of a zero mode (`ScfResult::soft`), and
//! the dense Hessian routes fail (issue #2). The routes differ in the signs and rounding of the
//! orbitals, on which it depends whether the mode is found.

use crate::planner::{Accuracy, Kind, Planner, Shape, Steering, Value};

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

/// Issue #8: the estimate of a closed shell counts its stability analysis on every route. Whether
/// there is one depends on the gap, which is not known when planning but shrinks with size: more
/// atoms (only the shape says so, the basis stays the same) make the analysis more likely, along a
/// curve that levels off: the estimate at 50 atoms lies above the line through those at 3 and 97.
/// Everything else is constant in the atoms, or lies below that line (the points of a grid).
#[test]
fn estimates_count_the_analysis_of_closed_shells_on_every_route() {
    // Naphthalene: in a small molecule, making the integrals hides the cost of the builds.
    let text =
        include_str!("../../tests/perf/acenes/naphthalene-cc-pvtz-energy/argo.inp").replace("cc-pvtz", "cc-pvdz");
    let request = crate::input::parse(&text).unwrap();
    let edges = crate::edges();
    let mut given = request.given().unwrap();
    if !given.iter().any(|(k, _)| *k == Kind::AuxBasis) {
        let aux = crate::integrals::Basis::new(&request.molecule, crate::integrals::JKFIT).unwrap();
        given.push((Kind::AuxBasis, Value::Basis(aux)));
    }
    let time = |edge: &str, accuracy: Accuracy, atoms: usize| -> Option<f64> {
        // The J/K routes in the plain SCF, whatever the planner would choose.
        let mut force = vec![edge.to_string()];
        if edge.starts_with("hf.jk.") {
            force.push("hf.scf".into());
        }
        let steering = Steering { force, ..Steering::default() };
        let planner = Planner::new(&edges, accuracy, 4 << 30, &steering).unwrap().with_cores(1);
        let shapes: Vec<_> = given
            .iter()
            .map(|(k, v)| {
                let mut shape = v.shape();
                if let Shape::Molecule { natm, .. } = &mut shape {
                    *natm = atoms;
                }
                (*k, shape)
            })
            .collect();
        let plan = planner.solve(&shapes, &[Kind::Scf]).ok()?;
        Some(plan.steps.iter().find(|s| s.kind == Kind::Scf).unwrap().estimate.time_s)
    };
    let mut failures = Vec::new();
    for edge in edges.iter().filter(|e| [Kind::Jk, Kind::Scf].contains(&e.output())) {
        let mut applies = false;
        for accuracy in [Accuracy::Spectroscopic, Accuracy::Chemical] {
            let [Some(a), Some(b), Some(c)] = [3, 50, 97].map(|atoms| time(edge.id(), accuracy, atoms)) else {
                continue;
            };
            applies = true;
            let off = (b - 0.5 * (a + c)) / b;
            let line = format!("{} {accuracy:?}: {a:.2e}, {b:.2e}, {c:.2e} s, {off:.1e} off a line", edge.id());
            println!("RESULT {line}");
            if off < 0.01 {
                failures.push(line);
            }
        }
        if !applies {
            failures.push(format!("{}: applies to no accuracy", edge.id()));
        }
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}
