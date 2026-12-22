//! Linearly dependent basis functions in every route of the planner: a basis in which functions
//! appear (almost) twice spans the same space as the one without the copies, so energies and
//! derivatives must be the same. The routes are taken from the list of edges: a new one is tested
//! without being named here.

use std::path::Path;

use crate::input::Request;
use crate::planner::{Accuracy, Kind, Planner, Steering, Value};

/// STO-3G of H and O with a diffuse s and p function each.
const PLAIN: &str = "\
H S
  3.42525091  0.15432897
  0.62391373  0.53532814
  0.16885540  0.44463454
H S
  0.08  1.0
O S
  130.709320  0.15432897
  23.8088610  0.53532814
  6.44360830  0.44463454
O S
  5.03315130  -0.09996723
  1.16959610  0.39951283
  0.38038900  0.70011547
O P
  5.03315130  0.15591627
  1.16959610  0.60768372
  0.38038900  0.39195739
O P
  0.10  1.0
";

/// Copies: one with exactly the same exponent, the others off by 1e-5 and less.
const COPIES: &str = "\
H S
  0.08  1.0
O S
  5.03315130  -0.09996723
  1.16959610  0.39951283
  0.38038900  0.70011547
O P
  0.100001  1.0
";

const WATER: &str = "O 0 0.03 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7872 -0.4392\n";

fn request(method: &str, state: &str, copies: bool) -> Request {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/dependent");
    std::fs::create_dir_all(&dir).unwrap();
    let (name, text) = if copies { ("copies.nw", format!("{PLAIN}{COPIES}")) } else { ("plain.nw", PLAIN.to_string()) };
    // Tests run at the same time: each file appears complete or not at all.
    let id = format!("{name}.{:?}", std::thread::current().id());
    std::fs::write(dir.join(&id), text).unwrap();
    std::fs::rename(dir.join(&id), dir.join(name)).unwrap();
    let mut r = crate::input::parse(&format!("{method}/sto-3g\n- energy\n{state}\n{WATER}")).unwrap();
    r.basis = dir.join(name).display().to_string();
    r.molecule.basis = r.basis.clone();
    r
}

/// The numbers of `target` by the forced route; `None` if it does not apply to the case.
fn numbers(r: &Request, route: &str, target: Kind) -> Option<Result<Vec<f64>, String>> {
    let edges = crate::edges();
    let steering = Steering { force: vec![route.into()], ..Steering::default() };
    let planner = Planner::new(&edges, Accuracy::Chemical, 4 << 30, &steering).unwrap();
    let mut given = r.given().unwrap();
    if !given.iter().any(|(k, _)| *k == Kind::AuxBasis) {
        let aux = crate::integrals::Basis::new(&r.molecule, crate::integrals::JKFIT).unwrap();
        given.push((Kind::AuxBasis, Value::Basis(aux)));
    }
    let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
    let plan = planner.solve(&shapes, &[target]).ok()?;
    Some(planner.execute(&plan, given).map(|mut out| match out.remove(0).1 {
        Value::Scf(s) => vec![s.energy],
        Value::Gradient { gradient, .. } => gradient.concat(),
        Value::Hessian { hessian, .. } => (0..hessian.ncols()).flat_map(|j| hessian.col_as_slice(j).to_vec()).collect(),
        _ => panic!("{target:?} is not a number"),
    }))
}

/// Every route of `kinds` gives the same `target` with and without the copies.
fn check(kinds: &[Kind], target: Kind, tolerance: f64) {
    const CASES: [(&str, &str); 3] = [("rhf", "0 1"), ("uhf", "1 2"), ("rohf", "1 2")];
    let mut failures = Vec::new();
    for edge in crate::edges().iter().filter(|e| kinds.contains(&e.output())) {
        let mut applies = false;
        for (method, state) in CASES {
            let Some(plain) = numbers(&request(method, state, false), edge.id(), target) else { continue };
            applies = true;
            let copies = numbers(&request(method, state, true), edge.id(), target);
            let worst = match (plain, copies) {
                (Ok(a), Some(Ok(b))) if a.len() == b.len() => {
                    Ok(a.iter().zip(&b).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max))
                }
                (a, b) => Err(format!("{:?} / {:?}", a.err(), b.map(|b| b.err()))),
            };
            let line = format!("{} {method}: {worst:?} (tolerance {tolerance:.0e})", edge.id());
            println!("RESULT {line}");
            if !worst.is_ok_and(|w| w <= tolerance) {
                failures.push(line);
            }
        }
        if !applies {
            failures.push(format!("{}: applies to no case", edge.id()));
        }
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

#[test]
fn copies_of_functions_change_the_energy_by_no_route() {
    check(&[Kind::Orthogonalizer, Kind::Density, Kind::Eri, Kind::Jk, Kind::Scf], Kind::Scf, 1e-6);
}

#[test]
fn copies_of_functions_change_the_gradient_by_no_route() {
    check(&[Kind::Gradient], Kind::Gradient, 1e-5);
}

#[test]
fn copies_of_functions_change_the_hessian_by_no_route() {
    check(&[Kind::Hessian], Kind::Hessian, 1e-4);
}
