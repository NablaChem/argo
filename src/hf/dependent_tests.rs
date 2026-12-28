//! Linearly dependent basis functions in every route of the planner: a basis in which functions
//! appear (almost) twice spans the same space as the one without the copies, so energies and
//! derivatives must be the same. The routes are taken from the list of edges: a new one is tested
//! without being named here. The same holds for the auxiliary basis of the fitted routes, whose
//! metric such copies make singular.

use std::collections::BTreeSet;
use std::path::Path;

use super::routes::{Route, unused};
use crate::input::Request;
use crate::planner::{Accuracy, Kind, Value};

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
    let mut r = crate::input::request_of(&format!("{method}/sto-3g"), state, WATER);
    r.basis = dir.join(name).display().to_string();
    r.molecule.basis = r.basis.clone();
    r
}

/// The numbers of `target` by the forced route; `None` if it does not apply to the case.
fn numbers(r: &Request, route: &str, target: Kind) -> Option<Result<Vec<f64>, String>> {
    let route = Route { force: &[route], memory: 4 << 30, fitting: true, ..Route::at(Accuracy::Chemical) };
    Some(route.solve(r, target)?.map(|solution| values(solution.value)))
}

fn values(value: Value) -> Vec<f64> {
    match value {
        Value::Scf(s) => vec![s.energy],
        Value::Gradient { gradient, .. } => gradient.concat(),
        Value::Hessian { hessian, dipole, .. } => {
            let columns =
                |m: &faer::Mat<f64>| (0..m.ncols()).flat_map(|j| m.col_as_slice(j).to_vec()).collect::<Vec<_>>();
            [columns(&hessian), columns(&dipole)].concat()
        }
        _ => panic!("not a number"),
    }
}

/// Every route of `kinds` gives the same `target` with and without the copies.
fn check(kinds: &[Kind], target: Kind, tolerance: f64) {
    const CASES: [(&str, &str); 3] = [("rhf", "0 1"), ("uhf", "1 2"), ("rohf", "1 2")];
    let mut failures = Vec::new();
    for edge in crate::edges(crate::input::Theory::HartreeFock).iter().filter(|e| kinds.contains(&e.output())) {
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
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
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

/// Every route of `kinds` that uses an auxiliary basis gives the same `target` with and without
/// copies of functions in that basis.
fn check_fitting(kinds: &[Kind], target: Kind, tolerance: f64) {
    const CASES: [(&str, &str); 2] = [("rhf", "0 1"), ("uhf", "1 2")];
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    let (mut failures, mut used) = (Vec::new(), BTreeSet::new());
    for edge in edges.iter().filter(|e| kinds.contains(&e.output())) {
        for (method, state) in CASES {
            let r = request(method, state, false);
            let solve = |fitting_copies| {
                let force = [edge.id()];
                let route = Route { force: &force, memory: 4 << 30, fitting: true, ..Route::at(Accuracy::Chemical) };
                Route { fitting_copies, ..route }.solve(&r, target)
            };
            let Some(plain) = solve(false) else { continue };
            let fitted =
                |ids: &[&str]| edges.iter().any(|e| ids.contains(&e.id()) && e.inputs().contains(&Kind::AuxBasis));
            if plain.as_ref().is_ok_and(|s| !fitted(&s.ids)) {
                continue;
            }
            used.insert(edge.id());
            let worst = match (plain, solve(true)) {
                (Ok(a), Some(Ok(b))) if fitted(&b.ids) => {
                    let (a, b) = (values(a.value), values(b.value));
                    Ok(a.iter().zip(&b).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max))
                }
                (a, b) => Err(format!("{:?} / {:?}", a.err(), b.map(|b| b.map(|s| s.ids)))),
            };
            let line = format!("{} {method}: {worst:?} (tolerance {tolerance:.0e})", edge.id());
            println!("RESULT {line}");
            if !worst.is_ok_and(|w| w <= tolerance) {
                failures.push(line);
            }
        }
    }
    let fitted = edges.iter().filter(|e| kinds.contains(&e.output()) && e.inputs().contains(&Kind::AuxBasis));
    failures.extend(unused(&fitted.map(|e| e.id()).collect::<Vec<_>>(), &used, &[]));
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

#[test]
fn copies_of_fitting_functions_change_the_energy_by_no_route() {
    check_fitting(&[Kind::Eri, Kind::Jk, Kind::Scf], Kind::Scf, 1e-6);
}

#[test]
fn copies_of_fitting_functions_change_the_gradient_by_no_route() {
    check_fitting(&[Kind::Gradient], Kind::Gradient, 1e-5);
}

#[test]
fn copies_of_fitting_functions_change_the_hessian_by_no_route() {
    check_fitting(&[Kind::Hessian], Kind::Hessian, 1e-4);
}
