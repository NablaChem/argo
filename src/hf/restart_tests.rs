//! SCFs that start from solutions at nearby geometries, on every route of the planner's edge list.

use super::Restart;
use super::routes::Route;
use crate::input::Request;
use crate::integrals::Basis;
use crate::planner::{Accuracy, Kind, Value};

/// Water (or its cation) on a smooth walk; `t` counts the geometries.
fn water(method: &str, state: &str, t: f64) -> Request {
    let (a, b) = (0.04 * t, 0.03 * (0.7 * t).sin());
    let geometry =
        format!("O 0 {b} 0.1173\nH 0 {} -0.4692\nH {b} {} {}\n", 0.7572 + a, -0.7572 - 0.5 * a, -0.4692 + 0.5 * a);
    crate::input::request_of(&format!("{method}/6-31g"), state, &geometry)
}

/// The energy is the one from atomic densities, in fewer iterations.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn restarted_scfs_give_the_same_energy_in_fewer_iterations_on_every_route() {
    let mut failures = Vec::new();
    for edge in crate::edges(crate::input::Theory::HartreeFock)
        .iter()
        .filter(|e| [Kind::Scf, Kind::Jk, Kind::Eri].contains(&e.output()))
    {
        let force = [edge.id()];
        let mut applies = false;
        for (method, state) in [("rhf", "0 1"), ("uhf", "1 2"), ("rohf", "1 2")] {
            for accuracy in [Accuracy::Chemical, Accuracy::Spectroscopic, Accuracy::Screening] {
                let route = Route { force: &force, memory: 4 << 30, fitting: true, ..Route::at(accuracy) };
                let mut restart = Restart::default();
                let (mut last, mut grid) = (None, false);
                for t in 0..5 {
                    let r = water(method, state, t as f64);
                    let basis = Basis::new(&r.molecule, &r.basis).unwrap();
                    let Some(cold) = route.solve(&r, Kind::Scf) else { break };
                    let guess = restart.guess(&r.molecule, &basis, true);
                    let warm = route.solve_from(&r, Kind::Scf, guess).expect("the same plan");
                    let (Ok(cold), Ok(warm)) = (cold, warm) else {
                        panic!("{} {method} {accuracy:?}: failed", edge.id())
                    };
                    grid = warm.ids.contains(&"hf.jk.snk");
                    let (Value::Scf(cold), Value::Scf(warm)) = (cold.value, warm.value) else { unreachable!() };
                    restart.learn(&r.molecule, &basis, &warm);
                    last = Some((warm.energy - cold.energy, cold.iterations, warm.iterations));
                }
                let Some((off, cold, warm)) = last else { continue };
                applies = true;
                let line = format!("{} {method} {accuracy:?}: {off:+.1e}, {cold} -> {warm} iterations", edge.id());
                println!("RESULT {line}");
                // Exchange on grids is summed over the changes of the density: the energy depends on the way
                // to the solution within the errors of the grid.
                let tolerance = match (grid, accuracy) {
                    (true, Accuracy::Screening) => 3e-4,
                    (true, _) => 5e-5,
                    (false, _) => 1e-7,
                };
                // (The refined routes count exact builds: two or three from any density.)
                // Open shells converge slowly close to the solution, wherever they come from.
                let fewer = match cold {
                    _ if method != "rhf" => warm <= cold + 1,
                    ..=3 => warm <= cold,
                    _ => warm < cold,
                };
                if off.abs() > tolerance || !fewer {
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

/// Solutions of another functional are no neighbours: they are forgotten, and what comes from one of them has its
/// stability analysed.
#[test]
fn methods_are_not_mixed() {
    use super::scf::{Analysis, First};
    let r = water("rhf", "0 1", 0.0);
    let basis = Basis::new(&r.molecule, &r.basis).unwrap();
    let (mut solution, _) = Route::at(Accuracy::Chemical).scf(&r);
    let pbe: &'static crate::xc::Functional =
        Box::leak(Box::new(crate::xc::Functional::new(&crate::xc::Mix::Shorthand("pbe".into())).unwrap()));
    let mut restart = Restart::default();
    let known = |restart: &Restart| restart.guess(&r.molecule, &basis, true).unwrap();
    restart.learn(&r.molecule, &basis, &solution);
    restart.learn(&r.molecule, &basis, &solution);
    assert_eq!((restart.known.len(), known(&restart).functional), (2, None));
    solution.model.functional = Some(pbe);
    restart.learn(&r.molecule, &basis, &solution);
    let guess = known(&restart);
    assert_eq!((restart.known.len(), guess.functional), (1, Some(pbe)));
    assert!(matches!(First::Restart(&guess).analysis(Some(pbe)), Analysis::Skip));
    assert!(matches!(First::Restart(&guess).analysis(None), Analysis::Run));
}
