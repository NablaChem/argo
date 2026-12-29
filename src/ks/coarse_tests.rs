//! SCFs that evaluate the functional on a coarse grid on the way (`ks.grid.coarse`) against those on the fine one alone,
//! and the builds of J next to K on a grid.

use super::tests::{HYBRID_ROUTES, LEVELS, ROUTES, WATER, functional, planned_within, request, routes, scf};
use crate::hf::ScfResult;
use crate::hf::routes::Route;
use crate::input::{Request, Theory};
use crate::integrals::Basis;
use crate::planner::{Accuracy, Kind, Planner, Steering, Value};

/// The solution with the grid `grid` by the edges `force`, if the accuracy level takes them.
fn on(grid: &'static str, request: &Request, accuracy: Accuracy, force: &[&'static str]) -> Option<ScfResult> {
    scf(request, accuracy, &[&[grid], force].concat())
}

/// The energies with and without the coarse grid by the edges `force`, with their difference, and the evaluations on the
/// fine one.
fn compared(title: &str, request: &Request, accuracy: Accuracy, force: &[&'static str]) -> Option<(f64, usize)> {
    let (r, plain) = (on("ks.grid.coarse", request, accuracy, force)?, on("ks.grid", request, accuracy, force)?);
    let (off, fine) = (r.energy - plain.energy, r.xc.as_ref()?.fine_builds.expect("a coarse grid"));
    println!(
        "COARSE {title} {accuracy:?} {force:?}: {off:+.1e}, {fine} fine builds, {} iterations for {}",
        r.iterations, plain.iterations
    );
    assert_eq!(plain.xc.as_ref()?.fine_builds, None);
    Some((off, fine))
}

const OXYGEN: &str = "O 0 0 0\nO 0 0 1.21\n";
const PEROXIDE: &str = "O 0 0.73 -0.05\nO 0 -0.73 -0.05\nH 0.8 0.9 0.4\nH -0.8 -0.9 0.4\n";

/// The energies are those of the fine grid at its own solution, with two or three evaluations on it, for closed and open shells,
/// with heavier atoms and in a solvent, at every accuracy.
#[test]
fn energies_are_those_of_the_fine_grid() {
    let mut wrong = Vec::new();
    let bromide = "Br 0 0 0\nH 0 0 1.42\n";
    for (title, method, name, state, atoms) in [
        ("water", "rks", "pbe", "0 1", WATER),
        ("peroxide", "rks", "svwn", "0 1", PEROXIDE),
        ("cation", "uks", "pbe", "1 2", WATER),
        ("oxygen", "roks", "pbe", "0 3", OXYGEN),
        ("bromide", "rks", "pbe", "0 1", bromide),
        ("water", "rks", "pbe0", "0 1", WATER),
        ("in water", "uks", "pbe0", "1 2", WATER),
    ] {
        let mut request = request(method, &format!("\"{name}\""), state, atoms);
        if title.starts_with("in ") {
            request.solvent = crate::solvent::named("water");
        }
        for accuracy in LEVELS {
            let what = format!("{title} {name}");
            let force = routes(request.functional.unwrap())[0];
            let (off, fine) = compared(&what, &request, accuracy, force).expect("a plan");
            // (The error is of second order in the threshold of the commutator.)
            let limit = if accuracy == Accuracy::Screening { 1e-8 } else { 1e-9 };
            if off.abs() > limit || fine > 3 {
                wrong.push(format!("{what} {accuracy:?}: {off:+.1e}, {fine} fine builds"));
            }
        }
    }
    assert_eq!(wrong, Vec::<String>::new());
}

/// So it is by every SCF with every J and K. Those that end more than one SCF need more evaluations.
#[test]
fn every_route_can_have_the_coarse_grid() {
    let mut wrong = Vec::new();
    for name in ["pbe", "pbe0"] {
        let request = request("rks", &format!("\"{name}\""), "0 1", WATER);
        for &force in routes(functional(name)) {
            let (off, fine) = compared(name, &request, Accuracy::Chemical, force).expect("a plan");
            // (On the coarse grid of K the way to the solution leaves a trace.)
            let limit = if force[0] == "ks.hybrid.scf.snk" { 3e-6 } else { 2e-8 };
            if off.abs() > limit || fine > 6 {
                wrong.push(format!("{name} {force:?}: {off:+.1e}, {fine} fine builds"));
            }
        }
    }
    assert_eq!(wrong, Vec::<String>::new());
}

/// The solution does not depend on where the SCF starts.
#[test]
fn guesses_lead_to_the_same_solution() {
    let request = request("rks", "\"pbe\"", "0 1", WATER);
    let expected = on("ks.grid", &request, Accuracy::Chemical, &["ks.j.exact"]).unwrap().energy;
    let from = |guess, force: &[&str]| {
        let route = Route { force, fitting: true, ..Route::at(Accuracy::Chemical) };
        let Value::Scf(r) = route.solve_from(&request, Kind::Scf, guess).unwrap().unwrap().value else { panic!() };
        assert!((r.energy - expected).abs() < 1e-8, "{force:?}: {:e}", r.energy - expected);
    };
    from(None, &["ks.grid.coarse", "ks.guess.core", "ks.j.exact"]);
    let mut restart = crate::hf::Restart::default();
    let mol = &request.molecule;
    let basis = Basis::new(mol, &mol.basis).unwrap();
    let other = scf(&self::request("rks", "\"svwn\"", "0 1", WATER), Accuracy::Chemical, &[]).unwrap();
    restart.learn(mol, &basis, &other);
    for id in ["ks.scf", "ks.scf.df_refined"] {
        from(Some(restart.guess(mol, &basis, true).unwrap()), &["ks.grid.coarse", id, "ks.j.exact"]);
    }
}

/// Along soft modes the grids can differ by more than the energy curves: triplet ScH (issue #66), and C₂ at two distances.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn soft_modes_end_at_the_same_solution() {
    let mut wrong = Vec::new();
    let mut check = |title: &str, request: &Request, force: &[&'static str]| {
        let (off, _) = compared(title, request, Accuracy::Spectroscopic, force).expect("a plan");
        if off.abs() > 1e-8 {
            wrong.push(format!("{title} {force:?}: {off:+.1e}"));
        }
    };
    let hydride = request("uks", "\"svwn\"", "0 3", "Sc 0 0 0\nH 0.2 0.5 1.7\n");
    check("ScH", &hydride, ROUTES[0]);
    check("ScH", &hydride, ROUTES[3]);
    for distance in [1.24, 1.4] {
        let carbon = request("rks", "\"pbe0\"", "0 1", &format!("C 0 0 0\nC 0 0 {distance}\n"));
        check(&format!("C2 {distance}"), &carbon, HYBRID_ROUTES[0]);
    }
    assert_eq!(wrong, Vec::<String>::new());
}

/// The gradient is the slope of the energy, and that of the fine grid alone.
#[test]
fn gradients_are_those_of_the_fine_grid() {
    let request = request("uks", "\"pbe\"", "1 3", "O 0 0 0\nH 0.1 0.3 0.95\n");
    let gradient = |grid: &str, request: &Request| {
        let route = Route { force: &[grid, "ks.j.exact"], ..Route::at(Accuracy::Spectroscopic) };
        let Value::Gradient { energy, gradient, .. } = route.solve(request, Kind::Gradient).unwrap().unwrap().value
        else {
            panic!()
        };
        (energy, gradient.concat())
    };
    let step: Vec<f64> = (0..6).map(|i| ((3 * i + 1) as f64).sin()).collect();
    let at = |t: f64| {
        let mut moved = request.clone();
        let x = moved.molecule.coords_bohr.as_flattened_mut();
        x.iter_mut().zip(&step).for_each(|(x, s)| *x += t * s);
        gradient("ks.grid.coarse", &moved).0
    };
    let h = 5e-3;
    let slope = (8.0 * (at(h) - at(-h)) - (at(2.0 * h) - at(-2.0 * h))) / (12.0 * h);
    let (ours, fine) = (gradient("ks.grid.coarse", &request).1, gradient("ks.grid", &request).1);
    let off = ours.iter().zip(&step).map(|(g, s)| g * s).sum::<f64>() - slope;
    assert!(off.abs() < 1e-7, "{off:e}");
    let most = ours.iter().zip(&fine).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert!(most < 1e-7, "{most:e}");
}

/// A coarse grid pays where the functional takes the time and an SCF many iterations, not where few points are left to save.
#[test]
fn the_coarse_grid_is_chosen_somewhere() {
    let mut chosen = std::collections::BTreeMap::new();
    for (path, name) in [
        ("water/water-sto-3g", "pbe"),
        ("water/water-cc-pvqz", "pbe0"),
        ("acenes/benzene-cc-pvtz", "pbe"),
        ("acenes/benzene-cc-pvtz", "pbe0"),
        ("alkanes/decane-cc-pvdz", "svwn"),
        ("peptides/gly16-cc-pvdz", "pbe0"),
    ] {
        let request = super::grad_tests::large(path, Some(name));
        for accuracy in LEVELS {
            for cores in [1, 16] {
                let Ok(ids) = planned_within(&request, accuracy, cores, 16 << 30) else { continue };
                let grid = ids.iter().find(|i| i.starts_with("ks.grid")).copied().expect("a grid");
                println!("COARSE {path} {name} {accuracy:?} {cores}: {grid}");
                *chosen.entry(grid).or_insert(0) += 1;
            }
        }
    }
    assert_eq!(chosen.len(), 2, "{chosen:?}");
}

/// Next to K on a grid J is built once for all electrons of an open shell.
#[test]
fn j_is_built_once_for_all_channels() {
    let request = request("uks", "\"pbe0\"", "1 2", WATER);
    let edges = crate::edges(Theory::KohnSham);
    let force = ["ks.hybrid.scf.snk", "ks.j.exact", "ks.hybrid.k.snk"].map(String::from).to_vec();
    let steering = Steering { force, ..Default::default() };
    let planner = Planner::new(&edges, Accuracy::Chemical, 4 << 30, &steering).unwrap();
    let given = request.given().unwrap();
    let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
    let plan = planner.solve(&shapes, &[Kind::Scf]).unwrap();
    planner.execute(&plan, given).unwrap();
    let builds = |id: &str| planner.timings().iter().filter(|(path, _)| path.last() == Some(&id)).count();
    let (j, k) = (builds("ks.j.exact"), builds("ks.hybrid.k.snk"));
    // (One density takes both: that of a level whose electrons are to be set apart.)
    assert!(j > 5 && k + 1 >= 2 * j, "{j} builds of J, {k} of K");
}

/// Times of whole SCFs on both grids, against the estimates, for the inputs `ARGO_KS_FILES` (paths, with `:<functional>:<basis>`)
/// on `ARGO_KS_CORES` cores, by the edges `ARGO_KS_FORCE`.
#[test]
#[ignore = "measurement"]
fn coarse_grid_times() {
    let of = |name: &str| std::env::var(name).unwrap_or_default();
    let cores = of("ARGO_KS_CORES").parse().unwrap_or(1);
    let force = of("ARGO_KS_FORCE");
    for file in of("ARGO_KS_FILES").split(',') {
        let [path, name, set] = file.split(':').collect::<Vec<_>>()[..] else { panic!("{file}") };
        let mut request = crate::input::parse(&std::fs::read_to_string(path).unwrap()).unwrap();
        request.functional = Some(functional(name));
        request.basis = set.into();
        request.molecule.basis = set.into();
        for accuracy in LEVELS {
            for grid in ["ks.grid", "ks.grid.coarse"] {
                let edges = crate::edges(Theory::KohnSham);
                let force = force.split(',').filter(|f| !f.is_empty()).chain([grid]).map(String::from).collect();
                let steering = Steering { force, ..Default::default() };
                let planner = Planner::new(&edges, accuracy, 16 << 30, &steering).unwrap().with_cores(cores);
                let given = request.given().unwrap();
                let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
                let Ok(plan) = planner.solve(&shapes, &[Kind::Scf]) else { continue };
                let Value::Scf(r) = planner.execute(&plan, given).unwrap().remove(0).1 else { panic!() };
                let expected: f64 =
                    plan.steps.iter().filter(|s| s.id.contains("scf") || s.id == grid).map(|s| s.estimate.time_s).sum();
                let took = |of: &dyn Fn(&[&'static str]) -> bool| {
                    planner.timings().iter().filter(|(path, _)| of(path)).map(|(_, t)| t).sum::<f64>()
                };
                let all = took(&|p| p.len() == 1 && (p[0].contains("scf") || p[0] == grid));
                println!(
                    "TIMES {path} {name} {set} {accuracy:?} {grid}: {all:.3} s, expected {expected:.3} s; functional {:.3} s, J {:.3} s; {} iterations, {:.9} {:?}",
                    took(&|p| p.len() == 2 && p[1].starts_with("ks.xc")),
                    took(&|p| p.len() == 2 && p[1].starts_with("ks.j.")),
                    r.iterations,
                    r.energy,
                    plan.ids()
                );
            }
        }
    }
}
