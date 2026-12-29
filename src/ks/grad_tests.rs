//! Gradients of functionals by every route: against finite differences of the energies of the same route, against PySCF,
//! and at the ends of geometry optimizations.

use std::collections::BTreeSet;

use super::tests::{LEVELS, WATER, functional, request, routes};
use crate::hf::jk_snk::TIGHT;
use crate::hf::routes::{Route, routes_with, unused};
use crate::hf::{Restart, ScfResult};
use crate::input::{Request, Theory};
use crate::integrals::Basis;
use crate::integrals::eri_grid::SINGLE_GRID;
use crate::planner::{Accuracy, Kind, Model, Plan, Planner, Repulsion, Steering, Value};
use crate::reference::{
    Case, exchange_grid_gradient_tolerance, fitted_coulomb_gradient_tolerance, functional_gradient_tolerance, load,
};
use crate::xc::matrices::{Electrons, Points};

pub(super) const HYDROXYL: &str = "O 0 0.02 0.1173\nH 0.3 0.7572 -0.4692\n";

/// How the derivatives of the functional are made, by turns for the routes to a solution.
const OF_FUNCTIONAL: [&str; 2] = ["ks.xc.grad.density", "ks.xc.grad.orbitals"];

/// Those of the route number i, and of K where they are planned apart.
fn derivatives(i: usize, route: &[&str]) -> Vec<&'static str> {
    // (Quartets have the forces of refined SCFs, and `both_ways_to_exact_coulomb_give_the_same`.)
    let of_coulomb = match route[..] {
        ["ks.scf", "ks.j.exact"] => Some("ks.grad.exact.hermite"),
        ["ks.scf.df_refined", ..] => Some("ks.grad.exact"),
        ["ks.hybrid.scf.snk", "ks.j.exact", ..] => Some("ks.hybrid.grad.snk.hermite"),
        _ => None,
    };
    let of_exchange = ["ks.hybrid.k.grad.snk.fused", "ks.hybrid.k.grad.snk"][i % 2];
    [Some(OF_FUNCTIONAL[i % 2]), on_grid(route).then_some(of_exchange), of_coulomb].into_iter().flatten().collect()
}

/// Whether K is made on a grid.
fn on_grid(route: &[&str]) -> bool {
    route[0] == "ks.hybrid.scf.snk"
}

pub(super) fn largest(g: &[f64]) -> f64 {
    g.iter().fold(0.0, |m, x| m.max(x.abs()))
}

pub(super) fn differences(a: &[f64], b: &[f64]) -> Vec<f64> {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| a - b).collect()
}

/// The largest component of the sum of the forces.
fn net(g: &[f64]) -> f64 {
    largest(&[0, 1, 2].map(|k| g.iter().skip(k).step_by(3).sum()))
}

/// The edge of the gradient of such an energy, with J from quartets if it is exact.
fn edge_for(model: Model) -> &'static str {
    match (model.exact_exchange() != 0.0, model.repulsion) {
        (false, Repulsion::Fitted) => "ks.grad.df",
        (false, _) => "ks.grad.exact",
        (true, Repulsion::Exact) => "ks.hybrid.grad.exact",
        (true, Repulsion::Fitted) => "ks.hybrid.grad.df",
        (true, Repulsion::ExactSeminumerical) => "ks.hybrid.grad.snk",
        (true, Repulsion::Seminumerical) => "ks.hybrid.grad.snk.df",
    }
}

/// Solution and gradient of `request` by these edges; `None` if the accuracy level refuses them.
fn gradient(request: &Request, accuracy: Accuracy, force: &[&str]) -> Option<(ScfResult, Vec<f64>, Vec<&'static str>)> {
    let route = Route { force, memory: 4 << 30, fitting: true, ..Route::at(accuracy) };
    let solved = route.solve_with(request, &[Kind::Scf, Kind::Gradient], Vec::new())?;
    let (ids, mut out) = solved.unwrap_or_else(|e| panic!("{force:?}: {e}"));
    let (Value::Gradient { energy, gradient, model }, Value::Scf(r)) = (out.pop().unwrap().1, out.pop().unwrap().1)
    else {
        panic!("a gradient and a solution")
    };
    assert!(energy == r.energy && model == r.model && ids.iter().all(|i| !i.starts_with("hf.")), "{ids:?}");
    let own = edge_for(r.model);
    assert!(ids.iter().any(|i| *i == own || i.strip_suffix(".hermite") == Some(own)), "{ids:?}");
    Some((*r, gradient.concat(), ids))
}

/// The energy of `request` by these edges, of the solution next to the one `near` if there is one.
fn energy(request: &Request, accuracy: Accuracy, force: &[&str], near: Option<&Restart>) -> f64 {
    let route = Route { force, memory: 4 << 30, fitting: true, ..Route::at(accuracy) };
    let mol = &request.molecule;
    let guess = near.map(|r| r.guess(mol, &Basis::new(mol, &mol.basis).unwrap(), true).unwrap());
    // (An SCF for its energy alone has a coarser grid of K.)
    let target = if on_grid(force) { Kind::Gradient } else { Kind::Scf };
    match route.solve_from(request, target, guess).unwrap().unwrap_or_else(|e| panic!("{force:?}: {e}")).value {
        Value::Scf(r) => r.energy,
        Value::Gradient { energy, .. } => energy,
        _ => unreachable!(),
    }
}

/// The kinds a gradient is made by, whose every edge has to run in the tests of all routes.
const KINDS: [Kind; 8] = [
    Kind::Gradient,
    Kind::XcGradient,
    Kind::ExchangeGradient,
    Kind::Scf,
    Kind::Coulomb,
    Kind::Jk,
    Kind::Exchange,
    Kind::Xc,
];

/// Both edges give what the grid itself does, for one and two channels, with and without gradients of the density.
#[test]
fn every_edge_of_the_functionals_gradient_gives_the_same() {
    let request = request("uks", "\"pbe\"", "1 2", WATER);
    let mol = &request.molecule;
    let basis = Basis::new(mol, "6-31g").unwrap();
    let c = crate::integrals::independent(&crate::integrals::overlap(&basis));
    let edges = crate::edges(Theory::KohnSham);
    for (name, columns) in [("svwn", vec![5]), ("svwn", vec![5, 4]), ("pbe", vec![5]), ("pbe", vec![5, 4])] {
        let f = functional(name);
        let orbitals: Vec<_> = columns.iter().map(|&n| c.subcols(0, n).to_owned()).collect();
        let electrons = Electrons::Orbitals(&orbitals);
        let points = Points::new(mol, &basis, Accuracy::Chemical);
        let expected = points.gradient(f, electrons);
        let field = super::xc::OnGrid::new(f, &Value::XcGrid(std::sync::Arc::new(points)), 1 << 30);
        assert!(largest(&differences(&field.gradient(electrons).unwrap(), &expected)) < 1e-12);
        for id in routes_with(functional("pbe"), &[Kind::XcGradient]) {
            let given = || {
                vec![
                    (Kind::Molecule, Value::Molecule(mol.clone())),
                    (Kind::Basis, Value::Basis(basis.clone())),
                    (Kind::Functional, Value::Functional(f)),
                    (Kind::Electrons, Value::Electrons(electrons.into())),
                ]
            };
            let steering = Steering { force: vec![id.into()], ..Default::default() };
            let planner = Planner::new(&edges, Accuracy::Chemical, 1 << 30, &steering).unwrap();
            let shapes: Vec<_> = given().iter().map(|(k, v)| (*k, v.shape())).collect();
            let plan = planner.solve(&shapes, &[Kind::XcGradient]).unwrap();
            assert!(plan.ids().contains(&id));
            let Value::XcGradient(g) = planner.execute(&plan, given()).unwrap().remove(0).1 else { panic!() };
            let off = largest(&differences(&g, &expected));
            assert!(off < 1e-9, "{id}, {name}, {columns:?}: {off:e}");
        }
    }
}

/// Largest difference between a gradient and the slope of the energy of its own route: what the SCF leaves of the
/// commutator, to which the gradient is of first order, and the screening of integrals. No error of a grid nor of a fit is
/// in it.
fn slope_tolerance(accuracy: Accuracy) -> f64 {
    match accuracy {
        Accuracy::Screening => 2e-5,
        Accuracy::Chemical => 2e-6,
        Accuracy::Spectroscopic => 1e-7,
    }
}

/// What is wrong with the gradients of `request` on all routes at `accuracy`: compared with four-point differences of the
/// energy as all atoms move, each somewhere else, and with themselves by the other edge of the functional.
fn slopes(request: &Request, accuracy: Accuracy, used: &mut BTreeSet<&'static str>) -> Vec<String> {
    slopes_from(request, accuracy, used, false)
}

/// The same; `follow`: the SCFs of the displaced molecules start from the solution of the one in the middle.
fn slopes_from(request: &Request, accuracy: Accuracy, used: &mut BTreeSet<&'static str>, follow: bool) -> Vec<String> {
    let mut request = request.clone();
    // (The points on a cavity stand still.)
    request.molecule.frame = crate::solvent::orientation::Frame::Fixed;
    let request = &request;
    let n = 3 * request.molecule.natm();
    let step: Vec<f64> = (0..n).map(|i| ((3 * i + 1) as f64).sin()).collect();
    let mut wrong = Vec::new();
    for (i, &route) in routes(request.functional.unwrap()).iter().enumerate() {
        let (potentials, first) = (["ks.xc.density", "ks.xc.orbitals"][i % 2], derivatives(i, route));
        let of_energy = [route, &[potentials]].concat();
        // (With two grids of K small changes of the density stay on the coarse one, and the energy differs by as much as
        // the level allows. What K leaves out makes differences of energies noisy, by up to 2e-6 here.)
        SINGLE_GRID.set(on_grid(route));
        TIGHT.set(on_grid(route));
        let Some((r, g, ids)) = gradient(request, accuracy, &[&of_energy[..], &first].concat()) else { continue };
        used.extend(ids);
        let near = follow.then(|| {
            let mut restart = Restart::default();
            restart.learn(&request.molecule, &Basis::new(&request.molecule, &request.molecule.basis).unwrap(), &r);
            restart
        });
        let at = |t: f64| {
            let mut moved = request.clone();
            let x = moved.molecule.coords_bohr.as_flattened_mut();
            x.iter_mut().zip(&step).for_each(|(x, s)| *x += t * s);
            energy(&moved, accuracy, &of_energy, near.as_ref())
        };
        // (Points on the cavity appear and vanish over a short way.)
        let h = if request.solvent.is_some() { 2.5e-3 } else { 5e-3 };
        let slope = (8.0 * (at(h) - at(-h)) - (at(2.0 * h) - at(-2.0 * h))) / (12.0 * h);
        let off = g.iter().zip(&step).map(|(g, s)| g * s).sum::<f64>() - slope;
        SINGLE_GRID.set(false);
        TIGHT.set(false);
        let what = format!("{accuracy:?} {} {route:?} {first:?}", request.molecule.reference.name(Theory::KohnSham));
        println!("RESULT {what}: {slope:+.6}, off by {off:+.1e}, net force {:.1e}", net(&g));
        if off.abs() > slope_tolerance(accuracy) || net(&g) > 0.1 * slope_tolerance(accuracy) {
            wrong.push(format!("{what}: {off:+.1e}, net force {:.1e}", net(&g)));
        }
    }
    wrong
}

pub(super) fn in_water(r: Request) -> Request {
    Request { solvent: crate::solvent::named("water"), ..r }
}

/// The gradient of every route is the slope of its own energy.
#[test]
fn gradients_are_the_slopes_of_the_energy() {
    let mut used = BTreeSet::new();
    let mut wrong = slopes(&request("rks", "\"pbe\"", "-1 1", HYDROXYL), Accuracy::Chemical, &mut used);
    wrong.extend(slopes(&request("uks", "\"svwn\"", "0 2", HYDROXYL), Accuracy::Screening, &mut used));
    wrong.extend(slopes(&request("roks", "\"pbe\"", "1 3", HYDROXYL), Accuracy::Spectroscopic, &mut used));
    assert_eq!(wrong, Vec::<String>::new());
    assert_eq!(unused(&routes_with(functional("pbe"), &KINDS), &used, &[]), Vec::<String>::new());
}

/// Exact J has the same derivatives from quartets and from the density in Hermite functions, at every accuracy that has the
/// route, for closed and open shells.
#[test]
fn both_ways_to_exact_coulomb_give_the_same() {
    for (name, scf, ids) in [
        ("\"pbe\"", "ks.scf", ["ks.grad.exact", "ks.grad.exact.hermite"]),
        ("\"pbe0\"", "ks.hybrid.scf.snk", ["ks.hybrid.grad.snk", "ks.hybrid.grad.snk.hermite"]),
    ] {
        for (method, state, accuracy) in [("rks", "0 1", Accuracy::Chemical), ("uks", "1 2", Accuracy::Spectroscopic)] {
            let request = request(method, name, state, WATER);
            let of = |id| gradient(&request, accuracy, &[scf, "ks.j.exact", id]).map(|x| x.1);
            let (Some(a), Some(b)) = (of(ids[0]), of(ids[1])) else {
                assert!(name == "\"pbe0\"" && accuracy == Accuracy::Spectroscopic);
                continue;
            };
            let off = largest(&differences(&a, &b));
            println!("RESULT {name} {method} {accuracy:?}: {off:.1e}");
            assert!(off < 1e-2 * slope_tolerance(accuracy), "{name} {method} {accuracy:?}: {off:e}");
        }
    }
}

/// The same with a share of exact exchange.
#[test]
fn gradients_of_hybrids_are_the_slopes_of_the_energy() {
    let mut used = BTreeSet::new();
    let mut wrong = slopes(&request("rks", "\"pbe0\"", "-1 1", HYDROXYL), Accuracy::Chemical, &mut used);
    // (The hole of OH can lie along any direction across the bond.)
    wrong.extend(slopes_from(&request("uks", "\"pbe0\"", "0 2", HYDROXYL), Accuracy::Screening, &mut used, true));
    wrong.extend(slopes(&request("roks", "\"pbe0\"", "1 3", HYDROXYL), Accuracy::Spectroscopic, &mut used));
    assert_eq!(wrong, Vec::<String>::new());
    assert_eq!(unused(&routes_with(functional("pbe0"), &KINDS), &used, &["ks.hybrid.grad.snk"]), Vec::<String>::new());
}

/// Exact exchange alone has the forces of Hartree-Fock.
#[test]
fn exact_exchange_alone_has_the_forces_of_hartree_fock() {
    for (method, theirs, state) in [("rks", "rhf", "0 1"), ("uks", "uhf", "1 2"), ("roks", "rohf", "1 2")] {
        let ks = request(method, "{ hf = 1.0 }", state, WATER);
        let hf = crate::input::parse(&crate::input::text_of(&format!("{theirs}/6-31g"), state, WATER)).unwrap();
        for (route, jk) in [
            (["ks.hybrid.scf", "ks.hybrid.jk.s8"], "hf.jk.s8"),
            (["ks.hybrid.scf", "ks.hybrid.jk.df"], "hf.jk.df"),
            (["ks.hybrid.scf.snk", "ks.j.df"], "hf.jk.snk"),
        ] {
            let Some((_, ours, ids)) = gradient(&ks, Accuracy::Chemical, &route) else { panic!("{route:?}") };
            let of = Route { force: &[jk], fitting: true, ..Route::at(Accuracy::Chemical) };
            let theirs = match of.solve(&hf, Kind::Gradient).unwrap().unwrap().value {
                Value::Gradient { gradient, .. } => gradient.concat(),
                _ => unreachable!(),
            };
            let off = largest(&differences(&ours, &theirs));
            println!("RESULT {method} {route:?}: {off:.1e}");
            assert!(off < 2e-6, "{method} {ids:?}: {off:e}");
        }
    }
}

/// So it is for every reference and functional at every accuracy, for molecules with more atoms and heavier ones, and in a
/// solvent. `ARGO_KS_FUNCTIONALS`: those whose names have one of these words.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn gradients_are_the_slopes_of_the_energy_everywhere() {
    let peroxide = "O 0.05 0.72 -0.05\nO 0 -0.72 -0.05\nH 0.70 0.90 0.45\nH -0.60 -0.95 0.40\n";
    let bromide = "Br 0 0 0\nH 0.3 0.7 1.2\n";
    let hydride = "Sc 0 0 0\nH 0.2 0.5 1.7\n";
    let (mut used, mut wrong) = (BTreeSet::new(), Vec::new());
    for name in ["\"svwn\"", "\"pbe\"", "\"pbe0\""] {
        let words = std::env::var("ARGO_KS_FUNCTIONALS").unwrap_or_default();
        if !words.is_empty() && !words.split(',').any(|w| name.trim_matches('"') == w) {
            continue;
        }
        let cases = [
            request("rks", name, "0 1", WATER),
            request("rks", name, "0 1", peroxide),
            request("rks", name, "0 1", bromide),
            request("uks", name, "0 3", hydride),
            request("uks", name, "1 2", WATER),
            request("roks", name, "1 2", WATER),
            in_water(request("rks", name, "0 1", WATER)),
            in_water(request("uks", name, "1 2", WATER)),
            in_water(request("roks", name, "1 2", WATER)),
        ];
        for case in cases {
            println!("RESULT {name} {:?} in {:?}", case.molecule.symbols, case.solvent.map(|s| s.name));
            // (Triplet ScH has several minima, where its open shell lies along one direction of the grid or another: with PBE
            // 1.4e-5 hartree apart at screening accuracy and 1.4e-8 at spectroscopic. From the first densities the SCFs of
            // the displaced molecules find now this one, now that.)
            let follow = case.molecule.symbols[0] == "Sc";
            LEVELS.iter().for_each(|&a| wrong.extend(slopes_from(&case, a, &mut used, follow)));
        }
    }
    assert_eq!(wrong, Vec::<String>::new());
    for (name, except) in [("pbe", &[][..]), ("pbe0", &["ks.hybrid.grad.snk"])] {
        assert_eq!(unused(&routes_with(functional(name), &KINDS), &used, except), Vec::<String>::new());
    }
}

/// What is wrong with the gradients of `case` by all routes at the accuracy levels `levels`.
fn compare(case: &Case, levels: &[Accuracy], used: &mut BTreeSet<&'static str>) -> Vec<String> {
    let request = case.request();
    let of = |x: usize| case.value(&format!("gradient_{x}"), "pyscf");
    let reference: Vec<f64> = (0..3 * request.molecule.natm()).map(of).collect();
    let mut wrong = Vec::new();
    for &accuracy in levels {
        // (The surface of the solvent has the points of the reference at the level with the most only. With fewer the first
        // route is the reference of the others.)
        let same_surface = request.solvent.is_none() || accuracy == Accuracy::Spectroscopic;
        let mut expected = same_surface.then(|| reference.clone());
        for (i, &route) in routes(request.functional.unwrap()).iter().enumerate() {
            let force = [route, &derivatives(i, route)[..]].concat();
            let Some((r, g, ids)) = gradient(&request, accuracy, &force) else { continue };
            used.extend(ids);
            let fitted = matches!(r.model.repulsion, Repulsion::Fitted | Repulsion::Seminumerical);
            let fit = if fitted { fitted_coulomb_gradient_tolerance(accuracy) } else { 0.0 };
            let grid = if on_grid(route) { r.model.exact_exchange() } else { 0.0 };
            let limit =
                functional_gradient_tolerance(accuracy) + fit + grid * exchange_grid_gradient_tolerance(accuracy);
            let off = largest(&differences(&g, expected.get_or_insert_with(|| g.clone())));
            let line = format!("{} {accuracy:?} {force:?}: {off:.1e} ({limit:.0e}), net {:.0e}", case.name, net(&g));
            println!("RESULT {line}");
            if off > limit || net(&g) > 1e-7 {
                wrong.push(line);
            }
        }
    }
    wrong
}

/// Closed and open shells and a solvent, small enough for every run of the tests.
#[test]
fn gradients_match_pyscf() {
    compare_small(
        "pbe",
        [
            "water-cc-pvdz-pbe-rks",
            "lithium-hydride-cation-cc-pvdz-svwn-uks",
            "oxygen-triplet-cc-pvdz-pbe-roks",
            "water-in-water-cc-pvdz-pbe-rks",
        ],
    );
}

/// The same with exact exchange.
#[test]
fn gradients_of_hybrids_match_pyscf() {
    compare_small(
        "pbe0",
        [
            "water-cc-pvdz-pbe0-rks",
            "lithium-hydride-cation-cc-pvdz-pbe0-uks",
            "oxygen-triplet-cc-pvdz-pbe0-roks",
            "water-in-water-cc-pvdz-pbe0-rks",
        ],
    );
}

/// These cases at chemical accuracy, by every edge for functionals such as `name`.
fn compare_small(name: &str, small: [&str; 4]) {
    let except: &[&str] = if name == "pbe0" { &["ks.hybrid.grad.snk"] } else { &[] };
    let mut used = BTreeSet::new();
    let cases: Vec<Case> = load("ks").into_iter().filter(|c| small.contains(&c.name.as_str())).collect();
    assert_eq!(cases.len(), small.len());
    let wrong: Vec<String> = cases.iter().flat_map(|c| compare(c, &[Accuracy::Chemical], &mut used)).collect();
    assert_eq!(wrong, Vec::<String>::new());
    assert_eq!(unused(&routes_with(functional(name), &[Kind::Gradient]), &used, except), Vec::<String>::new());
}

/// All cases at every accuracy. `ARGO_KS_CASES`: those whose names have one of these words.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn gradients_match_pyscf_everywhere() {
    let words = std::env::var("ARGO_KS_CASES").unwrap_or_default();
    let wanted = |c: &Case| words.is_empty() || words.split(',').any(|w| c.name.contains(w));
    let mut used = BTreeSet::new();
    let mut wrong = Vec::new();
    for case in load("ks").iter().filter(|c| wanted(c)) {
        wrong.extend(compare(case, &LEVELS, &mut used));
    }
    assert_eq!(wrong, Vec::<String>::new());
}

/// UKS and RKS of a closed shell are the same.
#[test]
fn a_closed_shell_has_the_same_forces_without_restrictions() {
    for (name, force) in [
        ("\"pbe\"", "ks.j.exact"),
        ("\"pbe0\"", "ks.hybrid.jk.s8"),
        ("\"pbe0\"", "ks.hybrid.jk.df"),
        ("\"pbe0\"", "ks.hybrid.grad.snk"),
    ] {
        let of = |method| gradient(&request(method, name, "0 1", WATER), Accuracy::Chemical, &[force]).unwrap().1;
        let off = largest(&differences(&of("uks"), &of("rks")));
        assert!(off < 2e-6, "{name} {force}: {off:e}");
    }
}

/// The plan for the gradient of `request`.
fn planned(request: &Request, accuracy: Accuracy, cores: usize, force: &[&str]) -> Result<Plan, String> {
    planned_within(request, accuracy, cores, 16 << 30, force)
}

fn planned_within(
    request: &Request,
    accuracy: Accuracy,
    cores: usize,
    bytes: u64,
    force: &[&str],
) -> Result<Plan, String> {
    let edges = crate::edges(request.theory());
    let steering = Steering { force: force.iter().map(|s| s.to_string()).collect(), ..Default::default() };
    let planner = Planner::new(&edges, accuracy, bytes, &steering).unwrap().with_cores(cores);
    let shapes: Vec<_> = request.given().unwrap().iter().map(|(k, v)| (*k, v.shape())).collect();
    planner.solve(&shapes, &[Kind::Gradient]).map_err(|e| e.to_string())
}

pub(super) fn large(path: &str, name: Option<&str>) -> Request {
    let text = std::fs::read_to_string(format!("tests/perf/{path}-energy/argo.toml")).unwrap();
    let mut request = crate::input::parse(&text).unwrap();
    request.functional = name.map(functional);
    request
}

/// Every algorithm is the best one somewhere, and none of the other theory takes part.
#[test]
fn every_gradient_algorithm_is_chosen_somewhere() {
    let mut chosen = BTreeSet::new();
    for path in [
        "water/water-sto-3g",
        "water/water-cc-pvqz",
        "alkanes/decane-cc-pvdz",
        "acenes/anthracene-cc-pvtz",
        "peptides/gly16-cc-pvdz",
    ] {
        for name in ["svwn", "pbe", "pbe0"] {
            for accuracy in LEVELS {
                for cores in [1, 16] {
                    let ids = planned(&large(path, Some(name)), accuracy, cores, &[]).unwrap().ids();
                    let of: Vec<_> = ids.iter().filter(|i| i.contains(".grad.")).collect();
                    println!("RESULT {path} {name} {accuracy:?} {cores}: {of:?}");
                    assert!(ids.iter().all(|i| !i.starts_with("hf.")), "{ids:?}");
                    assert!(
                        accuracy != Accuracy::Spectroscopic || ids.iter().any(|i| i.contains(".grad.exact")),
                        "{ids:?}"
                    );
                    chosen.extend(ids);
                }
            }
        }
        let ids = planned(&large(path, None), Accuracy::Chemical, 4, &[]).unwrap().ids();
        assert!(ids.iter().all(|i| !i.starts_with("ks.")), "{ids:?}");
    }
    // Little memory has no room for what fitted J keeps.
    let long = large("peptides/gly16-cc-pvdz", Some("pbe0"));
    chosen.extend(planned_within(&long, Accuracy::Chemical, 1, 1 << 30, &[]).unwrap().ids());
    // (Fused pairs are always the faster ones by the estimates, as in Hartree-Fock.)
    chosen.insert("ks.hybrid.k.grad.snk");
    // (So is the density in Hermite functions, for all shells that have exact J without exchange at all.)
    chosen.extend(["ks.grad.exact", "ks.hybrid.grad.snk"]);
    let kinds = [Kind::Gradient, Kind::XcGradient, Kind::ExchangeGradient];
    let ids = ["pbe", "pbe0"].into_iter().flat_map(|f| routes_with(functional(f), &kinds));
    assert_eq!(ids.filter(|i| !chosen.contains(i)).collect::<Vec<_>>(), Vec::<&str>::new());
}

/// Nothing is counted for exact exchange where there is none, and the solvent's part is. There are no gradients with fitted
/// integrals where no error of a fit is allowed.
#[test]
fn estimates_of_gradients_are_those_of_coulomb_alone() {
    let step = |request: &Request, force: &[&str]| {
        let plan = planned(request, Accuracy::Chemical, 1, force).unwrap();
        plan.steps.into_iter().find(|s| s.kind == Kind::Gradient).unwrap().estimate
    };
    let of = |name| large("alkanes/decane-cc-pvdz", name);
    let gas = of(Some("svwn"));
    let (ks, hf) = (step(&gas, &["ks.grad.df"]), step(&of(None), &["hf.grad.df"]));
    println!("RESULT fitted {ks:?}, Hartree-Fock {hf:?}");
    assert!(ks.memory_bytes < hf.memory_bytes);
    for id in routes_with(functional("pbe"), &[Kind::Gradient]) {
        let (gas, wet) = (step(&gas, &[id]), step(&in_water(gas.clone()), &[id]));
        assert!(wet.time_s > gas.time_s && wet.memory_bytes >= gas.memory_bytes, "{id}: {gas:?} {wet:?}");
    }
    assert!(planned(&gas, Accuracy::Spectroscopic, 1, &["ks.grad.df"]).is_err());
    let hybrid = Request { functional: Some(functional("pbe0")), ..gas };
    for id in routes_with(functional("pbe0"), &[Kind::Gradient]) {
        let (gas, wet) = (step(&hybrid, &[id]), step(&in_water(hybrid.clone()), &[id]));
        assert!(wet.time_s > gas.time_s && wet.memory_bytes >= gas.memory_bytes, "{id}: {gas:?} {wet:?}");
        let refuses = planned(&hybrid, Accuracy::Spectroscopic, 1, &[id]).is_err();
        assert_eq!(refuses, id != "ks.hybrid.grad.exact", "{id}");
    }
}

/// Times of what gradients are made of, against the estimates: `ARGO_KS_FILES` and `ARGO_KS_CORES` as for `ks_times`;
/// with `ARGO_KS_QUARTETS` those of quartets for large molecules, too.
#[test]
#[ignore = "measurement"]
fn gradient_times() {
    use super::grad::{coulomb_time, hermite_time, one_electron_time};
    use super::xc::matrices_time;
    use crate::hf::derivs::{densities, eri_gradient};
    use crate::integrals::coulomb::Coulomb;
    use crate::integrals::{DfDirect, JKFIT, fit_densities, one_deriv};
    use crate::xc::plan::{Work, cutoff, spec, wall_time};
    let cores: Vec<usize> =
        std::env::var("ARGO_KS_CORES").map_or(vec![1], |c| c.split(',').map(|c| c.parse().unwrap()).collect());
    let accuracy = Accuracy::Chemical;
    let threshold = accuracy.integral_threshold();
    for file in std::env::var("ARGO_KS_FILES").unwrap().split(',') {
        let (path, name) = file.split_once(':').unwrap_or((file, ""));
        let mut request = crate::input::parse(&std::fs::read_to_string(path).unwrap()).unwrap();
        request.functional = Some(functional("svwn"));
        if !name.is_empty() {
            request.basis = name.into();
            request.molecule.basis = name.into();
        }
        let mol = &request.molecule;
        let (natm, no) = (mol.natm(), mol.nelec() / 2);
        let (basis, aux) = (Basis::new(mol, &request.basis).unwrap(), Basis::new(mol, JKFIT).unwrap());
        let most = *cores.iter().max().unwrap();
        let pool = |n: usize| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap();
        let route = Route { force: &["ks.j.df"], fitting: true, memory: 8 << 30, ..Route::at(Accuracy::Screening) };
        let r = pool(most).install(|| route.scf(&request).0);
        let (d, w) = densities(&r.mo_coeff, &r.mo_energy, no);
        let c = [r.mo_coeff.subcols(0, no).to_owned()];
        let work = Work::expected(&basis, &mol.charges(), spec(accuracy), cutoff(accuracy));
        let points = pool(most).install(|| Points::new(mol, &basis, accuracy));
        println!("TIMES {path} {name}: {} functions, {no} orbitals, {natm} atoms, {work:?}", basis.nbf);
        for &threads in &cores {
            pool(threads).install(|| {
                let time = |what: &str, expected: f64, run: &mut dyn FnMut()| {
                    let start = std::time::Instant::now();
                    run();
                    let took = start.elapsed().as_secs_f64();
                    println!("TIMES {threads} {what:20} {took:8.3} s, expected {expected:8.3}, {:.2}", expected / took);
                };
                let pairs = basis.pair_sums().work;
                time("one-electron", one_electron_time(pairs, natm, threads), &mut || {
                    drop(one_deriv::first_contracted(mol, &basis, &d, &w))
                });
                time("  as matrices", 0.0, &mut || drop(one_deriv::first(mol, &basis)));
                let fitted = coulomb_time(pairs, Some((aux.nbf, aux.work())), threads);
                time("fitted J", fitted, &mut || {
                    let fit = DfDirect::new(&basis, &aux, threshold);
                    let c = fit_densities(&fit, &[&d]);
                    fit.coulomb_gradient(c.col_as_slice(0), &d, natm, 1e-2 * threshold);
                });
                time("exact J, Hermite", hermite_time(pairs, basis.pair_sums().hermite, threads), &mut || {
                    drop(Coulomb::new(&basis).gradient(&d, natm, 1e-2 * threshold))
                });
                if pairs < 3e4 || std::env::var("ARGO_KS_QUARTETS").is_ok() {
                    time("exact J", coulomb_time(pairs, None, threads), &mut || {
                        drop(eri_gradient(&basis, &d, None, 0.0, natm, 1e-2 * threshold))
                    });
                }
                for name in ["svwn", "pbe"] {
                    let (f, g) = (functional(name), functional(name).gradient());
                    let matrices = matrices_time(basis.nbf, &[no]) + work.gradient_from_matrices(1, g);
                    time(&format!("{name} matrices"), wall_time(matrices, 0.0, threads), &mut || {
                        drop(points.gradient(f, Electrons::Matrices(std::slice::from_ref(&d))))
                    });
                    let orbitals = work.gradient_from_orbitals(&[no], g);
                    time(&format!("{name} orbitals"), wall_time(orbitals, 0.0, threads), &mut || {
                        drop(points.gradient(f, Electrons::Orbitals(&c)))
                    });
                }
            });
        }
    }
}
