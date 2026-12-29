//! Hessians of functionals by every route: against differences of the gradients of the same route, against PySCF, and
//! what vibrations are made of them.

use std::collections::BTreeSet;

use faer::Mat;

use super::grad_tests::{HYDROXYL, in_water, large, largest};
use super::tests::{LEVELS, ROUTES, WATER, functional, request};
use crate::hf::grad::{DERIV_SCREEN, all_densities, of_solvent};
use crate::hf::hess_snk::Exchange;
use crate::hf::jk_snk::{TIGHT, tightly};
use crate::hf::routes::{Route, routes_of, routes_with, unused};
use crate::hf::{Restart, ScfResult};
use crate::input::{Molecule, Request, Theory};
use crate::integrals::eri_grid::ExchangeGrid;
use crate::integrals::eri_grid::SINGLE_GRID;
use crate::integrals::{Basis, one_deriv};
use crate::planner::{Accuracy, Kind, Plan, Planner, Repulsion, Steering, Value};
use crate::prop::Property;
use crate::prop::infrared::infrared;
use crate::prop::vibrations::vibrations;
use crate::reference::{Case, functional_hessian_tolerances, load};
use crate::xc::Functional;
use crate::xc::matrices::{Change, Electrons, Points, Response};

/// How the functional answers in the response, by turns for the routes to a solution.
const ANSWERS: [&str; 4] = [
    "ks.xc.response.density",
    "ks.xc.response.orbitals",
    "ks.xc.response.density.coarse",
    "ks.xc.response.orbitals.coarse",
];

/// A route to a solution, and the ways to a Hessian from there.
type Way = (&'static [&'static str], Vec<[&'static str; 2]>);

/// Those of a functional: every SCF of pure functionals, for hybrids the solutions that the Hessians differ for.
fn ways(f: &Functional) -> Vec<Way> {
    if f.exact_exchange == 0.0 {
        let of = |r: &[&str]| if r[1] == "ks.j.exact" { "ks.hess.exact" } else { "ks.hess.df" };
        return ROUTES.iter().enumerate().map(|(i, r)| (*r, vec![[of(r), ANSWERS[i]]])).collect();
    }
    let of = |hessian| ANSWERS.map(|a| [hessian, a]).to_vec();
    vec![
        (&["ks.hybrid.scf", "ks.hybrid.jk.direct"], of("ks.hybrid.hess.exact")),
        (&["ks.hybrid.scf.df_refined", "ks.hybrid.jk.direct"], of("ks.hybrid.hess.exact")[..1].to_vec()),
        (&["ks.hybrid.scf", "ks.hybrid.jk.df"], of("ks.hybrid.hess.df")),
        (&["ks.hybrid.scf.snk", "ks.j.df"], of("ks.hybrid.hess.snk")),
    ]
}

/// Whether there is no gradient that these Hessians are the slopes of. (To go with the last of those gradients.)
fn no_gradient(hessian: &str) -> bool {
    hessian == "ks.hybrid.hess.df" && !crate::edges(Theory::KohnSham).iter().any(|e| e.id() == "ks.hybrid.grad.df")
}

/// Every edge that takes part in a Hessian alone.
const KINDS: [Kind; 2] = [Kind::Hessian, Kind::XcResponse];

struct Solved {
    scf: ScfResult,
    hessian: Mat<f64>,
    dipole: Mat<f64>,
    ids: Vec<&'static str>,
}

/// Whether J is.
fn fitted(r: &ScfResult) -> bool {
    matches!(r.model.repulsion, Repulsion::Fitted | Repulsion::Seminumerical)
}

/// Solution and Hessian of `request` by these edges; `None` if the accuracy level refuses them.
fn hessian(request: &Request, accuracy: Accuracy, force: &[&str], memory: u64) -> Option<Solved> {
    let route = Route { force, memory, fitting: true, ..Route::at(accuracy) };
    let solved = route.solve_with(request, &[Kind::Scf, Kind::Hessian], Vec::new())?;
    let (ids, mut out) = solved.unwrap_or_else(|e| panic!("{force:?}: {e}"));
    let (Value::Hessian { energy, hessian, dipole, model }, Value::Scf(r)) =
        (out.pop().unwrap().1, out.pop().unwrap().1)
    else {
        panic!("a Hessian and a solution")
    };
    assert!(energy == r.energy && model == r.model && ids.iter().all(|i| !i.starts_with("hf.")), "{ids:?}");
    assert_eq!(ids.iter().any(|i| i.ends_with("hess.df") || i.ends_with("hess.snk")), fitted(&r), "{ids:?}");
    Some(Solved { scf: *r, hessian, dipole, ids })
}

/// Gradient and dipole moment about a fixed point, by an SCF with next to no `residual`, which both follow. It starts from
/// the solution of a molecule next to this one: a grid makes several minima of a degenerate open shell.
fn first(request: &Request, accuracy: Accuracy, force: &[&str], near: &Restart, residual: f64) -> (Vec<f64>, [f64; 3]) {
    let tighten = residual / accuracy.scf_gradient();
    let route = Route { force, memory: 4 << 30, fitting: true, tighten, ..Route::at(accuracy) };
    let mol = &request.molecule;
    let guess = near.guess(mol, &Basis::new(mol, &mol.basis).unwrap(), true).unwrap();
    let known = vec![(Kind::Density, Value::Guess(guess))];
    let on_grid = force[0] == "ks.hybrid.scf.snk";
    // (The Hessian asks for grids that are good enough for derivatives.)
    let wanted: &[Kind] = if on_grid { &[Kind::Scf, Kind::ExchangeGrid, Kind::Hessian] } else { &[Kind::Gradient] };
    let (_, out) = route.solve_with(request, &[wanted, &[Kind::Dipole]].concat(), known).unwrap().unwrap();
    let out: Vec<Value> = out.into_iter().map(|v| v.1).collect();
    let (Some(Value::Property(Property::Dipole { value, origin }, _)), gradient) = (
        out.last(),
        match &out[..] {
            [Value::Gradient { gradient, .. }, _] => gradient.concat(),
            [Value::Scf(r), Value::ExchangeGrid(t), ..] => gradient_on_grid(mol, r, t, accuracy),
            _ => panic!("a gradient"),
        },
    ) else {
        panic!("a dipole")
    };
    let q = f64::from(request.molecule.charge);
    (gradient, [0, 1, 2].map(|k| value[k] + q * origin[k]))
}

/// The gradient of a solution `r` with K on the grids `t`, from its parts.
fn gradient_on_grid(mol: &Molecule, r: &ScfResult, t: &ExchangeGrid, accuracy: Accuracy) -> Vec<f64> {
    let basis = Basis::new(mol, &mol.basis).unwrap();
    let (d, mut w, _) = all_densities(r);
    let occupied: Vec<Mat<f64>> = r.channels().iter().map(|&(c, n)| c.subcols(0, n).to_owned()).collect();
    let screen = DERIV_SCREEN * accuracy.integral_threshold();
    let (of_exchange, of_overlap) = Exchange::new(t, r.model.exact_exchange(), accuracy).gradient(r);
    w += of_overlap;
    let aux = Basis::new(mol, crate::integrals::JKFIT).unwrap();
    let fit = crate::integrals::DfDirect::new(&basis, &aux, accuracy.integral_threshold());
    let of_density = crate::integrals::fit_densities(&fit, &[&d]);
    let coulomb = fit.coulomb_gradient(of_density.col_as_slice(0), &d, mol.natm(), screen);
    let parts = [
        r.xc.as_ref().unwrap().field.gradient(Electrons::Orbitals(&occupied)).unwrap(),
        one_deriv::first_contracted(mol, &basis, &d, &w),
        one_deriv::nuclear_repulsion_gradient(mol).concat(),
        of_solvent(r, &d).unwrap_or_else(|| vec![0.0; 3 * mol.natm()]),
        of_exchange,
        coulomb,
    ];
    (0..3 * mol.natm()).map(|x| parts.iter().map(|p| p[x]).sum()).collect()
}

/// The largest deviation from symmetry and the largest sum over the atoms.
fn invariance(h: &Mat<f64>) -> [f64; 2] {
    let n = h.nrows();
    let sum = |x: usize, k: usize| (k..n).step_by(3).map(|y| h[(x, y)]).sum::<f64>();
    let sums: Vec<f64> = (0..n).flat_map(|x| (0..3).map(move |k| (x, k))).map(|(x, k)| sum(x, k)).collect();
    [(h - h.transpose()).norm_max(), largest(&sums)]
}

/// Largest difference between a Hessian's change of the gradient and that of the gradients of its own route. The
/// gradients follow the residual of the SCF, the Hessian the square of that of the response.
fn slope_tolerance(accuracy: Accuracy) -> f64 {
    match accuracy {
        Accuracy::Screening => 2e-5,
        Accuracy::Chemical => 2e-6,
        Accuracy::Spectroscopic => 1e-6,
    }
}

/// The same for the derivatives of the dipole, which are linear in what the SCF and the response leave (`hf/dipole_derivs.rs`),
/// divided by the curvature of the energy there: as much as the grid may be off by.
fn dipole_tolerance(accuracy: Accuracy) -> f64 {
    functional_hessian_tolerances(accuracy, false)[1]
}

/// What is wrong with the Hessians of `request` on all routes at `accuracy`: compared with four-point differences of
/// gradients and dipoles as all atoms move, each somewhere else.
fn slopes(request: &Request, accuracy: Accuracy, used: &mut BTreeSet<&'static str>) -> Vec<String> {
    // (An SCF with K on grids has K of its last changes from the coarse one, and leaves out what is below a threshold. The
    // Hessian is that of the fine grid, up to 1e-5 off that way for all of exact exchange: issue #71. The noise of both in
    // the gradients is not to be in their slopes: those have one grid and all of K.)
    slopes_within(request, accuracy, used, slope_tolerance(accuracy).max(1e-5))
}

/// The same with this limit for K on grids.
fn slopes_within(
    request: &Request,
    accuracy: Accuracy,
    used: &mut BTreeSet<&'static str>,
    of_grid: f64,
) -> Vec<String> {
    let mut request = request.clone();
    // (The points on a cavity stand still.)
    request.molecule.frame = crate::solvent::orientation::Frame::Fixed;
    let request = &request;
    let n = 3 * request.molecule.natm();
    let step: Vec<f64> = (0..n).map(|i| ((3 * i + 1) as f64).sin()).collect();
    let mut wrong = Vec::new();
    for (route, hessians) in ways(request.functional.unwrap()).into_iter().filter(|w| !no_gradient(w.1[0][0])) {
        let of = |way: &[&'static str; 2]| Some((*way, hessian(request, accuracy, &[route, way].concat(), 4 << 30)?));
        let found: Vec<_> = hessians.iter().filter_map(of).collect();
        let Some((_, s)) = found.first() else { continue };
        let mut near = Restart::default();
        near.learn(&request.molecule, &Basis::new(&request.molecule, &request.molecule.basis).unwrap(), &s.scf);
        // (Points on the cavity appear and vanish over a short way, by a function whose third derivative jumps. What an SCF
        // can reach is limited by the threshold of the integrals.)
        let (in_solvent, residual) = match accuracy {
            Accuracy::Screening => (2.5e-3, 1e-8),
            Accuracy::Chemical => (2.5e-3, 2e-9),
            Accuracy::Spectroscopic => (2.5e-4, if request.solvent.is_none() { 1e-9 } else { 1e-10 }),
        };
        let h = if request.solvent.is_none() { 1e-2 } else { in_solvent };
        let at = |t: f64| {
            let mut moved = request.clone();
            let x = moved.molecule.coords_bohr.as_flattened_mut();
            x.iter_mut().zip(&step).for_each(|(x, s)| *x += t * s);
            first(&moved, accuracy, route, &near, residual)
        };
        let one = SINGLE_GRID.replace(true);
        let [a, b, c, d] = tightly(|| [h, -h, 2.0 * h, -2.0 * h].map(at));
        SINGLE_GRID.set(one);
        let slope =
            |a: &[f64], b: &[f64], c: &[f64], d: &[f64], x: usize| (8.0 * (a[x] - b[x]) - (c[x] - d[x])) / (12.0 * h);
        let along = |m: &Mat<f64>, x: usize| (0..n).map(|y| m[(y, x)] * step[y]).sum::<f64>();
        for (way, s) in &found {
            used.extend(&s.ids);
            let off = |x: usize| (along(&s.hessian, x) - slope(&a.0, &b.0, &c.0, &d.0, x)).abs();
            let off = (0..n).map(off).fold(0.0, f64::max);
            let dipole = |x: usize| (along(&s.dipole, x) - slope(&a.1, &b.1, &c.1, &d.1, x)).abs();
            let dipole = (0..3).map(dipole).fold(0.0, f64::max);
            let [skew, sum] = invariance(&s.hessian);
            let what = format!(
                "{accuracy:?} {} {route:?} {way:?}: off by {off:.1e}, dipole {dipole:.1e}, skew {skew:.0e}, sums {sum:.0e}",
                request.molecule.reference.name(Theory::KohnSham)
            );
            println!("RESULT {what}");
            let on_grid = way[0] == "ks.hybrid.hess.snk";
            let limit = if on_grid { of_grid } else { slope_tolerance(accuracy) };
            if off > limit || dipole > dipole_tolerance(accuracy) || skew > 1e-9 || sum > 0.1 * limit {
                wrong.push(what);
            }
        }
    }
    wrong
}

/// The Hessian of every route is the slope of its own gradient.
#[test]
fn hessians_are_the_slopes_of_the_gradients() {
    let mut used = BTreeSet::new();
    let mut wrong = slopes(&request("rks", "\"pbe\"", "-1 1", HYDROXYL), Accuracy::Chemical, &mut used);
    wrong.extend(slopes(&request("uks", "\"svwn\"", "1 3", HYDROXYL), Accuracy::Screening, &mut used));
    wrong.extend(slopes(&request("roks", "\"pbe\"", "1 3", HYDROXYL), Accuracy::Spectroscopic, &mut used));
    assert_eq!(wrong, Vec::<String>::new());
    assert_eq!(unused(&routes_with(functional("pbe"), &KINDS), &used, &[]), Vec::<String>::new());
}

/// The same with a share of exact exchange.
#[test]
fn hessians_of_hybrids_are_the_slopes_of_the_gradients() {
    let mut used = BTreeSet::new();
    let mut wrong = slopes(&request("rks", "\"pbe0\"", "-1 1", HYDROXYL), Accuracy::Chemical, &mut used);
    wrong.extend(slopes(&request("uks", "\"pbe0\"", "1 3", HYDROXYL), Accuracy::Screening, &mut used));
    wrong.extend(slopes(&request("roks", "\"pbe0\"", "1 3", HYDROXYL), Accuracy::Spectroscopic, &mut used));
    // (Not the hydroxyl radical, whose hole turns against a curvature of 4e-6 there: what only that adds is left out.)
    wrong.extend(slopes(&in_water(request("uks", "\"pbe0\"", "1 2", WATER)), Accuracy::Chemical, &mut used));
    assert_eq!(wrong, Vec::<String>::new());
    let edges = routes_with(functional("pbe0"), &KINDS).into_iter().filter(|e| !no_gradient(e)).collect::<Vec<_>>();
    assert_eq!(unused(&edges, &used, &[]), Vec::<String>::new());
}

/// The derivatives of K on a grid are complete: all of it, on one grid and with next to nothing left out, has the slopes of
/// its gradients as exactly as other routes (issue #71).
#[test]
fn hessians_of_exchange_on_one_grid_are_the_slopes_of_the_gradients() {
    SINGLE_GRID.set(true);
    TIGHT.set(true);
    let request = request("rks", "{ hf = 1.0 }", "-1 1", HYDROXYL);
    let wrong = slopes_within(&request, Accuracy::Chemical, &mut BTreeSet::new(), slope_tolerance(Accuracy::Chemical));
    SINGLE_GRID.set(false);
    TIGHT.set(false);
    assert_eq!(wrong, Vec::<String>::new());
}

/// With the kernel of the coarse grid on the way, Hessians and derivatives of the dipole are those of the fine one, by every
/// solver and for all kinds of shells.
#[test]
fn the_coarse_grid_answers_for_the_fine_one() {
    let pure: [[&str; 3]; 2] = [["ks.scf", "ks.j.df", "ks.hess.df"], ["ks.scf", "ks.j.exact", "ks.hess.exact"]];
    let hybrid: [[&str; 3]; 3] = [
        ["ks.hybrid.scf", "ks.hybrid.jk.direct", "ks.hybrid.hess.exact"],
        ["ks.hybrid.scf", "ks.hybrid.jk.df", "ks.hybrid.hess.df"],
        ["ks.hybrid.scf.snk", "ks.j.df", "ks.hybrid.hess.snk"],
    ];
    let cases = [
        (request("rks", "\"pbe\"", "0 1", WATER), &pure[..], Accuracy::Chemical),
        (request("uks", "\"svwn\"", "1 2", WATER), &pure[..1], Accuracy::Screening),
        (request("roks", "\"pbe\"", "1 3", HYDROXYL), &pure[1..], Accuracy::Spectroscopic),
        (request("rks", "\"pbe0\"", "0 1", WATER), &hybrid[1..], Accuracy::Chemical),
        (request("uks", "\"pbe0\"", "1 2", WATER), &hybrid[..1], Accuracy::Spectroscopic),
    ];
    let mut wrong = Vec::new();
    for (request, routes, accuracy) in cases {
        for (route, answers) in routes.iter().flat_map(|r| [ANSWERS[0], ANSWERS[1]].map(|a| (r, a))) {
            let of = |answers: &str| {
                let force = [&route[..], &["ks.grid.coarse", answers]].concat();
                hessian(&request, accuracy, &force, 4 << 30).expect("a route")
            };
            let (fine, coarse) = (of(answers), of(&format!("{answers}.coarse")));
            let off = (&fine.hessian - &coarse.hessian).norm_max();
            let dipole = (&fine.dipole - &coarse.dipole).norm_max();
            let what = format!(
                "{} {accuracy:?} {route:?} {answers}: off by {off:.1e}, dipole {dipole:.1e}",
                request.molecule.reference.name(Theory::KohnSham)
            );
            println!("RESULT {what}");
            if off > 0.1 * slope_tolerance(accuracy) || dipole > 0.1 * dipole_tolerance(accuracy) {
                wrong.push(what);
            }
        }
    }
    assert_eq!(wrong, Vec::<String>::new());
}

/// Exact exchange alone has the Hessians of Hartree-Fock.
#[test]
fn exact_exchange_alone_has_the_hessian_of_hartree_fock() {
    for (method, theirs, state) in [("rks", "rhf", "0 1"), ("uks", "uhf", "1 2"), ("roks", "rohf", "1 2")] {
        let ks = request(method, "{ hf = 1.0 }", state, WATER);
        let hf = crate::input::parse(&crate::input::text_of(&format!("{theirs}/6-31g"), state, WATER)).unwrap();
        for (route, hessians) in ways(ks.functional.unwrap()) {
            let fitted = hessians[0][0] != "ks.hybrid.hess.exact";
            let theirs =
                if fitted { ["hf.jk.df", "hf.hess.df.block"] } else { ["hf.jk.direct", "hf.hess.exact.block"] };
            let of = Route { force: &theirs, fitting: true, ..Route::at(Accuracy::Chemical) };
            let Value::Hessian { hessian: theirs, dipole, .. } = of.solve(&hf, Kind::Hessian).unwrap().unwrap().value
            else {
                unreachable!()
            };
            for way in hessians {
                let force = [route, &way].concat();
                let Some(s) = hessian(&ks, Accuracy::Chemical, &force, 4 << 30) else { continue };
                let off = [(&s.hessian - &theirs).norm_max(), (&s.dipole - &dipole).norm_max()];
                println!("RESULT {method} {force:?}: {off:?}");
                // (K on a grid has an error of its own.)
                let of_grid = functional_hessian_tolerances(Accuracy::Chemical, true);
                let exact = [slope_tolerance(Accuracy::Chemical), dipole_tolerance(Accuracy::Chemical)];
                let limits = if way[0] == "ks.hybrid.hess.snk" { [of_grid[0], of_grid[1]] } else { exact };
                assert!(off[0] < limits[0] && off[1] < limits[1], "{method} {force:?}: {off:?}");
            }
        }
    }
}

/// One case and level at a time: `ARGO_KS_HESSIAN=method:functional:state:solvent:level:atoms`.
#[test]
#[ignore = "of one's choice"]
fn slopes_of_a_case() {
    let what = std::env::var("ARGO_KS_HESSIAN").unwrap();
    let [method, functional, state, solvent, level, atoms] = what.split(':').collect::<Vec<_>>()[..] else { panic!() };
    let functional = if functional.contains('{') { functional.into() } else { format!("\"{functional}\"") };
    let r = request(method, &functional, state, &atoms.replace(';', "\n"));
    let r = Request { solvent: crate::solvent::named(solvent), ..r };
    let wrong = slopes(&r, LEVELS[level.parse::<usize>().unwrap()], &mut BTreeSet::new());
    assert_eq!(wrong, Vec::<String>::new());
}

/// So it is for every reference and functional at every accuracy, for heavier elements, and in a solvent.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn hessians_are_the_slopes_of_the_gradients_everywhere() {
    let (fluoride, oxygen) = ("F 0 0 0\nH 0.2 0.5 0.75\n", "O 0 0 0\nO 0.3 0.6 1.0\n");
    let (chloride, bromide) = ("Cl 0 0 0\nH 0.3 0.7 1.0\n", "Br 0 0 0\nH 0.3 0.7 1.2\n");
    let (mut used, mut wrong) = (BTreeSet::new(), Vec::new());
    for name in ["\"svwn\"", "\"pbe\"", "\"pbe0\""] {
        let cases = [
            request("rks", name, "0 1", WATER),
            request("rks", name, "0 1", fluoride),
            request("rks", name, "0 1", chloride),
            request("rks", name, "0 1", bromide),
            request("uks", name, "0 3", oxygen),
            request("roks", name, "0 3", oxygen),
            request("uks", name, "1 2", WATER),
            request("roks", name, "1 2", WATER),
            in_water(request("rks", name, "0 1", WATER)),
            in_water(request("uks", name, "1 2", WATER)),
            in_water(request("roks", name, "1 2", WATER)),
        ];
        for case in cases {
            println!("RESULT {name} {:?} in {:?}", case.molecule.symbols, case.solvent.map(|s| s.name));
            LEVELS.iter().for_each(|&a| wrong.extend(slopes(&case, a, &mut used)));
        }
    }
    assert_eq!(wrong, Vec::<String>::new());
    assert_eq!(unused(&routes_with(functional("pbe"), &KINDS), &used, &[]), Vec::<String>::new());
}

/// Every edge gives the answers of the functional that its kernel has over density matrices, whether that is kept or
/// evaluated in every pass, and however many changes a pass takes.
#[test]
fn every_edge_of_the_response_gives_the_same_answers() {
    let request = request("uks", "\"pbe\"", "1 2", WATER);
    let mol = &request.molecule;
    let basis = Basis::new(mol, "6-31g").unwrap();
    let c = crate::integrals::independent(&crate::integrals::overlap(&basis));
    let edges = crate::edges(Theory::KohnSham);
    for (name, columns) in [("svwn", vec![5]), ("pbe", vec![5]), ("svwn", vec![5, 4]), ("pbe", vec![5, 4])] {
        let f = functional(name);
        let orbitals: Vec<_> = columns.iter().map(|&n| c.subcols(0, n).to_owned()).collect();
        let electrons = Electrons::Orbitals(&orbitals);
        let x = |k: usize, n: usize| Mat::from_fn(basis.nbf, n, |i, j| ((i + 5 * j + 3 * k) as f64).sin());
        let xs: Vec<Vec<Mat<f64>>> = (0..4).map(|k| columns.iter().map(|&n| x(k, n)).collect()).collect();
        let matrix = |x: &Mat<f64>, c: &Mat<f64>| x * c.transpose() + c * x.transpose();
        let changes: Vec<Vec<Mat<f64>>> =
            xs.iter().map(|x| x.iter().zip(&orbitals).map(|(x, c)| matrix(x, c)).collect()).collect();
        let mut points = Points::new(mol, &basis, Accuracy::Chemical);
        points.coarse = Some(std::sync::Arc::new(Points::new(mol, &basis, Accuracy::Chemical)));
        let points = std::sync::Arc::new(points);
        let kernel = Response::new(&points, f, electrons, Change::Density, true);
        let expected = kernel.of_matrices(&changes, 1 << 30);
        for id in routes_of(Theory::KohnSham, &[Kind::XcResponse]) {
            let mut before = None;
            for memory in [1 << 30, 3 << 20] {
                let keep = super::xc::kept(points.grid.points as f64, columns.len(), f, memory);
                assert!(before != Some(keep), "{memory}: one of them keeps the kernel");
                before = Some(keep);
                let given = || {
                    vec![
                        (Kind::Molecule, Value::Molecule(mol.clone())),
                        (Kind::Basis, Value::Basis(basis.clone())),
                        (Kind::XcGrid, Value::XcGrid(points.clone())),
                        (Kind::Functional, Value::Functional(f)),
                        (Kind::Electrons, Value::Electrons(electrons.into())),
                    ]
                };
                let steering = Steering { force: vec![id.into()], ..Default::default() };
                let planner = Planner::new(&edges, Accuracy::Chemical, memory, &steering).unwrap();
                let shapes: Vec<_> = given().iter().map(|(k, v)| (*k, v.shape())).collect();
                let plan = planner.solve(&shapes, &[Kind::XcResponse]).unwrap();
                let Value::XcResponse(k) = planner.execute(&plan, given()).unwrap().remove(0).1 else { panic!() };
                for (v, w) in k.of_orbitals(&orbitals, &xs).iter().zip(&expected) {
                    for ((v, w), c) in v.iter().zip(w).zip(&orbitals) {
                        let off = (v - w * c).norm_max() / w.norm_max();
                        assert!(off < 1e-7, "{id}, {name}, {columns:?}, kept {keep}: {off:e}");
                    }
                }
            }
        }
    }
}

/// The derivatives of fitted J are the same in passes of any size.
#[test]
fn derivatives_of_fitted_coulomb_do_not_depend_on_the_passes() {
    let mol = request("rks", "\"pbe\"", "0 1", WATER).molecule;
    let [basis, aux] = ["6-31g", crate::integrals::JKFIT].map(|b| Basis::new(&mol, b).unwrap());
    let fit = crate::integrals::DfDirect::new(&basis, &aux, 1e-12);
    let d = Mat::from_fn(basis.nbf, basis.nbf, |i, j| if i == j { 0.8 } else { 0.1 / (1.0 + i.abs_diff(j) as f64) });
    let of = |together: usize| {
        let mut js = vec![Mat::<f64>::zeros(basis.nbf, basis.nbf); 9];
        let mut add = |x: usize, j: &Mat<f64>| js[x] += j;
        let h = super::fitted_second::second_derivatives(&fit, &d, 3, 1e-12, together, &mut add);
        (h, js)
    };
    let (h, js) = of(9);
    for together in [1, 4] {
        let (g, ks) = of(together);
        assert!((&h - &g).norm_max() < 1e-11);
        assert!(js.iter().zip(&ks).all(|(j, k)| (j - k).norm_max() < 1e-11), "{together}");
    }
}

/// What is wrong with the Hessians of `case` by all routes at the accuracy levels `levels`, and with the frequencies and
/// intensities made of them.
fn compare(case: &Case, levels: &[Accuracy], used: &mut BTreeSet<&'static str>) -> Vec<String> {
    let request = case.request();
    let mol = &request.molecule;
    let n = 3 * mol.natm();
    let of = |name: String| case.value(&name, "pyscf");
    let reference = [
        Mat::from_fn(n, n, |x, y| of(format!("hessian_{}_{}", x.min(y), x.max(y)))),
        Mat::from_fn(n, 3, |x, k| of(format!("dipole_derivative_{x}_{k}"))),
    ];
    let spectrum = |[h, d]: &[Mat<f64>; 2]| infrared(&vibrations(mol, h), d);
    let mut wrong = Vec::new();
    for &accuracy in levels {
        // (The surface of the solvent has the points of the reference at the level with the most only. With fewer the first
        // route is the reference of the others.)
        let same_surface = request.solvent.is_none() || accuracy == Accuracy::Spectroscopic;
        let mut expected = same_surface.then(|| reference.clone());
        let ways = ways(request.functional.unwrap());
        for force in ways.iter().flat_map(|(route, hessians)| hessians.iter().map(|h| [*route, h].concat())) {
            let Some(s) = hessian(&request, accuracy, &force, 4 << 30) else { continue };
            used.extend(s.ids);
            let found = [s.hessian, s.dipole];
            let expected = expected.get_or_insert_with(|| found.clone());
            let off = [0, 1].map(|k| (&found[k] - &expected[k]).norm_max());
            let (a, b) = (spectrum(&found), spectrum(expected));
            let most = |a: &[f64], b: &[f64]| largest(&a.iter().zip(b).map(|(a, b)| a - b).collect::<Vec<_>>());
            let off = [off[0], off[1], most(&a.wavenumbers, &b.wavenumbers), most(&a.intensities, &b.intensities)];
            let limits = functional_hessian_tolerances(accuracy, fitted(&s.scf));
            let shown = off.map(|o| format!("{o:.1e}")).join(" ");
            let line = format!("{} {accuracy:?} {force:?}: {shown} (limits {limits:?})", case.name);
            println!("RESULT {line}");
            if off.iter().zip(limits).any(|(o, l)| *o > l) {
                wrong.push(line);
            }
        }
    }
    wrong
}

/// Cases of `tests/ks` with a Hessian.
fn cases() -> Vec<Case> {
    load("ks").into_iter().filter(|c| c.values.contains_key("hessian_0_0")).collect()
}

/// Small enough for every run of the tests.
#[test]
fn hessians_match_pyscf() {
    let mut used = BTreeSet::new();
    let small = [
        "hydrogen-fluoride-def2-svp-pbe-rks",
        "oxygen-triplet-cc-pvdz-pbe-uks",
        "hydrogen-fluoride-def2-svp-pbe0-rks",
        "oxygen-triplet-cc-pvdz-pbe0-roks",
    ];
    let cases: Vec<Case> = cases().into_iter().filter(|c| small.contains(&c.name.as_str())).collect();
    assert_eq!(cases.len(), small.len());
    let wrong: Vec<String> = cases.iter().flat_map(|c| compare(c, &[Accuracy::Chemical], &mut used)).collect();
    assert_eq!(wrong, Vec::<String>::new());
    assert_eq!(unused(&routes_with(functional("pbe"), &KINDS), &used, &[]), Vec::<String>::new());
    assert_eq!(unused(&routes_with(functional("pbe0"), &KINDS), &used, &[]), Vec::<String>::new());
}

/// All cases at every accuracy. `ARGO_KS_CASES`: those whose names have one of these words.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn hessians_match_pyscf_everywhere() {
    let words = std::env::var("ARGO_KS_CASES").unwrap_or_default();
    let mut wrong = Vec::new();
    for case in cases().iter().filter(|c| words.is_empty() || words.split(',').any(|w| c.name.contains(w))) {
        wrong.extend(compare(case, &LEVELS, &mut BTreeSet::new()));
    }
    assert_eq!(wrong, Vec::<String>::new());
}

/// UKS and RKS of a closed shell are the same.
#[test]
fn a_closed_shell_has_the_same_hessian_without_restrictions() {
    let of = |method| hessian(&request(method, "\"pbe\"", "0 1", WATER), Accuracy::Chemical, &["ks.j.exact"], 4 << 30);
    let [open, shared, closed] = ["uks", "roks", "rks"].map(|m| of(m).unwrap().hessian);
    for h in [open, shared] {
        let off = (h - &closed).norm_max();
        assert!(off < 5e-6, "{off:e}");
    }
}

/// The plan for the Hessian of `request`.
fn planned(request: &Request, accuracy: Accuracy, cores: usize, memory: u64, force: &[&str]) -> Result<Plan, String> {
    let edges = crate::edges(request.theory());
    let steering = Steering { force: force.iter().map(|s| s.to_string()).collect(), ..Default::default() };
    let planner = Planner::new(&edges, accuracy, memory, &steering).unwrap().with_cores(cores);
    let mut given = request.given().unwrap();
    if !given.iter().any(|(k, _)| *k == Kind::AuxBasis) {
        given.push((Kind::AuxBasis, Value::Basis(Basis::new(&request.molecule, crate::integrals::JKFIT).unwrap())));
    }
    let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
    planner.solve(&shapes, &[Kind::Hessian]).map_err(|e| e.to_string())
}

/// Every algorithm is the best one somewhere, and none of the other theory takes part.
#[test]
fn every_hessian_algorithm_is_chosen_somewhere() {
    let mut chosen = BTreeSet::new();
    for path in ["water/water-sto-3g", "water/water-cc-pvqz", "acenes/naphthalene-cc-pvtz", "alkanes/icosane-cc-pvdz"] {
        for name in ["svwn", "pbe", "pbe0"] {
            for accuracy in LEVELS {
                for cores in [1, 16] {
                    let ids = planned(&large(path, Some(name)), accuracy, cores, 47 << 30, &[]).unwrap().ids();
                    let of: Vec<_> = ids
                        .iter()
                        .filter(|i| i.contains(".hess.") || i.contains("response") || i.contains(".j"))
                        .collect();
                    println!("RESULT {path} {name} {accuracy:?} {cores}: {of:?}");
                    assert!(ids.iter().all(|i| !i.starts_with("hf.")), "{ids:?}");
                    assert!(
                        accuracy != Accuracy::Spectroscopic
                            || !ids.iter().any(|i| i.contains("hess.df") || i.contains("snk")),
                        "{ids:?}"
                    );
                    chosen.extend(ids);
                }
            }
        }
        let ids = planned(&large(path, None), Accuracy::Chemical, 4, 47 << 30, &[]).unwrap().ids();
        assert!(ids.iter().all(|i| !i.starts_with("ks.")), "{ids:?}");
    }
    // (The coarse grid answers for every functional that has something to answer: these are for those without components.)
    chosen.extend([ANSWERS[0], ANSWERS[1]]);
    let ids = routes_of(Theory::KohnSham, &KINDS);
    assert_eq!(ids.into_iter().filter(|i| !chosen.contains(i)).collect::<Vec<_>>(), Vec::<&str>::new());
}

/// Nothing is counted for exact exchange, and the solvent's part is. There are no Hessians with fitted J where no error of
/// a fit is allowed.
#[test]
fn estimates_of_hessians_are_those_of_coulomb_alone() {
    let step = |request: &Request, force: &[&str]| {
        let plan = planned(request, Accuracy::Chemical, 1, 16 << 30, force).unwrap();
        plan.steps.into_iter().find(|s| s.kind == Kind::Hessian).unwrap().estimate
    };
    let of = |name| large("alkanes/hexane-cc-pvdz", name);
    let gas = of(Some("svwn"));
    let hf = step(&of(None), &["hf.hess.df.block"]);
    assert!(step(&gas, &["ks.hess.df"]).memory_bytes < hf.memory_bytes);
    for id in routes_with(functional("pbe"), &[Kind::Hessian]) {
        let (gas, wet) = (step(&gas, &[id]), step(&in_water(gas.clone()), &[id]));
        assert!(wet.time_s > gas.time_s && wet.memory_bytes >= gas.memory_bytes, "{id}: {gas:?} {wet:?}");
    }
    assert!(planned(&gas, Accuracy::Spectroscopic, 1, 16 << 30, &["ks.hess.df"]).is_err());
    // Hybrids have edges of their own, with the functional next to J and K.
    let hybrid = Request { functional: Some(functional("pbe0")), ..gas };
    assert!(planned(&hybrid, Accuracy::Chemical, 1, 16 << 30, &["ks.hess.exact"]).is_err());
    for id in routes_with(functional("pbe0"), &[Kind::Hessian]) {
        let (cost, wet) = (step(&hybrid, &[id]), step(&in_water(hybrid.clone()), &[id]));
        let theirs = step(&of(None), &[&(id.replace("ks.hybrid", "hf") + ".block")]);
        println!("RESULT {id} {cost:?}, Hartree-Fock {theirs:?}");
        assert!(cost.time_s > theirs.time_s && wet.time_s > cost.time_s, "{id}: {cost:?} {wet:?} {theirs:?}");
        let refuses = planned(&hybrid, Accuracy::Spectroscopic, 1, 16 << 30, &[id]).is_err();
        assert_eq!(refuses, id != "ks.hybrid.hess.exact", "{id}");
    }
}
