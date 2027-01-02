//! SCF solutions in a solvent, on every route of the planner: energies against PySCF, agreement of the routes,
//! stationary solutions, unstable ones left, and estimates that count the solvent.

use std::collections::{BTreeMap, BTreeSet};

use faer::Mat;

use super::determinant::{Determinant, Known, Surroundings};
use super::orbitals::{Orbitals, axpy, largest, scaled};
use super::routes::{Route, unused};
use super::second_order::{self, Integrals};
use super::{ScfResult, exact_jk};
use crate::input::{Request, request_of};
use crate::planner::{
    Accuracy, Edge, Eri, FieldExtent, Kept, Kind, Model, PlanCtx, Planner, RunCtx, Shape, Steering, Value,
};
use crate::prop::Property;

pub(super) fn wet(method: &str, state: &str, atoms: &str, solvent: &str) -> Request {
    Request { solvent: crate::solvent::named(solvent), ..request_of(method, state, atoms) }
}

/// Every edge that makes J and K, an SCF solution or a reaction field.
fn routes() -> Vec<&'static str> {
    let kinds = [Kind::Jk, Kind::Scf, Kind::ReactionField];
    crate::edges(crate::input::Theory::HartreeFock)
        .iter()
        .filter(|e| kinds.contains(&e.output()))
        .map(|e| e.id())
        .collect()
}

fn solve(request: &Request, accuracy: Accuracy, id: &str) -> Option<ScfResult> {
    let force = [id];
    let route = Route { force: &force, fitting: true, memory: 4 << 30, ..Route::at(accuracy) };
    let Value::Scf(r) = route.solve(request, Kind::Scf)?.unwrap_or_else(|e| panic!("{id}: {e}")).value else {
        unreachable!()
    };
    Some(*r)
}

/// Total energies in a solvent against PySCF: neutral and charged, RHF, UHF and ROHF, polar and nonpolar solvents.
#[test]
fn energies_match_pyscf() {
    let mut wrong = Vec::new();
    for case in crate::reference::load("solvent") {
        let (r, _) = Route::at(Accuracy::Spectroscopic).scf(&case.request());
        let expected = case.value("energy_in_solvent", "pyscf");
        let s = r.solvent.as_ref().expect("a solvent");
        println!("RESULT {}: {:.10}, {:+.1e}", case.name, r.energy, r.energy - expected);
        if (r.energy - expected).abs() > crate::reference::tolerance("energy_in_solvent", expected) {
            wrong.push(format!("{}: {:.10}, not {expected:.10}", case.name, r.energy));
        }
        assert!((r.e_one + r.e_two + r.enuc + s.electrostatic + s.field.cds - r.energy).abs() < 1e-10);
        assert!((s.field.cds - case.value("cds", "pyscf")).abs() < 1e-12);
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Orbital energies and every property of the density, against PySCF. (Hessians: `hess_solvent_tests.rs`.)
#[test]
fn one_electron_properties_match_pyscf() {
    assert!(compare_properties(|kind| !POLARIZABILITIES.contains(&kind) && kind != Kind::Hessian) > 100);
}

/// Static polarizabilities against finite differences of PySCF's dipoles in a field, with a solvent that adapts to it.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn polarizabilities_match_pyscf() {
    assert_eq!(compare_properties(|kind| POLARIZABILITIES.contains(&kind)), 5 * (9 + 18));
}

const POLARIZABILITIES: [Kind; 2] = [Kind::Polarizability, Kind::Hyperpolarizability];

/// How many numbers of the kinds that are `wanted` were compared with PySCF.
fn compare_properties(wanted: impl Fn(Kind) -> bool) -> usize {
    let mut compared = 0;
    for case in crate::reference::load("solvent") {
        let request = case.request();
        let mut check = |name: String, value: f64| {
            let expected = case.value(&name, "pyscf");
            let off = (value - expected).abs();
            if name.contains("polarizability") {
                println!("RESULT {} {name}: {value:.7} {off:.1e}", case.name);
            }
            let allowed = match name.starts_with("hyperpolarizability") {
                // (The references have second differences: errors of 1e-9 in dipoles over the square of a step of 1e-3.)
                true => 2e-3,
                false => crate::reference::tolerance(&name, expected),
            };
            assert!(off < allowed, "{} {name}: {value} {expected}", case.name);
            compared += 1;
        };
        for kind in request.targets().into_iter().filter(|k| wanted(*k)) {
            match Route::at(Accuracy::Spectroscopic).solve(&request, kind).expect("a plan").unwrap().value {
                Value::Scf(r) if case.values.contains_key("homo_alpha") => {
                    let mut spins = vec![("alpha", &r.mo_energy, r.nalpha)];
                    spins.extend(r.beta.as_ref().map(|b| ("beta", &b.0, r.nbeta)));
                    for (spin, e, n) in spins {
                        check(format!("homo_{spin}"), e[n - 1]);
                        check(format!("lumo_{spin}"), e[n]);
                    }
                }
                // (Gradients: see below.)
                Value::Scf(_) | Value::Gradient { .. } => {}
                Value::Property(p, _) => {
                    for (name, v) in crate::prop::tests::numbers(kind, &p) {
                        v.iter().enumerate().for_each(|(i, v)| check(format!("{name}_{i}"), *v));
                    }
                }
                _ => unreachable!(),
            }
        }
    }
    compared
}

/// The largest element of the energy's gradient with respect to rotations, with the Fock matrix from four-index
/// integrals.
fn gradient(request: &Request, r: &ScfResult) -> f64 {
    let basis = crate::integrals::Basis::new(&request.molecule, &request.basis).unwrap();
    let Value::Mat(h) = Route::at(Accuracy::Spectroscopic).solve(request, Kind::Hcore).unwrap().unwrap().value else {
        unreachable!()
    };
    let field = &r.solvent.as_ref().unwrap().field;
    let around = Surroundings::new(&h, Some(field), None);
    let nocc: Vec<usize> = r.channels().iter().map(|c| c.1).collect();
    let det = Determinant::new(&request.molecule, &around, &nocc);
    let jk = det.build(&r.densities(), |d| Ok(d.iter().map(|d| whole(exact_jk(&basis, d))).collect())).unwrap();
    let known = Known { d: r.densities(), jk, xc: None, exact: None };
    largest(&Orbitals::new(sets(r), &nocc, &det.focks(&known)).gradient())
}

fn whole((j, k): (Mat<f64>, Mat<f64>)) -> super::determinant::Jk {
    (j, Some(k))
}

fn sets(r: &ScfResult) -> Vec<&Mat<f64>> {
    [&r.mo_coeff].into_iter().chain(r.beta.as_ref().map(|b| &b.1)).collect()
}

/// Compares products of the orbital Hessian, by every way there is with the integrals it gets, with differences of
/// the gradient between rotated orbitals. The result is a dummy.
pub(super) struct Products;

const PRODUCTS: &[Kind] = &[Kind::Molecule, Kind::Hcore, Kind::Eri, Kind::Scf];

impl Edge for Products {
    fn id(&self) -> &'static str {
        "test.products"
    }

    fn inputs(&self) -> &'static [Kind] {
        PRODUCTS
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        Some(PRODUCTS)
    }

    fn output(&self) -> Kind {
        Kind::Dipole
    }

    fn inner(&self) -> &'static [Kind] {
        &[Kind::Jk]
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(crate::planner::Estimate, Shape)> {
        let Shape::Scf { nbf, nocc, .. } = *inputs[3] else { return None };
        let density = Shape::Density { nbf, nocc, rank: nocc, scf_iterations: 1 };
        let jk = ctx.subplan(Kind::Jk, &[(Kind::Eri, inputs[2].clone()), (Kind::Density, density)], 1)?;
        Some((jk, Shape::Mat { n: 1 }))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, h, eri, Value::Scf(r)] = inputs else { unreachable!() };
        let mut jk = super::determinant::each(|ctx, d| {
            let v = ctx.run_sub(Kind::Jk, &[(Kind::Eri, eri), (Kind::Density, &Value::Mat(d.clone()))])?;
            Ok((v.jk().0.clone(), Some(v.jk().1.clone())))
        });
        // (The functional is that of `functional_tests.rs`.)
        let toy = r.xc.as_ref().map(|xc| super::functional_tests::Toy::of(mol.molecule(), xc.field.functional()));
        let build = |_: &mut RunCtx, e: crate::xc::matrices::Electrons| Ok(toy.as_ref().unwrap().evaluate(e));
        let xc = r.xc.as_ref().map(|xc| crate::ks::KohnSham { field: &xc.field, build: &build, coarse: None });
        let around = Surroundings::new(h.mat(), r.solvent.as_ref().map(|s| &s.field), xc);
        let nocc: Vec<usize> = r.channels().iter().map(|c| c.1).collect();
        let det = Determinant::new(mol.molecule(), &around, &nocc);
        let o = Orbitals::of(r)?;
        let kappa = o.rotation(|s, p, q| ((s * 5 + p * 7 + q * 13) as f64 * 0.37).sin());
        let cs: Vec<Mat<f64>> = sets(r).into_iter().cloned().collect();
        const STEP: f64 = 1e-4;
        let mut at = |t: f64| -> Result<Vec<Mat<f64>>, String> {
            let (cs, _) = det.step(&cs, &scaled(&kappa, t));
            let d = det.densities(&cs);
            let jk = det.build(&d, |d| jk(ctx, d))?;
            let xc = det.functional(ctx, Some(&cs), &d)?;
            let f = det.focks(&Known { d, jk, xc, exact: None });
            Ok(Orbitals::new(cs.iter().collect(), &nocc, &f).gradient())
        };
        let expected = scaled(&axpy(&at(STEP)?, -1.0, &at(-STEP)?), 0.5 / STEP);
        let ways = match eri {
            Value::Eri(Eri::Df(t)) => {
                let kept = [Kept::Whole, Kept::Blocks, Kept::Nothing];
                kept.map(|kept| Integrals::Fitted { t, kept }).into_iter().chain([Integrals::FittedDirect]).collect()
            }
            _ => vec![Integrals::Exact],
        };
        for (i, ints) in ways.into_iter().enumerate() {
            let product = second_order::product(ctx, &o, &kappa, ints, &mut jk)?;
            let off = largest(&axpy(&product, -1.0, &expected));
            println!("RESULT {:?} way {i}: {off:.1e} of {:.1e}", r.reference, largest(&expected));
            // (Integrals in the orbitals' basis are in single precision.)
            if off > 1e-6 * largest(&expected) {
                return Err(format!("{:?} way {i}: {off:e}", r.reference));
            }
        }
        Ok(Value::Mat(Mat::zeros(1, 1)))
    }
}

/// Stability analysis and second-order steps know how the solvent follows the orbitals, also where they make their
/// products from kept fitted integrals.
#[test]
fn products_of_the_orbital_hessian_contain_the_solvent() {
    let mut edges = crate::edges(crate::input::Theory::HartreeFock);
    edges.push(Box::new(Products));
    for (method, state) in [("rhf/6-31g", "0 1"), ("uhf/6-31g", "1 2"), ("rohf/6-31g", "1 2")] {
        let request = wet(method, state, WATER, "water");
        let given = || {
            let aux = crate::integrals::Basis::new(&request.molecule, crate::integrals::JKFIT).unwrap();
            let mut given = request.given().unwrap();
            given.retain(|(k, _)| *k != Kind::AuxBasis);
            given.push((Kind::AuxBasis, Value::Basis(aux)));
            given
        };
        let shapes: Vec<_> = given().iter().map(|(k, v)| (*k, v.shape())).collect();
        for (jk, accuracy) in [("hf.jk.df", Accuracy::Chemical), ("hf.jk.s8", Accuracy::Spectroscopic)] {
            let steering =
                Steering { force: vec!["test.products".into(), "hf.scf".into(), jk.into()], ..Default::default() };
            let planner = Planner::new(&edges, accuracy, 4 << 30, &steering).unwrap();
            let plan = planner.solve(&shapes, &[Kind::Dipole]).unwrap();
            planner.execute(&plan, given()).unwrap();
        }
    }
}

pub(super) const WATER: &str = "O 0 0.02 0.1173\nH 0 0.7572 -0.4692\nH 0.1 -0.7572 -0.4692\n";

/// Every way to make J and K, the solution and the reaction field gives the same energy for each reference, within its
/// accuracy; where the integrals are exact the solution is stationary in the solvent.
#[test]
fn all_routes_agree_and_end_at_stationary_solutions() {
    for (method, state, solvent) in
        [("rhf/6-31g", "0 1", "water"), ("uhf/6-31g", "1 2", "water"), ("rohf/6-31g", "1 2", "n-hexane")]
    {
        let request = wet(method, state, WATER, solvent);
        for (accuracy, allowed) in [(Accuracy::Spectroscopic, 1e-9), (Accuracy::Chemical, 2e-8)] {
            let first = solve(&request, accuracy, "hf.jk.direct").unwrap();
            let mut used = 0;
            for id in routes() {
                let Some(r) = solve(&request, accuracy, id) else { continue };
                used += 1;
                // Fitting and grids change the energy, but hardly that of the solvent.
                let allowed = if r.model == Model::HF_EXACT { allowed } else { 1.5e-4 };
                let off = r.energy - first.energy;
                let solvent = |r: &ScfResult| r.solvent.as_ref().unwrap().electrostatic;
                let slope = if r.model == Model::HF_EXACT { gradient(&request, &r) } else { 0.0 };
                println!(
                    "RESULT {method} {accuracy:?} {id}: {off:+.1e}, solvent {:+.1e}, gradient {slope:.1e}",
                    solvent(&r) - solvent(&first)
                );
                assert!(off.abs() < allowed, "{method} {accuracy:?} {id}: {off:e}");
                assert!((solvent(&r) - solvent(&first)).abs() < 2e-5, "{method} {accuracy:?} {id}");
                let limit = 2.0 * accuracy.scf_gradient() * if method.starts_with("rhf") { 1.0 } else { 2.0 };
                assert!(slope < limit, "{method} {accuracy:?} {id}: gradient {slope:e}");
            }
            assert!(used >= if accuracy == Accuracy::Chemical { 10 } else { 7 }, "{method} {accuracy:?}: {used}");
        }
    }
}

/// Stretched N₂ (Å) in water, by a route, with DIIS declared stalled at an iteration (0: never).
fn stretched(length: f64, stall: usize, id: &str) -> Option<ScfResult> {
    let request = wet("rhf/6-31g", "0 1", &format!("N 0 0 0\nN 0 0 {length}"), "water");
    let enuc = request.molecule.nuclear_repulsion();
    let (found, unconverged) = second_order::tests::with_stall(enuc, stall, || solve(&request, Accuracy::Chemical, id));
    assert_eq!(unconverged, 0, "{id}");
    found
}

/// The minimum; without analysis the SCF ends 0.1 hartree above it.
const STRETCHED: f64 = -108.45174;

/// Stretched N₂ converges to a saddle point in water as in the gas phase (see `second_order.rs`), which the analysis
/// finds out and leaves.
#[test]
fn an_unstable_solution_is_left() {
    let r = stretched(2.0002, 0, "hf.scf").unwrap();
    assert!((r.energy - STRETCHED).abs() < 1e-4, "{}", r.energy);
}

/// So it is on every route, and by second-order steps when DIIS is stopped early.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn unstable_solutions_are_left_on_every_route() {
    let mut used = BTreeSet::new();
    for (length, stall) in [(2.0003, 0), (2.0004, 3)] {
        for id in routes() {
            let Some(r) = stretched(length, stall, id) else { continue };
            used.insert(id);
            println!("RESULT {id} {stall}: {:.7}, soft {}", r.energy, r.soft);
            assert!((r.energy - STRETCHED).abs() < 5e-4, "{id} {stall}: {}", r.energy);
        }
    }
    let never = unused(&routes(), &used, &[]);
    assert!(never.is_empty(), "{never:?}");
}

/// The solution of `request` at chemical accuracy from `r` by four-index integrals alone.
fn on_from(request: &Request, r: &ScfResult) -> ScfResult {
    let guess = super::Guess { densities: r.densities(), nocc: r.nocc, functional: None, analysed: true, soft: r.soft };
    let route = Route { force: &["hf.scf", "hf.jk.s8"], ..Route::at(Accuracy::Chemical) };
    let known = vec![(Kind::Density, Value::Guess(guess))];
    let Value::Scf(r) = route.solve_with(request, &[Kind::Scf], known).unwrap().unwrap().1.remove(0).1 else {
        unreachable!()
    };
    *r
}

/// Stretched bonds whose solutions are not round about the bond: they can be turned about it. In the gas phase that changes
/// nothing. The points of a solvent's surface are not round, either, so there they have minima of their own, up to a few 1e-6
/// hartree apart, and routes may end at different ones. But whatever a route to the exact solution ends at, four-index
/// integrals have to leave there (issue #63).
fn refined_solutions_are_those_of_four_index_integrals(cases: &[(&str, &str, &str)]) {
    let mut wrong = Vec::new();
    for (model, state, atoms) in cases {
        for solvent in [None, Some("n-hexane")] {
            let request =
                Request { solvent: solvent.and_then(crate::solvent::named), ..request_of(model, state, atoms) };
            let exact = solve(&request, Accuracy::Chemical, "hf.scf").unwrap().energy;
            let mut used = 0;
            for id in routes().into_iter().filter(|id| id.ends_with("_refined") || id.ends_with("_refined.grid")) {
                let Some(r) = solve(&request, Accuracy::Chemical, id) else { continue };
                used += 1;
                let [moved, off] = [on_from(&request, &r).energy - r.energy, r.energy - exact];
                let line = format!("{model} {atoms:?} {solvent:?} {id}: {moved:+.1e} from there, {off:+.1e} in all");
                println!("RESULT {line}");
                if moved.abs() > 1e-8 || (solvent.is_none() && off.abs() > 1e-8) {
                    wrong.push(line);
                }
            }
            assert!(used > 1, "{model} {atoms:?}: {used} routes");
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn a_refined_solution_is_that_of_four_index_integrals() {
    refined_solutions_are_those_of_four_index_integrals(&[("rhf/6-31g", "0 1", "N 0 0 0\nN 0 0 2.0003")]);
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn more_refined_solutions_are_those_of_four_index_integrals() {
    refined_solutions_are_those_of_four_index_integrals(&[
        ("rhf/def2-svp", "0 1", "N 0 0 0\nN 0 1.2 1.6"),
        ("rhf/6-31g", "0 1", "P 0 0 0\nP 0 0 2.6"),
        ("rhf/6-31g", "1 1", "N 0 0 0\nO 0 0 1.9"),
        ("rhf/6-31g", "0 1", "B 0 0 0\nN 0 0 2.0"),
    ]);
}

/// The estimate of every SCF route counts the solvent's response in every iteration, and the solution's shape its
/// memory.
#[test]
fn estimates_count_the_solvent_on_every_route() {
    let text = include_str!("../../tests/perf/acenes/naphthalene-cc-pvtz-energy/argo.toml").replace("cc-pvtz", "6-31g");
    let gas = Request { solvent: None, ..crate::input::parse(&text).unwrap() };
    let water = Request { solvent: crate::solvent::named("water"), ..gas.clone() };
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    for edge in edges.iter().filter(|e| e.output() == Kind::Scf) {
        let step = |request: &Request| {
            let force = vec![edge.id().into(), "solvent.dense.kept".into()];
            let steering = Steering {
                force: if request.solvent.is_some() { force } else { vec![edge.id().into()] },
                ..Default::default()
            };
            let planner = Planner::new(&edges, Accuracy::Chemical, 8 << 30, &steering).unwrap();
            let shapes: Vec<_> = request.given().unwrap().iter().map(|(k, v)| (*k, v.shape())).collect();
            let plan = planner.solve(&shapes, &[Kind::Scf]).unwrap();
            plan.steps.into_iter().find(|s| s.kind == Kind::Scf).unwrap()
        };
        let (gas, wet) = (step(&gas), step(&water));
        let Shape::Scf { field: Some(field), .. } = wet.shape else { panic!("{}: no field", edge.id()) };
        let more = wet.estimate.time_s - gas.estimate.time_s;
        println!("RESULT {}: {:.2} s, {more:.2} s more in water", edge.id(), gas.estimate.time_s);
        assert!(more > 8.0 * field.response(1, 1) && more < 80.0 * field.response(1, 1), "{}: {more}", edge.id());
        assert_eq!(wet.shape.bytes() - gas.shape.bytes(), field.bytes());
    }
}

/// The free energy of solvation is the difference of two energies, those of PySCF and of the gas phase as if it had been
/// asked for on its own, on every route to the solution; and the second SCF is one without the solvent.
#[test]
fn the_solvation_free_energy_is_that_to_the_gas_phase() {
    let water = |solvent| wet("rhf/6-31g*", "0 1", "O 0 0 0\nH 0 0.76 0.59\nH 0 -0.76 0.59", solvent);
    let case = crate::reference::load("solvent").into_iter().find(|c| c.name == "water-in-water-rhf").unwrap();
    let expected = case.value("energy_in_solvent", "pyscf") - case.value("energy", "pyscf");
    let mut used = BTreeSet::new();
    for id in routes() {
        for accuracy in [Accuracy::Spectroscopic, Accuracy::Chemical] {
            let force = [id];
            let route = Route { force: &force, fitting: true, memory: 4 << 30, ..Route::at(accuracy) };
            let Some(found) = route.solve(&water("water"), Kind::SolvationFreeEnergy) else { continue };
            used.insert(id);
            let found = found.unwrap();
            let Value::Property(Property::Solvation(s), _) = found.value else { unreachable!() };
            println!("RESULT {id} {accuracy:?}: {:.8}, {:+.1e}", s.free_energy, s.free_energy - expected);
            // (The chemical level has fewer points.)
            let allowed = if accuracy == Accuracy::Spectroscopic { 4e-9 } else { 6e-5 };
            assert!((s.free_energy - expected).abs() < allowed, "{id} {accuracy:?}: {}", s.free_energy);
            assert!(found.ids.iter().filter(|i| i.starts_with("solvent.") && !i.contains("free_energy")).count() == 1);
        }
    }
    let never = unused(&routes(), &used, &[]);
    assert!(never.is_empty(), "{never:?}");
    // An open shell and an ion.
    for (method, state) in [("uhf/6-31g", "1 2"), ("rohf/6-31g", "1 2"), ("rhf/6-31g", "-2 1")] {
        let request = wet(method, state, WATER, "methanol");
        let route = Route::at(Accuracy::Spectroscopic);
        let gas = route.scf(&Request { solvent: None, ..request.clone() }).0;
        assert!(gas.solvent.is_none());
        let energy = route.scf(&request).0.energy - gas.energy;
        let Value::Property(Property::Solvation(s), _) =
            route.solve(&request, Kind::SolvationFreeEnergy).unwrap().unwrap().value
        else {
            unreachable!()
        };
        println!("RESULT {method} {state}: {:.8} {energy:.8}", s.free_energy);
        assert!((s.free_energy - energy).abs() < 2e-9 && (s.gas - gas.energy).abs() < 2e-9, "{method}: {energy}");
    }
}

/// Energy and gradient (hartree/bohr) by a route, of the model it is for.
pub(super) fn slopes(request: &Request, accuracy: Accuracy, force: &[&str]) -> Option<(f64, Vec<f64>)> {
    let route = Route { force, fitting: true, memory: 4 << 30, ..Route::at(accuracy) };
    let found = route.solve(request, Kind::Gradient)?.unwrap_or_else(|e| panic!("{force:?}: {e}"));
    assert!(found.ids.iter().any(|i| i.starts_with("solvent.")), "{force:?}: {:?}", found.ids);
    let Value::Gradient { energy, gradient, .. } = found.value else { unreachable!() };
    Some((energy, gradient.concat()))
}

/// Every edge that makes a gradient of the ground state.
fn gradient_routes() -> Vec<&'static str> {
    let ids: Vec<_> = crate::edges(crate::input::Theory::HartreeFock)
        .iter()
        .filter(|e| e.output() == Kind::Gradient)
        .map(|e| e.id())
        .collect();
    assert!(ids.len() >= 4);
    ids
}

pub(super) fn sums(g: &[f64]) -> f64 {
    (0..3).map(|k| g.iter().skip(k).step_by(3).sum::<f64>().abs()).fold(0.0, f64::max)
}

/// Gradients in a solvent against PySCF: neutral and charged, RHF, UHF and ROHF, polar and nonpolar solvents.
#[test]
fn gradients_match_pyscf() {
    let mut wrong = Vec::new();
    let mut compared = 0;
    for case in crate::reference::load("solvent") {
        let (_, g) = slopes(&case.request(), Accuracy::Spectroscopic, &[]).expect("a plan");
        let of = |(x, g): (usize, &f64)| (g - case.value(&format!("gradient_{x}"), "pyscf")).abs();
        let worst = g.iter().enumerate().map(of).fold(0.0, f64::max);
        println!("RESULT {}: {worst:.1e}, sum {:.1e}", case.name, sums(&g));
        if worst > crate::reference::tolerance("gradient", 0.0) || sums(&g) > 1e-8 {
            wrong.push(format!("{}: {worst:e}", case.name));
        }
        compared += g.len();
    }
    assert!(wrong.is_empty() && compared > 100, "{wrong:#?}");
}

/// The gradient of every route is the slope of its own energy, for each reference, molecules and ions; and the forces add
/// up to zero.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn gradients_are_the_slopes_of_the_energy_on_every_route() {
    let mut wrong = Vec::new();
    crate::integrals::eri_grid::SINGLE_GRID.set(true);
    for (method, state, solvent) in [
        ("rhf/6-31g", "0 1", "water"),
        ("rhf/6-31g", "0 1", "n-hexane"),
        ("uhf/6-31g", "1 2", "water"),
        ("rohf/6-31g", "1 2", "n-hexane"),
    ] {
        let request = wet(method, state, WATER, solvent);
        for id in gradient_routes() {
            let mut used = 0;
            for accuracy in [Accuracy::Spectroscopic, Accuracy::Chemical] {
                let grid = id.contains(".snk");
                // (An SCF for its energy alone has a smaller grid: the energy is that of the gradient.)
                let at = |x: usize, h: f64| {
                    let mut r = request.clone();
                    r.molecule.keep_frame();
                    r.molecule.coords_bohr[x / 3][x % 3] += h;
                    slopes(&r, accuracy, &[id]).map(|s| s.0).unwrap()
                };
                let Some((_, g)) = slopes(&request, accuracy, &[id]) else { continue };
                used += 1;
                let (h, allowed) = if grid { (2e-2, 3e-6) } else { (1e-2, 5e-7) };
                let mut worst = 0.0f64;
                for x in [1, 5, 6] {
                    let slope = || (8.0 * (at(x, h) - at(x, -h)) - at(x, 2.0 * h) + at(x, -2.0 * h)) / (12.0 * h);
                    worst = worst.max((g[x] - super::jk_snk::tightly(slope)).abs());
                }
                println!("RESULT {method} {solvent} {accuracy:?} {id}: {worst:.1e}, sum {:.1e}", sums(&g));
                if worst > allowed || sums(&g) > 1e-7 {
                    wrong.push(format!("{method} {solvent} {accuracy:?} {id}: {worst:e}, sum {:e}", sums(&g)));
                }
            }
            assert!(used > 0, "{method}: no plan with {id}");
        }
    }
    crate::integrals::eri_grid::SINGLE_GRID.set(false);
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Whatever makes the reaction field, the gradient is the same at the accuracy of the level.
#[test]
fn gradients_agree_for_every_reaction_field() {
    let request = wet("uhf/6-31g", "1 2", WATER, "water");
    for (accuracy, allowed) in
        [(Accuracy::Spectroscopic, 1e-8), (Accuracy::Chemical, 1e-6), (Accuracy::Screening, 1e-4)]
    {
        let mut first: Option<Vec<f64>> = None;
        for edge in crate::edges(crate::input::Theory::HartreeFock).iter().filter(|e| e.output() == Kind::ReactionField)
        {
            let (_, g) = slopes(&request, accuracy, &["hf.grad.exact", edge.id()]).expect("a plan");
            let first = first.get_or_insert_with(|| g.clone());
            let off = first.iter().zip(&g).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
            println!("RESULT {accuracy:?} {}: {off:.1e}", edge.id());
            assert!(off < allowed, "{accuracy:?} {}: {off:e}", edge.id());
        }
    }
}

/// The estimate of every gradient route counts the solvent, in time and memory.
#[test]
fn estimates_of_gradients_count_the_solvent() {
    let text = include_str!("../../tests/perf/acenes/naphthalene-cc-pvtz-energy/argo.toml").replace("cc-pvtz", "6-31g");
    let gas = Request { solvent: None, ..crate::input::parse(&text).unwrap() };
    let water = Request { solvent: crate::solvent::named("water"), ..gas.clone() };
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    for id in gradient_routes() {
        let step = |request: &Request| {
            let steering = Steering { force: vec![id.into()], ..Default::default() };
            let planner = Planner::new(&edges, Accuracy::Chemical, 8 << 30, &steering).unwrap().with_cores(1);
            let shapes: Vec<_> = request.given().unwrap().iter().map(|(k, v)| (*k, v.shape())).collect();
            let plan = planner.solve(&shapes, &[Kind::Gradient]).unwrap();
            let field =
                plan.steps.iter().find_map(|s| if let Shape::Scf { field, .. } = &s.shape { *field } else { None });
            (plan.steps.into_iter().find(|s| s.kind == Kind::Gradient).unwrap().estimate, field)
        };
        let ((gas, none), (wet, field)) = (step(&gas), step(&water));
        assert!(none.is_none());
        let more = wet.time_s - gas.time_s;
        let field = field.expect("a field");
        println!("RESULT {id}: {:.2} s, {more:.2} s more in water", gas.time_s);
        assert!((more / field.gradient(1) - 1.0).abs() < 1e-6, "{id}: {more}");
        assert!(wet.memory_bytes >= gas.memory_bytes.max(field.gradient_bytes()), "{id}");
    }
}

/// Every edge that makes the response to a field.
fn field_routes() -> Vec<&'static str> {
    let ids: Vec<_> = crate::edges(crate::input::Theory::HartreeFock)
        .iter()
        .filter(|e| e.output() == Kind::FieldResponse)
        .map(|e| e.id())
        .collect();
    assert!(ids.len() >= 3);
    ids
}

/// Lays out what the response has at second order: per channel the derivatives of the density of one spin along x, y and
/// z and of every pair of directions, then those of the energy-weighted density, pairs only, in one row.
struct ToSecondOrder;

const TO_SECOND_ORDER: &[Kind] = &[Kind::Scf, Kind::FieldResponse];

impl Edge for ToSecondOrder {
    fn id(&self) -> &'static str {
        "test.to_second_order"
    }

    fn inputs(&self) -> &'static [Kind] {
        TO_SECOND_ORDER
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        Some(TO_SECOND_ORDER)
    }

    fn output(&self) -> Kind {
        Kind::PolarizabilityDerivatives
    }

    fn estimate(&self, inputs: &[&Shape], _: &mut PlanCtx) -> Option<(crate::planner::Estimate, Shape)> {
        let Shape::FieldResponse { extent: FieldExtent::SecondOrder, .. } = inputs[1] else { return None };
        Some((crate::planner::Estimate { time_s: 0.0, memory_bytes: 0, disk_bytes: 0 }, Shape::Mat { n: 1 }))
    }

    fn run(&self, inputs: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
        let [Value::Scf(r), Value::FieldResponse(f)] = inputs else { unreachable!() };
        let second = f.second.as_ref().unwrap();
        let twice = |m: Mat<f64>| &m + m.transpose();
        let mut all = Vec::new();
        for (c, (x, n)) in r.channels().into_iter().enumerate() {
            let of = |i: usize| &second.orbitals[i][c];
            all.extend((0..3).map(|i| twice(of(i) * x.subcols(0, n).transpose())));
            let pair = |(p, &(i, j)): (usize, &(usize, usize))| {
                twice(of(3 + p) * x.subcols(0, n).transpose() + of(i) * of(j).transpose())
            };
            all.extend(super::field::PAIRS.iter().enumerate().map(pair));
        }
        all.extend(second.energy_weighted.iter().cloned());
        let n = r.mo_coeff.nrows();
        Ok(Value::Mat(Mat::from_fn(1, all.len() * n * n, |_, i| all[i / (n * n)][(i / n % n, i % n)])))
    }
}

/// Solutions and responses in a weak field, everything made by the same J and K.
struct InField<'a> {
    request: &'a Request,
    accuracy: Accuracy,
    force: Vec<&'a str>,
    hcore: Mat<f64>,
    /// Made once for all fields, unless the route is to make it.
    around: Option<std::sync::Arc<crate::solvent::field::ReactionField>>,
}

impl<'a> InField<'a> {
    fn new(request: &'a Request, accuracy: Accuracy, force: &[&'a str]) -> InField<'a> {
        let one = |kind| Route::at(accuracy).solve(request, kind).unwrap().unwrap().value;
        let Value::Mat(hcore) = one(Kind::Hcore) else { unreachable!() };
        let around = request.solvent.is_some() && !force.iter().any(|id| id.starts_with("solvent."));
        let around = around.then(|| match one(Kind::ReactionField) {
            Value::ReactionField(f) => f,
            _ => unreachable!(),
        });
        InField { request, accuracy, force: force.to_vec(), hcore, around }
    }

    fn solve(&self, field: [f64; 3], targets: &[Kind]) -> Option<Vec<Value>> {
        let mut edges = crate::edges(crate::input::Theory::HartreeFock);
        if targets.contains(&Kind::PolarizabilityDerivatives) {
            edges.push(Box::new(ToSecondOrder));
        }
        let basis = crate::integrals::Basis::new(&self.request.molecule, &self.request.basis).unwrap();
        let moments = crate::integrals::moments::dipole(&basis, crate::prop::charge_centre(&self.request.molecule));
        let mut given = self.request.given().unwrap();
        let hcore = (0..3).fold(self.hcore.clone(), |h, k| h + &moments[k] * faer::Scale(field[k]));
        given.push((Kind::Hcore, Value::Mat(hcore)));
        given.extend(self.around.iter().map(|f| (Kind::ReactionField, Value::ReactionField(f.clone()))));
        if self.accuracy != Accuracy::Spectroscopic {
            let aux = crate::integrals::Basis::new(&self.request.molecule, crate::integrals::JKFIT).unwrap();
            given.retain(|(k, _)| *k != Kind::AuxBasis);
            given.push((Kind::AuxBasis, Value::Basis(aux)));
        }
        // (An edge that is forced has to have a use.)
        let used = |id: &&&str| targets != [Kind::Scf] || !field_routes().contains(id);
        let mut force: Vec<String> = self.force.iter().filter(used).map(|s| s.to_string()).collect();
        if targets.contains(&Kind::PolarizabilityDerivatives) {
            force.push("test.to_second_order".into());
        }
        let planner = Planner::new(&edges, self.accuracy, 4 << 30, &Steering { force, ..Default::default() }).unwrap();
        let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
        let plan = planner.solve(&shapes, targets).ok()?;
        let mut values = planner.execute(&plan, given).unwrap_or_else(|e| panic!("{:?}: {e}", self.force));
        let mut of = |t: &Kind| values.swap_remove(values.iter().position(|v| v.0 == *t).unwrap()).1;
        Some(targets.iter().map(&mut of).collect())
    }

    /// α (9 numbers) and β (27).
    fn polarizabilities(&self, field: [f64; 3]) -> Option<(Vec<f64>, Vec<f64>)> {
        let found = self.solve(field, &[Kind::Polarizability, Kind::Hyperpolarizability])?;
        let [Value::Property(Property::Polarizability(a), _), Value::Property(Property::Hyperpolarizability(b), _)] =
            &found[..]
        else {
            unreachable!()
        };
        Some((a.concat(), b.as_flattened().concat()))
    }

    /// The electrons' dipole moment, and the energy-weighted density.
    fn solution(&self, field: [f64; 3]) -> (Vec<f64>, Vec<f64>) {
        let Value::Scf(r) = self.solve(field, &[Kind::Scf]).unwrap().remove(0) else { unreachable!() };
        let basis = crate::integrals::Basis::new(&self.request.molecule, &self.request.basis).unwrap();
        let moments = crate::integrals::moments::dipole(&basis, crate::prop::charge_centre(&self.request.molecule));
        let d = r.density();
        let w = super::grad::all_densities(&r).1;
        let n = w.nrows();
        let w = (0..n * n).map(|i| w[(i / n, i % n)]).collect();
        (moments.iter().map(|m| -super::linalg::dot(m, &d)).collect(), w)
    }

    fn to_second_order(&self, field: [f64; 3]) -> Option<Vec<f64>> {
        let Value::Mat(m) = self.solve(field, &[Kind::PolarizabilityDerivatives])?.remove(0) else { unreachable!() };
        Some((0..m.ncols()).map(|i| m[(0, i)]).collect())
    }
}

/// The direction of the fields.
const ALONG: [f64; 3] = [0.48, 0.6, 0.64];
const FIELD: f64 = 4e-3;

/// The first derivative of `of` along [`ALONG`], by five points.
pub(super) fn slope(of: impl Fn([f64; 3]) -> Vec<f64>) -> Vec<f64> {
    let at = |t: f64| of(ALONG.map(|x| t * FIELD * x));
    let v = [at(1.0), at(-1.0), at(2.0), at(-2.0)];
    (0..v[0].len()).map(|i| (8.0 * (v[0][i] - v[1][i]) - (v[2][i] - v[3][i])) / (12.0 * FIELD)).collect()
}

/// Σ_j a_ij ALONG_j over the last index of `a`.
pub(super) fn along(a: &[f64]) -> Vec<f64> {
    a.chunks(3).map(|a| a.iter().zip(ALONG).map(|(a, x)| a * x).sum()).collect()
}

pub(super) fn furthest(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0, |m, (a, b)| m.max((a - b).abs()))
}

/// Molecules and ions of every reference in polar and nonpolar solvents.
const IN_FIELDS: [(&str, &str, &str, &str); 5] = [
    ("rhf/6-31g", "0 1", "water", WATER),
    ("rhf/6-31g", "0 1", "n-hexane", WATER),
    ("rhf/6-31g", "-1 1", "water", HYDROXIDE),
    ("uhf/6-31g", "1 2", "water", WATER),
    ("rohf/6-31g", "1 2", "n-hexane", WATER),
];

const HYDROXIDE: &str = "O 0 0 0\nH 0.3 0.6 0.68\n";

/// Polarizabilities are the slopes of dipoles in a field in the solvent, hyperpolarizabilities those of polarizabilities,
/// on every route with every J and K it can use, with the energy model of the route.
fn polarizabilities_are_slopes(cases: &[(&str, &str, &str, &str)], jks: &[&str]) {
    let mut wrong = Vec::new();
    crate::integrals::eri_grid::SINGLE_GRID.set(true);
    for (method, state, solvent, atoms) in cases {
        let request = wet(method, state, atoms, solvent);
        let mut applied = std::collections::BTreeSet::new();
        for id in field_routes() {
            for jk in jks {
                for accuracy in [Accuracy::Spectroscopic, Accuracy::Chemical] {
                    let on = InField::new(&request, accuracy, &["hf.scf", jk, id]);
                    let Some((a, b)) = on.polarizabilities([0.0; 3]) else { continue };
                    applied.insert(id);
                    let off = [
                        furthest(&along(&a), &slope(|f| on.solution(f).0)),
                        furthest(&along(&b), &slope(|f| on.polarizabilities(f).unwrap().0)),
                    ];
                    // Errors of the energies' derivatives are linear in the residual of the SCF; on grids J and K are
                    // not derivatives of the same energy to the last digit.
                    let allowed = match (accuracy, jk.contains("snk") || jk.contains("grid")) {
                        (Accuracy::Spectroscopic, _) => [2e-5, 1e-3],
                        (_, false) => [2e-3, 1e-2],
                        (_, true) => [2e-3, 2e-2],
                    };
                    let line =
                        format!("{method} {state} {solvent} {accuracy:?} {id} {jk}: {:.1e} {:.1e}", off[0], off[1]);
                    println!("RESULT {line}");
                    if off[0] > allowed[0] || off[1] > allowed[1] {
                        wrong.push(line);
                    }
                }
            }
        }
        assert!(applied.len() >= 2, "{method}: {applied:?}");
        if jks.len() > 3 {
            assert_eq!(applied.len(), field_routes().len(), "{method}: {applied:?}");
        }
    }
    crate::integrals::eri_grid::SINGLE_GRID.set(false);
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn polarizabilities_are_slopes_in_a_solvent() {
    polarizabilities_are_slopes(&IN_FIELDS[..1], &["hf.jk.direct", "hf.jk.df"]);
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn polarizabilities_are_slopes_in_a_solvent_on_every_route() {
    let jks: Vec<_> = crate::edges(crate::input::Theory::HartreeFock)
        .iter()
        .filter(|e| e.output() == Kind::Jk)
        .map(|e| e.id())
        .collect();
    polarizabilities_are_slopes(&IN_FIELDS, &jks);
}

/// The densities at second order in the field, and those weighted with energies, which the derivatives of
/// polarizabilities take, on every route: slopes of those at first order, and curvatures.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn responses_of_second_order_are_slopes_in_a_solvent() {
    let mut wrong = Vec::new();
    for (method, state, solvent, atoms) in [IN_FIELDS[0], IN_FIELDS[3], IN_FIELDS[4]] {
        let request = wet(method, state, atoms, solvent);
        let exact = [(Accuracy::Spectroscopic, "hf.jk.direct"), (Accuracy::Chemical, "hf.jk.df")];
        for id in field_routes() {
            let mut used = 0;
            for (accuracy, jk) in exact {
                let on = InField::new(&request, accuracy, &["hf.scf", jk, id]);
                let Some(all) = on.to_second_order([0.0; 3]) else { continue };
                used += 1;
                let nn = basis_size(&request).pow(2);
                let channels = (all.len() / nn - 6) / 9;
                let block = |v: &[f64], i: usize| v[i * nn..(i + 1) * nn].to_vec();
                // Of the pairs (i, j) in `first..first + 6`, those with i: Σ_j ALONG_j.
                let contracted = |first: usize, i: usize| -> Vec<f64> {
                    let of = |j: usize| super::field::PAIRS.iter().position(|p| *p == (i.min(j), i.max(j))).unwrap();
                    let blocks: Vec<_> = (0..3).map(|j| block(&all, first + of(j))).collect();
                    (0..nn).map(|x| (0..3).map(|j| ALONG[j] * blocks[j][x]).sum()).collect()
                };
                let slopes = slope(|f| on.to_second_order(f).unwrap());
                let mut off = [0.0f64; 2];
                for c in 0..channels {
                    for i in 0..3 {
                        let (found, expected) = (contracted(9 * c + 3, i), block(&slopes, 9 * c + i));
                        off[0] = off[0].max(furthest(&found, &expected));
                    }
                }
                // W has no derivative of first order there: its curvature.
                const WIDE: f64 = 1.6e-2;
                let at = |t: f64| on.solution(ALONG.map(|x| t * WIDE * x)).1;
                let v = [at(0.0), at(1.0), at(-1.0), at(2.0), at(-2.0)];
                let curvature: Vec<f64> = (0..nn)
                    .map(|x| {
                        let near = 16.0 * (v[1][x] + v[2][x]) - v[3][x] - v[4][x] - 30.0 * v[0][x];
                        near / (12.0 * WIDE * WIDE)
                    })
                    .collect();
                let rows: Vec<_> = (0..3).map(|i| contracted(9 * channels, i)).collect();
                let found: Vec<f64> = (0..nn).map(|x| (0..3).map(|i| ALONG[i] * rows[i][x]).sum()).collect();
                off[1] = furthest(&found, &curvature);
                let largest = curvature.iter().fold(0.0f64, |m, x| m.max(x.abs()));
                let line =
                    format!("{method} {solvent} {accuracy:?} {id}: {:.1e} {:.1e}, W to {largest:.1}", off[0], off[1]);
                println!("RESULT {line}");
                let allowed = if accuracy == Accuracy::Spectroscopic { [1e-4, 5e-3] } else { [1e-2, 5e-2] };
                if off[0] > allowed[0] || off[1] > allowed[1] {
                    wrong.push(line);
                }
            }
            assert!(used > 0, "{method}: no plan with {id}");
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

fn basis_size(request: &Request) -> usize {
    crate::integrals::Basis::new(&request.molecule, &request.basis).unwrap().nbf
}

/// Whatever makes the reaction field, and whatever the route, the polarizabilities are the same at the accuracy of the
/// level.
#[test]
fn polarizabilities_agree_for_every_reaction_field() {
    agree_for_every_reaction_field(Accuracy::Screening, [1e-3, 1e-2]);
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn precise_polarizabilities_agree_for_every_reaction_field() {
    agree_for_every_reaction_field(Accuracy::Chemical, [2e-5, 1e-3]);
    agree_for_every_reaction_field(Accuracy::Spectroscopic, [1e-6, 1e-5]);
}

fn agree_for_every_reaction_field(accuracy: Accuracy, allowed: [f64; 2]) {
    let request = wet("uhf/6-31g", "1 2", WATER, "water");
    let fields: Vec<_> = crate::edges(crate::input::Theory::HartreeFock)
        .iter()
        .filter(|e| e.output() == Kind::ReactionField)
        .map(|e| e.id())
        .collect();
    let mut first: Option<(Vec<f64>, Vec<f64>)> = None;
    let mut used = 0;
    for id in field_routes() {
        for field in &fields {
            let on = InField::new(&request, accuracy, &["hf.scf", id, field]);
            let Some((a, b)) = on.polarizabilities([0.0; 3]) else { continue };
            used += 1;
            let fitted = id.ends_with(".df");
            let first = first.get_or_insert_with(|| (a.clone(), b.clone()));
            let off = [furthest(&a, &first.0), furthest(&b, &first.1)];
            println!("RESULT {accuracy:?} {id} {field}: {:.1e} {:.1e}", off[0], off[1]);
            let allowed = if fitted { [2e-2, 1e-1] } else { allowed };
            assert!(
                off[0] < allowed[0] && off[1] < allowed[1],
                "{accuracy:?} {id} {field}: {:.1e} {:.1e}",
                off[0],
                off[1]
            );
        }
    }
    assert!(used >= 2 * fields.len(), "{accuracy:?}: {used}");
}

/// The estimate of every route counts the solvent for every density it asks for, in time and memory.
#[test]
fn estimates_of_responses_to_fields_count_the_solvent() {
    let text = include_str!("../../tests/perf/acenes/naphthalene-cc-pvtz-energy/argo.toml").replace("cc-pvtz", "6-31g");
    let gas = Request { solvent: None, ..crate::input::parse(&text).unwrap() };
    let water = Request { solvent: crate::solvent::named("water"), ..gas.clone() };
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    for id in field_routes() {
        let mut before = 0.0;
        for (target, builds) in [(Kind::Polarizability, 4.0..10.0), (Kind::Hyperpolarizability, 7.0..13.0)] {
            let step = |request: &Request| {
                let steering = Steering { force: vec![id.into(), "hf.scf".into()], ..Default::default() };
                let planner = Planner::new(&edges, Accuracy::Chemical, 8 << 30, &steering).unwrap().with_cores(1);
                let shapes: Vec<_> = request.given().unwrap().iter().map(|(k, v)| (*k, v.shape())).collect();
                let plan = planner.solve(&shapes, &[target]).unwrap();
                let field =
                    plan.steps.iter().find_map(|s| if let Shape::Scf { field, .. } = &s.shape { *field } else { None });
                (plan.steps.into_iter().find(|s| s.kind == Kind::FieldResponse).unwrap().estimate, field)
            };
            let ((gas, none), (wet, field)) = (step(&gas), step(&water));
            assert!(none.is_none());
            let field = field.expect("a field");
            let more = (wet.time_s - gas.time_s) / field.response(3, 1);
            println!("RESULT {id} {target:?}: {:.2} s, {more:.1} responses of the solvent more", gas.time_s);
            assert!(builds.contains(&more) && more > before, "{id}: {more}");
            assert_eq!(wet.memory_bytes - gas.memory_bytes, field.response_bytes(3), "{id}");
            before = more;
        }
    }
}

type Turning = (&'static str, &'static str, &'static [(&'static str, f64)], &'static str);

/// Linear molecules (method, state, atoms and their places on the axis in Å, solvent) with a rotation of the orbitals that
/// costs nothing but for what the points of the surface do: holes in one of two orbitals of the same energy, of light and
/// heavy atoms, polar and not, charged and with several atoms, and solutions without a hole that break the symmetry about
/// the axis. (Lengths as in no other test, see `steps_made`.)
const TURNING: [Turning; 10] = [
    ("uhf/6-31g", "0 2", &[("O", 0.0), ("H", 0.9713)], "n-hexane"),
    ("rohf/6-31g", "0 2", &[("O", 0.0), ("H", 0.9717)], "water"),
    ("uhf/6-31g", "0 2", &[("S", 0.0), ("H", 1.3413)], "toluene"),
    ("uhf/6-31g", "0 2", &[("C", 0.0), ("H", 1.1213)], "acetonitrile"),
    ("uhf/6-31g", "0 2", &[("N", 0.0), ("O", 1.1513)], "n-hexane"),
    ("uhf/def2-svp", "0 2", &[("Si", 0.0), ("H", 1.5213)], "water"),
    ("uhf/6-31g", "0 2", &[("N", 0.0), ("C", 1.2213), ("O", 2.4013)], "water"),
    ("uhf/6-31g", "1 2", &[("H", 0.0), ("C", 1.0813), ("C", 2.3213), ("H", 3.4026)], "n-hexane"),
    ("rhf/6-31g", "0 1", &[("N", 0.0), ("N", 2.0013)], "n-hexane"),
    ("rohf/6-31g", "0 3", &[("O", 0.0), ("O", 1.8013)], "toluene"),
];

/// Axis `k` of some without symmetry.
fn axis(k: usize) -> [f64; 3] {
    let (t, f) = (0.13 + 0.26 * k as f64, 0.7 * k as f64);
    [t.sin() * f.cos(), t.sin() * f.sin(), t.cos()]
}

fn turned((method, state, atoms, solvent): Turning, axis: [f64; 3]) -> Request {
    let line = |(x, r): &(&str, f64)| format!("{x} {} {} {}", r * axis[0], r * axis[1], r * axis[2]);
    wet(method, state, &atoms.iter().map(line).collect::<Vec<_>>().join("\n"), solvent)
}

/// Issue #78: the second-order steps of an SCF find their way along rotations that cost next to nothing, whatever the
/// molecule, solvent, orientation and accuracy: they do not run out, and end at one energy. Returns the Hessian products
/// by each of `ids` in all cases together.
fn along_zero_modes(cases: &[Turning], ids: &[&'static str], orientations: usize) -> BTreeMap<&'static str, usize> {
    let (mut wrong, mut products) = (Vec::new(), BTreeMap::new());
    for &case in cases {
        let (method, state, atoms, solvent) = case;
        let name: String = atoms.iter().map(|a| a.0).collect();
        for accuracy in [Accuracy::Screening, Accuracy::Chemical, Accuracy::Spectroscopic] {
            for id in ids {
                let mut first = None;
                for k in 0..orientations {
                    let request = turned(case, axis(k));
                    let enuc = request.molecule.nuclear_repulsion();
                    second_order::tests::steps_made(enuc);
                    let route = Route { force: &[id], fitting: true, memory: 4 << 30, ..Route::at(accuracy) };
                    let Some(found) = route.solve(&request, Kind::Scf) else { break };
                    let (steps, made) = second_order::tests::steps_made(enuc);
                    *products.entry(*id).or_insert(0) += made;
                    let (ok, text) = match found.map(|s| s.value) {
                        Ok(Value::Scf(r)) => {
                            let off = r.energy - *first.get_or_insert(r.energy);
                            // (The grids for exchange do not turn with the molecule.)
                            let allowed = match accuracy {
                                _ if r.model != Model::HF_EXACT => 1.5e-4,
                                Accuracy::Screening => 3e-6,
                                Accuracy::Chemical => 1e-6,
                                Accuracy::Spectroscopic => 1e-8,
                            };
                            (off.abs() < allowed, format!("{off:+.1e}, commutator {:.1e}", r.commutator))
                        }
                        Ok(_) => unreachable!(),
                        Err(why) => (false, why),
                    };
                    let line = format!(
                        "{name} {method} {state} {solvent} {accuracy:?} {k} {id}: {steps} steps, {made} products, {text}"
                    );
                    println!("RESULT {line}");
                    if !ok {
                        wrong.push(line);
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
    products
}

/// Integrals made again and again are as good for the second-order steps as kept ones: these do not go astray for what
/// is screened out, which took three times the products.
fn direct_integrals_are_as_good(cases: &[Turning]) {
    let products = along_zero_modes(cases, &["hf.jk.direct", "hf.jk.s8"], 2);
    println!("RESULT {products:?}");
    assert!(products["hf.jk.direct"] < 2 * products["hf.jk.s8"], "{products:?}");
}

#[test]
fn second_order_steps_along_zero_modes_take_direct_integrals() {
    direct_integrals_are_as_good(&TURNING[..3]);
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn second_order_steps_along_all_zero_modes_take_direct_integrals() {
    direct_integrals_are_as_good(&TURNING[3..]);
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn second_order_steps_find_their_way_along_zero_modes_on_every_route() {
    let mut products = along_zero_modes(&TURNING[..4], &routes(), 2);
    // Some are for closed shells only: N₂.
    let others: Vec<_> = routes().into_iter().filter(|id| !products.contains_key(id)).collect();
    products.extend(along_zero_modes(&TURNING[8..9], &others, 2));
    println!("RESULT {products:?}");
    assert!(unused(&routes(), &products.keys().copied().collect(), &[]).is_empty(), "{products:?}");
}
