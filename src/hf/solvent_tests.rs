//! SCF solutions in a solvent, on every route of the planner: energies against PySCF, agreement of the routes,
//! stationary solutions, unstable ones left, and estimates that count the solvent.

use faer::Mat;

use super::determinant::{Determinant, Surroundings};
use super::orbitals::{Orbitals, axpy, largest, scaled};
use super::routes::Route;
use super::second_order::{self, Integrals};
use super::{ScfResult, exact_jk};
use crate::input::{Request, request_of};
use crate::planner::{Accuracy, Edge, Eri, Kept, Kind, Model, PlanCtx, Planner, RunCtx, Shape, Steering, Value};
use crate::prop::Property;

fn wet(method: &str, state: &str, atoms: &str, solvent: &str) -> Request {
    Request { solvent: crate::solvent::named(solvent), ..request_of(method, state, atoms) }
}

/// Every edge that makes J and K, an SCF solution or a reaction field.
fn routes() -> Vec<&'static str> {
    let kinds = [Kind::Jk, Kind::Scf, Kind::ReactionField];
    crate::edges().iter().filter(|e| kinds.contains(&e.output())).map(|e| e.id()).collect()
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

/// Orbital energies and every property of the density, against PySCF.
#[test]
fn one_electron_properties_match_pyscf() {
    let mut compared = 0;
    for case in crate::reference::load("solvent") {
        let request = case.request();
        let mut check = |name: String, value: f64| {
            let expected = case.value(&name, "pyscf");
            let off = (value - expected).abs();
            assert!(off < crate::reference::tolerance(&name, expected), "{} {name}: {value} {expected}", case.name);
            compared += 1;
        };
        for kind in request.targets() {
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
    assert!(compared > 100, "{compared}");
}

/// The largest element of the energy's gradient with respect to rotations, with the Fock matrix from four-index
/// integrals.
fn gradient(request: &Request, r: &ScfResult) -> f64 {
    let basis = crate::integrals::Basis::new(&request.molecule, &request.basis).unwrap();
    let Value::Mat(h) = Route::at(Accuracy::Spectroscopic).solve(request, Kind::Hcore).unwrap().unwrap().value else {
        unreachable!()
    };
    let field = &r.solvent.as_ref().unwrap().field;
    let around = Surroundings::new(&h, Some(field));
    let nocc: Vec<usize> = r.channels().iter().map(|c| c.1).collect();
    let det = Determinant::new(&request.molecule, &around, &nocc);
    let jk = det.build(&r.densities(), |d| Ok(exact_jk(&basis, d))).unwrap();
    largest(&Orbitals::new(sets(r), &nocc, &det.focks(&jk)).gradient())
}

fn sets(r: &ScfResult) -> Vec<&Mat<f64>> {
    [&r.mo_coeff].into_iter().chain(r.beta.as_ref().map(|b| &b.1)).collect()
}

/// Compares products of the orbital Hessian, by every way there is with the integrals it gets, with differences of
/// the gradient between rotated orbitals. The result is a dummy.
struct Products;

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
        let mut jk = |ctx: &mut RunCtx, d: &Mat<f64>| {
            let v = ctx.run_sub(Kind::Jk, &[(Kind::Eri, eri), (Kind::Density, &Value::Mat(d.clone()))])?;
            Ok::<_, String>((v.jk().0.clone(), v.jk().1.clone()))
        };
        let around = Surroundings::new(h.mat(), r.solvent.as_ref().map(|s| &s.field));
        let nocc: Vec<usize> = r.channels().iter().map(|c| c.1).collect();
        let det = Determinant::new(mol.molecule(), &around, &nocc);
        let o = Orbitals::of(r);
        let kappa = o.rotation(|s, p, q| ((s * 5 + p * 7 + q * 13) as f64 * 0.37).sin());
        let cs: Vec<Mat<f64>> = sets(r).into_iter().cloned().collect();
        const STEP: f64 = 1e-4;
        let mut at = |t: f64| -> Result<Vec<Mat<f64>>, String> {
            let (cs, _) = det.step(&cs, &scaled(&kappa, t));
            let f = det.focks(&det.build(&det.densities(&cs), |d| jk(ctx, d))?);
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
    let mut edges = crate::edges();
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

const WATER: &str = "O 0 0.02 0.1173\nH 0 0.7572 -0.4692\nH 0.1 -0.7572 -0.4692\n";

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
                let allowed = if r.model == Model::Exact { allowed } else { 1.5e-4 };
                let off = r.energy - first.energy;
                let solvent = |r: &ScfResult| r.solvent.as_ref().unwrap().electrostatic;
                let slope = if r.model == Model::Exact { gradient(&request, &r) } else { 0.0 };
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
    for (length, stall) in [(2.0003, 0), (2.0004, 3)] {
        for id in routes() {
            let Some(r) = stretched(length, stall, id) else { continue };
            println!("RESULT {id} {stall}: {:.7}, soft {}", r.energy, r.soft);
            assert!((r.energy - STRETCHED).abs() < 5e-4, "{id} {stall}: {}", r.energy);
        }
    }
}

/// The estimate of every SCF route counts the solvent's response in every iteration, and the solution's shape its
/// memory.
#[test]
fn estimates_count_the_solvent_on_every_route() {
    let text = include_str!("../../tests/perf/acenes/naphthalene-cc-pvtz-energy/argo.toml").replace("cc-pvtz", "6-31g");
    let gas = Request { solvent: None, ..crate::input::parse(&text).unwrap() };
    let water = Request { solvent: crate::solvent::named("water"), ..gas.clone() };
    let edges = crate::edges();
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
    for id in routes() {
        for accuracy in [Accuracy::Spectroscopic, Accuracy::Chemical] {
            let force = [id];
            let route = Route { force: &force, fitting: true, memory: 4 << 30, ..Route::at(accuracy) };
            let Some(found) = route.solve(&water("water"), Kind::SolvationFreeEnergy) else { continue };
            let found = found.unwrap();
            let Value::Property(Property::Solvation(s), _) = found.value else { unreachable!() };
            println!("RESULT {id} {accuracy:?}: {:.8}, {:+.1e}", s.free_energy, s.free_energy - expected);
            // (The chemical level has fewer points.)
            let allowed = if accuracy == Accuracy::Spectroscopic { 4e-9 } else { 6e-5 };
            assert!((s.free_energy - expected).abs() < allowed, "{id} {accuracy:?}: {}", s.free_energy);
            assert!(found.ids.iter().filter(|i| i.starts_with("solvent.") && !i.contains("free_energy")).count() == 1);
        }
    }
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
fn slopes(request: &Request, accuracy: Accuracy, force: &[&str]) -> Option<(f64, Vec<f64>)> {
    let route = Route { force, fitting: true, memory: 4 << 30, ..Route::at(accuracy) };
    let found = route.solve(request, Kind::Gradient)?.unwrap_or_else(|e| panic!("{force:?}: {e}"));
    assert!(found.ids.iter().any(|i| i.starts_with("solvent.")), "{force:?}: {:?}", found.ids);
    let Value::Gradient { energy, gradient, .. } = found.value else { unreachable!() };
    Some((energy, gradient.concat()))
}

/// Every edge that makes a gradient of the ground state.
fn gradient_routes() -> Vec<&'static str> {
    let ids: Vec<_> = crate::edges().iter().filter(|e| e.output() == Kind::Gradient).map(|e| e.id()).collect();
    assert!(ids.len() >= 4);
    ids
}

fn sums(g: &[f64]) -> f64 {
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
                    r.molecule.coords_bohr[x / 3][x % 3] += h;
                    slopes(&r, accuracy, &[id]).map(|s| s.0).unwrap()
                };
                let Some((_, g)) = slopes(&request, accuracy, &[id]) else { continue };
                used += 1;
                let (h, allowed) = if grid { (2e-2, 3e-6) } else { (1e-2, 5e-7) };
                let mut worst = 0.0f64;
                for x in [1, 5, 6] {
                    let expected = (8.0 * (at(x, h) - at(x, -h)) - at(x, 2.0 * h) + at(x, -2.0 * h)) / (12.0 * h);
                    worst = worst.max((g[x] - expected).abs());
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
        for edge in crate::edges().iter().filter(|e| e.output() == Kind::ReactionField) {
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
    let edges = crate::edges();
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
