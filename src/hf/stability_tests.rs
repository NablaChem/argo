//! The stability analysis finds the lowest eigenvalue of the orbital Hessian on every route of the
//! planner that makes J/K or solves the SCF. The solutions here break the symmetry of a linear
//! molecule, so they have a zero mode (the rotation about the bond), which an analysis that settles
//! on the eigenvalues above it misses: it then says nothing of a zero mode (`ScfResult::soft`), and
//! the dense Hessian routes fail (issue #2). The routes differ in the signs and rounding of the
//! orbitals, on which it depends whether the mode is found.

use std::collections::BTreeSet;

use faer::Mat;

use super::orbitals::Orbitals;
use super::pair_repulsion::Centers;
use super::routes::{Route, routes_to, unused};
use super::second_order::{self, Integrals};
use crate::planner::{Accuracy, Edge, Estimate, Kind, PlanCtx, Planner, RunCtx, Shape, Steering, Value};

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
    run_along(case, [0.0, 0.0, 1.0], accuracy, force, target)
}

/// [`run`] with the bond along the unit vector `axis`.
fn run_along(
    case: (&str, &str, &str, f64),
    axis: [f64; 3],
    accuracy: Accuracy,
    force: &[&str],
    target: Kind,
) -> Option<Result<Value, String>> {
    let route = Route { force, memory: 4 << 30, fitting: true, ..Route::at(accuracy) };
    Some(route.solve(&request(case, axis), target)?.map(|solution| solution.value))
}

/// The input of a case with the bond along the unit vector `axis`.
fn request(case: (&str, &str, &str, f64), axis: [f64; 3]) -> crate::input::Request {
    let (method, state, x, r) = case;
    let [a, b, c] = axis.map(|u| r * u);
    crate::input::request_of(method, state, &format!("{x} 0 0 0\n{x} {a} {b} {c}"))
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn zero_modes_are_found_on_every_route() {
    let mut failures = Vec::new();
    for edge in
        crate::edges(crate::input::Theory::HartreeFock).iter().filter(|e| [Kind::Jk, Kind::Scf].contains(&e.output()))
    {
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

/// The routes for closed shells only.
const CLOSED_SHELL: &[&str] = &["hf.scf.df_refined", "hf.scf.df_refined.grid"];

/// Issue #23: the solution does not depend on the orientation of the molecule, on any route. After
/// the first iteration the open shell of stretched triplet N₂ (ROHF) is chosen among degenerate
/// orbitals, by rounding, so each orientation takes its own way past the saddle points.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn solutions_do_not_depend_on_the_orientation_on_any_route() {
    let diagonal = 1.0 / 3.0f64.sqrt();
    let axes = [[0.0, 0.0, 1.0], [0.6, 0.0, 0.8], [diagonal; 3]];
    // `CASES[2]`, by a hair, which no other test uses (see `with_stall`).
    let case = ("rohf/def2-svp", "0 3", "N", 2.150001);
    // The lowest solution known, in any orientation.
    let lowest = -108.41929;
    let mut failures = Vec::new();
    let mut used = BTreeSet::new();
    for edge in
        crate::edges(crate::input::Theory::HartreeFock).iter().filter(|e| [Kind::Jk, Kind::Scf].contains(&e.output()))
    {
        for accuracy in [Accuracy::Spectroscopic, Accuracy::Chemical] {
            for axis in axes {
                // (Some routes are for closed shells only.)
                let enuc = request(case, axis).molecule.nuclear_repulsion();
                let (out, unconverged) = super::second_order::tests::with_stall(enuc, 0, || {
                    run_along(case, axis, accuracy, &[edge.id()], Kind::Scf)
                });
                let Some(out) = out else { continue };
                used.insert(edge.id());
                let (ok, found) = match out {
                    // Fitting changes the energy by about 1e-4.
                    Ok(Value::Scf(r)) => {
                        ((r.energy - lowest).abs() < 1e-3 && r.soft, format!("soft={} E={:.8}", r.soft, r.energy))
                    }
                    Ok(_) => unreachable!(),
                    Err(e) => (false, e),
                };
                let line = format!("{} {accuracy:?} {axis:.2?}: {found}, {unconverged} ran out", edge.id());
                println!("RESULT {line}");
                // Issue #25: no second-order steps in vain, even where a route falls back on others.
                if !ok || unconverged > 0 {
                    failures.push(line);
                }
            }
        }
    }
    failures.extend(unused(&routes_to(&[Kind::Jk, Kind::Scf]), &used, CLOSED_SHELL));
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// Issue #25: second-order steps converge in spite of a zero mode, on every route and wherever they
/// start: DIIS is declared stalled at an early iteration, before or at a saddle point, and again
/// after every restart.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn second_order_steps_converge_along_zero_modes_on_every_route() {
    // In no other test (see `with_stall`).
    let case = ("rohf/def2-svp", "0 3", "N", 2.1501);
    // From so early a start they may end in the second minimum, at -108.40254; the saddle points lie
    // at -108.274 and -108.399.
    let minima = -108.4025;
    let mut failures = Vec::new();
    let mut used = BTreeSet::new();
    for edge in
        crate::edges(crate::input::Theory::HartreeFock).iter().filter(|e| [Kind::Jk, Kind::Scf].contains(&e.output()))
    {
        for accuracy in [Accuracy::Spectroscopic, Accuracy::Chemical] {
            for axis in [[0.0, 0.0, 1.0], [0.6, 0.0, 0.8]] {
                for stall in [3, 6, 10] {
                    let enuc = request(case, axis).molecule.nuclear_repulsion();
                    let (out, unconverged) = super::second_order::tests::with_stall(enuc, stall, || {
                        run_along(case, axis, accuracy, &[edge.id()], Kind::Scf)
                    });
                    let (ok, found) = match out {
                        None => continue,
                        Some(Ok(Value::Scf(r))) => (r.energy < minima, format!("E={:.8}", r.energy)),
                        Some(Ok(_)) => unreachable!(),
                        Some(Err(e)) => (false, e),
                    };
                    used.insert(edge.id());
                    let line =
                        format!("{} {accuracy:?} {axis:?} stall {stall}: {found}, {unconverged} ran out", edge.id());
                    println!("RESULT {line}");
                    if !ok || unconverged > 0 {
                        failures.push(line);
                    }
                }
            }
        }
    }
    failures.extend(unused(&routes_to(&[Kind::Jk, Kind::Scf]), &used, CLOSED_SHELL));
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// Issue #24: an iron atom (quintet, UHF) has solutions 3d⁷4s¹ and 3d⁶4s², 0.09 hartree lower. Which
/// one an SCF ended in depended on the rounding and the route: the higher one is a minimum, but only
/// behind a barrier of about 1e-6 hartree. DIIS declared stalled early stands for other rounding.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn minima_behind_a_low_barrier_are_left_on_every_route() {
    // Far helium gives the atom a nuclear repulsion of its own (see `with_stall`).
    let request = crate::input::request_of("uhf/def2-svp", "0 5", "Fe 0 0 0\nHe 0 0 20");
    let enuc = request.molecule.nuclear_repulsion();
    let mut failures = Vec::new();
    let mut used = BTreeSet::new();
    for edge in
        crate::edges(crate::input::Theory::HartreeFock).iter().filter(|e| [Kind::Jk, Kind::Scf].contains(&e.output()))
    {
        for accuracy in [Accuracy::Spectroscopic, Accuracy::Chemical] {
            let route = Route { force: &[edge.id()], memory: 4 << 30, fitting: true, ..Route::at(accuracy) };
            let (out, _) = super::second_order::tests::with_stall(enuc, 3, || route.solve(&request, Kind::Scf));
            let Some(out) = out else { continue };
            used.insert(edge.id());
            let (ok, found) = match out.map(|s| s.value) {
                // Fitting changes the energy by about 1e-4.
                Ok(Value::Scf(r)) => ((r.energy + 1265.115).abs() < 1e-3, format!("E={:.8}", r.energy)),
                Ok(_) => unreachable!(),
                Err(e) => (false, e),
            };
            let line = format!("{} {accuracy:?}: {found}", edge.id());
            println!("RESULT {line}");
            if !ok {
                failures.push(line);
            }
        }
    }
    failures.extend(unused(&routes_to(&[Kind::Jk, Kind::Scf]), &used, CLOSED_SHELL));
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// Issue #26: second-order steps do not creep along a bent valley almost without curvature, on any
/// route.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn flat_valleys_take_few_second_order_steps_on_every_route() {
    // In no other test (see `steps_made`).
    let request = crate::input::request_of("uhf/def2-svp", "0 5", "Fe 0 0 0\nHe 0 0 21");
    let enuc = request.molecule.nuclear_repulsion();
    let mut failures = Vec::new();
    let mut used = BTreeSet::new();
    for edge in
        crate::edges(crate::input::Theory::HartreeFock).iter().filter(|e| [Kind::Jk, Kind::Scf].contains(&e.output()))
    {
        for accuracy in [Accuracy::Spectroscopic, Accuracy::Chemical] {
            let route = Route { force: &[edge.id()], memory: 4 << 30, fitting: true, ..Route::at(accuracy) };
            let t = std::time::Instant::now();
            let Some(out) = route.solve(&request, Kind::Scf) else { continue };
            used.insert(edge.id());
            let (steps, products) = super::second_order::tests::steps_made(enuc);
            let (ok, found) = match out.map(|s| s.value) {
                // Fitting changes the energy by about 1e-4.
                Ok(Value::Scf(r)) => ((r.energy + 1265.115).abs() < 1e-3, format!("E={:.8}", r.energy)),
                Ok(_) => unreachable!(),
                Err(e) => (false, e),
            };
            let line = format!(
                "{} {accuracy:?}: {found}, {steps} steps at once, {products} products, {:.1} s",
                edge.id(),
                t.elapsed().as_secs_f64()
            );
            println!("RESULT {line}");
            // Without the second step of a pair (see `newton`) up to 56, or they ran out.
            if !ok || steps > 40 {
                failures.push(line);
            }
        }
    }
    failures.extend(unused(&routes_to(&[Kind::Jk, Kind::Scf]), &used, CLOSED_SHELL));
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// Issue #22: DIIS converges in basis sets with nearly dependent functions, which enlarge the errors of
/// J and K in the commutator, without second-order steps on any route.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn diis_converges_with_nearly_dependent_functions_on_every_route() {
    let text =
        include_str!("../../tests/perf/acenes/benzene-cc-pvtz-energy/argo.toml").replace("cc-pvtz", "def2-tzvpp");
    let request = crate::input::parse(&text).unwrap();
    let enuc = request.molecule.nuclear_repulsion();
    let mut failures = Vec::new();
    let mut used = BTreeSet::new();
    for edge in
        crate::edges(crate::input::Theory::HartreeFock).iter().filter(|e| [Kind::Jk, Kind::Scf].contains(&e.output()))
    {
        // Where the errors are largest. (The slowest routes take minutes at each level.)
        for accuracy in [Accuracy::Screening] {
            let route = Route { force: &[edge.id()], memory: 16 << 30, fitting: true, ..Route::at(accuracy) };
            let t = std::time::Instant::now();
            let Some(out) = route.solve(&request, Kind::Scf) else { continue };
            used.insert(edge.id());
            let (steps, products) = super::second_order::tests::steps_made(enuc);
            let (ok, found) = match out.map(|s| s.value) {
                // Fitting changes the energy by about 1e-4 per atom at most.
                Ok(Value::Scf(r)) => ((r.energy + 230.785710).abs() < 1e-3, format!("E={:.8}", r.energy)),
                Ok(_) => unreachable!(),
                Err(e) => (false, e),
            };
            let line = format!(
                "{} {accuracy:?}: {found}, {steps} steps at once, {products} products, {:.1} s",
                edge.id(),
                t.elapsed().as_secs_f64()
            );
            println!("RESULT {line}");
            if !ok || steps > 0 {
                failures.push(line);
            }
        }
    }
    failures.extend(unused(&routes_to(&[Kind::Jk, Kind::Scf]), &used, &[]));
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// Issue #2: the Hessian of stretched N₂ on every route, whatever the planner would choose.
#[test]
fn hessians_with_a_zero_mode_agree_on_every_route() {
    let mut found: Vec<(String, faer::Mat<f64>)> = Vec::new();
    let mut failures = Vec::new();
    for edge in crate::edges(crate::input::Theory::HartreeFock).iter().filter(|e| e.output() == Kind::Hessian) {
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

/// Issue #8: the estimate of a closed shell counts its stability analysis on every route: it is above the one of the same
/// calculation if no closed shell were ever analysed.
#[test]
fn estimates_count_the_analysis_of_closed_shells_on_every_route() {
    // Naphthalene: in a small molecule, making the integrals hides the cost of the builds.
    let text =
        include_str!("../../tests/perf/acenes/naphthalene-cc-pvtz-energy/argo.toml").replace("cc-pvtz", "cc-pvdz");
    let request = crate::input::parse(&text).unwrap();
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    let mut given = request.given().unwrap();
    if !given.iter().any(|(k, _)| *k == Kind::AuxBasis) {
        let aux = crate::integrals::Basis::new(&request.molecule, crate::integrals::JKFIT).unwrap();
        given.push((Kind::AuxBasis, Value::Basis(aux)));
    }
    let time = |edge: &str, accuracy: Accuracy, analysed: bool| -> Option<f64> {
        super::second_order::NEVER_ANALYSED.set(!analysed);
        // The J/K routes in the plain SCF, whatever the planner would choose.
        let mut force = vec![edge.to_string()];
        if edge.starts_with("hf.jk.") {
            force.push("hf.scf".into());
        }
        let steering = Steering { force, ..Steering::default() };
        let planner = Planner::new(&edges, accuracy, 4 << 30, &steering).unwrap().with_cores(1);
        let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
        let plan = planner.solve(&shapes, &[Kind::Scf]).ok()?;
        Some(plan.steps.iter().find(|s| s.kind == Kind::Scf).unwrap().estimate.time_s)
    };
    let mut failures = Vec::new();
    for edge in edges.iter().filter(|e| [Kind::Jk, Kind::Scf].contains(&e.output())) {
        let mut applies = false;
        for accuracy in [Accuracy::Spectroscopic, Accuracy::Chemical] {
            let [Some(without), Some(with)] = [false, true].map(|analysed| time(edge.id(), accuracy, analysed)) else {
                continue;
            };
            applies = true;
            let line = format!("{} {accuracy:?}: {with:.3e} s, {without:.3e} s without the analysis", edge.id());
            println!("RESULT {line}");
            if with < 1.001 * without {
                failures.push(line);
            }
        }
        if !applies {
            failures.push(format!("{}: applies to no accuracy", edge.id()));
        }
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// Issue #71: the builds after second-order steps start from what each route may start from: fitted ones, which need a
/// density and no difference of two, from nothing. The hole of SH can turn, and the SCF ends with such steps in a solvent.
#[test]
fn builds_after_second_order_steps_are_whole_on_every_route() {
    let mut wrong = Vec::new();
    let mut used = BTreeSet::new();
    let mut request = crate::input::request_of("uhf/6-31g", "0 2", "S 0 0 0\nH 0 0 1.34");
    request.solvent = crate::solvent::named("water");
    let accuracy = Accuracy::Screening;
    let exact = Route { force: &["hf.scf", "hf.jk.s8"], ..Route::at(accuracy) }.scf(&request).0.energy;
    for route in routes_to(&[Kind::Jk, Kind::Scf]) {
        let steps = Route { force: &[route], fitting: true, ..Route::at(accuracy) };
        let Some(solution) = steps.solve(&request, Kind::Scf) else { continue };
        used.insert(route);
        let Value::Scf(r) = solution.unwrap().value else { panic!("not an SCF result") };
        let line = format!("{route} {accuracy:?}: {:+.1e}", r.energy - exact);
        println!("RESULT {line}");
        // Fitting changes the energy by about 1e-4.
        if (r.energy - exact).abs() > 3e-4 {
            wrong.push(line);
        }
    }
    wrong.extend(unused(&routes_to(&[Kind::Jk, Kind::Scf]), &used, CLOSED_SHELL));
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The stability analysis of an SCF solution with the signs of its orbitals, which mean nothing, changed at random
/// (but the same on every run). The result is a dummy.
struct Signs {
    patterns: u64,
}

impl Edge for Signs {
    fn id(&self) -> &'static str {
        "test.signs"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Basis, Kind::Overlap, Kind::Eri, Kind::Scf]
    }

    fn output(&self) -> Kind {
        Kind::Dipole
    }

    fn inner(&self) -> &'static [Kind] {
        &[Kind::Jk]
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let Shape::Scf { nbf, nocc, .. } = *inputs[3] else { return None };
        let density = Shape::Density { nbf, nocc, rank: nocc, scf_iterations: 1 };
        let jk = ctx.subplan(Kind::Jk, &[(Kind::Eri, inputs[2].clone()), (Kind::Density, density)], 1)?;
        Some((jk, Shape::Mat { n: 1 }))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [basis, s, eri, Value::Scf(r)] = inputs else { unreachable!() };
        let centers = Centers::new(basis.basis(), s.mat());
        let nocc: Vec<usize> = r.channels().iter().map(|c| c.1).collect();
        let focks = r.focks.as_ref().expect("an open shell");
        let (mut missed, mut products) = (Vec::new(), 0);
        for pattern in 0..self.patterns {
            let sign = |p: usize| {
                let h = (pattern * 1009 + p as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                if (h ^ (h >> 29)).wrapping_mul(0xbf58_476d_1ce4_e5b9) >> 63 == 0 { 1.0 } else { -1.0 }
            };
            let c = &r.mo_coeff;
            let c = Mat::from_fn(c.nrows(), c.ncols(), |m, p| sign(p) * c[(m, p)]);
            let o = Orbitals::new(vec![&c], &nocc, focks).surrounded(None, None)?;
            let mut jk = super::determinant::each(|ctx, d| {
                products += 1;
                let v = ctx.run_sub(Kind::Jk, &[(Kind::Eri, *eri), (Kind::Density, &Value::Mat(d.clone()))])?;
                Ok((v.jk().0.clone(), Some(v.jk().1.clone())))
            });
            let found = second_order::instability(ctx, &o, &centers, Integrals::Exact, &mut jk)?;
            if found.lowest > second_order::SOFT {
                missed.push(format!("{pattern}: {:.1e}", found.lowest));
            }
        }
        println!("RESULT missed by {} of {}, {products} builds", missed.len(), self.patterns);
        if missed.is_empty() { Ok(Value::Mat(Mat::zeros(1, 1))) } else { Err(missed.join(", ")) }
    }
}

/// Issue #80: the zero mode of stretched triplet N₂ is almost one rotation, whose curvature the energies of the
/// orbitals put at 1 hartree. The analysis found it or not by the signs of the orbitals: a saddle point can hide so, too.
#[test]
fn a_mode_hidden_by_the_orbital_energies_is_found_with_any_signs() {
    let mut edges = crate::edges(crate::input::Theory::HartreeFock);
    edges.push(Box::new(Signs { patterns: 400 }));
    let request = request(("rohf/def2-svp", "0 3", "N", 2.15), [1.0 / 3.0f64.sqrt(); 3]);
    let steering = Steering { force: vec!["hf.jk.s8".into()], ..Steering::default() };
    let planner = Planner::new(&edges, Accuracy::Chemical, 4 << 30, &steering).unwrap();
    let given = request.given().unwrap();
    let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
    let plan = planner.solve(&shapes, &[Kind::Dipole]).unwrap();
    println!("RESULT {:?}", plan.ids());
    planner.execute(&plan, given).unwrap();
}
