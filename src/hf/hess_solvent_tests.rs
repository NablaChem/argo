//! Hessians in a solvent on every route of the planner: slopes of the gradients of the route's own energy, the same with
//! every reaction field and however the work is split, those of PySCF, estimates that count the solvent, and the
//! vibrations made from them.

use std::sync::atomic::Ordering;

use faer::Mat;

use super::routes::{Route, unused};
use super::solvent_tests::{WATER, slopes, wet};
use crate::input::Request;
use crate::planner::{Accuracy, Kind, Model, Planner, Shape, Steering, Value};
use crate::prop::Property;

/// The Hessian by a route with the derivatives of the dipole, and the model of its energy.
fn hessian(request: &Request, accuracy: Accuracy, force: &[&str]) -> Option<(Mat<f64>, Mat<f64>, Model)> {
    let route = Route { force, fitting: true, memory: 4 << 30, ..Route::at(accuracy) };
    let found = route.solve(request, Kind::Hessian)?.unwrap_or_else(|e| panic!("{force:?}: {e}"));
    assert!(found.ids.iter().any(|i| i.starts_with("solvent.")), "{force:?}: {:?}", found.ids);
    let Value::Hessian { hessian, dipole, model, .. } = found.value else { unreachable!() };
    Some((hessian, dipole, model))
}

/// Every edge that makes a Hessian of the ground state.
fn hessian_routes() -> Vec<&'static str> {
    let ids: Vec<_> = crate::edges(crate::input::Theory::HartreeFock)
        .iter()
        .filter(|e| e.output() == Kind::Hessian)
        .map(|e| e.id())
        .collect();
    assert!(ids.len() >= 9);
    ids
}

/// Molecules and ions of every reference in polar and nonpolar solvents.
const CASES: [(&str, &str, &str); 4] = [
    ("rhf/6-31g", "0 1", "water"),
    ("rhf/6-31g", "0 1", "n-hexane"),
    ("uhf/6-31g", "1 2", "water"),
    ("rohf/6-31g", "1 2", "n-hexane"),
];

/// How far the Hessian moves nothing when all moves together.
fn together(h: &Mat<f64>) -> f64 {
    let sum = |x: usize, k: usize| (k..h.nrows()).step_by(3).map(|y| h[(y, x)]).sum::<f64>().abs();
    (0..3 * h.ncols()).map(|i| sum(i / 3, i % 3)).fold(0.0, f64::max)
}

/// The Hessian of the routes with an id that is `wanted` is symmetric and the slope of the gradient of its own energy.
fn hessians_are_slopes(cases: &[(&str, &str, &str)], coordinates: &[usize], wanted: impl Fn(&str) -> bool) {
    let mut wrong = Vec::new();
    crate::integrals::eri_grid::SINGLE_GRID.set(true);
    for (method, state, solvent) in cases {
        let request = wet(method, state, WATER, solvent);
        // (Of every model and accuracy.)
        let mut known: Vec<((Model, Accuracy), Vec<Vec<f64>>)> = Vec::new();
        for id in hessian_routes().into_iter().filter(|id| wanted(id)) {
            let mut used = 0;
            for accuracy in [Accuracy::Spectroscopic, Accuracy::Chemical] {
                let Some((h, _, model)) = hessian(&request, accuracy, &[id]) else { continue };
                used += 1;
                let gradient = match model {
                    Model::HF_EXACT => "hf.grad.exact",
                    Model::HF_FITTED => "hf.grad.df",
                    Model::HF_SEMINUMERICAL => "hf.grad.snk",
                    _ => unreachable!("Hartree-Fock"),
                };
                if !known.iter().any(|(of, _)| *of == (model, accuracy)) {
                    // (Small steps: the third derivatives of the switching function have jumps.)
                    let step = if model == Model::HF_SEMINUMERICAL { 3e-3 } else { 1e-3 };
                    let slope = |&x: &usize| {
                        let at = |h: f64| {
                            let mut r = request.clone();
                            r.molecule.keep_frame();
                            r.molecule.coords_bohr[x / 3][x % 3] += h;
                            slopes(&r, accuracy, &[gradient]).unwrap().1
                        };
                        let [p, m, pp, mm] = [step, -step, 2.0 * step, -2.0 * step].map(at);
                        (0..9).map(|y| (8.0 * (p[y] - m[y]) - pp[y] + mm[y]) / (12.0 * step)).collect()
                    };
                    let slopes = super::jk_snk::tightly(|| coordinates.iter().map(slope).collect());
                    known.push(((model, accuracy), slopes));
                }
                let expected = &known.iter().find(|(of, _)| *of == (model, accuracy)).unwrap().1;
                let off = |(&x, e): (&usize, &Vec<f64>)| (0..9).map(|y| (h[(x, y)] - e[y]).abs()).fold(0.0, f64::max);
                let worst = coordinates.iter().zip(expected).map(off).fold(0.0, f64::max);
                let skew = (&h - h.transpose()).norm_max();
                let line = format!(
                    "{method} {state} {solvent} {accuracy:?} {id}: {worst:.1e}, not symmetric {skew:.1e}, sums {:.1e}",
                    together(&h)
                );
                println!("RESULT {line}");
                // (What is below the threshold of K changes one of a density at a time by 2e-5, and its sums; one of blocks by 5e-6.)
                let allowed = if model == Model::HF_SEMINUMERICAL { [2e-5, 5e-5] } else { [1e-5, 1e-6] };
                if worst > allowed[0] || skew > 1e-7 || together(&h) > allowed[1] {
                    wrong.push(line);
                }
            }
            if used == 0 {
                // Those with a dense matrix are for closed shells.
                assert!(!method.starts_with("rhf") && !id.contains('k') && !id.contains("snk"), "{method}: {id}");
            }
        }
    }
    crate::integrals::eri_grid::SINGLE_GRID.set(false);
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn hessians_are_slopes_in_a_solvent() {
    hessians_are_slopes(&CASES[..1], &[5], |id| id.contains("exact"));
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn hessians_are_slopes_in_a_solvent_on_every_route() {
    hessians_are_slopes(&CASES, &[1, 5, 6], |_| true);
}

/// Whatever makes the reaction field, and whatever the batches, the Hessian is the same at the accuracy of the level.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn hessians_agree_for_every_reaction_field() {
    let fields: Vec<_> = crate::edges(crate::input::Theory::HartreeFock)
        .iter()
        .filter(|e| e.output() == Kind::ReactionField)
        .map(|e| e.id())
        .collect();
    let mut used = std::collections::BTreeSet::new();
    for (method, state, solvent) in [CASES[0], CASES[2]] {
        let request = wet(method, state, WATER, solvent);
        for (accuracy, allowed) in
            [(Accuracy::Spectroscopic, 1e-6), (Accuracy::Chemical, 1e-5), (Accuracy::Screening, 1e-3)]
        {
            for id in hessian_routes() {
                let mut first: Option<Mat<f64>> = None;
                for field in &fields {
                    let Some((h, ..)) = hessian(&request, accuracy, &[id, field]) else { continue };
                    used.extend([id, *field]);
                    let first = first.get_or_insert_with(|| h.clone());
                    let off = (&h - &*first).norm_max();
                    println!("RESULT {method} {accuracy:?} {id} {field}: {off:.1e}");
                    assert!(off < allowed, "{method} {accuracy:?} {id} {field}: {off:e}");
                }
                let Some(first) = first else { continue };
                super::hess_cphf::TEST_ATOMS_PER_PASS.store(1, Ordering::Relaxed);
                let split = hessian(&request, accuracy, &[id]);
                super::hess_cphf::TEST_ATOMS_PER_PASS.store(0, Ordering::Relaxed);
                let off = (&split.unwrap().0 - &first).norm_max();
                assert!(off < allowed, "{method} {accuracy:?} {id} in passes: {off:e}");
            }
        }
    }
    let all = [hessian_routes(), fields].concat();
    let never = unused(&all, &used, &[]);
    assert!(never.is_empty(), "{never:?}");
}

/// Hessians in a solvent against PySCF: neutral and charged, RHF, UHF and ROHF, polar and nonpolar solvents.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn hessians_match_pyscf() {
    let mut wrong = Vec::new();
    let mut compared = 0;
    for case in crate::reference::load("solvent").iter().filter(|c| c.values.contains_key("hessian_0_0")) {
        let (h, ..) = hessian(&case.request(), Accuracy::Spectroscopic, &[]).expect("a plan");
        let mut worst = 0.0f64;
        for x in 0..h.nrows() {
            for y in x..h.ncols() {
                worst = worst.max((h[(x, y)] - case.value(&format!("hessian_{x}_{y}"), "pyscf")).abs());
                compared += 1;
            }
        }
        println!("RESULT {}: {worst:.1e}", case.name);
        // (With ROHF they are differences of gradients.)
        if worst > if case.name.ends_with("rohf") { 3e-6 } else { 5e-7 } {
            wrong.push(format!("{}: {worst:e}", case.name));
        }
    }
    assert!(wrong.is_empty() && compared > 100, "{compared} {wrong:#?}");
}

/// The estimate of every route counts the solvent, in time and memory: the derivatives at fixed orbitals, and, where the
/// response is iterative, every build.
#[test]
fn estimates_of_hessians_count_the_solvent() {
    let text = include_str!("../../tests/perf/acenes/naphthalene-cc-pvtz-energy/argo.toml").replace("cc-pvtz", "6-31g");
    let gas = Request { solvent: None, ..crate::input::parse(&text).unwrap() };
    let water = Request { solvent: crate::solvent::named("water"), ..gas.clone() };
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    for id in hessian_routes() {
        let step = |request: &Request, memory: u64| {
            let steering = Steering { force: vec![id.into()], ..Default::default() };
            let planner = Planner::new(&edges, Accuracy::Chemical, memory, &steering).unwrap().with_cores(1);
            let shapes: Vec<_> = request.given().unwrap().iter().map(|(k, v)| (*k, v.shape())).collect();
            let plan = planner.solve(&shapes, &[Kind::Hessian]).ok()?;
            let field =
                plan.steps.iter().find_map(|s| if let Shape::Scf { field, .. } = &s.shape { *field } else { None });
            Some((plan.steps.into_iter().find(|s| s.kind == Kind::Hessian).unwrap().estimate, field))
        };
        let ((gas, none), (wet, field)) = (step(&gas, 16 << 30).unwrap(), step(&water, 16 << 30).unwrap());
        assert!(none.is_none());
        let (more, field) = (wet.time_s - gas.time_s, field.expect("a field"));
        let fixed = field.hessian(18, 1);
        let builds = (more - fixed) / (54.0 / 24.0 * field.response(24, 1));
        println!("RESULT {id}: {:.2} s, {more:.2} s more in water, fixed {fixed:.2}, builds {builds:.1}", gas.time_s);
        assert!(more > fixed, "{id}: {more}");
        if id.contains(".cphf") || id.contains(".block") || id.contains(".snk") {
            assert!(builds > 3.0 && builds < 12.0, "{id}: {builds}");
        }
        assert!(wet.memory_bytes >= field.hessian_bytes(18, 1), "{id}");
        // Never a plan that takes more than there is.
        for gib in [1, 2, 4] {
            if let Some((e, field)) = step(&water, gib << 30) {
                assert!(e.memory_bytes + field.unwrap().bytes() <= gib << 30, "{id}: {gib} GiB");
            }
        }
    }
}

/// The surface turns with the molecule, so rotations are no vibrations and the frequencies are the same in any orientation.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn vibrations_do_not_depend_on_the_orientation() {
    let of = |request: &Request| {
        let route = Route { memory: 4 << 30, ..Route::at(Accuracy::Spectroscopic) };
        let Value::Property(Property::Vibrations(v), _) =
            route.solve(request, Kind::Frequencies).unwrap().unwrap().value
        else {
            unreachable!()
        };
        v.wavenumbers
    };
    let request = wet("rhf/6-31g", "0 1", "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n", "water");
    let first = of(&request);
    assert_eq!(first.len(), 3);
    for (axis, angle) in [(0, 0.4f64), (1, 1.1), (2, 0.7)] {
        let mut turned = request.clone();
        for r in &mut turned.molecule.coords_bohr {
            let (i, j) = ((axis + 1) % 3, (axis + 2) % 3);
            (r[i], r[j]) = (angle.cos() * r[i] - angle.sin() * r[j], angle.sin() * r[i] + angle.cos() * r[j]);
        }
        let found = of(&turned);
        println!("RESULT {first:.2?} {found:.2?}");
        assert_eq!(found.len(), 3);
        assert!(first.iter().zip(&found).all(|(a, b)| *a > 0.0 && (a - b).abs() < 1e-3), "{first:?} {found:?}");
    }
}
