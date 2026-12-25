//! That the optimizer does not get worse: the geometries it needs on the cheap surfaces of
//! `potential.rs` must stay within the numbers recorded in `tests/geometry/limits.jsonl`, for free
//! optimizations and for constraints held and driven to a target.
//!
//! The way of an optimization is chaotic: a change in the last digit (another processor) may cost or save
//! some steps in a floppy molecule. So a single case may take a quarter and three more than recorded, the
//! sum over a set a tenth more. Every test writes what it found to `target/geometry/<test>.jsonl`, in the
//! format of the recorded numbers: after a change for the better, copy them.

use std::collections::HashMap;
use std::time::Instant;

use rayon::prelude::*;
use serde_json::{Value as Json, json};

use super::potential::ForceField;
use super::tests::{angle, cases, charges, dihedral, distance, largest, molecule};
use super::*;

const DIRECTORY: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/geometry");

/// Evaluations of one optimization, or what went wrong.
struct Run {
    case: String,
    task: String,
    result: Result<usize, String>,
    seconds: f64,
}

/// Fails if a run failed, or took more evaluations than recorded for its case and task.
fn compare(test: &str, mut runs: Vec<Run>) {
    runs.sort_by(|a, b| (&a.case, &a.task).cmp(&(&b.case, &b.task)));
    let text = std::fs::read_to_string(format!("{DIRECTORY}/limits.jsonl")).unwrap_or_default();
    let recorded: HashMap<(String, String), usize> = text
        .lines()
        .map(|l| serde_json::from_str::<Json>(l).unwrap())
        .map(|j| {
            let word = |k: &str| j[k].as_str().unwrap().to_string();
            ((word("case"), word("task")), j["geometries"].as_u64().unwrap() as usize)
        })
        .collect();
    let (mut wrong, mut found) = (Vec::new(), String::new());
    let (mut total, mut allowed) = (0, 0);
    for Run { case, task, result, seconds } in &runs {
        println!("{case:<34} {task:<16} {result:?} {seconds:.1} s");
        let n = match result {
            Ok(n) => *n,
            Err(e) => {
                wrong.push(format!("{case} {task}: {e}"));
                continue;
            }
        };
        found += &format!("{}\n", json!({ "case": case, "task": task, "geometries": n }));
        match recorded.get(&(case.clone(), task.clone())) {
            None => wrong.push(format!("{case} {task}: {n} geometries, but no number is recorded")),
            Some(&r) => {
                if n > r + r / 4 + 3 {
                    wrong.push(format!("{case} {task}: {n} geometries, {r} recorded"));
                }
                total += n;
                allowed += r;
            }
        }
    }
    let target = concat!(env!("CARGO_MANIFEST_DIR"), "/target/geometry");
    std::fs::create_dir_all(target).unwrap();
    std::fs::write(format!("{target}/{test}.jsonl"), found).unwrap();
    println!("{total} geometries, {allowed} recorded");
    if total > allowed + allowed / 10 {
        wrong.push(format!("{total} geometries in total, {allowed} recorded"));
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Every geometry of `set` converges within its limit, in internal coordinates.
fn free(test: &str, set: &str, chosen: impl Fn(&str) -> bool) {
    let names: Vec<String> = cases(set).into_iter().filter(|n| chosen(n)).collect();
    assert!(!names.is_empty());
    let runs = names.into_par_iter().map(|case| {
        let start = Instant::now();
        let (symbols, x) = molecule(&case);
        let mut ff = ForceField::new(&symbols, &x);
        let options = Options { check_minimum: false, ..Options::default() };
        let out = minimize(&mut ff, &charges(&symbols), &x, &[], &options);
        let result = out.and_then(|o| match (o.failure, o.coordinates) {
            (Some(why), _) => Err(why),
            (None, Coordinates::Cartesian) => Err("fell back to Cartesian coordinates".into()),
            (None, _) if largest(&ff.point(&o.x).gradient) > 1e-4 => Err("not at a stationary point".into()),
            _ => Ok(o.evaluations),
        });
        Run { case, task: "free".into(), result, seconds: start.elapsed().as_secs_f64() }
    });
    compare(test, runs.collect());
}

#[test]
fn small_cases_stay_within_their_limits() {
    free("small", "", |_| true);
}

#[test]
fn baker_set_stays_within_its_limits() {
    free("baker", "baker", |_| true);
}

/// The large ones of the set.
const LARGE: [&str; 3] = ["birkholz/azadirachtin", "birkholz/raffinose", "birkholz/sphingomyelin"];

#[test]
fn birkholz_schlegel_set_stays_within_its_limits() {
    free("birkholz", "birkholz", |n| !LARGE.contains(&n));
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn large_molecules_of_the_birkholz_schlegel_set_stay_within_their_limits() {
    free("birkholz-large", "birkholz", |n| LARGE.contains(&n));
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn geometric_set_stays_within_its_limits() {
    free("geometric", "geometric", |n| n != TRP_CAGE);
}

/// A protein of 304 atoms with many minima close to each other. Rounding (the number of threads) decides which
/// one it finds, in 390 to 510 geometries, sometimes with the help of Cartesian coordinates: no limit but the
/// optimizer's own.
const TRP_CAGE: &str = "geometric/trp-cage";

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn a_small_protein_converges() {
    let (symbols, x) = molecule(TRP_CAGE);
    let mut ff = ForceField::new(&symbols, &x);
    let options = Options { check_minimum: false, ..Options::default() };
    let out = minimize(&mut ff, &charges(&symbols), &x, &[], &options).unwrap();
    println!("{} geometries, {:?}", out.evaluations, out.coordinates);
    assert_eq!(out.failure, None);
    assert!(largest(&ff.point(&out.x).gradient) <= 1e-4);
}

// --- constraints --------------------------------------------------------------------------------

fn value(x: &[f64], w: &Internal) -> f64 {
    match *w {
        Internal::Distance(i, j) => distance(x, i, j),
        Internal::Angle(i, j, k) => angle(x, i, j, k).to_radians(),
        Internal::Dihedral(i, j, k, l) => dihedral(x, i, j, k, l).to_radians(),
        Internal::Component(i, d) => x[3 * i + d],
    }
}

/// b − a, the shorter way round for torsions.
fn difference(w: &Internal, a: f64, b: f64) -> f64 {
    let d = b - a;
    if matches!(w, Internal::Dihedral(..)) { d.sin().atan2(d.cos()) } else { d }
}

/// A coordinate of every kind that can be changed on its own, and by how much: a bond that is in no ring
/// (by 0.4 bohr), an angle at its end and a torsion about such a bond (by 15 and 70 degrees), and a
/// position (by 0.5 bohr).
fn coordinates(symbols: &[String], x: &[f64]) -> Vec<(&'static str, Internal, f64)> {
    let n = symbols.len();
    let c = coords::Coords::build(&charges(symbols), x, &[], None);
    let bridge = |b: (usize, usize)| {
        let b = (b.0.min(b.1), b.0.max(b.1));
        let rest: Vec<_> = c.bonds.iter().copied().filter(|&o| o != b).collect();
        c.bonds.contains(&b) && coords::fragments(n, &rest).1 > coords::fragments(n, &c.bonds).1
    };
    let bonded = |i: usize, j: usize| c.bonds.contains(&(i.min(j), i.max(j)));
    // (Chains that are about to become linear have neither.)
    let bent = |i: usize, j: usize, k: usize| angle(x, i, j, k) < 135.0;
    let mut found = Vec::new();
    let find = |f: &dyn Fn(&coords::Primitive) -> Option<Internal>| c.primitives.iter().find_map(f);
    if let Some(w) = find(&|p| match *p {
        coords::Primitive::Distance(i, j) if bridge((i, j)) => Some(Internal::Distance(i, j)),
        _ => None,
    }) {
        found.push(("distance", w, 0.4));
    }
    if let Some(w) = find(&|p| match *p {
        coords::Primitive::Angle(i, j, k) if bridge((i, j)) && bent(i, j, k) => Some(Internal::Angle(i, j, k)),
        _ => None,
    }) {
        found.push(("angle", w, 15f64.to_radians()));
    }
    if let Some(w) = find(&|p| match *p {
        coords::Primitive::Dihedral(i, j, k, l)
            if bridge((j, k)) && bonded(i, j) && bonded(k, l) && bent(i, j, k) && bent(j, k, l) =>
        {
            Some(Internal::Dihedral(i, j, k, l))
        }
        _ => None,
    }) {
        found.push(("dihedral", w, 70f64.to_radians()));
    }
    found.push(("position", Internal::Component(0, 1), 0.5));
    found
}

/// What is wrong with the result of an optimization with `constraints`: every value has to be met, and
/// the gradient left has to be that of the constraints times their forces.
fn verify(ff: &ForceField, start: &[f64], constraints: &[Constraint], out: &Outcome) -> Result<usize, String> {
    if let Some(why) = &out.failure {
        return Err(why.clone());
    }
    let mut g = ff.point(&out.x).gradient;
    for (c, &(reported, force)) in constraints.iter().zip(&out.constraints) {
        let goal = c.target.unwrap_or(value(start, &c.what));
        let miss = difference(&c.what, goal, value(&out.x, &c.what));
        if miss.abs() > 1e-5 || difference(&c.what, goal, reported).abs() > 1e-5 {
            return Err(format!("{:?} misses its value by {miss:.1e}", c.what));
        }
        for i in c.what.atoms() {
            for k in 3 * i..3 * i + 3 {
                let at = |h: f64| {
                    let mut y = out.x.clone();
                    y[k] += h;
                    value(&y, &c.what)
                };
                g[k] -= force * difference(&c.what, at(-1e-5), at(1e-5)) / 2e-5;
            }
        }
    }
    let left = largest(&g);
    if left > 1.2e-4 { Err(format!("{left:.1e} of the gradient is not the constraints'")) } else { Ok(out.evaluations) }
}

/// In every molecule of `set` with that many atoms, a coordinate of every kind is held, and driven to a target; then all of them
/// together.
fn constrained(test: &str, set: &str, sizes: std::ops::Range<usize>) {
    let mut tasks = Vec::new();
    for case in cases(set) {
        let (symbols, x) = molecule(&case);
        if !sizes.contains(&symbols.len()) {
            continue;
        }
        let mut found = coordinates(&symbols, &x);
        // (Its atoms end in line, where the torsion does not exist: see `tests.rs`.)
        found.retain(|f| case != "acetylene-cis" || f.0 != "dihedral");
        let hold = |w: Internal| Constraint { what: w, target: None };
        let drive = |w: Internal, by: f64| Constraint { what: w, target: Some(value(&x, &w) + by) };
        for &(kind, w, by) in &found {
            tasks.push((case.clone(), format!("hold {kind}"), vec![hold(w)]));
            tasks.push((case.clone(), format!("drive {kind}"), vec![drive(w, by)]));
        }
        if found.len() >= 3 {
            tasks.push((case.clone(), "hold all".into(), found.iter().map(|f| hold(f.1)).collect()));
            tasks.push((case.clone(), "drive all".into(), found.iter().map(|f| drive(f.1, f.2)).collect()));
        }
    }
    let runs = tasks.into_par_iter().map(|(case, task, constraints)| {
        let start = Instant::now();
        let (symbols, x) = molecule(&case);
        let mut ff = ForceField::new(&symbols, &x);
        let options = Options { check_minimum: false, ..Options::default() };
        let result = minimize(&mut ff, &charges(&symbols), &x, &constraints, &options)
            .and_then(|out| verify(&ff, &x, &constraints, &out));
        Run { case, task, result, seconds: start.elapsed().as_secs_f64() }
    });
    compare(test, runs.collect());
}

#[test]
fn constraints_are_met_within_the_limits_of_small_cases() {
    constrained("small-constraints", "", 3..32);
}

#[test]
fn constraints_are_met_within_the_limits_of_the_baker_set() {
    constrained("baker-constraints", "baker", 3..32);
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn constraints_are_met_within_the_limits_of_larger_cases() {
    constrained("larger-constraints", "", 32..200);
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn constraints_are_met_within_the_limits_of_the_birkholz_schlegel_set() {
    constrained("birkholz-constraints", "birkholz", 3..200);
}

/// Not a test: the progress of one run of `constrained`, ARGO_OPT_CASE with all constraints held, or
/// driven with ARGO_OPT_DRIVE set.
#[test]
#[ignore]
fn report_constrained() {
    struct Loud(ForceField);
    impl Surface for Loud {
        fn evaluate(&mut self, x: &[f64]) -> Result<Point, String> {
            self.0.evaluate(x)
        }
        fn progress(&mut self, line: &str) {
            println!("{line}");
        }
    }
    let Ok(case) = std::env::var("ARGO_OPT_CASE") else { return };
    let drive = std::env::var("ARGO_OPT_DRIVE").is_ok();
    let (symbols, x) = molecule(&case);
    let target = |w: &Internal, by: f64| drive.then(|| value(&x, w) + by);
    let constraints: Vec<Constraint> =
        coordinates(&symbols, &x).iter().map(|f| Constraint { what: f.1, target: target(&f.1, f.2) }).collect();
    let mut surface = Loud(ForceField::new(&symbols, &x));
    let options = Options { check_minimum: false, ..Options::default() };
    let out = minimize(&mut surface, &charges(&symbols), &x, &constraints, &options).unwrap();
    println!("{constraints:?}\n{:?} {:?}", out.constraints, verify(&surface.0, &x, &constraints, &out));
}
