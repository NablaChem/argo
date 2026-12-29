//! Estimates against measured times of whole routes, each forced in turn (`route_times`).

use std::collections::BTreeSet;
use std::io::Write;

use super::tests::functional;
use crate::hf::routes::routes_with;
use crate::planner::{Accuracy, Kind, Plan, Planner, Steering, Value};

/// Every step of a plan with its path, estimated seconds and the number of times the whole plan repeats it.
fn flat(plan: &Plan, path: &[&'static str], times: f64, out: &mut Vec<(Vec<&'static str>, f64)>) {
    for s in &plan.steps {
        let here = [path, &[s.id]].concat();
        out.push((here.clone(), s.estimate.time_s * times));
        for (_, p, n) in &s.sub {
            flat(p, &here, times * *n as f64, out);
        }
    }
}

/// Forces each edge of the energy, the gradient or the second derivatives in turn, on the molecules of the files
/// `ARGO_CAL_FILES` (first line: charge and multiplicity; then atoms in angstrom), the bases `ARGO_CAL_BASES`, the
/// functionals `ARGO_CAL_FUNCS`, the targets `ARGO_CAL_KINDS` (scf, gradient, hessian) and the cores `ARGO_CAL_CORES`.
/// One line for every step goes to `ARGO_CAL_OUT`; lines of cases that are there already are not made again.
/// Skipped: plans with more than `ARGO_CAL_MAX` (200) seconds estimated.
#[test]
#[ignore = "measurement"]
fn route_times() {
    let var = |k: &str, d: &str| std::env::var(k).unwrap_or(d.into());
    let list = |k: &str, d: &str| var(k, d).split(',').map(String::from).collect::<Vec<_>>();
    let out = var("ARGO_CAL_OUT", "times.tsv");
    let max: f64 = var("ARGO_CAL_MAX", "200").parse().unwrap();
    let done = std::fs::read_to_string(&out).unwrap_or_default();
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(&out).unwrap();
    for path in list("ARGO_CAL_FILES", "") {
        let text = std::fs::read_to_string(&path).unwrap();
        let (state, atoms) = text.split_once('\n').unwrap();
        let mol = path.rsplit('/').next().unwrap().trim_end_matches(".xyz").to_string();
        let open = state.trim().ends_with(|c| c != '1');
        for basis in list("ARGO_CAL_BASES", "def2-svp") {
            for func in list("ARGO_CAL_FUNCS", "pbe") {
                let method = if open { "uks" } else { "rks" };
                let toml = crate::input::text_of(&format!("{method}/{basis}"), state.trim(), atoms);
                let request = crate::input::parse(&format!("functional = \"{func}\"\n{toml}")).unwrap();
                let (natm, nbf) =
                    (request.molecule.natm(), crate::integrals::Basis::new(&request.molecule, &basis).unwrap().nbf);
                let f = functional(&func);
                for kind in list("ARGO_CAL_KINDS", "scf") {
                    let (target, of) = match kind.as_str() {
                        "scf" => (Kind::Scf, vec![Kind::Scf, Kind::Coulomb, Kind::Xc]),
                        "gradient" => (Kind::Gradient, vec![Kind::Gradient]),
                        _ => (Kind::Hessian, vec![Kind::Hessian]),
                    };
                    let mut seen: BTreeSet<(usize, String)> = BTreeSet::new();
                    for cores in list("ARGO_CAL_CORES", "1") {
                        let cores: usize = cores.parse().unwrap();
                        for id in routes_with(f, &of) {
                            let key = format!("{mol}\t{basis}\t{func}\t{kind}\t{cores}\t{id}\t");
                            if done.lines().any(|l| l.starts_with(&key)) {
                                continue;
                            }
                            let edges = crate::edges(request.theory());
                            let steering = Steering { force: vec![id.to_string()], forbid: vec![] };
                            let Ok(planner) = Planner::new(&edges, Accuracy::Chemical, 40 << 30, &steering) else {
                                continue;
                            };
                            let planner = planner.with_cores(cores);
                            let given = request.given().unwrap();
                            let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
                            let Ok(plan) = planner.solve(&shapes, &[target]) else { continue };
                            if !plan.ids().contains(&id) {
                                continue;
                            }
                            let ids = plan.ids().join("+");
                            if !seen.insert((cores, ids.clone())) {
                                continue;
                            }
                            if plan.cost().time_s > max {
                                writeln!(file, "{key}SKIPPED\t{:.1}\t{natm}\t{nbf}", plan.cost().time_s).unwrap();
                                continue;
                            }
                            let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
                            let load = load.split(' ').next().unwrap_or("").to_string();
                            let start = std::time::Instant::now();
                            let result = planner.execute(&plan, given);
                            let wall = start.elapsed().as_secs_f64();
                            let mut steps = Vec::new();
                            flat(&plan, &[], 1.0, &mut steps);
                            let timings = planner.timings();
                            if let Err(e) = &result {
                                writeln!(file, "{key}FAILED\t{e}").unwrap();
                                continue;
                            }
                            writeln!(file, "{key}TOTAL\t{:.4}\t{wall:.4}\t{natm}\t{nbf}\t{load}", plan.cost().time_s)
                                .unwrap();
                            for (p, est) in steps {
                                let runs: Vec<f64> = timings.iter().filter(|(q, _)| *q == p).map(|(_, t)| *t).collect();
                                let name = p.join("/");
                                let top = p.len() == 1;
                                writeln!(
                                    file,
                                    "{key}STEP\t{name}\t{est:.4}\t{:.4}\t{}\t{}\t{natm}\t{nbf}\t{load}\t{top}",
                                    runs.iter().sum::<f64>(),
                                    runs.len(),
                                    p.last().unwrap()
                                )
                                .unwrap();
                            }
                            file.flush().unwrap();
                        }
                    }
                }
            }
        }
    }
    let _ = Value::Basis;
}

/// Which edges plans choose: every molecule of the files of the directory `ARGO_CAL_MOLS`, with bases, functionals,
/// targets, accuracies, cores and memories; only planned. One line for each plan goes to `ARGO_CAL_OUT`.
#[test]
#[ignore = "measurement"]
fn chosen_routes() {
    use rayon::prelude::*;
    let dir = std::env::var("ARGO_CAL_MOLS").unwrap();
    let out = std::env::var("ARGO_CAL_OUT").unwrap();
    let mut file = std::fs::File::create(&out).unwrap();
    let mut names: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
    names.sort();
    let bases = ["sto-3g", "def2-svp", "def2-tzvp", "cc-pvtz", "cc-pvqz"];
    for path in names {
        let mol = path.file_stem().unwrap().to_string_lossy().to_string();
        let text = std::fs::read_to_string(&path).unwrap();
        let (state, atoms) = text.split_once('\n').unwrap();
        let open = !state.trim().ends_with('1');
        for basis in bases {
            for func in ["svwn", "pbe", "pbe0"] {
                let method = if open { "uks" } else { "rks" };
                let toml = crate::input::text_of(&format!("{method}/{basis}"), state.trim(), atoms);
                let Ok(request) = crate::input::parse(&format!("functional = \"{func}\"\n{toml}")) else { continue };
                if crate::integrals::Basis::new(&request.molecule, basis).is_err() {
                    continue;
                }
                let given = request.given().unwrap();
                let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
                let edges = crate::edges(request.theory());
                let mut cases = Vec::new();
                for (kind, target) in [("energy", Kind::Scf), ("forces", Kind::Gradient), ("hessian", Kind::Hessian)] {
                    for acc in [Accuracy::Screening, Accuracy::Chemical, Accuracy::Spectroscopic] {
                        for cores in [1usize, 8, 64] {
                            for gb in [1u64, 16, 64, 500] {
                                cases.push((kind, target, acc, cores, gb));
                            }
                        }
                    }
                }
                let lines: Vec<String> = cases
                    .par_iter()
                    .map(|&(kind, target, acc, cores, gb)| {
                        let key = format!("{mol}\t{basis}\t{func}\t{kind}\t{acc:?}\t{cores}\t{gb}\t");
                        let planned = Planner::new(&edges, acc, gb << 30, &Steering::default())
                            .map_err(|e| format!("{e:?}"))
                            .and_then(|p| p.with_cores(cores).solve(&shapes, &[target]).map_err(|e| format!("{e:?}")));
                        match planned {
                            Ok(plan) => {
                                let ids: Vec<_> = plan.ids().into_iter().filter(|i| i.starts_with("ks.")).collect();
                                format!("{key}{}\t{:.3}", ids.join("+"), plan.cost().time_s)
                            }
                            Err(e) => format!("{key}NOPLAN\t{}", e.lines().next().unwrap_or("")),
                        }
                    })
                    .collect();
                writeln!(file, "{}", lines.join("\n")).unwrap();
            }
        }
    }
}

/// The terms of `grid_time` for the files `ARGO_CAL_FILES:basis` against the time of building the grids, on one core.
#[test]
#[ignore = "measurement"]
fn grid_terms() {
    use crate::integrals::{SECONDS_PER_FLOP, eri_grid};
    for file in std::env::var("ARGO_CAL_FILES").unwrap().split(',') {
        let (path, basis) = file.split_once(':').unwrap();
        let text = std::fs::read_to_string(path).unwrap();
        let (state, atoms) = text.split_once('\n').unwrap();
        let toml = crate::input::text_of(&format!("rks/{basis}"), state.trim(), atoms);
        let request = crate::input::parse(&format!("functional = \"pbe0\"\n{toml}")).unwrap();
        let (mol, b) = (&request.molecule, crate::integrals::Basis::new(&request.molecule, basis).unwrap());
        let acc = Accuracy::Chemical;
        let (ms, bs) = (Value::Molecule(mol.clone()).shape(), Value::Basis(b.clone()).shape());
        let ([_, _], setup) = eri_grid::expected_points(acc, false, &ms, &bs).unwrap();
        let (n, natm) = (b.nbf as f64, mol.natm() as f64);
        let local = n * eri_grid::near(natm) / natm;
        let t = std::time::Instant::now();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let g = pool.install(|| eri_grid::ExchangeGrid::new(mol, &b, acc, true, false).unwrap());
        let took = t.elapsed().as_secs_f64();
        let p = setup as f64;
        println!(
            "TERMS {path} {basis}: took {took:.3} expected {:.3}; points {:?} tried {setup}; local {local:.0}; inverse {:.3} gram {:.3} values {:.3} cells {:.3}",
            eri_grid::grid_time(setup, n, natm),
            g.points(),
            SECONDS_PER_FLOP * 6.0 * n * n * n,
            SECONDS_PER_FLOP * 2.0 * p * local * local,
            2.5e-8 * p * local,
            crate::xc::plan::SECONDS_PER_SHARE * p * crate::xc::plan::steps(natm)
        );
    }
}

/// By what factor edges lose at their best: for the edges of `ARGO_CAL_EDGES` (comma separated), the smallest ratio of
/// the time of the plan with the edge forced to that of the planner's choice, over the molecules of `ARGO_CAL_MOLS`.
#[test]
#[ignore = "measurement"]
fn lost_by() {
    let dir = std::env::var("ARGO_CAL_MOLS").unwrap();
    let mut names: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
    names.sort();
    for id in std::env::var("ARGO_CAL_EDGES").unwrap().split(',') {
        let mut best: Option<(f64, String)> = None;
        for path in &names {
            let mol = path.file_stem().unwrap().to_string_lossy().to_string();
            let text = std::fs::read_to_string(path).unwrap();
            let (state, atoms) = text.split_once('\n').unwrap();
            let open = !state.trim().ends_with('1');
            for basis in ["sto-3g", "def2-svp", "def2-tzvp", "cc-pvqz"] {
                for func in ["svwn", "pbe", "pbe0"] {
                    let toml = crate::input::text_of(
                        &format!("{}/{basis}", if open { "uks" } else { "rks" }),
                        state.trim(),
                        atoms,
                    );
                    let Ok(request) = crate::input::parse(&format!("functional = \"{func}\"\n{toml}")) else {
                        continue;
                    };
                    if crate::integrals::Basis::new(&request.molecule, basis).is_err() {
                        continue;
                    }
                    let given = request.given().unwrap();
                    let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
                    let edges = crate::edges(request.theory());
                    for target in [Kind::Scf, Kind::Gradient, Kind::Hessian] {
                        for cores in [1usize, 8, 64] {
                            for gb in [16u64, 500] {
                                let time = |steering: &Steering| {
                                    let p = Planner::new(&edges, Accuracy::Chemical, gb << 30, steering).ok()?;
                                    let plan = p.with_cores(cores).solve(&shapes, &[target]).ok()?;
                                    Some((plan.cost().time_s, plan.ids()))
                                };
                                let Some((t0, _)) = time(&Steering::default()) else { continue };
                                let forced = Steering { force: vec![id.to_string()], forbid: vec![] };
                                let Some((t1, ids)) = time(&forced) else { continue };
                                if !ids.contains(&id) {
                                    continue;
                                }
                                let r = t1 / t0;
                                if best.as_ref().is_none_or(|b| r < b.0) {
                                    best = Some((r, format!("{mol} {basis} {func} {target:?} {cores} cores {gb} GB")));
                                }
                            }
                        }
                    }
                }
            }
        }
        println!("LOST {id}: {best:?}");
    }
}
