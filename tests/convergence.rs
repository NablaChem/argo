//! SCF convergence: every input in `tests/convergence/<set>/` must converge.
//!
//! Not part of `cargo test` (`test = false` in Cargo.toml): the sets are large. `make scf` runs it,
//! and only when files of the SCF changed since `BASE` (see the Makefile).
//!
//! Each input is run with `argo run … --max-cores 1`, several at a time (`ARGO_SCF_JOBS`, default
//! one per core). A case passes when argo reports success, the solution is a doublet-or-higher
//! with the electron counts of the input, and ⟨S²⟩ is finite. Where the set has `reference.txt`
//! (final energies of converged runs of other codes), argo's energy must not lie above any of them
//! by more than [`ABOVE`]: the default accuracy fits J and K, which is within 3e-4 Eh of the exact
//! energy, and a higher energy than a converged run means argo stopped in a worse solution. Lower is
//! fine (and often found: the others' converged runs are sometimes saddle points or higher minima).
//! The summary (cases, iterations, the slowest) is printed and written to
//! `target/scf/<set>.jsonl`, one line per case.
//!
//! `ARGO_SCF_ONLY=text` runs the cases whose name contains the text (a quick look).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// How far above a reference energy (Eh) argo's may be.
const ABOVE: f64 = 5e-4;

struct Outcome {
    name: String,
    wall_s: f64,
    iterations: u64,
    energy: f64,
    s2: f64,
    problem: Option<String>,
}

fn cases(set: &str) -> Vec<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/convergence").join(set);
    let mut inputs: Vec<PathBuf> =
        std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|x| x == "inp")).collect();
    inputs.sort();
    if let Ok(text) = std::env::var("ARGO_SCF_ONLY") {
        inputs.retain(|p| p.file_name().unwrap().to_string_lossy().contains(&text));
    }
    assert!(!inputs.is_empty(), "no inputs in {}", dir.display());
    inputs
}

/// The electron count of the input: a nuclear charge sum less the charge.
fn electrons(input: &str) -> Option<i64> {
    let mut lines = input.lines().skip(1);
    let charge: i64 = lines.next()?.split_whitespace().next()?.parse().ok()?;
    let z = |s: &str| ["H", "He", "Li", "Be", "B", "C", "N", "O", "F"].iter().position(|e| e.eq_ignore_ascii_case(s)).map(|p| p as i64 + 1);
    let mut total = 0;
    for line in lines {
        total += z(line.split_whitespace().next()?)?;
    }
    Some(total - charge)
}

/// `case code energy` lines of `reference.txt`: case -> [(code, energy)].
fn references(set: &str) -> std::collections::HashMap<String, Vec<(String, f64)>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/convergence").join(set).join("reference.txt");
    let mut map: std::collections::HashMap<String, Vec<(String, f64)>> = Default::default();
    for line in std::fs::read_to_string(path).unwrap_or_default().lines().filter(|l| !l.starts_with('#')) {
        let w: Vec<&str> = line.split_whitespace().collect();
        if let [case, code, energy] = w[..] {
            map.entry(case.to_string()).or_default().push((code.to_string(), energy.parse().unwrap()));
        }
    }
    map
}

fn run_case(input: &Path, scratch: &Path, references: &[(String, f64)]) -> Outcome {
    let name = input.file_stem().unwrap().to_string_lossy().to_string();
    let output = scratch.join(format!("{name}.json"));
    let status = Command::new(env!("CARGO_BIN_EXE_argo"))
        .args(["run", input.to_str().unwrap(), output.to_str().unwrap(), "--max-cores", "1"])
        .output()
        .unwrap();
    let mut outcome = Outcome { name, wall_s: 0.0, iterations: 0, energy: f64::NAN, s2: f64::NAN, problem: None };
    let record: Option<serde_json::Value> = std::fs::read_to_string(&output).ok().and_then(|t| serde_json::from_str(&t).ok());
    let Some(record) = record else {
        outcome.problem = Some(format!("no result: {}", String::from_utf8_lossy(&status.stderr)));
        return outcome;
    };
    outcome.wall_s = record["wall_s"].as_f64().unwrap_or(f64::NAN);
    if record["success"] != true {
        outcome.problem = Some(record["error"].as_str().unwrap_or("failed").to_string());
        return outcome;
    }
    let v = &record["results"][0]["value"];
    outcome.iterations = v["iterations"].as_u64().unwrap_or(0);
    outcome.energy = v["energy"].as_f64().unwrap_or(f64::NAN);
    outcome.s2 = v["s2"].as_f64().unwrap_or(f64::NAN);
    let (na, nb) = (v["nalpha"].as_i64().unwrap_or(-1), v["nbeta"].as_i64().unwrap_or(-1));
    let expected = electrons(&std::fs::read_to_string(input).unwrap());
    if !outcome.energy.is_finite() || !outcome.s2.is_finite() {
        outcome.problem = Some(format!("energy {} and ⟨S²⟩ {} are not finite", outcome.energy, outcome.s2));
    } else if Some(na + nb) != expected || na <= nb {
        outcome.problem = Some(format!("{na} α and {nb} β electrons, expected {expected:?} in total with more α than β"));
    } else if let Some((code, e)) = references.iter().find(|(_, e)| outcome.energy > e + ABOVE) {
        outcome.problem = Some(format!("energy {:.8} is {:.2e} above {code}'s {e:.8}", outcome.energy, outcome.energy - e));
    }
    outcome
}

fn run_set(set: &str) {
    let inputs = cases(set);
    let references = references(set);
    let scratch = std::env::temp_dir().join(format!("argo-scf-{}-{set}", std::process::id()));
    std::fs::create_dir_all(&scratch).unwrap();
    let jobs = std::env::var("ARGO_SCF_JOBS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()));
    let (next, done) = (AtomicUsize::new(0), Mutex::new(Vec::<Outcome>::new()));
    std::thread::scope(|s| {
        for _ in 0..jobs {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(input) = inputs.get(i) else { break };
                    let name = input.file_stem().unwrap().to_string_lossy();
                    let outcome = run_case(input, &scratch, references.get(name.as_ref()).map_or(&[], Vec::as_slice));
                    let _ = std::fs::remove_file(scratch.join(format!("{}.json", outcome.name)));
                    done.lock().unwrap().push(outcome);
                }
            });
        }
    });
    let _ = std::fs::remove_dir(&scratch);
    let mut outcomes = done.into_inner().unwrap();
    outcomes.sort_by(|a, b| a.name.cmp(&b.name));

    let report = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/scf");
    std::fs::create_dir_all(&report).unwrap();
    let lines: Vec<String> = outcomes
        .iter()
        .map(|o| {
            serde_json::json!({ "case": o.name, "converged": o.problem.is_none(), "iterations": o.iterations, "wall_s": o.wall_s,
                "energy": o.energy, "s2": o.s2, "problem": o.problem })
            .to_string()
        })
        .collect();
    std::fs::write(report.join(format!("{set}.jsonl")), lines.join("\n") + "\n").unwrap();

    let compared = outcomes.iter().filter(|o| references.contains_key(&o.name)).count();
    if compared > 0 {
        println!("{set}: {compared} cases compared with reference energies from other codes");
    }
    let failed: Vec<&Outcome> = outcomes.iter().filter(|o| o.problem.is_some()).collect();
    let mut iterations: Vec<u64> = outcomes.iter().filter(|o| o.problem.is_none()).map(|o| o.iterations).collect();
    iterations.sort();
    if !iterations.is_empty() {
        let mean = iterations.iter().sum::<u64>() as f64 / iterations.len() as f64;
        println!(
            "{set}: {}/{} converged; iterations mean {mean:.1}, median {}, max {}; total {:.0} s of single-core wall time",
            iterations.len(),
            outcomes.len(),
            iterations[iterations.len() / 2],
            iterations[iterations.len() - 1],
            outcomes.iter().map(|o| o.wall_s).filter(|t| t.is_finite()).sum::<f64>()
        );
    }
    let mut slowest: Vec<&Outcome> = outcomes.iter().filter(|o| o.problem.is_none()).collect();
    slowest.sort_by(|a, b| b.iterations.cmp(&a.iterations));
    for o in slowest.iter().take(5) {
        println!("  most iterations: {} {} ({:.1} s)", o.name, o.iterations, o.wall_s);
    }
    if !failed.is_empty() {
        let list: Vec<String> = failed.iter().take(20).map(|o| format!("  {}: {}", o.name, o.problem.as_ref().unwrap())).collect();
        panic!("{} of {} cases of {set} failed:\n{}", failed.len(), outcomes.len(), list.join("\n"));
    }
}

#[test]
fn qm9_m200() {
    run_set("qm9-m200");
}
