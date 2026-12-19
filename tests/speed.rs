//! Speed: the argo built from the working tree must not be slower than a baseline argo.
//!
//! Not part of `cargo test` (`test = false` in Cargo.toml): timings need a quiet machine and a
//! baseline binary. `make speed` builds the baseline from a git revision (`BASE`, default `HEAD`)
//! and runs `cargo test --release --test speed` with `ARGO_SPEED_BASELINE` pointing at it.
//!
//! Each case in `tests/speed/` runs both binaries alternately on the same machine, so the result
//! does not depend on how fast the machine is. The fastest wall time of each binary is compared:
//! the working tree fails if it is slower by more than `ARGO_SPEED_TOLERANCE` (a fraction, default
//! 0.05) plus 2 ms for process start-up. A failing case is measured once more before it fails.
//! Each binary runs at least five times per case, with a different environment size each round.
//! Both binaries must also agree on the energy, so speed is never gained by a different answer.
//! Every case runs on one core (`--max-cores 1`), which measures the work done; the larger ones
//! also on 4 and 10 cores, which measures how it is spread over cores.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Timings of different cases must not overlap: tests of this file run one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

/// Each binary runs at least this often, and keeps running until it spent `BUDGET` or ran `MAX`.
const MIN: usize = 5;
const MAX: usize = 50;
const BUDGET: Duration = Duration::from_secs(2);
/// Allowance for process start-up noise, on top of the relative tolerance.
const SLACK_S: f64 = 0.002;

struct Run {
    wall_s: f64,
    energy: f64,
    plan: String,
}

/// Run `binary` with `pad` extra bytes of environment. The size of the environment moves the stack,
/// and with it how fast a given build runs by a few percent (Mytkowicz et al., ASPLOS 2009); varying
/// it from round to round keeps that effect from favouring one of the two binaries.
fn run(binary: &Path, input: &Path, output: &Path, pad: usize, cores: usize) -> Run {
    let start = Instant::now();
    let out = Command::new(binary)
        .arg("run")
        .arg(input)
        .arg(output)
        .arg("--max-cores")
        .arg(cores.to_string())
        .env("ARGO_SPEED_PAD", "x".repeat(pad))
        .output()
        .unwrap();
    let wall_s = start.elapsed().as_secs_f64();
    assert!(
        out.status.success(),
        "{} failed on {}: {}",
        binary.display(),
        input.display(),
        String::from_utf8_lossy(&out.stdout)
    );
    let record: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(output).unwrap()).unwrap();
    let energy = record["results"][0]["value"]["energy"].as_f64().unwrap();
    let mut edges = Vec::new();
    collect_edges(&record["plan"], &mut edges);
    Run { wall_s, energy, plan: edges.join(" ") }
}

/// The edges that decide the cost: integrals, SCF and J/K, in plan order.
fn collect_edges(v: &serde_json::Value, out: &mut Vec<String>) {
    match v {
        serde_json::Value::Object(m) => {
            if let Some(e) = m.get("edge").and_then(|e| e.as_str()) {
                if ["ints.eri", "hf.scf", "hf.jk"].iter().any(|p| e.starts_with(p)) && !out.iter().any(|x| x == e) {
                    out.push(e.to_string());
                }
            }
            m.values().for_each(|x| collect_edges(x, out));
        }
        serde_json::Value::Array(a) => a.iter().for_each(|x| collect_edges(x, out)),
        _ => {}
    }
}

/// Alternate the two binaries until both ran `MIN` times and spent `BUDGET`, adding to the runs so
/// far; the order alternates too, so neither always runs on a warmer machine, and both binaries of
/// a round get the same environment size, a different one each round.
fn measure(base: &Path, new: &Path, input: &Path, dir: &Path, cores: usize, runs: &mut [Vec<Run>; 2]) {
    let binaries = [base, new];
    let start = runs[0].len();
    let spent = |r: &Vec<Run>| r[start..].iter().map(|x| x.wall_s).sum::<f64>();
    while runs[0].len() - start < MIN
        || (spent(&runs[0]).max(spent(&runs[1])) < BUDGET.as_secs_f64() && runs[0].len() - start < MAX)
    {
        let round = runs[0].len();
        for i in [round % 2, 1 - round % 2] {
            let r = run(binaries[i], input, &dir.join(format!("{i}.json")), round * 208 % 4096, cores);
            runs[i].push(r);
        }
    }
}

fn fastest(runs: &[Run]) -> f64 {
    runs.iter().map(|r| r.wall_s).fold(f64::INFINITY, f64::min)
}

/// Energies of the two binaries must agree to within what the accuracy level guarantees for an
/// unchanged method: the exact answer is unique, a fitted one may move with screening details.
fn energy_tolerance(input: &str) -> f64 {
    match input.lines().next().unwrap().split_whitespace().nth(1) {
        Some("spectroscopic") => 1e-8,
        Some("screening") => 1e-4,
        _ => 1e-5,
    }
}

fn check(case: &str, cores: usize) {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let base = PathBuf::from(std::env::var("ARGO_SPEED_BASELINE").expect(
        "ARGO_SPEED_BASELINE must name the baseline argo binary; run `make speed` (optionally BASE=<git revision>)",
    ));
    assert!(base.is_file(), "baseline {} does not exist", base.display());
    let new = PathBuf::from(env!("CARGO_BIN_EXE_argo"));
    let tolerance: f64 =
        std::env::var("ARGO_SPEED_TOLERANCE").map_or(0.05, |t| t.parse().expect("ARGO_SPEED_TOLERANCE: a fraction"));

    let input = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/speed").join(format!("{case}.inp"));
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("speed").join(format!("{case}-{cores}"));
    std::fs::create_dir_all(&dir).unwrap();

    let mut runs: [Vec<Run>; 2] = [Vec::new(), Vec::new()];
    measure(&base, &new, &input, &dir, cores, &mut runs);
    let limit = |runs: &[Vec<Run>; 2]| fastest(&runs[0]) * (1.0 + tolerance) + SLACK_S;
    if fastest(&runs[1]) > limit(&runs) {
        measure(&base, &new, &input, &dir, cores, &mut runs);
    }
    let (tb, tn) = (fastest(&runs[0]), fastest(&runs[1]));
    let (eb, en) = (runs[0][0].energy, runs[1][0].energy);
    let (pb, pn) = (&runs[0][0].plan, &runs[1][0].plan);
    println!(
        "speed {:<36} baseline {:>9.4} s  new {:>9.4} s  {:>+6.1}%  ({} runs)",
        format!("{case} ×{cores}"),
        tb,
        tn,
        100.0 * (tn / tb - 1.0),
        runs[1].len()
    );
    if pb != pn {
        println!("      plan changed: {pb}  ->  {pn}");
    }

    let text = std::fs::read_to_string(&input).unwrap();
    assert!(
        (eb - en).abs() <= energy_tolerance(&text),
        "{case}: energies differ: baseline {eb:.10}, new {en:.10}; speed is compared at equal answers"
    );
    assert!(
        tn <= limit(&runs),
        "{case}: slower than the baseline: {tn:.4} s vs {tb:.4} s (+{:.1}%, tolerance {:.0}% + {:.0} ms)",
        100.0 * (tn / tb - 1.0),
        100.0 * tolerance,
        1e3 * SLACK_S
    );
}

/// Every input in `tests/speed/` has a test below, so no case is silently skipped.
#[test]
fn every_speed_case_is_tested() {
    let mut found: Vec<String> = std::fs::read_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/speed"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "inp"))
        .map(|p| p.file_stem().unwrap().to_string_lossy().into())
        .collect();
    found.sort();
    let mut listed: Vec<String> = CASES.iter().map(|c| c.to_string()).collect();
    listed.sort();
    listed.dedup();
    assert_eq!(found, listed);
}

macro_rules! cases {
    ($($name:ident => $case:literal $(on $cores:literal)?,)*) => {
        const CASES: &[&str] = &[$($case),*];
        $(#[test] fn $name() { check($case, cores!($($cores)?)); })*
    };
}

/// Cores of a case: one unless stated.
macro_rules! cores {
    () => {
        1
    };
    ($cores:literal) => {
        $cores
    };
}

// The planner's regimes, smallest first: stored exact integrals for tiny and small molecules, fitted
// J/K for chemical accuracy, a fitted SCF refined with exact J/K, and an extended chain (banded K).
// Then the larger ones on 4 and 10 cores, and open shells: fitted and exact energies, a Hessian,
// and a larger radical on 4 cores.
cases! {
    water_sto_3g_chemical_is_not_slower => "water-sto-3g-chemical",
    water_cc_pvtz_spectroscopic_is_not_slower => "water-cc-pvtz-spectroscopic",
    glycine_cc_pvdz_chemical_is_not_slower => "glycine-cc-pvdz-chemical",
    glycine_cc_pvdz_spectroscopic_is_not_slower => "glycine-cc-pvdz-spectroscopic",
    water_cc_pvqz_spectroscopic_is_not_slower => "water-cc-pvqz-spectroscopic",
    benzene_cc_pvtz_chemical_is_not_slower => "benzene-cc-pvtz-chemical",
    decane_cc_pvdz_chemical_is_not_slower => "decane-cc-pvdz-chemical",
    glycine_cc_pvdz_spectroscopic_on_4_cores_is_not_slower => "glycine-cc-pvdz-spectroscopic" on 4,
    glycine_cc_pvdz_spectroscopic_on_10_cores_is_not_slower => "glycine-cc-pvdz-spectroscopic" on 10,
    water_cc_pvqz_spectroscopic_on_4_cores_is_not_slower => "water-cc-pvqz-spectroscopic" on 4,
    water_cc_pvqz_spectroscopic_on_10_cores_is_not_slower => "water-cc-pvqz-spectroscopic" on 10,
    benzene_cc_pvtz_chemical_on_4_cores_is_not_slower => "benzene-cc-pvtz-chemical" on 4,
    benzene_cc_pvtz_chemical_on_10_cores_is_not_slower => "benzene-cc-pvtz-chemical" on 10,
    decane_cc_pvdz_chemical_on_4_cores_is_not_slower => "decane-cc-pvdz-chemical" on 4,
    decane_cc_pvdz_chemical_on_10_cores_is_not_slower => "decane-cc-pvdz-chemical" on 10,
    allyl_uhf_cc_pvdz_chemical_is_not_slower => "allyl-uhf-cc-pvdz-chemical",
    vinyl_rohf_cc_pvdz_spectroscopic_is_not_slower => "vinyl-rohf-cc-pvdz-spectroscopic",
    vinyl_uhf_hessian_cc_pvdz_chemical_is_not_slower => "vinyl-uhf-hessian-cc-pvdz-chemical",
    benzyl_uhf_cc_pvdz_chemical_on_4_cores_is_not_slower => "benzyl-uhf-cc-pvdz-chemical" on 4,
}
