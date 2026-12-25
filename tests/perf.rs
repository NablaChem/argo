//! Performance: end-to-end runs of the cases in `tests/perf/<topic>/<case>/`, timed, checked and
//! compared with other codes. Not a bug hunt: an indicator of how fast argo computes each property
//! for each kind of system, and whether that got worse.
//!
//! Not part of `cargo test` (`test = false` in Cargo.toml): `make perf` runs it, `make perf-report`
//! only reports. See `tests/README.md` for the layout of a case and what the report shows.
//!
//! Every case runs at each accuracy level on 1, 8 and 64 cores (no more than the machine has), with
//! 4 GB of memory per core up to `ARGO_PERF_MEMORY` (default 32GB), once (best of three below 2 s),
//! unless argo estimates it to take longer than `ARGO_PERF_MAX_S` (default 900 s): then it is skipped.
//! Each run appends argo's line to the case's `timings.jsonl`; from a working tree whose `src/`,
//! `data/` or Cargo files differ from git, the line is `temporary` and replaces the previous
//! temporary one. A run is slower when it takes 10 % (plus 20 ms) longer than argo's last line in
//! the committed `timings.jsonl`.
//!
//! `make test-perf` (`ARGO_PERF_BASE=<commit>`) is another matter: a test for regressions. It builds
//! that commit and runs both programs in turn on this machine, so it needs no committed timings and
//! writes none (see [`compare`]).
//!
//! Filters (comma lists): `ARGO_PERF_TOPIC`, `ARGO_PERF_ACCURACY`, `ARGO_PERF_CORES`;
//! `ARGO_PERF_ONLY=text` keeps cases whose name contains the text. `ARGO_PERF_REPORT=1` runs nothing.

use argo::output::{EVENTS, npz};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

const ACCURACIES: [&str; 3] = ["screening", "chemical", "spectroscopic"];
const CORES: [usize; 3] = [1, 8, 64];
const GB_PER_CORE: usize = 4;
/// A run is slower than git when it takes this much longer, as a fraction, plus `SLACK_S`.
const SLOWER: f64 = 0.10;
const SLACK_S: f64 = 0.02;
/// Runs shorter than this are repeated (three in all) and the fastest counts.
const REPEAT_BELOW_S: f64 = 2.0;
/// An estimate is off when it differs from the wall time by more than this factor; only runs of at
/// least `ESTIMATE_FROM_S` are judged (process start-up dominates shorter ones).
const ESTIMATE_OFF: f64 = 2.0;
const ESTIMATE_FROM_S: f64 = 1.0;

/// The cases of `make test-perf` without a filter: every property, closed and open shells, small and
/// larger molecules, at most 15 s each on one core (about six minutes in all).
const REGRESSION: [&str; 9] = [
    "water/water-cc-pvqz-energy",
    "acenes/naphthalene-cc-pvtz-energy",
    "alkanes/decane-cc-pvdz-energy",
    "open-shells/benzyl-uhf-cc-pvdz-energy",
    "open-shells/vinyl-rohf-cc-pvdz-energy",
    "open-shells/vinyl-uhf-cc-pvdz-hessian",
    "peptides/gly2-cc-pvdz-energy",
    "peptides/gly2-cc-pvdz-forces",
    "peptides/gly1-cc-pvdz-hessian",
];
/// Runs of each program: the fastest counts. As long as it looks slower, up to `MAX_ROUNDS`.
const ROUNDS: usize = 3;
const MAX_ROUNDS: usize = 10;

struct Case {
    topic: String,
    name: String,
    dir: PathBuf,
    property: String,
    input: String,
}

impl Case {
    fn input(&self, accuracy: &str) -> String {
        format!("accuracy = \"{accuracy}\"\n{}", self.input)
    }
    /// The input as the program of commit `sha` reads it: until 2026 inputs had a format of their own.
    fn input_of(&self, sha: &str, accuracy: &str) -> String {
        let old = git(&["show", &format!("{sha}:tests/perf/{}/{}/argo.inp", self.topic, self.name)]);
        match old.as_deref().and_then(|t| t.split_once('\n')) {
            Some((model, rest)) => format!("{model} {accuracy}\n{rest}\n"),
            None => self.input(accuracy),
        }
    }
    fn label(&self) -> String {
        format!("{}/{}", self.topic, self.name)
    }
    fn timings(&self) -> PathBuf {
        self.dir.join("timings.jsonl")
    }
}

fn manifest() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn list(var: &str) -> Option<Vec<String>> {
    std::env::var(var)
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.split(',').map(|x| x.trim().to_string()).collect())
}

fn subdirs(dir: &Path) -> Vec<PathBuf> {
    let mut d: Vec<PathBuf> =
        std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.is_dir()).collect();
    d.sort();
    d
}

fn cases() -> Vec<Case> {
    let topics = list("ARGO_PERF_TOPIC");
    let only = std::env::var("ARGO_PERF_ONLY").unwrap_or_default();
    let mut out = Vec::new();
    for topic_dir in subdirs(&manifest().join("tests/perf")) {
        let topic = topic_dir.file_name().unwrap().to_string_lossy().to_string();
        if topics.as_ref().is_some_and(|t| !t.contains(&topic)) {
            continue;
        }
        for dir in subdirs(&topic_dir) {
            let name = dir.file_name().unwrap().to_string_lossy().to_string();
            if !name.contains(&only) {
                continue;
            }
            let input = std::fs::read_to_string(dir.join("argo.toml"))
                .unwrap_or_else(|_| panic!("{}: no argo.toml", dir.display()));
            let props: Vec<&str> = input.lines().filter_map(|l| l.strip_suffix(" = true")).collect();
            assert!(props.len() == 1, "{topic}/{name}: a case computes exactly one property, not {props:?}");
            assert!(
                !input.contains("accuracy ="),
                "{topic}/{name}: argo.toml names no accuracy level; every level is run"
            );
            out.push(Case { topic: topic.clone(), name, property: props[0].to_string(), input, dir });
        }
    }
    assert!(!out.is_empty(), "no cases selected");
    out
}

fn parse_lines(text: &str) -> Vec<Value> {
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("{e}: {l}")))
        .collect()
}

fn git(args: &[&str]) -> Option<String> {
    let o = Command::new("git").args(args).current_dir(manifest()).output().ok()?;
    o.status.success().then(|| String::from_utf8_lossy(&o.stdout).trim().to_string())
}

/// argo's lines of a case as committed at HEAD.
fn committed(case: &Case) -> Vec<Value> {
    git(&["show", &format!("HEAD:tests/perf/{}/{}/timings.jsonl", case.topic, case.name)])
        .map_or_else(Vec::new, |t| parse_lines(&t))
}

fn is(line: &Value, code: &str, accuracy: &str, cores: usize) -> bool {
    line["code"] == code && line["accuracy"] == accuracy && line["cores"].as_u64() == Some(cores as u64)
}

/// The last line of `code` with a time for this accuracy and core count.
fn last<'a>(lines: &'a [Value], code: &str, accuracy: &str, cores: usize) -> Option<&'a Value> {
    lines.iter().rev().find(|l| is(l, code, accuracy, cores) && l["wall_s"].is_f64())
}

fn tolerance(property: &str, accuracy: &str) -> f64 {
    let i = ACCURACIES.iter().position(|a| *a == accuracy).unwrap();
    // screening, chemical, spectroscopic; Eh and Eh/bohr (largest element).
    match property {
        "energy" => [1e-2, 1e-3, 1e-6][i],
        "forces" => [1e-3, 1e-4, 1e-5][i],
        "hessian" => [1e-2, 1e-3, 1e-4][i],
        _ => panic!("no tolerance for property '{property}'; add it to tests/perf.rs"),
    }
}

fn flatten(v: &Value, out: &mut Vec<f64>) {
    match v {
        Value::Number(n) => out.push(n.as_f64().unwrap()),
        Value::Array(a) => a.iter().for_each(|x| flatten(x, out)),
        _ => out.push(f64::NAN),
    }
}

/// How far argo's value is from the expected one: the largest difference of any element, or for a
/// `not_above` check, how far argo's energy lies above it.
fn deviation(expected: &Value, value: &Value) -> f64 {
    let (mut e, mut a) = (Vec::new(), Vec::new());
    flatten(&expected["value"], &mut e);
    flatten(value, &mut a);
    if e.len() != a.len() {
        return f64::INFINITY;
    }
    let above = expected["check"] == "not_above";
    e.iter()
        .zip(&a)
        .map(|(e, a)| if above { (a - e).max(0.0) } else { (a - e).abs() })
        .fold(0.0, |m, d| if d.is_nan() { f64::INFINITY } else { m.max(d) })
}

/// The top-level plan step whose estimate is furthest off, among those taking 5 % of the time.
fn worst_step(plan: &Value) -> Option<Value> {
    let steps = plan["steps"].as_array()?;
    let total: f64 = steps.iter().filter_map(|s| s["wall_s"].as_f64()).sum();
    steps
        .iter()
        .filter_map(|s| Some((s["edge"].as_str()?, s["estimated_time_s"].as_f64()?, s["wall_s"].as_f64()?)))
        .filter(|(_, _, w)| *w >= 0.05 * total && *w > 0.0)
        .max_by(|a, b| (a.1 / a.2).ln().abs().total_cmp(&(b.1 / b.2).ln().abs()))
        .map(|(edge, est, wall)| json!({ "edge": edge, "estimated_s": est, "wall_s": wall }))
}

struct Run {
    wall_s: f64,
    record: Value,
}

fn run_once(argo: &Path, input: &str, cores: usize, memory_gb: usize, scratch: &Path) -> Result<Run, String> {
    let _ = std::fs::remove_dir_all(scratch);
    std::fs::create_dir_all(scratch).unwrap();
    std::fs::write(scratch.join("argo.toml"), input).unwrap();
    let start = Instant::now();
    let out = Command::new(argo)
        .args([
            "run",
            "argo.toml",
            "result.json",
            "--max-cores",
            &cores.to_string(),
            "--max-memory",
            &format!("{memory_gb}GB"),
        ])
        .current_dir(scratch)
        .output()
        .unwrap();
    let wall_s = start.elapsed().as_secs_f64();
    let record: Option<Value> =
        std::fs::read_to_string(scratch.join("result.json")).ok().and_then(|t| serde_json::from_str(&t).ok());
    match record {
        // (`success`: until 2026.)
        Some(r) if r["status"] == "converged" || r["success"] == true => Ok(Run { wall_s, record: r }),
        Some(r) => Err(r["errors"].to_string()),
        None => Err(format!("no result: {}", String::from_utf8_lossy(&out.stderr).trim())),
    }
}

/// The plan with the times of its steps, from the log of events.
fn plan(archive: &Path) -> Option<Value> {
    let files = npz::read(archive).ok()?;
    let log = &files.iter().find(|f| f.0 == EVENTS)?.1;
    let events = parse_lines(std::str::from_utf8(log).ok()?);
    Some(events.iter().find(|e| e["event"] == "plan")?["plan"].clone())
}

/// The value of a property: in the summary, or an array.
fn value(property: &str, summary: &Value, archive: &Path) -> Value {
    if property == "energy" {
        return summary["properties"]["energy"]["value"].clone();
    }
    match npz::array(archive, property) {
        Ok((_, npz::Data::F64(v))) => v.into(),
        _ => Value::Null,
    }
}

/// argo's own estimate of the run's wall time (`argo estimate`), in seconds.
fn estimate(case: &Case, accuracy: &str, cores: usize, memory_gb: usize, scratch: &Path) -> Option<f64> {
    std::fs::create_dir_all(scratch).unwrap();
    std::fs::write(scratch.join("estimate.toml"), case.input(accuracy)).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_argo"))
        .args([
            "estimate",
            "estimate.toml",
            "--max-cores",
            &cores.to_string(),
            "--max-memory",
            &format!("{memory_gb}GB"),
        ])
        .current_dir(scratch)
        .output()
        .ok()?;
    // First line: "estimate: 4323.5 s, memory …"
    let first = String::from_utf8_lossy(&out.stdout).lines().next()?.to_string();
    let mut words = first.strip_prefix("estimate:")?.split(',').next()?.split_whitespace();
    let (value, unit): (f64, &str) = (words.next()?.parse().ok()?, words.next()?);
    Some(
        value
            * match unit {
                "µs" => 1e-6,
                "ms" => 1e-3,
                "s" => 1.0,
                _ => return None,
            },
    )
}

/// Runs one case at one accuracy and core count and writes argo's line to its `timings.jsonl`;
/// returns false, running nothing, when argo estimates more than `max_s`.
fn measure(
    case: &Case,
    accuracy: &str,
    requested: usize,
    machine_cores: usize,
    cap_gb: usize,
    max_s: f64,
    version: &(String, bool),
) -> bool {
    let cores = requested.min(machine_cores);
    let memory_gb = (GB_PER_CORE * requested).min(cap_gb);
    let scratch = manifest().join("target/perf/scratch");
    let label = if requested != cores { format!("×{requested}→{cores}") } else { format!("×{cores}") };
    if let Some(est) = estimate(case, accuracy, cores, memory_gb, &scratch)
        && est > max_s
    {
        println!("{:<52} {accuracy:<13} {label:<7} skipped: estimated {}", case.label(), fmt_s(est));
        return false;
    }
    let argo = Path::new(env!("CARGO_BIN_EXE_argo"));
    let mut result = run_once(argo, &case.input(accuracy), cores, memory_gb, &scratch);
    if let Ok(first) = &result
        && first.wall_s < REPEAT_BELOW_S
    {
        for _ in 0..2 {
            if let Ok(again) = run_once(argo, &case.input(accuracy), cores, memory_gb, &scratch)
                && again.wall_s < result.as_ref().unwrap().wall_s
            {
                result = Ok(again);
            }
        }
    }
    let archive = scratch.join("result.npz");
    let plan = result.is_ok().then(|| plan(&archive)).flatten().unwrap_or_default();
    let value = result.as_ref().map(|run| value(&case.property, &run.record, &archive)).unwrap_or_default();
    let _ = std::fs::remove_dir_all(&scratch);

    let (sha, temporary) = version;
    let mut line =
        json!({ "code": "argo", "version": sha, "accuracy": accuracy, "cores": cores, "memory_gb": memory_gb });
    if *temporary {
        line["temporary"] = true.into();
    }
    if requested != cores {
        line["requested_cores"] = requested.into();
    }
    match &result {
        Ok(run) => {
            line["wall_s"] = ((run.wall_s * 1e4).round() / 1e4).into();
            line["estimated_s"] = plan["estimated_time_s"].as_f64().map(|t| (t * 1e4).round() / 1e4).into();
            if let Some(step) = worst_step(&plan) {
                line["worst_step"] = step;
            }
            match std::fs::read_to_string(case.dir.join("expected.json")) {
                Ok(text) => {
                    let expected: Value = serde_json::from_str(&text).unwrap();
                    let tol =
                        expected["tolerance"][accuracy].as_f64().unwrap_or_else(|| tolerance(&case.property, accuracy));
                    let d = deviation(&expected, &value);
                    line["deviation"] = if d.is_finite() { d.into() } else { Value::Null };
                    line["correct"] = (d <= tol).into();
                }
                Err(_) => line["correct"] = Value::Null,
            }
            let detail = manifest().join("target/perf/runs").join(&case.topic);
            std::fs::create_dir_all(&detail).unwrap();
            std::fs::write(
                detail.join(format!("{}-{accuracy}-{cores}.json", case.name)),
                format!("{:#}\n", json!({ "summary": run.record, "plan": plan })),
            )
            .unwrap();
        }
        Err(e) => line["error"] = e.clone().into(),
    }

    // Replace argo's earlier temporary line, or one of this same commit, for this accuracy and cores.
    let path = case.timings();
    let old = std::fs::read_to_string(&path).unwrap_or_default();
    let mut kept: Vec<String> = old
        .lines()
        .filter(|l| !l.trim().is_empty())
        .filter(|l| {
            let v: Value = serde_json::from_str(l).unwrap();
            !(is(&v, "argo", accuracy, cores) && (v["temporary"] == true || v["version"] == sha.as_str()))
        })
        .map(String::from)
        .collect();
    kept.push(line.to_string());
    std::fs::write(&path, kept.join("\n") + "\n").unwrap();

    let shown = match (&result, line["correct"].as_bool()) {
        (Err(e), _) => format!("FAILED: {e}"),
        (Ok(r), c) => format!(
            "{:>9.2} s  est {:>9.2} s  {}{}",
            r.wall_s,
            line["estimated_s"].as_f64().unwrap_or(f64::NAN),
            match c {
                Some(true) => "ok",
                Some(false) => "WRONG",
                None => "unchecked",
            },
            slower(
                &line,
                last(
                    &committed(case).into_iter().filter(|l| l["temporary"] != true).collect::<Vec<_>>(),
                    "argo",
                    accuracy,
                    cores
                )
            )
            .map_or(String::new(), |p| format!("  SLOWER {p:+.0}% than git")),
        ),
    };
    println!("{:<52} {accuracy:<13} {label:<7} {shown}", case.label());
    true
}

/// How much slower (percent) `now` is than `before`, if more than the allowance.
fn slower(now: &Value, before: Option<&Value>) -> Option<f64> {
    let (t, b) = (now["wall_s"].as_f64()?, before?["wall_s"].as_f64()?);
    (t > b * (1.0 + SLOWER) + SLACK_S).then(|| 100.0 * (t / b - 1.0))
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
}

fn fmt_s(t: f64) -> String {
    if t >= 100.0 {
        format!("{t:.0} s")
    } else if t >= 1.0 {
        format!("{t:.1} s")
    } else {
        format!("{:.0} ms", 1e3 * t)
    }
}

/// The report of one topic, from the `timings.jsonl` files; returns how many runs are wrong, failed
/// or slower than git.
fn report(topic: &str, cases: &[&Case], accuracies: &[String], cores: &[usize]) -> usize {
    struct Entry<'a> {
        case: &'a Case,
        accuracy: String,
        cores: u64,
        argo: Value,
        others: Vec<(String, f64)>,
    }
    let mut entries = Vec::new();
    let (mut wrong, mut failed, mut unchecked, mut problems) = (Vec::new(), Vec::new(), 0, 0);
    let mut slow = Vec::new();
    for case in cases {
        let lines = parse_lines(&std::fs::read_to_string(case.timings()).unwrap_or_default());
        let base: Vec<Value> = committed(case).into_iter().filter(|l| l["temporary"] != true).collect();
        let mut keys: Vec<(String, u64)> = lines
            .iter()
            .filter(|l| l["code"] == "argo")
            .map(|l| (l["accuracy"].as_str().unwrap().to_string(), l["cores"].as_u64().unwrap()))
            .filter(|(a, c)| accuracies.contains(a) && cores.iter().any(|r| (*r).min(machine_cores()) as u64 == *c))
            .collect();
        keys.sort();
        keys.dedup();
        for (accuracy, c) in keys {
            let argo = lines.iter().rev().find(|l| is(l, "argo", &accuracy, c as usize)).unwrap().clone();
            let at = format!("{} {accuracy} ×{c}", case.name);
            if let Some(e) = argo["error"].as_str() {
                failed.push(format!("{at}: {e}"));
                continue;
            }
            match argo["correct"].as_bool() {
                Some(false) => {
                    wrong.push(format!("{at}: off by {:.1e}", argo["deviation"].as_f64().unwrap_or(f64::INFINITY)));
                    continue;
                }
                None => unchecked += 1,
                Some(true) => {}
            }
            if let Some(p) = slower(&argo, last(&base, "argo", &accuracy, c as usize)) {
                slow.push(format!("{at}: {p:+.0}% ({})", fmt_s(argo["wall_s"].as_f64().unwrap())));
            }
            let mut codes: Vec<&str> =
                lines.iter().filter_map(|l| l["code"].as_str()).filter(|c| *c != "argo").collect();
            codes.sort();
            codes.dedup();
            let others = codes
                .iter()
                .filter_map(|code| {
                    Some((code.to_string(), last(&lines, code, &accuracy, c as usize)?["wall_s"].as_f64()?))
                })
                .collect();
            entries.push(Entry { case, accuracy, cores: c, argo, others });
        }
    }
    problems += wrong.len() + failed.len() + slow.len();

    let readme =
        std::fs::read_to_string(manifest().join("tests/perf").join(topic).join("README.md")).unwrap_or_default();
    let about = readme.lines().find(|l| !l.starts_with('#') && !l.trim().is_empty()).unwrap_or("");
    println!(
        "\n== {topic}: {} cases, {} runs timed{}",
        cases.len(),
        entries.len(),
        if about.is_empty() { String::new() } else { format!("\n   {about}") }
    );
    if unchecked > 0 {
        println!("   unchecked        {unchecked} runs have no expected.json");
    }

    let wall = |e: &Entry| e.argo["wall_s"].as_f64().unwrap();
    let mut codes: Vec<&str> = entries.iter().flat_map(|e| e.others.iter().map(|(c, _)| c.as_str())).collect();
    codes.sort();
    codes.dedup();
    if codes.is_empty() {
        println!("   speed-up         no timings of other codes");
    } else {
        let per_code: Vec<String> = codes
            .iter()
            .map(|code| {
                let s: Vec<f64> = entries
                    .iter()
                    .filter_map(|e| e.others.iter().find(|(c, _)| c == code).map(|(_, t)| t / wall(e)))
                    .collect();
                format!("{code} {:.2}× (n {})", median(s.clone()), s.len())
            })
            .collect();
        println!("   median speed-up  {}", per_code.join("   "));
        let ranked: Vec<&Entry> = entries.iter().filter(|e| !e.others.is_empty()).collect();
        let first = ranked.iter().filter(|e| e.others.iter().all(|(_, t)| wall(e) < *t)).count();
        println!("   rank 1           {first}/{}", ranked.len());
        let worst = entries
            .iter()
            .flat_map(|e| e.others.iter().map(move |(c, t)| (e, c, t / wall(e), *t)))
            .min_by(|a, b| a.2.total_cmp(&b.2));
        if let Some((e, code, s, t)) = worst {
            println!(
                "   worst            {} {} ×{}: {s:.2}× vs {code} (argo {}, {code} {})",
                e.case.name,
                e.accuracy,
                e.cores,
                fmt_s(wall(e)),
                fmt_s(t)
            );
        }
    }

    let ratios: Vec<(f64, &Entry)> = entries
        .iter()
        .filter(|e| wall(e) >= ESTIMATE_FROM_S)
        .filter_map(|e| Some((e.argo["estimated_s"].as_f64()? / wall(e), e)))
        .filter(|(r, _)| r.is_finite() && *r > 0.0)
        .collect();
    if !ratios.is_empty() {
        let off = ratios.iter().filter(|(r, _)| r.ln().abs() > ESTIMATE_OFF.ln()).count();
        let (r, e) = ratios.iter().max_by(|a, b| a.0.ln().abs().total_cmp(&b.0.ln().abs())).unwrap();
        let step = &e.argo["worst_step"];
        let step = step["edge"].as_str().map_or(String::new(), |edge| {
            format!(
                "; {edge} est {} ran {}",
                fmt_s(step["estimated_s"].as_f64().unwrap()),
                fmt_s(step["wall_s"].as_f64().unwrap())
            )
        });
        println!(
            "   estimate/actual  median {:.2} over {} runs of {ESTIMATE_FROM_S} s or more, {off} off by more than {ESTIMATE_OFF}×; worst {} {} ×{}: {r:.2} (est {}, ran {}{step})",
            median(ratios.iter().map(|x| x.0).collect()),
            ratios.len(),
            e.case.name,
            e.accuracy,
            e.cores,
            fmt_s(e.argo["estimated_s"].as_f64().unwrap()),
            fmt_s(wall(e)),
        );
    }
    for (what, list) in [("slower than git", &slow), ("WRONG", &wrong), ("FAILED", &failed)] {
        for (i, item) in list.iter().enumerate() {
            println!("   {:<16} {item}", if i == 0 { what } else { "" });
        }
    }
    problems
}

/// The release build of commit `rev`, made once per commit: `target/perf/base/argo-<commit>`.
fn base_binary(rev: &str) -> (String, PathBuf) {
    let commit = format!("{rev}^{{commit}}");
    let sha = git(&["rev-parse", "--short", "--verify", &commit]).unwrap_or_else(|| panic!("no commit '{rev}'"));
    let dir = manifest().join("target/perf/base");
    let binary = dir.join(format!("argo-{sha}"));
    if !binary.exists() {
        println!("building {sha}");
        let source = dir.join("source");
        let _ = std::fs::remove_dir_all(&source);
        std::fs::create_dir_all(&source).unwrap();
        let tar = dir.join("source.tar");
        git(&["archive", "-o", tar.to_str().unwrap(), &sha]).expect("git archive");
        // -m: files are as new as this build, or cargo would keep the program of a later commit.
        let run = |c: &mut Command| assert!(c.status().unwrap().success(), "{c:?} failed");
        run(Command::new("tar").arg("-xmf").arg(&tar).arg("-C").arg(&source));
        run(Command::new("cargo")
            .args(["build", "--release", "--quiet", "--bin", "argo", "--target-dir"])
            .arg(dir.join("target"))
            .current_dir(&source));
        std::fs::copy(dir.join("target/release/argo"), &binary).unwrap();
        let _ = std::fs::remove_dir_all(&source);
        let _ = std::fs::remove_file(&tar);
    }
    (sha, binary)
}

/// `make test-perf`: times this code against commit `rev` ("auto": HEAD if the working tree differs
/// from it, else the commit before), the two in turn, and returns how many runs got slower or fail
/// now. A run that looks slower is repeated: noise only ever adds time, so the fastest of more runs
/// tells it from a regression.
fn compare(rev: &str, cases: &[Case], accuracies: &[String], cores: &[usize], cap_gb: usize) -> usize {
    let rev = match rev {
        "auto" if changed() => "HEAD",
        "auto" => "HEAD~1",
        rev => rev,
    };
    let (sha, base) = base_binary(rev);
    let new = Path::new(env!("CARGO_BIN_EXE_argo"));
    let scratch = manifest().join("target/perf/scratch");
    println!("{:<44} {:<13} {:<4} {sha:>10} {:>10}", "", "", "", "now");
    let mut problems = Vec::new();
    for case in cases {
        for &c in cores {
            for accuracy in accuracies {
                let memory_gb = (GB_PER_CORE * c).min(cap_gb);
                let run = |argo: &Path, input: &str| run_once(argo, input, c, memory_gb, &scratch).map(|r| r.wall_s);
                let (input_before, input) = (case.input_of(&sha, accuracy), case.input(accuracy));
                let at = format!("{:<44} {accuracy:<13} ×{c:<3}", case.label());
                let (mut before, mut now) = (f64::INFINITY, f64::INFINITY);
                let mut error = None;
                for round in 0..MAX_ROUNDS {
                    if round >= ROUNDS && now <= before * (1.0 + SLOWER) + SLACK_S {
                        break;
                    }
                    match (run(&base, &input_before), run(new, &input)) {
                        (Ok(b), Ok(n)) => (before, now) = (before.min(b), now.min(n)),
                        (_, Err(e)) => error = Some(format!("FAILED: {e}")),
                        // Nothing to compare with.
                        (Err(_), Ok(_)) => error = Some(format!("{sha} fails, this code does not")),
                    }
                    if error.is_some() {
                        break;
                    }
                }
                let slow = now > before * (1.0 + SLOWER) + SLACK_S;
                let line = match &error {
                    Some(e) => format!("{at} {e}"),
                    None => format!(
                        "{at} {:>10} {:>10}  {:+.0}%{}",
                        fmt_s(before),
                        fmt_s(now),
                        100.0 * (now / before - 1.0),
                        if slow { "  SLOWER" } else { "" }
                    ),
                };
                println!("{line}");
                if error.map_or(slow, |e| e.starts_with("FAILED")) {
                    problems.push(line);
                }
            }
        }
    }
    let _ = std::fs::remove_dir_all(&scratch);
    if problems.is_empty() {
        println!("\nno run slower than {sha}");
    } else {
        println!("\nslower than {sha}, or failed:\n{}", problems.join("\n"));
    }
    problems.len()
}

/// Whether the working tree's program differs from the commit's.
fn changed() -> bool {
    !git(&["status", "--porcelain", "--", "src", "data", "Cargo.toml", "Cargo.lock"]).unwrap_or_default().is_empty()
}

fn machine_cores() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

fn main() {
    let mut cases = cases();
    let base = std::env::var("ARGO_PERF_BASE").ok().filter(|s| !s.is_empty());
    let accuracies = list("ARGO_PERF_ACCURACY").unwrap_or_else(|| ACCURACIES.iter().map(|s| s.to_string()).collect());
    for a in &accuracies {
        assert!(ACCURACIES.contains(&a.as_str()), "unknown accuracy '{a}'");
    }
    let cores: Vec<usize> = list("ARGO_PERF_CORES")
        .map_or_else(|| CORES.to_vec(), |l| l.iter().map(|c| c.parse().expect("ARGO_PERF_CORES: numbers")).collect());
    let cap_gb: usize = std::env::var("ARGO_PERF_MEMORY").ok().map_or(32, |m| {
        m.trim().trim_end_matches(['B', 'b']).trim_end_matches(['G', 'g']).parse().expect("ARGO_PERF_MEMORY: e.g. 32GB")
    });

    if let Some(rev) = base {
        let set = |var: &str| list(var).is_some();
        if !set("ARGO_PERF_TOPIC") && !set("ARGO_PERF_ONLY") {
            cases.retain(|c| REGRESSION.contains(&c.label().as_str()));
            assert!(cases.len() == REGRESSION.len(), "a case of REGRESSION is missing");
        }
        let accuracies = if set("ARGO_PERF_ACCURACY") { accuracies } else { vec!["chemical".into()] };
        let mut cores = if set("ARGO_PERF_CORES") { cores } else { vec![1, 8] };
        cores.iter_mut().for_each(|c| *c = (*c).min(machine_cores()));
        cores.dedup();
        std::process::exit((compare(&rev, &cases, &accuracies, &cores, cap_gb) > 0) as i32);
    }

    if std::env::var("ARGO_PERF_REPORT").map_or(true, |v| v.is_empty() || v == "0") {
        let sha = git(&["rev-parse", "--short", "HEAD"]).unwrap_or_else(|| "unknown".into());
        let temporary = changed();
        println!(
            "argo {sha}{}: {} cases × {} accuracies × cores {cores:?} (this machine: {}), 4 GB per core up to {cap_gb} GB",
            if temporary { " (temporary: working tree differs)" } else { "" },
            cases.len(),
            accuracies.len(),
            machine_cores()
        );
        let max_s: f64 = std::env::var("ARGO_PERF_MAX_S")
            .ok()
            .filter(|s| !s.is_empty())
            .map_or(900.0, |s| s.parse().expect("ARGO_PERF_MAX_S: seconds"));
        let version = (sha, temporary);
        let mut skipped = 0;
        for case in &cases {
            for &c in &cores {
                for a in &accuracies {
                    skipped += usize::from(!measure(case, a, c, machine_cores(), cap_gb, max_s, &version));
                }
            }
        }
        if skipped > 0 {
            println!("{skipped} runs skipped: argo estimates more than {} for them", fmt_s(max_s));
        }
    }

    let mut topics: Vec<&str> = cases.iter().map(|c| c.topic.as_str()).collect();
    topics.dedup();
    let mut problems = 0;
    for topic in topics {
        let mine: Vec<&Case> = cases.iter().filter(|c| c.topic == topic).collect();
        problems += report(topic, &mine, &accuracies, &cores);
    }
    if problems > 0 {
        eprintln!("\n{problems} runs wrong, failed or slower than git");
        std::process::exit(1);
    }
}
