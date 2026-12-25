//! Hartree-Fock reference numbers taken literally from the test suites of other codes:
//! `tests/external/<source>/<case>/{argo.toml,expected.json}` (see the README and LICENSE of each
//! source directory). Every case is run, the [`SLOW`] ones by `make test-full` only; a case argo cannot set up or whose number differs fails.
//!
//! `expected.json` holds one JSON object per line: `property` (`energy`, `nuclear_repulsion_energy`
//! or `iterations`), `value`, and for energies `tolerance` (absolute, Eh). Argo's iteration count
//! must not exceed the reference's. The comparison of every case is written to
//! `target/references/external.jsonl` (`external-slow.jsonl`).

use serde_json::{Value, json};
use std::path::Path;
use std::process::Command;

/// Cases of more than a second.
const SLOW: [&str; 4] =
    ["cu3-cc-pvdz-rohf", "crco6-cc-pvtz-rhf", "scf-bz2-benzene-dimer-cc-pvdz-rhf", "benzene-cc-pvtz-rhf"];

struct Case {
    source: String,
    name: String,
    dir: std::path::PathBuf,
}

fn cases() -> Vec<Case> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/external");
    let mut out = Vec::new();
    for source in sorted_dirs(&root) {
        for dir in sorted_dirs(&source) {
            out.push(Case {
                source: source.file_name().unwrap().to_string_lossy().into(),
                name: dir.file_name().unwrap().to_string_lossy().into(),
                dir,
            });
        }
    }
    out
}

fn sorted_dirs(path: &Path) -> Vec<std::path::PathBuf> {
    let mut dirs: Vec<_> = std::fs::read_dir(path).unwrap().map(|e| e.unwrap().path()).filter(|p| p.is_dir()).collect();
    dirs.sort();
    dirs
}

/// Run argo on the case; the result record, or why there is none.
fn run(case: &Case, scratch: &Path) -> Result<Value, String> {
    let _ = std::fs::remove_dir_all(scratch);
    std::fs::create_dir_all(scratch).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_argo"))
        .arg("run")
        .arg(case.dir.join("argo.toml"))
        .arg(scratch.join("result.json"))
        .output()
        .unwrap();
    let record: Option<Value> =
        std::fs::read_to_string(scratch.join("result.json")).ok().and_then(|t| serde_json::from_str(&t).ok());
    match record {
        Some(r) if r["status"] == "converged" => Ok(r),
        Some(r) => Err(r["errors"].to_string()),
        None => Err(format!("no result: {}", String::from_utf8_lossy(&out.stderr).trim())),
    }
}

/// The comparison lines of one case, and whether all of them passed.
fn check(case: &Case, result: &Result<Value, String>) -> Vec<Value> {
    let text = std::fs::read_to_string(case.dir.join("expected.json")).unwrap();
    let mut lines = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let expected: Value = serde_json::from_str(line).unwrap_or_else(|e| panic!("{}: {e}", case.dir.display()));
        let property = expected["property"].as_str().expect("property");
        let reference = expected["value"].as_f64().expect("value");
        let mut entry = json!({
            "source": case.source, "case": case.name, "property": property, "reference": reference,
        });
        match result {
            Err(e) => {
                entry["error"] = e.clone().into();
                entry["correct"] = false.into();
            }
            Ok(record) => {
                let argo = match property {
                    "energy" => &record["properties"]["energy"]["value"],
                    "nuclear_repulsion_energy" => &record["properties"]["energy"]["nuclear_repulsion"],
                    "iterations" => &record["scf"]["iterations"],
                    _ => panic!("{}: unknown property {property}", case.name),
                }
                .as_f64();
                entry["argo"] = argo.into();
                entry["correct"] = match (argo, property) {
                    (None, _) => false,
                    (Some(a), "iterations") => a <= reference,
                    (Some(a), _) => {
                        let tolerance = expected["tolerance"].as_f64().expect("tolerance of an energy");
                        entry["tolerance"] = tolerance.into();
                        (a - reference).abs() <= tolerance
                    }
                }
                .into();
            }
        }
        lines.push(entry);
    }
    lines
}

#[test]
fn external_hartree_fock_references() {
    references(false, "external");
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn slow_external_hartree_fock_references() {
    references(true, "external-slow");
}

fn references(slow: bool, name: &str) {
    let mut cases = cases();
    for s in SLOW {
        assert!(cases.iter().any(|c| c.name == s), "no case {s}");
    }
    cases.retain(|c| SLOW.contains(&c.name.as_str()) == slow);
    assert!(!cases.is_empty(), "no cases in tests/external");
    let scratch = std::env::temp_dir().join(format!("argo-{name}-{}", std::process::id()));
    let mut report = Vec::new();
    let mut failed = Vec::new();
    for case in &cases {
        let result = run(case, &scratch);
        for entry in check(case, &result) {
            if entry["correct"] != true {
                failed.push(format!("{}/{} {}: {}", case.source, case.name, entry["property"], entry));
            }
            report.push(entry.to_string());
        }
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/references");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join(format!("{name}.jsonl")), report.join("\n") + "\n").unwrap();
    let _ = std::fs::remove_dir_all(&scratch);
    assert!(
        failed.is_empty(),
        "{} of {} reference values differ ({} cases):\n{}",
        failed.len(),
        report.len(),
        cases.len(),
        failed.join("\n")
    );
}
