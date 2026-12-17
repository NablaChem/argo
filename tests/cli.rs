//! The command line: `argo <input> <result.json>` and `argo --dry-run [input]`.

use std::process::Command;

fn argo(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_argo")).args(args).output().unwrap()
}

fn scratch(name: &str, content: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("argo-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, content).unwrap();
    path
}

const H2: &str = "hf/sto-3g\n0 1\nH 0 0 0\nH 0 0 0.74\n";

#[test]
fn dry_run_without_input_prints_the_whole_network() {
    let out = argo(&["--dry-run"]);
    assert!(out.status.success());
    let dot = String::from_utf8(out.stdout).unwrap();
    assert!(dot.starts_with("digraph argo {"));
    for e in argo::edges() {
        assert!(dot.contains(&format!("\"{}\" [", e.id())), "{} missing", e.id());
    }
}

#[test]
fn dry_run_with_input_prints_the_estimated_graph_and_computes_nothing() {
    let input = scratch("h2.inp", H2);
    let out = argo(&["--dry-run", input.to_str().unwrap()]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let dot = String::from_utf8(out.stdout).unwrap();
    assert!(dot.starts_with("digraph argo {"));
    assert!(dot.contains("chosen plan (bold)"));
    // Graphviz text only: no SCF progress lines.
    assert!(!dot.contains("it   1"));
}

/// Restricted HF has no plan for a triplet: the graph shows why (the closed-shell guesses are not
/// applicable, so the SCF is never reached), and the exit status reports the failure.
#[test]
fn dry_run_of_an_impossible_request_still_prints_the_graph_and_fails() {
    let input = scratch("triplet.inp", &H2.replace("0 1", "0 3"));
    let out = argo(&["--dry-run", input.to_str().unwrap()]);
    assert!(!out.status.success());
    let dot = String::from_utf8(out.stdout).unwrap();
    assert!(dot.starts_with("digraph argo {"));
    assert!(dot.contains("cannot produce [Scf]"));
    assert!(dot.contains(r#""hf.guess.sad" [label="hf.guess.sad\nnot applicable""#), "{dot}");
    assert!(!dot.contains("bold"));
    assert!(String::from_utf8_lossy(&out.stderr).contains("error: no plan: cannot produce [Scf]"));
}

#[test]
fn wrong_arguments_print_usage() {
    for args in [&[][..], &["a"], &["--dry-run", "a", "b"], &["--plot", "a"]] {
        let out = argo(args);
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        assert!(String::from_utf8_lossy(&out.stderr).contains("argo --dry-run [input]"));
    }
}

#[test]
fn compute_writes_the_result_file() {
    let input = scratch("h2c.inp", H2);
    let result = input.with_extension("json");
    let out = argo(&[input.to_str().unwrap(), result.to_str().unwrap()]);
    assert!(out.status.success());
    let json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&result).unwrap()).unwrap();
    assert_eq!(json["success"], true);
    let e = json["results"][0]["value"]["energy"].as_f64().unwrap();
    assert!((e + 1.1167).abs() < 1e-3, "{e}");
}
