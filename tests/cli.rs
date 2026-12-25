//! The command line: `argo run <input> <result.json>`, `argo plan [input]`, `argo estimate <input>`,
//! each with the limits `--max-memory`, `--max-disk` and `--max-cores`.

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
fn plan_without_input_prints_the_whole_network() {
    let out = argo(&["plan"]);
    assert!(out.status.success());
    let dot = String::from_utf8(out.stdout).unwrap();
    assert!(dot.starts_with("digraph argo {"));
    for e in argo::edges() {
        assert!(dot.contains(&format!("\"{}\" [", e.id())), "{} missing", e.id());
    }
}

#[test]
fn plan_with_input_prints_the_estimated_graph_and_computes_nothing() {
    let input = scratch("h2.inp", H2);
    let out = argo(&["plan", input.to_str().unwrap()]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let dot = String::from_utf8(out.stdout).unwrap();
    assert!(dot.starts_with("digraph argo {"));
    assert!(dot.contains("chosen plan (bold)"));
    // Graphviz text only: no SCF progress lines.
    assert!(!dot.contains("it   1"));
}

/// No plan fits in 1 kB of memory: the graph shows why (every algorithm with its memory, and the
/// least a plan needs), and the exit status reports the failure.
#[test]
fn plan_of_an_impossible_request_still_prints_the_graph_and_fails() {
    let input = scratch("tiny.inp", H2);
    let out = argo(&["plan", input.to_str().unwrap(), "--max-memory", "1KB"]);
    assert!(!out.status.success());
    let dot = String::from_utf8(out.stdout).unwrap();
    assert!(dot.starts_with("digraph argo {"));
    assert!(dot.contains("cannot produce [Scf] within 1 kB of memory"), "{dot}");
    assert!(dot.contains(r#""hf.guess.sad" [label="hf.guess.sad\n"#), "{dot}");
    assert!(!dot.contains("bold"));
    assert!(String::from_utf8_lossy(&out.stderr).contains("error: no plan: cannot produce [Scf]"));
}

#[test]
fn wrong_arguments_print_usage() {
    for args in [&[][..], &["a"], &["a", "b"], &["plan", "a", "b"], &["estimate"], &["run", "a"], &["--plot", "a"]] {
        let out = argo(args);
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        let usage = String::from_utf8_lossy(&out.stderr).to_string();
        assert!(usage.contains("argo run <input> <result.json>") && usage.contains("argo estimate <input>"), "{usage}");
    }
}

#[test]
fn estimate_prints_the_expected_cost_and_computes_nothing() {
    let input = scratch("h2e.inp", H2);
    let out = argo(&["estimate", input.to_str().unwrap()]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.starts_with("estimate: ") && text.contains("memory") && text.contains("hf.scf"), "{text}");
    assert!(!text.contains("it   1"));
    let out = argo(&["estimate", input.to_str().unwrap(), "--max-memory", "1KB"]);
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("error: no plan"));
}

#[test]
fn compute_writes_the_result_file() {
    let input = scratch("h2c.inp", H2);
    let result = input.with_extension("json");
    let out = argo(&["run", input.to_str().unwrap(), result.to_str().unwrap()]);
    assert!(out.status.success());
    let json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&result).unwrap()).unwrap();
    assert_eq!(json["success"], true);
    let e = json["results"][0]["value"]["energy"].as_f64().unwrap();
    assert!((e + 1.1167).abs() < 1e-3, "{e}");
}

/// Open shells write their reference, spin counts, ⟨S²⟩ and (UHF) the β orbital energies: triplet
/// H₂ in a minimal basis is one determinant, the same for UHF and ROHF.
#[test]
fn open_shells_write_their_spin_in_the_result_file() {
    let mut energies = Vec::new();
    for method in ["uhf", "rohf"] {
        let input = scratch(&format!("h2-{method}.inp"), &format!("{method}/sto-3g\n0 3\nH 0 0 0\nH 0 0 0.74\n"));
        let result = input.with_extension("json");
        assert!(argo(&["run", input.to_str().unwrap(), result.to_str().unwrap()]).status.success(), "{method}");
        let json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&result).unwrap()).unwrap();
        let v = &json["results"][0]["value"];
        assert_eq!(v["reference"], method, "{v}");
        assert_eq!((v["nalpha"].as_u64(), v["nbeta"].as_u64()), (Some(2), Some(0)), "{v}");
        assert!((v["s2"].as_f64().unwrap() - 2.0).abs() < 1e-10, "{v}");
        // UHF has β orbitals of their own; ROHF one set.
        assert_eq!(v["mo_energies_beta"].as_array().map(|e| e.len()), (method == "uhf").then_some(2), "{v}");
        energies.push(v["energy"].as_f64().unwrap());
    }
    assert!((energies[0] - energies[1]).abs() < 1e-10, "{energies:?}");
}

#[test]
fn every_step_of_the_plan_reports_its_measured_time() {
    let input = scratch("h2t.inp", H2);
    let result = input.with_extension("json");
    assert!(argo(&["run", input.to_str().unwrap(), result.to_str().unwrap()]).status.success());
    let json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&result).unwrap()).unwrap();
    for step in json["plan"]["steps"].as_array().unwrap() {
        assert!(step["wall_s"].as_f64().unwrap() >= 0.0, "{step}");
        assert_eq!(step["runs"], 1);
        for sub in step["sub"].as_array().unwrap() {
            for inner in sub["plan"]["steps"].as_array().unwrap() {
                // Inner steps run once per SCF iteration.
                assert!(inner["runs"].as_u64().unwrap() >= 1, "{inner}");
            }
        }
    }
}

#[test]
fn limits_on_the_command_line_bound_the_plan() {
    let input = scratch("h2m.inp", H2);
    let result = input.with_extension("json");
    let (i, r) = (input.to_str().unwrap(), result.to_str().unwrap());
    let out = argo(&["run", i, r, "--max-memory", "1GB", "--max-disk=0", "--max-cores", "2"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&result).unwrap()).unwrap();
    assert_eq!(json["memory_bytes"], 1_000_000_000u64);
    assert_eq!(json["disk_bytes"], 0);
    assert_eq!(json["cores"], 2);
    // Too little for any plan: the error says how much the cheapest one needs.
    let out = argo(&["estimate", "--max-memory=100", i]);
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("the plan with the least memory needs"));
    for (args, message) in [
        (&["plan", i, "--max-memory", "plenty"][..], "--max-memory must be a size"),
        (&["plan", i, "--max-cores", "0"], "--max-cores must be a positive number"),
        (&["plan", i, "--max-disk"], "--max-disk needs a value"),
        (&["plan", i, "--max-time", "1h"], "unknown option --max-time"),
    ] {
        let out = argo(args);
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        assert!(String::from_utf8_lossy(&out.stderr).contains(message), "{args:?}");
    }
}

const HOOH: &str = "hf/sto-3g\n- geometry.loose\n- fix distance 2 3 = 1.5\n- fix angle 1 2 3\n0 1\n\
                    H 0.9 0.8 0.5\nO 0 0.7 0\nO 0 -0.7 0\nH -0.9 -0.8 0.5\n";

/// The result file has the minimum, what became of the constraints, and the energy there; all geometries on
/// the way are next to it.
#[test]
fn an_optimization_writes_its_minimum_and_the_way_there() {
    let input = scratch("hooh.inp", HOOH);
    let result = input.with_extension("json");
    let out = argo(&["run", input.to_str().unwrap(), result.to_str().unwrap()]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stdout));
    let json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&result).unwrap()).unwrap();
    let g = &json["geometry"];
    assert_eq!((&g["converged"], &g["convergence"]), (&true.into(), &"loose".into()));
    assert_eq!(g["stationary_point"], "minimum");
    let number = |v: &serde_json::Value| v.as_f64().unwrap();
    let position = |i: usize| -> Vec<f64> {
        g["atoms"][i]["position"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
    };
    let apart: f64 = position(1).iter().zip(position(2)).map(|(a, b)| (a - b) * (a - b)).sum();
    assert!((apart.sqrt() - 1.5).abs() < 1e-5, "{apart}");
    assert_eq!(g["constraints"][0]["atoms"], serde_json::json!([2, 3]));
    assert!((number(&g["constraints"][0]["value"]) - 1.5).abs() < 1e-5);
    assert!(number(&g["constraints"][0]["force"]) > 0.0, "the bond is stretched");
    assert!((number(&json["results"][0]["value"]["energy"]) - number(&g["energy"])).abs() < 1e-7);
    let way = std::fs::read_to_string(input.with_extension("xyz")).unwrap();
    let geometries = way.lines().filter(|l| l.starts_with("energy ")).count() as u64;
    assert_eq!(geometries, g["geometries"].as_u64().unwrap());
    assert_eq!(way.lines().count() as u64, 6 * geometries);
}

/// A torsion held about atoms that fall in line has no value: an error, with the best geometry kept.
#[test]
fn a_failed_optimization_reports_why_and_keeps_its_best_geometry() {
    let input = scratch(
        "acetylene.inp",
        "hf/sto-3g\n- geometry\n- fix dihedral 1 2 3 4\n0 1\nH 0.5 0 -1.5\nC 0 0 -0.6\nC 0 0 0.6\nH 0.5 0 1.5\n",
    );
    let result = input.with_extension("json");
    let out = argo(&["run", input.to_str().unwrap(), result.to_str().unwrap()]);
    assert!(!out.status.success());
    let json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&result).unwrap()).unwrap();
    assert_eq!(json["success"], false);
    assert!(json["error"].as_str().unwrap().contains("dihedral 1 2 3 4 is undefined"), "{}", json["error"]);
    assert_eq!(json["geometry"]["converged"], false);
    assert_eq!(json["geometry"]["atoms"].as_array().unwrap().len(), 4);
}
