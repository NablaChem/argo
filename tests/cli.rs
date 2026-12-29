//! The command line and the files it writes: `argo run`, `check`, `estimate`, `plan` and `docs`,
//! with the limits `--max-memory`, `--max-disk` and `--max-cores`.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use argo::input::Theory;
use argo::output::{ARRAYS, EVENTS, FIELDS, npz};
use serde_json::{Value as Json, json};

fn argo(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_argo")).args(args).output().unwrap()
}

fn scratch(name: &str, content: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("argo-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, content).unwrap();
    path
}

/// An input: the model, sections before the molecule, charge and multiplicity, atoms.
fn input(method: &str, basis: &str, sections: &str, state: (i32, u32), atoms: &str) -> String {
    format!(
        "method = \"{method}\"\nbasis = \"{basis}\"\n{sections}\n[molecule]\ncharge = {}\nmultiplicity = {}\n\
         xyz = \"\"\"\n{atoms}\n\"\"\"\n",
        state.0, state.1
    )
}

const H2: &str = "H 0 0 0\nH 0 0 0.74";

fn h2() -> String {
    input("hf", "sto-3g", "", (0, 1), H2)
}

fn json(path: &Path) -> Json {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// `argo run`: whether it succeeded, its summary, and the path of its archive.
fn run(name: &str, text: &str) -> (bool, Json, PathBuf) {
    let input = scratch(&format!("{name}.toml"), text);
    let result = input.with_extension("json");
    let out = argo(&["run", input.to_str().unwrap(), result.to_str().unwrap()]);
    (out.status.success(), json(&result), input.with_extension("npz"))
}

fn events(archive: &Path) -> Vec<Json> {
    let files = npz::read(archive).unwrap();
    let log = &files.iter().find(|f| f.0 == EVENTS).expect("a log of events").1;
    std::str::from_utf8(log).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect()
}

fn numbers(archive: &Path, name: &str) -> (Vec<usize>, Vec<f64>) {
    match npz::array(archive, name).unwrap() {
        (shape, npz::Data::F64(v)) => (shape, v),
        (shape, npz::Data::I64(v)) => (shape, v.iter().map(|&i| i as f64).collect()),
        (_, npz::Data::Text(v)) => panic!("{name} is text: {v:?}"),
    }
}

/// The DOIs of the papers used.
fn papers(archive: &Path) -> Vec<String> {
    match npz::array(archive, "papers").unwrap() {
        (_, npz::Data::Text(v)) => v,
        other => panic!("not text: {other:?}"),
    }
}

/// An optimization cites its own methods and those of the energies; a single energy does not cite the former. A
/// failed calculation keeps what it used.
#[test]
fn the_papers_used_are_written() {
    use argo::papers::Paper::*;
    let has = |dois: &[String], p: argo::papers::Paper| dois.iter().any(|d| d == p.doi());
    let (ok, _, archive) = run("papers-energy", &h2());
    assert!(ok);
    let energy = papers(&archive);
    for p in [Roothaan1951, ObaraSaika1986, Hehre1969] {
        assert!(has(&energy, p), "{p:?}: {energy:?}");
    }
    for p in [Pulay1980, Pulay1982] {
        assert!(!has(&energy, p), "{p:?}: {energy:?}");
    }
    let (ok, _, archive) = run("papers-water", &input("hf", "sto-3g", "", (0, 1), WATER));
    assert!(ok);
    let water = papers(&archive);
    for p in [Pulay1980, Pulay1982] {
        assert!(has(&water, p), "{p:?}: {water:?}");
    }
    let optimizer = [PulayFogarasi1992, Peng1996, FischerAlmlof1992, Broyden1970, MoreSorensen1983, Lanczos1950];
    let held = "[optimize]\nangles = [{ atoms = [1, 0, 2] }]\n";
    let (ok, _, archive) = run("papers-optimized", &input("hf", "sto-3g", held, (0, 1), WATER));
    assert!(ok);
    let all = papers(&archive);
    for p in optimizer.into_iter().chain([DeglmannFurche2002, Sharada2014, WangSong2016, Pulay1969, Polack2020]) {
        assert!(has(&all, p) && !has(&energy, p), "{p:?}: {all:?}");
    }
}

#[test]
fn plan_without_input_prints_the_whole_network() {
    let out = argo(&["plan"]);
    assert!(out.status.success());
    let dot = String::from_utf8(out.stdout).unwrap();
    assert!(dot.starts_with("digraph argo {"));
    for (theory, prefix) in [(Theory::HartreeFock, ""), (Theory::KohnSham, "ks/")] {
        for e in argo::edges(theory) {
            assert!(dot.contains(&format!("\"{prefix}{}\" [", e.id())), "{} missing", e.id());
        }
    }
}

#[test]
fn plan_with_input_prints_the_estimated_graph_and_computes_nothing() {
    let input = scratch("h2.toml", &h2());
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
    let input = scratch("tiny.toml", &h2());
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
    for args in
        [&[][..], &["a"], &["a", "b"], &["plan", "a", "b"], &["estimate"], &["check"], &["run", "a"], &["--plot", "a"]]
    {
        let out = argo(args);
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        let usage = String::from_utf8_lossy(&out.stderr).to_string();
        assert!(usage.contains(argo::manual::USAGE), "{usage}");
    }
}

#[test]
fn estimate_prints_the_expected_cost_and_computes_nothing() {
    let input = scratch("h2e.toml", &h2());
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
fn limits_on_the_command_line_bound_the_plan() {
    let input = scratch("h2m.toml", &h2());
    let result = input.with_extension("json");
    let (i, r) = (input.to_str().unwrap(), result.to_str().unwrap());
    let out = argo(&["run", i, r, "--max-memory", "1GB", "--max-disk=0", "--max-cores", "2"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(json(&result)["limits"], json!({ "memory_bytes": 1_000_000_000u64, "disk_bytes": 0, "cores": 2 }));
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

/// Every problem of an input at once, with its place, from `check` and in the result of `run`.
#[test]
fn all_problems_of_an_input_are_reported_at_once() {
    let text = input("hf", "sto-3g", "acuracy = \"chemical\"\n[properties]\ndipol = true", (0, 2), H2);
    let path = scratch("wrong.toml", &text);
    let file = path.to_str().unwrap();
    let out = argo(&["check", file]);
    assert_eq!(out.status.code(), Some(1));
    let printed = String::from_utf8(out.stdout).unwrap();
    for (line, word) in [(3, "acuracy"), (5, "dipol"), (8, "multiplicity")] {
        let found = printed.lines().any(|l| l.starts_with(&format!("{file}:{line}:")) && l.contains(word));
        assert!(found, "line {line}, {word}: {printed}");
    }
    assert!(printed.ends_with("3 problems\n"), "{printed}");
    let (ok, summary, _) = run("wrong", &text);
    assert!(!ok);
    assert_eq!(summary["status"], "failed");
    let errors: Vec<&str> = summary["errors"].as_array().unwrap().iter().map(|e| e.as_str().unwrap()).collect();
    assert_eq!(errors, printed.lines().take(3).collect::<Vec<_>>());
    // A valid one.
    let out = argo(&["check", scratch("right.toml", &h2()).to_str().unwrap()]);
    assert!(out.status.success() && String::from_utf8_lossy(&out.stdout).contains("valid"));
}

#[test]
fn an_unreadable_input_fails_with_a_result_file() {
    let result = scratch("none.json", "");
    let out = argo(&["run", "/no/such/input.toml", result.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(1));
    let summary = json(&result);
    assert_eq!(summary["status"], "failed");
    assert!(summary["errors"][0].as_str().unwrap().contains("/no/such/input.toml"), "{summary}");
}

/// The manual in the repository, which mkdocs shows, is the one of this program.
#[test]
fn the_manual_is_up_to_date() {
    let out = argo(&["docs"]);
    assert!(out.status.success());
    let kept = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/index.md")).unwrap();
    assert!(String::from_utf8(out.stdout).unwrap() == kept, "docs/index.md is out of date: run `make docs`");
}

// --- what is written ------------------------------------------------------------------------------

/// The paths of the leaves of a summary, as `FIELDS` writes them; a list counts even if it is empty.
fn paths(at: &str, value: &Json, out: &mut BTreeSet<String>) {
    match value {
        Json::Object(o) => {
            for (key, v) in o {
                let key = if at == "arrays" { "*" } else { key };
                paths(&if at.is_empty() { key.into() } else { format!("{at}.{key}") }, v, out);
            }
        }
        Json::Array(items) => {
            let declared = FIELDS.iter().map(|f| f.0).find(|f| *f == format!("{at}[]") || *f == format!("{at}[][]"));
            out.extend(declared.map(String::from));
            items.iter().for_each(|v| paths(&format!("{at}[]"), v, out));
        }
        _ => {
            out.insert(at.to_string());
        }
    }
}

const WATER: &str = "O 0 0.05 0.10\nH 0 0.85 -0.45\nH 0.05 -0.70 -0.50";
const EVERY_PROPERTY: &str = "[properties]\nenergy = true\nforces = true\nhessian = true\norbital_energies = true\n\
     dipole = true\nquadrupole = true\natomic_charges = { mulliken = true, hirshfeld = true }\n\
     bond_orders = { mayer = true, wiberg = true }\nir_frequencies = true\nir_spectrum.harmonic = true\n\
     raman_spectrum = true\nthermochemistry = true\npolarizability.static = true\nhyperpolarizability = true\n\
     electrostatic_potential = { points = [[0, 0, 3], [1, 2, 3]] }\nelectric_field_gradients = true\n\
     optical_rotation = true\nnmr.shieldings = { reference_ppm = { H = 32 } }";

/// Every declared field and array is written by a calculation it applies to, and nothing else is.
#[test]
fn everything_documented_is_written_and_nothing_else() {
    let held = "[optimize]\ndistances = [{ atoms = [0, 1] }]\n";
    let states = |spin| format!("[excited_states]\nmethod = \"tdhf\"\ncount = 3\n{spin}\n{EVERY_PROPERTY}");
    let cases = [
        ("all-closed", input("hf", "sto-3g", &states("spin = \"both\""), (0, 1), WATER)),
        ("all-open", input("uhf", "sto-3g", &states(""), (1, 2), WATER)),
        ("all-optimized", input("hf", "sto-3g", &format!("{held}{EVERY_PROPERTY}"), (0, 1), WATER)),
        (
            "all-state",
            input(
                "hf",
                "sto-3g",
                "[optimize]\nstate = 1\n[excited_states]\nmethod = \"cis\"\ncount = 2\n",
                (0, 1),
                WATER,
            ),
        ),
    ];
    let (mut fields, mut arrays) = (BTreeSet::new(), BTreeSet::new());
    for (name, text) in &cases {
        let (ok, summary, archive) = run(name, text);
        assert!(ok, "{name}: {}", summary["errors"]);
        assert_eq!(summary["status"], "converged", "{name}");
        paths("", &summary, &mut fields);
        assert_eq!(summary["array_file"], archive.file_name().unwrap().to_str().unwrap());
        // The summary describes the archive as it is.
        let kept: BTreeSet<String> = npz::read(&archive)
            .unwrap()
            .into_iter()
            .filter_map(|f| f.0.strip_suffix(".npy").map(String::from))
            .collect();
        let described: BTreeSet<String> = summary["arrays"].as_object().unwrap().keys().cloned().collect();
        assert_eq!(kept, described, "{name}");
        let dois = papers(&archive);
        assert_eq!(summary["arrays"]["papers"]["shape"], json!([dois.len()]));
        for array in kept.iter().filter(|a| *a != "papers") {
            let (shape, v) = numbers(&archive, array);
            assert_eq!(summary["arrays"][array]["shape"], json!(shape), "{name}: {array}");
            assert!(v.iter().all(|x| x.is_finite()), "{name}: {array}");
        }
        for (property, p) in summary["properties"].as_object().unwrap() {
            assert!(p["array"].as_str().is_none_or(|a| kept.contains(a)), "{name}: {property} names no array");
        }
        arrays.extend(kept);
        assert!(events(&archive).iter().any(|e| e["event"] == "plan"), "{name}");
    }
    // In a solvent: the parts add up, and the free energy is the difference to the gas phase.
    let dmso = "environment.solvent = \"DMSO\"\n";
    let asked = format!("{dmso}properties.solvation_free_energy = true\nproperties.forces = true\n");
    let (ok, summary, _) = run("solvent", &input("hf", "sto-3g", &asked, (0, 1), WATER));
    assert!(ok, "{summary}");
    assert_eq!(summary["input"]["solvent"], "dimethylsulfoxide");
    assert_eq!(summary["warnings"], serde_json::json!([]));
    let number = |property: &str, field: &str| summary["properties"][property][field].as_f64().unwrap();
    let parts = ["one_electron", "two_electron", "nuclear_repulsion", "solvent_electrostatic", "solvent_cds"];
    let sum: f64 = parts.iter().map(|p| number("energy", p)).sum();
    assert!((sum - number("energy", "value")).abs() < 1e-9, "{summary}");
    let free = |field: &str| number("solvation_free_energy", field);
    assert!((free("value") - (number("energy", "value") - free("gas_phase_energy"))).abs() < 1e-9, "{summary}");
    assert!((free("value") - (free("electrostatic") + free("cds"))).abs() < 1e-9 && free("value") < 0.0, "{summary}");
    paths("", &summary, &mut fields);
    // Excited states of both spins.
    let asked = format!("{dmso}[excited_states]\nmethod = \"tdhf\"\ncount = 2\nspin = \"both\"\n");
    let (ok, summary, _) = run("solvent-states", &input("hf", "sto-3g", &asked, (0, 1), WATER));
    assert!(ok && summary["excited_states"]["states"].as_array().unwrap().len() == 4, "{summary}");
    paths("", &summary, &mut fields);
    // So does light.
    let asked = format!("{dmso}properties.optical_rotation = {{ wavelengths_nm = [589.3] }}\n");
    let (ok, summary, _) = run("solvent-light", &input("hf", "sto-3g", &asked, (0, 1), WATER));
    assert!(ok && summary["properties"]["optical_rotation"]["sodium_d"].is_number(), "{summary}");
    // NMR shifts are counted from references in solvents of their own, but for those that are given.
    let asked = format!("{dmso}properties.nmr.shieldings = {{ reference_ppm = {{ H = 32 }} }}\n");
    let (ok, summary, _) = run("solvent-nmr", &input("hf", "sto-3g", &asked, (0, 1), WATER));
    assert!(ok, "{summary}");
    let signals = summary["properties"]["nmr"]["shieldings"]["signals"].as_array().unwrap();
    let of = |element: &str| signals.iter().find(|s| s["element"] == element).unwrap();
    assert_eq!([&of("O")["reference"], &of("O")["reference_medium"]], ["water", "water"]);
    assert_eq!([&of("H")["reference"], &of("H")["reference_medium"]], [&json!("given"), &json!(null)]);
    paths("", &summary, &mut fields);
    // Elements that the model of the solvent has no parameters for are named.
    let hydride = "Li 0 0 0\nH 0 0 1.6\n";
    let (_, summary, _) = run("lithium", &input("hf", "sto-3g", "environment.solvent = \"DMSO\"\n", (0, 1), hydride));
    assert!(summary["warnings"][0].as_str().unwrap().contains("no parameters for Li:"), "{summary}");
    paths("", &summary, &mut fields);
    // The functional is written by its name, and as a table of libxc's names.
    for functional in ["\"pbe\"", "{ gga_x_pbe = 0.5 }"] {
        let text = input("ks", "sto-3g", "", (0, 1), H2);
        let (_, summary, _) = run("pbe", &text.replacen("basis", &format!("functional = {functional}\nbasis"), 1));
        paths("", &summary, &mut fields);
    }
    // (Of the components each has a field of its own.)
    let of = |f: &String| f.strip_prefix("input.functional_components.").is_some();
    assert!(fields.iter().any(of) && fields.remove("input.functional.gga_x_pbe"), "{fields:?}");
    fields.retain(|f| !of(f));
    fields.insert("input.functional_components.*".into());
    let declared: BTreeSet<String> = FIELDS.iter().map(|f| f.0.to_string()).collect();
    assert_eq!(fields, declared);
    let declared: BTreeSet<String> = ARRAYS.iter().map(|a| a.0.to_string()).collect();
    assert_eq!(arrays, declared);
}

/// Only what was asked for is written.
#[test]
fn properties_not_asked_for_are_not_written() {
    let (ok, summary, archive) = run("only-energy", &h2());
    assert!(ok);
    let names: Vec<&String> = summary["properties"].as_object().unwrap().keys().collect();
    assert_eq!(names, ["energy"]);
    let files: Vec<String> = npz::read(&archive).unwrap().into_iter().map(|f| f.0).collect();
    assert_eq!(files, ["papers.npy", EVENTS]);
}

/// The numbers written are those computed: the parts add up, the forces are the slopes of the energy.
#[test]
fn the_numbers_written_fit_together() {
    let at = |name: &str, z: f64| {
        let atoms = format!("H 0 0 0\nH 0 0 {z}");
        run(name, &input("hf", "sto-3g", &format!("accuracy = \"spectroscopic\"\n{EVERY_PROPERTY}"), (0, 1), &atoms))
    };
    let (ok, summary, archive) = at("h2-parts", 0.8);
    assert!(ok, "{summary}");
    let e = &summary["properties"]["energy"];
    let part = |k: &str| e[k].as_f64().unwrap();
    assert!((part("value") + 1.1108).abs() < 1e-3, "{e}");
    assert!((part("one_electron") + part("two_electron") + part("nuclear_repulsion") - part("value")).abs() < 1e-10);
    let energy = |r: (bool, Json, PathBuf)| r.1["properties"]["energy"]["value"].as_f64().unwrap();
    let h = 1e-3;
    let bohr = 0.529177210903;
    let (up, down) = (energy(at("h2-up", 0.8 + h)), energy(at("h2-down", 0.8 - h)));
    let (shape, forces) = numbers(&archive, "forces");
    assert_eq!(shape, [2, 3]);
    assert!((forces[5] + (up - down) / (2.0 * h / bohr)).abs() < 1e-5, "{forces:?}");
    let largest = summary["properties"]["forces"]["largest"].as_f64().unwrap();
    assert!((largest - forces[5].abs()).abs() < 1e-12);
    let (shape, hessian) = numbers(&archive, "hessian");
    assert_eq!(shape, [6, 6]);
    let curvature = (up + down - 2.0 * part("value")) / (h / bohr).powi(2);
    assert!((hessian[35] - curvature).abs() < 1e-3, "{} {curvature}", hessian[35]);
    let (_, orbitals) = numbers(&archive, "orbital_energies");
    let o = &summary["properties"]["orbital_energies"];
    assert_eq!((&o["highest_occupied"], &o["lowest_unoccupied"]), (&json!(orbitals[0]), &json!(orbitals[1])));
}

/// Open shells write their reference, spin counts, ⟨S²⟩ and (UHF) the β orbital energies: triplet
/// H₂ in a minimal basis is one determinant, the same for UHF and ROHF.
#[test]
fn open_shells_write_their_spin() {
    let mut energies = Vec::new();
    for method in ["uhf", "rohf"] {
        let text = input(method, "sto-3g", "[properties]\norbital_energies = true", (0, 3), H2);
        let (ok, summary, archive) = run(&format!("h2-{method}"), &text);
        assert!(ok, "{method}");
        let scf = &summary["scf"];
        assert_eq!(scf["reference"], method, "{scf}");
        assert_eq!((&scf["alpha_electrons"], &scf["beta_electrons"]), (&json!(2), &json!(0)), "{scf}");
        assert!((scf["s_squared"].as_f64().unwrap() - 2.0).abs() < 1e-10, "{scf}");
        // UHF has β orbitals of their own; ROHF one set.
        let beta = npz::array(&archive, "orbital_energies_beta").ok().map(|a| a.0);
        assert_eq!(beta, (method == "uhf").then(|| vec![2]), "{method}");
        energies.push(summary["properties"]["energy"]["value"].as_f64().unwrap());
    }
    assert!((energies[0] - energies[1]).abs() < 1e-10, "{energies:?}");
}

#[test]
fn every_step_of_the_plan_reports_its_measured_time() {
    let (ok, _, archive) = run("h2t", &h2());
    assert!(ok);
    let events = events(&archive);
    let plan = &events.iter().find(|e| e["event"] == "plan").unwrap()["plan"];
    for step in plan["steps"].as_array().unwrap() {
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

const HOOH: &str = "H 0.9 0.8 0.5\nO 0 0.7 0\nO 0 -0.7 0\nH -0.9 -0.8 0.5";

/// The result has the minimum, what became of the constraints, and the energy there; the archive every
/// geometry on the way, as the file for viewers does.
#[test]
fn an_optimization_writes_its_minimum_and_the_way_there() {
    let held = "[optimize]\nconvergence = \"loose\"\ndistances = [{ atoms = [1, 2], value = 1.5 }]\n\
                angles = [{ atoms = [0, 1, 2] }]\n";
    let (ok, summary, archive) = run("hooh", &input("hf", "sto-3g", held, (0, 1), HOOH));
    assert!(ok, "{summary}");
    let g = &summary["optimization"];
    assert_eq!((&g["convergence"], &g["stationary_point"]), (&json!("loose"), &json!("minimum")));
    let (shape, last) = numbers(&archive, "positions");
    assert_eq!(shape, [4, 3]);
    let apart: f64 = (0..3).map(|k| (last[3 + k] - last[6 + k]).powi(2)).sum::<f64>().sqrt();
    assert!((apart - 1.5).abs() < 1e-5, "{apart}");
    assert_eq!(numbers(&archive, "atomic_numbers").1, [1.0, 8.0, 8.0, 1.0]);
    let bond = &g["constraints"][0];
    assert_eq!((&bond["coordinate"], &bond["atoms"]), (&json!("distance"), &json!([1, 2])));
    assert!((bond["value"].as_f64().unwrap() - 1.5).abs() < 1e-5);
    assert!(bond["force"].as_f64().unwrap() > 0.0, "the bond is stretched");
    let energy = |v: &Json| v.as_f64().unwrap();
    assert!((energy(&summary["properties"]["energy"]["value"]) - energy(&g["energy"])).abs() < 1e-7);

    let way = std::fs::read_to_string(archive.with_extension("xyz")).unwrap();
    let n = g["geometries"].as_u64().unwrap() as usize;
    assert_eq!(way.lines().count(), 6 * n);
    let (shape, positions) = numbers(&archive, "trajectory_positions");
    assert_eq!(shape, [n, 4, 3]);
    let words = |l: &str| l.split_whitespace().filter_map(|w| w.parse::<f64>().ok()).collect::<Vec<_>>();
    let atoms = way.lines().enumerate().filter(|(i, _)| i % 6 > 1).flat_map(|(_, l)| words(l));
    let far = atoms.zip(&positions).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert!(far < 1e-6, "{far}");
    let energies: Vec<f64> = way.lines().filter(|l| l.starts_with("energy ")).flat_map(words).collect();
    let (shape, kept) = numbers(&archive, "trajectory_energies");
    assert_eq!(shape, [n]);
    assert!(energies.iter().zip(&kept).all(|(a, b)| (a - b).abs() < 1e-9));
    assert_eq!(numbers(&archive, "trajectory_forces").0, [n, 4, 3]);
}

/// While an optimization runs, both files are complete, and grow by a geometry with every step.
#[test]
fn an_optimization_updates_its_files_after_every_step() {
    use argo::input::parse;
    let request = parse(&input("hf", "sto-3g", "[optimize]", (0, 1), H2)).unwrap();
    let path = scratch("steps.json", "");
    let mut report = argo::output::Report::new(&path);
    report.request(&request, 2, (1, 1, 1));
    for n in 1..=3usize {
        let gradient = [0.0, 0.0, -0.1, 0.0, 0.0, 0.1 / n as f64];
        report.step(&request.molecule, -(n as f64), &gradient).unwrap();
        let summary = json(&path);
        assert_eq!(summary["status"], "running");
        assert_eq!(summary["optimization"]["geometries"], n);
        assert_eq!(summary["optimization"]["energy"], -(n as f64));
        let archive = path.with_extension("npz");
        assert_eq!(numbers(&archive, "trajectory_positions").0, [n, 2, 3]);
        let (_, energies) = numbers(&archive, "trajectory_energies");
        assert_eq!(energies, (1..=n).map(|i| -(i as f64)).collect::<Vec<_>>());
        let (_, forces) = numbers(&archive, "trajectory_forces");
        assert_eq!(forces[6 * n - 1], -0.1 / n as f64);
    }
}

/// A torsion held about atoms that fall in line has no value: an error, with the best geometry kept.
#[test]
fn a_failed_optimization_reports_why_and_keeps_its_best_geometry() {
    let held = "[optimize]\ndihedrals = [{ atoms = [0, 1, 2, 3] }]\n";
    let atoms = "H 0.5 0 -1.5\nC 0 0 -0.6\nC 0 0 0.6\nH 0.5 0 1.5";
    let (ok, summary, archive) = run("acetylene", &input("hf", "sto-3g", held, (0, 1), atoms));
    assert!(!ok);
    assert_eq!(summary["status"], "failed");
    let error = summary["errors"][0].as_str().unwrap();
    assert!(error.contains("dihedral of [0, 1, 2, 3] is undefined"), "{error}");
    assert_eq!(numbers(&archive, "positions").0, [4, 3]);
    assert_eq!(json!(numbers(&archive, "trajectory_energies").0[0]), summary["optimization"]["geometries"]);
}

/// Hybrids give energies, forces and optimizations, alone and in a solvent, and tell their share of exact exchange; that
/// there is no algorithm for their vibrations yet is said.
#[test]
fn hybrids_give_energies_and_forces_but_no_vibrations_yet() {
    let ks = |functional: &str, sections: &str| {
        input("ks", "sto-3g", sections, (0, 1), H2).replacen("basis", &format!("functional = {functional}\nbasis"), 1)
    };
    let energy = |summary: &serde_json::Value| summary["properties"]["energy"]["value"].as_f64().unwrap();
    let (ok, named, _) = run("pbe0-energy", &ks("\"pbe0\"", ""));
    assert!(ok, "{named}");
    assert_eq!(named["input"]["exact_exchange"], json!(0.25));
    let (ok, sum, _) = run("pbe0-sum", &ks("{ gga_x_pbe = 0.75, gga_c_pbe = 1.0, hf = 0.25 }", ""));
    assert!(ok && (energy(&sum) - energy(&named)).abs() < 1e-9, "{sum}");
    assert_eq!(sum["input"]["exact_exchange"], json!(0.25));
    let wet = "properties.solvation_free_energy = true\nenvironment.solvent = \"water\"";
    let (ok, summary, _) = run("pbe0-solvent", &ks("\"pbe0\"", wet));
    assert!(ok && summary["properties"]["solvation_free_energy"]["value"].is_f64(), "{summary}");
    for around in ["", "environment.solvent = \"water\"\n"] {
        let text = ks("\"pbe0\"", &format!("properties.forces = true\noptimize = {{}}\n{around}"));
        let (ok, summary, arrays) = run("pbe0-opt", &text);
        assert!(ok && summary["status"] == "converged", "{summary}");
        assert!(numbers(&arrays, "forces").1.iter().all(|f| f.abs() < 1e-3), "{summary}");
    }
    let (ok, summary, _) = run("pbe0-no", &ks("\"pbe0\"", "properties.ir_frequencies = true"));
    assert!(!ok && summary.to_string().contains("not available with density functionals yet"), "{summary}");
}

/// Energies, forces, optimizations and vibrations of functionals, alone and in a solvent; that there is no algorithm for
/// their polarizabilities yet is said, by every command.
#[test]
fn functionals_give_energies_forces_and_vibrations_but_no_polarizabilities_yet() {
    let ks = |functional: &str, sections: &str| {
        input("ks", "sto-3g", sections, (0, 1), H2).replacen("basis", &format!("functional = {functional}\nbasis"), 1)
    };
    let (ok, summary, _) = run("pbe-energy", &ks("\"pbe\"", ""));
    assert!(ok, "{summary}");
    let energy = &summary["properties"]["energy"];
    let [total, one, two, xc] = ["value", "one_electron", "two_electron", "exchange_correlation"]
        .map(|part| energy[part].as_f64().unwrap_or_else(|| panic!("{part}: {energy}")));
    let nuclei = energy["nuclear_repulsion"].as_f64().unwrap();
    assert!((total - one - two - xc - nuclei).abs() < 1e-9 && xc < -0.5, "{energy}");
    let wet = "properties.solvation_free_energy = true\nenvironment.solvent = \"water\"";
    let (ok, summary, _) = run("pbe-solvent", &ks("\"pbe\"", wet));
    assert!(ok && summary["properties"]["solvation_free_energy"]["value"].is_f64(), "{summary}");
    let why = "not available with density functionals yet";
    // Forces along the bond, equal and opposite; and an optimization ends where there are none.
    for around in ["", "environment.solvent = \"water\"\n"] {
        let (ok, summary, arrays) = run("pbe-forces", &ks("\"pbe\"", &format!("properties.forces = true\n{around}")));
        assert!(ok, "{summary}");
        let forces = numbers(&arrays, "forces").1;
        let sum: Vec<f64> = (0..3).map(|k| forces[k] + forces[3 + k]).collect();
        assert!(forces.len() == 6 && forces.iter().any(|f| f.abs() > 1e-3), "{forces:?}");
        assert!(sum.iter().all(|f| f.abs() < 1e-7), "{sum:?}");
        let text = ks("\"svwn\"", &format!("properties.forces = true\noptimize = {{}}\n{around}"));
        let (ok, summary, arrays) = run("svwn-opt", &text);
        assert!(ok && summary["status"] == "converged", "{summary}");
        assert!(numbers(&arrays, "forces").1.iter().all(|f| f.abs() < 1e-3), "{summary}");
    }
    // Vibrations at the end of an optimization that starts from the Hessian: one of the molecule along its bond, without
    // intensity.
    for around in ["", "environment.solvent = \"water\"\n"] {
        let what = "properties.hessian = true\nproperties.ir_frequencies = true\nproperties.ir_spectrum.harmonic = true\n\
                    properties.thermochemistry = true\noptimize = {}\n";
        let (ok, summary, arrays) = run("pbe-vibrations", &ks("\"pbe\"", &format!("{what}{around}")));
        assert!(ok && summary["status"] == "converged", "{summary}");
        let hessian = numbers(&arrays, "hessian").1;
        assert!(hessian.len() == 36 && (hessian[14] + hessian[17]).abs() < 1e-7, "{hessian:?}");
        let found = summary["properties"].to_string();
        assert!(found.contains("ir_frequencies") && found.contains("ir_spectrum"), "{found}");
        let zero = summary["properties"]["thermochemistry"]["zero_point_energy"].as_f64().unwrap();
        // (4100 to 5500 cm⁻¹ in this basis.)
        assert!((0.0093..0.0125).contains(&zero), "{found}");
    }
    let text = ks("\"pbe\"", "properties.polarizability.static = true");
    let (ok, summary, _) = run("pbe", &text);
    assert!(!ok);
    let said = summary.to_string();
    assert!(said.contains(why), "{said}");
    assert_eq!(summary["input"]["functional"], json!("pbe"));
    assert_eq!(summary["input"]["functional_components"], json!({ "gga_x_pbe": 1.0, "gga_c_pbe": 1.0 }));
    assert_eq!(summary["input"]["exact_exchange"], json!(0.0));
    assert!(summary["input"]["libxc"].is_string());
    let path = scratch("pbe.toml", &text);
    for command in ["check", "plan", "estimate"] {
        let out = argo(&[command, path.to_str().unwrap()]);
        let said = String::from_utf8_lossy(&out.stderr).to_string() + &String::from_utf8_lossy(&out.stdout);
        assert!(!out.status.success() && said.contains(why), "{command}: {said}");
    }
    // An optimization ends in the same way.
    let text = ks("{ lda_x = 0.5 }", "properties.polarizability.static = true\noptimize = {}");
    let (ok, summary, _) = run("pbe-opt", &text);
    assert!(!ok && summary.to_string().contains(why), "{summary}");
    assert_eq!(summary["input"]["functional"], json!({ "lda_x": 0.5 }));
}
