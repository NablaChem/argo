//! Hartree-Fock geometry optimizations by the argo binary.
//!
//! - A few small molecules against numbers of the test suite of optking (`make test-full`).
//! - `make test-geoopt`: whole sets of molecules (hours), to be run after a change of the optimizer
//!   (`src/opt`, `src/geometry.rs`), of the SCF restarts (`src/hf/restart.rs`) or of gradients. Molecule by
//!   molecule, the smallest of all sets first, against the energies and numbers of geometries recorded in
//!   `tests/geometry/hartree_fock.jsonl`. Every result is appended to `target/geoopt/<set>.jsonl` at once;
//!   a rerun of the same binary goes on from there.
//!   - `SET=baker,birkholz,small`  the sets (all by default)
//!   - `ONLY=text`                 cases whose name contains this
//!   - `CORES=8`, `MEMORY=32GB`    limits of argo
//!
//! Where the geometries come from: `tests/geometry/README.md`.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{Value as Json, json};

fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

/// argo's result file for `input`, written to `<dir>/<name>.json`.
fn argo(input: &Path, dir: &Path, name: &str, limits: &[String]) -> Json {
    std::fs::create_dir_all(dir).unwrap();
    let result = dir.join(format!("{name}.json"));
    let _ = std::fs::remove_file(&result);
    let log = std::fs::File::create(dir.join(format!("{name}.log"))).unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_argo"));
    command.arg("run").arg(input).arg(&result).args(limits).stdout(log.try_clone().unwrap()).stderr(log);
    command.status().unwrap();
    let text = std::fs::read_to_string(&result);
    text.ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or(json!({ "status": "failed", "errors": ["no result, see the log"] }))
}

// --- against optking ------------------------------------------------------------------------------

/// optking (BSD-3-Clause, `tests/geometry/LICENSE.optking`), commit 767e2c0,
/// `optking/tests/test_frozen_internals.py`: H-O 0.90 Å, O-O 1.40 Å, H-O-O 100°, H-O-O-H 115°.
const HOOH: &str = "H 0.886326978 0 -0.156283360\nO 0 0 0\nO 0 0 1.4\nH -0.374577975 0.803284671 1.556283360\n";
/// `test_frozen_cart_and_backstep.py`
const HOOH_XYZ: &str = "H 0.9 0.8 0.5\nO 0 0.7 0\nO 0 -0.7 0\nH -0.9 -0.8 0.5\n";
/// `test_opt2_allene.py`, the bent start.
const ALLENE: &str = "H 0 -0.92 -1.8\nH 0 0.92 -1.8\nC 0 0 -1.3\nC 0 0.1 0\nC 0 0 1.3\nH 0.92 0 1.8\nH -0.92 0 1.8\n";
/// `test_sf4_quasilinear.py`
const SF4: &str = "S 0 0 -0.30618267\nF -1.5068842 0 0.56381732\nF 0 -1.74 -0.30618267\nF 0 1.74 -0.30618267\n\
                   F 1.5068842 0 0.56381732\n";

fn optimized(name: &str, basis: &str, fixed: &str, geometry: &str) -> Json {
    let dir = root().join("target/geoopt/small");
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join(format!("{name}.toml"));
    std::fs::write(&input, format!("method = \"rhf\"\nbasis = \"{basis}\"\naccuracy = \"spectroscopic\"\n[optimize]\n{fixed}\n[molecule]\nxyz = \"\"\"\n{geometry}\"\"\"\n")).unwrap();
    let r = argo(&input, &dir, name, &["--max-cores=2".into()]);
    assert_eq!(r["status"], "converged", "{name}: {}", r["errors"]);
    assert_eq!(r["optimization"]["stationary_point"], "minimum", "{name}");
    println!("{name}: {} hartree, {} geometries", r["optimization"]["energy"], r["optimization"]["geometries"]);
    r["optimization"].clone()
}

fn energy(g: &Json) -> f64 {
    g["energy"].as_f64().unwrap()
}

/// Free and with bonds, angles or the torsion held: the same minima as optking (which wants 1e-6 too).
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn minima_are_those_of_optking() {
    let cases = [
        ("hooh", "cc-pvdz", "", HOOH, -150.786766848),
        ("hooh-bonds", "cc-pvdz", "distances = [{ atoms = [0, 1] }, { atoms = [2, 3] }]", HOOH, -150.781130356),
        ("hooh-angles", "cc-pvdz", "angles = [{ atoms = [0, 1, 2] }, { atoms = [1, 2, 3] }]", HOOH, -150.786372411),
        ("allene", "dz", "", ALLENE, -115.8302823663),
        ("sf4", "6-31g*:cart", "", SF4, -795.1433965),
    ];
    for (name, basis, fixed, geometry, expected) in cases {
        let g = optimized(name, basis, fixed, geometry);
        assert!((energy(&g) - expected).abs() < 1.5e-6, "{name}: {} instead of {expected}", g["energy"]);
        assert!(g["geometries"].as_u64().unwrap() <= 25, "{name}: {} geometries", g["geometries"]);
    }
}

/// Atoms held in space. optking's energies (-150.7866742 free, -150.7866491, -150.7866390) are those of density
/// fitting: Psi4 gives them to 1e-7 at the minima argo finds, and these with exact integrals.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn minima_with_atoms_held_in_space_are_those_of_optking() {
    for (name, fixed, expected) in [
        ("hooh-free", "", -150.78676685),
        ("hooh-h-held", "fixed_atoms = [0, 3]", -150.78674145),
        ("hooh-o-held", "fixed_atoms = [1, 2]", -150.78672941),
    ] {
        let g = optimized(name, "cc-pvdz", fixed, HOOH_XYZ);
        assert!((energy(&g) - expected).abs() < 5e-7, "{name}: {} instead of {expected}", g["energy"]);
    }
}

/// A torsion, a bond and an angle driven to values, one at a time and together: the values are met, and the
/// forces on them are the slopes of the energy.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn constraints_are_driven_to_their_targets() {
    let radian = 1f64.to_radians();
    let bohr = 1.0 / 0.529177210903;
    let run = |name: &str, fixed: &[((&str, &str), f64)]| {
        let lines: String =
            fixed.iter().map(|((list, atoms), v)| format!("{list} = [{{ atoms = {atoms}, value = {v} }}]\n")).collect();
        let g = optimized(name, "6-31g", &lines, HOOH);
        for ((what, v), c) in fixed.iter().zip(g["constraints"].as_array().unwrap()) {
            let miss = c["value"].as_f64().unwrap() - v;
            assert!(miss.abs() < 1e-3, "{name}: {what:?} is off by {miss:e}");
        }
        g
    };
    let force = |g: &Json| g["constraints"][0]["force"].as_f64().unwrap();
    for (name, what, v, h, unit) in [
        ("torsion", ("dihedrals", "[0, 1, 2, 3]"), 60.0, 2.0, radian),
        ("bond", ("distances", "[1, 2]"), 1.6, 0.02, bohr),
        ("angle", ("angles", "[0, 1, 2]"), 115.0, 2.0, radian),
    ] {
        let at = |tag: &str, v: f64| run(&format!("hooh-{name}{tag}"), &[(what, v)]);
        let slope = (energy(&at("+", v + h)) - energy(&at("-", v - h))) / (2.0 * h * unit);
        let force = force(&at("", v));
        assert!((slope - force).abs() < 0.03 * force.abs().max(5e-3), "{name}: force {force}, slope {slope}");
    }
    run(
        "hooh-all",
        &[(("distances", "[1, 2]"), 1.6), (("angles", "[0, 1, 2]"), 115.0), (("dihedrals", "[0, 1, 2, 3]"), 60.0)],
    );
}

// --- whole sets -----------------------------------------------------------------------------------

/// No case for Hartree-Fock: noble gases are not bound, the start geometry of the phthalate has two
/// atoms on top of each other, which makes another molecule of it, and fenestradiene (141 atoms, a hundred
/// geometries) takes hours on its own.
const LEFT_OUT: [&str; 4] = ["argon13", "helium", "fenestradiene", "birkholz/diisobutyl-phthalate"];

struct Case {
    set: String,
    name: String,
    input: PathBuf,
    atoms: usize,
}

fn cases(set: &str) -> Vec<Case> {
    let (directory, prefix) = match set {
        "small" => (root().join("tests/geometry"), String::new()),
        _ => (root().join("tests/geometry").join(set), format!("{set}/")),
    };
    let files = std::fs::read_dir(&directory).unwrap_or_else(|e| panic!("no set '{set}': {e}"));
    let inputs = files.map(|f| f.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "toml"));
    inputs
        .map(|input| {
            let name = format!("{prefix}{}", input.file_stem().unwrap().to_str().unwrap());
            let atoms = argo::input::read(&input).unwrap().molecule.symbols.len();
            Case { set: set.to_string(), name, input, atoms }
        })
        .filter(|c| !LEFT_OUT.contains(&c.name.as_str()))
        .collect()
}

fn lines(path: &Path) -> Vec<Json> {
    let text = std::fs::read_to_string(path).unwrap_or_default();
    text.lines().filter_map(|l| serde_json::from_str(l).ok()).collect()
}

fn count(j: &Json) -> u64 {
    j["geometries"].as_u64().unwrap_or(0)
}

/// What is wrong with a result, given the recorded one. The way of an optimization is chaotic: a molecule may
/// take a quarter and three geometries more than recorded, the sum of a set (see below) a tenth more.
fn complaint(found: &Json, recorded: Option<&Json>) -> Option<String> {
    if let Some(why) = found["error"].as_str() {
        return Some(why.to_string());
    }
    if found["stationary_point"] != "minimum" {
        return Some(format!("ended at a stationary point that is not a minimum: {}", found["stationary_point"]));
    }
    let Some(recorded) = recorded else { return Some("no result is recorded".into()) };
    // (Some start with a broken bond or at a transition state.)
    if found["other_molecule"] != recorded["other_molecule"] {
        return Some("other bonds changed than in the recorded result".into());
    }
    let above = found["energy"].as_f64().unwrap() - recorded["energy"].as_f64().unwrap();
    // The planner may choose another energy model on another machine: fitting moves all energies.
    let same_model = found["model"] == recorded["model"];
    if above > if same_model { 1e-5 } else { 5e-3 } {
        return Some(format!("{above:.1e} hartree above the recorded minimum"));
    }
    let (n, r) = (count(found), count(recorded));
    (n > r + r / 4 + 3).then(|| format!("{n} geometries, {r} recorded"))
}

#[test]
#[ignore = "make test-geoopt"]
fn sets_stay_within_their_limits() {
    let set = |var: &str| std::env::var(format!("ARGO_GEOOPT_{var}")).ok().filter(|v| !v.is_empty());
    let sets = set("SET").unwrap_or("small,baker,birkholz".into());
    let only = set("ONLY").unwrap_or_default();
    let mut limits = vec![format!("--max-memory={}", set("MEMORY").unwrap_or("32GB".into()))];
    limits.extend(set("CORES").map(|c| format!("--max-cores={c}")));

    let mut hasher = DefaultHasher::new();
    std::fs::read(env!("CARGO_BIN_EXE_argo")).unwrap().hash(&mut hasher);
    let binary = format!("{:016x}", hasher.finish());
    let recorded: HashMap<String, Json> = lines(&root().join("tests/geometry/hartree_fock.jsonl"))
        .into_iter()
        .map(|j| (j["case"].as_str().unwrap().to_string(), j))
        .collect();

    let mut chosen: Vec<Case> = sets.split(',').flat_map(cases).filter(|c| c.name.contains(&only)).collect();
    chosen.sort_by(|a, b| (a.atoms, &a.name).cmp(&(b.atoms, &b.name)));

    let mut wrong = Vec::new();
    let mut totals: HashMap<&str, [u64; 2]> = HashMap::new();
    for case in &chosen {
        let set = case.set.as_str();
        let dir = root().join("target/geoopt").join(set);
        std::fs::create_dir_all(&dir).unwrap();
        let path = root().join(format!("target/geoopt/{set}.jsonl"));
        let known =
            lines(&path).into_iter().find(|j| j["binary"] == binary.as_str() && j["case"] == case.name.as_str());
        let found = known.unwrap_or_else(|| {
            let name = case.name.rsplit('/').next().unwrap();
            let r = argo(&case.input, &dir, name, &limits);
            let g = &r["optimization"];
            let changed = |k: &str| g[k].as_array().is_some_and(|b| !b.is_empty());
            let mut line = json!({
                "case": case.name, "atoms": case.atoms, "energy": g["energy"], "geometries": g["geometries"],
                "geometries_of_check": g["geometries_of_check"], "saddle_points_left": g["saddle_points_left"],
                "stationary_point": g["stationary_point"], "coordinates": g["coordinates"],
                "scf_iterations": g["scf_iterations"], "wall_s": r["wall_s"], "binary": binary,
            });
            let log = std::fs::read_to_string(dir.join(format!("{name}.log"))).unwrap();
            let model = log.split("energy model: ").nth(1).and_then(|l| l.split(')').next());
            line["model"] = model.into();
            if r["status"] != "converged" {
                line["error"] = r["errors"].to_string().into();
            }
            if changed("broken_bonds") || changed("formed_bonds") {
                line["other_molecule"] = true.into();
            }
            let mut file = std::fs::OpenOptions::new().create(true).append(true).open(&path).unwrap();
            writeln!(file, "{line}").unwrap();
            line
        });
        let before = recorded.get(&case.name);
        let complaint = complaint(&found, before);
        println!(
            "{:<34} {:>4} atoms {:>4} geometries ({} recorded) {:>16} hartree {:>7.0} s  {}",
            case.name,
            case.atoms,
            count(&found),
            before.map_or("none".into(), |b| count(b).to_string()),
            found["energy"].as_f64().map_or("no".into(), |e| format!("{e:.7}")),
            found["wall_s"].as_f64().unwrap_or(0.0),
            complaint.as_deref().unwrap_or("ok")
        );
        std::io::stdout().flush().unwrap();
        if let (Some(b), None) = (before, found["error"].as_str()) {
            let total = totals.entry(set).or_default();
            *total = [total[0] + count(&found), total[1] + count(b)];
        }
        wrong.extend(complaint.map(|c| format!("{}: {c}", case.name)));
    }
    for (set, [total, allowed]) in totals {
        println!("{set}: {total} geometries, {allowed} recorded");
        if total > allowed + allowed / 10 {
            wrong.push(format!("{set}: {total} geometries in total, {allowed} recorded"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
