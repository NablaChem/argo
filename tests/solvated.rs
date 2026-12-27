//! Everything argo calculates, for a small molecule in a solvent, from an input file to the result files. All
//! properties are taken from the program's own list, so a new one is tested here too, and fails until its result knows
//! of the solvent. The numbers themselves are compared with other programs and with differences in the tests of the
//! modules.

use std::path::PathBuf;
use std::process::Command;

use argo::input::{PROPERTIES, Property};
use argo::output::{EVENTS, npz};
use serde_json::Value as Json;

/// Without any symmetry, so that every number has a reason to differ from 0.
const PEROXIDE: &str = "H 0.10 0.90 0.52\nO 0.05 0.70 -0.40\nO -0.02 -0.72 -0.30\nH 0.70 -0.95 0.35";
const WATER: &str = "O 0 0.05 0.10\nH 0 0.85 -0.45\nH 0.05 -0.70 -0.50";
const FORMALDEHYDE: &str = "C 0 0 -0.55\nO 0.05 0 0.68\nH 0 0.94 -1.13\nH 0 -0.94 -1.13";

const IN_WATER: &str = "[environment]\nsolvent = \"water\"\n";

/// An input: the method, sections before the molecule, charge and multiplicity, atoms.
fn input(method: &str, sections: &str, state: (i32, u32), atoms: &str) -> String {
    format!(
        "method = \"{method}\"\nbasis = \"sto-3g\"\n{sections}\n[molecule]\ncharge = {}\nmultiplicity = {}\n\
         xyz = \"\"\"\n{atoms}\n\"\"\"\n",
        state.0, state.1
    )
}

/// What `argo run` makes of an input: its summary, and its archive.
struct Results {
    summary: Json,
    archive: PathBuf,
}

/// The results, or the errors of the input or the calculation.
fn run(name: &str, text: &str) -> Result<Results, String> {
    let dir = std::env::temp_dir().join(format!("argo-solvated-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join(format!("{name}.toml"));
    std::fs::write(&input, text).unwrap();
    let result = input.with_extension("json");
    // (Tests run side by side.)
    let few = ["run", "--max-cores", "2"];
    Command::new(env!("CARGO_BIN_EXE_argo")).args(few).arg(&input).arg(&result).output().unwrap();
    let summary: Json = serde_json::from_str(&std::fs::read_to_string(&result).unwrap()).unwrap();
    if summary["status"] == "converged" {
        Ok(Results { summary, archive: input.with_extension("npz") })
    } else {
        Err(summary["errors"].to_string())
    }
}

/// `argo check`: whether the input is valid.
fn valid(name: &str, text: &str) -> bool {
    let path = std::env::temp_dir().join(format!("argo-solvated-{}-{name}.toml", std::process::id()));
    std::fs::write(&path, text).unwrap();
    let valid = Command::new(env!("CARGO_BIN_EXE_argo")).arg("check").arg(&path).output().unwrap().status.success();
    std::fs::remove_file(&path).unwrap();
    valid
}

/// All numbers under `value`, by their paths; those of a list together.
fn leaves(at: &str, value: &Json, out: &mut Vec<(String, Vec<f64>)>) {
    match value {
        Json::Object(o) => o.iter().for_each(|(key, v)| leaves(&format!("{at}.{key}"), v, out)),
        Json::Array(items) => items.iter().for_each(|v| leaves(&format!("{at}[]"), v, out)),
        Json::Number(n) => match out.iter_mut().find(|(path, _)| path == at) {
            Some((_, all)) => all.push(n.as_f64().unwrap()),
            None => out.push((at.to_string(), vec![n.as_f64().unwrap()])),
        },
        _ => (),
    }
}

impl Results {
    /// The part of the summary for a property.
    fn of(&self, p: &Property) -> &Json {
        let all = &self.summary["properties"][p.name];
        p.flavour.map_or(all, |f| &all[f])
    }

    /// All numbers of a property that a calculation gives (no conditions): those in the summary, and the array.
    fn numbers(&self, p: &Property) -> Vec<(String, Vec<f64>)> {
        const GIVEN: [&str; 7] =
            [".temperature", ".pressure", ".symmetry_number", ".origin[]", ".broadening_ev", ".atoms[]", ".intensity"];
        let mut out = Vec::new();
        leaves("", self.of(p), &mut out);
        out.retain(|(path, _)| !GIVEN.iter().any(|g| path.ends_with(g)));
        if let Some(name) = self.of(p)["array"].as_str()
            && let (_, npz::Data::F64(v)) = npz::array(&self.archive, name).unwrap()
        {
            out.push((format!(".{name}"), v));
        }
        out
    }

    /// Whether a reaction field was planned and used.
    fn in_reaction_field(&self) -> bool {
        let files = npz::read(&self.archive).unwrap();
        let log = &files.iter().find(|f| f.0 == EVENTS).expect("a log of events").1;
        let mut events = std::str::from_utf8(log).unwrap().lines().map(|l| serde_json::from_str::<Json>(l).unwrap());
        // (An optimization lists the edges of a geometry, any other calculation the steps it has made.)
        let edge = |e: &Json| e.as_str().is_some_and(|id| id.starts_with("solvent."));
        let step = |s: &Json| edge(&s["edge"]) && s["runs"].as_u64().is_none_or(|n| n > 0);
        let any = |list: &Json, of: &dyn Fn(&Json) -> bool| list.as_array().is_some_and(|l| l.iter().any(of));
        events.any(|e| any(&e["algorithms"], &edge) || any(&e["plan"]["steps"], &step))
    }
}

impl Drop for Results {
    fn drop(&mut self) {
        for end in ["toml", "json", "npz", "xyz"] {
            let _ = std::fs::remove_file(self.archive.with_extension(end));
        }
    }
}

/// The properties argo has.
fn properties() -> impl Iterator<Item = &'static Property> {
    PROPERTIES.iter().filter(|p| p.target.is_some())
}

/// The line that asks for a property.
fn asks(p: &Property) -> String {
    let value = match p.name {
        "electrostatic_potential" => "{ points = [[0, 0, 3], [1, 2, 3]] }",
        "optical_rotation" => "{ wavelengths_nm = [365, 589.3] }",
        _ => "true",
    };
    let flavour = p.flavour.map(|f| format!(".{f}")).unwrap_or_default();
    format!("properties.{}{flavour} = {value}\n", p.name)
}

fn norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn apart(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0, |m, (a, b)| m.max((a - b).abs()))
}

/// Whether the numbers of a property are not those of the gas phase.
fn differ(name: &str, wet: &Results, dry: &Results, p: &Property) -> bool {
    let (wet, dry) = (wet.numbers(p), dry.numbers(p));
    assert!(!wet.is_empty() && wet.iter().all(|(_, v)| v.iter().all(|x| x.is_finite())), "{name}: {wet:?}");
    // (Parts of the solvent alone, as in the energy, have nothing to compare with.)
    let pairs = wet.iter().filter_map(|(path, a)| Some((a, &dry.iter().find(|(other, _)| other == path)?.1)));
    pairs.into_iter().any(|(a, b)| a.len() != b.len() || apart(a, b) > 1e-5 * norm(a))
}

/// Each property on its own: what it takes is planned, there is a reaction field in it, and it is not that of the gas
/// phase. The solvation free energy needs a solvent.
#[test]
fn every_property_is_that_in_the_solvent() {
    for p in properties() {
        let name = format!("one-{}-{}", p.name, p.flavour.unwrap_or_default());
        let of = |solvent: &str| input("hf", &format!("{}{solvent}", asks(p)), (0, 1), PEROXIDE);
        let wet = run(&name, &of(IN_WATER)).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(wet.in_reaction_field(), "{name}: no reaction field");
        match run(&format!("{name}-dry"), &of("")) {
            Ok(dry) => assert!(differ(&name, &wet, &dry, p), "{name}: as in the gas phase"),
            Err(e) => assert!(p.name == "solvation_free_energy" && e.contains("environment.solvent"), "{name}: {e}"),
        }
    }
}

/// All properties that a reference has, for one molecule: at every level of accuracy each is there and that of the
/// solvent, and the levels agree as well as their points on the cavity do. What a reference has in the gas phase it has
/// in a solvent, too.
fn levels_agree(method: &str, state: (i32, u32)) {
    let of = |solvent: &str, accuracy: &str, asked: &[&Property]| {
        let asked: String = asked.iter().map(|p| asks(p)).collect();
        input(method, &format!("accuracy = \"{accuracy}\"\n{asked}{solvent}"), state, WATER)
    };
    let asked: Vec<&Property> = properties()
        .filter(|p| {
            let there = |solvent| valid(&format!("{method}-{}", p.name), &of(solvent, "chemical", &[p]));
            assert!(there(IN_WATER) >= there(""), "{method}: {} is refused in a solvent", p.name);
            there(IN_WATER)
        })
        .collect();
    assert!(asked.len() > properties().count() - 3, "{method}: {}", asked.len());
    let mut wrong = Vec::new();
    // (Some at a time: the time to plan grows faster than their number.)
    for (n, asked) in asked.chunks(3).enumerate() {
        let others: Vec<&Property> = asked.iter().copied().filter(|p| p.name != "solvation_free_energy").collect();
        let at = |accuracy: &str| {
            let name = format!("{method}-{accuracy}-{n}");
            let wet = run(&name, &of(IN_WATER, accuracy, asked)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let dry = run(&format!("{name}-dry"), &of("", accuracy, &others)).unwrap_or_else(|e| panic!("{name}: {e}"));
            for p in &others {
                assert!(differ(&format!("{name} {}", p.name), &wet, &dry, p), "{name}: {} as in the gas phase", p.name);
            }
            wet
        };
        let best = at("spectroscopic");
        for (accuracy, allowed) in [("chemical", 0.02), ("screening", 0.03)] {
            let found = at(accuracy);
            for p in asked {
                for ((path, a), (_, b)) in found.numbers(p).iter().zip(&best.numbers(p)) {
                    // (Water turns no light.)
                    if norm(b) < 1e-9 {
                        continue;
                    }
                    let off = apart(a, b) / norm(b);
                    println!("RESULT {method} {accuracy} {}{path}: {off:.1e} of {:.3e}", p.name, norm(b));
                    if a.len() != b.len() || off > allowed {
                        wrong.push(format!("{accuracy} {}{path}: {a:?} {b:?}", p.name));
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{method}: {wrong:#?}");
}

#[test]
fn closed_shells_have_every_property_at_every_accuracy() {
    levels_agree("rhf", (0, 1));
}

#[test]
fn open_shells_have_every_property_at_every_accuracy() {
    levels_agree("uhf", (1, 2));
}

#[test]
fn restricted_open_shells_have_every_property_at_every_accuracy() {
    levels_agree("rohf", (1, 2));
}

/// An optimization in a solvent ends at a minimum of the energy in the solvent: the energy, the forces and the frequencies
/// of a calculation of its own there say so, and the gas phase has its minimum elsewhere.
#[test]
fn optimizations_end_at_a_minimum_in_the_solvent() {
    for (method, state) in [("rhf", (0, 1)), ("uhf", (1, 2)), ("rohf", (1, 2))] {
        for accuracy in ["screening", "chemical"] {
            let name = format!("optimized-{method}-{accuracy}");
            let accuracy = format!("accuracy = \"{accuracy}\"\n");
            let optimized = |solvent: &str, name: &str| {
                run(name, &input(method, &format!("{accuracy}{solvent}[optimize]\n"), state, WATER))
                    .unwrap_or_else(|e| panic!("{name}: {e}"))
            };
            let (wet, dry) = (optimized(IN_WATER, &name), optimized("", &format!("{name}-dry")));
            assert!(wet.in_reaction_field(), "{name}");
            let there = |of: &Results| {
                let (shape, at) = match npz::array(&of.archive, "positions").unwrap() {
                    (shape, npz::Data::F64(v)) => (shape, v),
                    _ => panic!("not numbers"),
                };
                assert_eq!(shape, [3, 3]);
                let atoms: Vec<String> = ["O", "H", "H"]
                    .iter()
                    .zip(at.chunks(3))
                    .map(|(z, r)| format!("{z} {} {} {}", r[0], r[1], r[2]))
                    .collect();
                let asked = "properties.forces = true\nproperties.ir_frequencies = true\n";
                let text = input(method, &format!("{accuracy}{asked}{IN_WATER}"), state, &atoms.join("\n"));
                run(&format!("{name}-there"), &text).unwrap_or_else(|e| panic!("{name}: {e}"))
            };
            let number =
                |of: &Results, property: &str, field: &str| of.summary["properties"][property][field].as_f64().unwrap();
            let read = |of: &Results| (number(of, "energy", "value"), number(of, "forces", "largest").abs());
            let imaginary = |of: &Results| number(of, "ir_frequencies", "imaginary");
            let found = there(&wet);
            let ((energy, here), saddle) = (read(&found), imaginary(&found));
            drop(found);
            let (_, elsewhere) = read(&there(&dry));
            let off = energy - wet.summary["optimization"]["energy"].as_f64().unwrap();
            println!("RESULT {name}: energy off by {off:.1e}, forces {here:.1e}, at the other minimum {elsewhere:.1e}");
            assert!(off.abs() < 1e-6 && here < 6e-4 && elsewhere > 3.0 * here && saddle == 0.0, "{name}");
        }
    }
}

/// Excited states of every reference that has them, at every level of accuracy, are those in the solvent.
#[test]
fn excited_states_are_those_in_the_solvent() {
    for (method, state) in [("rhf", (0, 1)), ("uhf", (1, 2))] {
        for theory in ["tdhf", "cis"] {
            let mut energies: Vec<Vec<f64>> = Vec::new();
            for accuracy in ["spectroscopic", "chemical", "screening"] {
                let name = format!("states-{method}-{theory}-{accuracy}");
                let of = |solvent: &str, name: &str| {
                    let states = format!("[excited_states]\nmethod = \"{theory}\"\ncount = 3\n");
                    let text = input(method, &format!("accuracy = \"{accuracy}\"\n{solvent}{states}"), state, WATER);
                    run(name, &text).unwrap_or_else(|e| panic!("{name}: {e}"))
                };
                let (wet, dry) = (of(IN_WATER, &name), of("", &format!("{name}-dry")));
                assert!(wet.in_reaction_field(), "{name}");
                let energy = |r: &Results| -> Vec<f64> {
                    let states = r.summary["excited_states"]["states"].as_array().unwrap();
                    states.iter().map(|s| s["energy"].as_f64().unwrap()).collect()
                };
                let (wet, dry) = (energy(&wet), energy(&dry));
                println!("RESULT {name}: {wet:?}, gas phase {dry:?}");
                assert!(wet.len() >= 3 && wet.iter().zip(&dry).all(|(a, b)| (a - b).abs() > 1e-5), "{name}");
                energies.push(wet);
            }
            for (other, allowed) in [(1, 3e-4), (2, 1e-3)] {
                assert!(apart(&energies[0], &energies[other]) < allowed, "{method} {theory}: {energies:?}");
            }
        }
    }
}

/// So is the optimization of one.
#[test]
fn an_excited_state_is_optimized_in_the_solvent() {
    let states = "[optimize]\nstate = 1\n[excited_states]\nmethod = \"cis\"\ncount = 1\nspin = \"singlet\"\n";
    let of = |solvent: &str, name: &str| {
        let text = input("rhf", &format!("accuracy = \"screening\"\n{solvent}{states}"), (0, 1), FORMALDEHYDE);
        run(name, &text).unwrap_or_else(|e| panic!("{name}: {e}"))
    };
    let (wet, dry) = (of(IN_WATER, "optimized-state"), of("", "optimized-state-dry"));
    let energy = |r: &Results| r.summary["optimization"]["excitation_energy"].as_f64().unwrap();
    println!("RESULT {} {}", energy(&wet), energy(&dry));
    assert!(wet.in_reaction_field() && (energy(&wet) - energy(&dry)).abs() > 1e-4);
}

/// A solvent given by its parameters is the one of the database with the same parameters; one that cannot be polarized
/// has no electrostatic energy.
#[test]
fn solvents_given_by_their_parameters_are_those_known_by_name() {
    let of = |solvent: &str, name: &str| {
        let sections = format!(
            "[environment]\nsolvent = {solvent}\n[properties]\nforces = true\n[excited_states]\nmethod = \"cis\"\ncount = 1\n"
        );
        run(name, &input("rhf", &sections, (0, 1), WATER)).unwrap_or_else(|e| panic!("{name}: {e}"))
    };
    let named = of("\"acetonitrile\"", "by-name");
    let numbers = "refractive_index = 1.3442, acidity = 0.07, basicity = 0.32, surface_tension = 41.25";
    let given = of(&format!("{{ name = \"mine\", epsilon = 35.688, {numbers} }}"), "by-parameters");
    assert_eq!(given.summary["input"]["solvent"], "mine");
    assert_eq!(given.summary["input"]["solvent_parameters"], named.summary["input"]["solvent_parameters"]);
    for part in ["value", "solvent_electrostatic", "solvent_cds"] {
        let e = |r: &Results| r.summary["properties"]["energy"][part].as_f64().unwrap();
        assert!((e(&given) - e(&named)).abs() < 1e-10, "{part}: {} {}", e(&given), e(&named));
    }
    let state = |r: &Results| r.summary["excited_states"]["states"][0]["energy"].as_f64().unwrap();
    assert!((state(&given) - state(&named)).abs() < 1e-7);
    let vacuum = "{ epsilon = 1, refractive_index = 1, acidity = 0, basicity = 0, surface_tension = 0 }";
    let empty = of(vacuum, "not-polarizable");
    assert_eq!(empty.summary["input"]["solvent"], "custom");
    let left = empty.summary["properties"]["energy"]["solvent_electrostatic"].as_f64().unwrap();
    assert!(left.abs() < 1e-12, "{left}");
}
