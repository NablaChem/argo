//! Seminumerical J/K (`hf.jk.snk`), forced in the planner, against energies from exact integrals:
//! PySCF's of `tests/scf/` and `tests/hf/`, those of other codes' test suites in `tests/external/`,
//! and PySCF's for the larger molecules of `tests/perf/`.
//!
//! J is fitted, which alone lowers the energy by about 1e-5 hartree per atom, and by up to 3e-4 in
//! minimal basis sets. For small molecules this part is computed from exact integrals and taken
//! off, so that the rest, the error of the grid, is seen; larger ones are judged by the whole error.

use std::path::{Path, PathBuf};

use faer::Scale;

use super::ScfResult;

use crate::input::Request;
use crate::integrals::{Basis, DfDirect, Direct, JKFIT};
use crate::planner::{Accuracy, Kind, Model, Planner, Steering, Value};

/// Solutions on which the second-order SCF does not converge (issue #13), the last two depending on
/// harmless details such as the exact cutoff of primitive pairs.
const SOFT: [(&str, &str); 8] = [
    ("scf", "boron-dimer-triplet-cc-pvdz-rohf"),
    ("scf", "dicarbon-cc-pvdz-rhf"),
    ("scf", "nitrogen-stretched-cc-pvdz-rhf"),
    ("external/psi4", "scf5-o2-singlet-uhf-cc-pvtz-pk"),
    ("external/psi4", "soscf-ref-o2-triplet-rohf-cc-pvdz-pk"),
    ("external/pyscf", "h4-chain-sto-3g-diffuse-s-rhf"),
    ("scf", "mercapto-cc-pvdz-uhf"),
    ("scf", SCANDIUM),
];

/// Wrong at screening accuracy only (issue #14).
const SCANDIUM: &str = "scandium-hydride-def2-svp-uhf";

/// Nearly dependent diffuse functions: the grid's error is above the tolerance (issue #15).
const DEPENDENT: &str = "lih-custom-basis-rhf";

fn is_soft(name: &str) -> bool {
    SOFT.iter().any(|s| s.1 == name)
}

const LEVELS: [Accuracy; 2] = [Accuracy::Chemical, Accuracy::Screening];

/// Largest error of the grid, hartree per atom.
fn grid_tolerance(accuracy: Accuracy) -> f64 {
    match accuracy {
        Accuracy::Chemical => 4e-5,
        _ => 1e-4,
    }
}

/// Largest error in all against exact integrals, hartree per atom, for more than minimal basis sets.
fn tolerance(accuracy: Accuracy) -> f64 {
    match accuracy {
        Accuracy::Chemical => 2e-5,
        _ => 1e-4,
    }
}

/// The solution by seminumerical J/K, whatever the planner would choose.
fn solve(request: &Request, accuracy: Accuracy, memory: u64) -> Result<ScfResult, String> {
    let edges = crate::edges();
    let steering = Steering { force: vec!["hf.jk.snk".into()], ..Steering::default() };
    let planner = Planner::new(&edges, accuracy, memory, &steering)?;
    let given = request.given()?;
    let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
    let plan = planner.solve(&shapes, &[Kind::Scf]).map_err(|e| e.to_string())?;
    let Value::Scf(r) = planner.execute(&plan, given)?.remove(0).1 else { panic!("not an SCF result") };
    assert_eq!(r.model, Model::Seminumerical);
    Ok(*r)
}

/// Energy of the fitted J less that of the exact J, for the solution's density.
fn fit_error(request: &Request, r: &ScfResult) -> f64 {
    let spin = |c, n| super::density(c, n) * Scale(0.5);
    let d = spin(&r.mo_coeff, r.nalpha) + spin(r.beta.as_ref().map_or(&r.mo_coeff, |b| &b.1), r.nbeta);
    let basis = Basis::new(&request.molecule, &request.basis).unwrap();
    let aux = Basis::new(&request.molecule, JKFIT).unwrap();
    // Parallel loops run inside a pool, as those of a plan do.
    rayon::ThreadPoolBuilder::new().build().unwrap().install(|| {
        let (exact, _) = super::jk_direct::jk_direct(&Direct::new(&basis), &d, 1e-13);
        let fitted = DfDirect::new(&basis, &aux, 1e-12).unwrap();
        let (fitted, _) = super::jk_df_direct::jk_df_direct(&fitted, &d, 1 << 30);
        0.5 * super::linalg::dot(&(fitted - exact), &d)
    })
}

/// Errors per atom of a set of cases; all of them are run before any failure is reported.
#[derive(Default)]
struct Errors(Vec<String>);

impl Errors {
    /// The whole error against the `exact` energy.
    fn check(&mut self, name: &str, request: &Request, exact: f64, accuracy: Accuracy, memory: u64) {
        self.judge(name, request, accuracy, tolerance(accuracy), solve(request, accuracy, memory).map(|r| r.energy - exact));
    }

    /// The error against the `exact` energy without the part of the fit of J.
    fn check_grid(&mut self, name: &str, request: &Request, exact: f64, accuracy: Accuracy) {
        let error = solve(request, accuracy, u64::MAX).map(|r| r.energy - exact - fit_error(request, &r));
        self.judge(name, request, accuracy, grid_tolerance(accuracy), error);
    }

    fn judge(&mut self, name: &str, request: &Request, accuracy: Accuracy, tolerance: f64, error: Result<f64, String>) {
        let error = error.map(|e| e / request.molecule.symbols.len() as f64);
        let line = match &error {
            Ok(e) => format!("{name} {accuracy:?}: {e:+.1e} Eh/atom (tolerance {tolerance:.0e})"),
            Err(e) => format!("{name} {accuracy:?}: {e}"),
        };
        println!("{line}");
        if !error.is_ok_and(|e| e.abs() <= tolerance) {
            self.0.push(line);
        }
    }

    fn finish(self) {
        assert!(self.0.is_empty(), "{} failures:\n{}", self.0.len(), self.0.join("\n"));
    }
}

fn directory(path: &str) -> PathBuf {
    crate::reference::root().join(path)
}

fn read(dir: &Path) -> Request {
    crate::input::read(&dir.join("argo.inp")).unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
}

/// The energy in a case's `expected.json` (one JSON object per line).
fn expected(dir: &Path) -> Option<f64> {
    let text = std::fs::read_to_string(dir.join("expected.json")).unwrap();
    let lines = text.lines().map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap());
    lines.into_iter().find(|v| v["property"] == "energy").map(|v| v["value"].as_f64().unwrap())
}

/// Closed and open shells (UHF, ROHF), H to Sc, minimal to quadruple-zeta basis sets, Cartesian
/// and diffuse functions.
#[test]
fn small_molecules_match_exact_integrals() {
    let mut errors = Errors::default();
    for module in ["scf", "hf"] {
        for case in crate::reference::load(module).iter().filter(|c| !is_soft(&c.name)) {
            for accuracy in LEVELS {
                if (case.name.as_str(), accuracy) != (SCANDIUM, Accuracy::Screening) {
                    errors.check_grid(&case.name, &case.request(), case.value("energy", "pyscf"), accuracy);
                }
            }
        }
    }
    errors.finish();
}

/// Numbers of the Psi4 and PySCF test suites: also atoms, anions, stretched bonds, Cr, and basis
/// sets read from files.
#[test]
fn external_references_are_matched() {
    /// Too slow for a unit test, and Cd, for which there is no fitting basis.
    const LEFT_OUT: [&str; 5] = [
        "crco6-cc-pvtz-rhf",
        "cu3-cc-pvdz-rohf",
        "scf-bz2-benzene-dimer-cc-pvdz-rhf",
        "benzene-cc-pvtz-rhf",
        "aediis-1-cdimidazole-3-21g-rhf",
    ];
    let mut errors = Errors::default();
    for source in ["external/psi4", "external/pyscf"] {
        let mut dirs: Vec<PathBuf> =
            std::fs::read_dir(directory(source)).unwrap().map(|e| e.unwrap().path()).filter(|p| p.is_dir()).collect();
        dirs.sort();
        for dir in dirs {
            let name = dir.file_name().unwrap().to_string_lossy().into_owned();
            if LEFT_OUT.contains(&name.as_str()) || is_soft(&name) || name == DEPENDENT {
                continue;
            }
            if let Some(exact) = expected(&dir) {
                errors.check_grid(&name, &read(&dir), exact, Accuracy::Chemical);
            }
        }
    }
    errors.finish();
}

fn check_directories(cases: &[(&str, Accuracy)]) {
    let mut errors = Errors::default();
    for &(case, accuracy) in cases {
        let dir = directory(case);
        errors.check(case, &read(&dir), expected(&dir).unwrap(), accuracy, u64::MAX);
    }
    errors.finish();
}

/// A peptide and a chain, large enough that pairs, points and distant atoms are left out.
#[test]
fn larger_molecules_match_exact_integrals() {
    check_directories(&[
        ("perf/peptides/gly2-cc-pvdz-energy", Accuracy::Chemical),
        ("perf/alkanes/decane-cc-pvdz-energy", Accuracy::Screening),
    ]);
}

/// Aromatic systems, a triple-zeta basis, a radical, stacked molecules. Takes minutes.
#[test]
#[ignore = "slow"]
fn more_large_molecules_match_exact_integrals() {
    check_directories(&[
        ("external/pyscf/benzene-cc-pvtz-rhf", Accuracy::Chemical),
        ("perf/peptides/gly2-cc-pvdz-energy", Accuracy::Screening),
        ("perf/alkanes/decane-cc-pvdz-energy", Accuracy::Chemical),
        ("perf/open-shells/benzyl-uhf-cc-pvdz-energy", Accuracy::Chemical),
        ("external/psi4/scf-bz2-benzene-dimer-cc-pvdz-rhf", Accuracy::Chemical),
        ("perf/acenes/naphthalene-cc-pvtz-energy", Accuracy::Chemical),
        ("perf/acenes/naphthalene-cc-pvtz-energy", Accuracy::Screening),
    ]);
}

#[test]
#[ignore = "fails: issue #13"]
fn soft_solutions_converge_to_the_exact_energy() {
    let mut errors = Errors::default();
    for (module, name) in SOFT {
        let dir = directory(module).join(name);
        let exact = if module == "scf" { case(module, name).1 } else { expected(&dir).unwrap() };
        errors.check_grid(name, &read(&dir), exact, Accuracy::Chemical);
    }
    errors.finish();
}

#[test]
#[ignore = "fails: issue #15"]
fn nearly_dependent_functions_keep_the_tolerance() {
    let mut errors = Errors::default();
    let dir = directory("external/pyscf").join(DEPENDENT);
    errors.check_grid(DEPENDENT, &read(&dir), expected(&dir).unwrap(), Accuracy::Chemical);
    errors.finish();
}

#[test]
#[ignore = "fails: issue #14"]
fn scandium_hydride_matches_at_screening_accuracy() {
    let mut errors = Errors::default();
    let (request, exact) = case("scf", SCANDIUM);
    errors.check_grid(SCANDIUM, &request, exact, Accuracy::Screening);
    errors.finish();
}

fn case(module: &str, name: &str) -> (Request, f64) {
    let case = crate::reference::load(module).into_iter().find(|c| c.name == name).unwrap();
    (case.request(), case.value("energy", "pyscf"))
}

/// The energy stays the exact one when the molecule is turned and moved, though the points of an
/// atom's grid keep their directions in space.
#[test]
fn turned_and_moved_molecule_keeps_the_exact_energy() {
    let mut errors = Errors::default();
    let (request, exact) = case("hf", "gly1-cc-pvdz");
    for (i, (a, b)) in [(0.4f64, 1.1f64), (1.3, 0.3), (2.2, 2.0)].into_iter().enumerate() {
        let mut turned = request.clone();
        for r in &mut turned.molecule.coords_bohr {
            let [x, y, z] = *r;
            let (x, y) = (a.cos() * x - a.sin() * y, a.sin() * x + a.cos() * y);
            let (y, z) = (b.cos() * y - b.sin() * z, b.sin() * y + b.cos() * z);
            *r = [x + 7.0, y - 3.0, z + 11.0];
        }
        errors.check(&format!("gly1 turned {i}"), &turned, exact, Accuracy::Chemical, u64::MAX);
    }
    errors.finish();
}

/// Molecules far apart have the sum of their exact energies: nothing of one reaches the other, and
/// their atoms are too far away to be on each other's lists. (At 400 bohr the dipoles of two
/// waters interact by less than 1e-7 hartree.)
#[test]
fn distant_molecules_have_the_sum_of_their_exact_energies() {
    let mut errors = Errors::default();
    let (request, exact) = case("hf", "water-cc-pvdz");
    let one = &request.molecule;
    let mut many = request.clone();
    for shift in [[400.0, 0.0, 0.0], [0.0, 400.0, 0.0], [0.0, 0.0, 400.0]] {
        many.molecule.symbols.extend(one.symbols.iter().cloned());
        many.molecule.coords_bohr.extend(one.coords_bohr.iter().map(|r| [r[0] + shift[0], r[1] + shift[1], r[2] + shift[2]]));
    }
    for accuracy in LEVELS {
        errors.check("4 distant waters", &many, 4.0 * exact, accuracy, u64::MAX);
    }
    errors.finish();
}

/// With little memory the integrals of J are partly or never kept: the energy is the same.
#[test]
fn little_memory_keeps_the_exact_energy() {
    let mut errors = Errors::default();
    let (request, exact) = case("hf", "gly1-cc-pvdz");
    for memory in [30_000_000, 60_000_000, 120_000_000] {
        errors.check(&format!("gly1 in {} MB", memory / 1_000_000), &request, exact, Accuracy::Chemical, memory);
    }
    errors.finish();
}
