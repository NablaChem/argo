//! Seminumerical J/K (`hf.jk.snk`), forced in the planner, against energies from exact integrals:
//! PySCF's of `tests/scf/` and `tests/hf/`, those of other codes' test suites in `tests/external/`,
//! and PySCF's for the larger molecules of `tests/perf/`.
//!
//! J is fitted, which alone lowers the energy by about 1e-5 hartree per atom, and by up to 3e-4 in
//! minimal basis sets. For small molecules this part is computed from exact integrals and taken
//! off, so that the rest, the error of the grid, is seen; larger ones are judged by the whole error.

use std::path::{Path, PathBuf};

use super::ScfResult;
use super::routes::{Route, routes_to, unused};

use crate::input::Request;
use crate::integrals::{Basis, DfDirect, Direct, JKFIT, aux_name};
use crate::planner::{Accuracy, Kind, Model, Value};

/// Nearly dependent, very diffuse functions: on a grid that ends too early, or with an overlap fit
/// that keeps the dependent functions, H₄ collapses far below its energy (issue #15).
const DEPENDENT: [&str; 2] = ["lih-custom-basis-rhf", "h4-chain-sto-3g-diffuse-s-rhf"];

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
    let route = Route { force: &["hf.jk.snk"], memory, ..Route::at(accuracy) };
    let Value::Scf(r) = route.solve(request, Kind::Scf).ok_or("no such plan")??.value else {
        panic!("not an SCF result")
    };
    assert_eq!(r.model, Model::HF_SEMINUMERICAL);
    Ok(*r)
}

/// Energy of the fitted J less that of the exact J, for the solution's density.
fn fit_error(request: &Request, r: &ScfResult) -> f64 {
    let d = r.densities().into_iter().reduce(|a, b| a + b).unwrap();
    let basis = Basis::new(&request.molecule, &request.basis).unwrap();
    let aux = Basis::new(&request.molecule, &aux_name(&request.basis)).unwrap();
    // Parallel loops run inside a pool, as those of a plan do.
    rayon::ThreadPoolBuilder::new().build().unwrap().install(|| {
        let (exact, _) = super::jk_direct::jk_direct(&Direct::new(&basis), &d, 1e-13);
        let fitted = DfDirect::new(&basis, &aux, 1e-12);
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
        self.judge(
            name,
            request,
            accuracy,
            tolerance(accuracy),
            solve(request, accuracy, memory).map(|r| r.energy - exact),
        );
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
    crate::input::read(&dir.join("argo.toml")).unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
}

/// The energy in a case's `expected.json` (one JSON object per line).
fn expected(dir: &Path) -> Option<f64> {
    let text = std::fs::read_to_string(dir.join("expected.json")).unwrap();
    let lines = text.lines().map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap());
    lines.into_iter().find(|v| v["property"] == "energy").map(|v| v["value"].as_f64().unwrap())
}

/// Closed and open shells (UHF, ROHF), H to Sc, minimal to quadruple-zeta basis sets, Cartesian
/// and diffuse functions. Among them are solutions with modes the energy hardly depends on (B₂, C₂,
/// stretched N₂, SH, ScH), where DIIS stalls and second-order steps finish.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn small_molecules_match_exact_integrals() {
    let mut errors = Errors::default();
    for module in ["scf", "hf"] {
        for case in crate::reference::load(module).iter() {
            for accuracy in LEVELS {
                errors.check_grid(&case.name, &case.request(), case.value("energy", "pyscf"), accuracy);
            }
        }
    }
    errors.finish();
}

/// Numbers of the Psi4 and PySCF test suites: also atoms, anions, stretched bonds, Cr, and basis
/// sets read from files.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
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
            if LEFT_OUT.contains(&name.as_str()) || DEPENDENT.contains(&name.as_str()) {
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
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn larger_molecules_match_exact_integrals() {
    check_directories(&[
        ("perf/peptides/gly2-cc-pvdz-energy", Accuracy::Chemical),
        ("perf/alkanes/decane-cc-pvdz-energy", Accuracy::Screening),
    ]);
}

/// Aromatic systems, a triple-zeta basis, a radical, stacked molecules. Takes minutes.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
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
fn nearly_dependent_functions_keep_the_tolerance() {
    let mut errors = Errors::default();
    for name in DEPENDENT {
        let dir = directory("external/pyscf").join(name);
        errors.check_grid(name, &read(&dir), expected(&dir).unwrap(), Accuracy::Chemical);
    }
    errors.finish();
}

/// The solution by the forced `route`, or `None` if it does not apply.
fn by_route(request: &Request, route: &str, accuracy: Accuracy) -> Option<Result<ScfResult, String>> {
    let route = Route { force: &[route], memory: 16 << 30, fitting: true, ..Route::at(accuracy) };
    Some(route.solve(request, Kind::Scf)?.map(|solution| match solution.value {
        Value::Scf(r) => *r,
        _ => panic!("not an SCF result"),
    }))
}

/// A hydride with a bond of 1.75 Å.
fn hydride(element: &str, multiplicity: u32, basis: &str) -> Request {
    crate::input::request_of(
        &format!("hf/{basis}"),
        &format!("0 {multiplicity}"),
        &format!("{element} 0 0 0\nH 0 0 1.75"),
    )
}

/// Atoms squeezed together, with Cartesian functions: what the fit of J leaves is that of the Cartesian auxiliary basis
/// that the route takes, and the rest is the error of the grid, as small as elsewhere (issue #75).
#[test]
fn squeezed_pairs_match_exact_integrals() {
    let mut errors = Errors::default();
    for (model, atoms) in [
        ("hf/3-21g:cart", "Ne 0 0 0\nNe 0 0 1.0"),
        ("hf/3-21g:cart", "Ar 0 0 0\nNe 0 0 1.2"),
        ("hf/6-31g*:cart", "Ne 0 0 0\nHe 0 0 0.9"),
        ("hf/6-31g*:cart", "N 0 0 0\nN 0 0 0.8"),
        ("hf/6-31g*", "N 0 0 0\nN 0 0 0.8"),
    ] {
        let request = crate::input::request_of(model, "0 1", atoms);
        let exact = by_route(&request, "hf.jk.s8", Accuracy::Spectroscopic).unwrap().unwrap().energy;
        errors.check_grid(&format!("{model} {}", atoms.replace('\n', " ")), &request, exact, Accuracy::Chemical);
    }
    errors.finish();
}

/// Core functions of the fourth period need more radial points, their diffuse functions more
/// directions, on the coarse grid too, whose errors add up over an SCF (issue #14).
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn fourth_period_matches_exact_integrals() {
    let mut errors = Errors::default();
    for (element, multiplicity, basis) in [
        ("K", 1, "def2-svp"),
        ("Sc", 1, "def2-svp"),
        ("Sc", 3, "def2-tzvp"),
        ("V", 5, "def2-svp"),
        ("Mn", 7, "def2-tzvp"),
        ("Cu", 1, "def2-tzvp"),
        ("Zn", 2, "def2-tzvp"),
        ("Br", 1, "def2-tzvp"),
    ] {
        let request = hydride(element, multiplicity, basis);
        let exact = by_route(&request, "hf.jk.s8", Accuracy::Spectroscopic).unwrap().unwrap().energy;
        for accuracy in LEVELS {
            errors.check_grid(&format!("{element}H {multiplicity} {basis}"), &request, exact, accuracy);
        }
    }
    errors.finish();
}

fn hydrogen_bromide(distance: f64) -> Request {
    crate::input::request_of("hf/def2-svp", "0 1", &format!("Br 0 0 0\nH 0 0 {distance}"))
}

/// A bond of any length to hydrogen leaves K on grids as good as it is for the atoms: the cells of heavy atoms end where
/// their density does (issue #69; with cells that end half-way these are off by 6.5e-5 to 2.9e-4 hartree, in all).
#[test]
fn exchange_is_exact_next_to_hydrogen() {
    let of = |atoms: &str| crate::input::request_of("hf/def2-svp", "0 1", atoms);
    let mut cases: Vec<_> = [1.3, 1.42, 1.5, 1.6, 2.0].map(|r| (format!("HBr {r}"), hydrogen_bromide(r), 2e-5)).into();
    cases.push(("HCl".into(), of("Cl 0 0 0\nH 0 0 1.275"), 4e-5));
    cases.push(("ZnH2".into(), of("Zn 0 0 0\nH 0 0 1.53\nH 0 0 -1.53"), 2e-5));
    cases.push(("H2O2".into(), of("O 0 0.73 -0.05\nO 0 -0.73 -0.05\nH 0.8 0.9 0.4\nH -0.8 -0.9 0.4"), 4e-5));
    let mut failures = Vec::new();
    for (name, request, limit) in cases {
        let exact = by_route(&request, "hf.jk.s8", Accuracy::Spectroscopic).unwrap().unwrap().energy;
        let r = solve(&request, Accuracy::Chemical, 8 << 30).unwrap();
        let off = r.energy - exact - fit_error(&request, &r);
        println!("RESULT {name}: {off:+.1e}");
        if off.abs() > limit {
            failures.push(format!("{name}: {off:+.1e}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The same for the derivatives, by every route that differentiates K on a grid: the force along the bond of HBr and
/// its slope, against exact integrals and what the fitted J adds.
#[test]
fn derivatives_are_exact_next_to_hydrogen() {
    let request = hydrogen_bromide(1.42);
    let of = |kind: Kind, accuracy: Accuracy, force: &[&str]| {
        let route = Route { force, memory: 8 << 30, fitting: true, ..Route::at(accuracy) };
        match route.solve(&request, kind).unwrap_or_else(|| panic!("{force:?}: no plan")).unwrap().value {
            Value::Gradient { gradient, .. } => gradient[1][2],
            Value::Hessian { hessian, .. } => hessian[(5, 5)],
            _ => unreachable!(),
        }
    };
    const STEP: f64 = 0.02;
    let h = STEP / crate::input::ANGSTROM_PER_BOHR;
    let [less, here, more] = [-STEP, 0.0, STEP].map(|by| {
        let request = hydrogen_bromide(1.42 + by);
        fit_error(&request, &by_route(&request, "hf.jk.s8", Accuracy::Spectroscopic).unwrap().unwrap())
    });
    let mut failures = Vec::new();
    for (kind, exact, limit) in [(Kind::Gradient, "hf.grad.exact", 5e-6), (Kind::Hessian, "hf.hess.exact", 1e-5)] {
        let fit = if kind == Kind::Gradient { (more - less) / (2.0 * h) } else { (more - 2.0 * here + less) / (h * h) };
        let expected = of(kind, Accuracy::Spectroscopic, &["hf.jk.s8", exact]) + fit;
        let routes: Vec<_> = routes_to(&[kind]).into_iter().filter(|r| r.contains(".snk")).collect();
        assert!(routes.len() > 1);
        for route in routes {
            let off = of(kind, Accuracy::Chemical, &["hf.jk.snk", route]) - expected;
            println!("RESULT {route}: {off:+.1e} of {expected:.4}");
            if off.abs() > limit {
                failures.push(format!("{route}: {off:+.1e}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Every route of the planner, taken from the list of edges, gives the energy of a heavy atom at every
/// level it serves: the exact one, or that and the errors of its approximations.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn heavy_atoms_by_every_route() {
    let mut errors = Errors::default();
    let mut used = std::collections::BTreeSet::new();
    for (element, multiplicity) in [("Sc", 1), ("Br", 1)] {
        let request = hydride(element, multiplicity, "def2-svp");
        let exact = by_route(&request, "hf.jk.s8", Accuracy::Spectroscopic).unwrap().unwrap().energy;
        for edge in crate::edges(crate::input::Theory::HartreeFock) {
            if ![Kind::Eri, Kind::Jk, Kind::Scf].contains(&edge.output()) {
                continue;
            }
            for accuracy in [Accuracy::Spectroscopic, Accuracy::Chemical, Accuracy::Screening] {
                let Some(r) = by_route(&request, edge.id(), accuracy) else { continue };
                used.insert(edge.id());
                let tolerance = match r.as_ref().map(|r| r.model) {
                    Ok(Model::HF_EXACT) => 1e-7,
                    Ok(Model::HF_SEMINUMERICAL) => grid_tolerance(accuracy),
                    // K is fitted, too.
                    _ => 1e-4,
                };
                let error = r
                    .map(|r| r.energy - exact - if r.model == Model::HF_EXACT { 0.0 } else { fit_error(&request, &r) });
                errors.judge(&format!("{element}H {}", edge.id()), &request, accuracy, tolerance, error);
            }
        }
    }
    let never = unused(&routes_to(&[Kind::Eri, Kind::Jk, Kind::Scf]), &used, &[]);
    assert!(never.is_empty(), "{never:?}");
    errors.finish();
}

/// The largest error of an energy whose density is not quite converged, hartree in all.
fn converged(accuracy: Accuracy) -> f64 {
    match accuracy {
        Accuracy::Spectroscopic => 1e-10,
        Accuracy::Chemical => 1e-9,
        Accuracy::Screening => 5e-9,
    }
}

/// Every SCF with exact integrals, from every first density, gives the four-index energy of `request`: the errors of
/// changes on grids are of second order in them, not of first (issue #36).
fn exact_from_every_guess(name: &str, request: &Request, tolerance: impl Fn(Accuracy) -> f64) {
    let levels = [Accuracy::Spectroscopic, Accuracy::Chemical, Accuracy::Screening];
    // At each level, whose surface a solvent has.
    let exact = levels.map(|a| Route { force: &["hf.scf", "hf.jk.s8"], ..Route::at(a) }.scf(request).0);
    // What is not of the electrons and the solvent's charges: the constant part of a solvent.
    let rest =
        |r: &ScfResult| r.energy - r.e_one - r.e_two - r.enuc - r.solvent.as_ref().map_or(0.0, |s| s.electrostatic);
    let mut wrong = Vec::new();
    for route in routes_to(&[Kind::Scf]) {
        for guess in routes_to(&[Kind::Density]) {
            for (accuracy, exact) in levels.into_iter().zip(&exact) {
                let steps = Route { force: &[route, guess], fitting: true, ..Route::at(accuracy) };
                // (A route without fitting has no plan for some; nor has a guess that has to be given.)
                let Some(solution) = steps.solve(request, Kind::Scf) else { continue };
                let Value::Scf(r) = solution.unwrap().value else { panic!("not an SCF result") };
                if r.model != Model::HF_EXACT {
                    continue;
                }
                let error = r.energy - exact.energy;
                let parts = rest(&r) - rest(exact);
                println!("{name} {route} {guess} {accuracy:?}: {error:+.1e}");
                if error.abs() > tolerance(accuracy) || parts.abs() > 1e-9 {
                    wrong.push(format!("{route} {guess} {accuracy:?}: {error:+.1e}, parts {parts:+.1e}"));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{name}: {wrong:#?}");
}

const WATER: &str = "O 0 0 0.117\nH 0 0.757 -0.471\nH 0 -0.757 -0.471";

#[test]
fn exact_energy_from_every_guess() {
    exact_from_every_guess("water", &crate::input::request_of("hf/6-31g", "0 1", WATER), converged);
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn exact_energy_of_more_molecules_from_every_guess() {
    for (method, state, atoms) in [
        ("uhf/6-31g*", "1 2", WATER),
        ("rohf/6-31g*", "0 3", "C 0 0 0\nH 0 0.99 0.42\nH 0 -0.99 0.42"),
        ("hf/def2-svp", "0 1", "Na 0 0 0\nCl 0 0 2.36"),
    ] {
        let request = crate::input::request_of(method, state, atoms);
        exact_from_every_guess(&format!("{method} {state}"), &request, converged);
    }
    exact_from_every_guess("wet", &super::solvent_tests::wet("hf/6-31g*", "0 1", WATER, "water"), converged);
}

/// The draft on grids ends at a saddle point 2.4e-4 hartree above the minimum: the change from the density of the
/// four-index build is large. What the coarse grid does to the last small changes must not be multiplied by it (issue #77).
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn exact_energy_far_from_the_draft() {
    let oxygen = crate::input::request_of("rohf/6-31g*", "0 3", "O 0 0 0\nO 0 0 1.21");
    exact_from_every_guess("oxygen", &oxygen, converged);
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn exact_energy_of_heavy_atoms_from_every_guess() {
    for (element, multiplicity) in [("Sc", 1), ("Br", 1), ("Zn", 2)] {
        exact_from_every_guess(element, &hydride(element, multiplicity, "def2-svp"), converged);
    }
}

/// The iterations a worse first density takes are in the cost of every SCF.
#[test]
fn worse_first_densities_cost_more() {
    let request = hydride("Sc", 1, "def2-svp");
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    let mut compared = 0;
    for route in routes_to(&[Kind::Scf]) {
        for accuracy in [Accuracy::Spectroscopic, Accuracy::Chemical, Accuracy::Screening] {
            let [sad, core] = ["hf.guess.sad", "hf.guess.core"].map(|guess| {
                let steering =
                    crate::planner::Steering { force: vec![route.into(), guess.into()], ..Default::default() };
                let planner = crate::planner::Planner::new(&edges, accuracy, 16 << 30, &steering).unwrap();
                let mut given = request.given().unwrap();
                given.push((Kind::AuxBasis, Value::Basis(Basis::new(&request.molecule, JKFIT).unwrap())));
                let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
                let plan = planner.solve(&shapes, &[Kind::Scf]).ok()?;
                Some(plan.steps.iter().find(|s| s.kind == Kind::Scf).unwrap().estimate.time_s)
            });
            let (Some(sad), Some(core)) = (sad, core) else { continue };
            compared += 1;
            assert!(core > sad, "{route} {accuracy:?}: {core} s from the core guess, {sad} s from atomic densities");
        }
    }
    assert!(compared > 0);
}

/// Rings in basis sets with nearly dependent functions, whose overlap the coarse grid misses unless it
/// is refined (issue #19). Energies: PySCF, exact integrals. Takes minutes; that the grids fit is tested
/// in `jk_snk.rs`.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn rings_in_triple_zeta_basis_sets_have_a_grid() {
    let mut errors = Errors::default();
    for (case, exact) in [("benzene", -230.78570999478612), ("naphthalene", -383.48818775769683)] {
        let mut request = read(&directory("perf/acenes").join(format!("{case}-cc-pvtz-energy")));
        request.basis = "def2-tzvpp".into();
        request.molecule.basis = request.basis.clone();
        errors.check(case, &request, exact, Accuracy::Chemical, 16 << 30);
        errors.check(case, &request, exact, Accuracy::Screening, 16 << 30);
    }
    errors.finish();
}

fn case(module: &str, name: &str) -> (Request, f64) {
    let case = crate::reference::load(module).into_iter().find(|c| c.name == name).unwrap();
    (case.request(), case.value("energy", "pyscf"))
}

/// The energy stays the exact one when the molecule is turned and moved, though the points of an
/// atom's grid keep their directions in space.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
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
        many.molecule
            .coords_bohr
            .extend(one.coords_bohr.iter().map(|r| [r[0] + shift[0], r[1] + shift[1], r[2] + shift[2]]));
    }
    for accuracy in LEVELS {
        errors.check("4 distant waters", &many, 4.0 * exact, accuracy, u64::MAX);
    }
    errors.finish();
}

/// With little memory the integrals of J are partly or never kept: the energy is the same.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn little_memory_keeps_the_exact_energy() {
    let mut errors = Errors::default();
    let (request, exact) = case("hf", "gly1-cc-pvdz");
    for memory in [30_000_000, 60_000_000, 120_000_000] {
        errors.check(&format!("gly1 in {} MB", memory / 1_000_000), &request, exact, Accuracy::Chemical, memory);
    }
    errors.finish();
}
