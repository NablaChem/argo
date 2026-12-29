//! What functionals with a share of exact exchange have that others have not: Hartree-Fock at the one end, pure functionals
//! at the other, and routes of their own. (Energies against PySCF are in `tests.rs`.)

use std::collections::BTreeSet;

use super::tests::{HYBRID_ROUTES, LEVELS, WATER, functional, planned_within, request, scf};
use crate::hf::Restart;
use crate::hf::routes::{Route, routes_with};
use crate::input::Request;
use crate::integrals::Basis;
use crate::planner::{Accuracy, Kind, Value};

const CHEMICAL: Accuracy = Accuracy::Chemical;

fn energy(request: &Request, force: &[&str]) -> f64 {
    scf(request, CHEMICAL, force).unwrap_or_else(|| panic!("{force:?}: no plan")).energy
}

fn hartree_fock(method: &str, state: &str) -> Request {
    crate::input::parse(&crate::input::text_of(&format!("{method}/6-31g"), state, WATER)).unwrap()
}

/// PBE0 by its parts, in any way to write them down, and shares of exact exchange that add up to nothing.
#[test]
fn functionals_are_what_their_parts_add_up_to() {
    let of = |f: &str, force: &[&str]| energy(&request("rks", f, "0 1", WATER), force);
    let exact = ["ks.hybrid.jk.s8", "ks.xc.density"];
    let pbe0 = of("\"pbe0\"", &exact);
    for parts in ["{ gga_x_pbe = 0.75, gga_c_pbe = 1.0, hf = 0.25 }", "{ hyb_gga_xc_pbeh = 1.0 }"] {
        assert!((of(parts, &exact) - pbe0).abs() < 1e-10, "{parts}");
    }
    let (pure, cancelled) =
        ("{ gga_x_pbe = 0.75, gga_c_pbe = 1.0 }", "{ gga_x_pbe = 0.75, gga_c_pbe = 1.0, hf = 0.0 }");
    let without = of(pure, &["ks.j.exact", "ks.xc.density"]);
    for f in [cancelled, "{ hyb_gga_xc_pbeh = 1.0, hf = -0.25 }"] {
        assert!((of(f, &["ks.j.exact", "ks.xc.density"]) - without).abs() < 1e-10, "{f}");
    }
    assert!((pbe0 - without).abs() > 1.0);
    // The energy is not linear in the share, but nearly: any share works, with a small one next to none.
    let little = of("{ gga_x_pbe = 0.75, gga_c_pbe = 1.0, hf = 1e-6 }", &exact);
    assert!((little - without).abs() < 1e-4 && little < without, "{little} {without}");
}

/// All exact exchange and no other functional is Hartree-Fock, by every route, whatever the shell.
#[test]
fn exact_exchange_alone_is_hartree_fock() {
    for (method, theirs, state) in [("rks", "rhf", "0 1"), ("uks", "uhf", "1 2"), ("roks", "rohf", "1 2")] {
        let (ks, hf) = (request(method, "{ hf = 1.0 }", state, WATER), hartree_fock(theirs, state));
        let of = |id| energy(&hf, &[id]);
        let (exact, fitted, grid) = (of("hf.jk.s8"), of("hf.jk.df"), of("hf.jk.snk"));
        let mut routes = 0;
        for force in HYBRID_ROUTES {
            let Some(r) = scf(&ks, CHEMICAL, force) else { continue };
            routes += 1;
            let (expected, limit) = match (force[0], force[1]) {
                // (J of Hartree-Fock is fitted there, and its grids are others. Both are off by some 1e-6 hartree per atom.)
                ("ks.hybrid.scf.snk", "ks.j.exact") => (exact, 3e-5),
                ("ks.hybrid.scf.snk", _) => (grid, 3e-5),
                (_, "ks.hybrid.jk.df" | "ks.hybrid.jk.df.direct") => (fitted, 2e-8),
                _ => (exact, 2e-8),
            };
            let off = r.energy - expected;
            println!("{method} {force:?}: {off:+.1e}");
            assert!(off.abs() < limit, "{method} {force:?}: {off:e}");
            assert_eq!(r.xc.unwrap().energy, 0.0);
        }
        assert!(routes == HYBRID_ROUTES.len() - if state == "0 1" { 0 } else { 4 }, "{method}: {routes} routes");
    }
}

/// A bond of any length to hydrogen leaves K on grids as good as it is for the atoms: the cells of heavy atoms end where
/// their density does (issue #69, by 2.9e-4 with cells that end half-way). All of exact exchange, coarse and fine grids.
#[test]
fn exchange_on_grids_is_exact_next_to_hydrogen() {
    let diatomic = |a: &str, r: f64| (format!("{a}H {r}"), format!("{a} 0 0 0\nH 0 0 {r}\n"));
    let mut cases: Vec<_> = [1.3, 1.42, 1.5, 1.6, 2.0].map(|r| diatomic("Br", r)).into();
    cases.extend([1.2, 1.275, 1.4].map(|r| diatomic("Cl", r)));
    cases.push(("ZnH2".into(), "Zn 0 0 0\nH 0 0 1.53\nH 0 0 -1.53\n".into()));
    cases.push(("H2O2".into(), "O 0 0.73 -0.05\nO 0 -0.73 -0.05\nH 0.8 0.9 0.4\nH -0.8 -0.9 0.4\n".into()));
    let mut failures = Vec::new();
    for (name, atoms) in cases {
        let mut request = request("rks", "{ hf = 1.0 }", "0 1", &atoms);
        request.basis = "def2-svp".into();
        request.molecule.basis = "def2-svp".into();
        let exact = energy(&request, &["ks.hybrid.scf", "ks.hybrid.jk.s8"]);
        let off = energy(&request, &["ks.hybrid.scf.snk", "ks.j.exact"]) - exact;
        println!("{name}: {off:+.1e}");
        if off.abs() > 5e-5 {
            failures.push(format!("{name}: {off:+.1e}"));
        }
    }
    assert_eq!(failures, Vec::<String>::new());
}

/// The solution does not depend on where the SCF starts, nor on which algorithm evaluates the functional.
#[test]
fn energies_do_not_depend_on_guess_and_algorithm() {
    let request = request("rks", "\"pbe0\"", "0 1", WATER);
    let exact = ["ks.hybrid.scf", "ks.hybrid.jk.s8"];
    let expected = energy(&request, &exact);
    for force in [["ks.guess.core", "ks.xc.density"], ["ks.guess.sad", "ks.xc.orbitals"]] {
        let off = energy(&request, &[&exact[..], &force].concat()) - expected;
        assert!(off.abs() < 1e-8, "{force:?}: {off:e}");
    }
    // From the solution of a pure functional, by every SCF.
    let mol = &request.molecule;
    let basis = Basis::new(mol, &mol.basis).unwrap();
    let mut restart = Restart::default();
    let pure = super::tests::request("rks", "\"pbe\"", "0 1", WATER);
    restart.learn(mol, &basis, &scf(&pure, CHEMICAL, &[]).unwrap());
    for id in routes_with(functional("pbe0"), &[Kind::Scf]) {
        let own = [id];
        let route = Route { force: &own, fitting: true, ..Route::at(CHEMICAL) };
        let force = if id == "ks.hybrid.scf.snk" { vec![id, "ks.j.exact"] } else { vec![id, "ks.hybrid.jk.s8"] };
        let route = Route { force: &force, ..route };
        let from_superposition = energy(&request, &force);
        let guess = restart.guess(mol, &basis, true).unwrap();
        let solved = route.solve_from(&request, Kind::Scf, Some(guess)).unwrap().unwrap().value;
        let Value::Scf(r) = solved else { panic!() };
        // (On the coarse grid of K the way to the solution leaves a trace.)
        let limit = if id == "ks.hybrid.scf.snk" { 3e-6 } else { 1e-8 };
        assert!((r.energy - from_superposition).abs() < limit, "{id}: {:e}", r.energy - from_superposition);
    }
}

/// UKS and RKS of a closed shell are the same.
#[test]
fn a_closed_shell_is_the_same_without_restrictions() {
    let of = |method, force: &[&str]| energy(&request(method, "\"pbe0\"", "0 1", WATER), force);
    for force in [["ks.hybrid.scf", "ks.hybrid.jk.s8"], ["ks.hybrid.scf.grid_refined", "ks.hybrid.jk.s8"]] {
        assert!((of("uks", &force) - of("rks", &force)).abs() < 1e-8, "{force:?}");
    }
}

/// J, K, the functional and the SCF are chosen by size, basis set, accuracy, cores and memory, and every algorithm is the
/// best one somewhere.
#[test]
fn every_algorithm_is_chosen_somewhere() {
    let mut chosen = BTreeSet::new();
    let cases = [
        ("water/water-sto-3g", 16 << 30),
        ("water/water-cc-pvqz", 16 << 30),
        ("alkanes/decane-cc-pvdz", 1 << 30),
        ("peptides/gly16-cc-pvdz", 1 << 30),
        ("peptides/gly16-cc-pvdz", 16 << 30),
        ("acenes/benzene-cc-pvtz", 1 << 27),
        ("acenes/anthracene-cc-pvtz", 16 << 30),
    ];
    // (Edges that pure functionals have, too, are chosen somewhere in `tests.rs`.)
    let ids = routes_with(functional("pbe0"), &[Kind::Scf, Kind::Jk, Kind::Exchange]);
    for (path, bytes) in cases {
        let text = std::fs::read_to_string(format!("tests/perf/{path}-energy/argo.toml")).unwrap();
        let mut request = crate::input::parse(&text).unwrap();
        request.functional = Some(functional("pbe0"));
        for accuracy in LEVELS {
            for cores in [1, 16] {
                let Ok(plan) = planned_within(&request, accuracy, cores, bytes) else { continue };
                let of: BTreeSet<_> = plan.iter().filter(|i| ids.contains(i)).collect();
                println!("{path} {bytes} {accuracy:?} {cores}: {of:?}");
                chosen.extend(plan);
            }
        }
    }
    assert_eq!(ids.into_iter().filter(|i| !chosen.contains(i)).collect::<Vec<_>>(), Vec::<&str>::new());
}

/// Refinements meet the plain SCF at the lowest solution along soft modes, too: C₂ has one, soft at 1.24 Å and hardly a
/// minimum at 1.4 Å (in larger basis sets none), at gaps where closed shells are checked.
#[test]
fn refined_scfs_find_the_same_solution_along_soft_modes() {
    let mut energies = Vec::new();
    for distance in [1.24, 1.4] {
        let request = request("rks", "\"pbe0\"", "0 1", &format!("C 0 0 0\nC 0 0 {distance}\n"));
        let of = |id: &str| scf(&request, Accuracy::Spectroscopic, &[id, "ks.hybrid.jk.s8"]).expect("a plan");
        let exact = of("ks.hybrid.scf");
        for id in ["ks.hybrid.scf.df_refined", "ks.hybrid.scf.df_refined.grid", "ks.hybrid.scf.grid_refined"] {
            let refined = of(id);
            let off = refined.energy - exact.energy;
            println!("REFINED {distance} {id}: {off:+.1e}, {} and {} iterations", refined.iterations, exact.iterations);
            energies.push((distance, id, off));
        }
    }
    let wrong: Vec<_> = energies.iter().filter(|e| e.2.abs() > 1e-8).collect();
    assert!(wrong.is_empty(), "{wrong:?}");
}
