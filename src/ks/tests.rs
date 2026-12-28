//! Kohn-Sham energies by every route, against PySCF and against each other.

use std::collections::BTreeSet;

use faer::Mat;

use super::xc::OnGrid;
use crate::hf::routes::{Route, routes_of, unused};
use crate::hf::{ScfResult, exact_jk, sad_density};
use crate::input::{Molecule, Request, Theory};
use crate::integrals::{Basis, JKFIT};
use crate::planner::{Accuracy, Kind, Planner, Repulsion, Shape, Steering, Value};
use crate::reference::{Case, electrons_tolerance, fitted_coulomb_tolerance, functional_tolerance, load};
use crate::xc::matrices::{Change, Electrons, Points};
use crate::xc::{Functional, Mix};

const LEVELS: [Accuracy; 3] = [Accuracy::Screening, Accuracy::Chemical, Accuracy::Spectroscopic];

const WATER: &str = "O 0 0.02 0.1173\nH 0 0.7572 -0.4692\nH 0.1 -0.7572 -0.4692\n";

fn functional(name: &str) -> &'static Functional {
    Box::leak(Box::new(Functional::new(&Mix::Shorthand(name.into())).unwrap()))
}

fn request(method: &str, functional: &str, state: &str, atoms: &str) -> Request {
    let text = crate::input::text_of(&format!("{method}/6-31g"), state, atoms);
    crate::input::parse(&format!("functional = {functional}\n{text}")).unwrap()
}

fn largest(a: &Mat<f64>) -> f64 {
    a.col_iter().flat_map(|c| c.iter().map(|x| x.abs())).fold(0.0, f64::max)
}

/// J of a density and of a change of one, which has either sign, by every edge: the exact one, or that of the fitted
/// integrals of Hartree-Fock.
#[test]
fn every_coulomb_edge_gives_the_same_potential() {
    let request = request("rks", "\"pbe\"", "0 1", WATER);
    let mol = &request.molecule;
    let (basis, aux) = (Basis::new(mol, "cc-pvdz").unwrap(), Basis::new(mol, JKFIT).unwrap());
    let d = sad_density(mol, &basis);
    let n = basis.nbf;
    let change = Mat::from_fn(n, n, |i, j| ((3 * i.min(j) + 7 * i.max(j)) as f64).sin() * 1e-2);
    let tensor = crate::integrals::eri_df::build(&basis, &aux, 1e-13, 1.0, 0).unwrap();
    let edges = crate::edges(Theory::KohnSham);
    let mut used = BTreeSet::new();
    for id in routes_of(Theory::KohnSham, &[Kind::Coulomb]) {
        for d in [&d, &change] {
            let given = || {
                vec![
                    (Kind::Basis, Value::Basis(basis.clone())),
                    (Kind::AuxBasis, Value::Basis(aux.clone())),
                    (Kind::Density, Value::Mat(d.clone())),
                ]
            };
            let steering = Steering { force: vec![id.into()], ..Default::default() };
            let planner = Planner::new(&edges, Accuracy::Chemical, 1 << 30, &steering).unwrap();
            let shape = |(k, v): (Kind, Value)| match k {
                Kind::Density => (k, Shape::Density { nbf: n, nocc: 5, rank: n, scf_iterations: 10 }),
                _ => (k, v.shape()),
            };
            let shapes: Vec<_> = given().into_iter().map(shape).collect();
            let plan = planner.solve(&shapes, &[Kind::Coulomb]).unwrap_or_else(|e| panic!("{id}: {e:?}"));
            used.extend(plan.ids());
            let j = planner.execute(&plan, given()).unwrap().remove(0).1;
            let expected = if id == "ks.j.exact" {
                exact_jk(&basis, d).0
            } else {
                // (The fit of Hartree-Fock takes positive densities only: a difference of two.)
                let whole = |d: &Mat<f64>| crate::hf::fitted_jk(&tensor, d).0;
                let shift = Mat::<f64>::identity(n, n);
                whole(&(d + &shift)) - whole(&shift)
            };
            let off = largest(&(j.mat() - expected));
            assert!(off < 1e-8, "{id}: {off:e}");
        }
    }
    assert_eq!(unused(&routes_of(Theory::KohnSham, &[Kind::Coulomb]), &used, &[]), Vec::<String>::new());
}

/// Energies and potentials by every edge of the functional, from a density matrix and from its orbitals.
#[test]
fn every_edge_of_the_functional_gives_the_same_potentials() {
    let request = request("uks", "\"pbe\"", "1 2", WATER);
    let mol = &request.molecule;
    let basis = Basis::new(mol, "6-31g").unwrap();
    let c = crate::integrals::independent(&crate::integrals::overlap(&basis));
    let orbitals = vec![c.subcols(0, 5).to_owned(), c.subcols(1, 4).to_owned()];
    let matrices: Vec<Mat<f64>> = orbitals.iter().map(|c| c * c.transpose()).collect();
    let edges = crate::edges(Theory::KohnSham);
    for name in ["svwn", "pbe"] {
        let f = functional(name);
        let expected = Points::new(mol, &basis, Accuracy::Chemical).energy(f, Electrons::Matrices(&matrices));
        for id in routes_of(Theory::KohnSham, &[Kind::Xc]) {
            for electrons in [Electrons::Matrices(&matrices), Electrons::Orbitals(&orbitals)] {
                let given = || {
                    vec![
                        (Kind::Molecule, Value::Molecule(mol.clone())),
                        (Kind::Basis, Value::Basis(basis.clone())),
                        (Kind::Functional, Value::Functional(f)),
                        (Kind::Electrons, Value::Electrons(electrons.into())),
                    ]
                };
                let steering = Steering { force: vec![id.into()], ..Default::default() };
                let planner = Planner::new(&edges, Accuracy::Chemical, 1 << 30, &steering).unwrap();
                let shapes: Vec<_> = given().iter().map(|(k, v)| (*k, v.shape())).collect();
                let plan = planner.solve(&shapes, &[Kind::Xc]).unwrap();
                let Value::Xc(xc) = planner.execute(&plan, given()).unwrap().remove(0).1 else { panic!() };
                assert!((xc.energy - expected.energy).abs() < 1e-7, "{id}, {name}: {}", xc.energy - expected.energy);
                for (v, w) in xc.potentials.iter().zip(&expected.potentials) {
                    assert!(largest(&(v - w)) < 1e-6, "{id}, {name}: {:e}", largest(&(v - w)));
                }
            }
        }
    }
}

/// The routes to a solution: every SCF with every J it can use.
const ROUTES: [&[&str]; 4] = [
    &["ks.scf", "ks.j.exact"],
    &["ks.scf", "ks.j.df"],
    &["ks.scf", "ks.j.df.direct"],
    &["ks.scf.df_refined", "ks.j.exact"],
];

/// The solution of `request` by these edges; `None` if the accuracy level refuses them.
fn scf(request: &Request, accuracy: Accuracy, force: &[&str]) -> Option<ScfResult> {
    let route = Route { accuracy, force, memory: 4 << 30, fitting: true, ..Route::at(accuracy) };
    let solved = route.solve(request, Kind::Scf)?;
    match solved.unwrap_or_else(|e| panic!("{force:?}: {e}")).value {
        Value::Scf(r) => Some(*r),
        _ => unreachable!(),
    }
}

/// Electrons on the grid of the solution `r`.
fn electrons(mol: &Molecule, basis: &Basis, r: &ScfResult, accuracy: Accuracy) -> f64 {
    let f = r.model.functional.expect("a functional");
    Points::new(mol, basis, accuracy).energy(f, Electrons::Matrices(&r.densities())).electrons.iter().sum()
}

/// What is wrong with the solutions of `case` by all routes at the accuracy levels `levels`.
fn compare(case: &Case, levels: &[Accuracy], used: &mut BTreeSet<&'static str>) -> Vec<String> {
    let request = case.request();
    let mol = &request.molecule;
    let atoms = mol.natm() as f64;
    let property = if case.values.contains_key("energy_in_solvent") { "energy_in_solvent" } else { "energy" };
    let expected = case.value(property, "pyscf");
    let mut failures = Vec::new();
    for &accuracy in levels {
        for force in ROUTES {
            let Some(r) = scf(&request, accuracy, force) else { continue };
            used.extend(force);
            let fitted = r.model.repulsion == Repulsion::Fitted;
            assert_eq!(fitted, force[1] != "ks.j.exact", "{force:?}");
            let fit = if fitted { fitted_coulomb_tolerance(accuracy) } else { 0.0 };
            // (The surface of the solvent has the points of the reference at the level with the most only.)
            let solvent = if property == "energy" || accuracy == Accuracy::Spectroscopic { 0.0 } else { 6e-5 };
            let limit = atoms * (functional_tolerance(accuracy) + fit) + solvent;
            let off = r.energy - expected;
            println!(
                "{:<50} {accuracy:?} {force:?}: {off:+.1e} ({:.0e}), {} iterations",
                case.name, limit, r.iterations
            );
            if off.abs() > limit {
                failures.push(format!("{} {accuracy:?} {force:?}: {off:+.1e}, not {limit:.0e}", case.name));
            }
            if force == ROUTES[0] {
                let basis = Basis::new(mol, &mol.basis).unwrap();
                let more = electrons(mol, &basis, &r, accuracy) - mol.nelec() as f64;
                if more.abs() > electrons_tolerance(accuracy) {
                    failures.push(format!("{} {accuracy:?}: {more:+.1e} electrons", case.name));
                }
                if property == "energy" {
                    let nuclei = r.enuc - case.value("nuclear_repulsion", "pyscf");
                    assert!(nuclei.abs() < 1e-9, "{}: {nuclei:e}", case.name);
                }
            }
        }
    }
    failures
}

/// The kernel is the derivative of the potentials, for changes of the density of every channel, and for a closed shell
/// also for a difference of its spins, which is the change of an open one.
#[test]
fn kernels_are_derivatives_of_the_potentials() {
    let request = request("rks", "\"pbe\"", "0 1", WATER);
    let mol = &request.molecule;
    let basis = Basis::new(mol, "6-31g").unwrap();
    let c = crate::integrals::independent(&crate::integrals::overlap(&basis));
    let closed = [c.subcols(0, 5).to_owned()];
    let half = |c: &Mat<f64>| c * c.transpose();
    let x = Mat::from_fn(basis.nbf, 5, |i, j| ((i + 5 * j) as f64).sin());
    let change = &x * closed[0].transpose() + &closed[0] * x.transpose();
    let points = Points::new(mol, &basis, Accuracy::Spectroscopic);
    for name in ["svwn", "pbe"] {
        let f = functional(name);
        let field = OnGrid::new(
            f,
            &Value::XcGrid(std::sync::Arc::new(Points::new(mol, &basis, Accuracy::Spectroscopic))),
            1 << 30,
        );
        let open = [closed[0].clone(), closed[0].clone()];
        // (α, β) of an open shell of the same density; in units of the change of α and of β.
        let h = 1e-4;
        let slope = |a: f64, b: f64| -> Vec<Mat<f64>> {
            let at = |t: f64| {
                let d =
                    [half(&closed[0]) + &change * faer::Scale(t * a), half(&closed[0]) + &change * faer::Scale(t * b)];
                points.energy(f, Electrons::Matrices(&d)).potentials
            };
            at(h).iter().zip(at(-h)).map(|(p, m)| (p - m) * faer::Scale(0.5 / h)).collect()
        };
        let agree = |what: &str, v: &Mat<f64>, w: &Mat<f64>| {
            let off = largest(&(v - w)) / largest(w);
            assert!(off < 1e-5, "{name}, {what}: {off:e}");
        };
        let of_open = field.kernel(Electrons::Orbitals(&open), Change::Density).unwrap();
        let v = of_open.of_matrices(&[vec![change.clone(), &change * faer::Scale(0.5)]]).remove(0);
        slope(1.0, 0.5).iter().zip(&v).for_each(|(w, v)| agree("open", v, w));
        // The change of a closed shell is that of all electrons, X Cᵀ + C Xᵀ of its density 2 C Cᵀ with 2 X.
        let of_closed = field.kernel(Electrons::Orbitals(&closed), Change::Density).unwrap();
        let both = &change * faer::Scale(2.0);
        agree("closed", &of_closed.of_matrices(&[vec![both.clone()]]).remove(0)[0], &slope(1.0, 1.0)[0]);
        let columns = of_closed.of_orbitals(&closed, &[vec![&x * faer::Scale(2.0)]]).remove(0);
        agree("orbitals", &columns[0], &(&slope(1.0, 1.0)[0] * &closed[0]));
        let of_spin = field.kernel(Electrons::Orbitals(&closed), Change::Spin).unwrap();
        agree("triplet", &of_spin.of_matrices(&[vec![both]]).remove(0)[0], &slope(1.0, -1.0)[0]);
        assert!(field.kernel(Electrons::Orbitals(&open), Change::Spin).is_err());
        assert!(field.gradient(Electrons::Orbitals(&closed)).unwrap_err().contains("not available yet"));
        assert!(field.second_derivatives(Electrons::Orbitals(&closed), &mut |_, _| {}).is_err());
    }
}

/// Closed and open shells and a solvent, small enough for every run of the tests.
#[test]
fn energies_match_pyscf() {
    let small = [
        "water-cc-pvdz-pbe-rks",
        "water-cation-cc-pvdz-svwn-uks",
        "oxygen-triplet-cc-pvdz-pbe-roks",
        "water-in-water-cc-pvdz-pbe-rks",
    ];
    let mut used = BTreeSet::new();
    let cases: Vec<Case> = load("ks").into_iter().filter(|c| small.contains(&c.name.as_str())).collect();
    assert_eq!(cases.len(), small.len());
    let failures: Vec<String> = cases.iter().flat_map(|c| compare(c, &[Accuracy::Chemical], &mut used)).collect();
    assert_eq!(failures, Vec::<String>::new());
    assert_eq!(unused(&routes_of(Theory::KohnSham, &[Kind::Scf]), &used, &[]), Vec::<String>::new());
}

/// All cases at every accuracy. `ARGO_KS_CASES`: those whose names have one of these words.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn energies_match_pyscf_everywhere() {
    let words = std::env::var("ARGO_KS_CASES").unwrap_or_default();
    let wanted = |c: &Case| words.is_empty() || words.split(',').any(|w| c.name.contains(w));
    let mut used = BTreeSet::new();
    let mut failures = Vec::new();
    for case in load("ks").iter().filter(|c| wanted(c)) {
        failures.extend(compare(case, &LEVELS, &mut used));
    }
    assert_eq!(failures, Vec::<String>::new());
}

/// Energies of these methods, all at chemical accuracy with exact J.
fn energy(request: &Request, force: &[&str]) -> f64 {
    scf(request, Accuracy::Chemical, force).expect("a plan").energy
}

/// A shorthand and the table it stands for are one functional, and other weights another one.
#[test]
fn a_table_of_weights_gives_the_energy_of_its_shorthand() {
    let of = |functional: &str| energy(&request("rks", functional, "0 1", WATER), &["ks.j.exact", "ks.xc.density"]);
    assert_eq!(of("\"pbe\""), of("{ gga_x_pbe = 1.0, gga_c_pbe = 1.0 }"));
    assert_eq!(of("\"svwn\""), of("{ lda_x = 1.0, lda_c_vwn = 1.0 }"));
    assert!((of("\"pbe\"") - of("{ gga_x_pbe = 0.9, gga_c_pbe = 1.0 }")).abs() > 0.1);
}

/// The solution does not depend on where the SCF starts, nor on which algorithm evaluates the functional.
#[test]
fn energies_do_not_depend_on_guess_and_algorithm() {
    let request = request("rks", "\"pbe\"", "0 1", WATER);
    let expected = energy(&request, &["ks.guess.sad", "ks.xc.density"]);
    for force in [["ks.guess.core", "ks.xc.density"], ["ks.guess.sad", "ks.xc.orbitals"]] {
        let off = energy(&request, &force) - expected;
        assert!(off.abs() < 1e-8, "{force:?}: {off:e}");
    }
    // Nor does it from the solution of another functional, by any SCF.
    let mut restart = crate::hf::Restart::default();
    let mol = &request.molecule;
    let basis = Basis::new(mol, &mol.basis).unwrap();
    let other = scf(&self::request("rks", "\"svwn\"", "0 1", WATER), Accuracy::Chemical, &[]).unwrap();
    restart.learn(mol, &basis, &other);
    for id in routes_of(Theory::KohnSham, &[Kind::Scf]) {
        let force = [id, "ks.j.exact"];
        let route = Route { force: &force, fitting: true, ..Route::at(Accuracy::Chemical) };
        let guess = restart.guess(mol, &basis, true).unwrap();
        let Value::Scf(r) = route.solve_from(&request, Kind::Scf, Some(guess)).unwrap().unwrap().value else {
            panic!()
        };
        assert!((r.energy - expected).abs() < 1e-8, "{id}: {:e}", r.energy - expected);
    }
}

/// UKS and RKS of a closed shell are the same.
#[test]
fn a_closed_shell_is_the_same_without_restrictions() {
    let of = |method| energy(&request(method, "\"pbe\"", "0 1", WATER), &["ks.j.exact"]);
    assert!((of("uks") - of("rks")).abs() < 1e-8);
}

/// The solvation free energy is the difference to the gas phase, and within the errors of the fit the same by every route.
#[test]
fn solvation_free_energies_by_every_route() {
    let hydroxide = "O 0 0.02 0.1173\nH 0 0.7572 -0.4692\n";
    for (method, state, atoms) in [("rks", "-1 1", hydroxide), ("uks", "1 2", WATER), ("roks", "1 2", WATER)] {
        let gas = request(method, "\"pbe\"", state, atoms);
        let wet = Request { solvent: crate::solvent::named("water"), ..gas.clone() };
        let expected = energy(&wet, ROUTES[0]) - energy(&gas, ROUTES[0]);
        for force in ROUTES {
            let route = Route { force, fitting: true, ..Route::at(Accuracy::Chemical) };
            let found = route.solve(&wet, Kind::SolvationFreeEnergy).expect("a plan").unwrap();
            let Value::Property(crate::prop::Property::Solvation(s), _) = found.value else { panic!() };
            let allowed = if force[1] == "ks.j.exact" { 2e-8 } else { 2e-5 };
            let off = s.free_energy - expected;
            println!("{method} {force:?}: {:.6} {off:+.1e}", s.free_energy);
            assert!(off.abs() < allowed, "{method} {force:?}: {off:e}");
            let fields = found.ids.iter().filter(|i| i.starts_with("solvent.")).count();
            assert_eq!(fields, 1, "{:?}", found.ids);
        }
    }
}

/// The ids of a plan for the energy of `request`, those of its inner steps included.
fn planned(request: &Request, accuracy: Accuracy, cores: usize) -> Result<Vec<&'static str>, String> {
    let edges = crate::edges(request.theory());
    let planner = Planner::new(&edges, accuracy, 16 << 30, &Steering::default()).unwrap().with_cores(cores);
    let shapes: Vec<_> = request.given().unwrap().iter().map(|(k, v)| (*k, v.shape())).collect();
    planner.solve(&shapes, &[Kind::Scf]).map(|p| p.ids()).map_err(|e| e.to_string())
}

/// Edges of Hartree-Fock take no part in plans with a functional nor the other way round, fitted ones none where no
/// error of a fit is allowed; and there are none for functionals with exact exchange.
#[test]
fn plans_are_of_one_theory() {
    let ks = request("rks", "\"pbe\"", "0 1", WATER);
    let hf = crate::input::parse(&crate::input::text_of("rhf/6-31g", "0 1", WATER)).unwrap();
    for accuracy in LEVELS {
        let (ks, hf) = (planned(&ks, accuracy, 4).unwrap(), planned(&hf, accuracy, 4).unwrap());
        assert!(ks.iter().all(|i| !i.starts_with("hf.")) && ks.iter().any(|i| i.starts_with("ks.scf")), "{ks:?}");
        assert!(hf.iter().all(|i| !i.starts_with("ks.")) && hf.iter().any(|i| i.starts_with("hf.scf")), "{hf:?}");
        assert!(accuracy != Accuracy::Spectroscopic || ks.contains(&"ks.j.exact"), "{ks:?}");
    }
    let mut hybrid = ks.clone();
    let mut f = functional("pbe").clone();
    f.exact_exchange = 0.25;
    hybrid.functional = Some(Box::leak(Box::new(f)));
    let why = planned(&hybrid, Accuracy::Chemical, 4).unwrap_err();
    assert!(why.contains("exact exchange") && why.contains("hf = 0.25"), "{why}");
}
