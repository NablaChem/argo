//! Kohn-Sham energies by every route, against PySCF and against each other.

use std::collections::BTreeSet;

use faer::Mat;

use super::xc::OnGrid;
use crate::hf::routes::{Route, routes_with, unused};
use crate::hf::{ScfResult, exact_jk, sad_density};
use crate::input::{Molecule, Request, Theory};
use crate::integrals::{Basis, JKFIT};
use crate::planner::{Accuracy, Kind, Model, Planner, Repulsion, Shape, Steering, Value};
use crate::reference::{
    Case, electrons_tolerance, exchange_grid_tolerance, fitted_coulomb_tolerance, functional_tolerance, load,
};
use crate::xc::matrices::{Change, Electrons, Points};
use crate::xc::{Functional, Mix};

pub(super) const LEVELS: [Accuracy; 3] = [Accuracy::Screening, Accuracy::Chemical, Accuracy::Spectroscopic];

pub(super) const WATER: &str = "O 0 0.02 0.1173\nH 0 0.7572 -0.4692\nH 0.1 -0.7572 -0.4692\n";

pub(super) fn functional(name: &str) -> &'static Functional {
    Box::leak(Box::new(Functional::new(&Mix::Shorthand(name.into())).unwrap()))
}

pub(super) fn request(method: &str, functional: &str, state: &str, atoms: &str) -> Request {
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
    for id in routes_with(functional("pbe"), &[Kind::Coulomb]) {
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
    assert_eq!(unused(&routes_with(functional("pbe"), &[Kind::Coulomb]), &used, &[]), Vec::<String>::new());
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
        for id in routes_with(functional("pbe"), &[Kind::Xc]) {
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
pub(super) const ROUTES: [&[&str]; 4] = [
    &["ks.scf", "ks.j.exact"],
    &["ks.scf", "ks.j.df"],
    &["ks.scf", "ks.j.df.direct"],
    &["ks.scf.df_refined", "ks.j.exact"],
];

/// The same with a share of exact exchange: every SCF with every J and K it can use.
pub(super) const HYBRID_ROUTES: [&[&str]; 13] = [
    &["ks.hybrid.scf", "ks.hybrid.jk.s8"],
    &["ks.hybrid.scf", "ks.hybrid.jk.direct"],
    &["ks.hybrid.scf", "ks.hybrid.jk.df"],
    &["ks.hybrid.scf", "ks.hybrid.jk.df.direct"],
    &["ks.hybrid.scf.snk", "ks.j.exact", "ks.hybrid.k.snk"],
    &["ks.hybrid.scf.snk", "ks.j.df", "ks.hybrid.k.snk"],
    &["ks.hybrid.scf.snk", "ks.j.df.direct", "ks.hybrid.k.snk"],
    &["ks.hybrid.scf.df_refined", "ks.hybrid.jk.s8"],
    &["ks.hybrid.scf.df_refined", "ks.hybrid.jk.direct"],
    &["ks.hybrid.scf.df_refined.grid", "ks.hybrid.jk.s8"],
    &["ks.hybrid.scf.df_refined.grid", "ks.hybrid.jk.direct"],
    &["ks.hybrid.scf.grid_refined", "ks.hybrid.jk.s8"],
    &["ks.hybrid.scf.grid_refined", "ks.hybrid.jk.direct"],
];

/// Those of this functional.
pub(super) fn routes(f: &Functional) -> &'static [&'static [&'static str]] {
    if f.exact_exchange == 0.0 { &ROUTES } else { &HYBRID_ROUTES }
}

/// What J and K of a route are.
fn repulsion(route: &[&str]) -> Repulsion {
    match (route[0], route[1]) {
        ("ks.hybrid.scf.snk", "ks.j.exact") => Repulsion::ExactSeminumerical,
        ("ks.hybrid.scf.snk", _) => Repulsion::Seminumerical,
        (_, "ks.j.exact" | "ks.hybrid.jk.s8" | "ks.hybrid.jk.direct") => Repulsion::Exact,
        _ => Repulsion::Fitted,
    }
}

/// How far these may be off, per atom.
fn repulsion_tolerance(model: Model, accuracy: Accuracy) -> f64 {
    let fit = match model.repulsion {
        Repulsion::Fitted | Repulsion::Seminumerical => fitted_coulomb_tolerance(accuracy),
        _ => 0.0,
    };
    let grid = match model.repulsion {
        Repulsion::Seminumerical | Repulsion::ExactSeminumerical => {
            model.exact_exchange() * exchange_grid_tolerance(accuracy)
        }
        _ => 0.0,
    };
    fit + grid
}

/// The solution of `request` by these edges; `None` if the accuracy level refuses them.
pub(super) fn scf(request: &Request, accuracy: Accuracy, force: &[&str]) -> Option<ScfResult> {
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

/// The electrons on the grid, if they are off by more than their limit.
fn miscounted(case: &Case, r: &ScfResult, accuracy: Accuracy) -> Option<String> {
    let mol = &case.request().molecule;
    let basis = Basis::new(mol, &mol.basis).unwrap();
    let more = electrons(mol, &basis, r, accuracy) - mol.nelec() as f64;
    (more.abs() > electrons_tolerance(accuracy)).then(|| format!("{} {accuracy:?}: {more:+.1e} electrons", case.name))
}

/// What is wrong with the solutions of `case` by all routes at the accuracy levels `levels`.
fn compare(case: &Case, levels: &[Accuracy], used: &mut BTreeSet<&'static str>) -> Vec<String> {
    let request = case.request();
    let mol = &request.molecule;
    let atoms = mol.natm() as f64;
    let property = if case.values.contains_key("energy_in_solvent") { "energy_in_solvent" } else { "energy" };
    let mut failures = Vec::new();
    for &accuracy in levels {
        // (The surface of the solvent has the points of the reference at the level with the most only. With fewer the first
        // route is the reference of the others.)
        let same_surface = property == "energy" || accuracy == Accuracy::Spectroscopic;
        let mut expected = same_surface.then(|| case.value(property, "pyscf"));
        let routes = routes(request.functional.expect("a functional"));
        for &force in routes {
            let Some(r) = scf(&request, accuracy, force) else { continue };
            used.extend(force);
            assert_eq!(r.model.repulsion, repulsion(force), "{force:?}");
            let mut limit = atoms * (functional_tolerance(accuracy) + repulsion_tolerance(r.model, accuracy));
            // (The grids of K, those of Hartree-Fock, are off by up to 3e-4 hartree for hydrogen bromide: issue #69.)
            if case.name.starts_with("hydrogen-bromide")
                && r.model.repulsion == r.model.repulsion.with_exchange_on_grid()
            {
                limit += r.model.exact_exchange() * 3e-4;
            }
            let off = r.energy - *expected.get_or_insert(r.energy);
            println!(
                "{:<50} {accuracy:?} {force:?}: {off:+.1e} ({:.0e}), {} iterations",
                case.name, limit, r.iterations
            );
            if off.abs() > limit {
                failures.push(format!("{} {accuracy:?} {force:?}: {off:+.1e}, not {limit:.0e}", case.name));
            }
            if force == routes[0] {
                // (For the finest level there is a test of its own.)
                if accuracy != Accuracy::Spectroscopic {
                    failures.extend(miscounted(case, &r, accuracy));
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
    check_small(&small, functional("pbe"));
}

/// The same with exact exchange.
#[test]
fn hybrid_energies_match_pyscf() {
    let small = [
        "water-cc-pvdz-pbe0-rks",
        "water-cation-cc-pvdz-pbe0-uks",
        "oxygen-triplet-cc-pvdz-pbe0-roks",
        "water-in-water-cc-pvdz-pbe0-rks",
    ];
    check_small(&small, functional("pbe0"));
}

/// These cases at chemical accuracy, by every edge for such functionals.
fn check_small(small: &[&str], f: &Functional) {
    let mut used = BTreeSet::new();
    let cases: Vec<Case> = load("ks").into_iter().filter(|c| small.contains(&c.name.as_str())).collect();
    assert_eq!(cases.len(), small.len());
    let failures: Vec<String> = cases.iter().flat_map(|c| compare(c, &[Accuracy::Chemical], &mut used)).collect();
    assert_eq!(failures, Vec::<String>::new());
    let made = [Kind::Scf, Kind::Coulomb, Kind::Jk, Kind::Exchange];
    assert_eq!(unused(&routes_with(f, &made), &used, &[]), Vec::<String>::new());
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

/// The electrons on the finest grid. (With Stratmann's boundaries of the cells formaldehyde and hydrogen peroxide were off
/// by up to 1.8e-7.)
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn electrons_at_the_finest_level() {
    let accuracy = Accuracy::Spectroscopic;
    let wrong = |c: &Case| {
        let request = c.request();
        miscounted(c, &scf(&request, accuracy, routes(request.functional?)[0])?, accuracy)
    };
    assert_eq!(load("ks").iter().filter_map(wrong).collect::<Vec<_>>(), Vec::<String>::new());
}

/// Energies of these methods, all at chemical accuracy with exact J.
fn energy(request: &Request, force: &[&str]) -> f64 {
    scf(request, Accuracy::Chemical, force).expect("a plan").energy
}

/// The grid stays where it is when the molecule turns, so energies change: by up to 4e-7 hartree with the cells of
/// `Grid::sized`, and by 1e-6 with Stratmann's boundaries (16 orientations, of which these are far apart). Small as that
/// is, curvatures feel it: the frequency of the torsion changes by 0.2 cm⁻¹, and by 1.8.
#[test]
fn turned_molecules_have_the_same_energy() {
    use crate::solvent::orientation_tests::{rotation, turned};
    let atoms =
        [[-0.0071, 0.7279, -0.0692], [0.0071, -0.7279, -0.0692], [0.8245, 0.9004, 0.4192], [-0.8245, -0.9004, 0.4192]];
    let energies = [5, 6, 12].map(|seed| {
        let at = turned(&rotation(seed), &atoms);
        let text: String = at.iter().zip("OOHH".chars()).map(|([x, y, z], s)| format!("{s} {x} {y} {z}\n")).collect();
        let text = crate::input::text_of("rks/def2-svp", "0 1", &text);
        energy(&crate::input::parse(&format!("functional = \"pbe\"\n{text}")).unwrap(), &["ks.j.exact"])
    });
    let spread = energies.iter().fold(f64::MIN, |a, &b| a.max(b)) - energies.iter().fold(f64::MAX, |a, &b| a.min(b));
    assert!(spread < 5e-7, "{spread:e}");
}

/// Triplet ScH has a mode along which the energy hardly changes, so that the fit's error in J of a change moves the
/// density by nearly that change again (issue #66).
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn the_refined_scf_converges_along_soft_modes() {
    let request = request("uks", "\"svwn\"", "0 3", "Sc 0 0 0\nH 0.2 0.5 1.7\n");
    let of = |id| scf(&request, Accuracy::Spectroscopic, &[id, "ks.xc.orbitals"]).expect("a plan");
    let (refined, exact) = (of("ks.scf.df_refined"), of("ks.scf"));
    let off = refined.energy - exact.energy;
    assert!(off.abs() < 1e-8, "{off:e}");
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
    for id in routes_with(functional("pbe"), &[Kind::Scf]) {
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
        for functional in ["\"pbe\"", "\"pbe0\""] {
            let gas = request(method, functional, state, atoms);
            let wet = Request { solvent: crate::solvent::named("water"), ..gas.clone() };
            let routes = routes(gas.functional.unwrap());
            let expected = energy(&wet, routes[0]) - energy(&gas, routes[0]);
            let mut used = 0;
            for &force in routes {
                let route = Route { force, fitting: true, ..Route::at(Accuracy::Chemical) };
                let Some(found) = route.solve(&wet, Kind::SolvationFreeEnergy) else { continue };
                let found = found.unwrap();
                used += 1;
                let Value::Property(crate::prop::Property::Solvation(s), _) = found.value else { panic!() };
                let allowed = if repulsion(force) == Repulsion::Exact { 2e-8 } else { 2e-5 };
                let off = s.free_energy - expected;
                println!("{method} {force:?}: {:.6} {off:+.1e}", s.free_energy);
                assert!(off.abs() < allowed, "{method} {force:?}: {off:e}");
                let fields = found.ids.iter().filter(|i| i.starts_with("solvent.")).count();
                assert_eq!(fields, 1, "{:?}", found.ids);
            }
            // (Refinement from fitted J and K together is for closed shells only.)
            let closed = if method == "rks" || routes.len() == ROUTES.len() { 0 } else { 4 };
            assert_eq!(used, routes.len() - closed, "{method} {functional}");
        }
    }
}

/// The ids of a plan for the energy of `request`, those of its inner steps included.
fn planned(request: &Request, accuracy: Accuracy, cores: usize) -> Result<Vec<&'static str>, String> {
    planned_within(request, accuracy, cores, 16 << 30)
}

pub(super) fn planned_within(
    request: &Request,
    accuracy: Accuracy,
    cores: usize,
    bytes: u64,
) -> Result<Vec<&'static str>, String> {
    let edges = crate::edges(request.theory());
    let planner = Planner::new(&edges, accuracy, bytes, &Steering::default()).unwrap().with_cores(cores);
    let shapes: Vec<_> = request.given().unwrap().iter().map(|(k, v)| (*k, v.shape())).collect();
    planner.solve(&shapes, &[Kind::Scf]).map(|p| p.ids()).map_err(|e| e.to_string())
}

/// Edges of Hartree-Fock take no part in plans with a functional nor the other way round, fitted ones none where no
/// error of a fit is allowed; and none of the edges for functionals with exact exchange in plans for others, nor the SCFs of
/// these the other way round.
#[test]
fn plans_are_of_one_theory() {
    let ks = request("rks", "\"pbe\"", "0 1", WATER);
    let hf = crate::input::parse(&crate::input::text_of("rhf/6-31g", "0 1", WATER)).unwrap();
    let with = |f: &str| request("rks", f, "0 1", WATER);
    for accuracy in LEVELS {
        for hybrid in ["\"pbe0\"", "{ hf = 1.0 }", "{ gga_c_pbe = 1.0, hf = -0.1 }"] {
            let ids = planned(&with(hybrid), accuracy, 4).unwrap();
            assert!(ids.iter().any(|i| i.starts_with("ks.hybrid.scf")), "{hybrid}: {ids:?}");
            assert!(!ids.iter().any(|i| i.starts_with("hf.") || i.starts_with("ks.scf")), "{hybrid}: {ids:?}");
        }
        for pure in ["{ gga_x_pbe = 1.0, hf = 0.0 }", "{ hyb_gga_xc_pbeh = 1.0, hf = -0.25 }"] {
            let ids = planned(&with(pure), accuracy, 4).unwrap();
            assert!(!ids.iter().any(|i| i.starts_with("ks.hybrid")), "{pure}: {ids:?}");
        }
        let (ks, hf) = (planned(&ks, accuracy, 4).unwrap(), planned(&hf, accuracy, 4).unwrap());
        assert!(ks.iter().all(|i| !i.starts_with("hf.")) && ks.iter().any(|i| i.starts_with("ks.scf")), "{ks:?}");
        assert!(hf.iter().all(|i| !i.starts_with("ks.")) && hf.iter().any(|i| i.starts_with("hf.scf")), "{hf:?}");
        assert!(accuracy != Accuracy::Spectroscopic || ks.contains(&"ks.j.exact"), "{ks:?}");
    }
}

/// J, the functional and the SCF are chosen separately, by size, basis set, accuracy and cores, and every algorithm is
/// the best one somewhere (fitted J without stored integrals where there is little memory for many cores).
#[test]
fn every_algorithm_is_chosen_somewhere() {
    let mut chosen = BTreeSet::new();
    for (path, name, bytes) in [
        ("water/water-sto-3g", "svwn", 16 << 30),
        ("water/water-cc-pvqz", "pbe", 16 << 30),
        ("alkanes/decane-cc-pvdz", "pbe", 16 << 30),
        ("peptides/gly16-cc-pvdz", "pbe", 16 << 30),
        ("acenes/anthracene-cc-pvtz", "svwn", 16 << 30),
        ("acenes/pentacene-cc-pvtz", "svwn", 1 << 30),
    ] {
        let text = std::fs::read_to_string(format!("tests/perf/{path}-energy/argo.toml")).unwrap();
        let mut request = crate::input::parse(&text).unwrap();
        request.functional = Some(functional(name));
        for accuracy in LEVELS {
            for cores in [1, 16] {
                // (So little memory is not enough for every one.)
                let Ok(ids) = planned_within(&request, accuracy, cores, bytes) else { continue };
                let of = |start: &str| ids.iter().filter(|i| i.starts_with(start)).copied().collect::<BTreeSet<_>>();
                println!(
                    "{path} {bytes} {accuracy:?} {cores}: {:?} {:?} {:?}",
                    of("ks.scf"),
                    of("ks.j."),
                    of("ks.xc.")
                );
                chosen.extend(ids);
            }
        }
    }
    let ids = routes_with(functional("pbe"), &[Kind::Scf, Kind::Coulomb, Kind::Xc]);
    assert_eq!(ids.into_iter().filter(|i| !chosen.contains(i)).collect::<Vec<_>>(), Vec::<&str>::new());
}

/// Times of what the estimates of the edges are made of, against them: single builds with converged densities, for the
/// inputs `ARGO_KS_FILES` (paths, with `:<basis>` for another basis set) on `ARGO_KS_CORES` (e.g. 6,1).
#[test]
#[ignore = "measurement"]
fn ks_times() {
    use super::{coulomb, integrals::Costs, integrals::fitted_shape};
    use crate::integrals::{DfDirect, coulomb as hermite};
    use crate::xc::matrices::Response;
    use crate::xc::plan::{Work, cutoff, spec, wall_time};
    let cores: Vec<usize> =
        std::env::var("ARGO_KS_CORES").map_or(vec![1], |c| c.split(',').map(|c| c.parse().unwrap()).collect());
    let accuracy = Accuracy::Chemical;
    for file in std::env::var("ARGO_KS_FILES").unwrap().split(',') {
        let (path, name) = file.split_once(':').unwrap_or((file, ""));
        let mol = crate::input::parse(&std::fs::read_to_string(path).unwrap()).unwrap().molecule;
        let name = if name.is_empty() { mol.basis.clone() } else { name.into() };
        let basis = Basis::new(&mol, &name).unwrap();
        let aux = Basis::new(&mol, JKFIT).unwrap();
        let (n, no) = (basis.nbf, mol.nelec() / 2);
        let atoms: String = (mol.symbols.iter().zip(&mol.coords_bohr))
            .map(|(s, x)| {
                let [x, y, z] = x.map(|x| x * 0.529177210903);
                format!("{s} {x} {y} {z}\n")
            })
            .collect();
        let text = crate::input::text_of(&format!("rks/{name}"), &format!("{} 1", mol.charge), &atoms);
        let request = crate::input::parse(&format!("functional = \"svwn\"\n{text}")).unwrap();
        let most = *cores.iter().max().unwrap();
        let r = {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(most).build().unwrap();
            pool.install(|| scf(&request, Accuracy::Screening, &["ks.j.df"]).unwrap())
        };
        let d = [r.density()];
        let c = [r.mo_coeff.subcols(0, no).to_owned()];
        let small = &d[0] * faer::Scale(1e-4);
        let (of, aux_of) = (Value::Basis(basis.clone()).shape(), Value::Basis(aux.clone()).shape());
        let work = Work::expected(&basis, &mol.charges(), spec(accuracy), cutoff(accuracy));
        for &threads in &cores {
            println!("TIMES {path} {name}: {n} functions, {no} orbitals, {threads} cores, {} iterations", r.iterations);
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                let time = |what: &str, expected: f64, run: &mut dyn FnMut()| {
                    let start = std::time::Instant::now();
                    run();
                    let took = start.elapsed().as_secs_f64();
                    println!("TIMES   {what:24} {took:8.3} s, expected {expected:8.3} s, ratio {:.2}", expected / took);
                };
                let mut points = None;
                time("grid", work.setup(threads), &mut || points = Some(Points::new(&mol, &basis, accuracy)));
                let points = points.unwrap();
                println!("TIMES   work {:?} expected {work:?}", points.work());
                let mut t = None;
                time("hermite", hermite::setup(basis.screened_pair_work()).0, &mut || {
                    t = Some(hermite::Coulomb::new(&basis))
                });
                let (t, j) = (t.unwrap(), hermite::build_time(basis.hermite_work(), threads));
                time("j exact", j, &mut || drop(t.build(&d[0], accuracy.integral_threshold())));
                time("j exact of 1e-4", j, &mut || drop(t.build(&small, accuracy.integral_threshold())));
                let costs = Costs::of(&of, &aux_of, 20e9).unwrap();
                let none = fitted_shape(n, aux.nbf, [costs.shape.screened_pair_work, costs.shape.aux_work], 0, 0.0);
                let mut t = DfDirect::new(&basis, &aux, accuracy.integral_threshold());
                time("j fitted, made", coulomb::fitted(&none, threads).time_s, &mut || drop(coulomb::build(&t, &d[0])));
                time("fitted setup", costs.setup(threads).time_s, &mut || {
                    t = DfDirect::new(&basis, &aux, accuracy.integral_threshold());
                    t.store(usize::MAX)
                });
                println!("TIMES   stored {} expected {}", t.stored_values(), costs.shape.values - aux.nbf * aux.nbf);
                let kept = coulomb::fitted(&costs.shape, threads).time_s;
                time("j fitted, stored", kept, &mut || drop(coulomb::build(&t, &d[0])));
                drop(t);
                for name in ["svwn", "pbe"] {
                    let (f, g) = (functional(name), functional(name).gradient());
                    let wall = |serial: f64, matrices: usize| wall_time(serial, (matrices * n * n) as f64, threads);
                    time(&format!("{name} matrices"), wall(work.from_matrices(1, g), 1), &mut || {
                        drop(points.energy(f, Electrons::Matrices(&d)))
                    });
                    time(&format!("{name} orbitals"), wall(work.from_orbitals(&[no], g), 1), &mut || {
                        drop(points.energy(f, Electrons::Orbitals(&c)))
                    });
                    let mut k = None;
                    time(
                        &format!("{name} kernel"),
                        wall(work.kernel(1, g, work.orbitals(no, g), true), 0),
                        &mut || k = Some(Response::new(&points, f, Electrons::Orbitals(&c), Change::Density, true)),
                    );
                    let k = k.unwrap();
                    time(&format!("{name} 3 of matrices"), wall(work.response_of_matrices(1, g, 3), 3), &mut || {
                        drop(k.of_matrices(&vec![d.to_vec(); 3], u64::MAX))
                    });
                    time(
                        &format!("{name} 3 of orbitals"),
                        wall(work.response_of_orbitals(&[no], g, 3), 0),
                        &mut || drop(k.of_orbitals(&c, &vec![c.to_vec(); 3], u64::MAX)),
                    );
                }
            });
        }
    }
}
