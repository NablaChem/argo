//! Excited states against PySCF and Psi4 (`tests/exc/`), and what the equations have to do.

use super::{Excited, Method, Spin, State, Wanted};
use crate::hf::Route;
use crate::input::Reference;
use crate::planner::{Accuracy, Kind, Value};
use crate::prop::Property;
use crate::reference::{Case, Report};

fn excited(route: Route, case: &Case, method: Method) -> Option<Excited> {
    let mut request = case.request();
    let wanted = request.excited.expect("a case of excited states");
    request.excited = Some(Wanted { method, ..wanted });
    match route.solve(&request, Kind::ExcitedStates)?.unwrap_or_else(|e| panic!("{}: {e}", case.name)).value {
        Value::Property(Property::Excited(e), _) => Some(e),
        _ => panic!("no excited states"),
    }
}

/// The value of every state averaged over its degenerate set, of which only the sum is defined.
fn averaged(states: &[&State], of: fn(&State) -> f64) -> Vec<f64> {
    let mean = |s: &&State| {
        let set: Vec<f64> = states.iter().filter(|t| (t.energy - s.energy).abs() < 1e-5).map(|t| of(t)).collect();
        set.iter().sum::<f64>() / set.len() as f64
    };
    states.iter().map(mean).collect()
}

fn compare(report: &mut Report, case: &Case, route: Route, suffix: &str) {
    for (method, name) in [(Method::Tdhf, "tdhf"), (Method::Cis, "cis")] {
        let found = excited(route, case, method).expect("no plan");
        let count = case.request().excited.expect("states").count;
        for &spin in case.request().excited.expect("states").spins.each() {
            let states: Vec<&State> = found.states.iter().filter(|s| s.spin == spin).collect();
            let name = match spin {
                Spin::Singlet => format!("{name}_singlet"),
                Spin::Triplet => format!("{name}_triplet"),
                Spin::Mixed => name.to_string(),
            };
            let moments: [(&str, fn(&State) -> f64); 4] = [
                ("f_length", State::oscillator_length),
                ("f_velocity", State::oscillator_velocity),
                ("r_length", State::rotatory_length),
                ("r_velocity", State::rotatory_velocity),
            ];
            let mut rows = vec![("energy", states.iter().map(|s| s.energy).collect())];
            if spin != Spin::Triplet {
                rows.extend(moments.map(|(what, of)| (what, averaged(&states, of))));
            }
            for (what, values) in rows {
                for (i, v) in values.iter().take(count).enumerate() {
                    report.compare(case, &format!("{name}_{what}{suffix}_{i}"), *v);
                }
            }
        }
    }
}

/// The cases without what no route computes.
fn cases() -> Vec<Case> {
    let mut cases = crate::reference::load("exc");
    for case in &mut cases {
        case.values.retain(|p, _| !p.contains("gradient") && !p.starts_with("energy"));
    }
    cases
}

/// Energies, oscillator and rotatory strengths of both methods and spins, exact and fitted.
#[test]
fn states_match_pyscf_and_psi4() {
    let cases = cases();
    let mut report = Report::new("exc", &cases);
    for case in &cases {
        compare(&mut report, case, Route { force: &["hf.exc.dense"], ..Route::at(Accuracy::Spectroscopic) }, "");
        let fitted = Route { force: &["hf.exc.dense.df"], fitting: true, ..Route::at(Accuracy::Chemical) };
        compare(&mut report, case, fitted, "_df");
    }
    report.finish();
}

/// Closed shells solved with unrestricted orbitals have the singlets and triplets of the restricted ones.
#[test]
fn unrestricted_closed_shells_have_the_restricted_states() {
    let cases = cases();
    let case = cases.iter().find(|c| c.name == "water-cc-pvdz-rhf").expect("water");
    let route = Route { force: &["hf.exc.dense"], ..Route::at(Accuracy::Spectroscopic) };
    for method in [Method::Tdhf, Method::Cis] {
        let mut want: Vec<f64> =
            excited(route, case, method).expect("no plan").states.iter().map(|s| s.energy).collect();
        want.sort_by(f64::total_cmp);
        let mut request = case.request();
        request.excited = Some(Wanted { method, count: 6, spins: super::Spins::Mixed });
        let unrestricted = Route { reference: Some(Reference::Unrestricted), ..route };
        let Value::Property(Property::Excited(got), _) =
            unrestricted.solve(&request, Kind::ExcitedStates).expect("no plan").unwrap().value
        else {
            panic!("no excited states")
        };
        for (got, want) in got.states.iter().zip(&want) {
            assert!((got.energy - want).abs() < 1e-8, "{method:?}: {} {want}", got.energy);
            // A singlet or a triplet, if of an energy of its own.
            let s2 = got.s2.expect("unrestricted orbitals");
            assert!(s2.abs().min((s2 - 2.0).abs()) < 1e-6, "{method:?}: S² = {s2}");
        }
    }
}

/// States are numbered from the bottom whatever their spin, their excitations add up to one, and the lowest excitation
/// of water is that from the highest occupied to the lowest empty orbital.
#[test]
fn states_come_in_the_order_of_their_energies() {
    let cases = cases();
    let case = cases.iter().find(|c| c.name == "water-cc-pvdz-rhf").expect("water");
    let route = Route { force: &["hf.exc.dense"], ..Route::at(Accuracy::Spectroscopic) };
    for method in [Method::Tdhf, Method::Cis] {
        let found = excited(route, case, method).expect("no plan").states;
        assert!(found.is_sorted_by(|a, b| a.energy <= b.energy));
        assert_eq!(found[0].spin, Spin::Triplet);
        for s in &found {
            let all: f64 = s.contributions(0.0).iter().map(|c| c.weight).sum();
            assert!((all - 1.0).abs() < 1e-10, "{all}");
        }
        let main = found[0].contributions(0.1)[0];
        assert_eq!((main.channel, main.from, main.to), (0, 4, 5));
    }
}

/// Hydrogen stretched far beyond the point where RHF becomes unstable towards UHF: one triplet has no real energy in
/// TD-HF, the singlets and CIS are not affected.
#[test]
fn an_unstable_triplet_is_left_out_and_the_rest_kept() {
    let of = |method: &str| {
        let text = format!(
            "method = \"rhf\"\nbasis = \"cc-pvdz\"\n[excited_states]\nmethod = \"{method}\"\ncount = 3\nspin = \"both\"\n\
             [molecule]\nxyz = \"\"\"\nH 0 0 0\nH 0 0 1.6\n\"\"\"\n"
        );
        let request = crate::input::parse(&text).unwrap_or_else(|e| panic!("{e}"));
        let route = Route { force: &["hf.exc.dense"], ..Route::at(Accuracy::Spectroscopic) };
        match route.solve(&request, Kind::ExcitedStates).expect("no plan").unwrap().value {
            Value::Property(Property::Excited(e), _) => e,
            _ => panic!("no excited states"),
        }
    };
    let (tdhf, cis) = (of("tdhf"), of("cis"));
    assert_eq!((tdhf.unstable, cis.unstable), (1, 0));
    for e in [&tdhf, &cis] {
        assert!(e.states.iter().filter(|s| s.spin == Spin::Triplet).count() >= 3);
        assert!(e.states.iter().filter(|s| s.spin == Spin::Singlet).count() >= 3);
        assert!(e.states.iter().all(|s| s.energy.is_finite()));
    }
}

/// Solutions that are no ground state give no states: neither with A − B nor with A + B of their own kind indefinite.
#[test]
fn an_invalid_reference_is_an_error() {
    let good = faer::Mat::<f64>::identity(2, 2);
    let bad = faer::Mat::from_fn(2, 2, |i, j| if i != j { 0.0 } else { [-0.1, 1.0][i] });
    let solve = |p, m, method, spin| super::dense::solve(p, m, method, spin);
    for spin in [Spin::Singlet, Spin::Triplet, Spin::Mixed] {
        assert_eq!(solve(&good, &bad, Method::Tdhf, spin).unwrap_err(), super::dense::COMPLEX);
        assert!(solve(&good, &bad, Method::Cis, spin).is_ok());
    }
    for spin in [Spin::Singlet, Spin::Mixed] {
        assert_eq!(solve(&bad, &good, Method::Tdhf, spin).unwrap_err(), super::dense::NO_MINIMUM);
    }
    assert_eq!(solve(&bad, &good, Method::Tdhf, Spin::Triplet).unwrap().3, 1);
}

/// The routes to `kind` of the planner.
fn ids(kind: Kind) -> Vec<&'static str> {
    crate::edges().iter().filter(|e| e.output() == kind).map(|e| e.id()).collect()
}

/// Every iterative route with every J/K build it can use, for `cases`, both methods and the spins the case can have,
/// against the whole matrices of the same integrals. `None` if the route does not apply.
fn check_routes(names: &[&str], accuracy: Accuracy, counts: &[usize]) {
    let cases = cases();
    let (mut failures, mut applied) = (Vec::new(), std::collections::BTreeSet::new());
    let routes: Vec<&str> = ids(Kind::ExcitedStates).into_iter().filter(|r| !r.contains("dense")).collect();
    for case in cases.iter().filter(|c| names.contains(&c.name.as_str())) {
        let mut request = case.request();
        let spins: &[super::Spins] = match request.excited.expect("states").spins {
            super::Spins::Mixed => &[super::Spins::Mixed],
            _ => &[super::Spins::Singlet, super::Spins::Triplet, super::Spins::Both],
        };
        for (&spins, &count) in spins.iter().flat_map(|s| counts.iter().map(move |c| (s, c))) {
            for method in [Method::Tdhf, Method::Cis] {
                request.excited = Some(Wanted { method, count, spins });
                let solve = |route: Route| match route.solve(&request, Kind::ExcitedStates)?.unwrap().value {
                    Value::Property(Property::Excited(e), model) => Some((e, model)),
                    _ => panic!("no excited states"),
                };
                let whole = |id: &str, accuracy, fitting| {
                    solve(Route { force: &[id], fitting, ..Route::at(accuracy) }).expect("a dense route").0
                };
                let exact = whole("hf.exc.dense", Accuracy::Spectroscopic, false);
                let fitted = whole("hf.exc.dense.df", Accuracy::Chemical, true);
                for route in &routes {
                    for jk in ids(Kind::Jk) {
                        let force = [*route, jk];
                        let on = Route { force: &force, memory: 4 << 30, fitting: true, ..Route::at(accuracy) };
                        let Some((got, model)) = solve(on) else { continue };
                        applied.extend(force);
                        let want = if model == crate::planner::Model::Exact { &exact } else { &fitted };
                        // What the residual leaves, and the error of the grids.
                        let grid = !matches!(model, crate::planner::Model::Exact | crate::planner::Model::Fitted);
                        let tolerance = match (accuracy, grid) {
                            (Accuracy::Spectroscopic, _) => [1e-8, 1e-5],
                            // (Linear in the orbital gradient that the SCF leaves.)
                            (Accuracy::Screening, false) => [1e-5, 1e-2],
                            (_, false) => [1e-6, 1e-3],
                            // (Orbital energies of diffuse empty orbitals take more of the grid's error than the SCF.)
                            (_, true) if case.name.contains("aug") => [2e-3, 1e-2],
                            (_, true) => [3e-4, 1e-2],
                        };
                        let line = format!("{force:?} {} {method:?} {spins:?} {count}", case.name);
                        if got.states.len() != want.states.len() {
                            failures.push(format!("{line}: {} states of {}", got.states.len(), want.states.len()));
                            continue;
                        }
                        let of = |e: &Excited, f: fn(&State) -> f64| -> Vec<f64> {
                            let mut all = Vec::new();
                            for spin in [Spin::Singlet, Spin::Triplet, Spin::Mixed] {
                                let states: Vec<&State> = e.states.iter().filter(|s| s.spin == spin).collect();
                                all.extend(averaged(&states, f));
                            }
                            all
                        };
                        let worst =
                            |f| of(&got, f).iter().zip(of(want, f)).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                        let energy = worst(|s| s.energy);
                        let moments = [
                            State::oscillator_length,
                            State::oscillator_velocity,
                            State::rotatory_length,
                            State::rotatory_velocity,
                        ]
                        .map(worst)
                        .into_iter()
                        .fold(0.0, f64::max);
                        let line = format!("{line}: {energy:.1e} {moments:.1e} (tolerance {tolerance:?})");
                        println!("RESULT {line}");
                        if !(energy <= tolerance[0] && moments <= tolerance[1]) {
                            failures.push(line);
                        }
                    }
                }
            }
        }
    }
    if accuracy != Accuracy::Spectroscopic {
        failures.extend(routes.iter().filter(|r| !applied.contains(*r)).map(|r| format!("{r}: never applies")));
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

#[test]
fn every_route_gives_the_states_of_closed_shells() {
    check_routes(&["water-cc-pvdz-rhf"], Accuracy::Chemical, &[3]);
}

#[test]
fn every_route_gives_the_states_of_open_shells() {
    check_routes(&["amidogen-6-31gs-uhf"], Accuracy::Chemical, &[4]);
}

#[test]
fn every_exact_route_gives_spectroscopic_states() {
    check_routes(&["water-cc-pvdz-rhf", "amidogen-6-31gs-uhf"], Accuracy::Spectroscopic, &[5]);
}

#[test]
fn every_route_gives_the_states_at_screening_accuracy() {
    check_routes(&["water-cc-pvdz-rhf", "amidogen-6-31gs-uhf"], Accuracy::Screening, &[7]);
}

/// Degenerate states, Cartesian functions, diffuse functions, an ion; from one state to many.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn every_route_gives_the_states_of_every_case() {
    let all: Vec<String> = cases().into_iter().map(|c| c.name).collect();
    let all: Vec<&str> = all.iter().map(String::as_str).collect();
    check_routes(&all, Accuracy::Spectroscopic, &[1, 20]);
    check_routes(&all, Accuracy::Chemical, &[2, 20]);
}

/// The unstable triplet of stretched hydrogen in every route.
#[test]
fn every_route_leaves_an_unstable_triplet_out() {
    for method in ["tdhf", "cis"] {
        for route in ids(Kind::ExcitedStates) {
            let text = format!(
                "method = \"rhf\"\nbasis = \"cc-pvdz\"\n[excited_states]\nmethod = \"{method}\"\ncount = 2\n\
                 spin = \"both\"\n[molecule]\nxyz = \"\"\"\nH 0 0 0\nH 0 0 1.6\n\"\"\"\n"
            );
            let request = crate::input::parse(&text).unwrap_or_else(|e| panic!("{e}"));
            let force = [route];
            let on = Route { force: &force, fitting: true, ..Route::at(Accuracy::Chemical) };
            let Value::Property(Property::Excited(e), _) =
                on.solve(&request, Kind::ExcitedStates).expect("no plan").unwrap().value
            else {
                panic!("no excited states")
            };
            assert_eq!(e.unstable, usize::from(method == "tdhf"), "{route} {method}");
            assert_eq!(e.states.len(), 4, "{route} {method}");
        }
    }
}

/// A ± B of `n` excitations in `blocks` symmetries that do not mix, with a strong coupling within each; the lowest
/// state belongs to the last one, whose orbital energy differences are the largest.
fn hidden(n: usize, blocks: usize) -> (Vec<f64>, [faer::Mat<f64>; 2]) {
    let last = |i: usize| i % blocks == blocks - 1;
    let gaps: Vec<f64> = (0..n).map(|i| 0.5 + 0.8 * i as f64 / n as f64 + if last(i) { 0.8 } else { 0.0 }).collect();
    let part = |strength: f64| {
        faer::Mat::from_fn(n, n, |i, j| {
            let within = if last(i) { strength } else { 0.1 } * blocks as f64 / n as f64;
            if i % blocks == j % blocks { -within } else { 0.0 }
        })
    };
    (gaps, [part(1.6), part(1.25)])
}

/// The solver finds the states of the whole matrices: also those of a symmetry no start vector has, degenerate sets,
/// all states there are, and errors where the whole matrices give them.
#[test]
fn the_iterative_solver_finds_all_states() {
    use super::davidson::{Search, lowest};
    let run = |gaps: &[f64], parts: &[faer::Mat<f64>; 2], method, spin, count| {
        let search = Search { method, spin, count, residual: 1e-7, coarse: None };
        let mut products = |b: &faer::Mat<f64>, _: bool| {
            Ok(match method {
                Method::Tdhf => [&parts[0] * b, &parts[1] * b],
                Method::Cis => [(&parts[0] + &parts[1]) * b * faer::Scale(0.5), faer::Mat::zeros(b.nrows(), 0)],
            })
        };
        lowest(gaps, search, None, &mut products)
    };
    let whole = |gaps: &[f64], parts: &[faer::Mat<f64>; 2], method, spin| {
        let of = |m: &faer::Mat<f64>| {
            faer::Mat::from_fn(m.nrows(), m.ncols(), |i, j| m[(i, j)] + if i == j { gaps[i] } else { 0.0 })
        };
        super::dense::solve(&of(&parts[0]), &of(&parts[1]), method, spin)
    };
    for method in [Method::Tdhf, Method::Cis] {
        for (n, blocks) in [(400, 2), (400, 4), (300, 7)] {
            let (gaps, parts) = hidden(n, blocks);
            let want = whole(&gaps, &parts, method, Spin::Singlet).unwrap().0;
            assert!(want[0] < gaps[0] - 0.05, "the test is about a state that is hidden: {} {}", want[0], gaps[0]);
            for count in [1, 3, 10] {
                let got = run(&gaps, &parts, method, Spin::Singlet, count).unwrap();
                println!("RESULT {method:?} {n}/{blocks} {count}: {} products", got.products);
                for (k, e) in got.energies.iter().enumerate() {
                    assert!((e - want[k]).abs() < 1e-9, "{method:?} {n}/{blocks} {count}: {k} {e} {}", want[k]);
                }
            }
        }
        // Everything there is, and more.
        let (gaps, parts) = hidden(6, 2);
        let got = run(&gaps, &parts, method, Spin::Singlet, 6).unwrap();
        assert_eq!(got.energies.len(), 6);
        // Threefold degenerate states, of which one is asked for.
        let gaps: Vec<f64> = (0..90).map(|i| 0.3 + 0.05 * (i / 3) as f64).collect();
        let same = |x: f64| faer::Mat::from_fn(90, 90, |i, j| if i % 3 == j % 3 { -x } else { 0.0 });
        let parts = [same(0.004), same(0.001)];
        assert_eq!(run(&gaps, &parts, method, Spin::Singlet, 1).unwrap().energies.len(), 3);
    }
    let (gaps, [plus, minus]) = hidden(400, 4);
    let strong = |m: &faer::Mat<f64>, x: f64| m * faer::Scale(x);
    let bad = [strong(&plus, 1.5), minus.clone()];
    assert_eq!(run(&gaps, &bad, Method::Tdhf, Spin::Singlet, 2).err(), Some(super::dense::NO_MINIMUM.to_string()));
    let triplets = run(&gaps, &bad, Method::Tdhf, Spin::Triplet, 2).unwrap();
    assert_eq!(triplets.unstable, 1);
    let want = whole(&gaps, &bad, Method::Tdhf, Spin::Triplet).unwrap().0;
    assert!(triplets.energies.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-9));
    let bad = [plus, strong(&minus, 8.0)];
    assert_eq!(run(&gaps, &bad, Method::Tdhf, Spin::Triplet, 2).err(), Some(super::dense::COMPLEX.to_string()));
}

/// Gradients of the lowest states of every case, of both methods and spins, against PySCF: exact integrals.
#[test]
fn exact_gradients_match_pyscf() {
    use super::iterative::{Built, Space, direct};
    use crate::hf::jk_direct::{Symmetry, jk_direct_mixed};
    let mut failures = Vec::new();
    for case in crate::reference::load("exc") {
        let route = Route::at(Accuracy::Spectroscopic);
        let request = case.request();
        let (r, _) = route.scf(&request);
        let mol = &request.molecule;
        let basis = crate::integrals::Basis::new(mol, &request.basis).unwrap();
        let eri = crate::integrals::Direct::new(&basis);
        let space = Space::of(&r);
        let energies: Vec<&[f64]> =
            std::iter::once(&r.mo_energy[..]).chain(r.beta.as_ref().map(|b| &b.0[..])).collect();
        let model = super::model::Model::new(mol, &basis, &space).unwrap();
        for (method, name) in [(Method::Tdhf, "tdhf"), (Method::Cis, "cis")] {
            let states = excited(Route { force: &["hf.exc.dense"], ..route }, &case, method).unwrap().states;
            for (spin, name) in [
                (Spin::Singlet, format!("{name}_singlet")),
                (Spin::Triplet, format!("{name}_triplet")),
                (Spin::Mixed, name.to_string()),
            ] {
                let Some(state) = states.iter().find(|s| s.spin == spin) else { continue };
                let mut build = |f: &super::relaxed::Factors| {
                    let ds: Vec<_> = f
                        .iter()
                        .flat_map(|(u, v)| {
                            let x = u * v.transpose();
                            [(&x + x.transpose(), Symmetry::Even), (&x - x.transpose(), Symmetry::Odd)]
                        })
                        .collect();
                    let refs: Vec<_> = ds.iter().map(|(d, s)| (d, *s)).collect();
                    let mut jk = jk_direct_mixed(&eri, &refs, 1e-13).into_iter();
                    let mut next = || jk.next().unwrap();
                    Ok((0..f.len())
                        .map(|_| {
                            let ((j, k), (_, antisymmetric)) = (next(), next());
                            Built { j, k, antisymmetric }
                        })
                        .collect())
                };
                let own = super::relaxed::response_spin(state);
                let mut plus = |b: &faer::Mat<f64>| Ok(direct(&eri, &space, Method::Tdhf, own, 8, 1e-13, b)[0].clone());
                let solved = model.solve(own);
                let relaxed =
                    super::relaxed::relax(&space, &energies, state, &solved, 1e-6, &mut build, &mut plus).unwrap();
                let forms = relaxed.forms();
                let two = crate::hf::derivs::eri_gradient_of_forms(
                    &basis,
                    &forms.coulomb,
                    &forms.exchange,
                    mol.natm(),
                    1e-13,
                );
                let (d, w, _) = crate::hf::grad::all_densities(&r);
                let d = relaxed.channels.iter().fold(d, |d, c| d + &c.difference);
                let (s1, h1) = crate::integrals::one_deriv::first(mol, &basis);
                let g = crate::hf::grad::with_one_electron(mol, &d, &(w + &relaxed.energy_weighted), &s1, &h1, &two);
                let mut worst = 0.0f64;
                let mut compared = 0;
                for (i, g) in g.concat().iter().enumerate() {
                    if let Some(refs) = case.values.get(&format!("{name}_gradient_{i}")) {
                        for want in refs.values() {
                            worst = worst.max((g - want).abs());
                            compared += 1;
                        }
                    }
                }
                if compared == 0 {
                    continue; // (Hydroxide has no reference gradients.)
                }
                println!("RESULT {} {name}: {worst:.1e} ({compared} values)", case.name);
                if worst > 1e-6 {
                    failures.push(format!("{} {name}: {worst:.1e} {g:?}", case.name));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}
