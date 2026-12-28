//! Excited states against PySCF and Psi4 (`tests/exc/`), and what the equations have to do.

use super::{Excited, Method, Spin, State, Wanted};
use crate::hf::routes::{Route, routes_to, unused};
use crate::input::Reference;
use crate::planner::{Accuracy, Kind, Value};
use crate::prop::Property;
use crate::reference::{Case, Report};
use crate::solvent::Speed;

fn excited(route: Route, case: &Case, method: Method) -> Option<Excited> {
    excited_at(route, case, method, Speed::Optical)
}

/// The same in a solvent of this speed.
fn excited_at(route: Route, case: &Case, method: Method, speed: Speed) -> Option<Excited> {
    let mut request = case.request();
    let wanted = request.excited.expect("a case of excited states");
    request.excited = Some(Wanted { method, speed, ..wanted });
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

/// Energies and strengths against those the references have with the `suffix`.
pub(super) fn compare(report: &mut Report, case: &Case, route: Route, speed: Speed, suffix: &str) {
    for (method, name) in [(Method::Tdhf, "tdhf"), (Method::Cis, "cis")] {
        let found = excited_at(route, case, method, speed).expect("no plan");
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
        compare(
            &mut report,
            case,
            Route { force: &["hf.exc.dense"], ..Route::at(Accuracy::Spectroscopic) },
            Speed::Optical,
            "",
        );
        let fitted = Route { force: &["hf.exc.dense.df"], fitting: true, ..Route::at(Accuracy::Chemical) };
        compare(&mut report, case, fitted, Speed::Optical, "_df");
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
        request.excited = Some(Wanted { method, count: 6, spins: super::Spins::Mixed, speed: Speed::Optical });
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
    let solve = |p, m, method, spin| super::dense::solve(p, m, method, spin, super::dense::ZERO);
    for spin in [Spin::Singlet, Spin::Triplet, Spin::Mixed] {
        assert_eq!(solve(&good, &bad, Method::Tdhf, spin).unwrap_err(), super::dense::COMPLEX);
        assert!(solve(&good, &bad, Method::Cis, spin).is_ok());
    }
    for spin in [Spin::Singlet, Spin::Mixed] {
        assert_eq!(solve(&bad, &good, Method::Tdhf, spin).unwrap_err(), super::dense::NO_MINIMUM);
    }
    assert_eq!(solve(&bad, &good, Method::Tdhf, Spin::Triplet).unwrap().3, 1);
}

/// The iterative routes to states, and those to their gradients, that are refused at spectroscopic accuracy.
const APPROXIMATE: &[&str] = &["hf.exc.df"];
pub(super) const APPROXIMATE_GRADIENTS: &[&str] =
    &["hf.exc.relaxed.df", "hf.exc.grad.df", "hf.exc.grad.snk", "hf.exc.grad.snk.fused"];

/// The routes to `kind` of the planner.
pub(super) fn ids(kind: Kind) -> Vec<&'static str> {
    crate::edges(crate::input::Theory::HartreeFock).iter().filter(|e| e.output() == kind).map(|e| e.id()).collect()
}

/// Every iterative route with every J/K build it can use, for `cases`, both methods and the spins the case can have,
/// against the whole matrices of the same integrals. `None` if the route does not apply.
fn check_routes(names: &[&str], accuracy: Accuracy, counts: &[usize]) {
    check_routes_of(&cases(), names, accuracy, counts);
}

pub(super) fn check_routes_of(cases: &[Case], names: &[&str], accuracy: Accuracy, counts: &[usize]) {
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
                request.excited = Some(Wanted { method, count, spins, speed: Speed::Optical });
                let solve = |route: Route| match route.solve(&request, Kind::ExcitedStates)?.unwrap().value {
                    Value::Property(Property::Excited(e), model) => Some((e, model)),
                    _ => panic!("no excited states"),
                };
                let whole = |id: &str, accuracy, fitting| {
                    solve(Route { force: &[id], fitting, ..Route::at(accuracy) }).expect("a dense route").0
                };
                // (The surface of a solvent has more points at the higher levels, so there the level has to be the same.)
                let level = |other| if request.solvent.is_some() { accuracy } else { other };
                let exact = whole("hf.exc.dense", level(Accuracy::Spectroscopic), false);
                let fitted = (level(Accuracy::Chemical) != Accuracy::Spectroscopic)
                    .then(|| whole("hf.exc.dense.df", level(Accuracy::Chemical), true));
                for route in &routes {
                    for jk in ids(Kind::Jk) {
                        let force = [*route, jk];
                        let on = Route { force: &force, memory: 4 << 30, fitting: true, ..Route::at(accuracy) };
                        let Some((got, model)) = solve(on) else { continue };
                        applied.extend(force);
                        let want = match model {
                            crate::planner::Model::HF_EXACT => &exact,
                            _ => fitted.as_ref().expect("no fitted route at spectroscopic accuracy"),
                        };
                        // What the residual leaves, and the error of the grids.
                        let grid = !matches!(model, crate::planner::Model::HF_EXACT | crate::planner::Model::HF_FITTED);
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
    let except = if accuracy == Accuracy::Spectroscopic { APPROXIMATE } else { &[] };
    failures.extend(unused(&routes, &applied, except));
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
        let search = Search {
            method,
            spin,
            count,
            residual: 1e-7,
            coarse: None,
            same: super::DEGENERATE,
            zero: super::dense::ZERO,
        };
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
        super::dense::solve(&of(&parts[0]), &of(&parts[1]), method, spin, super::dense::ZERO)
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

/// The gradient of state `number` of `request` by the edges `force`, with the states' own edges; `None` without a plan.
pub(super) fn state_gradient(
    request: &crate::input::Request,
    number: usize,
    accuracy: Accuracy,
    force: &[&str],
) -> Option<StateOf> {
    Some(try_state_gradient(request, number, accuracy, force)?.unwrap_or_else(|e| panic!("{force:?}: {e}")))
}

/// The same, or why it failed.
pub(super) fn try_state_gradient(
    request: &crate::input::Request,
    number: usize,
    accuracy: Accuracy,
    force: &[&str],
) -> Option<Result<StateOf, String>> {
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    let steering = crate::planner::Steering { force: force.iter().map(|s| s.to_string()).collect(), forbid: vec![] };
    let planner = crate::planner::Planner::new(&edges, accuracy, 4 << 30, &steering).unwrap().with_cores(2);
    let mut given = request.given().unwrap();
    if !given.iter().any(|(k, _)| *k == Kind::AuxBasis) {
        let aux = crate::integrals::Basis::new(&request.molecule, crate::integrals::JKFIT).unwrap();
        given.push((Kind::AuxBasis, Value::Basis(aux)));
    }
    given.push((Kind::Followed, Value::Followed(super::follow::Followed::Number(number))));
    let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
    let plan = planner.solve(&shapes, &[Kind::RelaxedState, Kind::StateGradient]).ok()?;
    let ids = plan.ids();
    let mut values = match planner.execute(&plan, given) {
        Ok(values) => values.into_iter(),
        Err(why) => return Some(Err(why)),
    };
    let (Some((_, Value::RelaxedState(_))), Some((_, Value::Gradient { energy, gradient, model }))) =
        (values.next(), values.next())
    else {
        panic!("not a gradient")
    };
    Some(Ok(StateOf { energy, gradient: gradient.concat(), model, ids }))
}

pub(super) struct StateOf {
    pub energy: f64,
    pub gradient: Vec<f64>,
    pub model: crate::planner::Model,
    pub ids: Vec<&'static str>,
}

/// Every edge that makes the densities of a state or its gradient, with every J/K build, against PySCF: the lowest
/// state of each spin and method. Those on grids against the fitted ones, within the errors of the grids.
fn check_gradients(names: &[&str], accuracies: &[Accuracy]) {
    let (mut failures, mut applied) = (Vec::new(), std::collections::BTreeSet::new());
    let cases = crate::reference::load("exc");
    for case in cases.iter().filter(|c| names.contains(&c.name.as_str())) {
        let mut request = case.request();
        let spins: &[(super::Spins, &str)] = match request.excited.expect("states").spins {
            super::Spins::Mixed => &[(super::Spins::Mixed, "")],
            _ => &[(super::Spins::Singlet, "_singlet"), (super::Spins::Triplet, "_triplet")],
        };
        for ((method, name), &(spins, spin)) in
            [(Method::Tdhf, "tdhf"), (Method::Cis, "cis")].into_iter().flat_map(|m| spins.iter().map(move |s| (m, s)))
        {
            request.excited = Some(Wanted { method, count: 1, spins, speed: Speed::Optical });
            for &accuracy in accuracies {
                for gradient in ids(Kind::StateGradient) {
                    for relaxed in ids(Kind::RelaxedState) {
                        for jk in ids(Kind::Jk) {
                            let force = [gradient, relaxed, jk];
                            let Some(got) = state_gradient(&request, 1, accuracy, &force) else { continue };
                            assert!(force.iter().all(|f| got.ids.contains(f)));
                            applied.extend(force);
                            let exact = got.model == crate::planner::Model::HF_EXACT;
                            let grid = got.model == crate::planner::Model::HF_SEMINUMERICAL;
                            let suffix = if exact { "" } else { "_df" };
                            let want = |i: usize| {
                                case.values.get(&format!("{name}{spin}_gradient{suffix}_{i}"))?.values().next().copied()
                            };
                            let errors: Vec<f64> = got
                                .gradient
                                .iter()
                                .enumerate()
                                .filter_map(|(i, g)| Some((g - want(i)?).abs()))
                                .collect();
                            let worst = errors.iter().copied().fold(0.0, f64::max);
                            // (What the residual leaves; the errors of the grid.)
                            let tolerance = match (accuracy, grid) {
                                (Accuracy::Spectroscopic, _) => 2e-6,
                                (Accuracy::Chemical, false) => 2e-5,
                                (Accuracy::Chemical, true) => 5e-4,
                                (Accuracy::Screening, false) => 3e-4,
                                (Accuracy::Screening, true) => 2e-3,
                            };
                            let line = format!(
                                "{force:?} {accuracy:?} {} {name}{spin}: {worst:.1e} ({})",
                                case.name,
                                errors.len()
                            );
                            println!("RESULT {line}");
                            if errors.is_empty() || !(worst <= tolerance) {
                                failures.push(line);
                            }
                        }
                    }
                }
            }
        }
    }
    let except = if accuracies.contains(&Accuracy::Chemical) { &[] } else { APPROXIMATE_GRADIENTS };
    failures.extend(unused(&routes_to(&[Kind::StateGradient, Kind::RelaxedState]), &applied, except));
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

#[test]
fn every_exact_route_gives_the_gradients_of_states() {
    check_gradients(&["water-cc-pvdz-rhf", "amidogen-6-31gs-uhf"], &[Accuracy::Spectroscopic]);
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn every_route_gives_the_gradients_of_every_case() {
    // (Hydroxide has no reference gradients.)
    let all: Vec<String> = crate::reference::load("exc").into_iter().map(|c| c.name).collect();
    let all: Vec<&str> = all.iter().map(String::as_str).filter(|n| !n.contains("hydroxide")).collect();
    check_gradients(&all, &[Accuracy::Spectroscopic, Accuracy::Chemical, Accuracy::Screening]);
}

/// The gradients on grids are the derivatives of the grids' energies, on a single grid (with two, small changes of the
/// density stay on the coarse one) and with all of K (what is left out of it changes the energies by some 1e-7).
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn gradients_on_grids_are_derivatives_of_their_energies() {
    let mut failures = Vec::new();
    crate::integrals::eri_grid::SINGLE_GRID.set(true);
    crate::hf::jk_snk::TIGHT.set(true);
    for (head, spin) in [("rhf", "spin = \"singlet\""), ("rhf", "spin = \"triplet\""), ("uhf", "")] {
        let at = |route: &str, shift: f64| {
            let (charge, multiplicity) = if head == "uhf" { (1, 2) } else { (0, 1) };
            let text = format!(
                "method = \"{head}\"\nbasis = \"6-31g\"\n[excited_states]\nmethod = \"tdhf\"\ncount = 1\n{spin}\n\
                 [molecule]\ncharge = {charge}\nmultiplicity = {multiplicity}\nxyz = \"\"\"\nO 0 0 0.1173\nH 0 0.80 {}\nH 0.1 -0.7572 -0.4692\n\"\"\"\n",
                -0.4692 + shift * crate::input::ANGSTROM_PER_BOHR
            );
            let request = crate::input::parse(&text).unwrap_or_else(|e| panic!("{e}"));
            state_gradient(&request, 1, Accuracy::Chemical, &["hf.jk.snk", route]).expect("a plan")
        };
        for route in ids(Kind::StateGradient).into_iter().filter(|r| r.contains("snk")) {
            let h = 0.02;
            let e = |x: f64| at(route, x).energy;
            let want = (8.0 * (e(h) - e(-h)) - (e(2.0 * h) - e(-2.0 * h))) / (12.0 * h);
            let got = at(route, 0.0).gradient[5];
            let line = format!("{route} {head} {spin}: {got:.7} {want:.7}");
            println!("RESULT {line}");
            if (got - want).abs() > 1e-6 {
                failures.push(line);
            }
        }
    }
    crate::integrals::eri_grid::SINGLE_GRID.set(false);
    crate::hf::jk_snk::TIGHT.set(false);
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The states of `text`, with the solution and the basis they are of.
fn solved(text: &str) -> (crate::integrals::Basis, crate::hf::ScfResult, Excited) {
    let request = crate::input::parse(text).unwrap_or_else(|e| panic!("{e}"));
    let route = Route::at(Accuracy::Spectroscopic);
    let (r, _) = route.scf(&request);
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    let planner = crate::planner::Planner::new(&edges, Accuracy::Spectroscopic, 4 << 30, &Default::default()).unwrap();
    let given = request.given().unwrap();
    let basis = given.iter().find(|g| g.0 == Kind::Basis).unwrap().1.basis().clone();
    let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
    let plan = planner.solve(&shapes, &[Kind::Scf, Kind::ExcitedStates]).unwrap();
    let mut values = planner.execute(&plan, given).unwrap().into_iter();
    let (Some((_, Value::Scf(own))), Some((_, Value::Property(Property::Excited(e), _)))) =
        (values.next(), values.next())
    else {
        panic!("not states")
    };
    assert!((own.energy - r.energy).abs() < 1e-8);
    (basis, *own, e)
}

fn nitrogen(r: f64, turned: f64) -> String {
    let (x, y) = (r * turned.sin(), r * turned.cos());
    format!(
        "method = \"rhf\"\nbasis = \"6-31g\"\n[excited_states]\nmethod = \"tdhf\"\ncount = 6\nspin = \"both\"\n\
         [molecule]\nxyz = \"\"\"\nN 0 0 0\nN {x} 0 {y}\n\"\"\"\n"
    )
}

/// Every state overlaps with itself by one and is found again at another geometry; a degenerate one as the same
/// component, whichever components the calculation there gives.
#[test]
fn states_are_found_again_at_other_geometries() {
    use super::follow::{Followed, Reference};
    let (basis, r, found) = solved(&nitrogen(1.10, 0.0));
    let (there, r1, moved) = solved(&nitrogen(1.12, 0.02));
    let mut degenerate = 0;
    // (Not the last ones: what they become may be above those computed there.)
    for n in 1..=10 {
        let chosen = Followed::Number(n).choose(&basis, &r, &found).unwrap();
        degenerate += usize::from(chosen.degenerate > 1);
        let reference = Reference::new(&basis, &r, &chosen.state);
        let same = super::gradient::find_again(&reference, &basis, &r, &found).unwrap();
        let [own, other] = same.overlaps.unwrap();
        assert!((own - 1.0).abs() < 1e-6 && other < 1e-6, "{n}: {own} {other}");
        assert!((same.state.energy - chosen.state.energy).abs() < 1e-6);
        let norm: f64 =
            chosen.state.plus.iter().zip(&chosen.state.minus).map(|(p, m)| crate::hf::linalg::dot(p, m)).sum();
        assert!((norm - 1.0).abs() < 1e-6);
        let again = super::gradient::find_again(&reference, &there, &r1, &moved).unwrap();
        println!("RESULT {n}: {:?} is {} ({} states)", again.overlaps, again.number, again.degenerate);
        assert!(!again.doubtful() && again.state.spin == chosen.state.spin);
        assert_eq!(again.degenerate, chosen.degenerate);
        // The component is a property of the set: mixing its states changes nothing.
        if chosen.degenerate == 2 {
            let at = chosen.number - 1;
            let mut mixed = found.clone();
            let (s, c) = 0.7f64.sin_cos();
            let mix = |a: &[faer::Mat<f64>], x: f64, b: &[faer::Mat<f64>], y: f64| {
                a.iter().zip(b).map(|(a, b)| a * faer::Scale(x) + b * faer::Scale(y)).collect::<Vec<_>>()
            };
            let (a, b) = (&found.states[at], &found.states[at + 1]);
            if a.spin != b.spin {
                continue;
            }
            mixed.states[at].plus = mix(&a.plus, c, &b.plus, s);
            mixed.states[at].minus = mix(&a.minus, c, &b.minus, s);
            mixed.states[at + 1].plus = mix(&a.plus, -s, &b.plus, c);
            mixed.states[at + 1].minus = mix(&a.minus, -s, &b.minus, c);
            for followed in [Followed::Number(n), Followed::From(Box::new(reference.clone()))] {
                let state = followed.choose(&basis, &r, &mixed).unwrap().state;
                let sign = crate::hf::linalg::dot(&state.plus[0], &chosen.state.minus[0]).signum();
                let off = (&state.plus[0] - &chosen.state.plus[0] * faer::Scale(sign)).norm_max();
                assert!(off < 1e-5, "{n}: {off}");
            }
        }
    }
    assert!(degenerate > 0, "nitrogen has degenerate states");
    assert!(Followed::Number(100).choose(&basis, &r, &found).is_err());
}

/// Measurements, not a test: the gradient of the lowest state (CIS) by every route against the estimates. ARGO_EXC_CASES:
/// comma list of basis:file; ARGO_EXC_ROUTES: comma list of edge+edge; ARGO_EXC_CORES; ARGO_EXC_SOLVENT.
#[test]
#[ignore]
fn state_gradient_routes() {
    const ALL: [&str; 6] = [
        "hf.exc.grad.exact+hf.exc.relaxed.direct",
        "hf.exc.grad.exact+hf.exc.relaxed.jk",
        "hf.exc.grad.df+hf.exc.relaxed.df",
        "hf.exc.grad.df+hf.exc.relaxed.jk",
        "hf.exc.grad.snk+hf.exc.relaxed.jk",
        "hf.exc.grad.snk.fused+hf.exc.relaxed.jk",
    ];
    let var = |name: &str, default: &str| std::env::var(name).unwrap_or(default.into());
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    for case in var("ARGO_EXC_CASES", "").split(',') {
        let (basis, file) = case.split_once(':').unwrap();
        let text = std::fs::read_to_string(file).unwrap();
        let xyz: Vec<&str> = text.lines().filter(|l| l.split_whitespace().count() == 4).collect();
        let mut request = crate::input::request_of(&format!("hf/{basis}"), "0 1", &xyz.join("\n"));
        request.excited =
            Some(Wanted { method: Method::Cis, count: 1, spins: super::Spins::Singlet, speed: Speed::Static });
        request.solvent = crate::solvent::named(&var("ARGO_EXC_SOLVENT", ""));
        for route in std::env::var("ARGO_EXC_ROUTES").map_or(ALL.to_vec(), |r| r.leak().split(',').collect()) {
            let force: Vec<&str> = route.split('+').collect();
            let steering =
                crate::planner::Steering { force: force.iter().map(|s| s.to_string()).collect(), forbid: vec![] };
            let cores = var("ARGO_EXC_CORES", "6").parse().unwrap();
            let planner = crate::planner::Planner::new(&edges, Accuracy::Chemical, 40_000_000_000, &steering);
            let planner = planner.unwrap().with_cores(cores);
            let mut given = request.given().unwrap();
            given.push((Kind::Followed, Value::Followed(super::follow::Followed::Number(1))));
            let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
            let start = std::time::Instant::now();
            let Ok(plan) = planner.solve(&shapes, &[Kind::StateGradient]) else { continue };
            let planning = start.elapsed().as_secs_f64();
            planner.execute(&plan, given).unwrap();
            for id in force.into_iter().rev() {
                let step = plan.steps.iter().find(|s| s.id == id).unwrap();
                let time = planner.timings().iter().find(|t| t.0 == [id]).unwrap().1;
                println!(
                    "ROUTE {basis} {} {id} ({}) {cores} cores: {time:.3} s, expected {:.3} s ({:.2}), {:.2} GB; planned in {planning:.2} s",
                    file.rsplit('/').next().unwrap(),
                    plan.ids().iter().filter(|i| i.contains(".jk")).copied().collect::<Vec<_>>().join(" "),
                    step.estimate.time_s,
                    time / step.estimate.time_s,
                    step.estimate.memory_bytes as f64 * 1e-9,
                );
            }
        }
    }
}
