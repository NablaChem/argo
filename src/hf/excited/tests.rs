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
