//! Properties against PySCF and Psi4: every case of `tests/prop/`, by the planner's choice at spectroscopic
//! accuracy, and the responses also with density fitting (suffix `_df`).

use super::Property;
use crate::hf::Route;
use crate::planner::{Accuracy, Kind, Value};
use crate::reference::{Case, Report};

/// The numbers of a property with the names the reference files give them.
pub(crate) fn numbers(kind: Kind, value: &Property) -> Vec<(&'static str, Vec<f64>)> {
    match (kind, value) {
        (Kind::Dipole, Property::Dipole { value: d, .. }) => vec![("dipole", d.to_vec())],
        (Kind::Quadrupole, Property::Quadrupole { value: q, .. }) => vec![("quadrupole", q.concat())],
        (Kind::MullikenCharges, Property::Charges(q)) => vec![("mulliken", q.clone())],
        (Kind::MayerBondOrders | Kind::WibergBondOrders, Property::BondOrders(b)) => {
            let pairs = (0..b.nrows()).flat_map(|i| (0..i).map(move |j| b[(i, j)])).collect();
            vec![(if kind == Kind::MayerBondOrders { "mayer" } else { "wiberg" }, pairs)]
        }
        (Kind::Frequencies, Property::Vibrations(v)) => vec![("frequency", v.wavenumbers.clone())],
        (Kind::InfraredSpectrum, Property::Infrared(s)) => vec![("ir_intensity", s.intensities.clone())],
        (Kind::HirshfeldCharges, Property::Charges(q)) => vec![("hirshfeld", q.clone())],
        (Kind::ElectrostaticPotential, Property::Potential(v)) => vec![("potential", v.clone())],
        (Kind::FieldGradients, Property::FieldGradients(g)) => {
            vec![("field_gradient", g.as_flattened().as_flattened().to_vec())]
        }
        (Kind::RamanSpectrum, Property::Raman(s)) => vec![("raman_activity", s.activities.clone())],
        (Kind::Polarizability, Property::Polarizability(a)) => vec![("polarizability", a.concat())],
        (Kind::Hyperpolarizability, Property::Hyperpolarizability(b)) => {
            let fields = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];
            vec![("hyperpolarizability", fields.iter().flat_map(|&(j, k)| [0, 1, 2].map(|i| b[i][j][k])).collect())]
        }
        (Kind::Thermochemistry, Property::Thermochemistry(t)) => vec![
            ("symmetry_number", vec![t.symmetry_number as f64]),
            ("zero_point_energy", vec![t.zero_point_energy]),
            ("internal_energy", vec![t.internal_energy]),
            ("enthalpy", vec![t.enthalpy]),
            ("entropy", vec![t.entropy]),
            ("free_energy", vec![t.free_energy]),
            ("heat_capacity", vec![t.heat_capacity]),
        ],
        _ => panic!("{kind:?}: {value:?}"),
    }
}

fn compare(case: &Case, report: &mut Report) {
    let request = case.request();
    let responses = [
        Kind::Frequencies,
        Kind::InfraredSpectrum,
        Kind::Polarizability,
        Kind::Hyperpolarizability,
        Kind::RamanSpectrum,
    ];
    for kind in request.targets().into_iter().filter(|k| *k != Kind::Scf) {
        let mut compare = |route: Route, suffix: &str| {
            let solution = route.solve(&request, kind).expect("no plan").unwrap();
            let Value::Property(p, _) = solution.value else { panic!("{kind:?} is no property") };
            for (name, v) in numbers(kind, &p) {
                v.iter().enumerate().for_each(|(i, v)| report.compare(case, &format!("{name}{suffix}_{i}"), *v));
            }
        };
        compare(Route::at(request.accuracy), "");
        if responses.contains(&kind) {
            compare(Route { force: &["hf.jk.df"], ..Route::at(Accuracy::Chemical) }, "_df");
        }
    }
}

#[test]
fn properties_match_pyscf_and_psi4() {
    let cases = crate::reference::load("prop");
    let mut report = Report::new("prop", &cases);
    cases.iter().for_each(|c| compare(c, &mut report));
    report.finish();
}
