//! Properties against PySCF and Psi4: every case of `tests/prop/`, by the planner's choice at spectroscopic
//! accuracy, and the responses also with density fitting (suffix `_df`).

use super::Property;
use crate::hf::Route;
use crate::planner::{Kind, Value};
use crate::reference::{Case, Report};

/// The numbers of a property with the names the reference files give them.
fn numbers(kind: Kind, value: &Property) -> Vec<(&'static str, Vec<f64>)> {
    match (kind, value) {
        (Kind::Dipole, Property::Dipole { value: d, .. }) => vec![("dipole", d.to_vec())],
        (Kind::Quadrupole, Property::Quadrupole { value: q, .. }) => vec![("quadrupole", q.concat())],
        (Kind::MullikenCharges, Property::Charges(q)) => vec![("mulliken", q.clone())],
        (Kind::MayerBondOrders | Kind::WibergBondOrders, Property::BondOrders(b)) => {
            let pairs = (0..b.nrows()).flat_map(|i| (0..i).map(move |j| b[(i, j)])).collect();
            vec![(if kind == Kind::MayerBondOrders { "mayer" } else { "wiberg" }, pairs)]
        }
        _ => panic!("{kind:?}: {value:?}"),
    }
}

fn compare(case: &Case, report: &mut Report) {
    let request = case.request();
    for kind in request.targets().into_iter().filter(|k| *k != Kind::Scf) {
        let solution = Route::at(request.accuracy).solve(&request, kind).expect("no plan").unwrap();
        let Value::Property(p, _) = solution.value else { panic!("{kind:?} is no property") };
        for (name, v) in numbers(kind, &p) {
            v.iter().enumerate().for_each(|(i, v)| report.compare(case, &format!("{name}_{i}"), *v));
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
