//! Hartree-Fock against PySCF: energies, orbital energies, gradients and Hessians of every case of
//! `tests/scf/`, with exact integrals at spectroscopic accuracy and with density fitting at
//! chemical accuracy (the only accuracy that fits), properties suffixed `_df`.

use crate::planner::{Accuracy, Kind, Planner, Steering, Value};
use crate::reference::{Case, Report};

/// argo's values of a case, compared through `report`.
fn compare(case: &Case, report: &mut Report) {
    let request = case.request();
    let targets = request.targets().unwrap();
    let edges = crate::edges();
    for (accuracy, force, suffix) in
        [(Accuracy::Spectroscopic, vec![], ""), (Accuracy::Chemical, vec!["hf.jk.df".to_string()], "_df")]
    {
        let steering = Steering { force, ..Steering::default() };
        let planner = Planner::new(&edges, accuracy, u64::MAX, &steering).unwrap();
        let given = request.given().unwrap();
        let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
        let plan = planner.solve(&shapes, &targets).unwrap_or_else(|e| panic!("{}: {e}", case.name));
        let values = planner.execute(&plan, given).unwrap_or_else(|e| panic!("{}: {e}", case.name));
        for (kind, value) in values {
            match (kind, value) {
                (Kind::Scf, Value::Scf(r)) => {
                    report.compare(case, &format!("energy{suffix}"), r.energy);
                    if suffix.is_empty() {
                        report.compare(case, "nuclear_repulsion", r.enuc);
                        report.compare(case, "one_electron_energy", r.e_one);
                        report.compare(case, "homo", r.mo_energy[r.nocc - 1]);
                        report.compare(case, "lumo", r.mo_energy[r.nocc]);
                    }
                }
                (Kind::Gradient, Value::Gradient { gradient, .. }) => {
                    for (x, g) in gradient.iter().flatten().enumerate() {
                        report.compare(case, &format!("gradient{suffix}_{x}"), *g);
                    }
                }
                (Kind::Hessian, Value::Hessian { hessian, .. }) => {
                    for x in 0..hessian.nrows() {
                        for y in x..hessian.ncols() {
                            report.compare(case, &format!("hessian{suffix}_{x}_{y}"), hessian[(x, y)]);
                        }
                    }
                }
                (kind, _) => panic!("{}: unexpected {kind:?}", case.name),
            }
        }
    }
}

/// Every case whose name ends in `-<reference>`, against PySCF.
fn check(reference: &str) {
    let cases: Vec<Case> =
        crate::reference::load("scf").into_iter().filter(|c| c.name.ends_with(&format!("-{reference}"))).collect();
    assert!(!cases.is_empty(), "no {reference} cases");
    let mut report = Report::new(&format!("scf-{reference}"), &cases);
    for case in &cases {
        compare(case, &mut report);
    }
    report.finish();
}

#[test]
fn rhf_energies_and_derivatives_match_pyscf() {
    check("rhf");
}
