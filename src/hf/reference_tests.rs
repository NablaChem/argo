//! Hartree-Fock against PySCF: energies, orbital energies, gradients and Hessians of every case of
//! `tests/scf/`, with exact integrals at spectroscopic accuracy and with density fitting at
//! chemical accuracy (the only accuracy that fits), properties suffixed `_df`. Every gradient and Hessian
//! route of the planner's edge list is forced in turn, on one SCF solution per energy model; those of the
//! seminumerical energy are compared with exact integrals, within the error of the grid.

use std::collections::BTreeSet;

use super::routes::{Route, routes_to, unused};
use crate::planner::{Accuracy, Kind, Model, Value};
use crate::reference::{Case, Report};

/// Largest errors of the seminumerical derivatives (grid and fitting) against exact ones, relative to the
/// tolerances of those: 1.5e-4 for gradients, 1e-3 for Hessians (atomic units, absolute). Up to 1.4e-4 and 9e-4
/// are the model's own; that they are the derivatives of its energy is tested in `deriv_tests.rs`.
fn seminumerical_scale(kind: Kind) -> f64 {
    if kind == Kind::Gradient { 1.5e3 } else { 1e3 }
}

/// argo's values of a case, compared through `report`; `used` collects the derivative routes that applied.
fn compare(case: &Case, report: &mut Report, used: &mut BTreeSet<&'static str>) {
    let request = case.request();
    let targets = request.targets();
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    for (model, accuracy, force, suffix) in [
        (Model::HF_EXACT, Accuracy::Spectroscopic, &[][..], ""),
        (Model::HF_FITTED, Accuracy::Chemical, &["hf.jk.df"][..], "_df"),
        (Model::HF_SEMINUMERICAL, Accuracy::Chemical, &["hf.jk.snk"][..], ""),
    ] {
        // The SCF, planned with the derivatives: a seminumerical one needs the grid of its derivatives.
        let route = Route { force, ..Route::at(accuracy) };
        let (ids, mut values) = route
            .solve_with(&request, &targets, Vec::new())
            .unwrap_or_else(|| panic!("{}: no plan for {model:?}", case.name))
            .unwrap_or_else(|e| panic!("{}: {e}", case.name));
        let scf = values.iter().position(|(k, _)| *k == Kind::Scf).expect("an SCF solution");
        let Value::Scf(scf) = values.remove(scf).1 else { unreachable!() };
        assert_eq!(scf.model, model, "{}", case.name);
        if model != Model::HF_SEMINUMERICAL {
            compare_scf(case, report, &scf, suffix);
        }
        let mut compare_derivative = |id: &'static str, kind: Kind, value: Value| {
            assert_eq!(value.model(), Some(model), "{}: {id}", case.name);
            used.insert(id);
            report.by(Some(id));
            let scale = if model == Model::HF_SEMINUMERICAL { seminumerical_scale(kind) } else { 1.0 };
            compare_derivatives(case, report, value, suffix, scale);
            report.by(None);
        };
        // What that plan chose, and every other route on the same solution.
        for edge in edges.iter().filter(|e| [Kind::Gradient, Kind::Hessian].contains(&e.output())) {
            let (id, kind) = (edge.id(), edge.output());
            if !targets.contains(&kind) {
                continue;
            }
            if ids.contains(&id)
                && let Some(i) = values.iter().position(|(k, _)| *k == kind)
            {
                compare_derivative(id, kind, values.remove(i).1);
                continue;
            }
            let route = Route { force: &[id], ..Route::at(accuracy) };
            match route.solve_with(&request, &[kind], vec![(Kind::Scf, Value::Scf(scf.clone()))]) {
                // (Another energy model, or not for this reference.)
                None => println!("SKIP {} {model:?}: {id} does not apply", case.name),
                Some(Ok((_, mut out))) => compare_derivative(id, kind, out.remove(0).1),
                Some(Err(e)) => panic!("{}: {id}: {e}", case.name),
            }
        }
    }
}

/// Energies of an SCF solution (exact integrals: orbital energies and more).
fn compare_scf(case: &Case, report: &mut Report, r: &super::ScfResult, suffix: &str) {
    report.compare(case, &format!("energy{suffix}"), r.energy);
    if suffix.is_empty() {
        report.compare(case, "nuclear_repulsion", r.enuc);
        report.compare(case, "one_electron_energy", r.e_one);
        match &r.beta {
            // UHF: frontier orbitals of each spin.
            Some((eb, _)) => {
                // (One electron: PySCF gives orbital energies of the core
                // Hamiltonian, not compared.) The spins of a singlet are
                // interchangeable: the one with the lower HOMO is reported as α.
                let mut spins = [(&r.mo_energy, r.nalpha), (eb, r.nbeta)];
                let n = r.nalpha;
                if r.nalpha == r.nbeta && n > 0 && eb[n - 1] < r.mo_energy[n - 1] {
                    spins.swap(0, 1);
                }
                for ((e, n), spin) in spins.into_iter().zip(["alpha", "beta"]) {
                    if r.nalpha + r.nbeta > 1 {
                        if n > 0 {
                            report.compare(case, &format!("homo_{spin}"), e[n - 1]);
                        }
                        report.compare(case, &format!("lumo_{spin}"), e[n]);
                    }
                }
                report.compare(case, "s2", r.s2);
            }
            // ROHF orders its orbitals closed, open, virtual, each by energy.
            None if r.nalpha + r.nbeta > 1 => {
                let homo = r.mo_energy[..r.nocc].iter().fold(f64::MIN, |a, &b| a.max(b));
                report.compare(case, "homo", homo);
                report.compare(case, "lumo", r.mo_energy[r.nocc]);
            }
            // One electron: PySCF gives orbital energies of the core Hamiltonian.
            None => {}
        }
    }
}

/// The elements of a gradient or Hessian, with `scale` times their tolerance.
fn compare_derivatives(case: &Case, report: &mut Report, value: Value, suffix: &str, scale: f64) {
    match value {
        Value::Gradient { gradient, .. } => {
            for (x, g) in gradient.iter().flatten().enumerate() {
                report.compare_scaled(case, &format!("gradient{suffix}_{x}"), *g, scale);
            }
        }
        Value::Hessian { hessian, .. } => {
            for x in 0..hessian.nrows() {
                for y in x..hessian.ncols() {
                    report.compare_scaled(case, &format!("hessian{suffix}_{x}_{y}"), hessian[(x, y)], scale);
                }
            }
        }
        _ => panic!("{}: not a derivative", case.name),
    }
}

/// Every case whose name ends in `-<reference>`, against PySCF.
fn check(reference: &str) {
    let cases: Vec<Case> =
        crate::reference::load("scf").into_iter().filter(|c| c.name.ends_with(&format!("-{reference}"))).collect();
    assert!(!cases.is_empty(), "no {reference} cases");
    let mut report = Report::new(&format!("scf-{reference}"), &cases);
    let mut used = BTreeSet::new();
    for case in &cases {
        compare(case, &mut report, &mut used);
        println!("DONE {}", case.name);
    }
    // (They need the matrix of the orbital Hessian: closed shells only.)
    let except: &[&str] = if reference == "rhf" { &[] } else { &["hf.hess.exact", "hf.hess.df"] };
    unused(&routes_to(&[Kind::Gradient, Kind::Hessian]), &used, except).into_iter().for_each(|u| report.fail(u));
    report.finish();
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn rhf_energies_and_derivatives_match_pyscf() {
    check("rhf");
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn uhf_energies_and_derivatives_match_pyscf() {
    check("uhf");
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn rohf_energies_and_derivatives_match_pyscf() {
    check("rohf");
}
