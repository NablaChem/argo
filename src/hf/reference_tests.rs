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
