//! Integral behaviour pinned by tests. Reference values from PySCF and Psi4: tests/integrals/.

use super::basis::{Basis, cart, cart_overlap, cart_to_sph};
use super::eri_s8::eri_s8;
use crate::input::parse;
use crate::planner::{Accuracy, Kind, Planner, Steering};

fn frobenius(m: &faer::Mat<f64>) -> f64 {
    let mut s = 0.0;
    for j in 0..m.ncols() {
        for i in 0..m.nrows() {
            s += m[(i, j)] * m[(i, j)];
        }
    }
    s.sqrt()
}

/// Frobenius norm of the full ERI tensor from its packed unique values.
fn eri_norm(n: usize, eri: &[f64]) -> f64 {
    let p = |i: usize, j: usize| i * (i + 1) / 2 + j;
    let mut s = 0.0;
    for i in 0..n {
        for j in 0..=i {
            for k in 0..n {
                for l in 0..=k {
                    if p(k, l) > p(i, j) {
                        continue;
                    }
                    let w = (if i != j { 2.0 } else { 1.0 })
                        * (if k != l { 2.0 } else { 1.0 })
                        * (if p(i, j) != p(k, l) { 2.0 } else { 1.0 });
                    s += w * eri[p(p(i, j), p(k, l))].powi(2);
                }
            }
        }
    }
    s.sqrt()
}

#[test]
fn spherical_functions_are_harmonic_and_orthonormal() {
    for l in 0..=4 {
        let comps = cart(l);
        let rows = cart_to_sph(l);
        assert_eq!(rows.len(), 2 * l + 1);
        for (a, ra) in rows.iter().enumerate() {
            // ∇² of Σ c x^i y^j z^k must vanish.
            let mut lap = std::collections::HashMap::new();
            for (c, e) in ra.iter().zip(&comps) {
                for k in 0..3 {
                    if e[k] >= 2 {
                        let mut d = *e;
                        d[k] -= 2;
                        *lap.entry(d).or_insert(0.0) += c * (e[k] * (e[k] - 1)) as f64;
                    }
                }
            }
            assert!(lap.values().all(|v: &f64| v.abs() < 1e-12), "l={l} m={a} not harmonic");
            for (b, rb) in rows.iter().enumerate() {
                let mut s = 0.0;
                for i in 0..comps.len() {
                    for j in 0..comps.len() {
                        s += ra[i] * rb[j] * cart_overlap(comps[i], comps[j], l);
                    }
                }
                let want = if a == b { 1.0 } else { 0.0 };
                assert!((s - want).abs() < 1e-12, "l={l}: <{a}|{b}> = {s}");
            }
        }
    }
}

#[test]
fn unknown_basis_is_an_error() {
    let r = parse("hf/nonsense\n0 1\nH 0 0 0\nH 0 0 0.74\n").unwrap();
    assert!(Basis::new(&r.molecule, &r.basis).unwrap_err().contains("unknown basis set"));
}

/// Overlap, core Hamiltonian and ERIs match PySCF and Psi4 in every case of tests/integrals/ (norms
/// are invariant to function order and sign conventions).
#[test]
fn integrals_match_the_reference_codes() {
    let cases = crate::reference::load("integrals");
    let mut report = crate::reference::Report::new("integrals", &cases);
    let edges = crate::edges();
    let planner = Planner::new(&edges, Accuracy::Chemical, u64::MAX, &Steering::default()).unwrap();
    for case in &cases {
        let request = case.request();
        let given = request.given().unwrap();
        let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
        let plan = planner.solve(&shapes, &[Kind::Overlap, Kind::Hcore]).unwrap();
        let basis = Basis::new(&request.molecule, &request.basis).unwrap();
        let out = planner.execute(&plan, given).unwrap();
        report.compare(case, "nbf", basis.nbf as f64);
        report.compare(case, "overlap_norm", frobenius(out[0].1.mat()));
        report.compare(case, "hcore_norm", frobenius(out[1].1.mat()));
        report.compare(case, "eri_norm", eri_norm(basis.nbf, &eri_s8(&basis)));
    }
    report.finish();
}
