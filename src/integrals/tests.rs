//! Integral behaviour pinned by tests. Reference values from PySCF and Psi4: tests/integrals/.

use super::basis::{Basis, cart, cart_overlap, cart_to_sph};
use super::eri_s8::eri_s8;
use crate::input::request_of;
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
    let r = request_of("hf/sto-3g", "0 1", "H 0 0 0\nH 0 0 0.74");
    assert!(Basis::new(&r.molecule, "nonsense").unwrap_err().contains("unknown basis set"));
}

/// Overlap, core Hamiltonian and ERIs match PySCF and Psi4 in every case of tests/integrals/ (norms
/// are invariant to function order and sign conventions).
#[test]
fn integrals_match_the_reference_codes() {
    let cases = crate::reference::load("integrals");
    let mut report = crate::reference::Report::new("integrals", &cases);
    let edges = crate::edges(crate::input::Theory::HartreeFock);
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

/// Three light atoms at a low-symmetry geometry with a small hand-made basis reaching g functions,
/// with general contractions, two shells on one centre and primitives of mixed size: every
/// integral path (generated Obara–Saika, Rys, shared centres) in a system of 40 functions.
pub(super) fn tiny() -> (crate::input::Molecule, Basis) {
    let mol = crate::input::Molecule::new(
        vec!["H".into(), "He".into(), "Li".into()],
        vec![[0.1, -0.2, 0.3], [1.3, 0.4, -0.5], [-0.6, 1.1, 0.9]],
        0,
        1,
        "custom".into(),
    )
    .unwrap();
    let basis = tiny_on(&mol);
    (mol, basis)
}

/// The basis of [`tiny`] on the atoms of `mol` (three atoms).
pub(super) fn tiny_on(mol: &crate::input::Molecule) -> Basis {
    Basis::custom(
        mol,
        &[
            (0, 0, &[3.0, 0.8, 0.2], &[&[0.3, 0.6, 0.2], &[0.0, -0.5, 1.0]]),
            (0, 1, &[1.1, 0.35], &[&[0.5, 0.6]]),
            (0, 2, &[0.9], &[&[1.0]]),
            (1, 3, &[1.4, 0.5], &[&[0.4, 0.7]]),
            (1, 4, &[0.8], &[&[1.0]]),
            (2, 0, &[0.5], &[&[1.0]]),
            (2, 1, &[0.7], &[&[1.0]]),
            (2, 2, &[1.2, 0.4], &[&[0.6, 0.5], &[1.0, -0.7]]),
        ],
    )
}

/// Functions of `tiny()`: s 0–1 (two contractions), p 2–4, d 5–9 on H; f 10–16, g 17–25 on He;
/// s 26, p 27–29, d 30–39 (two contractions) on Li. Reference values from libcint 6 (PySCF 2.13.1,
/// `mol.intor`), which uses the same function order and signs: all 40² one-electron and 40⁴
/// two-electron integrals agree to 3e-13.
const LIBCINT_TOL: f64 = 1e-12;

fn close(name: &str, got: f64, want: f64) {
    assert!((got - want).abs() < LIBCINT_TOL, "{name}: argo {got:e}, libcint {want:e}");
}

/// (ij|kl) from the 8-fold packed tensor.
fn eri_at(eri: &[f64], i: usize, j: usize, k: usize, l: usize) -> f64 {
    let p = |i: usize, j: usize| if i >= j { i * (i + 1) / 2 + j } else { j * (j + 1) / 2 + i };
    eri[p(p(i, j), p(k, l))]
}

#[test]
fn overlap_matches_libcint() {
    let (_, basis) = tiny();
    let s = super::overlap(&basis);
    close("S(d,g)", s[(37, 25)], 0.01863538809542832);
    close("S(g,d)", s[(23, 31)], -0.07276397036693089);
    close("S(d,d)", s[(33, 9)], 0.16978493314005472);
}

#[test]
fn core_hamiltonian_matches_libcint() {
    let (mol, basis) = tiny();
    let h = super::hcore(&mol, &basis);
    close("H(p,f)", h[(2, 12)], 0.06818420375106449);
    close("H(f,d)", h[(11, 34)], 0.23313155165133936);
    close("H(d,s)", h[(36, 0)], -0.026392441052653953);
}

/// Classes of s, p and d shells: the generated Obara–Saika recurrences.
#[test]
fn eri_up_to_d_matches_libcint() {
    let (_, basis) = tiny();
    let eri = eri_s8(&basis);
    close("(pd|dp)", eri_at(&eri, 3, 7, 38, 27), 0.020902282381679165);
    close("(dd|ss)", eri_at(&eri, 38, 8, 0, 26), -0.02053280091208328);
    close("(dd|ps)", eri_at(&eri, 8, 9, 28, 1), 0.0038327831641566668);
}

/// Classes with f and g shells: Rys quadrature, up to 9 roots.
#[test]
fn eri_with_f_and_g_matches_libcint() {
    let (_, basis) = tiny();
    let eri = eri_s8(&basis);
    close("(dg|gf)", eri_at(&eri, 30, 21, 19, 12), -0.002384677734490274);
    close("(dp|fd)", eri_at(&eri, 36, 4, 16, 38), 0.002816501498993587);
    close("(ps|pg)", eri_at(&eri, 4, 26, 29, 17), 0.005502649780823639);
    close("(gg|dg)", eri_at(&eri, 23, 23, 33, 17), -0.003262138931652521);
    close("(dg|dg)", eri_at(&eri, 9, 17, 6, 20), 0.005024910852243673);
}

/// `tiny` with Cartesian functions, and the matrix T (spherical × Cartesian functions) that turns
/// them into the spherical functions of `tiny`.
fn tiny_cartesian() -> (crate::input::Molecule, Basis, Basis, faer::Mat<f64>) {
    let (mol, sph) = tiny();
    let mut cart = sph.clone();
    let mut start = 0;
    for sh in &mut cart.shells {
        sh.pure = false;
        sh.start = start;
        start += sh.nfunc();
    }
    cart.nbf = start;
    let mut t = faer::Mat::zeros(sph.nbf, cart.nbf);
    for (s, c) in sph.shells.iter().zip(&cart.shells) {
        let rows = cart_to_sph(s.l);
        for k in 0..s.nctr {
            for (m, row) in rows.iter().enumerate() {
                for (x, &w) in row.iter().enumerate() {
                    t[(s.start + k * s.ncomp() + m, c.start + k * c.ncomp() + x)] = w;
                }
            }
        }
    }
    (mol, sph, cart, t)
}

#[test]
fn cartesian_functions_are_all_components_of_the_spherical_ones() {
    let (mol, sph, cart, t) = tiny_cartesian();
    assert!(cart.nbf > sph.nbf);
    let close = |a: &faer::Mat<f64>, b: &faer::Mat<f64>| {
        let mut d = 0.0f64;
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                d = d.max((a[(i, j)] - b[(i, j)]).abs());
            }
        }
        d
    };
    let s = super::overlap(&sph);
    assert!(close(&s, &(&t * super::overlap(&cart) * t.transpose())) < 1e-12);
    let h = super::hcore(&mol, &sph);
    assert!(close(&h, &(&t * super::hcore(&mol, &cart) * t.transpose())) < 1e-11);
    // ERIs: (ij|kl) over spherical functions = Σ T T T T (ab|cd) over Cartesian ones, compared on
    // the norm and on a contraction with a random-looking density.
    let (n, nc) = (sph.nbf, cart.nbf);
    let full = |basis: &Basis| {
        let n = basis.nbf;
        let packed = eri_s8(basis);
        let p = |i: usize, j: usize| if i >= j { i * (i + 1) / 2 + j } else { j * (j + 1) / 2 + i };
        let mut g = vec![0.0; n * n * n * n];
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    for l in 0..n {
                        g[((i * n + j) * n + k) * n + l] = packed[p(p(i, j), p(k, l))];
                    }
                }
            }
        }
        g
    };
    let (gs, gc) = (full(&sph), full(&cart));
    // J[ij] = Σ_kl (ij|kl) D_kl for D = T^T P T (Cartesian) and P (spherical) must agree after T.
    let p = faer::Mat::from_fn(n, n, |i, j| ((i * 7 + j * 7) % 11) as f64 / 11.0 - 0.4);
    let pc = t.transpose() * &p * &t;
    let js = faer::Mat::from_fn(n, n, |i, j| {
        (0..n)
            .flat_map(|k| (0..n).map(move |l| (k, l)))
            .map(|(k, l)| gs[((i * n + j) * n + k) * n + l] * p[(k, l)])
            .sum::<f64>()
    });
    let jc = faer::Mat::from_fn(nc, nc, |i, j| {
        (0..nc)
            .flat_map(|k| (0..nc).map(move |l| (k, l)))
            .map(|(k, l)| gc[((i * nc + j) * nc + k) * nc + l] * pc[(k, l)])
            .sum::<f64>()
    });
    assert!(close(&js, &(&t * jc * t.transpose())) < 1e-10);
}

/// The grids follow the basis: the widest function on an atom, or on one within its range, sets how
/// far the atom's grid extends; atoms far away are not affected.
#[test]
fn grid_reach_follows_the_exponents_of_the_basis() {
    let xyz = vec![[0.0; 3], [0.0, 0.0, 2.0], [0.0, 0.0, 200.0]];
    let mol = crate::input::Molecule::new(vec!["H".into(); 3], xyz, 1, 1, "sto-3g".into()).unwrap();
    let one: &[&[f64]] = &[&[1.0]];
    let reach =
        Basis::custom(&mol, &[(0, 0, &[0.01], one), (0, 0, &[1.0], one), (1, 0, &[1.0], one), (2, 0, &[1.0], one)])
            .reach();
    assert!((reach[0] - 20.0).abs() < 1e-12 && reach[1] == reach[0], "{reach:?}");
    assert!((reach[2] - 2.0).abs() < 1e-12, "{reach:?}");
}

/// The tabulated sums over significant pairs are those of a loop over all primitive pairs.
#[test]
fn pair_sums_are_those_of_all_primitive_pairs() {
    use super::recur::ncart;
    let text = std::fs::read_to_string("tests/perf/peptides/gly4-cc-pvdz-energy/argo.toml").unwrap();
    let mol = crate::input::parse(&text).unwrap().molecule;
    for name in ["cc-pvdz", "def2-tzvpp", "6-31g*:cart", super::basis::JKFIT] {
        let basis = Basis::new(&mol, name).unwrap();
        let (mut work, mut functions, mut hermite, mut all) = (0.0, 0.0, 0.0, 0.0);
        for (ia, a) in basis.shells.iter().enumerate() {
            for b in &basis.shells[..=ia] {
                let r2: f64 = (0..3).map(|k| (a.center[k] - b.center[k]).powi(2)).sum();
                let exponents = (0..a.nprim())
                    .flat_map(|i| (0..b.nprim()).map(move |j| (i, j)))
                    .map(|(i, j)| a.exps[i] * b.exps[j] / (a.exps[i] + b.exps[j]) * r2 - (a.cmax(i) * b.cmax(j)).ln());
                let exponents: Vec<f64> = exponents.collect();
                let n = exponents.iter().filter(|&&e| e < 23.0).count();
                work += (n * ncart(a.l) * ncart(b.l)) as f64;
                functions += if n > 0 { (a.nfunc() * b.nfunc()) as f64 } else { 0.0 };
                let kept = exponents.iter().filter(|&&e| e <= super::recur::PAIR_CUTOFF).count();
                hermite += kept as f64 * (super::recur::ncum(a.l + b.l + 1) as f64).powf(0.6);
                all += (exponents.len() * ncart(a.l) * ncart(b.l)) as f64;
            }
        }
        let sums = basis.pair_sums();
        for (sum, loops) in
            [(sums.work, work), (sums.functions, functions), (sums.hermite, hermite), (basis.pair_work(), all)]
        {
            assert!((sum / loops - 1.0).abs() < 1e-9, "{name}: {sum} {loops}");
        }
    }
}
