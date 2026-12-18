//! Coupled-perturbed RHF for nuclear displacements, and the response part of the Hessian.
//!
//! For every coordinate x the orbital response U^x (C^x = C U^x) has U_ij = −½ S^x_ij on the
//! occupied block, and the virtual-occupied block solves A U = −(h^x − S^x ε_i + v[U_oo]) with the
//! orbital Hessian A_ai,bj = (ε_a − ε_i) δ + 4(ai|bj) − (ab|ij) − (aj|bi). A is the same for all
//! coordinates and positive definite for a stable RHF solution: it is factorized once (Cholesky)
//! and every right-hand side is solved exactly, so the response has no convergence threshold.
//! The Hessian follows as in Pople, Krishnan, Schlegel, Binkley, IJQC S13, 225 (1979); the
//! expressions match PySCF's `hessian/rhf.py`.

use faer::linalg::matmul::matmul;
use faer::linalg::triangular_solve::{solve_lower_triangular_in_place, solve_upper_triangular_in_place};
use faer::{Accum, Mat, Side};

use super::mo_ints::MoInts;

/// Cᵀ M C_occ (nmo × nocc) for every matrix M.
pub fn to_mo(c: &Mat<f64>, nocc: usize, ms: &[Mat<f64>]) -> Vec<Mat<f64>> {
    let par = faer::get_global_parallelism();
    let co = c.subcols(0, nocc);
    ms.iter()
        .map(|m| {
            let mut t = Mat::<f64>::zeros(c.nrows(), nocc);
            matmul(t.as_mut(), Accum::Replace, m, co, 1.0, par);
            let mut r = Mat::<f64>::zeros(c.ncols(), nocc);
            matmul(r.as_mut(), Accum::Replace, c.transpose(), &t, 1.0, par);
            r
        })
        .collect()
}

/// The response part of the Hessian (3N × 3N) from the skeleton derivatives of the Fock matrix
/// in the MO basis `h1mo` (nmo × nocc; one- and two-electron, at fixed orbitals) and of the
/// overlap `s1ao`, for every coordinate.
pub fn hessian_response(
    c: &Mat<f64>,
    eps: &[f64],
    nocc: usize,
    h1mo: &[Mat<f64>],
    s1ao: &[Mat<f64>],
    ints: &MoInts,
) -> Result<Mat<f64>, String> {
    let par = faer::get_global_parallelism();
    let nmo = c.ncols();
    let nvir = nmo - nocc;
    let nx = h1mo.len();
    let (nov, npo, noo) = (nvir * nocc, nmo * nocc, nocc * nocc);
    let w = &ints.w;
    // A' over all rows p·nocc + k and columns (b, j): 4 (pk|bj) − (pb|kj) − (pj|bk).
    let amat = Mat::from_fn(npo, nov, |row, col| {
        let (p, k) = (row / nocc, row % nocc);
        let (b, j) = (nocc + col / nocc, col % nocc);
        let pb_kj = if p >= nocc {
            ints.v[((p - nocc) * nvir + (b - nocc), k * nocc + j)]
        } else {
            w[(b * nocc + p, k * nocc + j)]
        };
        4.0 * w[(p * nocc + k, b * nocc + j)] - pb_kj - w[(p * nocc + j, b * nocc + k)]
    });
    // B over all rows p·nocc + k and columns (l, m): −2 (pk|lm) + (pl|km).
    let boo = Mat::from_fn(npo, noo, |row, col| {
        let (p, k) = (row / nocc, row % nocc);
        let (l, m) = (col / nocc, col % nocc);
        -2.0 * w[(p * nocc + k, l * nocc + m)] + w[(p * nocc + l, k * nocc + m)]
    });
    let s1mo = to_mo(c, nocc, s1ao);
    let s1oo = Mat::from_fn(noo, nx, |r, x| s1mo[x][(r / nocc, r % nocc)]);
    // v[U_oo] for every coordinate (all rows), then the right-hand sides.
    let mut voo = Mat::<f64>::zeros(npo, nx);
    matmul(voo.as_mut(), Accum::Replace, &boo, &s1oo, 1.0, par);
    let mut rhs = Mat::from_fn(nov, nx, |r, x| {
        let (a, i) = (nocc + r / nocc, r % nocc);
        -(h1mo[x][(a, i)] - s1mo[x][(a, i)] * eps[i] + voo[(a * nocc + i, x)])
    });
    // A = A'_vo + diag(ε_a − ε_i): Cholesky, then both triangular solves for all coordinates.
    let a = Mat::from_fn(nov, nov, |r, s| {
        let diag = if r == s { eps[nocc + r / nocc] - eps[r % nocc] } else { 0.0 };
        amat[(nocc * nocc + r, s)] + diag
    });
    let llt = a
        .llt(Side::Lower)
        .map_err(|_| "orbital Hessian not positive definite: the RHF solution is unstable".to_string())?;
    let l = llt.L();
    solve_lower_triangular_in_place(l, rhs.as_mut(), par);
    solve_upper_triangular_in_place(l.transpose(), rhs.as_mut(), par);
    let uvo = rhs;
    // v[U] over all rows; e1^x_ki = h1_ki + v_ki − ½ S_ki (ε_k + ε_i) on the occupied block.
    let mut v = voo;
    matmul(v.as_mut(), Accum::Add, &amat, &uvo, 1.0, par);
    // U^x over all rows p·nocc + i.
    let u = Mat::from_fn(npo, nx, |r, x| {
        let (p, i) = (r / nocc, r % nocc);
        if p < nocc { -0.5 * s1mo[x][(p, i)] } else { uvo[((p - nocc) * nocc + i, x)] }
    });
    let e1 = Mat::from_fn(noo, nx, |r, x| {
        let (k, i) = (r / nocc, r % nocc);
        h1mo[x][(k, i)] + v[(r, x)] - 0.5 * s1mo[x][(k, i)] * (eps[k] + eps[i])
    });
    // H_xy = 4 Σ h1mo^x U^y − 4 Σ s1mo^x ε_i U^y − 2 Σ s1oo^x e1^y.
    let hm = Mat::from_fn(npo, nx, |r, x| {
        4.0 * (h1mo[x][(r / nocc, r % nocc)] - s1mo[x][(r / nocc, r % nocc)] * eps[r % nocc])
    });
    let mut h = Mat::<f64>::zeros(nx, nx);
    matmul(h.as_mut(), Accum::Replace, hm.transpose(), &u, 1.0, par);
    matmul(h.as_mut(), Accum::Add, s1oo.transpose(), &e1, -2.0, par);
    Ok(Mat::from_fn(nx, nx, |x, y| 0.5 * (h[(x, y)] + h[(y, x)])))
}

/// The response part of the Hessian, as [`hessian_response`], with the orbital response solved
/// iteratively instead of through the orbital Hessian matrix: memory grows with the number of
/// coordinates times nmo·nocc, not with (nvir·nocc)².
///
/// `vresp` applies the two-electron response to orbital responses U (nmo × nocc each):
/// v[U] = Cᵀ (2J − K)[D¹] C_occ with D¹ = C U C_occᵀ + C_occ Uᵀ Cᵀ. The virtual–occupied block
/// is solved by preconditioned conjugate gradients (the orbital Hessian is positive definite for a
/// stable RHF solution), all coordinates together, until the largest residual is below `tol`.
/// The Hessian is taken in its stationary form, so its error is quadratic in the residual: `tol`
/// may be the square root of the accuracy wanted. Returns the Hessian part and the number of
/// `vresp` calls.
pub fn hessian_response_iterative(
    c: &Mat<f64>,
    eps: &[f64],
    nocc: usize,
    h1mo: &[Mat<f64>],
    s1mo: &[Mat<f64>],
    tol: f64,
    mut vresp: impl FnMut(&[Mat<f64>]) -> Result<Vec<Mat<f64>>, String>,
) -> Result<(Mat<f64>, usize), String> {
    let nmo = c.ncols();
    let nx = h1mo.len();
    let de = |a: usize, i: usize| eps[a] - eps[i];
    let vo = |m: &Mat<f64>| Mat::from_fn(nmo, nocc, |p, i| if p >= nocc { m[(p, i)] } else { 0.0 });
    let dot = |a: &Mat<f64>, b: &Mat<f64>| -> f64 {
        let mut s = 0.0;
        for i in 0..nocc {
            for p in nocc..nmo {
                s += a[(p, i)] * b[(p, i)];
            }
        }
        s
    };
    let precondition = |r: &Mat<f64>| Mat::from_fn(nmo, nocc, |p, i| if p >= nocc { r[(p, i)] / de(p, i) } else { 0.0 });
    let max_vo = |m: &Mat<f64>| (nocc..nmo).flat_map(|p| (0..nocc).map(move |i| (p, i))).map(|(p, i)| m[(p, i)].abs()).fold(0.0, f64::max);
    let mut calls = 0;
    // U_oo = −½ S_oo, and its response.
    let u0: Vec<Mat<f64>> = s1mo.iter().map(|s| Mat::from_fn(nmo, nocc, |p, i| if p < nocc { -0.5 * s[(p, i)] } else { 0.0 })).collect();
    let v0 = vresp(&u0)?;
    calls += 1;
    let rhs: Vec<Mat<f64>> = (0..nx)
        .map(|x| Mat::from_fn(nmo, nocc, |p, i| if p >= nocc { -(h1mo[x][(p, i)] - s1mo[x][(p, i)] * eps[i] + v0[x][(p, i)]) } else { 0.0 }))
        .collect();
    let apply = |v: &Mat<f64>, u: &Mat<f64>| Mat::from_fn(nmo, nocc, |p, i| if p >= nocc { de(p, i) * u[(p, i)] + v[(p, i)] } else { 0.0 });
    // Start from the uncoupled solution.
    let mut u: Vec<Mat<f64>> = rhs.iter().map(|r| precondition(r)).collect();
    let mut vu = vresp(&u)?; // v[u], all rows
    calls += 1;
    let mut r: Vec<Mat<f64>> = (0..nx).map(|x| &rhs[x] - apply(&vu[x], &u[x])).collect();
    let mut z: Vec<Mat<f64>> = r.iter().map(|r| precondition(r)).collect();
    let mut p = z.clone();
    let mut rz: Vec<f64> = (0..nx).map(|x| dot(&r[x], &z[x])).collect();
    let mut active: Vec<usize> = (0..nx).filter(|&x| max_vo(&r[x]) >= tol).collect();
    let mut iterations = 0;
    while !active.is_empty() {
        iterations += 1;
        if iterations > 100 {
            return Err("coupled-perturbed equations did not converge in 100 iterations".to_string());
        }
        let ps: Vec<Mat<f64>> = active.iter().map(|&x| p[x].clone()).collect();
        let vp = vresp(&ps)?;
        calls += 1;
        for (k, &x) in active.iter().enumerate() {
            let ap = apply(&vp[k], &p[x]);
            let alpha = rz[x] / dot(&p[x], &ap);
            u[x] += &p[x] * faer::Scale(alpha);
            vu[x] += &vp[k] * faer::Scale(alpha);
            r[x] -= &ap * faer::Scale(alpha);
            z[x] = precondition(&r[x]);
            let rz_new = dot(&r[x], &z[x]);
            p[x] = &z[x] + &p[x] * faer::Scale(rz_new / rz[x]);
            rz[x] = rz_new;
        }
        active.retain(|&x| max_vo(&r[x]) >= tol);
    }
    // Full U and its response; e1^x_ki = h1_ki + v_ki − ½ S_ki (ε_k + ε_i) on the occupied block.
    let mut h = Mat::<f64>::zeros(nx, nx);
    let full_u: Vec<Mat<f64>> = (0..nx).map(|x| &u0[x] + vo(&u[x])).collect();
    let v: Vec<Mat<f64>> = (0..nx).map(|x| &v0[x] + &vu[x]).collect();
    // H_xy = 4 Σ (h1mo^x − s1mo^x ε_i) U^y − 2 Σ s1oo^x e1^y.
    let hm: Vec<Mat<f64>> = (0..nx).map(|x| Mat::from_fn(nmo, nocc, |p, i| 4.0 * (h1mo[x][(p, i)] - s1mo[x][(p, i)] * eps[i]))).collect();
    let e1: Vec<Mat<f64>> = (0..nx)
        .map(|y| Mat::from_fn(nocc, nocc, |k, i| h1mo[y][(k, i)] + v[y][(k, i)] - 0.5 * s1mo[y][(k, i)] * (eps[k] + eps[i])))
        .collect();
    for x in 0..nx {
        for y in 0..nx {
            let mut s = 0.0;
            for i in 0..nocc {
                for q in 0..nmo {
                    s += hm[x][(q, i)] * full_u[y][(q, i)];
                }
                for k in 0..nocc {
                    s -= 2.0 * s1mo[x][(k, i)] * e1[y][(k, i)];
                }
            }
            h[(x, y)] = s;
        }
    }
    // The above is linear in the error of u. Adding −4 u^x · r^y, with r the residual, makes it
    // the stationary (Hylleraas) form: its error is quadratic in the residual.
    for x in 0..nx {
        for y in 0..nx {
            h[(x, y)] -= 4.0 * dot(&u[x], &r[y]);
        }
    }
    Ok((Mat::from_fn(nx, nx, |x, y| 0.5 * (h[(x, y)] + h[(y, x)])), calls))
}
