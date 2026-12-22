//! Coupled-perturbed RHF for nuclear displacements, and the response part of the Hessian.
//!
//! For every coordinate x the orbital response U^x (C^x = C U^x) has U_ij = −½ S^x_ij on the
//! occupied block, and the virtual-occupied block solves A U = −(h^x − S^x ε_i + v[U_oo]) with the
//! orbital Hessian A_ai,bj = (ε_a − ε_i) δ + 4(ai|bj) − (ab|ij) − (aj|bi). A is the same for all
//! coordinates and positive definite for a stable RHF solution: it is factorized once (Cholesky)
//! and every right-hand side is solved exactly, so the response has no convergence threshold
//! (soft solutions, with zero modes, from its eigenvectors instead).
//! The Hessian follows as in Pople, Krishnan, Schlegel, Binkley, IJQC S13, 225 (1979); the
//! expressions match PySCF's `hessian/rhf.py`.

use faer::linalg::matmul::matmul;
use faer::linalg::triangular_solve::{solve_lower_triangular_in_place, solve_upper_triangular_in_place};
use faer::{Accum, Mat, MatRef};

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

/// The matrices of the direct response, over MO indices p (all), a, b (virtual), i, j, k, l, m
/// (occupied), rows and columns as pairs p·nocc + k (virtual pairs counted from the first virtual).
pub struct ResponseMatrices {
    /// A = A'_vo,vo + diag(ε_a − ε_i), A'_pk,bj = 4 (pk|bj) − (pb|kj) − (pj|bk): nov × nov.
    pub a: Mat<f64>,
    /// A' on the occupied rows: noo × nov.
    pub aoo: Mat<f64>,
    /// B_pk,lm = −2 (pk|lm) + (pl|km): npo × noo (the response to U_oo).
    pub boo: Mat<f64>,
}

/// [`ResponseMatrices`] from MO integrals.
pub fn matrices_from_ints(ints: &MoInts, eps: &[f64], nocc: usize) -> ResponseMatrices {
    let w = &ints.w;
    let npo = w.nrows();
    let nmo = npo / nocc;
    let nvir = nmo - nocc;
    let (nov, noo) = (nvir * nocc, nocc * nocc);
    let aprime = |p: usize, k: usize, b: usize, j: usize| {
        let pb_kj = if p >= nocc {
            ints.v[((p - nocc) * nvir + (b - nocc), k * nocc + j)]
        } else {
            w[(b * nocc + p, k * nocc + j)]
        };
        4.0 * w[(p * nocc + k, b * nocc + j)] - pb_kj - w[(p * nocc + j, b * nocc + k)]
    };
    let a = Mat::from_fn(nov, nov, |r, s| {
        let (a, i, b, j) = (nocc + r / nocc, r % nocc, nocc + s / nocc, s % nocc);
        aprime(a, i, b, j) + if r == s { eps[a] - eps[i] } else { 0.0 }
    });
    let aoo = Mat::from_fn(noo, nov, |r, s| aprime(r / nocc, r % nocc, nocc + s / nocc, s % nocc));
    let boo = Mat::from_fn(npo, noo, |row, col| {
        let (p, k, l, m) = (row / nocc, row % nocc, col / nocc, col % nocc);
        -2.0 * w[(p * nocc + k, l * nocc + m)] + w[(p * nocc + l, k * nocc + m)]
    });
    ResponseMatrices { a, aoo, boo }
}

/// [`ResponseMatrices`] straight from fitted three-index integrals `bpo` (naux × nmo·nocc, column
/// p·nocc + q) and `bvv` (naux × nvir², column a·nvir + b), without the MO integrals over all
/// pairs: A from G = B_voᵀ B_vo (A_ai,bj = 4 G_ai,bj − G_aj,bi − (ab|ij), each nocc × nocc block of
/// G turned into A's in place, (ab|ij) one virtual a at a time). Memory: about nov² besides B.
pub fn matrices_fitted(bpo: MatRef<f64>, bvv: MatRef<f64>, eps: &[f64], nocc: usize) -> ResponseMatrices {
    let par = faer::get_global_parallelism();
    let npo = bpo.ncols();
    let nmo = npo / nocc;
    let nvir = nmo - nocc;
    let (nov, noo) = (nvir * nocc, nocc * nocc);
    let (boo_b, bvo) = (bpo.subcols(0, noo), bpo.subcols(noo, nov));
    let mut a = Mat::<f64>::zeros(nov, nov);
    matmul(a.as_mut(), Accum::Replace, bvo.transpose(), bvo, 1.0, par);
    let mut vab = Mat::<f64>::zeros(nvir, noo);
    let mut block = Mat::<f64>::zeros(nocc, nocc);
    for av in 0..nvir {
        // (ab|ij) for this a and every b: nvir × noo.
        matmul(vab.as_mut(), Accum::Replace, bvv.subcols(av * nvir, nvir).transpose(), boo_b, 1.0, par);
        for bv in 0..nvir {
            block.copy_from(a.submatrix(av * nocc, bv * nocc, nocc, nocc));
            for i in 0..nocc {
                for j in 0..nocc {
                    let mut x = 4.0 * block[(i, j)] - block[(j, i)] - vab[(bv, i * nocc + j)];
                    if av == bv && i == j {
                        x += eps[nocc + av] - eps[i];
                    }
                    a[(av * nocc + i, bv * nocc + j)] = x;
                }
            }
        }
    }
    // A' on the occupied rows from W = B_ooᵀ B_vo: 4 (lk|bj) − (bl|kj) − (lj|bk).
    let mut wov = Mat::<f64>::zeros(noo, nov);
    matmul(wov.as_mut(), Accum::Replace, boo_b.transpose(), bvo, 1.0, par);
    let aoo = Mat::from_fn(noo, nov, |r, s| {
        let (l, k, b, j) = (r / nocc, r % nocc, s / nocc, s % nocc);
        4.0 * wov[(l * nocc + k, b * nocc + j)] - wov[(k * nocc + j, b * nocc + l)] - wov[(l * nocc + j, b * nocc + k)]
    });
    drop(wov);
    // B from (pk|lm) = B_poᵀ B_oo.
    let mut woo = Mat::<f64>::zeros(npo, noo);
    matmul(woo.as_mut(), Accum::Replace, bpo.transpose(), boo_b, 1.0, par);
    let boo = Mat::from_fn(npo, noo, |row, col| {
        let (p, k, l, m) = (row / nocc, row % nocc, col / nocc, col % nocc);
        -2.0 * woo[(p * nocc + k, l * nocc + m)] + woo[(p * nocc + l, k * nocc + m)]
    });
    drop(woo);
    ResponseMatrices { a, aoo, boo }
}

/// Orbital Hessian eigenvalues below this (in magnitude) belong to zero modes of a soft solution
/// (see `hessian_response`).
const ZERO_MODE: f64 = 1e-6;

/// The response part of the Hessian (3N × 3N) from the skeleton derivatives of the Fock matrix
/// in the MO basis `h1mo` (nmo × nocc; one- and two-electron, at fixed orbitals) and of the
/// overlap `s1ao`, for every coordinate, with the orbital Hessian factorized in place. A `soft`
/// solution (a broken-symmetry minimum, see `ScfResult::soft`) has zero modes, along which the
/// orbital Hessian is singular (or, numerically, slightly negative) and the right-hand sides
/// vanish by symmetry: it is solved from its eigenvectors instead, without those modes (as an
/// iterative solver, PySCF's, never enters them).
#[allow(clippy::too_many_arguments)]
pub fn hessian_response(
    c: &Mat<f64>,
    eps: &[f64],
    nocc: usize,
    h1mo: &[Mat<f64>],
    s1ao: &[Mat<f64>],
    m: ResponseMatrices,
    soft: bool,
) -> Result<Mat<f64>, String> {
    let par = faer::get_global_parallelism();
    let nmo = c.ncols();
    let nx = h1mo.len();
    let (npo, noo) = (nmo * nocc, nocc * nocc);
    let ResponseMatrices { mut a, aoo, boo } = m;
    let s1mo = to_mo(c, nocc, s1ao);
    let s1oo = Mat::from_fn(noo, nx, |r, x| s1mo[x][(r / nocc, r % nocc)]);
    // v[U_oo] for every coordinate (all rows), then the right-hand sides.
    let mut voo = Mat::<f64>::zeros(npo, nx);
    matmul(voo.as_mut(), Accum::Replace, &boo, &s1oo, 1.0, par);
    drop(boo);
    let mut rhs = Mat::from_fn(a.nrows(), nx, |r, x| {
        let (av, i) = (nocc + r / nocc, r % nocc);
        -(h1mo[x][(av, i)] - s1mo[x][(av, i)] * eps[i] + voo[(av * nocc + i, x)])
    });
    if soft {
        let (lambda, v) = super::linalg::eigh(&a);
        drop(a);
        let mut w = v.transpose() * &rhs;
        for (i, l) in lambda.iter().enumerate() {
            let inverse = if l.abs() < ZERO_MODE { 0.0 } else { 1.0 / l };
            for x in 0..nx {
                w[(i, x)] *= inverse;
            }
        }
        rhs = &v * w;
    } else {
        // Cholesky of A in place (its lower triangle), then both triangular solves for all
        // coordinates.
        use faer::linalg::cholesky::llt::factor::{cholesky_in_place, cholesky_in_place_scratch};
        let req = cholesky_in_place_scratch::<f64>(a.nrows(), par, Default::default());
        let mut buf = faer::dyn_stack::MemBuffer::new(req);
        cholesky_in_place(
            a.as_mut(),
            Default::default(),
            par,
            faer::dyn_stack::MemStack::new(&mut buf),
            Default::default(),
        )
        .map_err(|_| "orbital Hessian not positive definite: the RHF solution is unstable".to_string())?;
        solve_lower_triangular_in_place(a.as_ref(), rhs.as_mut(), par);
        solve_upper_triangular_in_place(a.transpose(), rhs.as_mut(), par);
        drop(a);
    }
    let uvo = rhs;
    // v[U] on the occupied rows; e1^x_ki = h1_ki + v_ki − ½ S_ki (ε_k + ε_i).
    let mut v = voo.subrows(0, noo).to_owned();
    matmul(v.as_mut(), Accum::Add, &aoo, &uvo, 1.0, par);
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
    let precondition =
        |r: &Mat<f64>| Mat::from_fn(nmo, nocc, |p, i| if p >= nocc { r[(p, i)] / de(p, i) } else { 0.0 });
    let max_vo = |m: &Mat<f64>| {
        (nocc..nmo).flat_map(|p| (0..nocc).map(move |i| (p, i))).map(|(p, i)| m[(p, i)].abs()).fold(0.0, f64::max)
    };
    let mut calls = 0;
    // U_oo = −½ S_oo, and its response.
    let u0: Vec<Mat<f64>> =
        s1mo.iter().map(|s| Mat::from_fn(nmo, nocc, |p, i| if p < nocc { -0.5 * s[(p, i)] } else { 0.0 })).collect();
    let v0 = vresp(&u0)?;
    calls += 1;
    let rhs: Vec<Mat<f64>> = (0..nx)
        .map(|x| {
            Mat::from_fn(nmo, nocc, |p, i| {
                if p >= nocc { -(h1mo[x][(p, i)] - s1mo[x][(p, i)] * eps[i] + v0[x][(p, i)]) } else { 0.0 }
            })
        })
        .collect();
    let apply = |v: &Mat<f64>, u: &Mat<f64>| {
        Mat::from_fn(nmo, nocc, |p, i| if p >= nocc { de(p, i) * u[(p, i)] + v[(p, i)] } else { 0.0 })
    };
    // Start from the uncoupled solution.
    let mut u: Vec<Mat<f64>> = rhs.iter().map(&precondition).collect();
    let mut vu = vresp(&u)?; // v[u], all rows
    calls += 1;
    let mut r: Vec<Mat<f64>> = (0..nx).map(|x| &rhs[x] - apply(&vu[x], &u[x])).collect();
    let mut z: Vec<Mat<f64>> = r.iter().map(&precondition).collect();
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
    let hm: Vec<Mat<f64>> =
        (0..nx).map(|x| Mat::from_fn(nmo, nocc, |p, i| 4.0 * (h1mo[x][(p, i)] - s1mo[x][(p, i)] * eps[i]))).collect();
    let e1: Vec<Mat<f64>> = (0..nx)
        .map(|y| {
            Mat::from_fn(nocc, nocc, |k, i| h1mo[y][(k, i)] + v[y][(k, i)] - 0.5 * s1mo[y][(k, i)] * (eps[k] + eps[i]))
        })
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
