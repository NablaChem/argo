//! Coupled-perturbed RHF for nuclear displacements, and the response part of the Hessian.
//!
//! For every coordinate x the orbital response U^x (C^x = C U^x) has U_ij = −½ S^x_ij on the
//! occupied block, and the virtual-occupied block solves A U = −(h^x − S^x ε_i + v[U_oo]) with the
//! orbital Hessian A_ai,bj = (ε_a − ε_i) δ + 4(ai|bj) − (ab|ij) − (aj|bi). A is the same for all
//! coordinates and positive definite for a stable RHF solution: it is factorized once (Cholesky)
//! and every right-hand side is solved exactly, so the response has no convergence threshold
//! (where it has zero modes, from its eigenvectors instead).
//! The Hessian follows as in Pople, Krishnan, Schlegel, Binkley, IJQC S13, 225 (1979); the
//! expressions match PySCF's `hessian/rhf.py`. `cphf.rs` solves the same equations iteratively.

use crate::papers::{Paper, used};
use faer::linalg::matmul::matmul;
use faer::linalg::triangular_solve::{solve_lower_triangular_in_place, solve_upper_triangular_in_place};
use faer::reborrow::*;
use faer::{Accum, Mat, MatRef, Scale};

use super::dipole_derivs::Response;
use super::mo_ints::MoInts;
use super::second_order;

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

/// [`ResponseMatrices`] from MO integrals, with the share `exchange` of the exchange integrals.
pub fn matrices_from_ints(ints: &MoInts, eps: &[f64], nocc: usize, exchange: f64) -> ResponseMatrices {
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
        4.0 * w[(p * nocc + k, b * nocc + j)] - exchange * pb_kj - exchange * w[(p * nocc + j, b * nocc + k)]
    };
    let a = Mat::from_fn(nov, nov, |r, s| {
        let (a, i, b, j) = (nocc + r / nocc, r % nocc, nocc + s / nocc, s % nocc);
        aprime(a, i, b, j) + if r == s { eps[a] - eps[i] } else { 0.0 }
    });
    let aoo = Mat::from_fn(noo, nov, |r, s| aprime(r / nocc, r % nocc, nocc + s / nocc, s % nocc));
    let boo = Mat::from_fn(npo, noo, |row, col| {
        let (p, k, l, m) = (row / nocc, row % nocc, col / nocc, col % nocc);
        -2.0 * w[(p * nocc + k, l * nocc + m)] + exchange * w[(p * nocc + l, k * nocc + m)]
    });
    ResponseMatrices { a, aoo, boo }
}

/// [`ResponseMatrices`] straight from fitted three-index integrals `bpo` (naux × nmo·nocc, column
/// p·nocc + q) and `bvv` (naux × nvir², column a·nvir + b), without the MO integrals over all
/// pairs: A from G = B_voᵀ B_vo (A_ai,bj = 4 G_ai,bj − G_aj,bi − (ab|ij), each nocc × nocc block of
/// G turned into A's in place, (ab|ij) one virtual a at a time). Memory: about nov² besides B. `exchange`: the share
/// of the exchange integrals; without any `bvv` is not needed.
pub fn matrices_fitted(
    bpo: MatRef<f64>,
    bvv: MatRef<f64>,
    eps: &[f64],
    nocc: usize,
    exchange: f64,
) -> ResponseMatrices {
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
        if exchange != 0.0 {
            matmul(vab.as_mut(), Accum::Replace, bvv.subcols(av * nvir, nvir).transpose(), boo_b, 1.0, par);
        }
        for bv in 0..nvir {
            block.copy_from(a.submatrix(av * nocc, bv * nocc, nocc, nocc));
            for i in 0..nocc {
                for j in 0..nocc {
                    let mut x = 4.0 * block[(i, j)] - exchange * block[(j, i)] - exchange * vab[(bv, i * nocc + j)];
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
        4.0 * wov[(l * nocc + k, b * nocc + j)]
            - exchange * wov[(k * nocc + j, b * nocc + l)]
            - exchange * wov[(l * nocc + j, b * nocc + k)]
    });
    drop(wov);
    // B from (pk|lm) = B_poᵀ B_oo.
    let mut woo = Mat::<f64>::zeros(npo, noo);
    matmul(woo.as_mut(), Accum::Replace, bpo.transpose(), boo_b, 1.0, par);
    let boo = Mat::from_fn(npo, noo, |row, col| {
        let (p, k, l, m) = (row / nocc, row % nocc, col / nocc, col % nocc);
        -2.0 * woo[(p * nocc + k, l * nocc + m)] + exchange * woo[(p * nocc + l, k * nocc + m)]
    });
    drop(woo);
    ResponseMatrices { a, aoo, boo }
}

/// Orbital Hessian eigenvalues below this belong to zero modes (hartree; see [`Modes`]), and below
/// `ZERO_MODE_GRADIENT` times the largest element of the commutator the SCF left. An SCF that did not
/// know of the mode leaves a gradient g, from which the eigenvalue is off by about 0.1 g and the
/// right-hand sides along the mode by up to 0.1 g (stretched N₂ RHF, 6-31G). Kept with an eigenvalue
/// λ, the mode adds their square over λ to the Hessian: up to 7e-5 at g = 1e-5, λ = 5e-8.
const ZERO_MODE: f64 = 1e-6;
const ZERO_MODE_GRADIENT: f64 = 10.0;

/// Inverse iterations [`lowest_eigenvalue`] makes, and on how many vectors. Every iteration
/// separates a zero mode from the others by the ratio of the eigenvalues (1e-3 and more for the
/// lowest of the others), and it costs nothing next to the factorization.
const INVERSE_ITERATIONS: usize = 4;
const INVERSE_VECTORS: usize = 4;

/// What the eigenvalues of the orbital Hessian of a solution mean. It is half that of
/// `second_order.rs`, and so are the limits taken from there.
pub struct Modes {
    /// The SCF knows that the solution is soft (`ScfResult::soft`).
    soft: bool,
    /// Eigenvalues below this are zero modes, which the response leaves out ...
    zero: f64,
    /// ... unless they are below this: the solution is no minimum.
    unstable: f64,
}

impl Modes {
    pub fn of(r: &super::ScfResult) -> Modes {
        // The SCF takes soft solutions for minima down to a lower curvature (`scf::Leave::Stay`).
        let unstable = if r.soft { -second_order::SOFT } else { second_order::UNSTABLE };
        Modes { soft: r.soft, zero: ZERO_MODE.max(ZERO_MODE_GRADIENT * r.commutator), unstable: 0.5 * unstable }
    }
}

/// The Cholesky factor of `a` in its lower triangle; whether there is one. The part above the
/// diagonal is left as it is, so that `a` can be put together again without a copy of it. (faer's
/// own factorization writes there, next to the diagonal: it only gets copies of the blocks on it.)
fn factorize(a: &mut Mat<f64>) -> bool {
    use faer::linalg::cholesky::llt::factor::{cholesky_in_place, cholesky_in_place_scratch};
    use faer::linalg::matmul::triangular::{BlockStructure::*, matmul};
    const BLOCK: usize = 128;
    let par = faer::get_global_parallelism();
    let mut buf = faer::dyn_stack::MemBuffer::new(cholesky_in_place_scratch::<f64>(BLOCK, par, Default::default()));
    let mut rest = a.as_mut();
    while rest.nrows() > 0 {
        let k = BLOCK.min(rest.nrows());
        let (mut diagonal, _, mut below, mut next) = rest.split_at_mut(k, k);
        let mut l = diagonal.to_owned();
        let stack = faer::dyn_stack::MemStack::new(&mut buf);
        if cholesky_in_place(l.as_mut(), Default::default(), par, stack, Default::default()).is_err() {
            return false;
        }
        for j in 0..k {
            for i in j..k {
                diagonal[(i, j)] = l[(i, j)];
            }
        }
        solve_lower_triangular_in_place(l.as_ref(), below.rb_mut().transpose_mut(), par);
        let below = below.rb();
        matmul(
            next.rb_mut(),
            TriangularLower,
            Accum::Add,
            below,
            Rectangular,
            below.transpose(),
            Rectangular,
            -1.0,
            par,
        );
        rest = next;
    }
    true
}

/// L Lᵀ x = b in place, L from [`factorize`].
fn solve(l: &Mat<f64>, b: &mut Mat<f64>) {
    let par = faer::get_global_parallelism();
    solve_lower_triangular_in_place(l.as_ref(), b.as_mut(), par);
    solve_upper_triangular_in_place(l.transpose(), b.as_mut(), par);
}

/// The lowest eigenvalue of L Lᵀ, from above, by inverse iterations. (The smallest pivot is an
/// upper bound too, but it can be far off.)
fn lowest_eigenvalue(l: &Mat<f64>) -> f64 {
    // Any start will do that favours no symmetry: pseudorandom numbers (a linear congruential
    // generator), the same in every run.
    let mut state = 1u64;
    let mut x = Mat::from_fn(l.nrows(), INVERSE_VECTORS, |_, _| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    });
    let mut lowest = f64::INFINITY;
    for _ in 0..INVERSE_ITERATIONS {
        let mut y = x.clone();
        solve(l, &mut y);
        for k in 0..x.ncols() {
            let norm2 = y.col(k).squared_norm_l2();
            // The Rayleigh quotient of y = A⁻¹ x.
            lowest = lowest.min((y.col(k).transpose() * x.col(k)) / norm2);
            x.col_mut(k).copy_from(y.col(k) * Scale(1.0 / norm2.sqrt()));
        }
    }
    lowest
}

/// A⁻¹ `rhs` for the orbital Hessian `a`, by Cholesky, or without the zero modes from the
/// eigenvectors: along those of broken symmetry (rotations of the density) the right-hand sides
/// vanish but for the errors of the SCF, which A⁻¹ would blow up. (The iterative solver of
/// `cphf.rs` never enters them.) The SCF may have missed such a mode: then the factorization fails
/// or the factor is nearly singular, depending on the sign of an eigenvalue that is all error.
fn solve_modes(mut a: Mat<f64>, mut rhs: Mat<f64>, modes: &Modes) -> Result<Mat<f64>, String> {
    if !modes.soft {
        let diagonal: Vec<f64> = (0..a.nrows()).map(|i| a[(i, i)]).collect();
        if factorize(&mut a) && lowest_eigenvalue(&a) >= modes.zero {
            solve(&a, &mut rhs);
            return Ok(rhs);
        }
        // A again, from the half above the diagonal.
        for (j, d) in diagonal.into_iter().enumerate() {
            a[(j, j)] = d;
            for i in j + 1..a.nrows() {
                a[(i, j)] = a[(j, i)];
            }
        }
    }
    let (lambda, v) = super::linalg::eigh(&a);
    drop(a);
    if lambda.first().is_some_and(|&l| l < modes.unstable) {
        return Err(format!(
            "orbital Hessian not positive definite (lowest eigenvalue {:.1e}): the RHF solution is unstable",
            lambda[0]
        ));
    }
    let mut w = v.transpose() * &rhs;
    for (i, &l) in lambda.iter().enumerate() {
        let inverse = if l < modes.zero { 0.0 } else { 1.0 / l };
        for x in 0..w.ncols() {
            w[(i, x)] *= inverse;
        }
    }
    Ok(&v * w)
}

/// The response part of the Hessian (3N × 3N) from the skeleton derivatives of the Fock matrix
/// in the MO basis `h1mo` (nmo × nocc; one- and two-electron, at fixed orbitals) and of the
/// overlap `s1ao`, for every coordinate, with the orbital Hessian factorized in place
/// (without its zero modes: see [`Modes`]), and that of the first `moments` (see `dipole_derivs.rs`).
#[allow(clippy::too_many_arguments)]
pub fn hessian_response(
    c: &Mat<f64>,
    eps: &[f64],
    nocc: usize,
    h1mo: &[Mat<f64>],
    s1ao: &[Mat<f64>],
    moments: &[Vec<Mat<f64>>; 3],
    m: ResponseMatrices,
    modes: &Modes,
) -> Result<Response, String> {
    let par = faer::get_global_parallelism();
    let nmo = c.ncols();
    used(&[Paper::GerrattMills1968, Paper::Pople1979]);
    let nx = h1mo.len();
    let (npo, noo) = (nmo * nocc, nocc * nocc);
    let ResponseMatrices { a, aoo, boo } = m;
    let s1mo = to_mo(c, nocc, s1ao);
    let s1oo = Mat::from_fn(noo, nx, |r, x| s1mo[x][(r / nocc, r % nocc)]);
    // v[U_oo] for every coordinate (all rows), then the right-hand sides.
    let mut voo = Mat::<f64>::zeros(npo, nx);
    matmul(voo.as_mut(), Accum::Replace, &boo, &s1oo, 1.0, par);
    drop(boo);
    let rhs = Mat::from_fn(a.nrows(), nx, |r, x| {
        let (av, i) = (nocc + r / nocc, r % nocc);
        -(h1mo[x][(av, i)] - s1mo[x][(av, i)] * eps[i] + voo[(av * nocc + i, x)])
    });
    let uvo = solve_modes(a, rhs, modes)?;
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
    let dipole = Mat::from_fn(nx, 3, |x, k| {
        let u = u.col_as_slice(x);
        4.0 * (0..npo).map(|r| u[r] * moments[k][0][(r / nocc, r % nocc)]).sum::<f64>()
    });
    Ok(Response { hessian: Mat::from_fn(nx, nx, |x, y| 0.5 * (h[(x, y)] + h[(y, x)])), dipole, builds: 0.0 })
}
#[cfg(test)]
mod tests {
    use super::*;

    /// A = 1 − (1 − λ) v vᵀ, with the eigenvalue λ along v and 1 otherwise, over several blocks of
    /// the factorization: it leaves the upper half alone, the lowest eigenvalue is found, and the
    /// solution has no part along a zero mode of either sign.
    #[test]
    fn zero_modes_are_found_and_left_out() {
        let n = 300;
        let v = Mat::from_fn(n, 1, |i, _| ((i * i + 1) as f64).sin());
        let v = &v * Scale(1.0 / v.norm_l2());
        let matrix = |lambda: f64| Mat::<f64>::identity(n, n) - &v * v.transpose() * Scale(1.0 - lambda);
        let modes = Modes { soft: false, zero: 1e-6, unstable: -1e-4 };
        // Right-hand side with noise along v; without it, it is its own solution.
        let b = Mat::from_fn(n, 1, |i, _| (i as f64).cos());
        let b = &b - &v * (v.transpose() * &b);
        let rhs = &b + &v * Scale(1e-6);
        for lambda in [1e-3, 1e-5, 1e-7] {
            let a = matrix(lambda);
            let mut l = a.clone();
            assert!(factorize(&mut l));
            assert!((0..n).all(|j| (0..j).all(|i| l[(i, j)] == a[(i, j)])));
            let found = lowest_eigenvalue(&l);
            assert!((found / lambda - 1.0).abs() < 1e-3, "{found:e} for {lambda:e}");
        }
        for lambda in [-1e-5, -1e-8, 1e-8, 1e-7] {
            let x = solve_modes(matrix(lambda), rhs.clone(), &modes).unwrap();
            let error = (x - &b).norm_max();
            assert!(error < 1e-10, "{error:e} for {lambda:e}");
        }
        // Real, if soft: the solution follows it.
        let x = solve_modes(matrix(1e-3), rhs.clone(), &modes).unwrap();
        assert!((x - &b - &v * Scale(1e-3)).norm_max() < 1e-10);
        assert!(solve_modes(matrix(-1e-3), rhs, &modes).is_err());
    }
}
