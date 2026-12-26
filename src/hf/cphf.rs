//! Coupled-perturbed Hartree–Fock for nuclear displacements, solved iteratively, and the response
//! part of the Hessian: one solver for closed shells, UHF and ROHF (sets, channels, their weight w
//! and the levels of the orbitals: see `orbitals.rs`). Memory grows with the number of coordinates
//! times nmo·nocc. (`response.rs` solves closed shells with the orbital Hessian's matrix.)
//!
//! Displacing x changes the orbitals of a set as C^x = C U^x with U + Uᵀ = −S^x (MO basis). U is
//! written as Ū + κ − κᵀ:
//! - Ū_pq = 0 when p lies above q, −S_pq when below, −½ S_pq on the same level;
//! - κ lies on the pairs with p above q.
//!
//! The solution stays stationary when, for each such pair,
//!
//!   Σ_c (n_c(q) − n_c(p)) [F_c^(x) + v_c[U] + Uᵀ F_c + F_c U]_pq = 0,
//!
//! with the sum over the channels of the set, n_c the electrons in an orbital (0 or w). F_c^(x) is
//! the derivative at fixed orbitals, v_c[U] = J[D¹] − K[D¹_c] with D¹_c = C (U_c 1_oᵀ + 1_o U_cᵀ) Cᵀ
//! per spin and D¹ of both spins. Each left-hand side is half the energy's gradient in κ_pq, so the
//! equations for κ are half the orbital Hessian, symmetric and positive definite at a stable
//! minimum; preconditioned conjugate gradients solve them, all coordinates together. Along a zero
//! mode (a rotation of a density of broken symmetry) the right-hand sides vanish but for errors far
//! below the threshold, so the solver never enters it, whatever the sign its eigenvalue has from
//! rounding (`zero_mode_tests.rs`).
//!
//! The Hessian is the derivative of the gradient E^(x) − Σ_c tr(D_c F_c D_c S^x), which depends
//! on the orbitals through the densities alone:
//!
//!   H_xy = (fixed-density part) − w Σ_c Σ_ij∈c S^x_ij [F_c^(y) + v_c[U^y]]_ij
//!        + 2 w Σ_c Σ_q Σ_i∈c U^y_qi [F_c^(x) − F_c 1_o S^x − S^x 1_o F_c]_qi.
//!
//! In κ it is linear with coefficient −2 rhs^x. Adding −2 κ^x · (rhs^y − A κ^y) gives the
//! stationary (Hylleraas) form, so the error is quadratic in the residual: the threshold may be the
//! square root of the accuracy wanted.

use crate::papers::{Paper, used};
use faer::Mat;

use super::dipole_derivs::{self, Response};
use super::orbitals::{Orbitals, antisym, axpy, dot, largest, over};

/// How accurate a response has to be (see [`hessian_response`]).
#[derive(Clone, Copy, PartialEq)]
pub enum Quality {
    Full,
    Iteration,
}

/// The response part of the Hessian (3N × 3N), and that of the first `moments` (see `dipole_derivs.rs`), with the other
/// arguments of [`solve`].
#[allow(clippy::too_many_arguments)]
pub fn hessian_response(
    o: &Orbitals,
    f1: &[Vec<Mat<f64>>],
    s1: &[Vec<Mat<f64>>],
    moments: &[Vec<Mat<f64>>; 3],
    tol: f64,
    batch: usize,
    approximate: bool,
    vresp: impl FnMut(&[Vec<Mat<f64>>], Quality) -> Result<Vec<Vec<Mat<f64>>>, String>,
) -> Result<Response, String> {
    let Solution { k, u, v, r, builds } = solve(o, f1, s1, tol, batch, approximate, vresp)?;
    let m = o.preconditioner();
    let dipole: Vec<[f64; 3]> = u
        .iter()
        .zip(&r)
        .map(|(u, r)| dipole_derivs::contract(o, &axpy(u, 1.0, &o.rotation_columns(&over(r, &m))), moments))
        .collect();
    let dipole = Mat::from_fn(u.len(), 3, |x, k| dipole[x][k]);
    Ok(Response { hessian: second_order(o, f1, s1, &u, &k, &v, &r), dipole, builds: builds as f64 })
}

/// Per coordinate: κ (per set), the occupied columns of U = Ū + κ − κᵀ and their response v (per channel), and the
/// residual (per set).
pub(super) struct Solution {
    pub k: Vec<Vec<Mat<f64>>>,
    pub u: Vec<Vec<Mat<f64>>>,
    pub v: Vec<Vec<Mat<f64>>>,
    pub r: Vec<Vec<Mat<f64>>>,
    /// How many times all unsolved coordinates went through the response.
    pub builds: usize,
}

/// Solves the coupled-perturbed equations.
///
/// Per coordinate it takes `f1`, the derivatives of the Fock matrices at fixed orbitals, per
/// channel ([`Orbitals::occupied_columns`]), and `s1`, the overlap derivative per set
/// ([`Orbitals::overlap`]). `vresp` turns the occupied columns of U (per coordinate, per channel,
/// nmo × n_c) into v_c[U] in the same layout, for at most `batch` coordinates at once. The equations
/// are solved until the largest residual per electron of a pair is below `tol`.
///
/// With `approximate`, `vresp` may be cheaper and less accurate for [`Quality::Iteration`], which all
/// calls but the last are. That one makes the response of the solution in full, and with it the residual,
/// so the error of the Hessian is quadratic in that of the iterations' response.
pub(super) fn solve(
    o: &Orbitals,
    f1: &[Vec<Mat<f64>>],
    s1: &[Vec<Mat<f64>>],
    tol: f64,
    batch: usize,
    approximate: bool,
    mut vresp: impl FnMut(&[Vec<Mat<f64>>], Quality) -> Result<Vec<Vec<Mat<f64>>>, String>,
) -> Result<Solution, String> {
    used(&[Paper::GerrattMills1968, Paper::Pople1979, Paper::HestenesStiefel1952]);
    let nx = f1.len();
    let nsets = o.sets.len();
    let tol = tol * o.weight;
    let mut calls = 0;
    let mut response = |us: Vec<Vec<Mat<f64>>>, quality: Quality| -> Result<Vec<Vec<Mat<f64>>>, String> {
        // (Fields leave Ū = 0.)
        if us.iter().flatten().all(|u| super::linalg::max_abs(u) == 0.0) {
            return Ok(us);
        }
        calls += 1;
        let mut out = Vec::with_capacity(us.len());
        for us in us.chunks(batch) {
            out.extend(vresp(us, quality)?);
        }
        Ok(out)
    };
    // Ū (made when needed: nmo × nmo), its response, and the right-hand sides.
    let ubar = |x: usize| -> Vec<Mat<f64>> { (0..nsets).map(|s| o.ubar(s, &s1[x][s])).collect() };
    let mut v = response((0..nx).map(|x| o.columns(&ubar(x))).collect(), Quality::Iteration)?;
    let rhs = (0..nx).map(|x| -> Vec<Mat<f64>> {
        ubar(x).iter().enumerate().map(|(s, u)| -o.conditions(s, u, &v[x], Some(&f1[x]))).collect()
    });
    let mut r: Vec<Vec<Mat<f64>>> = rhs.collect();
    let m = o.preconditioner();
    // Start from the uncoupled solution.
    let mut k: Vec<Vec<Mat<f64>>> = r.iter().map(|r| over(r, &m)).collect();
    let vk = response(k.iter().map(|k| o.rotation_columns(k)).collect(), Quality::Iteration)?;
    for x in 0..nx {
        r[x] = axpy(&r[x], -1.0, &o.hessian(&k[x], &vk[x]));
        v[x] = axpy(&v[x], 1.0, &vk[x]);
    }
    drop(vk);
    let mut p: Vec<Vec<Mat<f64>>> = r.iter().map(|r| over(r, &m)).collect();
    let mut rz: Vec<f64> = (0..nx).map(|x| dot(&r[x], &p[x])).collect();
    let mut active: Vec<usize> = (0..nx).filter(|&x| largest(&r[x]) >= tol).collect();
    let mut iterations = 0;
    while !active.is_empty() {
        iterations += 1;
        if iterations > 100 {
            return Err("coupled-perturbed equations did not converge in 100 iterations".to_string());
        }
        let vp = response(active.iter().map(|&x| o.rotation_columns(&p[x])).collect(), Quality::Iteration)?;
        for (&x, vp) in active.iter().zip(&vp) {
            let ap = o.hessian(&p[x], vp);
            let alpha = rz[x] / dot(&p[x], &ap);
            k[x] = axpy(&k[x], alpha, &p[x]);
            v[x] = axpy(&v[x], alpha, vp);
            r[x] = axpy(&r[x], -alpha, &ap);
            let z = over(&r[x], &m);
            let rz_new = dot(&r[x], &z);
            p[x] = axpy(&z, rz_new / rz[x], &p[x]);
            rz[x] = rz_new;
        }
        active.retain(|&x| largest(&r[x]) >= tol);
    }
    drop(p);
    // The Hessian from U = Ū + κ − κᵀ and v = v[U].
    let u: Vec<Vec<Mat<f64>>> = (0..nx).map(|x| axpy(&o.columns(&ubar(x)), 1.0, &o.rotation_columns(&k[x]))).collect();
    if approximate {
        v = response(u.clone(), Quality::Full)?;
        for x in 0..nx {
            r[x] = ubar(x)
                .iter()
                .enumerate()
                .map(|(s, ubar)| -o.conditions(s, &(ubar + antisym(&k[x][s])), &v[x], Some(&f1[x])))
                .collect();
        }
    }
    Ok(Solution { k, u, v, r, builds: calls })
}

/// The response part of the Hessian from the solutions κ, the occupied columns of U = Ū + κ − κᵀ, their response v
/// and what they leave of the right-hand sides, r.
pub(super) fn second_order(
    o: &Orbitals,
    f1: &[Vec<Mat<f64>>],
    s1: &[Vec<Mat<f64>>],
    u: &[Vec<Mat<f64>>],
    k: &[Vec<Mat<f64>>],
    v: &[Vec<Mat<f64>>],
    r: &[Vec<Mat<f64>>],
) -> Mat<f64> {
    let (nx, nc) = (f1.len(), f1.first().map_or(0, Vec::len));
    let y: Vec<Vec<Mat<f64>>> =
        (0..nx).map(|x| (0..nc).map(|c| o.energy_weighted(c, &f1[x][c], &s1[x])).collect()).collect();
    let h = Mat::from_fn(nx, nx, |a, b| {
        let of_channel = |c: usize| {
            let (s, n) = (&s1[a][o.set_of(c)], u[b][c].ncols());
            let mut t = 2.0 * super::linalg::dot(&u[b][c], &y[a][c]);
            for i in 0..n {
                for j in 0..n {
                    t -= s[(j, i)] * (f1[b][c][(j, i)] + v[b][c][(j, i)]);
                }
            }
            t
        };
        o.weight * (0..nc).map(of_channel).sum::<f64>() - 2.0 * dot(&k[a], &r[b])
    });
    Mat::from_fn(nx, nx, |a, b| 0.5 * (h[(a, b)] + h[(b, a)]))
}

#[cfg(test)]
mod tests {
    use crate::hf::routes::Route;
    use crate::input::Reference;
    use crate::planner::{Accuracy, Kind, Value};

    /// The Hessian of water (no symmetry, cc-pVDZ) with its molecule solved as `reference`.
    fn hessian(reference: Reference, accuracy: Accuracy, force: &[&str]) -> faer::Mat<f64> {
        let water = "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0.1 -0.7572 -0.4692\n";
        let request = crate::input::request_of("hf/cc-pvdz", "0 1", water);
        let route = Route { reference: Some(reference), force, ..Route::at(accuracy) };
        let solution = route.solve(&request, Kind::Hessian).unwrap().unwrap();
        let Value::Hessian { hessian, .. } = solution.value else { panic!() };
        hessian
    }

    /// A closed shell solved as an open one (ROHF and UHF singlets, two channels alike) has the RHF
    /// Hessian (one channel of weight 2), exact and fitted.
    #[test]
    fn open_shell_hessians_of_a_closed_shell_are_the_rhf_hessian() {
        for (accuracy, force) in [
            (Accuracy::Spectroscopic, &["hf.hess.exact.cphf"][..]),
            (Accuracy::Chemical, &["hf.jk.df", "hf.hess.df.cphf"][..]),
        ] {
            let rhf = hessian(Reference::Restricted, accuracy, force);
            for reference in [Reference::RestrictedOpen, Reference::Unrestricted] {
                let open = hessian(reference, accuracy, force);
                let diff = (0..9)
                    .flat_map(|x| (0..9).map(move |y| (x, y)))
                    .map(|(x, y)| (open[(x, y)] - rhf[(x, y)]).abs())
                    .fold(0.0, f64::max);
                assert!(diff < 1e-6, "{reference:?} {force:?}: largest difference {diff:e}");
            }
        }
    }
}
