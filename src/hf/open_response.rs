//! Coupled-perturbed UHF and ROHF for nuclear displacements, and the response part of the Hessian.
//!
//! Both are treated alike. The orbitals form *sets*: UHF has two, one per spin, and ROHF has one
//! that both spins share. Each spin is a *channel* with its own Fock matrix F_c and its own
//! occupied orbitals, which are the first n_c of its set. In every set, each orbital has a level:
//! 0 is occupied in both spins, 1 only in α (the ROHF open shell), 2 empty. Rotations between
//! orbitals of different levels change the energy and are the unknowns; rotations within a level
//! are redundant.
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
//! with the sum over the channels of the set. F_c^(x) is the derivative at fixed orbitals,
//! v_c[U] = J[D¹_α + D¹_β] − K[D¹_c], and D¹_c = C (U n_c + n_c Uᵀ) Cᵀ. Each left-hand side is half
//! the energy's gradient in κ_pq, so the equations for κ are half the orbital Hessian, symmetric
//! and positive definite at a stable minimum; preconditioned conjugate gradients solve them. With
//! one channel per set this is CPHF for UHF. For a closed shell (two channels, one set) it is
//! twice the RHF equations of `response.rs`.
//!
//! The Hessian is the derivative of the gradient E^(x) − Σ_c tr(D_c F_c D_c S^x), which depends
//! on the orbitals through the spin densities alone:
//!
//!   H_xy = (fixed-density part) − Σ_c Σ_ij∈c S^x_ij [F_c^(y) + v_c[U^y]]_ij
//!        + 2 Σ_c Σ_q Σ_i∈c U^y_qi [F_c^(x) − F_c n_c S^x − S^x n_c F_c]_qi.
//!
//! In κ it is linear with coefficient −2 rhs^x. Adding −2 κ^x · (rhs^y − A κ^y) gives the
//! stationary (Hylleraas) form, so the error is quadratic in the residual.

use faer::Mat;

use super::ScfResult;

/// Response of the two-spin column pairs: v[U] for each.
type ColumnResponse<'a> = dyn FnMut(&[[Mat<f64>; 2]]) -> Result<Vec<[Mat<f64>; 2]>, String> + 'a;

/// The orbitals of an open-shell solution, arranged as sets and channels.
pub struct OpenOrbitals<'a> {
    /// The orbitals of each set: α and β for UHF, the shared ones for ROHF.
    pub sets: Vec<&'a Mat<f64>>,
    /// Per channel (α, β): its set and its count of occupied orbitals.
    pub chans: [(usize, usize); 2],
    /// Per set: the level of each orbital (see the module documentation).
    level: Vec<Vec<u8>>,
    /// Per channel: its Fock matrix in the orbitals of its set (nmo × nmo).
    fmo: [Mat<f64>; 2],
}

impl<'a> OpenOrbitals<'a> {
    /// Sets and channels of a UHF or ROHF solution. A closed shell is accepted too, as an open shell
    /// with equal spins and both Fock matrices given (`focks`); this is how the tests check the code
    /// against RHF.
    pub fn new(r: &'a ScfResult, focks: &[Mat<f64>; 2]) -> OpenOrbitals<'a> {
        let sets = match &r.beta {
            Some((_, cb)) => vec![&r.mo_coeff, cb],
            None => vec![&r.mo_coeff],
        };
        OpenOrbitals::from_parts(sets, r.nalpha, r.nbeta, focks)
    }

    /// Sets and channels from the orbitals: two sets (α, β) for UHF, one for ROHF and closed
    /// shells (na = nb), each with its occupied orbitals first, and the Fock matrices of the spins.
    pub fn from_parts(sets: Vec<&'a Mat<f64>>, na: usize, nb: usize, focks: &[Mat<f64>; 2]) -> OpenOrbitals<'a> {
        let nmo = sets[0].ncols();
        let (chans, level): (_, Vec<Vec<u8>>) = if sets.len() == 2 {
            (
                [(0, na), (1, nb)],
                vec![
                    (0..nmo).map(|p| if p < na { 0 } else { 2 }).collect(),
                    (0..nmo).map(|p| if p < nb { 0 } else { 2 }).collect(),
                ],
            )
        } else {
            (
                [(0, na), (0, nb)],
                vec![
                    (0..nmo)
                        .map(|p| {
                            if p < nb {
                                0
                            } else if p < na {
                                1
                            } else {
                                2
                            }
                        })
                        .collect(),
                ],
            )
        };
        let fmo = [0, 1].map(|c| {
            let cs = sets[chans[c].0];
            cs.transpose() * &focks[c] * cs
        });
        OpenOrbitals { sets, chans, level, fmo }
    }

    pub(super) fn nmo(&self) -> usize {
        self.sets[0].ncols()
    }

    /// Whether κ_pq of set `s` is an unknown (p above q).
    pub(super) fn free(&self, s: usize, p: usize, q: usize) -> bool {
        self.level[s][p] > self.level[s][q]
    }

    /// Channels of set `s`.
    fn channels(&self, s: usize) -> impl Iterator<Item = usize> + '_ {
        (0..2).filter(move |&c| self.chans[c].0 == s)
    }

    /// Ū of set `s` for the overlap derivative `s1` (MO basis, nmo × nmo).
    fn ubar(&self, s: usize, s1: &Mat<f64>) -> Mat<f64> {
        let l = &self.level[s];
        Mat::from_fn(s1.nrows(), s1.ncols(), |p, q| match l[p].cmp(&l[q]) {
            std::cmp::Ordering::Greater => 0.0,
            std::cmp::Ordering::Less => -s1[(p, q)],
            std::cmp::Ordering::Equal => -0.5 * s1[(p, q)],
        })
    }

    /// U = κ − κᵀ for κ on the free pairs.
    pub(super) fn antisym(k: &Mat<f64>) -> Mat<f64> {
        k - k.transpose()
    }

    /// The densities D¹_c = X C_oᵀ + C_o Xᵀ (X = C U_c, AO basis) of the occupied columns of U of
    /// every channel (empty channels give none: `None`).
    pub fn densities(&self, u: &[Mat<f64>; 2]) -> [Option<Mat<f64>>; 2] {
        [0, 1].map(|c| {
            let (s, n) = self.chans[c];
            (n > 0).then(|| {
                let cs = self.sets[s];
                let xc = (cs * &u[c]) * cs.subcols(0, n).transpose();
                &xc + xc.transpose()
            })
        })
    }

    /// v_c = C_sᵀ (J_α + J_β − K_c) C_s,occ of every channel (nmo × n_c), from the Coulomb and
    /// exchange matrices of the channels' densities (`None` for an empty channel).
    pub fn response(&self, jk: [Option<(Mat<f64>, Mat<f64>)>; 2]) -> [Mat<f64>; 2] {
        let nbf = self.sets[0].nrows();
        let mut jt = Mat::<f64>::zeros(nbf, nbf);
        for (j, _) in jk.iter().flatten() {
            jt += j;
        }
        let mut jk = jk;
        [0, 1].map(|c| {
            let (s, n) = self.chans[c];
            let cs = self.sets[s];
            let g = match jk[c].take() {
                Some((_, k)) => &jt - k,
                None => jt.clone(),
            };
            cs.transpose() * (g * cs.subcols(0, n))
        })
    }

    /// The columns of the occupied orbitals of every channel of U (one U per set).
    pub(super) fn columns(&self, us: &[Mat<f64>]) -> [Mat<f64>; 2] {
        [0, 1].map(|c| {
            let (s, n) = self.chans[c];
            us[s].subcols(0, n).to_owned()
        })
    }

    /// The stationarity conditions of set `s` on its free pairs, for U and its response v (per
    /// channel, nmo × n_c), and the derivatives of the Fock matrices `f1` (per channel, nmo × n_c),
    /// if any.
    pub(super) fn conditions(&self, s: usize, u: &Mat<f64>, v: &[Mat<f64>; 2], f1: Option<&[Mat<f64>; 2]>) -> Mat<f64> {
        let nmo = self.nmo();
        let mut r = Mat::<f64>::zeros(nmo, nmo);
        for c in self.channels(s) {
            let n = self.chans[c].1;
            let f = &self.fmo[c];
            // (Uᵀ F + F U) on the occupied columns.
            let ut_f = u.transpose() * f.subcols(0, n);
            let f_u = f * u.subcols(0, n);
            for q in 0..n {
                for p in n..nmo {
                    if !self.free(s, p, q) {
                        continue;
                    }
                    let mut x = v[c][(p, q)] + ut_f[(p, q)] + f_u[(p, q)];
                    if let Some(f1) = f1 {
                        x += f1[c][(p, q)];
                    }
                    r[(p, q)] += x;
                }
            }
        }
        r
    }

    /// The energy gradient on the free pairs of every set, Σ_c (n_c(q) − n_c(p)) F_c,pq: half of
    /// dE/dκ, on the scale of [`Self::conditions`] (E(κ) ≈ E + 2 g·κ + κ·Aκ).
    pub(super) fn gradient(&self) -> Vec<Mat<f64>> {
        let nmo = self.nmo();
        let zero = Mat::zeros(nmo, nmo);
        let v = [0, 1].map(|c| Mat::zeros(nmo, self.chans[c].1));
        let f1 = [0, 1].map(|c| self.fmo[c].subcols(0, self.chans[c].1).to_owned());
        (0..self.sets.len()).map(|s| self.conditions(s, &zero, &v, Some(&f1))).collect()
    }

    /// The diagonal of the equations, Σ_c (n_c(q) − n_c(p)) (F_c,pp − F_c,qq), kept positive.
    pub(super) fn diagonal(&self, s: usize) -> Mat<f64> {
        let d = self.diagonal_raw(s);
        Mat::from_fn(d.nrows(), d.ncols(), |p, q| if self.free(s, p, q) { d[(p, q)].max(1e-2) } else { 1.0 })
    }

    /// Σ_c (n_c(q) − n_c(p)) (F_c,pp − F_c,qq) on the free pairs (0 elsewhere): the orbital
    /// Hessian's diagonal without its two-electron part.
    pub(super) fn diagonal_raw(&self, s: usize) -> Mat<f64> {
        let nmo = self.nmo();
        Mat::from_fn(nmo, nmo, |p, q| {
            if !self.free(s, p, q) {
                return 0.0;
            }
            self.channels(s)
                .filter(|&c| q < self.chans[c].1 && p >= self.chans[c].1)
                .map(|c| self.fmo[c][(p, p)] - self.fmo[c][(q, q)])
                .sum()
        })
    }

    /// Σ over the free pairs of sets of a · b.
    pub(super) fn dot(&self, a: &[Mat<f64>], b: &[Mat<f64>]) -> f64 {
        let nmo = self.nmo();
        let mut x = 0.0;
        for s in 0..self.sets.len() {
            for q in 0..nmo {
                for p in 0..nmo {
                    if self.free(s, p, q) {
                        x += a[s][(p, q)] * b[s][(p, q)];
                    }
                }
            }
        }
        x
    }

    /// The largest residual over the free pairs.
    fn max_abs(&self, a: &[Mat<f64>]) -> f64 {
        let nmo = self.nmo();
        let mut x: f64 = 0.0;
        for s in 0..self.sets.len() {
            for q in 0..nmo {
                for p in 0..nmo {
                    if self.free(s, p, q) {
                        x = x.max(a[s][(p, q)].abs());
                    }
                }
            }
        }
        x
    }
}

/// The response part of the Hessian of an open shell (3N × 3N).
///
/// Per coordinate it takes `f1`, the derivatives of the Fock matrices at fixed orbitals, per
/// channel in the orbitals of its set (nmo × n_c, occupied columns). It also takes `s1`, the
/// overlap derivative per set in its orbitals (nmo × nmo). `vresp` turns the occupied columns of U
/// (per coordinate, per channel, nmo × n_c) into v_c[U] in the same layout. The equations are solved
/// until the largest residual is below `tol`. Returns the Hessian part and the number of `vresp`
/// calls.
pub fn hessian_response_open(
    o: &OpenOrbitals,
    f1: &[[Mat<f64>; 2]],
    s1: &[Vec<Mat<f64>>],
    tol: f64,
    mut vresp: impl FnMut(&[[Mat<f64>; 2]]) -> Result<Vec<[Mat<f64>; 2]>, String>,
) -> Result<(Mat<f64>, usize), String> {
    let nx = f1.len();
    let nsets = o.sets.len();
    let mut calls = 0;
    // Ū, its response, and the right-hand sides.
    let ubar: Vec<Vec<Mat<f64>>> = (0..nx).map(|x| (0..nsets).map(|s| o.ubar(s, &s1[x][s])).collect()).collect();
    let v0 = vresp(&ubar.iter().map(|u| o.columns(u)).collect::<Vec<_>>())?;
    calls += 1;
    let rhs: Vec<Vec<Mat<f64>>> =
        (0..nx).map(|x| (0..nsets).map(|s| -o.conditions(s, &ubar[x][s], &v0[x], Some(&f1[x]))).collect()).collect();
    let diag: Vec<Mat<f64>> = (0..nsets).map(|s| o.diagonal(s)).collect();
    let precondition = |r: &[Mat<f64>]| -> Vec<Mat<f64>> {
        (0..nsets).map(|s| Mat::from_fn(r[s].nrows(), r[s].ncols(), |p, q| r[s][(p, q)] / diag[s][(p, q)])).collect()
    };
    let apply = |k: &[Mat<f64>], v: &[Mat<f64>; 2]| -> Vec<Mat<f64>> {
        (0..nsets).map(|s| o.conditions(s, &OpenOrbitals::antisym(&k[s]), v, None)).collect()
    };
    let response = |ks: &[&Vec<Mat<f64>>], vresp: &mut ColumnResponse| {
        let cols: Vec<[Mat<f64>; 2]> =
            ks.iter().map(|k| o.columns(&k.iter().map(OpenOrbitals::antisym).collect::<Vec<_>>())).collect();
        vresp(&cols)
    };
    let sub = |a: &[Mat<f64>], b: &[Mat<f64>], f: f64| -> Vec<Mat<f64>> {
        a.iter().zip(b).map(|(a, b)| a - b * faer::Scale(f)).collect()
    };
    // Start from the uncoupled solution.
    let mut k: Vec<Vec<Mat<f64>>> = rhs.iter().map(|r| precondition(r)).collect();
    let mut vk = response(&k.iter().collect::<Vec<_>>(), &mut vresp)?;
    calls += 1;
    let mut r: Vec<Vec<Mat<f64>>> = (0..nx).map(|x| sub(&rhs[x], &apply(&k[x], &vk[x]), 1.0)).collect();
    let mut z: Vec<Vec<Mat<f64>>> = r.iter().map(|r| precondition(r)).collect();
    let mut pdir = z.clone();
    let mut rz: Vec<f64> = (0..nx).map(|x| o.dot(&r[x], &z[x])).collect();
    let mut active: Vec<usize> = (0..nx).filter(|&x| o.max_abs(&r[x]) >= tol).collect();
    let mut iterations = 0;
    while !active.is_empty() {
        iterations += 1;
        if iterations > 100 {
            return Err("coupled-perturbed equations did not converge in 100 iterations".to_string());
        }
        let vp = response(&active.iter().map(|&x| &pdir[x]).collect::<Vec<_>>(), &mut vresp)?;
        calls += 1;
        for (i, &x) in active.iter().enumerate() {
            let ap = apply(&pdir[x], &vp[i]);
            let alpha = rz[x] / o.dot(&pdir[x], &ap);
            k[x] = sub(&k[x], &pdir[x], -alpha);
            for c in 0..2 {
                vk[x][c] += &vp[i][c] * faer::Scale(alpha);
            }
            r[x] = sub(&r[x], &ap, alpha);
            z[x] = precondition(&r[x]);
            let rz_new = o.dot(&r[x], &z[x]);
            pdir[x] = sub(&z[x], &pdir[x], -rz_new / rz[x]);
            rz[x] = rz_new;
        }
        active.retain(|&x| o.max_abs(&r[x]) >= tol);
    }
    // The Hessian from U = Ū + κ − κᵀ and v[U] = v[Ū] + v[κ − κᵀ].
    let u: Vec<[Mat<f64>; 2]> = (0..nx)
        .map(|x| o.columns(&(0..nsets).map(|s| &ubar[x][s] + OpenOrbitals::antisym(&k[x][s])).collect::<Vec<_>>()))
        .collect();
    let v: Vec<[Mat<f64>; 2]> = (0..nx).map(|x| [0, 1].map(|c| &v0[x][c] + &vk[x][c])).collect();
    // Y^x_c = F_c^(x) − F_c n S^x − S^x n F_c on the occupied columns.
    let y: Vec<[Mat<f64>; 2]> = (0..nx)
        .map(|x| {
            [0, 1].map(|c| {
                let (s, n) = o.chans[c];
                let (f, sx) = (&o.fmo[c], &s1[x][s]);
                let fs = f.subcols(0, n) * sx.subrows(0, n).subcols(0, n);
                let sf = sx.subcols(0, n) * f.subrows(0, n).subcols(0, n);
                &f1[x][c] - fs - sf
            })
        })
        .collect();
    let mut h = Mat::<f64>::zeros(nx, nx);
    for xi in 0..nx {
        for yi in 0..nx {
            let mut t = 0.0;
            for c in 0..2 {
                let (s, n) = o.chans[c];
                let sx = &s1[xi][s];
                for i in 0..n {
                    for q in 0..o.nmo() {
                        t += 2.0 * u[yi][c][(q, i)] * y[xi][c][(q, i)];
                    }
                    for j in 0..n {
                        t -= sx[(j, i)] * (f1[yi][c][(j, i)] + v[yi][c][(j, i)]);
                    }
                }
            }
            h[(xi, yi)] = t - 2.0 * o.dot(&k[xi], &r[yi]);
        }
    }
    Ok((Mat::from_fn(nx, nx, |a, b| 0.5 * (h[(a, b)] + h[(b, a)])), calls))
}

#[cfg(test)]
mod tests {
    use crate::input::Reference;
    use crate::planner::{Accuracy, Kind, Planner, Steering, Value};

    /// The Hessian of water (no symmetry, cc-pVDZ) with its molecule solved as `reference`.
    fn hessian(reference: Reference, accuracy: Accuracy, force: &[&str]) -> faer::Mat<f64> {
        let text = "hf/cc-pvdz\n0 1\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0.1 -0.7572 -0.4692\n";
        let request = crate::input::parse(text).unwrap();
        let mut given = request.given().unwrap();
        for (_, v) in given.iter_mut() {
            if let Value::Molecule(m) = v {
                m.reference = reference;
            }
        }
        let edges = crate::edges();
        let steering = Steering { force: force.iter().map(|s| s.to_string()).collect(), ..Steering::default() };
        let planner = Planner::new(&edges, accuracy, u64::MAX, &steering).unwrap();
        let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
        let plan = planner.solve(&shapes, &[Kind::Hessian]).unwrap();
        let Value::Hessian { hessian, .. } = planner.execute(&plan, given).unwrap().pop().unwrap().1 else { panic!() };
        hessian
    }

    /// A closed shell solved as an open one (ROHF and UHF singlets, the spins equal) has the RHF
    /// Hessian, exact and fitted: the open-shell response reduces to the closed-shell one.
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
