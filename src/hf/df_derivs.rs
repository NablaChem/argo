//! Two-electron parts of RHF energy derivatives with density-fitted J and K (Coulomb metric,
//! robust fitting), consistent with the fitted energy that `hf.jk.df` gives.
//!
//! With three-index integrals T_P,μν = (P|μν), the metric V = (P|Q), d = T·D, c = V⁻¹ d,
//! T_P,ij = (P|ij) over occupied orbitals and Z = V⁻¹ T, the two-electron energy is
//! E₂ = ½ dᵀ c − Σ_ij T_ijᵀ Z_ij. At fixed orbitals
//!
//! E₂^x = Σ (P|μν)^x Γ3_P,μν + Σ V^x_PQ Γ2_PQ, Γ3 = c_P D_μν − 2 Σ_ij Z_P,ij C_μi C_νj,
//! Γ2 = −½ c cᵀ + Σ_ij Z_ij Z_ijᵀ,
//!
//! and, with u^x = d^x − V^x c and w^x_ij = t^x_ij − V^x Z_ij (t^x_ij = (P|ij)^x),
//!
//! E₂^{xy} = Σ (P|μν)^{xy} Γ3 + Σ V^{xy} Γ2 + u^xᵀ V⁻¹ u^y − 2 Σ_ij w^x_ijᵀ V⁻¹ w^y_ij.
//!
//! The derivative of the two-electron Fock matrix at fixed orbitals, in the MO basis, is
//! G^x_pi = (P|pi)^x c + (P|pi)ᵀ V⁻¹ u^x − Σ_j [(P|pj)^x Z_ij + Z_pj w^x_ij]. Three-index
//! integrals are (μν|P·1) quartets with a unit shell (exponent 0) on the auxiliary side, so
//! the derivative engine of the four-index integrals serves them unchanged.

use faer::linalg::matmul::matmul;
use faer::linalg::triangular_solve::{solve_lower_triangular_in_place, solve_upper_triangular_in_place};
use faer::{Accum, Mat, MatMut, MatRef, Par};

use super::derivs::add_hessian;
use crate::integrals::deriv::{self, Work};
pub use crate::integrals::DfDirect as Fitting;
use crate::integrals::EriWork;

/// MO quantities of the fitted energy.
pub struct Fitted {
    pub nmo: usize,
    pub nocc: usize,
    /// B = L⁻¹ (P|pq) for p all MOs (occupied only for the gradient), q occupied: naux × nmo·nocc
    /// column-major, column p·nocc + q.
    pub bpo: Vec<f64>,
    /// Z = V⁻¹ (P|ij), occupied block only, same layout.
    zpo: Vec<f64>,
    /// L⁻¹ (P|ab) over virtual orbitals: naux × nvir², column a·nvir + b (Hessian only).
    pub bvv: Vec<f64>,
    /// c = V⁻¹ d.
    c: Vec<f64>,
}

/// Open shells: the MO quantities of the fitted energy (see [`Fitting::fitted_open`]).
pub struct FittedOpen {
    /// Per spin: occupied orbitals and Z_σ = V⁻¹ (P|ij)_σ (naux × nocc², column i·nocc + j).
    spins: Vec<(usize, Vec<f64>)>,
    /// c = V⁻¹ d, d_P = (P|D) for the total density.
    c: Vec<f64>,
}

/// What [`Fitting::hessian_part`] gives for a batch of atoms.
pub struct HessianPart {
    /// Hessian terms (3N × 3N) without the products of û and ŵ.
    pub hess: Mat<f64>,
    /// Fock derivatives G^x (nmo × nocc) of the batch's coordinates.
    pub g: Vec<Mat<f64>>,
    /// û (naux × coordinates of the batch, column-major).
    pub u: Vec<f64>,
    /// ŵ (naux × (coordinates · np), column-major, packed pairs with weights).
    pub w: Vec<f64>,
}

/// Cᵀ M for every M.
fn response_to_mo(c: &Mat<f64>, ms: &[Mat<f64>]) -> Vec<Mat<f64>> {
    let par = faer::get_global_parallelism();
    ms.iter()
        .map(|x| {
            let mut r = Mat::<f64>::zeros(c.ncols(), x.ncols());
            matmul(r.as_mut(), Accum::Replace, c.transpose(), x, 1.0, par);
            r
        })
        .collect()
}

fn view(v: &[f64], r: usize, c: usize) -> MatRef<'_, f64> {
    MatRef::from_column_major_slice(v, r, c)
}

fn view_mut(v: &mut [f64], r: usize, c: usize) -> MatMut<'_, f64> {
    MatMut::from_column_major_slice_mut(v, r, c)
}

/// Packed index of the occupied pair i ≤ j and its weight √2 off the diagonal, so that sums over
/// all ordered pairs become plain dot products.
fn packed(nocc: usize) -> Vec<(usize, usize, f64)> {
    (0..nocc)
        .flat_map(|i| (i..nocc).map(move |j| (i, j, if i == j { 1.0 } else { std::f64::consts::SQRT_2 })))
        .collect()
}

impl Fitting {
    /// The MO quantities of the fitted energy: (P|pq) for p over all MOs with `all_rows` (else
    /// the occupied block only, all the gradient needs), the virtual–virtual block only with `vv`.
    pub fn fitted(&self, cmat: &Mat<f64>, nocc: usize, all_rows: bool, vv: bool) -> Fitted {
        let (n, nmo, naux) = (self.basis.nbf, cmat.ncols(), self.naux);
        let nvir = nmo - nocc;
        let prows = if all_rows || vv { nmo } else { nocc };
        let (npo, nvv) = (prows * nocc, if vv { nvir * nvir } else { 0 });
        let mut tpo = vec![0.0; naux * npo];
        let mut tvv = vec![0.0; naux * nvv];
        {
            let (opo, ovv) = (crate::par::Disjoint::new(&mut tpo), crate::par::Disjoint::new(&mut tvv));
            crate::par::for_each_with(
                self.ap.len(),
                || (EriWork::default(), Vec::new()),
                |(w, block), p| {
                    let ms = self.ao_blocks(p, w, block);
                    let cols = if vv { nmo } else { nocc };
                    for (k, m) in ms.iter().enumerate() {
                        let pf = self.astart[p] + k;
                        let mut x = Mat::<f64>::zeros(n, cols);
                        matmul(x.as_mut(), Accum::Replace, m, cmat.subcols(0, cols), 1.0, Par::Seq);
                        let mut po = Mat::<f64>::zeros(prows, nocc);
                        matmul(
                            po.as_mut(),
                            Accum::Replace,
                            cmat.subcols(0, prows).transpose(),
                            x.subcols(0, nocc),
                            1.0,
                            Par::Seq,
                        );
                        for q in 0..nocc {
                            for r in 0..prows {
                                // SAFETY: row pf of the column-major arrays is this item's alone.
                                unsafe { opo.write((r * nocc + q) * naux + pf, po[(r, q)]) };
                            }
                        }
                        if vv {
                            let mut ab = Mat::<f64>::zeros(nvir, nvir);
                            matmul(
                                ab.as_mut(),
                                Accum::Replace,
                                cmat.subcols(nocc, nvir).transpose(),
                                x.subcols(nocc, nvir),
                                1.0,
                                Par::Seq,
                            );
                            for a in 0..nvir {
                                for b in 0..nvir {
                                    unsafe { ovv.write((a * nvir + b) * naux + pf, ab[(a, b)]) };
                                }
                            }
                        }
                    }
                },
            );
        }
        let par = faer::get_global_parallelism();
        let d: Vec<f64> =
            (0..naux).map(|p| 2.0 * (0..nocc).map(|i| tpo[(i * nocc + i) * naux + p]).sum::<f64>()).collect();
        let mut c = d;
        solve_lower_triangular_in_place(self.l.as_ref(), view_mut(&mut c, naux, 1), par);
        solve_upper_triangular_in_place(self.l.transpose(), view_mut(&mut c, naux, 1), par);
        let mut bpo = tpo;
        solve_lower_triangular_in_place(self.l.as_ref(), view_mut(&mut bpo, naux, npo), par);
        // Z is needed on the occupied block only (the first nocc² columns).
        let mut zpo = bpo[..naux * nocc * nocc].to_vec();
        solve_upper_triangular_in_place(self.l.transpose(), view_mut(&mut zpo, naux, nocc * nocc), par);
        let mut bvv = tvv;
        if vv {
            solve_lower_triangular_in_place(self.l.as_ref(), view_mut(&mut bvv, naux, nvv), par);
        }
        Fitted { nmo, nocc, bpo, zpo, bvv, c }
    }

    /// Γ3 of the functions of aux shell p (n × n each): c_P D − 2 C_o Z_P,oo C_oᵀ.
    fn gamma3(&self, p: usize, f: &Fitted, cmat: &Mat<f64>, d: &Mat<f64>) -> Vec<Mat<f64>> {
        let (n, nocc, naux) = (self.basis.nbf, f.nocc, self.naux);
        let co = cmat.subcols(0, nocc);
        (0..self.nf(p))
            .map(|k| {
                let pf = self.astart[p] + k;
                let z = Mat::from_fn(nocc, nocc, |i, j| f.zpo[(i * nocc + j) * naux + pf]);
                let mut cz = Mat::<f64>::zeros(n, nocc);
                matmul(cz.as_mut(), Accum::Replace, co, &z, 1.0, Par::Seq);
                let mut g = Mat::from_fn(n, n, |a, b| f.c[pf] * d[(a, b)]);
                matmul(g.as_mut(), Accum::Add, &cz, co.transpose(), -2.0, Par::Seq);
                g
            })
            .collect()
    }

    /// Γ of quartet (orbital pair ib | aux shell p) times the pair's degeneracy.
    fn gamma_block(&self, ib: usize, p: usize, g3: &[Mat<f64>], out: &mut Vec<f64>) {
        let pi = &self.orbital.pairs()[ib];
        let deg = if pi.a == pi.b { 1.0 } else { 2.0 };
        out.clear();
        for i in 0..pi.nfa {
            for j in 0..pi.nfb {
                for g in g3.iter().take(self.nf(p)) {
                    out.push(deg * g[(pi.start_a + i, pi.start_b + j)]);
                }
            }
        }
    }

    /// Atoms of the centers a, b, c, d of quartet (orbital pair ib | aux shell p).
    fn atoms(&self, ib: usize, p: usize) -> [usize; 4] {
        let pi = &self.orbital.pairs()[ib];
        [self.basis.shells[pi.a].atom, self.basis.shells[pi.b].atom, self.aatom[p], self.aatom[p]]
    }

    /// Γ2 = −½ c cᵀ + Σ_ij Z_ij Z_ijᵀ.
    fn gamma2(&self, f: &Fitted) -> Mat<f64> {
        let (naux, nocc) = (self.naux, f.nocc);
        let zoo = view(&f.zpo[..naux * nocc * nocc], naux, nocc * nocc);
        let mut g = Mat::from_fn(naux, naux, |p, q| -0.5 * f.c[p] * f.c[q]);
        matmul(g.as_mut(), Accum::Add, zoo, zoo.transpose(), 1.0, faer::get_global_parallelism());
        g
    }

    /// Metric block (P|Q) of aux shells p, q of Γ2, times the degeneracy.
    fn gamma2_block(&self, g2: &Mat<f64>, p: usize, q: usize, out: &mut Vec<f64>) {
        let deg = if p == q { 1.0 } else { 2.0 };
        out.clear();
        for i in 0..self.nf(p) {
            for j in 0..self.nf(q) {
                out.push(deg * g2[(self.astart[p] + i, self.astart[q] + j)]);
            }
        }
    }

    /// Two-electron part of the energy gradient (x = 3·atom + dir).
    pub fn gradient(&self, f: &Fitted, cmat: &Mat<f64>, d: &Mat<f64>, natm: usize, threshold: f64) -> Vec<f64> {
        self.gradient_with(natm, threshold, |p| self.gamma3(p, f, cmat, d), &self.gamma2(f))
    }

    /// Open shells: the MO quantities of the fitted energy over the occupied orbitals `cs` of each
    /// spin (orbitals, occupied count).
    pub fn fitted_open(&self, cs: [(&Mat<f64>, usize); 2]) -> FittedOpen {
        let naux = self.naux;
        let par = faer::get_global_parallelism();
        let mut t: Vec<Vec<f64>> = cs.iter().map(|&(_, no)| vec![0.0; naux * no * no]).collect();
        {
            let outs: Vec<crate::par::Disjoint<f64>> = t.iter_mut().map(|v| crate::par::Disjoint::new(v)).collect();
            crate::par::for_each_with(
                self.ap.len(),
                || (EriWork::default(), Vec::new()),
                |(w, block), p| {
                    let ms = self.ao_blocks(p, w, block);
                    for (k, m) in ms.iter().enumerate() {
                        let pf = self.astart[p] + k;
                        for (&(c, no), out) in cs.iter().zip(&outs) {
                            let co = c.subcols(0, no);
                            let oo = co.transpose() * (m * co);
                            for i in 0..no {
                                for j in 0..no {
                                    // SAFETY: row pf of the column-major arrays is this item's alone.
                                    unsafe { out.write((i * no + j) * naux + pf, oo[(i, j)]) };
                                }
                            }
                        }
                    }
                },
            );
        }
        // d = Σ_σ Σ_i (P|ii)_σ, c = V⁻¹ d, Z_σ = V⁻¹ T_σ.
        let mut c: Vec<f64> = (0..naux)
            .map(|p| cs.iter().zip(&t).map(|(&(_, no), ts)| (0..no).map(|i| ts[(i * no + i) * naux + p]).sum::<f64>()).sum())
            .collect();
        solve_lower_triangular_in_place(self.l.as_ref(), view_mut(&mut c, naux, 1), par);
        solve_upper_triangular_in_place(self.l.transpose(), view_mut(&mut c, naux, 1), par);
        let spins = cs
            .iter()
            .zip(t)
            .map(|(&(_, no), mut z)| {
                solve_lower_triangular_in_place(self.l.as_ref(), view_mut(&mut z, naux, no * no), par);
                solve_upper_triangular_in_place(self.l.transpose(), view_mut(&mut z, naux, no * no), par);
                (no, z)
            })
            .collect();
        FittedOpen { spins, c }
    }

    /// Open shells: two-electron part of the energy gradient for the total density `d` and the
    /// occupied orbitals `cs` of each spin, with E₂ = ½ dᵀc − ½ Σ_σ Σ_ij T^σ_ijᵀ Z^σ_ij:
    /// Γ3 = c_P D − Σ_σ C_σ Z^σ_P C_σᵀ, Γ2 = −½ c cᵀ + ½ Σ_σ Σ_ij Z^σ_ij Z^σ_ijᵀ.
    pub fn gradient_open(
        &self,
        f: &FittedOpen,
        cs: [(&Mat<f64>, usize); 2],
        d: &Mat<f64>,
        natm: usize,
        threshold: f64,
    ) -> Vec<f64> {
        let (n, naux) = (self.basis.nbf, self.naux);
        let gamma3 = |p: usize| -> Vec<Mat<f64>> {
            (0..self.nf(p))
                .map(|k| {
                    let pf = self.astart[p] + k;
                    let mut g = Mat::from_fn(n, n, |a, b| f.c[pf] * d[(a, b)]);
                    for (&(c, no), (_, z)) in cs.iter().zip(&f.spins) {
                        let co = c.subcols(0, no);
                        let zp = Mat::from_fn(no, no, |i, j| z[(i * no + j) * naux + pf]);
                        let cz = co * &zp;
                        matmul(g.as_mut(), Accum::Add, &cz, co.transpose(), -1.0, Par::Seq);
                    }
                    g
                })
                .collect()
        };
        let mut g2 = Mat::from_fn(naux, naux, |p, q| -0.5 * f.c[p] * f.c[q]);
        for (no, z) in &f.spins {
            let zv = view(z, naux, no * no);
            matmul(g2.as_mut(), Accum::Add, zv, zv.transpose(), 0.5, faer::get_global_parallelism());
        }
        self.gradient_with(natm, threshold, gamma3, &g2)
    }

    /// The gradient from Γ3 (per auxiliary shell, `gamma3`) and Γ2 (`g2`).
    fn gradient_with(
        &self,
        natm: usize,
        threshold: f64,
        gamma3: impl Fn(usize) -> Vec<Mat<f64>> + Sync,
        g2: &Mat<f64>,
    ) -> Vec<f64> {
        let m = 3 * natm;
        let add9 = |grad: &mut [f64], g3: &[f64; 9], atoms: &[usize; 4]| {
            for c in 0..3 {
                for k in 0..3 {
                    grad[3 * atoms[c] + k] += g3[3 * c + k];
                }
            }
        };
        let (mut grad, _, _) = crate::par::accumulate(
            self.ap.len(),
            || (vec![0.0; m], Work::default(), Vec::new()),
            |(grad, w, gamma), p| {
                let g3 = gamma3(p);
                for ib in self.kept(p) {
                    if self.orbital.pairs()[ib].bound * self.qaux[p] < threshold {
                        continue;
                    }
                    self.gamma_block(ib, p, &g3, gamma);
                    let v = deriv::first_contracted(self.orbital.pair(ib), &self.ap[p], gamma, w);
                    add9(grad, &v, &self.atoms(ib, p));
                }
            },
            |a, b| crate::par::add_into(&mut a.0, &b.0),
        );
        let (metric, _, _) = crate::par::accumulate(
            self.ap.len(),
            || (vec![0.0; m], Work::default(), Vec::new()),
            |(grad, w, gamma), p| {
                for q in 0..=p {
                    self.gamma2_block(g2, p, q, gamma);
                    let v = deriv::first_contracted(&self.ap[p], &self.ap[q], gamma, w);
                    add9(grad, &v, &[self.aatom[p], self.aatom[p], self.aatom[q], self.aatom[q]]);
                }
            },
            |a, b| crate::par::add_into(&mut a.0, &b.0),
        );
        crate::par::add_into(&mut grad, &metric);
        grad
    }

    /// Two-electron part of the Hessian at fixed orbitals (3N × 3N), and the two-electron Fock
    /// derivatives in the MO basis G^x (nmo × nocc), for every coordinate.
    pub fn hessian(
        &self,
        f: &Fitted,
        cmat: &Mat<f64>,
        d: &Mat<f64>,
        natm: usize,
        threshold: f64,
    ) -> (Mat<f64>, Vec<Mat<f64>>) {
        let mut part = self.hessian_part(f, cmat, d, natm, 0..natm, true, threshold);
        let par = faer::get_global_parallelism();
        let (m, naux) = (3 * natm, self.naux);
        let np = packed(f.nocc).len();
        let u = view(&part.u, naux, m);
        matmul(part.hess.as_mut(), Accum::Add, u.transpose(), u, 1.0, par);
        let wrows = MatRef::from_row_major_slice(&part.w, m, naux * np);
        matmul(part.hess.as_mut(), Accum::Add, wrows, wrows.transpose(), -2.0, par);
        (part.hess, part.g)
    }

    /// For the coordinates of `atoms`: their Fock derivatives G^x, û^x (naux each) and ŵ^x
    /// (naux·np each, packed), and the Hessian terms that need no other coordinate's û or ŵ
    /// (with `second`, the second-derivative integral terms for all coordinates; the caller adds
    /// ûᵀû − 2 Σ ŵᵀŵ over pairs of coordinates).
    #[allow(clippy::too_many_arguments)]
    pub fn hessian_part(
        &self,
        f: &Fitted,
        cmat: &Mat<f64>,
        d: &Mat<f64>,
        natm: usize,
        atoms: std::ops::Range<usize>,
        second: bool,
        threshold: f64,
    ) -> HessianPart {
        let (n, naux, nocc, nmo) = (self.basis.nbf, self.naux, f.nocc, f.nmo);
        let m = 3 * natm;
        let mb = 3 * atoms.len();
        let a0 = atoms.start;
        let pk = packed(nocc);
        let np = pk.len();
        let par = faer::get_global_parallelism();
        let co = cmat.subcols(0, nocc);

        // Orbital functions of each atom, a range (shells are grouped by atom).
        let mut range = vec![(0usize, 0usize); natm];
        for sh in &self.basis.shells {
            let (lo, hi) = (sh.start, sh.start + sh.nctr * (2 * sh.l + 1));
            let r = &mut range[sh.atom];
            *r = if r.1 == r.0 { (lo, hi) } else { (r.0.min(lo), r.1.max(hi)) };
        }
        let total: usize = range.iter().map(|r| r.1 - r.0).sum();
        assert_eq!(total, n, "orbital functions of an atom must be contiguous");

        // d^x (naux × m) and t^x (naux × m·np, packed and weighted), column-major; the Fock
        // derivatives are gathered in the AO basis as GA^x = Σ_P X^x_P (c_P − Z_P), X^x_P =
        // (P|μν)^x C_o, and G^x = Cᵀ GA^x at the end.
        let mut dx = vec![0.0; naux * mb];
        let mut tx = vec![0.0; naux * mb * np];
        let (h3c, ga) = {
            let (odx, otx) = (crate::par::Disjoint::new(&mut dx), crate::par::Disjoint::new(&mut tx));
            let (h, ga, _, _, _) = crate::par::accumulate(
                self.ap.len(),
                || (vec![0.0; m * m], vec![Mat::<f64>::zeros(n, nocc); mb], Work::default(), Vec::new(), Vec::new()),
                |(h, ga, w, gamma, d1), p| {
                    let fp = self.nf(p);
                    let g3 = if second { self.gamma3(p, f, cmat, d) } else { Vec::new() };
                    // R_k (one per function and direction): ∂(P|μν)/∂(center of μ)_k. The
                    // derivative for an atom is R + Rᵀ over the rows of its functions, and for
                    // the auxiliary center −(R + Rᵀ) (translational invariance).
                    let mut r = vec![Mat::<f64>::zeros(n, n); 3 * fp];
                    for ib in self.kept(p) {
                        let pi = &self.orbital.pairs()[ib];
                        if pi.bound * self.qaux[p] < threshold {
                            continue;
                        }
                        if second {
                            self.gamma_block(ib, p, &g3, gamma);
                            let h9 = deriv::second_contracted_and_first(self.orbital.pair(ib), &self.ap[p], gamma, w, d1);
                            add_hessian(h, m, &h9, &self.atoms(ib, p));
                        } else {
                            deriv::first(self.orbital.pair(ib), &self.ap[p], w, d1);
                        }
                        let nq = pi.nfa * pi.nfb * fp;
                        for k in 0..3 {
                            let (da, db) = (&d1[k * nq..][..nq], &d1[(3 + k) * nq..][..nq]);
                            for i in 0..pi.nfa {
                                for j in 0..pi.nfb {
                                    let (mu, nu) = (pi.start_a + i, pi.start_b + j);
                                    for pf in 0..fp {
                                        let idx = (i * pi.nfb + j) * fp + pf;
                                        let rk = &mut r[k * fp + pf];
                                        rk[(mu, nu)] += da[idx];
                                        // Within one shell the block holds both orders already.
                                        if pi.a != pi.b {
                                            rk[(nu, mu)] += db[idx];
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let ap_atom = self.aatom[p];
                    let (mut y1, mut y2) = (Mat::<f64>::zeros(n, nocc), Mat::<f64>::zeros(n, nocc));
                    let mut mm = Mat::<f64>::zeros(nocc, nocc);
                    let mut tt = vec![Mat::<f64>::zeros(nocc, nocc); natm];
                    for pf in 0..fp {
                        let pg = self.astart[p] + pf;
                        let wm = Mat::from_fn(
                            nocc,
                            nocc,
                            |i, j| if i == j { f.c[pg] } else { 0.0 } - f.zpo[(i * nocc + j) * naux + pg],
                        );
                        for k in 0..3 {
                            let rk = &r[k * fp + pf];
                            matmul(y1.as_mut(), Accum::Replace, rk, co, 1.0, Par::Seq);
                            for (a, &(lo, hi)) in range.iter().enumerate() {
                                if !atoms.contains(&a) {
                                    continue;
                                }
                                let x = 3 * (a - a0) + k;
                                if hi == lo {
                                    tt[a].fill(0.0);
                                    continue;
                                }
                                let (ca, ya) = (co.subrows(lo, hi - lo), y1.subrows(lo, hi - lo));
                                // t^x = M + Mᵀ with M = C_o[a]ᵀ (R C_o)[a].
                                matmul(mm.as_mut(), Accum::Replace, ca.transpose(), ya, 1.0, Par::Seq);
                                tt[a] = Mat::from_fn(nocc, nocc, |i, j| mm[(i, j)] + mm[(j, i)]);
                                // GA^x += (R C_o)[a] W on the rows of a, and R[a]ᵀ (C_o[a] W).
                                let mut cw = Mat::<f64>::zeros(hi - lo, nocc);
                                matmul(cw.as_mut(), Accum::Replace, ca, &wm, 1.0, Par::Seq);
                                let gx = &mut ga[x];
                                matmul(gx.as_mut().subrows_mut(lo, hi - lo), Accum::Add, ya, &wm, 1.0, Par::Seq);
                                matmul(
                                    gx.as_mut(),
                                    Accum::Add,
                                    rk.subrows(lo, hi - lo).transpose(),
                                    &cw,
                                    1.0,
                                    Par::Seq,
                                );
                            }
                            // The auxiliary center: −(R + Rᵀ) C_o.
                            if atoms.contains(&ap_atom) {
                            matmul(y2.as_mut(), Accum::Replace, rk.transpose(), co, 1.0, Par::Seq);
                            y2 += &y1;
                            matmul(mm.as_mut(), Accum::Replace, co.transpose(), &y1, 1.0, Par::Seq);
                            let tp = &mut tt[ap_atom];
                            for i in 0..nocc {
                                for j in 0..nocc {
                                    tp[(i, j)] -= mm[(i, j)] + mm[(j, i)];
                                }
                            }
                            matmul(ga[3 * (ap_atom - a0) + k].as_mut(), Accum::Add, &y2, &wm, -1.0, Par::Seq);
                            }
                            for (a, t) in tt.iter().enumerate() {
                                if !atoms.contains(&a) {
                                    continue;
                                }
                                let x = 3 * (a - a0) + k;
                                let dsum = 2.0 * (0..nocc).map(|i| t[(i, i)]).sum::<f64>();
                                // SAFETY: row pg of the column-major arrays is this item's alone.
                                unsafe {
                                    odx.write(x * naux + pg, dsum);
                                    for (ij, &(i, j, s)) in pk.iter().enumerate() {
                                        otx.write((x * np + ij) * naux + pg, s * t[(i, j)]);
                                    }
                                }
                            }
                        }
                    }
                },
                |a, b| {
                    crate::par::add_into(&mut a.0, &b.0);
                    for (x, y) in a.1.iter_mut().zip(&b.1) {
                        *x += y;
                    }
                },
            );
            (h, ga)
        };
        let mut g = response_to_mo(cmat, &ga);
        let mut hess = Mat::from_fn(m, m, |i, j| h3c[i * m + j]);

        // Metric: second derivatives with Γ2, and first derivatives ∂(P|Q)/∂P_k as dv[k] (P, Q).
        let g2 = self.gamma2(f);
        let rows = crate::par::map(self.ap.len(), |p| {
            let (mut w, mut gamma, mut d1) = (Work::default(), Vec::new(), Vec::new());
            let mut h = vec![0.0; m * m];
            let mut dvp = vec![0.0; 3 * self.nf(p) * naux];
            for q in 0..self.ap.len() {
                let (fp, fq) = (self.nf(p), self.nf(q));
                if second && q <= p {
                    self.gamma2_block(&g2, p, q, &mut gamma);
                    let h9 = deriv::second_contracted(&self.ap[p], &self.ap[q], &gamma, &mut w);
                    add_hessian(&mut h, m, &h9, &[self.aatom[p], self.aatom[p], self.aatom[q], self.aatom[q]]);
                }
                deriv::first(&self.ap[p], &self.ap[q], &mut w, &mut d1);
                for k in 0..3 {
                    for i in 0..fp {
                        for j in 0..fq {
                            dvp[(k * fp + i) * naux + self.astart[q] + j] = d1[k * fp * fq + i * fq + j];
                        }
                    }
                }
            }
            (h, dvp)
        });
        let mut dv = vec![Mat::<f64>::zeros(naux, naux); 3];
        for (p, (h, dvp)) in rows.iter().enumerate() {
            for (x, v) in h.iter().enumerate() {
                hess[(x / m, x % m)] += v;
            }
            let fp = self.nf(p);
            for k in 0..3 {
                for i in 0..fp {
                    for q in 0..naux {
                        dv[k][(self.astart[p] + i, q)] = dvp[(k * fp + i) * naux + q];
                    }
                }
            }
        }

        // u^x = d^x − V^x c and w^x = t^x − V^x Z (packed), with V^x = R + Rᵀ, R the rows of the
        // auxiliary functions on the atom of x.
        let zp = Mat::from_fn(naux, np, |pg, ij| {
            let (i, j, s) = pk[ij];
            s * f.zpo[(i * nocc + j) * naux + pg]
        });
        let on_atom: Vec<Vec<usize>> = (0..natm)
            .map(|a| {
                (0..self.ap.len())
                    .filter(|&p| self.aatom[p] == a)
                    .flat_map(|p| self.astart[p]..self.astart[p] + self.nf(p))
                    .collect()
            })
            .collect();
        {
            let mut uview = view_mut(&mut dx, naux, mb);
            let mut wview = view_mut(&mut tx, naux, mb * np);
            for a in atoms.clone() {
                let rows = &on_atom[a];
                if rows.is_empty() {
                    continue;
                }
                let za = Mat::from_fn(rows.len(), np, |r, ij| zp[(rows[r], ij)]);
                for k in 0..3 {
                    let x = 3 * (a - a0) + k;
                    let r = Mat::from_fn(rows.len(), naux, |i, q| dv[k][(rows[i], q)]);
                    for (i, &pg) in rows.iter().enumerate() {
                        let s: f64 = (0..naux).map(|q| r[(i, q)] * f.c[q]).sum();
                        uview[(pg, x)] -= s;
                    }
                    for q in 0..naux {
                        let s: f64 = (0..rows.len()).map(|i| r[(i, q)] * f.c[rows[i]]).sum();
                        uview[(q, x)] -= s;
                    }
                    let mut wx = wview.as_mut().subcols_mut(x * np, np);
                    matmul(wx.as_mut(), Accum::Add, r.transpose(), &za, -1.0, par);
                    let mut rz = Mat::<f64>::zeros(rows.len(), np);
                    matmul(rz.as_mut(), Accum::Replace, &r, &zp, 1.0, par);
                    for (i, &pg) in rows.iter().enumerate() {
                        for ij in 0..np {
                            wx[(pg, ij)] -= rz[(i, ij)];
                        }
                    }
                }
            }
        }
        // û = L⁻¹ u, ŵ = L⁻¹ w.
        solve_lower_triangular_in_place(self.l.as_ref(), view_mut(&mut dx, naux, mb), par);
        solve_lower_triangular_in_place(self.l.as_ref(), view_mut(&mut tx, naux, mb * np), par);
        let u = view(&dx, naux, mb);

        // G^x += Σ_P B_P,pi û^x_P − Σ_P,j B_P,pj ŵ^x_P,ij.
        let b = view(&f.bpo, naux, nmo * nocc);
        let mut bu = Mat::<f64>::zeros(nmo * nocc, mb);
        matmul(bu.as_mut(), Accum::Replace, b.transpose(), u, 1.0, par);
        let brows = MatRef::from_row_major_slice(&f.bpo, nmo, nocc * naux);
        let mut pos = vec![vec![0usize; nocc]; nocc];
        for (ij, &(i, j, _)) in pk.iter().enumerate() {
            pos[i][j] = ij;
            pos[j][i] = ij;
        }
        // ŵ^x unpacked to nocc × (nocc·naux), one coordinate at a time.
        let mut wfull = Mat::<f64>::zeros(nocc, nocc * naux);
        for x in 0..mb {
            for p in 0..nmo {
                for i in 0..nocc {
                    g[x][(p, i)] += bu[(p * nocc + i, x)];
                }
            }
            for col in 0..nocc * naux {
                let (j, pg) = (col / naux, col % naux);
                for i in 0..nocc {
                    let (_, _, s) = pk[pos[i][j]];
                    wfull[(i, col)] = tx[(x * np + pos[i][j]) * naux + pg] / s;
                }
            }
            matmul(g[x].as_mut(), Accum::Add, brows, wfull.transpose(), -1.0, par);
        }
        HessianPart { hess, g, u: dx, w: tx }
    }
}
