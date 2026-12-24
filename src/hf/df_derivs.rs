//! Two-electron parts of Hartree-Fock energy derivatives with density-fitted J and K (Coulomb
//! metric, robust fitting), consistent with the fitted energy that `hf.jk.df` gives.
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
//!
//! Open shells have the exchange of each spin σ (orbitals C_σ, n_σ occupied) instead of that of
//! the doubly occupied orbitals: with *channels* of exchange weight κ (2 for the closed shell, 1
//! per spin), d = Σ κ tr T, E₂ = ½ dᵀ c − ½ Σ κ Σ_ij T_ijᵀ Z_ij, so Γ3 = c_P D − Σ κ C Z_P Cᵀ,
//! Γ2 = −½ c cᵀ + ½ Σ κ Z Zᵀ, the products of w carry −Σ κ, and each spin has its Fock
//! derivative G^x_σ = J^x − K^x[D_σ] (the formula above with that spin's quantities).

use super::orbitals::Channel;
use faer::linalg::matmul::matmul;
use faer::linalg::triangular_solve::{solve_lower_triangular_in_place, solve_upper_triangular_in_place};
use faer::{Accum, Mat, MatMut, MatRef, Par, Scale};

use super::derivs::add_hessian;
pub use crate::integrals::DfDirect as Fitting;
use crate::integrals::EriWork;
use crate::integrals::deriv::{self, Work};

/// Per channel: R C_o, (R + Rᵀ) C_o, an occupied block, t of every atom.
type ChannelBufs = (Mat<f64>, Mat<f64>, Mat<f64>, Vec<Mat<f64>>);

/// MO quantities of the fitted energy, of one exchange channel (see the module documentation).
pub struct Fitted {
    pub nmo: usize,
    pub nocc: usize,
    /// Exchange weight κ: 2 for the doubly occupied orbitals of a closed shell, 1 for one spin.
    weight: f64,
    /// B = L⁻¹ (P|pq) for p all MOs (occupied only for the gradient), q occupied: naux × nmo·nocc
    /// column-major, column p·nocc + q.
    pub bpo: Vec<f64>,
    /// Z = V⁻¹ (P|ij), occupied block only, same layout. Empty, as `bpo`: Coulomb alone
    /// ([`Fitting::coulomb_part`]).
    zpo: Vec<f64>,
    /// L⁻¹ (P|ab) over virtual orbitals: naux × nvir², column a·nvir + b (Hessian only).
    pub bvv: Vec<f64>,
    /// c = V⁻¹ d for the density of all channels.
    c: Vec<f64>,
}

impl Fitted {
    /// The occupied pairs that exchange needs.
    fn pairs(&self) -> Vec<(usize, usize, f64)> {
        packed(if self.zpo.is_empty() { 0 } else { self.nocc })
    }
}

/// What [`Fitting::hessian_part`] gives for a batch of atoms.
pub struct HessianPart {
    /// Hessian terms (3N × 3N) without the products of û and ŵ.
    pub hess: Mat<f64>,
    /// Fock derivatives G^x (nmo × nocc) of the batch's coordinates, channel after channel.
    pub g: Vec<Mat<f64>>,
    /// û (naux × coordinates of the batch, column-major).
    pub u: Vec<f64>,
    /// ŵ (naux × (coordinates · np), column-major, packed pairs of all channels with weights, so
    /// that the Hessian takes −2 ŵᵀŵ; np = [`Fitting::packed_pairs`]).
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
    /// Packed occupied pairs of all channels (the columns of ŵ per coordinate).
    pub fn packed_pairs(fs: &[Fitted]) -> usize {
        fs.iter().map(|f| f.pairs().len()).sum()
    }

    /// The MO quantities of the fitted energy for every channel: (P|pq) for p over all MOs with
    /// `all_rows` (else the occupied block only, all the gradient needs), the virtual–virtual block
    /// only with `vv`.
    pub fn fitted(&self, cs: &[Channel], all_rows: bool, vv: bool) -> Vec<Fitted> {
        let weight = super::orbitals::weight(cs.len());
        let (n, naux) = (self.basis.nbf, self.naux);
        let mut ts: Vec<(Vec<f64>, Vec<f64>)> = cs
            .iter()
            .map(|&(cmat, nocc)| {
                let (nmo, nvir) = (cmat.ncols(), cmat.ncols() - nocc);
                let prows = if all_rows || vv { nmo } else { nocc };
                (vec![0.0; naux * prows * nocc], vec![0.0; naux * if vv { nvir * nvir } else { 0 }])
            })
            .collect();
        {
            let outs: Vec<_> =
                ts.iter_mut().map(|(a, b)| (crate::par::Disjoint::new(a), crate::par::Disjoint::new(b))).collect();
            crate::par::for_each_with(
                self.ap.len(),
                || (EriWork::default(), Vec::new()),
                |(w, block), p| {
                    let ms = self.ao_blocks(p, w, block);
                    for (&(cmat, nocc), (opo, ovv)) in cs.iter().zip(&outs) {
                        let nmo = cmat.ncols();
                        let nvir = nmo - nocc;
                        let prows = if all_rows || vv { nmo } else { nocc };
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
                    }
                },
            );
        }
        let par = faer::get_global_parallelism();
        let mut c: Vec<f64> = (0..naux)
            .map(|p| {
                cs.iter()
                    .zip(&ts)
                    .map(|(&(_, nocc), (tpo, _))| {
                        weight * (0..nocc).map(|i| tpo[(i * nocc + i) * naux + p]).sum::<f64>()
                    })
                    .sum()
            })
            .collect();
        self.solve_metric(view_mut(&mut c, naux, 1));
        cs.iter()
            .zip(ts)
            .map(|(&(cmat, nocc), (tpo, tvv))| {
                let npo = tpo.len() / naux;
                let mut bpo = tpo;
                solve_lower_triangular_in_place(self.l.as_ref(), view_mut(&mut bpo, naux, npo), par);
                // Z is needed on the occupied block only (the first nocc² columns).
                let mut zpo = bpo[..naux * nocc * nocc].to_vec();
                solve_upper_triangular_in_place(self.l.transpose(), view_mut(&mut zpo, naux, nocc * nocc), par);
                let mut bvv = tvv;
                if vv {
                    let nvv = bvv.len() / naux;
                    solve_lower_triangular_in_place(self.l.as_ref(), view_mut(&mut bvv, naux, nvv), par);
                }
                Fitted { nmo: cmat.ncols(), nocc, weight, bpo, zpo, bvv, c: c.clone() }
            })
            .collect()
    }

    /// Γ3 of the functions of aux shell p (n × n each): c_P D − Σ κ C_o Z_P,oo C_oᵀ over the
    /// channels `fs` with orbitals `cmats`.
    fn gamma3(&self, p: usize, fs: &[Fitted], cmats: &[&Mat<f64>], d: &Mat<f64>) -> Vec<Mat<f64>> {
        let (n, naux) = (self.basis.nbf, self.naux);
        (0..self.nf(p))
            .map(|k| {
                let pf = self.astart[p] + k;
                let mut g = Mat::from_fn(n, n, |a, b| fs[0].c[pf] * d[(a, b)]);
                for (f, cmat) in fs.iter().zip(cmats).filter(|(f, _)| !f.zpo.is_empty()) {
                    let (nocc, co) = (f.nocc, cmat.subcols(0, f.nocc));
                    let z = Mat::from_fn(nocc, nocc, |i, j| f.zpo[(i * nocc + j) * naux + pf]);
                    let mut cz = Mat::<f64>::zeros(n, nocc);
                    matmul(cz.as_mut(), Accum::Replace, co, &z, 1.0, Par::Seq);
                    matmul(g.as_mut(), Accum::Add, &cz, co.transpose(), -f.weight, Par::Seq);
                }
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

    /// Γ2 = −½ c cᵀ + ½ Σ κ Σ_ij Z_ij Z_ijᵀ over the channels.
    fn gamma2(&self, fs: &[Fitted]) -> Mat<f64> {
        let naux = self.naux;
        let mut g = Mat::from_fn(naux, naux, |p, q| -0.5 * fs[0].c[p] * fs[0].c[q]);
        for f in fs.iter().filter(|f| !f.zpo.is_empty()) {
            let zoo = view(&f.zpo[..naux * f.nocc * f.nocc], naux, f.nocc * f.nocc);
            matmul(g.as_mut(), Accum::Add, zoo, zoo.transpose(), 0.5 * f.weight, faer::get_global_parallelism());
        }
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

    /// Two-electron part of the energy gradient (x = 3·atom + dir), for the channels `fs` with
    /// orbitals `cmats` and the total density `d`.
    pub fn gradient(&self, fs: &[Fitted], cmats: &[&Mat<f64>], d: &Mat<f64>, natm: usize, threshold: f64) -> Vec<f64> {
        self.gradient_with(natm, threshold, |p| self.gamma3(p, fs, cmats, d), &self.gamma2(fs))
    }

    /// The gradient of the fitted Coulomb energy ½ dᵀ V⁻¹ d alone, from c = V⁻¹ d.
    pub fn coulomb_gradient(&self, c: &[f64], d: &Mat<f64>, natm: usize, threshold: f64) -> Vec<f64> {
        let gamma3 = |p: usize| (0..self.nf(p)).map(|k| d * Scale(c[self.astart[p] + k])).collect();
        let g2 = Mat::from_fn(self.naux, self.naux, |p, q| -0.5 * c[p] * c[q]);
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
    /// derivatives in the MO basis G^x (nmo × nocc), for every coordinate (closed shells).
    pub fn hessian(
        &self,
        f: &Fitted,
        cmat: &Mat<f64>,
        d: &Mat<f64>,
        natm: usize,
        threshold: f64,
    ) -> (Mat<f64>, Vec<Mat<f64>>) {
        let fs = std::slice::from_ref(f);
        let mut part = self.hessian_part(fs, &[cmat], d, natm, 0..natm, true, threshold);
        let par = faer::get_global_parallelism();
        let (m, naux) = (3 * natm, self.naux);
        let np = Self::packed_pairs(fs);
        let u = view(&part.u, naux, m);
        matmul(part.hess.as_mut(), Accum::Add, u.transpose(), u, 1.0, par);
        let wrows = MatRef::from_row_major_slice(&part.w, m, naux * np);
        matmul(part.hess.as_mut(), Accum::Add, wrows, wrows.transpose(), -2.0, par);
        (part.hess, part.g)
    }

    /// For the coordinates of `atoms`: their Fock derivatives G^x per channel, û^x (naux each) and
    /// ŵ^x (naux·np each, packed), and the Hessian terms that need no other coordinate's û or ŵ
    /// (with `second`, the second-derivative integral terms for all coordinates; the caller adds
    /// ûᵀû − 2 Σ ŵᵀŵ over pairs of coordinates). The channels `fs` (one for a closed shell, the
    /// two spins for an open one) have orbitals `cmats`; `d` is the total density.
    #[allow(clippy::too_many_arguments)]
    pub fn hessian_part(
        &self,
        fs: &[Fitted],
        cmats: &[&Mat<f64>],
        d: &Mat<f64>,
        natm: usize,
        atoms: std::ops::Range<usize>,
        second: bool,
        threshold: f64,
    ) -> HessianPart {
        let pks: Vec<Vec<(usize, usize, f64)>> = fs.iter().map(Fitted::pairs).collect();
        let off = pks.iter().scan(0, |at, pk| Some(std::mem::replace(at, *at + pk.len()))).collect();
        let batch = HessianBatch { fit: self, fs, cmats, d, natm, atoms, threshold, pks, off };
        batch.part(second)
    }

    /// [`Self::hessian_part`] of the Coulomb energy ½ dᵀ V⁻¹ d alone, from c = V⁻¹ d: its û belong into
    /// the Fock derivatives as well, which here lack (μν|P) L⁻ᵀ û.
    #[allow(clippy::too_many_arguments)]
    pub fn coulomb_part(
        &self,
        c: &[f64],
        cs: &[Channel],
        d: &Mat<f64>,
        natm: usize,
        atoms: std::ops::Range<usize>,
        second: bool,
        threshold: f64,
    ) -> HessianPart {
        let weight = super::orbitals::weight(cs.len());
        let of = |&(m, nocc): &Channel| Fitted {
            nmo: m.ncols(),
            nocc,
            weight,
            bpo: Vec::new(),
            zpo: Vec::new(),
            bvv: Vec::new(),
            c: c.to_vec(),
        };
        let fs: Vec<Fitted> = cs.iter().map(of).collect();
        let cmats: Vec<&Mat<f64>> = cs.iter().map(|x| x.0).collect();
        self.hessian_part(&fs, &cmats, d, natm, atoms, second, threshold)
    }
}

/// A batch of atoms of [`Fitting::hessian_part`]: each step of it a function.
struct HessianBatch<'a> {
    fit: &'a Fitting,
    fs: &'a [Fitted],
    cmats: &'a [&'a Mat<f64>],
    d: &'a Mat<f64>,
    natm: usize,
    atoms: std::ops::Range<usize>,
    threshold: f64,
    /// Packed occupied pairs of every channel.
    pks: Vec<Vec<(usize, usize, f64)>>,
    /// ŵ of channel h starts at column off[h] of each coordinate's np.
    off: Vec<usize>,
}

impl HessianBatch<'_> {
    fn part(&self, second: bool) -> HessianPart {
        let (fit, fs) = (self.fit, self.fs);
        let (naux, mb, np) = (fit.naux, 3 * self.atoms.len(), Fitting::packed_pairs(fs));
        let par = faer::get_global_parallelism();
        let (mut hess, ga, mut dx, mut tx) = self.three_index(second);
        let mut g: Vec<Mat<f64>> = ga.iter().zip(self.cmats).flat_map(|(ga, cm)| response_to_mo(cm, ga)).collect();
        let (metric, dv) = self.metric(second);
        hess += metric;
        self.subtract_metric(&dv, view_mut(&mut dx, naux, mb), view_mut(&mut tx, naux, mb * np));
        // û = L⁻¹ u, ŵ = L⁻¹ w.
        solve_lower_triangular_in_place(fit.l.as_ref(), view_mut(&mut dx, naux, mb), par);
        solve_lower_triangular_in_place(fit.l.as_ref(), view_mut(&mut tx, naux, mb * np), par);
        self.add_fock(&mut g, view(&dx, naux, mb), &tx);
        // The Hessian takes −Σ κ ŵᵀŵ: ŵ times √(κ/2) for the caller's −2 ŵᵀŵ.
        for (hc, f) in fs.iter().enumerate() {
            if f.weight != 2.0 {
                let s = (0.5 * f.weight).sqrt();
                for x in 0..mb {
                    for v in
                        &mut tx[(x * np + self.off[hc]) * naux..(x * np + self.off[hc] + self.pks[hc].len()) * naux]
                    {
                        *v *= s;
                    }
                }
            }
        }
        HessianPart { hess, g, u: dx, w: tx }
    }

    /// Orbital functions of each atom, a range (shells are grouped by atom).
    fn functions(&self) -> Vec<(usize, usize)> {
        let mut range = vec![(0usize, 0usize); self.natm];
        for sh in &self.fit.basis.shells {
            let (lo, hi) = (sh.start, sh.start + sh.nfunc());
            let r = &mut range[sh.atom];
            *r = if r.1 == r.0 { (lo, hi) } else { (r.0.min(lo), r.1.max(hi)) };
        }
        let total: usize = range.iter().map(|r| r.1 - r.0).sum();
        assert_eq!(total, self.fit.basis.nbf, "orbital functions of an atom must be contiguous");
        range
    }

    /// The terms of the three-index derivatives: the second ones of the Hessian (with `second`),
    /// d^x (naux × m) and t^x (naux × m·np, packed and weighted), column-major, and the Fock
    /// derivatives in the AO basis, GA^x = Σ_P X^x_P (c_P − Z_P) with X^x_P = (P|μν)^x C_o, per
    /// channel (G^x = Cᵀ GA^x).
    #[allow(clippy::type_complexity)]
    fn three_index(&self, second: bool) -> (Mat<f64>, Vec<Vec<Mat<f64>>>, Vec<f64>, Vec<f64>) {
        let (fit, fs) = (self.fit, self.fs);
        let (n, naux, m, mb) = (fit.basis.nbf, fit.naux, 3 * self.natm, 3 * self.atoms.len());
        let range = self.functions();
        let mut dx = vec![0.0; naux * mb];
        let mut tx = vec![0.0; naux * mb * Fitting::packed_pairs(fs)];
        let (odx, otx) = (crate::par::Disjoint::new(&mut dx), crate::par::Disjoint::new(&mut tx));
        let zero_ga = || -> Vec<Vec<Mat<f64>>> { fs.iter().map(|f| vec![Mat::zeros(n, f.nocc); mb]).collect() };
        let (h, ga, ..) = crate::par::accumulate(
            fit.ap.len(),
            || (vec![0.0; m * m], zero_ga(), Work::default(), Vec::new(), Vec::new()),
            |(h, ga, w, gamma, d1), p| {
                let r = self.derivative_matrices(p, second.then_some(h), w, gamma, d1);
                self.contract(p, &r, &range, ga, &odx, &otx);
            },
            |a, b| {
                crate::par::add_into(&mut a.0, &b.0);
                for (x, y) in a.1.iter_mut().flatten().zip(b.1.iter().flatten()) {
                    *x += y;
                }
            },
        );
        drop((odx, otx));
        (Mat::from_fn(m, m, |i, j| h[i * m + j]), ga, dx, tx)
    }

    /// R_k = ∂(P|μν)/∂(center of μ)_k of auxiliary shell p, one per direction and function. The
    /// derivative for an atom is R + Rᵀ over the rows of its functions, and for the auxiliary
    /// center −(R + Rᵀ) (translational invariance). With `h`, the second derivatives of the same
    /// integrals are added there.
    fn derivative_matrices(
        &self,
        p: usize,
        mut h: Option<&mut Vec<f64>>,
        w: &mut Work,
        gamma: &mut Vec<f64>,
        d1: &mut Vec<f64>,
    ) -> Vec<Mat<f64>> {
        let fit = self.fit;
        let (n, fp, m) = (fit.basis.nbf, fit.nf(p), 3 * self.natm);
        let g3 = if h.is_some() { fit.gamma3(p, self.fs, self.cmats, self.d) } else { Vec::new() };
        let mut r = vec![Mat::<f64>::zeros(n, n); 3 * fp];
        for ib in fit.kept(p) {
            let pi = &fit.orbital.pairs()[ib];
            if pi.bound * fit.qaux[p] < self.threshold {
                continue;
            }
            if let Some(h) = h.as_deref_mut() {
                fit.gamma_block(ib, p, &g3, gamma);
                let h9 = deriv::second_contracted_and_first(fit.orbital.pair(ib), &fit.ap[p], gamma, w, d1);
                add_hessian(h, m, &h9, &fit.atoms(ib, p));
            } else {
                deriv::first(fit.orbital.pair(ib), &fit.ap[p], w, d1);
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
        r
    }

    /// Contracts the derivatives `r` of auxiliary shell p with the occupied orbitals: its rows of d^x
    /// and t^x, and its share of GA^x (`ga`).
    fn contract(
        &self,
        p: usize,
        r: &[Mat<f64>],
        range: &[(usize, usize)],
        ga: &mut [Vec<Mat<f64>>],
        odx: &crate::par::Disjoint<f64>,
        otx: &crate::par::Disjoint<f64>,
    ) {
        let HessianBatch { fit, fs, natm, atoms, .. } = self;
        let (natm, a0, c) = (*natm, atoms.start, &fs[0].c);
        let (n, naux, fp, np) = (fit.basis.nbf, fit.naux, fit.nf(p), Fitting::packed_pairs(fs));
        let cos: Vec<MatRef<f64>> = fs.iter().zip(self.cmats).map(|(f, c)| c.subcols(0, f.nocc)).collect();
        let ap_atom = fit.aatom[p];
        let mut bufs: Vec<ChannelBufs> = fs
            .iter()
            .map(|f| {
                let no = f.nocc;
                (Mat::zeros(n, no), Mat::zeros(n, no), Mat::zeros(no, no), vec![Mat::zeros(no, no); natm])
            })
            .collect();
        for pf in 0..fp {
            let pg = fit.astart[p] + pf;
            let wms: Vec<Mat<f64>> = fs
                .iter()
                .map(|f| {
                    let nocc = f.nocc;
                    Mat::from_fn(nocc, nocc, |i, j| {
                        let z = if f.zpo.is_empty() { 0.0 } else { f.zpo[(i * nocc + j) * naux + pg] };
                        if i == j { c[pg] - z } else { -z }
                    })
                })
                .collect();
            for k in 0..3 {
                let rk = &r[k * fp + pf];
                for (hc, (y1, y2, mm, tt)) in bufs.iter_mut().enumerate() {
                    let (co, wm, nocc) = (cos[hc], &wms[hc], fs[hc].nocc);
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
                        matmul(cw.as_mut(), Accum::Replace, ca, wm, 1.0, Par::Seq);
                        let gx = &mut ga[hc][x];
                        matmul(gx.as_mut().subrows_mut(lo, hi - lo), Accum::Add, ya, wm, 1.0, Par::Seq);
                        matmul(gx.as_mut(), Accum::Add, rk.subrows(lo, hi - lo).transpose(), &cw, 1.0, Par::Seq);
                    }
                    // The auxiliary center: −(R + Rᵀ) C_o.
                    if atoms.contains(&ap_atom) {
                        matmul(y2.as_mut(), Accum::Replace, rk.transpose(), co, 1.0, Par::Seq);
                        *y2 += &*y1;
                        matmul(mm.as_mut(), Accum::Replace, co.transpose(), &*y1, 1.0, Par::Seq);
                        let tp = &mut tt[ap_atom];
                        for i in 0..nocc {
                            for j in 0..nocc {
                                tp[(i, j)] -= mm[(i, j)] + mm[(j, i)];
                            }
                        }
                        matmul(ga[hc][3 * (ap_atom - a0) + k].as_mut(), Accum::Add, &*y2, wm, -1.0, Par::Seq);
                    }
                }
                for a in atoms.clone() {
                    let x = 3 * (a - a0) + k;
                    let dsum: f64 = bufs
                        .iter()
                        .zip(*fs)
                        .map(|(b, f)| f.weight * (0..f.nocc).map(|i| b.3[a][(i, i)]).sum::<f64>())
                        .sum();
                    // SAFETY: row pg of the column-major arrays is this item's alone.
                    unsafe {
                        odx.write(x * naux + pg, dsum);
                        for (hc, b) in bufs.iter().enumerate() {
                            let t = &b.3[a];
                            for (ij, &(i, j, s)) in self.pks[hc].iter().enumerate() {
                                otx.write((x * np + self.off[hc] + ij) * naux + pg, s * t[(i, j)]);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Second derivatives of the metric with Γ2 (with `second`), and its first ones ∂(P|Q)/∂P_k as
    /// dv[k] (P, Q).
    fn metric(&self, second: bool) -> (Mat<f64>, Vec<Mat<f64>>) {
        let fit = self.fit;
        let (naux, m) = (fit.naux, 3 * self.natm);
        let g2 = fit.gamma2(self.fs);
        let mut hess = Mat::<f64>::zeros(m, m);
        let rows = crate::par::map(fit.ap.len(), |p| {
            let (mut w, mut gamma, mut d1) = (Work::default(), Vec::new(), Vec::new());
            let mut h = vec![0.0; m * m];
            let mut dvp = vec![0.0; 3 * fit.nf(p) * naux];
            for q in 0..fit.ap.len() {
                let (fp, fq) = (fit.nf(p), fit.nf(q));
                if second && q <= p {
                    fit.gamma2_block(&g2, p, q, &mut gamma);
                    let h9 = deriv::second_contracted(&fit.ap[p], &fit.ap[q], &gamma, &mut w);
                    add_hessian(&mut h, m, &h9, &[fit.aatom[p], fit.aatom[p], fit.aatom[q], fit.aatom[q]]);
                }
                deriv::first(&fit.ap[p], &fit.ap[q], &mut w, &mut d1);
                for k in 0..3 {
                    for i in 0..fp {
                        for j in 0..fq {
                            dvp[(k * fp + i) * naux + fit.astart[q] + j] = d1[k * fp * fq + i * fq + j];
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
            let fp = fit.nf(p);
            for k in 0..3 {
                for i in 0..fp {
                    for q in 0..naux {
                        dv[k][(fit.astart[p] + i, q)] = dvp[(k * fp + i) * naux + q];
                    }
                }
            }
        }
        (hess, dv)
    }

    /// u^x = d^x − V^x c and w^x = t^x − V^x Z (packed, every channel) from d^x and t^x in place,
    /// with V^x = R + Rᵀ, R the rows of the auxiliary functions on the atom of x.
    fn subtract_metric(&self, dv: &[Mat<f64>], mut uview: MatMut<f64>, mut wview: MatMut<f64>) {
        let HessianBatch { fit, fs, natm, atoms, .. } = self;
        let (naux, np, a0, c) = (fit.naux, Fitting::packed_pairs(fs), atoms.start, &fs[0].c);
        let par = faer::get_global_parallelism();
        let zps: Vec<Mat<f64>> = fs
            .iter()
            .zip(&self.pks)
            .map(|(f, pk)| {
                Mat::from_fn(naux, pk.len(), |pg, ij| {
                    let (i, j, s) = pk[ij];
                    s * f.zpo[(i * f.nocc + j) * naux + pg]
                })
            })
            .collect();
        let on_atom: Vec<Vec<usize>> = (0..*natm)
            .map(|a| {
                (0..fit.ap.len())
                    .filter(|&p| fit.aatom[p] == a)
                    .flat_map(|p| fit.astart[p]..fit.astart[p] + fit.nf(p))
                    .collect()
            })
            .collect();
        for a in atoms.clone() {
            let rows = &on_atom[a];
            if rows.is_empty() {
                continue;
            }
            for k in 0..3 {
                let x = 3 * (a - a0) + k;
                let r = Mat::from_fn(rows.len(), naux, |i, q| dv[k][(rows[i], q)]);
                for (i, &pg) in rows.iter().enumerate() {
                    let s: f64 = (0..naux).map(|q| r[(i, q)] * c[q]).sum();
                    uview[(pg, x)] -= s;
                }
                for q in 0..naux {
                    let s: f64 = (0..rows.len()).map(|i| r[(i, q)] * c[rows[i]]).sum();
                    uview[(q, x)] -= s;
                }
                for (hc, zp) in zps.iter().enumerate() {
                    let nph = zp.ncols();
                    let za = Mat::from_fn(rows.len(), nph, |r, ij| zp[(rows[r], ij)]);
                    let mut wx = wview.as_mut().subcols_mut(x * np + self.off[hc], nph);
                    matmul(wx.as_mut(), Accum::Add, r.transpose(), &za, -1.0, par);
                    let mut rz = Mat::<f64>::zeros(rows.len(), nph);
                    matmul(rz.as_mut(), Accum::Replace, &r, zp, 1.0, par);
                    for (i, &pg) in rows.iter().enumerate() {
                        for ij in 0..nph {
                            wx[(pg, ij)] -= rz[(i, ij)];
                        }
                    }
                }
            }
        }
    }

    /// G^x += Σ_P B_P,pi û^x_P − Σ_P,j B_P,pj ŵ^x_P,ij, per channel.
    fn add_fock(&self, g: &mut [Mat<f64>], u: MatRef<f64>, tx: &[f64]) {
        let (fs, naux, mb, np) = (self.fs, self.fit.naux, u.ncols(), Fitting::packed_pairs(self.fs));
        let par = faer::get_global_parallelism();
        for (hc, f) in fs.iter().enumerate().filter(|(_, f)| !f.bpo.is_empty()) {
            let (nocc, nmo, pk) = (f.nocc, f.nmo, &self.pks[hc]);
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
                let gx = &mut g[hc * mb + x];
                for p in 0..nmo {
                    for i in 0..nocc {
                        gx[(p, i)] += bu[(p * nocc + i, x)];
                    }
                }
                for col in 0..nocc * naux {
                    let (j, pg) = (col / naux, col % naux);
                    for i in 0..nocc {
                        let (_, _, s) = pk[pos[i][j]];
                        wfull[(i, col)] = tx[(x * np + self.off[hc] + pos[i][j]) * naux + pg] / s;
                    }
                }
                matmul(gx.as_mut(), Accum::Add, brows, wfull.transpose(), -1.0, par);
            }
        }
    }
}
