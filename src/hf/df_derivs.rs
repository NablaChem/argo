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

use super::excited::relaxed::{ChannelFactors, Relaxed};
use super::orbitals::Channel;
use faer::linalg::matmul::matmul;
use faer::linalg::triangular_solve::{solve_lower_triangular_in_place, solve_upper_triangular_in_place};
use faer::{Accum, Mat, MatMut, MatRef, Par, Scale};

use super::derivs::{ORDERS, add_hessian};
use super::field::PAIRS;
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
    /// The share of exact exchange: all of it in Hartree-Fock. Without any, there is no `zpo`.
    share: f64,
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

/// What [`Fitting::gradient_in_field`] needs, to all [`ORDERS`] in the field.
pub struct FittedInField {
    /// c = V⁻¹ d, one column per order.
    pub c: Mat<f64>,
    /// Per channel Z = V⁻¹ (P|ij) of its occupied orbitals: naux × ([`packed`] pairs with their weights), order after
    /// order.
    pub z: Vec<Vec<f64>>,
    /// Electrons per occupied orbital of a channel.
    pub weight: f64,
}

/// The pairs (a, b) of the factors (C, x⁺, x⁻, z) of which [`Fitting::excited_gradient`] needs integrals.
const BLOCKS: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 1), (2, 2)];

/// G of [`Fitting::excited_gradient`] for the blocks t̃ of an auxiliary function, in the order of [`BLOCKS`]. With
/// tr(Bᵀ K[B]) = Σ_PQ tr(Bᵀ T_P B T_Q) V⁻¹_PQ, whose derivative is 2 B T̃ Bᵀ in T, those of the exchange of a channel,
/// −1/(2w) (tr(D K[D]) + 2 tr(P K[D])) − ¼ tr(S K[S]) − ¼ tr(Tᵀ K[T]), written in the factors.
fn exchange_blocks(f: &ChannelFactors, t: &[Mat<f64>; 6]) -> [Mat<f64>; 6] {
    let [oo, op, om, oz, pp, mm] = t;
    let half = |m: &Mat<f64>| m * Scale(-0.5);
    let holes = product(oo.as_ref(), f.hole.as_ref());
    [
        &holes + holes.transpose() - oo * Scale(f.weight) - oz - oz.transpose() + half(pp) + half(mm),
        half(op) + half(&op.transpose().to_owned()),
        half(om) - half(&om.transpose().to_owned()),
        oo * Scale(-1.0),
        half(oo),
        half(oo),
    ]
}

/// A B on the core of the caller.
fn product(a: MatRef<f64>, b: MatRef<f64>) -> Mat<f64> {
    let mut out = Mat::zeros(a.nrows(), b.ncols());
    matmul(out.as_mut(), Accum::Replace, a, b, 1.0, Par::Seq);
    out
}

impl Fitting {
    /// Packed occupied pairs of all channels (the columns of ŵ per coordinate).
    pub fn packed_pairs(fs: &[Fitted]) -> usize {
        fs.iter().map(|f| f.pairs().len()).sum()
    }

    /// The MO quantities of the fitted energy for every channel: (P|pq) for p over all MOs with
    /// `all_rows` (else the occupied block only, all the gradient needs), the virtual–virtual block
    /// only with `vv`. `share` is that of exact exchange.
    pub fn fitted(&self, cs: &[Channel], all_rows: bool, vv: bool, share: f64) -> Vec<Fitted> {
        assert!(share >= 0.0, "a share of exact exchange below 0");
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
                let mut zpo = if share == 0.0 { Vec::new() } else { bpo[..naux * nocc * nocc].to_vec() };
                let noo = zpo.len() / naux;
                solve_upper_triangular_in_place(self.l.transpose(), view_mut(&mut zpo, naux, noo), par);
                let mut bvv = tvv;
                if vv {
                    let nvv = bvv.len() / naux;
                    solve_lower_triangular_in_place(self.l.as_ref(), view_mut(&mut bvv, naux, nvv), par);
                }
                Fitted { nmo: cmat.ncols(), nocc, weight, share, bpo, zpo, bvv, c: c.clone() }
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
                    matmul(g.as_mut(), Accum::Add, &cz, co.transpose(), -f.weight * f.share, Par::Seq);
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
            matmul(
                g.as_mut(),
                Accum::Add,
                zoo,
                zoo.transpose(),
                0.5 * f.weight * f.share,
                faer::get_global_parallelism(),
            );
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
        let gamma3 = |p: usize| vec![self.gamma3(p, fs, cmats, d)];
        self.gradient_with(natm, threshold, gamma3, self.blocks(), &[self.gamma2(fs)]).remove(0)
    }

    /// c = V⁻¹ d for the density `d`, from one pass over the integrals.
    pub fn coulomb_fit(&self, d: &Mat<f64>) -> Vec<f64> {
        let mut c = vec![0.0; self.naux];
        {
            let out = crate::par::Disjoint::new(&mut c);
            crate::par::for_each_with(
                self.ap.len(),
                || (EriWork::default(), Vec::new()),
                |(w, block), p| {
                    for (k, m) in self.ao_blocks(p, w, block).iter().enumerate() {
                        let sum = (0..d.ncols()).map(|j| m.col(j).transpose() * d.col(j)).sum();
                        // SAFETY: the functions of p are this item's alone.
                        unsafe { out.write(self.astart[p] + k, sum) };
                    }
                },
            );
        }
        self.solve_metric(view_mut(&mut c, self.naux, 1));
        c
    }

    /// The gradient of the fitted Coulomb energy ½ dᵀ V⁻¹ d alone, from c = V⁻¹ d.
    pub fn coulomb_gradient(&self, c: &[f64], d: &Mat<f64>, natm: usize, threshold: f64) -> Vec<f64> {
        let c = MatRef::from_column_major_slice(c, self.naux, 1);
        self.coulomb_gradient_of_forms(&c.to_owned(), &[(d, 0.5)], natm, threshold)
    }

    /// The gradient of Σ f tr(A J[A]) for symmetric A at fixed matrices, from c = V⁻¹ tr((P|·) A), a column for each A.
    pub fn coulomb_gradient_of_forms(
        &self,
        c: &Mat<f64>,
        forms: &[(&Mat<f64>, f64)],
        natm: usize,
        threshold: f64,
    ) -> Vec<f64> {
        let g2 = self.coulomb_gamma2(c, forms);
        let twice = Mat::from_fn(c.nrows(), c.ncols(), |p, a| 2.0 * forms[a].1 * c[(p, a)]);
        let gamma3 = |ib: usize, p: usize, out: &mut [Vec<f64>]| {
            let terms: Vec<(&Mat<f64>, &[f64])> =
                (0..forms.len()).map(|a| (forms[a].0, &twice.col_as_slice(a)[self.astart[p]..])).collect();
            self.coulomb_block(ib, p, &terms, &mut out[0]);
        };
        self.gradient_with(natm, threshold, |_| (), |(), ib, p, out| gamma3(ib, p, out), &[g2]).remove(0)
    }

    /// −Σ f c cᵀ.
    fn coulomb_gamma2(&self, c: &Mat<f64>, forms: &[(&Mat<f64>, f64)]) -> Mat<f64> {
        let scaled = Mat::from_fn(c.nrows(), c.ncols(), |p, a| -forms[a].1 * c[(p, a)]);
        let mut g = Mat::<f64>::zeros(self.naux, self.naux);
        matmul(g.as_mut(), Accum::Add, &scaled, c.transpose(), 1.0, faer::get_global_parallelism());
        g
    }

    /// Two-electron part of the gradient of an excited state's energy, ground state included. All of its matrices are
    /// products of the factors L = (C, x⁺, x⁻, z) of [`ChannelFactors`], so with t̃_ab = V⁻¹ (P|L_a L_b)
    ///
    ///   Γ3 = Σ 2 f c_A ⊗ A + Σ_ab L_a G_ab L_bᵀ,  Γ2 = −Σ f c_A c_Aᵀ − ½ Σ_ab G_ab · t̃_ab
    ///
    /// ([`exchange_blocks`]), and of the t̃ only those of [`BLOCKS`] are needed: six times those of the ground state,
    /// whatever the basis.
    pub fn excited_gradient(&self, relaxed: &Relaxed, natm: usize, threshold: f64) -> Vec<f64> {
        let (n, naux) = (self.basis.nbf, self.naux);
        let channels: Vec<&ChannelFactors> =
            relaxed.channels.iter().map(|c| &c.factors).filter(|f| f.occupied.ncols() > 0).collect();
        let factors = |f: &ChannelFactors| {
            super::linalg::side_by_side(&[f.occupied.clone(), f.plus.clone(), f.minus.clone(), f.response.clone()])
        };
        let ls: Vec<Mat<f64>> = channels.iter().map(|f| factors(f)).collect();
        let nos: Vec<usize> = channels.iter().map(|f| f.occupied.ncols()).collect();
        let mut t: Vec<Vec<f64>> = nos.iter().map(|no| vec![0.0; naux * BLOCKS.len() * no * no]).collect();
        {
            let outs: Vec<_> = t.iter_mut().map(|t| crate::par::Disjoint::new(t)).collect();
            crate::par::for_each_with(
                self.ap.len(),
                || (EriWork::default(), Vec::new()),
                |(w, block), p| {
                    for (k, m) in self.ao_blocks(p, w, block).iter().enumerate() {
                        for ((l, &no), out) in ls.iter().zip(&nos).zip(&outs) {
                            let half = product(m.as_ref(), l.subcols(0, 3 * no));
                            for (x, &(a, b)) in BLOCKS.iter().enumerate() {
                                let of = |m: MatRef<f64>, a: usize| m.subcols(a * no, no).to_owned();
                                let t = product(of(half.as_ref(), a).transpose(), of(l.as_ref(), b).as_ref());
                                for (i, j) in (0..no * no).map(|ij| (ij / no, ij % no)) {
                                    let at = ((x * no + i) * no + j) * naux + self.astart[p] + k;
                                    // SAFETY: this row of the column-major array is this item's alone.
                                    unsafe { out.write(at, t[(i, j)]) };
                                }
                            }
                        }
                    }
                },
            );
        }
        for (t, no) in t.iter_mut().zip(&nos) {
            self.solve_metric(view_mut(t, naux, BLOCKS.len() * no * no));
        }
        // t̃ of a row, block by block.
        let of_row = |t: &[f64], no: usize, pf: usize| -> [Mat<f64>; 6] {
            std::array::from_fn(|x| Mat::from_fn(no, no, |i, j| t[((x * no + i) * no + j) * naux + pf]))
        };

        let forms = relaxed.forms().coulomb;
        let forms: Vec<(&Mat<f64>, f64)> = forms.iter().map(|(a, f)| (a, *f)).collect();
        // c of D + P, P and S, in the order of the forms: traces of t̃.
        let mut c = Mat::<f64>::zeros(naux, forms.len());
        for ((t, f), &no) in t.iter().zip(&channels).zip(&nos) {
            let trace = |x: usize, p: usize| (0..no).map(|i| t[((x * no + i) * no + i) * naux + p]).sum::<f64>();
            for p in 0..naux {
                let holes: f64 = (0..no * no).map(|ij| f.hole[(ij / no, ij % no)] * t[ij * naux + p]).sum();
                let difference = 0.5 * (trace(4, p) + trace(5, p)) + 2.0 * trace(3, p) - holes;
                c[(p, 0)] += f.weight * trace(0, p) + difference;
                c[(p, 1)] += difference;
                if forms.len() > 2 {
                    c[(p, 2)] += 2.0 * trace(1, p);
                }
            }
        }

        let mut g2 = self.coulomb_gamma2(&c, &forms);
        let par = faer::get_global_parallelism();
        for ((t, f), &no) in t.iter().zip(&channels).zip(&nos) {
            let columns = BLOCKS.len() * no * no;
            let mut g = vec![0.0; t.len()];
            {
                let out = crate::par::Disjoint::new(&mut g);
                crate::par::for_each_with(
                    naux,
                    || (),
                    |(), pf| {
                        let g = exchange_blocks(f, &of_row(t, no, pf));
                        for (x, (g, &(a, b))) in g.iter().zip(&BLOCKS).enumerate() {
                            // (Those off the diagonal stand for two.)
                            let twice = if a == b { 1.0 } else { 2.0 };
                            for (i, j) in (0..no * no).map(|ij| (ij / no, ij % no)) {
                                // SAFETY: row pf of the column-major array is this item's alone.
                                unsafe { out.write(((x * no + i) * no + j) * naux + pf, twice * g[(i, j)]) };
                            }
                        }
                    },
                );
            }
            let (g, t) = (view(&g, naux, columns), view(t, naux, columns));
            matmul(g2.as_mut(), Accum::Add, g, t.transpose(), -0.5, par);
        }
        let gamma3 = |p: usize| {
            let of = |k: usize| {
                let pf = self.astart[p] + k;
                let mut g = Mat::<f64>::zeros(n, n);
                for (a, (m, f)) in forms.iter().enumerate() {
                    g += *m * Scale(2.0 * f * c[(pf, a)]);
                }
                for ((t, f), &no) in t.iter().zip(&channels).zip(&nos) {
                    let [oo, op, om, oz, pp, mm] = exchange_blocks(f, &of_row(t, no, pf));
                    let mut r = product((oo * Scale(0.5)).as_ref(), f.occupied.transpose());
                    for (g, x) in [(&op, &f.plus), (&om, &f.minus), (&oz, &f.response)] {
                        matmul(r.as_mut(), Accum::Add, g, x.transpose(), 1.0, Par::Seq);
                    }
                    let half = product(f.occupied.as_ref(), r.as_ref());
                    g += &half + half.transpose();
                    for (m, x) in [(&pp, &f.plus), (&mm, &f.minus)] {
                        let xm = product(x.as_ref(), m.as_ref());
                        matmul(g.as_mut(), Accum::Add, &xm, x.transpose(), 1.0, Par::Seq);
                    }
                }
                g
            };
            vec![(0..self.nf(p)).map(of).collect::<Vec<_>>()]
        };
        self.gradient_with(natm, threshold, gamma3, self.blocks(), &[g2]).remove(0)
    }

    /// The second derivatives of [`Self::coulomb_gradient`] with respect to a field, per pair of [`PAIRS`], from c and d
    /// to all [`ORDERS`].
    pub fn coulomb_gradient_in_field(
        &self,
        c: &Mat<f64>,
        total: &[Mat<f64>],
        natm: usize,
        threshold: f64,
    ) -> Vec<Vec<f64>> {
        let of_order = |o: usize| c.col(o);
        let gamma2 = |(q, &(i, j)): (usize, &(usize, usize))| {
            let half = of_order(4 + q) * of_order(0).transpose() + of_order(1 + i) * of_order(1 + j).transpose();
            (&half + half.transpose()) * Scale(-0.5)
        };
        let g2: Vec<Mat<f64>> = PAIRS.iter().enumerate().map(gamma2).collect();
        let gamma3 = |ib: usize, p: usize, out: &mut [Vec<f64>]| {
            let of = |o: usize, with: usize| (&total[o], &c.col_as_slice(with)[self.astart[p]..]);
            for ((q, &(i, j)), out) in PAIRS.iter().enumerate().zip(out) {
                self.coulomb_block(ib, p, &[of(4 + q, 0), of(0, 4 + q), of(1 + i, 1 + j), of(1 + j, 1 + i)], out);
            }
        };
        self.gradient_with(natm, threshold, |_| (), |(), ib, p, out| gamma3(ib, p, out), &g2)
    }

    /// [`Self::gamma_block`] of Γ3 = Σ d ⊗ c over `terms`, made for this block alone; c from the first function of p on.
    fn coulomb_block(&self, ib: usize, p: usize, terms: &[(&Mat<f64>, &[f64])], out: &mut Vec<f64>) {
        let (pi, nf) = (&self.orbital.pairs()[ib], self.nf(p));
        let deg = if pi.a == pi.b { 1.0 } else { 2.0 };
        out.clear();
        out.resize(pi.nfa * pi.nfb * nf, 0.0);
        for (d, c) in terms {
            for (ij, out) in out.chunks_exact_mut(nf).enumerate() {
                let d = deg * d[(pi.start_a + ij / pi.nfb, pi.start_b + ij % pi.nfb)];
                out.iter_mut().zip(*c).for_each(|(o, c)| *o += d * c);
            }
        }
    }

    /// The quantities of [`Self::gradient_in_field`] per channel, from its occupied orbitals to all [`ORDERS`]
    /// (functions × n_c). `weight`: electrons per orbital.
    pub fn fitted_in_field(&self, channels: &[Vec<Mat<f64>>], weight: f64) -> FittedInField {
        let naux = self.naux;
        let packs: Vec<Vec<(usize, usize, f64)>> = channels.iter().map(|x| packed(x[0].ncols())).collect();
        let mut z: Vec<Vec<f64>> = packs.iter().map(|p| vec![0.0; naux * p.len() * ORDERS]).collect();
        {
            let outs: Vec<_> = z.iter_mut().map(|z| crate::par::Disjoint::new(z)).collect();
            crate::par::for_each_with(
                self.ap.len(),
                || (EriWork::default(), Vec::new()),
                |(w, block), p| {
                    let ms = self.ao_blocks(p, w, block);
                    for ((x, pack), out) in channels.iter().zip(&packs).zip(&outs) {
                        for (k, m) in ms.iter().enumerate() {
                            // (P|·) on the orbitals and their first derivatives; then T to every order.
                            let y: Vec<Mat<f64>> = (0..4).map(|a| product(m.as_ref(), x[a].as_ref())).collect();
                            let mut ts = vec![product(x[0].transpose(), y[0].as_ref()) * Scale(0.5)];
                            ts.extend((1..4).map(|i| product(x[i].transpose(), y[0].as_ref())));
                            ts.extend(PAIRS.iter().enumerate().map(|(q, &(i, j))| {
                                product(x[4 + q].transpose(), y[0].as_ref())
                                    + product(x[1 + i].transpose(), y[1 + j].as_ref())
                            }));
                            for (o, t) in ts.iter().enumerate() {
                                for (q, &(i, j, f)) in pack.iter().enumerate() {
                                    let at = (o * pack.len() + q) * naux + self.astart[p] + k;
                                    // SAFETY: this row of the column-major array is this item's alone.
                                    unsafe { out.write(at, f * (t[(i, j)] + t[(j, i)])) };
                                }
                            }
                        }
                    }
                },
            );
        }
        let mut c = Mat::<f64>::zeros(naux, ORDERS);
        for (z, pack) in z.iter().zip(&packs) {
            for (o, z) in z.chunks_exact((naux * pack.len()).max(1)).enumerate() {
                for (z, _) in z.chunks_exact(naux).zip(pack).filter(|(_, (i, j, _))| i == j) {
                    c.col_as_slice_mut(o).iter_mut().zip(z).for_each(|(c, z)| *c += weight * z);
                }
            }
        }
        self.solve_metric(c.as_mut());
        for (z, pack) in z.iter_mut().zip(&packs).filter(|(_, p)| !p.is_empty()) {
            self.solve_metric(view_mut(z, naux, pack.len() * ORDERS));
        }
        FittedInField { c, z, weight }
    }

    /// The second derivatives with respect to a field of [`Self::gradient`], one row of all coordinates per pair of
    /// [`PAIRS`]: those of Γ3 and Γ2, which are products of the orbitals, of c and of Z. `total`: the density to all
    /// [`ORDERS`].
    pub fn gradient_in_field(
        &self,
        f: &FittedInField,
        channels: &[Vec<Mat<f64>>],
        total: &[Mat<f64>],
        natm: usize,
        threshold: f64,
    ) -> Vec<Vec<f64>> {
        let (n, naux) = (self.basis.nbf, self.naux);
        let packs: Vec<Vec<(usize, usize, f64)>> = channels.iter().map(|x| packed(x[0].ncols())).collect();
        let twice = |m: Mat<f64>| &m + m.transpose();
        let gamma3 = |p: usize| -> Vec<Vec<Mat<f64>>> {
            let mut out = vec![Vec::with_capacity(self.nf(p)); PAIRS.len()];
            for pf in (0..self.nf(p)).map(|k| self.astart[p] + k) {
                let c: [f64; ORDERS] = std::array::from_fn(|o| f.c[(pf, o)]);
                let mut gs: Vec<Mat<f64>> = PAIRS
                    .iter()
                    .enumerate()
                    .map(|(q, &(i, j))| {
                        // (Half of it: its transpose is added below.)
                        let of = [(4 + q, c[0]), (0, c[4 + q]), (1 + i, c[1 + j]), (1 + j, c[1 + i])];
                        Mat::from_fn(n, n, |a, b| 0.5 * of.iter().map(|&(o, c)| c * total[o][(a, b)]).sum::<f64>())
                    })
                    .collect();
                for ((x, pack), z) in channels.iter().zip(&packs).zip(&f.z).filter(|((_, p), _)| !p.is_empty()) {
                    let of_order = |o: usize| {
                        let mut m = Mat::<f64>::zeros(x[0].ncols(), x[0].ncols());
                        for (q, &(i, j, w)) in pack.iter().enumerate() {
                            let v = z[(o * pack.len() + q) * naux + pf] / w;
                            (m[(i, j)], m[(j, i)]) = (v, v);
                        }
                        m
                    };
                    let z: Vec<Mat<f64>> = (0..ORDERS).map(of_order).collect();
                    let xz = |a: usize, b: usize| product(x[a].as_ref(), z[b].as_ref());
                    let first = [xz(1, 0), xz(2, 0), xz(3, 0)];
                    for ((q, &(i, j)), g) in PAIRS.iter().enumerate().zip(&mut gs) {
                        let left = xz(0, 4 + q) * Scale(0.5) + xz(1 + i, 1 + j) + xz(1 + j, 1 + i) + xz(4 + q, 0);
                        for (left, right) in [(&left, &x[0]), (&first[i], &x[1 + j])] {
                            matmul(g.as_mut(), Accum::Add, left, right.transpose(), -f.weight, Par::Seq);
                        }
                    }
                }
                out.iter_mut().zip(gs).for_each(|(out, g)| out.push(twice(g)));
            }
            out
        };
        let gamma2 = |(q, &(i, j)): (usize, &(usize, usize))| {
            let c = |o: usize| f.c.col(o);
            let mut g = (c(4 + q) * c(0).transpose() + c(1 + i) * c(1 + j).transpose()) * Scale(-0.5);
            for (z, pack) in f.z.iter().zip(&packs).filter(|(_, p)| !p.is_empty()) {
                let len = naux * pack.len();
                let z = |o: usize| view(&z[o * len..][..len], naux, pack.len());
                for (a, b) in [(4 + q, 0), (1 + i, 1 + j)] {
                    let par = faer::get_global_parallelism();
                    matmul(g.as_mut(), Accum::Add, z(a), z(b).transpose(), 0.5 * f.weight, par);
                }
            }
            twice(g)
        };
        let g2: Vec<Mat<f64>> = PAIRS.iter().enumerate().map(gamma2).collect();
        self.gradient_with(natm, threshold, gamma3, self.blocks(), &g2)
    }

    /// The blocks of several Γ3 made as a whole for an auxiliary shell, for [`Self::gradient_with`].
    fn blocks(&self) -> impl Fn(&Vec<Vec<Mat<f64>>>, usize, usize, &mut [Vec<f64>]) + Sync {
        |g3, ib, p, out| g3.iter().zip(out).for_each(|(g3, out)| self.gamma_block(ib, p, g3, out))
    }

    /// The gradients from several Γ3 and Γ2 (`g2`): `prepare` makes what an auxiliary shell needs, and `gamma3` of it
    /// the blocks of Γ3 for (orbital pair | auxiliary shell), as [`Self::gamma_block`].
    fn gradient_with<X>(
        &self,
        natm: usize,
        threshold: f64,
        prepare: impl Fn(usize) -> X + Sync,
        gamma3: impl Fn(&X, usize, usize, &mut [Vec<f64>]) + Sync,
        g2: &[Mat<f64>],
    ) -> Vec<Vec<f64>> {
        let (m, many) = (3 * natm, g2.len());
        let zero = || (vec![0.0; many * m], Work::default(), vec![Vec::new(); many], vec![[0.0; 9]; many]);
        let add9 = |grad: &mut [f64], g3: &[[f64; 9]], atoms: &[usize; 4]| {
            for (grad, g3) in grad.chunks_exact_mut(m).zip(g3) {
                for c in 0..3 {
                    for k in 0..3 {
                        grad[3 * atoms[c] + k] += g3[3 * c + k];
                    }
                }
            }
        };
        let (mut grad, ..) = crate::par::accumulate(
            self.ap.len(),
            zero,
            |(grad, w, gammas, v), p| {
                let of_shell = prepare(p);
                for ib in self.kept(p) {
                    if self.orbital.pairs()[ib].bound * self.qaux[p] < threshold {
                        continue;
                    }
                    gamma3(&of_shell, ib, p, gammas);
                    deriv::first_contracted_many(self.orbital.pair(ib), &self.ap[p], gammas, w, v);
                    add9(grad, v, &self.atoms(ib, p));
                }
            },
            |a, b| crate::par::add_into(&mut a.0, &b.0),
        );
        let (metric, ..) = crate::par::accumulate(
            self.ap.len(),
            zero,
            |(grad, w, gammas, v), p| {
                for q in 0..=p {
                    g2.iter().zip(&mut *gammas).for_each(|(g2, gamma)| self.gamma2_block(g2, p, q, gamma));
                    deriv::first_contracted_many(&self.ap[p], &self.ap[q], gammas, w, v);
                    add9(grad, v, &[self.aatom[p], self.aatom[p], self.aatom[q], self.aatom[q]]);
                }
            },
            |a, b| crate::par::add_into(&mut a.0, &b.0),
        );
        crate::par::add_into(&mut grad, &metric);
        grad.chunks_exact(m).map(<[f64]>::to_vec).collect()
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
            share: 0.0,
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
        // The Hessian takes −Σ κ ŵᵀŵ, with the share of exact exchange in κ: ŵ times √(κ/2) for the caller's −2 ŵᵀŵ.
        for (hc, f) in fs.iter().enumerate() {
            let kappa = f.weight * f.share;
            if kappa != 2.0 {
                let s = (0.5 * kappa).sqrt();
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
                        let z = if f.zpo.is_empty() { 0.0 } else { f.share * f.zpo[(i * nocc + j) * naux + pg] };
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

    /// G^x += Σ_P B_P,pi û^x_P − a Σ_P,j B_P,pj ŵ^x_P,ij, per channel, a the share of exact exchange.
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
                if pk.is_empty() {
                    continue;
                }
                for col in 0..nocc * naux {
                    let (j, pg) = (col / naux, col % naux);
                    for i in 0..nocc {
                        let (_, _, s) = pk[pos[i][j]];
                        wfull[(i, col)] = tx[(x * np + self.off[hc] + pos[i][j]) * naux + pg] / s;
                    }
                }
                matmul(gx.as_mut(), Accum::Add, brows, wfull.transpose(), -f.share, par);
            }
        }
    }
}
