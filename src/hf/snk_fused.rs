//! The derivatives of the seminumerical exchange energy of `snk_derivs.rs` and `snk_second.rs` (notation as
//! there) with less work. They are the same derivatives, those of the grid's energy with everything that moves:
//! not a formula of the exact integrals evaluated on the grid, whose errors would be off the energy surface
//! (compared by Kronenberger, Höfener, J. Chem. Phys. 164, 074105 (2026); see issue #32). What is avoided:
//!
//! - Integrals: F stands on both sides of A^x and A^xy, so every primitive pair has a single recurrence for all
//!   derivatives (`integrals/potential_fused.rs`), which for the gradient also gives its part of G.
//! - Functions × functions: with the occupied orbitals C, h = G C and q = φᵀ Qᵀ C,
//!   F = q Cᵀ, u = 2 h (Qᵀ C)ᵀ − 2 Z φ, and M and Z need K̃ C = Σ_g w φ hᵀ only (occupied columns, as occ-RI-K:
//!   Manzer, Horn, Mardirossian, Head-Gordon, J. Chem. Phys. 143, 024113 (2015)).
//! - Orbitals far away: nothing depends on rotations among the occupied orbitals, so C is the pivoted Cholesky
//!   factor of the density (Aquilante, Pedersen, Sánchez de Merás, Koch, J. Chem. Phys. 125, 174101 (2006)),
//!   whose columns are local, and a batch takes the few that reach it.

use crate::papers::{Paper, used};
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatMut, MatRef, Par, Scale};

use super::excited::relaxed::FactoredForm;
use super::jk_snk::{self, OnBatch, Primitives, functions};
use super::orbitals::{Channel, weight};
use super::snk_derivs::{ENERGY_SHARE, Gradient, add_energy, add_functions, grid_fit, mul, symmetric, times_functions};
use crate::grid::{Batch, GROUP, WeightDerivatives};
use crate::integrals::Basis;
use crate::integrals::eri_grid::{ExchangeGrid, Fitted, Values, weighted};
use crate::integrals::potential::{Lanes, NOWHERE, Pair, primitives};
use crate::integrals::potential_fused::{Exponents, FusedWork, Sides};

/// What the derivatives need besides the grid of the energy.
pub struct Exchange<'a> {
    pub(super) t: &'a ExchangeGrid,
    pub(super) grid: &'a Fitted,
    /// The overlap S, and R.
    pub(super) s: Mat<f64>,
    pub(super) r: Mat<f64>,
    /// As in [`super::snk_derivs::Exchange`].
    pub(super) threshold: f64,
    pub(super) energy_threshold: f64,
    /// The pairs of `t` with the bounds of their first derivatives.
    pub(super) first: Vec<Pair>,
}

/// Orbitals are left out of a batch where each changes F by less than this share of what matters.
pub(super) const ORBITAL_SHARE: f64 = 0.1;

/// A density C Wᵀ: of the occupied orbitals of a channel, localized (W = C), or any other.
pub(super) struct Occupied {
    pub(super) c: Mat<f64>,
    /// W if it is not C.
    other: Option<Mat<f64>>,
    /// What its energy counts with.
    factor: f64,
    /// Qᵀ W.
    pub(super) qc: Mat<f64>,
    /// Largest element of C and of Qᵀ W per shell (row) and orbital.
    pub(super) cmax: Mat<f64>,
    pub(super) qcmax: Mat<f64>,
    /// Per orbital: the most its value at a point changes G by.
    pub(super) reach: Vec<f64>,
}

/// Largest element of `m` in each shell and column.
pub(super) fn largest_in_shells(basis: &Basis, m: &Mat<f64>) -> Mat<f64> {
    Mat::from_fn(basis.shells.len(), m.ncols(), |s, j| {
        let s = &basis.shells[s];
        m.col_as_slice(j)[s.start..s.start + s.nfunc()].iter().fold(0.0, |a: f64, x| a.max(x.abs()))
    })
}

impl Occupied {
    pub(super) fn new(t: &ExchangeGrid, grid: &Fitted, (c, n): Channel) -> Occupied {
        let co = c.subcols(0, n).to_owned();
        let c = super::linalg::pivoted_cholesky(&mul(&co, &co.transpose().to_owned()));
        // (The density's rank is that of the orbitals.)
        let c = if c.ncols() == n { c } else { co };
        Occupied::product(t, grid, c, None, 1.0)
    }

    /// Of the density C Wᵀ (W = C if there is no `other`), whose energy counts `factor` times.
    fn product(t: &ExchangeGrid, grid: &Fitted, c: Mat<f64>, other: Option<Mat<f64>>, factor: f64) -> Occupied {
        let (n, basis) = (c.ncols(), &t.basis);
        let qc = mul(&grid.q.transpose().to_owned(), other.as_ref().unwrap_or(&c));
        let (cmax, qcmax) = (largest_in_shells(basis, &c), largest_in_shells(basis, &qc));
        let top = |s: usize| t.partners[s].first().map_or(0.0, |p| p.0);
        let reach = (0..n).map(|j| (0..cmax.nrows()).map(|s| cmax[(s, j)] * top(s)).fold(0.0, f64::max)).collect();
        Occupied { c, other, factor, qc, cmax, qcmax, reach }
    }

    /// The orbitals whose values at the points matter, and bounds of these, from the largest value of each
    /// shell on the batch.
    pub(super) fn near(&self, shells: &[usize], xmax: &[f64], need: f64) -> (Vec<usize>, Vec<f64>) {
        let bound = |j: usize| shells.iter().zip(xmax).map(|(&s, x)| x * self.qcmax.col_as_slice(j)[s]).sum::<f64>();
        (0..self.c.ncols()).map(|j| (j, bound(j))).filter(|&(j, b)| b * self.reach[j] > ORBITAL_SHARE * need).unzip()
    }

    /// The orbitals that G reaches, from its largest value over each of some shells times their functions.
    pub(super) fn reached(&self, largest: &[(usize, f64)], need: f64) -> Vec<usize> {
        let bound = |j: usize| largest.iter().map(|&(s, x)| x * self.cmax.col_as_slice(j)[s]).sum::<f64>();
        (0..self.c.ncols()).filter(|&j| bound(j) > ORBITAL_SHARE * need).collect()
    }
}

/// Largest value of each shell in `x`, `m` points per function.
pub(super) fn largest_values(basis: &Basis, shells: &[usize], x: &[f64], m: usize) -> Vec<f64> {
    let mut at = 0;
    let largest = |&s: &usize| {
        let len = basis.shells[s].nfunc() * m;
        at += len;
        x[at - len..at].iter().fold(0.0f64, |a, v| a.max(v.abs()))
    };
    shells.iter().map(largest).collect()
}

/// Elements of `m` in the rows `list` and columns `of`.
pub(super) fn part(m: &Mat<f64>, list: &[usize], of: &[usize], out: &mut Vec<f64>) {
    out.clear();
    for &j in of {
        let column = m.col_as_slice(j);
        out.extend(list.iter().map(|&i| column[i]));
    }
}

pub(super) fn view(x: &[f64], rows: usize, cols: usize) -> MatRef<'_, f64> {
    MatRef::from_column_major_slice(&x[..rows * cols], rows, cols)
}

/// out ← c a b, or added to it.
pub(super) fn gemm(out: &mut [f64], add: bool, a: MatRef<f64>, b: MatRef<f64>, c: f64) {
    let out = MatMut::from_column_major_slice_mut(&mut out[..a.nrows() * b.ncols()], a.nrows(), b.ncols());
    matmul(out, if add { Accum::Add } else { Accum::Replace }, a, b, c, Par::Seq);
}

/// Per core: scratch space of a batch.
#[derive(Default)]
pub(super) struct Local {
    pub(super) v: Values,
    pub(super) xw: Vec<f64>,
    /// F·G per point.
    e: Vec<f64>,
    pub(super) f: OnBatch,
    pub(super) g: OnBatch,
    pub(super) p: Primitives,
    pub(super) u: Vec<f64>,
    /// Parts of matrices, and products with them.
    pub(super) c: Vec<f64>,
    pub(super) qc: Vec<f64>,
    pub(super) q: Vec<f64>,
    pub(super) h: Vec<f64>,
    pub(super) k: Vec<f64>,
    pub(super) fused: FusedWork,
    of_pair: Vec<[Lanes; 6]>,
    /// G of a pair of shells, and the pairs whose derivatives are made.
    sides: Sides,
    done: Vec<u32>,
    pub(super) weights: WeightDerivatives,
}

/// The pairs of `t` with the bounds of their derivatives of `order`.
pub(super) fn pairs_of_order(t: &ExchangeGrid, order: usize) -> Vec<Pair> {
    crate::par::map(t.pairs.len(), |i| Pair::with_bounds_of(&t.basis, t.pairs[i].a, t.pairs[i].b, order))
}

impl<'a> Exchange<'a> {
    /// For the fine grid of `t`. `threshold` is that of its K builds.
    pub fn new(t: &'a ExchangeGrid, threshold: f64) -> Exchange<'a> {
        used(&[Paper::Manzer2015, Paper::AhmadiAlmlof1995, Paper::WhiteHeadGordon1996]);
        let grid = t.grid(false);
        let (s, r) = grid_fit(t, grid);
        let first = pairs_of_order(t, 1);
        Exchange { t, grid, s, r, threshold, energy_threshold: ENERGY_SHARE * threshold, first }
    }

    /// The first derivatives of −½ Σ_c κ X_c for the channels `cs` at fixed orbitals.
    pub fn gradient(&self, cs: &[Channel], natm: usize) -> Gradient {
        let os = cs.iter().filter(|c| c.1 > 0).map(|&c| Occupied::new(self.t, self.grid, c)).collect();
        self.gradient_of(os, weight(cs.len()), natm)
    }

    /// The first derivatives of Σ f tr(Bᵀ K[B]) for symmetric or antisymmetric matrices B = U Wᵀ and factors f.
    pub fn gradient_of_forms(&self, forms: &[FactoredForm], natm: usize) -> Gradient {
        let of =
            |f: &FactoredForm| Occupied::product(self.t, self.grid, f.u.clone(), Some(f.w.clone()), -2.0 * f.factor);
        self.gradient_of(forms.iter().map(of).collect(), 1.0, natm)
    }

    /// The first derivatives of −½ κ Σ f X for the densities `os` and their factors.
    fn gradient_of(&self, os: Vec<Occupied>, kappa: f64, natm: usize) -> Gradient {
        let batches = &self.grid.grid.batches;
        let start: Vec<usize> = std::iter::once(0)
            .chain(batches.iter().scan(0, |at, b| {
                *at += b.len();
                Some(*at)
            }))
            .collect();
        let mut e = vec![0.0; start[batches.len()]];
        let n = self.s.nrows();
        let zero = || (vec![0.0; 3 * natm], os.iter().map(|o| Mat::<f64>::zeros(n, o.c.ncols())).collect::<Vec<_>>());
        let (mut grad, kcs) = {
            let out = crate::par::Disjoint::new(&mut e);
            crate::par::accumulate(
                batches.len(),
                || (zero(), Local::default()),
                |((grad, kcs), w), i| {
                    // SAFETY: the points of batch i are this item's alone.
                    let e = unsafe { out.slice(start[i], batches[i].len()) };
                    self.first_pass(&batches[i], &os, w, kcs, e, grad);
                },
                |a, b| {
                    crate::par::add_into(&mut a.0.0, &b.0.0);
                    a.0.1.iter_mut().zip(b.0.1).for_each(|(a, b)| *a += b);
                },
            )
            .0
        };
        let [m, z] = self.corrections(os.iter(), &kcs);
        let (second, _) = crate::par::accumulate(
            batches.len(),
            || (vec![0.0; 3 * natm], Local::default()),
            |(grad, w), i| self.second_pass(&batches[i], &z, &e[start[i]..start[i + 1]], w, grad),
            |a, b| crate::par::add_into(&mut a.0, &b.0),
        );
        crate::par::add_into(&mut grad, &second);
        grad.iter_mut().for_each(|g| *g *= -0.5 * kappa);
        Gradient { gradient: grad, energy_weighted: m * Scale(0.5 * kappa) }
    }

    /// Σ_c M and Σ_c Z from the channels' K̃ C.
    pub(super) fn corrections<'o>(&self, os: impl Iterator<Item = &'o Occupied>, kcs: &[Mat<f64>]) -> [Mat<f64>; 2] {
        let n = self.s.nrows();
        let mut rkd = Mat::<f64>::zeros(n, n);
        for (o, kc) in os.zip(kcs) {
            let w = o.other.as_ref().unwrap_or(&o.c);
            rkd += mul(&mul(&self.r, kc), &w.transpose().to_owned()) * Scale(o.factor);
        }
        let z = symmetric(&mul(&rkd, &mul(&self.s, &self.r)));
        [symmetric(&rkd), z]
    }

    /// F = q Cᵀ, q = φᵀ Qᵀ W, on a batch over the shells for which it matters, and q over the orbitals returned.
    pub(super) fn density(&self, o: &Occupied, v: &Values, m: usize, need: f64, w: &mut Local) -> Vec<usize> {
        let basis = &self.t.basis;
        let xmax = largest_values(basis, &v.shells, &v.x, m);
        let (near, _) = o.near(&v.shells, &xmax, need);
        part(&o.qc, &v.functions, &near, &mut w.qc);
        w.q.resize(m * near.len(), 0.0);
        gemm(&mut w.q, false, view(&v.x, m, v.functions.len()), view(&w.qc, v.functions.len(), near.len()), 1.0);
        let qmax: Vec<f64> = w.q.chunks_exact(m).map(|q| q.iter().fold(0.0f64, |a, v| a.max(v.abs()))).collect();
        w.f.clear(basis.shells.len());
        for s in 0..basis.shells.len() {
            let Some(&(top, ..)) = self.t.partners[s].first() else { continue };
            let bound: f64 = near.iter().zip(&qmax).map(|(&j, q)| q * o.cmax.col_as_slice(j)[s]).sum();
            if bound * top > need {
                w.f.push(basis, s);
            }
        }
        part(&o.c, &functions(basis, &w.f.shells), &near, &mut w.c);
        w.f.x.resize(m * w.f.functions, 0.0);
        gemm(&mut w.f.x, false, view(&w.q, m, near.len()), view(&w.c, w.f.functions, near.len()).transpose(), 1.0);
        near
    }

    /// Per channel: K̃ C of the batch, F·G at its points (added to `e`), and the terms of D Q and A^x.
    fn first_pass(
        &self,
        b: &Batch,
        os: &[Occupied],
        w: &mut Local,
        kcs: &mut [Mat<f64>],
        e: &mut [f64],
        grad: &mut [f64],
    ) {
        let (basis, m) = (&self.t.basis, b.len());
        w.v.fill_derivatives(basis, &self.t.extents, b, 1);
        let nmu = w.v.functions.len();
        if nmu == 0 {
            return;
        }
        let v = std::mem::take(&mut w.v);
        weighted(&v.x, &b.w, &mut w.xw);
        let need = self.threshold / jk_snk::reach(&w.xw, m);
        for (o, kc) in os.iter().zip(kcs) {
            let near = self.density(o, &v, m, need, w);
            self.potential(b, need, o.factor, w, grad);
            if w.g.functions == 0 {
                continue;
            }
            w.e.clear();
            w.e.resize(m, 0.0);
            add_energy(basis, &w.f, &w.g, m, &mut w.e);
            e.iter_mut().zip(&w.e).for_each(|(e, x)| *e += o.factor * x);
            // K̃ C, and u = 2 h (Qᵀ C)ᵀ.
            let far = self.half_transformed(o, m, need, w);
            w.k.resize(nmu * far.len(), 0.0);
            gemm(&mut w.k, false, view(&w.xw, m, nmu).transpose(), view(&w.h, m, far.len()), 1.0);
            for (&j, k) in far.iter().zip(w.k.chunks_exact(nmu)) {
                let out = kc.col_as_slice_mut(j);
                v.functions.iter().zip(k).for_each(|(&mu, k)| out[mu] += k);
            }
            w.u.clear();
            w.u.resize(m * nmu, 0.0);
            self.add_potential_terms(o, &v, m, &near, &far, w);
            add_functions(basis, b, &v, &w.u, grad);
        }
        w.v = v;
    }

    /// h = G C on a batch, over the orbitals returned.
    pub(super) fn half_transformed(&self, o: &Occupied, m: usize, need: f64, w: &mut Local) -> Vec<usize> {
        let basis = &self.t.basis;
        let g = &w.g;
        let of_shell = |&s: &usize| {
            let n = basis.shells[s].nfunc();
            (s, n as f64 * g.x[g.place[s] * m..][..n * m].iter().fold(0.0f64, |a, v| a.max(v.abs())))
        };
        let far = o.reached(&g.shells.iter().map(of_shell).collect::<Vec<_>>(), need);
        part(&o.c, &functions(basis, &g.shells), &far, &mut w.c);
        w.h.resize(m * far.len(), 0.0);
        gemm(&mut w.h, false, g.view(m), view(&w.c, g.functions, far.len()), 1.0);
        far
    }

    /// u += 2 f h (Qᵀ W)ᵀ, over the orbitals that both h (`far`) and q (`near`) have.
    pub(super) fn add_potential_terms(
        &self,
        o: &Occupied,
        v: &Values,
        m: usize,
        near: &[usize],
        far: &[usize],
        w: &mut Local,
    ) {
        let both: Vec<usize> = (0..far.len()).filter(|&i| near.binary_search(&far[i]).is_ok()).collect();
        w.k.clear();
        both.iter().for_each(|&i| w.k.extend_from_slice(&w.h[i * m..][..m]));
        let both: Vec<usize> = both.iter().map(|&i| far[i]).collect();
        let nmu = v.functions.len();
        part(&o.qc, &v.functions, &both, &mut w.qc);
        gemm(&mut w.u, true, view(&w.k, m, both.len()), view(&w.qc, nmu, both.len()).transpose(), 2.0 * o.factor);
    }

    /// G = A F on a batch, and adds `factor` Σ_g w Fᵀ A^x F. What a pair of shells gives to both comes from one set of
    /// integrals.
    fn potential(&self, b: &Batch, need: f64, factor: f64, w: &mut Local, grad: &mut [f64]) {
        let basis = &self.t.basis;
        let Local { f, g, p, fused, of_pair, sides, done, .. } = w;
        let mass = mass(basis, f, b);
        let mut sum = Sum {
            ex: self,
            b,
            factor,
            x: jk_snk::points(b),
            grad,
            at_points: vec![[[0.0; GROUP]; 3]; b.len() / GROUP],
        };
        done.clear();
        jk_snk::potential_and(self.t, b, f, need, p, g, |on, g| {
            let Some(cutoff) = self.matters(b, on.pair, &mass, on.fmax) else { return false };
            let q = &self.first[on.pair as usize];
            let fs = on.from.map(|at| &on.f[at..]);
            let shells = [q.a, q.b].map(|s| &basis.shells[s]);
            for (side, shell) in sides.iter_mut().zip(shells) {
                side.clear();
                side.resize(primitives(shell) * b.len() / GROUP, [0.0; GROUP]);
            }
            sum.add(q, fs, cutoff.min(on.cutoff), fused, of_pair, Some(sides));
            for (side, to) in sides.iter().zip(on.to).take(if q.a == q.b { 1 } else { 2 }) {
                for (g, v) in g[to..].iter_mut().zip(side) {
                    g.iter_mut().zip(v).for_each(|(g, v)| *g += v);
                }
            }
            done.push(on.pair);
            true
        });
        // Those that do not matter for G.
        done.sort_unstable();
        for &s in &f.shells {
            for &(_, o, pair) in &self.t.partners[s] {
                if o as usize > s || f.place[o as usize] == NOWHERE || done.binary_search(&pair).is_ok() {
                    continue;
                }
                let Some(cutoff) = self.matters(b, pair, &mass, &p.fmax) else { continue };
                let q = &self.first[pair as usize];
                sum.add(q, [q.a, q.b].map(|s| &p.f[p.fplace[s]..]), cutoff, fused, of_pair, None);
            }
        }
        let Sum { at_points, .. } = sum;
        for (i, &a) in b.atom.iter().enumerate() {
            (0..3).for_each(|k| grad[3 * a as usize + k] -= at_points[i / GROUP][k][i % GROUP]);
        }
    }

    /// Whether the derivatives of a pair of shells change the energy's on a batch, and the cutoff of its primitives.
    fn matters(&self, b: &Batch, pair: u32, mass: &[f64], fmax: &[f64]) -> Option<f64> {
        let p = &self.first[pair as usize];
        // The energy's change per unit of the integrals.
        let need = self.energy_threshold / (mass[p.a] * fmax[p.b]).min(fmax[p.a] * mass[p.b]);
        if p.bound() <= need || p.bound_at(b) <= need {
            return None;
        }
        // (Functions and points that move together change nothing.)
        let atoms = [p.a, p.b].map(|s| self.t.basis.shells[s].atom);
        let rigid = atoms[0] == atoms[1] && b.atom.iter().all(|&a| a as usize == atoms[0]);
        (!rigid).then_some(0.1 * need)
    }

    /// The terms of Z and of the weights: `e` holds F·G.
    fn second_pass(&self, b: &Batch, z: &Mat<f64>, e: &[f64], w: &mut Local, grad: &mut [f64]) {
        let (basis, m) = (&self.t.basis, b.len());
        w.v.fill_derivatives(basis, &self.t.extents, b, 1);
        let nmu = w.v.functions.len();
        times_functions(z, &w.v, m, -2.0, &mut w.c, &mut w.u);
        add_functions(basis, b, &w.v, &w.u, grad);
        for (i, e) in e.iter().enumerate().filter(|&(i, _)| b.w[i] != 0.0) {
            self.grid.grid.weight_derivatives(b, i, false, &mut w.weights);
            if w.weights.atoms.is_empty() {
                continue;
            }
            let zz: f64 = (0..nmu).map(|mu| w.v.x[mu * m + i] * w.u[mu * m + i]).sum();
            let we = b.w[i] * (e + 0.5 * zz);
            for (a, f) in w.weights.atoms.iter().zip(w.weights.first.chunks_exact(3)) {
                (0..3).for_each(|k| grad[3 * a + k] += we * f[k]);
            }
        }
    }
}

/// The sum Σ_g w Fᵀ A^x F on a batch.
struct Sum<'a> {
    ex: &'a Exchange<'a>,
    b: &'a Batch,
    factor: f64,
    x: [&'a [Lanes]; 3],
    grad: &'a mut [f64],
    /// At every point, the sum over both centres of all pairs.
    at_points: Vec<[Lanes; 3]>,
}

impl Sum<'_> {
    /// Adds a pair of shells, and its G to `g`, over primitives.
    fn add(
        &mut self,
        p: &Pair,
        f: [&[Lanes]; 2],
        cutoff: f64,
        fused: &mut FusedWork,
        of_pair: &mut Vec<[Lanes; 6]>,
        g: Option<&mut Sides>,
    ) {
        let basis = &self.ex.t.basis;
        of_pair.clear();
        of_pair.resize(self.at_points.len(), [[0.0; GROUP]; 6]);
        p.energy_first(&Exponents::of(basis, p), self.x, f, cutoff, fused, of_pair, g);
        let count = self.factor * if p.a == p.b { 1.0 } else { 2.0 };
        let mut sum = [0.0; 6];
        for ((of, at), w) in of_pair.iter().zip(&mut self.at_points).zip(self.b.w.as_chunks::<GROUP>().0) {
            for k in 0..6 {
                for i in 0..GROUP {
                    let v = count * w[i] * of[k][i];
                    sum[k] += v;
                    at[k % 3][i] += v;
                }
            }
        }
        for (k, sum) in sum.into_iter().enumerate() {
            self.grad[3 * basis.shells[[p.a, p.b][k / 3]].atom + k % 3] += sum;
        }
    }
}

/// Σ_g w |F| of each shell of `f` (its largest function's), over all shells.
pub(super) fn mass(basis: &Basis, f: &OnBatch, b: &Batch) -> Vec<f64> {
    let mut mass = vec![0.0; basis.shells.len()];
    for &s in &f.shells {
        let x = &f.x[f.place[s] * b.len()..][..basis.shells[s].nfunc() * b.len()];
        let of = |f: &[f64]| f.iter().zip(&b.w).map(|(f, w)| f.abs() * w).sum();
        mass[s] = x.chunks_exact(b.len()).map(of).fold(0.0, f64::max);
    }
    mass
}

#[cfg(test)]
mod tests {
    use super::super::snk_derivs;
    use super::super::snk_derivs::tests::{grid, in_pool, orbitals};
    use super::*;

    /// The same derivatives as by `snk_derivs.rs`, which are those of finite differences, on a coarse grid.
    #[test]
    fn fused_exchange_gradient_is_that_of_the_grids_energy() {
        in_pool(|| {
            for (basis, occupied) in
                [("sto-3g", &[5][..]), ("cc-pvdz", &[5, 4]), ("6-31g*:cart", &[5]), ("cc-pvtz", &[5])]
            {
                let (mol, t) = grid(basis, None);
                let c = orbitals(&mol, &t.basis);
                let cs: Vec<Channel> = occupied.iter().map(|&n| (&c, n)).collect();
                let a = snk_derivs::Exchange::new(&t, 1e-14).gradient(&cs, mol.natm());
                let b = Exchange::new(&t, 1e-14).gradient(&cs, mol.natm());
                let worst = a.gradient.iter().zip(&b.gradient).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                assert!(worst < 1e-9, "{basis}: {worst:e}\n{:?}\n{:?}", a.gradient, b.gradient);
                let worst = (a.energy_weighted - b.energy_weighted).norm_max();
                assert!(worst < 1e-9, "{basis}: overlap's part: {worst:e}");
            }
        });
    }
}
