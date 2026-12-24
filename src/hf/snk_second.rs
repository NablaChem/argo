//! Second derivatives of the seminumerical exchange energy at fixed orbitals, and the first
//! derivatives of its exchange matrices, continuing `snk_derivs.rs` (notation as there).
//!
//! With C the occupied orbitals of a channel, h = G C, q = φᵀ Qᵀ C and B^y = P^yᵀ C, F changes by
//! F^y = C z^y, z^y = q^y + ½ B^yᵀ φ, so everything that is made for every coordinate y is points ×
//! occupied orbitals, or functions × occupied orbitals, never functions × functions. One application
//! of A per coordinate, A F^y, is unavoidable; A^y F is not: with
//!
//!   T1_μ = Σ_λ (∂_μ A)_μλ F_λ, T2_μ,a = Σ_λ∈a (A ∂_λ)_μλ F_λ,
//!
//! (A^y F) for y on atom a is T1 on the rows of a, plus T2_a, minus T1 + Σ_b T2_b at the points of a.
//! Sums over the points:
//!
//!   N^y = K̃^y C = Σ (w φ)^y hᵀ + w φ (h_A + h_T)ᵀ, h_A = (A F^y) C, h_T = (A^y F) C,
//!   V^y = K̃^yᵀ Qᵀ C,
//!   K^y C = ½ [½ P^y K̃ C + Q N^y + V^y + ½ K̃ᵀ B^y].
//!
//! In the second derivative many terms appear twice, with x and y exchanged. Here one of the two is
//! made, doubled, and the result made symmetric:
//!
//!   X^xy = sym{ Σ_g [w^xy e + 2 w^x (u·φ^y + Fᵀ A^y F) + w u·φ^xy + w Fᵀ A^xy F
//!                 + 2 w (D Q φ^x)·(A F^y + 2 A^y F) − 2 w φ^xᵀ Z φ^y]
//!             + B^x · (2 N^y − N_A^y − 2 S_g^y R K̃ C) } + tr(S^xy M),
//!
//! N_A^y the part of N^y with h_A.

use std::ops::Range;

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatMut, MatRef, Par, Scale};

use super::jk_snk::{self, Blocks, OnBatch, Primitives, TOGETHER, functions, largest_row, largest_rows, rows, scatter};
use super::orbitals::{Channel, weight};
use super::snk_derivs::{Exchange, add_energy, add_functions, mul, symmetric, times_functions};
use crate::grid::{Batch, GROUP, WeightDerivatives};
use crate::integrals::Basis;
use crate::integrals::eri_grid::{Fitted, Values, weighted};
use crate::integrals::potential::{Lanes, NOWHERE, from_primitives, primitives};
use crate::integrals::potential_deriv::{DerivedPair, LEVELS, second};

/// Levels of derived shells of first and of second derivatives.
const FIRST: [usize; 2] = [1, 3];
const SECOND: [usize; 3] = [0, 2, 4];

/// Second derivatives of −½ Σ κ X at fixed orbitals.
pub struct Second {
    /// Without those of the functions' overlap.
    pub hessian: Mat<f64>,
    /// What the overlap's second derivatives are contracted with, to be added to W in −tr(W S^xy).
    pub energy_weighted: Mat<f64>,
    /// K^y C_o (functions × occupied) of every coordinate and channel.
    pub fock: Vec<Vec<Mat<f64>>>,
}

/// Pairs of derived shells that only second derivatives need.
struct Pairs {
    /// Both shells derived once.
    mixed: Vec<DerivedPair>,
    /// One shell derived twice, the first of the pair in [`DerivedPair::a`].
    twice: Vec<DerivedPair>,
}

/// What a channel needs in all batches.
struct Chan {
    dq: Mat<f64>,
    dmax: Mat<f64>,
    /// C over the occupied orbitals, the size of its largest row in each shell, and Qᵀ C.
    c: Mat<f64>,
    cmax: Vec<f64>,
    qc: Mat<f64>,
    /// K̃, and R K̃ C.
    k: Mat<f64>,
    rkc: Mat<f64>,
    /// B^y of every coordinate, and S_g^y R K̃ C.
    b: Vec<Mat<f64>>,
    w: Vec<Mat<f64>>,
}

/// Sums over the points for some coordinates and a channel.
struct Sums {
    n: Mat<f64>,
    na: Mat<f64>,
    v: Mat<f64>,
}

/// T2 of the shells λ of an atom: x of `on` holds the three directions one after the other.
pub(super) struct OfAtom {
    pub atom: usize,
    pub on: OnBatch,
}

pub(super) fn view(x: &[f64], rows: usize, cols: usize) -> MatRef<'_, f64> {
    MatRef::from_column_major_slice(&x[..rows * cols], rows, cols)
}

/// out ← out·(add) + c a b.
fn gemm(out: MatMut<f64>, add: bool, a: MatRef<f64>, b: MatRef<f64>, c: f64) {
    matmul(out, if add { Accum::Add } else { Accum::Replace }, a, b, c, Par::Seq);
}

/// a b on this core alone: the operator `*` works on all cores, and within a batch, one item of a
/// parallel loop, it would wait for other batches that wait for this one.
fn product(a: MatRef<f64>, b: &Mat<f64>) -> Mat<f64> {
    let mut out = Mat::zeros(a.nrows(), b.ncols());
    gemm(out.as_mut(), false, a, b.as_ref(), 1.0);
    out
}

/// Every row times its factor.
pub(super) fn scale_rows(m: MatRef<f64>, w: &[f64]) -> Mat<f64> {
    Mat::from_fn(m.nrows(), m.ncols(), |i, j| m[(i, j)] * w[i])
}

/// The functions of each atom on a batch: (atom, range in the batch's functions).
pub(super) fn atoms_on(basis: &Basis, shells: &[usize]) -> Vec<(usize, Range<usize>)> {
    let (mut out, mut at): (Vec<(usize, Range<usize>)>, _) = (Vec::new(), 0);
    for &s in shells {
        let (a, n) = (basis.shells[s].atom, basis.shells[s].nfunc());
        match out.last_mut() {
            Some((b, r)) if *b == a => r.end = at + n,
            _ => out.push((a, at..at + n)),
        }
        at += n;
    }
    out
}

/// A batch as all its coordinates see it.
pub(super) struct OnGrid<'a> {
    pub b: &'a Batch,
    pub v: &'a Values,
    pub parents: &'a [(usize, Range<usize>)],
    /// Functions of every atom.
    pub of_atoms: &'a [(usize, Range<usize>)],
}

impl OnGrid<'_> {
    pub fn m(&self) -> usize {
        self.b.len()
    }

    pub fn x(&self) -> MatRef<'_, f64> {
        view(&self.v.x, self.m(), self.v.functions.len())
    }

    pub fn dx(&self, k: usize) -> MatRef<'_, f64> {
        view(&self.v.dx[k], self.m(), self.v.functions.len())
    }

    /// The points of atom `a`.
    pub fn points_of(&self, a: usize) -> impl Iterator<Item = Range<usize>> + '_ {
        self.parents.iter().filter(move |p| p.0 == a).map(|p| p.1.clone())
    }

    pub fn functions_of(&self, a: usize) -> impl Iterator<Item = Range<usize>> + '_ {
        self.of_atoms.iter().filter(move |p| p.0 == a).map(|p| p.1.clone())
    }

    /// φ^y M for y = (a, k): −∇φ M over the functions of a, +∇φ M (= `all`) at its points.
    fn moved(&self, a: usize, k: usize, m: &Mat<f64>, all: &Mat<f64>) -> Mat<f64> {
        let mut out = Mat::zeros(self.m(), m.ncols());
        for f in self.functions_of(a) {
            let n = f.len();
            gemm(out.as_mut(), true, self.dx(k).subcols(f.start, n), m.subrows(f.start, n), -1.0);
        }
        for p in self.points_of(a) {
            let mut o = out.as_mut().subrows_mut(p.start, p.len());
            o += all.subrows(p.start, p.len());
        }
        out
    }
}

impl Exchange<'_> {
    fn second_pairs(&self) -> Vec<Pairs> {
        let exists = |s: usize, levels: &[usize]| -> Vec<usize> {
            levels.iter().copied().filter(|&l| self.derived.exists(s, l)).collect()
        };
        crate::par::map(self.t.pairs.len(), |i| {
            let (a, b) = (self.t.pairs[i].a, self.t.pairs[i].b);
            let mut mixed = Vec::new();
            for la in exists(a, &FIRST) {
                for lb in exists(b, &FIRST) {
                    mixed.push(self.derived.pair((a, Some(la)), (b, Some(lb))));
                }
            }
            let one = |a: usize, b: usize| {
                exists(a, &SECOND).into_iter().map(|l| self.derived.pair((a, Some(l)), (b, None))).collect::<Vec<_>>()
            };
            let mut twice = one(a, b);
            if a != b {
                twice.extend(one(b, a));
            }
            Pairs { mixed, twice }
        })
    }

    /// S_g^y M for every coordinate y of `atoms` and matrix M (functions × any).
    fn overlap_derivatives(&self, ms: &[&Mat<f64>], atoms: Range<usize>) -> Vec<Vec<Mat<f64>>> {
        let (basis, n) = (&self.t.basis, self.t.basis.nbf);
        let batches = &self.grid.grid.batches;
        let zero =
            || (0..3 * atoms.len()).map(|_| ms.iter().map(|m| Mat::<f64>::zeros(n, m.ncols())).collect()).collect();
        let (out, ..) = crate::par::accumulate(
            batches.len(),
            || (zero(), Values::default(), WeightDerivatives::default()),
            |(out, v, wd): &mut (Vec<Vec<Mat<f64>>>, _, _), i| {
                let b = &batches[i];
                v.fill_derivatives(basis, &self.t.extents, b, 1);
                if v.functions.is_empty() {
                    return;
                }
                let (parents, of_atoms) = (b.parents(), atoms_on(basis, &v.shells));
                let on = OnGrid { b, v, parents: &parents, of_atoms: &of_atoms };
                let weights = weights(self.grid, b, wd);
                for (im, m) in ms.iter().enumerate() {
                    let local = rows(basis, m, &v.shells);
                    let f = product(on.x(), &local);
                    let df: [Mat<f64>; 3] = std::array::from_fn(|k| product(on.dx(k), &local));
                    let wf = scale_rows(f.as_ref(), &b.w);
                    for a in atoms.clone() {
                        let near = on.points_of(a).next().is_some() || on.functions_of(a).next().is_some();
                        let wa = weights.iter().find(|w| w.0 == a);
                        if !near && wa.is_none() {
                            continue;
                        }
                        for k in 0..3 {
                            let mut g = scale_rows(on.moved(a, k, &local, &df[k]).as_ref(), &b.w);
                            if let Some((_, wa)) = wa {
                                g += scale_rows(f.as_ref(), &wa[k]);
                            }
                            let mut s = Mat::zeros(v.functions.len(), m.ncols());
                            gemm(s.as_mut(), false, on.x().transpose(), g.as_ref(), 1.0);
                            add_moved_transposed(&on, a, k, &wf, &mut s);
                            scatter(&mut out[3 * (a - atoms.start) + k][im], &v.functions, &s);
                        }
                    }
                }
            },
            |a, b| {
                for (a, b) in a.0.iter_mut().flatten().zip(b.0.iter().flatten()) {
                    *a += b;
                }
            },
        );
        out
    }

    /// Second derivatives for the channels `cs`; `s1` are the derivatives of the overlap. The sums over
    /// the points are made for `atoms_per_pass` atoms at a time.
    pub fn second(&self, cs: &[Channel], s1: &[Mat<f64>], atoms_per_pass: usize) -> Second {
        let natm = s1.len() / 3;
        let nx = 3 * natm;
        let basis = &self.t.basis;
        let p = mul(&self.s, &self.r);
        let mut chans: Vec<Chan> = cs
            .iter()
            .map(|&(c, no)| {
                let c = c.subcols(0, no).to_owned();
                let d = mul(&c, &c.transpose().to_owned());
                let k = jk_snk::one_sided(self.t, self.grid, &d, self.threshold);
                let dq = mul(&d, &self.grid.q);
                let dmax = jk_snk::largest_of_shells(basis, &dq);
                let (cmax, qc) = (largest_rows(basis, &c), mul(&self.grid.q.transpose().to_owned(), &c));
                let rkc = mul(&self.r, &mul(&k, &c));
                Chan { dq, dmax, cmax, qc, k, rkc, c, b: Vec::new(), w: Vec::new() }
            })
            .collect();
        for ch in &mut chans {
            // B^y = R (S^y − S_g^y Pᵀ) C.
            let ptc = mul(&p.transpose().to_owned(), &ch.c);
            for a0 in (0..natm).step_by(atoms_per_pass) {
                let sg = self.overlap_derivatives(&[&ptc, &ch.rkc], a0..(a0 + atoms_per_pass).min(natm));
                for (sg, s1) in sg.into_iter().zip(&s1[3 * a0..]) {
                    let [sgp, w] = <[Mat<f64>; 2]>::try_from(sg).expect("two matrices");
                    ch.b.push(mul(&self.r, &(mul(s1, &ch.c) - sgp)));
                    ch.w.push(w);
                }
            }
        }
        let ks: Vec<Mat<f64>> = chans.iter().map(|c| c.k.clone()).collect();
        let [m, z] = self.corrections(cs, &ks);
        drop(ks);
        let pairs = self.second_pairs();
        let mut h = Mat::<f64>::zeros(nx, nx);
        let mut fock = Vec::with_capacity(nx);
        for a0 in (0..natm).step_by(atoms_per_pass) {
            let atoms = a0..(a0 + atoms_per_pass).min(natm);
            let (part, sums) = self.pass(&chans, &pairs, &z, natm, atoms.clone());
            h += part;
            for (i, sums) in sums.into_iter().enumerate() {
                let y = 3 * a0 + i;
                fock.push(
                    chans.iter().zip(&sums).map(|(c, s)| self.exchange_derivative(c, y, &s1[y], s, &p)).collect(),
                );
                for (c, s) in chans.iter().zip(&sums) {
                    let t = &s.n * Scale(2.0) - &s.na - &c.w[y] * Scale(2.0);
                    for x in 0..nx {
                        h[(x, y)] += super::linalg::dot(&c.b[x], &t);
                    }
                }
            }
        }
        let kappa = weight(cs.len());
        Second { hessian: symmetric(&h) * Scale(-0.5 * kappa), energy_weighted: m * Scale(0.5 * kappa), fock }
    }

    /// K^y C from the sums over the points.
    fn exchange_derivative(&self, c: &Chan, y: usize, s1: &Mat<f64>, s: &Sums, p: &Mat<f64>) -> Mat<f64> {
        // P^y K̃ C = (S^y − P S_g^y) R K̃ C.
        let pkc = mul(s1, &c.rkc) - mul(p, &c.w[y]);
        let kb = mul(&c.k.transpose().to_owned(), &c.b[y]);
        (mul(&self.grid.q, &s.n) + &s.v + (pkc + kb) * Scale(0.5)) * Scale(0.5)
    }

    /// The sums over the points for the coordinates of `atoms`: the terms of the second derivatives
    /// (x, y), and per coordinate and channel N^y and V^y. The terms without a coordinate of their own
    /// are made with the first atoms.
    fn pass(
        &self,
        chans: &[Chan],
        pairs: &[Pairs],
        z: &Mat<f64>,
        natm: usize,
        atoms: Range<usize>,
    ) -> (Mat<f64>, Vec<Vec<Sums>>) {
        let (n, nx) = (self.t.basis.nbf, 3 * natm);
        let batches = &self.grid.grid.batches;
        let zero = || -> Vec<Vec<Sums>> {
            let of = |c: &Chan| {
                let zero = || Mat::zeros(n, c.c.ncols());
                Sums { n: zero(), na: zero(), v: zero() }
            };
            (0..3 * atoms.len()).map(|_| chans.iter().map(of).collect()).collect()
        };
        let (h, sums, _) = crate::par::accumulate(
            batches.len(),
            || (vec![0.0; nx * nx], zero(), Local::default()),
            |(h, sums, w), i| self.batch(&batches[i], chans, pairs, z, natm, &atoms, w, h, sums),
            |a, b| {
                crate::par::add_into(&mut a.0, &b.0);
                for (a, b) in a.1.iter_mut().flatten().zip(b.1.iter().flatten()) {
                    a.n += &b.n;
                    a.na += &b.na;
                    a.v += &b.v;
                }
            },
        );
        (Mat::from_fn(nx, nx, |x, y| h[y * nx + x]), sums)
    }

    #[allow(clippy::too_many_arguments)]
    fn batch(
        &self,
        b: &Batch,
        chans: &[Chan],
        pairs: &[Pairs],
        z: &Mat<f64>,
        natm: usize,
        atoms: &Range<usize>,
        w: &mut Local,
        h: &mut [f64],
        sums: &mut [Vec<Sums>],
    ) {
        let (basis, m, nx) = (&self.t.basis, b.len(), 3 * natm);
        let once = atoms.start == 0;
        w.v.fill_derivatives(basis, &self.t.extents, b, 2);
        if w.v.functions.is_empty() {
            return;
        }
        let v = std::mem::take(&mut w.v);
        weighted(&v.x, &b.w, &mut w.xw);
        let need = self.threshold / jk_snk::reach(&w.xw, m);
        let (parents, of_atoms) = (b.parents(), atoms_on(basis, &v.shells));
        let on = OnGrid { b, v: &v, parents: &parents, of_atoms: &of_atoms };
        let weights = weights(self.grid, b, &mut w.weights);
        // Of the terms Σ_c: e, u, and u·φ^y + Fᵀ A^y F for the atoms of functions (the points' atoms have
        // minus the sum of all).
        let mut e = vec![0.0; m];
        times_functions(z, &v, m, -2.0, &mut w.d, &mut w.u);
        for (mu, x) in v.x.chunks_exact(m).enumerate() {
            e.iter_mut().zip(x).zip(&w.u[mu * m..]).for_each(|((e, x), u)| *e += 0.5 * x * u);
        }
        let mut change: Vec<Option<[Vec<f64>; 3]>> = vec![None; natm];
        for (ic, c) in chans.iter().enumerate() {
            jk_snk::density(self.t, m, (&v.shells, &v.functions, &v.x), &c.dq, &c.dmax, need, &mut w.d, &mut w.f);
            jk_snk::potential(self.t, b, &w.f, need, &mut w.p, &mut w.g);
            if w.g.functions == 0 {
                // (F^y is no larger than F by much where F is negligible with every partner.)
                continue;
            }
            add_energy(basis, &w.f, &w.g, m, &mut e);
            let t = self.moved_potential(b, need, w, natm);
            if once {
                self.second_potential(b, pairs, w, &parents, nx, h);
            }
            let qloc = rows(basis, &c.qc, &v.shells);
            let hc = product(w.g.view(m), &rows(basis, &c.c, &w.g.shells));
            // u += 2 h qᵀ.
            gemm(
                MatMut::from_column_major_slice_mut(&mut w.u, m, v.functions.len()),
                true,
                hc.as_ref(),
                qloc.transpose(),
                2.0,
            );
            // 2 Σ_μ F_μ T1_μ of each atom.
            for (i, &s) in t.all.shells.iter().enumerate().filter(|(_, s)| w.f.place[**s] != NOWHERE) {
                let shell = &basis.shells[s];
                debug_assert_eq!(t.all.shells[i], s);
                let of = change[shell.atom].get_or_insert_with(|| std::array::from_fn(|_| vec![0.0; m]));
                let f = &w.f.x[w.f.place[s] * m..][..shell.nfunc() * m];
                for (k, of) in of.iter_mut().enumerate() {
                    let t1 = &t.t1[k][t.all.place[s] * m..][..f.len()];
                    for (f, t) in f.chunks_exact(m).zip(t1.chunks_exact(m)) {
                        of.iter_mut().zip(f).zip(t).for_each(|((o, f), t)| *o += 2.0 * f * t);
                    }
                }
            }
            for a0 in atoms.clone().step_by(TOGETHER / 3) {
                let some = a0..(a0 + TOGETHER / 3).min(atoms.end);
                let sums = &mut sums[3 * (a0 - atoms.start)..];
                self.coordinates(&on, ic, c, &t, &weights, &hc, &qloc, need, &some, w, h, nx, sums);
            }
        }
        // −∇φ·u of each atom.
        for (a, f) in &of_atoms {
            let of = change[*a].get_or_insert_with(|| std::array::from_fn(|_| vec![0.0; m]));
            for (k, of) in of.iter_mut().enumerate() {
                for mu in f.clone() {
                    let (d, u) = (&v.dx[k][mu * m..][..m], &w.u[mu * m..][..m]);
                    of.iter_mut().zip(d).zip(u).for_each(|((o, d), u)| *o -= d * u);
                }
            }
        }
        if once {
            weight_terms(self.grid, &on, &e, &change, &mut w.weights, nx, h);
            second_functions(&on, &w.u, nx, h);
        }
        overlap_terms(basis, &on, z, atoms, nx, h);
        w.v = v;
    }

    /// T1 and T2 of the batch.
    fn moved_potential(&self, b: &Batch, need: f64, w: &mut Local, natm: usize) -> Moved {
        let (basis, m, groups) = (&self.t.basis, b.len(), b.len() / GROUP);
        let ns = basis.shells.len();
        let x = jk_snk::points(b);
        let f = &w.f;
        // F over the shells derived once, for each direction.
        let mut fd: [Vec<Lanes>; 3] = Default::default();
        let mut fslot = vec![[NOWHERE; LEVELS]; ns];
        for &s in &f.shells {
            for l in FIRST.into_iter().filter(|&l| self.derived.exists(s, l)) {
                fslot[s][l] = fd[0].len();
                let len = fd[0].len() + self.derived.primitives(s, l) * groups;
                fd.iter_mut().for_each(|fd| fd.resize(len, [0.0; GROUP]));
            }
            let shell = &basis.shells[s];
            for (d, fd) in self.derived.of(shell).first.iter().zip(&mut fd) {
                d.apply(shell, &w.p.f[w.p.fplace[s]..], groups, &fslot[s], fd);
            }
        }
        // G over derived shells (all directions at once), and per atom of λ over the shells.
        let mut gd: Vec<Lanes> = Vec::new();
        let mut gslot = vec![[NOWHERE; LEVELS]; ns];
        let mut of_atom = Vec::new();
        let mut all = OnBatch::default();
        all.clear(ns);
        let mut slot = vec![NOWHERE; ns];
        let mut ga: [Vec<Lanes>; 3] = Default::default();
        let place = |s: usize, l: usize, gslot: &mut Vec<[usize; LEVELS]>, gd: &mut Vec<Lanes>| {
            if gslot[s][l] == NOWHERE {
                // Both levels, as the derivative takes both.
                for l in FIRST.into_iter().filter(|&l| self.derived.exists(s, l)) {
                    gslot[s][l] = gd.len();
                    gd.resize(gd.len() + self.derived.primitives(s, l) * groups, [0.0; GROUP]);
                }
            }
            gslot[s][l]
        };
        for a in 0..natm {
            let mut on = OnBatch::default();
            on.clear(ns);
            ga.iter_mut().for_each(Vec::clear);
            for &l in f.shells.iter().filter(|&&l| basis.shells[l].atom == a) {
                for &(_, o, pair) in &self.t.partners[l] {
                    let o = o as usize;
                    let both = w.p.fplace[o] != NOWHERE;
                    for p in &self.pairs[pair as usize] {
                        let level = p.la.expect("a is derived");
                        if p.a == l {
                            // The derivative on λ: every direction on its own; T1 of λ with the first.
                            let size = w.p.fmax[l].max(if both { w.p.fmax[o] } else { 0.0 });
                            let limit = need / size;
                            if p.pair.bound() <= limit || p.pair.bound_at(b) <= limit {
                                continue;
                            }
                            if slot[o] == NOWHERE {
                                slot[o] = ga[0].len();
                                on.push(basis, o);
                                let len = ga[0].len() + primitives(&basis.shells[o]) * groups;
                                ga.iter_mut().for_each(|g| g.resize(len, [0.0; GROUP]));
                            }
                            for k in 0..3 {
                                let (from, to) = (p.order([fslot[l][level], NOWHERE]), p.order([NOWHERE, slot[o]]));
                                p.pair.apply(x, &fd[k], from, &mut ga[k], to, 0.1 * limit, &mut w.p.work);
                            }
                            if both {
                                let g = place(l, level, &mut gslot, &mut gd);
                                let (from, to) = (p.order([NOWHERE, w.p.fplace[o]]), p.order([g, NOWHERE]));
                                p.pair.apply(x, &w.p.f, from, &mut gd, to, 0.1 * limit, &mut w.p.work);
                            }
                        } else if !both {
                            // T1 of a shell whose own F is negligible.
                            let limit = need / w.p.fmax[l];
                            if p.pair.bound() <= limit || p.pair.bound_at(b) <= limit {
                                continue;
                            }
                            let g = place(o, level, &mut gslot, &mut gd);
                            let (from, to) = (p.order([NOWHERE, w.p.fplace[l]]), p.order([g, NOWHERE]));
                            p.pair.apply(x, &w.p.f, from, &mut gd, to, 0.1 * limit, &mut w.p.work);
                        }
                    }
                }
            }
            if on.functions == 0 {
                continue;
            }
            on.x.resize(3 * on.functions * m, 0.0);
            for (g, x) in ga.iter().zip(on.x.chunks_exact_mut(on.functions * m)) {
                for &s in &on.shells {
                    from_primitives(
                        &basis.shells[s],
                        &g[slot[s]..],
                        groups,
                        &mut x.as_chunks_mut().0[on.place[s] * groups..],
                    );
                }
            }
            for &s in &on.shells {
                slot[s] = NOWHERE;
                if all.place[s] == NOWHERE {
                    all.push(basis, s);
                }
            }
            of_atom.push(OfAtom { atom: a, on });
        }
        for s in (0..ns).filter(|&s| gslot[s].iter().any(|&g| g != NOWHERE)) {
            if all.place[s] == NOWHERE {
                all.push(basis, s);
            }
        }
        let t1: [Vec<f64>; 3] = std::array::from_fn(|k| {
            let mut out = vec![0.0; all.functions * m];
            let mut local = Vec::new();
            for &s in all.shells.iter().filter(|&&s| gslot[s].iter().any(|&g| g != NOWHERE)) {
                let shell = &basis.shells[s];
                local.clear();
                local.resize(primitives(shell) * groups, [0.0; GROUP]);
                self.derived.of(shell).first[k].collect(shell, &gd, groups, &gslot[s], &mut local);
                from_primitives(shell, &local, groups, &mut out.as_chunks_mut().0[all.place[s] * groups..]);
            }
            out
        });
        let total = total(basis, m, &all, &t1, &of_atom);
        w.fd = fd;
        w.fslot = fslot;
        Moved { all, t1, total, of_atom }
    }

    /// Adds Σ_g w Fᵀ A^xy F.
    fn second_potential(
        &self,
        b: &Batch,
        pairs: &[Pairs],
        w: &mut Local,
        parents: &[(usize, Range<usize>)],
        nx: usize,
        h: &mut [f64],
    ) {
        let (basis, m, groups) = (&self.t.basis, b.len(), b.len() / GROUP);
        let x = jk_snk::points(b);
        let f = &w.f;
        let mut mass = vec![0.0; basis.shells.len()];
        for &s in &f.shells {
            let f = &f.x[f.place[s] * m..][..basis.shells[s].nfunc() * m];
            mass[s] = f.chunks_exact(m).map(|f| f.iter().zip(&b.w).map(|(f, w)| f.abs() * w).sum()).fold(0.0, f64::max);
        }
        let fmax = &w.p.fmax;
        let limit = |p: &DerivedPair| {
            let limit = self.energy_threshold / (mass[p.a] * fmax[p.b]).min(fmax[p.a] * mass[p.b]);
            (p.pair.bound() > limit && p.pair.bound_at(b) > limit).then_some(0.1 * limit)
        };
        let mut slots = vec![[NOWHERE; LEVELS]; basis.shells.len()];
        let mut gd: Vec<Lanes> = Vec::new();
        let mut g: Vec<Lanes> = Vec::new();
        let mut t = vec![[0.0; GROUP]; groups];
        for &s in &f.shells {
            for &(_, o, pair) in &self.t.partners[s] {
                let o = o as usize;
                if o > s || w.p.fplace[o] == NOWHERE {
                    continue;
                }
                let pairs = &pairs[pair as usize];
                for p in &pairs.twice {
                    let Some(cutoff) = limit(p) else { continue };
                    let level = p.la.expect("a is derived");
                    if slots[p.a][level] == NOWHERE {
                        for l in SECOND.into_iter().filter(|&l| self.derived.exists(p.a, l)) {
                            slots[p.a][l] = gd.len();
                            gd.resize(gd.len() + self.derived.primitives(p.a, l) * groups, [0.0; GROUP]);
                        }
                    }
                    let (from, to) = (p.order([NOWHERE, w.p.fplace[p.b]]), p.order([slots[p.a][level], NOWHERE]));
                    p.pair.apply(x, &w.p.f, from, &mut gd, to, cutoff, &mut w.p.work);
                }
                // Both once: twice for the two orders of the derivatives (the result is made symmetric),
                // and twice again if the shells differ.
                let count = if s == o { 2.0 } else { 4.0 };
                for p in &pairs.mixed {
                    let Some(cutoff) = limit(p) else { continue };
                    let (la, lb) = (p.la.expect("derived"), p.lb.expect("derived"));
                    let len = self.derived.primitives(p.a, la) * groups;
                    let [aa, ab] = [p.a, p.b].map(|s| basis.shells[s].atom);
                    for l in 0..3 {
                        g.clear();
                        g.resize(len, [0.0; GROUP]);
                        let (from, to) = (p.order([NOWHERE, w.fslot[p.b][lb]]), p.order([0, NOWHERE]));
                        p.pair.apply(x, &w.fd[l], from, &mut g, to, cutoff, &mut w.p.work);
                        for k in 0..3 {
                            t.fill([0.0; GROUP]);
                            let f = &w.fd[k][w.fslot[p.a][la]..][..len];
                            for (f, g) in f.chunks_exact(groups).zip(g.chunks_exact(groups)) {
                                for ((t, f), g) in t.iter_mut().zip(f).zip(g) {
                                    (0..GROUP).for_each(|i| t[i] += f[i] * g[i]);
                                }
                            }
                            let v = |i: usize| count * b.w[i] * t.as_flattened()[i];
                            add_block(parents, v, [(aa, k), (ab, l)], nx, h);
                        }
                    }
                }
            }
        }
        for &s in f.shells.iter().filter(|&&s| slots[s].iter().any(|&x| x != NOWHERE)) {
            let shell = &basis.shells[s];
            for k in 0..3 {
                for l in 0..3 {
                    t.fill([0.0; GROUP]);
                    let d = &self.derived.of(shell).second[second(k, l)];
                    d.dot(shell, &w.p.f[w.p.fplace[s]..], &gd, groups, &slots[s], &mut t);
                    let v = |i: usize| 2.0 * b.w[i] * t.as_flattened()[i];
                    add_block(parents, v, [(shell.atom, k), (shell.atom, l)], nx, h);
                }
            }
        }
    }

    /// For every coordinate y of `atoms`: N^y, V^y, and 2 w (D Q φ^x)·(A F^y + 2 A^y F) for all x.
    #[allow(clippy::too_many_arguments)]
    fn coordinates(
        &self,
        on: &OnGrid,
        ic: usize,
        c: &Chan,
        t: &Moved,
        weights: &[(usize, [Vec<f64>; 3])],
        hc: &Mat<f64>,
        qloc: &Mat<f64>,
        need: f64,
        atoms: &Range<usize>,
        w: &mut Local,
        h: &mut [f64],
        nx: usize,
        sums: &mut [Vec<Sums>],
    ) {
        let (basis, b, m, no) = (&self.t.basis, on.b, on.m(), c.c.ncols());
        let nmu = on.v.functions.len();
        let q = product(on.x(), qloc);
        let dq: [Mat<f64>; 3] = std::array::from_fn(|k| product(on.dx(k), qloc));
        let (wq, wh) = (scale_rows(q.as_ref(), &b.w), scale_rows(hc.as_ref(), &b.w));
        let gfun = functions(basis, &w.g.shells);
        let g = w.g.view(m);
        let all = functions(basis, &t.all.shells);
        let call = rows(basis, &c.c, &t.all.shells);
        let mut u = vec![0.0; m * nmu];
        // z^y = q^y + ½ φᵀ B^y, and F^y = z^y Cᵀ, whose potentials are made together.
        let ys: Vec<(usize, usize)> = atoms.clone().flat_map(|a| (0..3).map(move |k| (a, k))).collect();
        let qys: Vec<Mat<f64>> = ys.iter().map(|&(a, k)| on.moved(a, k, qloc, &dq[k])).collect();
        let z = |(&(a, k), qy): (&(usize, usize), &Mat<f64>)| {
            let mut zy = qy.clone();
            gemm(zy.as_mut(), true, on.x(), rows(basis, &c.b[3 * a + k], &on.v.shells).as_ref(), 0.5);
            zy
        };
        let zys: Vec<Mat<f64>> = ys.iter().zip(&qys).map(z).collect();
        let size = zys.iter().map(largest_row).fold(0.0, f64::max);
        let (fy, gy) = (&mut w.fy, &mut w.gy);
        fy.clear(basis.shells.len());
        for s in 0..basis.shells.len() {
            let Some(&(top, ..)) = self.t.partners[s].first() else { continue };
            if size * c.cmax[s] * top > need {
                fy.push(basis, s);
            }
        }
        let nf = fy.functions;
        fy.x.resize(ys.len() * nf * m, 0.0);
        if nf > 0 {
            let cloc = rows(basis, &c.c, &fy.shells);
            for (zy, f) in zys.iter().zip(fy.x.chunks_exact_mut(nf * m)) {
                gemm(MatMut::from_column_major_slice_mut(f, m, nf), false, zy.as_ref(), cloc.transpose(), 1.0);
            }
        }
        drop(zys);
        jk_snk::potentials(self.t, b, fy, ys.len(), need, &mut w.blocks, gy);
        let (cg, gyfun) = (rows(basis, &c.c, &gy.shells), functions(basis, &gy.shells));
        for a in atoms.clone() {
            let of_atom = t.of_atom.iter().find(|t| t.atom == a);
            let wa = weights.iter().find(|w| w.0 == a);
            // The rows of T1 on a.
            let own: Vec<usize> = t.all.shells.iter().copied().filter(|&s| basis.shells[s].atom == a).collect();
            for k in 0..3 {
                let y = 3 * a + k;
                let i = y - 3 * atoms.start;
                let (qy, ga) = (&qys[i], gy.of(i, m));
                let ha = product(ga, &cg);
                // h_T, and Σ_g w (A^y F) qᵀ into V.
                let mut ht = Mat::<f64>::zeros(m, no);
                let sum = &mut sums[i][ic];
                let mut into_v = |list: &[usize], g: MatRef<f64>, q: MatRef<f64>, sign: f64| {
                    let mut local = Mat::zeros(list.len(), no);
                    gemm(local.as_mut(), false, g.transpose(), q, sign);
                    scatter(&mut sum.v, list, &local);
                };
                for &s in &own {
                    let (shell, at) = (&basis.shells[s], t.all.place[s]);
                    let nf = shell.nfunc();
                    let t1 = view(&t.t1[k][at * m..], m, nf);
                    gemm(ht.as_mut(), true, t1, c.c.subrows(shell.start, nf), 1.0);
                    into_v(&functions(basis, &[s]), t1, wq.as_ref(), 1.0);
                }
                if let Some(OfAtom { on, .. }) = of_atom {
                    let t2 = view(&on.x[k * on.functions * m..], m, on.functions);
                    gemm(ht.as_mut(), true, t2, rows(basis, &c.c, &on.shells).as_ref(), 1.0);
                    into_v(&functions(basis, &on.shells), t2, wq.as_ref(), 1.0);
                }
                for p in on.points_of(a) {
                    let total = view(&t.total[k], m, t.all.functions).subrows(p.start, p.len());
                    gemm(ht.as_mut().subrows_mut(p.start, p.len()), true, total, call.as_ref(), -1.0);
                    into_v(&all, total, wq.subrows(p.start, p.len()), -1.0);
                }
                into_v(&gyfun, ga, wq.as_ref(), 1.0);
                // G (w q)^y.
                let mut wqy = scale_rows(qy.as_ref(), &b.w);
                if let Some((_, wa)) = wa {
                    wqy += scale_rows(q.as_ref(), &wa[k]);
                }
                into_v(&gfun, g, wqy.as_ref(), 1.0);
                // N^y and its part with h_A.
                let mut local = Mat::zeros(nmu, no);
                gemm(local.as_mut(), false, on.x().transpose(), scale_rows(ha.as_ref(), &b.w).as_ref(), 1.0);
                scatter(&mut sum.na, &on.v.functions, &local);
                let mut rest = scale_rows(ht.as_ref(), &b.w);
                if let Some((_, wa)) = wa {
                    rest += scale_rows(hc.as_ref(), &wa[k]);
                }
                gemm(local.as_mut(), true, on.x().transpose(), rest.as_ref(), 1.0);
                add_moved_transposed(on, a, k, &wh, &mut local);
                scatter(&mut sum.n, &on.v.functions, &local);
                let both = ha + ht * Scale(2.0);
                gemm(MatMut::from_column_major_slice_mut(&mut u, m, nmu), false, both.as_ref(), qloc.transpose(), 2.0);
                add_functions(basis, b, on.v, &u, &mut h[y * nx..(y + 1) * nx]);
            }
        }
    }
}

/// w^y of the batch's points: per atom, for its three directions.
pub(super) fn weights(grid: &Fitted, b: &Batch, wd: &mut WeightDerivatives) -> Vec<(usize, [Vec<f64>; 3])> {
    let mut out: Vec<(usize, [Vec<f64>; 3])> = Vec::new();
    for i in (0..b.len()).filter(|&i| b.w[i] != 0.0) {
        grid.grid.weight_derivatives(b, i, false, wd);
        for (&a, f) in wd.atoms.iter().zip(wd.first.chunks_exact(3)) {
            let at = out.iter().position(|w| w.0 == a).unwrap_or_else(|| {
                out.push((a, std::array::from_fn(|_| vec![0.0; b.len()])));
                out.len() - 1
            });
            (0..3).for_each(|k| out[at].1[k][i] = b.w[i] * f[k]);
        }
    }
    out
}

/// Adds Σ_g [w^xy e + 2 w^x (u·φ^y + Fᵀ A^y F)], with the brackets for the atoms of functions in
/// `change`.
pub(super) fn weight_terms(
    grid: &Fitted,
    on: &OnGrid,
    e: &[f64],
    change: &[Option<[Vec<f64>; 3]>],
    wd: &mut WeightDerivatives,
    nx: usize,
    h: &mut [f64],
) {
    let b = on.b;
    for i in (0..b.len()).filter(|&i| b.w[i] != 0.0) {
        grid.grid.weight_derivatives(b, i, true, wd);
        let n = wd.first.len();
        let at = |x: usize| 3 * wd.atoms[x / 3] + x % 3;
        for x in 0..n {
            for y in 0..n {
                h[at(y) * nx + at(x)] += b.w[i] * e[i] * wd.second[y * n + x];
            }
            let wx = 2.0 * b.w[i] * wd.first[x];
            for (a, of) in change.iter().enumerate() {
                let Some(of) = of else { continue };
                for k in 0..3 {
                    h[(3 * a + k) * nx + at(x)] += wx * of[k][i];
                    h[(3 * b.atom[i] as usize + k) * nx + at(x)] -= wx * of[k][i];
                }
            }
        }
    }
}

/// Adds −2 Σ_g w φ^xᵀ Z φ^y for the coordinates y of `atoms`.
pub(super) fn overlap_terms(basis: &Basis, on: &OnGrid, z: &Mat<f64>, atoms: &Range<usize>, nx: usize, h: &mut [f64]) {
    let list = &on.v.functions;
    let zloc = Mat::from_fn(list.len(), list.len(), |i, j| z[(list[i], list[j])]);
    let dz: [Mat<f64>; 3] = std::array::from_fn(|k| product(on.dx(k), &zloc));
    for a in atoms.clone() {
        if on.points_of(a).next().is_none() && on.functions_of(a).next().is_none() {
            continue;
        }
        for k in 0..3 {
            let u = on.moved(a, k, &zloc, &dz[k]) * Scale(-2.0);
            let u: Vec<f64> = (0..u.ncols()).flat_map(|j| u.col_as_slice(j)).copied().collect();
            let y = 3 * a + k;
            add_functions(basis, on.b, on.v, &u, &mut h[y * nx..(y + 1) * nx]);
        }
    }
}

/// T1 and T2 of a batch (see the module documentation).
pub(super) struct Moved {
    /// The shells of T1 and of the sums.
    pub all: OnBatch,
    pub t1: [Vec<f64>; 3],
    /// T1 + Σ_a T2_a.
    pub total: [Vec<f64>; 3],
    pub of_atom: Vec<OfAtom>,
}

/// T1 + Σ_a T2_a over the shells of `all`.
pub(super) fn total(basis: &Basis, m: usize, all: &OnBatch, t1: &[Vec<f64>; 3], of_atom: &[OfAtom]) -> [Vec<f64>; 3] {
    std::array::from_fn(|k| {
        let mut out = t1[k].clone();
        for a in of_atom {
            let x = &a.on.x[k * a.on.functions * m..];
            for &s in &a.on.shells {
                let len = basis.shells[s].nfunc() * m;
                let from = &x[a.on.place[s] * m..][..len];
                out[all.place[s] * m..][..len].iter_mut().zip(from).for_each(|(o, x)| *o += x);
            }
        }
        out
    })
}

/// Per core: scratch space of a batch.
#[derive(Default)]
struct Local {
    v: Values,
    xw: Vec<f64>,
    f: OnBatch,
    g: OnBatch,
    /// F^y and A F^y of some coordinates.
    fy: OnBatch,
    gy: OnBatch,
    d: Vec<f64>,
    u: Vec<f64>,
    p: Primitives,
    blocks: Blocks,
    weights: WeightDerivatives,
    /// F over the shells derived once, for each direction, and its places.
    fd: [Vec<Lanes>; 3],
    fslot: Vec<[usize; LEVELS]>,
}

/// out += (φ^y)ᵀ M for y = (a, k), M over the points.
fn add_moved_transposed(on: &OnGrid, a: usize, k: usize, m: &Mat<f64>, out: &mut Mat<f64>) {
    for f in on.functions_of(a) {
        let o = out.as_mut().subrows_mut(f.start, f.len());
        gemm(o, true, on.dx(k).subcols(f.start, f.len()).transpose(), m.as_ref(), -1.0);
    }
    for p in on.points_of(a) {
        let d = on.dx(k).subrows(p.start, p.len());
        gemm(out.as_mut(), true, d.transpose(), m.subrows(p.start, p.len()), 1.0);
    }
}

/// Adds a second derivative with respect to the centres a (direction k) and b (l), `v` at each
/// point: ∂_a ∂_b, where the point moves the other way.
pub(super) fn add_block(
    parents: &[(usize, Range<usize>)],
    v: impl Fn(usize) -> f64,
    [(a, k), (b, l)]: [(usize, usize); 2],
    nx: usize,
    h: &mut [f64],
) {
    for (p, range) in parents {
        let v: f64 = range.clone().map(&v).sum();
        for (x, sx) in [(a, 1.0), (*p, -1.0)] {
            for (y, sy) in [(b, 1.0), (*p, -1.0)] {
                h[(3 * y + l) * nx + 3 * x + k] += sx * sy * v;
            }
        }
    }
}

/// Adds Σ_g w u·φ^xy.
pub(super) fn second_functions(on: &OnGrid, u: &[f64], nx: usize, h: &mut [f64]) {
    let m = on.m();
    for (a, f) in on.of_atoms {
        for k in 0..3 {
            for l in 0..3 {
                let d = &on.v.dx[3 + second(k, l)];
                let v = |i: usize| on.b.w[i] * f.clone().map(|mu| u[mu * m + i] * d[mu * m + i]).sum::<f64>();
                add_block(on.parents, v, [(*a, k), (*a, l)], nx, h);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::snk_derivs::tests::{full_gradient, grid, in_pool, orbitals};
    use super::*;
    use crate::integrals::one_deriv;

    /// The Hessian at fixed orbitals and the derivatives of K are those of finite differences of the
    /// gradient and of K, on a grid far too coarse for the exact ones; the atoms in one pass or several.
    #[test]
    fn exchange_second_derivatives_are_those_of_the_grids_energy() {
        in_pool(|| {
            for (basis, occupied) in [("sto-3g", &[5][..]), ("6-31g", &[5, 4]), ("cc-pvdz", &[5])] {
                let (mol, t) = grid(basis, None);
                let c = orbitals(&mol, &t.basis);
                let cs: Vec<Channel> = occupied.iter().map(|&n| (&c, n)).collect();
                let (s1, _) = one_deriv::first(&mol, &t.basis);
                let e = Exchange::new(&t, 1e-14);
                let Second { mut hessian, energy_weighted, fock } = e.second(&cs, &s1, 3);
                let batched = e.second(&cs, &s1, 2);
                assert!((&hessian - &batched.hessian).norm_max() < 1e-10, "{basis}: passes differ");
                let n = t.basis.nbf;
                hessian += one_deriv::second_contracted(&mol, &t.basis, &Mat::zeros(n, n), &energy_weighted);
                for y in [1, 5, 6] {
                    let h = 2e-3;
                    let differences = |f: &dyn Fn(f64) -> Mat<f64>| {
                        ((f(h) - f(-h)) * Scale(8.0) - (f(2.0 * h) - f(-2.0 * h))) * Scale(1.0 / (12.0 * h))
                    };
                    for (ic, &(c, no)) in cs.iter().enumerate() {
                        let co = c.subcols(0, no);
                        let d = co * co.transpose();
                        let fd = differences(&|h| {
                            let t = grid(basis, Some((y, h))).1;
                            jk_snk::exchange(&t, t.grid(false), &d, 1e-14) * co
                        });
                        let worst = (&fd - &fock[y][ic]).norm_max();
                        assert!(worst < 1e-7, "{basis}: K along {y}, channel {ic}: {worst:e}");
                    }
                    let fd = differences(&|h| {
                        let (mol, t) = grid(basis, Some((y, h)));
                        let g = full_gradient(&mol, &t, &cs);
                        Mat::from_fn(9, 1, |x, _| g[x])
                    });
                    for x in 0..9 {
                        let (a, b) = (hessian[(x, y)], fd[(x, 0)]);
                        assert!((a - b).abs() < 1e-6, "{basis}: Hessian ({x}, {y}): {a} {b}");
                    }
                }
            }
        });
    }
}
