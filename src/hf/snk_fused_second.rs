//! The second derivatives of `snk_second.rs` (notation as there) with less work, continuing `snk_fused.rs`.
//! Beside what is avoided there:
//!
//! - With z^y = q^y + ½ φᵀ B^y (F^y = z^y Cᵀ), all terms of X^xy with A F^y and A^y F are one product over the
//!   points and the orbitals,
//!
//!     Σ_g w z^x · (2 h_A^y + 4 h_T^y) + 2 B^x · Σ_g (w φ)^y hᵀ,
//!
//!   as B^x · Σ_g w φ h_Aᵀ = 2 Σ_g w (z^x − q^x) · h_A: neither u^y nor the part of N^y with h_A is formed.
//! - What moves with a function is a sum over the points for all functions, Σ_g w φ ∇φᵀ, not one per atom.
//! - What a displaced atom does not change: every atom has its own lists of shells and orbitals in a batch
//!   (`snk_stacked.rs`). With one list for many atoms, the products with C take atoms × functions × orbitals of the
//!   whole batch, which soon costs more than the integrals.
//! - The last atom: nothing changes when all atoms move together, on any grid that moves with them, so its
//!   derivatives are minus the sum of the others'.

use std::ops::Range;

use faer::{Mat, MatMut, MatRef, Scale};

use super::jk_snk::{self, OnBatch, TOGETHER, functions};
use super::orbitals::{Channel, weight};
use super::snk_derivs::{add_energy, mul, symmetric, times_functions};
use super::snk_fused::{
    Exchange, Local, ORBITAL_SHARE, Occupied, gemm, largest_in_shells, largest_values, mass, pairs_of_order, part, view,
};
use super::snk_second::{
    Moved, OfAtom, OnGrid, Second, add_block, atoms_on, overlap_terms, second_functions, total, weight_terms, weights,
};
use super::snk_stacked::{self, Stacked};
use crate::grid::{Batch, GROUP, WeightDerivatives};
use crate::integrals::eri_grid::{Values, weighted};
use crate::integrals::potential::{Lanes, NOWHERE, Pair, from_primitives};
use crate::integrals::potential_fused::{BOTH, Exponents, MovedPair, SECOND};

/// What a channel needs in all batches.
struct Chan {
    o: Occupied,
    /// K̃, and R K̃ C.
    k: Mat<f64>,
    rkc: Mat<f64>,
    /// B^y of every coordinate with its largest element per shell and orbital, and S_g^y R K̃ C.
    b: Vec<Mat<f64>>,
    bmax: Vec<Mat<f64>>,
    w: Vec<Mat<f64>>,
}

/// Sums over the points for a coordinate and a channel.
struct Sums {
    /// Σ_g w φ (h_A + h_T)ᵀ and Σ_g (w φ)^y hᵀ.
    n: Mat<f64>,
    p: Mat<f64>,
    v: Mat<f64>,
}

/// w^y at the points of a batch: per atom, for its three directions.
type Weights = [(usize, [Vec<f64>; 3])];

fn strided_mut(x: &mut [f64], rows: usize, cols: usize, stride: usize) -> MatMut<'_, f64> {
    if cols == 0 {
        return MatMut::from_column_major_slice_mut(&mut x[..0], rows, 0);
    }
    MatMut::from_column_major_slice_with_stride_mut(&mut x[..stride * (cols - 1) + rows], rows, cols, stride)
}

/// out += c a b on this core.
fn add_product(out: MatMut<f64>, a: MatRef<f64>, b: MatRef<f64>, c: f64) {
    faer::linalg::matmul::matmul(out, faer::Accum::Add, a, b, c, faer::Par::Seq);
}

/// Every column of `x` (`m` points each) times w.
fn times(x: &[f64], w: &[f64]) -> Vec<f64> {
    x.chunks_exact(w.len()).flat_map(|x| x.iter().zip(w).map(|(x, w)| x * w)).collect()
}

/// Adds `x` (rows `list`, columns `of`) to a matrix over all.
fn scatter(out: &mut Mat<f64>, list: impl Iterator<Item = usize> + Clone, of: &[usize], x: &[f64]) {
    let n = list.clone().count();
    for (&j, x) in of.iter().zip(x.chunks_exact(n.max(1))) {
        let column = out.col_as_slice_mut(j);
        list.clone().zip(x).for_each(|(i, x)| column[i] += x);
    }
}

/// Σ_g (w φ)^y kᵀ for `k` over the points and `no` orbitals, except for what moves with the functions: calls `add`
/// with the atom and the direction of y and the matrix (functions of the batch × orbitals).
fn points_moved(
    on: &OnGrid,
    weights: &Weights,
    atoms: &Range<usize>,
    (k, no): (&[f64], usize),
    mut add: impl FnMut(usize, usize, &[f64]),
) {
    let m = on.m();
    let mut local = vec![0.0; on.v.functions.len() * no];
    let kw = times(k, &on.b.w);
    for (a, p) in on.parents.iter().filter(|p| atoms.contains(&p.0)) {
        for x in 0..3 {
            let d = on.dx(x).subrows(p.start, p.len());
            gemm(&mut local, false, d.transpose(), view(&kw, m, no).subrows(p.start, p.len()), 1.0);
            add(*a, x, &local);
        }
    }
    for (a, wa) in weights.iter().filter(|w| atoms.contains(&w.0)) {
        for x in 0..3 {
            gemm(&mut local, false, on.x().transpose(), view(&times(k, &wa[x]), m, no), 1.0);
            add(*a, x, &local);
        }
    }
}

/// S_g^y M of some matrices M: per coordinate y, per M.
type OverlapTerms = Vec<Vec<Mat<f64>>>;

impl Exchange<'_> {
    /// S_g^y M for every coordinate y of `atoms` and matrix M (functions × orbitals), without what moves with the
    /// functions; and Σ_g w φ ∇φᵀ, which gives that for all atoms.
    fn overlap_derivatives(&self, ms: &[&Mat<f64>], atoms: Range<usize>) -> (OverlapTerms, [Mat<f64>; 3]) {
        let (basis, n) = (&self.t.basis, self.t.basis.nbf);
        let batches = &self.grid.grid.batches;
        let largest: Vec<Mat<f64>> = ms.iter().map(|m| largest_in_shells(basis, m)).collect();
        let zero = || -> (OverlapTerms, [Mat<f64>; 3]) {
            let of = |_| ms.iter().map(|m| Mat::<f64>::zeros(n, m.ncols())).collect();
            ((0..3 * atoms.len()).map(of).collect(), std::array::from_fn(|_| Mat::zeros(n, n)))
        };
        let (out, ..) = crate::par::accumulate(
            batches.len(),
            || {
                (
                    zero(),
                    Values::default(),
                    WeightDerivatives::default(),
                    Vec::new(),
                    [Vec::new(), Vec::new(), Vec::new()],
                )
            },
            |((out, ds), v, wd, xw, [part_of, f, local]), i| {
                let b = &batches[i];
                v.fill_derivatives(basis, &self.t.extents, b, 1);
                let (m, nmu) = (b.len(), v.functions.len());
                if nmu == 0 {
                    return;
                }
                weighted(&v.x, &b.w, xw);
                local.resize(nmu * nmu, 0.0);
                for (k, d) in ds.iter_mut().enumerate() {
                    gemm(local, false, view(xw, m, nmu).transpose(), view(&v.dx[k], m, nmu), 1.0);
                    scatter(d, v.functions.iter().copied(), &v.functions, local);
                }
                let (parents, of_atoms) = (b.parents(), atoms_on(basis, &v.shells));
                let on = OnGrid { b, v, parents: &parents, of_atoms: &of_atoms };
                let weights = weights(self.grid, b, wd);
                let xmax = largest_values(basis, &v.shells, &v.x, m);
                let need = ORBITAL_SHARE * self.threshold / jk_snk::reach(xw, m);
                for (im, (mat, largest)) in ms.iter().zip(&largest).enumerate() {
                    let bound =
                        |j: &usize| v.shells.iter().zip(&xmax).map(|(&s, x)| x * largest[(s, *j)]).sum::<f64>() > need;
                    let near: Vec<usize> = (0..mat.ncols()).filter(bound).collect();
                    part(mat, &v.functions, &near, part_of);
                    f.resize(m * near.len(), 0.0);
                    local.resize(nmu * near.len().max(nmu), 0.0);
                    gemm(f, false, on.x(), view(part_of, nmu, near.len()), 1.0);
                    points_moved(&on, &weights, &atoms, (f, near.len()), |a, k, x| {
                        scatter(&mut out[3 * (a - atoms.start) + k][im], v.functions.iter().copied(), &near, x)
                    });
                    // Σ_g w φ (φ^yᵀ M)ᵀ at the points of y's atom.
                    for (a, p) in parents.iter().filter(|p| atoms.contains(&p.0)) {
                        for k in 0..3 {
                            let mut df = vec![0.0; p.len() * near.len()];
                            let d = on.dx(k).subrows(p.start, p.len());
                            gemm(&mut df, false, d, view(part_of, nmu, near.len()), 1.0);
                            let xw = view(xw, m, nmu).subrows(p.start, p.len());
                            gemm(local, false, xw.transpose(), view(&df, p.len(), near.len()), 1.0);
                            let out = &mut out[3 * (a - atoms.start) + k][im];
                            scatter(out, v.functions.iter().copied(), &near, &local[..nmu * near.len()]);
                        }
                    }
                }
            },
            |a, b| {
                a.0.0.iter_mut().flatten().zip(b.0.0.iter().flatten()).for_each(|(a, b)| *a += b);
                a.0.1.iter_mut().zip(&b.0.1).for_each(|(a, b)| *a += b);
            },
        );
        out
    }

    /// [`super::snk_second`]'s `second`, without its derived shells: second derivatives for the channels `cs`;
    /// `s1` are the derivatives of the overlap. The sums over the points are made for `atoms_per_pass` atoms at a
    /// time.
    pub fn second(&self, cs: &[Channel], s1: &[Mat<f64>], atoms_per_pass: usize) -> Second {
        let natm = s1.len() / 3;
        let (nx, basis, n) = (3 * natm, &self.t.basis, self.t.basis.nbf);
        // The last atom's derivatives are minus the sum of the others'.
        let kept = natm - 1;
        let passes = || (0..kept).step_by(atoms_per_pass).map(|a| a..(a + atoms_per_pass).min(kept));
        let p = mul(&self.s, &self.r);
        let pt = p.transpose().to_owned();
        let mut chans: Vec<Chan> = cs
            .iter()
            .map(|&c| {
                let o = Occupied::new(self.t, self.grid, c);
                let k = jk_snk::one_sided(self.t, self.grid, &mul(&o.c, &o.c.transpose().to_owned()), self.threshold);
                let rkc = mul(&self.r, &mul(&k, &o.c));
                Chan { o, k, rkc, b: Vec::new(), bmax: Vec::new(), w: Vec::new() }
            })
            .collect();
        for ch in &mut chans {
            // B^y = R (S^y − S_g^y Pᵀ) C.
            let ptc = mul(&pt, &ch.o.c);
            for atoms in passes() {
                let ms = [&ptc, &ch.rkc];
                let (sg, d) = self.overlap_derivatives(&ms, atoms.clone());
                for (i, mut sg) in sg.into_iter().enumerate() {
                    let (y, k) = (3 * atoms.start + i, i % 3);
                    // What moves with the functions of the atom.
                    for s in basis.shells.iter().filter(|s| s.atom == y / 3) {
                        let d = d[k].subcols(s.start, s.nfunc());
                        for (sg, m) in sg.iter_mut().zip(ms) {
                            let par = faer::get_global_parallelism();
                            let add = faer::Accum::Add;
                            faer::linalg::matmul::matmul(sg.as_mut(), add, d, m.subrows(s.start, s.nfunc()), -1.0, par);
                            let rows = sg.as_mut().subrows_mut(s.start, s.nfunc());
                            faer::linalg::matmul::matmul(rows, add, d.transpose(), m, -1.0, par);
                        }
                    }
                    let [sgp, w] = <[Mat<f64>; 2]>::try_from(sg).expect("two matrices");
                    let b = mul(&self.r, &(mul(&s1[y], &ch.o.c) - sgp));
                    ch.bmax.push(largest_in_shells(basis, &b));
                    ch.b.push(b);
                    ch.w.push(w);
                }
            }
        }
        let kcs: Vec<Mat<f64>> = chans.iter().map(|c| mul(&c.k, &c.o.c)).collect();
        let [m, z] = self.corrections(chans.iter().map(|c| &c.o), &kcs);
        // From the localized orbitals back to those of the channels: Cᵀ S C.
        let back: Vec<Mat<f64>> = chans
            .iter()
            .zip(cs)
            .map(|(ch, &(c, no))| mul(&ch.o.c.transpose().to_owned(), &mul(&self.s, &c.subcols(0, no).to_owned())))
            .collect();
        let second = pairs_of_order(self.t, 2);
        let mut h = Mat::<f64>::zeros(nx, nx);
        let mut fock: Vec<Vec<Mat<f64>>> = Vec::with_capacity(nx);
        for atoms in passes() {
            let (part, sums) = self.pass(&chans, &second, &z, natm, atoms.clone());
            h += part;
            for (i, sums) in sums.into_iter().enumerate() {
                let y = 3 * atoms.start + i;
                for (c, s) in chans.iter().zip(&sums) {
                    let t = (&s.p - &c.w[y]) * Scale(2.0);
                    for x in 0..3 * kept {
                        h[(x, y)] += super::linalg::dot(&c.b[x], &t);
                    }
                }
                let k = |((c, s), back): ((&Chan, Sums), &Mat<f64>)| {
                    // K^y C = ½ [½ P^y K̃ C + Q N^y + V^y + ½ K̃ᵀ B^y], P^y K̃ C = (S^y − P S_g^y) R K̃ C.
                    let pkc = mul(&s1[y], &c.rkc) - mul(&p, &c.w[y]);
                    let kb = mul(&c.k.transpose().to_owned(), &c.b[y]);
                    mul(&((mul(&self.grid.q, &(s.n + s.p)) + s.v + (pkc + kb) * Scale(0.5)) * Scale(0.5)), back)
                };
                fock.push(chans.iter().zip(sums).zip(&back).map(k).collect());
            }
        }
        for k in 0..3 {
            let mut last: Vec<Mat<f64>> = cs.iter().map(|c| Mat::zeros(n, c.1)).collect();
            for y in (k..3 * kept).step_by(3) {
                last.iter_mut().zip(&fock[y]).for_each(|(l, f)| *l -= f);
            }
            fock.push(last);
        }
        let hessian = with_last_atom(&symmetric(&h));
        let kappa = weight(cs.len());
        Second { hessian: hessian * Scale(-0.5 * kappa), energy_weighted: m * Scale(0.5 * kappa), fock }
    }

    /// The sums over the points for the coordinates of `atoms`, and the terms of the second derivatives; those
    /// without a coordinate of their own are made with the first atoms.
    fn pass(
        &self,
        chans: &[Chan],
        second: &[Pair],
        z: &Mat<f64>,
        natm: usize,
        atoms: Range<usize>,
    ) -> (Mat<f64>, Vec<Vec<Sums>>) {
        let (n, nx) = (self.t.basis.nbf, 3 * natm);
        let batches = &self.grid.grid.batches;
        let zero = || -> Vec<Vec<Sums>> {
            let of = |c: &Chan| {
                let zero = || Mat::zeros(n, c.o.c.ncols());
                Sums { n: zero(), p: zero(), v: zero() }
            };
            (0..3 * atoms.len()).map(|_| chans.iter().map(of).collect()).collect()
        };
        let (h, sums, _) = crate::par::accumulate(
            batches.len(),
            || (vec![0.0; nx * nx], zero(), Work::default()),
            |(h, sums, w), i| self.batch(&batches[i], chans, second, z, natm, &atoms, w, h, sums),
            |a, b| {
                crate::par::add_into(&mut a.0, &b.0);
                for (a, b) in a.1.iter_mut().flatten().zip(b.1.iter().flatten()) {
                    a.n += &b.n;
                    a.p += &b.p;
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
        second: &[Pair],
        z: &Mat<f64>,
        natm: usize,
        atoms: &Range<usize>,
        w: &mut Work,
        h: &mut [f64],
        sums: &mut [Vec<Sums>],
    ) {
        let (basis, m, nx) = (&self.t.basis, b.len(), 3 * natm);
        let once = atoms.start == 0;
        w.l.v.fill_derivatives(basis, &self.t.extents, b, 2);
        if w.l.v.functions.is_empty() {
            return;
        }
        let v = std::mem::take(&mut w.l.v);
        let nmu = v.functions.len();
        weighted(&v.x, &b.w, &mut w.l.xw);
        let need = self.threshold / jk_snk::reach(&w.l.xw, m);
        let (parents, of_atoms) = (b.parents(), atoms_on(basis, &v.shells));
        let on = OnGrid { b, v: &v, parents: &parents, of_atoms: &of_atoms };
        let weights = weights(self.grid, b, &mut w.weights);
        // Of the terms Σ_c: e, u, and u·φ^y + Fᵀ A^y F for the atoms of functions (the points' atoms have
        // minus the sum of all).
        let mut e = vec![0.0; m];
        times_functions(z, &v, m, -2.0, &mut w.l.c, &mut w.l.u);
        for (mu, x) in v.x.chunks_exact(m).enumerate() {
            e.iter_mut().zip(x).zip(&w.l.u[mu * m..]).for_each(|((e, x), u)| *e += 0.5 * x * u);
        }
        let zero = || std::array::from_fn(|_| vec![0.0; m]);
        let mut change: Vec<Option<[Vec<f64>; 3]>> = vec![None; natm];
        for (ic, c) in chans.iter().enumerate().filter(|(_, c)| c.o.c.ncols() > 0) {
            let near = self.density(&c.o, &v, m, need, &mut w.l);
            jk_snk::potential(self.t, b, &w.l.f, need, &mut w.l.p, &mut w.l.g);
            if w.l.g.functions == 0 {
                continue;
            }
            add_energy(basis, &w.l.f, &w.l.g, m, &mut e);
            let t = self.moved_potential(b, need, w);
            if once {
                self.second_potential(&on, second, w, nx, h);
            }
            // h = G C, and u += 2 h (Qᵀ C)ᵀ.
            let far = self.half_transformed(&c.o, m, need, &mut w.l);
            self.add_potential_terms(&c.o, &v, m, &near, &far, &mut w.l);
            // 2 Σ_μ F_μ T1_μ of each atom.
            for &s in t.all.shells.iter().filter(|&&s| w.l.f.place[s] != NOWHERE) {
                let of = change[basis.shells[s].atom].get_or_insert_with(zero);
                let f = &w.l.f.x[w.l.f.place[s] * m..][..basis.shells[s].nfunc() * m];
                for (of, t1) in of.iter_mut().zip(&t.t1) {
                    let t1 = &t1[t.all.place[s] * m..][..f.len()];
                    for (f, t) in f.chunks_exact(m).zip(t1.chunks_exact(m)) {
                        of.iter_mut().zip(f).zip(t).for_each(|((o, f), t)| *o += 2.0 * f * t);
                    }
                }
            }
            self.coordinates(&on, ic, c, &t, &weights, (&near, &far), need, atoms, w, h, nx, sums);
        }
        // −∇φ·u of each atom.
        for (a, f) in &of_atoms {
            let of = change[*a].get_or_insert_with(zero);
            for (k, of) in of.iter_mut().enumerate() {
                for mu in f.clone() {
                    let (d, u) = (&v.dx[k][mu * m..][..m], &w.l.u[mu * m..][..m]);
                    of.iter_mut().zip(d).zip(u).for_each(|((o, d), u)| *o -= d * u);
                }
            }
        }
        if once {
            weight_terms(self.grid, &on, &e, &change, &mut w.weights, nx, h);
            second_functions(&on, &w.l.u[..m * nmu], nx, h);
        }
        overlap_terms(basis, &on, z, atoms, nx, h);
        w.l.v = v;
    }

    /// T1 and T2 of the batch, each pair of shells met once for both of its sides.
    fn moved_potential(&self, b: &Batch, need: f64, w: &mut Work) -> Moved {
        let (basis, m, groups) = (&self.t.basis, b.len(), b.len() / GROUP);
        let (x, ns) = (jk_snk::points(b), basis.shells.len());
        let (f, p) = (&w.l.f, &w.l.p);
        let natm = basis.shells.iter().map(|s| s.atom + 1).max().unwrap_or(0);
        let mut all = OnBatch::default();
        all.clear(ns);
        let mut of_atom: Vec<Option<OnBatch>> = (0..natm).map(|_| None).collect();
        // The pairs that matter, and the shells they lead to.
        let mut pairs: Vec<(usize, f64)> = Vec::new();
        for &l in &f.shells {
            for &(_, o, pair) in &self.t.partners[l] {
                let o = o as usize;
                if o > l && p.fplace[o] != NOWHERE {
                    continue;
                }
                let limit = need / p.fmax[l].max(p.fmax[o]);
                let q = &self.first[pair as usize];
                if q.bound() <= limit || q.bound_at(b) <= limit {
                    continue;
                }
                pairs.push((pair as usize, 0.1 * limit));
                // F of one shell gives G on the other.
                for (from, to) in [(l, o), (o, l)] {
                    if p.fplace[from] == NOWHERE {
                        continue;
                    }
                    let on = of_atom[basis.shells[from].atom].get_or_insert_with(|| {
                        let mut on = OnBatch::default();
                        on.clear(ns);
                        on
                    });
                    for on in [on, &mut all] {
                        if on.place[to] == NOWHERE {
                            on.push(basis, to);
                        }
                    }
                }
            }
        }
        for on in of_atom.iter_mut().flatten() {
            on.x.resize(3 * on.functions * m, 0.0);
        }
        let mut t1: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; all.functions * m]);
        for (pair, cutoff) in pairs {
            let q = &self.first[pair];
            let from = [if q.a == q.b { NOWHERE } else { p.fplace[q.a] }, p.fplace[q.b]];
            q.moved(&Exponents::of(basis, q), x, &p.f, from, cutoff, &mut w.l.fused, &mut w.moved);
            for (to, other, source, g) in [(q.a, q.b, from[1], &w.moved.a), (q.b, q.a, from[0], &w.moved.b)] {
                if source == NOWHERE {
                    continue;
                }
                let shell = &basis.shells[to];
                let on = of_atom[basis.shells[other].atom].as_mut().expect("made above");
                let (each, at, size) = (g[0].len() / 3, on.place[to], on.functions * m);
                for k in 0..3 {
                    let own = &mut t1[k][all.place[to] * m..];
                    from_primitives(shell, &g[0][k * each..][..each], groups, own.as_chunks_mut().0);
                    let moved = &mut on.x[k * size..][..size][at * m..];
                    from_primitives(shell, &g[1][k * each..][..each], groups, moved.as_chunks_mut().0);
                }
            }
        }
        let of_atom: Vec<OfAtom> =
            of_atom.into_iter().enumerate().filter_map(|(atom, on)| Some(OfAtom { atom, on: on? })).collect();
        let total = total(basis, m, &all, &t1, &of_atom);
        Moved { all, t1, total, of_atom }
    }

    /// Adds Σ_g w Fᵀ A^xy F.
    fn second_potential(&self, on: &OnGrid, second: &[Pair], w: &mut Work, nx: usize, h: &mut [f64]) {
        let (basis, b, groups) = (&self.t.basis, on.b, on.m() / GROUP);
        let (x, f, p) = (jk_snk::points(b), &w.l.f, &w.l.p);
        let mass = mass(basis, f, b);
        for &s in &f.shells {
            for &(_, o, pair) in &self.t.partners[s] {
                let o = o as usize;
                if o > s || f.place[o] == NOWHERE {
                    continue;
                }
                let q = &second[pair as usize];
                let limit = self.energy_threshold / (mass[s] * p.fmax[o]).min(p.fmax[s] * mass[o]);
                let atoms = [q.a, q.b].map(|s| basis.shells[s].atom);
                // (Functions and points that move together change nothing.)
                let rigid = atoms[0] == atoms[1] && on.parents.iter().all(|p| p.0 == atoms[0]);
                if rigid || q.bound() <= limit || q.bound_at(b) <= limit {
                    continue;
                }
                w.of_pair.clear();
                w.of_pair.resize(groups, [[0.0; GROUP]; SECOND]);
                let f = [q.a, q.b].map(|s| &p.f[p.fplace[s]..]);
                q.energy_second(&Exponents::of(basis, q), x, f, 0.1 * limit, &mut w.l.fused, &mut w.of_pair);
                let count = if s == o { 1.0 } else { 2.0 };
                let [a, c] = atoms;
                let mut add = |i: usize, c: f64, x| {
                    add_block(on.parents, |g| c * b.w[g] * w.of_pair[g / GROUP][i][g % GROUP], x, nx, h);
                };
                for k in 0..3 {
                    for l in 0..3 {
                        let kl = BOTH.iter().position(|&b| b == (k.min(l), k.max(l))).expect("two directions");
                        add(kl, count, [(a, k), (a, l)]);
                        add(15 + kl, count, [(c, k), (c, l)]);
                        // Twice for the two orders of the derivatives: the result is made symmetric.
                        add(6 + 3 * k + l, 2.0 * count, [(a, k), (c, l)]);
                    }
                }
            }
        }
    }

    /// For every coordinate y of `atoms` its sums over the points, and Σ_g w z^x · (2 h_A^y + 4 h_T^y).
    #[allow(clippy::too_many_arguments)]
    fn coordinates(
        &self,
        on: &OnGrid,
        ic: usize,
        c: &Chan,
        t: &Moved,
        weights: &Weights,
        (near, far): (&[usize], &[usize]),
        need: f64,
        atoms: &Range<usize>,
        w: &mut Work,
        h: &mut [f64],
        nx: usize,
        sums: &mut [Vec<Sums>],
    ) {
        let (basis, b, v, m, kept) = (&self.t.basis, on.b, on.v, on.m(), c.b.len() / 3);
        let nmu = v.functions.len();
        let list = || v.functions.iter().copied();
        // Σ_g (w φ)^y hᵀ.
        points_moved(on, weights, atoms, (&w.l.h, far.len()), |a, k, x| {
            scatter(&mut sums[3 * (a - atoms.start) + k][ic].p, list(), far, x)
        });
        let hw = times(&w.l.h, &b.w);
        let mut local = vec![0.0; nmu * far.len()];
        for k in 0..3 {
            gemm(&mut local, false, on.dx(k).transpose(), view(&hw, m, far.len()), -1.0);
            for (a, f) in on.of_atoms.iter().filter(|f| atoms.contains(&f.0)) {
                let sum = &mut sums[3 * (a - atoms.start) + k][ic].p;
                for (&j, x) in far.iter().zip(local.chunks_exact(nmu)) {
                    let column = sum.col_as_slice_mut(j);
                    f.clone().for_each(|i| column[v.functions[i]] += x[i]);
                }
            }
        }
        // The orbitals of z^y: those of q, and where the overlap's correction matters.
        let xmax = largest_values(basis, &v.shells, &v.x, m);
        let bound = |y: usize, j: usize| {
            0.5 * c.o.reach[j] * v.shells.iter().zip(&xmax).map(|(&s, x)| x * c.bmax[y].col_as_slice(j)[s]).sum::<f64>()
        };
        let corrected: Vec<Vec<bool>> =
            (0..3 * kept).map(|y| (0..c.o.c.ncols()).map(|j| bound(y, j) > ORBITAL_SHARE * need).collect()).collect();
        let of: Vec<usize> =
            (0..c.o.c.ncols()).filter(|j| near.binary_search(j).is_ok() || corrected.iter().any(|y| y[*j])).collect();
        let no = of.len();
        // The atoms on which something here depends.
        let active: Vec<usize> = (0..kept)
            .filter(|&a| {
                on.points_of(a).next().is_some()
                    || on.functions_of(a).next().is_some()
                    || weights.iter().any(|w| w.0 == a)
                    || t.of_atom.iter().any(|t| t.atom == a)
                    || t.all.shells.iter().any(|&s| basis.shells[s].atom == a)
                    || (0..3).any(|k| corrected[3 * a + k].iter().any(|&c| c))
            })
            .collect();
        // [orbital][coordinate][point]: q^y and z^y.
        let ny = 3 * active.len();
        let stride = ny * m;
        let mut qloc = Vec::new();
        part(&c.o.qc, &v.functions, &of, &mut qloc);
        let qloc = view(&qloc, nmu, no);
        let mut q = vec![0.0; m * no];
        gemm(&mut q, false, on.x(), qloc, 1.0);
        let dq: Vec<Vec<f64>> = (0..3)
            .map(|k| {
                let mut dq = vec![0.0; m * no];
                gemm(&mut dq, false, on.dx(k), qloc, 1.0);
                dq
            })
            .collect();
        w.z.clear();
        w.z.resize(no * stride, 0.0);
        for (i, &a) in active.iter().enumerate() {
            for (k, dq) in dq.iter().enumerate() {
                let at = (3 * i + k) * m;
                for f in on.functions_of(a) {
                    let d = on.dx(k).subcols(f.start, f.len());
                    add_product(strided_mut(&mut w.z[at..], m, no, stride), d, qloc.subrows(f.start, f.len()), -1.0);
                }
                for p in on.points_of(a) {
                    for (z, dq) in w.z.chunks_exact_mut(stride).zip(dq.chunks_exact(m)) {
                        z[at..][p.clone()].iter_mut().zip(&dq[p.clone()]).for_each(|(z, d)| *z += d);
                    }
                }
            }
        }
        // w q^y + w^y q, of which there is something for the atoms of functions, points and weights.
        let mut wqy = vec![0.0; m * no];
        let gfun = functions(basis, &w.l.g.shells);
        let gmax = largest(&w.l.g.x);
        for (i, &a) in active.iter().enumerate().filter(|(_, a)| atoms.contains(a)) {
            let wa = weights.iter().find(|w| w.0 == a);
            if wa.is_none() && on.points_of(a).next().is_none() && on.functions_of(a).next().is_none() {
                continue;
            }
            for k in 0..3 {
                for (j, o) in wqy.chunks_exact_mut(m).enumerate() {
                    let qy = &w.z[j * stride + (3 * i + k) * m..][..m];
                    (0..m).for_each(|g| o[g] = b.w[g] * qy[g]);
                    if let Some((_, wa)) = wa {
                        o.iter_mut().zip(&q[j * m..]).zip(&wa[k]).for_each(|((o, q), w)| *o += q * w);
                    }
                }
                let some = self.heavy(&wqy, m, gmax, &mut w.r);
                w.sum.resize(gfun.len() * some.len(), 0.0);
                gemm(&mut w.sum, false, w.l.g.view(m).transpose(), view(&w.r, m, some.len()), 1.0);
                let some: Vec<usize> = some.iter().map(|&i| of[i]).collect();
                scatter(&mut sums[3 * (a - atoms.start) + k][ic].v, gfun.iter().copied(), &some, &w.sum);
            }
        }
        for (i, &a) in active.iter().enumerate() {
            for k in 0..3 {
                // (Few orbitals need it.)
                let which: Vec<usize> = (0..no).filter(|&j| corrected[3 * a + k][of[j]]).collect();
                part(&c.b[3 * a + k], &v.functions, &which.iter().map(|&j| of[j]).collect::<Vec<_>>(), &mut w.l.c);
                w.r.resize(m * which.len(), 0.0);
                gemm(&mut w.r, false, on.x(), view(&w.l.c, nmu, which.len()), 0.5);
                for (&j, x) in which.iter().zip(w.r.chunks_exact(m)) {
                    let z = &mut w.z[j * stride + (3 * i + k) * m..][..m];
                    z.iter_mut().zip(x).for_each(|(z, x)| *z += x);
                }
            }
        }
        let wq = times(&q, &b.w);
        // Largest z^y of [orbital][atom], and by direction.
        let zmax: Vec<[f64; 3]> =
            w.z.chunks_exact(3 * m).map(|z| std::array::from_fn(|k| largest(&z[k * m..][..m]))).collect();
        let na = active.len();
        let first = active.iter().position(|a| atoms.contains(a)).unwrap_or(na);
        let last = active.iter().filter(|&&a| a < atoms.end).count();
        w.of_atoms.resize_with(TOGETHER / 3, Default::default);
        for i0 in (first..last).step_by(TOGETHER / 3) {
            let some = &active[i0..(i0 + TOGETHER / 3).min(last)];
            // F^y = z^y Cᵀ of each atom, [function][direction][point], over what its displacement changes, and its
            // potentials.
            for (i, w_a) in (i0..).zip(&mut w.of_atoms[..some.len()]) {
                let z = |j: usize| zmax[j * na + i];
                let near: Vec<usize> =
                    (0..no).filter(|&j| largest(&z(j)) * c.o.reach[of[j]] > ORBITAL_SHARE * need).collect();
                let f = &mut w_a.f;
                f.clear(basis.shells.len());
                for s in 0..basis.shells.len() {
                    let Some(&(top, ..)) = self.t.partners[s].first() else { continue };
                    let mut bound = [0.0; 3];
                    for &j in &near {
                        let c = c.o.cmax[(s, of[j])];
                        bound.iter_mut().zip(z(j)).for_each(|(b, z)| *b += z * c);
                    }
                    if largest(&bound) * top > need {
                        f.push(basis, s);
                    }
                }
                w.r.clear();
                near.iter().for_each(|j| w.r.extend_from_slice(&w.z[j * stride + 3 * i * m..][..3 * m]));
                let orbitals: Vec<usize> = near.iter().map(|&j| of[j]).collect();
                part(&c.o.c, &functions(basis, &f.shells), &orbitals, &mut w.l.c);
                f.x.resize(f.functions * 3 * m, 0.0);
                let (z, c) = (view(&w.r, 3 * m, near.len()), view(&w.l.c, f.functions, near.len()));
                gemm(&mut f.x, false, z, c.transpose(), 1.0);
            }
            snk_stacked::potentials(self.t, b, &mut w.of_atoms[..some.len()], need, &mut w.stacked);
            for (i, (&a, w_a)) in some.iter().zip(&w.of_atoms).enumerate() {
                self.moved_with(on, a, t, &mut w.gt);
                let sums = &mut sums[3 * (a - atoms.start)..][..3];
                // The orbitals that G^y = A F^y and A^y F reach.
                let both = [&w_a.g, &w.gt];
                let of_shell = |g: &OnBatch| -> Vec<(usize, f64)> {
                    let of = |&s: &usize| {
                        let n = basis.shells[s].nfunc();
                        (s, n as f64 * largest(&g.x[g.place[s] * 3 * m..][..n * 3 * m]))
                    };
                    g.shells.iter().map(of).collect()
                };
                let to = c.o.reached(&both.map(of_shell).concat(), need);
                // h_A and h_T, [orbital][direction][point], and V^y.
                for (g, h) in both.into_iter().zip([&mut w.ha, &mut w.h]) {
                    let list = functions(basis, &g.shells);
                    part(&c.o.c, &list, &to, &mut w.l.c);
                    h.resize(3 * m * to.len(), 0.0);
                    let gs = view(&g.x, 3 * m, g.functions);
                    gemm(h, false, gs, view(&w.l.c, g.functions, to.len()), 1.0);
                    let heavy = self.heavy(&wq, m, largest(&g.x), &mut w.r);
                    w.sum.resize(heavy.len() * 3 * g.functions, 0.0);
                    let gs = view(&g.x, m, 3 * g.functions);
                    gemm(&mut w.sum, false, view(&w.r, m, heavy.len()).transpose(), gs, 1.0);
                    for (at, x) in w.sum.chunks_exact(heavy.len().max(1)).enumerate().take(3 * g.functions) {
                        let v = &mut sums[at % 3][ic].v;
                        heavy.iter().zip(x).for_each(|(&j, x)| v[(list[at / 3], of[j])] += x);
                    }
                }
                // N^y = Σ_g w φ (h_A + h_T)ᵀ, and w (2 h_A + 4 h_T).
                w.r.clear();
                for (at, (ha, ht)) in w.ha.chunks_exact(m).zip(w.h.chunks_exact_mut(m)).enumerate() {
                    let weights = ha.iter().zip(ht).zip(&b.w);
                    if of.binary_search(&to[at / 3]).is_ok() {
                        w.r.extend(weights.map(|((a, t), w)| {
                            let r = w * (2.0 * a + 4.0 * *t);
                            *t = w * (a + *t);
                            r
                        }));
                    } else {
                        weights.for_each(|((a, t), w)| *t = w * (a + *t));
                    }
                }
                w.sum.resize(nmu * 3 * to.len(), 0.0);
                gemm(&mut w.sum, false, on.x().transpose(), view(&w.h, m, 3 * to.len()), 1.0);
                for (at, x) in w.sum.chunks_exact(nmu).enumerate().take(3 * to.len()) {
                    scatter(&mut sums[at % 3][ic].n, list(), &[to[at / 3]], x);
                }
                // Σ_g z^x · w (2 h_A + 4 h_T).
                w.sum.clear();
                w.sum.resize(3 * ny, 0.0);
                let shared = to.iter().filter_map(|j| of.binary_search(j).ok());
                for (j, r) in shared.zip(w.r.chunks_exact(3 * m)) {
                    gemm(&mut w.sum, true, view(&w.z[j * stride..], m, ny).transpose(), view(r, m, 3), 1.0);
                }
                for (k, column) in w.sum.chunks_exact(ny).enumerate() {
                    let y = 3 * some[i] + k;
                    for (x, v) in column.iter().enumerate() {
                        h[y * nx + 3 * active[x / 3] + x % 3] += v;
                    }
                }
            }
        }
    }

    /// A^y F for the three displacements of atom `a`, [function][direction][point], over the shells that have it.
    fn moved_with(&self, on: &OnGrid, a: usize, t: &Moved, g: &mut OnBatch) {
        let (basis, m) = (&self.t.basis, on.m());
        g.clear(basis.shells.len());
        g.x.clear();
        let add = |g: &mut OnBatch, from: &OnBatch, x: [&[f64]; 3], s: usize, points: Range<usize>, sign: f64| {
            let n = basis.shells[s].nfunc();
            if g.place[s] == NOWHERE {
                g.push(basis, s);
                g.x.resize(g.functions * 3 * m, 0.0);
            }
            for f in 0..n {
                for (k, x) in x.iter().enumerate() {
                    let x = &x[(from.place[s] + f) * m..][points.clone()];
                    let out = &mut g.x[((g.place[s] + f) * 3 + k) * m..][points.clone()];
                    out.iter_mut().zip(x).for_each(|(o, x)| *o += sign * x);
                }
            }
        };
        let [t1, total] = [&t.t1, &t.total].map(|t| std::array::from_fn(|k| &t[k][..]));
        for &s in t.all.shells.iter().filter(|&&s| basis.shells[s].atom == a) {
            add(g, &t.all, t1, s, 0..m, 1.0);
        }
        if let Some(OfAtom { on, .. }) = t.of_atom.iter().find(|t| t.atom == a) {
            let x = std::array::from_fn(|k| &on.x[k * on.functions * m..]);
            on.shells.iter().for_each(|&s| add(g, on, x, s, 0..m, 1.0));
        }
        for p in on.points_of(a) {
            t.all.shells.iter().for_each(|&s| add(g, &t.all, total, s, p.clone(), -1.0));
        }
    }

    /// The columns of `x` (values times weights at `m` points) that matter for Σ_g x G with values of G up to
    /// `gmax`, copied to `out`.
    fn heavy(&self, x: &[f64], m: usize, gmax: f64, out: &mut Vec<f64>) -> Vec<usize> {
        out.clear();
        let mut which = Vec::new();
        for (j, x) in x.chunks_exact(m).enumerate() {
            if x.iter().map(|x| x.abs()).sum::<f64>() * gmax > ORBITAL_SHARE * self.threshold {
                which.push(j);
                out.extend_from_slice(x);
            }
        }
        which
    }
}

/// The largest absolute value.
fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0, |a, x| a.max(x.abs()))
}

/// A Hessian whose rows and columns of the last atom are minus the sum of the others'.
pub(crate) fn with_last_atom(h: &Mat<f64>) -> Mat<f64> {
    let (n, kept) = (h.nrows(), h.nrows() - 3);
    let mut out = h.clone();
    let others = |k: usize| (k..kept).step_by(3);
    for x in 0..kept {
        for k in 0..3 {
            let v = -others(k).map(|y| h[(x, y)]).sum::<f64>();
            (out[(x, kept + k)], out[(kept + k, x)]) = (v, v);
        }
    }
    for k in 0..3 {
        for l in 0..3 {
            out[(kept + l, kept + k)] = -others(l).map(|x| out[(x, kept + k)]).sum::<f64>();
        }
    }
    debug_assert_eq!(n, out.ncols());
    out
}

/// Per core: scratch space of a batch.
#[derive(Default)]
struct Work {
    l: Local,
    moved: MovedPair,
    of_pair: Vec<[Lanes; SECOND]>,
    /// z^y, [orbital][coordinate][point].
    z: Vec<f64>,
    /// F^y and A F^y of some atoms, and A^y F of one.
    of_atoms: Vec<snk_stacked::OfAtom>,
    gt: OnBatch,
    stacked: Stacked,
    weights: WeightDerivatives,
    /// h_A and h_T, [orbital][direction][point].
    ha: Vec<f64>,
    h: Vec<f64>,
    r: Vec<f64>,
    sum: Vec<f64>,
}

#[cfg(test)]
mod tests {
    use super::super::snk_derivs::tests::{grid, grid_of, in_pool, molecule, orbitals};
    use super::*;
    use crate::integrals::one_deriv;

    /// The same for molecules apart from each other, with batches that fewer functions reach than orbitals: what is
    /// kept per orbital has to fit all the same.
    #[test]
    fn batches_may_have_more_orbitals_than_functions() {
        in_pool(|| {
            let one = molecule("sto-3g", None);
            let copies = |k: usize| one.coords_bohr.iter().map(move |r| [r[0], r[1], r[2] + 7.0 * k as f64]);
            let mol = crate::input::Molecule::new(
                vec![one.symbols.clone(); 4].concat(),
                (0..4).flat_map(copies).collect(),
                0,
                1,
                "sto-3g".into(),
            );
            let (mol, t) = grid_of(mol.unwrap());
            let c = orbitals(&mol, &t.basis);
            let cs = [(&c, 5 * 4)];
            let (s1, _) = one_deriv::first(&mol, &t.basis);
            let a = super::super::snk_derivs::Exchange::new(&t, 1e-12).second(&cs, &s1, mol.natm());
            let b = Exchange::new(&t, 1e-12).second(&cs, &s1, mol.natm());
            let h = (&a.hessian - &b.hessian).norm_max();
            assert!(h < 1e-7, "Hessian {h:e}");
            let k = a.fock.iter().flatten().zip(b.fock.iter().flatten()).map(|(a, b)| (a - b).norm_max());
            let k = k.fold(0.0, f64::max);
            assert!(k < 1e-7, "K {k:e}");
        });
    }

    /// The same derivatives as by `snk_second.rs`, which are those of finite differences, on a coarse grid; the
    /// atoms in one pass or several.
    #[test]
    fn fused_second_derivatives_are_those_of_the_grids_energy() {
        in_pool(|| {
            for (basis, occupied) in
                [("sto-3g", &[5][..]), ("6-31g", &[5, 4]), ("cc-pvdz", &[5]), ("6-31g*:cart", &[5]), ("cc-pvtz", &[5])]
            {
                let (mol, t) = grid(basis, None);
                let c = orbitals(&mol, &t.basis);
                let cs: Vec<Channel> = occupied.iter().map(|&n| (&c, n)).collect();
                let (s1, _) = one_deriv::first(&mol, &t.basis);
                let a = super::super::snk_derivs::Exchange::new(&t, 1e-14).second(&cs, &s1, 3);
                for atoms in [1, 3] {
                    let b = Exchange::new(&t, 1e-14).second(&cs, &s1, atoms);
                    let h = (&a.hessian - &b.hessian).norm_max();
                    assert!(h < 1e-8, "{basis}: Hessian {h:e}\n{:?}\n{:?}", a.hessian, b.hessian);
                    let w = (&a.energy_weighted - &b.energy_weighted).norm_max();
                    assert!(w < 1e-8, "{basis}: overlap's part {w:e}");
                    for (y, (a, b)) in a.fock.iter().zip(&b.fock).enumerate() {
                        for (a, b) in a.iter().zip(b) {
                            let k = (a - b).norm_max();
                            assert!(k < 1e-8, "{basis}: K along {y}: {k:e}");
                        }
                    }
                }
            }
        });
    }
}
