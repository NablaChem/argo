//! Exchange of the many densities D = X Cᵀ + C Xᵀ of an orbital response, all at once and point by point
//! (`hf.hess.snk.block`): what [`super::jk_snk::exchange_columns`] makes for some densities after the other, and for
//! the last build only the numbers the Hessian needs of it.
//!
//! On the grid, K = sym(Q Σ_g w φ Gᵀ) with G = A F, F = D Q φ and A_νλ the potential at the point between two
//! functions. F lies by [point][function][density], as both parts of F = X q + C r come out of their matrix
//! products, and so does G. The integrals of all points are made once for all densities, and multiply F at one
//! point after the other: a matrix product over all densities, with F of a single point at hand. All this is in
//! single precision, which moves half the data: its error, 1e-7 of the result, is far below the grid's. Sums over
//! the batches are in double precision.
//!
//! A second-order energy needs of K only
//!
//!   ⟨D_a|K|D_b⟩ = Σ_g w F_aᵀ A F_b.
//!
//! A is symmetric at every point. With A = L + Lᵀ (each pair of shells in one direction, those of a shell with
//! itself halved) and B = Σ_g w F_aᵀ L F_b this is B + Bᵀ: half the work of G, and none to bring G back to the
//! orbitals.

use std::ops::Range;

use faer::linalg::matmul::matmul;
use faer::linalg::matmul::triangular::{BlockStructure, matmul as triangular_matmul};
use faer::{Accum, Mat, MatMut, MatRef, Par, Scale};

use super::jk_snk::{Blocks, OnBatch, functions, largest_rows, points, reach};
use crate::grid::{BATCH, Batch};
use crate::integrals::eri_grid::{DfGrid, ExchangeGrid, Fitted, Values, weighted};
use crate::integrals::potential::NOWHERE;

/// Scratch space of a core and what it sums up, for a density of `no` orbitals and `n` functions.
pub fn bytes_per_density(n: u64, no: u64) -> u64 {
    let m = BATCH as u64;
    // K̃ C and K̃ᵀ Qᵀ C, and rows of X; F, G and the integrals; r and h.
    8 * 2 * n * no + 4 * (n * no + 3 * n * m + 2 * no * m)
}

/// ⟨D_a|J|D_b⟩ of symmetric densities, in one pass over the integrals: with V = L Lᵀ and V⁻¹ d the fit of
/// a density, it is the product of the Lᵀ V⁻¹ d.
pub fn coulomb_forms(t: &DfGrid, ds: &[&Mat<f64>]) -> Mat<f64> {
    let (c, par) = (crate::integrals::fit_densities(&t.df, ds), faer::get_global_parallelism());
    let mut y = Mat::<f64>::zeros(c.nrows(), c.ncols());
    let (upper, full) = (BlockStructure::TriangularUpper, BlockStructure::Rectangular);
    triangular_matmul(y.as_mut(), full, Accum::Replace, t.df.l.transpose(), upper, &c, full, 1.0, par);
    y.transpose() * &y
}

/// ⟨D_a|K|D_b⟩ of D = X Cᵀ + C Xᵀ for every X, C and X functions × occupied orbitals.
pub fn exchange_forms(t: &ExchangeGrid, grid: &Fitted, c: &Mat<f64>, xs: &[Mat<f64>], threshold: f64) -> Mat<f64> {
    let nd = xs.len();
    if c.ncols() == 0 || nd == 0 {
        return Mat::zeros(nd, nd);
    }
    let ds = Densities::new(t, grid, c, xs, threshold);
    let (b, ..) = crate::par::accumulate(
        grid.grid.batches.len(),
        || (Mat::<f64>::zeros(nd, nd), Work::default(), Mat::<f32>::zeros(nd, nd)),
        |(sum, w, of_batch), i| {
            let b = &grid.grid.batches[i];
            let Some(need) = ds.fields(b, w) else { return };
            let (f, mut g) = (std::mem::take(&mut w.f), std::mem::take(&mut w.local));
            let nf = w.on.functions;
            of_batch.fill(0.0);
            for_integrals(t, b, nd, need, &f, w, |rows, stride, ints| {
                for ((f, ints), weight) in f.chunks_exact(nd * nf).zip(ints.chunks_exact(stride)).zip(&b.w) {
                    for row in rows {
                        let own = row.functions.len();
                        g.resize(nd * own, 0.0);
                        row.multiply(&ints[row.start..], f, &mut g[..nd * own], nd, nf, *weight as f32);
                        let f = columns(f, nd, &row.functions);
                        let g = MatRef::from_column_major_slice(&g[..nd * own], nd, own);
                        matmul(of_batch.as_mut(), Accum::Add, f, g.transpose(), 1.0, Par::Seq);
                    }
                }
            });
            (w.f, w.local) = (f, g);
            for j in 0..nd {
                let of_batch = of_batch.col_as_slice(j);
                sum.col_as_slice_mut(j).iter_mut().zip(of_batch).for_each(|(s, b)| *s += f64::from(*b));
            }
        },
        |a, b| a.0 += &b.0,
    );
    &b + b.transpose()
}

/// K\[X Cᵀ + C Xᵀ\] C for every X, as [`super::jk_snk::exchange_columns`].
pub fn exchange_columns(
    t: &ExchangeGrid,
    grid: &Fitted,
    c: &Mat<f64>,
    xs: &[Mat<f64>],
    threshold: f64,
) -> Vec<Mat<f64>> {
    let (n, no, nd) = (c.nrows(), c.ncols(), xs.len());
    if no == 0 || nd == 0 {
        return xs.iter().map(|_| Mat::zeros(n, no)).collect();
    }
    let ds = Densities::new(t, grid, c, xs, threshold);
    // K̃ C by [function][orbital][density] and K̃ᵀ Qᵀ C by [orbital][function][density].
    let zero = || (vec![0.0; nd * no * n], vec![0.0; nd * n * no], Vec::new(), Work::default());
    let (kc, kq, ..) = crate::par::accumulate(
        grid.grid.batches.len(),
        zero,
        |(kc, kq, gx, w), i| {
            let b = &grid.grid.batches[i];
            let m = b.len();
            let Some(need) = ds.fields(b, w) else { return };
            let f = std::mem::take(&mut w.f);
            let nf = w.on.functions;
            gx.clear();
            gx.reserve_exact(nd * nf * m);
            gx.resize(nd * nf * m, 0.0);
            for_integrals(t, b, nd, need, &f, w, |rows, stride, ints| {
                let of_points = f.chunks_exact(nd * nf).zip(gx.chunks_exact_mut(nd * nf));
                for ((f, g), ints) in of_points.zip(ints.chunks_exact(stride)) {
                    for row in rows {
                        row.multiply_both(&ints[row.start..], f, g, nd, nf);
                    }
                }
            });
            gx.chunks_exact_mut(nd * nf).zip(&b.w).for_each(|(g, w)| g.iter_mut().for_each(|g| *g *= *w as f32));
            let list = functions(&t.basis, &w.on.shells);
            w.f = f;
            // h = G C, and with it K̃ C.
            let cloc = Mat::from_fn(nf, no, |i, j| c[(list[i], j)] as f32);
            for (g, h) in gx.chunks_exact(nd * nf).zip(w.r.chunks_exact_mut(nd * no)) {
                let h = MatMut::from_column_major_slice_mut(h, nd, no);
                matmul(h, Accum::Replace, MatRef::from_column_major_slice(g, nd, nf), &cloc, 1.0, Par::Seq);
            }
            let near = &w.values.functions;
            let phi = MatRef::from_column_major_slice(&w.phi, m, near.len());
            product(&mut w.local, &w.r[..nd * no * m], phi);
            for (&mu, k) in near.iter().zip(w.local.chunks_exact(nd * no)) {
                kc[mu * nd * no..][..nd * no].iter_mut().zip(k).for_each(|(to, k)| *to += f64::from(*k));
            }
            product(&mut w.local, gx, MatRef::from_column_major_slice(&w.q, no, m).transpose());
            for (kq, k) in kq.chunks_exact_mut(nd * n).zip(w.local.chunks_exact(nd * nf)) {
                for (&nu, k) in list.iter().zip(k.chunks_exact(nd)) {
                    kq[nu * nd..][..nd].iter_mut().zip(k).for_each(|(to, k)| *to += f64::from(*k));
                }
            }
        },
        |a, b| {
            crate::par::add_into(&mut a.0, &b.0);
            crate::par::add_into(&mut a.1, &b.1);
        },
    );
    let par = faer::get_global_parallelism();
    let of_density = |d: usize| {
        let kc = Mat::from_fn(n, no, |mu, i| kc[(mu * no + i) * nd + d]);
        let mut k = Mat::from_fn(n, no, |nu, i| kq[(i * n + nu) * nd + d]);
        matmul(k.as_mut(), Accum::Add, grid.q.as_ref(), &kc, 1.0, par);
        k * Scale(0.5)
    };
    (0..nd).map(of_density).collect()
}

/// out = a b, with the rows of a and of out in column-major order without gaps.
fn product(out: &mut Vec<f32>, a: &[f32], b: MatRef<f32>) {
    let rows = a.len() / b.nrows();
    out.clear();
    out.reserve_exact(rows * b.ncols());
    out.resize(rows * b.ncols(), 0.0);
    let to = MatMut::from_column_major_slice_mut(&mut out[..], rows, b.ncols());
    matmul(to, Accum::Replace, MatRef::from_column_major_slice(a, rows, b.nrows()), b, 1.0, Par::Seq);
}

/// The functions `range` of F or G at a point.
fn columns<'a>(f: &'a [f32], nd: usize, range: &Range<usize>) -> MatRef<'a, f32> {
    MatRef::from_column_major_slice(&f[range.start * nd..range.end * nd], nd, range.len())
}

/// The densities X Cᵀ + C Xᵀ.
struct Densities<'a> {
    t: &'a ExchangeGrid,
    threshold: f64,
    c: &'a Mat<f64>,
    /// Qᵀ C.
    qc: Mat<f64>,
    /// X of all densities, per orbital by [function][density].
    x: Vec<Vec<f32>>,
    /// Qᵀ X of all densities, per function by [orbital][density].
    qx: Vec<Vec<f32>>,
    /// Largest rows of C and of every X per shell.
    cmax: Vec<f64>,
    xmax: Vec<Vec<f64>>,
}

/// Scratch space of a core.
#[derive(Default)]
struct Work {
    values: Values,
    weighted: Vec<f64>,
    /// φ by [function][point].
    phi: Vec<f32>,
    /// φᵀ Qᵀ C by [point][orbital].
    q: Vec<f32>,
    /// φᵀ Qᵀ X by [point][orbital][density].
    r: Vec<f32>,
    /// The shells of F, and F by [point][function][density].
    on: OnBatch,
    f: Vec<f32>,
    local: Vec<f32>,
    /// Shells of G (all of those that matter are in F).
    reached: OnBatch,
    blocks: Blocks,
    ints: Vec<f32>,
}

impl<'a> Densities<'a> {
    fn new(t: &'a ExchangeGrid, grid: &Fitted, c: &'a Mat<f64>, xs: &[Mat<f64>], threshold: f64) -> Self {
        let (n, no, par) = (c.nrows(), c.ncols(), faer::get_global_parallelism());
        let q_times = |x: &Mat<f64>| {
            let mut out = Mat::<f64>::zeros(n, no);
            matmul(out.as_mut(), Accum::Replace, grid.q.transpose(), x, 1.0, par);
            out
        };
        let qxs: Vec<Mat<f64>> = xs.iter().map(q_times).collect();
        // (Reserved in full: a vector that grows takes up to twice its size.)
        let side_by_side = |xs: &[Mat<f64>], rows: usize, at: &(dyn Fn(usize) -> (usize, usize) + Sync)| {
            let mut out = Vec::with_capacity(rows * xs.len());
            (0..rows).for_each(|k| out.extend(xs.iter().map(|x| x[at(k)] as f32)));
            out
        };
        let x = crate::par::map(no, |i| side_by_side(xs, n, &|mu| (mu, i)));
        let qx = crate::par::map(n, |mu| side_by_side(&qxs, no, &|i| (mu, i)));
        let xmax = xs.iter().map(|x| largest_rows(&t.basis, x)).collect();
        Densities {
            t,
            threshold: threshold * grid.loose,
            c,
            qc: q_times(c),
            x,
            qx,
            cmax: largest_rows(&t.basis, c),
            xmax,
        }
    }

    /// Makes F = X q + C r on a batch, over the shells for which it matters, and returns within what G is
    /// needed; `None` if there is nothing to do.
    fn fields(&self, b: &Batch, w: &mut Work) -> Option<f64> {
        let (basis, m, no, nd) = (&self.t.basis, b.len(), self.c.ncols(), self.xmax.len());
        w.values.fill(basis, &self.t.extents, b);
        let near = &w.values.functions;
        if near.is_empty() {
            return None;
        }
        weighted(&w.values.x, &b.w, &mut w.weighted);
        let need = self.threshold / reach(&w.weighted, m);
        w.phi.clear();
        w.phi.extend(w.values.x[..m * near.len()].iter().map(|&v| v as f32));
        let phi = MatRef::from_column_major_slice(&w.phi, m, near.len()).transpose();
        w.local.clear();
        near.iter().for_each(|&mu| w.local.extend((0..no).map(|i| self.qc[(mu, i)] as f32)));
        product(&mut w.q, &w.local, phi);
        w.local.clear();
        w.local.reserve_exact(nd * no * near.len());
        near.iter().for_each(|&mu| w.local.extend_from_slice(&self.qx[mu]));
        product(&mut w.r, &w.local, phi);

        // Largest q and r of a point.
        let norm2 = |q: &[f32]| f64::from(q.iter().map(|q| q * q).sum::<f32>());
        let qsize = w.q.chunks_exact(no).map(norm2).fold(0.0, f64::max).sqrt();
        let (mut largest, mut squares) = (vec![0.0f32; nd], vec![0.0; nd]);
        for r in w.r.chunks_exact(nd * no) {
            squares.fill(0.0);
            r.chunks_exact(nd).for_each(|r| squares.iter_mut().zip(r).for_each(|(s, r)| *s += r * r));
            largest.iter_mut().zip(&squares).for_each(|(r, s)| *r = r.max(*s));
        }
        let rsize: Vec<f64> = largest.iter().map(|r| f64::from(*r).sqrt()).collect();
        w.on.clear(basis.shells.len());
        for s in 0..basis.shells.len() {
            let Some(&(top, ..)) = self.t.partners[s].first() else { continue };
            let bound = |d: usize| qsize * self.xmax[d][s] + rsize[d] * self.cmax[s];
            if (0..nd).map(bound).fold(0.0, f64::max) * top > need {
                w.on.push(basis, s);
            }
        }
        let (list, nf) = (functions(basis, &w.on.shells), w.on.functions);
        if nf == 0 {
            return None;
        }
        w.local.clear();
        w.local.reserve_exact(nd * nf * no);
        for x in &self.x {
            list.iter().for_each(|&mu| w.local.extend_from_slice(&x[mu * nd..][..nd]));
        }
        product(&mut w.f, &w.local, MatRef::from_column_major_slice(&w.q, no, m));
        let c = Mat::from_fn(no, nf, |i, j| self.c[(list[j], i)] as f32);
        for (f, r) in w.f.chunks_exact_mut(nd * nf).zip(w.r.chunks_exact(nd * no)) {
            let f = MatMut::from_column_major_slice_mut(f, nd, nf);
            matmul(f, Accum::Add, MatRef::from_column_major_slice(r, nd, no), &c, 1.0, Par::Seq);
        }
        Some(need)
    }
}

/// The pairs of the shells of one atom with those that come later in F, and themselves.
struct Row {
    /// Functions of the atom, places in F.
    functions: Range<usize>,
    /// Functions with integrals, places in F.
    columns: Vec<Range<usize>>,
    /// Among the selected pairs, sorted by row.
    pairs: Range<usize>,
    /// Where its integrals begin among those of a point.
    start: usize,
}

impl Row {
    /// Integrals per point: for every function of the atom, those with it and all later ones.
    fn size(&self, nf: usize) -> usize {
        self.functions.len() * (nf - self.functions.start)
    }

    fn block<'a>(&self, ints: &'a [f32], nf: usize, columns: &Range<usize>) -> MatRef<'a, f32> {
        let (first, own) = (self.functions.start, self.functions.len());
        MatRef::from_column_major_slice(&ints[..self.size(nf)], nf - first, own)
            .subrows(columns.start - first, columns.len())
    }

    /// g = `weight` L f at a point, g over the functions of the atom.
    fn multiply(&self, ints: &[f32], f: &[f32], g: &mut [f32], nd: usize, nf: usize, weight: f32) {
        g.fill(0.0);
        let mut g = MatMut::from_column_major_slice_mut(g, nd, self.functions.len());
        for c in &self.columns {
            matmul(g.as_mut(), Accum::Add, columns(f, nd, c), self.block(ints, nf, c), weight, Par::Seq);
        }
    }

    /// g += (L + Lᵀ) f at a point, g over all functions of F.
    fn multiply_both(&self, ints: &[f32], f: &[f32], g: &mut [f32], nd: usize, nf: usize) {
        let own = &self.functions;
        for c in &self.columns {
            let block = self.block(ints, nf, c);
            let to = MatMut::from_column_major_slice_mut(&mut g[own.start * nd..own.end * nd], nd, own.len());
            matmul(to, Accum::Add, columns(f, nd, c), block, 1.0, Par::Seq);
            let to = MatMut::from_column_major_slice_mut(&mut g[c.start * nd..c.end * nd], nd, c.len());
            matmul(to, Accum::Add, columns(f, nd, own), block.transpose(), 1.0, Par::Seq);
        }
    }
}

/// Makes L on a batch (see the module documentation), some rows at a time, and calls `each` with them, the
/// number of integrals per point, and the integrals by point.
fn for_integrals(
    t: &ExchangeGrid,
    b: &Batch,
    nd: usize,
    need: f64,
    f: &[f32],
    w: &mut Work,
    mut each: impl FnMut(&[Row], usize, &[f32]),
) {
    let Work { on, reached, blocks, ints, .. } = w;
    let (basis, m, nf) = (&t.basis, b.len(), on.functions);
    let nfunc = |s: usize| basis.shells[s].nfunc();
    // Largest F of any density.
    blocks.fmax.clear();
    blocks.fmax.resize(basis.shells.len(), 0.0);
    for f in f.chunks_exact(nd * nf) {
        for &s in &on.shells {
            let values = &f[on.place[s] * nd..][..nfunc(s) * nd];
            blocks.fmax[s] = blocks.fmax[s].max(f64::from(values.iter().fold(0.0f32, |a, v| a.max(v.abs()))));
        }
    }
    blocks.select(t, b, on, need, reached);
    let mut pairs = std::mem::take(&mut blocks.pairs);
    // A pair's shells in F's order; one that is not in F has too small an F to matter to the other, and what the
    // other gives it meets orbitals or an F as small.
    let place = |pair: u32| {
        let p = &t.pairs[pair as usize];
        [on.place[p.a].min(on.place[p.b]), on.place[p.a].max(on.place[p.b])]
    };
    pairs.retain(|p| place(p.0)[1] != NOWHERE);
    pairs.sort_unstable_by_key(|p| place(p.0));
    let mut all = rows(t, on, pairs.iter().map(|p| place(p.0)));
    let x = points(b);
    let mut rest = &mut all[..];
    while !rest.is_empty() {
        // As many rows as have no more integrals than F has values, at least one.
        let (mut count, mut stride) = (0, 0);
        while count < rest.len() && (count == 0 || stride + rest[count].size(nf) <= nd * nf) {
            rest[count].start = stride;
            stride += rest[count].size(nf);
            count += 1;
        }
        let (now, later) = rest.split_at_mut(count);
        rest = later;
        ints.clear();
        ints.reserve_exact(stride * m);
        ints.resize(stride * m, 0.0);
        for row in &*now {
            let (first, width) = (row.functions.start, nf - row.functions.start);
            for &(index, _, cutoff) in &pairs[row.pairs.clone()] {
                let pair = &t.pairs[index as usize];
                pair.integrals(basis, x, cutoff, &mut blocks.work, &mut blocks.ints);
                let (na, nb) = (nfunc(pair.a), nfunc(pair.b));
                let (pa, pb) = (on.place[pair.a] - first, on.place[pair.b] - first);
                let half = if pa == pb { 0.5 } else { 1.0 };
                for (ij, v) in blocks.ints.as_flattened().chunks_exact(m).enumerate().take(na * nb) {
                    let (i, j) = (pa + ij / nb, pb + ij % nb);
                    let to = row.start + if pa <= pb { i * width + j } else { j * width + i };
                    ints[to..].iter_mut().step_by(stride).zip(v).for_each(|(to, v)| *to = (half * v) as f32);
                }
            }
        }
        each(now, stride, ints);
    }
    blocks.pairs = pairs;
}

/// The rows of the atoms in F that have pairs, for the sorted places of the pairs' shells.
fn rows(t: &ExchangeGrid, f: &OnBatch, places: impl Iterator<Item = [usize; 2]>) -> Vec<Row> {
    let shells = &t.basis.shells;
    // Per function of F: the end of its shell if it begins one.
    let mut end = vec![0; f.functions];
    f.shells.iter().for_each(|&s| end[f.place[s]] = f.place[s] + shells[s].nfunc());
    let atoms = f.shells.chunk_by(|&a, &b| shells[a].atom == shells[b].atom);
    let (mut places, mut at) = (places.peekable(), 0);
    let mut out = Vec::new();
    for atom in atoms {
        let functions = f.place[atom[0]]..end[f.place[atom[atom.len() - 1]]];
        let start = at;
        let mut present = Vec::new();
        while let Some([_, to]) = places.next_if(|p| p[0] < functions.end) {
            present.push(to..end[to]);
            at += 1;
        }
        present.sort_unstable_by_key(|r| r.start);
        let mut columns: Vec<Range<usize>> = Vec::new();
        for r in present {
            match columns.last_mut() {
                Some(last) if r.start <= last.end => last.end = last.end.max(r.end),
                _ => columns.push(r),
            }
        }
        if at > start {
            out.push(Row { functions, columns, pairs: start..at, start: 0 });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hf::jk_snk;
    use crate::integrals::{Basis, JKFIT};
    use crate::planner::Accuracy;

    /// Columns of K and forms of J and K are those made for one density after the other, on both grids.
    #[test]
    fn exchange_by_points_is_that_of_every_density() {
        let water = "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0.1 -0.7572 -0.4692\n";
        let mol = crate::input::request_of("hf/cc-pvdz", "0 1", water).molecule;
        let basis = Basis::new(&mol, "cc-pvdz").unwrap();
        let aux = Basis::new(&mol, JKFIT).unwrap();
        let t = DfGrid::new(&mol, &basis, &aux, Accuracy::Chemical, 0, true).unwrap();
        let c = Mat::from_fn(basis.nbf, 5, |i, j| ((5 * i + 3 * j + i * j) as f64).cos());
        let xs: Vec<Mat<f64>> =
            (0..26).map(|x| Mat::from_fn(basis.nbf, 5, |i, j| ((3 * i + 7 * j + x * (i + 1)) as f64).sin())).collect();
        let ds: Vec<Mat<f64>> = xs.iter().map(|x| x * c.transpose() + &c * x.transpose()).collect();
        let worst = |got: Mat<f64>, of: &dyn Fn(usize, usize) -> f64| {
            let reference = Mat::from_fn(xs.len(), xs.len(), of);
            (&got - &reference).norm_max() / reference.norm_max()
        };
        for coarse in [true, false] {
            let grid = t.k.grid(coarse);
            let ks = jk_snk::exchange_columns(&t.k, grid, &c, &xs, 1e-12);
            let off =
                worst(exchange_forms(&t.k, grid, &c, &xs, 1e-12), &|a, b| 2.0 * crate::hf::linalg::dot(&xs[a], &ks[b]));
            assert!(off < 1e-6, "K {off:e}");
            for (k, got) in ks.iter().zip(exchange_columns(&t.k, grid, &c, &xs, 1e-12)) {
                let off = (&got - k).norm_max() / k.norm_max();
                assert!(off < 1e-6, "columns {off:e}");
            }
        }
        let refs: Vec<&Mat<f64>> = ds.iter().collect();
        let js = crate::integrals::fitted_coulomb(&t.df, &crate::integrals::fit_densities(&t.df, &refs));
        let off = worst(coulomb_forms(&t, &refs), &|a, b| crate::hf::linalg::dot(&ds[a], &js[b]));
        assert!(off < 1e-11, "J {off:e}");
    }
}
