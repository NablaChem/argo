//! `ints.eri.df`: density-fitted two-electron integrals (Vahtras, Almlöf, Feyereisen 1993;
//! Weigend 2002), (μν|λσ) ≈ Σ_P B^P_μν B^P_λσ with B = L⁻¹ (Q|μν) and the Coulomb metric
//! (P|Q) = L Lᵀ. Linearly dependent auxiliary functions are left out (`factor`).
//!
//! Three- and two-centre integrals come from the quartet code, with each auxiliary shell paired
//! with the constant function 1. Orbital shell pairs are Schwarz-screened against the auxiliary
//! shells. The fitted tensor is stored for the significant function pairs only (μ ≥ ν), which
//! the fit keeps significant: memory grows with the number of significant pairs, not with n².
//!
//! When the tensor does not fit in memory, its last rows (auxiliary functions) go to a scratch
//! file: the planner picks the share kept in memory among the edge's variants, and the J/K
//! builders read the rest once per build ([`DfTensor::for_row_blocks`]).

use crate::papers::{Paper, used};
use faer::prelude::*;
use faer::{Accum, Mat, MatMut, MatRef, Par, Side};

use super::basis::Basis;
use super::eri::{Direct, Pair, Work, quartet};
use crate::planner::{Edge, Eri, EriLayout, EriShape, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};
use crate::scratch::Scratch;

/// Seconds per (orbital pair work × auxiliary shell work) for the three-centre integrals.
/// (This and the constants below: measured on a Ryzen 5 3600.)
pub const SECONDS_PER_WORK3: f64 = 1.45e-8;

/// Fixed cost of a fitted build: setting up the high angular momenta of the fitting basis.
pub(crate) const SECONDS_SETUP: f64 = 5.5e-2;

/// Seconds per floating-point operation of dense matrix products (single core).
pub const SECONDS_PER_FLOP: f64 = 1.9e-11;

/// Share of every further core the build puts to use: measured on 6 and 10 threads.
const EFFICIENCY: f64 = 0.52;

/// Columns of the three-index integrals fitted at a time.
const BLOCK_COLUMNS: usize = 1024;

/// An auxiliary function is left out of the fit if the part of it (its squared Coulomb norm, relative
/// to the whole) that the functions before it do not span is below this.
const DEPENDENT: f64 = 1e-12;

/// Diagonal element of the metric's factor for a function left out: solving with it gives 0.
const LEFT_OUT: f64 = 1e200;

/// Fitted three-index integrals over the significant function pairs.
pub struct DfTensor {
    pub nbf: usize,
    pub naux: usize,
    /// Function pairs (μ, ν), μ ≥ ν.
    pub pairs: Vec<(u32, u32)>,
    /// B^P_μν at `b[c + npair P]` for pair c and P below `mem_rows`: auxiliary-major, so that the
    /// pairs of one auxiliary function are contiguous.
    pub b: Vec<f64>,
    /// Rows (auxiliary functions) held in memory; the others are in `disk`, in the same layout.
    pub mem_rows: usize,
    pub disk: Option<Scratch>,
    /// Position of each function in an order that keeps the pairs in a narrow band (the
    /// identity if that saves little).
    pub order: Vec<u32>,
    /// For pair c = (μ, ν), the offsets of (μ, ν) and (ν, μ) in an n × n column-major matrix
    /// over positions in that order.
    pub slots: Vec<(u32, u32)>,
    /// Blocks of rows of such a matrix (start, end) with the range of columns their pairs are in.
    pub blocks: Vec<(usize, usize, usize, usize)>,
}

/// Floating-point types products with the fitted integrals can be made in.
pub trait Real: faer::traits::RealField + Copy + Into<f64> + std::ops::Add<Output = Self> {
    fn of(x: f64) -> Self;
    /// self · a + b, fused.
    fn mul_add(self, a: Self, b: Self) -> Self;
}

impl Real for f32 {
    fn of(x: f64) -> f32 {
        x as f32
    }
    fn mul_add(self, a: f32, b: f32) -> f32 {
        f32::mul_add(self, a, b)
    }
}

impl Real for f64 {
    fn of(x: f64) -> f64 {
        x
    }
    fn mul_add(self, a: f64, b: f64) -> f64 {
        f64::mul_add(self, a, b)
    }
}

/// Bytes of a piece of the tensor read from disk at a time (two pieces are in memory: the one
/// worked on and the one being read).
pub const PIECE_BYTES: usize = 32 << 20;

impl DfTensor {
    /// Hand blocks of at most `m` consecutive rows of B (first row, values of the rows) to `f`, on
    /// all cores, each adding into an accumulator of its own (made by `zero`); returns their sum
    /// (`add`). Rows in memory come first; rows on disk are read a piece at a time while the
    /// previous piece is worked on.
    pub fn for_row_blocks<A: Send>(
        &self,
        m: usize,
        zero: impl Fn() -> A + Sync + Send,
        f: impl Fn(&mut A, usize, &[f64]) + Sync + Send,
        add: impl Fn(&mut A, A) + Sync + Send,
    ) -> Result<A, String> {
        let np = self.pairs.len();
        let acc = crate::par::Accumulators::new();
        let (mem, m) = (self.mem_rows, m.max(1));
        acc.run(mem.div_ceil(m), &zero, |a, x| {
            let p0 = x * m;
            let rows = m.min(mem - p0);
            f(a, p0, &self.b[p0 * np..][..rows * np]);
        });
        if let Some(d) = &self.disk {
            let rows = d.len() / np.max(1);
            let piece = (PIECE_BYTES / (8 * np.max(1))).max(1);
            let pieces: Vec<(usize, usize)> =
                (0..rows).step_by(piece).map(|r| (r * np, piece.min(rows - r) * np)).collect();
            // Every core gets work from each piece.
            let sub = piece.div_ceil(2 * crate::par::cores()).clamp(1, m);
            d.stream(&pieces, |i, data| -> Result<(), String> {
                let nrows = data.len() / np;
                acc.run(nrows.div_ceil(sub), &zero, |a, x| {
                    let q0 = x * sub;
                    let q = sub.min(nrows - q0);
                    f(a, mem + i * piece + q0, &data[q0 * np..][..q * np]);
                });
                Ok(())
            })?;
        }
        Ok(acc.finish(zero, add))
    }

    /// The rows (functions) of `c` in the order of the tensor's band, in precision T.
    pub fn in_band_order<T: Real>(&self, c: &Mat<f64>) -> Mat<T> {
        let mut out = Mat::zeros(c.nrows(), c.ncols());
        for j in 0..c.ncols() {
            for (&o, i) in self.order.iter().zip(0..) {
                out[(o as usize, j)] = T::of(c[(i, j)]);
            }
        }
        out
    }

    /// Writes a row of B into `dense`, the matrix B^P (n × n, column-major) in band order. Elements
    /// that are zero in every row are never written.
    #[inline]
    pub fn unpack<T: Real>(&self, row: &[f64], dense: &mut [T]) {
        for (&v, &(lower, upper)) in row.iter().zip(&self.slots) {
            dense[lower as usize] = T::of(v);
            dense[upper as usize] = T::of(v);
        }
    }

    /// `out` = B^P `x` for an unpacked B^P, over the band only.
    #[inline]
    pub fn band_product<T: Real>(&self, dense: &[T], x: MatRef<T>, mut out: MatMut<T>) {
        let s = MatRef::from_column_major_slice(dense, self.nbf, self.nbf);
        for &(r0, r1, lo, hi) in &self.blocks {
            faer::linalg::matmul::matmul(
                out.as_mut().subrows_mut(r0, r1 - r0),
                Accum::Replace,
                s.submatrix(r0, lo, r1 - r0, hi - lo),
                x.subrows(lo, hi - lo),
                T::of(1.0),
                Par::Seq,
            );
        }
    }
}

/// Rows in a block of [`DfTensor::blocks`].
const ROWS: usize = 64;

pub struct EriDf;

impl Edge for EriDf {
    fn id(&self) -> &'static str {
        "ints.eri.df"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Basis, Kind::AuxBasis]
    }

    fn output(&self) -> Kind {
        Kind::Eri
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        self.variants(inputs, ctx).into_iter().next()
    }

    /// All in memory, or a share of the rows on disk (when the plan has disk space).
    fn variants(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Vec<(Estimate, Shape)> {
        let [
            Shape::Basis { nbf, screened_pair_work, screened_pair_functions, .. },
            Shape::Basis { nbf: naux, work: aux_work, .. },
        ] = inputs
        else {
            return Vec::new();
        };
        let (na, pairs) = (*naux as f64, *screened_pair_functions);
        let full = cost(na, *screened_pair_work, *aux_work, pairs, ctx.cores());
        let whole = shape(*nbf, *naux, pairs as usize, *screened_pair_work, *aux_work);
        let mut out = vec![(full, Shape::Eri(whole.clone()))];
        // With the tensor well within memory the disk would only cost time (and measuring it);
        // above half of it, other steps' memory may not fit next to it.
        if full.memory_bytes <= ctx.memory_bytes() / 2 {
            return out;
        }
        let Some(speed) = ctx.disk_speed() else { return out };
        for share in MEMORY_SHARES {
            let mem_rows = (share * na) as usize;
            let disk_values = (naux - mem_rows) * pairs as usize;
            let disk_bytes = disk_values as u64 * 8;
            let rest = full.memory_bytes - disk_bytes;
            let stage = stage_bytes(disk_bytes, ctx.memory_bytes(), rest);
            let estimate = Estimate {
                time_s: full.time_s + disk_bytes as f64 * speed.write_s_per_byte,
                memory_bytes: rest + stage,
                disk_bytes,
            };
            let shape = EriShape { values: mem_rows * pairs as usize, disk_values, ..whole.clone() };
            out.push((estimate, Shape::Eri(shape)));
        }
        out
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let share = match ctx.shape() {
            Shape::Eri(e) if e.disk_values > 0 => e.values as f64 / (e.values + e.disk_values) as f64,
            _ => 1.0,
        };
        let stage = match ctx.shape() {
            Shape::Eri(e) => {
                let (na, pairs) = (e.aux as f64, (e.values + e.disk_values) as f64 / e.aux.max(1) as f64);
                let full = cost(na, 0.0, 0.0, pairs, ctx.cores()).memory_bytes;
                stage_bytes(e.disk_values as u64 * 8, ctx.memory_bytes(), full - e.disk_values as u64 * 8)
            }
            _ => 0,
        } as usize;
        let t = build(inputs[0].basis(), inputs[1].basis(), ctx.accuracy().integral_threshold(), share, stage)?;
        let on_disk = t.disk.as_ref().map_or(0, |d| d.len());
        ctx.progress(&format!(
            "  {} auxiliary functions, {:.2} GB fitted integrals in memory, {:.2} GB on disk",
            t.naux,
            t.b.len() as f64 * 8e-9,
            on_disk as f64 * 8e-9
        ));
        Ok(Value::Eri(Eri::Df(t)))
    }
}

/// Shares of the tensor's rows kept in memory when the rest goes to disk.
const MEMORY_SHARES: [f64; 6] = [0.75, 0.5, 0.25, 0.125, 0.0625, 0.0];

/// Memory for rows on their way to disk: they are written a strip per row, and wider strips write
/// faster. What the build leaves of three quarters of the plan's memory (`rest` is the build's
/// own), at least 16 MB, at most what goes to disk.
fn stage_bytes(disk_bytes: u64, memory_bytes: u64, rest: u64) -> u64 {
    let free = (memory_bytes as f64 * 0.75) as u64;
    disk_bytes.min(free.saturating_sub(rest).max(16 << 20)).max(1)
}

/// Cost of building the fitted integrals on `cores`, all in memory; `pairs` is the number of
/// significant function pairs. Memory: the tensor, the metric, its factor and a copy, and a block of
/// three-index integrals per core.
pub fn cost(naux: f64, pair_work: f64, aux_work: f64, pairs: f64, cores: usize) -> Estimate {
    let serial = SECONDS_PER_WORK3 * pair_work * aux_work + SECONDS_PER_FLOP * naux * naux * pairs;
    let blocks = cores as f64 * naux * BLOCK_COLUMNS.min(pairs as usize) as f64;
    Estimate {
        disk_bytes: 0,
        time_s: SECONDS_SETUP + crate::par::wall_time(serial, cores, EFFICIENCY),
        memory_bytes: ((pairs * naux + 3.0 * naux * naux + blocks) * 8.0) as u64,
    }
}

pub fn shape(nbf: usize, naux: usize, pairs: usize, screened_pair_work: f64, aux_work: f64) -> EriShape {
    EriShape {
        nbf,
        layout: EriLayout::Df,
        values: pairs * naux,
        aux: naux,
        screened_pair_work,
        cached_fraction: 1.0,
        disk_values: 0,
        aux_work,
        points: [0; 2],
        fine_builds: 0,
        derivatives: false,
        natm: 0,
        hermite_work: 0.0,
    }
}

/// The shells of an auxiliary basis, each paired with the constant function 1, and the factor of
/// their metric.
pub(super) struct AuxMetric {
    pub pairs: Vec<Pair>,
    /// First function of each shell.
    pub start: Vec<usize>,
    /// L of (P|Q) = L Lᵀ, see [`factor`].
    pub l: Mat<f64>,
    /// Schwarz bound of each shell, √max (P|P).
    pub bounds: Vec<f64>,
}

pub(super) fn metric(aux: &Basis) -> AuxMetric {
    used(&[Paper::Whitten1973, Paper::Dunlap1979, Paper::Vahtras1993]);
    let pairs: Vec<Pair> = (0..aux.shells.len()).map(|p| Pair::with_unit(aux, p)).collect();
    let start: Vec<usize> = aux.shells.iter().map(|s| s.start).collect();
    // A row of shell blocks per item.
    let rows = crate::par::map(pairs.len(), |p| {
        let (mut w, mut block) = (Work::default(), Vec::new());
        let mut row = Vec::new();
        for q in 0..=p {
            quartet(&pairs[p], &pairs[q], &mut w, &mut block);
            row.extend_from_slice(&block);
        }
        row
    });
    let nf = |p: usize| pairs[p].nfunc().0;
    let mut v = Mat::<f64>::zeros(aux.nbf, aux.nbf);
    for (p, row) in rows.iter().enumerate() {
        let mut x = row.iter();
        for q in 0..=p {
            for i in 0..nf(p) {
                for j in 0..nf(q) {
                    let x = *x.next().unwrap();
                    v[(start[p] + i, start[q] + j)] = x;
                    v[(start[q] + j, start[p] + i)] = x;
                }
            }
        }
    }
    let largest = |p: usize| (start[p]..start[p] + nf(p)).map(|i| v[(i, i)]).fold(0.0, f64::max);
    let bounds = (0..pairs.len()).map(|p| largest(p).sqrt()).collect();
    AuxMetric { pairs, start, l: factor(v), bounds }
}

/// The lower triangular Cholesky factor L of the metric v. Functions that depend linearly on those
/// before them are left out of the fit: their rows and columns of L are zero but for a huge diagonal
/// element, so that triangular solves with L and Lᵀ give 0 for them and, for the others, what the
/// basis without them gives. (Fitted derivatives thus stay the exact ones of the fitted energy.)
fn factor(mut v: Mat<f64>) -> Mat<f64> {
    let n = v.nrows();
    if let Ok(llt) = v.llt(Side::Lower) {
        let l = llt.L();
        if (0..n).all(|i| l[(i, i)] * l[(i, i)] > DEPENDENT * v[(i, i)]) {
            return l.to_owned();
        }
    }
    const BLOCK: usize = 64;
    let norms: Vec<f64> = (0..n).map(|i| v[(i, i)]).collect();
    for k0 in (0..n).step_by(BLOCK) {
        let k1 = (k0 + BLOCK).min(n);
        // The columns of the block, less the part of the columns before it.
        let (done, mut rest) = v.as_mut().split_at_col_mut(k0);
        let done = done.rb();
        faer::linalg::matmul::matmul(
            rest.as_mut().submatrix_mut(k0, 0, n - k0, k1 - k0),
            Accum::Add,
            done.submatrix(k0, 0, n - k0, k0),
            done.submatrix(k0, 0, k1 - k0, k0).transpose(),
            -1.0,
            faer::get_global_parallelism(),
        );
        for j in k0..k1 {
            for i in 0..j {
                v[(i, j)] = 0.0;
            }
            if v[(j, j)] <= DEPENDENT * norms[j] {
                for i in 0..j {
                    v[(j, i)] = 0.0;
                }
                v.col_as_slice_mut(j)[j..].fill(0.0);
                v[(j, j)] = LEFT_OUT;
                continue;
            }
            let scale = 1.0 / v[(j, j)].sqrt();
            v.col_as_slice_mut(j)[j..].iter_mut().for_each(|x| *x *= scale);
            let (done, mut rest) = v.as_mut().split_at_col_mut(j + 1);
            let x = done.rb().col(j);
            for c in j + 1..k1 {
                let f = x[c];
                for i in c..n {
                    rest[(i, c - j - 1)] -= f * x[i];
                }
            }
        }
    }
    v
}

/// The fitted integrals of `basis` with auxiliary basis `aux`. Three-centre integrals whose
/// Schwarz bound is below `threshold` are left out.
///
/// The first `share` of the rows (auxiliary functions) is kept in memory, the others are written
/// to a scratch file, collected `stage_bytes` at a time.
pub fn build(basis: &Basis, aux: &Basis, threshold: f64, share: f64, stage_bytes: usize) -> Result<DfTensor, String> {
    let n = basis.nbf;
    let AuxMetric { pairs: ap, start, l, bounds: qaux } = metric(aux);
    let naux = aux.nbf;

    // (P|μν) for μ ≥ ν, a column per function pair of the significant shell pairs only (the
    // fitting acts on the auxiliary index, so negligible pairs stay negligible), in the order of
    // the shell pairs.
    let orbital = Direct::new(basis);
    let qmax = qaux.iter().fold(0.0f64, |a, &b| a.max(b));
    let significant: Vec<usize> =
        (0..orbital.pairs().len()).filter(|&ib| orbital.pairs()[ib].bound * qmax >= threshold).collect();
    let functions = |ib: usize| {
        let pi = orbital.pairs()[ib];
        (0..pi.nfa)
            .flat_map(move |i| (0..pi.nfb).map(move |j| (i, j, pi.start_a + i, pi.start_b + j)))
            .filter(move |&(i, j, _, _)| pi.a != pi.b || i >= j)
            .map(|(i, j, mu, nu)| (i, j, mu.max(nu), mu.min(nu)))
    };
    let pairs: Vec<(u32, u32)> =
        significant.iter().flat_map(|&ib| functions(ib)).map(|(_, _, mu, nu)| (mu as u32, nu as u32)).collect();
    let ncol = pairs.len();

    // Fitted in blocks of shell pairs, each written straight into B: T is never held whole. On
    // several cores the blocks are narrower, so that there are enough of them to share.
    let cores = crate::par::cores();
    let columns = if cores == 1 { BLOCK_COLUMNS } else { ncol.div_ceil(8 * cores).clamp(128, BLOCK_COLUMNS) };
    let mut fit_blocks = Vec::new(); // (first, last, first column, width)
    let (mut first, mut c0) = (0, 0);
    while first < significant.len() {
        let (mut last, mut width) = (first, 0);
        while last < significant.len() && (width < columns || last == first) {
            width += functions(significant[last]).count();
            last += 1;
        }
        fit_blocks.push((first, last, c0, width));
        (first, c0) = (last, c0 + width);
    }
    let mem_rows = ((share * naux as f64).round() as usize).min(naux);
    let disk_rows = naux - mem_rows;
    let disk = if disk_rows > 0 { Some(Scratch::new(disk_rows * ncol)?) } else { None };
    // Fit blocks in stages: the rows of a stage that go to disk are collected and written a strip
    // of the stage's width per row.
    let stage_width = if disk_rows > 0 { (stage_bytes / (8 * disk_rows)).max(columns) } else { usize::MAX };
    let mut stages = Vec::new();
    let mut x0 = 0;
    while x0 < fit_blocks.len() {
        let (mut x1, mut width) = (x0, 0);
        while x1 < fit_blocks.len() && (x1 == x0 || width + fit_blocks[x1].3 <= stage_width) {
            width += fit_blocks[x1].3;
            x1 += 1;
        }
        stages.push((x0, x1, width));
        x0 = x1;
    }
    let mut b = vec![0.0; mem_rows * ncol];
    let mut stage =
        vec![0.0; if disk_rows > 0 { disk_rows * stages.iter().map(|s| s.2).max().unwrap_or(0) } else { 0 }];
    for &(x0, x1, sw) in &stages {
        let s0 = fit_blocks[x0].2;
        let (out, staged) = (crate::par::Disjoint::new(&mut b), crate::par::Disjoint::new(&mut stage));
        crate::par::for_each_with(
            x1 - x0,
            || (Work::default(), Vec::new()),
            |(w, block), xi| {
                let (first, last, c0, width) = fit_blocks[x0 + xi];
                let mut t = Mat::<f64>::zeros(naux, width);
                let mut c = 0;
                for &ib in &significant[first..last] {
                    let pi = orbital.pairs()[ib];
                    let cols: Vec<(usize, usize)> = functions(ib).map(|(i, j, _, _)| (i, j)).collect();
                    for p in 0..ap.len() {
                        if pi.bound * qaux[p] < threshold {
                            continue;
                        }
                        quartet(orbital.pair(ib), &ap[p], w, block);
                        let fp = ap[p].nfunc().0;
                        for (k, &(i, j)) in cols.iter().enumerate() {
                            let src = &block[(i * pi.nfb + j) * fp..][..fp];
                            t.col_as_slice_mut(c + k)[start[p]..][..fp].copy_from_slice(src);
                        }
                    }
                    c += cols.len();
                }
                faer::linalg::triangular_solve::solve_lower_triangular_in_place(l.as_ref(), t.as_mut(), Par::Seq);
                for p in 0..naux {
                    // Columns c0..c0 + width of row p are this block's alone.
                    let o = if p < mem_rows {
                        unsafe { out.slice(c0 + ncol * p, width) }
                    } else {
                        unsafe { staged.slice((p - mem_rows) * sw + c0 - s0, width) }
                    };
                    for (k, o) in o.iter_mut().enumerate() {
                        *o = t[(p, k)];
                    }
                }
            },
        );
        if let Some(d) = &disk {
            for r in 0..disk_rows {
                d.write(r * ncol + s0, &stage[r * sw..][..sw])?;
            }
        }
    }
    drop(stage);
    let (mut order, band) = band_order(n, &pairs);
    let mut blocks: Vec<_> = (0..n)
        .step_by(ROWS)
        .map(|r0| {
            let r1 = (r0 + ROWS).min(n);
            let lo = band[r0..r1].iter().map(|b| b.0).min().unwrap_or(0) as usize;
            let hi = band[r0..r1].iter().map(|b| b.1).max().unwrap_or(0) as usize;
            (r0, r1, lo, hi)
        })
        .collect();
    // Products of smaller blocks are slower: only where the band saves enough.
    let banded: usize = blocks.iter().map(|&(r0, r1, lo, hi)| (r1 - r0) * (hi - lo)).sum();
    if banded as f64 > 0.8 * (n * n) as f64 {
        order = (0..n as u32).collect();
        blocks = vec![(0, n, 0, n)];
    }
    let slots = (pairs.iter())
        .map(|&(mu, nu)| {
            let (a, c) = (order[mu as usize], order[nu as usize]);
            (a + n as u32 * c, c + n as u32 * a)
        })
        .collect();
    Ok(DfTensor { nbf: n, naux, pairs, b, mem_rows, disk, order, slots, blocks })
}

/// Reverse Cuthill–McKee order of the functions on the graph of significant pairs (Cuthill,
/// McKee 1969; George 1971), and the band of each position: for an extended molecule each
/// function is paired with few others, and products with an auxiliary function's matrix can
/// skip all but a band of it.
fn band_order(n: usize, pairs: &[(u32, u32)]) -> (Vec<u32>, Vec<(u32, u32)>) {
    let mut adj = vec![Vec::new(); n];
    for &(a, b) in pairs {
        if a != b {
            adj[a as usize].push(b);
            adj[b as usize].push(a);
        }
    }
    let degree: Vec<usize> = adj.iter().map(Vec::len).collect();
    for v in &mut adj {
        v.sort_by_key(|&x| degree[x as usize]);
    }
    let mut by_degree: Vec<usize> = (0..n).collect();
    by_degree.sort_by_key(|&i| degree[i]);
    let (mut seq, mut seen) = (Vec::with_capacity(n), vec![false; n]);
    // Breadth first from a function of least degree in each connected part.
    for &first in &by_degree {
        if seen[first] {
            continue;
        }
        seen[first] = true;
        let mut head = seq.len();
        seq.push(first as u32);
        while head < seq.len() {
            let u = seq[head] as usize;
            head += 1;
            for &v in &adj[u] {
                if !std::mem::replace(&mut seen[v as usize], true) {
                    seq.push(v);
                }
            }
        }
    }
    seq.reverse();
    let mut order = vec![0u32; n];
    for (i, &f) in seq.iter().enumerate() {
        order[f as usize] = i as u32;
    }
    let mut band: Vec<(u32, u32)> = (0..n as u32).map(|i| (i, i + 1)).collect();
    for &(a, b) in pairs {
        let (pa, pb) = (order[a as usize], order[b as usize]);
        for (r, c) in [(pa, pb), (pb, pa)] {
            let e = &mut band[r as usize];
            (e.0, e.1) = (e.0.min(c), e.1.max(c + 1));
        }
    }
    (order, band)
}
