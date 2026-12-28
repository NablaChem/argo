//! `hf.jk.snk`: J from density fitting, K with one electron integrated on a grid (seminumerical
//! exchange: Neese, Wennmohs, Hansen, Becker, Chem. Phys. 356, 98 (2009); Laqua, Thompson,
//! Kussmann, Ochsenfeld, JCTC 16, 1456 (2020)):
//!
//! K_μν = Σ_g w_g φ_μ(r_g) Σ_λ A_νλ(r_g) F_λg, F_λg = Σ_σ D_λσ φ_σ(r_g),
//!
//! with the potential integrals A (`integrals/potential.rs`) and φ corrected for the grid's
//! overlap error (`integrals/eri_grid.rs`). Both parts are linear in the density and take any
//! symmetric matrix, so the SCF builds them from density changes.
//!
//! The grid's error is a few 10⁻⁶ hartree per atom at chemical accuracy, and J carries the error of
//! the fit: not for spectroscopic.

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatMut, MatRef, Par, Scale};

use crate::integrals::eri_grid::{DfGrid, ExchangeGrid, Fitted, Values, near, weighted};
use crate::integrals::potential::{BlockWork, Lanes, NOWHERE, Work, from_primitives, lanes, primitives, to_primitives};
use crate::integrals::{Basis, EriWork, SECONDS_PER_FLOP, SECONDS_PER_WORK3};
use crate::planner::{Accuracy, Edge, Eri, EriLayout, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

/// Tolerance from which on the coarse grid is used.
pub const COARSE_TOLERANCE: f64 = 0.5;

#[cfg(test)]
thread_local! {
    /// Leave out next to nothing: for finite differences of energies, which what is left out makes noisy.
    /// The threads of a planner have it from the one that made them.
    pub(crate) static TIGHT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Contributions of a shell pair to K on a batch bounded by this are left out. Measured (penicillin
/// V, def2-SVP): 1e-5 costs 5e-6 hartree per atom, 1e-6 2e-7.
pub fn threshold(accuracy: Accuracy) -> f64 {
    #[cfg(test)]
    if TIGHT.get() {
        return 1e-9;
    }
    if accuracy == Accuracy::Screening { 1e-5 } else { 1e-6 }
}

/// Seconds of the potential integrals, per unit of the molecule's pair work, atom within reach and
/// (points per atom)^[`POINTS_POWER`]. This and the constants below: single builds with converged
/// densities on 1 and 6 threads (`snk_builds`; benzene to icosane, double and triple zeta; Ryzen 5
/// 3600), nearly all within 25%.
const SECONDS_PER_POINT_WORK: f64 = 4.4e-9;

/// More points per atom make smaller batches, for which more pairs are left out.
const POINTS_POWER: f64 = 0.82;

/// Seconds per three-index integral kept in memory and build of J.
const SECONDS_PER_KEPT: f64 = 2.4e-9;

/// A pass over the three-index integrals relative to `SECONDS_PER_WORK3`.
const PASS: f64 = 0.76;

/// Share of every further core a build puts to use, and where kept integrals are read from memory.
const EFFICIENCY: f64 = 0.88;
const EFFICIENCY_KEPT: f64 = 0.6;

pub struct JkSnk;

impl Edge for JkSnk {
    fn id(&self) -> &'static str {
        "hf.jk.snk"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Eri, Kind::Density]
    }

    fn output(&self) -> Kind {
        Kind::Jk
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [Shape::Eri(eri), Shape::Density { nbf, scf_iterations, .. }] = inputs else { return None };
        if eri.layout != EriLayout::DfGrid || ctx.accuracy() == Accuracy::Spectroscopic {
            return None;
        }
        let (n, na) = (*nbf as f64, eri.aux as f64);
        // A few builds of an SCF are on the fine grid, the others on the coarse one.
        let [coarse, fine] = eri.points.map(|p| exchange_time(p as f64, n, eri.natm as f64, eri.screened_pair_work));
        let k = coarse + (fine - coarse) * (eri.fine_builds as f64 / *scf_iterations as f64).min(1.0);
        let kept = (eri.values as f64 - na * na - 2.0 * n * n).max(0.0);
        let j = 2.0 * PASS * SECONDS_PER_WORK3 * eri.screened_pair_work * eri.aux_work * (1.0 - eri.cached_fraction)
            + SECONDS_PER_FLOP * 2.0 * na * na;
        let cores = ctx.cores();
        let cost = Estimate {
            time_s: crate::par::wall_time(j + k, cores, EFFICIENCY)
                + crate::par::wall_time(SECONDS_PER_KEPT * kept, cores, EFFICIENCY_KEPT),
            memory_bytes: ((cores as f64 + 4.0) * n * n * 8.0) as u64,
            disk_bytes: 0,
        };
        Some((cost, Shape::Jk { nbf: *nbf }))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [Value::Eri(Eri::DfGrid(t)), d] = inputs else { unreachable!() };
        if let Value::Antisymmetric(a) = d {
            let d = a.matrix();
            let grid = t.k.grid(ctx.tolerance() >= COARSE_TOLERANCE);
            let k = exchange_antisymmetric(&t.k, grid, &d, threshold(ctx.accuracy()));
            return Ok(Value::Jk { j: Mat::zeros(d.nrows(), d.nrows()), k });
        }
        Ok(Value::Jk { j: coulomb(t, d.mat()), k: build(&t.k, d.mat(), ctx, threshold(ctx.accuracy())) })
    }
}

/// Seconds on one core of K on `points` grid points, for `n` functions on `natm` atoms with shell pairs
/// of `pair_work`, and of its correction.
pub fn exchange_time(points: f64, n: f64, natm: f64, pair_work: f64) -> f64 {
    let local = n * near(natm) / natm;
    SECONDS_PER_POINT_WORK * pair_work * near(natm) * (points / natm).powf(POINTS_POWER)
        + SECONDS_PER_FLOP * 4.0 * (points * local * local + n * n * n)
}

/// K of a density or of a change of it, on the grid and with the threshold of the SCF's step; `full` is
/// that of a whole density.
pub fn build(t: &ExchangeGrid, d: &Mat<f64>, ctx: &RunCtx, full: f64) -> Mat<f64> {
    let grid = t.grid(ctx.tolerance() >= COARSE_TOLERANCE);
    exchange(t, grid, d, full * share(d))
}

/// The part of the screening threshold of a whole density that builds for `d`, a change of it, use:
/// its size, without a lower limit. What is left out then vanishes with the change. With a limit (a
/// hundredth of the SCF's threshold) the Fock matrix depended on the way to the density, by an error
/// that nearly dependent functions enlarge in the commutator, and DIIS stalled there (issue #22).
fn share(d: &Mat<f64>) -> f64 {
    super::linalg::max_abs(d).min(1.0)
}

/// J of a symmetric density: d_P = Σ (P|μν) D_μν, J_μν = Σ_P (μν|P) (V⁻¹ d)_P, over the
/// significant shell pairs.
pub fn coulomb(t: &DfGrid, d: &Mat<f64>) -> Mat<f64> {
    fitted_coulomb(t, &fit_densities(t, &[d])).remove(0)
}

/// Where the functions of every kept orbital shell pair start, one pair after the other.
fn pair_starts(t: &DfGrid) -> Vec<usize> {
    let sizes = t.df.orbital.pairs().iter().scan(0, |at, p| {
        *at += p.nfa * p.nfb;
        Some(*at)
    });
    std::iter::once(0).chain(sizes).collect()
}

/// V⁻¹ d (auxiliary functions × densities) of symmetric densities, in one pass over the integrals.
pub fn fit_densities(t: &DfGrid, ds: &[&Mat<f64>]) -> Mat<f64> {
    let (df, start) = (&t.df, pair_starts(t));
    // Every pair's functions one after the other, D doubled for pairs of different shells.
    let dps: Vec<Vec<f64>> = crate::par::map(ds.len(), |x| {
        let mut dp = Vec::with_capacity(start[start.len() - 1]);
        for p in df.orbital.pairs() {
            let f = if p.a == p.b { 1.0 } else { 2.0 };
            for i in 0..p.nfa {
                dp.extend((0..p.nfb).map(|j| f * ds[x][(p.start_a + i, p.start_b + j)]));
            }
        }
        dp
    });
    let parts = crate::par::map(df.ap.len(), |p| {
        let (mut w, mut block, mut out) = (EriWork::default(), Vec::new(), Vec::new());
        let ints = t.three_index(p, &mut w, &mut block, &mut out);
        let fp = df.nf(p);
        let mut dvs = vec![0.0; fp * ds.len()];
        for (dv, dp) in dvs.chunks_exact_mut(fp).zip(&dps) {
            let mut at = 0;
            for ib in df.kept(p) {
                for &x in &dp[start[ib]..start[ib + 1]] {
                    for (s, v) in dv.iter_mut().zip(&ints[at..at + fp]) {
                        *s = x.mul_add(*v, *s);
                    }
                    at += fp;
                }
            }
        }
        dvs
    });
    let mut c = Mat::zeros(df.naux, ds.len());
    for (p, dvs) in parts.iter().enumerate() {
        let fp = df.nf(p);
        for (x, dv) in dvs.chunks_exact(fp).enumerate() {
            c.col_as_slice_mut(x)[df.astart[p]..][..fp].copy_from_slice(dv);
        }
    }
    df.solve_metric(c.as_mut());
    c
}

/// Σ_P (μν|P) c_P for every column c, in one pass over the integrals.
pub fn fitted_coulomb(t: &DfGrid, c: &Mat<f64>) -> Vec<Mat<f64>> {
    let (df, start) = (&t.df, pair_starts(t));
    let (size, nd) = (start[start.len() - 1], c.ncols());
    let (jp, ..) = crate::par::accumulate(
        df.ap.len(),
        || (vec![0.0; size * nd], EriWork::default(), Vec::new(), Vec::new()),
        |(jp, w, block, out), p| {
            let ints = t.three_index(p, w, block, out);
            for (x, jp) in jp.chunks_exact_mut(size).enumerate() {
                let c = &c.col_as_slice(x)[df.astart[p]..][..df.nf(p)];
                let mut at = 0;
                for ib in df.kept(p) {
                    for j in &mut jp[start[ib]..start[ib + 1]] {
                        *j += c.iter().zip(&ints[at..]).map(|(c, v)| c * v).sum::<f64>();
                        at += c.len();
                    }
                }
            }
        },
        |a, b| crate::par::add_into(&mut a.0, &b.0),
    );
    let n = t.k.basis.nbf;
    let matrix = |jp: &[f64]| {
        let mut j = Mat::zeros(n, n);
        for (ib, p) in df.orbital.pairs().iter().enumerate() {
            for i in 0..p.nfa {
                for k in 0..p.nfb {
                    let v = jp[start[ib] + i * p.nfb + k];
                    j[(p.start_a + i, p.start_b + k)] = v;
                    j[(p.start_b + k, p.start_a + i)] = v;
                }
            }
        }
        j
    };
    crate::par::map(nd, |x| matrix(&jp[x * size..][..size]))
}

/// Values of the functions of some shells at the points of a batch: each shell's functions together,
/// point by point within a function.
#[derive(Default)]
pub(super) struct OnBatch {
    pub shells: Vec<usize>,
    /// Per shell of the basis: its first function here, or [`NOWHERE`].
    pub place: Vec<usize>,
    pub functions: usize,
    pub x: Vec<f64>,
}

impl OnBatch {
    pub fn clear(&mut self, shells: usize) {
        self.shells.clear();
        self.place.clear();
        self.place.resize(shells, NOWHERE);
        self.functions = 0;
    }

    pub fn push(&mut self, basis: &Basis, s: usize) {
        self.place[s] = self.functions;
        self.shells.push(s);
        self.functions += basis.shells[s].nfunc();
    }

    /// The values as points × functions.
    /// The functions of density `d` of several.
    pub fn of(&self, d: usize, points: usize) -> MatRef<'_, f64> {
        let size = points * self.functions;
        MatRef::from_column_major_slice(&self.x[d * size..][..size], points, self.functions)
    }

    pub fn view(&self, points: usize) -> MatRef<'_, f64> {
        MatRef::from_column_major_slice(&self.x[..points * self.functions], points, self.functions)
    }
}

/// Scratch space of [`potential`]: F and G over the shells' Cartesian primitives.
#[derive(Default)]
pub(super) struct Primitives {
    pub f: Vec<Lanes>,
    g: Vec<Lanes>,
    /// Per shell: its first primitive function in `f`, in `g`, or [`NOWHERE`].
    pub fplace: Vec<usize>,
    slot: Vec<usize>,
    /// Per shell: the largest F.
    pub fmax: Vec<f64>,
    pub work: Work,
}

/// Per core: scratch space of a batch.
#[derive(Default)]
struct Local {
    v: Values,
    xw: Vec<f64>,
    f: OnBatch,
    g: OnBatch,
    d: Vec<f64>,
    p: Primitives,
    k: Vec<f64>,
}

/// Largest element of every pair of shells of `d`.
pub(super) fn largest_of_shells(basis: &Basis, d: &Mat<f64>) -> Mat<f64> {
    let ns = basis.shells.len();
    Mat::from_fn(ns, ns, |a, b| {
        let (a, b) = (&basis.shells[a], &basis.shells[b]);
        let mut m = 0.0f64;
        for j in b.start..b.start + b.nfunc() {
            for i in a.start..a.start + a.nfunc() {
                m = m.max(d[(i, j)].abs());
            }
        }
        m
    })
}

/// K of a symmetric density on `grid`; shell pairs bounded by `threshold` on a batch are left out.
pub fn exchange(t: &ExchangeGrid, grid: &Fitted, d: &Mat<f64>, threshold: f64) -> Mat<f64> {
    let k = corrected(t, grid, d, threshold);
    (&k + k.transpose()) * Scale(0.5)
}

/// K of an antisymmetric matrix in place of a density; `full` is the threshold of a whole density.
pub(super) fn exchange_antisymmetric(t: &ExchangeGrid, grid: &Fitted, d: &Mat<f64>, full: f64) -> Mat<f64> {
    // (K̃_μν has μ with the second index of D: it is half of Kᵀ.)
    let k = corrected(t, grid, d, full * share(d));
    (k.transpose() - &k) * Scale(0.5)
}

/// K̃ with the correction Q of φ, before it gets the symmetry of D.
fn corrected(t: &ExchangeGrid, grid: &Fitted, d: &Mat<f64>, threshold: f64) -> Mat<f64> {
    let k = one_sided(t, grid, d, threshold);
    let mut out = Mat::<f64>::zeros(k.nrows(), k.nrows());
    matmul(out.as_mut(), Accum::Replace, &grid.q, &k, 1.0, faer::get_global_parallelism());
    out
}

/// K̃ = Σ_g w φ Gᵀ, K before the correction Q of φ and before it is made symmetric.
pub(super) fn one_sided(t: &ExchangeGrid, grid: &Fitted, d: &Mat<f64>, threshold: f64) -> Mat<f64> {
    let basis = &t.basis;
    let n = basis.nbf;
    let par = faer::get_global_parallelism();
    let mut dq = Mat::<f64>::zeros(n, n);
    matmul(dq.as_mut(), Accum::Replace, d, &grid.q, 1.0, par);
    let dmax = largest_of_shells(basis, &dq);
    let (k, _) = crate::par::accumulate(
        grid.grid.batches.len(),
        || (Mat::<f64>::zeros(n, n), Local::default()),
        |(k, w), i| batch(t, &grid.grid.batches[i], &dq, &dmax, threshold, w, k),
        |a, b| a.0 += &b.0,
    );
    k
}

/// Adds the batch's share of K before the correction and symmetrization.
fn batch(
    t: &ExchangeGrid,
    b: &crate::grid::Batch,
    dq: &Mat<f64>,
    dmax: &Mat<f64>,
    threshold: f64,
    w: &mut Local,
    k: &mut Mat<f64>,
) {
    let basis = &t.basis;
    w.v.fill(basis, &t.extents, b);
    if w.v.functions.is_empty() {
        return;
    }
    weighted(&w.v.x, &b.w, &mut w.xw);
    let need = threshold / reach(&w.xw, b.len());
    density(t, b.len(), (&w.v.shells, &w.v.functions, &w.v.x), dq, dmax, need, &mut w.d, &mut w.f);
    potential(t, b, &w.f, need, &mut w.p, &mut w.g);
    add_exchange(basis, b.len(), &w.v.functions, &w.xw, &w.g, &mut w.k, k);
}

/// The most that an error of 1 of G at every point changes an element of K by, from the functions
/// times weights `xw` at the `m` points of a batch.
pub(super) fn reach(xw: &[f64], m: usize) -> f64 {
    xw.chunks_exact(m).map(|x| x.iter().map(|v| v.abs()).sum::<f64>()).fold(0.0, f64::max)
}

/// F = X `dq`ᵀ over the shells λ for which it matters with their strongest partner to G within
/// `need`; X are the values `x` of `functions` of `shells` at the batch's `m` points and `dmax` is
/// [`largest_of_shells`] of `dq`.
#[allow(clippy::too_many_arguments)]
pub(super) fn density(
    t: &ExchangeGrid,
    m: usize,
    (shells, functions, x): (&[usize], &[usize], &[f64]),
    dq: &Mat<f64>,
    dmax: &Mat<f64>,
    need: f64,
    d: &mut Vec<f64>,
    f: &mut OnBatch,
) {
    let basis = &t.basis;
    // Largest value of each shell on the batch, for the bound of F.
    let mut at = 0;
    let xmax: Vec<f64> = shells
        .iter()
        .map(|&s| {
            let len = basis.shells[s].nfunc() * m;
            let largest = x[at..at + len].iter().fold(0.0f64, |a, v| a.max(v.abs()));
            at += len;
            largest
        })
        .collect();
    f.clear(basis.shells.len());
    for l in 0..basis.shells.len() {
        let Some(&(top, ..)) = t.partners[l].first() else { continue };
        let bound: f64 = shells.iter().zip(&xmax).map(|(&s, x)| dmax[(l, s)] * x).sum();
        if bound * top > need {
            f.push(basis, l);
        }
    }
    d.clear();
    for &l in &f.shells {
        let s = &basis.shells[l];
        for i in s.start..s.start + s.nfunc() {
            d.extend(functions.iter().map(|&j| dq[(i, j)]));
        }
    }
    f.x.resize(m * f.functions, 0.0);
    matmul(
        MatMut::from_column_major_slice_mut(&mut f.x, m, f.functions),
        Accum::Replace,
        MatRef::from_column_major_slice(x, m, functions.len()),
        MatRef::from_column_major_slice(d, functions.len(), f.functions),
        1.0,
        Par::Seq,
    );
}

/// The points of a batch in groups.
pub(super) fn points(b: &crate::grid::Batch) -> [&[Lanes]; 3] {
    [lanes(&b.x[0]), lanes(&b.x[1]), lanes(&b.x[2])]
}

/// G_ν = Σ_λ A_νλ F_λ, without the shell pairs that change it by less than `need`.
pub(super) fn potential(
    t: &ExchangeGrid,
    b: &crate::grid::Batch,
    f: &OnBatch,
    need: f64,
    w: &mut Primitives,
    g: &mut OnBatch,
) {
    potential_and(t, b, f, need, w, g, |_, _| false);
}

/// F and G of a pair of shells in [`potential`], over primitives.
pub(super) struct PairOnBatch<'a> {
    /// Index of the pair, and the largest F per shell.
    pub pair: u32,
    pub fmax: &'a [f64],
    /// F of all shells, and where the two are ([`NOWHERE`]: negligible); the same for G.
    pub f: &'a [Lanes],
    pub from: [usize; 2],
    pub to: [usize; 2],
    pub cutoff: f64,
}

/// [`potential`], for which `other` may add a pair's contribution to G instead: it says whether it did.
#[allow(clippy::too_many_arguments)]
pub(super) fn potential_and(
    t: &ExchangeGrid,
    b: &crate::grid::Batch,
    f: &OnBatch,
    need: f64,
    w: &mut Primitives,
    g: &mut OnBatch,
    mut other: impl FnMut(PairOnBatch, &mut [Lanes]) -> bool,
) {
    let (basis, m) = (&t.basis, b.len());
    let ns = basis.shells.len();
    g.clear(ns);
    w.fmax.clear();
    w.fmax.resize(ns, 0.0);
    // Over primitives, in groups of points.
    let groups = m / crate::grid::GROUP;
    w.fplace.clear();
    w.fplace.resize(ns, NOWHERE);
    w.f.clear();
    for &l in &f.shells {
        let shell = &basis.shells[l];
        let x = &f.x[f.place[l] * m..][..shell.nfunc() * m];
        w.fmax[l] = x.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        w.fplace[l] = w.f.len();
        w.f.resize(w.f.len() + primitives(shell) * groups, [0.0; crate::grid::GROUP]);
        to_primitives(shell, lanes(x), groups, &mut w.f[w.fplace[l]..]);
    }
    let x = points(b);
    // A pair is met from both its shells; it is worked on, in both directions, when met from the
    // first shell (by index) for which it matters.
    w.slot.clear();
    w.slot.resize(ns, NOWHERE);
    w.g.clear();
    for &l in &f.shells {
        let need_l = need / w.fmax[l];
        for &(bound, o, pair) in &t.partners[l] {
            if bound <= need_l {
                break;
            }
            let (o, index, pair) = (o as usize, pair, &t.pairs[pair as usize]);
            let at = pair.bound_at(b);
            if at <= need_l || (o < l && at * w.fmax[o] > need) {
                continue;
            }
            for s in [l, o] {
                if w.slot[s] == NOWHERE {
                    w.slot[s] = w.g.len();
                    g.push(basis, s);
                    w.g.resize(w.g.len() + primitives(&basis.shells[s]) * groups, [0.0; crate::grid::GROUP]);
                }
            }
            let cutoff = 0.1 * need / w.fmax[l].max(w.fmax[o]);
            let (from, to) = ([w.fplace[pair.a], w.fplace[pair.b]], [w.slot[pair.a], w.slot[pair.b]]);
            if !other(PairOnBatch { pair: index, fmax: &w.fmax, f: &w.f, from, to, cutoff }, &mut w.g) {
                pair.apply(x, &w.f, from, &mut w.g, to, cutoff, &mut w.work);
            }
        }
    }
    g.x.clear();
    g.x.resize(g.functions * m, 0.0);
    let (out, _) = g.x.as_chunks_mut();
    for &s in &g.shells {
        from_primitives(&basis.shells[s], &w.g[w.slot[s]..], groups, &mut out[g.place[s] * groups..]);
    }
}

/// Densities whose potentials are made together, on every core.
pub(super) const TOGETHER: usize = 24;

/// Scratch space of [`potentials`].
#[derive(Default)]
pub(super) struct Blocks {
    pub(super) work: BlockWork,
    pub(super) ints: Vec<Lanes>,
    /// Largest F per shell of every density, and of all.
    pub(super) fmax: Vec<f64>,
    largest: Vec<f64>,
    /// Pairs that matter, with their bound on the batch and the cutoff of their primitives.
    pub(super) pairs: Vec<(u32, f64, f64)>,
}

impl Blocks {
    /// Finds the pairs that matter for `fmax`, and the shells of G they lead to.
    pub(super) fn select(&mut self, t: &ExchangeGrid, b: &crate::grid::Batch, f: &OnBatch, need: f64, g: &mut OnBatch) {
        let ns = t.basis.shells.len();
        g.clear(ns);
        self.largest.clear();
        self.largest.resize(ns, 0.0);
        for fmax in self.fmax.chunks_exact(ns) {
            self.largest.iter_mut().zip(fmax).for_each(|(a, b)| *a = a.max(*b));
        }
        self.pairs.clear();
        for &l in &f.shells {
            let need_l = need / self.largest[l];
            for &(bound, o, pair) in &t.partners[l] {
                if bound <= need_l {
                    break;
                }
                let (o, at) = (o as usize, t.pairs[pair as usize].bound_at(b));
                if at <= need_l || (o < l && at * self.largest[o] > need) {
                    continue;
                }
                for s in [l, o] {
                    if g.place[s] == NOWHERE {
                        g.push(&t.basis, s);
                    }
                }
                self.pairs.push((pair, at, 0.1 * need / self.largest[l].max(self.largest[o])));
            }
        }
    }
}

/// [`potential`] of `nd` densities, with the integrals made once: F and G hold the functions of all
/// shells for one density after the other.
pub(super) fn potentials(
    t: &ExchangeGrid,
    b: &crate::grid::Batch,
    f: &OnBatch,
    nd: usize,
    need: f64,
    w: &mut Blocks,
    g: &mut OnBatch,
) {
    let (basis, m, ns) = (&t.basis, b.len(), t.basis.shells.len());
    w.fmax.clear();
    w.fmax.resize(nd * ns, 0.0);
    for (x, fmax) in w.fmax.chunks_exact_mut(ns).enumerate() {
        for &l in &f.shells {
            let f = &f.x[(x * f.functions + f.place[l]) * m..][..basis.shells[l].nfunc() * m];
            fmax[l] = f.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        }
    }
    w.select(t, b, f, need, g);
    let (nf, ng) = (f.functions, g.functions);
    g.x.clear();
    g.x.resize(nd * ng * m, 0.0);
    let x = points(b);
    for &(pair, at, cutoff) in &w.pairs {
        let pair = &t.pairs[pair as usize];
        pair.integrals(basis, x, cutoff, &mut w.work, &mut w.ints);
        let (a, b) = (pair.a, pair.b);
        let (na, nb) = (basis.shells[a].nfunc(), basis.shells[b].nfunc());
        let ints = w.ints.as_flattened();
        for d in 0..nd {
            for (from, to, transposed) in [(b, a, false), (a, b, true)] {
                if (transposed && a == b) || at * w.fmax[d * ns + from] <= need {
                    continue;
                }
                let f = &f.x[(d * nf + f.place[from]) * m..];
                let g = &mut g.x[(d * ng + g.place[to]) * m..];
                for (ab, ints) in ints.chunks_exact(m).enumerate().take(na * nb) {
                    let (i, j) = (ab / nb, ab % nb);
                    let (i, j) = if transposed { (j, i) } else { (i, j) };
                    for ((g, f), v) in g[i * m..][..m].iter_mut().zip(&f[j * m..][..m]).zip(ints) {
                        *g = f.mul_add(*v, *g);
                    }
                }
            }
        }
    }
}

/// Size of the largest row of `m` in every shell.
pub(super) fn largest_rows(basis: &Basis, m: &Mat<f64>) -> Vec<f64> {
    let row = |i: usize| (0..m.ncols()).map(|j| m[(i, j)] * m[(i, j)]).sum::<f64>().sqrt();
    basis.shells.iter().map(|s| (s.start..s.start + s.nfunc()).map(row).fold(0.0, f64::max)).collect()
}

/// Size of the largest row of `m`.
pub(super) fn largest_row(m: &Mat<f64>) -> f64 {
    (0..m.nrows()).map(|i| (0..m.ncols()).map(|j| m[(i, j)] * m[(i, j)]).sum::<f64>()).fold(0.0, f64::max).sqrt()
}

/// The rows of `m` of the functions of `shells`.
pub(super) fn rows(basis: &Basis, m: &Mat<f64>, shells: &[usize]) -> Mat<f64> {
    let list = functions(basis, shells);
    Mat::from_fn(list.len(), m.ncols(), |i, j| m[(list[i], j)])
}

pub(super) fn functions(basis: &Basis, shells: &[usize]) -> Vec<usize> {
    shells.iter().flat_map(|&s| basis.shells[s].start..basis.shells[s].start + basis.shells[s].nfunc()).collect()
}

/// Adds a matrix over `functions` to one over all.
pub(super) fn scatter(out: &mut Mat<f64>, functions: &[usize], local: &Mat<f64>) {
    for j in 0..local.ncols() {
        let column = out.col_as_slice_mut(j);
        for (&mu, v) in functions.iter().zip(local.col_as_slice(j)) {
            column[mu] += v;
        }
    }
}

/// K\[X Cᵀ + C Xᵀ\] C for every X, C and X functions × occupied orbitals: [`exchange`] for the
/// densities of an orbital response, of which only these columns are needed. Neither the densities nor
/// their K are formed, and the integrals of a batch serve [`TOGETHER`] densities.
pub fn exchange_columns(
    t: &ExchangeGrid,
    grid: &Fitted,
    c: &Mat<f64>,
    xs: &[Mat<f64>],
    threshold: f64,
) -> Vec<Mat<f64>> {
    let (basis, n, no) = (&t.basis, t.basis.nbf, c.ncols());
    if no == 0 {
        return xs.iter().map(|_| Mat::zeros(n, 0)).collect();
    }
    let par = faer::get_global_parallelism();
    let mul = |a: MatRef<f64>, b: &Mat<f64>| {
        let mut out = Mat::<f64>::zeros(a.nrows(), b.ncols());
        matmul(out.as_mut(), Accum::Replace, a, b, 1.0, par);
        out
    };
    let (qc, cmax) = (mul(grid.q.transpose(), c), largest_rows(basis, c));
    let qxs: Vec<Mat<f64>> = xs.iter().map(|x| mul(grid.q.transpose(), x)).collect();
    let xmax: Vec<Vec<f64>> = xs.iter().map(|x| largest_rows(basis, x)).collect();
    // Per X: K̃ C and K̃ᵀ Qᵀ C.
    let zero = || -> Vec<[Mat<f64>; 2]> { xs.iter().map(|_| [Mat::zeros(n, no), Mat::zeros(n, no)]).collect() };
    let (sums, ..) = crate::par::accumulate(
        grid.grid.batches.len(),
        || (zero(), Values::default(), Vec::new(), Blocks::default(), [OnBatch::default(), OnBatch::default()]),
        |(sums, v, xw, work, [f, g]), i| {
            let b = &grid.grid.batches[i];
            let m = b.len();
            v.fill(basis, &t.extents, b);
            if v.functions.is_empty() {
                return;
            }
            weighted(&v.x, &b.w, xw);
            let need = threshold / reach(xw, m);
            let phi = MatRef::from_column_major_slice(&v.x, m, v.functions.len());
            let phiw = MatRef::from_column_major_slice(&xw[..], m, v.functions.len());
            let on_points = |a: MatRef<f64>, b: &Mat<f64>| {
                let mut out = Mat::<f64>::zeros(m, no);
                matmul(out.as_mut(), Accum::Replace, a, b, 1.0, Par::Seq);
                out
            };
            let qloc = rows(basis, &qc, &v.shells);
            let (q, wq) = (on_points(phi, &qloc), on_points(phiw, &qloc));
            let qsize = largest_row(&q);
            for first in (0..xs.len()).step_by(TOGETHER) {
                let nd = TOGETHER.min(xs.len() - first);
                // F = q Xᵀ + r Cᵀ, r = φᵀ Qᵀ X.
                let r: Vec<Mat<f64>> =
                    qxs[first..first + nd].iter().map(|qx| on_points(phi, &rows(basis, qx, &v.shells))).collect();
                let rsize: Vec<f64> = r.iter().map(largest_row).collect();
                f.clear(basis.shells.len());
                for s in 0..basis.shells.len() {
                    let Some(&(top, ..)) = t.partners[s].first() else { continue };
                    let bound = |d: usize| qsize * xmax[first + d][s] + rsize[d] * cmax[s];
                    if (0..nd).map(bound).fold(0.0, f64::max) * top > need {
                        f.push(basis, s);
                    }
                }
                if f.functions == 0 {
                    continue;
                }
                let size = m * f.functions;
                f.x.resize(nd * size, 0.0);
                let cloc = rows(basis, c, &f.shells);
                for (d, out) in f.x.chunks_exact_mut(size).enumerate() {
                    let mut out = MatMut::from_column_major_slice_mut(out, m, size / m);
                    let xloc = rows(basis, &xs[first + d], &f.shells);
                    matmul(out.as_mut(), Accum::Replace, &q, xloc.transpose(), 1.0, Par::Seq);
                    matmul(out, Accum::Add, &r[d], cloc.transpose(), 1.0, Par::Seq);
                }
                potentials(t, b, f, nd, need, work, g);
                if g.functions == 0 {
                    continue;
                }
                let (cg, list) = (rows(basis, c, &g.shells), functions(basis, &g.shells));
                for (d, [kc, kq]) in sums[first..first + nd].iter_mut().enumerate() {
                    let g = g.of(d, m);
                    let h = on_points(g, &cg);
                    let mut local = Mat::<f64>::zeros(v.functions.len(), no);
                    matmul(local.as_mut(), Accum::Replace, phiw.transpose(), &h, 1.0, Par::Seq);
                    scatter(kc, &v.functions, &local);
                    let mut local = Mat::<f64>::zeros(list.len(), no);
                    matmul(local.as_mut(), Accum::Replace, g.transpose(), &wq, 1.0, Par::Seq);
                    scatter(kq, &list, &local);
                }
            }
        },
        |a, b| {
            for (a, b) in a.0.iter_mut().flatten().zip(b.0.iter().flatten()) {
                *a += b;
            }
        },
    );
    sums.into_iter().map(|[kc, kq]| (mul(grid.q.as_ref(), &kc) + kq) * Scale(0.5)).collect()
}

/// K_μν += Σ_g w φ_μ G_ν, with the functions times weights `xw`.
pub(super) fn add_exchange(
    basis: &Basis,
    m: usize,
    functions: &[usize],
    xw: &[f64],
    g: &OnBatch,
    local: &mut Vec<f64>,
    k: &mut Mat<f64>,
) {
    let (nmu, ng) = (functions.len(), g.functions);
    if ng == 0 {
        return;
    }
    local.resize(nmu * ng, 0.0);
    matmul(
        MatMut::from_column_major_slice_mut(&mut local[..nmu * ng], nmu, ng),
        Accum::Replace,
        MatRef::from_column_major_slice(xw, m, nmu).transpose(),
        g.view(m),
        1.0,
        Par::Seq,
    );
    let mut column = 0;
    for &s in &g.shells {
        let s = &basis.shells[s];
        for nu in s.start..s.start + s.nfunc() {
            let out = k.col_as_slice_mut(nu);
            for (&mu, v) in functions.iter().zip(&local[column * nmu..][..nmu]) {
                out[mu] += v;
            }
            column += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::Spec;
    use crate::integrals::eri_grid::{specs, value_cutoff};
    use crate::integrals::{DfDirect, JKFIT};

    const WATER: &str = "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n";

    /// Molecule, basis, atomic guess density and exact K of it.
    fn case(xyz: &str, basis: &str) -> (crate::input::Molecule, Basis, Mat<f64>, Mat<f64>) {
        let mol = crate::input::request_of(&format!("hf/{basis}"), "0 1", xyz).molecule;
        let basis = Basis::new(&mol, basis).unwrap();
        // The atoms' superposition is no determinant; made symmetric and dense by S.
        let d = super::super::guess_sad::sad(&mol, &basis).unwrap();
        let s = crate::integrals::overlap(&basis);
        let d = (&d * &s * &d) * Scale(0.5);
        let direct = crate::integrals::Direct::new(&basis);
        let (_, k) = super::super::jk_direct::jk_direct(&direct, &d, 1e-13);
        (mol, basis, d, k)
    }

    fn on_grids(mol: &crate::input::Molecule, basis: &Basis, specs: &[Spec], cutoff: f64) -> ExchangeGrid {
        ExchangeGrid::on(mol, basis, specs, cutoff).unwrap()
    }

    /// Error of the exchange energy ¼ tr(D K).
    fn error(k: &Mat<f64>, exact: &Mat<f64>, d: &Mat<f64>) -> f64 {
        0.25 * super::super::linalg::dot(&(k - exact), d)
    }

    /// A grid too coarse for the functions is an error, not a wrong energy.
    #[test]
    fn grid_that_misses_the_overlap_is_refused() {
        // Parallel loops run inside a pool, as those of a plan do.
        let e = rayon::ThreadPoolBuilder::new().build().unwrap().install(|| {
            let (mol, basis, ..) = case(WATER, "sto-3g");
            let spec = Spec { radial: 1, angular: [14; 5] };
            ExchangeGrid::on(&mol, &basis, &[spec], 1e-10).err().expect("refused")
        });
        assert!(e.contains("does not fit this basis set"), "{e}");
    }

    /// Nearly dependent functions enlarge the coarse grid's overlap error: it gets more directions
    /// until it fits, and stays coarser than the fine one (issue #19).
    #[test]
    fn coarse_grid_is_refined_until_it_fits_the_basis() {
        for (name, basis) in [
            ("benzene", "def2-tzvpp"),
            ("naphthalene", "def2-tzvpp"),
            ("naphthalene", "def2-tzvp"),
            ("benzene", "aug-cc-pvdz"),
        ] {
            let text = std::fs::read_to_string(format!("tests/perf/acenes/{name}-cc-pvtz-energy/argo.toml")).unwrap();
            let mol = crate::input::parse(&text.replacen("cc-pvtz", basis, 1)).unwrap().molecule;
            let basis = Basis::new(&mol, basis).unwrap();
            for accuracy in [Accuracy::Chemical, Accuracy::Screening] {
                let [coarse, fine] = rayon::ThreadPoolBuilder::new()
                    .build()
                    .unwrap()
                    .install(|| ExchangeGrid::new(&mol, &basis, accuracy, true, false).unwrap().points());
                assert!(coarse < fine, "{name} {accuracy:?}: {coarse} {fine}");
            }
        }
    }

    /// The planner expects about the points the grids have, with heavy atoms (more radial points) and where
    /// the coarse grid is refined, and more builds on the fine grid with heavy atoms (issue #21).
    #[test]
    fn planned_grids_are_those_built() {
        use crate::planner::{Planner, Steering};
        let acene = |name: &str| {
            let text = std::fs::read_to_string(format!("tests/perf/acenes/{name}-cc-pvtz-energy/argo.toml")).unwrap();
            text.lines().filter(|l| l.split_whitespace().count() == 4).collect::<Vec<_>>().join("\n")
        };
        let turned: Vec<String> = acene("benzene")
            .lines()
            .map(|l| {
                let t: Vec<&str> = l.split_whitespace().collect();
                let r: Vec<f64> = t[1..].iter().map(|x| x.parse().unwrap()).collect();
                // By an angle of tangent 3/4 about x and then about z.
                let (y, z) = (0.8 * r[1] - 0.6 * r[2], 0.6 * r[1] + 0.8 * r[2]);
                format!("{} {} {} {z}", t[0], 0.8 * r[0] - 0.6 * y, 0.6 * r[0] + 0.8 * y)
            })
            .collect();
        let edges = crate::edges(crate::input::Theory::HartreeFock);
        for (name, xyz, basis, fine_builds) in [
            ("water", WATER.to_string(), "cc-pvdz", 1),
            ("benzene", acene("benzene"), "def2-tzvpp", 1),
            ("turned benzene", turned.join("\n"), "def2-tzvpp", 1),
            ("benzene", acene("benzene"), "cc-pvtz", 1),
            ("naphthalene", acene("naphthalene"), "def2-tzvpp", 1),
            ("HBr", "Br 0 0 0\nH 0 0 1.414".into(), "def2-svp", 2),
            ("Br2", "Br 0 0 0\nBr 0 0 2.28".into(), "def2-tzvp", 2),
            ("ZnCl2", "Zn 0 0 0\nCl 0 0 2.07\nCl 0 0 -2.07".into(), "def2-svp", 2),
        ] {
            let request = crate::input::request_of(&format!("hf/{basis}"), "0 1", &xyz);
            for accuracy in [Accuracy::Chemical, Accuracy::Screening] {
                let steering = Steering { force: vec!["hf.jk.snk".into(), "hf.scf".into()], ..Steering::default() };
                let planner = Planner::new(&edges, accuracy, 8 << 30, &steering).unwrap().with_cores(2);
                let shapes: Vec<_> = request.given().unwrap().iter().map(|(k, v)| (*k, v.shape())).collect();
                let plan = planner.solve(&shapes, &[Kind::Scf]).unwrap();
                let step = plan.steps.iter().find(|s| s.kind == Kind::Eri).unwrap();
                let Shape::Eri(eri) = &step.shape else { panic!() };
                assert_eq!(eri.fine_builds, fine_builds, "{name}");
                let two_grids = eri.points[0] != eri.points[1];
                let b = Basis::new(&request.molecule, basis).unwrap();
                let pool = rayon::ThreadPoolBuilder::new().build().unwrap();
                let built = pool
                    .install(|| ExchangeGrid::new(&request.molecule, &b, accuracy, two_grids, false).unwrap().points());
                for (planned, built) in eri.points.iter().zip(built) {
                    let ratio = *planned as f64 / built as f64;
                    assert!((0.85..1.15).contains(&ratio), "{name} {accuracy:?}: planned {planned}, built {built}");
                }
            }
        }
    }

    /// K approaches the exact one with the grid, for f functions too, and any symmetric matrix.
    #[test]
    fn exchange_on_a_large_grid_is_the_exact_one() {
        let (mol, basis, d, exact) = case(WATER, "cc-pvtz");
        let spec = Spec { radial: 80, angular: [110, 194, 434, 590, 434] };
        let t = on_grids(&mol, &basis, &[spec], 1e-10);
        let k = exchange(&t, &t.grids[0], &d, 1e-12);
        let worst = super::super::linalg::max_abs(&(&k - &exact));
        assert!(worst < 1e-5, "{worst:e}");
        assert!(error(&k, &exact, &d).abs() < 1e-7);
        let minus = exchange(&t, &t.grids[0], &(&d * Scale(-0.5)), 1e-12);
        assert!(super::super::linalg::max_abs(&(minus + &k * Scale(0.5))) < 1e-10);
    }

    /// The columns of K of response densities, several together, are those of K of each.
    #[test]
    fn exchange_columns_are_those_of_exchange() {
        let (mol, basis, c, _) = case(WATER, "cc-pvdz");
        let t = on_grids(&mol, &basis, &[Spec { radial: 20, angular: [50; 5] }], 1e-14);
        let n = basis.nbf;
        let co = c.subcols(0, 5).to_owned();
        let xs: Vec<Mat<f64>> = (0..TOGETHER + 2)
            .map(|x| Mat::from_fn(n, 5, |i, j| ((3 * i + 7 * j + x * (i + 1)) as f64).sin()))
            .collect();
        for (x, k) in xs.iter().zip(exchange_columns(&t, t.grid(false), &co, &xs, 1e-12)) {
            let d = x * co.transpose() + &co * x.transpose();
            let worst = (exchange(&t, t.grid(false), &d, 1e-12) * &co - k).norm_max();
            assert!(worst < 1e-7, "{worst:e}");
        }
    }

    /// Second-order energies of response densities on the energy's fine grid are those on the finer one of the
    /// derivatives, far within the error of the Hessian (about 1e-4), at about half the points or fewer.
    #[test]
    fn response_on_the_grid_of_energies_is_that_on_the_grid_of_derivatives() {
        let in_pool = |f: &(dyn Fn() + Sync)| rayon::ThreadPoolBuilder::new().build().unwrap().install(f);
        in_pool(&|| {
            for name in ["cc-pvdz", "cc-pvtz"] {
                let (mol, basis, ..) = case(WATER, name);
                let x = crate::integrals::independent(&crate::integrals::overlap(&basis));
                let h = x.transpose() * crate::integrals::hcore(&mol, &basis) * &x;
                let c = &x * h.self_adjoint_eigen(faer::Side::Lower).unwrap().U();
                let co = c.subcols(0, 5).to_owned();
                // Rotations of the occupied orbitals into the lowest others, of norm 1.
                let rotation = |x: usize| {
                    let u = Mat::from_fn(8, 5, |i, j| ((3 * i + 7 * j + x * (i + 1)) as f64).sin());
                    c.subcols(5, 8) * &u * Scale(1.0 / u.norm_l2())
                };
                let xs: Vec<Mat<f64>> = (0..6).map(rotation).collect();
                for (accuracy, points) in [(Accuracy::Chemical, 0.5), (Accuracy::Screening, 0.8)] {
                    let t = ExchangeGrid::new(&mol, &basis, accuracy, true, true).unwrap();
                    let grid = t.of_energies(&mol, accuracy).expect("a smaller grid");
                    assert!((grid.grid.points as f64) < points * t.points()[1] as f64, "{name} {accuracy:?}");
                    // Largest difference from the grid of the derivatives.
                    let fine = exchange_columns(&t, t.grid(false), &co, &xs, threshold(accuracy));
                    let off = |g: &Fitted| {
                        let ks = exchange_columns(&t, g, &co, &xs, threshold(accuracy));
                        let of = |x: &Mat<f64>| {
                            let off =
                                |(k, fine): (&Mat<f64>, &Mat<f64>)| super::super::linalg::dot(x, &(k - fine)).abs();
                            ks.iter().zip(&fine).map(off).fold(0.0, f64::max)
                        };
                        xs.iter().map(of).fold(0.0, f64::max)
                    };
                    let (energies, coarse) = (off(&grid), off(t.grid(true)));
                    assert!(energies < 2e-5 && energies < 0.1 * coarse, "{name} {accuracy:?}: {energies:e} {coarse:e}");
                    // The grid of energies alone has no other.
                    let t = ExchangeGrid::new(&mol, &basis, accuracy, true, false).unwrap();
                    assert!(t.of_energies(&mol, accuracy).is_none());
                }
            }
        });
    }

    /// K of a change of the density is as many times smaller as the change, however small it is.
    #[test]
    fn exchange_of_a_change_is_linear_in_it() {
        let (mol, basis, d, _) = case(WATER, "cc-pvdz");
        for accuracy in [Accuracy::Chemical, Accuracy::Screening] {
            let t = on_grids(&mol, &basis, &specs(accuracy, false), value_cutoff(accuracy));
            let d = &d * Scale(1.0 / super::super::linalg::max_abs(&d));
            let k = |d: &Mat<f64>| exchange(&t, &t.grids[0], d, threshold(accuracy) * share(d));
            let whole = k(&d);
            // Powers of two: no rounding, on which it could depend whether a pair is left out.
            for size in [7, 14, 20].map(|n| 0.5f64.powi(n)) {
                let worst = super::super::linalg::max_abs(&(k(&(&d * Scale(size))) * Scale(1.0 / size) - &whole));
                assert!(worst < 1e-10, "{accuracy:?} {size:e}: {worst:e}");
            }
        }
    }

    /// The fine grids keep their level's error budget per atom, the coarse ones, used
    /// for changes of the density only, stay within a millihartree.
    #[test]
    fn grids_keep_the_error_budget_of_their_level() {
        for name in ["cc-pvdz", "cc-pvtz"] {
            let (mol, basis, d, exact) = case(WATER, name);
            for (accuracy, budget) in [(Accuracy::Chemical, 1e-5), (Accuracy::Screening, 1e-4)] {
                let t = on_grids(&mol, &basis, &specs(accuracy, false), value_cutoff(accuracy));
                let e = [0, 1].map(|g| error(&exchange(&t, &t.grids[g], &d, threshold(accuracy)), &exact, &d) / 3.0);
                assert!(e[1].abs() < budget, "{name} {accuracy:?}: {e:?}");
                assert!(e[0].abs() < 1e-3, "{name} {accuracy:?}: {e:?}");
            }
        }
    }

    /// J equals that of the fitted route, with the integrals kept or computed again.
    #[test]
    fn coulomb_equals_the_fitted_route() {
        let (mol, basis, d, _) = case(WATER, "cc-pvdz");
        let aux = Basis::new(&mol, JKFIT).unwrap();
        let (exact, _) = super::super::jk_df_direct::jk_df_direct(&DfDirect::new(&basis, &aux, 1e-11), &d, 1 << 30);
        for store in [0, 20_000, usize::MAX] {
            let t = DfGrid::new(&mol, &basis, &aux, Accuracy::Chemical, store, false, false).unwrap();
            assert!(super::super::linalg::max_abs(&(coulomb(&t, &d) - &exact)) < 1e-8, "{store}");
        }
    }

    /// Measurements, not a test: times of single builds, against which the estimates are
    /// calibrated. ARGO_SNK_CASES: comma list of basis:input file; ARGO_SNK_K: only K, with its
    /// exchange energy.
    #[test]
    #[ignore]
    fn snk_builds() {
        for case in std::env::var("ARGO_SNK_CASES").unwrap().split(',') {
            let (name, file) = case.split_once(':').unwrap();
            let text = std::fs::read_to_string(file).unwrap();
            let mol = crate::input::with_basis(&text, name).molecule;
            let basis = Basis::new(&mol, name).unwrap();
            let aux = Basis::new(&mol, JKFIT).unwrap();
            // The density of a fitted SCF.
            let d = {
                use crate::planner::{Planner, Steering};
                let edges = crate::edges(crate::input::Theory::HartreeFock);
                let steering = Steering { force: vec!["hf.jk.df".into()], ..Steering::default() };
                let planner =
                    Planner::new(&edges, Accuracy::Screening, 40_000_000_000, &steering).unwrap().with_cores(6);
                let request = crate::input::with_basis(&text, name);
                let given = request.given().unwrap();
                let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
                let plan = planner.solve(&shapes, &[Kind::Scf]).unwrap();
                let Value::Scf(r) = planner.execute(&plan, given).unwrap().remove(0).1 else { panic!() };
                r.densities().remove(0)
            };
            let timed = |f: &mut dyn FnMut()| {
                let start = std::time::Instant::now();
                f();
                start.elapsed().as_secs_f64()
            };
            let mut t = None;
            let setup =
                timed(&mut || t = Some(DfGrid::new(&mol, &basis, &aux, Accuracy::Chemical, 0, true, false).unwrap()));
            let t = t.unwrap();
            let mut e = [0.0; 2];
            let k = [0, 1].map(|g| {
                timed(&mut || {
                    let k = exchange(&t.k, &t.k.grids[g], &d, threshold(Accuracy::Chemical));
                    e[g] = 0.25 * super::super::linalg::dot(&k, &d);
                })
            });
            if std::env::var("ARGO_SNK_K").is_ok() {
                println!(
                    "K {name} {} atoms {} n {} work {:.4e} points {} {} | setup {setup:.3} K {:.3} {:.3} energies {:.9} {:.9}",
                    file.split('/').rev().nth(1).unwrap(),
                    mol.natm(),
                    basis.nbf,
                    basis.screened_pair_work(),
                    t.k.points()[0],
                    t.k.points()[1],
                    k[0],
                    k[1],
                    e[0],
                    e[1]
                );
                continue;
            }
            let j = timed(&mut || drop(coulomb(&t, &d)));
            drop(t);
            let mut t = None;
            let kept = timed(&mut || {
                t = Some(DfGrid::new(&mol, &basis, &aux, Accuracy::Chemical, 2_500_000_000, true, false).unwrap())
            }) - setup;
            let t = t.unwrap();
            let j2 = timed(&mut || drop(coulomb(&t, &d)));
            println!(
                "BUILD {name} {} atoms {} n {} naux {} work {:.3e} auxwork {:.3e} pairs {:.3e} points {} {} | setup {setup:.3} K {:.3} {:.3} J direct {j:.3} | keep {:.3e} in {kept:.3} J {j2:.3}",
                file.split('/').rev().nth(1).unwrap(),
                mol.natm(),
                basis.nbf,
                aux.nbf,
                basis.screened_pair_work(),
                aux.work(),
                basis.screened_pair_functions(),
                t.k.grids[0].grid.points,
                t.k.grids[1].grid.points,
                k[0],
                k[1],
                t.stored_values() as f64
            );
        }
    }

    /// Measurements, not a test: whole SCFs of an input file with each J/K route forced
    /// (ARGO_SNK_ROUTES, default all), estimated against measured time; ARGO_SNK_ACCURACY.
    #[test]
    #[ignore]
    fn snk_scf() {
        use crate::planner::{Planner, Steering};
        let var = |name: &str, default: &str| std::env::var(name).unwrap_or(default.into());
        let text = std::fs::read_to_string(var("ARGO_SNK_CASE", "")).unwrap();
        let basis = var("ARGO_SNK_BASIS", "cc-pvdz");
        let accuracy = match var("ARGO_SNK_ACCURACY", "chemical").as_str() {
            "screening" => Accuracy::Screening,
            "spectroscopic" => Accuracy::Spectroscopic,
            _ => Accuracy::Chemical,
        };
        let request = crate::input::with_basis(&text, &basis);
        let edges = crate::edges(crate::input::Theory::HartreeFock);
        for route in var("ARGO_SNK_ROUTES", "hf.jk.snk,hf.jk.df,hf.jk.df.direct,hf.jk.direct").split(',') {
            // The other SCFs, which could run the route inside.
            let forbid = edges.iter().filter(|e| e.output() == Kind::Scf && e.id() != "hf.scf");
            let forbid = forbid.filter(|e| e.id() != route).map(|e| e.id().into()).collect();
            let steering = Steering { force: vec![route.into()], forbid };
            let cores = var("ARGO_SNK_CORES", "6").parse().unwrap();
            let planner = Planner::new(&edges, accuracy, 40_000_000_000, &steering).unwrap().with_cores(cores);
            let given = request.given().unwrap();
            let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
            let Ok(plan) = planner.solve(&shapes, &[Kind::Scf]) else {
                println!("RESULT {route}: no plan");
                continue;
            };
            let expected = plan.cost().time_s;
            let steps: Vec<String> = plan.steps.iter().map(|s| format!("{} {:.2}", s.id, s.estimate.time_s)).collect();
            let start = std::time::Instant::now();
            let out = planner.execute(&plan, given).unwrap();
            let Value::Scf(r) = &out[0].1 else { panic!() };
            println!(
                "RESULT {route} {basis}: E {:.8}, {} iterations, {:.2} s, expected {expected:.2} s ({})",
                r.energy,
                r.iterations,
                start.elapsed().as_secs_f64(),
                steps.join(", ")
            );
        }
    }

    /// Measurements, not a test: errors and times over grids and thresholds. ARGO_SNK_CASE is an
    /// input file; `cargo test --release snk_measure -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn snk_measure() {
        let text = std::fs::read_to_string(std::env::var("ARGO_SNK_CASE").unwrap()).unwrap();
        let xyz = text.lines().filter(|l| l.split_whitespace().count() == 4).collect::<Vec<_>>().join("\n");
        for name in std::env::var("ARGO_SNK_BASIS").unwrap().split(',') {
            let (mol, basis, d, exact) = case(&xyz, name);
            let na = mol.natm() as f64;
            println!("{name}: {} functions, {na} atoms", basis.nbf);
            let g = |radial, angular| Spec { radial, angular };
            let grids = [
                g(20, [14, 26, 50, 50, 26]),
                g(25, [14, 26, 50, 50, 26]),
                g(25, [14, 26, 50, 110, 50]),
                g(30, [14, 26, 50, 110, 50]),
                g(30, [26, 50, 110, 194, 110]),
                g(35, [26, 50, 110, 194, 110]),
                g(45, [26, 50, 110, 194, 110]),
                g(45, [26, 110, 194, 302, 194]),
            ];
            for pair in grids.chunks_exact(2) {
                let t = on_grids(&mol, &basis, pair, 1e-10);
                for (g, spec) in t.grids.iter().zip(pair) {
                    let k = exchange(&t, g, &d, 1e-11);
                    println!(
                        "  {:>3} {:?}: {:>6.0} points/atom, {:+.2e} per atom, max {:.1e}",
                        spec.radial,
                        spec.angular,
                        g.grid.points as f64 / na,
                        error(&k, &exact, &d) / na,
                        super::super::linalg::max_abs(&(&k - &exact))
                    );
                }
                if pair[0].radial != 25 {
                    continue;
                }
                let g = &t.grids[1];
                let tight = exchange(&t, g, &d, 1e-11);
                for cutoff in [1e-5, 1e-6, 1e-7, 1e-8] {
                    let c = on_grids(&mol, &basis, pair, cutoff);
                    for thr in [1e-4, 1e-5, 1e-6, 1e-7] {
                        let start = std::time::Instant::now();
                        let k = exchange(&c, &c.grids[1], &d, thr);
                        println!(
                            "    cutoff {cutoff:.0e} threshold {thr:.0e}: {:+.1e} per atom, max {:.1e}, {:.3} s",
                            error(&k, &tight, &d) / na,
                            super::super::linalg::max_abs(&(&k - &tight)),
                            start.elapsed().as_secs_f64()
                        );
                    }
                }
            }
        }
    }
}
