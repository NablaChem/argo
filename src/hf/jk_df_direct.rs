//! `hf.jk.df.direct`: fitted J and K with the three-index integrals computed again by every
//! build, for fitted integrals that do not fit in memory where reading them from disk would be
//! slower (or there is no disk).
//!
//! With T_P = (P|μν), V = L Lᵀ and D = C Cᵀ (pivoted Cholesky, rank r ≈ nocc), the fitted
//! J and K need only T, never B = L⁻¹ T: d_P = ⟨T_P, D⟩, J = Σ_P T_P (V⁻¹ d)_P, and
//! K = Σ_P X_P X_Pᵀ with X = L⁻¹ X̃ over the auxiliary index, X̃_P = T_P C. One pass over T
//! gives d and X̃ (naux · n · r values), a second J. When X̃ does not fit, C is taken a block of
//! columns at a time, a pass each (K is a sum over the columns of C).

use crate::papers::{Paper, used};
use faer::linalg::matmul::matmul;
use faer::linalg::triangular_solve::solve_lower_triangular_in_place;
use faer::{Accum, Mat, MatMut, MatRef, Par};

use super::linalg::pivoted_cholesky;
use crate::integrals::{DfDirect, EriWork, SECONDS_PER_FLOP, SECONDS_PER_WORK3};
use crate::planner::{Accuracy, Antisymmetric, Edge, Eri, EriLayout, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

/// Share of every further core a build puts to use. This and the next two: measured on a Ryzen 5
/// 3600 (water to tetraglycine, 1 to 10 threads).
const EFFICIENCY: f64 = 0.68;

/// Time of a pass over the integrals against that of `ints.eri.df`, and of an operation against
/// that of a large matrix product.
const PASS: f64 = 0.7;
const OPERATION: f64 = 2.0;

/// Columns of C per pass: X̃ in at most half of `memory`.
fn columns(naux: usize, n: usize, r: usize, memory: u64) -> usize {
    ((memory / 2) / (naux * n * 8).max(1) as u64).clamp(1, r.max(1) as u64) as usize
}

pub struct JkDfDirect;

impl Edge for JkDfDirect {
    fn id(&self) -> &'static str {
        "hf.jk.df.direct"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Eri, Kind::Density]
    }

    fn output(&self) -> Kind {
        Kind::Jk
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [Shape::Eri(eri), Shape::Density { nbf, nocc, rank, scf_iterations }] = inputs else { return None };
        if eri.layout != EriLayout::DfDirect || ctx.accuracy() == Accuracy::Spectroscopic {
            return None;
        }
        let (n, na) = (*nbf as f64, eri.aux as f64);
        // The first density of an SCF may have a higher rank than the others: it needs the most memory,
        // and more passes and operations.
        let first = 1.0 / (*scf_iterations).max(1) as f64;
        let average = |f: &dyn Fn(usize) -> f64| f(*nocc) + (f(*rank) - f(*nocc)) * first;
        let cols = columns(eri.aux, *nbf, *rank.max(nocc), ctx.memory_bytes());
        let passes = average(&|r| r.div_ceil(cols) as f64) + 1.0;
        let r = average(&|r| r as f64);
        let ints = PASS * SECONDS_PER_WORK3 * eri.screened_pair_work * eri.aux_work;
        // X̃, its fit, K, J and d.
        let flops = 2.0 * n * n * r * na + na * na * n * r + 2.0 * n * n * na * r + 4.0 * n * n * na;
        let serial = passes * ints + OPERATION * SECONDS_PER_FLOP * flops;
        let cores = ctx.cores();
        let cost = Estimate {
            time_s: crate::par::wall_time(serial, cores, EFFICIENCY),
            memory_bytes: ((na * n * cols as f64 + cores as f64 * 12.0 * n * n + 3.0 * n * n) * 8.0) as u64,
            disk_bytes: 0,
        };
        Some((cost, Shape::Jk { nbf: *nbf }))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [Value::Eri(Eri::DfDirect(t)), d] = inputs else { unreachable!() };
        let (j, k) = match d {
            Value::Antisymmetric(a) => {
                (Mat::zeros(t.basis.nbf, t.basis.nbf), k_antisymmetric(t, a, ctx.memory_bytes()))
            }
            d => jk_df_direct(t, d.mat(), ctx.memory_bytes()),
        };
        Ok(Value::Jk { j, k })
    }
}

/// J and K for a symmetric positive semidefinite density, X̃ in at most half of `memory`.
pub fn jk_df_direct(t: &DfDirect, d: &Mat<f64>, memory: u64) -> (Mat<f64>, Mat<f64>) {
    used(&[Paper::Weigend2002]);
    let (n, na) = (t.basis.nbf, t.naux);
    let par = faer::get_global_parallelism();
    let c = pivoted_cholesky(d);
    let r = c.ncols();
    let cols = columns(na, n, r, memory);
    let nshell = t.ap.len();
    let mut dvec = vec![0.0; na];
    let mut k = Mat::<f64>::zeros(n, n);
    // Passes over T for blocks of columns of C (one pass for d alone if D is zero).
    for c0 in (0..r.max(1)).step_by(cols) {
        let rk = cols.min(r.saturating_sub(c0));
        let first = c0 == 0;
        let mut xt = vec![0.0; na * n * rk];
        {
            let (ox, od) = (crate::par::Disjoint::new(&mut xt), crate::par::Disjoint::new(&mut dvec));
            crate::par::for_each_with(
                nshell,
                || (EriWork::default(), Vec::new()),
                |(w, block), p| {
                    let ms = t.ao_blocks(p, w, block);
                    for (f, m) in ms.iter().enumerate() {
                        let pf = t.astart[p] + f;
                        if first {
                            let s: f64 = (0..n).map(|b| (0..n).map(|a| m[(a, b)] * d[(a, b)]).sum::<f64>()).sum();
                            // SAFETY: element pf is this item's alone.
                            unsafe { od.write(pf, s) };
                        }
                        if rk > 0 {
                            // SAFETY: the block of auxiliary function pf is this item's alone.
                            let x = unsafe { ox.slice(pf * n * rk, n * rk) };
                            let x = MatMut::from_column_major_slice_mut(x, n, rk);
                            matmul(x, Accum::Replace, m, c.subcols(c0, rk), 1.0, Par::Seq);
                        }
                    }
                },
            );
        }
        if rk == 0 {
            continue;
        }
        // X = L⁻¹ X̃ over the auxiliary index (rows P of the naux × n·rk matrix), then
        // K += Σ_P X_P X_Pᵀ: the X_P side by side are an n × naux·rk matrix.
        solve_lower_triangular_in_place(t.l.as_ref(), MatMut::from_row_major_slice_mut(&mut xt, na, n * rk), par);
        let y = MatRef::from_column_major_slice(&xt, n, na * rk);
        matmul(k.as_mut(), Accum::Add, y, y.transpose(), 1.0, par);
    }
    // c = V⁻¹ d; J = Σ_P c_P T_P.
    let mut cv = Mat::from_fn(na, 1, |p, _| dvec[p]);
    t.solve_metric(cv.as_mut());
    let (j, _, _) = crate::par::accumulate(
        nshell,
        || (Mat::<f64>::zeros(n, n), EriWork::default(), Vec::new()),
        |(j, w, block), p| {
            for (f, m) in t.ao_blocks(p, w, block).iter().enumerate() {
                let cp = cv[(t.astart[p] + f, 0)];
                *j += m * faer::Scale(cp);
            }
        },
        |a, b| a.0 += &b.0,
    );
    (j, k)
}

/// K of U Wᵀ − W Uᵀ: Z − Zᵀ with Z = Σ_P X_P Y_Pᵀ, X = L⁻¹ T U and Y = L⁻¹ T W, both in at most half of `memory`.
fn k_antisymmetric(t: &DfDirect, a: &Antisymmetric, memory: u64) -> Mat<f64> {
    used(&[Paper::Weigend2002]);
    let (n, na, r) = (t.basis.nbf, t.naux, a.u.ncols());
    let par = faer::get_global_parallelism();
    let cols = columns(na, n, 2 * r, memory).div_ceil(2);
    let mut z = Mat::<f64>::zeros(n, n);
    for c0 in (0..r).step_by(cols) {
        let rk = cols.min(r - c0);
        // U and W side by side: X_P, then Y_P.
        let both = Mat::from_fn(n, 2 * rk, |i, k| if k < rk { a.u[(i, c0 + k)] } else { a.w[(i, c0 + k - rk)] });
        let mut xt = vec![0.0; na * n * 2 * rk];
        {
            let ox = crate::par::Disjoint::new(&mut xt);
            crate::par::for_each_with(
                t.ap.len(),
                || (EriWork::default(), Vec::new()),
                |(w, block), p| {
                    for (f, m) in t.ao_blocks(p, w, block).iter().enumerate() {
                        // SAFETY: the block of this auxiliary function is this item's alone.
                        let x = unsafe { ox.slice((t.astart[p] + f) * n * 2 * rk, n * 2 * rk) };
                        let x = MatMut::from_column_major_slice_mut(x, n, 2 * rk);
                        matmul(x, Accum::Replace, m, &both, 1.0, Par::Seq);
                    }
                },
            );
        }
        let all = MatMut::from_row_major_slice_mut(&mut xt, na, n * 2 * rk);
        solve_lower_triangular_in_place(t.l.as_ref(), all, par);
        // Z in blocks of auxiliary functions, on all cores.
        let block = |xt: &[f64], p: usize| {
            let xy = MatRef::from_column_major_slice(&xt[p * n * 2 * rk..][..n * 2 * rk], n, 2 * rk);
            (xy.subcols(0, rk).to_owned(), xy.subcols(rk, rk).to_owned())
        };
        z += crate::par::accumulate(
            na,
            || Mat::<f64>::zeros(n, n),
            |z, p| {
                let (x, y) = block(&xt, p);
                matmul(z.as_mut(), Accum::Add, &x, y.transpose(), 1.0, Par::Seq);
            },
            |a, b| *a += &b,
        );
    }
    &z - z.transpose()
}
