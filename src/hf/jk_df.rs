//! `hf.jk.df`: Coulomb and exchange matrices from density-fitted integrals.
//!
//! J_μν = Σ_P B^P_μν γ_P with γ_P = Σ_λσ B^P_λσ D_λσ. For K the density is factorized,
//! D = L Lᵀ (pivoted Cholesky; its rank is about the number of occupied orbitals), and
//! K = Σ_P (B^P L)(B^P L)ᵀ: two matrix products of n² naux rank operations each.
//!
//! The error of the fit (about 10⁻⁵ hartree per atom in total energies) is acceptable for chemical
//! and screening accuracy, not for spectroscopic.

use faer::linalg::matmul::triangular::{BlockStructure, matmul};
use faer::{Accum, Mat, MatMut, MatRef, Par};

use super::linalg::pivoted_cholesky;
use crate::integrals::eri_df::PIECE_BYTES;
use crate::integrals::{DfTensor, SECONDS_PER_FLOP};
use crate::planner::{Accuracy, Edge, Eri, EriLayout, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

/// Smallest error tolerance at which K is built in single precision (errors about 10⁻⁵;
/// mixed precision as in Vysotskiy, Cederbaum, JCTC 7, 320 (2011)): twice as fast.
pub const SINGLE_TOLERANCE: f64 = 1e-4;

/// Share of every further core a build puts to use: measured 0.8 (decane, cc-pVDZ; benzene,
/// cc-pVTZ) on 4 and 10 cores.
const EFFICIENCY: f64 = 0.8;

pub struct JkDf;

impl Edge for JkDf {
    fn id(&self) -> &'static str {
        "hf.jk.df"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Eri, Kind::Density]
    }

    fn output(&self) -> Kind {
        Kind::Jk
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [Shape::Eri(eri), Shape::Density { nbf, nocc, .. }] = inputs else { return None };
        if eri.layout != EriLayout::Df || ctx.accuracy() == Accuracy::Spectroscopic {
            return None;
        }
        // Rows on disk are read once per build, while the rows before them are worked on.
        let read_s =
            if eri.disk_values > 0 { eri.disk_values as f64 * 8.0 * ctx.disk_speed()?.read_s_per_byte } else { 0.0 };
        let disk_share = eri.disk_values as f64 / (eri.values + eri.disk_values) as f64;
        let wall = |c: usize| {
            let e = cost(*nbf, eri.aux, *nocc, c);
            let t = e.time_s * (1.0 - disk_share) + (e.time_s * disk_share).max(read_s);
            let pieces = if eri.disk_values > 0 { 2 * PIECE_BYTES as u64 } else { 0 };
            Estimate { time_s: t, memory_bytes: e.memory_bytes + pieces, ..e }
        };
        let (cores, _) = crate::par::best_cores(ctx.cores(), |c| wall(c).time_s);
        ctx.use_cores(cores);
        Some((wall(cores), Shape::Jk { nbf: *nbf }))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [Value::Eri(Eri::Df(t)), d] = inputs else { unreachable!() };
        let (j, k) = jk_df(t, d.mat(), ctx.tolerance() >= SINGLE_TOLERANCE)?;
        Ok(Value::Jk { j, k })
    }
}

/// Cost of one J/K build on `cores`: J, and K for a density of rank nocc. Averaged over an SCF
/// from atomic densities, about half of the K builds are in single precision at half the cost.
pub fn cost(nbf: usize, naux: usize, nocc: usize, cores: usize) -> Estimate {
    let (n, na, no) = (nbf as f64, naux as f64, nocc as f64);
    // Per core: a block of X, an auxiliary function's matrix and a share of K.
    let block = (BLOCK as f64).min(n * no * na);
    Estimate {
        disk_bytes: 0,
        time_s: crate::par::wall_time(SECONDS_PER_FLOP * n * n * na * (4.0 + 0.75 * 3.0 * no), cores, EFFICIENCY)
            + (cores - 1) as f64 * crate::par::SECONDS_PER_ACCUMULATED * 3.0 * n * n,
        memory_bytes: ((cores as f64 * (block + 2.0 * n * n) + 3.0 * n * n) * 8.0) as u64,
    }
}

/// J and K for a symmetric positive semidefinite density, K in single precision if `single`: one
/// pass over the fitted integrals (rows on disk are read once).
pub fn jk_df(t: &DfTensor, d: &Mat<f64>, single: bool) -> Result<(Mat<f64>, Mat<f64>), String> {
    if single { jk::<f32>(t, d) } else { jk::<f64>(t, d) }
}

/// Σ a_i b_i over eight independent partial sums (a single running sum is a chain of dependent
/// additions that cannot be vectorized).
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = [0.0; 8];
    let ((ac, ar), (bc, br)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let tail: f64 = ar.iter().zip(br).map(|(x, y)| x * y).sum();
    for (x, y) in ac.iter().zip(bc) {
        for k in 0..8 {
            acc[k] = x[k].mul_add(y[k], acc[k]);
        }
    }
    acc.iter().sum::<f64>() + tail
}

/// Floating-point types the fitted K can be built in.
trait Real: faer::traits::RealField + Copy + Into<f64> {
    fn of(x: f64) -> Self;
}

impl Real for f32 {
    fn of(x: f64) -> f32 {
        x as f32
    }
}

impl Real for f64 {
    fn of(x: f64) -> f64 {
        x
    }
}

/// Elements of the half-transformed block of auxiliary functions K works on (32 MB in double
/// precision).
const BLOCK: usize = 1 << 22;

/// Over blocks of m auxiliary functions, on all cores:
///
/// J in double precision on the packed pairs: γ_P = Σ_c B^P_c D_c w_c (w = 2 off the diagonal),
/// J_c = Σ_P B^P_c γ_P.
///
/// K = Σ_P (B^P L)(B^P L)ᵀ with D = L Lᵀ: X[μ + n p, i] = (B^p L)_μi is the n × (m r) matrix
/// Y[μ, p + m i], and K += Y Yᵀ (lower half, mirrored at the end).
fn jk<T: Real>(t: &DfTensor, d: &Mat<f64>) -> Result<(Mat<f64>, Mat<f64>), String> {
    let (n, na, np) = (t.nbf, t.naux, t.pairs.len());
    let w: Vec<f64> =
        t.pairs.iter().map(|&(mu, nu)| if mu == nu { 1.0 } else { 2.0 } * d[(mu as usize, nu as usize)]).collect();
    let l = pivoted_cholesky(d);
    let r = l.ncols();
    // Functions in the tensor's band order (`o`): S's nonzero columns for a block of rows are
    // in a band, and X_p = S L is formed a block of rows at a time over that band only.
    let o = &t.order;
    let mut lp = Mat::<T>::zeros(n, r);
    for nu in 0..n {
        for k in 0..r {
            lp[(o[nu] as usize, k)] = T::of(l[(nu, k)]);
        }
    }
    // Blocks of m auxiliary functions; on several cores at least four blocks per core, so that
    // cores finishing early can take over work.
    let cores = crate::par::cores();
    let mut m = (BLOCK / (n * r.max(1))).clamp(1, na.max(1));
    if cores > 1 {
        m = m.min(na.div_ceil(4 * cores));
    }
    // Per core: X, one auxiliary function at a time as a dense n × n matrix S (its zeros are never
    // written), its share of K and of J.
    let zero = || (vec![T::of(0.0); n * m * r], vec![T::of(0.0); n * n], Mat::<T>::zeros(n, n), vec![0.0; np]);
    let (_, _, kt, jc) = t.for_row_blocks(
        m,
        zero,
        |(x, slice, kt, jc), _, rows| {
            let mm = rows.len() / np.max(1);
            for p in 0..mm {
                let row = &rows[np * p..][..np];
                let gamma = dot(row, &w);
                for (o, &x) in jc.iter_mut().zip(row) {
                    *o = gamma.mul_add(x, *o);
                }
                // X_p = S L goes to the rows μ + n p of X.
                for (&v, &(lower, upper)) in row.iter().zip(&t.slots) {
                    slice[lower as usize] = T::of(v);
                    slice[upper as usize] = T::of(v);
                }
                let s = MatRef::from_column_major_slice(slice, n, n);
                let len = n * mm * (r.max(1) - 1) + n;
                let mut xp = MatMut::from_column_major_slice_with_stride_mut(&mut x[n * p..][..len], n, r, n * mm);
                for &(r0, r1, lo, hi) in &t.blocks {
                    faer::linalg::matmul::matmul(
                        xp.as_mut().subrows_mut(r0, r1 - r0),
                        Accum::Replace,
                        s.submatrix(r0, lo, r1 - r0, hi - lo),
                        lp.subrows(lo, hi - lo),
                        T::of(1.0),
                        Par::Seq,
                    );
                }
            }
            if r == 0 {
                return;
            }
            let y = MatRef::from_column_major_slice(&x[..n * mm * r], n, mm * r);
            matmul(
                kt.as_mut(),
                BlockStructure::TriangularLower,
                Accum::Add,
                y,
                BlockStructure::Rectangular,
                y.transpose(),
                BlockStructure::Rectangular,
                T::of(1.0),
                Par::Seq,
            );
        },
        |(_, _, a, ja), (_, _, b, jb)| {
            for c in 0..n {
                for (x, &y) in a.col_as_slice_mut(c)[c..].iter_mut().zip(&b.col_as_slice(c)[c..]) {
                    *x += y;
                }
            }
            crate::par::add_into(ja, &jb);
        },
    )?;
    let mut j = Mat::zeros(n, n);
    for (&v, &(mu, nu)) in jc.iter().zip(&t.pairs) {
        j[(mu as usize, nu as usize)] = v;
        j[(nu as usize, mu as usize)] = v;
    }
    let k = Mat::from_fn(n, n, |a, c| {
        let (a, c) = (o[a] as usize, o[c] as usize);
        kt[(a.max(c), a.min(c))].into()
    });
    Ok((j, k))
}

/// The two-electron response v[U] = Cᵀ (2J − K)[D¹] C_o of orbital responses U (nmo × nocc each),
/// D¹ = X C_oᵀ + C_o Xᵀ with X = C U, from one pass over the fitted integrals (rows on disk are
/// read once). Per auxiliary function, with Z = B^P X (n × nocc for every U at once),
/// M = Cᵀ B^P C_o and O = C_oᵀ B^P C_o:
///
/// v += 2 γ M − (Cᵀ Z) O − M (C_oᵀ Z)ᵀ, γ = 2 tr(C_oᵀ Z),
///
/// so a core accumulates only nmo × nocc per U, and no n × n matrix besides B^P is formed.
pub fn response_df(t: &DfTensor, c: &Mat<f64>, nocc: usize, us: &[Mat<f64>]) -> Result<Vec<Mat<f64>>, String> {
    let (n, np, nmo, nd) = (t.nbf, t.pairs.len(), c.ncols(), us.len());
    let o = &t.order;
    // C and X = C U over functions in the tensor's band order; X of all U side by side.
    let cp = Mat::from_fn(n, nmo, |_, _| 0.0);
    let mut cp = cp;
    for mu in 0..n {
        for p in 0..nmo {
            cp[(o[mu] as usize, p)] = c[(mu, p)];
        }
    }
    let mut xp = Mat::<f64>::zeros(n, nd * nocc);
    for (k, u) in us.iter().enumerate() {
        faer::linalg::matmul::matmul(
            xp.as_mut().subcols_mut(k * nocc, nocc),
            Accum::Replace,
            &cp,
            u,
            1.0,
            Par::Seq,
        );
    }
    let cop = cp.subcols(0, nocc);
    let w = nd * nocc;
    // Per core: v of every U, B^P as a dense matrix, Z, Cᵀ Z, B^P C_o, M and O.
    let zero = || {
        (
            Mat::<f64>::zeros(nmo, w),
            vec![0.0; n * n],
            Mat::<f64>::zeros(n, w + nocc),
            Mat::<f64>::zeros(nmo, w + nocc),
        )
    };
    let gemm = |dst: MatMut<f64>, acc: Accum, a: MatRef<f64>, b: MatRef<f64>, alpha: f64| {
        faer::linalg::matmul::matmul(dst, acc, a, b, alpha, Par::Seq)
    };
    let (v, _, _, _) = t.for_row_blocks(
        1,
        zero,
        |(v, slice, z, cz), _, rows| {
            for row in rows.chunks_exact(np) {
                for (&b, &(lower, upper)) in row.iter().zip(&t.slots) {
                    slice[lower as usize] = b;
                    slice[upper as usize] = b;
                }
                let s = MatRef::from_column_major_slice(slice, n, n);
                // [Z | B^P C_o] = B^P [X | C_o], over the band of each block of rows.
                for &(r0, r1, lo, hi) in &t.blocks {
                    let sb = s.submatrix(r0, lo, r1 - r0, hi - lo);
                    gemm(z.as_mut().submatrix_mut(r0, 0, r1 - r0, w), Accum::Replace, sb, xp.subrows(lo, hi - lo), 1.0);
                    gemm(z.as_mut().submatrix_mut(r0, w, r1 - r0, nocc), Accum::Replace, sb, cop.subrows(lo, hi - lo), 1.0);
                }
                // [Cᵀ Z | M].
                gemm(cz.as_mut(), Accum::Replace, cp.transpose(), z.as_ref(), 1.0);
                let m = cz.subcols(w, nocc);
                let oo = m.subrows(0, nocc);
                for k in 0..nd {
                    let czk = cz.subcols(k * nocc, nocc);
                    let gamma = 2.0 * (0..nocc).map(|i| czk[(i, i)]).sum::<f64>();
                    let mut vk = v.as_mut().subcols_mut(k * nocc, nocc);
                    for i in 0..nocc {
                        for p in 0..nmo {
                            vk[(p, i)] += 2.0 * gamma * m[(p, i)];
                        }
                    }
                    gemm(vk.as_mut(), Accum::Add, czk, oo, -1.0);
                    gemm(vk.as_mut(), Accum::Add, m, czk.subrows(0, nocc).transpose(), -1.0);
                }
            }
        },
        |a, b| a.0 += &b.0,
    )?;
    Ok((0..nd).map(|k| v.subcols(k * nocc, nocc).to_owned()).collect())
}
