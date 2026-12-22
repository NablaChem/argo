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

/// Share of every further core a build puts to use: measured on 6 and 10
/// threads of a Ryzen 5 3600.
const EFFICIENCY: f64 = 0.6;

/// Time of J and of handling an auxiliary function's matrix, in operations per element of it.
const OPERATIONS_PER_ELEMENT: f64 = 55.0;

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
    // Per core: a block of X (as `jk` sizes it), an auxiliary function's matrix and a share of K.
    let share = if cores > 1 { naux.div_ceil(4 * cores) as f64 } else { na };
    let block = (BLOCK as f64).max(n * no).min(n * no * share);
    Estimate {
        disk_bytes: 0,
        time_s: crate::par::wall_time(
            SECONDS_PER_FLOP * n * n * na * (OPERATIONS_PER_ELEMENT + 0.75 * 3.0 * no),
            cores,
            EFFICIENCY,
        ) + (cores - 1) as f64 * crate::par::SECONDS_PER_ACCUMULATED * 3.0 * n * n,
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
trait Real: faer::traits::RealField + Copy + Into<f64> + std::ops::Add<Output = Self> {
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
        faer::linalg::matmul::matmul(xp.as_mut().subcols_mut(k * nocc, nocc), Accum::Replace, &cp, u, 1.0, Par::Seq);
    }
    let cop = cp.subcols(0, nocc);
    let w = nd * nocc;
    // Per core: v of every U, B^P as a dense matrix, Z, Cᵀ Z, B^P C_o, M and O.
    let zero = || {
        (Mat::<f64>::zeros(nmo, w), vec![0.0; n * n], Mat::<f64>::zeros(n, w + nocc), Mat::<f64>::zeros(nmo, w + nocc))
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
                    gemm(
                        z.as_mut().submatrix_mut(r0, w, r1 - r0, nocc),
                        Accum::Replace,
                        sb,
                        cop.subrows(lo, hi - lo),
                        1.0,
                    );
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

/// Open shells: the two-electron responses v_c = C_sᵀ (J[D¹_α + D¹_β] − K[D¹_c]) C_s,o of both
/// spins c, as [`response_df`] does for a closed shell. Spin c has the orbitals of its set and
/// its occupied count in `cs`. Each response gives the occupied columns of U per spin
/// (nmo × n_c), and D¹_c = X C_oᵀ + C_o Xᵀ with X = C_s U_c. Per auxiliary function, with
/// Z_c = B^P X_c, M_c = C_sᵀ B^P C_o and O_c = C_oᵀ B^P C_o:
///
/// v_c += γ M_c − (C_sᵀ Z_c) O_c − M_c (C_oᵀ Z_c)ᵀ, γ = Σ_c 2 tr(C_oᵀ Z_c).
pub fn response_df_open(
    t: &DfTensor,
    cs: [(&Mat<f64>, usize); 2],
    us: &[[Mat<f64>; 2]],
) -> Result<Vec<[Mat<f64>; 2]>, String> {
    Ok(open_responses::<f64>(t, &cs, us, None)?.into_iter().map(|v| v.try_into().expect("two spins")).collect())
}

/// The blocks M_c of every auxiliary function P (see [`response_df_open`]) of each spin in `cs`
/// (one for a closed shell), each in one vector of naux matrices nmo × n_c, for responses of the
/// same orbitals again and again ([`response_df_kept`]): a pass then multiplies B^P by the
/// responses only, not by C_o too.
pub fn occupied_blocks(t: &DfTensor, cs: &[(&Mat<f64>, usize)]) -> Result<Vec<Vec<f64>>, String> {
    let out: Vec<_> = cs.iter().map(|&(c, no)| std::sync::Mutex::new(vec![0.0; t.naux * c.ncols() * no])).collect();
    open_responses::<f64>(t, cs, &[], Some(Blocks::Make(&out)))?;
    Ok(out.into_iter().map(|m| m.into_inner().expect("no panics")).collect())
}

/// [`response_df_open`] with the blocks of [`occupied_blocks`]. A closed shell (one spin in `cs`,
/// its columns of U first in each response) has the response of both spins alike. `single`: in
/// single precision (errors about 10⁻⁶ of the response, twice as fast; for iterative solvers whose
/// residuals are far larger, as the stability analysis's 10⁻⁴).
pub fn response_df_kept(
    t: &DfTensor,
    cs: &[(&Mat<f64>, usize)],
    blocks: &[Vec<f64>],
    us: &[[Mat<f64>; 2]],
    single: bool,
) -> Result<Vec<[Mat<f64>; 2]>, String> {
    let v = if single {
        open_responses::<f32>(t, cs, us, Some(Blocks::Kept(blocks)))?
    } else {
        open_responses::<f64>(t, cs, us, Some(Blocks::Kept(blocks)))?
    };
    Ok(v.into_iter()
        .map(|mut v| {
            let a = v.remove(0);
            let b = v.pop().unwrap_or_else(|| a.clone());
            [a, b]
        })
        .collect())
}

/// The blocks M_c of a pass: made by it, or kept from an earlier one.
#[derive(Clone, Copy)]
enum Blocks<'a> {
    Make(&'a [std::sync::Mutex<Vec<f64>>]),
    Kept(&'a [Vec<f64>]),
}

/// `m` in precision T.
fn cast<T: Real>(m: MatRef<f64>) -> Mat<T> {
    Mat::from_fn(m.nrows(), m.ncols(), |i, j| T::of(m[(i, j)]))
}

/// The responses of [`response_df_open`] for the spins in `cs`: both, or one of a closed shell
/// (whose Coulomb part is that of both spins), computed in precision T.
fn open_responses<T: Real>(
    t: &DfTensor,
    cs: &[(&Mat<f64>, usize)],
    us: &[[Mat<f64>; 2]],
    blocks: Option<Blocks>,
) -> Result<Vec<Vec<Mat<f64>>>, String> {
    let (n, np, nd) = (t.nbf, t.pairs.len(), us.len());
    let o = &t.order;
    let kept = matches!(blocks, Some(Blocks::Kept(_)));
    // Coulomb: 2 tr(C_oᵀ Z_c) per spin, twice that for one spin standing for both.
    let weight = T::of(4.0 / cs.len() as f64);
    // Per spin: C in the tensor's band order, X of all responses side by side, then C_o (unless
    // its blocks are kept).
    let spins: Vec<(Mat<T>, Mat<T>, usize)> = (0..cs.len())
        .map(|c| {
            let (cmat, no) = cs[c];
            let nmo = cmat.ncols();
            let mut cp = Mat::<f64>::zeros(n, nmo);
            for mu in 0..n {
                for p in 0..nmo {
                    cp[(o[mu] as usize, p)] = cmat[(mu, p)];
                }
            }
            let mut xp = Mat::<f64>::zeros(n, nd * no + if kept { 0 } else { no });
            for (k, u) in us.iter().enumerate() {
                faer::linalg::matmul::matmul(
                    xp.as_mut().subcols_mut(k * no, no),
                    Accum::Replace,
                    &cp,
                    &u[c],
                    1.0,
                    Par::Seq,
                );
            }
            if !kept {
                xp.as_mut().subcols_mut(nd * no, no).copy_from(cp.subcols(0, no));
            }
            (cast(cp.as_ref()), cast(xp.as_ref()), no)
        })
        .collect();
    let gemm = |dst: MatMut<T>, acc: Accum, a: MatRef<T>, b: MatRef<T>, alpha: T| {
        faer::linalg::matmul::matmul(dst, acc, a, b, alpha, Par::Seq)
    };
    let one = T::of(1.0);
    // Per core: v of every response and spin, B^P as a dense matrix, per spin Z and Cᵀ Z, and the
    // kept block M of the current auxiliary function in precision T.
    let zero = || {
        let per_spin = |(cp, xp, no): &(Mat<T>, Mat<T>, usize)| {
            (
                Mat::<T>::zeros(cp.ncols(), nd * no),
                Mat::<T>::zeros(n, xp.ncols()),
                Mat::<T>::zeros(cp.ncols(), xp.ncols()),
                Mat::<T>::zeros(cp.ncols(), *no),
            )
        };
        (vec![T::of(0.0); n * n], spins.iter().map(per_spin).collect::<Vec<_>>())
    };
    let (_, acc) = t.for_row_blocks(
        1,
        zero,
        |(slice, acc), p0, rows| {
            for (pp, row) in rows.chunks_exact(np).enumerate() {
                let aux = p0 + pp;
                for (&b, &(lower, upper)) in row.iter().zip(&t.slots) {
                    slice[lower as usize] = T::of(b);
                    slice[upper as usize] = T::of(b);
                }
                let s = MatRef::from_column_major_slice(slice, n, n);
                let mut gamma = vec![T::of(0.0); nd];
                for ((cp, xp, no), (_, z, cz, _)) in spins.iter().zip(acc.iter_mut()) {
                    // [Z | B^P C_o] = B^P [X | C_o] over the band of each block of rows, then Cᵀ.
                    for &(r0, r1, lo, hi) in &t.blocks {
                        let sb = s.submatrix(r0, lo, r1 - r0, hi - lo);
                        gemm(z.as_mut().subrows_mut(r0, r1 - r0), Accum::Replace, sb, xp.subrows(lo, hi - lo), one);
                    }
                    gemm(cz.as_mut(), Accum::Replace, cp.transpose(), z.as_ref(), one);
                    for (k, g) in gamma.iter_mut().enumerate() {
                        let mut tr = T::of(0.0);
                        for i in 0..*no {
                            tr = tr + cz[(i, k * no + i)];
                        }
                        *g = *g + weight * tr;
                    }
                }
                for (c, ((cp, _, no), (v, _, cz, mk))) in spins.iter().zip(acc.iter_mut()).enumerate() {
                    let (no, nmo) = (*no, cp.ncols());
                    let m = match blocks {
                        Some(Blocks::Kept(b)) => {
                            let kb = &b[c][aux * nmo * no..][..nmo * no];
                            for i in 0..no {
                                for p in 0..nmo {
                                    mk[(p, i)] = T::of(kb[i * nmo + p]);
                                }
                            }
                            mk.as_ref()
                        }
                        _ => cz.subcols(nd * no, no),
                    };
                    if let Some(Blocks::Make(b)) = blocks {
                        let mut b = b[c].lock().expect("no panics");
                        let mut dst =
                            MatMut::from_column_major_slice_mut(&mut b[aux * nmo * no..][..nmo * no], nmo, no);
                        for i in 0..no {
                            for p in 0..nmo {
                                dst[(p, i)] = m[(p, i)].into();
                            }
                        }
                    }
                    let oo = m.subrows(0, no);
                    for (k, &g) in gamma.iter().enumerate() {
                        let czk = cz.subcols(k * no, no);
                        let mut vk = v.as_mut().subcols_mut(k * no, no);
                        for i in 0..no {
                            for p in 0..m.nrows() {
                                vk[(p, i)] = g.mul_add(m[(p, i)], vk[(p, i)]);
                            }
                        }
                        gemm(vk.as_mut(), Accum::Add, czk, oo, T::of(-1.0));
                        gemm(vk.as_mut(), Accum::Add, m, czk.subrows(0, no).transpose(), T::of(-1.0));
                    }
                }
            }
        },
        |a, b| {
            for (x, y) in a.1.iter_mut().zip(&b.1) {
                x.0 += &y.0;
            }
        },
    )?;
    Ok((0..nd)
        .map(|k| {
            (0..spins.len())
                .map(|c| {
                    let no = spins[c].2;
                    let vk = acc[c].0.subcols(k * no, no);
                    Mat::from_fn(vk.nrows(), no, |p, i| vk[(p, i)].into())
                })
                .collect()
        })
        .collect())
}

/// The fitted integrals in the orbitals of each spin, C_sᵀ B^P C_s (nmo × nmo per auxiliary
/// function, single precision), kept for the many orbital Hessian products of a stability
/// analysis. Where the occupied rows of every U are zero (UHF and closed shells: rotations between
/// occupied and empty orbitals only), the response of [`response_df_open`] needs per auxiliary
/// function only Cᵀ Z = (Cᵀ B^P C_v) U_v, one product of nmo · n_v · n_o per U, in place of
/// B^P X (n² n_o) and Cᵀ (B^P X) (n · nmo · n_o) in the atomic basis; M is the block of its
/// occupied columns.
pub struct MoTensor {
    naux: usize,
    /// Per spin: the values (nmo × nmo per auxiliary function, column-major), nmo and n_o.
    spins: Vec<(Vec<f32>, usize, usize)>,
}

/// Bytes of the [`MoTensor`] of `spins` spins.
pub fn mo_bytes(nmo: usize, naux: usize, spins: usize) -> u64 {
    (spins * naux * nmo * nmo * 4) as u64
}

/// Whether a [`MoTensor`] pays for `products` orbital Hessian products: making it costs about
/// 4 n³ per auxiliary function and spin (B^P C, then Cᵀ (B^P C)), and it saves about
/// 2 n² n_o per product (see [`MoTensor`], with nmo ≈ n and the band of B^P ignored).
pub fn mo_pays(nbf: usize, nocc: usize, products: usize) -> bool {
    4 * nbf < 2 * products * nocc
}

/// The [`MoTensor`] of the spins in `cs` (one for a closed shell), from one pass over B.
pub fn mo_tensor(t: &DfTensor, cs: &[(&Mat<f64>, usize)]) -> Result<MoTensor, String> {
    let n = t.nbf;
    let o = &t.order;
    // C per spin over functions in the tensor's band order.
    let cps: Vec<Mat<f32>> = cs
        .iter()
        .map(|&(c, _)| {
            let mut cp = Mat::<f32>::zeros(n, c.ncols());
            for mu in 0..n {
                for p in 0..c.ncols() {
                    cp[(o[mu] as usize, p)] = c[(mu, p)] as f32;
                }
            }
            cp
        })
        .collect();
    let out: Vec<std::sync::Mutex<Vec<f32>>> =
        cs.iter().map(|&(c, _)| std::sync::Mutex::new(vec![0.0f32; t.naux * c.ncols() * c.ncols()])).collect();
    let np = t.pairs.len();
    // Per core: B^P as a dense matrix, and per spin B^P C and Cᵀ B^P C.
    let zero = || {
        (
            vec![0.0f32; n * n],
            cps.iter()
                .map(|cp| (Mat::<f32>::zeros(n, cp.ncols()), Mat::<f32>::zeros(cp.ncols(), cp.ncols())))
                .collect::<Vec<_>>(),
        )
    };
    t.for_row_blocks(
        1,
        zero,
        |(slice, work), p0, rows| {
            for (pp, row) in rows.chunks_exact(np).enumerate() {
                for (&b, &(lower, upper)) in row.iter().zip(&t.slots) {
                    slice[lower as usize] = b as f32;
                    slice[upper as usize] = b as f32;
                }
                let s = MatRef::from_column_major_slice(slice, n, n);
                for (c, (cp, (bc, mo))) in cps.iter().zip(work.iter_mut()).enumerate() {
                    for &(r0, r1, lo, hi) in &t.blocks {
                        faer::linalg::matmul::matmul(
                            bc.as_mut().subrows_mut(r0, r1 - r0),
                            Accum::Replace,
                            s.submatrix(r0, lo, r1 - r0, hi - lo),
                            cp.subrows(lo, hi - lo),
                            1.0f32,
                            Par::Seq,
                        );
                    }
                    faer::linalg::matmul::matmul(
                        mo.as_mut(),
                        Accum::Replace,
                        cp.transpose(),
                        bc.as_ref(),
                        1.0f32,
                        Par::Seq,
                    );
                    let nmo = cp.ncols();
                    let mut dst = out[c].lock().expect("no panics");
                    let dst = &mut dst[(p0 + pp) * nmo * nmo..][..nmo * nmo];
                    for q in 0..nmo {
                        dst[q * nmo..][..nmo].copy_from_slice(mo.col_as_slice(q));
                    }
                }
            }
        },
        |_, _| {},
    )?;
    Ok(MoTensor {
        naux: t.naux,
        spins: out
            .into_iter()
            .zip(cs)
            .map(|(m, &(c, no))| (m.into_inner().expect("no panics"), c.ncols(), no))
            .collect(),
    })
}

/// The responses of [`response_df_kept`] (single precision) from a [`MoTensor`], for U whose
/// occupied rows are zero; only the rows of empty orbitals of each response are made (the others
/// are zero).
pub fn response_mo(m: &MoTensor, us: &[[Mat<f64>; 2]]) -> Vec<[Mat<f64>; 2]> {
    let nd = us.len();
    let nspin = m.spins.len();
    let weight = 4.0 / nspin as f32;
    // Per spin: the empty rows of every U side by side (n_v × nd n_o).
    let uv: Vec<Mat<f32>> = m
        .spins
        .iter()
        .enumerate()
        .map(|(c, &(_, nmo, no))| {
            let mut x = Mat::<f32>::zeros(nmo - no, nd * no);
            for (k, u) in us.iter().enumerate() {
                for i in 0..no {
                    for a in no..nmo {
                        x[(a - no, k * no + i)] = u[c][(a, i)] as f32;
                    }
                }
            }
            x
        })
        .collect();
    let gemm = |dst: MatMut<f32>, acc: Accum, a: MatRef<f32>, b: MatRef<f32>, alpha: f32| {
        faer::linalg::matmul::matmul(dst, acc, a, b, alpha, Par::Seq)
    };
    // Per core: per spin v (empty rows, nd n_o columns) and Cᵀ Z.
    let zero = || {
        m.spins
            .iter()
            .map(|&(_, nmo, no)| (Mat::<f32>::zeros(nmo - no, nd * no), Mat::<f32>::zeros(nmo, nd * no)))
            .collect::<Vec<_>>()
    };
    let acc = crate::par::accumulate(
        m.naux,
        zero,
        |acc, p| {
            let mut gamma = vec![0.0f32; nd];
            for (((values, nmo, no), (_, cz)), uv) in m.spins.iter().zip(acc.iter_mut()).zip(&uv) {
                let (nmo, no) = (*nmo, *no);
                let b = MatRef::from_column_major_slice(&values[p * nmo * nmo..][..nmo * nmo], nmo, nmo);
                gemm(cz.as_mut(), Accum::Replace, b.subcols(no, nmo - no), uv.as_ref(), 1.0);
                for (k, g) in gamma.iter_mut().enumerate() {
                    *g += weight * (0..no).map(|i| cz[(i, k * no + i)]).sum::<f32>();
                }
            }
            for ((values, nmo, no), (v, cz)) in m.spins.iter().zip(acc.iter_mut()) {
                let (nmo, no) = (*nmo, *no);
                let b = MatRef::from_column_major_slice(&values[p * nmo * nmo..][..nmo * nmo], nmo, nmo);
                let (mv, oo) = (b.submatrix(no, 0, nmo - no, no), b.submatrix(0, 0, no, no));
                for (k, &g) in gamma.iter().enumerate() {
                    let czk = cz.subcols(k * no, no);
                    let mut vk = v.as_mut().subcols_mut(k * no, no);
                    for i in 0..no {
                        for a in 0..nmo - no {
                            vk[(a, i)] = g.mul_add(mv[(a, i)], vk[(a, i)]);
                        }
                    }
                    gemm(vk.as_mut(), Accum::Add, czk.subrows(no, nmo - no), oo, -1.0);
                    gemm(vk.as_mut(), Accum::Add, mv, czk.subrows(0, no).transpose(), -1.0);
                }
            }
        },
        |a, b| {
            for (x, y) in a.iter_mut().zip(&b) {
                x.0 += &y.0;
            }
        },
    );
    (0..nd)
        .map(|k| {
            let v: Vec<Mat<f64>> = m
                .spins
                .iter()
                .zip(&acc)
                .map(|(&(_, nmo, no), (v, _))| {
                    Mat::from_fn(nmo, no, |p, i| if p < no { 0.0 } else { v[(p - no, k * no + i)] as f64 })
                })
                .collect();
            let a = v[0].clone();
            [a, v.last().expect("a spin").clone()]
        })
        .collect()
}
