//! `hf.jk.df`: Coulomb and exchange matrices from density-fitted integrals.
//!
//! J_μν = Σ_P B^P_μν γ_P with γ_P = Σ_λσ B^P_λσ D_λσ. For K the density is factorized,
//! D = L Lᵀ (pivoted Cholesky; its rank is about the number of occupied orbitals), and
//! K = Σ_P (B^P L)(B^P L)ᵀ: two matrix products of n² naux rank operations each.
//!
//! The error of the fit (about 10⁻⁵ hartree per atom in total energies) is acceptable for chemical
//! and screening accuracy, not for spectroscopic.

use crate::papers::{Paper, used};
use faer::linalg::matmul::triangular::{BlockStructure, matmul};
use faer::{Accum, Mat, MatMut, MatRef, Par};

use super::linalg::pivoted_cholesky;
use super::orbitals::Channel;
use crate::integrals::eri_df::{PIECE_BYTES, Real};
use crate::integrals::{DfTensor, SECONDS_PER_FLOP};
use crate::planner::{Accuracy, Edge, Eri, EriLayout, Estimate, Kept, Kind, PlanCtx, RunCtx, Shape, Value};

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
        let [Shape::Eri(eri), Shape::Density { nbf, nocc, rank, .. }] = inputs else { return None };
        if eri.layout != EriLayout::Df || ctx.accuracy() == Accuracy::Spectroscopic {
            return None;
        }
        // Rows on disk are read once per build, while the rows before them are worked on.
        let read_s =
            if eri.disk_values > 0 { eri.disk_values as f64 * 8.0 * ctx.disk_speed()?.read_s_per_byte } else { 0.0 };
        let disk_share = eri.disk_values as f64 / (eri.values + eri.disk_values) as f64;
        let wall = |c: usize| {
            let e = cost(*nbf, eri.aux, *nocc, *rank, c);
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
        if let Value::Antisymmetric(a) = d {
            return Ok(Value::Jk { j: Mat::zeros(t.nbf, t.nbf), k: k_antisymmetric(t, a)? });
        }
        let (j, k) = jk_df(t, d.mat(), ctx.tolerance() >= SINGLE_TOLERANCE)?;
        Ok(Value::Jk { j, k })
    }
}

/// Cost of one J/K build on `cores`: J, and K for a density of rank nocc. Averaged over an SCF
/// from atomic densities, about half of the K builds are in single precision at half the cost.
/// The first density may have a higher `rank`, which counts for the memory.
pub fn cost(nbf: usize, naux: usize, nocc: usize, rank: usize, cores: usize) -> Estimate {
    let (n, na, no) = (nbf as f64, naux as f64, nocc as f64);
    // Per core: a block of X (as `jk` sizes it), an auxiliary function's matrix and a share of K.
    let share = if cores > 1 { naux.div_ceil(4 * cores) as f64 } else { na };
    let columns = n * rank.max(nocc) as f64;
    let block = (BLOCK as f64).max(columns).min(columns * share);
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
    if single {
        used(&[Paper::VysotskiyCederbaum2011]);
    }
    if single { jk::<f32>(t, d) } else { jk::<f64>(t, d) }
}

/// K of U Wᵀ − W Uᵀ: Z − Zᵀ with Z = Σ_P (B^P U)(B^P W)ᵀ.
fn k_antisymmetric(t: &DfTensor, a: &crate::planner::Antisymmetric) -> Result<Mat<f64>, String> {
    used(&[Paper::Weigend2002]);
    let (n, r, np) = (t.nbf, a.u.ncols(), t.pairs.len());
    let uw: Mat<f64> = t.in_band_order(&crate::hf::linalg::side_by_side(&[a.u.clone(), a.w.clone()]));
    let zero = || (vec![0.0; n * n], Mat::<f64>::zeros(n, 2 * r), Mat::<f64>::zeros(n, n));
    let (_, _, z) = t.for_row_blocks(
        1,
        zero,
        |(slice, x, z), _, rows| {
            for row in rows.chunks_exact(np) {
                t.unpack(row, slice);
                t.band_product(slice, uw.as_ref(), x.as_mut());
                let (xu, xw) = x.as_ref().split_at_col(r);
                faer::linalg::matmul::matmul(z.as_mut(), Accum::Add, xu, xw.transpose(), 1.0, Par::Seq);
            }
        },
        |a, b| a.2 += b.2,
    )?;
    let mut k = Mat::zeros(n, n);
    for (a, &i) in t.order.iter().enumerate() {
        for (b, &j) in t.order.iter().enumerate() {
            k[(i as usize, j as usize)] = z[(a, b)] - z[(b, a)];
        }
    }
    Ok(k)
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
    used(&[Paper::Weigend2002]);
    let (n, na, np) = (t.nbf, t.naux, t.pairs.len());
    let w: Vec<f64> =
        t.pairs.iter().map(|&(mu, nu)| if mu == nu { 1.0 } else { 2.0 } * d[(mu as usize, nu as usize)]).collect();
    let l = pivoted_cholesky(d);
    let r = l.ncols();
    // Functions in the tensor's band order (`o`): S's nonzero columns for a block of rows are
    // in a band, and X_p = S L is formed a block of rows at a time over that band only.
    let o = &t.order;
    let lp: Mat<T> = t.in_band_order(&l);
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
                t.unpack(row, slice);
                let len = n * mm * (r.max(1) - 1) + n;
                let xp = MatMut::from_column_major_slice_with_stride_mut(&mut x[n * p..][..len], n, r, n * mm);
                t.band_product(slice, lp.as_ref(), xp);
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

/// The two-electron responses v_c = C_cᵀ (J[D¹] − K[D¹_c]) C_c,o of the channels `cs`, from one pass
/// over the fitted integrals (rows on disk are read once). D¹_c = X C_oᵀ + C_o Xᵀ, X = C_c U_c, is
/// the response of a spin density and D¹ that of both spins: a closed shell's one channel stands
/// for both. Each response gives U_c, the occupied columns (nmo × n_c), per channel. Per auxiliary
/// function, with Z_c = B^P X_c, M_c = C_cᵀ B^P C_o and O_c = C_oᵀ B^P C_o:
///
/// v_c += γ M_c − (C_cᵀ Z_c) O_c − M_c (C_oᵀ Z_c)ᵀ, γ = Σ 2 tr(C_oᵀ Z_c) over both spins,
///
/// so a core accumulates only nmo × n_c per U, and no n × n matrix besides B^P is formed.
///
/// `blocks` from [`occupied_blocks`] save the products with C_o. `single`: in single precision
/// (errors about 10⁻⁶ of the response, twice as fast; for iterative solvers whose residuals are far
/// larger, as the stability analysis's 10⁻⁴). `exchange`: the share of K in it.
pub fn response_df(
    t: &DfTensor,
    cs: &[Channel],
    blocks: Option<&[Vec<f64>]>,
    us: &[Vec<Mat<f64>>],
    exchange: f64,
    single: bool,
) -> Result<Vec<Vec<Mat<f64>>>, String> {
    let blocks = blocks.map(Blocks::Kept);
    if single {
        used(&[Paper::VysotskiyCederbaum2011]);
    }
    if single { responses::<f32>(t, cs, us, exchange, blocks) } else { responses::<f64>(t, cs, us, exchange, blocks) }
}

/// The blocks M_c of every auxiliary function P (see [`response_df`]) of each channel, each in one
/// vector of naux matrices nmo × n_c, for responses of the same orbitals again and again.
pub fn occupied_blocks(t: &DfTensor, cs: &[Channel]) -> Result<Vec<Vec<f64>>, String> {
    let out: Vec<_> = cs.iter().map(|&(c, no)| std::sync::Mutex::new(vec![0.0; t.naux * c.ncols() * no])).collect();
    responses::<f64>(t, cs, &[], 1.0, Some(Blocks::Make(&out)))?;
    Ok(out.into_iter().map(|m| m.into_inner().expect("no panics")).collect())
}

/// The blocks M_c of a pass: made by it, or kept from an earlier one.
#[derive(Clone, Copy)]
enum Blocks<'a> {
    Make(&'a [std::sync::Mutex<Vec<f64>>]),
    Kept(&'a [Vec<f64>]),
}

/// `m` in precision T.
fn cast<T: Real>(m: &Mat<f64>) -> Mat<T> {
    Mat::from_fn(m.nrows(), m.ncols(), |i, j| T::of(m[(i, j)]))
}

/// [`response_df`] in precision T.
fn responses<T: Real>(
    t: &DfTensor,
    cs: &[Channel],
    us: &[Vec<Mat<f64>>],
    exchange: f64,
    blocks: Option<Blocks>,
) -> Result<Vec<Vec<Mat<f64>>>, String> {
    let (n, np, nd) = (t.nbf, t.pairs.len(), us.len());
    used(&[Paper::Weigend2002]);
    let kept = matches!(blocks, Some(Blocks::Kept(_)));
    // Coulomb: 2 tr(C_oᵀ Z_c) per spin, twice that for one spin standing for both.
    let weight = T::of(4.0 / cs.len() as f64);
    // Per spin: C in the tensor's band order, X of all responses side by side, then C_o (unless
    // its blocks are kept).
    let spins: Vec<(Mat<T>, Mat<T>, usize)> = (0..cs.len())
        .map(|c| {
            let (cmat, no) = cs[c];
            let cp: Mat<f64> = t.in_band_order(cmat);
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
            (cast(&cp), cast(&xp), no)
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
                t.unpack(row, slice);
                let mut gamma = vec![T::of(0.0); nd];
                for ((cp, xp, no), (_, z, cz, _)) in spins.iter().zip(acc.iter_mut()) {
                    // [Z | B^P C_o] = B^P [X | C_o] over the band of each block of rows, then Cᵀ.
                    t.band_product(slice, xp.as_ref(), z.as_mut());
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
                        if exchange != 0.0 {
                            gemm(vk.as_mut(), Accum::Add, czk, oo, T::of(-exchange));
                            gemm(vk.as_mut(), Accum::Add, m, czk.subrows(0, no).transpose(), T::of(-exchange));
                        }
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
/// occupied and empty orbitals only), the response of [`response_df`] needs per auxiliary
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

/// Bytes of the [`occupied_blocks`] of `spins` spins.
pub fn blocks_bytes(nmo: usize, naux: usize, nocc: usize, spins: usize) -> u64 {
    (spins * naux * nmo * nocc * 8) as u64
}

/// Seconds on one core per operation counted in [`products_time`]: measured 2.3e-11 to 2.9e-11 for
/// all three [`Kept`] (naphthalene 6-31G, cc-pVDZ, cc-pVTZ; benzyl UHF cc-pVDZ, cc-pVTZ; Ryzen 5 3600).
const SECONDS_PER_PRODUCT_OPERATION: f64 = 2.5e-11;
/// Passes over the integrals of a stability analysis after the first, which make the occupied
/// blocks again if they are not kept: 2 to 8 by the time they took in the same runs.
const PASSES: f64 = 6.0;

/// Time of `products` orbital Hessian products in single precision, with what is `kept` for them and
/// the making of it. Per auxiliary function and spin, with nmo ≈ n and the band of B^P ignored, the
/// integrals in the orbitals' basis take 2 n³ to make and n n_v n_o + 2 n_v n_o² per product, the
/// occupied blocks 2 n² n_o to make and 2 n² n_o + 2 n n_o² per product.
pub fn products_time(
    nbf: usize,
    naux: usize,
    nocc: usize,
    spins: usize,
    products: usize,
    kept: Kept,
    cores: usize,
) -> f64 {
    let (n, no, products) = (nbf as f64, nocc as f64, products as f64);
    let (nv, blocks) = (n - no, 2.0 * n * n * no);
    let operations = match kept {
        Kept::Whole => 2.0 * n * n * n + products * (n * nv * no + 2.0 * nv * no * no),
        Kept::Blocks => blocks + products * (blocks + 2.0 * n * no * no),
        Kept::Nothing => (1.0 + PASSES) * blocks + products * (blocks + 2.0 * n * no * no),
    };
    crate::par::wall_time(SECONDS_PER_PRODUCT_OPERATION * (spins * naux) as f64 * operations, cores, EFFICIENCY)
}

/// The [`MoTensor`] of the spins in `cs` (one for a closed shell), from one pass over B.
pub fn mo_tensor(t: &DfTensor, cs: &[Channel]) -> Result<MoTensor, String> {
    let made = orbital_integrals::<f32>(t, cs)?;
    Ok(MoTensor { naux: t.naux, spins: made.into_iter().zip(cs).map(|(m, &(c, no))| (m, c.ncols(), no)).collect() })
}

/// C_sᵀ B^P C_s of the spins in `cs`: nmo × nmo per auxiliary function, column-major, in precision T.
pub fn orbital_integrals<T: Real>(t: &DfTensor, cs: &[Channel]) -> Result<Vec<Vec<T>>, String> {
    let n = t.nbf;
    // C per spin over functions in the tensor's band order.
    let cps: Vec<Mat<T>> = cs.iter().map(|&(c, _)| cast(&t.in_band_order(c))).collect();
    let out: Vec<std::sync::Mutex<Vec<T>>> =
        cs.iter().map(|&(c, _)| std::sync::Mutex::new(vec![T::of(0.0); t.naux * c.ncols() * c.ncols()])).collect();
    let np = t.pairs.len();
    // Per core: B^P as a dense matrix, and per spin B^P C and Cᵀ B^P C.
    let zero = || {
        (
            vec![T::of(0.0); n * n],
            cps.iter()
                .map(|cp| (Mat::<T>::zeros(n, cp.ncols()), Mat::<T>::zeros(cp.ncols(), cp.ncols())))
                .collect::<Vec<_>>(),
        )
    };
    t.for_row_blocks(
        1,
        zero,
        |(slice, work), p0, rows| {
            for (pp, row) in rows.chunks_exact(np).enumerate() {
                t.unpack(row, slice);
                for (c, (cp, (bc, mo))) in cps.iter().zip(work.iter_mut()).enumerate() {
                    t.band_product(slice, cp.as_ref(), bc.as_mut());
                    faer::linalg::matmul::matmul(
                        mo.as_mut(),
                        Accum::Replace,
                        cp.transpose(),
                        bc.as_ref(),
                        T::of(1.0),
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
    Ok(out.into_iter().map(|m| m.into_inner().expect("no panics")).collect())
}

/// The responses of [`response_df`] (single precision) from a [`MoTensor`], for U whose
/// occupied rows are zero; only the rows of empty orbitals of each response are made (the others
/// are zero). `exchange`: the share of K in them.
pub fn response_mo(m: &MoTensor, us: &[Vec<Mat<f64>>], exchange: f64) -> Vec<Vec<Mat<f64>>> {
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
                    if exchange != 0.0 {
                        let share = -exchange as f32;
                        gemm(vk.as_mut(), Accum::Add, czk.subrows(no, nmo - no), oo, share);
                        gemm(vk.as_mut(), Accum::Add, mv, czk.subrows(0, no).transpose(), share);
                    }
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
            m.spins
                .iter()
                .zip(&acc)
                .map(|(&(_, nmo, no), (v, _))| {
                    Mat::from_fn(nmo, no, |p, i| if p < no { 0.0 } else { v[(p - no, k * no + i)] as f64 })
                })
                .collect()
        })
        .collect()
}
