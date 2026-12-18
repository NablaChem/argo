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
use crate::integrals::{DfTensor, SECONDS_PER_FLOP};
use crate::planner::{Accuracy, Edge, Eri, EriLayout, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

/// Smallest error tolerance at which K is built in single precision (errors about 10⁻⁵;
/// mixed precision as in Vysotskiy, Cederbaum, JCTC 7, 320 (2011)): twice as fast.
pub const SINGLE_TOLERANCE: f64 = 1e-4;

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
        Some((cost(*nbf, eri.aux, *nocc), Shape::Jk { nbf: *nbf }))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [Value::Eri(Eri::Df(t)), d] = inputs else { unreachable!() };
        let (j, k) = jk_df(t, d.mat(), ctx.tolerance() >= SINGLE_TOLERANCE);
        Ok(Value::Jk { j, k })
    }
}

/// Cost of one J/K build: J, and K for a density of rank nocc. Averaged over an SCF from atomic
/// densities, about half of the K builds are in single precision at half the cost.
pub fn cost(nbf: usize, naux: usize, nocc: usize) -> Estimate {
    let (n, na, no) = (nbf as f64, naux as f64, nocc as f64);
    let block = (BLOCK as f64).min(n * no * na);
    Estimate {
        time_s: SECONDS_PER_FLOP * n * n * na * (4.0 + 0.75 * 3.0 * no),
        memory_bytes: ((block + 5.0 * n * n) * 8.0) as u64,
    }
}

/// J and K for a symmetric positive semidefinite density, K in single precision if `single`.
pub fn jk_df(t: &DfTensor, d: &Mat<f64>, single: bool) -> (Mat<f64>, Mat<f64>) {
    let j = coulomb(t, d);
    let k = if single { exchange::<f32>(t, d) } else { exchange::<f64>(t, d) };
    (j, k)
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

/// J in double precision (it is large, and cheap next to K), on the packed pairs:
/// γ_P = Σ_c B^P_c D_c w_c (w = 2 off the diagonal), J_c = Σ_P B^P_c γ_P.
fn coulomb(t: &DfTensor, d: &Mat<f64>) -> Mat<f64> {
    let np = t.pairs.len();
    let w: Vec<f64> =
        t.pairs.iter().map(|&(mu, nu)| if mu == nu { 1.0 } else { 2.0 } * d[(mu as usize, nu as usize)]).collect();
    let mut jc = vec![0.0; np];
    for row in t.b.chunks_exact(np) {
        let gamma: f64 = row.iter().zip(&w).map(|(x, w)| x * w).sum();
        for (o, &x) in jc.iter_mut().zip(row) {
            *o = gamma.mul_add(x, *o);
        }
    }
    let mut j = Mat::zeros(t.nbf, t.nbf);
    for (&v, &(mu, nu)) in jc.iter().zip(&t.pairs) {
        j[(mu as usize, nu as usize)] = v;
        j[(nu as usize, mu as usize)] = v;
    }
    j
}

/// Elements of the half-transformed block of auxiliary functions K works on (32 MB in double
/// precision).
const BLOCK: usize = 1 << 22;

/// K = Σ_P (B^P L)(B^P L)ᵀ with D = L Lᵀ, over blocks of auxiliary functions: X[μ + n p, i] =
/// (B^p L)_μi is the n × (m r) matrix Y[μ, p + m i], and K += Y Yᵀ (lower half, mirrored at the
/// end).
fn exchange<T: Real>(t: &DfTensor, d: &Mat<f64>) -> Mat<f64> {
    let (n, na) = (t.nbf, t.naux);
    let l = pivoted_cholesky(d);
    let r = l.ncols();
    let l = Mat::<T>::from_fn(n, r, |i, k| T::of(l[(i, k)]));
    let m = (BLOCK / (n * r.max(1))).clamp(1, na);
    let np = t.pairs.len();
    let mut x = vec![T::of(0.0); n * m * r];
    // One auxiliary function at a time as a dense n × n matrix S (its zeros are never written);
    // X_p = S L goes to the rows μ + n p of X.
    let mut slice = vec![T::of(0.0); n * n];
    let mut kt = Mat::<T>::zeros(n, n);
    let mut p0 = 0;
    while p0 < na {
        let mm = m.min(na - p0);
        for p in 0..mm {
            for (&v, &(mu, nu)) in t.b[np * (p0 + p)..][..np].iter().zip(&t.pairs) {
                let (mu, nu, v) = (mu as usize, nu as usize, T::of(v));
                slice[mu + n * nu] = v;
                slice[nu + n * mu] = v;
            }
            let s = MatRef::from_column_major_slice(&slice, n, n);
            let len = n * mm * (r.max(1) - 1) + n;
            let xp = MatMut::from_column_major_slice_with_stride_mut(&mut x[n * p..][..len], n, r, n * mm);
            faer::linalg::matmul::matmul(xp, Accum::Replace, s, l.as_ref(), T::of(1.0), Par::Seq);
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
        p0 += mm;
    }
    Mat::from_fn(n, n, |a, c| kt[(a.max(c), a.min(c))].into())
}
