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
        Some((cost(*nbf, eri.values / (nbf * nbf), *nocc), Shape::Jk { nbf: *nbf }))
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
    Estimate {
        time_s: SECONDS_PER_FLOP * n * n * na * (4.0 + 0.75 * 3.0 * no),
        memory_bytes: (n * na * no * 8.0 + 4.0 * n * n * 8.0) as u64,
    }
}

/// J and K for a symmetric positive semidefinite density, in single precision if `single`.
pub fn jk_df(t: &DfTensor, d: &Mat<f64>, single: bool) -> (Mat<f64>, Mat<f64>) {
    let j = coulomb(&t.b, t.nbf, t.naux, d);
    let k = if single { exchange(&t.b32, t.nbf, t.naux, d) } else { exchange(&t.b, t.nbf, t.naux, d) };
    (j, k)
}

/// Floating-point types the fitted J/K can be built in.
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

/// J in double precision: it is large, and cheap next to K.
fn coulomb(b: &[f64], n: usize, na: usize, d: &Mat<f64>) -> Mat<f64> {
    let block = |nu: usize| &b[n * na * nu..][..n * na];
    let mut gamma = vec![0.0; na];
    for nu in 0..n {
        let (b, dc) = (block(nu), d.col_as_slice(nu));
        for (p, g) in gamma.iter_mut().enumerate() {
            *g += b[n * p..][..n].iter().zip(dc).map(|(x, y)| x * y).sum::<f64>();
        }
    }
    let mut j = Mat::zeros(n, n);
    for nu in 0..n {
        let (b, jc) = (block(nu), j.col_as_slice_mut(nu));
        for (p, &g) in gamma.iter().enumerate() {
            for (o, &x) in jc.iter_mut().zip(&b[n * p..][..n]) {
                *o = g.mul_add(x, *o);
            }
        }
    }
    j
}

fn exchange<T: Real>(b: &[T], n: usize, na: usize, d: &Mat<f64>) -> Mat<f64> {
    let l = pivoted_cholesky(d);
    let r = l.ncols();
    let l = Mat::<T>::from_fn(n, r, |i, k| T::of(l[(i, k)]));
    let mut x = vec![T::of(0.0); n * na * r];
    let xm = MatMut::from_column_major_slice_mut(&mut x, n * na, r);
    let bm = MatRef::from_column_major_slice(b, n * na, n);
    faer::linalg::matmul::matmul(xm, Accum::Replace, bm, l.as_ref(), T::of(1.0), Par::Seq);
    // X[μ + n P, i] is the n × (naux r) matrix Y[μ, P + naux i]; K = Y Yᵀ (lower half, mirrored).
    let y = MatRef::from_column_major_slice(&x, n, na * r);
    let mut kt = Mat::<T>::zeros(n, n);
    matmul(
        kt.as_mut(),
        BlockStructure::TriangularLower,
        Accum::Replace,
        y,
        BlockStructure::Rectangular,
        y.transpose(),
        BlockStructure::Rectangular,
        T::of(1.0),
        Par::Seq,
    );
    Mat::from_fn(n, n, |a, c| kt[(a.max(c), a.min(c))].into())
}
