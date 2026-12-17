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

    fn run(&self, inputs: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
        let [Value::Eri(Eri::Df(t)), d] = inputs else { unreachable!() };
        let (j, k) = jk_df(t, d.mat());
        Ok(Value::Jk { j, k })
    }
}

/// Cost of one J/K build.
pub fn cost(nbf: usize, naux: usize, nocc: usize) -> Estimate {
    let (n, na, no) = (nbf as f64, naux as f64, nocc as f64);
    Estimate {
        time_s: SECONDS_PER_FLOP * n * n * na * (4.0 + 3.0 * no),
        memory_bytes: (n * na * no * 8.0 + 4.0 * n * n * 8.0) as u64,
    }
}

/// J and K for a symmetric positive semidefinite density.
pub fn jk_df(t: &DfTensor, d: &Mat<f64>) -> (Mat<f64>, Mat<f64>) {
    let (n, na) = (t.nbf, t.naux);
    let block = |nu: usize| &t.b[n * na * nu..][..n * na];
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

    let l = pivoted_cholesky(d);
    let r = l.ncols();
    let mut x = vec![0.0; n * na * r];
    let xm = MatMut::from_column_major_slice_mut(&mut x, n * na, r);
    faer::linalg::matmul::matmul(xm, Accum::Replace, t.mat(), l.as_ref(), 1.0, Par::Seq);
    // X[μ + n P, i] is the n × (naux r) matrix Y[μ, P + naux i]; K = Y Yᵀ (lower half, mirrored).
    let y = MatRef::from_column_major_slice(&x, n, na * r);
    let mut k = Mat::<f64>::zeros(n, n);
    matmul(
        k.as_mut(),
        BlockStructure::TriangularLower,
        Accum::Replace,
        y,
        BlockStructure::Rectangular,
        y.transpose(),
        BlockStructure::Rectangular,
        1.0,
        Par::Seq,
    );
    for c in 0..n {
        for rr in 0..c {
            k[(rr, c)] = k[(c, rr)];
        }
    }
    (j, k)
}
