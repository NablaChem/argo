//! Small dense helpers shared by the HF edges. Matrices are `faer::Mat<f64>` (column-major); for
//! symmetric matrices column `i` equals row `i`, which the J/K kernel exploits via [`col`].

use crate::papers::{Paper, used};
use faer::{Mat, Side};

/// Eigendecomposition of a symmetric matrix; eigenvalues ascending.
pub fn eigh(a: &Mat<f64>) -> (Vec<f64>, Mat<f64>) {
    let evd = a.self_adjoint_eigen(Side::Lower).expect("symmetric eigensolver failed");
    let s = evd.S().column_vector();
    ((0..a.nrows()).map(|i| s[i]).collect(), evd.U().to_owned())
}

/// Column `j` as a contiguous slice (= row `j` for symmetric matrices).
#[inline]
pub fn col(a: &Mat<f64>, j: usize) -> &[f64] {
    a.col_as_slice(j)
}

/// Frobenius inner product Σ a_ij b_ij.
pub fn dot(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
    (0..a.ncols()).map(|j| col(a, j).iter().zip(col(b, j)).map(|(x, y)| x * y).sum::<f64>()).sum()
}

/// Largest absolute element.
pub fn max_abs(a: &Mat<f64>) -> f64 {
    (0..a.ncols()).flat_map(|j| col(a, j).iter()).fold(0.0, |m, x| m.max(x.abs()))
}

/// Matrices of equal shape side by side.
pub fn side_by_side(ms: &[Mat<f64>]) -> Mat<f64> {
    let n = ms[0].ncols();
    let mut out = Mat::zeros(ms[0].nrows(), ms.len() * n);
    for (i, m) in ms.iter().enumerate() {
        out.as_mut().subcols_mut(i * n, n).copy_from(m);
    }
    out
}

/// The `parts` matrices [`side_by_side`] put together.
pub fn split(m: &Mat<f64>, parts: usize) -> Vec<Mat<f64>> {
    let n = m.ncols() / parts;
    (0..parts).map(|i| m.subcols(i * n, n).to_owned()).collect()
}

/// buf + bufᵀ from a row-major n×n buffer.
pub fn sym_from_accumulator(buf: &[f64], n: usize) -> Mat<f64> {
    Mat::from_fn(n, n, |i, j| buf[i * n + j] + buf[j * n + i])
}

/// Packed lower-triangle pair index, i ≥ j.
#[inline(always)]
pub const fn pair(i: usize, j: usize) -> usize {
    i * (i + 1) / 2 + j
}

/// Pivoted Cholesky factor L (n × rank) of a symmetric positive semidefinite matrix, A ≈ L Lᵀ,
/// stopping when the largest remaining diagonal element is below 10⁻¹² of the largest one.
pub fn pivoted_cholesky(a: &Mat<f64>) -> Mat<f64> {
    used(&[Paper::Aquilante2006]);
    let n = a.nrows();
    let mut diag: Vec<f64> = (0..n).map(|i| a[(i, i)]).collect();
    let tol = 1e-12 * diag.iter().fold(0.0f64, |m, &x| m.max(x));
    let mut cols: Vec<Vec<f64>> = Vec::new();
    while let Some((p, &dp)) = diag.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)) {
        if dp <= tol || cols.len() == n {
            break;
        }
        let s = 1.0 / dp.sqrt();
        let mut c: Vec<f64> = col(a, p).to_vec();
        for prev in &cols {
            let f = prev[p];
            c.iter_mut().zip(prev).for_each(|(x, y)| *x -= f * y);
        }
        c.iter_mut().for_each(|x| *x *= s);
        diag.iter_mut().zip(&c).for_each(|(d, x)| *d -= x * x);
        diag[p] = 0.0;
        cols.push(c);
    }
    Mat::from_fn(n, cols.len(), |i, k| cols[k][i])
}
