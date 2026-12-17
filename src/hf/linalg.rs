//! Small dense helpers shared by the HF edges. Matrices are `faer::Mat<f64>` (column-major); for
//! symmetric matrices column `i` equals row `i`, which the J/K kernel exploits via [`col`].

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

/// buf + bufᵀ from a row-major n×n buffer.
pub fn sym_from_accumulator(buf: &[f64], n: usize) -> Mat<f64> {
    Mat::from_fn(n, n, |i, j| buf[i * n + j] + buf[j * n + i])
}

/// Packed lower-triangle pair index, i ≥ j.
#[inline(always)]
pub const fn pair(i: usize, j: usize) -> usize {
    i * (i + 1) / 2 + j
}
