//! Dense helpers: vectors are slices, symmetric matrices `faer::Mat`.

use faer::linalg::triangular_solve::{solve_lower_triangular_in_place, solve_upper_triangular_in_place};
use faer::{Mat, Side};

pub type V3 = [f64; 3];

pub fn at(x: &[f64], i: usize) -> V3 {
    [x[3 * i], x[3 * i + 1], x[3 * i + 2]]
}

pub fn sub3(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn cross3(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

pub fn unit3(a: V3) -> V3 {
    let n = norm(&a);
    a.map(|x| x / n)
}

pub fn distance(x: &[f64], i: usize, j: usize) -> f64 {
    norm(&sub3(at(x, i), at(x, j)))
}

/// Angle at atom `j`.
pub fn angle(x: &[f64], i: usize, j: usize, k: usize) -> f64 {
    let (a, b) = (sub3(at(x, i), at(x, j)), sub3(at(x, k), at(x, j)));
    norm(&cross3(a, b)).atan2(dot(&a, &b))
}

/// The Cartesian axis furthest from `a`, made perpendicular to it.
pub fn perpendicular(a: V3) -> V3 {
    let k = (0..3).min_by(|&i, &j| a[i].abs().total_cmp(&a[j].abs())).unwrap();
    let mut e = [0.0; 3];
    e[k] = 1.0;
    unit3(cross3(a, e))
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

pub fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0, |m, x| m.max(x.abs()))
}

pub fn rms(a: &[f64]) -> f64 {
    norm(a) / (a.len().max(1) as f64).sqrt()
}

/// a + t b
pub fn axpy(a: &[f64], t: f64, b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x + t * y).collect()
}

pub fn scaled(a: &[f64], t: f64) -> Vec<f64> {
    a.iter().map(|x| x * t).collect()
}

pub fn minus(a: &[f64], b: &[f64]) -> Vec<f64> {
    axpy(a, -1.0, b)
}

/// A symmetric (or any column-major) matrix times a vector.
pub fn times(m: &Mat<f64>, v: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; m.nrows()];
    for (j, &t) in v.iter().enumerate() {
        for (o, a) in out.iter_mut().zip(m.col_as_slice(j)) {
            *o += t * a;
        }
    }
    out
}

/// m += t u uᵀ
pub fn add_outer(m: &mut Mat<f64>, t: f64, u: &[f64]) {
    for (j, &uj) in u.iter().enumerate() {
        for (a, &ui) in m.col_as_slice_mut(j).iter_mut().zip(u) {
            *a += t * uj * ui;
        }
    }
}

/// `v` made orthogonal to the orthonormal `basis`.
pub fn project_out(basis: &[Vec<f64>], v: &[f64]) -> Vec<f64> {
    let mut v = v.to_vec();
    // (Twice, for rounding.)
    for _ in 0..2 {
        for q in basis {
            let t = dot(q, &v);
            v.iter_mut().zip(q).for_each(|(x, y)| *x -= t * y);
        }
    }
    v
}

/// Adds `v` to the orthonormal `basis` unless less than `tolerance` of it is new.
pub fn extend(basis: &mut Vec<Vec<f64>>, v: &[f64], tolerance: f64) -> bool {
    let size = norm(v);
    let new = project_out(basis, v);
    let left = norm(&new);
    if left <= tolerance * size || size == 0.0 {
        return false;
    }
    basis.push(project_out(basis, &scaled(&new, 1.0 / left)));
    let last = basis.last_mut().unwrap();
    let n = norm(last);
    last.iter_mut().for_each(|x| *x /= n);
    true
}

/// The symmetric matrix `m` with the space of the orthonormal `basis` taken out and given the
/// eigenvalue 1: P m P + Q Qᵀ.
pub fn deflated(m: &Mat<f64>, basis: &[Vec<f64>]) -> Mat<f64> {
    let n = m.nrows();
    if basis.is_empty() {
        return m.clone();
    }
    let q = Mat::from_fn(n, basis.len(), |i, k| basis[k][i]);
    let mq = m * &q;
    let mut inner = q.transpose() * &mq;
    for k in 0..basis.len() {
        inner[(k, k)] += 1.0;
    }
    m - &q * mq.transpose() - &mq * q.transpose() + &q * inner * q.transpose()
}

/// A Cholesky factor.
pub struct Factor(Mat<f64>);

impl Factor {
    /// Of a positive definite matrix; one that is not quite gets a small multiple of the identity.
    pub fn new(m: &Mat<f64>) -> Factor {
        let n = m.nrows();
        let size = (0..n).fold(1e-300f64, |a, i| a.max(m[(i, i)].abs()));
        let mut shift = 0.0;
        loop {
            let mut a = m.clone();
            for i in 0..n {
                a[(i, i)] += shift;
            }
            if let Ok(l) = a.llt(Side::Lower) {
                return Factor(l.L().to_owned());
            }
            assert!(shift < 1e3 * size, "a matrix without a Cholesky factor");
            shift = (100.0 * shift).max(1e-13 * size);
        }
    }

    pub fn solve(&self, b: &[f64]) -> Vec<f64> {
        self.backward(&self.forward(b))
    }

    /// L⁻¹ b
    pub fn forward(&self, b: &[f64]) -> Vec<f64> {
        let mut b = column(b);
        solve_lower_triangular_in_place(self.0.as_ref(), b.as_mut(), faer::get_global_parallelism());
        b.col_as_slice(0).to_vec()
    }

    /// L⁻ᵀ b
    pub fn backward(&self, b: &[f64]) -> Vec<f64> {
        let mut b = column(b);
        solve_upper_triangular_in_place(self.0.transpose(), b.as_mut(), faer::get_global_parallelism());
        b.col_as_slice(0).to_vec()
    }

    /// Lᵀ b
    pub fn transposed_times(&self, b: &[f64]) -> Vec<f64> {
        (self.0.transpose() * column(b)).col_as_slice(0).to_vec()
    }

    /// L⁻¹ m L⁻ᵀ of a symmetric matrix.
    pub fn whitened(&self, m: &Mat<f64>) -> Mat<f64> {
        let par = faer::get_global_parallelism();
        let mut a = m.clone();
        solve_lower_triangular_in_place(self.0.as_ref(), a.as_mut(), par);
        let mut a = a.transpose().to_owned();
        solve_lower_triangular_in_place(self.0.as_ref(), a.as_mut(), par);
        Mat::from_fn(a.nrows(), a.ncols(), |i, j| 0.5 * (a[(i, j)] + a[(j, i)]))
    }
}

fn column(b: &[f64]) -> Mat<f64> {
    Mat::from_fn(b.len(), 1, |i, _| b[i])
}

/// Eigenvalues (ascending) and eigenvectors (columns) of a symmetric matrix.
pub fn eigen(m: &Mat<f64>) -> (Vec<f64>, Mat<f64>) {
    let e = m.self_adjoint_eigen(Side::Lower).expect("symmetric eigensolver failed");
    let s = e.S().column_vector();
    ((0..m.nrows()).map(|i| s[i]).collect(), e.U().to_owned())
}

/// The shortest least-squares solution of m a = b, m symmetric positive semidefinite: directions
/// without weight (constraints that say the same) get nothing.
pub fn least_squares(m: &Mat<f64>, b: &[f64]) -> Vec<f64> {
    let (e, u) = eigen(m);
    let cut = 1e-10 * e.last().copied().unwrap_or(0.0).max(1e-300);
    let mut a = vec![0.0; b.len()];
    for (k, &e) in e.iter().enumerate().filter(|(_, e)| **e > cut) {
        let t = dot(u.col_as_slice(k), b) / e;
        a.iter_mut().zip(u.col_as_slice(k)).for_each(|(a, u)| *a += t * u);
    }
    a
}
