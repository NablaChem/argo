//! Pulay DIIS on the orthogonalized commutator error.

use faer::{Mat, Scale};

use super::linalg::dot;

pub struct Diis {
    space: usize,
    focks: Vec<Mat<f64>>,
    errors: Vec<Mat<f64>>,
}

impl Diis {
    pub fn new(space: usize) -> Self {
        Self { space, focks: Vec::new(), errors: Vec::new() }
    }

    /// Add (F, error) and return the extrapolated F.
    pub fn extrapolate(&mut self, f: Mat<f64>, err: Mat<f64>) -> Mat<f64> {
        if self.focks.len() == self.space {
            self.focks.remove(0);
            self.errors.remove(0);
        }
        self.focks.push(f);
        self.errors.push(err);
        loop {
            let m = self.focks.len();
            if m == 1 {
                return self.focks[0].clone();
            }
            // B c = rhs with a Lagrange row for Σ c = 1.
            let n = m + 1;
            let mut b = vec![0.0; n * n];
            for i in 0..m {
                for j in 0..=i {
                    let v = dot(&self.errors[i], &self.errors[j]);
                    b[i * n + j] = v;
                    b[j * n + i] = v;
                }
                b[i * n + m] = -1.0;
                b[m * n + i] = -1.0;
            }
            // Scale for conditioning.
            let scale = (0..m).map(|i| b[i * n + i]).fold(0.0, f64::max);
            if scale > 0.0 {
                for i in 0..m {
                    for j in 0..m {
                        b[i * n + j] /= scale;
                    }
                }
            }
            let mut rhs = vec![0.0; n];
            rhs[m] = -1.0;
            match solve(&mut b, &mut rhs, n) {
                Some(c) => {
                    let mut out = Mat::zeros(self.focks[0].nrows(), self.focks[0].ncols());
                    for (k, fk) in self.focks.iter().enumerate() {
                        out += fk * Scale(c[k]);
                    }
                    return out;
                }
                None => {
                    // Ill-conditioned: drop the oldest vector and retry.
                    self.focks.remove(0);
                    self.errors.remove(0);
                }
            }
        }
    }
}

/// Gaussian elimination with partial pivoting; `None` if (nearly) singular.
fn solve(a: &mut [f64], b: &mut [f64], n: usize) -> Option<Vec<f64>> {
    for col in 0..n {
        let piv = (col..n).max_by(|&i, &j| a[i * n + col].abs().total_cmp(&a[j * n + col].abs()))?;
        if a[piv * n + col].abs() < 1e-14 {
            return None;
        }
        if piv != col {
            for k in 0..n {
                a.swap(col * n + k, piv * n + k);
            }
            b.swap(col, piv);
        }
        for r in col + 1..n {
            let f = a[r * n + col] / a[col * n + col];
            for k in col..n {
                a[r * n + k] -= f * a[col * n + k];
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let s: f64 = (r + 1..n).map(|k| a[r * n + k] * x[k]).sum();
        x[r] = (b[r] - s) / a[r * n + r];
    }
    Some(x)
}
