//! Pulay DIIS (CDIIS) on the orthogonalized commutator error, blended far from convergence with
//! ADIIS (Hu, Yang, JCP 132, 054109 (2010)).
//!
//! ADIIS takes the convex combination Σ c_i F_i (c ≥ 0, Σ c = 1) of the stored Fock matrices that
//! minimizes the augmented Roothaan-Hall energy, the second-order model of the energy about the
//! newest density D_n:
//!
//! E(c) = E(D_n) + 2 Σ_i c_i tr[(D_i − D_n) F_n] + Σ_ij c_i c_j tr[(D_i − D_n)(F_j − F_n)]
//!
//! (PySCF's form). With a functional, whose energy is not quadratic in the density, it is a model all the more, exact to
//! second order at best; it only steers, and only far from convergence. It needs only traces of the stored pairs, no further Fock builds. Far from
//! convergence ADIIS steers to lower energies where CDIIS, which only minimizes the commutator,
//! oscillates; near convergence CDIIS is faster. Between commutators of [`ADIIS_ABOVE`] and
//! [`CDIIS_BELOW`] the two Fock matrices are mixed linearly in the commutator, as Garza and
//! Scuseria do (JCP 137, 054110 (2012)).
//!
//! Densities and Fock matrices are given side by side for UHF ([Dα | Dβ], [Fα | Fβ]): the trace is
//! then the elementwise product summed over both spins, as the energy model needs. ROHF gives no
//! densities (its effective Fock matrix is not the derivative of the energy): CDIIS only. Neither
//! does the first iteration: a superposition of atomic densities is no density of a determinant,
//! and its model energy lies far below all others (benzene: by 3.5 Eh), so ADIIS chose it again and
//! again until it left the history.

use crate::papers::{Paper, used};
use faer::{Mat, Scale};

use super::linalg::{dot, max_abs};

/// The commutator (largest element) above which the Fock matrix is ADIIS's alone, and below which
/// it is CDIIS's alone.
const ADIIS_ABOVE: f64 = 1e-1;
const CDIIS_BELOW: f64 = 1e-4;

pub struct Diis {
    space: usize,
    focks: Vec<Mat<f64>>,
    errors: Vec<Mat<f64>>,
    /// The density of each pair, where ADIIS may use it.
    densities: Vec<Option<Mat<f64>>>,
}

impl Diis {
    pub fn new(space: usize) -> Self {
        Self { space, focks: Vec::new(), errors: Vec::new(), densities: Vec::new() }
    }

    /// Add (F, error) of the density `d` (None: not for ADIIS) and return the extrapolated F.
    pub fn extrapolate(&mut self, f: Mat<f64>, err: Mat<f64>, d: Option<Mat<f64>>) -> Mat<f64> {
        if self.focks.len() == self.space {
            self.drop_oldest();
        }
        let e = max_abs(&err);
        let adiis_ok = d.is_some();
        self.focks.push(f);
        self.errors.push(err);
        self.densities.push(d);
        // ADIIS from two pairs with densities on, the newest among them.
        let with = self.densities.iter().filter(|d| d.is_some()).count();
        let w =
            if adiis_ok && with >= 2 { ((e - CDIIS_BELOW) / (ADIIS_ABOVE - CDIIS_BELOW)).clamp(0.0, 1.0) } else { 0.0 };
        let cdiis = if w < 1.0 { Some(self.cdiis()) } else { None };
        let adiis = if w > 0.0 { Some(self.adiis()) } else { None };
        match (cdiis, adiis) {
            (Some(c), None) => c,
            (None, Some(a)) => a,
            (Some(c), Some(a)) => {
                used(&[Paper::GarzaScuseria2012]);
                c * Scale(1.0 - w) + a * Scale(w)
            }
            (None, None) => unreachable!("one of them"),
        }
    }

    /// Adds `change` to the Fock matrices so far, as another functional would have made them, and to their errors what
    /// `error` gives for it with their densities. Pairs without a density are dropped, if others have one: ROHF's stay as they are.
    pub fn shift(&mut self, change: &Mat<f64>, error: impl Fn(&Mat<f64>) -> Mat<f64>) {
        while self.densities.first().is_some_and(|d| d.is_none()) && self.densities.iter().any(|d| d.is_some()) {
            self.drop_oldest();
        }
        for ((f, e), d) in self.focks.iter_mut().zip(&mut self.errors).zip(&self.densities) {
            if let Some(d) = d {
                *f += change;
                *e += error(d);
            }
        }
    }

    fn drop_oldest(&mut self) {
        self.focks.remove(0);
        self.errors.remove(0);
        self.densities.remove(0);
    }

    /// Σ c_i F_i over the pairs `idx`.
    fn combine(&self, idx: &[usize], c: &[f64]) -> Mat<f64> {
        let mut out = Mat::zeros(self.focks[0].nrows(), self.focks[0].ncols());
        for (&k, &ck) in idx.iter().zip(c) {
            out += &self.focks[k] * Scale(ck);
        }
        out
    }

    /// The ADIIS Fock matrix over the pairs with densities (the newest is one): E(c) minimized on
    /// the simplex by projected gradient steps (a few stored pairs: the cost is nothing beside the
    /// traces).
    fn adiis(&self) -> Mat<f64> {
        used(&[Paper::HuYang2010]);
        let idx: Vec<usize> = (0..self.focks.len()).filter(|&k| self.densities[k].is_some()).collect();
        let m = idx.len();
        let n = m - 1;
        let density = |i: usize| self.densities[idx[i]].as_ref().expect("a density");
        let df = Mat::from_fn(m, m, |i, j| dot(density(i), &self.focks[idx[j]]));
        let a: Vec<f64> = (0..m).map(|i| df[(i, n)] - df[(n, n)]).collect();
        // The symmetric part of tr[(D_i − D_n)(F_j − F_n)] (only it enters cᵀ M c).
        let mm = Mat::from_fn(m, m, |i, j| {
            let x = |i: usize, j: usize| df[(i, j)] - df[(i, n)] - df[(n, j)] + df[(n, n)];
            0.5 * (x(i, j) + x(j, i))
        });
        // Step 1/L with L ≥ the largest eigenvalue of the Hessian 2M (Frobenius bound).
        let lip =
            2.0 * (0..m).flat_map(|i| (0..m).map(move |j| (i, j))).map(|(i, j)| mm[(i, j)].powi(2)).sum::<f64>().sqrt();
        let cost = |c: &[f64]| {
            2.0 * c.iter().zip(&a).map(|(c, a)| c * a).sum::<f64>()
                + (0..m).map(|i| (0..m).map(|j| c[i] * mm[(i, j)] * c[j]).sum::<f64>()).sum::<f64>()
        };
        let mut c = vec![1.0 / m as f64; m];
        if lip > 0.0 {
            for _ in 0..500 {
                let g: Vec<f64> =
                    (0..m).map(|i| 2.0 * a[i] + 2.0 * (0..m).map(|j| mm[(i, j)] * c[j]).sum::<f64>()).collect();
                let next = simplex(&c.iter().zip(&g).map(|(c, g)| c - g / lip).collect::<Vec<_>>());
                let moved = next.iter().zip(&c).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
                c = next;
                if moved < 1e-10 {
                    break;
                }
            }
        }
        // A vertex is a candidate too (the problem is not convex): the newest pair's E is 0.
        let mut newest = vec![0.0; m];
        newest[n] = 1.0;
        if cost(&newest) < cost(&c) {
            c = newest;
        }
        self.combine(&idx, &c)
    }

    /// The CDIIS Fock matrix: Σ c_i F_i with Σ c = 1 minimizing the combined error.
    fn cdiis(&mut self) -> Mat<f64> {
        loop {
            let m = self.focks.len();
            if m == 1 {
                return self.focks[0].clone();
            }
            used(&[Paper::Pulay1980, Paper::Pulay1982]);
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
                Some(c) => return self.combine(&(0..m).collect::<Vec<_>>(), &c[..m]),
                // Ill-conditioned: drop the oldest vector and retry.
                None => self.drop_oldest(),
            }
        }
    }
}

/// The Euclidean projection of `v` onto the simplex {c ≥ 0, Σ c = 1}.
fn simplex(v: &[f64]) -> Vec<f64> {
    let mut u = v.to_vec();
    u.sort_by(|a, b| b.total_cmp(a));
    let (mut sum, mut theta) = (0.0, 0.0);
    for (k, &x) in u.iter().enumerate() {
        sum += x;
        let t = (sum - 1.0) / (k + 1) as f64;
        if x - t > 0.0 {
            theta = t;
        }
    }
    v.iter().map(|x| (x - theta).max(0.0)).collect()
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

#[cfg(test)]
mod tests {
    #[test]
    fn simplex_projection() {
        let p = super::simplex(&[0.5, 0.5, 0.5]);
        assert!(p.iter().all(|&x| (x - 1.0 / 3.0).abs() < 1e-15));
        assert_eq!(super::simplex(&[2.0, 0.0, -1.0]), vec![1.0, 0.0, 0.0]);
        let p = super::simplex(&[0.9, 0.4, -3.0]);
        assert!((p[0] - 0.75).abs() < 1e-15 && (p[1] - 0.25).abs() < 1e-15 && p[2] == 0.0);
    }
}
