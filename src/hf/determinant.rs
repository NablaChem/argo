//! Densities, Fock matrices and energy of a determinant of any reference, by channels (see
//! `orbitals.rs`): the density of a channel is that of all its electrons, D_c = w C_o C_oᵀ, so a
//! closed shell's one is the total density, and
//!
//! F_c = h + Σ J[D_c'] − K[D_c] / w,  E = ½ Σ_c tr D_c (h + F_c) + E_nuc.

use faer::{Mat, Scale};

use super::linalg::dot;
use super::orbitals::{antisym, weight};

/// J and K of the densities of all channels.
pub(super) type Jks = Vec<(Mat<f64>, Mat<f64>)>;

/// Densities of all channels and their J and K.
#[derive(Clone)]
pub(super) struct Known {
    pub d: Vec<Mat<f64>>,
    pub jk: Jks,
}

impl Known {
    /// Those of no electrons.
    pub fn nothing(n: usize, channels: usize) -> Known {
        let zero = || Mat::zeros(n, n);
        Known { d: (0..channels).map(|_| zero()).collect(), jk: (0..channels).map(|_| (zero(), zero())).collect() }
    }

    /// Adds J and K of the change that leads to the densities `d`.
    pub fn advance(&mut self, d: Vec<Mat<f64>>, change: Jks) {
        self.d = d;
        for ((j, k), (dj, dk)) in self.jk.iter_mut().zip(change) {
            *j += dj;
            *k += dk;
        }
    }
}

/// The electronic energy: one- and two-electron part.
#[derive(Clone, Copy)]
pub(super) struct Energy {
    pub one: f64,
    pub two: f64,
}

/// a − b, channel by channel.
pub(super) fn minus(a: &[Mat<f64>], b: &[Mat<f64>]) -> Vec<Mat<f64>> {
    a.iter().zip(b).map(|(a, b)| a - b).collect()
}

/// w C_o C_oᵀ over the first `nocc` orbitals.
pub(crate) fn density(c: &Mat<f64>, nocc: usize, weight: f64) -> Mat<f64> {
    let co = c.subcols(0, nocc);
    co * co.transpose() * Scale(weight)
}

/// A determinant but for its orbitals, which come as sets (two for UHF, else one).
#[derive(Clone, Copy)]
pub(super) struct Determinant<'a> {
    pub h: &'a Mat<f64>,
    pub enuc: f64,
    /// Occupied orbitals of every channel.
    pub nocc: &'a [usize],
}

impl Determinant<'_> {
    /// The densities of the orbitals `cs`.
    pub fn densities(&self, cs: &[Mat<f64>]) -> Vec<Mat<f64>> {
        let w = weight(self.nocc.len());
        self.nocc.iter().enumerate().map(|(c, &n)| density(&cs[c.min(cs.len() - 1)], n, w)).collect()
    }

    /// J and K of the densities (or their changes) `d`; channels without electrons take no build.
    pub fn build(
        &self,
        d: &[Mat<f64>],
        mut jk: impl FnMut(&Mat<f64>) -> Result<(Mat<f64>, Mat<f64>), String>,
    ) -> Result<Jks, String> {
        let zero = || Mat::zeros(self.h.nrows(), self.h.nrows());
        d.iter().zip(self.nocc).map(|(d, &n)| if n > 0 { jk(d) } else { Ok((zero(), zero())) }).collect()
    }

    pub fn focks(&self, jks: &Jks) -> Vec<Mat<f64>> {
        let mut hj = jks[0].0.clone();
        for (j, _) in &jks[1..] {
            hj += j;
        }
        hj += self.h;
        let share = Scale(1.0 / weight(self.nocc.len()));
        jks.iter().map(|(_, k)| &hj - k * share).collect()
    }

    pub fn energy(&self, d: &[Mat<f64>], f: &[Mat<f64>]) -> Energy {
        let one = d.iter().map(|d| dot(d, self.h)).sum::<f64>();
        let two = 0.5 * d.iter().zip(f).map(|(d, f)| dot(d, &(f - self.h))).sum::<f64>();
        Energy { one, two }
    }

    pub fn total(&self, d: &[Mat<f64>], f: &[Mat<f64>]) -> f64 {
        let e = self.energy(d, f);
        e.one + e.two + self.enuc
    }

    /// The orbitals `cs` rotated by exp(κ − κᵀ), and the change of the densities. With
    /// W = exp(κ − κᵀ) − 1 the latter is w C (W_o 1_oᵀ + 1_o W_oᵀ + W_o W_oᵀ) Cᵀ: no difference of
    /// two densities, so it keeps its digits however small the rotation.
    pub fn step(&self, cs: &[Mat<f64>], k: &[Mat<f64>]) -> (Vec<Mat<f64>>, Vec<Mat<f64>>) {
        let cw: Vec<Mat<f64>> = cs.iter().zip(k).map(|(c, k)| c * expm1(&antisym(k))).collect();
        let change = |(c, &n): (usize, &usize)| {
            let s = c.min(cs.len() - 1);
            let (co, wo) = (cs[s].subcols(0, n), cw[s].subcols(0, n));
            let x = wo * co.transpose();
            (&x + x.transpose() + wo * wo.transpose()) * Scale(weight(self.nocc.len()))
        };
        let change = self.nocc.iter().enumerate().map(change).collect();
        (cs.iter().zip(&cw).map(|(c, w)| c + w).collect(), change)
    }
}

/// exp(A) − 1 by scaling and squaring with a Taylor series (A small, antisymmetric: exp(A) is
/// orthogonal to machine precision). Without the 1, small rotations keep all their digits.
fn expm1(a: &Mat<f64>) -> Mat<f64> {
    let n = a.nrows();
    let norm = (0..n).map(|i| (0..n).map(|j| a[(i, j)].abs()).sum::<f64>()).fold(0.0, f64::max);
    let squarings = if norm > 0.5 { (norm / 0.5).log2().ceil() as i32 } else { 0 };
    let a = a * faer::Scale(0.5f64.powi(squarings));
    let mut e = Mat::<f64>::zeros(n, n);
    let mut term = Mat::<f64>::identity(n, n);
    for k in 1..=12 {
        term = &term * &a * faer::Scale(1.0 / k as f64);
        e += &term;
    }
    for _ in 0..squarings {
        e = &e * &e + &e * faer::Scale(2.0);
    }
    e
}
