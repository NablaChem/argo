//! First densities from solutions at other geometries, for optimizations and other walks over a
//! surface.
//!
//! The matrices D S of nearby geometries change smoothly with the atoms (the density itself is tied
//! to basis functions that move). So the new geometry is written as a combination of the earlier
//! ones, x ≈ Σ aₖ xₖ with Σ aₖ = 1 (as Polack, Mikhalev, Dusson, Stamm, Lipparini, Mol. Phys. 118, e1779834
//! (2020), 10.1080/00268976.2020.1779834, do with descriptors of the geometry), and the same combination of the DₖSₖ is applied to the
//! occupied orbitals C of the nearest one (as in the always stable predictor-corrector of Kolafa, J. Comput. Chem. 25, 335 (2004), in
//! molecular dynamics, there with coefficients of equal time steps):
//!
//! C' = Σₖ aₖ Dₖ Sₖ C,  made orthonormal in the new overlap matrix.
//!
//! That is a determinant with the right number of electrons, of every spin, whatever the coefficients
//! are. It costs products of n × n_occ matrices.

use crate::papers::{Paper, used};
use std::collections::VecDeque;

use faer::{Mat, Scale};

use super::ScfResult;
use super::linalg::eigh;
use super::orbitals::weight;
use crate::input::Molecule;
use crate::integrals::{Basis, overlap};
use crate::xc::Functional;

/// Geometries used at most.
const DEPTH: usize = 8;
/// Weight of the size of the coefficients against the distance left to the new geometry, relative to
/// the distances between the known ones: components of the walk smaller than this are noise.
const DAMPING: f64 = 1e-4;

/// First densities of an SCF, one per channel (`orbitals.rs`), from a solution elsewhere.
pub struct Guess {
    pub densities: Vec<Mat<f64>>,
    /// Occupied orbitals of the first channel.
    pub nocc: usize,
    /// The functional of the solution it comes from (none: Hartree-Fock).
    pub functional: Option<&'static Functional>,
    /// The solution it comes from was found to be a minimum: the stability is not analysed again.
    pub analysed: bool,
    /// It has a soft mode (`ScfResult::soft`).
    pub soft: bool,
}

pub(super) struct Known {
    x: Vec<f64>,
    /// Per channel: the occupied orbitals C and Cᵀ S.
    channels: Vec<(Mat<f64>, Mat<f64>)>,
    soft: bool,
}

/// Solutions at earlier geometries of one molecule, all of one method.
#[derive(Default)]
pub struct Restart {
    /// Their functional (none: Hartree-Fock).
    functional: Option<&'static Functional>,
    pub(super) known: VecDeque<Known>,
}

fn flat(mol: &Molecule) -> Vec<f64> {
    mol.coords_bohr.iter().flatten().copied().collect()
}

fn square(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).sum()
}

impl Restart {
    pub fn is_empty(&self) -> bool {
        self.known.is_empty()
    }

    pub fn clear(&mut self) {
        self.known.clear();
    }

    /// Remembers the solution `r` at the geometry of `mol`, and forgets those of another method.
    pub fn learn(&mut self, mol: &Molecule, basis: &Basis, r: &ScfResult) {
        if r.model.functional != self.functional {
            self.clear();
            self.functional = r.model.functional;
        }
        let s = overlap(basis);
        let channels = r.channels().into_iter().map(|(c, n)| {
            let c = c.subcols(0, n).to_owned();
            let cs = c.transpose() * &s;
            (c, cs)
        });
        // (Those that follow a minimum are not analysed again.)
        let soft = r.soft || self.known.front().is_some_and(|k| k.soft);
        self.known.push_front(Known { x: flat(mol), channels: channels.collect(), soft });
        self.known.truncate(DEPTH);
    }

    /// First densities at the geometry of `mol`; `None` without earlier solutions.
    pub fn guess(&self, mol: &Molecule, basis: &Basis, analysed: bool) -> Option<Guess> {
        let x = flat(mol);
        let nearest = (0..self.known.len())
            .min_by(|&a, &b| square(&self.known[a].x, &x).total_cmp(&square(&self.known[b].x, &x)))?;
        let origin = &self.known[nearest];
        let others: Vec<&Known> = (0..self.known.len()).filter(|&k| k != nearest).map(|k| &self.known[k]).collect();
        let a = coefficients(&origin.x, &others, &x);
        if !others.is_empty() {
            used(&[Paper::Polack2020, Paper::Kolafa2004]);
        }
        let s = overlap(basis);
        let channels = origin.channels.len();
        let densities = (0..channels).map(|ch| {
            let (c, _) = &origin.channels[ch];
            if c.ncols() == 0 {
                return Some(Mat::zeros(c.nrows(), c.nrows()));
            }
            let mut sum = c.clone();
            for (k, &a) in others.iter().zip(&a) {
                let (ck, cks) = &k.channels[ch];
                sum += (ck * (cks * c) - c) * Scale(a);
            }
            let (e, u) = eigh(&(sum.transpose() * &s * &sum));
            if e[0] < 1e-3 {
                return None;
            }
            // D = C' (C'ᵀ S C')⁻¹ C'ᵀ
            let cu = &sum * u;
            let half = Mat::from_fn(cu.nrows(), cu.ncols(), |i, k| cu[(i, k)] / e[k].sqrt());
            Some(&half * half.transpose() * Scale(weight(channels)))
        });
        let densities = densities.collect::<Option<Vec<_>>>()?;
        Some(Guess {
            densities,
            nocc: origin.channels[0].0.ncols(),
            functional: self.functional,
            analysed,
            soft: origin.soft,
        })
    }
}

/// The coefficients aₖ of the steps xₖ − origin whose sum is nearest to x − origin.
fn coefficients(origin: &[f64], others: &[&Known], x: &[f64]) -> Vec<f64> {
    let n = others.len();
    if n == 0 {
        return Vec::new();
    }
    let steps: Vec<Vec<f64>> = others.iter().map(|k| k.x.iter().zip(origin).map(|(a, b)| a - b).collect()).collect();
    let step: Vec<f64> = x.iter().zip(origin).map(|(a, b)| a - b).collect();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let (e, u) = eigh(&Mat::from_fn(n, n, |i, j| dot(&steps[i], &steps[j])));
    let floor = DAMPING * e[n - 1].max(1e-12);
    let b: Vec<f64> = steps.iter().map(|s| dot(s, &step)).collect();
    (0..n)
        .map(|i| {
            (0..n).map(|k| u[(i, k)] * (0..n).map(|j| u[(j, k)] * b[j]).sum::<f64>() / (e[k].max(0.0) + floor)).sum()
        })
        .collect()
}
