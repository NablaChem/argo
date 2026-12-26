//! A small model of A for the excitations of the lowest orbital energy differences, to start from and to correct with.
//!
//! Orbital energy differences alone are far from excitation energies: the attraction of the electron and the hole,
//! −(ab|ij), is a few eV, and mixes excitations of similar energies. Most of it is that of charges, which very few
//! auxiliary functions describe: one s function per atom, and one p function but for H and He (Zhou, Parker, J. Chem.
//! Theory Comput. (2024)). In the space of the lowest differences the matrix of the model is diagonalized once. It
//! changes how fast the states are found, not the states.

use faer::Mat;

use super::Spin;
use super::iterative::Space;
use crate::hf::jk_df::orbital_integrals;
use crate::hf::linalg::eigh;
use crate::input::Molecule;
use crate::integrals::{Basis, eri_df};
use crate::papers::{Paper, used};

/// Excitations in the model. The time of its solution grows with the third power, what it saves with less than the first.
pub const SIZE: usize = 500;
/// Exponent of the functions of an atom times its covalent radius squared.
const WIDTH: f64 = 0.2;

/// Fitted integrals over the orbitals of the lowest excitations.
pub struct Model {
    /// Excitations (channel, occupied, empty orbital among those kept) and their places in the vectors.
    excitations: Vec<(usize, usize, usize)>,
    places: Vec<usize>,
    gaps: Vec<f64>,
    /// Per channel: how many orbitals are kept, and their integrals, a matrix per auxiliary function.
    orbitals: Vec<(usize, Vec<f64>)>,
    naux: usize,
}

/// The solutions of a model for one spin.
pub struct Solved {
    pub places: Vec<usize>,
    pub energies: Vec<f64>,
    pub vectors: Mat<f64>,
}

impl Model {
    pub fn new(mol: &Molecule, basis: &Basis, space: &Space) -> Result<Model, String> {
        used(&[Paper::ZhouParker2024]);
        let gaps = &space.gaps;
        let mut order: Vec<usize> = (0..gaps.len()).collect();
        order.sort_by(|&a, &b| gaps[a].total_cmp(&gaps[b]));
        // (Degenerate excitations are all in it or none.)
        if SIZE < order.len() {
            let mut n = SIZE;
            while n > 1 && gaps[order[n]] - gaps[order[n - 1]] < 1e-5 {
                n -= 1;
            }
            order.truncate(n);
        }
        let shells: Vec<(usize, usize, f64)> = (mol.charges().into_iter().enumerate())
            .flat_map(|(a, z)| {
                let r = 0.5 * crate::opt::coords::bond_length(z, z);
                (0..=usize::from(z > 2)).map(move |l| (a, l, WIDTH / (r * r)))
            })
            .collect();
        let aux = Basis::primitives(mol, &shells);
        let t = eri_df::build(basis, &aux, 1e-8, 1.0, 0)?;
        let mut excitations = vec![(0, 0, 0); order.len()];
        let mut orbitals = Vec::new();
        for (s, (&(c, no), &(start, nv, _))) in space.channels.iter().zip(&space.parts).enumerate() {
            let mine: Vec<(usize, usize, usize)> = (order.iter().enumerate())
                .filter(|&(_, &x)| (start..start + nv * no).contains(&x))
                .map(|(k, x)| (k, (x - start) / nv, no + (x - start) % nv))
                .collect();
            let mut kept: Vec<usize> = mine.iter().flat_map(|&(_, i, a)| [i, a]).collect();
            kept.sort_unstable();
            kept.dedup();
            let place = |p: usize| kept.binary_search(&p).expect("a kept orbital");
            mine.iter().for_each(|&(k, i, a)| excitations[k] = (s, place(i), place(a)));
            let c = Mat::from_fn(c.nrows(), kept.len(), |mu, p| c[(mu, kept[p])]);
            let b = if kept.is_empty() { Vec::new() } else { orbital_integrals(&t, &[(&c, 0)])?.remove(0) };
            orbitals.push((kept.len(), b));
        }
        let gaps = order.iter().map(|&x| gaps[x]).collect();
        Ok(Model { excitations, places: order, gaps, orbitals, naux: t.naux })
    }

    /// The model's A for one spin, diagonalized.
    pub fn solve(&self, spin: Spin) -> Solved {
        let k = self.gaps.len();
        // Every pair (p, q) of kept orbitals of a channel: the vector over the auxiliary functions.
        let by_pair: Vec<Vec<f64>> = (self.orbitals.iter())
            .map(|(n, b)| (0..n * n).flat_map(|pq| (0..self.naux).map(move |x| b[x * n * n + pq])).collect())
            .collect();
        let of = |s: usize, p: usize, q: usize| &by_pair[s][(q * self.orbitals[s].0 + p) * self.naux..][..self.naux];
        let product = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let columns = crate::par::map(k, |y| {
            let (t, j, b) = self.excitations[y];
            let element = |x: usize| {
                let (s, i, a) = self.excitations[x];
                let coulomb =
                    if spin.coulomb() == 0.0 { 0.0 } else { spin.coulomb() * product(of(s, a, i), of(t, b, j)) };
                let exchange = if s == t { product(of(s, a, b), of(s, i, j)) } else { 0.0 };
                coulomb - exchange + if x == y { self.gaps[x] } else { 0.0 }
            };
            (0..=y).map(element).collect::<Vec<f64>>()
        });
        let a = Mat::from_fn(k, k, |x, y| if x <= y { columns[y][x] } else { columns[x][y] });
        let (energies, vectors) = eigh(&a);
        Solved { places: self.places.clone(), energies, vectors }
    }
}

impl Solved {
    /// The columns of `x` over excitations as those over the model's solutions, where it has them; and back.
    pub fn turned(&self, x: &Mat<f64>, back: bool) -> Mat<f64> {
        let inside = Mat::from_fn(self.places.len(), x.ncols(), |k, j| x[(self.places[k], j)]);
        let v = if back { self.vectors.as_ref() } else { self.vectors.transpose() };
        let turned = v * inside;
        let mut out = x.clone();
        for j in 0..x.ncols() {
            self.places.iter().enumerate().for_each(|(k, &i)| out[(i, j)] = turned[(k, j)]);
        }
        out
    }

    /// The energies that go with [`Self::turned`] vectors; `gaps` where the model has none.
    pub fn all_energies(&self, gaps: &[f64]) -> Vec<f64> {
        let mut out = gaps.to_vec();
        self.places.iter().zip(&self.energies).for_each(|(&i, e)| out[i] = *e);
        out
    }

    /// Divides the vector `r` by A − `shift`: by that of the model where it has one, by `gaps` − `shift` elsewhere.
    pub fn divide(&self, r: &[f64], gaps: &[f64], shift: f64) -> Vec<f64> {
        let mut out: Vec<f64> = r.iter().zip(gaps).map(|(r, g)| r / away(g - shift)).collect();
        let inside = Mat::from_fn(self.places.len(), 1, |k, _| r[self.places[k]]);
        let mut x = self.vectors.transpose() * inside;
        (0..x.nrows()).for_each(|k| x[(k, 0)] /= away(self.energies[k] - shift));
        let x = &self.vectors * x;
        self.places.iter().enumerate().for_each(|(k, &i)| out[i] = x[(k, 0)]);
        out
    }

    /// The `n` lowest solutions and those degenerate with the last, as vectors of all `m` excitations.
    pub fn lowest(&self, n: usize, m: usize) -> Mat<f64> {
        let last = self.energies[n.min(self.energies.len()) - 1] + 1e-4;
        let n = self.energies.iter().take_while(|&&e| e <= last).count();
        let mut out = Mat::zeros(m, n);
        for k in 0..n {
            self.places.iter().enumerate().for_each(|(x, &i)| out[(i, k)] = self.vectors[(x, k)]);
        }
        out
    }
}

/// `d`, but not too close to zero.
pub fn away(d: f64) -> f64 {
    if d.abs() < 1e-2 { 1e-2_f64.copysign(d) } else { d }
}
