//! The two-electron part of the orbital Hessian's diagonal, about: from atomic charges of orbitals and of their
//! products, as in Grimme's simplified Tamm-Dancoff approach (sTDA). It takes no integrals and no J/K builds, and only
//! says where the stability analysis is to look (`second_order.rs`): the eigenvalues are those of the full Hessian.
//!
//! A rotation κ_pq that moves n electrons has the curvature n (F_pp − F_qq) + 2 n² (pq|pq) − n a [(pp|qq) + (pq|pq)],
//! a the share of exact exchange (the response of a functional is left out). The energies of the orbitals alone can be
//! far off: 1.01 hartree for the rotation of stretched triplet N₂ about its bond, whose curvature is 0.05 (issue #80).

use faer::Mat;

use super::orbitals::Orbitals;
use crate::integrals::Basis;
use crate::papers::{Paper, used};
use crate::prop::populations::{atoms, root};

/// A free pair: its curvature, set, and orbitals p and q.
pub(super) type Pair = (f64, usize, usize, usize);

/// The repulsion of two unit charges on one atom (hartree), for all elements: only the order of the pairs counts, and
/// 0.5 and 0.6 did equally well for H, C, N and O.
const ON_ATOM: f64 = 0.5;
/// (pq|pq) is worked out for this many pairs per function, those that can have the lowest curvature: its work grows
/// with the third power of the size, as that of a density.
const PAIRS_PER_FUNCTION: usize = 10;

/// Where the functions are.
pub(super) struct Centers<'a> {
    basis: &'a Basis,
    overlap: &'a Mat<f64>,
}

impl<'a> Centers<'a> {
    pub fn new(basis: &'a Basis, overlap: &'a Mat<f64>) -> Self {
        Centers { basis, overlap }
    }

    /// The pairs of `o` that can have the lowest curvatures, sorted by them, from `pairs` with those without
    /// two-electron part.
    pub fn lowest(&self, o: &Orbitals, pairs: &[Pair]) -> Vec<Pair> {
        used(&[Paper::Grimme2013, Paper::Ohno1964, Paper::Lowdin1950]);
        let of = atoms(self.basis);
        let natm = of.iter().max().map_or(0, |a| a + 1);
        let mut at = vec![[0.0; 3]; natm];
        self.basis.shells.iter().for_each(|s| at[s.atom] = s.center);
        // Ohno's repulsion of charges on two atoms.
        let repulsion = Mat::from_fn(natm, natm, |a, b| {
            let r2: f64 = (0..3).map(|x| (at[a][x] - at[b][x]).powi(2)).sum();
            (r2 + ON_ATOM.powi(-2)).sqrt().recip()
        });
        let root = root(self.overlap);
        // Per set: its orbitals over Löwdin's functions, their charges, and the potentials of these.
        let sets: Vec<_> = (o.sets.iter())
            .map(|&c| {
                let c = &root * c;
                let mut charges = Mat::<f64>::zeros(natm, c.ncols());
                for p in 0..c.ncols() {
                    of.iter().enumerate().for_each(|(m, &a)| charges[(a, p)] += c[(m, p)] * c[(m, p)]);
                }
                let potentials = &repulsion * &charges;
                (c, charges, potentials)
            })
            .collect();
        let exchange = o.exchange();
        let by_curvature = |a: &Pair, b: &Pair| a.0.total_cmp(&b.0);
        // (pq|pq) only adds: without it these are lower bounds.
        let mut lowest: Vec<Pair> = (pairs.iter())
            .map(|&(d, s, p, q)| {
                let (_, charges, potentials) = &sets[s];
                let coulomb: f64 = (0..natm).map(|a| charges[(a, p)] * potentials[(a, q)]).sum();
                (d - o.moved(s, p, q) * exchange * coulomb, s, p, q)
            })
            .collect();
        lowest.sort_by(by_curvature);
        lowest.truncate(PAIRS_PER_FUNCTION * self.basis.nbf);
        let mut t = vec![0.0; natm];
        for (d, s, p, q) in &mut lowest {
            let c = &sets[*s].0;
            t.fill(0.0);
            of.iter().enumerate().for_each(|(m, &a)| t[a] += c[(m, *p)] * c[(m, *q)]);
            let own: f64 = (0..natm).map(|a| t[a] * (0..natm).map(|b| repulsion[(a, b)] * t[b]).sum::<f64>()).sum();
            let n = o.moved(*s, *p, *q);
            *d += (2.0 * n * n - n * exchange) * own;
        }
        lowest.sort_by(by_curvature);
        lowest
    }
}
