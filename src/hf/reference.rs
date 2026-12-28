//! What the SCF iteration (`scf.rs`) does differently for closed shells (RHF), UHF and ROHF: which
//! matrices it diagonalizes and which of their eigenvectors it occupies. One small function per
//! step, so that a reference is changed or added here alone.
//!
//! All have densities D_c and Fock matrices F_c per channel (`orbitals.rs`): the total density of a
//! closed shell, Dα and Dβ of an open one.
//!
//! RHF: the orbitals are the eigenvectors of F, the lowest doubly occupied.
//!
//! UHF: separate orbitals per spin, each the eigenvectors of its Fock matrix; DIIS extrapolates
//! the pair (Fα, Fβ) on the pair of commutators.
//!
//! ROHF: one set of orbitals, the lowest nβ doubly occupied (closed, c), the next nα − nβ singly
//! (open, o, spin α), the rest empty (virtual, v). The energy is stationary when the off-diagonal
//! blocks of Roothaan's effective Fock matrix vanish (in the current orbitals):
//!
//! |   | c  | o  | v  |
//! |---|----|----|----|
//! | c | Fc | Fβ | Fc |
//! | o | Fβ | Fc | Fα |
//! | v | Fc | Fα | Fc |
//!
//! with Fc = (Fα + Fβ)/2 (PySCF's choice of the diagonal blocks, so orbital energies compare).
//! The orbitals are its eigenvectors (occupied as [`rohf_occupation`] says); DIIS works on it with
//! the commutator against Dα + Dβ, whose orthogonalized elements are the orbital gradient on the
//! c–o, c–v and o–v rotations.

use faer::{Mat, Scale};

use super::linalg::{dot, eigh};
use super::orthogonalize;
use crate::input::{Molecule, Reference};

/// Eigenvalues (ascending within each level of occupation) and orbitals.
pub(super) type Solved = (Vec<f64>, Mat<f64>);

/// The reference of an SCF and the occupied orbitals of its channels.
pub(super) struct Occupation {
    pub reference: Reference,
    /// Per channel: one of a closed shell, else those of the α and β electrons.
    pub nocc: Vec<usize>,
}

impl Occupation {
    pub fn of(mol: &Molecule) -> Occupation {
        let nocc = match mol.reference {
            Reference::Restricted => vec![mol.nalpha()],
            Reference::Unrestricted | Reference::RestrictedOpen => vec![mol.nalpha(), mol.nbeta()],
        };
        Occupation { reference: mol.reference, nocc }
    }

    /// The matrix each set of orbitals is made from: the Fock matrices, or ROHF's effective one in
    /// the orbitals `c` of the density (the mean of both if it has none, as the first guess).
    pub fn effective(&self, c: Option<&Mat<f64>>, f: &[Mat<f64>], s: &Mat<f64>) -> Vec<Mat<f64>> {
        match (self.reference, c) {
            (Reference::RestrictedOpen, Some(c)) => vec![roothaan(c, f, s, self.nocc[0], self.nocc[1])],
            (Reference::RestrictedOpen, None) => vec![(&f[0] + &f[1]) * Scale(0.5)],
            _ => f.to_vec(),
        }
    }

    /// The densities the matrices of [`Self::effective`] commute with at the solution.
    pub fn commuting(&self, d: &[Mat<f64>]) -> Vec<Mat<f64>> {
        match self.reference {
            Reference::RestrictedOpen => vec![&d[0] + &d[1]],
            _ => d.to_vec(),
        }
    }

    /// The orbitals of every set, the occupied ones first, from the matrices of
    /// [`Self::effective`] (or their extrapolation) and the Fock matrices `f`.
    pub fn orbitals(&self, x: &Mat<f64>, effective: &[Mat<f64>], f: &[Mat<f64>]) -> Vec<Solved> {
        let solved = effective.iter().map(|m| orthogonalize::solve(x, m));
        match self.reference {
            Reference::RestrictedOpen => {
                solved.map(|c| rohf_occupation(c, &f[0], self.nocc[0], self.nocc[1])).collect()
            }
            _ => solved.collect(),
        }
    }

    /// The same for the orbitals the densities `d` of the channels are made of, whatever levels they are.
    ///
    /// Without all of the exact exchange an electron repels itself, and in the determinant of lowest energy an empty
    /// level may lie below an occupied one or on it (atoms with open shells, C₂, the water cation). The lowest levels
    /// then have another density than the one whose levels they are.
    pub fn orbitals_of(&self, x: &Mat<f64>, s: &Mat<f64>, effective: &[Mat<f64>], d: &[Mat<f64>]) -> Vec<Solved> {
        let sx = s * x;
        let sets = effective.iter().zip(self.commuting(d)).enumerate();
        sets.map(|(set, (m, d))| {
            // The most occupied ones first, and the levels within each group of the same occupation.
            let (_, natural) = eigh(&(sx.transpose() * d * &sx * Scale(-1.0)));
            let c = x * natural;
            let mut ends = match self.reference {
                Reference::RestrictedOpen => vec![self.nocc[1], self.nocc[0]],
                _ => vec![self.nocc[set]],
            };
            ends.push(c.ncols());
            let (mut energies, mut out, mut first) = (Vec::new(), c.clone(), 0);
            for end in ends {
                if end > first {
                    let group = c.subcols(first, end - first);
                    let (e, u) = eigh(&(group.transpose() * m * group));
                    out.subcols_mut(first, end - first).copy_from(group * u);
                    energies.extend(e);
                }
                first = end;
            }
            (energies, out)
        })
        .collect()
    }

    /// Whether an empty orbital of `solved` lies below an occupied one of its set.
    pub fn has_holes(&self, solved: &[Solved]) -> bool {
        let hole = |(set, (e, _)): (usize, &Solved)| {
            let n = self.nocc[set];
            // (ROHF's effective matrix has no levels to compare.)
            self.reference != Reference::RestrictedOpen && n > 0 && n < e.len() && e[n] < e[n - 1]
        };
        solved.iter().enumerate().any(hole)
    }

    /// Settles which of degenerate orbitals the first occupied ones of an open shell are, where the
    /// α and the β electrons each fill only part of a degenerate level, and not of the same one
    /// (stretched N₂, triplet: one of πu for β, one of πg for α). `solved` are orbitals of a Fock
    /// matrix both spins share. Which orbitals of the β electrons' level are taken makes no
    /// difference by symmetry, but those of the α electrons' level relative to them do: they led to
    /// two minima 0.02 hartree apart, and rounding chose, differently for every orientation of the
    /// molecule (issue #23).
    ///
    /// Taken are the orbitals of largest Coulomb repulsion with those of the β electrons, which
    /// `coulomb` gives the potential of. It is a rule the orientation does not enter, not a search
    /// for the lowest minimum: of 13 triplets (ROHF/def2-SVP; N₂ at 1.6–2.6 Å, P₂, As₂, O₂, B₂, Si₂)
    /// it led lower than the smallest repulsion in 7 (by up to 0.04 hartree), to the same minimum in
    /// 4, and higher in 2 (N₂ at 2.6 Å by 0.04, P₂ at 2.4 Å by 0.007).
    pub fn align(
        &self,
        solved: &mut [Solved],
        coulomb: impl FnOnce(&Mat<f64>) -> Result<Mat<f64>, String>,
    ) -> Result<(), String> {
        let &[na, nb] = self.nocc.as_slice() else { return Ok(()) };
        let (Some(beta), Some(alpha)) = (cut_level(&solved[0].0, nb), cut_level(&solved[0].0, na)) else {
            return Ok(());
        };
        if beta == alpha {
            return Ok(());
        }
        let cb = solved[solved.len() - 1].1.subcols(beta.start, nb - beta.start);
        let j = coulomb(&(cb * cb.transpose()))?;
        let c = &mut solved[0].1;
        let level = c.subcols(alpha.start, alpha.len()).to_owned();
        // The largest first.
        let (_, y) = eigh(&(level.transpose() * j * &level * Scale(-1.0)));
        c.subcols_mut(alpha.start, alpha.len()).copy_from(level * y);
        Ok(())
    }

    /// Whether the matrices of [`Self::effective`] are derivatives of the energy, as ADIIS needs.
    pub fn variational(&self) -> bool {
        self.reference != Reference::RestrictedOpen
    }

    /// The gap between the frontier orbitals of a closed shell, which tells whether its stability is
    /// in doubt (`second_order::CLOSED_GAP`); `None` for open shells, whose gaps do not tell.
    pub fn gap(&self, solved: &[Solved]) -> Option<f64> {
        let (n, eps) = (self.nocc[0], &solved[0].0);
        (self.reference == Reference::Restricted).then(|| match (n.checked_sub(1), eps.get(n)) {
            (Some(homo), Some(lumo)) => lumo - eps[homo],
            _ => f64::INFINITY,
        })
    }

    /// ⟨S²⟩ of the determinant.
    pub fn s2(&self, solved: &[Solved], s: &Mat<f64>) -> f64 {
        let (na, nb) = (self.nocc[0], self.nocc[self.nocc.len() - 1]);
        match solved {
            [(_, ca), (_, cb)] => spin_square(ca, cb, s, na, nb),
            _ => 0.25 * ((na - nb) * (na - nb + 2)) as f64,
        }
    }
}

/// Orbital energies closer than this (hartree) belong to one degenerate level (grids split them by
/// about 1e-5).
const DEGENERATE: f64 = 1e-4;

/// The degenerate level of the energies `eps` (ascending) that `n` electrons fill only in part.
fn cut_level(eps: &[f64], n: usize) -> Option<std::ops::Range<usize>> {
    let same = |p: usize| eps[p] - eps[p - 1] < DEGENERATE;
    if n == 0 || n >= eps.len() || !same(n) {
        return None;
    }
    let start = (1..n).rev().find(|&p| !same(p)).unwrap_or(0);
    let end = (n + 1..eps.len()).find(|&p| !same(p)).unwrap_or(eps.len());
    Some(start..end)
}

/// Roothaan's effective Fock matrix (AO basis, see the module comment) for orbitals `c`, the
/// first `nb` doubly and the next `na − nb` singly occupied: in the orbitals' own basis the blocks
/// of Cᵀ F_σ C, brought back with S C (Cᵀ S C = 1).
fn roothaan(c: &Mat<f64>, f: &[Mat<f64>], s: &Mat<f64>, na: usize, nb: usize) -> Mat<f64> {
    let (fa, fb) = (c.transpose() * &f[0] * c, c.transpose() * &f[1] * c);
    let block = |p: usize| (p >= nb) as usize + (p >= na) as usize;
    let mo = Mat::from_fn(c.ncols(), c.ncols(), |p, q| match (block(p), block(q)) {
        (0, 1) | (1, 0) => fb[(p, q)],
        (1, 2) | (2, 1) => fa[(p, q)],
        _ => 0.5 * (fa[(p, q)] + fb[(p, q)]),
    });
    let sc = s * c;
    &sc * mo * sc.transpose()
}

/// ROHF occupation of the eigenvectors `c` (eigenvalues `eps`, ascending) of the effective Fock
/// matrix: the lowest `nb` are doubly occupied; of the others the `na − nb` lowest in the energy of
/// the α electrons (Cᵀ Fα C) are singly occupied, since the effective matrix gives the open shell
/// the mean of its α and β energies. (Aufbau on the effective eigenvalues instead finds excited
/// states of NH₂ and H₂O⁺; this is PySCF's rule.) Orbitals are ordered closed, open, virtual,
/// each by energy.
fn rohf_occupation((eps, c): Solved, fa: &Mat<f64>, na: usize, nb: usize) -> Solved {
    let nmo = eps.len();
    let fc = fa * &c;
    let ea = |p: usize| (0..c.nrows()).map(|mu| c[(mu, p)] * fc[(mu, p)]).sum::<f64>();
    let mut rest: Vec<(f64, usize)> = (nb..nmo).map(|p| (ea(p), p)).collect();
    rest.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut open: Vec<usize> = rest[..na - nb].iter().map(|&(_, p)| p).collect();
    open.sort_unstable();
    let order: Vec<usize> =
        (0..nb).chain(open.iter().copied()).chain((nb..nmo).filter(|p| !open.contains(p))).collect();
    (order.iter().map(|&p| eps[p]).collect(), Mat::from_fn(c.nrows(), nmo, |mu, k| c[(mu, order[k])]))
}

/// ⟨S²⟩ of a UHF determinant: S_z(S_z + 1) + nβ − Σ_ij |⟨iα|jβ⟩|².
fn spin_square(ca: &Mat<f64>, cb: &Mat<f64>, s: &Mat<f64>, na: usize, nb: usize) -> f64 {
    let sz = 0.5 * (na - nb) as f64;
    let o = ca.subcols(0, na).transpose() * s * cb.subcols(0, nb);
    sz * (sz + 1.0) + nb as f64 - dot(&o, &o)
}
