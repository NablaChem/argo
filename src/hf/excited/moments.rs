//! What is made of the amplitudes of excited states at little cost: transition moments, one-electron integrals with X + Y
//! (length) or X − Y (velocity, rotation), and ⟨S²⟩.

use faer::Mat;

use super::{Spin, State, Transition};
use crate::hf::ScfResult;
use crate::hf::linalg::dot;
use crate::input::Molecule;
use crate::integrals::{Basis, moments, overlap};

/// The integrals of the moments between empty and occupied orbitals.
pub struct Moments {
    /// Per operator (length, velocity, rotation), direction and channel: ⟨i|…|a⟩ as empty × occupied.
    blocks: [[Vec<Mat<f64>>; 3]; 3],
    /// Unrestricted orbitals: the overlap of α with β orbitals, how many of each are occupied, ⟨S²⟩ of the ground state.
    spin: Option<(Mat<f64>, [usize; 2], f64)>,
}

impl Moments {
    pub fn new(mol: &Molecule, basis: &Basis, r: &ScfResult) -> Moments {
        let centre = crate::prop::charge_centre(mol);
        let [gradient, rotation] = moments::gradient_and_rotation(basis, centre);
        let blocks = [moments::dipole(basis, centre), gradient, rotation].map(|m| {
            m.map(|m| {
                let block = |(c, no): (&Mat<f64>, usize)| {
                    // ⟨a|M|i⟩ᵀ = ⟨i|Mᵀ|a⟩.
                    c.subcols(no, c.ncols() - no).transpose() * (m.transpose() * c.subcols(0, no))
                };
                r.channels().into_iter().map(block).collect()
            })
        });
        let spin = match r.channels()[..] {
            [(ca, na), (cb, nb)] => Some((ca.transpose() * (overlap(basis) * cb), [na, nb], r.s2)),
            _ => None,
        };
        Moments { blocks, spin }
    }

    /// Those of a state of X + Y = `plus` and X − Y = `minus`.
    pub fn of(&self, spin: Spin, plus: &[Mat<f64>], minus: &[Mat<f64>]) -> Transition {
        // The singlet is (αα + ββ)/√2, the triplet has none.
        let factor = match spin {
            Spin::Singlet => std::f64::consts::SQRT_2,
            Spin::Mixed => 1.0,
            Spin::Triplet => return Transition::default(),
        };
        let with = |blocks: &[Vec<Mat<f64>>; 3], x: &[Mat<f64>]| {
            std::array::from_fn(|k| factor * blocks[k].iter().zip(x).map(|(b, x)| dot(b, x)).sum::<f64>())
        };
        let [length, velocity, rotation] = &self.blocks;
        Transition { length: with(length, plus), velocity: with(velocity, minus), rotation: with(rotation, minus) }
    }

    pub fn state(&self, spin: Spin, energy: f64, plus: Vec<Mat<f64>>, minus: Vec<Mat<f64>>) -> State {
        let s2 = self.s2(&plus, &minus);
        State { spin, energy, transition: self.of(spin, &plus, &minus), plus, minus, s2 }
    }

    /// ⟨S²⟩ of the single excitations X, normalized (in TD-HF this neglects the de-excitations Y).
    ///
    /// S² = S_z (S_z + 1) + N_β − W, W = Σ S_ps S_qr a†_pα a_qα a†_rβ a_sβ with the overlaps S of α and β orbitals:
    /// an interaction of electrons of opposite spin, whose expectation value changes from the ground state's by
    ///
    ///   Σ_σ [tr(X_σᵀ h_σ X_σ) − tr(X_σ h_σ X_σᵀ)] + 2 Σ X_ai S_ab X_bj S_ij,  h_α = S_o S_oᵀ, h_β likewise.
    fn s2(&self, plus: &[Mat<f64>], minus: &[Mat<f64>]) -> Option<f64> {
        let (s, [na, nb], ground) = self.spin.as_ref()?;
        let x: Vec<Mat<f64>> = plus.iter().zip(minus).map(|(p, m)| (p + m) * faer::Scale(0.5)).collect();
        let norm: f64 = x.iter().map(|x| dot(x, x)).sum();
        let one = |x: &Mat<f64>, so: Mat<f64>| {
            let no = x.ncols();
            let (oo, vv) = (so.subrows(0, no), so.subrows(no, so.nrows() - no));
            let (particle, hole) = (vv.transpose() * x, x * oo);
            dot(&particle, &particle) - dot(&hole, &hole)
        };
        let alpha = one(&x[0], s.subcols(0, *nb).to_owned());
        let beta = one(&x[1], s.subrows(0, *na).transpose().to_owned());
        let (vv, oo) = (s.submatrix(*na, *nb, s.nrows() - na, s.ncols() - nb), s.submatrix(0, 0, *na, *nb));
        let both = 2.0 * dot(&(vv.transpose() * &x[0] * oo), &x[1]);
        Some(ground - (alpha + beta + both) / norm)
    }
}
