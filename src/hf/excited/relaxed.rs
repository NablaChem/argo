//! The densities that the energy of an excited state responds with: what its gradient, and any first-order property of
//! it, is made of.
//!
//! The excitation energy ω of a normalized state is stationary in its amplitudes, not in the orbitals. With
//! b⁺ = X + Y, b⁻ = X − Y, S = C_v b⁺ C_oᵀ + h.c. and T = C_v b⁻ C_oᵀ − h.c. per channel (`iterative.rs`),
//!
//!   ω = tr(P₀ F) + ¼ c tr(S J[S]) − ¼ tr(S K[S]) − ¼ tr(Tᵀ K[T]),
//!
//! P₀ = ½ (b⁺ b⁺ᵀ + b⁻ b⁻ᵀ) over the empty and minus the same over the occupied orbitals. Adding Σ Z_ai F_ai, zero at
//! the solution, with (A + B) Z = −∂ω/∂κ makes it stationary in the orbitals too (Furche, Ahlrichs, J. Chem. Phys. 117,
//! 7433 (2002)). P = P₀ + ½ (Z + Zᵀ) is the difference of the densities of the state and the ground state, and
//! W = ¼ (Λ + Λᵀ) with Λ_pq = ∂L/∂κ_pq the energy-weighted one. As E₂[D + P] − E₂[D] − E₂[P] = tr(P G[D]), all
//! two-electron terms of ground state and excitation are quadratic in one density each: [`Relaxed::forms`].

use faer::{Mat, Scale};

use super::iterative::{Built, Space};
use super::model::Solved;
use super::{Spin, State};
use crate::papers::{Paper, used};

/// The densities of a channel, of both electrons of its orbitals.
pub struct ChannelDensities {
    pub ground: Mat<f64>,
    pub difference: Mat<f64>,
    pub symmetric: Mat<f64>,
    pub antisymmetric: Mat<f64>,
}

pub struct Relaxed {
    pub channels: Vec<ChannelDensities>,
    /// The energy-weighted density of the excitation.
    pub energy_weighted: Mat<f64>,
    /// The factor of the Coulomb terms of the state.
    coulomb: f64,
}

/// Quadratic forms of the two-electron energy: Σ f tr(A J[A]) and Σ f tr(Bᵀ K[B]).
pub struct Forms {
    pub coulomb: Vec<(Mat<f64>, f64)>,
    /// Symmetric or antisymmetric.
    pub exchange: Vec<(Mat<f64>, f64)>,
}

impl Relaxed {
    /// The forms of the energy of the state, ground state included.
    pub fn forms(&self) -> Forms {
        let total = |of: fn(&ChannelDensities) -> &Mat<f64>| {
            let first = of(&self.channels[0]).clone();
            self.channels[1..].iter().fold(first, |sum, c| sum + of(c))
        };
        let (ground, difference) = (total(|c| &c.ground), total(|c| &c.difference));
        let mut coulomb = vec![(ground + &difference, 0.5), (difference, -0.5)];
        if self.coulomb != 0.0 {
            coulomb.push((total(|c| &c.symmetric), 0.25 * self.coulomb));
        }
        // (Exchange is between electrons of the same spin.)
        let each = 0.5 / crate::hf::orbitals::weight(self.channels.len());
        let of = |c: &ChannelDensities| {
            [
                (&c.ground + &c.difference, -each),
                (c.difference.clone(), each),
                (c.symmetric.clone(), -0.25),
                (c.antisymmetric.clone(), -0.25),
            ]
        };
        Forms { coulomb, exchange: self.channels.iter().flat_map(of).collect() }
    }
}

/// Per channel a pair (U, V) that stands for U Vᵀ + V Uᵀ and U Vᵀ − V Uᵀ.
pub type Factors = Vec<(Mat<f64>, Mat<f64>)>;

/// Largest residual of Z relative to the right-hand side: the energy is stationary in it, gradients are linear.
const RESIDUAL: f64 = 1e-2;
const MAX_ITERATIONS: usize = 60;

/// The densities of `state`. `build` makes J and K of [`Factors`]; `plus` the two-electron part of (A + B) b for
/// singlets (or unrestricted orbitals), whose `model` it is solved with; to the residual `tol`.
pub fn relax(
    space: &Space,
    energies: &[&[f64]],
    state: &State,
    model: &Solved,
    tol: f64,
    build: &mut dyn FnMut(&Factors) -> Result<Vec<Built>, String>,
    plus: &mut dyn FnMut(&Mat<f64>) -> Result<Mat<f64>, String>,
) -> Result<Relaxed, String> {
    used(&[Paper::FurcheAhlrichs2002]);
    let nc = space.channels.len();
    let weight = crate::hf::orbitals::weight(nc);
    let orbitals = |s: usize| {
        let (c, no) = space.channels[s];
        (c.subcols(0, no), c.subcols(no, c.ncols() - no))
    };
    let excited =
        |b: &[Mat<f64>]| -> Factors { (0..nc).map(|s| (orbitals(s).1 * &b[s], orbitals(s).0.to_owned())).collect() };
    // Per channel M over the orbitals.
    let to_mo = |s: usize, m: &Mat<f64>| {
        let c = space.channels[s].0;
        c.transpose() * (m * c)
    };
    let sum_j = |built: &[Built]| built[1..].iter().fold(built[0].j.clone(), |sum, b| sum + &b.j);
    // Over all orbitals: the blocks (empty, occupied) `x` and (occupied, empty) `y`ᵀ.
    let off_diagonal = |s: usize, x: &Mat<f64>, sign: f64| {
        let (no, n) = (space.channels[s].1, space.channels[s].0.ncols());
        Mat::from_fn(n, n, |p, q| match (p >= no, q >= no) {
            (true, false) => x[(p - no, q)],
            (false, true) => sign * x[(q - no, p)],
            _ => 0.0,
        })
    };
    // 2 ε P + 2 w G[P] on the occupied columns, from J and K of P and P over the orbitals `p`.
    let of_fock = |built: &[Built], p: &[Mat<f64>]| -> Vec<Mat<f64>> {
        let j = sum_j(built);
        (0..nc)
            .map(|s| {
                let g = to_mo(s, &(&j - &built[s].k * Scale(1.0 / weight)));
                let no = space.channels[s].1;
                Mat::from_fn(g.nrows(), g.ncols(), |a, b| {
                    2.0 * energies[s][a] * p[s][(a, b)] + if b < no { 2.0 * weight * g[(a, b)] } else { 0.0 }
                })
            })
            .collect()
    };

    let (up, um) = (excited(&state.plus), excited(&state.minus));
    // P₀ over the orbitals and as factors.
    let mut p: Vec<Mat<f64>> = Vec::new();
    let mut f0: Factors = Vec::new();
    for s in 0..nc {
        let (bp, bm) = (&state.plus[s], &state.minus[s]);
        let half = Scale(0.5);
        let oo = (bp.transpose() * bp + bm.transpose() * bm) * half;
        let vv = (bp * bp.transpose() + bm * bm.transpose()) * half;
        let (no, n) = (space.channels[s].1, space.channels[s].0.ncols());
        p.push(Mat::from_fn(n, n, |p, q| match (p >= no, q >= no) {
            (true, true) => vv[(p - no, q - no)],
            (false, false) => -oo[(p, q)],
            _ => 0.0,
        }));
        let (co, _) = orbitals(s);
        let quarter = Scale(0.25);
        let left = [&up[s].0 * quarter, &um[s].0 * quarter, (co * oo) * Scale(-0.5)];
        f0.push((
            crate::hf::linalg::side_by_side(&left),
            crate::hf::linalg::side_by_side(&[up[s].0.clone(), um[s].0.clone(), co.to_owned()]),
        ));
    }
    let mut lambda = of_fock(&build(&f0)?, &p);
    {
        let (of_plus, of_minus) = (build(&up)?, build(&um)?);
        let j = sum_j(&of_plus) * Scale(state.spin.coulomb());
        for s in 0..nc {
            let v = to_mo(s, &(&j - &of_plus[s].k));
            let k = to_mo(s, &of_minus[s].antisymmetric);
            lambda[s] += v * off_diagonal(s, &state.plus[s], 1.0) + k * off_diagonal(s, &state.minus[s], -1.0);
        }
    }

    // (A + B) Z = −∂ω/∂κ, by conjugate gradients.
    let m = space.gaps.len();
    let mut r = Mat::<f64>::zeros(m, 1);
    for (s, l) in lambda.iter().enumerate() {
        let no = space.channels[s].1;
        let mut part = space.part_mut(&mut r, 0, s);
        for i in 0..part.ncols() {
            for a in 0..part.nrows() {
                part[(a, i)] = l[(i, no + a)] - l[(no + a, i)];
            }
        }
    }
    let precondition = |r: &Mat<f64>| {
        let x = model.divide(r.col_as_slice(0), &space.gaps, 0.0);
        Mat::from_fn(m, 1, |i, _| x[i])
    };
    let product = |a: &Mat<f64>, b: &Mat<f64>| crate::hf::linalg::dot(a, b);
    let goal = (RESIDUAL * tol).max(1e-10);
    let mut z = Mat::<f64>::zeros(m, 1);
    let mut d = precondition(&r);
    let mut rd = product(&r, &d);
    let mut iterations = 0;
    while r.norm_l2() > goal {
        iterations += 1;
        if iterations > MAX_ITERATIONS {
            return Err(format!(
                "the response of the orbitals to the excitation did not converge in {MAX_ITERATIONS} iterations"
            ));
        }
        let mut ad = plus(&d)?;
        (0..m).for_each(|i| ad[(i, 0)] += space.gaps[i] * d[(i, 0)]);
        let curvature = product(&d, &ad);
        if curvature <= 0.0 {
            return Err(super::dense::NO_MINIMUM.to_string());
        }
        let step = rd / curvature;
        z += &d * Scale(step);
        r -= &ad * Scale(step);
        let next = precondition(&r);
        let new = product(&r, &next);
        d = &next + &d * Scale(new / rd);
        rd = new;
    }

    // Z's part of P and Λ.
    let half: Vec<Mat<f64>> = space.split(&z, 0).into_iter().map(|z| z * Scale(0.5)).collect();
    let pz: Vec<Mat<f64>> = (0..nc).map(|s| off_diagonal(s, &half[s], 1.0)).collect();
    let more = of_fock(&build(&excited(&half))?, &pz);
    let nbf = space.channels[0].0.nrows();
    let mut energy_weighted = Mat::<f64>::zeros(nbf, nbf);
    let mut channels = Vec::new();
    for s in 0..nc {
        let (c, no) = space.channels[s];
        let l = &lambda[s] + &more[s];
        energy_weighted += c * ((&l + l.transpose()) * Scale(0.25)) * c.transpose();
        let co = c.subcols(0, no);
        let of = |f: &(Mat<f64>, Mat<f64>), sign: f64| {
            let x = &f.0 * f.1.transpose();
            &x + x.transpose() * Scale(sign)
        };
        channels.push(ChannelDensities {
            ground: co * co.transpose() * Scale(weight),
            difference: c * (&p[s] + &pz[s]) * c.transpose(),
            symmetric: of(&up[s], 1.0),
            antisymmetric: of(&um[s], -1.0),
        });
    }
    Ok(Relaxed { channels, energy_weighted, coulomb: state.spin.coulomb() })
}

/// The spin of the response to a state: that of the ground state's own orbitals.
pub fn response_spin(state: &State) -> Spin {
    if state.spin == Spin::Mixed { Spin::Mixed } else { Spin::Singlet }
}
