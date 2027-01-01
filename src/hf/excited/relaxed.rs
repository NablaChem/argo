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
//!
//! A solvent stands beside J in all of it, and answers with its static dielectric constant (`solvent.rs`).

use faer::{Mat, Scale};

use super::iterative::Space;
use super::model::Solved;
use super::solvent::Around;
use super::{Method, Spin, State};
use crate::hf::jk_direct::Symmetry;
use crate::hf::linalg::side_by_side;
use crate::input::Molecule;
use crate::integrals::Basis;
use crate::integrals::moments::gradient_and_rotation;
use crate::papers::{Paper, used};
use crate::prop::vibrations::Rotor;

/// The densities of a channel, of both electrons of its orbitals.
pub struct ChannelDensities {
    pub ground: Mat<f64>,
    pub difference: Mat<f64>,
    pub symmetric: Mat<f64>,
    pub antisymmetric: Mat<f64>,
    pub factors: ChannelFactors,
}

/// Factors of the densities of a channel, as many columns each as there are occupied orbitals: with C the occupied
/// orbitals, x± = C_v b± and z = ½ C_v Z, and w the electrons of an orbital,
///
///   D = w C Cᵀ, P = −C o Cᵀ + ½ (x⁺ x⁺ᵀ + x⁻ x⁻ᵀ) + z Cᵀ + C zᵀ, S = x⁺ Cᵀ + C x⁺ᵀ, T = x⁻ Cᵀ − C x⁻ᵀ.
pub struct ChannelFactors {
    pub occupied: Mat<f64>,
    pub plus: Mat<f64>,
    pub minus: Mat<f64>,
    pub response: Mat<f64>,
    /// o, over the occupied orbitals.
    pub hole: Mat<f64>,
    pub weight: f64,
}

/// The matrix U Wᵀ and the factor of its form tr(Bᵀ K[B]).
pub struct FactoredForm {
    pub u: Mat<f64>,
    pub w: Mat<f64>,
    pub factor: f64,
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

/// The densities a solvent feels.
pub struct Potentials {
    /// Of the ground state, the difference of the state's, and unless the solvent does not feel it that of the transition S.
    pub densities: Vec<Mat<f64>>,
    /// The factor of the form in S.
    pub transition: f64,
}

/// A matrix of every channel, summed over the channels.
fn total(channels: &[ChannelDensities], of: fn(&ChannelDensities) -> &Mat<f64>) -> Mat<f64> {
    channels[1..].iter().fold(of(&channels[0]).clone(), |sum, c| sum + of(c))
}

impl Relaxed {
    pub fn potentials(&self) -> Potentials {
        let mut densities = vec![total(&self.channels, |c| &c.ground), total(&self.channels, |c| &c.difference)];
        if self.coulomb != 0.0 {
            densities.push(total(&self.channels, |c| &c.symmetric));
        }
        Potentials { densities, transition: 0.25 * self.coulomb }
    }

    /// The forms of the energy of the state, ground state included.
    pub fn forms(&self) -> Forms {
        let total = |of: fn(&ChannelDensities) -> &Mat<f64>| total(&self.channels, of);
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

    /// The exchange of [`Self::forms`] from the factors of its matrices.
    pub fn exchange_factors(&self) -> Vec<FactoredForm> {
        let each = 0.5 / crate::hf::orbitals::weight(self.channels.len());
        let of = |c: &ChannelDensities| {
            let f = &c.factors;
            let half = Scale(0.5);
            let difference = |ground: f64, factor: f64| FactoredForm {
                u: side_by_side(&[f.occupied.clone(), &f.plus * half, &f.minus * half, f.response.clone()]),
                w: side_by_side(&[
                    &f.occupied * Scale(ground) - &f.occupied * &f.hole + &f.response,
                    f.plus.clone(),
                    f.minus.clone(),
                    f.occupied.clone(),
                ]),
                factor,
            };
            let of_state = |x: &Mat<f64>, sign: f64| FactoredForm {
                u: side_by_side(&[x.clone(), f.occupied.clone()]),
                w: side_by_side(&[f.occupied.clone(), x * Scale(sign)]),
                factor: -0.25,
            };
            [difference(f.weight, -each), difference(0.0, each), of_state(&f.plus, 1.0), of_state(&f.minus, -1.0)]
        };
        self.channels.iter().filter(|c| c.factors.occupied.ncols() > 0).flat_map(of).collect()
    }
}

/// U and V, which stand for U Vᵀ + V Uᵀ (even) or U Vᵀ − V Uᵀ (odd).
pub type Pair = (Mat<f64>, Mat<f64>, Symmetry);
/// J and K of each of some pairs; of odd ones J is zero.
pub type Build<'a> = dyn FnMut(&[Pair]) -> Result<Vec<(Mat<f64>, Mat<f64>)>, String> + 'a;

/// The two-electron part of (A + B) b, from J and K.
pub(super) fn plus_from(space: &Space, spin: Spin, b: &Mat<f64>, build: &mut Build) -> Result<Mat<f64>, String> {
    let pairs: Vec<Pair> = (0..space.channels.len())
        .map(|s| {
            let (x, co) = space.factors(b, 0, s);
            (x, co, Symmetry::Even)
        })
        .collect();
    let built = build(&pairs)?;
    let j = built[1..].iter().fold(built[0].0.clone(), |sum, b| sum + &b.0) * Scale(spin.coulomb());
    let mut out = Mat::zeros(space.gaps.len(), 1);
    for (s, (_, k)) in built.iter().enumerate() {
        let (c, no) = space.channels[s];
        let (cv, co) = (c.subcols(no, c.ncols() - no), c.subcols(0, no));
        space.part_mut(&mut out, 0, s).copy_from(cv.transpose() * ((&j - k) * co));
    }
    Ok(out)
}

/// Largest residual of Z relative to the right-hand side: the energy is stationary in it, gradients are linear.
const RESIDUAL: f64 = 1e-2;
const MAX_ITERATIONS: usize = 60;

/// Rotations of the electrons that leave the nuclei where they are, one per column: κ_ai = ⟨a|((r − C) × ∇)·n|i⟩ for the
/// axis n of a linear molecule, or any of an atom.
///
/// They cost nothing, so (A + B) κ = 0, and change no energy, so κ·∂ω/∂κ = 0. What is left of both (the SCF's and the
/// state's convergence, the points of a solvent's surface) is noise, and its ratio would be the part of Z along κ. With
/// κ κᵀ added to A + B, Z is the same where the symmetry is exact, and has no such part where it is not. Nothing has to be
/// told from noise for that: of a density that is round about the axis κ is zero, and so is what it adds.
pub(super) fn turns(space: &Space, molecule: &Molecule, basis: &Basis) -> Mat<f64> {
    let rotor = Rotor::new(molecule, &molecule.masses());
    let axes = rotor.free_axes();
    let mut out = Mat::zeros(space.gaps.len(), axes.len());
    if axes.is_empty() {
        return out;
    }
    // (The centre of mass is on the axis.)
    let centre = std::array::from_fn(|k| molecule.coords_bohr[0][k] - rotor.positions[0][k]);
    let [_, about] = gradient_and_rotation(basis, centre);
    for (k, n) in axes.iter().enumerate() {
        let r = &about[0] * Scale(n[0]) + &about[1] * Scale(n[1]) + &about[2] * Scale(n[2]);
        for (s, &(c, no)) in space.channels.iter().enumerate() {
            let (co, cv) = (c.subcols(0, no), c.subcols(no, c.ncols() - no));
            space.part_mut(&mut out, k, s).copy_from(cv.transpose() * (&r * co));
        }
    }
    out
}

/// Solves A z = `r` for a symmetric A until the residual is below `goal`, by minimum residuals (Paige, Saunders, SIAM J.
/// Numer. Anal. 12, 617 (1975)) with a positive definite preconditioner.
///
/// Unlike with conjugate gradients A may have eigenvalues of either sign, and the residual never grows. Electrons that can
/// turn almost freely make that necessary: whether the solution is a little above or below the minimum in such a direction
/// is left to the convergence of the SCF and to the points of a solvent's surface. (That a solution is no minimum at all
/// is for the search for its states to find.)
fn minimum_residual(
    mut r: Mat<f64>,
    goal: f64,
    precondition: impl Fn(&Mat<f64>) -> Mat<f64>,
    mut apply: impl FnMut(&Mat<f64>) -> Result<Mat<f64>, String>,
) -> Result<Mat<f64>, String> {
    used(&[Paper::PaigeSaunders1975]);
    let product = crate::hf::linalg::dot;
    let zeros = || Mat::<f64>::zeros(r.nrows(), 1);
    // Lanczos vectors: the last two before the preconditioner (times their norms β), and the last after it.
    let (mut before, mut last) = (zeros(), r.clone());
    let mut y = precondition(&last);
    let (mut beta_before, mut beta) = (1.0, product(&last, &y).sqrt());
    // The QR decomposition of the tridiagonal matrix by rotations (c, s), and the last two directions of z.
    let (mut c, mut s, mut bar, mut epsilon, mut phi) = (-1.0, 0.0, 0.0, 0.0, beta);
    let (mut w_before, mut w, mut z) = (zeros(), zeros(), zeros());
    let mut iterations = 0;
    // (Written so that numbers that are none do not pass.)
    while !(r.norm_l2() <= goal) {
        iterations += 1;
        if iterations > MAX_ITERATIONS {
            return Err(format!(
                "the response of the orbitals to the excitation did not converge in {MAX_ITERATIONS} iterations"
            ));
        }
        let v = &y * Scale(1.0 / beta);
        let mut next = apply(&v)?;
        next -= &before * Scale(beta / beta_before);
        let alpha = product(&v, &next);
        next -= &last * Scale(alpha / beta);
        before = std::mem::replace(&mut last, next);
        y = precondition(&last);
        beta_before = beta;
        beta = product(&last, &y).sqrt();

        let above = epsilon;
        let delta = c * bar + s * alpha;
        let gamma_bar = s * bar - c * alpha;
        epsilon = s * beta;
        bar = -c * beta;
        let gamma = gamma_bar.hypot(beta);
        (c, s) = (gamma_bar / gamma, beta / gamma);
        let direction = (&v - &w_before * Scale(above) - &w * Scale(delta)) * Scale(1.0 / gamma);
        w_before = std::mem::replace(&mut w, direction);
        z += &w * Scale(c * phi);
        r = &r * Scale(s * s) - &last * Scale(c * phi / gamma);
        phi *= s;
    }
    Ok(z)
}

/// The densities of `state`. `build` makes J and K of pairs; `plus` the two-electron part of (A + B) b for
/// singlets (or unrestricted orbitals), whose `model` it is solved with; to the residual `tol`. What the solvent `around`
/// adds is not in these. `turns`: see [`turns`].
#[allow(clippy::too_many_arguments)]
pub(super) fn relax(
    space: &Space,
    energies: &[&[f64]],
    state: &State,
    model: &Solved,
    tol: f64,
    around: Option<&Around>,
    turns: &Mat<f64>,
    build: &mut Build,
    plus: &mut dyn FnMut(&Mat<f64>) -> Result<Mat<f64>, String>,
) -> Result<Relaxed, String> {
    used(&[Paper::FurcheAhlrichs2002]);
    let nc = space.channels.len();
    let weight = crate::hf::orbitals::weight(nc);
    let orbitals = |s: usize| {
        let (c, no) = space.channels[s];
        (c.subcols(0, no), c.subcols(no, c.ncols() - no))
    };
    let excited = |b: &[Mat<f64>], symmetry: Symmetry| -> Vec<Pair> {
        (0..nc).map(|s| (orbitals(s).1 * &b[s], orbitals(s).0.to_owned(), symmetry)).collect()
    };
    // Per channel M over the orbitals.
    let to_mo = |s: usize, m: &Mat<f64>| {
        let c = space.channels[s].0;
        c.transpose() * (m * c)
    };
    // J of all channels, with the solvent's.
    let sum_j = |built: &[(Mat<f64>, Mat<f64>)], solvent: Option<Mat<f64>>| {
        let j = built[1..].iter().fold(built[0].0.clone(), |sum, b| sum + &b.0);
        if let Some(solvent) = solvent { j + solvent } else { j }
    };
    let solvent = |sets: &[&[Pair]]| around.map_or_else(Vec::new, |a| a.coulomb(sets)).into_iter();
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
    let of_fock = |built: &[(Mat<f64>, Mat<f64>)], solvent: Option<Mat<f64>>, p: &[Mat<f64>]| -> Vec<Mat<f64>> {
        let j = sum_j(built, solvent);
        (0..nc)
            .map(|s| {
                let g = to_mo(s, &(&j - &built[s].1 * Scale(1.0 / weight)));
                let no = space.channels[s].1;
                Mat::from_fn(g.nrows(), g.ncols(), |a, b| {
                    2.0 * energies[s][a] * p[s][(a, b)] + if b < no { 2.0 * weight * g[(a, b)] } else { 0.0 }
                })
            })
            .collect()
    };

    let (up, um) = (excited(&state.plus, Symmetry::Even), excited(&state.minus, Symmetry::Odd));
    // P₀ over the orbitals and as factors.
    let mut p: Vec<Mat<f64>> = Vec::new();
    let mut pairs: Vec<Pair> = Vec::new();
    let mut holes: Vec<Mat<f64>> = Vec::new();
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
        let left = [&up[s].0 * quarter, &um[s].0 * quarter, (co * &oo) * Scale(-0.5)];
        holes.push(oo);
        pairs.push((
            side_by_side(&left),
            side_by_side(&[up[s].0.clone(), um[s].0.clone(), co.to_owned()]),
            Symmetry::Even,
        ));
    }
    // (All at once: for some routes that is one pass over the integrals.)
    pairs.extend(up.iter().chain(&um).cloned());
    let sets = [&pairs[..nc], &pairs[nc..2 * nc]];
    let mut answers = solvent(if state.spin.coulomb() == 0.0 { &sets[..1] } else { &sets });
    let built = build(&pairs)?;
    let mut lambda = of_fock(&built[..nc], answers.next(), &p);
    {
        let (of_plus, of_minus) = (&built[nc..2 * nc], &built[2 * nc..]);
        let j = sum_j(of_plus, answers.next()) * Scale(state.spin.coulomb());
        for s in 0..nc {
            let v = to_mo(s, &(&j - &of_plus[s].1));
            let k = to_mo(s, &of_minus[s].1);
            lambda[s] += v * off_diagonal(s, &state.plus[s], 1.0) + k * off_diagonal(s, &state.minus[s], -1.0);
        }
    }

    // (A + B + κ κᵀ) Z = −∂ω/∂κ.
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
    let goal = (RESIDUAL * tol).max(1e-10);
    let apply = |d: &Mat<f64>| {
        let mut ad = plus(d)?;
        if let Some(around) = around {
            around.add_to_products(space, Method::Tdhf, response_spin(state), d, &mut ad);
        }
        (0..m).for_each(|i| ad[(i, 0)] += space.gaps[i] * d[(i, 0)]);
        ad += turns * (turns.transpose() * d);
        Ok(ad)
    };
    let z = minimum_residual(r, goal, precondition, apply)?;

    // Z's part of P and Λ.
    let half: Vec<Mat<f64>> = space.split(&z, 0).into_iter().map(|z| z * Scale(0.5)).collect();
    let pz: Vec<Mat<f64>> = (0..nc).map(|s| off_diagonal(s, &half[s], 1.0)).collect();
    let response = excited(&half, Symmetry::Even);
    let answer = solvent(&[&response]).next();
    let more = of_fock(&build(&response)?, answer, &pz);
    let nbf = space.channels[0].0.nrows();
    let mut energy_weighted = Mat::<f64>::zeros(nbf, nbf);
    let mut channels = Vec::new();
    for s in 0..nc {
        let (c, no) = space.channels[s];
        let l = &lambda[s] + &more[s];
        energy_weighted += c * ((&l + l.transpose()) * Scale(0.25)) * c.transpose();
        let co = c.subcols(0, no);
        let of = |f: &Pair, sign: f64| {
            let x = &f.0 * f.1.transpose();
            &x + x.transpose() * Scale(sign)
        };
        channels.push(ChannelDensities {
            ground: co * co.transpose() * Scale(weight),
            difference: c * (&p[s] + &pz[s]) * c.transpose(),
            symmetric: of(&up[s], 1.0),
            antisymmetric: of(&um[s], -1.0),
            factors: ChannelFactors {
                occupied: co.to_owned(),
                plus: up[s].0.clone(),
                minus: um[s].0.clone(),
                response: response[s].0.clone(),
                hole: holes[s].clone(),
                weight,
            },
        });
    }
    Ok(Relaxed { channels, energy_weighted, coulomb: state.spin.coulomb() })
}

/// The spin of the response to a state: that of the ground state's own orbitals.
pub fn response_spin(state: &State) -> Spin {
    if state.spin == Spin::Mixed { Spin::Mixed } else { Spin::Singlet }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Eigenvalues almost zero of either sign, and right-hand sides with and without a part along them: the residual gets
    /// below the goal, and where there is nothing along them, nothing is added.
    #[test]
    fn minimum_residuals_are_found_with_curvatures_of_either_sign() {
        let n = 12;
        // A reflection turns the eigenvectors away from the axes.
        let u = Mat::from_fn(n, 1, |i, _| (1.0 + i as f64).sqrt());
        let turn = Mat::<f64>::identity(n, n) - &u * u.transpose() * Scale(2.0 / u.squared_norm_l2());
        for small in [1e-9, 1e-7, 1e-5, 1e-3, 1e-1] {
            for sign in [1.0, -1.0] {
                for part in [0.0, 1.0] {
                    let value = |i: usize| if i == 0 { sign * small } else { 0.2 + 0.1 * i as f64 };
                    let a = &turn * Mat::from_fn(n, n, |i, j| if i == j { value(i) } else { 0.0 }) * &turn;
                    let want = &turn * Mat::from_fn(n, 1, |i, _| if i == 0 { part } else { 1.0 / (1.0 + i as f64) });
                    let rhs = &a * &want;
                    let precondition = |r: &Mat<f64>| Mat::from_fn(n, 1, |i, _| r[(i, 0)] / (0.5 + 0.1 * i as f64));
                    let goal = 1e-11;
                    let z = minimum_residual(rhs.clone(), goal, precondition, |d| Ok(&a * d)).unwrap();
                    let left = (&a * &z - &rhs).norm_l2();
                    let error = (&z - &want).norm_l2();
                    println!("RESULT {:e} {part}: residual {left:.1e}, error {error:.1e}", sign * small);
                    assert!(left < 10.0 * goal && error < 20.0 * goal / small, "{:e} {part}", sign * small);
                }
            }
        }
    }

    /// No right-hand side, nothing to solve; and a matrix of nonsense is an error.
    #[test]
    fn minimum_residuals_of_nothing_and_of_nonsense() {
        let same = |r: &Mat<f64>| r.clone();
        let z = minimum_residual(Mat::zeros(3, 1), 1e-10, same, |_| unreachable!()).unwrap();
        assert!(z.norm_l2() == 0.0);
        let one = Mat::from_fn(3, 1, |_, _| 1.0);
        assert!(minimum_residual(one, 1e-10, same, |d| Ok(d * Scale(f64::NAN))).is_err());
    }
}
