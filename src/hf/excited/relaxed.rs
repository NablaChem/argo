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
use crate::papers::{Paper, used};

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
/// Size of an eigenvalue of A + B up to which a direction is one the orbitals turn in for nothing, but for what the points
/// of a solvent's surface do to it (`dense::zero`: up to 2e-6), and the largest residual that may be left in it.
const FREE: f64 = 1e-5;
const FREE_RESIDUAL: f64 = 1e-2;

/// The densities of `state`. `build` makes J and K of pairs; `plus` the two-electron part of (A + B) b for
/// singlets (or unrestricted orbitals), whose `model` it is solved with; to the residual `tol`. What the solvent `around`
/// adds is not in these.
#[allow(clippy::too_many_arguments)]
pub(super) fn relax(
    space: &Space,
    energies: &[&[f64]],
    state: &State,
    model: &Solved,
    tol: f64,
    around: Option<&Around>,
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
        if let Some(around) = around {
            around.add_to_products(space, Method::Tdhf, response_spin(state), &d, &mut ad);
        }
        (0..m).for_each(|i| ad[(i, 0)] += space.gaps[i] * d[(i, 0)]);
        let curvature = product(&d, &ad);
        // A hole that can turn among orbitals of the same energy: where the surface makes that a little downhill, within the
        // convergence of the SCF, the hole stays where it is. (Uphill the response has it, as the solution has.)
        let free = around.is_some() && curvature > -FREE * product(&d, &d) && r.norm_l2() < FREE_RESIDUAL;
        if curvature <= 0.0 && free {
            break;
        }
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
