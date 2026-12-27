//! Electronically excited states of a Hartree-Fock solution: TD-HF and its Tamm-Dancoff approximation, CIS.
//!
//! A state is made of excitations X_ai from occupied to empty orbitals and, in TD-HF, of de-excitations Y_ai:
//!
//!   (A + B)(X + Y) = ω (X − Y),  (A − B)(X − Y) = ω (X + Y),  Σ (X² − Y²) = 1;  CIS: A X = ω X.
//!
//! With electrons of one spin σ per channel (see `orbitals.rs`), (A + B) and (A − B) are
//!
//!   (A ± B)_aiσ,bjτ = δ (ε_a − ε_i) + (1 ± 1)(ai|bj) − δ_στ [(ab|ij) ± (aj|ib)].
//!
//! Closed shells have one channel, whose states are singlets or triplets: 2 (1 ± 1)(ai|bj) for singlets, no such term
//! for triplets. A − B never couples spins, and is the same for singlets and triplets.
//!
//! When the solution is not a minimum:
//! - A − B with a negative eigenvalue: complex orbitals have a lower energy. This is in the equations of every state,
//!   so the method is not valid: an error.
//! - A + B of singlets or of unrestricted orbitals with one: orbitals of the same kind have a lower energy, and the
//!   solution is the wrong one to start from: an error.
//! - A + B of triplets: orbitals that differ between the spins have a lower energy. As many triplets as there are
//!   negative eigenvalues (Sylvester's law of inertia) have no real energy and are left out, with a warning; the others,
//!   and all singlets, are solutions as before.
//!
//! | edge              | integrals                       | equations        | file       |
//! |-------------------|---------------------------------|------------------|------------|
//! | `hf.exc.dense`    | exact, over orbitals            | the whole matrix | `dense.rs` |
//! | `hf.exc.dense.df` | fitted, the kept ones of the SCF | the whole matrix | `dense.rs` |
//! | `hf.exc.direct`   | exact, made again in every pass | products with trial vectors | `iterative.rs` |
//! | `hf.exc.df`       | fitted, the kept ones of the SCF | products with trial vectors | `iterative.rs` |
//! | `hf.exc.jk`       | those of any J/K build | products with trial vectors | `iterative.rs` |
//!
//! In a solvent all of them add its answer to A + B, by the same lines (`solvent.rs`), and so do gradients.
//!
//! Their gradients are in `gradient.rs`. The response to light of a given frequency has the same equations with a right
//! side, and the same five routes, with the same solvent: `dynamic.rs`.

pub mod davidson;
pub mod dense;
pub mod dynamic;
pub mod follow;
pub mod gradient;
#[cfg(test)]
mod gradient_solvent_tests;
pub mod iterative;
#[cfg(test)]
mod light_solvent_tests;
pub mod magnetic_response;
mod model;
mod moments;
pub mod relaxed;
#[cfg(test)]
mod shielding_solvent_tests;
pub mod solvent;
#[cfg(test)]
mod solvent_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod turning_tests;

use faer::Mat;

use crate::hf::ScfResult;
use crate::planner::{Model, RunCtx, Value};
use crate::prop::Property;
use crate::solvent::Speed;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Tdhf,
    Cis,
}

/// The spins of the states asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spins {
    Singlet,
    Triplet,
    Both,
    /// Unrestricted orbitals: states without a definite spin.
    Mixed,
}

/// The spin of a state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spin {
    Singlet,
    Triplet,
    Mixed,
}

impl Spins {
    pub fn each(self) -> &'static [Spin] {
        match self {
            Spins::Singlet => &[Spin::Singlet],
            Spins::Triplet => &[Spin::Triplet],
            Spins::Both => &[Spin::Singlet, Spin::Triplet],
            Spins::Mixed => &[Spin::Mixed],
        }
    }
}

impl Spin {
    /// The factor of the Coulomb terms (ai|bj).
    fn coulomb(self) -> f64 {
        match self {
            Spin::Singlet => 2.0,
            Spin::Triplet => 0.0,
            Spin::Mixed => 1.0,
        }
    }
}

/// The states asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wanted {
    pub method: Method,
    /// Of each spin.
    pub count: usize,
    pub spins: Spins,
    /// Of a solvent's response to the excitation: [`Speed::Optical`] for vertical excitations, during which its molecules
    /// stand still; [`Speed::Static`] for states it is in equilibrium with.
    pub speed: Speed,
}

/// One excited state.
#[derive(Clone, Debug)]
pub struct State {
    pub spin: Spin,
    /// Excitation energy (hartree).
    pub energy: f64,
    /// X + Y and X − Y per channel (empty × occupied orbitals), Σ (X + Y)(X − Y) = 1.
    pub plus: Vec<Mat<f64>>,
    pub minus: Vec<Mat<f64>>,
    pub transition: Transition,
    /// ⟨S²⟩ of states without a definite spin.
    pub s2: Option<f64>,
}

/// An excitation from an occupied to an empty orbital in a state.
#[derive(Clone, Copy, Debug)]
pub struct Contribution {
    /// The channel: 0 for α electrons and closed shells, 1 for β.
    pub channel: usize,
    /// Orbitals, counted from 0.
    pub from: usize,
    pub to: usize,
    /// (X + Y)(X − Y) = X² − Y²; over all excitations they add up to 1.
    pub weight: f64,
}

/// Moments of the transition from the ground state (atomic units), zero for triplets.
#[derive(Clone, Copy, Debug, Default)]
pub struct Transition {
    /// ⟨0|Σ r|n⟩.
    pub length: [f64; 3],
    /// ⟨0|Σ ∇|n⟩, which is ω times the length for exact states.
    pub velocity: [f64; 3],
    /// ⟨0|Σ (r − C) × ∇|n⟩ about the centre of the nuclear charge.
    pub rotation: [f64; 3],
}

impl State {
    /// The excitations of a weight of at least `least`, largest first.
    pub fn contributions(&self, least: f64) -> Vec<Contribution> {
        let mut out = Vec::new();
        for (channel, (p, m)) in self.plus.iter().zip(&self.minus).enumerate() {
            for from in 0..p.ncols() {
                for a in 0..p.nrows() {
                    let weight = p[(a, from)] * m[(a, from)];
                    if weight.abs() >= least {
                        out.push(Contribution { channel, from, to: p.ncols() + a, weight });
                    }
                }
            }
        }
        out.sort_by(|a, b| b.weight.abs().total_cmp(&a.weight.abs()));
        out
    }

    /// ⅔ ω |⟨0|r|n⟩|².
    pub fn oscillator_length(&self) -> f64 {
        2.0 / 3.0 * self.energy * dot(self.transition.length, self.transition.length)
    }

    /// ⅔ |⟨0|∇|n⟩|² / ω.
    pub fn oscillator_velocity(&self) -> f64 {
        2.0 / 3.0 / self.energy * dot(self.transition.velocity, self.transition.velocity)
    }

    /// The rotatory strength Im ⟨0|μ|n⟩·⟨n|m|0⟩, about the centre of the nuclear charge (it depends on that centre).
    pub fn rotatory_length(&self) -> f64 {
        dot(self.transition.length, self.transition.rotation) / 2.0
    }

    /// The same from velocities, wherever the centre is.
    pub fn rotatory_velocity(&self) -> f64 {
        dot(self.transition.velocity, self.transition.rotation) / (2.0 * self.energy)
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// The states of a calculation, by energy, whatever their spin: the n-th from the bottom is number n.
#[derive(Clone, Debug)]
pub struct Excited {
    pub method: Method,
    pub states: Vec<State>,
    /// Triplets left out because they have no real energy (see the module documentation).
    pub unstable: usize,
    /// States closer than this (hartree) count as degenerate (see [`degenerate`]).
    pub same: f64,
    pub model: Model,
    /// How fast the solvent answered to the excitations, if there is one.
    pub speed: Speed,
}

impl Excited {
    /// The value of an edge, with what has to be said about it.
    fn finish(self, ctx: &mut RunCtx) -> Value {
        if self.unstable > 0 {
            ctx.warn(&format!(
                "{} triplet state(s) have no real energy in TD-HF and are left out: orbitals that differ between the \
                 spins have a lower energy than this restricted solution. Singlets are not affected, low triplets may be \
                 inaccurate; CIS (method \"cis\") gives all of them",
                self.unstable
            ));
        }
        let model = self.model;
        Value::Property(Property::Excited(self), model)
    }
}

/// States closer than this (hartree) to the last one asked for are given too: which of a degenerate set comes first
/// is chance.
const DEGENERATE: f64 = 1e-6;
/// By how much what does not have the symmetry of the molecule may split degenerate states: grids, and the points of a
/// solvent's surface (small molecules in water, with the points standing in any way: up to 8e-5 with the points of `screening`, 2e-5 with
/// more).
const SPLIT: f64 = 1e-4;

/// States of the solution `r` closer than this are degenerate.
fn degenerate(r: &ScfResult) -> f64 {
    if r.solvent.is_some() { SPLIT } else { DEGENERATE }
}

/// How many of the states of energies `e` (ascending) to give, when `count` are asked for and degenerate ones differ by
/// less than `same`.
fn with_degenerate(e: &[f64], count: usize, same: f64) -> usize {
    match e.get(count.wrapping_sub(1)) {
        Some(last) => e.iter().take_while(|e| **e < last + same).count(),
        None => e.len(),
    }
}
