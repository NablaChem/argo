//! Which state a calculation is about: one by its number, or the one that continues a state of another geometry.
//!
//! States cross when the atoms move, so a number does not name one. What stays is its excitation: with C̄ = S^½ C the
//! orbitals over orthogonalized functions, which move with the atoms, O = C̄ᵀ C̄' are the overlaps of the orbitals of two
//! geometries, and
//!
//!   ⟨n|n'⟩ = ½ Σ [(O_vᵀ b⁺ O_o) · b⁻' + (O_vᵀ b⁻ O_o) · b⁺'],  b± = X ± Y,
//!
//! is one for a state and itself, whatever rotations there are among the occupied and among the empty orbitals. The
//! squares over all states add up to at most one, about: at most one state is mostly the old one, so an overlap above
//! 1/√2 leaves no doubt. States of other spins have none.
//!
//! Which states of a degenerate set come out of a calculation is chance: the old state is projected on the whole set.
//! Without an old one, the component is taken in which a single pair of functions has the largest amplitude: that is a
//! property of the set and not of the states it is given by, and for axes along x, y and z one of a symmetry.

use faer::{Mat, Scale};

use super::{DEGENERATE, Excited, Spin, State};
use crate::hf::ScfResult;
use crate::hf::linalg::{dot, eigh};
use crate::integrals::Basis;
use crate::planner::Model;

/// The least overlap that leaves no doubt.
const CERTAIN: f64 = std::f64::consts::FRAC_1_SQRT_2;
/// Grids do not have the symmetry of the molecule and split degenerate states by up to about this (hartree).
const SPLIT: f64 = 1e-4;
/// Amplitudes of pairs of functions that differ by less than this share are the same: the first pair counts.
const SAME: f64 = 1e-2;

/// What to look for.
#[derive(Clone, Debug)]
pub enum Followed {
    /// The state of this number, from 1, whatever the spins.
    Number(usize),
    /// The one that continues this one.
    From(Box<Reference>),
}

/// A state and its orbitals, to compare those of other geometries with.
#[derive(Clone, Debug)]
pub struct Reference {
    spin: Spin,
    /// Per channel: occupied and empty orbitals over orthogonalized functions, X + Y and X − Y.
    channels: Vec<[Mat<f64>; 4]>,
}

/// The state found.
#[derive(Clone, Debug)]
pub struct Chosen {
    pub state: State,
    /// Its number among all states and among those of its spin, from 1.
    pub number: usize,
    pub rank: usize,
    /// States of the same energy, itself included.
    pub degenerate: usize,
    /// Overlaps with the old state: its own, and the largest of the others.
    pub overlaps: Option<[f64; 2]>,
}

impl Chosen {
    /// Whether another state may be the one that continues the old one.
    pub fn doubtful(&self) -> bool {
        self.overlaps.is_some_and(|o| o[0] < CERTAIN)
    }
}

impl Reference {
    pub fn new(basis: &Basis, r: &ScfResult, state: &State) -> Reference {
        let c = orthogonalized(basis, r);
        let channels = c.into_iter().zip(state.plus.iter().zip(&state.minus));
        let channels = channels.map(|([o, v], (p, m))| [o, v, p.clone(), m.clone()]).collect();
        Reference { spin: state.spin, channels }
    }

    pub fn spin(&self) -> Spin {
        self.spin
    }
}

/// S^½ C per channel: occupied and empty orbitals.
fn orthogonalized(basis: &Basis, r: &ScfResult) -> Vec<[Mat<f64>; 2]> {
    let (e, u) = eigh(&crate::integrals::overlap(basis));
    let half = Mat::from_fn(u.nrows(), u.ncols(), |i, k| u[(i, k)] * e[k].max(0.0).sqrt()) * u.transpose();
    let of = |&(c, no): &(&Mat<f64>, usize)| {
        let c = &half * c;
        [c.subcols(0, no).to_owned(), c.subcols(no, c.ncols() - no).to_owned()]
    };
    r.channels().iter().map(of).collect()
}

/// Σ c_k of `of` over the states of a set.
fn combined(set: &[&State], c: &[f64], of: fn(&State) -> &Vec<Mat<f64>>) -> Vec<Mat<f64>> {
    let first = of(set[0]).iter().map(|m| m * Scale(c[0])).collect();
    set.iter().zip(c).skip(1).fold(first, |sum: Vec<Mat<f64>>, (s, c)| {
        sum.into_iter().zip(of(s)).map(|(sum, m)| sum + m * Scale(*c)).collect()
    })
}

impl Followed {
    /// The state among those of `found`, on the solution `r`.
    pub fn choose(&self, basis: &Basis, r: &ScfResult, found: &Excited) -> Result<Chosen, String> {
        let states = &found.states;
        let same = if found.model == Model::Seminumerical { SPLIT } else { DEGENERATE };
        // The states of one spin that are neighbours within `same` belong together.
        let mut sets: Vec<Vec<usize>> = Vec::new();
        for (i, s) in states.iter().enumerate() {
            let near = |set: &&mut Vec<usize>| {
                let last = &states[*set.last().expect("no set is empty")];
                last.spin == s.spin && s.energy - last.energy < same
            };
            match sets.iter_mut().find(near) {
                Some(set) => set.push(i),
                None => sets.push(vec![i]),
            }
        }
        let (set, c, overlaps) = match self {
            Followed::Number(n) => {
                let set = sets.into_iter().find(|set| set.contains(&(n - 1)));
                let set = set.ok_or_else(|| format!("there is no state {n}: only {} were found", states.len()))?;
                let c = if set.len() == 1 { vec![1.0] } else { component(r, states, &set) };
                (set, c, None)
            }
            Followed::From(old) => {
                let c = orthogonalized(basis, r);
                // The old amplitudes over the orbitals here.
                let moved: Vec<[Mat<f64>; 2]> = old
                    .channels
                    .iter()
                    .zip(&c)
                    .map(|([o, v, plus, minus], [o1, v1])| {
                        let (oo, vv) = (o.transpose() * o1, v.transpose() * v1);
                        [plus, minus].map(|b| vv.transpose() * b * &oo)
                    })
                    .collect();
                let overlap = |s: &State| -> f64 {
                    let each = moved.iter().zip(s.plus.iter().zip(&s.minus));
                    each.map(|([p, m], (p1, m1))| 0.5 * (dot(p, m1) + dot(m, p1))).sum()
                };
                let mut all: Vec<(f64, Vec<usize>, Vec<f64>)> = sets
                    .into_iter()
                    .filter(|set| states[set[0]].spin == old.spin)
                    .map(|set| {
                        let c: Vec<f64> = set.iter().map(|&i| overlap(&states[i])).collect();
                        (c.iter().map(|c| c * c).sum::<f64>().sqrt(), set, c)
                    })
                    .collect();
                all.sort_by(|a, b| b.0.total_cmp(&a.0));
                let second = all.get(1).map_or(0.0, |s| s.0);
                let (best, set, c) = all.into_iter().next().ok_or("no state of its spin is left to follow")?;
                // (A state without any overlap has no component to prefer.)
                let c = if best > 1e-6 { c.iter().map(|c| c / best).collect() } else { component(r, states, &set) };
                (set, c, Some([best, second]))
            }
        };
        let members: Vec<&State> = set.iter().map(|&i| &states[i]).collect();
        let main = (0..c.len()).max_by(|&a, &b| c[a].abs().total_cmp(&c[b].abs())).expect("no set is empty");
        let state = State {
            energy: members.iter().zip(&c).map(|(s, c)| c * c * s.energy).sum(),
            plus: combined(&members, &c, |s| &s.plus),
            minus: combined(&members, &c, |s| &s.minus),
            ..members[main].clone()
        };
        let number = set[0] + 1;
        let rank = states[..number].iter().filter(|s| s.spin == state.spin).count();
        Ok(Chosen { state, number, rank, degenerate: set.len(), overlaps })
    }
}

/// The component of a degenerate `set` with the largest amplitude of a pair of functions, as coefficients of the states.
fn component(r: &ScfResult, states: &[State], set: &[usize]) -> Vec<f64> {
    let amplitudes: Vec<Vec<Mat<f64>>> = set
        .iter()
        .map(|&i| {
            let each = r.channels().into_iter().zip(&states[i].plus);
            each.map(|((c, no), b)| c.subcols(no, c.ncols() - no) * b * c.subcols(0, no).transpose()).collect()
        })
        .collect();
    let mut best = (0.0, vec![1.0; set.len()]);
    for s in 0..amplitudes[0].len() {
        let n = amplitudes[0][s].nrows();
        for (i, j) in (0..n * n).map(|x| (x / n, x % n)) {
            let c: Vec<f64> = amplitudes.iter().map(|a| a[s][(i, j)]).collect();
            let size = c.iter().map(|c| c * c).sum::<f64>().sqrt();
            if size > best.0 * (1.0 + SAME) {
                best = (size, c);
            }
        }
    }
    let size = best.1.iter().map(|c| c * c).sum::<f64>().sqrt();
    best.1.iter().map(|c| c / size).collect()
}
