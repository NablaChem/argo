//! What a solvent adds to A ± B: it is polarized by the change of the density that goes with an excitation, and acts back
//! on it (linear response; Cammi, Mennucci, J. Chem. Phys. 110, 9877 (1999)). With X_s,ai the potential of the product of
//! orbitals a and i at the charge s of the surface and Q what turns potentials into charges (`solvent/field.rs`),
//!
//!   (A + B) → A + B + 2c Xᵀ Q X,   A → A + c Xᵀ Q X,
//!
//! c as for the Coulomb terms: 2 for singlets, 1 for unrestricted orbitals, whose channels are all coupled. Triplets of
//! closed shells change no density, and neither does what A − B multiplies, so these are as without a solvent; what they
//! feel of it is in the orbitals and their energies, which are those of the ground state in equilibrium with the solvent.
//!
//! Q has the dielectric constant that goes with the [`Speed`]: n² for vertical excitations, which only the electrons of the
//! solvent follow, the static one for a state in equilibrium. Q is negative semidefinite and larger for a larger dielectric
//! constant, so a solution that is a minimum of the energy in the solvent has a positive definite A + B at both.
//!
//! The energy of a state, E + ω, is a quadratic form in potentials as the solvent's part of E is: with P the difference of
//! the densities and S that of the transition (`relaxed.rs`),
//!
//!   ½ V[D]ᵀ Q V[D] + V[D]ᵀ Q V[P] + ¼ c V[S]ᵀ Q V[S].
//!
//! For its gradient all three have the static constant, as the orbitals respond to the nuclei with it: the state is then on
//! one energy surface, that of a solvent in equilibrium with the ground state that follows the excitation completely.
//!
//! Matrices get the product of rank of the points, products with trial vectors the matrix J_s of their densities. The
//! model of A to start from and to correct with (`model.rs`) has none of this: it is a small part of A, and the searches
//! take no more products (p-nitroaniline in water, whose lowest strong state is a transfer of charge: 56 to 60 for three
//! singlets, in the gas phase 65 to 67; test `timings`).

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Scale};

use super::iterative::Space;
use super::relaxed::{Pair, Relaxed};
use super::{Method, Spin, Wanted};
use crate::hf::ScfResult;
use crate::hf::hess_solvent::MARGIN;
use crate::papers::{Paper, used};
use crate::solvent::Speed;
use crate::solvent::field::{FieldShape, ReactionField};
use crate::solvent::gradient::Source;

/// Densities a response is made for at a time, so that memory does not grow with the vectors of an iteration.
const TOGETHER: usize = 24;

/// The solvent around a solution, as fast as `speed`. What only this speed needs is given up at the end.
pub struct Around<'a> {
    field: &'a ReactionField,
    speed: Speed,
}

impl Drop for Around<'_> {
    fn drop(&mut self) {
        if self.speed == Speed::Optical {
            self.field.forget_optical();
        }
    }
}

impl<'a> Around<'a> {
    /// For the states `wanted`; `None` without a solvent, and if it does not answer to any of them. To be made before
    /// anything large: that needs more memory than what comes of it.
    pub fn of(r: &'a ScfResult, wanted: &Wanted) -> Option<Around<'a>> {
        let field = &r.solvent.as_ref()?.field;
        if searches(wanted) == 0.0 {
            return None;
        }
        used(&[Paper::CammiMennucci1999]);
        if wanted.speed == Speed::Optical {
            field.prepare_optical();
        }
        Some(Around { field, speed: wanted.speed })
    }

    /// For the densities a state responds with.
    pub fn at_rest(r: &'a ScfResult) -> Option<Around<'a>> {
        let field = &r.solvent.as_ref()?.field;
        used(&[Paper::CammiMennucci1999]);
        Some(Around { field, speed: Speed::Static })
    }

    /// J_s of the sum of the symmetric `pairs` of all channels, for each of these sets.
    pub fn coulomb(&self, sets: &[&[Pair]]) -> Vec<Mat<f64>> {
        // (U Vᵀ + V Uᵀ is twice the symmetric part of U Vᵀ.)
        let of = |pairs: &&[Pair]| {
            let sum = pairs.iter().map(|(u, v, _)| u * v.transpose()).reduce(|sum, d| sum + d);
            sum.expect("a channel") * Scale(2.0)
        };
        let densities: Vec<Mat<f64>> = sets.iter().map(of).collect();
        self.field.response(&densities.iter().collect::<Vec<_>>(), self.speed)
    }

    /// Adds 2c Xᵀ Q X to A + B over all excitations of the solution, in the order of [`Space`].
    pub fn add_to_matrix(self, r: &ScfResult, spin: Spin, plus: &mut Mat<f64>) {
        let mut x = Mat::<f64>::zeros(self.field.cavity.len(), 0);
        for (c, no) in r.channels() {
            let (occupied, empty) = (c.subcols(0, no).to_owned(), c.subcols(no, c.ncols() - no).to_owned());
            super::davidson::append(&mut x, &self.field.products(&empty, &occupied));
        }
        let q = self.field.charges_of(&x, self.speed);
        let par = faer::get_global_parallelism();
        matmul(plus.as_mut(), Accum::Add, x.transpose(), &q, 2.0 * spin.coulomb(), par);
    }

    /// Adds the solvent's part of the products of every column of `b` with A + B or, for CIS, with A to `products`.
    pub fn add_to_products(&self, space: &Space, method: Method, spin: Spin, b: &Mat<f64>, products: &mut Mat<f64>) {
        let c = spin.coulomb() * if method == Method::Tdhf { 2.0 } else { 1.0 };
        if c == 0.0 {
            return;
        }
        for first in (0..b.ncols()).step_by(TOGETHER) {
            let range = first..b.ncols().min(first + TOGETHER);
            // Σ_σ C_v b C_oᵀ. (Only its symmetric part counts.)
            let density = |k: usize| {
                let each = space.occupied().into_iter().map(|s| {
                    let (x, co) = space.factors(b, k, s);
                    x * co.transpose()
                });
                each.reduce(|sum, d| sum + d).expect("a channel with excitations")
            };
            let densities: Vec<Mat<f64>> = range.clone().map(density).collect();
            let made = self.field.response(&densities.iter().collect::<Vec<_>>(), self.speed);
            for (k, j) in range.zip(made) {
                for s in space.occupied() {
                    let (orbitals, no) = space.channels[s];
                    let half = &j * orbitals.subcols(0, no) * Scale(c);
                    let mut out = space.part_mut(products, k, s);
                    out += orbitals.subcols(no, orbitals.ncols() - no).transpose() * half;
                }
            }
        }
    }
}

/// The derivatives (x = 3·atom + direction) of what a solvent adds to the energy of the state with these densities, that of
/// the ground state included; nothing without one.
pub fn gradient(r: &ScfResult, relaxed: &Relaxed) -> Vec<f64> {
    let Some(solvent) = &r.solvent else { return Vec::new() };
    let forms = relaxed.potentials();
    let sources: Vec<Source> =
        forms.densities.iter().zip([1.0, 0.0, 0.0]).map(|(d, nuclei)| Source { nuclei, density: Some(d) }).collect();
    let mut form = vec![(0, 0, 0.5), (0, 1, 1.0)];
    form.extend((sources.len() > 2).then_some((2, 2, forms.transition)));
    solvent.field.gradient_of_form(&sources, &form).concat()
}

/// Seconds and bytes of [`gradient`], for the most forms a state has.
pub fn of_gradient(field: Option<&FieldShape>, cores: usize) -> (f64, u64) {
    field.map_or((0.0, 0), |f| (1e-3 + f.derivatives(3, 3, cores), f.derivative_bytes(3, 3)))
}

/// What the solvent takes more, for the estimates.
#[derive(Default)]
pub struct Costs {
    pub time_s: f64,
    /// Bytes at the start, when there are no matrices or vectors yet.
    pub first: u64,
    /// Bytes next to these, but not at the same time as what makes J and K.
    pub bytes: u64,
}

/// In how many of the searches (one per spin) the solvent takes part.
fn searches(wanted: &Wanted) -> f64 {
    wanted.spins.each().iter().filter(|s| s.coulomb() != 0.0).count() as f64
}

/// Seconds and bytes once per calculation for what only this speed needs, and bytes while it is made.
fn once(field: &FieldShape, speed: Speed, cores: usize) -> (f64, u64, u64) {
    match speed {
        Speed::Static => (0.0, 0, 0),
        Speed::Optical => (field.optical_setup(cores), field.optical_bytes(), field.optical_setup_bytes()),
    }
}

fn with_margin(bytes: u64) -> u64 {
    (MARGIN * bytes as f64) as u64
}

/// Of [`Around::add_to_matrix`] for `channels` of so many `empty` and `occupied` orbitals.
pub fn of_matrix(
    wanted: &Wanted,
    field: &FieldShape,
    (empty, occupied, channels): (usize, usize, usize),
    cores: usize,
) -> Costs {
    let searches = searches(wanted);
    if searches == 0.0 {
        return Costs::default();
    }
    let (setup, kept, making) = once(field, wanted.speed, cores);
    // (All channels are coupled: as one of as many occupied orbitals.)
    let columns = channels * occupied;
    Costs {
        time_s: setup + searches * field.interactions(empty, columns, cores),
        first: with_margin(making),
        bytes: with_margin(kept + field.interactions_bytes(empty, columns)),
    }
}

/// Of [`Around::add_to_products`] in `iterations` with `products` in all, those of all spins together, and at most `most`
/// in one of them.
pub fn of_products(
    wanted: &Wanted,
    field: &FieldShape,
    (iterations, products, most): (f64, f64, f64),
    cores: usize,
) -> Costs {
    let searches = searches(wanted);
    if searches == 0.0 {
        return Costs::default();
    }
    let (setup, kept, making) = once(field, wanted.speed, cores);
    let share = searches / wanted.spins.each().len() as f64;
    let together = (products / iterations).clamp(1.0, TOGETHER as f64);
    Costs {
        time_s: setup + share * products / together * field.response(together.ceil() as usize, cores),
        first: with_margin(making),
        bytes: with_margin(kept + field.response_bytes(TOGETHER.min(most as usize))),
    }
}

/// Of the densities a state responds with, which take `products` with A + B.
pub fn of_relaxation(field: Option<&FieldShape>, products: f64, cores: usize) -> Costs {
    let Some(field) = field else { return Costs::default() };
    Costs {
        // The first densities together, and the response alone.
        time_s: field.response(2, cores) + (products + 1.0) * field.response(1, cores),
        first: 0,
        bytes: with_margin(field.response_bytes(2)),
    }
}
