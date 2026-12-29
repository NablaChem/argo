//! What is known about functionals on a grid before it exists: which grid an accuracy level takes, how much work it
//! will be, and how long that takes.

use super::Order;
use crate::grid::{BATCH, REACH, Spec};
use crate::integrals::ao_values::Extents;
use crate::integrals::{Basis, SECONDS_PER_FLOP};
use crate::planner::Accuracy;

/// The grid of an accuracy level, for [`Grid::sized`](crate::grid::Grid::sized). It is to be as good as 50, 75 and 99
/// radial points with 194, 302 and 590 directions everywhere are in PySCF (issue #61: at worst 5.1e-5, 7.6e-7 and 9.1e-8
/// hartree per atom, and 1.5e-5, 2.6e-6 and 2.8e-8 electrons, for nine small molecules). For the same molecules errors at
/// given densities are at most 1.0e-6, 3.4e-7 and 2.7e-9 hartree per atom and 2.7e-6, 3.8e-7 and 9.1e-9 electrons
/// (`xc_grids` in `matrices_tests.rs`). For others, up to benzene, ZnCl₂ and Kr, energies are within 2.6e-6, 7.7e-7 and
/// 1.4e-7, electrons within 5.7e-5, 9.1e-6 and 6.8e-6 (at chemical accuracy that is NH₄⁺, the next has 1.1e-6).
/// Few directions do near the nuclei; those that count are between atoms, in the fourth region.
pub fn spec(accuracy: Accuracy) -> Spec {
    match accuracy {
        Accuracy::Screening => Spec { radial: 50, angular: [26, 50, 194, 302, 194] },
        Accuracy::Chemical => Spec { radial: 75, angular: [26, 110, 302, 434, 302] },
        Accuracy::Spectroscopic => Spec { radial: 99, angular: [50, 194, 590, 590, 590] },
    }
}

/// Values of basis functions below this, and orbitals, are left out. That changes energies by at most 7e-8, 1e-8 and
/// 1e-9 hartree per atom, the square of the cutoff rather than the cutoff itself, since E and V leave out the same.
pub fn cutoff(accuracy: Accuracy) -> f64 {
    match accuracy {
        Accuracy::Screening => 1e-5,
        Accuracy::Chemical => 1e-6,
        Accuracy::Spectroscopic => 1e-8,
    }
}

/// The coarse grid for the way to a solution (`ks/coarse.rs`), whatever the accuracy level: the fine one corrects it, so
/// that all that counts is that it gives about the same changes. (With the grid of the screening level an SCF takes no
/// more iterations at all, but each has 2.5 times the points; with 25 radial points and 50 directions at most it takes 2 to
/// 6 more, and a third evaluation on the fine grid.)
pub const COARSE: Spec = Spec { radial: 35, angular: [26, 50, 110, 110, 50] };

/// [`cutoff`] for it.
pub const COARSE_CUTOFF: f64 = 1e-5;

/// Counts that the time of every algorithm follows from.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Work {
    /// Grid points.
    pub points: f64,
    /// Σ over the points of the functions near their batch, and of the square and the cube of that number.
    pub near: f64,
    pub near2: f64,
    pub near3: f64,
    /// Σ over the points of the steps to divide space there ([`steps`]), and of the pairs of atoms within its reach.
    pub steps: f64,
    pub pairs: f64,
}

/// Share of the points of the atomic grids that is left after the partition of space, if there is one: 0.97 for water,
/// 0.93 for ethane, 0.84 to 0.90 for 20 to 152 atoms.
const POINTS_LEFT: f64 = 0.9;

/// Atoms and radii looked at, at most: the others are like them.
const ATOMS: usize = 32;
const RADII: usize = 16;

/// How much the size of a batch extends the reach of functions, in edges of the cube its points fill.
const EDGE: f64 = 0.5;

impl Work {
    /// Expected for the grid `spec` around nuclei of `charges` with these functions, counted as far as they exceed
    /// `cutoff`: from the share of each sphere of the atomic grids that every shell reaches. Takes milliseconds.
    pub fn expected(basis: &Basis, charges: &[u32], spec: Spec, cutoff: f64) -> Work {
        let (extents, reach) = (Extents::new(basis, cutoff), basis.reach());
        let mut atoms = vec![[0.0; 3]; charges.len()];
        basis.shells.iter().for_each(|s| atoms[s.atom] = s.center);
        // Shells of an atom that reach equally far (all of the same kind) as one.
        let mut groups: Vec<(usize, f64, f64)> = Vec::new();
        for (i, s) in basis.shells.iter().enumerate() {
            let (e, n) = (extents.of(i), s.nfunc() as f64);
            match groups.iter_mut().rev().take_while(|g| g.0 == s.atom).find(|g| g.1 == e) {
                Some(g) => g.2 += n,
                None => groups.push((s.atom, e, n)),
            }
        }
        let every = charges.len().div_ceil(ATOMS).max(1);
        let left = if charges.len() == 1 { 1.0 } else { POINTS_LEFT };
        let mut sum = Work::default();
        for a in (0..charges.len()).step_by(every) {
            let count = every.min(charges.len() - a) as f64;
            let spheres = spec.spheres(charges[a] as usize, reach[a]);
            for some in spheres.chunks(spheres.len().div_ceil(RADII)) {
                let r = some[some.len() / 2].0;
                let points: usize = some.iter().map(|s| s.1).sum();
                let (first, last) = (some[0].0, some[some.len() - 1].0);
                // The volume of so many points there, and of a batch.
                let volume = 4.0 * std::f64::consts::PI * r * r * (last - first).max(0.1 * r);
                let edge = (volume * BATCH as f64 / points as f64).cbrt();
                let away = |b: &[f64; 3]| (0..3).map(|k| (atoms[a][k] - b[k]).powi(2)).sum::<f64>().sqrt();
                let near: f64 = groups.iter().map(|&(b, e, n)| n * share(r, away(&atoms[b]), e + EDGE * edge)).sum();
                let close = atoms.iter().filter(|b| away(b) < REACH * r).count() as f64;
                let points = left * count * points as f64;
                sum.steps += points * steps(close);
                sum.pairs += points * close.powi(2);
                sum.points += points;
                sum.near += points * near;
                sum.near2 += points * near.powi(2);
                sum.near3 += points * near.powi(3);
            }
        }
        sum
    }

    /// That of an evaluation if the share `share` of them is this work and the rest `other`.
    pub fn mean(&self, other: &Work, share: f64) -> Work {
        let of = |a: f64, b: f64| share * a + (1.0 - share) * b;
        Work {
            points: of(self.points, other.points),
            near: of(self.near, other.near),
            near2: of(self.near2, other.near2),
            near3: of(self.near3, other.near3),
            steps: of(self.steps, other.steps),
            pairs: of(self.pairs, other.pairs),
        }
    }

    /// Bytes that evaluations of `channels` channels on `cores` need for `nbf` functions: every core adds up matrices of
    /// its own, and has values, densities and matrices of the functions near a batch.
    pub fn memory_bytes(&self, nbf: usize, channels: usize, gradient: bool, cores: usize) -> u64 {
        let n = nbf as f64;
        let near = self.near_at_most(nbf);
        let values = if gradient { 7.0 } else { 4.0 };
        let batch = BATCH as f64 * (values * near + 60.0) + 2.0 * near * near;
        (8.0 * ((cores + 1) as f64 * channels as f64 * n * n + cores as f64 * batch)) as u64
    }

    /// Functions near a batch at most: some have more than others.
    fn near_at_most(&self, nbf: usize) -> f64 {
        (NEAR_AT_MOST * self.near / self.points.max(1.0)).min(nbf as f64)
    }

    /// Bytes that the gradient needs for `nbf` functions, all of them on every core.
    pub fn gradient_bytes(&self, nbf: usize, channels: usize, gradient: bool, cores: usize) -> u64 {
        let near = self.near_at_most(nbf);
        // Values, products with the density matrix, changes of the energy.
        let values = if gradient { 10.0 } else { 4.0 } + channels as f64 + 3.0;
        (8.0 * cores as f64 * (near * near + BATCH as f64 * (values * near + 60.0))) as u64
    }

    /// Bytes that the second derivatives need for `nbf` functions of `atoms` atoms, with the potentials' derivatives for
    /// so many of these `together` ([`atoms_together`]), which all cores add to.
    pub fn second_derivative_bytes(
        &self,
        (nbf, atoms): (usize, usize),
        channels: usize,
        gradient: bool,
        (together, cores): (usize, usize),
    ) -> u64 {
        let (n, c, near) = (nbf as f64, channels as f64, self.near_at_most(nbf));
        let g = if gradient { 1.0 } else { 0.0 };
        let (all, close) = (3.0 * atoms as f64, 3.0 * atoms as f64 * near / n);
        // Values, products with the density matrix and with the potential; changes of densities and fields, twice.
        let points = near * (10.0 + 10.0 * g + c + 12.0) + close * 4.0 * c * (1.0 + 3.0 * g);
        // Of the weights by the atoms in reach of every point, and what one is made in: a matrix for each of its cells.
        let reach = (NEAR_AT_MOST * (self.pairs / self.points.max(1.0)).sqrt()).min(atoms as f64);
        let weights = 9.0 * reach.powi(2) * (BATCH as f64 + reach);
        // Matrices over the near functions, and second derivatives.
        let batch = BATCH as f64 * points + weights + (c + 4.0) * near * near + 2.0 * close * close + all * all;
        (8.0 * (3.0 * together as f64 * c * n * n + cores as f64 * batch)) as u64
    }

    /// Bytes of the grid itself.
    pub fn grid_bytes(&self) -> u64 {
        32 * self.points as u64
    }

    /// Wall time of making the grid.
    pub fn setup(&self, cores: usize) -> f64 {
        crate::par::wall_time(SECONDS_PER_SHARE * self.steps, cores, EFFICIENCY_SETUP)
    }

    /// Seconds on one core of the energy and the potentials from density matrices.
    pub fn from_matrices(&self, channels: usize, gradient: bool) -> f64 {
        self.common(channels, gradient, Order::First)
            + channels as f64 * (self.density(gradient) + self.matrix(gradient))
    }

    /// The same from occupied orbitals, so many in each channel.
    pub fn from_orbitals(&self, occupied: &[usize], gradient: bool) -> f64 {
        self.common(occupied.len(), gradient, Order::First)
            + occupied.iter().map(|&n| self.orbitals(n, gradient) + self.matrix(gradient)).sum::<f64>()
    }

    /// Seconds of evaluating the kernel, from whatever gives the density in `density` seconds: once if it is kept, else
    /// in every pass, which has the values of the functions anyway.
    pub fn kernel(&self, channels: usize, gradient: bool, density: f64, kept: bool) -> f64 {
        self.common(channels, gradient, Order::Second) + density - if kept { 0.0 } else { self.values(gradient) }
    }

    /// Seconds of a pass of the response for `count` changes of density matrices.
    pub fn response_of_matrices(&self, channels: usize, gradient: bool, count: usize) -> f64 {
        self.values(gradient) + (count * channels) as f64 * (self.density(gradient) + self.matrix(gradient))
    }

    /// Seconds of a pass of the response for `count` changes of occupied orbitals.
    pub fn response_of_orbitals(&self, occupied: &[usize], gradient: bool, count: usize) -> f64 {
        let n: usize = occupied.iter().sum();
        let products = if gradient { 4 + 4 * count } else { 1 + 2 * count };
        self.values(gradient)
            + SECONDS_PER_FLOP * 2.0 * self.near * (n * products) as f64
            + (count * occupied.len()) as f64 * self.pointwise(gradient)
    }

    /// Seconds of what so many changes of occupied orbitals do at the points, and of their products with each other
    /// (`Response::forms`).
    pub fn forms(&self, occupied: &[usize], gradient: bool, count: usize) -> f64 {
        let n: usize = occupied.iter().sum();
        let (products, values) = if gradient { (4 + 2 * count, 4) } else { (1 + count, 1) };
        let sums = self.points * (values * occupied.len() * count * count) as f64;
        self.values(gradient)
            + SECONDS_PER_FLOP * 2.0 * (self.near * (n * products) as f64 + sums)
            + (count * occupied.len()) as f64 * 0.5 * self.pointwise(gradient)
    }

    /// Seconds on one core of the gradient at fixed density matrices, from these: a product of all near functions with
    /// the density matrix, and for the slopes of densities a second one.
    pub fn gradient_from_matrices(&self, channels: usize, gradient: bool) -> f64 {
        self.gradient_common(channels, gradient) + channels as f64 * if gradient { 2.0 } else { 1.0 } * self.product()
    }

    /// The same from occupied orbitals, so many in each channel: two smaller products for each of those.
    pub fn gradient_from_orbitals(&self, occupied: &[usize], gradient: bool) -> f64 {
        let n: usize = occupied.iter().sum();
        self.gradient_common(occupied.len(), gradient)
            + SECONDS_PER_FLOP * 2.0 * if gradient { 4.0 } else { 2.0 } * self.near * n as f64
    }

    fn gradient_common(&self, channels: usize, gradient: bool) -> f64 {
        // Densities, potentials and what the moving functions change, function by function.
        let products = if gradient { 20.0 } else { 5.0 };
        self.functional(channels, gradient, Order::First)
            + self.near * if gradient { SECONDS_PER_SECOND } else { SECONDS_PER_DERIVATIVES }
            + channels as f64 * products * SECONDS_PER_PRODUCT * self.near
            + SECONDS_PER_WEIGHT * self.steps
    }

    /// Seconds on one core of the second derivatives of E at fixed density matrices and of the derivatives of the
    /// potentials by the coordinates of all `atoms`, which have `functions` functions together, in so many `passes`
    /// ([`atoms_together`]). Nearly all of it is one matrix over the near functions for every coordinate of an atom near.
    pub fn second_derivatives(
        &self,
        channels: usize,
        gradient: bool,
        (atoms, functions): (usize, usize),
        passes: usize,
    ) -> f64 {
        let g = if gradient { 1.0 } else { 0.0 };
        // Atoms near a point for each function near it.
        let share = atoms as f64 / functions as f64;
        let coordinates = 3.0 * share;
        let near = |per_near: f64, per_near2: f64| per_near * self.near + per_near2 * self.near2;
        // In every pass densities with their first changes, for these the kernel; once the second changes.
        let each = near(SECONDS_PER_PRODUCT * (5.0 + 20.0 * g), 0.0) + (1.0 + 3.0 * g) * self.product();
        let kernel = near(coordinates * SECONDS_PER_RESULT * (2.0 + 20.0 * g), 0.0);
        let once = near(SECONDS_PER_PRODUCT * (18.0 + 60.0 * g), SECONDS_PER_PRODUCT * 9.0 * share)
            + (1.0 - g) * 3.0 * self.product();
        let of_field = SECONDS_PER_FLOP * (1.0 + g) + SECONDS_PER_MOVED / BATCH as f64;
        let potentials = coordinates * (of_field * self.near3 + SECONDS_PER_PRODUCT * (1.0 + 3.0 * g) * self.near2)
            + 3.0 * (1.0 + g) * self.product();
        let values = if gradient { SECONDS_PER_THIRD } else { SECONDS_PER_SECOND } * self.near;
        self.common(channels, gradient, Order::Second)
            + SECONDS_PER_SECOND_WEIGHT * self.pairs
            + channels as f64 * (once + potentials)
            + passes as f64 * (values + channels as f64 * (each + kernel))
    }

    /// The product of all near functions with a full matrix over them.
    fn product(&self) -> f64 {
        (SECONDS_PER_FLOP * 2.0 + SECONDS_PER_MOVED / BATCH as f64) * self.near2
    }

    /// Seconds of the density of a channel from its matrix, and from `occupied` orbitals.
    pub fn density(&self, gradient: bool) -> f64 {
        self.square(gradient) + 0.5 * self.pointwise(gradient)
    }

    pub fn orbitals(&self, occupied: usize, gradient: bool) -> f64 {
        let products = if gradient { 2.0 } else { 1.0 };
        SECONDS_PER_FLOP * 2.0 * products * self.near * occupied as f64 + 0.5 * self.pointwise(gradient)
    }

    fn matrix(&self, gradient: bool) -> f64 {
        self.square(gradient) + 0.5 * self.pointwise(gradient)
    }

    /// A product with a matrix over the near functions, of which without gradients only half is needed, and moving
    /// that matrix from or to its place in the one over all functions.
    fn square(&self, gradient: bool) -> f64 {
        (SECONDS_PER_FLOP * if gradient { 2.0 } else { 1.0 } + SECONDS_PER_MOVED / BATCH as f64) * self.near2
    }

    /// Products of columns, point by point, for a density and for a potential.
    fn pointwise(&self, gradient: bool) -> f64 {
        SECONDS_PER_PRODUCT * self.near * if gradient { 3.0 } else { 2.0 }
    }

    fn values(&self, gradient: bool) -> f64 {
        self.near * if gradient { SECONDS_PER_DERIVATIVES } else { SECONDS_PER_VALUE }
    }

    /// Values of the basis functions and of the functional.
    fn common(&self, channels: usize, gradient: bool, order: Order) -> f64 {
        self.values(gradient) + self.functional(channels, gradient, order)
    }

    fn functional(&self, channels: usize, gradient: bool, order: Order) -> f64 {
        let results = if channels == 1 { order.closed() } else { order.open() };
        let each = SECONDS_PER_RESULT * if gradient { 4.0 } else { 1.0 };
        self.points * each * (4 + results) as f64
    }
}

/// Wall time of a pass over the grid that takes `serial` seconds on one core and adds up matrices of so many `elements`.
pub fn wall_time(serial: f64, elements: f64, cores: usize) -> f64 {
    crate::par::wall_time(serial, cores, EFFICIENCY)
        + (cores - 1) as f64 * crate::par::SECONDS_PER_ACCUMULATED * elements
}

/// Functions near a batch at most, for the mean.
const NEAR_AT_MOST: f64 = 2.0;

/// Atoms for whose coordinates the derivatives of the potentials of all channels fit into `memory` bytes: all that a
/// pass over the grid makes. One at least.
pub fn atoms_together(functions: usize, atoms: usize, channels: usize, memory: u64) -> usize {
    let one = (3 * 8 * functions * functions * channels) as u64;
    ((memory / one.max(1)) as usize).clamp(1, atoms.max(1))
}

// PROVISIONAL: calibrated for energies and first responses of four molecules (water/cc-pVQZ, hexane and Gly4/cc-pVDZ,
// benzene/cc-pVTZ) on 1 and 6 cores, by `ks::tests::ks_times`: within 30%, and a factor of two for water. Open shells and
// large molecules are not in that, nor is anything of second derivatives: those constants are orders of magnitude, from
// single runs on a busy machine. Gradients of closed shells are, for these four and naphthalene/cc-pVDZ on 1 and 5 cores,
// by `ks::grad_tests::gradient_times`: within 30% for GGAs, while the estimates of LDAs are up to 1.5 times the measured
// times, and up to 1.7 times for water, where all of it is less than 0.1 s.

/// Share of every further core a pass puts to use.
const EFFICIENCY: f64 = 0.76;

/// Seconds of dividing space, for each of the [`steps`]: within 10% for 8 to 74 atoms (alkanes, clusters of water,
/// cholesterol) on one core; for water, 0.02 s, a third of it.
pub const SECONDS_PER_SHARE: f64 = 1e-8;
const EFFICIENCY_SETUP: f64 = 0.55;

/// Boundaries between atoms looked at for a point with so many atoms in reach: those of its own cell; for each other cell
/// whether the atoms closest to the point leave anything of it, which takes one or two; and those of the few cells they
/// do leave. Counted for 3 to 152 atoms, that is within 20%, or 1.5 times too much for the chain of 152 and 3 atoms.
pub fn steps(atoms: f64) -> f64 {
    atoms * (2.5 + atoms.min(CELLS_LEFT))
}

const CELLS_LEFT: f64 = 7.0;

/// Seconds per point and function near it: its value, and its value with the first derivatives (exponentials take most of
/// both).
const SECONDS_PER_VALUE: f64 = 1.2e-8;
const SECONDS_PER_DERIVATIVES: f64 = 1.4e-8;

/// The same with the second and the third derivatives.
const SECONDS_PER_SECOND: f64 = 4.7e-8;
const SECONDS_PER_THIRD: f64 = 2e-7;

/// Seconds of the derivatives of the weights, for each of the [`steps`] that divided space (gradients of LDAs are
/// within 20% for 8 to 74 atoms), and of the second ones, for
/// each pair of atoms in reach (3 to 24 atoms, within a factor of two).
const SECONDS_PER_WEIGHT: f64 = 7.5e-9;
const SECONDS_PER_SECOND_WEIGHT: f64 = 1.6e-7;

/// Seconds per point, near function and product of two values.
const SECONDS_PER_PRODUCT: f64 = 3e-10;

/// Seconds per element of a matrix over near functions gathered or scattered.
const SECONDS_PER_MOVED: f64 = 1e-9;

/// Seconds per point and result of a functional.
const SECONDS_PER_RESULT: f64 = 2e-9;

/// Share of a sphere of radius `r` that lies within `e` of a point at distance `d` from its centre.
fn share(r: f64, d: f64, e: f64) -> f64 {
    if d + r <= e {
        1.0
    } else if (d - r).abs() >= e {
        0.0
    } else {
        ((e * e - (d - r).powi(2)) / (4.0 * d * r)).clamp(0.0, 1.0)
    }
}
