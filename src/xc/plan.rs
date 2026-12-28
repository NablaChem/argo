//! What is known about functionals on a grid before it exists: which grid an accuracy level takes, how much work it
//! will be, and how long that takes.

use super::Order;
use crate::grid::{BATCH, Spec};
use crate::integrals::ao_values::Extents;
use crate::integrals::{Basis, SECONDS_PER_FLOP};
use crate::planner::Accuracy;

/// The grid of an accuracy level, for [`Grid::sized`](crate::grid::Grid::sized). It is to be as good as 50, 75 and 99
/// radial points with 194, 302 and 590 directions everywhere are in PySCF (issue #61: at worst 5.1e-5, 7.6e-7 and 9.1e-8
/// hartree per atom, and 1.5e-5, 2.6e-6 and 2.8e-8 electrons, for nine small molecules). For the same molecules errors at
/// given densities are at most 2.7e-6, 3.8e-7 and 3.5e-8 hartree per atom and 5.7e-6, 1.2e-6 and 9.0e-8 electrons
/// (`xc_grids` in `matrices_tests.rs`). The last one misses its aim, as does every grid tried with up to 140 radial points
/// and 770 directions (4.1e-8). For others, up to benzene, ZnCl₂ and Kr, energies are within 3.7e-6, 9.5e-7 and 2.2e-7.
/// Few directions do near the nuclei; those that count are between atoms.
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

/// Counts that the time of every algorithm follows from.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Work {
    /// Grid points.
    pub points: f64,
    /// Σ over the points of the functions near their batch, and of the square of that number.
    pub near: f64,
    pub near2: f64,
}

/// Share of the points of the atomic grids that is left after the partition of space, if there is one.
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
                let near: f64 = groups
                    .iter()
                    .map(|&(b, e, n)| {
                        let d = (0..3).map(|k| (atoms[a][k] - atoms[b][k]).powi(2)).sum::<f64>().sqrt();
                        n * share(r, d, e + EDGE * edge)
                    })
                    .sum();
                let points = left * count * points as f64;
                sum.points += points;
                sum.near += points * near;
                sum.near2 += points * near * near;
            }
        }
        sum
    }

    /// Bytes that evaluations of `channels` channels on `cores` need for `nbf` functions: every core adds up matrices of
    /// its own, and has values, densities and matrices of the functions near a batch.
    pub fn memory_bytes(&self, nbf: usize, channels: usize, gradient: bool, cores: usize) -> u64 {
        let n = nbf as f64;
        // (Some batches have more functions near than most.)
        let near = (NEAR_AT_MOST * self.near / self.points.max(1.0)).min(n);
        let values = if gradient { 7.0 } else { 4.0 };
        let batch = BATCH as f64 * (values * near + 60.0) + 2.0 * near * near;
        (8.0 * ((cores + 1) as f64 * channels as f64 * n * n + cores as f64 * batch)) as u64
    }

    /// Bytes of the grid itself.
    pub fn grid_bytes(&self) -> u64 {
        32 * self.points as u64
    }

    /// Seconds on one core of making the grid, for so many atoms.
    pub fn setup(&self, natm: usize) -> f64 {
        SECONDS_PER_SHARE * self.points * NEIGHBOURS.min(natm as f64)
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
    /// in every pass. (Every pass has the values of the functions besides.)
    pub fn kernel(&self, channels: usize, gradient: bool, density: f64) -> f64 {
        self.common(channels, gradient, Order::Second) - self.values(gradient) + density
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
        SECONDS_PER_PRODUCT * self.near * if gradient { 8.0 } else { 2.0 }
    }

    fn values(&self, gradient: bool) -> f64 {
        self.near * if gradient { SECONDS_PER_DERIVATIVES } else { SECONDS_PER_VALUE }
    }

    /// Values of the basis functions and of the functional.
    fn common(&self, channels: usize, gradient: bool, order: Order) -> f64 {
        let results = if channels == 1 { order.closed() } else { order.open() };
        let each = SECONDS_PER_RESULT * if gradient { 4.0 } else { 1.0 };
        self.values(gradient) + self.points * each * (4 + results) as f64
    }
}

/// Wall time of a pass over the grid that takes `serial` seconds on one core and adds up matrices of so many `elements`.
pub fn wall_time(serial: f64, elements: f64, cores: usize) -> f64 {
    crate::par::wall_time(serial, cores, EFFICIENCY)
        + (cores - 1) as f64 * crate::par::SECONDS_PER_ACCUMULATED * elements
}

/// Functions near a batch at most, for the mean.
const NEAR_AT_MOST: f64 = 2.0;

// PROVISIONAL: orders of magnitude, from single runs on a busy machine. To be calibrated on a quiet one.

/// Share of every further core a pass puts to use.
const EFFICIENCY: f64 = 0.85;

/// Seconds per point and neighbour of its atom, of dividing space among them, and how many of them count at most.
const SECONDS_PER_SHARE: f64 = 2e-8;
const NEIGHBOURS: f64 = 60.0;

/// Seconds per point and function near it: its value, and its value with the first derivatives.
const SECONDS_PER_VALUE: f64 = 1.2e-8;
const SECONDS_PER_DERIVATIVES: f64 = 3e-8;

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
