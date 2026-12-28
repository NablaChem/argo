//! `solvent.*`: the reaction field, all that an energy, its derivatives and its responses need of the solvent.
//!
//! A density D and the nuclei have the potentials V_s = V_n,s − Σ_μν D_μν (μν|s) at the charges of the surface, s being
//! the Gaussian of unit charge at its point s. They induce the charges Q V (`surface.rs`), so that the solvent adds
//!
//! E = ½ Vᵀ Q V + E_CDS = ½ V_nᵀ Q V_n + E_CDS + Σ D_μν h_μν + ½ Σ D_μν J_μν[D],
//! h_μν = −Σ_s (μν|s) (Q V_n)_s, J_μν[D] = Σ_s (μν|s) (Q V_e[D])_s, V_e[D]_s = Σ D_μν (μν|s):
//!
//! a constant, a matrix for the core Hamiltonian and one for the Coulomb matrix, J being linear in D. A response adds
//! J of its densities, with the dielectric constant of its [`Speed`].
//!
//! The routes differ in how they solve the equations (`dense`: factors of the matrices, memory of points², time of
//! points³ once; `iterative`: nothing kept, every product with the matrices from scratch) and in the integrals (μν|s)
//! (`kept`: in memory; `direct`: as the density comes, in Hermite functions). They give the same up to the thresholds.

use std::sync::Arc;

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Par};

use super::cavity::Cavity;
use super::orientation::Orientation;
use super::surface::{Solved, Surface, radial};
use super::{Solvent, Speed, cds, hessian};
use crate::input::Molecule;
use crate::integrals::Basis;
use crate::integrals::coulomb::sites::{FunctionPairs, Sites};
use crate::integrals::coulomb::{Coulomb, SECONDS_PER_POINT};
use crate::integrals::lanes::V;
use crate::integrals::london;
use crate::papers::{Paper, used};
use crate::par::wall_time;
use crate::planner::{Accuracy, Edge, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

/// Points per sphere of the polarization's cavity, from the measured deviations of its energy from the converged one
/// over orientations of the molecule (`convergence_with_the_points`; kcal/mol, RMS): 110 points 0.004 to 0.23, 302 points
/// 0.001 to 0.07, 590 points 0.0003 to 0.016, and up to 0.8, 0.2 and 0.04 for a dianion of 87 kcal/mol. The levels are
/// far below the error they stand for, and all far below that of the model.
pub fn points(accuracy: Accuracy) -> usize {
    match accuracy {
        Accuracy::Spectroscopic => 590,
        Accuracy::Chemical => 302,
        Accuracy::Screening => 110,
    }
}

/// Residual of the iterative equations relative to the right-hand side.
fn residual(accuracy: Accuracy) -> f64 {
    match accuracy {
        Accuracy::Spectroscopic => 1e-11,
        Accuracy::Chemical => 1e-9,
        Accuracy::Screening => 1e-7,
    }
}

/// The error of a potential or an element of a matrix from what screening leaves out, over the integral threshold: far
/// below the residual of the SCF.
const SCREEN: f64 = 10.0;

/// How the reaction field is made, whatever the results.
#[derive(Clone, Copy, Debug)]
pub struct How {
    pub per_sphere: usize,
    /// Of the iterations; `None` with factors of the matrices.
    pub residual: Option<f64>,
    /// Whether the integrals stay in memory.
    pub kept: bool,
    pub threshold: f64,
}

enum Integrals {
    /// Function pairs × points.
    Kept {
        pairs: FunctionPairs,
        b: Mat<f64>,
    },
    Direct,
}

/// The reaction field of a molecule in a solvent.
pub struct ReactionField {
    pub solvent: Solvent,
    pub cavity: Cavity,
    /// How the grids on its spheres stand, and follow the nuclei.
    pub orientation: Orientation,
    pub surface: Surface,
    /// E_CDS (hartree).
    pub cds: f64,
    /// V_n, the potentials of the nuclei (points × 1).
    pub nuclear: Mat<f64>,
    /// The charges they induce when at rest, Q V_n, and their energy ½ V_nᵀ Q V_n.
    pub nuclear_charges: Mat<f64>,
    pub nuclear_energy: f64,
    /// Those of the nuclei.
    pub(super) charges: Vec<u32>,
    pub(super) coulomb: Coulomb,
    integrals: Integrals,
    /// For integrals that are not kept.
    pub(super) threshold: f64,
    shape: FieldShape,
}

impl std::fmt::Debug for ReactionField {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ReactionField({}, {} points)", self.solvent.name, self.cavity.len())
    }
}

/// Potentials of nuclei of charges `z` at `at` for the charges of a cavity.
pub fn nuclear_potentials(cavity: &Cavity, z: &[u32], at: &[[f64; 3]]) -> Mat<f64> {
    let of = |s: usize| -> f64 {
        let zeta = V::splat(cavity.zeta[s]);
        let potential = |(z, r): (&u32, &[f64; 3])| {
            let r2 = (0..3).map(|k| (r[k] - cavity.points[s][k]).powi(2)).sum();
            f64::from(*z) * radial::<1>(zeta, V::splat(r2))[0].0[0]
        };
        z.iter().zip(at).map(potential).sum()
    };
    let v = crate::par::map(cavity.len(), of);
    Mat::from_fn(v.len(), 1, |s, _| v[s])
}

impl ReactionField {
    pub fn new(mol: &Molecule, basis: &Basis, solvent: &Solvent, how: How) -> ReactionField {
        let (z, at) = (mol.charges(), &mol.coords_bohr);
        used(&[Paper::Marenich2009]);
        if z.iter().any(|z| [35, 53].contains(z)) {
            used(&[Paper::Engelage2018]);
        }
        let orientation = Orientation::of(&z, at, &mol.frame);
        let cavity = Cavity::new(at, &cds::cavity_radii(&z, solvent), how.per_sphere, &orientation);
        let surface = match how.residual {
            None => Surface::dense(&cavity, solvent),
            Some(residual) => Surface::iterative(&cavity, solvent, residual),
        };
        let nuclear = nuclear_potentials(&cavity, &z, at);
        let nuclear_charges = surface.solve(&cavity, &nuclear, Speed::Static).charges();
        let nuclear_energy = 0.5 * (nuclear.transpose() * &nuclear_charges)[(0, 0)];
        let coulomb = Coulomb::new(basis);
        let integrals = if how.kept {
            let b = coulomb.site_integrals(Sites { at: &cavity.points, zeta: Some(&cavity.zeta) });
            Integrals::Kept { pairs: coulomb.function_pairs(), b }
        } else {
            Integrals::Direct
        };
        let shape = FieldShape {
            points: cavity.len(),
            nbf: basis.nbf,
            function_pairs: basis.screened_pair_functions(),
            pair_work: basis.screened_pair_work(),
            dense: how.residual.is_none(),
            kept: how.kept,
        };
        ReactionField {
            solvent: *solvent,
            cds: cds::energy(&z, at, solvent, cds::POINTS, &orientation),
            cavity,
            orientation,
            surface,
            nuclear,
            nuclear_charges,
            nuclear_energy,
            charges: z,
            coulomb,
            integrals,
            threshold: how.threshold,
            shape,
        }
    }

    /// Costs of using it.
    pub fn shape(&self) -> FieldShape {
        self.shape
    }

    /// What the solvent adds to the repulsion of the nuclei: all of its energy that does not depend on the density.
    pub fn constant(&self) -> f64 {
        self.nuclear_energy + self.cds
    }

    /// What it adds to the core Hamiltonian: h.
    pub fn core(&self) -> Mat<f64> {
        self.matrices(&self.nuclear_charges).pop().expect("one set of charges") * faer::Scale(-1.0)
    }

    pub(super) fn sites(&self) -> Sites<'_> {
        Sites { at: &self.cavity.points, zeta: Some(&self.cavity.zeta) }
    }

    /// V_e[D], positive for a density of electrons, of every matrix of `d`: points × densities. Of a matrix that is not
    /// symmetric only the symmetric part has a potential.
    pub fn potentials(&self, d: &[&Mat<f64>]) -> Mat<f64> {
        match &self.integrals {
            Integrals::Kept { pairs, b } => {
                let mut packed = Mat::<f64>::zeros(pairs.len, d.len());
                for (k, d) in d.iter().enumerate() {
                    packed.col_as_slice_mut(k).copy_from_slice(&pairs.pack(d));
                }
                b.transpose() * packed
            }
            Integrals::Direct => {
                let symmetric: Vec<Mat<f64>> = d
                    .iter()
                    .map(|d| Mat::from_fn(d.nrows(), d.ncols(), |i, j| 0.5 * (d[(i, j)] + d[(j, i)])))
                    .collect();
                let v = self.coulomb.at_sites::<1>(&symmetric.iter().collect::<Vec<_>>(), self.sites(), self.threshold);
                Mat::from_fn(self.cavity.len(), d.len(), |s, k| v[k][s][0])
            }
        }
    }

    /// Σ_s (μν|s) q_s for every column of `q`.
    pub fn matrices(&self, q: &Mat<f64>) -> Vec<Mat<f64>> {
        match &self.integrals {
            Integrals::Kept { pairs, b } => {
                let sums = b * q;
                (0..q.ncols()).map(|k| pairs.unpack(sums.col_as_slice(k))).collect()
            }
            Integrals::Direct => self.coulomb.of_charges(q.as_ref(), self.sites(), self.threshold),
        }
    }

    /// The charges Q v for the potentials in every column of `v`, with all their derivatives need.
    pub fn solve(&self, v: &Mat<f64>, speed: Speed) -> Solved {
        self.surface.solve(&self.cavity, v, speed)
    }

    /// Makes what the first use of the optical dielectric constant adds to the memory.
    pub fn prepare_optical(&self) {
        self.surface.prepare(&self.cavity, Speed::Optical);
    }

    /// Gives up what the first use of the optical dielectric constant added to the memory.
    pub fn forget_optical(&self) {
        self.surface.forget(Speed::Optical);
    }

    /// The charges Q v for any number of potentials, the columns of `v`.
    pub fn charges_of(&self, v: &Mat<f64>, speed: Speed) -> Mat<f64> {
        let points = v.nrows();
        let some = |v: faer::MatRef<f64>| self.solve(&v.to_owned(), speed).charges();
        let all = |n: usize, of: &dyn Fn(usize, usize) -> Mat<f64>| {
            let mut q = Mat::<f64>::zeros(points, n);
            for first in (0..n).step_by(TOGETHER) {
                let count = TOGETHER.min(n - first);
                q.subcols_mut(first, count).copy_from(of(first, count));
            }
            q
        };
        if v.ncols() <= points {
            return all(v.ncols(), &|first, count| some(v.subcols(first, count)));
        }
        // (Q itself takes fewer solutions.)
        let unit = |first: usize, count| Mat::from_fn(points, count, |s, k| if s == first + k { 1.0 } else { 0.0 });
        let q = all(points, &|first, count| some(unit(first, count).as_ref()));
        let mut out = Mat::<f64>::zeros(points, v.ncols());
        matmul(out.as_mut(), Accum::Replace, &q, v, 1.0, faer::get_global_parallelism());
        out
    }

    /// J[D] of every density of `d`: what the solvent adds to its Coulomb matrix.
    pub fn response(&self, d: &[&Mat<f64>], speed: Speed) -> Vec<Mat<f64>> {
        self.matrices(&self.solve(&self.potentials(d), speed).charges())
    }

    /// What it adds to the derivatives of the Fock matrix with respect to a magnetic field about `origin`, over London
    /// orbitals and at the density `d` of all electrons (`integrals/london.rs`): the products of functions change in the
    /// potential of all charges in equilibrium, those of the nuclei and of the electrons. (The density changes by an
    /// antisymmetric matrix, which has no potential, so the charges stay as they are.)
    pub fn in_magnetic_field(&self, basis: &Basis, d: &Mat<f64>, origin: [f64; 3]) -> [Mat<f64>; 3] {
        let q = self.solve(&self.potentials(&[d]), Speed::Static).charges() - &self.nuclear_charges;
        london::of_charges(basis, &self.coulomb, q.col_as_slice(0), self.sites(), self.threshold, origin)
    }

    /// The potentials of all products of an orbital of `left` with one of `right` (coefficients in columns): points ×
    /// products, those of the first orbital of `right` with all of `left` first. With X these potentials, the
    /// interaction of products over the solvent is Xᵀ Q X, of a rank of at most the points.
    pub fn products(&self, left: &Mat<f64>, right: &Mat<f64>) -> Mat<f64> {
        let (nl, nr) = (left.ncols(), right.ncols());
        let mut out = Mat::<f64>::zeros(nl * nr, self.cavity.len());
        let mut fill = |pairs: &FunctionPairs, b: &Mat<f64>, first: usize| {
            let columns = crate::par::DisjointMat::new(&mut out);
            crate::par::for_each(b.ncols(), |s| {
                let one = pairs.unpack(b.col_as_slice(s));
                let mut half = Mat::<f64>::zeros(one.nrows(), nl);
                matmul(half.as_mut(), Accum::Replace, &one, left, 1.0, Par::Seq);
                // Every point writes its own column.
                let column = unsafe { columns.col(first + s) };
                let whole = faer::MatMut::from_column_major_slice_mut(column, nl, nr);
                matmul(whole, Accum::Replace, half.transpose(), right, 1.0, Par::Seq);
            });
        };
        match &self.integrals {
            Integrals::Kept { pairs, b } => fill(pairs, b, 0),
            Integrals::Direct => {
                let pairs = self.coulomb.function_pairs();
                for first in (0..self.cavity.len()).step_by(BLOCK) {
                    let range = first..(first + BLOCK).min(self.cavity.len());
                    let (at, zeta) = (&self.cavity.points[range.clone()], &self.cavity.zeta[range]);
                    fill(&pairs, &self.coulomb.site_integrals(Sites { at, zeta: Some(zeta) }), first);
                }
            }
        }
        out.transpose().to_owned()
    }
}

/// Points at a time for [`ReactionField::products`] when the integrals are not kept.
const BLOCK: usize = 64;

/// Potentials for which [`ReactionField::charges_of`] solves at a time.
const TOGETHER: usize = 64;

/// The size of a reaction field, and what it costs to use it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FieldShape {
    pub points: usize,
    pub nbf: usize,
    /// Rows of the integrals, and the work of making them (`Shape::Basis`).
    pub function_pairs: f64,
    pub pair_work: f64,
    pub dense: bool,
    pub kept: bool,
}

// Seconds on one core, from `field_timings`: gly1, gly2 and gly4, STO-3G to cc-pVTZ, 600 to 4100 points; and water, butane,
// octane, tetradecane and naphthalene, 230 to 5900 points, on one core and on six. For what takes more than 10 ms,
// measured over estimated times are 0.96 on one core and 1.03 on six (geometric means), 95 % and 87 % of them within a
// factor of 1.4. (The first use in a process and matrices of less than 600 points take longer.)

/// Per pair of points for a product with S, G or Gᵀ made on the way, and more for every vector.
const SECONDS_PER_INTERACTION: f64 = 4e-9;
const SECONDS_PER_VECTOR: f64 = 3.8e-10;
/// Per multiplication and addition of the factorizations, and per pair of points for the matrices.
const SECONDS_PER_FLOP: f64 = 2e-11;
const SECONDS_PER_ENTRY: f64 = 2.7e-8;
/// Per element of a triangular factor and solution; and of the integrals and product; the first is for reading it, the
/// second for every vector.
const SECONDS_PER_SOLUTION: [f64; 2] = [2.0e-10, 4.5e-11];
const SECONDS_PER_ELEMENT: [f64; 2] = [3.9e-10, 1.25e-10];
/// Per unit of pair work and point to make the integrals.
const SECONDS_PER_INTEGRAL: f64 = 1e-8;
/// Per unit of pair work for a density in Hermite functions, or a matrix from them.
const SECONDS_PER_PAIR: f64 = 1.2e-7;
/// Per pair of points for the derivatives of their interactions, and more for every combination of vectors.
const SECONDS_PER_SLOPE: [f64; 2] = [8e-9, 2e-9];
/// Derivatives with respect to points and to centres, over potentials of densities and matrices of charges that are
/// made on the way.
const SITE_SLOPES: f64 = 1.5;
const CENTER_SLOPES: f64 = 1.5;
/// Per pair of points for all [`surface::moved`](super::surface::moved) makes of it.
const SECONDS_PER_MOVED: f64 = 4e-8;
/// The integrals of the second derivatives, over potentials of one density that are made on the way, and per unit of pair
/// work for the matrices with a function of every pair differentiated.
const MOVED: f64 = 11.0;
const SECONDS_PER_MATRIX: f64 = 4e-7;
/// Products with S, G or Gᵀ in the iterations for the charges of a potential.
const PRODUCTS: f64 = 54.0;
/// Share of every further core put to use by what computes, and by what mostly moves data.
const COMPUTES: f64 = 0.8;
const MOVES: f64 = 0.25;

impl FieldShape {
    /// Of an accuracy level.
    fn of(mol: &Shape, basis: &Shape, solvent: &Solvent, accuracy: Accuracy, dense: bool, kept: bool) -> Option<Self> {
        let Shape::Molecule { charges, atoms, .. } = mol else { return None };
        let Shape::Basis { nbf, screened_pair_work, screened_pair_functions, .. } = *basis else { return None };
        Some(FieldShape {
            points: Cavity::count(atoms, &cds::cavity_radii(charges, solvent), points(accuracy)),
            nbf,
            function_pairs: screened_pair_functions,
            pair_work: screened_pair_work,
            dense,
            kept,
        })
    }

    fn squared(&self) -> f64 {
        (self.points as f64).powi(2)
    }

    /// Memory it keeps, without what the first use of the optical dielectric constant adds.
    pub fn bytes(&self) -> u64 {
        // A factor of S, two of 1 − f/2π G.
        let factors = if self.dense { 3.0 * self.squared() } else { 0.0 };
        let integrals = if self.kept { self.function_pairs * self.points as f64 } else { 0.0 };
        // The points themselves, those of an atom among each other, and the shell pairs.
        (8.0 * (factors + integrals + 600.0 * self.points as f64 + 12.0 * (self.nbf as f64).powi(2))) as u64
    }

    /// What the first [`ReactionField::solve`] with the optical dielectric constant adds to the memory, until
    /// [`ReactionField::forget_optical`].
    pub fn optical_bytes(&self) -> u64 {
        if self.dense { (2.0 * 8.0 * self.squared()) as u64 } else { 0 }
    }

    /// The memory it takes while that is made: the factors and the matrix.
    pub fn optical_setup_bytes(&self) -> u64 {
        self.optical_bytes() / 2 * 3
    }

    /// Making it.
    fn setup(&self, cores: usize) -> Estimate {
        let n = self.points as f64;
        let mut time_s = 1e-3 + wall_time(self.pair_work * 6e-7, cores, COMPUTES) + self.charges(1, cores);
        let mut more = 0.0;
        if self.dense {
            let serial = SECONDS_PER_ENTRY * self.squared() + SECONDS_PER_FLOP * n.powi(3);
            time_s += wall_time(serial, cores, MOVES);
            // The matrix next to its factors.
            more = 8.0 * self.squared();
        }
        if self.kept {
            time_s += wall_time(self.pair_work * n * SECONDS_PER_INTEGRAL, cores, MOVES);
        }
        Estimate { time_s, memory_bytes: self.bytes() + more as u64, disk_bytes: 0 }
    }

    /// Seconds of [`ReactionField::solve`] for `n` potentials; with the optical dielectric constant the first one takes
    /// [`FieldShape::optical_setup`] more.
    pub fn charges(&self, n: usize, cores: usize) -> f64 {
        let n = n as f64;
        if self.dense {
            // Four solutions with two triangular factors each.
            let [once, each] = SECONDS_PER_SOLUTION;
            wall_time(8.0 * self.squared() * (once + n * each), cores, MOVES)
        } else {
            let serial = PRODUCTS * self.squared() * (SECONDS_PER_INTERACTION + n * SECONDS_PER_VECTOR);
            wall_time(serial, cores, COMPUTES)
        }
    }

    /// Seconds for the factors that the optical dielectric constant needs.
    pub fn optical_setup(&self, cores: usize) -> f64 {
        let serial =
            0.5 * SECONDS_PER_ENTRY * self.squared() + SECONDS_PER_FLOP * 2.0 / 3.0 * (self.points as f64).powi(3);
        if self.dense { wall_time(serial, cores, MOVES) } else { 0.0 }
    }

    /// Seconds of [`ReactionField::potentials`] of `n` densities, and of [`ReactionField::matrices`] of as many charges.
    pub fn contraction(&self, n: usize, cores: usize) -> f64 {
        let (points, n) = (self.points as f64, n as f64);
        if self.kept {
            let [once, each] = SECONDS_PER_ELEMENT;
            wall_time(self.function_pairs * points * (once + n * each), cores, MOVES)
        } else {
            let serial = self.pair_work * (points * (0.93 + 0.07 * n) * SECONDS_PER_POINT + n * SECONDS_PER_PAIR);
            wall_time(serial, cores, COMPUTES)
        }
    }

    /// Seconds of [`ReactionField::response`] of `n` densities.
    pub fn response(&self, n: usize, cores: usize) -> f64 {
        2.0 * self.contraction(n, cores) + self.charges(n, cores)
    }

    /// Bytes [`ReactionField::response`] of `n` densities needs beyond what the field keeps, and the matrices it gives.
    pub fn response_bytes(&self, n: usize) -> u64 {
        // Densities and the matrices, also over pairs or Hermite functions.
        let functions = 2.0 * (self.nbf as f64).powi(2) + if self.kept { self.function_pairs } else { self.pair_work };
        (8.0 * n as f64 * (self.vectors() * self.points as f64 + functions)) as u64
    }

    /// Numbers per point and potential that it takes to solve for charges: the potential, all of [`Solved`] and copies, and
    /// all the vectors that the iterations keep.
    fn vectors(&self) -> f64 {
        if self.dense { 12.0 } else { 24.0 }
    }

    /// Seconds of [`ReactionField::derivatives`] of forms in the potentials of `sources`, with the static dielectric
    /// constant or, but for its factors, the optical one. `columns`: how many sources every form has, summed over the
    /// forms.
    pub fn derivatives(&self, sources: usize, columns: usize, cores: usize) -> f64 {
        let points = self.squared() * (SECONDS_PER_SLOPE[0] + columns as f64 * SECONDS_PER_SLOPE[1]);
        let direct = FieldShape { kept: false, ..*self };
        let functions =
            SITE_SLOPES * direct.contraction(sources, cores) + CENTER_SLOPES * direct.contraction(columns, cores);
        self.contraction(sources, cores) + self.charges(sources, cores) + wall_time(points, cores, COMPUTES) + functions
    }

    /// Bytes [`ReactionField::derivatives`] needs beyond what the field keeps.
    pub fn derivative_bytes(&self, sources: usize, columns: usize) -> u64 {
        let columns = columns as f64;
        // Potentials and all of `Solved`, with copies, for every source and column; densities, and potentials at Hermite
        // functions of one order more, twice.
        let points = self.points as f64 * (12.0 * sources as f64 + 12.0 * columns);
        let functions = sources as f64 * (self.nbf as f64).powi(2) + self.pair_work * (sources as f64 + 6.0 * columns);
        (8.0 * (points + functions)) as u64
    }

    /// Seconds of [`ReactionField::gradient`].
    pub fn gradient(&self, cores: usize) -> f64 {
        1e-3 + self.derivatives(1, 1, cores)
    }

    /// Bytes [`ReactionField::gradient`] needs beyond what the field keeps.
    pub fn gradient_bytes(&self) -> u64 {
        self.derivative_bytes(1, 1)
    }

    /// Seconds for the second derivatives at a fixed density and those of the Fock matrix, for `atoms` atoms.
    pub fn hessian(&self, atoms: usize, cores: usize) -> f64 {
        let (nx, points) = (3 * atoms, self.points as f64);
        let direct = FieldShape { kept: false, ..*self };
        let together = 3 * hessian::ATOMS;
        let batches = nx as f64 / together as f64;
        let own = self.contraction(1, cores) + self.charges(1, cores);
        let electrons = MOVED * direct.contraction(1, cores)
            + wall_time((atoms + 3) as f64 * self.pair_work * SECONDS_PER_MATRIX, cores, COMPUTES);
        let surface =
            wall_time(self.squared() * SECONDS_PER_MOVED + 6.0 * (nx * nx) as f64 * points * 2e-11, cores, COMPUTES);
        let changed = batches * (self.charges(together, cores) + self.contraction(together, cores));
        1e-3 + own + electrons + surface + changed
    }

    /// Bytes these need beyond what the field keeps, and what is kept of them.
    pub fn hessian_bytes(&self, atoms: usize, cores: usize) -> u64 {
        let (nx, points, n2) = (3.0 * atoms as f64, self.points as f64, (self.nbf as f64).powi(2));
        let together = 3.0 * (hessian::ATOMS.min(atoms)) as f64;
        // Of every coordinate the changes of potential, equations and charges; of some all of `Solved`, with copies.
        let vectors = points * (6.0 * nx + 20.0 * together);
        // The Hessian on every core.
        let hessians = 2.0 * cores as f64 * nx * nx;
        // Matrices over the functions for the coordinates of some atoms, and potentials at Hermite functions.
        let functions = if self.kept { self.function_pairs } else { 2.0 * self.pair_work };
        let matrices = together * (2.0 * n2 + functions + 3.0 * self.pair_work) + 8.0 * n2;
        // (The largest parts of these are not needed at the same time: measured 0.44 to 0.54 of the sum.)
        (8.0 * 0.6 * (vectors + hessians + matrices)) as u64
    }

    /// Seconds of [`ReactionField::in_magnetic_field`].
    pub fn magnetic(&self, cores: usize) -> f64 {
        let direct = FieldShape { kept: false, ..*self };
        self.contraction(1, cores) + self.charges(1, cores) + CENTER_SLOPES * direct.contraction(1, cores)
    }

    /// Bytes it needs beyond what the field keeps, with the matrices it gives.
    pub fn magnetic_bytes(&self) -> u64 {
        // Potentials at Hermite functions of one order more, and what is made of them; the matrices, twice.
        let functions = 6.0 * (self.nbf as f64).powi(2) + 6.0 * self.pair_work;
        self.response_bytes(1) + (8.0 * functions) as u64
    }

    /// Seconds of [`ReactionField::products`] of `left` with `right` orbitals.
    pub fn products(&self, left: usize, right: usize, cores: usize) -> f64 {
        let (n, l, r) = (self.nbf as f64, left as f64, right as f64);
        let made = if self.kept { 0.0 } else { self.pair_work * SECONDS_PER_INTEGRAL };
        let each = made + (n * n * l + n * l * r) * 3.8e-11 + n * n * 2e-9;
        wall_time(self.points as f64 * each, cores, MOVES)
    }

    /// Seconds of the interactions Xᵀ Q X of all products of `left` with `right` orbitals over the solvent.
    pub fn interactions(&self, left: usize, right: usize, cores: usize) -> f64 {
        let (points, n) = (self.points as f64, (left * right) as f64);
        let solutions = (left * right).min(self.points);
        let solve = solutions as f64 / TOGETHER as f64 * self.charges(TOGETHER, cores);
        let q = if left * right > self.points { 2.0 * points * points * n } else { 0.0 };
        self.products(left, right, cores)
            + solve
            + wall_time(SECONDS_PER_FLOP * (q + 2.0 * points * n * n), cores, COMPUTES)
    }

    /// Bytes these need without the interactions themselves.
    pub fn interactions_bytes(&self, left: usize, right: usize) -> u64 {
        let (points, n) = (self.points as f64, (left * right) as f64);
        let q = if n > points { points * points } else { 0.0 };
        let solve = self.vectors() * points * n.min(TOGETHER as f64);
        // (Before these, integrals of some points where they are not kept, and as many as they are made on the cores.)
        let made = if self.kept { 0.0 } else { 2.0 * BLOCK as f64 * self.function_pairs };
        (8.0 * (2.0 * points * n + made.max(q + solve))) as u64
    }
}

/// See the top of this file.
pub struct FieldEdge {
    dense: bool,
    kept: bool,
}

pub fn edges() -> Vec<Box<dyn Edge>> {
    let all = [(true, true), (true, false), (false, true), (false, false)];
    all.map(|(dense, kept)| Box::new(FieldEdge { dense, kept }) as Box<dyn Edge>).into()
}

impl Edge for FieldEdge {
    fn id(&self) -> &'static str {
        match (self.dense, self.kept) {
            (true, true) => "solvent.dense.kept",
            (true, false) => "solvent.dense.direct",
            (false, true) => "solvent.iterative.kept",
            (false, false) => "solvent.iterative.direct",
        }
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis, Kind::Solvent]
    }

    fn output(&self) -> Kind {
        Kind::ReactionField
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [mol, basis, Shape::Solvent(solvent)] = inputs else { return None };
        let shape = FieldShape::of(mol, basis, solvent, ctx.accuracy(), self.dense, self.kept)?;
        Some((shape.setup(ctx.cores()), Shape::ReactionField(shape)))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, Value::Solvent(solvent)] = inputs else { unreachable!() };
        let accuracy = ctx.accuracy();
        let how = How {
            per_sphere: points(accuracy),
            residual: (!self.dense).then(|| residual(accuracy)),
            kept: self.kept,
            threshold: SCREEN * accuracy.integral_threshold(),
        };
        Ok(Value::ReactionField(Arc::new(ReactionField::new(mol.molecule(), basis.basis(), solvent, how))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hf::routes::Route;
    use crate::input::Request;
    use crate::reference;

    /// The density of the gas phase.
    fn density(request: &Request) -> Mat<f64> {
        let mut gas = request.clone();
        gas.solvent = None;
        let route = Route { force: &["ints.eri.s8.hgp"], ..Route::at(Accuracy::Spectroscopic) };
        let Value::Scf(scf) = route.solve(&gas, Kind::Scf).unwrap().unwrap().value else { unreachable!() };
        scf.density()
    }

    fn field(request: &Request, how: How) -> (ReactionField, Basis) {
        let basis = Basis::new(&request.molecule, &request.basis).unwrap();
        (ReactionField::new(&request.molecule, &basis, request.solvent.unwrap(), how), basis)
    }

    const EXACT: How = How { per_sphere: 302, residual: None, kept: true, threshold: 1e-14 };

    fn dot(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
        (0..a.ncols()).map(|k| a.col(k).transpose() * b.col(k)).sum()
    }

    /// Every term of the energy of a given density against the reference, for both dielectric constants.
    #[test]
    fn terms_of_the_energy_are_those_of_the_reference() {
        let cases = reference::load("solvent");
        assert!(cases.len() >= 10);
        for case in &cases {
            let request = case.request();
            let d = density(&request);
            let (f, _) = field(&request, EXACT);
            let c = &f.cavity;
            let ve = f.potentials(&[&d]);
            let flux = |v: &Mat<f64>| (0..c.len()).map(|s| c.area(s) * v[(s, 0)]).sum::<f64>();
            let mut values = vec![
                ("cavity_area", c.areas().iter().sum()),
                ("nuclear_flux", flux(&f.nuclear)),
                ("electronic_flux", flux(&ve)),
            ];
            let names = [
                ["nuclear_static", "mixed_static", "electronic_static"],
                ["nuclear_optical", "mixed_optical", "electronic_optical"],
            ];
            for speed in [Speed::Static, Speed::Optical] {
                let qn = f.solve(&f.nuclear, speed).charges();
                let qe = f.solve(&ve, speed).charges();
                let terms = [0.5 * dot(&f.nuclear, &qn), -dot(&ve, &qn), 0.5 * dot(&ve, &qe)];
                values.extend(names[speed as usize].into_iter().zip(terms));
            }
            let mut worst = 0.0f64;
            for (property, value) in values {
                let expected = case.value(property, "pyscf");
                worst = worst.max((value - expected).abs() / reference::tolerance(property, expected));
                assert!(
                    (value - expected).abs() < reference::tolerance(property, expected),
                    "{}: {property} {value} {expected}",
                    case.name
                );
            }
            println!("{}: {} points, {worst:.1e} of the tolerance", case.name, c.len());
        }
    }

    /// Every route of the planner gives the same reaction field, within what the accuracy level allows; the products of
    /// orbitals have the potentials of their densities; and the charges cancel those of the molecule.
    #[test]
    fn all_routes_give_the_same_field() {
        let ids: Vec<_> = crate::edges(crate::input::Theory::HartreeFock)
            .iter()
            .filter(|e| e.output() == Kind::ReactionField)
            .map(|e| e.id())
            .collect();
        assert!(ids.len() >= 4);
        for (state, solvent) in [("0 1", "water"), ("1 2", "toluene")] {
            let mut request =
                crate::input::request_of("hf/6-31g*", state, "O 0 0 0.1\nH 0 0.76 -0.47\nCl 0 -1.4 -0.8\n");
            request.solvent = crate::solvent::named(solvent);
            let basis = Basis::new(&request.molecule, &request.basis).unwrap();
            let n = basis.nbf;
            let x = |i: usize, j: usize| ((i * 7 + j * 13) as f64 * 0.37).sin();
            // Not symmetric, as transition densities are not.
            let d = [Mat::from_fn(n, n, |i, j| if i == j { 1.0 } else { 0.1 * x(i, j) }), Mat::from_fn(n, n, x)];
            let (left, right) = (Mat::from_fn(n, 3, x), Mat::from_fn(n, 4, |i, j| x(j, i)));
            for (accuracy, allowed) in
                [(Accuracy::Spectroscopic, 1e-9), (Accuracy::Chemical, 1e-7), (Accuracy::Screening, 1e-5)]
            {
                let exact = field(&request, How { per_sphere: points(accuracy), ..EXACT }).0;
                for id in &ids {
                    let route = Route { force: &[id], ..Route::at(accuracy) };
                    let solution = route.solve(&request, Kind::ReactionField).unwrap().unwrap();
                    assert_eq!(solution.ids, [*id]);
                    let Value::ReactionField(f) = solution.value else { unreachable!() };
                    let close = |a: &Mat<f64>, b: &Mat<f64>, what: &str| {
                        let error = (a - b).norm_max() / b.norm_max().max(1.0);
                        assert!(error < allowed, "{id} {accuracy:?} {what}: {error:e}");
                    };
                    assert!((f.constant() - exact.constant()).abs() < allowed, "{id}");
                    close(&f.core(), &exact.core(), "core");
                    let v = f.potentials(&[&d[0], &d[1]]);
                    close(&v, &exact.potentials(&[&d[0], &d[1]]), "potentials");
                    for speed in [Speed::Static, Speed::Optical] {
                        let j = f.response(&[&d[0], &d[1]], speed);
                        for (j, e) in j.iter().zip(&exact.response(&[&d[0], &d[1]], speed)) {
                            close(j, e, "response");
                        }
                    }
                    let products = f.products(&left, &right);
                    let mut expected = Mat::zeros(f.cavity.len(), 12);
                    for l in 0..3 {
                        for r in 0..4 {
                            let one = Mat::from_fn(n, n, |i, j| left[(i, l)] * right[(j, r)]);
                            expected.col_mut(l + 3 * r).copy_from(exact.potentials(&[&one]).col(0));
                        }
                    }
                    close(&products, &expected, "products");
                }
                let whole: f64 = exact.nuclear_charges.col_as_slice(0).iter().sum();
                let nuclei: u32 = request.molecule.charges().iter().sum();
                let f = 1.0 - 1.0 / exact.solvent.dielectric(Speed::Static);
                assert!((whole / f64::from(nuclei) + f).abs() < 0.01, "{whole}");
            }
        }
    }

    /// Measurements, not a test: the energy of the polarization against the points per sphere, for several orientations
    /// of the molecules, which show the error of the points on their own.
    #[test]
    #[ignore]
    fn convergence_with_the_points() {
        let rules = [50, 110, 194, 302, 434, 590, 770];
        println!("RMS deviations (kcal/mol) from the mean over orientations at 770 points: {rules:?}");
        for case in reference::load("solvent") {
            let mut all: Vec<Vec<f64>> = Vec::new();
            for turn in 0..5 {
                let mut request = case.request();
                let (s, c) = (f64::from(turn) * 0.7).sin_cos();
                let (t, u) = (f64::from(turn) * 1.1).sin_cos();
                for r in &mut request.molecule.coords_bohr {
                    let [x, y, z] = *r;
                    let (x, y) = (c * x - s * y, s * x + c * y);
                    *r = [x, u * y - t * z, t * y + u * z];
                }
                let d = density(&request);
                all.push(
                    (rules.iter())
                        .map(|&per_sphere| {
                            let (f, _) = field(&request, How { per_sphere, ..EXACT });
                            let ve = f.potentials(&[&d]);
                            let v = &f.nuclear - &ve;
                            627.5095 * 0.5 * dot(&v, &f.solve(&v, Speed::Static).charges())
                        })
                        .collect(),
                );
            }
            let mean = all.iter().map(|e| e[rules.len() - 1]).sum::<f64>() / all.len() as f64;
            let of = |k: usize| (all.iter().map(|e| (e[k] - mean).powi(2)).sum::<f64>() / all.len() as f64).sqrt();
            let errors: Vec<String> = (0..rules.len()).map(|k| format!("{:.4}", of(k))).collect();
            println!("CONVERGENCE {:<46} {mean:8.3} {}", case.name, errors.join(" "));
        }
    }

    /// Measurements, not a test: times against estimates. ARGO_FIELD_CASES: comma list of basis:input file.
    #[test]
    #[ignore]
    fn field_timings() {
        for case in std::env::var("ARGO_FIELD_CASES").unwrap().split(',') {
            let (name, file) = case.rsplit_once(':').unwrap();
            let mut request = crate::input::with_basis(&std::fs::read_to_string(file).unwrap(), name);
            request.solvent = crate::solvent::named("water");
            let basis = Basis::new(&request.molecule, name).unwrap();
            let d = Mat::<f64>::identity(basis.nbf, basis.nbf);
            let orbitals = Mat::from_fn(basis.nbf, basis.nbf, |i, j| ((i * 7 + j * 13) as f64).sin());
            let (left, right) = (orbitals.subcols(0, basis.nbf / 6).to_owned(), orbitals);
            for (per_sphere, cores) in [(110, 1), (302, 1), (302, 6)] {
                rayon::ThreadPoolBuilder::new().num_threads(cores).build().unwrap().install(|| {
                    for (dense, kept) in [(true, true), (true, false), (false, true), (false, false)] {
                        let time = |f: &mut dyn FnMut()| {
                            let start = std::time::Instant::now();
                            f();
                            start.elapsed().as_secs_f64()
                        };
                        let how = How { per_sphere, residual: (!dense).then_some(1e-9), kept, threshold: 1e-10 };
                        if kept && basis.screened_pair_functions() * per_sphere as f64 * 0.4 * request.molecule.natm() as f64 > 3e9 {
                            continue;
                        }
                        let mut f = None;
                        let setup = time(&mut || f = Some(field(&request, how).0));
                        let f = f.unwrap();
                        let s = f.shape();
                        println!("FIELD {name} atoms {} n {} work {:.2e} points {} cores {cores} dense {dense} kept {kept}: setup {setup:.3} ({:.3})", request.molecule.natm(), basis.nbf, s.pair_work, s.points, s.setup(cores).time_s);
                        for k in [1, 8] {
                            let ds: Vec<&Mat<f64>> = vec![&d; k];
                            let (mut v, mut q) = (Mat::new(), Mat::new());
                            let potentials = time(&mut || v = f.potentials(&ds));
                            f.solve(&v, Speed::Static);
                            let charges = time(&mut || q = f.solve(&v, Speed::Static).charges());
                            let matrices = time(&mut || drop(f.matrices(&q)));
                            println!("  densities {k}: potentials {potentials:.4} matrices {matrices:.4} ({:.4}) charges {charges:.4} ({:.4})", s.contraction(k, cores), s.charges(k, cores));
                        }
                        // (Without zeros, which screening would leave out.)
                        let full = Mat::from_fn(basis.nbf, basis.nbf, |i, j| 0.1 * ((i + j) as f64).cos());
                        let gradient = time(&mut || drop(f.gradient(&full)));
                        println!("  gradient {gradient:.4} ({:.4})", s.gradient(cores));
                        let magnetic = time(&mut || drop(f.in_magnetic_field(&basis, &full, [0.0; 3])));
                        println!("  magnetic {magnetic:.4} ({:.4})", s.magnetic(cores));
                        // (As for the derivatives of polarizabilities.)
                        let sources = [crate::solvent::gradient::Source { nuclei: 1.0, density: Some(&full) }; 10];
                        let forms: Vec<_> =
                            (0..6).map(|p| [(0, 4 + p, 1.0), (1 + p % 3, 1 + if p < 3 { p } else { (p + 1) % 3 }, 1.0)]).collect();
                        let forms: Vec<&[_]> = forms.iter().map(|f| &f[..]).collect();
                        let forms = time(&mut || drop(f.derivatives(&sources, &forms, Speed::Static)));
                        println!("  forms {forms:.4} ({:.4})", s.derivatives(10, 21, cores));
                        let second = time(&mut || {
                            let at = f.second_derivatives(&full);
                            f.fock_derivatives(&at, |_, _| ());
                        });
                        println!("  Hessian {second:.4} ({:.4})", s.hessian(request.molecule.natm(), cores));
                        if dense && basis.nbf < 700 {
                            let products = time(&mut || drop(f.products(&left, &right)));
                            println!("  products {products:.3} ({:.3})", s.products(left.ncols(), right.ncols(), cores));
                        }
                    }
                });
            }
        }
    }
}
