//! Geometry optimization on any energy surface. Depends on nothing else in argo but the list of papers: a surface is
//! whatever implements [`Surface`]. See `intent.md` for the method, its reasons and all references; the
//! algorithms are those of
//!
//! - Pulay, Fogarasi, J. Chem. Phys. 96, 2856 (1992) and Peng, Ayala, Schlegel, Frisch, J. Comput. Chem.
//!   17, 49 (1996): redundant internal coordinates and constraints in them;
//! - Fischer, Almlöf, J. Phys. Chem. 96, 9768 (1992): the first force constants;
//! - Broyden, Fletcher, Goldfarb, Shanno (1970), damped as by Powell, Lect. Notes Math. 630, 144 (1978):
//!   the curvature learnt from gradients;
//! - Moré, Sorensen, SIAM J. Sci. Stat. Comput. 4, 553 (1983): the step within a trust radius;
//! - Lanczos, J. Res. Natl. Bur. Stand. 45, 255 (1950), used as by Deglmann, Furche, J. Chem. Phys. 117,
//!   9535 (2002): the lowest curvature without a Hessian.
//!
//! geomeTRIC (Wang, Song, J. Chem. Phys. 144, 214108 (2016)) and optking gave ideas and test cases.
//!
//! - `coords`      — redundant internal coordinates and which of them a molecule gets
//! - `constraints` — what is held or driven, and the directions that remain free
//! - `model`       — the quadratic model of the surface from the points seen so far
//! - `step`        — the step within the trust radius, and moving the atoms along it
//! - `minimum`     — whether a stationary point is a minimum
//! - `minimize`    — the optimization
//!
//! Coordinates are flat: x, y, z of the first atom, of the second, … in bohr; energies in hartree.

mod constraints;
pub(crate) mod coords;
mod dual;
#[cfg(test)]
mod limit_tests;
mod linalg;
mod minimize;
mod minimum;
mod model;
#[cfg(test)]
mod potential;
mod step;
#[cfg(test)]
mod tests;

use faer::Mat;

pub use minimize::{changed_bonds, minimize};
pub use minimum::{Minimum, Nature};

/// Energy and its gradient at a geometry.
#[derive(Clone, Debug)]
pub struct Point {
    pub energy: f64,
    pub gradient: Vec<f64>,
}

/// An energy surface.
pub trait Surface {
    fn evaluate(&mut self, x: &[f64]) -> Result<Point, String>;

    /// Whether the point evaluated last may lie on another surface (states that cross): a shorter step is better, and
    /// the point does not count. The surface gives up asking for that after a while.
    fn doubtful(&mut self) -> bool {
        false
    }

    /// Called with the geometry the next ones are steps from, which of those evaluated since the last call is the one
    /// kept. (What was found at a geometry that is given up must not decide how later ones are understood.)
    fn stands_at(&mut self, _x: &[f64]) {}

    /// Whether the surface becomes another one here, on a geometry the next steps are from, or one that is `converged`:
    /// then `x` is evaluated again, and what is known of the old one no longer counts.
    fn renewed(&mut self, _x: &[f64], _converged: bool) -> bool {
        false
    }

    /// Errors of the energies and of the gradient's elements: smaller differences mean nothing.
    fn noise(&self) -> Noise {
        Noise { energy: 1e-10, gradient: 1e-8 }
    }

    /// The exact Hessian, if it costs less than `evaluations` more energies and gradients close to
    /// geometries seen before.
    fn hessian(&mut self, _x: &[f64], _evaluations: usize) -> Result<Option<Mat<f64>>, String> {
        Ok(None)
    }

    /// Called with every line of the progress report.
    fn progress(&mut self, _line: &str) {}

    /// Called with what the optimizer decided on the way.
    fn decided(&mut self, line: &str) {
        self.progress(line);
    }

    /// Called with every geometry evaluated on the way, its energy and gradient.
    fn visited(&mut self, _x: &[f64], _point: &Point) {}
}

/// Errors of an energy and of the elements of a gradient.
#[derive(Clone, Copy, Debug)]
pub struct Noise {
    pub energy: f64,
    pub gradient: f64,
}

/// What a constraint is about; atoms count from 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Internal {
    Distance(usize, usize),
    Angle(usize, usize, usize),
    Dihedral(usize, usize, usize, usize),
    /// Position of an atom along x (0), y (1) or z (2).
    Component(usize, usize),
}

impl Internal {
    pub fn name(&self) -> &'static str {
        match *self {
            Internal::Distance(..) => "distance",
            Internal::Angle(..) => "angle",
            Internal::Dihedral(..) => "dihedral",
            Internal::Component(_, d) => ["x", "y", "z"][d],
        }
    }

    /// What to multiply its value by, for the unit of inputs and results.
    pub fn unit(&self) -> (f64, &'static str) {
        match self {
            Internal::Distance(..) | Internal::Component(..) => (crate::input::ANGSTROM_PER_BOHR, "Å"),
            Internal::Angle(..) | Internal::Dihedral(..) => (1f64.to_degrees(), "degrees"),
        }
    }

    /// Its value (bohr, radian) in the geometry `x` (bohr).
    pub fn value(&self, x: &[f64]) -> f64 {
        coords::Primitive::from(*self).value(x)
    }

    /// The atoms it is about.
    pub fn atoms(&self) -> Vec<usize> {
        match *self {
            Internal::Distance(i, j) => vec![i, j],
            Internal::Angle(i, j, k) => vec![i, j, k],
            Internal::Dihedral(i, j, k, l) => vec![i, j, k, l],
            Internal::Component(i, _) => vec![i],
        }
    }
}

/// A coordinate that keeps the value it has, or is driven to `target` (bohr, radian).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Constraint {
    pub what: Internal,
    pub target: Option<f64>,
}

/// When a geometry is converged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Convergence {
    /// For screening.
    Loose,
    /// The usual choice.
    Tight,
    /// Before second derivatives.
    VeryTight,
}

/// Largest and root mean square element of the gradient the constraints leave, and of the step still
/// expected; energy still to be gained. (Atomic units; ORCA's LooseOpt, TightOpt and VeryTightOpt.)
#[derive(Clone, Copy, Debug)]
pub struct Thresholds {
    pub energy: f64,
    pub max_gradient: f64,
    pub rms_gradient: f64,
    pub max_step: f64,
    pub rms_step: f64,
}

impl Convergence {
    pub fn thresholds(self) -> Thresholds {
        let t = |energy, max_gradient, rms_gradient, max_step, rms_step| Thresholds {
            energy,
            max_gradient,
            rms_gradient,
            max_step,
            rms_step,
        };
        match self {
            Convergence::Loose => t(3e-5, 2e-3, 5e-4, 1e-2, 7e-3),
            Convergence::Tight => t(1e-6, 1e-4, 3e-5, 1e-3, 6e-4),
            Convergence::VeryTight => t(2e-7, 3e-5, 8e-6, 2e-4, 1e-4),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Coordinates {
    /// Redundant internal ones, Cartesian ones for the rest once those stall.
    Internal,
    Cartesian,
}

#[derive(Clone, Debug)]
pub struct Options {
    pub convergence: Convergence,
    /// Check that the stationary point is a minimum, and leave it if it is a saddle point.
    pub check_minimum: bool,
    pub coordinates: Coordinates,
    /// Evaluations at most, without those of the check (`None`: depends on the size of the molecule).
    pub max_evaluations: Option<usize>,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            convergence: Convergence::Tight,
            check_minimum: true,
            coordinates: Coordinates::Internal,
            max_evaluations: None,
        }
    }
}

/// How an optimization ended.
#[derive(Clone, Debug)]
pub struct Outcome {
    /// The converged geometry, else the best one.
    pub x: Vec<f64>,
    pub energy: f64,
    pub gradient: Vec<f64>,
    /// Why it did not converge, if it did not.
    pub failure: Option<String>,
    /// Energies and gradients computed, those of the checks not counted.
    pub evaluations: usize,
    /// Those of the checks.
    pub check_evaluations: usize,
    /// The coordinates it ended in.
    pub coordinates: Coordinates,
    /// Times the internal coordinates were chosen anew (collinear atoms, new or broken contacts).
    pub rebuilds: usize,
    /// Value (bohr, radian) and force dE/dvalue of every constraint.
    pub constraints: Vec<(f64, f64)>,
    pub minimum: Option<Minimum>,
    /// Bonds of the start geometry that are none any more, and new ones: it may be another molecule.
    pub broken: Vec<(usize, usize)>,
    pub formed: Vec<(usize, usize)>,
    /// Saddle points it converged to and left.
    pub saddles_left: usize,
}
