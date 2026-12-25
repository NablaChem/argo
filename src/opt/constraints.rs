//! Constraints: their coordinates, how far they are from their targets, and the directions they
//! leave free.

use super::coords::{Primitive, rigid};
use super::linalg::{angle, dot, eigen, extend, least_squares, max_abs, project_out, scaled};
use super::{Constraint, Internal};
use faer::Mat;
use std::f64::consts::PI;

/// An angle to be held within this of 180° is held linear: it has no other direction.
const STRAIGHT: f64 = PI - 2e-3;
/// Until it is above this, by the plain angle.
const NEARLY: f64 = 170.0 * PI / 180.0;

/// Constraints are met to this (bohr, radian).
pub const MET: f64 = 1e-7;

/// The coordinates that hold the constraints at `x`.
pub fn primitives(constraints: &[Constraint], x: &[f64]) -> Vec<Primitive> {
    constraints.iter().flat_map(|c| resolve(c, x)).map(|(p, _)| p).collect()
}

/// A constraint as coordinates with their targets.
fn resolve(c: &Constraint, x: &[f64]) -> Vec<(Primitive, f64)> {
    let p = Primitive::from(c.what);
    let target = c.target.unwrap_or_else(|| p.value(x));
    if let Internal::Angle(i, j, k) = c.what
        && target > STRAIGHT
        && angle(x, i, j, k) > NEARLY
    {
        let axis = super::linalg::unit3(super::linalg::sub3(super::linalg::at(x, k), super::linalg::at(x, i)));
        let e = super::linalg::perpendicular(axis);
        return [e, super::linalg::cross3(axis, e)].map(|e| (Primitive::LinearBend(i, j, k, e), 0.0)).to_vec();
    }
    vec![(p, target)]
}

/// The constraints at a geometry. Which coordinates hold them stays fixed while the atoms move by one
/// step.
#[derive(Clone)]
pub struct Active(Vec<(Primitive, f64)>);

impl Active {
    pub fn new(constraints: &[Constraint], x: &[f64]) -> Active {
        Active(constraints.iter().flat_map(|c| resolve(c, x)).collect())
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Values minus targets.
    pub fn violation(&self, x: &[f64]) -> Vec<f64> {
        self.0.iter().map(|(p, t)| p.difference(p.value(x), *t)).collect()
    }

    pub fn rows(&self, x: &[f64]) -> Vec<Vec<f64>> {
        self.0.iter().map(|(p, _)| p.row(x).dense(x.len())).collect()
    }

    /// Σ λ ∂c/∂x
    pub fn force(&self, x: &[f64], lambda: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; x.len()];
        for ((p, _), l) in self.0.iter().zip(lambda) {
            p.row(x).add_to(*l, &mut out);
        }
        out
    }

    /// Σ λ ∂²c/∂x²
    pub fn curvature(&self, x: &[f64], lambda: &[f64]) -> Mat<f64> {
        const H: f64 = 1e-4;
        let columns: Vec<Vec<f64>> = (0..x.len())
            .map(|k| {
                let at = |h: f64| {
                    let mut y = x.to_vec();
                    y[k] += h;
                    self.force(&y, lambda)
                };
                let (p, m) = (at(H), at(-H));
                p.iter().zip(&m).map(|(p, m)| (p - m) / (2.0 * H)).collect()
            })
            .collect();
        Mat::from_fn(x.len(), x.len(), |i, j| 0.5 * (columns[i][j] + columns[j][i]))
    }

    /// Orthonormal basis of the directions that are not free: those against the constraints, and the
    /// rigid motions that the constraints allow (nothing depends on them).
    pub fn blocked(&self, x: &[f64]) -> Vec<Vec<f64>> {
        let rows = self.rows(x);
        let rigid = rigid(x);
        // Combinations of the rigid motions along which no constraint changes.
        let k = rigid.len();
        let changes: Vec<Vec<f64>> = rigid.iter().map(|t| rows.iter().map(|r| dot(r, t)).collect()).collect();
        let (e, u) = eigen(&Mat::from_fn(k, k, |a, b| dot(&changes[a], &changes[b])));
        let mut basis = Vec::new();
        for r in &rows {
            extend(&mut basis, r, 1e-6);
        }
        for (a, _) in e.iter().enumerate().filter(|(_, e)| **e < 1e-10) {
            let mut t = vec![0.0; x.len()];
            for (b, r) in rigid.iter().enumerate() {
                t.iter_mut().zip(r).for_each(|(t, r)| *t += u[(b, a)] * r);
            }
            extend(&mut basis, &t, 1e-6);
        }
        basis
    }

    /// The gradient without the forces of the constraints on distances, angles and torsions: that of the
    /// Lagrangian. (Positions are linear in the atoms' coordinates: their forces bend nothing.)
    pub fn lagrangian(&self, x: &[f64], gradient: &[f64]) -> Vec<f64> {
        let internal = Active(self.0.iter().filter(|(p, _)| !matches!(p, Primitive::Component(..))).copied().collect());
        super::linalg::minus(gradient, &internal.force(x, &internal.multipliers(x, gradient)))
    }

    /// dE/dc of every constraint: what the gradient has along them.
    pub fn multipliers(&self, x: &[f64], gradient: &[f64]) -> Vec<f64> {
        if self.is_empty() {
            return Vec::new();
        }
        let rows = self.rows(x);
        let m = Mat::from_fn(rows.len(), rows.len(), |a, b| dot(&rows[a], &rows[b]));
        let b: Vec<f64> = rows.iter().map(|r| dot(r, gradient)).collect();
        least_squares(&m, &b)
    }
}

/// Checks the constraints of `n` atoms, gives those without a target the value they have at `x`, and
/// moves a copy of the atoms to where all are met: those that cannot be are refused before any energy
/// is computed.
pub fn settle(constraints: &[Constraint], x: &[f64]) -> Result<Vec<Constraint>, String> {
    let n = x.len() / 3;
    for c in constraints {
        let atoms = match c.what {
            Internal::Distance(i, j) => vec![i, j],
            Internal::Angle(i, j, k) => vec![i, j, k],
            Internal::Dihedral(i, j, k, l) => vec![i, j, k, l],
            Internal::Component(i, k) if k < 3 => vec![i],
            Internal::Component(..) => return Err("constraints: a position has the components x, y and z".into()),
        };
        if let Some(i) = atoms.iter().find(|&&i| i >= n) {
            return Err(format!("constraints: there is no atom {}, only {n}", i + 1));
        }
        if (1..atoms.len()).any(|a| atoms[..a].contains(&atoms[a])) {
            return Err(format!("constraints: an atom appears twice in {:?}", c.what));
        }
        let possible = match (c.what, c.target) {
            (_, None) => true,
            (Internal::Distance(..), Some(t)) => t > 0.0,
            (Internal::Angle(..), Some(t)) => t > 0.0 && t <= PI + 1e-9,
            (_, Some(t)) => t.is_finite(),
        };
        if !possible {
            return Err(format!("constraints: impossible target of {:?}", c.what));
        }
    }
    let with_targets: Vec<Constraint> = constraints
        .iter()
        .map(|c| Constraint { target: Some(c.target.unwrap_or_else(|| Primitive::from(c.what).value(x))), ..*c })
        .collect();
    let mut y = x.to_vec();
    for _ in 0..400 {
        let active = Active::new(&with_targets, &y);
        let c = active.violation(&y);
        if max_abs(&c) < MET {
            return Ok(with_targets);
        }
        let rows = active.rows(&y);
        let m = Mat::from_fn(rows.len(), rows.len(), |a, b| dot(&rows[a], &rows[b]));
        let a = least_squares(&m, &c);
        let dx = active.force(&y, &a);
        // Far targets are approached in small steps: rows are derivatives here only.
        let t = (0.3 / max_abs(&dx).max(1e-300)).min(1.0);
        y = super::linalg::axpy(&y, -t, &dx);
        if !y.iter().all(|v| v.is_finite()) {
            break;
        }
    }
    Err("the constraints contradict each other: no geometry was found that meets all".into())
}

/// The gradient without what acts against the constraints and along rigid motions.
pub fn free_part(blocked: &[Vec<f64>], gradient: &[f64]) -> Vec<f64> {
    if blocked.is_empty() { scaled(gradient, 1.0) } else { project_out(blocked, gradient) }
}
