//! A step: the best one of the quadratic model within the trust radius, and moving the atoms so that
//! the coordinates change by it. The best one is found from the eigenvalues of the model (Moré, Sorensen
//! 1983), the atoms' positions by iteration (Pulay, Fogarasi 1992).
//!
//! The model is written in the atoms' positions, H = Bᵀ H_q B and the metric M = BᵀB, so that the
//! length of a step is that of the change of the internal coordinates while no inverse of the larger
//! matrix BBᵀ is needed.

use crate::papers::{Paper, used};
use faer::Mat;

use super::constraints::{Active, MET};
use super::coords::{Coords, bond_length, gram, rigid};
use super::linalg::{
    Factor, add_outer, axpy, deflated, distance, dot, eigen, least_squares, max_abs, minus, norm, project_out, scaled,
    times,
};
use super::model::Linear;

/// Rigid motions cost this much in the metric where a constraint asks for them.
const RIGID: f64 = 1e-3;
/// No atom moves further than this in a step (bohr).
const FURTHEST: f64 = 1.5;
/// Atoms do not come closer than this share of their bond length.
const CLOSEST: f64 = 0.6;

pub struct Free {
    /// Eigenvalues and vectors of the model in the metric, blocked directions with eigenvalue 1.
    e: Vec<f64>,
    u: Mat<f64>,
    factor: Factor,
    metric: Mat<f64>,
    hessian: Mat<f64>,
    blocked: Vec<Vec<f64>>,
}

pub struct Trial {
    pub dx: Vec<f64>,
    /// Share of the constraints' violation the step takes back.
    pub share: f64,
    /// The trust radius cut the step.
    pub cut: bool,
}

impl Free {
    pub fn new(linear: &Linear, hessian: Mat<f64>, blocked: Vec<Vec<f64>>) -> Free {
        let factor = Factor::new(&deflated(&linear.metric, &blocked));
        let (e, u) = eigen(&factor.whitened(&deflated(&hessian, &blocked)));
        Free { e, u, factor, metric: linear.metric.clone(), hessian, blocked }
    }

    /// The step of lowest model energy no longer than `radius`. `violation` is taken back first, as
    /// far as the radius allows.
    pub fn step(&self, x: &[f64], gradient: &[f64], active: &Active, violation: &[f64], radius: f64) -> Trial {
        used(&[Paper::MoreSorensen1983]);
        let n = x.len();
        let (mut onto, mut share, mut cut) = (vec![0.0; n], 1.0, false);
        if max_abs(violation) > 0.0 {
            // The way of least energy: torsions turn before bonds stretch, in any coordinates.
            let mut m = self.hessian.clone();
            for t in rigid(x) {
                add_outer(&mut m, RIGID, &t);
            }
            onto = back_onto(&Factor::new(&m), &active.rows(x), violation);
            let length = dot(&onto, &times(&self.metric, &onto)).max(0.0).sqrt();
            if length > 0.8 * radius {
                (share, cut) = (0.8 * radius / length, true);
                onto = scaled(&onto, share);
            }
        }
        let used = dot(&onto, &times(&self.metric, &onto)).max(0.0);
        let radius = (radius * radius - used).max(0.0).sqrt();
        let g = project_out(&self.blocked, &axpy(gradient, 1.0, &times(&self.hessian, &onto)));
        let b = self.factor.forward(&g);
        let along: Vec<f64> = (0..n).map(|k| dot(self.u.col_as_slice(k), &b)).collect();
        let step = |mu: f64| -> Vec<f64> { along.iter().zip(&self.e).map(|(b, e)| -b / (e + mu)).collect() };
        // The level shift μ ≥ 0 that makes the step as long as the radius, by bisection.
        let lowest = self.e.first().copied().unwrap_or(1.0);
        let mut low = (1e-6 - lowest).max(0.0);
        let mut w = step(low);
        if norm(&w) > radius {
            cut = true;
            let mut high = low + norm(&along) / radius.max(1e-12) + 1e-6;
            for _ in 0..100 {
                let mid = 0.5 * (low + high);
                if norm(&step(mid)) > radius { low = mid } else { high = mid }
            }
            w = step(high);
        }
        let mut dw = vec![0.0; n];
        for (k, t) in w.iter().enumerate() {
            dw.iter_mut().zip(self.u.col_as_slice(k)).for_each(|(d, u)| *d += t * u);
        }
        let free = project_out(&self.blocked, &self.factor.backward(&dw));
        let mut dx = axpy(&onto, 1.0, &free);
        let far = max_abs(&dx);
        if far > FURTHEST {
            (dx, share, cut) = (scaled(&dx, FURTHEST / far), share * FURTHEST / far, true);
        }
        Trial { dx, share, cut }
    }

    /// L⁻¹ P H P L⁻ᵀ … as a map between directions of the atoms and those in which the model is
    /// about the identity (see `minimum.rs`): a factor of the model itself.
    pub fn whitening(&self) -> Factor {
        Factor::new(&deflated(&self.hessian, &self.blocked))
    }

    pub fn blocked(&self) -> &[Vec<f64>] {
        &self.blocked
    }
}

/// The shortest step, in the metric of `factor`, that takes back `violation`.
fn back_onto(factor: &Factor, rows: &[Vec<f64>], violation: &[f64]) -> Vec<f64> {
    let moved: Vec<Vec<f64>> = rows.iter().map(|r| factor.solve(r)).collect();
    let m = Mat::from_fn(rows.len(), rows.len(), |a, b| dot(&rows[a], &moved[b]));
    let a = least_squares(&m, violation);
    let n = moved.first().map_or(0, |m| m.len());
    moved.iter().zip(&a).fold(vec![0.0; n], |sum, (m, &t)| axpy(&sum, -t, m))
}

/// Moves the atoms from `x` along `dx` such that the internal coordinates change by B dx, not only
/// to first order, and the constraints by `share` of their violation exactly. `None` if that has no
/// solution nearby, or one where coordinates are undefined or atoms collide.
pub fn place(coords: &Coords, charges: &[u32], active: &Active, x: &[f64], dx: &[f64], share: f64) -> Option<Vec<f64>> {
    let n = x.len();
    let change: Vec<f64> = coords.rows(x).iter().map(|r| r.times(dx)).collect();
    let start = coords.values(x);
    let left = scaled(&active.violation(x), 1.0 - share);
    let mut y = axpy(x, 1.0, dx);
    let mut met = false;
    for iteration in 0..40 {
        let rows = coords.rows(&y);
        let missing = minus(&change, &coords.differences(&coords.values(&y), &start));
        let mut m = gram(&rows, None, n);
        for t in rigid(&y) {
            add_outer(&mut m, RIGID, &t);
        }
        let factor = Factor::new(&m);
        let mut b = vec![0.0; n];
        rows.iter().zip(&missing).for_each(|(r, &t)| r.add_to(t, &mut b));
        let mut d = factor.solve(&b);
        if !active.is_empty() {
            let rows = active.rows(&y);
            let off: Vec<f64> = minus(&active.violation(&y), &left);
            let off: Vec<f64> = off.iter().zip(&rows).map(|(c, r)| c + dot(r, &d)).collect();
            d = axpy(&d, 1.0, &back_onto(&factor, &rows, &off));
        }
        let moved = max_abs(&d);
        if !moved.is_finite() || moved > 2.0 {
            return None;
        }
        y = axpy(&y, 1.0, &d);
        // Redundant coordinates cannot all change as asked; the nearest geometry is good enough
        // well before it is exact. The constraints have to be met.
        met = max_abs(&minus(&active.violation(&y), &left)) < 0.1 * MET;
        if met && (moved < 1e-7 || iteration >= 15 && moved < 1e-3) {
            break;
        }
        met = false;
    }
    (met && coords.sound(&y) && apart(charges, x, &y)).then_some(y)
}

/// No atoms collide that did not before.
fn apart(charges: &[u32], from: &[f64], x: &[f64]) -> bool {
    let n = charges.len();
    let limit = |i: usize, j: usize| (CLOSEST * bond_length(charges[i], charges[j])).min(0.99 * distance(from, i, j));
    (0..n).all(|j| (0..j).all(|i| distance(x, i, j) > limit(i, j)))
}
