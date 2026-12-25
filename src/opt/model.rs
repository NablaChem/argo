//! The quadratic model of the surface: a guess of the curvature from the coordinates, corrected by
//! what the gradients of all points seen so far say (BFGS, damped as by Powell (1978) so that it
//! stays positive definite).
//!
//! Points are kept in Cartesian coordinates. Coordinates that change make the model anew from them:
//! nothing learnt is lost.

use crate::papers::{Paper, used};
use faer::Mat;

use super::Constraint;
use super::constraints::Active;
use super::coords::{Coords, Row, Stiffness, gram, rigid};
use super::linalg::{Factor, add_outer, axpy, dot, max_abs, minus, project_out, times};

/// A geometry with its energy and gradient.
#[derive(Clone)]
pub struct Seen {
    pub x: Vec<f64>,
    pub energy: f64,
    pub gradient: Vec<f64>,
}

/// All points, and between which of them steps were made.
#[derive(Default)]
pub struct History {
    pub points: Vec<Seen>,
    pub steps: Vec<(usize, usize)>,
}

/// B, its rows sparse, and the gradient of the energy with respect to the internal coordinates.
pub struct Linear {
    pub rows: Vec<Row>,
    /// BᵀB
    pub metric: Mat<f64>,
    pub values: Vec<f64>,
    /// That of the Lagrangian: the constraints' forces belong to the constraints, not to all coordinates that
    /// change with them.
    pub gradient: Vec<f64>,
}

impl Linear {
    pub fn new(coords: &Coords, seen: &Seen, constraints: &[Constraint]) -> Linear {
        let n = seen.x.len();
        let rows = coords.rows(&seen.x);
        let metric = gram(&rows, None, n);
        // The gradient in redundant coordinates of least size: g_q = B (BᵀB)⁻¹ g. Rigid motions, which
        // BᵀB does not see, are added to it and taken out of g.
        let rigid = rigid(&seen.x);
        let lagrangian = Active::new(constraints, &seen.x).lagrangian(&seen.x, &seen.gradient);
        let mut m = metric.clone();
        for t in &rigid {
            add_outer(&mut m, 1.0, t);
        }
        let y = Factor::new(&m).solve(&project_out(&rigid, &lagrangian));
        let gradient = rows.iter().map(|r| r.times(&y)).collect();
        Linear { rows, metric, values: coords.values(&seen.x), gradient }
    }

    /// Bᵀ v
    pub fn back(&self, v: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.metric.nrows()];
        self.rows.iter().zip(v).for_each(|(r, &t)| r.add_to(t, &mut out));
        out
    }
}

/// The curvature in internal coordinates: that of the guess and a sum of t u uᵀ.
pub struct Model {
    stiffness: Stiffness,
    updates: Vec<(f64, Vec<f64>)>,
}

impl Model {
    /// `linear` belongs to the points of the history, `None` where it was not needed.
    pub fn new(
        coords: &Coords,
        history: &History,
        linear: &mut Vec<Option<Linear>>,
        noise: f64,
        constraints: &[Constraint],
    ) -> Model {
        let mut model = Model { stiffness: coords.stiffness.clone(), updates: Vec::new() };
        linear.resize_with(history.points.len(), || None);
        // (All steps: forgetting old ones costs evaluations, and keeping them next to nothing.)
        for &(a, b) in &history.steps {
            let (from, to) = (&history.points[a], &history.points[b]);
            // Points where a coordinate is undefined say nothing about it.
            if !coords.sound(&from.x) || !coords.sound(&to.x) {
                continue;
            }
            // Nor do gradients that hardly differ.
            if max_abs(&minus(&to.gradient, &from.gradient)) < 3.0 * noise {
                continue;
            }
            for i in [a, b] {
                if linear[i].is_none() {
                    linear[i] = Some(Linear::new(coords, &history.points[i], constraints));
                }
            }
            let (la, lb) = (linear[a].as_ref().unwrap(), linear[b].as_ref().unwrap());
            let s = coords.differences(&lb.values, &la.values);
            let y = minus(&lb.gradient, &la.gradient);
            model.update(&s, &y);
        }
        model
    }

    pub fn times(&self, s: &[f64]) -> Vec<f64> {
        let mut out = match &self.stiffness {
            Stiffness::Diagonal(d) => d.iter().zip(s).map(|(d, s)| d * s).collect(),
            Stiffness::Matrix(m) => times(m, s),
        };
        for (t, u) in &self.updates {
            out = axpy(&out, t * dot(u, s), u);
        }
        out
    }

    fn update(&mut self, s: &[f64], y: &[f64]) {
        let hs = self.times(s);
        let (sy, shs) = (dot(s, y), dot(s, &hs));
        if shs.partial_cmp(&1e-16) != Some(std::cmp::Ordering::Greater) || !sy.is_finite() {
            return;
        }
        used(&[Paper::Broyden1970, Paper::Fletcher1970, Paper::Goldfarb1970, Paper::Shanno1970]);
        // Curvature that is negative or much smaller than expected is taken in part only.
        let y = if sy < 0.2 * shs {
            used(&[Paper::Powell1978]);
            let t = 0.8 * shs / (shs - sy);
            y.iter().zip(&hs).map(|(y, h)| t * y + (1.0 - t) * h).collect()
        } else {
            y.to_vec()
        };
        let sy = dot(s, &y);
        self.updates.push((1.0 / sy, y));
        self.updates.push((-1.0 / shs, hs));
    }

    /// Bᵀ H B
    pub fn cartesian(&self, linear: &Linear) -> Mat<f64> {
        let n = linear.metric.nrows();
        let mut h = match &self.stiffness {
            Stiffness::Diagonal(d) => gram(&linear.rows, Some(d), n),
            // (Only where B is the identity.)
            Stiffness::Matrix(m) => m.clone(),
        };
        for (t, u) in &self.updates {
            add_outer(&mut h, *t, &linear.back(u));
        }
        h
    }
}
