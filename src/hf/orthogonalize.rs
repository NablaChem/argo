//! `hf.orth.canonical`: canonical orthogonalization, X with Xᵀ S X = 1.
//!
//! Near-linear dependencies of the basis are removed (`integrals::independent`).

use faer::Mat;

use super::linalg::eigh;
use crate::planner::{Edge, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

/// Symmetric eigendecomposition: seconds per n³, and at least this long. Measured on a Ryzen 5 3600.
const SECONDS_PER_N3: f64 = 3.0e-10;
const SECONDS_SETUP: f64 = 1.0e-2;

pub struct Canonical;

impl Edge for Canonical {
    fn id(&self) -> &'static str {
        "hf.orth.canonical"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Overlap]
    }

    fn output(&self) -> Kind {
        Kind::Orthogonalizer
    }

    fn estimate(&self, inputs: &[&Shape], _: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [Shape::Mat { n }] = inputs else { return None };
        let nf = *n as f64;
        let cost = Estimate {
            disk_bytes: 0,
            time_s: SECONDS_SETUP + SECONDS_PER_N3 * nf.powi(3),
            memory_bytes: (3.0 * nf * nf * 8.0) as u64,
        };
        // Dropped functions are only known after the run; nmo = n is the upper bound.
        Some((cost, Shape::Orthogonalizer { nbf: *n, nmo: *n }))
    }

    fn run(&self, inputs: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
        Ok(Value::Mat(crate::integrals::independent(inputs[0].mat())))
    }
}

/// Diagonalize F in the orthogonal basis X: orbital energies (ascending) and AO coefficients.
pub fn solve(x: &Mat<f64>, f: &Mat<f64>) -> (Vec<f64>, Mat<f64>) {
    let (e, c) = eigh(&(x.transpose() * f * x));
    (e, x * c)
}
