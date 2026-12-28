//! `ints.eri.direct`: two-electron integrals for J/K builders that compute them on demand, keeping
//! as many of the significant ones in memory as the plan's budget allows (semi-direct).
//!
//! Prepares the shell pairs and their Schwarz bounds, then computes the significant quartets once
//! and keeps them, in the order the J/K loop visits them, up to the memory the plan gives the cache.
//! J/K builders read kept blocks and compute the rest every time. With an ample budget this is a
//! screened conventional SCF; with none it is a fully direct one.

use super::eri::Direct;
use crate::planner::{Edge, Eri, EriLayout, EriShape, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

/// Seconds per (pair work)² / 2 for computing integrals, single core. Measured on a Ryzen 5 3600
/// over all significant quartets (water to decane, cc-pVDZ to cc-pVQZ): 6.3e-9 to 9.6e-9.
pub const SECONDS_PER_WORK2: f64 = 7.7e-9;

/// Shares of the plan's memory the cache may use (one variant each).
const BUDGET_SHARES: [f64; 5] = [0.8, 0.5, 0.25, 0.1, 0.0];

/// Quartets are kept when Q_ab Q_cd is above this fraction of the integral threshold: densities
/// (and density changes) are below ~10 in magnitude, so smaller quartets never matter.
const KEEP_FACTOR: f64 = 0.1;

/// Share of every further core the integral loop puts to use: measured on 6 and
/// 10 threads of a Ryzen 5 3600.
const EFFICIENCY: f64 = 0.78;

pub struct EriDirect;

impl Edge for EriDirect {
    fn id(&self) -> &'static str {
        "ints.eri.direct"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Basis]
    }

    fn output(&self) -> Kind {
        Kind::Eri
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        self.variants(inputs, ctx).into_iter().next()
    }

    /// Caches of different sizes: the planner weighs memory kept for integrals against memory for
    /// the steps that run while they are kept.
    fn variants(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Vec<(Estimate, Shape)> {
        let [Shape::Basis { nbf, nshell, screened_pair_work, screened_pair_functions, .. }] = inputs else {
            return Vec::new();
        };
        let significant = screened_pair_functions * screened_pair_functions / 2.0;
        let mut out: Vec<(Estimate, Shape)> = Vec::new();
        for share in BUDGET_SHARES {
            let kept = significant.min(share * ctx.memory_bytes() as f64 / 8.0).floor();
            if out.iter().any(|(_, s)| matches!(s, Shape::Eri(e) if e.values == kept as usize)) {
                continue; // everything is kept already
            }
            let fraction = if significant > 0.0 { kept / significant } else { 1.0 };
            let w = *screened_pair_work;
            let cost = Estimate {
                disk_bytes: 0,
                time_s: crate::par::wall_time(SECONDS_PER_WORK2 * w * w / 2.0 * fraction, ctx.cores(), EFFICIENCY),
                memory_bytes: (kept * 8.0) as u64 + (nshell * nshell * 64) as u64,
            };
            let shape = EriShape {
                nbf: *nbf,
                layout: EriLayout::Direct,
                values: kept as usize,
                aux: 0,
                screened_pair_work: w,
                cached_fraction: fraction,
                disk_values: 0,
                aux_work: 0.0,
                points: [0; 2],
                fine_builds: 0,
                derivatives: false,
                natm: 0,
                hermite_work: 0.0,
            };
            out.push((cost, Shape::Eri(shape)));
        }
        out
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let threshold = KEEP_FACTOR * ctx.accuracy().integral_threshold();
        // As much as the plan chose to keep.
        let budget = match ctx.shape() {
            Shape::Eri(e) => e.values * 8,
            _ => 0,
        };
        let d = Direct::with_cache(inputs[0].basis(), threshold, budget);
        ctx.progress(&format!(
            "  kept {:.2} GB of integrals ({:.0}% of the significant ones)",
            d.cached_values() as f64 * 8e-9,
            100.0 * d.cached_fraction()
        ));
        Ok(Value::Eri(Eri::Direct(d)))
    }
}
