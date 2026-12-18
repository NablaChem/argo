//! `ints.eri.direct`: two-electron integrals for J/K builders that compute them on demand, keeping
//! as many of the significant ones in memory as the plan's budget allows (semi-direct).
//!
//! Prepares the shell pairs and their Schwarz bounds, then computes the significant quartets once
//! and keeps them, in the order the J/K loop visits them, until 80% of the memory budget is used.
//! J/K builders read kept blocks and compute the rest every time. With an ample budget this is a
//! screened conventional SCF; with none it is a fully direct one.

use super::eri::Direct;
use crate::planner::{Edge, Eri, EriLayout, EriShape, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

/// Seconds per (pair work)² / 2 for computing integrals, single core. Measured on an Apple M4 over
/// all significant quartets: 2.3e-9 (benzene, cc-pVDZ) to 3.6e-9 (water, cc-pVQZ); higher angular
/// momentum costs more per unit of work.
pub const SECONDS_PER_WORK2: f64 = 3.0e-9;

/// Share of the plan's memory budget the cache may use.
const BUDGET_SHARE: f64 = 0.8;

/// Quartets are kept when Q_ab Q_cd is above this fraction of the integral threshold: densities
/// (and density changes) are below ~10 in magnitude, so smaller quartets never matter.
const KEEP_FACTOR: f64 = 0.1;

/// Share of every further core the integral loop puts to use: measured 0.9 (benzene, cc-pVTZ, on
/// 4 and 10 cores).
const EFFICIENCY: f64 = 0.9;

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
        let [Shape::Basis { nbf, nshell, screened_pair_work, screened_pair_functions, .. }] = inputs else {
            return None;
        };
        let significant = screened_pair_functions * screened_pair_functions / 2.0;
        let budget = BUDGET_SHARE * ctx.memory_bytes() as f64 / 8.0;
        let kept = significant.min(budget);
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
        };
        Some((cost, Shape::Eri(shape)))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let threshold = KEEP_FACTOR * ctx.accuracy().integral_threshold();
        let budget = (BUDGET_SHARE * ctx.memory_bytes() as f64) as usize;
        let d = Direct::with_cache(inputs[0].basis(), threshold, budget);
        ctx.progress(&format!(
            "  kept {:.2} GB of integrals ({:.0}% of the significant ones)",
            d.cached_values() as f64 * 8e-9,
            100.0 * d.cached_fraction()
        ));
        Ok(Value::Eri(Eri::Direct(d)))
    }
}
