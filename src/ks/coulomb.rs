//! J without K: for energies without exact exchange, and for those with K on a grid of its own. J is linear in the density, so an SCF builds it once for the
//! electrons of both spins, from the change of their density since the last build.

use faer::Mat;

use crate::integrals::fitted_coulomb::coulomb;
use crate::integrals::{SECONDS_PER_FLOP, SECONDS_PER_WORK3, coulomb as hermite};
use crate::papers::{Paper, used};
use crate::planner::{Accuracy, Edge, Eri, EriLayout, EriShape, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

const INPUTS: &[Kind] = &[Kind::Eri, Kind::Density];

/// `ks.j.exact`: Hermite Gaussians of the density and of the function pairs, without four-index integrals.
pub struct Exact;

impl Edge for Exact {
    fn id(&self) -> &'static str {
        "ks.j.exact"
    }

    fn inputs(&self) -> &'static [Kind] {
        INPUTS
    }

    fn output(&self) -> Kind {
        Kind::Coulomb
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [Shape::Eri(eri), Shape::Density { nbf, .. }] = inputs else { return None };
        (eri.layout == EriLayout::Hermite).then(|| (exact(eri, ctx.cores()), Shape::Mat { n: *nbf }))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [Value::Eri(Eri::Hermite(t)), d] = inputs else { unreachable!() };
        Ok(Value::Mat(t.build(d.mat(), ctx.accuracy().integral_threshold())))
    }
}

/// One build of exact J.
fn exact(eri: &EriShape, cores: usize) -> Estimate {
    let n = eri.nbf as f64;
    Estimate {
        time_s: hermite::build_time(eri.hermite_work, cores),
        // Sums in Hermite functions, at most twice as many as the pair work, per core.
        memory_bytes: 8 * (4.0 * n * n + 2.0 * (cores as f64 + 1.0) * eri.screened_pair_work) as u64,
        disk_bytes: 0,
    }
}

/// `ks.j.df`, `ks.j.df.direct`: J by density fitting, two passes over three-index integrals, of which some or all are in
/// memory, or none.
pub struct Fitted {
    pub stored: bool,
}

impl Edge for Fitted {
    fn id(&self) -> &'static str {
        if self.stored { "ks.j.df" } else { "ks.j.df.direct" }
    }

    fn inputs(&self) -> &'static [Kind] {
        INPUTS
    }

    fn output(&self) -> Kind {
        Kind::Coulomb
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [Shape::Eri(eri), Shape::Density { nbf, .. }] = inputs else { return None };
        let layout = if self.stored { EriLayout::DfCoulomb } else { EriLayout::DfDirect };
        if eri.layout != layout || ctx.accuracy() == Accuracy::Spectroscopic {
            return None;
        }
        Some((fitted(eri, ctx.cores()), Shape::Mat { n: *nbf }))
    }

    fn run(&self, inputs: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
        let [Value::Eri(Eri::DfCoulomb(t) | Eri::DfDirect(t)), d] = inputs else { unreachable!() };
        Ok(Value::Mat(build(t, d.mat())))
    }
}

/// Fitted J of any symmetric matrix.
pub(super) fn build(t: &crate::integrals::DfDirect, d: &Mat<f64>) -> Mat<f64> {
    used(&[Paper::Whitten1973, Paper::Dunlap1979, Paper::Vahtras1993, Paper::Eichkorn1995]);
    coulomb(t, d)
}

/// Both passes over the integrals computed anew, relative to `SECONDS_PER_WORK3`.
const PASSES: f64 = 1.5;

/// Seconds per three-index integral in memory and build.
const SECONDS_PER_KEPT: f64 = 2.4e-9;

/// Share of every further core a build puts to use, and where integrals are read from memory.
const EFFICIENCY: f64 = 0.88;
const EFFICIENCY_KEPT: f64 = 0.6;

/// One build of fitted J.
pub(super) fn fitted(eri: &EriShape, cores: usize) -> Estimate {
    let (n, na) = (eri.nbf as f64, eri.aux as f64);
    let anew = PASSES * SECONDS_PER_WORK3 * eri.screened_pair_work * eri.aux_work * (1.0 - eri.cached_fraction);
    let kept = SECONDS_PER_KEPT * (eri.values as f64 - na * na).max(0.0);
    Estimate {
        time_s: crate::par::wall_time(anew + SECONDS_PER_FLOP * 2.0 * na * na, cores, EFFICIENCY)
            + crate::par::wall_time(kept, cores, EFFICIENCY_KEPT),
        memory_bytes: ((cores as f64 + 3.0) * n * n * 8.0) as u64,
        disk_bytes: 0,
    }
}
