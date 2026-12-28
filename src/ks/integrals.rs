//! What J alone is made of: Hermite expansions of the shell pairs for exact J, or the three-index integrals of a fitting
//! basis as they are. (Integrals that no build stores are those of `ints.eri.df.direct`.)

use crate::integrals::coulomb::{self, Coulomb, LMAX};
use crate::integrals::eri_df::SECONDS_SETUP;
use crate::integrals::{DfDirect, SECONDS_PER_FLOP, SECONDS_PER_WORK3};
use crate::planner::{Accuracy, Edge, Eri, EriLayout, EriShape, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

fn empty(nbf: usize, layout: EriLayout) -> EriShape {
    EriShape {
        nbf,
        layout,
        values: 0,
        aux: 0,
        screened_pair_work: 0.0,
        cached_fraction: 0.0,
        disk_values: 0,
        aux_work: 0.0,
        points: [0; 2],
        fine_builds: 0,
        derivatives: false,
        natm: 0,
        hermite_work: 0.0,
    }
}

pub fn hermite_shape(nbf: usize, screened_pair_work: f64, hermite_work: f64) -> EriShape {
    let values = coulomb::setup(screened_pair_work).1 as usize;
    EriShape { values, screened_pair_work, hermite_work, ..empty(nbf, EriLayout::Hermite) }
}

/// `work`: of the pairs of orbital functions and of the fitting basis. `stored`: three-index integrals in memory, the
/// share `cached` of all.
pub fn fitted_shape(nbf: usize, naux: usize, work: [f64; 2], stored: usize, cached: f64) -> EriShape {
    let [screened_pair_work, aux_work] = work;
    let values = naux * naux + stored;
    let shape = empty(nbf, EriLayout::DfCoulomb);
    EriShape { values, aux: naux, screened_pair_work, aux_work, cached_fraction: cached, ..shape }
}

/// `ks.ints.hermite`: the shell pairs of exact J.
pub struct Hermite;

impl Edge for Hermite {
    fn id(&self) -> &'static str {
        "ks.ints.hermite"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Basis]
    }

    fn output(&self) -> Kind {
        Kind::Eri
    }

    fn estimate(&self, inputs: &[&Shape], _: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [Shape::Basis { nbf, lmax, screened_pair_work, hermite_work, .. }] = inputs else { return None };
        if *lmax > LMAX {
            return None;
        }
        let (time_s, values) = coulomb::setup(*screened_pair_work);
        let cost = Estimate { time_s, memory_bytes: 8 * values as u64, disk_bytes: 0 };
        Some((cost, Shape::Eri(hermite_shape(*nbf, *screened_pair_work, *hermite_work))))
    }

    fn run(&self, inputs: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
        Ok(Value::Eri(Eri::Hermite(Box::new(Coulomb::new(inputs[0].basis())))))
    }
}

/// Shares of the plan's memory that three-index integrals may take.
const MEMORY_SHARES: [f64; 3] = [0.6, 0.3, 0.1];

/// `ks.ints.df`: the metric of the fitting basis and as many three-index integrals as the plan has memory for. No
/// factor of the metric is applied to them: J needs none, and it would take naux² operations per pair of functions.
pub struct Fitted;

impl Edge for Fitted {
    fn id(&self) -> &'static str {
        "ks.ints.df"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Basis, Kind::AuxBasis]
    }

    fn output(&self) -> Kind {
        Kind::Eri
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        self.variants(inputs, ctx).into_iter().next()
    }

    fn variants(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Vec<(Estimate, Shape)> {
        // Nothing for J is as accurate as that: no variant for nothing.
        if ctx.accuracy() == Accuracy::Spectroscopic {
            return Vec::new();
        }
        let mut out: Vec<(Estimate, Shape)> = Vec::new();
        for share in MEMORY_SHARES {
            let Some(costs) = Costs::of(inputs[0], inputs[1], share * ctx.memory_bytes() as f64) else { break };
            out.push((costs.setup(ctx.cores()), Shape::Eri(costs.shape)));
            if costs.all {
                // (Smaller shares would leave some out, or hold the same.)
                out.drain(..out.len() - 1);
            }
        }
        out
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let Shape::Eri(shape) = ctx.shape() else { unreachable!() };
        let stored = shape.values - shape.aux * shape.aux;
        Ok(Value::Eri(Eri::DfCoulomb(fitted(inputs[0].basis(), inputs[1].basis(), stored, ctx))))
    }
}

/// The integrals of a fitting basis, up to `stored` of them in memory.
pub(super) fn fitted(
    basis: &crate::integrals::Basis,
    aux: &crate::integrals::Basis,
    stored: usize,
    ctx: &mut RunCtx,
) -> DfDirect {
    let mut t = DfDirect::new(basis, aux, ctx.accuracy().integral_threshold());
    t.store(stored);
    ctx.progress(&format!(
        "  {} auxiliary functions, {:.2} GB three-index integrals in memory",
        t.naux,
        t.stored_values() as f64 * 8e-9
    ));
    t
}

/// The integrals of a fitting basis as far as they fit.
pub(super) struct Costs {
    pub shape: EriShape,
    /// Nothing is left out.
    pub all: bool,
}

impl Costs {
    /// With so many `bytes` for them.
    pub fn of(basis: &Shape, aux: &Shape, bytes: f64) -> Option<Costs> {
        let (
            Shape::Basis { nbf, screened_pair_work, screened_pair_functions, .. },
            Shape::Basis { nbf: naux, work: aux_work, .. },
        ) = (basis, aux)
        else {
            return None;
        };
        let every = screened_pair_functions * *naux as f64;
        let stored = every.min(bytes / 8.0);
        let cached = if every > 0.0 { stored / every } else { 1.0 };
        let shape = fitted_shape(*nbf, *naux, [*screened_pair_work, *aux_work], stored as usize, cached);
        Some(Costs { shape, all: cached == 1.0 })
    }

    /// Making them.
    pub fn setup(&self, cores: usize) -> Estimate {
        let (na, e) = (self.shape.aux as f64, &self.shape);
        let metric = SECONDS_PER_FLOP * na * na * na / 3.0 + SECONDS_PER_WORK3 * e.aux_work * e.aux_work;
        let stored = SECONDS_PER_WORK3 * e.screened_pair_work * e.aux_work * e.cached_fraction;
        Estimate {
            time_s: SECONDS_SETUP
                + crate::par::wall_time(metric, cores, 0.5)
                + crate::par::wall_time(stored, cores, EFFICIENCY),
            // The metric with its factor and a copy, and the shell pairs.
            memory_bytes: 8 * (e.values as u64 + 2 * (na * na) as u64) + 8_000_000,
            disk_bytes: 0,
        }
    }
}

/// Share of every further core that storing integrals puts to use.
const EFFICIENCY: f64 = 0.85;
