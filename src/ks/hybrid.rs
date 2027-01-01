//! The SCFs of functionals with a share of exact exchange. Those of Hartree-Fock serve them with the functional next to
//! the electrons' own J and K ([`Scf`]); one of its own makes J and K apart, each by the best algorithm for it
//! ([`Separate`]).

use std::sync::OnceLock;

use faer::Mat;

use super::coarse::fine_builds;
use super::exchange::repulsion;
use super::scf::{INNER, INPUTS, Problem, Setting, in_gas_phase};
use super::xc::with_functional;
use crate::hf::determinant::{Jk, Surroundings};
use crate::hf::scf::{First, iterate};
use crate::hf::scf_df_refined::{self, DfRefined};
use crate::hf::scf_grid_refined::{self, DfGridRefined, GridRefined};
use crate::hf::second_order::{self, Integrals, Start};
use crate::planner::{Edge, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};
use crate::xc::Functional;

/// An SCF of Hartree-Fock with a functional: its iterations, refinements and builds of J and K are the same.
#[derive(Clone, Copy)]
pub enum Scf {
    /// `ks.hybrid.scf`: J and K from the same integrals, exact or fitted, in every iteration.
    Plain,
    /// `ks.hybrid.scf.df_refined`: exact J and K from fitted ones and what they were off by.
    DfRefined,
    /// `ks.hybrid.scf.df_refined.grid`: the same, with exact J and K of small changes without four-index integrals.
    DfRefinedGrid,
    /// `ks.hybrid.scf.grid_refined`: exact J, and exact K by one build from four-index integrals and changes on grids.
    GridRefined,
}

pub const SCFS: [Scf; 4] = [Scf::Plain, Scf::DfRefined, Scf::DfRefinedGrid, Scf::GridRefined];

impl Scf {
    fn hartree_fock(self) -> &'static dyn Edge {
        match self {
            Scf::Plain => &crate::hf::Scf,
            Scf::DfRefined => &DfRefined,
            Scf::DfRefinedGrid => &DfGridRefined,
            Scf::GridRefined => &GridRefined,
        }
    }

    /// The inputs in a solvent: the functional's grid, those of Hartree-Fock, the functional and the solvent.
    fn kinds(self) -> &'static [Kind] {
        static KINDS: [OnceLock<Vec<Kind>>; SCFS.len()] = [const { OnceLock::new() }; SCFS.len()];
        KINDS[self as usize].get_or_init(|| {
            [&[Kind::XcGrid], self.hartree_fock().inputs(), &[Kind::Functional, Kind::ReactionField]].concat()
        })
    }
}

impl Edge for Scf {
    fn id(&self) -> &'static str {
        match self {
            Scf::Plain => "ks.hybrid.scf",
            Scf::DfRefined => "ks.hybrid.scf.df_refined",
            Scf::DfRefinedGrid => "ks.hybrid.scf.df_refined.grid",
            Scf::GridRefined => "ks.hybrid.scf.grid_refined",
        }
    }

    fn inputs(&self) -> &'static [Kind] {
        in_gas_phase(self.kinds())
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        Some(self.kinds())
    }

    fn output(&self) -> Kind {
        Kind::Scf
    }

    fn takes(&self, f: &Functional) -> bool {
        f.exact_exchange != 0.0
    }

    fn inner(&self) -> &'static [Kind] {
        &[Kind::Jk, Kind::Xc]
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        self.variants(inputs, ctx).into_iter().next()
    }

    fn variants(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Vec<(Estimate, Shape)> {
        let given = |k: &Kind| self.kinds().iter().position(|i| i == k).and_then(|i| inputs.get(i).copied());
        let of: Vec<&Shape> = INPUTS.iter().filter_map(given).collect();
        let Some(p) = Problem::of(&of) else { return Vec::new() };
        // (Hartree-Fock's iterations are to be as many.)
        let started = |s: &&Shape| match s {
            Shape::Density { nbf, nocc, rank, .. } => {
                Shape::Density { nbf: *nbf, nocc: *nocc, rank: *rank, scf_iterations: p.first }
            }
            _ => (*s).clone(),
        };
        let theirs: Vec<Shape> = inputs[1..].iter().map(started).collect();
        let mut variants = self.hartree_fock().variants(&theirs.iter().collect::<Vec<_>>(), ctx);
        if variants.is_empty() {
            return variants;
        }
        let (first, accuracy) = (p.first, ctx.accuracy());
        // Those of the functional, and how many of them are on its fine grid in any case: the solution of every
        // refinement.
        let (iterations, fine) = match self {
            Scf::Plain => (p.iterations, fine_builds(ctx.accuracy())),
            Scf::DfRefined | Scf::DfRefinedGrid => {
                let exact = scf_df_refined::EXACT_BUILDS;
                (scf_df_refined::iterations(first, accuracy) + exact, fine_builds(ctx.accuracy()) + exact - 1)
            }
            Scf::GridRefined => {
                let iterations = scf_grid_refined::iterations(first, p.occupied.len() > 1, accuracy);
                (iterations.round() as usize, fine_builds(ctx.accuracy()))
            }
        };
        let Some(xc) = p.potentials(iterations, fine, ctx) else { return Vec::new() };
        let analysis = p.analysis(ctx.memory_bytes(), ctx.cores());
        for (cost, _) in &mut variants {
            cost.time_s += xc.time_s + p.likely() * analysis.time_s;
            cost.memory_bytes += xc.memory_bytes.max(analysis.memory_bytes);
        }
        variants
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [grid, inputs @ ..] = inputs else { unreachable!() };
        let functional = crate::hf::split_reaction(inputs).2.expect("a functional");
        with_functional(functional, grid, ctx.memory_bytes(), |xc| match self {
            Scf::Plain => crate::hf::Scf::run_with(inputs, ctx, Some(xc)),
            Scf::DfRefined => scf_df_refined::refine(inputs, ctx, None, Some(xc)),
            Scf::DfRefinedGrid => DfGridRefined::run_with(inputs, ctx, Some(xc)),
            Scf::GridRefined => GridRefined::run_with(inputs, ctx, Some(xc)),
        })
    }
}

/// `ks.hybrid.scf.snk`: K on a grid, J by the edge that is the fastest for it, exact or fitted.
pub struct Separate;

/// The grids of K, and the inputs of the SCF without it (`scf.rs`).
const KINDS: &[Kind] = &[
    Kind::ExchangeGrid,
    Kind::Molecule,
    Kind::Basis,
    Kind::Overlap,
    Kind::Hcore,
    Kind::Eri,
    Kind::XcGrid,
    Kind::Orthogonalizer,
    Kind::Density,
    Kind::Functional,
    Kind::ReactionField,
];

impl Edge for Separate {
    fn id(&self) -> &'static str {
        "ks.hybrid.scf.snk"
    }

    fn inputs(&self) -> &'static [Kind] {
        in_gas_phase(KINDS)
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        Some(KINDS)
    }

    fn output(&self) -> Kind {
        Kind::Scf
    }

    fn takes(&self, f: &Functional) -> bool {
        f.exact_exchange != 0.0
    }

    fn inner(&self) -> &'static [Kind] {
        const ALL: &[Kind] = &[INNER[0], INNER[1], Kind::Exchange];
        ALL
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [grid, others @ ..] = inputs else { return None };
        let p = Problem::of(others)?;
        // J of all electrons and K of every channel in each iteration, and in each product of the stability analysis.
        let products = (p.likely() * second_order::BUILDS as f64).round() as usize;
        let builds = p.iterations + products;
        let j = p.coulomb(builds, ctx)?;
        let given = [(Kind::ExchangeGrid, (*grid).clone()), (Kind::Density, p.density.clone())];
        let k = ctx.subplan(Kind::Exchange, &given, p.occupied.len() * builds)?;
        let xc = p.potentials(p.iterations, fine_builds(ctx.accuracy()), ctx)?;
        let own = |c: usize| p.own(p.iterations, ctx.memory_bytes(), c);
        let (cores, _) = crate::par::best_cores(ctx.cores(), |c| own(c).time_s);
        let mut cost = own(cores);
        ctx.use_cores(cores);
        cost.memory_bytes += j.memory_bytes.max(k.memory_bytes).max(xc.memory_bytes);
        cost.time_s += j.time_s + k.time_s + xc.time_s;
        Some((cost, p.solution(repulsion(p.eri.layout.repulsion()))))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [grid @ Value::ExchangeGrid(t), others @ ..] = inputs else { unreachable!() };
        let s = Setting::of(others, ctx);
        let first = First::of(s.guess);
        let conv = ctx.scf_gradient();
        let ints = Integrals::Seminumerical { change: t.change(conv), fine: false, whole: conv, start: Start::Nothing };
        // J of all channels goes with the first.
        let jk = |ctx: &mut RunCtx, ds: &[&Mat<f64>]| -> Result<Vec<Jk>, String> {
            let Some((first, others)) = ds.split_first() else { return Ok(Vec::new()) };
            let total = others.iter().fold((*first).clone(), |sum, d| sum + *d);
            let mut j = Some(s.coulomb(ctx, &total)?);
            let k = |d: &&Mat<f64>| {
                let given = [(Kind::ExchangeGrid, *grid), (Kind::Density, &Value::Mat((*d).clone()))];
                let Value::Mat(k) = ctx.run_sub(Kind::Exchange, &given)? else { unreachable!() };
                Ok((j.take().unwrap_or_else(|| Mat::zeros(k.nrows(), k.ncols())), Some(k)))
            };
            ds.iter().map(k).collect()
        };
        let analysis = first.analysis(Some(s.functional));
        let mut r = s.with_functional(|xc| {
            let around = Surroundings::new(s.h, s.field, Some(xc));
            iterate(ctx, s.mol, s.basis, s.s, &around, s.x, &first, conv, ints, analysis, jk)
        })?;
        r.model.repulsion = repulsion(s.eri.repulsion().expect("integrals"));
        Ok(Value::Scf(Box::new(r)))
    }
}
