//! Plans, and asking for the cheapest: within memory, on the disk if need be, with the forced edges, and what to say if
//! there is none. The search itself is in `search.rs`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::{Value as Json, json};

use super::{Accuracy, Edge, Estimate, Kind, Model, Repulsion, Shape, Steering};
use crate::machine::DiskSpeed;
use crate::xc::Functional;

/// One edge of a plan.
#[derive(Clone, Debug)]
pub struct Step {
    pub kind: Kind,
    pub id: &'static str,
    pub(super) edge: usize,
    /// Kinds the edge consumes.
    pub inputs: &'static [Kind],
    pub estimate: Estimate,
    pub shape: Shape,
    /// Cores the step runs on.
    pub cores: usize,
    /// Plans of inner steps requested by a composite edge, by target kind.
    pub sub: Vec<(Kind, Plan, usize)>,
}

/// Edges in execution order; every input is either given or produced by an earlier step.
#[derive(Clone, Debug, Default)]
pub struct Plan {
    /// The kinds the plan was made for, in the order requested.
    pub targets: Vec<Kind>,
    pub steps: Vec<Step>,
    /// Memory of the given values (top-level plans; an inner plan's are counted outside).
    pub given_bytes: u64,
}

impl Plan {
    /// Times add up. Peak memory: while a step runs, its own peak plus the given values and every
    /// earlier output that this or a later step still needs (or that is a target); the executor
    /// drops the others.
    pub fn cost(&self) -> Estimate {
        let time_s = self.steps.iter().map(|s| s.estimate.time_s).sum();
        let peak = |kept: &dyn Fn(&Shape) -> u64, step: &dyn Fn(&Estimate) -> u64, given: u64| {
            (0..self.steps.len())
                .map(|i| {
                    let held: u64 =
                        self.steps[..i].iter().filter(|s| self.needed_from(s.kind, i)).map(|s| kept(&s.shape)).sum();
                    given + held + step(&self.steps[i].estimate)
                })
                .max()
                .unwrap_or(given)
        };
        let memory_bytes = peak(&|s| s.bytes(), &|e| e.memory_bytes, self.given_bytes);
        let disk_bytes = peak(&|s| s.disk_bytes(), &|e| e.disk_bytes, 0);
        Estimate { time_s, memory_bytes, disk_bytes }
    }

    /// Whether a value of `kind` is still needed once step `i` starts: an input of step `i` or a
    /// later one, or a target.
    pub fn needed_from(&self, kind: Kind, i: usize) -> bool {
        self.targets.contains(&kind) || self.steps[i..].iter().any(|s| s.inputs.contains(&kind))
    }

    /// Every edge id in the plan, including inner steps.
    pub fn ids(&self) -> Vec<&'static str> {
        let mut ids = Vec::new();
        for s in &self.steps {
            ids.push(s.id);
            for (_, p, _) in &s.sub {
                ids.extend(p.ids());
            }
        }
        ids
    }

    pub fn to_json(&self) -> Json {
        self.to_json_timed(&[], &[])
    }

    /// The plan with the measured wall time of each step (`timings` from [`Planner::timings`]):
    /// `wall_s` in total over its `runs` (inner steps run once per repetition).
    pub fn to_json_timed(&self, timings: &[(Vec<&'static str>, f64)], path: &[&'static str]) -> Json {
        let steps: Vec<Json> = self
            .steps
            .iter()
            .map(|s| {
                let here = [path, &[s.id]].concat();
                let sub: Vec<Json> = s
                    .sub
                    .iter()
                    .map(|(k, p, n)| {
                        json!({ "target": format!("{k:?}"), "repetitions": n, "plan": p.to_json_timed(timings, &here) })
                    })
                    .collect();
                let mut step = json!({
                    "produces": format!("{:?}", s.kind),
                    "edge": s.id,
                    "estimated_time_s": s.estimate.time_s,
                    "estimated_memory_bytes": s.estimate.memory_bytes,
                    "cores": s.cores,
                    "shape": format!("{:?}", s.shape),
                    "sub": sub,
                });
                let runs: Vec<f64> = timings.iter().filter(|(p, _)| *p == here).map(|(_, t)| *t).collect();
                if !runs.is_empty() {
                    step["wall_s"] = runs.iter().sum::<f64>().into();
                    step["runs"] = runs.len().into();
                }
                step
            })
            .collect();
        let c = self.cost();
        json!({ "estimated_time_s": c.time_s, "estimated_memory_bytes": c.memory_bytes, "steps": steps })
    }
}

#[derive(Debug)]
pub struct NoPlan(pub String);

impl NoPlan {
    pub(crate) fn unused(edges: &[&str]) -> NoPlan {
        NoPlan(format!("forced edges cannot be used: {}", edges.join(", ")))
    }
}

impl fmt::Display for NoPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "no plan: {}", self.0)
    }
}

pub struct Planner<'a> {
    pub(super) edges: &'a [Box<dyn Edge>],
    pub(super) accuracy: Accuracy,
    pub(super) memory_bytes: u64,
    /// Scratch space a plan may use on disk.
    pub(super) disk_bytes: u64,
    /// Whether edges are offered the disk at all: only once no plan does without it, since memory
    /// is faster (see [`Planner::solve`]).
    pub(super) disk_offered: AtomicBool,
    /// Whether there is a solvent around the molecule: then only edges that take it into account are used.
    pub(super) solvated: AtomicBool,
    /// The exchange-correlation functional among the given values: then only its energy is made, never that of
    /// Hartree-Fock or of another one.
    pub(super) functional: Mutex<Option<&'static Functional>>,
    /// Cores offered to every edge.
    pub(super) cores: usize,
    /// Thread pools by size, made when first needed.
    pub(super) pools: Mutex<Vec<(usize, std::sync::Arc<rayon::ThreadPool>)>>,
    /// The one energy model plans may use (any if `None`): several calculations on one surface.
    pub(super) model: Option<Model>,
    /// No progress lines from the steps.
    pub(super) quiet: bool,
    /// Forced edges may be left out by a plan that has no use for them.
    partly: bool,
    pub(super) allowed: Vec<bool>,
    pub(super) forced: Vec<&'static str>,
    /// When set, every cost estimate made while solving is recorded here.
    pub(super) trace: Mutex<Option<Vec<Trace>>>,
    /// Inner plans found in the current search, by what they were asked for (see [`Planner::inner`]).
    inner: Mutex<HashMap<String, Option<Plan>>>,
    /// Wall time of every step run, by path of edge ids (see [`Planner::timings`]).
    pub(super) timings: Mutex<Vec<(Vec<&'static str>, f64)>>,
}

/// Outcome of one cost estimate made while solving.
#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    Estimated(Estimate),
    /// The cost model declined these input shapes.
    NotApplicable,
    /// Rejected: needs more memory than the plan may use.
    OverMemory(Estimate),
    /// Rejected: needs more disk space than the plan may use.
    OverDisk(Estimate),
}

/// One recorded cost estimate: which edge, which producers supplied its inputs ("given" for
/// given or outer values), inside which composite edge (if any), and the outcome.
#[derive(Clone, Debug, PartialEq)]
pub struct Trace {
    pub edge: &'static str,
    /// What it was given, which depends on whether there is a solvent.
    pub inputs: &'static [Kind],
    pub via: Vec<&'static str>,
    pub inside: Option<&'static str>,
    pub outcome: Outcome,
}

/// What a cost model may ask of the planner.
pub struct PlanCtx<'p, 'a> {
    planner: &'p Planner<'a>,
    owner: usize,
    /// Kinds of its inputs.
    inputs: &'static [Kind],
    /// Producers of each of the owner's inputs (for tracing inner estimates back to them).
    via: Vec<Vec<&'static str>>,
    sub: Vec<(Kind, Plan, usize)>,
    use_cores: Option<usize>,
    /// Memory that is not for this edge ([`PlanCtx::set_aside`]).
    aside: u64,
}

impl<'p, 'a> PlanCtx<'p, 'a> {
    pub(super) fn new(
        planner: &'p Planner<'a>,
        owner: usize,
        inputs: &'static [Kind],
        via: Vec<Vec<&'static str>>,
    ) -> Self {
        PlanCtx { planner, owner, inputs, via, sub: Vec::new(), use_cores: None, aside: 0 }
    }

    /// The producers of the inputs, the inner plans and the cores of the step.
    pub(super) fn done(self) -> (Vec<Vec<&'static str>>, Vec<(Kind, Plan, usize)>, usize) {
        (self.via, self.sub, self.use_cores.unwrap_or(self.planner.cores))
    }

    pub fn accuracy(&self) -> Accuracy {
        self.planner.accuracy
    }

    /// Memory a plan may use.
    pub fn memory_bytes(&self) -> u64 {
        self.planner.memory_bytes.saturating_sub(self.aside)
    }

    /// Offer `bytes` less from now on: an edge that lets another one do its work has things of its own in memory.
    pub fn set_aside(&mut self, bytes: u64) {
        self.aside = bytes;
    }

    /// Scratch space a plan may use on disk (0: none, or not offered).
    pub fn disk_bytes(&self) -> u64 {
        self.planner.disk()
    }

    /// How fast the disk reads and writes scratch files, measured the first time it is asked
    /// (`None` without disk space or if it cannot be written). Ask only when the edge considers the disk.
    pub fn disk_speed(&self) -> Option<DiskSpeed> {
        if self.planner.disk() == 0 {
            return None;
        }
        crate::machine::disk_speed().ok()
    }

    /// Cores the edge is offered. Its estimate is its wall time on these, or on fewer if it says so
    /// with [`PlanCtx::use_cores`].
    pub fn cores(&self) -> usize {
        self.planner.cores
    }

    /// Run this step on `cores` of the offered cores.
    pub fn use_cores(&mut self, cores: usize) {
        self.use_cores = Some(cores.clamp(1, self.planner.cores));
    }

    /// Cheapest way to produce `target` from `given`, repeated `repetitions` times (e.g. once per
    /// SCF iteration). The chosen inner plan is kept with the calling step.
    pub fn subplan(&mut self, target: Kind, given: &[(Kind, Shape)], repetitions: usize) -> Option<Estimate> {
        self.subplan_with(None, false, target, given, repetitions)
    }

    /// The cheapest way to produce `target` from `given` without the solvent, of the energy model `model`.
    pub fn subplan_in_gas_phase(&mut self, model: Model, target: Kind, given: &[(Kind, Shape)]) -> Option<Estimate> {
        self.subplan_with(Some(model), true, target, given, 1)
    }

    /// [`Self::subplan`] of plans of the energy model `model` only: for steps that start from geometries or
    /// integrals and so could be of another one than the caller's inputs.
    pub fn subplan_of(
        &mut self,
        model: Model,
        target: Kind,
        given: &[(Kind, Shape)],
        repetitions: usize,
    ) -> Option<Estimate> {
        self.subplan_with(Some(model), false, target, given, repetitions)
    }

    fn subplan_with(
        &mut self,
        model: Option<Model>,
        gas: bool,
        target: Kind,
        given: &[(Kind, Shape)],
        repetitions: usize,
    ) -> Option<Estimate> {
        let owner = &self.planner.edges[self.owner];
        assert!(owner.inner().contains(&target), "edge {} plans undeclared inner kind {target:?}", owner.id());
        let context = Context { owner: owner.id(), inputs: self.inputs, via: self.via.clone(), model, gas };
        let plan = self.planner.with_context(context, || self.planner.inner(given, target))?;
        let cost = plan.cost().times(repetitions);
        self.sub.push((target, plan, repetitions));
        Some(cost)
    }
}

/// A composite edge whose inner sub-problem is being planned.
struct Context {
    owner: &'static str,
    inputs: &'static [Kind],
    via: Vec<Vec<&'static str>>,
    /// The only energy model allowed inside, if any.
    model: Option<Model>,
    /// Inside there is no solvent, whatever is around the molecule.
    gas: bool,
}

thread_local! {
    /// Composite edges whose inner sub-problems are being planned, innermost last.
    static CONTEXT: RefCell<Vec<Context>> = const { RefCell::new(Vec::new()) };
}

/// Producers of a kind given to the current sub-problem: those of the composite's input of that kind, or "given" at
/// the top level.
pub(super) fn outer_producers(k: Kind) -> Vec<&'static str> {
    CONTEXT.with(|c| {
        let c = c.borrow();
        let of = c.last().and_then(|x| x.inputs.iter().position(|i| *i == k).map(|i| x.via[i].clone()));
        of.unwrap_or_else(|| vec!["given"])
    })
}

/// Inputs and output of an edge belong to one energy model (see [`super::Model`]): an edge never
/// mixes models, nor turns one into another. (Two-electron integrals serve every method, with the repulsion they give, or
/// with only J of it where the edge also takes grids for K.)
pub(super) fn consistent(inputs: &[&Shape], output: &Shape) -> bool {
    fn alike<T: PartialEq>(mut of: impl Iterator<Item = T>) -> bool {
        of.next().is_none_or(|first| of.all(|x| x == first))
    }
    let all = || inputs.iter().copied().chain([output]);
    let coulomb_only = inputs.iter().any(|s| matches!(s, Shape::ExchangeGrid(_)));
    let repulsion = |s: &Shape| match s {
        Shape::Eri(_) if coulomb_only => s.repulsion().map(Repulsion::with_exchange_on_grid),
        _ => s.repulsion(),
    };
    alike(all().filter_map(Shape::model)) && alike(all().filter_map(repulsion))
}

impl<'a> Planner<'a> {
    pub fn new(
        edges: &'a [Box<dyn Edge>],
        accuracy: Accuracy,
        memory_bytes: u64,
        steering: &Steering,
    ) -> Result<Self, String> {
        let find = |id: &String| edges.iter().find(|e| e.id() == id).ok_or_else(|| format!("unknown edge '{id}'"));
        let mut forced: Vec<&Box<dyn Edge>> = Vec::new();
        for id in &steering.force {
            let edge = find(id)?;
            if forced.iter().all(|f| f.id() != edge.id()) {
                forced.push(edge);
            }
        }
        if forced.len() > 128 {
            return Err("more than 128 forced edges".into()); // the search keeps a bit for each
        }
        for id in &steering.forbid {
            find(id)?;
        }
        // A forced edge excludes every other edge connecting the same nodes.
        let allowed = edges
            .iter()
            .map(|e| {
                let id = e.id().to_string();
                let displaced =
                    forced.iter().any(|f| f.id() != e.id() && f.output() == e.output() && f.inputs() == e.inputs());
                !steering.forbid.contains(&id) && !displaced
            })
            .collect();
        let forced = forced.iter().map(|e| e.id()).collect();
        Ok(Self {
            edges,
            accuracy,
            memory_bytes,
            disk_bytes: 0,
            disk_offered: AtomicBool::new(false),
            solvated: AtomicBool::new(false),
            functional: Mutex::new(None),
            cores: 1,
            pools: Mutex::new(Vec::new()),
            model: None,
            quiet: false,
            partly: false,
            allowed,
            forced,
            trace: Mutex::new(None),
            inner: Mutex::new(HashMap::new()),
            timings: Mutex::new(Vec::new()),
        })
    }

    /// Let plans keep up to `bytes` in scratch files on disk (none by default).
    pub fn with_disk(mut self, bytes: u64) -> Self {
        self.disk_bytes = bytes;
        self
    }

    /// Offer `cores` cores to every edge (one by default).
    pub fn with_cores(mut self, cores: usize) -> Self {
        self.cores = cores.max(1);
        self
    }

    pub fn cores(&self) -> usize {
        self.cores
    }

    pub fn accuracy(&self) -> Accuracy {
        self.accuracy
    }

    /// Allow only plans of the energy model `model`.
    pub fn with_model(mut self, model: Model) -> Self {
        self.model = Some(model);
        self
    }

    /// For one of several plans that together have to use the forced edges: it uses those it can.
    pub fn with_forced_where_possible(mut self) -> Self {
        self.partly = true;
        self
    }

    /// Leave out the progress lines of the steps (warnings stay).
    pub fn with_quiet(mut self) -> Self {
        self.quiet = true;
        self
    }

    /// Scratch space edges are offered on disk now: the same throughout a search.
    pub(super) fn disk(&self) -> u64 {
        if self.disk_offered.load(Ordering::Relaxed) { self.disk_bytes } else { 0 }
    }

    /// Solve while recording every cost estimate.
    pub fn solve_traced(&self, given: &[(Kind, Shape)], targets: &[Kind]) -> (Result<Plan, NoPlan>, Vec<Trace>) {
        *self.trace.lock().unwrap() = Some(Vec::new());
        let plan = self.solve(given, targets);
        let mut trace = self.trace.lock().unwrap().take().unwrap_or_default();
        let mut seen = Vec::new();
        trace.retain(|t| {
            let new = !seen.contains(t);
            if new {
                seen.push(t.clone());
            }
            new
        });
        (plan, trace)
    }

    fn with_context<T>(&self, context: Context, f: impl FnOnce() -> T) -> T {
        CONTEXT.with(|c| c.borrow_mut().push(context));
        let r = f();
        CONTEXT.with(|c| c.borrow_mut().pop());
        r
    }

    /// Whether what is planned now is in a solvent.
    pub(super) fn in_solvent(&self) -> bool {
        self.solvated.load(Ordering::Relaxed) && !CONTEXT.with(|c| c.borrow().iter().any(|x| x.gas))
    }

    /// Record an estimate for every combination of producers of its inputs.
    pub(super) fn record(
        &self,
        (edge, inputs): (&'static str, &'static [Kind]),
        via: &[Vec<&'static str>],
        outcome: Outcome,
    ) {
        if let Some(t) = self.trace.lock().unwrap().as_mut() {
            let inside = CONTEXT.with(|c| c.borrow().last().map(|x| x.owner));
            let mut combinations = vec![Vec::new()];
            for producers in via {
                combinations =
                    combinations.iter().flat_map(|c| producers.iter().map(move |p| [&c[..], &[*p]].concat())).collect();
            }
            t.extend(combinations.into_iter().map(|via| Trace { edge, inputs, via, inside, outcome: outcome.clone() }));
        }
    }

    /// Cheapest plan producing all `targets` from the `given` shapes that fits in memory and uses
    /// every forced edge. Nodes needed by several targets are computed once. The disk is offered
    /// only if no plan does without it: memory is faster, and so the disk is not measured either.
    pub fn solve(&self, given: &[(Kind, Shape)], targets: &[Kind]) -> Result<Plan, NoPlan> {
        self.disk_offered.store(false, Ordering::Relaxed);
        self.solvated.store(given.iter().any(|(k, _)| *k == Kind::Solvent), Ordering::Relaxed);
        let functional = given.iter().find_map(|(_, s)| if let Shape::Functional(f) = s { Some(*f) } else { None });
        *self.functional.lock().unwrap() = functional;
        let mut plan = self.best(given, targets);
        let wanting = plan.as_ref().is_none_or(|p| !self.missing(p).is_empty());
        if self.disk_bytes > 0 && wanting && crate::machine::disk_unusable().is_none() {
            self.disk_offered.store(true, Ordering::Relaxed);
            let with_disk = self.best(given, targets);
            // The first edge to ask for the disk's speed may have found that it cannot be written.
            let usable = crate::machine::disk_unusable().is_none();
            if usable && with_disk.is_some() {
                plan = with_disk;
            } else if !usable || plan.is_some() {
                self.disk_offered.store(false, Ordering::Relaxed);
            }
        }
        let plan = plan.ok_or_else(|| {
            if let Some(why) = self.no_functional(given, targets).or_else(|| self.no_solvent(given, targets)) {
                return why;
            }
            let kinds: Vec<Kind> = given.iter().map(|g| g.0).collect();
            let disk = crate::machine::disk_unusable().map_or(String::new(), |why| format!("; disk not used: {why}"));
            match self.least_memory(given, targets) {
                Some(bytes) => NoPlan(format!(
                    "cannot produce {targets:?} within {} of memory; the plan with the least memory needs {}{disk}",
                    super::graph::memory(self.memory_bytes),
                    super::graph::memory(bytes)
                )),
                None => NoPlan(format!("cannot produce {targets:?} from {kinds:?}")),
            }
        })?;
        let missing = self.missing(&plan);
        if !missing.is_empty() && !self.partly {
            return Err(NoPlan::unused(&missing));
        }
        Ok(plan)
    }

    /// What to say if `targets` are asked for with a functional and need something that no algorithm makes.
    fn no_functional(&self, given: &[(Kind, Shape)], targets: &[Kind]) -> Option<NoPlan> {
        let functional = (*self.functional.lock().unwrap())?;
        // What every way to a kind lacks: itself if there is no way at all.
        // (`above`: what is being made of it, which it cannot itself be made of.)
        fn lacks(edges: &[&dyn Edge], given: &[(Kind, Shape)], kind: Kind, above: &mut Vec<Kind>, out: &mut Vec<Kind>) {
            if given.iter().any(|g| g.0 == kind) || out.contains(&kind) {
                return;
            }
            let mut ways = edges.iter().filter(|e| e.output() == kind).peekable();
            if ways.peek().is_none() || above.contains(&kind) {
                out.push(kind);
                return;
            }
            above.push(kind);
            let missing = |e: &&dyn Edge| {
                let mut out = Vec::new();
                e.inputs().iter().for_each(|&k| lacks(edges, given, k, above, &mut out));
                out
            };
            if let Some(least) = ways.map(missing).min_by_key(Vec::len) {
                out.extend(least);
            }
            above.pop();
        }
        let edges: Vec<&dyn Edge> = self.edges.iter().map(|e| e.as_ref()).filter(|e| e.takes(functional)).collect();
        let mut missing = Vec::new();
        for &t in targets {
            let mut of = Vec::new();
            lacks(&edges, given, t, &mut Vec::new(), &mut of);
            of.into_iter().for_each(|k| {
                if !missing.contains(&k) {
                    missing.push(k)
                }
            });
        }
        (!missing.is_empty()).then(|| {
            let missing: Vec<String> = missing.iter().map(|k| format!("{k:?}")).collect();
            NoPlan(format!(
                "not available with density functionals yet in this version of argo: no algorithm makes {} of {functional}",
                missing.join(", ")
            ))
        })
    }

    /// What to say if there is a plan for `targets` in the gas phase, but none with the solvent among `given`.
    fn no_solvent(&self, given: &[(Kind, Shape)], targets: &[Kind]) -> Option<NoPlan> {
        if !self.solvated.load(Ordering::Relaxed) {
            return None;
        }
        let gas = self.with_memory(self.memory_bytes);
        gas.solvated.store(false, Ordering::Relaxed);
        let ids = gas.best(given, targets)?.ids();
        let mut refused: Vec<&str> = Vec::new();
        for e in self.edges.iter().filter(|e| ids.contains(&e.id()) && e.inputs_in_solvent().is_none()) {
            refused.push(e.id());
        }
        (!refused.is_empty()).then(|| {
            let steps = refused.join(", ");
            NoPlan(format!(
                "not available in a solvent yet in this version of argo: it needs {steps}; leave out \
                 environment.solvent for the gas phase"
            ))
        })
    }

    /// The same planner with another memory limit.
    fn with_memory(&self, memory_bytes: u64) -> Planner<'a> {
        Planner {
            edges: self.edges,
            accuracy: self.accuracy,
            memory_bytes,
            disk_bytes: self.disk_bytes,
            disk_offered: AtomicBool::new(self.disk_offered.load(Ordering::Relaxed)),
            solvated: AtomicBool::new(self.solvated.load(Ordering::Relaxed)),
            functional: Mutex::new(*self.functional.lock().unwrap()),
            cores: self.cores,
            pools: Mutex::new(Vec::new()),
            model: self.model,
            quiet: self.quiet,
            partly: self.partly,
            allowed: self.allowed.clone(),
            forced: self.forced.clone(),
            trace: Mutex::new(None),
            inner: Mutex::new(HashMap::new()),
            timings: Mutex::new(Vec::new()),
        }
    }

    /// About the least memory with which a plan exists: limits growing by a quarter from this
    /// planner's (edges adapt their batches to the memory offered, so the plan with the least
    /// memory under an unlimited offer is not the least they can do with).
    fn least_memory(&self, given: &[(Kind, Shape)], targets: &[Kind]) -> Option<u64> {
        let unlimited = self.with_memory(u64::MAX);
        unlimited.best(given, targets).filter(|p| unlimited.missing(p).is_empty())?;
        let mut m = self.memory_bytes.max(1 << 16) as f64;
        while m < 1e18 {
            m *= 1.25;
            let planner = self.with_memory(m as u64);
            if let Some(p) = planner.best(given, targets).filter(|p| planner.missing(p).is_empty()) {
                return Some(p.cost().memory_bytes.max(self.memory_bytes + 1));
            }
        }
        None
    }

    /// Best plan: fewest unused forced edges first, then least time. Inner plans use this too, so a
    /// forced edge inside a loop is preferred there.
    pub(super) fn best(&self, given: &[(Kind, Shape)], targets: &[Kind]) -> Option<Plan> {
        // Values given to an inner plan belong to the composite edge and are counted outside.
        let outer = CONTEXT.with(|c| c.borrow().is_empty());
        if outer {
            self.inner.lock().unwrap().clear(); // the disk may be offered now
        }
        let given_bytes = if outer { given.iter().map(|(_, s)| s.bytes()).sum() } else { 0 };
        let fits = |p: &Plan| p.cost().memory_bytes <= self.memory_bytes && p.cost().disk_bytes <= self.disk();
        let fastest = self.search(given, targets, given_bytes, false)?;
        if fits(&fastest) {
            return Some(fastest);
        }
        self.search(given, targets, given_bytes, true).filter(fits)
    }

    /// [`Self::best`] of an inner sub-problem. Many outer plans ask for the same one: it is searched for once,
    /// unless every estimate is to be recorded.
    fn inner(&self, given: &[(Kind, Shape)], target: Kind) -> Option<Plan> {
        if self.trace.lock().unwrap().is_some() {
            return self.best(given, &[target]);
        }
        // All that the search depends on besides the planner.
        let models: Vec<Model> = CONTEXT.with(|c| c.borrow().iter().filter_map(|x| x.model).collect());
        let key = format!("{target:?} {given:?} {models:?} {}", self.in_solvent());
        if let Some(plan) = self.inner.lock().unwrap().get(&key) {
            return plan.clone();
        }
        let plan = self.best(given, &[target]);
        self.inner.lock().unwrap().insert(key, plan.clone());
        plan
    }

    pub(super) fn allows(&self, shape: &Shape) -> bool {
        // (Integrals may be meant for J alone, next to K on a grid.)
        let gives = |r: Repulsion, m: Model| {
            let coulomb = matches!(shape, Shape::Eri(_)) && m.functional.is_some();
            r == m.repulsion || (coulomb && r.with_exchange_on_grid() == m.repulsion)
        };
        let allowed = |m: Model| shape.repulsion().is_none_or(|r| gives(r, m)) && shape.model().is_none_or(|s| s == m);
        shape.model().is_none_or(|s| s.functional == *self.functional.lock().unwrap())
            && self.model.is_none_or(allowed)
            && CONTEXT.with(|c| c.borrow().iter().all(|x| x.model.is_none_or(allowed)))
    }

    /// The forced edges `plan` does not use.
    pub(crate) fn missing(&self, plan: &Plan) -> Vec<&'static str> {
        let ids = plan.ids();
        self.forced.iter().copied().filter(|f| !ids.contains(f)).collect()
    }
}
