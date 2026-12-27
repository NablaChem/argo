//! Finding the cheapest plan.
//!
//! All plans for the target are enumerated by depth-first search over the producers of each
//! missing kind. A kind is produced at most once per plan, so shared inputs count once. The graph
//! is small, so exhaustive enumeration is affordable; best-first search can replace it behind the
//! same interface.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::{Value as Json, json};

use super::{Accuracy, Edge, Estimate, Kind, Model, Shape, Steering};
use crate::machine::DiskSpeed;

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
    forced: Vec<&'static str>,
    /// When set, every cost estimate made while solving is recorded here.
    pub(super) trace: Mutex<Option<Vec<Trace>>>,
    /// Inner plans found in the current search, by where and from what they were asked for (see [`Planner::inner`]).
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
    /// Producers of the owner's inputs (for tracing inner estimates back to them).
    via: Vec<&'static str>,
    sub: Vec<(Kind, Plan, usize)>,
    use_cores: Option<usize>,
}

impl PlanCtx<'_, '_> {
    pub fn accuracy(&self) -> Accuracy {
        self.planner.accuracy
    }

    /// Memory a plan may use.
    pub fn memory_bytes(&self) -> u64 {
        self.planner.memory_bytes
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
#[derive(Debug)]
struct Context {
    owner: &'static str,
    inputs: &'static [Kind],
    via: Vec<&'static str>,
    /// The only energy model allowed inside, if any.
    model: Option<Model>,
    /// Inside there is no solvent, whatever is around the molecule.
    gas: bool,
}

thread_local! {
    /// Composite edges whose inner sub-problems are being planned, innermost last.
    static CONTEXT: RefCell<Vec<Context>> = const { RefCell::new(Vec::new()) };
}

/// Producer of a kind given to the current sub-problem: the producer of the composite's input of
/// that kind, or "given" at the top level.
fn outer_producer(k: Kind) -> &'static str {
    CONTEXT.with(|c| {
        c.borrow().last().and_then(|x| x.inputs.iter().position(|i| *i == k).map(|i| x.via[i])).unwrap_or("given")
    })
}

/// Inputs and output of an edge belong to one energy model (see [`super::Model`]): an edge never
/// mixes models, nor turns one into another.
fn consistent(inputs: &[&Shape], output: &Shape) -> bool {
    let mut models = inputs.iter().filter_map(|s| s.model()).chain(output.model());
    match models.next() {
        Some(m) => models.all(|x| x == m),
        None => true,
    }
}

#[derive(Clone)]
struct Partial {
    known: Vec<(Kind, Shape)>,
    steps: Vec<Step>,
}

impl<'a> Planner<'a> {
    pub fn new(
        edges: &'a [Box<dyn Edge>],
        accuracy: Accuracy,
        memory_bytes: u64,
        steering: &Steering,
    ) -> Result<Self, String> {
        let find = |id: &String| edges.iter().find(|e| e.id() == id).ok_or_else(|| format!("unknown edge '{id}'"));
        let mut forced = Vec::new();
        for id in &steering.force {
            forced.push(find(id)?);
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

    /// Scratch space edges are offered on disk now (none on a disk found not to be writable).
    pub(super) fn disk(&self) -> u64 {
        let offered = self.disk_offered.load(Ordering::Relaxed) && crate::machine::disk_unusable().is_none();
        if offered { self.disk_bytes } else { 0 }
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
    fn in_solvent(&self) -> bool {
        self.solvated.load(Ordering::Relaxed) && !CONTEXT.with(|c| c.borrow().iter().any(|x| x.gas))
    }

    fn record(&self, (edge, inputs): (&'static str, &'static [Kind]), via: Vec<&'static str>, outcome: Outcome) {
        if let Some(t) = self.trace.lock().unwrap().as_mut() {
            let inside = CONTEXT.with(|c| c.borrow().last().map(|x| x.owner));
            t.push(Trace { edge, inputs, via, inside, outcome });
        }
    }

    /// Cheapest plan producing all `targets` from the `given` shapes that fits in memory and uses
    /// every forced edge. Nodes needed by several targets are computed once. The disk is offered
    /// only if no plan does without it: memory is faster, and so the disk is not measured either.
    pub fn solve(&self, given: &[(Kind, Shape)], targets: &[Kind]) -> Result<Plan, NoPlan> {
        self.disk_offered.store(false, Ordering::Relaxed);
        self.solvated.store(given.iter().any(|(k, _)| *k == Kind::Solvent), Ordering::Relaxed);
        let mut plan = self.best(given, targets);
        if self.disk_bytes > 0 && plan.as_ref().is_none_or(|p| !self.missing(p).is_empty()) {
            self.disk_offered.store(true, Ordering::Relaxed);
            plan = self.best(given, targets).or(plan);
        }
        let plan = plan.ok_or_else(|| {
            if let Some(why) = self.no_solvent(given, targets) {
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
    fn best(&self, given: &[(Kind, Shape)], targets: &[Kind]) -> Option<Plan> {
        // Values given to an inner plan belong to the composite edge and are counted outside.
        let outer = CONTEXT.with(|c| c.borrow().is_empty());
        if outer {
            self.inner.lock().unwrap().clear(); // the disk may be offered now
        }
        let mut partials = vec![Partial { known: given.to_vec(), steps: Vec::new() }];
        let mut stack = Vec::new();
        for &target in targets {
            partials = partials.into_iter().flat_map(|p| self.expand(target, p, &mut stack)).collect();
        }
        let given_bytes = if outer { given.iter().map(|(_, s)| s.bytes()).sum() } else { 0 };
        let plans = partials.into_iter().map(|p| Plan { targets: targets.to_vec(), steps: p.steps, given_bytes });
        plans.filter(|p| p.cost().memory_bytes <= self.memory_bytes && p.cost().disk_bytes <= self.disk()).min_by(
            |a, b| {
                (self.missing(a).len(), a.cost().time_s).partial_cmp(&(self.missing(b).len(), b.cost().time_s)).unwrap()
            },
        )
    }

    /// [`Self::best`] of an inner sub-problem. Many outer plans ask for the same one: it is searched for once,
    /// unless every estimate is to be recorded.
    fn inner(&self, given: &[(Kind, Shape)], target: Kind) -> Option<Plan> {
        if self.trace.lock().unwrap().is_some() {
            return self.best(given, &[target]);
        }
        let key = CONTEXT.with(|c| format!("{target:?} {given:?} {:?}", c.borrow()));
        if let Some(plan) = self.inner.lock().unwrap().get(&key) {
            return plan.clone();
        }
        let plan = self.best(given, &[target]);
        self.inner.lock().unwrap().insert(key, plan.clone());
        plan
    }

    fn allows(&self, shape: &Shape) -> bool {
        let Some(model) = shape.model() else { return true };
        self.model.is_none_or(|m| m == model)
            && CONTEXT.with(|c| c.borrow().iter().all(|x| x.model.is_none_or(|m| m == model)))
    }

    /// The forced edges `plan` does not use.
    pub(crate) fn missing(&self, plan: &Plan) -> Vec<&'static str> {
        let ids = plan.ids();
        self.forced.iter().copied().filter(|f| !ids.contains(f)).collect()
    }

    /// All ways to extend `partial` so that `kind` is known.
    fn expand(&self, kind: Kind, partial: Partial, stack: &mut Vec<Kind>) -> Vec<Partial> {
        if partial.known.iter().any(|(k, _)| *k == kind) {
            return vec![partial];
        }
        if stack.contains(&kind) {
            return Vec::new();
        }
        stack.push(kind);
        let mut out = Vec::new();
        for (idx, edge) in self.edges.iter().enumerate() {
            if edge.output() != kind || !self.allowed[idx] {
                continue;
            }
            let solvated = self.in_solvent();
            let Some(inputs) = (if solvated { edge.inputs_in_solvent() } else { Some(edge.inputs()) }) else {
                self.record((edge.id(), edge.inputs()), vec!["given"; edge.inputs().len()], Outcome::NotApplicable);
                continue;
            };
            let mut partials = vec![partial.clone()];
            for &input in inputs {
                partials = partials.into_iter().flat_map(|p| self.expand(input, p, stack)).collect();
            }
            for p in partials {
                let shapes: Vec<&Shape> =
                    inputs.iter().map(|k| &p.known.iter().find(|(kk, _)| kk == k).unwrap().1).collect();
                let via: Vec<&'static str> = inputs
                    .iter()
                    .map(|k| p.steps.iter().find(|s| s.kind == *k).map_or_else(|| outer_producer(*k), |s| s.id))
                    .collect();
                let mut ctx =
                    PlanCtx { planner: self, owner: idx, inputs, via: via.clone(), sub: Vec::new(), use_cores: None };
                let variants: Vec<(Estimate, Shape)> = edge
                    .variants(&shapes, &mut ctx)
                    .into_iter()
                    .filter(|(_, out)| consistent(&shapes, out) && self.allows(out))
                    .collect();
                let once = |k: Kind| ctx.sub.iter().filter(|s| s.0 == k).count() == 1;
                assert!(ctx.sub.iter().all(|s| once(s.0)), "edge {}: two inner plans for one kind", edge.id());
                if variants.is_empty() {
                    self.record((edge.id(), inputs), via.clone(), Outcome::NotApplicable);
                }
                let (sub, cores) = (ctx.sub, ctx.use_cores.unwrap_or(self.cores));
                for (estimate, shape) in variants {
                    if estimate.memory_bytes > self.memory_bytes {
                        self.record((edge.id(), inputs), via.clone(), Outcome::OverMemory(estimate));
                        continue;
                    }
                    if estimate.disk_bytes > self.disk() {
                        self.record((edge.id(), inputs), via.clone(), Outcome::OverDisk(estimate));
                        continue;
                    }
                    self.record((edge.id(), inputs), via.clone(), Outcome::Estimated(estimate));
                    let mut p = p.clone();
                    p.known.push((kind, shape.clone()));
                    p.steps.push(Step {
                        kind,
                        id: edge.id(),
                        edge: idx,
                        inputs,
                        estimate,
                        shape,
                        cores,
                        sub: sub.clone(),
                    });
                    out.push(p);
                }
            }
        }
        stack.pop();
        out
    }
}
