//! Finding the cheapest plan.
//!
//! All plans for the target are enumerated by depth-first search over the producers of each
//! missing kind. A kind is produced at most once per plan, so shared inputs count once. The graph
//! is small, so exhaustive enumeration is affordable; best-first search can replace it behind the
//! same interface.

use std::cell::RefCell;
use std::fmt;
use std::sync::Mutex;

use serde_json::{Value as Json, json};

use super::{Accuracy, Edge, Estimate, Kind, Shape, Steering};

/// One edge of a plan.
#[derive(Clone, Debug)]
pub struct Step {
    pub kind: Kind,
    pub id: &'static str,
    pub(super) edge: usize,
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
}

impl Plan {
    pub fn cost(&self) -> Estimate {
        self.steps.iter().fold(Estimate { time_s: 0.0, memory_bytes: 0 }, |a, s| a.then(s.estimate))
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
        let steps: Vec<Json> = self
            .steps
            .iter()
            .map(|s| {
                let sub: Vec<Json> = s
                    .sub
                    .iter()
                    .map(|(k, p, n)| json!({ "target": format!("{k:?}"), "repetitions": n, "plan": p.to_json() }))
                    .collect();
                json!({
                    "produces": format!("{:?}", s.kind),
                    "edge": s.id,
                    "estimated_time_s": s.estimate.time_s,
                    "estimated_memory_bytes": s.estimate.memory_bytes,
                    "cores": s.cores,
                    "shape": format!("{:?}", s.shape),
                    "sub": sub,
                })
            })
            .collect();
        let c = self.cost();
        json!({ "estimated_time_s": c.time_s, "estimated_memory_bytes": c.memory_bytes, "steps": steps })
    }
}

#[derive(Debug)]
pub struct NoPlan(pub String);

impl fmt::Display for NoPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "no plan: {}", self.0)
    }
}

pub struct Planner<'a> {
    pub(super) edges: &'a [Box<dyn Edge>],
    pub(super) accuracy: Accuracy,
    pub(super) memory_bytes: u64,
    /// Cores offered to every edge.
    pub(super) cores: usize,
    /// Thread pools by size, made when first needed.
    pub(super) pools: Mutex<Vec<(usize, std::sync::Arc<rayon::ThreadPool>)>>,
    pub(super) allowed: Vec<bool>,
    forced: Vec<&'static str>,
    /// When set, every cost estimate made while solving is recorded here.
    pub(super) trace: Mutex<Option<Vec<Trace>>>,
}

/// Outcome of one cost estimate made while solving.
#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    Estimated(Estimate),
    /// The cost model declined these input shapes.
    NotApplicable,
    /// Rejected: needs more memory than the plan may use.
    OverMemory(Estimate),
}

/// One recorded cost estimate: which edge, which producers supplied its inputs ("given" for
/// given or outer values), inside which composite edge (if any), and the outcome.
#[derive(Clone, Debug, PartialEq)]
pub struct Trace {
    pub edge: &'static str,
    pub via: Vec<&'static str>,
    pub inside: Option<&'static str>,
    pub outcome: Outcome,
}

/// What a cost model may ask of the planner.
pub struct PlanCtx<'p, 'a> {
    planner: &'p Planner<'a>,
    owner: usize,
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
        let owner = &self.planner.edges[self.owner];
        assert!(owner.inner().contains(&target), "edge {} plans undeclared inner kind {target:?}", owner.id());
        let context = Context { owner: owner.id(), inputs: owner.inputs(), via: self.via.clone() };
        let plan = self.planner.with_context(context, || self.planner.best(given, &[target]))?;
        let cost = plan.cost().times(repetitions);
        self.sub.push((target, plan, repetitions));
        Some(cost)
    }
}

/// A composite edge whose inner sub-problem is being planned.
struct Context {
    owner: &'static str,
    inputs: &'static [Kind],
    via: Vec<&'static str>,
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
            cores: 1,
            pools: Mutex::new(Vec::new()),
            allowed,
            forced,
            trace: Mutex::new(None),
        })
    }

    /// Offer `cores` cores to every edge (one by default).
    pub fn with_cores(mut self, cores: usize) -> Self {
        self.cores = cores.max(1);
        self
    }

    pub fn cores(&self) -> usize {
        self.cores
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

    fn record(&self, edge: &'static str, via: Vec<&'static str>, outcome: Outcome) {
        if let Some(t) = self.trace.lock().unwrap().as_mut() {
            let inside = CONTEXT.with(|c| c.borrow().last().map(|x| x.owner));
            t.push(Trace { edge, via, inside, outcome });
        }
    }

    /// Cheapest plan producing all `targets` from the `given` shapes that fits in memory and uses
    /// every forced edge. Nodes needed by several targets are computed once.
    pub fn solve(&self, given: &[(Kind, Shape)], targets: &[Kind]) -> Result<Plan, NoPlan> {
        let plan = self.best(given, targets).ok_or_else(|| {
            NoPlan(format!("cannot produce {targets:?} from {:?}", given.iter().map(|g| g.0).collect::<Vec<_>>()))
        })?;
        let missing = self.missing(&plan);
        if !missing.is_empty() {
            return Err(NoPlan(format!("forced edges cannot be used: {}", missing.join(", "))));
        }
        Ok(plan)
    }

    /// Best plan: fewest unused forced edges first, then least time. Inner plans use this too, so a
    /// forced edge inside a loop is preferred there.
    fn best(&self, given: &[(Kind, Shape)], targets: &[Kind]) -> Option<Plan> {
        let mut partials = vec![Partial { known: given.to_vec(), steps: Vec::new() }];
        let mut stack = Vec::new();
        for &target in targets {
            partials = partials.into_iter().flat_map(|p| self.expand(target, p, &mut stack)).collect();
        }
        partials.into_iter().map(|p| Plan { targets: targets.to_vec(), steps: p.steps }).min_by(|a, b| {
            (self.missing(a).len(), a.cost().time_s).partial_cmp(&(self.missing(b).len(), b.cost().time_s)).unwrap()
        })
    }

    fn missing(&self, plan: &Plan) -> Vec<&'static str> {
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
            let mut partials = vec![partial.clone()];
            for &input in edge.inputs() {
                partials = partials.into_iter().flat_map(|p| self.expand(input, p, stack)).collect();
            }
            for mut p in partials {
                let shapes: Vec<&Shape> =
                    edge.inputs().iter().map(|k| &p.known.iter().find(|(kk, _)| kk == k).unwrap().1).collect();
                let via: Vec<&'static str> = edge
                    .inputs()
                    .iter()
                    .map(|k| p.steps.iter().find(|s| s.kind == *k).map_or_else(|| outer_producer(*k), |s| s.id))
                    .collect();
                let mut ctx = PlanCtx { planner: self, owner: idx, via: via.clone(), sub: Vec::new(), use_cores: None };
                let Some((estimate, shape)) = edge.estimate(&shapes, &mut ctx).filter(|(_, out)| consistent(&shapes, out))
                else {
                    self.record(edge.id(), via, Outcome::NotApplicable);
                    continue;
                };
                if estimate.memory_bytes > self.memory_bytes {
                    self.record(edge.id(), via, Outcome::OverMemory(estimate));
                    continue;
                }
                self.record(edge.id(), via, Outcome::Estimated(estimate));
                let (sub, cores) = (ctx.sub, ctx.use_cores.unwrap_or(self.cores));
                p.known.push((kind, shape.clone()));
                p.steps.push(Step { kind, id: edge.id(), edge: idx, estimate, shape, cores, sub });
                out.push(p);
            }
        }
        stack.pop();
        out
    }
}
