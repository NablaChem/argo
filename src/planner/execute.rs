//! Running a plan.

use std::sync::Arc;
use std::time::Instant;

use super::{Accuracy, Kind, Plan, Planner, Value};
use crate::output::events;
use crate::papers;

/// What an algorithm may ask of the executor while it runs.
pub struct RunCtx<'r, 'a> {
    planner: &'r Planner<'a>,
    cores: usize,
    sub: &'r [(Kind, Plan, usize)],
    tolerance: f64,
    /// Share of the accuracy level's SCF commutator that the SCFs of this step may have.
    tightened: f64,
    /// Edge ids from the outermost step down to this one.
    path: Vec<&'static str>,
    /// The output shape the plan chose for this step.
    shape: &'r super::Shape,
    /// Memory that is not for this edge ([`RunCtx::set_aside`]).
    aside: u64,
}

impl RunCtx<'_, '_> {
    pub fn accuracy(&self) -> Accuracy {
        self.planner.accuracy
    }

    /// Memory a plan may use.
    pub fn memory_bytes(&self) -> u64 {
        self.planner.memory_bytes.saturating_sub(self.aside)
    }

    /// Offer `bytes` less from now on, as when it was planned ([`super::PlanCtx::set_aside`]).
    pub fn set_aside(&mut self, bytes: u64) {
        self.aside = bytes;
    }

    /// The output shape the plan chose for this step (among the edge's variants).
    pub fn shape(&self) -> &super::Shape {
        self.shape
    }

    /// Scratch space a plan may use on disk.
    pub fn disk_bytes(&self) -> u64 {
        self.planner.disk()
    }

    /// Cores the step runs on: it runs inside a thread pool of this size (see [`crate::par`]).
    pub fn cores(&self) -> usize {
        self.cores
    }

    /// Absolute error the result of this step may have, beyond the accuracy level's thresholds:
    /// zero, unless a composite edge allows more for its inner steps (an SCF far from convergence
    /// does not need precise J and K).
    pub fn tolerance(&self) -> f64 {
        self.tolerance
    }

    /// Set the tolerance for the inner steps run next.
    pub fn set_tolerance(&mut self, tolerance: f64) {
        self.tolerance = tolerance;
    }

    /// Largest element of the SCF commutator at which an SCF is converged: the accuracy level's
    /// ([`Accuracy::scf_gradient`]), unless a composite edge asks its inner steps for less.
    pub fn scf_gradient(&self) -> f64 {
        self.tightened * self.accuracy().scf_gradient()
    }

    /// Have the SCFs among the inner steps run next converge to `share` of the accuracy level's commutator, for
    /// steps that divide differences of their results by small numbers.
    pub fn tighten(&mut self, share: f64) {
        self.tightened = share;
    }

    /// Human-readable progress line on stdout.
    pub fn progress(&mut self, line: &str) {
        if !self.planner.quiet {
            println!("{line}");
        }
    }

    pub fn warn(&mut self, msg: &str) {
        events::warning(msg);
    }

    /// Something the step decided on the way: a line of progress that is kept in the log.
    pub fn decide(&mut self, line: &str) {
        self.progress(line);
        events::record("decision", line.trim(), serde_json::json!({ "step": self.path }));
    }

    /// The memory the inner plan chosen for `target` takes.
    pub fn inner_bytes(&self, target: Kind) -> u64 {
        self.sub.iter().filter(|s| s.0 == target).map(|s| s.1.cost().memory_bytes).max().unwrap_or(0)
    }

    /// Run the inner plan chosen for `target` on the given values and return its result.
    pub fn run_sub(&mut self, target: Kind, given: &[(Kind, &Value)]) -> Result<Value, String> {
        let (_, plan, _) = self
            .sub
            .iter()
            .find(|(k, _, _)| *k == target)
            .ok_or_else(|| format!("planner bug: no inner plan for {target:?}"))?;
        let mut out = self.planner.run(plan, given, &self.path, self.tolerance, self.tightened)?;
        Ok(out.remove(0).1)
    }
}

impl Planner<'_> {
    /// Execute `plan` on the given values; returns the value of every target, in the order of
    /// `plan.targets`.
    pub fn execute(&self, plan: &Plan, given: Vec<(Kind, Value)>) -> Result<Vec<(Kind, Value)>, String> {
        self.execute_tightened(plan, given, 1.0)
    }

    /// The same with SCFs converged to `share` of the accuracy level's commutator ([`RunCtx::tighten`]).
    pub fn execute_tightened(
        &self,
        plan: &Plan,
        given: Vec<(Kind, Value)>,
        share: f64,
    ) -> Result<Vec<(Kind, Value)>, String> {
        let refs: Vec<(Kind, &Value)> = given.iter().map(|(k, v)| (*k, v)).collect();
        self.timings.lock().unwrap().clear();
        self.pool(self.cores)?.install(|| self.run(plan, &refs, &[], 0.0, share))
    }

    /// Wall time of every step run by the last `execute`, inner steps included, by the path of edge
    /// ids from the outermost step down.
    pub fn timings(&self) -> Vec<(Vec<&'static str>, f64)> {
        self.timings.lock().unwrap().clone()
    }

    /// The thread pool with `cores` threads.
    pub(super) fn pool(&self, cores: usize) -> Result<Arc<rayon::ThreadPool>, String> {
        let mut pools = self.pools.lock().unwrap();
        if let Some((_, p)) = pools.iter().find(|(n, _)| *n == cores) {
            return Ok(p.clone());
        }
        let builder = rayon::ThreadPoolBuilder::new().num_threads(cores);
        #[cfg(test)]
        let builder = {
            use crate::hf::jk_snk::TIGHT;
            let tight = TIGHT.get();
            builder.start_handler(move |_| TIGHT.set(tight))
        };
        let p = Arc::new(builder.build().map_err(|e| e.to_string())?);
        pools.push((cores, p.clone()));
        Ok(p)
    }

    fn run(
        &self,
        plan: &Plan,
        given: &[(Kind, &Value)],
        path: &[&'static str],
        tolerance: f64,
        tightened: f64,
    ) -> Result<Vec<(Kind, Value)>, String> {
        let mut produced: Vec<(Kind, Value)> = Vec::new();
        for (i, step) in plan.steps.iter().enumerate() {
            // Values no step from here on needs are dropped, as the plan's memory assumes.
            produced.retain(|(k, _)| plan.needed_from(*k, i));
            let edge = &self.edges[step.edge];
            let t = Instant::now();
            let value = {
                let inputs: Vec<&Value> = step
                    .inputs
                    .iter()
                    .map(|k| {
                        produced
                            .iter()
                            .find(|(kk, _)| kk == k)
                            .map(|(_, v)| v)
                            .or_else(|| given.iter().find(|(kk, _)| kk == k).map(|(_, v)| *v))
                            .expect("planner bug: input neither given nor produced")
                    })
                    .collect();
                for basis in inputs.iter().filter_map(|v| if let Value::Basis(b) = v { Some(b) } else { None }) {
                    papers::used(&basis.papers);
                }
                // On the step's cores, dense matrix operations included.
                let path = [path, &[step.id]].concat();
                let (cores, sub, shape) = (step.cores, &step.sub, &step.shape);
                let mut ctx = RunCtx { planner: self, cores, sub, tolerance, tightened, path, shape, aside: 0 };
                let outer = faer::get_global_parallelism();
                faer::set_global_parallelism(if step.cores == 1 {
                    faer::Par::Seq
                } else {
                    faer::Par::rayon(step.cores)
                });
                let value = if rayon::current_thread_index().is_some() && rayon::current_num_threads() == step.cores {
                    edge.run(&inputs, &mut ctx) // already in a pool of this size
                } else {
                    self.pool(step.cores)?.install(|| edge.run(&inputs, &mut ctx))
                };
                faer::set_global_parallelism(outer);
                value?
            };
            // The plan pairs energy models by the shapes the edges promise: a value of another model
            // must not reach a later step.
            if (value.model(), value.repulsion()) != (step.shape.model(), step.shape.repulsion()) {
                let (got, planned) = (value.model(), step.shape.model());
                return Err(format!("{}: a result of model {got:?}, planned {planned:?}", step.id));
            }
            let elapsed = t.elapsed().as_secs_f64();
            if path.is_empty() && !self.quiet {
                println!("  {:<20} {elapsed:>9.3} s", step.id);
            }
            self.timings.lock().unwrap().push(([path, &[step.id]].concat(), elapsed));
            produced.push((step.kind, value));
        }
        let mut out = Vec::new();
        for &target in &plan.targets {
            let i = produced
                .iter()
                .position(|(k, _)| *k == target)
                .ok_or_else(|| format!("{target:?} was given, not computed"))?;
            out.push(produced.swap_remove(i));
        }
        Ok(out)
    }
}
