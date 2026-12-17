//! Running a plan.

use std::time::Instant;

use super::{Accuracy, Kind, Plan, Planner, Value};

/// What an algorithm may ask of the executor while it runs.
pub struct RunCtx<'r, 'a> {
    planner: &'r Planner<'a>,
    sub: &'r [(Kind, Plan, usize)],
}

impl RunCtx<'_, '_> {
    pub fn accuracy(&self) -> Accuracy {
        self.planner.accuracy
    }

    /// Memory a plan may use.
    pub fn memory_bytes(&self) -> u64 {
        self.planner.memory_bytes
    }

    /// Human-readable progress line on stdout.
    pub fn progress(&mut self, line: &str) {
        println!("{line}");
    }

    pub fn warn(&mut self, msg: &str) {
        println!("warning: {msg}");
    }

    /// Run the inner plan chosen for `target` on the given values and return its result.
    pub fn run_sub(&mut self, target: Kind, given: &[(Kind, &Value)]) -> Result<Value, String> {
        let (_, plan, _) = self
            .sub
            .iter()
            .find(|(k, _, _)| *k == target)
            .ok_or_else(|| format!("planner bug: no inner plan for {target:?}"))?;
        let mut out = self.planner.run(plan, given, false)?;
        Ok(out.remove(0).1)
    }
}

impl Planner<'_> {
    /// Execute `plan` on the given values; returns the value of every target, in the order of
    /// `plan.targets`.
    pub fn execute(&self, plan: &Plan, given: Vec<(Kind, Value)>) -> Result<Vec<(Kind, Value)>, String> {
        let refs: Vec<(Kind, &Value)> = given.iter().map(|(k, v)| (*k, v)).collect();
        self.run(plan, &refs, true)
    }

    fn run(&self, plan: &Plan, given: &[(Kind, &Value)], report: bool) -> Result<Vec<(Kind, Value)>, String> {
        let mut produced: Vec<(Kind, Value)> = Vec::new();
        for step in &plan.steps {
            let edge = &self.edges[step.edge];
            let t = Instant::now();
            let value = {
                let inputs: Vec<&Value> = edge
                    .inputs()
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
                let mut ctx = RunCtx { planner: self, sub: &step.sub };
                edge.run(&inputs, &mut ctx)?
            };
            if report {
                println!("  {:<20} {:>9.3} s", step.id, t.elapsed().as_secs_f64());
            }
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
