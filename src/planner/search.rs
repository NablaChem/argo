//! The search for the best plan.
//!
//! The kinds a plan may make are ordered so that inputs come before outputs, and gone through once. After each, every
//! way to have come so far is a state: the shapes of the values that later steps can still use. Costs depend on shapes
//! alone, so of all ways to the same state only the cheapest can be part of the best plan, and the others are dropped.
//! Shared inputs count once, and a further property adds to the work instead of multiplying it. Energy models do not
//! mix, as the shapes of integrals, SCF solutions and derivatives tell theirs: each has states of its own up to the
//! targets.
//!
//! Peak memory is the one cost that does not add up. So the first search is for time alone: if its plan fits, no other
//! is better. Only if it does not, a second one keeps every way that is better in time, memory or disk, and tells
//! apart how long values are held.

use std::collections::HashMap;

use super::solve::{PlanCtx, Step};
use super::{Edge, Estimate, Kind, Outcome, Plan, Planner, Shape};

/// An edge with its inputs, which depend on whether there is a solvent.
#[derive(Clone, Copy)]
struct Way {
    edge: usize,
    inputs: &'static [Kind],
}

/// What can be made on the way from given kinds to targets.
struct Network {
    /// Inputs before outputs.
    kinds: Vec<Kind>,
    /// How each can be made.
    ways: Vec<Vec<Way>>,
    /// The last kind (by position) that can be made from each; for a target, one after all.
    last: Vec<usize>,
    /// The last kind that every plan makes from it, if any: every plan needs it until then.
    sure: Vec<Option<usize>>,
}

/// A value of a state: its shape (by position among those of its kind), and whether a step used it already.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Held {
    shape: usize,
    used: bool,
}

/// The values, by kind, that later steps can still use.
type State = Vec<Option<Held>>;

/// A way to have come to a state, with its cost.
struct Label {
    state: State,
    time_s: f64,
    memory_bytes: u64,
    disk_bytes: u64,
    /// Which of the forced edges it uses, a bit for each.
    forced: u128,
    /// The label before, and the estimate and variant of the step from there, unless that kind was left out.
    from: usize,
    step: Option<(usize, usize)>,
}

/// An edge estimated for some input shapes.
pub(super) struct Made {
    way: Way,
    pub(super) variants: Vec<(Estimate, Shape)>,
    sub: Vec<(Kind, Plan, usize)>,
    cores: usize,
    forced: u128,
}

/// The labels after a kind: for each state, those none of which is better than another in everything that counts.
struct Front {
    /// Whether memory and disk count.
    limited: bool,
    /// In the order they were found, so that the choice among equals does not change from run to run.
    labels: Vec<Vec<usize>>,
    index: HashMap<State, usize>,
}

impl Front {
    fn add(&mut self, all: &mut Vec<Label>, new: Label) {
        let covers = |a: &Label, b: &Label| {
            a.time_s <= b.time_s
                && b.forced & !a.forced == 0
                && (!self.limited || (a.memory_bytes <= b.memory_bytes && a.disk_bytes <= b.disk_bytes))
        };
        let next = self.labels.len();
        let at = *self.index.entry(new.state.clone()).or_insert(next);
        if at == next {
            self.labels.push(Vec::new());
        }
        let same = &mut self.labels[at];
        if !same.iter().any(|&l| covers(&all[l], &new)) {
            same.retain(|&l| !covers(&new, &all[l]));
            same.push(all.len());
            all.push(new);
        }
    }
}

impl Planner<'_> {
    fn network(&self, given: &[(Kind, Shape)], targets: &[Kind]) -> Network {
        let is_given = |k: Kind| given.iter().any(|g| g.0 == k);
        let mut kinds = Vec::new();
        for &t in targets {
            self.visit(t, &is_given, &mut Vec::new(), &mut kinds);
        }
        let n = kinds.len();
        // Without edges that need what cannot be made.
        let mut ways: Vec<Vec<Way>> = Vec::with_capacity(n);
        for &k in &kinds {
            let can = |i: &Kind| is_given(*i) || (0..ways.len()).any(|q| kinds[q] == *i && !ways[q].is_empty());
            let usable = self.ways(k).into_iter().filter(|w| w.inputs.iter().all(can)).collect();
            ways.push(usable);
        }
        let mut last: Vec<usize> = (0..n).collect();
        let mut sure = vec![None; n];
        for p in (0..n).rev() {
            for q in p + 1..n {
                let mut uses = ways[q].iter().map(|w| w.inputs.contains(&kinds[p]));
                if uses.clone().any(|u| u) {
                    last[p] = q;
                    if sure[q].is_some() && uses.all(|u| u) {
                        sure[p] = Some(q);
                    }
                }
            }
            if targets.contains(&kinds[p]) {
                (last[p], sure[p]) = (n, Some(n));
            }
        }
        Network { kinds, ways, last, sure }
    }

    /// The kinds the search goes through, in this order. The steps of its plans are in the same.
    #[cfg(test)]
    pub(super) fn order(&self, given: &[(Kind, Shape)], targets: &[Kind]) -> Vec<Kind> {
        self.network(given, targets).kinds
    }

    /// Append `kind` to `kinds`, after everything it can be made from.
    fn visit(&self, kind: Kind, is_given: &dyn Fn(Kind) -> bool, open: &mut Vec<Kind>, kinds: &mut Vec<Kind>) {
        if is_given(kind) || kinds.contains(&kind) {
            return;
        }
        assert!(!open.contains(&kind), "edges make {kind:?} from itself: {open:?}");
        open.push(kind);
        for way in self.ways(kind) {
            for &input in way.inputs {
                self.visit(input, is_given, open, kinds);
            }
        }
        open.pop();
        kinds.push(kind);
    }

    /// The edges to `kind` that may be used, in a solvent if there is one.
    fn ways(&self, kind: Kind) -> Vec<Way> {
        let solvated = self.in_solvent();
        let of = |(edge, e): (usize, &Box<dyn Edge>)| {
            let inputs = if solvated { e.inputs_in_solvent() } else { Some(e.inputs()) };
            if inputs.is_none() {
                let given = vec![vec!["given"]; e.inputs().len()];
                self.record((e.id(), e.inputs()), &given, Outcome::NotApplicable);
            }
            inputs.map(|inputs| Way { edge, inputs })
        };
        let functional = *self.functional.lock().unwrap();
        let edges = self.edges.iter().enumerate().filter(|(i, e)| e.output() == kind && self.allowed[*i]);
        edges.filter(|(_, e)| functional.is_none_or(|f| e.takes(f))).filter_map(of).collect()
    }

    /// Estimate an edge for inputs of these shapes, made by `via` (for each input, every edge that makes it so).
    pub(super) fn made(
        &self,
        edge: usize,
        inputs: &'static [Kind],
        shapes: &[&Shape],
        via: Vec<Vec<&'static str>>,
    ) -> Made {
        let e = &self.edges[edge];
        let mut ctx = PlanCtx::new(self, edge, inputs, via);
        let mut variants = e.variants(shapes, &mut ctx);
        variants.retain(|(_, out)| super::solve::consistent(shapes, out) && self.allows(out));
        let (via, sub, cores) = ctx.done();
        let once = |k: Kind| sub.iter().filter(|s| s.0 == k).count() == 1;
        assert!(sub.iter().all(|s| once(s.0)), "edge {}: two inner plans for one kind", e.id());
        if variants.is_empty() {
            self.record((e.id(), inputs), &via, Outcome::NotApplicable);
        }
        variants.retain(|(estimate, _)| {
            let outcome = if estimate.memory_bytes > self.memory_bytes {
                Outcome::OverMemory(*estimate)
            } else if estimate.disk_bytes > self.disk() {
                Outcome::OverDisk(*estimate)
            } else {
                Outcome::Estimated(*estimate)
            };
            let fits = matches!(outcome, Outcome::Estimated(_));
            self.record((e.id(), inputs), &via, outcome);
            fits
        });
        let inner: Vec<&str> = sub.iter().flat_map(|(_, p, _)| p.ids()).collect();
        let bit = |(i, f): (usize, &&'static str)| if *f == e.id() || inner.contains(f) { 1u128 << i } else { 0 };
        let forced = self.forced.iter().enumerate().map(bit).fold(0, |a, b| a | b);
        Made { way: Way { edge, inputs }, variants, sub, cores, forced }
    }

    /// The plan with the fewest unused forced edges, and among those with the least time. `given_bytes` are held all
    /// the time. If `limited`, only of plans that fit in memory and on the disk; else whether they do is not looked at.
    pub(super) fn search(
        &self,
        given: &[(Kind, Shape)],
        targets: &[Kind],
        given_bytes: u64,
        limited: bool,
    ) -> Option<Plan> {
        let Network { kinds, ways, last, sure } = self.network(given, targets);
        let n = kinds.len();
        let mut shapes: Vec<Vec<Shape>> = vec![Vec::new(); n];
        // The edges that make each of them.
        let mut makers: Vec<Vec<Vec<&'static str>>> = vec![Vec::new(); n];
        let mut made: Vec<Made> = Vec::new();
        let start = Label {
            state: vec![None; n],
            time_s: 0.0,
            memory_bytes: given_bytes,
            disk_bytes: 0,
            forced: 0,
            from: 0,
            step: None,
        };
        let mut all = vec![start];
        let mut now = vec![0];
        for p in 0..n {
            // By way and the shapes of its inputs (`None`: given).
            let mut known: HashMap<(usize, Vec<Option<usize>>), usize> = HashMap::new();
            let mut next = Front { limited, labels: Vec::new(), index: HashMap::new() };
            // Forget what nothing can use after this step; what nothing did use was made in vain.
            let forget = |mut state: State| {
                for q in (0..=p).filter(|&q| last[q] <= p) {
                    if state[q].take().is_some_and(|h| !h.used) {
                        return None;
                    }
                }
                Some(state)
            };
            for from in now {
                // A value is held up to its last use. Where that depends on the plan, it may have been the last one.
                let mut states = vec![all[from].state.clone()];
                for q in (0..p).filter(|&q| limited && sure[q].is_none_or(|s| s < p)) {
                    if all[from].state[q].is_some_and(|h| h.used) {
                        for mut without in states.clone() {
                            without[q] = None;
                            states.push(without);
                        }
                    }
                }
                for state in states {
                    let Label { time_s, memory_bytes, disk_bytes, forced, .. } = all[from];
                    if sure[p].is_none()
                        && let Some(state) = forget(state.clone())
                    {
                        next.add(&mut all, Label { state, time_s, memory_bytes, disk_bytes, forced, from, step: None });
                    }
                    let held = |bytes: fn(&Shape) -> u64| -> u64 {
                        (0..p).filter_map(|q| state[q].map(|h| bytes(&shapes[q][h.shape]))).sum()
                    };
                    let (held_memory, held_disk) = (given_bytes + held(Shape::bytes), held(Shape::disk_bytes));
                    for (w, way) in ways[p].iter().enumerate() {
                        let at: Vec<Option<usize>> =
                            way.inputs.iter().map(|k| kinds.iter().position(|x| x == k)).collect();
                        if at.iter().any(|q| q.is_some_and(|q| state[q].is_none())) {
                            continue;
                        }
                        let from_shapes: Vec<_> =
                            at.iter().map(|q| q.and_then(|q| state[q]).map(|h| h.shape)).collect();
                        let m = *known.entry((w, from_shapes)).or_insert_with_key(|(_, of)| {
                            let (mut inputs, mut via) = (Vec::new(), Vec::new());
                            for ((k, q), s) in way.inputs.iter().zip(&at).zip(of) {
                                match (q, s) {
                                    (Some(q), Some(s)) => {
                                        inputs.push(&shapes[*q][*s]);
                                        via.push(makers[*q][*s].clone());
                                    }
                                    _ => {
                                        inputs.push(&given.iter().find(|g| g.0 == *k).expect("a given kind").1);
                                        via.push(super::solve::outer_producers(*k));
                                    }
                                }
                            }
                            made.push(self.made(way.edge, way.inputs, &inputs, via));
                            made.len() - 1
                        });
                        let mut used = state.clone();
                        for q in at.into_iter().flatten() {
                            used[q].as_mut().expect("an input").used = true;
                        }
                        for (v, (cost, shape)) in made[m].variants.iter().enumerate() {
                            let memory_bytes = memory_bytes.max(held_memory + cost.memory_bytes);
                            let disk_bytes = disk_bytes.max(held_disk + cost.disk_bytes);
                            if limited && (memory_bytes > self.memory_bytes || disk_bytes > self.disk()) {
                                continue;
                            }
                            let shape = shapes[p].iter().position(|s| s == shape).unwrap_or_else(|| {
                                shapes[p].push(shape.clone());
                                makers[p].push(Vec::new());
                                shapes[p].len() - 1
                            });
                            let id = self.edges[way.edge].id();
                            if !makers[p][shape].contains(&id) {
                                makers[p][shape].push(id);
                            }
                            let mut state = used.clone();
                            state[p] = Some(Held { shape, used: last[p] == n });
                            let Some(state) = forget(state) else { continue };
                            let (time_s, forced) = (time_s + cost.time_s, forced | made[m].forced);
                            let step = Some((m, v));
                            next.add(&mut all, Label { state, time_s, memory_bytes, disk_bytes, forced, from, step });
                        }
                    }
                }
            }
            now = next.labels.concat();
        }
        let rank = |l: usize| (self.forced.len() - all[l].forced.count_ones() as usize, all[l].time_s);
        let mut at = now.into_iter().min_by(|&a, &b| rank(a).partial_cmp(&rank(b)).unwrap())?;
        let mut steps = Vec::new();
        while at != 0 {
            if let Some((m, v)) = all[at].step {
                let Made { way: Way { edge, inputs }, variants, sub, cores, .. } = &made[m];
                let (estimate, shape) = variants[v].clone();
                let e = &self.edges[*edge];
                let (kind, id, sub) = (e.output(), e.id(), sub.clone());
                steps.push(Step { kind, id, edge: *edge, inputs, estimate, shape, cores: *cores, sub });
            }
            at = all[at].from;
        }
        steps.reverse();
        Some(Plan { targets: targets.to_vec(), steps, given_bytes })
    }
}
