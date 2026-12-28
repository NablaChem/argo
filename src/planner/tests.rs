//! Planner behaviour pinned by tests (see docs/specs.md, rule 15).
//!
//! Toy edges have fixed costs and return a 1×1 matrix holding their tag, so tests can see which
//! edge actually ran.

use faer::Mat;

use super::graph;
use super::*;

const DIRECT: &[Kind] = &[Kind::Molecule];
const VIA_S: &[Kind] = &[Kind::Overlap];
const LOOP_IN: &[Kind] = &[Kind::Overlap, Kind::Hcore];
const JK_IN: &[Kind] = &[Kind::Eri, Kind::Density];
const ORTH_IN: &[Kind] = &[Kind::Overlap, Kind::Hcore];

struct Toy {
    id: &'static str,
    inputs: &'static [Kind],
    output: Kind,
    time_s: f64,
    tag: f64,
}

impl Edge for Toy {
    fn id(&self) -> &'static str {
        self.id
    }
    fn inputs(&self) -> &'static [Kind] {
        self.inputs
    }
    fn output(&self) -> Kind {
        self.output
    }
    fn estimate(&self, _: &[&Shape], _: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        Some((Estimate { disk_bytes: 0, time_s: self.time_s, memory_bytes: 0 }, Shape::Mat { n: 1 }))
    }
    fn run(&self, _: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
        Ok(Value::Mat(Mat::from_fn(1, 1, |_, _| self.tag)))
    }
}

/// Composite edge: an inner J/K plan repeated 10 times. Returns the value of its inner plan.
struct Loop;

impl Edge for Loop {
    fn id(&self) -> &'static str {
        "loop"
    }
    fn inputs(&self) -> &'static [Kind] {
        LOOP_IN
    }
    fn output(&self) -> Kind {
        Kind::Scf
    }
    fn inner(&self) -> &'static [Kind] {
        &[Kind::Jk]
    }
    fn estimate(&self, _: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let given = [(Kind::Eri, Shape::Mat { n: 1 }), (Kind::Density, Shape::Mat { n: 1 })];
        let inner = ctx.subplan(Kind::Jk, &given, 10)?;
        Some((inner, Shape::Mat { n: 1 }))
    }
    fn run(&self, _: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let (eri, d) = (Value::Mat(Mat::zeros(1, 1)), Value::Mat(Mat::zeros(1, 1)));
        ctx.run_sub(Kind::Jk, &[(Kind::Eri, &eri), (Kind::Density, &d)])
    }
}

fn toy(id: &'static str, inputs: &'static [Kind], output: Kind, time_s: f64, tag: f64) -> Box<dyn Edge> {
    Box::new(Toy { id, inputs, output, time_s, tag })
}

/// Overlap ← s (1). Hcore ← h.fast (2) or h.slow (5) from Overlap, or h.direct (9) from Molecule.
/// Orthogonalizer ← x (1) from Overlap and Hcore. Scf ← loop, with Jk ← jk.fast (1) or jk.slow (3).
fn graph() -> Vec<Box<dyn Edge>> {
    vec![
        toy("s", DIRECT, Kind::Overlap, 1.0, 0.0),
        toy("h.slow", VIA_S, Kind::Hcore, 5.0, 0.0),
        toy("h.fast", VIA_S, Kind::Hcore, 2.0, 0.0),
        toy("h.direct", DIRECT, Kind::Hcore, 9.0, 0.0),
        toy("x", ORTH_IN, Kind::Orthogonalizer, 1.0, 0.0),
        toy("jk.fast", JK_IN, Kind::Jk, 1.0, 1.0),
        toy("jk.slow", JK_IN, Kind::Jk, 3.0, 2.0),
        Box::new(Loop),
    ]
}

fn molecule() -> Vec<(Kind, Shape)> {
    vec![(
        Kind::Molecule,
        Shape::Molecule {
            natm: 1,
            nelec: 2,
            multiplicity: 1,
            reference: crate::input::Reference::Restricted,
            charges: vec![2],
            atoms: vec![[0.0; 3]],
        },
    )]
}

fn steer(force: &[&str], forbid: &[&str]) -> Steering {
    Steering {
        force: force.iter().map(|s| s.to_string()).collect(),
        forbid: forbid.iter().map(|s| s.to_string()).collect(),
    }
}

fn plan(target: Kind, steering: &Steering) -> Result<Plan, NoPlan> {
    let edges = graph();
    let p = Planner::new(&edges, Accuracy::Chemical, u64::MAX, steering).unwrap();
    p.solve(&molecule(), &[target])
}

#[test]
fn picks_the_cheapest_plan() {
    let p = plan(Kind::Orthogonalizer, &Steering::default()).unwrap();
    assert_eq!(p.ids(), ["s", "h.fast", "x"]);
}

#[test]
fn shared_inputs_are_computed_and_counted_once() {
    // Overlap feeds both h.fast and x.
    let p = plan(Kind::Orthogonalizer, &Steering::default()).unwrap();
    assert_eq!(p.ids().iter().filter(|&&id| id == "s").count(), 1);
    assert_eq!(p.cost().time_s, 4.0);
}

#[test]
fn several_targets_share_their_inputs() {
    let edges = graph();
    let p = Planner::new(&edges, Accuracy::Chemical, u64::MAX, &Steering::default()).unwrap();
    let plan = p.solve(&molecule(), &[Kind::Orthogonalizer, Kind::Hcore]).unwrap();
    assert_eq!(plan.ids(), ["s", "h.fast", "x"]);
    assert_eq!(plan.targets, [Kind::Orthogonalizer, Kind::Hcore]);
}

#[test]
fn forced_edge_replaces_cheaper_edge_connecting_the_same_nodes() {
    let p = plan(Kind::Orthogonalizer, &steer(&["h.slow"], &[])).unwrap();
    assert_eq!(p.ids(), ["s", "h.slow", "x"]);
}

#[test]
fn forced_edge_must_be_used_even_when_it_connects_different_nodes() {
    // h.direct produces Hcore from Molecule; h.fast is not displaced, but h.direct must be used.
    let p = plan(Kind::Orthogonalizer, &steer(&["h.direct"], &[])).unwrap();
    assert!(p.ids().contains(&"h.direct"));
    assert!(!p.ids().contains(&"h.fast"));
}

#[test]
fn edges_connecting_other_nodes_stay_available() {
    // Forcing h.slow removes h.fast (same nodes) but not h.direct (from Molecule, not Overlap).
    let edges = graph();
    let p = Planner::new(&edges, Accuracy::Chemical, u64::MAX, &steer(&["h.slow"], &[])).unwrap();
    assert!(p.allowed[edges.iter().position(|e| e.id() == "h.direct").unwrap()]);
    assert!(!p.allowed[edges.iter().position(|e| e.id() == "h.fast").unwrap()]);
}

#[test]
fn forced_edge_that_cannot_be_used_is_an_error() {
    // Orthogonalizer does not need Jk, so jk.slow cannot be part of the plan.
    let e = plan(Kind::Orthogonalizer, &steer(&["jk.slow"], &[])).unwrap_err();
    assert!(e.to_string().contains("jk.slow"), "{e}");
}

#[test]
fn forcing_reaches_into_inner_plans_and_execution() {
    let free = plan(Kind::Scf, &Steering::default()).unwrap();
    assert_eq!(free.ids(), ["s", "h.fast", "loop", "jk.fast"]);
    assert_eq!(free.cost().time_s, 1.0 + 2.0 + 10.0 * 1.0);

    let steering = steer(&["jk.slow"], &[]);
    let edges = graph();
    let planner = Planner::new(&edges, Accuracy::Chemical, u64::MAX, &steering).unwrap();
    let forced = planner.solve(&molecule(), &[Kind::Scf]).unwrap();
    assert_eq!(forced.ids(), ["s", "h.fast", "loop", "jk.slow"]);
    assert_eq!(forced.cost().time_s, 1.0 + 2.0 + 10.0 * 3.0);

    // The forced edge is the one that runs.
    let mol =
        crate::input::Molecule::new(vec!["H".into(), "H".into()], vec![[0.0; 3], [0.0, 0.0, 1.4]], 0, 1, "x".into())
            .unwrap();
    let out = planner.execute(&forced, vec![(Kind::Molecule, Value::Molecule(mol))]).unwrap();
    assert_eq!(out[0].1.mat()[(0, 0)], 2.0);
}

#[test]
fn forbidden_edges_are_never_used() {
    let p = plan(Kind::Orthogonalizer, &steer(&[], &["h.fast"])).unwrap();
    assert_eq!(p.ids(), ["s", "h.slow", "x"]);
    // Without s there is no Overlap: Hcore must come from h.direct, Orthogonalizer is impossible.
    assert_eq!(plan(Kind::Hcore, &steer(&[], &["s"])).unwrap().ids(), ["h.direct"]);
    assert!(plan(Kind::Orthogonalizer, &steer(&[], &["s"])).is_err());
    assert!(plan(Kind::Hcore, &steer(&[], &["s", "h.direct"])).is_err());
}

#[test]
fn unknown_edge_ids_are_rejected() {
    let edges = graph();
    assert!(Planner::new(&edges, Accuracy::Chemical, u64::MAX, &steer(&["nope"], &[])).is_err());
    assert!(Planner::new(&edges, Accuracy::Chemical, u64::MAX, &steer(&[], &["nope"])).is_err());
}

#[test]
fn plans_that_exceed_memory_are_rejected() {
    struct Big;
    impl Edge for Big {
        fn id(&self) -> &'static str {
            "big"
        }
        fn inputs(&self) -> &'static [Kind] {
            DIRECT
        }
        fn output(&self) -> Kind {
            Kind::Overlap
        }
        fn estimate(&self, _: &[&Shape], _: &mut PlanCtx) -> Option<(Estimate, Shape)> {
            Some((Estimate { disk_bytes: 0, time_s: 0.1, memory_bytes: 1000 }, Shape::Mat { n: 1 }))
        }
        fn run(&self, _: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
            unreachable!()
        }
    }
    let mut edges = graph();
    edges.push(Box::new(Big));
    let roomy = Planner::new(&edges, Accuracy::Chemical, 10_000, &Steering::default()).unwrap();
    assert_eq!(roomy.solve(&molecule(), &[Kind::Overlap]).unwrap().ids(), ["big"]);
    let tight = Planner::new(&edges, Accuracy::Chemical, 100, &Steering::default()).unwrap();
    assert_eq!(tight.solve(&molecule(), &[Kind::Overlap]).unwrap().ids(), ["s"]);
}

/// An edge with a given peak memory whose output is an n × n matrix.
struct Sized {
    id: &'static str,
    inputs: &'static [Kind],
    output: Kind,
    memory_bytes: u64,
    n: usize,
}

impl Edge for Sized {
    fn id(&self) -> &'static str {
        self.id
    }
    fn inputs(&self) -> &'static [Kind] {
        self.inputs
    }
    fn output(&self) -> Kind {
        self.output
    }
    fn estimate(&self, _: &[&Shape], _: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        Some((Estimate { disk_bytes: 0, time_s: 1.0, memory_bytes: self.memory_bytes }, Shape::Mat { n: self.n }))
    }
    fn run(&self, _: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
        Ok(Value::Mat(Mat::zeros(self.n, self.n)))
    }
}

const HCORE: &[Kind] = &[Kind::Hcore];

/// Overlap (a 10 × 10 matrix, 800 bytes) ← s.big; Hcore ← h.mem (1000 bytes) from Overlap;
/// Orthogonalizer ← x.both (1000 bytes) from Overlap and Hcore, or x.h (1000 bytes) from Hcore.
fn kept_values_graph(x: &'static str) -> Vec<Box<dyn Edge>> {
    let sized = |id, inputs, output, memory_bytes, n| -> Box<dyn Edge> {
        Box::new(Sized { id, inputs, output, memory_bytes, n })
    };
    vec![
        sized("s.big", DIRECT, Kind::Overlap, 800, 10),
        sized("h.mem", VIA_S, Kind::Hcore, 1000, 1),
        if x == "x.both" {
            sized("x.both", ORTH_IN, Kind::Orthogonalizer, 1000, 1)
        } else {
            sized("x.h", HCORE, Kind::Orthogonalizer, 1000, 1)
        },
    ]
}

#[test]
fn outputs_kept_for_later_steps_count_towards_the_plan_memory() {
    let given = molecule()[0].1.bytes();
    let edges = kept_values_graph("x.both");
    let p = Planner::new(&edges, Accuracy::Chemical, u64::MAX, &Steering::default()).unwrap();
    // Overlap is kept while h.mem and x.both run (x.both also holds Hcore).
    let plan = p.solve(&molecule(), &[Kind::Orthogonalizer]).unwrap();
    assert_eq!(plan.cost().memory_bytes, given + 800 + 8 + 1000);
    // A budget for the largest single step only is not enough.
    let tight = Planner::new(&edges, Accuracy::Chemical, given + 1500, &Steering::default()).unwrap();
    let err = tight.solve(&molecule(), &[Kind::Orthogonalizer]).unwrap_err().to_string();
    assert!(err.contains("the plan with the least memory needs"), "{err}");
}

#[test]
fn outputs_no_later_step_needs_are_dropped() {
    let given = molecule()[0].1.bytes();
    let edges = kept_values_graph("x.h");
    let p = Planner::new(&edges, Accuracy::Chemical, u64::MAX, &Steering::default()).unwrap();
    // Overlap is needed by h.mem, not by x.h: the peak is while h.mem runs.
    let plan = p.solve(&molecule(), &[Kind::Orthogonalizer]).unwrap();
    assert_eq!(plan.cost().memory_bytes, given + 800 + 1000);
    // Targets are kept to the end.
    let plan = p.solve(&molecule(), &[Kind::Orthogonalizer, Kind::Overlap]).unwrap();
    assert_eq!(plan.cost().memory_bytes, given + 800 + 8 + 1000);
    let mol = crate::input::Molecule::new(vec!["H".into()], vec![[0.0; 3]], 0, 2, "x".into()).unwrap();
    let out = p.execute(&plan, vec![(Kind::Molecule, Value::Molecule(mol))]);
    assert_eq!(out.unwrap().iter().map(|(k, _)| *k).collect::<Vec<_>>(), [Kind::Orthogonalizer, Kind::Overlap]);
}

#[test]
fn plans_that_exceed_the_disk_space_are_rejected() {
    struct Spill;
    impl Edge for Spill {
        fn id(&self) -> &'static str {
            "spill"
        }
        fn inputs(&self) -> &'static [Kind] {
            DIRECT
        }
        fn output(&self) -> Kind {
            Kind::Overlap
        }
        fn estimate(&self, _: &[&Shape], _: &mut PlanCtx) -> Option<(Estimate, Shape)> {
            Some((Estimate { time_s: 0.1, memory_bytes: 0, disk_bytes: 1000 }, Shape::Mat { n: 1 }))
        }
        fn run(&self, _: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
            unreachable!()
        }
    }
    let mut edges = graph();
    edges.push(Box::new(Spill));
    // The disk only when no plan does without it, though spilling is faster here.
    let p =
        |disk, forbid| Planner::new(&edges, Accuracy::Chemical, u64::MAX, &steer(&[], forbid)).unwrap().with_disk(disk);
    assert_eq!(p(1000, &[]).solve(&molecule(), &[Kind::Overlap]).unwrap().ids(), ["s"]);
    let plan = p(1000, &["s"]).solve(&molecule(), &[Kind::Overlap]).unwrap();
    assert_eq!(plan.ids(), ["spill"]);
    assert_eq!(plan.cost().disk_bytes, 1000);
    assert!(p(999, &["s"]).solve(&molecule(), &[Kind::Overlap]).is_err());
    assert!(p(0, &["s"]).solve(&molecule(), &[Kind::Overlap]).is_err());
}

/// Two ways to the overlap: fast with 1000 bytes (a 2 × 2 output) or slow with none (1 × 1).
struct TwoWays;

impl Edge for TwoWays {
    fn id(&self) -> &'static str {
        "two.ways"
    }
    fn inputs(&self) -> &'static [Kind] {
        DIRECT
    }
    fn output(&self) -> Kind {
        Kind::Overlap
    }
    fn estimate(&self, i: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        self.variants(i, ctx).into_iter().next()
    }
    fn variants(&self, _: &[&Shape], _: &mut PlanCtx) -> Vec<(Estimate, Shape)> {
        vec![
            (Estimate { time_s: 0.5, memory_bytes: 1000, disk_bytes: 0 }, Shape::Mat { n: 2 }),
            (Estimate { time_s: 0.9, memory_bytes: 0, disk_bytes: 0 }, Shape::Mat { n: 1 }),
        ]
    }
    fn run(&self, _: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let Shape::Mat { n } = ctx.shape() else { unreachable!() };
        Ok(Value::Mat(Mat::zeros(*n, *n)))
    }
}

#[test]
fn the_planner_picks_among_the_variants_of_an_edge_and_the_edge_runs_the_chosen_one() {
    let edges: Vec<Box<dyn Edge>> = vec![Box::new(TwoWays)];
    let mol = || crate::input::Molecule::new(vec!["H".into()], vec![[0.0; 3]], 0, 2, "x".into()).unwrap();
    for (memory, n) in [(u64::MAX, 2), (900, 1)] {
        let p = Planner::new(&edges, Accuracy::Chemical, memory, &Steering::default()).unwrap();
        let plan = p.solve(&molecule(), &[Kind::Overlap]).unwrap();
        let out = p.execute(&plan, vec![(Kind::Molecule, Value::Molecule(mol()))]).unwrap();
        assert_eq!(out[0].1.mat().nrows(), n, "memory {memory}");
    }
}

#[test]
fn accuracy_levels_are_named_by_intent_and_ordered() {
    let g = |a: Accuracy| a.scf_gradient();
    assert!(g(Accuracy::Spectroscopic) < g(Accuracy::Chemical));
    assert!(g(Accuracy::Chemical) < g(Accuracy::Screening));
}

/// Declines every input: shows up in the estimated graph as not applicable.
struct Never;

impl Edge for Never {
    fn id(&self) -> &'static str {
        "never"
    }
    fn inputs(&self) -> &'static [Kind] {
        DIRECT
    }
    fn output(&self) -> Kind {
        Kind::Hcore
    }
    fn estimate(&self, _: &[&Shape], _: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        None
    }
    fn run(&self, _: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
        unreachable!()
    }
}

/// Needs more memory than the tests allow: shows up as exceeding memory.
struct Huge;

impl Edge for Huge {
    fn id(&self) -> &'static str {
        "huge"
    }
    fn inputs(&self) -> &'static [Kind] {
        DIRECT
    }
    fn output(&self) -> Kind {
        Kind::Hcore
    }
    fn estimate(&self, _: &[&Shape], _: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        Some((Estimate { disk_bytes: 0, time_s: 0.0, memory_bytes: 1 << 40 }, Shape::Mat { n: 1 }))
    }
    fn run(&self, _: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
        unreachable!()
    }
}

fn graph_with_rejects() -> Vec<Box<dyn Edge>> {
    let mut edges = graph();
    edges.push(Box::new(Never));
    edges.push(Box::new(Huge));
    edges
}

/// The node line of `id` in Graphviz text.
fn node<'a>(dot: &'a str, id: &str) -> &'a str {
    let head = format!("\"{id}\" [");
    dot.lines().find(|l| l.trim_start().starts_with(&head)).unwrap_or_else(|| panic!("no node {id} in\n{dot}"))
}

#[test]
fn tracing_does_not_change_the_plan() {
    let edges = graph_with_rejects();
    let p = Planner::new(&edges, Accuracy::Chemical, 1 << 30, &Steering::default()).unwrap();
    let plain = p.solve(&molecule(), &[Kind::Scf]).unwrap();
    let (traced, trace) = p.solve_traced(&molecule(), &[Kind::Scf]);
    assert_eq!(plain.ids(), traced.unwrap().ids());
    assert!(!trace.is_empty());
    // Tracing is switched off again afterwards.
    assert!(p.trace.lock().unwrap().is_none());
}

#[test]
fn every_estimate_is_traced_with_its_outcome_and_place() {
    let edges = graph_with_rejects();
    let p = Planner::new(&edges, Accuracy::Chemical, 1 << 30, &Steering::default()).unwrap();
    let (_, trace) = p.solve_traced(&molecule(), &[Kind::Scf, Kind::Orthogonalizer]);
    let find = |id: &str| trace.iter().filter(|t| t.edge == id).collect::<Vec<_>>();
    assert_eq!(find("never")[0].outcome, Outcome::NotApplicable);
    assert!(matches!(find("huge")[0].outcome, Outcome::OverMemory(e) if e.memory_bytes == 1 << 40));
    // h.fast is estimated once per producer of its input; s is the only one.
    assert_eq!(find("h.fast").len(), 1);
    assert_eq!(find("h.fast")[0].via, ["s"]);
    assert_eq!(find("s")[0].via, ["given"]);
    // x is estimated for every producer of Hcore that fits.
    let mut x_via: Vec<_> = find("x").iter().map(|t| t.via[1]).collect();
    x_via.sort();
    assert_eq!(x_via, ["h.direct", "h.fast", "h.slow"]);
    // Inner estimates are placed inside their composite, outer ones are not.
    assert!(find("jk.fast").iter().all(|t| t.inside == Some("loop")));
    assert!(find("loop").iter().all(|t| t.inside.is_none()));
    // Identical estimates are recorded once.
    for (i, a) in trace.iter().enumerate() {
        assert!(!trace[..i].contains(a), "{a:?} recorded twice");
    }
}

#[test]
#[should_panic(expected = "undeclared inner kind")]
fn composite_edges_must_declare_their_inner_kinds() {
    struct Sneaky;
    impl Edge for Sneaky {
        fn id(&self) -> &'static str {
            "sneaky"
        }
        fn inputs(&self) -> &'static [Kind] {
            DIRECT
        }
        fn output(&self) -> Kind {
            Kind::Scf
        }
        fn estimate(&self, _: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
            ctx.subplan(Kind::Jk, &[], 1).map(|e| (e, Shape::Mat { n: 1 }))
        }
        fn run(&self, _: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
            unreachable!()
        }
    }
    let edges: Vec<Box<dyn Edge>> = vec![Box::new(Sneaky)];
    let p = Planner::new(&edges, Accuracy::Chemical, u64::MAX, &Steering::default()).unwrap();
    let _ = p.solve(&molecule(), &[Kind::Scf]);
}

#[test]
fn network_shows_every_edge_and_kind_with_inputs_marked() {
    let edges = graph_with_rejects();
    let dot = graph::network(&[("hf", graph_with_rejects())]);
    assert!(dot.starts_with("digraph argo {") && dot.trim_end().ends_with('}'));
    for e in &edges {
        node(&dot, e.id());
        for k in e.inputs() {
            assert!(dot.contains(&format!("\"{k:?}\" -> \"{}\";", e.id())), "{k:?} -> {}", e.id());
        }
        assert!(dot.contains(&format!("\"{}\" -> \"{:?}\";", e.id(), e.output())));
    }
    // Molecule is only consumed, so it is an input; Overlap is produced.
    assert!(node(&dot, "Molecule").contains("#c6d9f1"));
    assert!(node(&dot, "Overlap").contains("#e8eef7"));
    // The loop's inner sub-problem is a dashed arrow from the inner kind.
    assert!(dot.contains(r#""Jk" -> "loop" [style=dashed, label="inner"];"#));
    // No estimate was made: no costs appear.
    assert!(!dot.contains(" s\\n") && !dot.contains("µs"));
}

#[test]
fn estimated_graph_shows_costs_rejections_and_the_chosen_plan() {
    let edges = graph_with_rejects();
    let p = Planner::new(&edges, Accuracy::Chemical, 1 << 30, &Steering::default()).unwrap();
    let (dot, plan) = graph::estimated(&p, &molecule(), &[Kind::Scf]);
    let plan = plan.unwrap();
    assert!(dot.starts_with("digraph argo {") && dot.trim_end().ends_with('}'));
    assert_eq!(dot.matches('{').count(), dot.matches('}').count());
    // Every chosen step is bold, at its place; the alternatives are not.
    assert_eq!(plan.ids(), ["s", "h.fast", "loop", "jk.fast"]);
    for id in ["s", "h.fast", "loop"] {
        assert!(node(&dot, id).contains("bold"), "{id}");
    }
    assert!(node(&dot, "loop/jk.fast").contains("bold"));
    assert!(!node(&dot, "loop/jk.slow").contains("bold"));
    assert!(!node(&dot, "h.slow").contains("bold"));
    // Costs and reasons for rejection are in the labels.
    assert!(node(&dot, "h.fast").contains("2.0 s · 0 kB"));
    assert!(node(&dot, "never").contains("not applicable"));
    assert!(node(&dot, "huge").contains("exceeds memory (1099.5 GB)"));
    assert!(node(&dot, "huge").contains("dashed"));
    // The inner sub-problem is a cluster that feeds its composite.
    assert!(dot.contains("subgraph \"cluster_loop\""));
    assert!(dot.contains(r#""loop/Jk" -> "loop" [style=dashed, label="inner"];"#));
    // The title carries the total of the chosen plan.
    assert!(dot.contains(&graph::time(plan.cost().time_s)));
}

#[test]
fn estimated_graph_names_only_the_producers_that_decide_the_cost() {
    let edges = graph();
    let p = Planner::new(&edges, Accuracy::Chemical, u64::MAX, &Steering::default()).unwrap();
    let (dot, _) = graph::estimated(&p, &molecule(), &[Kind::Orthogonalizer]);
    // x costs the same whichever Hcore producer feeds it: one line, no "via".
    let x = node(&dot, "x");
    assert!(x.contains(r#"label="x\n1.0 s · 0 kB""#), "{x}");
}

#[test]
fn estimated_graph_is_drawn_even_without_a_plan() {
    let edges = graph();
    let p = Planner::new(&edges, Accuracy::Chemical, u64::MAX, &steer(&["jk.slow"], &[])).unwrap();
    let (dot, plan) = graph::estimated(&p, &molecule(), &[Kind::Orthogonalizer]);
    assert!(plan.is_err());
    assert!(dot.contains("forced edges cannot be used: jk.slow"));
    assert!(!dot.contains("bold"));
}

#[test]
fn quantities_are_printed_in_readable_units() {
    assert_eq!(graph::time(2.5e-5), "25 µs");
    assert_eq!(graph::time(0.25), "250 ms");
    assert_eq!(graph::time(12.34), "12.3 s");
    assert_eq!(graph::memory(72_000), "72 kB");
    assert_eq!(graph::memory(83_000_000), "83 MB");
    assert_eq!(graph::memory(11_260_000_000), "11.3 GB");
}

/// Planning takes less than 0.1 s from the input file to the plan, also for a large molecule, for every
/// property (a Hessian considers the disk, too) and accuracy level (issue #28), and with a functional.
#[test]
fn planning_takes_less_than_a_tenth_of_a_second() {
    let case = |name: &str| std::fs::read_to_string(format!("tests/perf/{name}/argo.toml")).unwrap();
    for (name, properties) in [
        ("water/water-cc-pvtz-energy", &["energy", "forces", "hessian", "ks"][..]),
        ("peptides/gly16-cc-pvdz-energy", &["energy", "forces", "hessian", "ks"]),
        ("orca-large/vancomycin-def2-tzvpp-energy", &["energy", "forces", "hessian", "ks"]),
    ] {
        let input = case(name);
        for property in properties {
            for accuracy in [Accuracy::Spectroscopic, Accuracy::Chemical, Accuracy::Screening] {
                let input = match *property {
                    "ks" => {
                        let of_hf = input.lines().filter(|l| l.starts_with("method"));
                        input.replacen(of_hf.last().unwrap(), "method = \"ks\"\nfunctional = \"pbe\"", 1)
                    }
                    _ => input.replace("energy = true", &format!("{property} = true")),
                };
                let edges = crate::edges(crate::input::parse(&input).unwrap().theory());
                let mut best = [f64::INFINITY; 3];
                // Other tests run at the same time: the best of a few.
                for _ in 0..10 {
                    let start = std::time::Instant::now();
                    let mut request = crate::input::parse(&input).unwrap();
                    request.accuracy = accuracy;
                    let given = request.given().unwrap();
                    let read = start.elapsed().as_secs_f64();
                    let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
                    let shaped = start.elapsed().as_secs_f64();
                    let planner = Planner::new(&edges, accuracy, 47 << 30, &request.steering).unwrap();
                    let planner = planner.with_disk(100 << 30).with_cores(8);
                    // Without a plan (a Hessian that does not fit) the refusal must be as quick.
                    let _ = planner.solve(&shapes, &request.targets());
                    let all = start.elapsed().as_secs_f64();
                    if all < best[2] {
                        best = [read, shaped, all];
                    }
                    if all < 0.1 {
                        break;
                    }
                }
                println!("{name} {property} {accuracy:?}: basis, shapes, plan after {best:.3?} s");
                assert!(best[2] < 0.1, "{name} {property} {accuracy:?}: {best:.3?} s");
            }
        }
    }
}

/// Planning everything at once takes less than 0.1 s as well, also in a solvent (issue #56).
#[test]
fn planning_all_properties_at_once_takes_less_than_a_tenth_of_a_second() {
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    let everything = "forces = true\nhessian = true\npolarizability = true\nhyperpolarizability = true\n\
                      raman_spectrum = true\noptical_rotation = true\nnmr = true\n\n\
                      [excited_states]\nmethod = \"tdhf\"\ncount = 3\n";
    for name in ["water/water-cc-pvtz-energy", "peptides/gly4-cc-pvdz-energy"] {
        let input = std::fs::read_to_string(format!("tests/perf/{name}/argo.toml")).unwrap();
        let input = input.replace("energy = true\n", everything);
        for solvent in ["", "\n[environment]\nsolvent = \"water\"\n"] {
            let request = crate::input::parse(&format!("{input}{solvent}")).unwrap();
            let shapes: Vec<_> = request.given().unwrap().iter().map(|(k, v)| (*k, v.shape())).collect();
            let mut best = f64::INFINITY;
            // Other tests run at the same time: the best of a few.
            for _ in 0..10 {
                let planner =
                    Planner::new(&edges, request.accuracy, 47 << 30, &request.steering).unwrap().with_cores(8);
                let start = std::time::Instant::now();
                planner.solve(&shapes, &request.targets()).unwrap();
                best = best.min(start.elapsed().as_secs_f64());
                if best < 0.1 {
                    break;
                }
            }
            println!("{name}{}: plan after {best:.4} s", solvent.replace('\n', " "));
            assert!(best < 0.1, "{name} {solvent}: {best:.3} s");
        }
    }
}

/// An edge of a random network: its cost and output follow from its inputs' shapes in an arbitrary, but fixed way.
struct Random {
    id: &'static str,
    inputs: &'static [Kind],
    output: Kind,
    seed: u64,
}

/// A number below `n` that looks random (splitmix64).
fn draw(seed: u64, n: u64) -> u64 {
    let z = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(0x9e37_79b9_7f4a_7c15);
    let z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (z ^ (z >> 31)) % n
}

impl Edge for Random {
    fn id(&self) -> &'static str {
        self.id
    }
    fn inputs(&self) -> &'static [Kind] {
        self.inputs
    }
    fn output(&self) -> Kind {
        self.output
    }
    fn estimate(&self, i: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        self.variants(i, ctx).into_iter().next()
    }
    fn variants(&self, inputs: &[&Shape], _: &mut PlanCtx) -> Vec<(Estimate, Shape)> {
        let sizes = inputs.iter().fold(0, |sum, s| 5 * sum + s.bytes() / 24);
        let seed = self.seed + 1000 * sizes;
        // Its inputs' energy model, else one of its own; the planner has to refuse inputs of two.
        let own = [Model::HF_EXACT, Model::HF_FITTED][draw(self.seed, 2) as usize];
        let model = inputs.iter().find_map(|s| s.model()).unwrap_or(own);
        (0..draw(seed, 3))
            .map(|v| {
                let of = |what: u64, n: u64| draw(seed + 10 * v + what + 1, n);
                // (Whole seconds: sums do not depend on their order.)
                let cost = Estimate { time_s: of(0, 20) as f64, memory_bytes: of(1, 120), disk_bytes: of(2, 60) };
                (cost, Shape::Gradient { natm: 1 + of(3, 3) as usize, model })
            })
            .collect()
    }
    fn run(&self, _: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
        unreachable!()
    }
}

const RANDOM_KINDS: [Kind; 7] =
    [Kind::Overlap, Kind::Hcore, Kind::Eri, Kind::Density, Kind::Scf, Kind::Gradient, Kind::Hessian];

fn random_network(seed: u64) -> Vec<Box<dyn Edge>> {
    let mut edges: Vec<Box<dyn Edge>> = Vec::new();
    for (k, &output) in RANDOM_KINDS.iter().enumerate() {
        for e in 0..1 + draw(seed + k as u64, 3) {
            let seed = 1_000_000 * seed + 1000 * k as u64 + 100 * e;
            let mut inputs: Vec<Kind> =
                (0..k).filter(|&i| draw(seed + i as u64, 5) < 2).map(|i| RANDOM_KINDS[i]).collect();
            if inputs.is_empty() {
                inputs.push(Kind::Molecule);
            }
            let id: &'static str = Box::leak(format!("{output:?}.{e}").into_boxed_str());
            edges.push(Box::new(Random { id, inputs: Box::leak(inputs.into_boxed_slice()), output, seed }));
        }
    }
    edges
}

/// Every plan there is, by trying every edge for every kind that is missing: what the planner's search has to agree
/// with.
fn every_plan(p: &Planner, given: &[(Kind, Shape)], targets: &[Kind]) -> Vec<Plan> {
    fn expand(p: &Planner, given: &[(Kind, Shape)], kind: Kind, steps: Vec<Step>) -> Vec<Vec<Step>> {
        if given.iter().any(|g| g.0 == kind) || steps.iter().any(|s| s.kind == kind) {
            return vec![steps];
        }
        let mut out = Vec::new();
        for (i, e) in p.edges.iter().enumerate().filter(|(i, e)| e.output() == kind && p.allowed[*i]) {
            let mut before = vec![steps.clone()];
            for &input in e.inputs() {
                before = before.into_iter().flat_map(|s| expand(p, given, input, s)).collect();
            }
            for steps in before {
                let shape = |k: &Kind| {
                    let made = steps.iter().find(|s| s.kind == *k).map(|s| &s.shape);
                    made.unwrap_or_else(|| &given.iter().find(|g| g.0 == *k).unwrap().1)
                };
                let shapes: Vec<&Shape> = e.inputs().iter().map(shape).collect();
                let models: Vec<Model> = shapes.iter().filter_map(|s| s.model()).collect();
                if models.windows(2).any(|m| m[0] != m[1]) {
                    continue;
                }
                for (estimate, shape) in p.made(i, e.inputs(), &shapes, vec![Vec::new(); shapes.len()]).variants {
                    let mut steps = steps.clone();
                    let (sub, inputs) = (Vec::new(), e.inputs());
                    steps.push(Step { kind, id: e.id(), edge: i, inputs, estimate, shape, cores: 1, sub });
                    out.push(steps);
                }
            }
        }
        out
    }
    let mut all = vec![Vec::new()];
    for &t in targets {
        all = all.into_iter().flat_map(|s| expand(p, given, t, s)).collect();
    }
    let order = p.order(given, targets);
    let given_bytes = given.iter().map(|(_, s)| s.bytes()).sum();
    let plan = |mut steps: Vec<Step>| {
        // (The peak memory depends on the order of the steps.)
        steps.sort_by_key(|s| order.iter().position(|k| *k == s.kind));
        Plan { targets: targets.to_vec(), steps, given_bytes }
    };
    all.into_iter().map(plan).collect()
}

/// On random networks, the planner's plan is as good as the best of all plans, within any memory and disk and with
/// forced edges.
#[test]
fn no_plan_is_better_than_the_one_found() {
    let given = molecule();
    let base = given[0].1.bytes();
    let (mut found, mut refused, mut limited, mut forced) = (0, 0, 0, 0);
    for seed in 0..400 {
        let edges = random_network(seed);
        let targets: Vec<Kind> = (4..7).filter(|&k| draw(seed + k, 3) > 0).map(|k| RANDOM_KINDS[k as usize]).collect();
        let some = edges[draw(seed + 50, edges.len() as u64) as usize].id();
        for force in [&[][..], &[some]] {
            let steering = steer(force, &[]);
            let unlimited = Planner::new(&edges, Accuracy::Chemical, u64::MAX, &steering).unwrap().with_disk(u64::MAX);
            unlimited.disk_offered.store(true, std::sync::atomic::Ordering::Relaxed);
            let all = every_plan(&unlimited, &given, &targets);
            for memory in [base + 60, base + 100, base + 130, base + 200, u64::MAX] {
                for disk in [30, u64::MAX] {
                    let p = Planner::new(&edges, Accuracy::Chemical, memory, &steering).unwrap().with_disk(disk);
                    p.disk_offered.store(true, std::sync::atomic::Ordering::Relaxed);
                    let rank = |plan: &Plan| (p.missing(plan).len(), plan.cost().time_s);
                    let fits = |plan: &&Plan| plan.cost().memory_bytes <= memory && plan.cost().disk_bytes <= disk;
                    let least = |plans: &mut dyn Iterator<Item = &Plan>| {
                        plans.map(rank).min_by(|a, b| a.partial_cmp(b).unwrap())
                    };
                    let expected = least(&mut all.iter().filter(fits));
                    let plan = p.best(&given, &targets);
                    let case = format!("network {seed}, {targets:?}, forced {force:?}, {memory} and {disk} bytes");
                    assert_eq!(plan.as_ref().map(rank), expected, "{case}");
                    let Some(plan) = plan else {
                        refused += 1;
                        continue;
                    };
                    assert!(fits(&&plan), "{case}");
                    for (i, s) in plan.steps.iter().enumerate() {
                        let made = |k: &Kind| *k == Kind::Molecule || plan.steps[..i].iter().any(|s| s.kind == *k);
                        assert!(s.inputs.iter().all(made), "{case}: {} lacks an input", s.id);
                        assert!(plan.needed_from(s.kind, i + 1), "{case}: nothing needs {}", s.id);
                    }
                    found += 1;
                    limited += usize::from(expected != least(&mut all.iter()));
                    forced += usize::from(!force.is_empty() && p.missing(&plan).is_empty());
                }
            }
        }
    }
    println!(
        "{found} plans, {limited} of them slower than without limits, {forced} with a forced edge; {refused} refusals"
    );
    assert!(found > 1000 && limited > 100 && forced > 100 && refused > 100);
}

fn functional(name: &str) -> &'static crate::xc::Functional {
    Box::leak(Box::new(crate::xc::Functional::new(&crate::xc::Mix::Shorthand(name.into())).unwrap()))
}

/// Makes an SCF energy of its model from the molecule.
struct ScfOf(&'static str, Model, f64);

impl Edge for ScfOf {
    fn id(&self) -> &'static str {
        self.0
    }
    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule]
    }
    fn output(&self) -> Kind {
        Kind::Scf
    }
    fn estimate(&self, _: &[&Shape], _: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let reference = crate::input::Reference::Restricted;
        let shape = Shape::Scf { nbf: 1, nmo: 1, nocc: 1, reference, model: self.1, kept: Kept::Nothing, field: None };
        Some((Estimate { disk_bytes: 0, time_s: self.2, memory_bytes: 0 }, shape))
    }
    fn run(&self, _: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
        unreachable!()
    }
}

/// With a functional given only its own energy is made, without one only that of Hartree-Fock, however cheap the others.
#[test]
fn energies_of_other_functionals_are_never_used() {
    let of = |name: &str| Model { functional: Some(functional(name)), repulsion: Repulsion::Exact };
    let edges: Vec<Box<dyn Edge>> = vec![
        Box::new(ScfOf("hf", Model::HF_EXACT, 3.0)),
        Box::new(ScfOf("pbe", of("pbe"), 2.0)),
        Box::new(ScfOf("svwn", of("svwn"), 1.0)),
    ];
    let p = Planner::new(&edges, Accuracy::Chemical, u64::MAX, &Steering::default()).unwrap();
    assert_eq!(p.solve(&molecule(), &[Kind::Scf]).unwrap().ids(), ["hf"]);
    for name in ["pbe", "svwn"] {
        let mut given = molecule();
        given.push((Kind::Functional, Shape::Functional(functional(name))));
        assert_eq!(p.solve(&given, &[Kind::Scf]).unwrap().ids(), [name]);
    }
    // (Nothing is left of the functional before.)
    assert_eq!(p.solve(&molecule(), &[Kind::Scf]).unwrap().ids(), ["hf"]);
}

/// The message names what no algorithm makes, not what is made of it.
#[test]
fn what_functionals_lack_is_named() {
    let r = crate::input::parse(
        "method = \"ks\"\nfunctional = \"pbe\"\nbasis = \"sto-3g\"\nproperties.polarizability.static = true\n\
         [molecule]\nxyz = \"H 0 0 0\\nH 0 0 0.74\"\n",
    )
    .unwrap();
    let edges = crate::edges(r.theory());
    let given = r.given().unwrap();
    let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
    let p = Planner::new(&edges, r.accuracy, u64::MAX, &Steering::default()).unwrap();
    let why = p.solve(&shapes, &r.targets()).unwrap_err().to_string();
    assert!(
        why.contains("density functionals") && why.contains("makes FieldResponse of") && why.contains("gga_x_pbe"),
        "{why}"
    );
    // Whichever edges it has, those of Hartree-Fock do not serve.
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    let p = Planner::new(&edges, r.accuracy, u64::MAX, &Steering::default()).unwrap();
    assert!(p.solve(&shapes, &r.targets()).is_err());
}

#[test]
fn the_network_of_every_theory_is_drawn() {
    let ks: Vec<Box<dyn Edge>> = vec![Box::new(ScfOf("ks.scf", Model::HF_EXACT, 1.0))];
    let dot = graph::network(&[("hf", graph_with_rejects()), ("ks", ks)]);
    node(&dot, "ks/ks.scf");
    node(&dot, "loop");
    assert!(dot.contains("subgraph \"cluster_hf\"") && dot.contains("subgraph \"cluster_ks\""));
}
