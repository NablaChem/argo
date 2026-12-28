//! The planner graph as Graphviz text (`argo plan`).
//!
//! Kinds of information are ellipses, algorithms are boxes; an arrow runs from every input kind to
//! the algorithm and from the algorithm to its output. A composite algorithm's inner sub-problem
//! (e.g. J/K once per SCF iteration) is a dashed arrow from the inner kind to the composite.
//!
//! - [`network`]: everything argo supports, a network for each theory, from the edge declarations alone.
//! - [`estimated`]: for one request, every algorithm the planner estimated (with its cost, or why
//!   it was rejected) and the chosen plan in bold.

use std::collections::BTreeSet;
use std::fmt::Write;

use super::{Edge, Estimate, Kind, NoPlan, Outcome, Plan, Planner, Shape, Trace};

const KIND_STYLE: &str = r##"shape=ellipse, style=filled, fillcolor="#e8eef7""##;
const INPUT_STYLE: &str = r##"shape=ellipse, style=filled, fillcolor="#c6d9f1""##;
const EDGE_STYLE: &str = r#"shape=box, style="rounded""#;
const CHOSEN_STYLE: &str = r##"shape=box, style="rounded,filled,bold", fillcolor="#cdebc5", penwidth=2"##;
const REJECTED_STYLE: &str = r##"shape=box, style="rounded,dashed", color="#999999", fontcolor="#777777""##;

fn header(out: &mut String, title: &str) {
    writeln!(out, "digraph argo {{").unwrap();
    writeln!(out, "  rankdir=LR;").unwrap();
    writeln!(out, r#"  graph [fontname="Helvetica", labelloc=t, label="{title}"];"#).unwrap();
    writeln!(out, r#"  node [fontname="Helvetica", fontsize=11];"#).unwrap();
    writeln!(out, r##"  edge [color="#555555", fontname="Helvetica", fontsize=10];"##).unwrap();
}

fn kind(k: Kind) -> String {
    format!("{k:?}")
}

/// The inputs of an edge in the gas phase, and those it has in addition with a solvent.
fn either(e: &Box<dyn Edge>) -> Vec<Kind> {
    let mut inputs = e.inputs().to_vec();
    inputs.extend(e.inputs_in_solvent().unwrap_or(&[]).iter().filter(|k| !e.inputs().contains(k)));
    inputs
}

/// Every edge and kind of these networks (title and edges), each in a box of its own: no plan has edges of two. Kinds
/// no edge produces are inputs (built from the input file) and drawn darker.
pub fn network(networks: &[(&str, Vec<Box<dyn Edge>>)]) -> String {
    let mut out = String::new();
    header(&mut out, "argo: all supported algorithms (boxes) and kinds of information (ellipses)");
    for (i, (title, edges)) in networks.iter().enumerate() {
        // (Names within the first network are plain.)
        let prefix = if i == 0 { String::new() } else { format!("{title}/") };
        writeln!(out, "  subgraph \"cluster_{title}\" {{").unwrap();
        writeln!(out, r##"    label="{title}"; color="#888888";"##).unwrap();
        let mut kinds = BTreeSet::new();
        let produced: BTreeSet<String> = edges.iter().map(|e| kind(e.output())).collect();
        for e in edges {
            kinds.insert(kind(e.output()));
            kinds.extend(either(e).iter().map(|k| kind(*k)));
            kinds.extend(e.inner().iter().map(|k| kind(*k)));
        }
        for k in &kinds {
            let style = if produced.contains(k) { KIND_STYLE } else { INPUT_STYLE };
            writeln!(out, r#"    "{prefix}{k}" [label="{k}", {style}];"#).unwrap();
        }
        for e in edges {
            let id = e.id();
            writeln!(out, r#"    "{prefix}{id}" [label="{id}", {EDGE_STYLE}];"#).unwrap();
            for k in either(e) {
                writeln!(out, r#"    "{prefix}{}" -> "{prefix}{id}";"#, kind(k)).unwrap();
            }
            writeln!(out, r#"    "{prefix}{id}" -> "{prefix}{}";"#, kind(e.output())).unwrap();
            for k in e.inner() {
                let k = kind(*k);
                writeln!(out, r#"    "{prefix}{k}" -> "{prefix}{id}" [style=dashed, label="inner"];"#).unwrap();
            }
        }
        out.push_str("  }\n");
    }
    out.push_str("}\n");
    out
}

pub fn time(t: f64) -> String {
    if t < 1e-3 {
        format!("{:.0} µs", t * 1e6)
    } else if t < 1.0 {
        format!("{:.0} ms", t * 1e3)
    } else {
        format!("{t:.1} s")
    }
}

pub fn memory(b: u64) -> String {
    let b = b as f64;
    if b < 1e6 {
        format!("{:.0} kB", b / 1e3)
    } else if b < 1e9 {
        format!("{:.0} MB", b / 1e6)
    } else {
        format!("{:.1} GB", b / 1e9)
    }
}

fn cost(e: &Estimate) -> String {
    let disk = if e.disk_bytes > 0 { format!(" · disk {}", memory(e.disk_bytes)) } else { String::new() };
    format!("{} · {}{disk}", time(e.time_s), memory(e.memory_bytes))
}

/// The chosen steps: (inside which composite, edge id, estimate).
type Picked = Vec<(Option<&'static str>, &'static str, Estimate)>;

fn chosen(plan: &Plan, inside: Option<&'static str>, out: &mut Picked) {
    for s in &plan.steps {
        out.push((inside, s.id, s.estimate));
        for (_, p, _) in &s.sub {
            chosen(p, Some(s.id), out);
        }
    }
}

/// Inputs whose producer decides the outcome: starting from those that differ between variants,
/// drop each one that the outcome does not depend on (no two variants that agree on the remaining
/// inputs have different outcomes).
fn distinguishing(ts: &[&Trace], ninputs: usize) -> Vec<usize> {
    let mut keep: Vec<usize> = (0..ninputs).filter(|&i| ts.iter().any(|t| t.via[i] != ts[0].via[i])).collect();
    let mut i = 0;
    while i < keep.len() {
        let rest: Vec<usize> = keep.iter().copied().filter(|&x| x != keep[i]).collect();
        let key = |t: &Trace| rest.iter().map(|&x| t.via[x]).collect::<Vec<_>>();
        let consistent = ts.iter().all(|a| ts.iter().all(|b| key(a) != key(b) || a.outcome == b.outcome));
        if consistent {
            keep.remove(i);
        } else {
            i += 1;
        }
    }
    keep
}

/// The estimated graph of one request: plans `targets` from `given` while recording every cost
/// estimate, and draws each estimated algorithm with its cost per input variant (or why it was
/// rejected). The chosen plan is bold and green. Inner sub-problems are drawn in a box of their
/// own. Returns the text together with the plan (or the reason there is none).
pub fn estimated(planner: &Planner, given: &[(Kind, Shape)], targets: &[Kind]) -> (String, Result<Plan, NoPlan>) {
    let (plan, trace) = planner.solve_traced(given, targets);
    let mut picked = Vec::new();
    let mut repetitions = Vec::new();
    if let Ok(p) = &plan {
        chosen(p, None, &mut picked);
        repetitions = p.steps.iter().flat_map(|s| s.sub.iter().map(move |(_, _, n)| (s.id, *n))).collect();
    }
    let title = match &plan {
        Ok(p) => format!(
            "argo plan: {targets:?}, accuracy {:?}, memory {}, disk {}; chosen plan (bold) {}",
            planner.accuracy,
            memory(planner.memory_bytes),
            memory(planner.disk_bytes),
            cost(&p.cost())
        ),
        Err(e) => format!("argo plan: {targets:?}: {e}"),
    };
    let mut out = String::new();
    header(&mut out, &title);

    // Groups of traces per drawn algorithm node: (inside, edge id).
    let mut nodes: Vec<(Option<&'static str>, &'static str, Vec<&Trace>)> = Vec::new();
    for t in &trace {
        match nodes.iter_mut().find(|(i, e, _)| *i == t.inside && *e == t.edge) {
            Some(n) => n.2.push(t),
            None => nodes.push((t.inside, t.edge, vec![t])),
        }
    }
    let edge = |id: &str| planner.edges.iter().find(|e| e.id() == id).expect("traced edge exists");
    let given_kinds: Vec<Kind> = given.iter().map(|(k, _)| *k).collect();
    let mut scopes: Vec<Option<&'static str>> = vec![None];
    for (i, _, _) in &nodes {
        if !scopes.contains(i) {
            scopes.push(*i);
        }
    }
    for scope in scopes {
        // Kinds and algorithms of one scope; an inner scope is a cluster with its own kind nodes.
        let prefix = scope.map_or(String::new(), |s| format!("{s}/"));
        let indent = if scope.is_some() { "    " } else { "  " };
        if let Some(s) = scope {
            writeln!(out, "  subgraph \"cluster_{s}\" {{").unwrap();
            let label = match repetitions.iter().find(|(id, _)| *id == s) {
                Some((_, n)) => format!("inner sub-problem of {s} (cost per repetition, repeated {n}×)"),
                None => format!("inner sub-problem of {s} (cost per repetition)"),
            };
            writeln!(out, r##"    label="{label}"; style=dashed; color="#888888";"##).unwrap();
        }
        let mut kinds: Vec<Kind> = Vec::new();
        for (_, id, ts) in nodes.iter().filter(|n| n.0 == scope) {
            let e = edge(id);
            for k in ts[0].inputs.iter().chain([e.output()].iter()) {
                if !kinds.contains(k) {
                    kinds.push(*k);
                }
            }
        }
        for k in &kinds {
            let style = if scope.is_none() && given_kinds.contains(k) { INPUT_STYLE } else { KIND_STYLE };
            writeln!(out, r#"{indent}"{prefix}{k:?}" [label="{k:?}", {style}];"#).unwrap();
        }
        for (_, id, ts) in nodes.iter().filter(|n| n.0 == scope) {
            let e = edge(id);
            let is_chosen = picked.iter().any(|(i, e, _)| *i == scope && e == id);
            let usable = ts.iter().any(|t| matches!(t.outcome, Outcome::Estimated(_)));
            let style = if is_chosen {
                CHOSEN_STYLE
            } else if usable {
                EDGE_STYLE
            } else {
                REJECTED_STYLE
            };
            let differs = distinguishing(ts, ts[0].inputs.len());
            // One line per distinct outcome; among several, the chosen one is marked.
            let mut lines: Vec<(String, bool)> = Vec::new();
            for t in ts {
                let picked_here = matches!(t.outcome, Outcome::Estimated(c) if picked.contains(&(scope, *id, c)));
                let what = match &t.outcome {
                    Outcome::Estimated(c) => cost(c),
                    Outcome::NotApplicable => "not applicable".to_string(),
                    Outcome::OverMemory(c) => format!("exceeds memory ({})", memory(c.memory_bytes)),
                    Outcome::OverDisk(c) => format!("exceeds disk ({})", memory(c.disk_bytes)),
                };
                let via: Vec<&str> = differs.iter().map(|&i| t.via[i]).collect();
                let line = if via.is_empty() { what } else { format!("via {}: {what}", via.join(", ")) };
                match lines.iter_mut().find(|(l, _)| *l == line) {
                    Some(entry) => entry.1 |= picked_here,
                    None => lines.push((line, picked_here)),
                }
            }
            let mut label = id.to_string();
            for (line, picked_here) in &lines {
                let mark = if *picked_here && lines.len() > 1 { " (chosen)" } else { "" };
                write!(label, "\\n{line}{mark}").unwrap();
            }
            writeln!(out, r#"{indent}"{prefix}{id}" [label="{label}", {style}];"#).unwrap();
            let bold = if is_chosen { r##" [penwidth=2, color="#2e7d32"]"## } else { "" };
            for k in ts[0].inputs {
                writeln!(out, r#"{indent}"{prefix}{k:?}" -> "{prefix}{id}"{bold};"#).unwrap();
            }
            writeln!(out, r#"{indent}"{prefix}{id}" -> "{prefix}{:?}"{bold};"#, e.output()).unwrap();
        }
        if scope.is_some() {
            out.push_str("  }\n");
        }
    }
    // Inner results feed their composite.
    for (inside, _, _) in &nodes {
        if let Some(c) = inside {
            for k in edge(c).inner() {
                let line = format!(r#"  "{c}/{k:?}" -> "{c}" [style=dashed, label="inner"];"#);
                if !out.contains(&line) {
                    writeln!(out, "{line}").unwrap();
                }
            }
        }
    }
    out.push_str("}\n");
    (out, plan)
}
