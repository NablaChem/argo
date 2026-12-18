//! `argo run <input> <result.json>`: plan, then compute. Progress goes to stdout, results to the
//! file.
//!
//! `argo plan [input]`: print the planner graph as Graphviz text and stop. With an input, every
//! algorithm the planner estimated for it, with costs, and the chosen plan; without, every
//! algorithm argo supports.
//!
//! `argo estimate <input>`: print the chosen plan's expected time, memory and disk, in total and
//! per step, and stop.

use std::process::ExitCode;
use std::time::Instant;

use argo::{edges, input, machine, planner};

const USAGE: &str = "usage: argo run <input> <result.json>    compute\n       argo plan [input]                  the plan as Graphviz text (without input: every algorithm)\n       argo estimate <input>              the expected time, memory and disk of the plan";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let report = |r: Result<(), String>| match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    };
    match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["run", path, result] => compute(path, result),
        ["plan"] => {
            print!("{}", planner::graph::network(&edges()));
            ExitCode::SUCCESS
        }
        ["plan", path] => report(plan(path)),
        ["estimate", path] => report(estimate(path)),
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

/// The planner for a request on this machine (memory, disk and cores from the environment).
fn planner_for<'a>(edges: &'a [Box<dyn planner::Edge>], request: &input::Request) -> Result<planner::Planner<'a>, String> {
    Ok(planner::Planner::new(edges, request.accuracy, machine::memory()?, &request.steering)?
        .with_disk(machine::disk()?)
        .with_cores(machine::cores()?))
}

/// Plan the request and print its estimated graph. A request without a plan still prints the
/// graph (it shows why) and fails.
fn plan(path: &str) -> Result<(), String> {
    let request = input::read(std::path::Path::new(path))?;
    let edges = edges();
    let planner = planner_for(&edges, &request)?;
    let given = request.given()?;
    let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
    let (dot, plan) = planner::graph::estimated(&planner, &shapes, &request.targets()?);
    print!("{dot}");
    plan.map(|_| ()).map_err(|e| e.to_string())
}

/// Plan the request and print what it is expected to take, in total and step by step.
fn estimate(path: &str) -> Result<(), String> {
    let request = input::read(std::path::Path::new(path))?;
    let edges = edges();
    let planner = planner_for(&edges, &request)?;
    let given = request.given()?;
    let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
    let plan = planner.solve(&shapes, &request.targets()?).map_err(|e| e.to_string())?;
    let cost = plan.cost();
    let disk = if cost.disk_bytes > 0 { format!(", disk {}", planner::graph::memory(cost.disk_bytes)) } else { String::new() };
    println!(
        "estimate: {}, memory {}{disk}, on {}",
        planner::graph::time(cost.time_s),
        planner::graph::memory(cost.memory_bytes),
        cores(machine::cores()?)
    );
    print_steps(&plan);
    Ok(())
}

fn cores(n: usize) -> String {
    if n == 1 { "1 core".to_string() } else { format!("{n} cores") }
}

/// The plan's steps with their estimated times (inner steps with how often they repeat).
fn print_steps(plan: &planner::Plan) {
    for step in &plan.steps {
        let time = planner::graph::time(step.estimate.time_s);
        println!("  {:<14} {:<20} {time:<9} ×{}", format!("{:?}", step.kind), step.id, step.cores);
        for (_, sub, n) in &step.sub {
            for inner in &sub.steps {
                let time = planner::graph::time(inner.estimate.time_s);
                println!("    {:<12} {:<20} {time:<9} ×{} {n} times", format!("{:?}", inner.kind), inner.id, inner.cores);
            }
        }
    }
}

fn compute(path: &str, result: &str) -> ExitCode {
    let start = Instant::now();
    let outcome = run(path);
    let mut record = match &outcome {
        Ok(fields) => fields.clone(),
        Err(msg) => {
            println!("error: {msg}");
            serde_json::json!({ "error": msg })
        }
    };
    record["success"] = outcome.is_ok().into();
    record["wall_s"] = start.elapsed().as_secs_f64().into();
    if let Err(e) = std::fs::write(result, format!("{record:#}\n")) {
        eprintln!("cannot write {result}: {e}");
        return ExitCode::FAILURE;
    }
    if outcome.is_ok() { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}

fn run(path: &str) -> Result<serde_json::Value, String> {
    let request = input::read(std::path::Path::new(path))?;
    let edges = edges();
    let memory = machine::memory()?;
    let cores = machine::cores()?;
    let disk = machine::disk()?;
    let planner =
        planner::Planner::new(&edges, request.accuracy, memory, &request.steering)?.with_disk(disk).with_cores(cores);
    let targets = request.targets()?;
    let given = request.given()?;
    let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
    let plan = planner.solve(&shapes, &targets).map_err(|e| e.to_string())?;
    println!("plan ({} estimated on {})", planner::graph::time(plan.cost().time_s), self::cores(cores));
    print_steps(&plan);
    let values = planner.execute(&plan, given)?;
    let results: Vec<_> = request
        .properties
        .iter()
        .zip(&values)
        .map(|(p, (_, v))| serde_json::json!({ "property": p.name, "flavor": p.flavor, "value": v.to_json() }))
        .collect();
    Ok(serde_json::json!({
        "method": request.method,
        "basis": request.basis,
        "accuracy": format!("{:?}", request.accuracy).to_lowercase(),
        "memory_bytes": memory,
        "disk_bytes": disk,
        "cores": cores,
        "plan": plan.to_json_timed(&planner.timings(), &[]),
        "results": results,
    }))
}
