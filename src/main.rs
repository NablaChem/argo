//! `argo <input> <result.json>`: plan, then compute. Progress goes to stdout, results to the file.
//!
//! `argo --dry-run [input]`: print the planner graph as Graphviz text and stop. With an input,
//! every algorithm the planner estimated for it, with costs, and the chosen plan; without, every
//! algorithm argo supports.

use std::process::ExitCode;
use std::time::Instant;

use argo::{edges, input, machine, planner};

const USAGE: &str = "usage: argo <input> <result.json>\n       argo --dry-run [input]";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["--dry-run"] => {
            print!("{}", planner::graph::network(&edges()));
            ExitCode::SUCCESS
        }
        ["--dry-run", path] => match dry_run(path) {
            Ok(()) => ExitCode::SUCCESS,
            Err(msg) => {
                eprintln!("error: {msg}");
                ExitCode::FAILURE
            }
        },
        [path, result] if !path.starts_with("--") => compute(path, result),
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

/// Plan the request and print its estimated graph. A request without a plan still prints the
/// graph (it shows why) and fails.
fn dry_run(path: &str) -> Result<(), String> {
    let request = input::read(std::path::Path::new(path))?;
    let edges = edges();
    let planner = planner::Planner::new(&edges, request.accuracy, machine::memory()?, &request.steering)?
        .with_disk(machine::disk()?)
        .with_cores(machine::cores()?);
    let given = request.given()?;
    let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
    let (dot, plan) = planner::graph::estimated(&planner, &shapes, &request.targets()?);
    print!("{dot}");
    plan.map(|_| ()).map_err(|e| e.to_string())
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
    println!("plan ({} estimated on {cores} cores)", planner::graph::time(plan.cost().time_s));
    for step in &plan.steps {
        let time = planner::graph::time(step.estimate.time_s);
        println!("  {:<14} {:<20} {time:<9} ×{}", format!("{:?}", step.kind), step.id, step.cores);
        for (_, sub, n) in &step.sub {
            for inner in &sub.steps {
                let time = planner::graph::time(inner.estimate.time_s);
                println!(
                    "    {:<12} {:<20} {time:<9} ×{} {n} times",
                    format!("{:?}", inner.kind),
                    inner.id,
                    inner.cores
                );
            }
        }
    }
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
