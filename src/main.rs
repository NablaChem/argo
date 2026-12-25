//! `argo run <input> <result.json>`: plan, then compute. Progress goes to stdout, results to the
//! file.
//!
//! `argo plan [input]`: print the planner graph as Graphviz text and stop. With an input, every
//! algorithm the planner estimated for it, with costs, and the chosen plan; without, every
//! algorithm argo supports.
//!
//! `argo estimate <input>`: print the chosen plan's expected time, memory and disk, in total and
//! per step, and stop.
//!
//! Each takes the limits a plan must keep to: `--max-memory`, `--max-disk` (scratch files in the
//! current directory; 0 for none) and `--max-cores`. Without them: 75 % of physical memory, the
//! free disk space less 1 GB, every core. There is no time limit: a plan is always the fastest
//! within the limits.

use std::process::ExitCode;
use std::time::Instant;

use argo::{edges, input, machine, planner};

const USAGE: &str = "usage: argo run <input> <result.json> [limits]    compute
       argo plan [input] [limits]                  the plan as Graphviz text (without input: every algorithm)
       argo estimate <input> [limits]              the expected time, memory and disk of the plan
limits: --max-memory <size>  (default 75% of physical memory; sizes such as 2GB, 512MB)
        --max-disk <size>    scratch space in the current directory (default: free space less 1 GB; 0: none)
        --max-cores <n>      (default: every core)";

/// The limits a plan must keep to.
#[derive(Clone, Copy)]
struct Limits {
    memory: u64,
    disk: u64,
    cores: usize,
}

/// Command-line misuse: the message (if any) and the usage, exit status 2.
struct Usage(Option<String>);

/// Split `--max-…` options (as `--max-memory 2GB` or `--max-memory=2GB`) from the positional
/// arguments.
fn parse(args: &[String]) -> Result<(Vec<&str>, Limits), Usage> {
    let mut limits = Limits { memory: machine::memory(), disk: machine::disk(), cores: machine::cores() };
    let mut positional = Vec::new();
    let mut it = args.iter().map(String::as_str);
    while let Some(arg) = it.next() {
        if !arg.starts_with("--") {
            positional.push(arg);
            continue;
        }
        let (name, value) = match arg.split_once('=') {
            Some((n, v)) => (n, v),
            None => (arg, it.next().ok_or_else(|| Usage(Some(format!("{arg} needs a value"))))?),
        };
        let size = |what: &str| {
            machine::parse_bytes(value)
                .ok_or_else(|| Usage(Some(format!("{name} must be a size such as {what}, not '{value}'"))))
        };
        match name {
            "--max-memory" => limits.memory = size("2GB or 512MB")?,
            "--max-disk" => limits.disk = if value.trim() == "0" { 0 } else { size("50GB or 0")? },
            "--max-cores" => {
                limits.cores = value
                    .parse()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| Usage(Some(format!("--max-cores must be a positive number, not '{value}'"))))?
            }
            _ => return Err(Usage(Some(format!("unknown option {name}")))),
        }
    }
    Ok((positional, limits))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let report = |r: Result<(), String>| match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    };
    let usage = |msg: Option<String>| {
        if let Some(m) = msg {
            eprintln!("error: {m}");
        }
        eprintln!("{USAGE}");
        ExitCode::from(2)
    };
    let (positional, limits) = match parse(&args) {
        Ok(p) => p,
        Err(Usage(msg)) => return usage(msg),
    };
    match positional[..] {
        ["run", path, result] => compute(path, result, limits),
        ["plan"] => {
            print!("{}", planner::graph::network(&edges()));
            ExitCode::SUCCESS
        }
        ["plan", path] => report(plan(path, limits)),
        ["estimate", path] => report(estimate(path, limits)),
        _ => usage(None),
    }
}

/// The planner for a request within `limits`.
fn planner_for<'a>(
    edges: &'a [Box<dyn planner::Edge>],
    request: &input::Request,
    limits: Limits,
) -> Result<planner::Planner<'a>, String> {
    Ok(planner::Planner::new(edges, request.accuracy, limits.memory, &request.steering)?
        .with_disk(limits.disk)
        .with_cores(limits.cores))
}

/// Plan the request and print its estimated graph. A request without a plan still prints the
/// graph (it shows why) and fails.
fn plan(path: &str, limits: Limits) -> Result<(), String> {
    let request = input::read(std::path::Path::new(path))?;
    let edges = edges();
    let planner = planner_for(&edges, &request, limits)?;
    let given = request.given()?;
    let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
    let (dot, plan) = planner::graph::estimated(&planner, &shapes, &request.targets()?);
    print!("{dot}");
    plan.map(|_| ()).map_err(|e| e.to_string())
}

/// Plan the request and print what it is expected to take, in total and step by step.
fn estimate(path: &str, limits: Limits) -> Result<(), String> {
    let request = input::read(std::path::Path::new(path))?;
    let edges = edges();
    let planner = planner_for(&edges, &request, limits)?;
    let given = request.given()?;
    let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
    let plan = planner.solve(&shapes, &request.targets()?).map_err(|e| e.to_string())?;
    let cost = plan.cost();
    let disk =
        if cost.disk_bytes > 0 { format!(", disk {}", planner::graph::memory(cost.disk_bytes)) } else { String::new() };
    println!(
        "estimate: {}, memory {}{disk}, on {}",
        planner::graph::time(cost.time_s),
        planner::graph::memory(cost.memory_bytes),
        cores(limits.cores)
    );
    if request.geometry.is_some() {
        println!("this is for one geometry; an optimization computes some tens of them");
    }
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
                println!(
                    "    {:<12} {:<20} {time:<9} ×{} {n} times",
                    format!("{:?}", inner.kind),
                    inner.id,
                    inner.cores
                );
            }
        }
    }
}

fn compute(path: &str, result: &str, limits: Limits) -> ExitCode {
    let start = Instant::now();
    let outcome = run(path, result, limits);
    let mut record = match &outcome {
        Ok(fields) => fields.clone(),
        Err(msg) => {
            println!("error: {msg}");
            serde_json::json!({ "error": msg })
        }
    };
    // (An optimization that does not converge still has a best geometry to report.)
    let success = outcome.is_ok() && record.get("error").is_none();
    record["success"] = success.into();
    record["wall_s"] = start.elapsed().as_secs_f64().into();
    if let Err(e) = std::fs::write(result, format!("{record:#}\n")) {
        eprintln!("cannot write {result}: {e}");
        return ExitCode::FAILURE;
    }
    if success { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}

fn run(path: &str, result: &str, limits: Limits) -> Result<serde_json::Value, String> {
    let request = input::read(std::path::Path::new(path))?;
    let edges = edges();
    if let Some(geometry) = &request.geometry {
        return optimize(&request, geometry, &edges, result, limits);
    }
    let Limits { memory, disk, cores } = limits;
    let planner = planner_for(&edges, &request, limits)?;
    let targets = request.targets()?;
    let given = request.given()?;
    let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
    let plan = planner.solve(&shapes, &targets).map_err(|e| e.to_string())?;
    println!("plan ({} estimated on {})", planner::graph::time(plan.cost().time_s), self::cores(cores));
    print_steps(&plan);
    let values = planner.execute(&plan, given)?;
    let plan = plan.to_json_timed(&planner.timings(), &[]);
    Ok(record(&request, Limits { memory, disk, cores }, plan, &values))
}

/// The result file of a request: what was asked, the plan and the values.
fn record(
    request: &input::Request,
    limits: Limits,
    plan: serde_json::Value,
    values: &[(planner::Kind, planner::Value)],
) -> serde_json::Value {
    let results: Vec<_> = request
        .properties
        .iter()
        .zip(values)
        .map(|(p, (_, v))| serde_json::json!({ "property": p.name, "flavor": p.flavor, "value": v.to_json() }))
        .collect();
    serde_json::json!({
        "method": request.method,
        "basis": request.basis,
        "accuracy": format!("{:?}", request.accuracy).to_lowercase(),
        "memory_bytes": limits.memory,
        "disk_bytes": limits.disk,
        "cores": limits.cores,
        "plan": plan,
        "results": results,
    })
}

/// Optimize the geometry, then compute the properties there. Every geometry on the way is appended to
/// `<result>.xyz` as soon as it is computed.
fn optimize(
    request: &input::Request,
    geometry: &input::Geometry,
    edges: &[Box<dyn planner::Edge>],
    result: &str,
    limits: Limits,
) -> Result<serde_json::Value, String> {
    use std::io::Write;
    let path = std::path::Path::new(result).with_extension("xyz");
    let mut file = std::fs::File::create(&path).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    println!("geometries on the way: {}", path.display());
    let mut failed = false;
    let mut visit = |m: &input::Molecule, energy: f64| {
        let written =
            file.write_all(m.xyz(&format!("energy {energy:.10} hartree")).as_bytes()).and_then(|_| file.flush());
        if written.is_err() && !std::mem::replace(&mut failed, true) {
            println!("warning: cannot write {}", path.display());
        }
    };
    // The planner's steps have threads of their own; the optimizer's algebra between them keeps to the limit too.
    rayon::ThreadPoolBuilder::new().num_threads(limits.cores).build_global().map_err(|e| e.to_string())?;
    let plans = || planner_for(edges, request, limits);
    let found = argo::geometry::optimize(request, geometry, &plans, &mut visit)?;
    let mut json = record(request, limits, found.plan.to_json_timed(&found.timings, &[]), &found.values);
    json["geometry"] = found.to_json(geometry);
    match &found.outcome.failure {
        None => {
            println!(
                "geometry converged:\n{}",
                found.molecule.xyz(&format!("energy {:.10} hartree", found.outcome.energy))
            );
        }
        Some(why) => {
            println!("error: geometry: {why}");
            json["error"] = format!("geometry: {why}").into();
        }
    }
    Ok(json)
}
