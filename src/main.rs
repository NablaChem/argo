//! The command line: `argo run`, `check`, `estimate`, `plan` and `docs` (see [`USAGE`]).
//!
//! `argo run`: plan, then compute. Progress goes to stdout, results to the files (`output/intent.md`).
//!
//! `argo plan [input]`: print the planner graph as Graphviz text and stop. With an input, every
//! algorithm the planner estimated for it, with costs, and the chosen plan; without, every
//! algorithm argo supports.
//!
//! `argo estimate <input>`: print the chosen plan's expected time, memory and disk, in total and
//! per step, and stop.
//!
//! `argo check <input>`: print everything that is wrong with the input, and stop.
//!
//! Limits a plan must keep to: `--max-memory`, `--max-disk` (scratch files in the current directory; 0 for
//! none) and `--max-cores`. Without them: 75 % of physical memory, the free disk space less 1 GB, every
//! core. There is no time limit: a plan is always the fastest within the limits.

use std::path::Path;
use std::process::ExitCode;

use argo::input::Theory;
use argo::manual::{self, USAGE};
use argo::output::{Report, events};
use argo::{edges, input, machine, planner};
use serde_json::json;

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
        ["check", path] => check(path, limits),
        ["docs"] => {
            print!("{}", manual::markdown());
            ExitCode::SUCCESS
        }
        ["plan"] => {
            let networks = Theory::ALL.map(|t| (t.name(), edges(t)));
            print!("{}", planner::graph::network(&networks));
            ExitCode::SUCCESS
        }
        ["plan", path] => report(plan(path, limits)),
        ["estimate", path] => report(estimate(path, limits)),
        _ => usage(None),
    }
}

/// The request in a file, or one line for everything that is wrong with it.
fn read(path: &str) -> Result<input::Request, Vec<String>> {
    input::read(Path::new(path)).map_err(|p| p.lines(path))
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
    let request = read(path).map_err(|p| p.join("\nerror: "))?;
    let edges = edges(request.theory());
    let planner = planner_for(&edges, &request, limits)?;
    let (shapes, targets) = argo::geometry::first(&request)?;
    let (dot, plan) = planner::graph::estimated(&planner, &shapes, &targets);
    print!("{dot}");
    plan.map(|_| ()).map_err(|e| e.to_string())
}

/// Plan the request and print what it is expected to take, in total and step by step.
fn estimate(path: &str, limits: Limits) -> Result<(), String> {
    let request = read(path).map_err(|p| p.join("\nerror: "))?;
    let edges = edges(request.theory());
    let planner = planner_for(&edges, &request, limits)?;
    let (shapes, targets) = argo::geometry::first(&request)?;
    let plan = planner.solve(&shapes, &targets).map_err(|e| e.to_string())?;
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

/// Everything that is wrong with the input; if nothing is, what argo understood.
fn check(path: &str, limits: Limits) -> ExitCode {
    let planned = |request: &input::Request| {
        let edges = edges(request.theory());
        if request.geometry.is_some() {
            return argo::geometry::check(request, &|| planner_for(&edges, request, limits));
        }
        let given = request.given()?;
        let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
        let planner = planner_for(&edges, request, limits)?;
        planner.solve(&shapes, &request.targets()).map(drop).map_err(|e| e.to_string())
    };
    let checked = read(path).and_then(|r| match planned(&r) {
        Ok(()) => Ok(r),
        Err(e) => Err(vec![format!("{path}: {e}")]),
    });
    match checked {
        Ok(request) => {
            println!("{path}: valid\n{}", request.summary());
            ExitCode::SUCCESS
        }
        Err(problems) => {
            println!("{}", problems.join("\n"));
            println!(
                "{}",
                if problems.len() == 1 { "1 problem".into() } else { format!("{} problems", problems.len()) }
            );
            ExitCode::FAILURE
        }
    }
}

/// Computes what the input asks for. Whatever happens, the result file says so.
fn compute(path: &str, result: &str, limits: Limits) -> ExitCode {
    let mut report = Report::new(Path::new(result));
    let run = std::panic::AssertUnwindSafe(|| run(path, &mut report, limits));
    let outcome = std::panic::catch_unwind(run).unwrap_or_else(|_| Err(vec!["a bug in argo: see its output".into()]));
    match &outcome {
        Ok(()) => report.set("status", "converged"),
        Err(errors) => {
            errors.iter().for_each(|e| println!("error: {e}"));
            report.fail(errors.clone());
        }
    }
    if let Err(e) = report.save() {
        eprintln!("{e}");
        return ExitCode::FAILURE;
    }
    if outcome.is_ok() { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}

fn run(path: &str, report: &mut Report, limits: Limits) -> Result<(), Vec<String>> {
    let request = read(path)?;
    let one = |e: String| vec![e];
    let given = request.given().map_err(one)?;
    let basis = given.iter().find(|(k, _)| *k == planner::Kind::Basis).expect("a basis is given").1.basis();
    report.request(&request, basis.nbf, (limits.memory, limits.disk, limits.cores));
    if !request.assumed.is_empty() {
        println!("{}", request.summary());
    }
    if request.solvent.is_some() {
        let unknown = argo::solvent::cds::without_parameters(&request.molecule.symbols);
        if !unknown.is_empty() {
            events::warning(&format!(
                "the solvent model SMD has no parameters for {}: the radii of these atoms are those of van der Waals, \
                 and the surface they show to the solvent adds nothing to the energy",
                unknown.join(", ")
            ));
        }
    }
    report.save().map_err(one)?;
    let edges = edges(request.theory());
    if let Some(geometry) = &request.geometry {
        return optimize(&request, geometry, &edges, report, limits).map_err(one);
    }
    let planner = planner_for(&edges, &request, limits).map_err(one)?;
    let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
    let plan = planner.solve(&shapes, &request.targets()).map_err(|e| one(e.to_string()))?;
    println!("plan ({} estimated on {})", planner::graph::time(plan.cost().time_s), cores(limits.cores));
    print_steps(&plan);
    let values = planner.execute(&plan, given).map_err(one)?;
    executed(&plan, &planner.timings());
    report.properties(&request, &values);
    Ok(())
}

/// Logs the plan with the times its steps took.
fn executed(plan: &planner::Plan, timings: &[(Vec<&'static str>, f64)]) {
    events::record("plan", "estimates and times of the steps", json!({ "plan": plan.to_json_timed(timings, &[]) }));
}

/// Optimize the geometry, then compute the properties there. The result files follow every geometry, and
/// each is appended to `<result>.xyz` for viewers.
fn optimize(
    request: &input::Request,
    geometry: &input::Geometry,
    edges: &[Box<dyn planner::Edge>],
    report: &mut Report,
    limits: Limits,
) -> Result<(), String> {
    use std::io::Write;
    let path = report.beside("xyz");
    let mut file = std::fs::File::create(&path).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    println!("geometries on the way: {}", path.display());
    let mut failed = false;
    let mut visit = |m: &input::Molecule, p: &argo::opt::Point| {
        let frame = m.xyz(&format!("energy {:.10} hartree", p.energy));
        let written = file.write_all(frame.as_bytes()).and_then(|_| file.flush());
        let written = written.map_err(|e| format!("cannot write {}: {e}", path.display()));
        if let Err(e) = written.and(report.step(m, p.energy, &p.gradient))
            && !std::mem::replace(&mut failed, true)
        {
            events::warning(&e);
        }
    };
    // The planner's steps have threads of their own; the optimizer's algebra between them keeps to the limit too.
    rayon::ThreadPoolBuilder::new().num_threads(limits.cores).build_global().map_err(|e| e.to_string())?;
    let plans = || planner_for(edges, request, limits);
    let found = argo::geometry::optimize(request, geometry, &plans, &mut visit)?;
    executed(&found.plan, &found.timings);
    report.properties(request, &found.values);
    report.optimized(&found, geometry);
    match &found.outcome.failure {
        None => {
            let frame = found.molecule.xyz(&format!("energy {:.10} hartree", found.outcome.energy));
            println!("geometry converged:\n{frame}");
            Ok(())
        }
        Some(why) => Err(format!("geometry: {why}")),
    }
}
