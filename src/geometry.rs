//! Optimization of a molecule's geometry: the optimizer (`opt`) on the energy surface of the requested
//! method. Every geometry is planned afresh, so that the planner chooses its algorithms knowing that
//! the SCF starts from earlier solutions (`hf::Restart`); only the energy model is the same for all,
//! as points of different models do not lie on one surface.

use serde_json::json;

use crate::hf::{RESTARTED_ITERATIONS, Restart};
use crate::input::{Geometry, Molecule, Request};
use crate::opt::{self, Convergence, Noise, Options, Outcome, Point, Surface};
use crate::output::events;
use crate::planner::{Accuracy, Kind, Model, Plan, Planner, Shape, Value};

#[cfg(test)]
#[path = "geometry_tests.rs"]
mod tests;

/// Geometries assumed when the energy model is chosen: the most common number for a molecule of some tens
/// of atoms.
const EXPECTED: usize = 30;
/// Times the optimization goes on because the SCF solution at its end was not the lowest one.
const LOWER: usize = 3;

/// A planner for the request, made again for every energy model.
pub type Plans<'a, 'e> = &'a dyn Fn() -> Result<Planner<'e>, String>;

pub struct Optimized {
    pub outcome: Outcome,
    pub molecule: Molecule,
    /// The plan of the requested properties at the final geometry, and their values.
    pub plan: Plan,
    pub values: Vec<(Kind, Value)>,
    pub timings: Vec<(Vec<&'static str>, f64)>,
    /// SCF iterations at every geometry computed, those of the check included.
    pub scf_iterations: Vec<usize>,
}

/// A geometry computed on the way: the molecule, its energy and gradient.
pub type Visit<'a> = &'a mut dyn FnMut(&Molecule, &Point);

/// Energies and gradients of `request`'s molecule at other geometries.
pub struct Scf<'a, 'e> {
    planner: Planner<'e>,
    request: &'a Request,
    model: Model,
    restart: Restart,
    /// SCF solutions are minima: that at the first geometry was analysed, and the others follow it.
    analysed: bool,
    pub iterations: Vec<usize>,
    /// The algorithms of the last plan.
    algorithms: Vec<&'static str>,
    visit: Visit<'a>,
}

fn shapes(given: &[(Kind, Value)]) -> Vec<(Kind, Shape)> {
    given.iter().map(|(k, v)| (*k, v.shape())).collect()
}

/// The energy model with the least time for all geometries and the properties at the last one.
fn model(request: &Request, plans: Plans) -> Result<Model, String> {
    let given = shapes(&request.given()?);
    let mut restarted = given.clone();
    let nbf = given.iter().find_map(|(_, s)| if let Shape::Basis { nbf, .. } = s { Some(*nbf) } else { None });
    let nocc = request.molecule.nalpha();
    let nbf = nbf.expect("a basis is given");
    restarted.push((Kind::Density, Shape::Density { nbf, nocc, rank: nocc, scf_iterations: RESTARTED_ITERATIONS }));
    let (mut best, mut why) = (None, String::new());
    for model in [Model::Exact, Model::Fitted, Model::Seminumerical] {
        let planner = plans()?.with_model(model);
        let time = |given: &[(Kind, Shape)], targets: &[Kind]| planner.solve(given, targets).map(|p| p.cost().time_s);
        let walk = [Kind::Scf, Kind::Gradient];
        let total = || -> Result<f64, crate::planner::NoPlan> {
            Ok(time(&given, &walk)?
                + EXPECTED as f64 * time(&restarted, &walk)?
                + time(&restarted, &request.targets())?)
        };
        match total() {
            Ok(t) if best.is_none_or(|(b, _)| t < b) => best = Some((t, model)),
            Ok(_) => {}
            Err(e) => why = e.to_string(),
        }
    }
    best.map(|b| b.1).ok_or(why)
}

impl<'a, 'e> Scf<'a, 'e> {
    pub fn new(request: &'a Request, plans: Plans<'_, 'e>, visit: Visit<'a>) -> Result<Self, String> {
        let model = model(request, plans)?;
        let planner = plans()?.with_model(model).with_quiet();
        let restart = Restart::default();
        Ok(Scf { planner, request, model, restart, analysed: false, iterations: vec![], algorithms: vec![], visit })
    }

    fn at(&self, x: &[f64]) -> Request {
        let mut r = self.request.clone();
        r.molecule.coords_bohr = x.chunks(3).map(|r| [r[0], r[1], r[2]]).collect();
        r
    }

    /// `targets` at `x`, from the earlier solutions if there are any.
    fn compute(&mut self, x: &[f64], targets: &[Kind]) -> Result<(Plan, Vec<(Kind, Value)>), String> {
        let request = self.at(x);
        let given = request.given()?;
        let basis = given.iter().find(|(k, _)| *k == Kind::Basis).expect("a basis is given").1.basis().clone();
        let guess = self.restart.guess(&request.molecule, &basis, self.analysed);
        let restarted = guess.is_some();
        let run = |given: Vec<(Kind, Value)>| {
            let plan = self.planner.solve(&shapes(&given), targets).map_err(|e| e.to_string())?;
            let values = self.planner.execute(&plan, given)?;
            Ok::<_, String>((plan, values))
        };
        let mut from = given;
        from.extend(guess.map(|g| (Kind::Density, Value::Guess(g))));
        let (plan, values) = match run(from) {
            Err(why) if restarted => {
                events::decision(&format!("  starting the SCF anew, without the earlier geometries: {why}"));
                self.restart.clear();
                run(request.given()?)?
            }
            other => other?,
        };
        if plan.ids() != self.algorithms {
            self.algorithms = plan.ids();
            events::record("plan", "algorithms from here on", json!({ "algorithms": self.algorithms }));
        }
        for (_, v) in &values {
            if let Value::Scf(r) = v {
                self.restart.learn(&request.molecule, &basis, r);
                self.iterations.push(r.iterations);
            }
        }
        Ok((plan, values))
    }
}

impl Surface for Scf<'_, '_> {
    fn evaluate(&mut self, x: &[f64]) -> Result<Point, String> {
        let (_, values) = self.compute(x, &[Kind::Scf, Kind::Gradient])?;
        self.analysed = true;
        let Some((_, Value::Gradient { energy, gradient, .. })) = values.last() else { unreachable!() };
        Ok(Point { energy: *energy, gradient: gradient.concat() })
    }

    fn noise(&self) -> Noise {
        let conv = self.planner.accuracy().scf_gradient();
        match self.model {
            Model::Seminumerical => match self.planner.accuracy() {
                Accuracy::Screening => Noise { energy: 1e-4, gradient: 1e-4 },
                _ => Noise { energy: 2e-5, gradient: 2e-5 },
            },
            _ => Noise { energy: 0.01 * conv, gradient: conv },
        }
    }

    fn progress(&mut self, line: &str) {
        println!("{line}");
    }

    fn decided(&mut self, line: &str) {
        events::decision(line);
    }

    fn visited(&mut self, x: &[f64], point: &Point) {
        let molecule = self.at(x).molecule;
        (self.visit)(&molecule, point);
    }
}

/// The minimum nearest to the molecule of `request`, and the properties there.
pub fn optimize(request: &Request, geometry: &Geometry, plans: Plans, visit: Visit) -> Result<Optimized, String> {
    let targets = request.targets();
    if geometry.convergence != Convergence::VeryTight && targets.contains(&Kind::Hessian) {
        events::recommendation("second derivatives are best taken at a geometry of convergence = \"verytight\"");
    }
    let options = Options { convergence: geometry.convergence, ..Options::default() };
    let mut surface = Scf::new(request, plans, visit)?;
    events::decision(&format!(
        "optimizing the geometry (energy model: {})",
        format!("{:?}", surface.model).to_lowercase()
    ));
    let charges = request.molecule.charges();
    let mut x = request.molecule.coords_bohr.concat();
    let start = x.clone();
    let mut outcome: Option<Outcome> = None;
    for round in 0..=LOWER {
        let next = opt::minimize(&mut surface, &charges, &x, &geometry.constraints, &options)?;
        x.clone_from(&next.x);
        let next = match outcome.take() {
            None => next,
            Some(o) => Outcome {
                evaluations: o.evaluations + next.evaluations,
                check_evaluations: o.check_evaluations + next.check_evaluations,
                rebuilds: o.rebuilds + next.rebuilds,
                saddles_left: o.saddles_left + next.saddles_left,
                ..next
            },
        };
        // The solutions followed the first one: is there a lower one by now?
        surface.analysed = false;
        let (plan, values) = surface.compute(&x, &targets)?;
        let energy = values.iter().find_map(|(_, v)| if let Value::Scf(r) = v { Some(r.energy) } else { None });
        let lower = energy.is_some_and(|e| e < next.energy - (10.0 * surface.noise().energy).max(1e-6));
        if lower && round < LOWER && next.failure.is_none() {
            events::decision("  a lower SCF solution at the minimum: optimizing on its surface");
            surface.analysed = true;
            outcome = Some(next);
            continue;
        }
        let molecule = surface.at(&x).molecule;
        let [broken, formed] = opt::changed_bonds(&charges, &start, &x);
        for (what, bonds) in [("broken", &broken), ("formed", &formed)].iter().filter(|b| !b.1.is_empty()) {
            let name = |i: usize| format!("{}{i}", molecule.symbols[i]);
            let list: Vec<String> = bonds.iter().map(|&(i, j)| format!("{}-{}", name(i), name(j))).collect();
            events::warning(&format!(
                "bonds {what} since the start geometry: {}; is it still the same molecule?",
                list.join(", ")
            ));
        }
        let next = Outcome { broken, formed, ..next };
        let timings = surface.planner.timings();
        return Ok(Optimized { outcome: next, molecule, plan, values, timings, scf_iterations: surface.iterations });
    }
    unreachable!("the last round returns")
}
