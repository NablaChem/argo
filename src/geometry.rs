//! Optimization of a molecule's geometry: the optimizer (`opt`) on the energy surface of the requested
//! method. Every geometry is planned afresh, so that the planner chooses its algorithms knowing that
//! the SCF starts from earlier solutions (`hf::Restart`); only the energy model is the same for all,
//! as points of different models do not lie on one surface.
//!
//! The surface can be that of an excited state (`optimize.state`). It is chosen by its number at the first geometry, and
//! from there on by its overlap with the state at the geometry the step started from (`hf::excited::follow`), so that
//! the optimization stays with the kind of excitation when states cross. Where no state is clearly the old one (a long
//! step, or an avoided crossing, where the states mix), shorter steps are asked for; if they do not
//! help, it goes on with the best match and says so.
//!
//! The points on the cavity of a solvent turn with the molecule, from how they stand at the first geometry: only then is there
//! one smooth surface (`solvent/orientation.rs`).
//!
//! In a solvent the surface is that of a state in equilibrium with it: excitation energy, response of the orbitals and
//! gradient all have the static dielectric constant (`Speed::Static`). The states at the end, a spectrum, are vertical, with
//! the solvent's electrons alone to follow: energies there are others, and the state is found among them by its overlap.

use serde_json::json;

use crate::hf::excited::follow::{Chosen, Followed, Reference};
use crate::hf::excited::gradient::{find_again, spin_name};
use crate::hf::excited::{Excited, Spin, Spins, Wanted, davidson};
use crate::hf::{RESTARTED_ITERATIONS, Restart, ScfResult};
use crate::input::{Geometry, Molecule, Request};
use crate::opt::{self, Convergence, Noise, Options, Outcome, Point, Surface};
use crate::output::events;
use crate::planner::{Accuracy, Kind, Model, Plan, Planner, Repulsion, Shape, Value};
use crate::prop::Property;
use crate::solvent::Speed;
use crate::solvent::orientation::{Frame, Orientation};

#[cfg(test)]
#[path = "geometry_tests.rs"]
mod tests;

/// Geometries assumed when the energy model is chosen: the most common number for a molecule of some tens
/// of atoms.
const EXPECTED: usize = 30;
/// Times the optimization goes on because the SCF solution at its end was not the lowest one.
const LOWER: usize = 3;
/// States computed above the one that is followed, for those that come down.
const SPARE: usize = 2;
/// Shorter steps asked for in a row where no state is clearly the old one.
const SHORTER: usize = 3;
/// Times the grids on the cavity are made to stand anew at the end, and the angle (radian) up to which they are the same:
/// the energy changes by some 1e-3 hartree per radian at most.
const TURNED: usize = 5;
const SAME: f64 = 1e-6;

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
    /// Which excited state was optimized.
    pub state: Option<OptimizedState>,
}

/// The excited state of an optimization.
#[derive(Clone, Copy, Debug)]
pub struct OptimizedState {
    /// Its numbers at the first and the final geometry; none if it is not among the states computed there.
    pub start: usize,
    pub number: Option<usize>,
    /// Its overlap with the state followed there.
    pub overlap: f64,
    /// Its energy above the ground state on the surface it was optimized on: in a solvent in equilibrium, and not that
    /// among the states computed at the end.
    pub energy: f64,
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
    followed: Option<Follow>,
    /// SCF energies of the geometries computed for an excited state.
    ground: Vec<(Vec<f64>, f64)>,
    /// In a solvent: how the grids on the cavity follow the atoms, and how often they were made to stand anew at a
    /// geometry that had converged.
    frame: Frame,
    turned: usize,
}

/// The excited state an optimization is on.
struct Follow {
    /// Its number at the first geometry.
    start: usize,
    /// Its place among the states of its spin, once known.
    rank: usize,
    /// The state at the geometry the steps start from, and at those tried from there.
    known: Vec<Known>,
    /// Shorter steps asked for in a row, and whether the last point is a reason for one more.
    asked: usize,
    doubtful: bool,
}

/// The state at a geometry.
struct Known {
    x: Vec<f64>,
    /// Its place among the states of its spin.
    rank: usize,
    /// Its energy above the ground state.
    energy: f64,
    reference: Reference,
}

impl Follow {
    fn new(start: usize) -> Follow {
        Follow { start, rank: start, known: Vec::new(), asked: 0, doubtful: false }
    }

    /// The steps start from `x` now: only the state there is known from here on.
    fn stands_at(&mut self, x: &[f64]) {
        if let Some(i) = self.known.iter().rposition(|k| k.x == x) {
            self.known = vec![self.known.swap_remove(i)];
            self.rank = self.known[0].rank;
        }
    }

    /// The state where the steps start.
    fn old(&self) -> Option<&Reference> {
        self.known.first().map(|k| &k.reference)
    }

    /// The states to compute on the way, in equilibrium with a solvent: once its spin is known only those of it, as the others cannot be it.
    fn wanted(&self, asked: Wanted) -> Wanted {
        let spins = match self.old().map(Reference::spin) {
            None => asked.spins,
            Some(Spin::Singlet) => Spins::Singlet,
            Some(Spin::Triplet) => Spins::Triplet,
            Some(Spin::Mixed) => Spins::Mixed,
        };
        Wanted { count: self.rank + SPARE, spins, speed: Speed::Static, ..asked }
    }

    /// Takes note of the state `chosen` at `x`.
    fn learn(&mut self, x: &[f64], chosen: &Chosen, reference: &Reference) {
        self.doubtful = chosen.doubtful() && self.asked < SHORTER;
        if self.doubtful {
            self.asked += 1;
            let [own, other] = chosen.overlaps.expect("compared");
            events::decision(&format!(
                "  no state is clearly the one followed (overlaps {own:.2} and {other:.2}): trying a shorter step"
            ));
            return;
        }
        if chosen.doubtful() {
            let [own, other] = chosen.overlaps.expect("compared");
            events::warning(&format!(
                "two states mix here (an avoided crossing), and shorter steps do not tell them apart: going on with the \
                 one more like the state followed (overlap {own:.2}, the other {other:.2}); check that it is the one meant"
            ));
        }
        self.asked = 0;
        if chosen.overlaps.is_none() {
            let spin = spin_name(chosen.state.spin);
            events::decision(&format!(
                "following {spin}state {}, {:.4} hartree above the ground state",
                self.start, chosen.state.energy
            ));
            if chosen.degenerate > 1 {
                events::warning(&format!(
                    "state {} is one of {} of the same energy: following the component with the largest excitation \
                     between two basis functions; the molecule may distort in another direction with the others",
                    self.start, chosen.degenerate
                ));
            }
        } else if chosen.rank != self.rank {
            let spin = spin_name(chosen.state.spin);
            events::decision(&format!(
                "  states crossed: the one followed was number {} of the {spin}states and is now number {}",
                self.rank, chosen.rank
            ));
        }
        self.rank = chosen.rank;
        let (x, reference) = (x.to_vec(), reference.clone());
        self.known.push(Known { x, rank: chosen.rank, energy: chosen.state.energy, reference });
    }
}

/// Whether there are plans for the optimization `request` asks for; if not, why.
pub fn check(request: &Request, plans: Plans) -> Result<(), String> {
    model(request, plans).map(drop)
}

/// What the first geometry is computed from and for.
pub fn first(request: &Request) -> Result<(Vec<(Kind, Shape)>, Vec<Kind>), String> {
    let mut given = request.given()?;
    let Some(state) = request.geometry.as_ref().and_then(|g| g.state) else {
        return Ok((shapes(&given), request.targets()));
    };
    with_states(&mut given, Follow::new(state).wanted(request.excited.expect("states")));
    let mut given = shapes(&given);
    given.push((Kind::Followed, Shape::Followed));
    Ok((given, walk(true).to_vec()))
}

/// What a geometry on the way is computed for.
fn walk(state: bool) -> &'static [Kind] {
    if state { &[Kind::Scf, Kind::RelaxedState, Kind::StateGradient] } else { &[Kind::Scf, Kind::Gradient] }
}

/// `given` with other states wanted.
fn with_states(given: &mut [(Kind, Value)], wanted: Wanted) {
    for (_, v) in given.iter_mut() {
        if let Value::StatesWanted(w) = v {
            *w = wanted;
        }
    }
}

fn positions(x: &[f64]) -> Vec<[f64; 3]> {
    x.chunks(3).map(|r| [r[0], r[1], r[2]]).collect()
}

fn shapes(given: &[(Kind, Value)]) -> Vec<(Kind, Shape)> {
    given.iter().map(|(k, v)| (*k, v.shape())).collect()
}

/// The energy model with the least time for all geometries and the properties at the last one.
fn model(request: &Request, plans: Plans) -> Result<Model, String> {
    let state = request.geometry.as_ref().and_then(|g| g.state);
    let given = shapes(&request.given()?);
    let (first, _) = first(request)?;
    let mut restarted = given.clone();
    let nbf = given.iter().find_map(|(_, s)| if let Shape::Basis { nbf, .. } = s { Some(*nbf) } else { None });
    let nocc = request.molecule.nalpha();
    let nbf = nbf.expect("a basis is given");
    let density = Shape::Density { nbf, nocc, rank: nocc, scf_iterations: RESTARTED_ITERATIONS };
    restarted.push((Kind::Density, density.clone()));
    let mut later = first.clone();
    later.push((Kind::Density, density));
    let (mut best, mut why, mut unused) = (None, (false, String::new()), None);
    let hybrid = request.functional.is_some_and(|f| f.exact_exchange != 0.0);
    let mut models = vec![Repulsion::Exact, Repulsion::Fitted, Repulsion::Seminumerical];
    // (Only hybrids have edges of exact J with K on a grid.)
    models.extend(hybrid.then_some(Repulsion::ExactSeminumerical));
    for repulsion in models {
        let model = Model { functional: request.functional, repulsion };
        // (Not every plan has a use for every forced edge: a gradient of a state only those on the way.)
        let planner = plans()?.with_model(model).with_forced_where_possible();
        let walk = walk(state.is_some());
        let total = || -> Result<(f64, Vec<&'static str>), (bool, crate::planner::NoPlan)> {
            let plans = [
                (planner.solve(&first, walk).map_err(|e| (false, e))?, 1.0),
                (planner.solve(&later, walk).map_err(|e| (true, e))?, EXPECTED as f64),
                (planner.solve(&restarted, &request.targets()).map_err(|e| (true, e))?, 1.0),
            ];
            let mut missing = planner.missing(&plans[0].0);
            missing.retain(|m| plans.iter().all(|(p, _)| !p.ids().contains(m)));
            Ok((plans.iter().map(|(p, times)| times * p.cost().time_s).sum(), missing))
        };
        match total() {
            Ok((_, missing)) if !missing.is_empty() => {
                unused = Some(crate::planner::NoPlan::unused(&missing).to_string());
            }
            Ok((t, _)) if best.is_none_or(|(b, _)| t < b) => best = Some((t, model)),
            Ok(_) => {}
            // (What is missing at the end tells more than that there is no such model.)
            Err((walks, e)) if walks || !why.0 => why = (walks, e.to_string()),
            Err(_) => {}
        }
    }
    best.map(|b| b.1).ok_or(unused.unwrap_or(why.1))
}

impl<'a, 'e> Scf<'a, 'e> {
    pub fn new(request: &'a Request, plans: Plans<'_, 'e>, visit: Visit<'a>) -> Result<Self, String> {
        let model = model(request, plans)?;
        let planner = plans()?.with_model(model).with_forced_where_possible().with_quiet();
        let restart = Restart::default();
        let followed = request.geometry.as_ref().and_then(|g| g.state).map(Follow::new);
        Ok(Scf {
            planner,
            request,
            model,
            restart,
            analysed: false,
            iterations: vec![],
            algorithms: vec![],
            visit,
            followed,
            ground: vec![],
            frame: request.molecule.frame.clone(),
            turned: 0,
        })
    }

    fn at(&self, x: &[f64]) -> Request {
        let mut r = self.request.clone();
        r.molecule.coords_bohr = positions(x);
        r.molecule.frame = self.frame.clone();
        r
    }

    /// `targets` at `x`, from the earlier solutions if there are any; `on_the_way`, or at the final geometry.
    fn compute(&mut self, x: &[f64], targets: &[Kind], on_the_way: bool) -> Result<(Plan, Vec<(Kind, Value)>), String> {
        if self.request.solvent.is_some() && self.frame == Frame::Own {
            // One smooth surface: that of the first geometry.
            self.frame = Frame::At(positions(x).into());
        }
        let request = self.at(x);
        let make = || -> Result<Vec<(Kind, Value)>, String> {
            let mut given = request.given()?;
            let Some(f) = &self.followed else { return Ok(given) };
            let asked = request.excited.expect("an optimization of a state has some");
            if on_the_way {
                with_states(&mut given, f.wanted(asked));
                let from = f.old().map(|r| Followed::From(Box::new(r.clone())));
                given.push((Kind::Followed, Value::Followed(from.unwrap_or(Followed::Number(f.start)))));
            } else {
                // (It may have moved up. In a solvent the states of the spectrum have other energies, maybe in another order.)
                let least = f.rank + if request.solvent.is_some() { SPARE } else { 0 };
                with_states(&mut given, Wanted { count: asked.count.max(least), ..asked });
            }
            Ok(given)
        };
        let given = make()?;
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
                run(make()?)?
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
        let (_, values) = self.compute(x, walk(self.followed.is_some()), true)?;
        self.analysed = true;
        for (_, v) in &values {
            match (v, &mut self.followed) {
                (Value::Scf(r), Some(_)) => self.ground.push((x.to_vec(), r.energy)),
                (Value::RelaxedState(s), Some(f)) => f.learn(x, &s.chosen, &s.reference),
                _ => {}
            }
        }
        let Some((_, Value::Gradient { energy, gradient, .. })) = values.last() else { unreachable!() };
        Ok(Point { energy: *energy, gradient: gradient.concat() })
    }

    fn stands_at(&mut self, x: &[f64]) {
        if let Some(f) = &mut self.followed {
            f.stands_at(x);
        }
    }

    /// In a solvent the grids on the cavity follow the atoms from the geometry they started from. Where they cannot any more
    /// (the molecule was or is linear, or is another one), and at the end, they stand as they would for a molecule that is
    /// given with this geometry, so that its own energy has the minimum here.
    fn renewed(&mut self, x: &[f64], converged: bool) -> bool {
        if !matches!(self.frame, Frame::At(_)) {
            return false;
        }
        let (z, at) = (self.request.molecule.charges(), positions(x));
        let now = Orientation::of(&z, &at, &self.frame);
        let differ = converged && !now.same(&Orientation::of(&z, &at, &Frame::Own), SAME);
        if !now.worn && !(differ && self.turned < TURNED) {
            return false;
        }
        self.turned += usize::from(converged);
        self.frame = Frame::At(at.into());
        events::decision("  the points on the cavity stand anew for this geometry: going on with them");
        true
    }

    fn doubtful(&mut self) -> bool {
        self.followed.as_mut().is_some_and(|f| std::mem::take(&mut f.doubtful))
    }

    fn noise(&self) -> Noise {
        let conv = self.planner.accuracy().scf_gradient();
        match self.model.repulsion {
            Repulsion::Seminumerical | Repulsion::ExactSeminumerical => match self.planner.accuracy() {
                Accuracy::Screening => Noise { energy: 1e-4, gradient: 1e-4 },
                _ => Noise { energy: 2e-5, gradient: 2e-5 },
            },
            // (Excitation energies are linear in what the SCF leaves, their gradients in what the states' equations do.)
            _ if self.followed.is_some() => {
                Noise { energy: 0.1 * conv, gradient: davidson::residual(self.planner.accuracy()) }
            }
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

/// The solution and the excited states among `values`.
fn states(values: &[(Kind, Value)]) -> Option<(&ScfResult, &Excited)> {
    let r = values.iter().find_map(|(_, v)| if let Value::Scf(r) = v { Some(&**r) } else { None })?;
    let of = |v: &'_ Value| matches!(v, Value::Property(Property::Excited(_), _));
    match values.iter().find(|(_, v)| of(v)) {
        Some((_, Value::Property(Property::Excited(e), _))) => Some((r, e)),
        _ => None,
    }
}

impl Follow {
    /// Which of the states at the final geometry `x` it is, and says so.
    fn at_the_end(&self, request: &Request, values: &[(Kind, Value)]) -> Result<OptimizedState, String> {
        let (r, found) = states(values).ok_or("no states at the final geometry")?;
        let basis = crate::integrals::Basis::new(&request.molecule, &request.basis)?;
        let Known { reference, energy, .. } = self.known.first().ok_or("no state was followed")?;
        let chosen = find_again(reference, &basis, r, found);
        let (number, overlap) = match &chosen {
            Ok(c) => ((!c.doubtful()).then_some(c.number), c.overlaps.expect("compared")[0]),
            Err(_) => (None, 0.0),
        };
        let spin = spin_name(reference.spin());
        match number {
            Some(n) => events::decision(&format!(
                "the optimized {spin}state started as state {} and is {} state {n}",
                self.start,
                if n == self.start { "still" } else { "now" }
            )),
            None => events::warning(&format!(
                "the optimized {spin}state, state {} at the start, is not clearly one of those at the final geometry \
                 (largest overlap {overlap:.2})",
                self.start
            )),
        }
        if request.solvent.is_some() {
            let vertical = match (number, &chosen) {
                (Some(_), Ok(c)) => format!(": {:.4} hartree", c.state.energy),
                _ => String::new(),
            };
            events::decision(&format!(
                "it is {energy:.4} hartree above the ground state with the solvent in equilibrium, as optimized; the states \
                 listed are vertical, only the solvent's electrons follow them{vertical}"
            ));
        }
        Ok(OptimizedState { start: self.start, number, overlap, energy: *energy })
    }
}

/// The minimum nearest to the molecule of `request`, and the properties there.
pub fn optimize(request: &Request, geometry: &Geometry, plans: Plans, visit: Visit) -> Result<Optimized, String> {
    let targets = request.targets();
    if geometry.convergence != Convergence::VeryTight && targets.contains(&Kind::Hessian) {
        events::recommendation("second derivatives are best taken at a geometry of convergence = \"verytight\"");
    }
    if geometry.state.is_some() && targets.iter().any(|t| *t != Kind::Scf && *t != Kind::ExcitedStates) {
        events::warning(
            "the properties are those of the ground state at the geometry of the excited state; vibrations are not \
             meaningful there, as it is no minimum of the ground state",
        );
    }
    let options = Options { convergence: geometry.convergence, ..Options::default() };
    let mut surface = Scf::new(request, plans, visit)?;
    events::decision(&format!(
        "optimizing the geometry{} (energy model: {})",
        geometry.state.map_or(String::new(), |n| format!(" of excited state {n}")),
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
        surface.stands_at(&x);
        if let Frame::At(reference) = &mut surface.frame {
            // (The same to rounding, unless it did not converge.)
            *reference = positions(&x).into();
        }
        let (plan, values) = surface.compute(&x, &targets, false)?;
        let energy = values.iter().find_map(|(_, v)| if let Value::Scf(r) = v { Some(r.energy) } else { None });
        // (Of an excited state it is the ground state that has to be the lowest solution.)
        let before = match surface.followed {
            None => next.energy,
            Some(_) => surface.ground.iter().rev().find(|g| g.0 == x).map_or(f64::NEG_INFINITY, |g| g.1),
        };
        let lower = energy.is_some_and(|e| e < before - (10.0 * surface.noise().energy).max(1e-6));
        if lower && round < LOWER && next.failure.is_none() {
            events::decision("  a lower SCF solution at the minimum: optimizing on its surface");
            surface.analysed = true;
            outcome = Some(next);
            continue;
        }
        let molecule = Molecule { frame: request.molecule.frame.clone(), ..surface.at(&x).molecule };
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
        let state = surface.followed.as_ref().map(|f| f.at_the_end(&surface.at(&x), &values)).transpose()?;
        let scf_iterations = surface.iterations;
        return Ok(Optimized { outcome: next, molecule, plan, values, timings, scf_iterations, state });
    }
    unreachable!("the last round returns")
}
