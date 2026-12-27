//! The optimization: trust-region steps on the quadratic model, and what to do when they fail.

use super::constraints::{Active, MET, free_part, settle};
use super::coords::Coords;
use super::linalg::{angle, axpy, dot, max_abs, minus, norm, rms, scaled};
use super::minimum::{self, Minimum, Nature};
use super::model::{History, Linear, Model, Seen};
use super::step::{Free, place};
use super::{Constraint, Coordinates, Internal, Options, Outcome, Surface};
use crate::papers::{Paper, used};

/// Trust radius: the length of a step in the internal coordinates together (bohr, radian). It grows with
/// the size of the molecule beyond this many atoms, since steps in its parts add up.
const RADIUS: f64 = 0.3;
const LARGEST: f64 = 1.0;
const ATOMS: f64 = 12.0;

/// Steps rejected in a row, and evaluations without progress, that count as a stall.
const REJECTED: usize = 4;
const IDLE: usize = 15;

/// Length of the step after one to a point of another surface, relative to that.
const SHORTER: f64 = 0.3;

/// Evaluations at most, more for molecules with more coordinates than this.
const LIMIT: usize = 300;

/// Saddle points left at most, and the displacements tried to leave one (bohr, largest component).
const SADDLES: usize = 5;
const LEAVE: [f64; 3] = [0.3, 0.15, 0.07];

/// What was done about stalls so far.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Remedy {
    None,
    /// Internal coordinates chosen anew, the model forgotten.
    Rebuilt,
    Cartesian,
    /// Cartesian coordinates, the model forgotten.
    CartesianAgain,
}

/// Minimizes the energy of atoms with nuclear charges `charges` from the geometry `x`. An error is one
/// of the surface or of the constraints; an optimization that does not converge is an outcome.
pub fn minimize(
    surface: &mut dyn Surface,
    charges: &[u32],
    x: &[f64],
    constraints: &[Constraint],
    options: &Options,
) -> Result<Outcome, String> {
    assert_eq!(x.len(), 3 * charges.len());
    let constraints = settle(constraints, x)?;
    let mut run = Run::new(surface, charges, x, &constraints, options)?;
    let failure = run.converge()?;
    let failure = match (failure, run.undefined()) {
        (Some(why), Some(what)) => Some(format!("{why}; {what}")),
        (why, what) => why.or(what),
    };
    Ok(run.outcome(failure))
}

struct Run<'a> {
    /// The geometry it started from.
    start: Vec<f64>,
    surface: &'a mut dyn Surface,
    charges: &'a [u32],
    constraints: &'a [Constraint],
    options: &'a Options,
    history: History,
    /// The best point: where the next step starts.
    current: usize,
    coords: Coords,
    /// Of the points of the history, in the coordinates.
    linear: Vec<Option<Linear>>,
    remedy: Remedy,
    radius: f64,
    rejected: usize,
    idle: usize,
    evaluations: usize,
    check_evaluations: usize,
    rebuilds: usize,
    minimum: Option<Minimum>,
    saddles_left: usize,
}

impl<'a> Run<'a> {
    fn new(
        surface: &'a mut dyn Surface,
        charges: &'a [u32],
        x: &[f64],
        constraints: &'a [Constraint],
        options: &'a Options,
    ) -> Result<Run<'a>, String> {
        let coords = Coords::build(charges, x, constraints, None);
        if !constraints.is_empty() {
            used(&[Paper::WangSong2016]);
        }
        let mut run = Run {
            start: x.to_vec(),
            surface,
            charges,
            constraints,
            options,
            history: History::default(),
            current: 0,
            coords,
            linear: Vec::new(),
            remedy: Remedy::None,
            radius: 0.0,
            rejected: 0,
            idle: 0,
            evaluations: 0,
            check_evaluations: 0,
            rebuilds: 0,
            minimum: None,
            saddles_left: 0,
        };
        run.radius = run.scale() * RADIUS;
        run.evaluate(x.to_vec())?.ok_or("there is nothing to compare the first geometry with")?;
        if options.coordinates == Coordinates::Cartesian {
            run.to_cartesian();
        }
        Ok(run)
    }

    /// A held torsion without meaning at the current geometry. (Close to that its derivatives are as large
    /// as any gradient: it seems converged.)
    fn undefined(&self) -> Option<String> {
        let x = &self.here().x;
        let bent = |i, j, k| (5.0..175.0).contains(&angle(x, i, j, k).to_degrees());
        for c in self.constraints {
            if let Internal::Dihedral(i, j, k, l) = c.what
                && !(bent(i, j, k) && bent(j, k, l))
            {
                return Some(format!(
                    "the fixed dihedral of {:?} is undefined where three of its atoms are in line",
                    c.what.atoms()
                ));
            }
        }
        None
    }

    /// Evaluations at most.
    fn limit(&self) -> usize {
        self.options.max_evaluations.unwrap_or(LIMIT.max(3 * self.charges.len()))
    }

    fn scale(&self) -> f64 {
        (self.charges.len() as f64 / ATOMS).sqrt().max(1.0)
    }

    fn cartesian(&self) -> bool {
        matches!(self.remedy, Remedy::Cartesian | Remedy::CartesianAgain)
    }

    fn here(&self) -> &Seen {
        &self.history.points[self.current]
    }

    /// Energy and gradient at `x`: the number of the new point; none if it is one of another surface.
    fn evaluate(&mut self, x: Vec<f64>) -> Result<Option<usize>, String> {
        if let Some(here) = self.history.points.get(self.current) {
            self.surface.stands_at(&here.x);
        }
        let p = self.surface.evaluate(&x)?;
        self.evaluations += 1;
        if self.surface.doubtful() {
            return Ok(None);
        }
        if !p.energy.is_finite() || !p.gradient.iter().all(|g| g.is_finite()) {
            return Err("the energy or its gradient is not a number".into());
        }
        self.surface.visited(&x, &p);
        self.history.points.push(Seen { x, energy: p.energy, gradient: p.gradient });
        Ok(Some(self.history.points.len() - 1))
    }

    /// B at the current point, and the model from all points.
    fn model(&mut self) -> Model {
        let noise = self.surface.noise().gradient;
        let model = Model::new(&self.coords, &self.history, &mut self.linear, noise, self.constraints);
        if self.linear[self.current].is_none() {
            self.linear[self.current] =
                Some(Linear::new(&self.coords, &self.history.points[self.current], self.constraints));
        }
        model
    }

    /// Coordinates for the current geometry, the present ones if they still fit.
    fn refresh(&mut self) {
        if self.cartesian() {
            return;
        }
        let new = Coords::build(self.charges, &self.here().x, self.constraints, Some(&self.coords));
        if !new.same(&self.coords) {
            self.rebuilds += 1;
            self.surface.decided(&format!("  coordinates chosen anew: {}", describe(&new)));
            self.coords = new;
            self.linear.clear();
        }
    }

    /// Cartesian coordinates from here on, with what is known of the curvature.
    fn to_cartesian(&mut self) {
        let x = self.here().x.clone();
        let model = self.model();
        let mut h = model.cartesian(self.linear[self.current].as_ref().expect("made with the model"));
        // Motions the internal coordinates do not see (rigid ones here, others elsewhere) need some.
        for i in 0..x.len() {
            h[(i, i)] += 1e-3;
        }
        self.remedy = Remedy::Cartesian;
        self.coords = Coords::cartesian(self.charges.len(), h);
        self.forget();
    }

    /// Starts the history again at the current point.
    fn forget(&mut self) {
        let here = self.here().clone();
        self.history = History { points: vec![here], steps: Vec::new() };
        self.current = 0;
        self.linear.clear();
    }

    /// Goes on from the current geometry on another surface, if the surface wants to.
    fn renew(&mut self, converged: bool) -> Result<bool, String> {
        let x = self.here().x.clone();
        if !self.surface.renewed(&x, converged) {
            return Ok(false);
        }
        // (Doubts about the state are for steps, and this is none.)
        if let Some(new) = self.evaluate(x)? {
            self.current = new;
        }
        self.forget();
        Ok(true)
    }

    /// The next remedy for a stall; `false` if there is none left.
    fn remedy(&mut self, why: &str) -> bool {
        let next = match self.remedy {
            Remedy::None => Remedy::Rebuilt,
            Remedy::Rebuilt => Remedy::Cartesian,
            Remedy::Cartesian => Remedy::CartesianAgain,
            Remedy::CartesianAgain => return false,
        };
        match next {
            Remedy::Cartesian => {
                self.surface.decided(&format!("  {why}: Cartesian coordinates from here on"));
                self.to_cartesian();
            }
            _ => {
                self.surface.decided(&format!("  {why}: starting again from here"));
                let x = self.here().x.clone();
                if next == Remedy::Rebuilt {
                    self.coords = Coords::build(self.charges, &x, self.constraints, None);
                    self.rebuilds += 1;
                }
                self.forget();
            }
        }
        self.remedy = next;
        (self.rejected, self.idle) = (0, 0);
        self.radius = 0.3 * self.scale() * RADIUS;
        true
    }

    /// Runs to convergence; else returns what kept it from converging.
    fn converge(&mut self) -> Result<Option<String>, String> {
        let limits = self.options.convergence.thresholds();
        let noise = self.surface.noise();
        self.surface.progress(&format!("  {}", describe(&self.coords)));
        // Lowest energy and gradient an idle evaluation is measured by.
        let mut best = (f64::INFINITY, f64::INFINITY, f64::INFINITY);
        loop {
            self.refresh();
            let here = self.here().clone();
            let active = Active::new(self.constraints, &here.x);
            let violation = active.violation(&here.x);
            let lambda = active.multipliers(&here.x, &here.gradient);
            let model = self.model();
            let linear = self.linear[self.current].as_ref().expect("made with the model");
            let free = Free::new(linear, model.cartesian(linear), active.blocked(&here.x));
            let left = free_part(free.blocked(), &here.gradient);
            let off = max_abs(&violation);
            let ideal = free.step(&here.x, &here.gradient, &active, &violation, f64::INFINITY);
            let work = |y: &[f64]| dot(&lambda, &minus(&active.violation(y), &violation));
            let ideal_x = axpy(&here.x, 1.0, &ideal.dx);
            let gain = predicted(&self.coords, linear, &model, &here.x, &ideal_x) + work(&ideal_x);

            let small = max_abs(&left) < limits.max_gradient && rms(&left) < limits.rms_gradient;
            let near =
                max_abs(&ideal.dx) < limits.max_step && rms(&ideal.dx) < limits.rms_step && gain.abs() < limits.energy;
            // Along soft motions a tiny gradient still promises a visible step, which changes nothing.
            let tiny = max_abs(&left) < 0.1 * limits.max_gradient && gain.abs() < limits.energy;
            if off < 10.0 * MET && small && (near || tiny) {
                if self.renew(true)? {
                    best = (f64::INFINITY, f64::INFINITY, f64::INFINITY);
                    continue;
                }
                if !self.options.check_minimum {
                    return Ok(None);
                }
                if self.settled(&free, &active, &lambda)? {
                    return Ok(None);
                }
                best = (f64::INFINITY, f64::INFINITY, f64::INFINITY);
                continue;
            }

            if self.evaluations >= self.limit() {
                return Ok(Some(format!("not converged after {} geometries", self.evaluations)));
            }
            // Progress: a lower energy, a clearly smaller gradient, or a constraint closer to its target.
            let progress = if off > MET {
                off < 0.99 * best.2
            } else {
                here.energy < best.0 - limits.energy.max(noise.energy) || max_abs(&left) < 0.7 * best.1
            };
            if progress {
                // On the way to a target, energy and gradient are no measure for those at the target.
                best = if off > MET {
                    (f64::INFINITY, f64::INFINITY, best.2.min(off))
                } else {
                    (best.0.min(here.energy), best.1.min(max_abs(&left)), best.2.min(off))
                };
                self.idle = 0;
            }
            let stalled = if self.rejected >= REJECTED {
                Some("every step goes uphill")
            } else if self.idle >= IDLE {
                Some("no progress")
            } else {
                None
            };
            if let Some(why) = stalled {
                if max_abs(&left) < 5.0 * noise.gradient {
                    return Ok(Some(format!(
                        "the gradient ({:.1e}) is as small as the errors of the gradient ({:.1e}) allow, but not converged: \
                         ask for a higher accuracy or looser convergence",
                        max_abs(&left),
                        noise.gradient
                    )));
                }
                if !self.remedy(why) {
                    return Ok(Some(format!("stalled: {why}, in Cartesian coordinates too")));
                }
                continue;
            }

            // Shorter steps until the atoms can be moved along one.
            let mut moved = None;
            for _ in 0..8 {
                let trial = free.step(&here.x, &here.gradient, &active, &violation, self.radius);
                if let Some(x) = place(&self.coords, self.charges, &active, &here.x, &trial.dx, trial.share) {
                    moved = Some((trial, x));
                    break;
                }
                self.radius *= 0.5;
            }
            let Some((trial, x)) = moved else {
                if !self.remedy("the atoms cannot follow the coordinates") {
                    return Ok(Some("stalled: no step is possible".into()));
                }
                continue;
            };
            let expected = predicted(&self.coords, linear, &model, &here.x, &x) + work(&x);
            let length = norm(&self.coords.differences(&self.coords.values(&x), &linear.values));
            let Some(new) = self.evaluate(x)? else {
                self.radius = SHORTER * length;
                continue;
            };
            self.history.steps.push((self.current, new));
            self.idle += 1;
            let change = self.history.points[new].energy - here.energy;
            let driven = off > MET;
            let accepted = self.judge(change, expected, length, trial.cut, driven, noise.energy);
            self.surface.progress(&format!(
                "  geometry {:>3}  E={:.10}  dE={change:+.2e} (expected {expected:+.2e})  gradient {:.1e}  step {length:.3}{}",
                self.evaluations,
                self.history.points[new].energy,
                max_abs(&self.history.points[new].gradient),
                if accepted { "" } else { "  rejected" }
            ));
            if accepted {
                self.current = new;
                self.rejected = 0;
                if self.renew(false)? {
                    best = (f64::INFINITY, f64::INFINITY, f64::INFINITY);
                }
            } else {
                self.rejected += 1;
            }
        }
    }

    /// Whether a step that changed the energy by `change` is kept; adapts the trust radius.
    fn judge(&mut self, change: f64, expected: f64, length: f64, cut: bool, driven: bool, noise: f64) -> bool {
        let largest = LARGEST * self.scale();
        let differs = (change - expected).abs() / expected.abs().max(10.0 * noise).max(1e-7);
        if driven {
            // The energy may rise on the way to a target: only the model's error counts.
            if differs > 1.0 {
                self.radius = (0.5 * length).max(0.02);
            } else if differs < 0.3 && cut {
                self.radius = (2.0 * length).clamp(self.radius, largest);
            }
            return true;
        }
        // Changes within the errors say nothing.
        if change.abs() <= 2.0 * noise && expected.abs() <= 10.0 * noise {
            return true;
        }
        if change > 0.0 {
            self.radius = 0.5 * length;
            return false;
        }
        let ratio = change / expected.min(-1e-300);
        if ratio < 0.25 {
            self.radius = 0.5 * length;
        } else if (0.75..1.25).contains(&ratio) && cut {
            self.radius = (2.0 * length).clamp(self.radius, largest);
        }
        true
    }

    /// Checks the stationary point. `false` if it was a saddle point and the optimization goes on
    /// below it.
    fn settled(&mut self, free: &Free, active: &Active, lambda: &[f64]) -> Result<bool, String> {
        self.surface.progress("  converged; is it a minimum?");
        let here = self.here().clone();
        let check =
            minimum::check(self.surface, &here.x, &here.gradient, &free.whitening(), free.blocked(), active, lambda)?;
        self.check_evaluations += check.evaluations;
        self.minimum = Some(check.minimum);
        self.surface.progress(&format!(
            "  {} (lowest curvature found {:+.1e} hartree/bohr²)",
            match check.minimum.nature {
                Nature::Minimum => "a minimum",
                Nature::Saddle => "a saddle point",
                Nature::Flat => "flat: a minimum or not within the errors of the gradients",
            },
            check.minimum.curvature
        ));
        if check.minimum.nature != Nature::Saddle || self.saddles_left == SADDLES {
            return Ok(true);
        }
        let direction = scaled(&check.direction, 1.0 / max_abs(&check.direction));
        // (The internal coordinates may not be defined there. They are chosen again afterwards.)
        let cartesian = Coords::cartesian(self.charges.len(), faer::Mat::zeros(0, 0));
        for length in LEAVE {
            for sign in [1.0, -1.0] {
                if self.evaluations >= self.limit() {
                    return Ok(true);
                }
                let dx = scaled(&direction, sign * length);
                let Some(x) = place(&cartesian, self.charges, active, &here.x, &dx, 1.0) else { continue };
                let Some(new) = self.evaluate(x)? else { continue };
                if self.history.points[new].energy < here.energy - self.surface.noise().energy {
                    self.surface.decided("  a saddle point: leaving it downhill");
                    self.saddles_left += 1;
                    // The model knows nothing of the negative curvature: it starts again.
                    self.current = new;
                    self.forget();
                    (self.rejected, self.idle) = (0, 0);
                    self.radius = self.scale() * RADIUS;
                    self.minimum = None;
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    fn outcome(self, failure: Option<String>) -> Outcome {
        let here = self.here();
        let constraints = self
            .constraints
            .iter()
            .map(|c| {
                let p = super::coords::Primitive::from(c.what);
                (p.value(&here.x), 0.0)
            })
            .collect::<Vec<_>>();
        // The force of a constraint held by its own coordinate (none for an angle held linear).
        let active = Active::new(self.constraints, &here.x);
        let lambda = active.multipliers(&here.x, &here.gradient);
        let forces = if lambda.len() == constraints.len() { lambda } else { vec![0.0; constraints.len()] };
        let [broken, formed] = Coords::changed_bonds(self.charges, &self.start, &here.x);
        Outcome {
            broken,
            formed,
            x: here.x.clone(),
            energy: here.energy,
            gradient: here.gradient.clone(),
            failure,
            evaluations: self.evaluations,
            check_evaluations: self.check_evaluations,
            coordinates: if self.cartesian() { Coordinates::Cartesian } else { Coordinates::Internal },
            rebuilds: self.rebuilds,
            constraints: constraints.iter().zip(forces).map(|(c, f)| (c.0, f)).collect(),
            minimum: self.minimum,
            saddles_left: self.saddles_left,
        }
    }
}

/// Bonds at `from` that are none at `to`, and new ones there.
pub fn changed_bonds(charges: &[u32], from: &[f64], to: &[f64]) -> [Vec<(usize, usize)>; 2] {
    Coords::changed_bonds(charges, from, to)
}

/// Energy change of the model from `x` to `y`, without the work against the constraints.
fn predicted(coords: &Coords, linear: &Linear, model: &Model, x: &[f64], y: &[f64]) -> f64 {
    debug_assert_eq!(x.len(), y.len());
    let s = coords.differences(&coords.values(y), &linear.values);
    dot(&linear.gradient, &s) + 0.5 * dot(&s, &model.times(&s))
}

fn describe(c: &Coords) -> String {
    format!("{} internal coordinates of {} bonds and {} contacts", c.primitives.len(), c.bonds.len(), c.contacts.len())
}
