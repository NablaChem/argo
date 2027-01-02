//! The SCF iteration, one for every reference (what they do differently is in `reference.rs`) and
//! for every J/K build (`Builds` says how each kind of integrals is used).
//!
//! An iteration builds J and K, the Fock matrices and the commutator, and then does what
//! [`Control`] decides from these numbers: extrapolate (DIIS), go on with second-order steps, check
//! the stability of a converged solution, converge a soft one further, or stop.

use std::sync::Arc;

use crate::papers::{Paper, used};
use faer::Mat;

use super::determinant::{Determinant, Jk, Known, Surroundings, minus};
use super::diis::Diis;
use super::linalg::{eigh, max_abs, side_by_side, split};
use super::orbitals::{Orbitals, weight};
use super::pair_repulsion::Centers;
use super::reference::Occupation;
use super::restart::Guess;
use super::second_order::{self, Curvature, Integrals};
use super::{ScfResult, jk_snk};
use crate::input::{Molecule, Reference};
use crate::integrals::Basis;
use crate::planner::{RunCtx, Value};
use crate::xc::Functional;

pub(super) const MAX_ITER: usize = 128;
/// Stability analyses of converged solutions at most (each unstable one is left and the SCF goes
/// on; after the last it is an error). Ozone's cation (ROHF) leaves three saddle points before its
/// minimum.
pub(super) const MAX_STABILITY_CHECKS: usize = 8;
/// J and K are built from the density change since the previous iteration (they are linear in
/// the density), which lets integral screening tighten as the SCF converges; every REBUILD
/// iterations they are rebuilt from the full density to stop screening errors accumulating.
pub(super) const REBUILD: usize = 8;
pub(super) const DIIS_SPACE: usize = 8;

/// Bytes of the matrices an SCF of `channels` channels holds: DIIS's and those of an iteration.
pub(crate) fn matrices_bytes(nbf: usize, channels: usize) -> u64 {
    ((2 * DIIS_SPACE + 8) * channels * nbf * nbf * 8) as u64
}

/// J and K may be built with an error of this share of the previous iteration's commutator.
const TOLERANCE_SHARE: f64 = 0.01;

/// DIIS that stalls with a commutator below this many times the threshold is close enough to a
/// stationary point to ask whether it is a saddle point.
const STALLED_CLOSE: f64 = 10.0;

/// Second-order steps from beyond a barrier ([`second_order::beyond_barrier`]) go on to this gradient:
/// they are to leave the higher minimum behind, and DIIS converges the rest. (To convergence they
/// took 46 steps for iron, most of them along a mode of the lower solution almost without curvature.)
const BEYOND_GRADIENT: f64 = 1e-4;

/// How the next J/K build of an SCF is made.
struct Build {
    /// From the full density, not from the change since the previous build.
    full: bool,
    tolerance: f64,
    /// Accurate enough to accept convergence at the threshold asked about.
    accurate: bool,
    /// The builds so far were on the coarse grid, and this one is on the fine one.
    replaces: bool,
}

/// Which builds an SCF makes from full densities, and how accurately:
///
/// - exact integrals, and all linear builds: changes of the density, with a full build every [`REBUILD`] iterations;
/// - fitted integrals: full builds, less accurate far from convergence (J/K errors well below the
///   current commutator do not slow convergence; such builds are not accumulated);
/// - seminumerical K: changes of the density, on the coarse grid as long as what they add up to
///   since the last full build on the fine grid leaves no more in the commutator than its threshold allows
///   (`change`). That full build is made as soon as the density's last step was that small, so the rest of the way is
///   likely to stay within it, and again if it did not. With a single grid it is the first.
struct Builds {
    kind: BuildKind,
    /// Densities of the last build on the fine grid.
    fine: Option<Vec<Mat<f64>>>,
    /// Densities of the previous iteration.
    previous: Option<Vec<Mat<f64>>>,
}

#[derive(PartialEq)]
enum BuildKind {
    Exact,
    Fitted,
    Seminumerical { change: f64 },
}

impl Builds {
    fn new(ints: Integrals) -> Builds {
        let kind = match ints {
            Integrals::Exact | Integrals::Changes(_) => BuildKind::Exact,
            Integrals::Seminumerical { change, .. } => BuildKind::Seminumerical { change },
            _ => BuildKind::Fitted,
        };
        let mut builds = Builds { kind, fine: None, previous: None };
        if let Some(known) = ints.known() {
            builds.resume(&known.d);
        }
        builds
    }

    /// Goes on from densities `d` whose J and K are known, on the fine grid.
    fn resume(&mut self, d: &[Mat<f64>]) {
        (self.fine, self.previous) = (Some(d.to_vec()), Some(d.to_vec()));
    }

    /// The build of `d` (per spin) in iteration `iter`, after a commutator of `err`.
    fn next(&mut self, iter: usize, err: f64, conv: f64, d: &[Mat<f64>]) -> Build {
        match self.kind {
            BuildKind::Exact => {
                Build { full: (iter - 1) % REBUILD == 0, tolerance: 0.0, accurate: true, replaces: false }
            }
            BuildKind::Fitted => {
                let tolerance = (TOLERANCE_SHARE * err).min(1.0);
                Build { full: true, tolerance, accurate: tolerance < 0.1 * conv, replaces: false }
            }
            BuildKind::Seminumerical { change } => {
                let within = |from: &Option<Vec<Mat<f64>>>| match from {
                    Some(from) => from.iter().zip(d).all(|(f, d)| max_abs(&(d - f)) <= change),
                    None => change == f64::INFINITY,
                };
                let near = self.fine.is_some() && within(&self.fine);
                let refine = !near && within(&self.previous);
                let replaces = refine && self.previous.is_some();
                self.previous = Some(d.to_vec());
                if refine {
                    self.fine = Some(d.to_vec());
                }
                let tolerance = if refine { 0.0 } else { jk_snk::COARSE_TOLERANCE };
                Build { full: refine, tolerance, accurate: near || refine, replaces }
            }
        }
    }
}

/// What an SCF does after an iteration whose solution has not converged.
#[derive(Debug, PartialEq)]
enum Step {
    /// DIIS.
    Extrapolate,
    /// Second-order steps to convergence: DIIS has stalled.
    Newton,
    GiveUp,
}

/// How an SCF goes on from a converged solution with an unstable direction.
#[derive(Debug, PartialEq)]
enum Leave {
    /// Down along the direction, then DIIS.
    Diis,
    /// Down along the direction, then second-order steps, which only go further down: DIIS came
    /// back to a saddle point (stretched N₂, triplet ROHF, issue #23: again and again).
    Newton,
    /// Not at all: second-order steps found nothing lower either. It is a minimum with a zero mode,
    /// whose curvature the errors of the grids make slightly negative.
    Stay,
}

/// Whether an SCF analyses the stability of its solution.
#[derive(Clone, Copy)]
pub(crate) enum Analysis {
    /// It starts at an analysed solution, or another SCF goes on from its own.
    Skip,
    Run,
    /// It starts at a soft minimum of this energy. A slightly negative curvature found there again
    /// is that of the zero mode ([`Leave::Stay`]).
    Soft(f64),
}

/// Decides how the SCF goes on, from the numbers of its iterations alone.
struct Control {
    /// Threshold of the commutator.
    conv: f64,
    /// Closed shells of a smaller gap have their stability analysed ([`second_order::closed_gap`]).
    small: f64,
    /// Whether the stability of the solution has still to be analysed.
    analyse: bool,
    /// Stability analyses run.
    checks: usize,
    /// A minimum with a mode almost without curvature (see [`second_order::SOFT`]).
    soft: bool,
    /// The threshold is that of soft minima already.
    tightened: bool,
    /// Lowest energy of the saddle points (and of minima behind a low barrier) left, and whether second-order steps followed the last.
    left: Option<(f64, bool)>,
    /// Commutator and energy of every iteration since the last restart.
    history: Vec<(f64, f64)>,
}

impl Control {
    fn new(conv: f64, small: f64, analysis: Analysis) -> Control {
        let left = match analysis {
            Analysis::Soft(energy) => Some((energy, true)),
            _ => None,
        };
        let analyse = !matches!(analysis, Analysis::Skip);
        Control { conv, small, analyse, checks: 0, soft: false, tightened: false, left, history: Vec::new() }
    }

    /// Whether a converged solution with this gap ([`Occupation::gap`]) needs a stability analysis.
    /// Once a saddle point was left, the gap says nothing: the next solution (stretched N₂, a gap of
    /// 0.5 and a zero mode) is checked too.
    fn in_doubt(&self, gap: Option<f64>) -> bool {
        self.analyse && (self.checks > 0 || gap.is_none_or(|gap| gap < self.small))
    }

    /// The solution is a minimum whose lowest curvature is this: no further analysis.
    fn minimum(&mut self, lowest: f64) {
        self.analyse = false;
        self.soft |= lowest < second_order::SOFT;
    }

    /// The solution of this energy is no lower than one that was left.
    fn left_before(&self, energy: f64) -> bool {
        self.left.is_some_and(|(left, _)| energy > left - second_order::ENERGY_NOISE)
    }

    /// The solution of this energy has the negative curvature `lowest`.
    fn unstable(&mut self, energy: f64, lowest: f64) -> Leave {
        let leave = match self.left {
            Some((left, newton)) if energy > left - second_order::ENERGY_NOISE => {
                if newton && lowest > -second_order::SOFT { Leave::Stay } else { Leave::Newton }
            }
            _ => Leave::Diis,
        };
        let left = self.left.map_or(energy, |(left, _)| left.min(energy));
        self.left = Some((left, leave == Leave::Newton));
        leave
    }

    /// Whether a converged solution is final. If not, it is a soft minimum, and the threshold is
    /// now that of one.
    fn finished(&mut self) -> bool {
        if !self.soft || self.tightened {
            return true;
        }
        (self.conv, self.tightened) = (second_order::soft_convergence(self.conv), true);
        false
    }

    fn next(&mut self, err: f64, energy: f64, enuc: f64) -> Step {
        self.history.push((err, energy));
        if self.history.len() >= MAX_ITER {
            Step::GiveUp
        } else if second_order::stalled(&self.history, enuc) {
            Step::Newton
        } else {
            Step::Extrapolate
        }
    }
}

/// What an SCF starts from.
pub(crate) enum First<'a> {
    /// A total density, shared evenly by the channels.
    Total(&'a Mat<f64>),
    /// The densities of a solution at another geometry.
    Restart(&'a Guess),
}

impl<'a> First<'a> {
    pub fn of(value: &'a Value) -> First<'a> {
        match value {
            Value::Guess(g) => First::Restart(g),
            _ => First::Total(value.mat()),
        }
    }

    /// The analysis of the first solution of this functional (none: Hartree-Fock): none if it comes from one that was
    /// analysed. (A minimum of another functional's energy may be a saddle point of this one's.)
    pub fn analysis(&self, functional: Option<&Functional>) -> Analysis {
        match self {
            First::Restart(g) if g.analysed && g.functional == functional => Analysis::Skip,
            _ => Analysis::Run,
        }
    }

    fn densities(&self, channels: usize) -> Vec<Mat<f64>> {
        match self {
            First::Total(d) => (0..channels).map(|_| *d * faer::Scale(0.5 * weight(channels))).collect(),
            First::Restart(g) => g.densities.clone(),
        }
    }
}

/// The SCF iteration from the densities `first` until the largest commutator element is below `conv`. `jk` builds J and K for the density of a channel (the total
/// one of a closed shell) or, with exact integrals, for its change since the previous build.
#[allow(clippy::too_many_arguments)]
pub(crate) fn iterate(
    ctx: &mut RunCtx,
    mol: &Molecule,
    basis: &Basis,
    s: &Mat<f64>,
    around: &Surroundings,
    x: &Mat<f64>,
    first: &First,
    conv: f64,
    ints: Integrals,
    analysis: Analysis,
    mut jk: impl FnMut(&mut RunCtx, &[&Mat<f64>]) -> Result<Vec<Jk>, String>,
) -> Result<ScfResult, String> {
    let occupation = Occupation::of(mol);
    let nocc = &occupation.nocc;
    match mol.reference {
        Reference::Restricted => used(&[Paper::Roothaan1951, Paper::Hall1951]),
        Reference::Unrestricted => used(&[Paper::PopleNesbet1954]),
        Reference::RestrictedOpen => used(&[Paper::Roothaan1960]),
    }
    if nocc[0] > x.ncols() {
        return Err(format!("{} occupied orbitals but only {} functions", nocc[0], x.ncols()));
    }
    let det = Determinant::new(mol, around, nocc);
    let centers = Centers::new(basis, s);
    let mut control = Control::new(conv, second_order::closed_gap(around.exchange()), analysis);
    let mut builds = Builds::new(ints);
    let mut diis = Diis::new(DIIS_SPACE);
    // What builds of the whole density start from.
    let start = || ints.known().map(Known::from_exact).unwrap_or_else(|| Known::nothing(s.nrows(), nocc.len()));
    let mut built = start();
    // With K on grids: those of the last build on the fine one.
    let mut on_fine: Option<Arc<Known>> = None;
    let mut d = match ints.known() {
        Some(known) => known.d.clone(),
        None => first.densities(nocc.len()),
    };
    // The orbitals of `d` (none of the first density, but where the effective matrix needs them).
    let mut orbitals: Option<Vec<Mat<f64>>> = None;
    if let (First::Restart(_), Reference::RestrictedOpen, None) = (first, mol.reference, ints.known()) {
        let c = natural_orbitals(&(&d[0] + &d[1]), s, x);
        d = det.densities(std::slice::from_ref(&c));
        orbitals = Some(vec![c]);
    }
    if let First::Restart(Guess { soft: true, .. }) = first {
        det.coarse().inspect(|coarse| coarse.give_way());
    }
    // Near a solution that may be this one already.
    let near = matches!(ints, Integrals::Changes(_));
    // The effective matrix needs the orbitals of a known density: the mean of the Fock matrices does not commute with the
    // density of a solution (issue #67).
    if let (true, Reference::RestrictedOpen) = (ints.known().is_some(), mol.reference) {
        orbitals = Some(vec![natural_orbitals(&(&d[0] + &d[1]), s, x)]);
    }
    // The orbitals of a density that is (almost) a solution. Hartree-Fock's are the lowest ones of its Fock matrices.
    let solution = |effective: &[Mat<f64>], f: &[Mat<f64>], d: &[Mat<f64>]| match around.xc {
        Some(_) => occupation.orbitals_of(x, s, effective, d),
        None => occupation.orbitals(x, effective, f),
    };
    let (mut e_old, mut err_max) = (0.0, f64::INFINITY);
    // The densities are those second-order steps on grids converged to (by their own measure, see
    // `second_order::newton`), J and K included.
    let mut settled = false;
    // MAX_ITER iterations from the start and from every restart (rotation, second-order steps).
    for iter in 1..=MAX_ITER * (MAX_STABILITY_CHECKS + 2) {
        let t_iter = std::time::Instant::now();
        let build = builds.next(iter, err_max, control.conv, &d);
        let mut refuses = false;
        // J and K of `d` from those of another density.
        let mut follow = |ctx: &mut RunCtx, built: &mut Known, tolerance: f64| -> Result<(), String> {
            ctx.set_tolerance(tolerance);
            let change = det.build(&minus(&d, &built.d), |d| jk(ctx, d))?;
            ctx.set_tolerance(0.0);
            built.advance(d.clone(), change, None);
            Ok(())
        };
        // What `more` in the Fock matrices adds to the commutators of the densities `d`, side by side.
        let error_of = |more: &[Mat<f64>], d: &Mat<f64>| {
            let of = |(f, d): (&Mat<f64>, &Mat<f64>)| commutator(f, d, s, x);
            side_by_side(&more.iter().zip(&split(d, more.len())).map(of).collect::<Vec<_>>())
        };
        // On the coarse grid once more, for what the fine one gives differently for the same density.
        let on_coarse = match build.replaces {
            true => {
                follow(ctx, &mut built, jk_snk::COARSE_TOLERANCE)?;
                Some(det.without_functional(&built.jk))
            }
            false => None,
        };
        if build.full {
            // (On grids from the last build on the fine one. What is left out of a change is as small as the change, but two
            // builds of whole densities leave out different pairs: 5e-4 in the commutator, benzene in def2-TZVP.)
            built = on_fine.as_ref().map(|k| Known::clone(k)).unwrap_or_else(start);
        }
        follow(ctx, &mut built, build.tolerance)?;
        if build.full && matches!(ints, Integrals::Seminumerical { .. }) {
            // (The energy's error is of second order in the changes on the coarse grid that way.)
            let known = Arc::new(built);
            built = Known::from_exact(&known);
            on_fine = Some(known);
        }
        if let Some(coarse) = on_coarse {
            // The earlier Fock matrices get what this one does: they are then those of the way from here on.
            let more = minus(&det.without_functional(&built.jk), &coarse);
            let error = max_abs(&error_of(&more, &side_by_side(&d)));
            diis.shift(&side_by_side(&more), |d| error_of(&more, d));
            ctx.progress(&format!("  K on the fine grid: the coarse one was off by {error:.1e}"));
        }
        let (xc, mut fine) = det.functional_on_the_way(ctx, orbitals.as_deref(), &d)?;
        built.xc = xc;

        // A second time at the same density if the functional's fine grid is to be asked.
        let (f, e, effective, err) = loop {
            let f = det.focks(&built);
            let e = det.total(&built, &f);
            // The matrices DIIS extrapolates, side by side, and their commutators.
            let effective = occupation.effective(orbitals.as_ref().map(|c| &c[0]), &f, s);
            let commuting = occupation.commuting(&d);
            let errors: Vec<_> = effective.iter().zip(&commuting).map(|(f, d)| commutator(f, d, s, x)).collect();
            let err = side_by_side(&errors);
            err_max = max_abs(&err);
            ctx.progress(&format!(
                "  it {iter:>3}  E={e:.12}  dE={:+.2e}  err={err_max:.2e}  {:.2} s",
                e - e_old,
                t_iter.elapsed().as_secs_f64()
            ));
            e_old = e;
            let Some(coarse) = det.coarse() else { break (f, e, effective, err) };
            if fine {
                coarse.asked_at(err_max);
                break (f, e, effective, err);
            }
            // (An SCF that others follow need not end on it.)
            let ends = conv <= ctx.scf_gradient() && build.accurate && (err_max < control.conv || settled);
            if !ends && !coarse.wanted(err_max, ctx.scf_gradient()) {
                break (f, e, effective, err);
            }
            ctx.progress("  the functional on the fine grid");
            let xc = det.functional(ctx, orbitals.as_deref(), &d)?;
            // The earlier Fock matrices get what this one does: they are then those of the way from here on.
            if let (Some(new), Some(old)) = (&xc, &built.xc) {
                let more = minus(&new.potentials, &old.potentials);
                diis.shift(&side_by_side(&more), |d| error_of(&more, d));
            }
            built.xc = xc;
            (fine, refuses) = (true, ends);
        };
        if refuses && err_max >= control.conv {
            det.coarse().inspect(|coarse| coarse.refused());
        }

        // Set by a rotation or second-order steps: the orbitals the iteration starts again from.
        let mut restart = None;
        // The orbitals second-order steps start from, if there are to be any.
        let mut newton = None;
        // The gradient they converge to.
        let mut goal = 0.1 * control.conv;
        if (iter > 1 || near) && (err_max < control.conv || settled) && build.accurate {
            let solved = solution(&effective, &f, &d);
            if control.in_doubt(occupation.gap(&solved)) {
                if control.checks == MAX_STABILITY_CHECKS {
                    return Err(format!("SCF found no minimum: {MAX_STABILITY_CHECKS} solutions were saddle points"));
                }
                // A minimum, or the way down from a saddle point (see `second_order.rs`).
                control.checks += 1;
                let sets: Vec<&Mat<f64>> = solved.iter().map(|(_, c)| c).collect();
                let o = det.respond(Orbitals::new(sets.clone(), nocc, &f))?;
                let Curvature { lowest, down, soft } = second_order::instability(ctx, &o, &centers, ints, &mut jk)?;
                match down {
                    None => {
                        if !control.left_before(e) {
                            newton = second_order::beyond_barrier(ctx, &det, &sets, &soft, ints, &mut jk)?;
                        }
                        match newton {
                            Some(_) => {
                                control.left = Some((e, true));
                                goal = goal.max(BEYOND_GRADIENT);
                            }
                            None => control.minimum(lowest),
                        }
                    }
                    Some(k) => match control.unstable(e, lowest) {
                        Leave::Stay => control.minimum(lowest),
                        Leave::Diis => restart = Some(second_order::descend(ctx, &det, &sets, &k, &mut jk)?),
                        Leave::Newton => {
                            ctx.decide("  no lower than the saddle point left: second-order steps");
                            newton = Some(second_order::descend(ctx, &det, &sets, &k, &mut jk)?);
                        }
                    },
                }
            }
            if restart.is_none() && newton.is_none() {
                let holes = around.xc.is_some() && occupation.has_holes(&solved);
                if control.finished() {
                    let mut r = ScfResult::new(&occupation, &det, &built, solved, f, s, iter);
                    (r.soft, r.commutator) = (control.soft, err_max);
                    if holes {
                        ctx.warn("an empty orbital lies below an occupied one in the solution of lowest energy");
                    }
                    return Ok(r);
                }
                // Along its soft mode the grids of a functional differ by more than the energy curves: on the coarse one
                // the SCF would leave the minimum, for another one perhaps.
                if let Some(coarse) = det.coarse() {
                    coarse.give_way();
                    diis = Diis::new(DIIS_SPACE);
                }
                // (DIIS would occupy the lowest orbitals.)
                newton = holes.then(|| solved.into_iter().map(|(_, c)| c).collect());
                ctx.decide(&format!("  soft minimum: converging to {:.0e}", control.conv));
            }
        }
        settled = false;

        if restart.is_none() && newton.is_none() {
            match control.next(err_max, e, det.enuc) {
                Step::GiveUp => break,
                // (Not the lowest orbitals of a solution with an empty one among them.)
                Step::Extrapolate if near && iter == 1 && around.xc.is_some() => {
                    let solved = solution(&effective, &f, &d);
                    newton = occupation.has_holes(&solved).then(|| solved.into_iter().map(|(_, c)| c).collect());
                }
                Step::Extrapolate => {}
                Step::Newton => {
                    ctx.decide("  DIIS stalled: second-order steps");
                    let solved = solution(&effective, &f, &d);
                    let sets: Vec<&Mat<f64>> = solved.iter().map(|(_, c)| c).collect();
                    // Almost converged, on a saddle point perhaps: the steps would leave it in the
                    // direction of what is left of the gradient, which is noise (N₂, triplet ROHF,
                    // K on grids: to a higher minimum in one orientation than in others). They
                    // start further down along the unstable direction instead.
                    let close = err_max < STALLED_CLOSE * control.conv && control.checks < MAX_STABILITY_CHECKS;
                    let mut down = None;
                    if close && control.in_doubt(occupation.gap(&solved)) {
                        control.checks += 1;
                        let o = det.respond(Orbitals::new(sets.clone(), nocc, &f))?;
                        if let Curvature { lowest, down: Some(k), .. } =
                            second_order::instability(ctx, &o, &centers, ints, &mut jk)?
                            && lowest < -second_order::SOFT
                        {
                            control.unstable(e, lowest);
                            down = Some(second_order::descend(ctx, &det, &sets, &k, &mut jk)?);
                        }
                    }
                    newton = Some(down.unwrap_or_else(|| sets.into_iter().cloned().collect()));
                }
            }
        }
        if let Some(cs) = newton {
            let (c, known) = second_order::newton(ctx, &det, ints, cs, goal, &mut jk)?;
            if let Some(known) = known {
                builds.resume(&known.d);
                // (Whole builds of exact integrals start from nothing, and fitted ones take no change of a density.)
                built = if matches!(ints, Integrals::Seminumerical { .. }) {
                    let known = Arc::new(known);
                    let built = Known::from_exact(&known);
                    on_fine = Some(known);
                    built
                } else {
                    known
                };
                settled = goal < control.conv;
            }
            // The next build is of a converged solution: exact, not at the precision the
            // error before the second-order steps allowed (in single precision the
            // commutator of a doublet anion with diffuse functions came out at 2e-2 where
            // it was 5e-9, and DIIS left the solution again).
            err_max = 0.0;
            restart = Some(c);
        }
        let c = match restart {
            Some(c) => {
                diis = Diis::new(DIIS_SPACE);
                control.history.clear();
                c
            }
            None => {
                // ADIIS takes no guess density (see `diis.rs`): that of the first iteration only.
                let dx = (iter > 1 && occupation.variational()).then(|| side_by_side(&d));
                let extrapolated = diis.extrapolate(side_by_side(&effective), err, dx);
                let mut solved = occupation.orbitals(x, &split(&extrapolated, effective.len()), &f);
                // The guess has the symmetry of the atoms, and its orbitals are degenerate.
                if orbitals.is_none() && ints.known().is_none() && matches!(first, First::Total(_)) {
                    occupation.align(&mut solved, |d| Ok(jk(ctx, &[d])?.remove(0).0))?;
                }
                solved.into_iter().map(|(_, c)| c).collect()
            }
        };
        d = det.densities(&c);
        orbitals = Some(c);
    }
    Err(format!("SCF did not converge: {MAX_ITER} iterations without convergence"))
}

/// The eigenvectors of the density `d` among the functions `x`, the most occupied ones first: closed,
/// open and empty orbitals of a restricted open shell.
fn natural_orbitals(d: &Mat<f64>, s: &Mat<f64>, x: &Mat<f64>) -> Mat<f64> {
    let sx = s * x;
    let (_, u) = eigh(&(sx.transpose() * d * &sx * faer::Scale(-1.0)));
    x * u
}

/// The orthogonalized commutator Xᵀ(FDS − SDF)X.
pub(crate) fn commutator(f: &Mat<f64>, d: &Mat<f64>, s: &Mat<f64>, x: &Mat<f64>) -> Mat<f64> {
    let fds = f * d * s;
    x.transpose() * (&fds - fds.transpose()) * x
}

#[cfg(test)]
mod tests {
    use super::*;

    const SMALL: f64 = second_order::CLOSED_GAP;

    /// Open shells (no gap that would tell) and closed shells of small gap are analysed, others
    /// not; after a saddle point every solution is; and none once a minimum is found.
    #[test]
    fn stability_is_analysed_where_it_is_in_doubt() {
        let (small, large) = (Some(0.5 * SMALL), Some(2.0 * SMALL));
        let mut control = Control::new(1e-6, SMALL, Analysis::Run);
        assert!(control.in_doubt(None) && control.in_doubt(small) && !control.in_doubt(large));
        control.checks = 1;
        assert!(control.in_doubt(large));
        control.minimum(1.0);
        assert!(!control.in_doubt(None) && !control.in_doubt(small));
        assert!(!Control::new(1e-6, SMALL, Analysis::Skip).in_doubt(None));
    }

    /// Issue #25: an SCF from a known soft minimum does not leave it along its zero mode, but does
    /// along a clear instability, and analyses a lower solution as any other.
    #[test]
    fn a_known_soft_minimum_is_not_left_along_its_zero_mode() {
        let control = || Control::new(1e-6, SMALL, Analysis::Soft(-10.0));
        assert!(control().in_doubt(None));
        assert_eq!(control().unstable(-10.0, -1.6e-4), Leave::Stay);
        assert_eq!(control().unstable(-10.0, -1e-2), Leave::Newton);
        assert_eq!(control().unstable(-10.1, -1.6e-4), Leave::Diis);
    }

    /// Where DIIS comes back to a saddle point left before, second-order steps follow; if they end
    /// there too, almost without curvature, it is a minimum with a zero mode.
    #[test]
    fn a_saddle_point_found_again_is_left_by_second_order_steps() {
        let mut control = Control::new(1e-6, SMALL, Analysis::Run);
        assert_eq!(control.unstable(-1.0, -0.3), Leave::Diis);
        assert_eq!(control.unstable(-1.1, -5e-3), Leave::Diis);
        assert_eq!(control.unstable(-1.1, -5e-3), Leave::Newton);
        assert_eq!(control.unstable(-1.2, -2e-4), Leave::Diis);
        assert_eq!(control.unstable(-1.2, -2e-4), Leave::Newton);
        assert_eq!(control.unstable(-1.2, -2e-4), Leave::Stay);
        // Of clear curvature, it is a saddle point still.
        let mut control = Control::new(1e-6, SMALL, Analysis::Run);
        for leave in [Leave::Diis, Leave::Newton, Leave::Newton] {
            assert_eq!(control.unstable(-1.0, -5e-3), leave);
        }
    }

    /// A soft minimum is converged further, once; any other solution is final.
    #[test]
    fn soft_minima_are_converged_further_once() {
        let mut control = Control::new(1e-6, SMALL, Analysis::Run);
        control.minimum(1.0);
        assert!(control.finished() && control.conv == 1e-6);
        let mut control = Control::new(1e-6, SMALL, Analysis::Run);
        control.minimum(0.1 * second_order::SOFT);
        assert!(!control.finished() && control.conv == second_order::soft_convergence(1e-6));
        assert!(control.finished() && control.soft);
    }

    /// DIIS goes on while the error falls, gives way to second-order steps when it does not, and
    /// the count of iterations starts again with the history.
    #[test]
    fn stalled_diis_gives_way_to_second_order_steps() {
        let mut control = Control::new(1e-6, SMALL, Analysis::Run);
        for i in 0..MAX_ITER - 1 {
            assert_eq!(control.next(0.5f64.powi(i as i32), -1.0, 0.0), Step::Extrapolate, "{i}");
        }
        assert_eq!(control.next(0.0, -1.0, 0.0), Step::GiveUp);
        control.history.clear();
        let steps: Vec<Step> = (0..40).map(|_| control.next(1e-3, -1.0, 0.0)).collect();
        assert_eq!(steps[0], Step::Extrapolate);
        assert!(steps.contains(&Step::Newton) && !steps.contains(&Step::GiveUp));
    }
}
