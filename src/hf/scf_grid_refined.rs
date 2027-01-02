//! `hf.scf.df_refined.grid` and `hf.scf.grid_refined`: the exact SCF solution with, as a rule, a single
//! build from four-index integrals.
//!
//! J and K are linear in the density. With exact ones known at a density close to the solution, only
//! those of the small change from it are missing: J exactly, without four-index integrals
//! (`integrals/coulomb.rs`), and K on a grid (`jk_snk.rs`), whose error is proportional to the change
//! and so vanishes in the commutator the SCF converges. The solution is that of the exact integrals
//! (`Model::HF_EXACT`), and all derivatives of exact integrals hold for it.
//!
//! - `hf.scf.df_refined.grid` finds the density with fitted integrals, as `hf.scf.df_refined`, whose
//!   exact builds after the first it replaces: fastest for large basis sets on medium-sized closed
//!   shells whose integrals do not fit into memory.
//! - `hf.scf.grid_refined` finds it with exact J and K on grids, without a fit: for larger molecules,
//!   where the fitted K (n⁴) is the bottleneck, for open shells, and without an auxiliary basis.
//!
//! The error of the grid is estimated in the commutator ([`grid_error`]); where it could add up to
//! more than the SCF's threshold, another four-index build is made. In the energy it is of second order
//! in the change (`Determinant::energy`).
//!
//! Whole SCFs, spectroscopic, 6 cores of a Ryzen 5 3600, 40 GB, in seconds (`snk_scf`):
//!
//! | | `hf.jk.direct` | `df_refined` | `df_refined.grid` | `grid_refined` |
//! |---|---|---|---|---|
//! | naphthalene, cc-pVTZ | 106 | 27 | 28 | 78 |
//! | anthracene, cc-pVTZ | > 600 | 90 | **75** | |
//! | glycine 8, cc-pVDZ | 81 | 100 | 102 | **77** |
//! | glycine 16, cc-pVDZ | > 312 | > 312 | > 312 | **313** |

use std::sync::Arc;

use faer::{Mat, Scale};

use super::determinant::{Determinant, Jk, Known, Surroundings, each};
use super::linalg::max_abs;
use super::orbitals::weight;
use super::reference::Occupation;
use super::scf::Analysis;
use super::second_order::{Integrals, Start};
use super::{ScfResult, jk_snk, scf, scf_df_refined, second_order};
use crate::input::Reference;
use crate::integrals::coulomb::{self, Coulomb};
use crate::integrals::eri_grid::{self, ExchangeGrid};
use crate::ks::KohnSham;
use crate::planner::{Accuracy, Edge, Estimate, Kept, Kind, PlanCtx, RunCtx, Shape, Value};

/// The grids used, whatever the accuracy: they only see changes of the density.
pub(super) const GRID: Accuracy = Accuracy::Chemical;

/// Error of K on the fine grid relative to its difference between the two grids. Measured in the
/// commutator (benzene, naphthalene, decane, glycine oligomers; cc-pVDZ, cc-pVTZ, aug-cc-pVDZ): 4e-3
/// to 1.3e-2.
const FINE_SHARE: f64 = 1e-2;

/// Largest estimated error of the grid in the commutator, per threshold of the SCF's.
pub(super) const GRID_SHARE: f64 = 1.0;

/// What the error of K on the fine grid for `change` adds to the commutator with the density `d`,
/// estimated from the coarse grid; `share` of K is in the Fock matrix. In the commutator, not in K
/// itself: nearly dependent functions enlarge it a hundredfold and more there.
pub(super) fn grid_error(
    t: &CoulombGrid,
    change: &Mat<f64>,
    d: &Mat<f64>,
    share: f64,
    s: &Mat<f64>,
    x: &Mat<f64>,
) -> f64 {
    let size = max_abs(change);
    if size == 0.0 {
        return 0.0;
    }
    let [coarse, fine] =
        [true, false].map(|c| jk_snk::exchange(&t.k, t.k.grid(c), change, jk_snk::threshold(GRID) * size));
    FINE_SHARE * max_abs(&scf::commutator(&((coarse - fine) * Scale(share)), d, s, x))
}
/// The draft SCF builds changes up to this on the coarse grid, once it has a build of the whole density
/// on the fine one.
const DRAFT_CHANGE: f64 = 1e-2;

/// The draft SCF is converged to this commutator.
const CONV_DRAFT: f64 = 1e-5;

/// Four-index builds at most.
const MAX_REFINEMENTS: usize = 6;

/// J and K from the planned four-index builds.
pub(super) fn four_index(ctx: &mut RunCtx, eri: &Value, d: Mat<f64>) -> Result<Jk, String> {
    match ctx.run_sub(Kind::Jk, &[(Kind::Eri, eri), (Kind::Density, &Value::Mat(d))])? {
        Value::Jk { j, k } => Ok((j, Some(k))),
        _ => unreachable!(),
    }
}

/// Contributions to K below this times the largest density change are left out. The commutator
/// enlarges errors of K where functions are nearly dependent: with 1e-6, and no less than 1e-10 in
/// all, it stayed at 3e-8 however many builds followed (anthracene, cc-pVTZ).
const CORRECTION_SCREEN: f64 = 1e-8;

/// Exact J and K on the fine grid for a small change of the density.
pub(super) fn correction(ctx: &RunCtx, t: &CoulombGrid, change: &Mat<f64>) -> Jk {
    let threshold = (CORRECTION_SCREEN * max_abs(change)).max(1e-14);
    let j = t.j.build(change, ctx.accuracy().integral_threshold());
    (j, Some(jk_snk::exchange(&t.k, t.k.grid(false), change, threshold)))
}

/// Exact J without four-index integrals, K on grids.
pub(crate) struct CoulombGrid {
    j: Coulomb,
    k: ExchangeGrid,
}

fn grids(mol: &crate::input::Molecule, basis: &crate::integrals::Basis) -> Result<CoulombGrid, String> {
    Ok(CoulombGrid { j: Coulomb::new(basis), k: ExchangeGrid::new(mol, basis, GRID, true)? })
}

/// Time of K with [`CORRECTION_SCREEN`] against that with the threshold of [`GRID`].
const TIGHT: f64 = 1.65;

/// Share of every further core a build puts to use.
const EFFICIENCY: f64 = 0.9;

/// Expected time of the builds of a molecule on `cores`, for a whole density.
struct Costs {
    setup: f64,
    j: f64,
    coarse: f64,
    fine: f64,
    memory_bytes: u64,
}

/// By the number of cores. (The points are counted once for all of them.)
fn costs(molecule: &Shape, basis: &Shape) -> Option<impl Fn(usize) -> Costs + use<>> {
    let (Shape::Molecule { natm, .. }, Shape::Basis { nbf, lmax, screened_pair_work, hermite_work, .. }) =
        (molecule, basis)
    else {
        return None;
    };
    if *lmax > crate::integrals::coulomb::LMAX {
        return None;
    }
    let (n, natm) = (*nbf as f64, *natm as f64);
    // Per core and batch of points the functions near it, times weights, densities and potentials.
    let near = n * eri_grid::near(natm) / natm;
    let batch = (8.0 * crate::grid::BATCH as f64 * near * 6.0) as u64 + 1_000_000;
    let (hermite, values) = coulomb::setup(*screened_pair_work);
    let (points, setup) = eri_grid::expected_points(GRID, molecule, basis)?;
    let (pair_work, hermite_work) = (*screened_pair_work, *hermite_work);
    Some(move |cores: usize| {
        let [coarse, fine] = points
            .map(|p| crate::par::wall_time(jk_snk::exchange_time(p as f64, n, natm, pair_work), cores, EFFICIENCY));
        Costs {
            setup: hermite + crate::par::wall_time(eri_grid::grid_time(setup, n, natm), cores, 0.7),
            j: coulomb::build_time(hermite_work, cores),
            coarse,
            fine,
            // J adds up in Hermite functions, at most twice as many as the pair work, per core; K has the values of a batch.
            memory_bytes: 8 * ((cores as f64 + 8.0) * n * n + 2.0 * cores as f64 * pair_work + values) as u64
                + cores as u64 * batch
                + eri_grid::points_bytes(points),
        }
    })
}

/// Builds after the four-index one.
const CORRECTIONS: f64 = 2.0;

/// `hf.scf.df_refined.grid`
pub struct DfGridRefined;

impl Edge for DfGridRefined {
    fn id(&self) -> &'static str {
        "hf.scf.df_refined.grid"
    }

    fn inputs(&self) -> &'static [Kind] {
        scf_df_refined::DfRefined.inputs()
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        scf_df_refined::DfRefined.inputs_in_solvent()
    }

    fn output(&self) -> Kind {
        Kind::Scf
    }

    fn inner(&self) -> &'static [Kind] {
        &[Kind::Jk]
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        self.variants(inputs, ctx).into_iter().next()
    }

    fn variants(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Vec<(Estimate, Shape)> {
        let Some(on) = costs(inputs[0], inputs[1]) else { return Vec::new() };
        let corrections = |cores: usize| {
            let c = on(cores);
            // Every correction with the estimate of its error.
            let time_s = c.setup + CORRECTIONS * (c.j + (1.0 + TIGHT) * c.fine + c.coarse);
            Estimate { disk_bytes: 0, time_s, memory_bytes: c.memory_bytes }
        };
        scf_df_refined::variants(inputs, ctx, 1, corrections).unwrap_or_default()
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        DfGridRefined::run_with(inputs, ctx, None)
    }
}

impl DfGridRefined {
    /// The SCF, with the functional `xc` if there is one among the inputs.
    pub(crate) fn run_with(inputs: &[&Value], ctx: &mut RunCtx, xc: Option<KohnSham>) -> Result<Value, String> {
        // A grid that does not fit the basis set leaves all builds to the four-index integrals.
        let t = grids(inputs[0].molecule(), inputs[1].basis())
            .map_err(|e| ctx.warn(&format!("no corrections on grids: {e}")))
            .ok();
        scf_df_refined::refine(inputs, ctx, t.as_ref(), xc)
    }
}

/// Builds of an SCF on the coarse and on the fine grid, J included, and their time against those of
/// whole densities: most are of small changes (naphthalene, glycine 8 and 16).
const COARSE_BUILDS: usize = 18;
const FINE_BUILDS: usize = 4;
const CHANGE_SHARE: f64 = 0.7;

/// Iterations of it, against those of a closed shell from superposed atoms: fewer from the solutions at other
/// geometries, more from the core Hamiltonian's orbitals and for open shells.
fn more(scf_iterations: usize, open: bool, accuracy: Accuracy) -> f64 {
    let open = if open { 1.5 } else { 1.0 };
    open * scf_iterations as f64 / super::guess_sad::scf_iterations(accuracy) as f64
}

/// Iterations from a density of which an SCF would take so many.
pub(crate) fn iterations(scf_iterations: usize, open: bool, accuracy: Accuracy) -> f64 {
    more(scf_iterations, open, accuracy) * (COARSE_BUILDS + FINE_BUILDS) as f64
}

/// `hf.scf.grid_refined`
pub struct GridRefined;

impl Edge for GridRefined {
    fn id(&self) -> &'static str {
        "hf.scf.grid_refined"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis, Kind::Overlap, Kind::Hcore, Kind::Eri, Kind::Orthogonalizer, Kind::Density]
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        Some(&[
            Kind::Molecule,
            Kind::Basis,
            Kind::Overlap,
            Kind::Hcore,
            Kind::Eri,
            Kind::Orthogonalizer,
            Kind::Density,
            Kind::ReactionField,
        ])
    }

    fn output(&self) -> Kind {
        Kind::Scf
    }

    fn inner(&self) -> &'static [Kind] {
        &[Kind::Jk]
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let (inputs, field, functional) = super::split_field(inputs);
        let [
            Shape::Molecule { reference, natm, .. },
            _,
            _,
            _,
            Shape::Eri(eri),
            Shape::Orthogonalizer { nbf, nmo },
            density,
        ] = inputs
        else {
            return None;
        };
        let Shape::Density { nocc, scf_iterations, .. } = **density else { return None };
        let model = crate::planner::Model { functional, repulsion: crate::planner::Repulsion::Exact };
        if eri.layout.repulsion() != model.repulsion {
            return None;
        }
        // Open shells: both spins, about half as many iterations again, and always a stability
        // analysis; closed shells get one if their gap is small.
        let open = *reference != Reference::Restricted;
        let spins = if open { 2 } else { 1 };
        let shape = Shape::Density { nbf: *nbf, nocc, rank: nocc, scf_iterations: spins };
        let mut cost = ctx.subplan(Kind::Jk, &[(Kind::Eri, Shape::Eri(eri.clone())), (Kind::Density, shape)], spins)?;
        let more = more(scf_iterations, open, ctx.accuracy());
        let builds = iterations(scf_iterations, open, ctx.accuracy());
        let exchange = functional.map_or(1.0, |f| f.exact_exchange);
        let likely = if open { 1.0 } else { second_order::likelihood(*natm, exchange) };
        let analysis =
            if open { second_order::BUILDS } else { second_order::expected_builds(*natm, eri.layout, exchange) };
        // The builds on grids run on this step's cores, as the dense algebra and the solvent do.
        let time = |c: &Costs, cores: usize| {
            let changes =
                CHANGE_SHARE * more * (COARSE_BUILDS as f64 * (c.j + c.coarse) + FINE_BUILDS as f64 * (c.j + c.fine));
            let stability = analysis as f64 * (c.j + c.coarse);
            c.setup
                + spins as f64 * (changes + stability + c.coarse + c.fine)
                + builds * super::dense_time(*nbf, cores)
                + super::solvent_time(field, builds, likely, cores)
        };
        let on = costs(inputs[0], inputs[1])?;
        let (cores, time_s) = crate::par::best_cores(ctx.cores(), |cores| time(&on(cores), cores));
        let c = on(cores);
        ctx.use_cores(cores);
        cost.time_s += time_s;
        cost.memory_bytes += c.memory_bytes + scf::matrices_bytes(*nbf, spins);
        if analysis > 0 {
            cost.memory_bytes += second_order::Sizes { nbf: *nbf, nmo: *nmo, nocc, channels: spins }.vectors_bytes();
        }
        let (kept, field) = (Kept::Nothing, field.copied());
        Some((cost, Shape::Scf { nbf: *nbf, nmo: *nmo, nocc, model, reference: *reference, kept, field }))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        GridRefined::run_with(inputs, ctx, None)
    }
}

impl GridRefined {
    /// The SCF, with the functional `xc` if there is one among the inputs.
    pub(crate) fn run_with(inputs: &[&Value], ctx: &mut RunCtx, xc: Option<KohnSham>) -> Result<Value, String> {
        let (inputs, field, functional) = super::split_reaction(inputs);
        super::same_functional(functional, xc.as_ref());
        let [mol, basis, s, h, eri, x, d0] = inputs else { unreachable!() };
        let around = Surroundings::new(h.mat(), field, xc);
        let given = Given {
            mol: mol.molecule(),
            basis: basis.basis(),
            s: s.mat(),
            around: &around,
            x: x.mat(),
            first: scf::First::of(d0),
        };
        let r = on_grids(&given, basis.basis(), eri, ctx).or_else(|e| {
            // The grid does not fit the basis set, or its noise keeps a flat minimum from converging
            // (stretched N₂).
            ctx.set_tolerance(0.0);
            ctx.warn(&format!("all builds from four-index integrals: {e}"));
            let conv = ctx.scf_gradient();
            let analysis = given.first.analysis(given.around.functional());
            given.iterate(ctx, conv, Integrals::Exact, analysis, |ctx, d| four_index(ctx, eri, d.clone()))
        })?;
        Ok(Value::Scf(Box::new(r)))
    }
}

/// What the SCF iteration starts from.
struct Given<'a> {
    mol: &'a crate::input::Molecule,
    basis: &'a crate::integrals::Basis,
    s: &'a Mat<f64>,
    around: &'a Surroundings<'a>,
    x: &'a Mat<f64>,
    first: scf::First<'a>,
}

impl Given<'_> {
    fn iterate(
        &self,
        ctx: &mut RunCtx,
        conv: f64,
        ints: Integrals,
        analysis: Analysis,
        jk: impl FnMut(&mut RunCtx, &Mat<f64>) -> Result<Jk, String>,
    ) -> Result<ScfResult, String> {
        scf::iterate(
            ctx,
            self.mol,
            self.basis,
            self.s,
            self.around,
            self.x,
            &self.first,
            conv,
            ints,
            analysis,
            each(jk),
        )
    }
}

fn on_grids(
    given: &Given,
    basis: &crate::integrals::Basis,
    eri: &Value,
    ctx: &mut RunCtx,
) -> Result<ScfResult, String> {
    let t = grids(given.mol, basis)?;
    let conv = ctx.scf_gradient();
    let occupation = Occupation::of(given.mol);
    let det = Determinant::new(given.mol, given.around, &occupation.nocc);
    let solve = |ctx: &mut RunCtx, conv: f64, ints: Integrals, analysis: Analysis| {
        given.iterate(ctx, conv, ints, analysis, |ctx, d| {
            let j = t.j.build(d, ctx.accuracy().integral_threshold());
            Ok((j, Some(jk_snk::build(&t.k, d, ctx, jk_snk::threshold(GRID)))))
        })
    };
    ctx.progress("  draft on grids");
    let rough = CONV_DRAFT.max(conv);
    let draft = Integrals::Seminumerical { change: DRAFT_CHANGE, fine: false, whole: rough, start: Start::Nothing };
    // Analysed already, for the four-index build to be made at a minimum: from a saddle point the first refinement goes far,
    // and the error of the grid in the energy is of second order in that change (5e-8 hartree for N₂, ROHF; issue #81).
    let mut r = solve(ctx, rough, draft, given.first.analysis(given.around.functional()))?;
    let (mut iterations, mut soft) = (r.iterations, r.soft);
    for refinement in 0..MAX_REFINEMENTS {
        let d = r.densities();
        ctx.progress("  four-index build");
        let jk = det.build(&d, |ds| ds.iter().map(|d| four_index(ctx, eri, (*d).clone())).collect())?;
        let known = Arc::new(Known { d, jk, xc: None, exact: None });
        let start = Start::Exact(&known);
        // The first refinement can still go far, to another minimum (from a soft draft). There the grid gives a zero mode a slope
        // above `conv` (1e-7 for stretched N₂, ROHF), and second-order steps would follow it without
        // end. They leave it: to the next refinement, if there is more of it than `conv`, whose exact J and K have no such slope.
        let whole = if refinement == 0 { rough } else { conv };
        // Stricter than where the grid defines the energy: with all of `conv`, O₂ (ROHF, from the atoms' density) ended 1e-7 to
        // 1e-6 hartree above the exact energy.
        let ints = Integrals::Seminumerical { change: t.k.change(0.1 * conv), fine: false, whole, start };
        let analysis = match refinement {
            // Whether almost no curvature is a minimum's or a saddle point's, the exact Fock matrices say.
            0 if soft => Analysis::Run,
            _ if soft => Analysis::Soft(r.energy),
            _ => Analysis::Skip,
        };
        r = solve(ctx, conv, ints, analysis)?;
        soft |= r.soft;
        iterations += r.iterations;
        let last = r.densities();
        let share = 1.0 / weight(last.len());
        let errors = last.iter().zip(&known.d).map(|(d, from)| grid_error(&t, &(d - from), d, share, given.s, given.x));
        let error = errors.fold(0.0, f64::max);
        ctx.progress(&format!("  error of the grid {error:.1e}"));
        // Another four-index build only if the grid's error asks for it, or the first refinement left
        // more along a zero mode than the threshold allows.
        let converged = refinement > 0 || r.commutator <= conv;
        if error <= conv * GRID_SHARE && converged {
            (r.soft, r.iterations) = (soft, iterations);
            return Ok(r);
        }
    }
    Err(format!("still far from the last of {MAX_REFINEMENTS} four-index builds"))
}

#[cfg(test)]
mod tests {
    use super::super::routes::{Route, routes_to, unused};
    use super::*;
    use crate::input::with_basis;
    use crate::planner::{Model, Planner, Steering};

    /// Every SCF route whose model is the exact one ends where the four-index Fock matrix commutes
    /// with the density: the same wave function, which all later steps take it for.
    #[test]
    fn exact_routes_end_at_the_exact_wave_function() {
        let (mut wrong, mut used) = (Vec::new(), std::collections::BTreeSet::new());
        for (title, model, state, atoms) in CASES {
            let request = crate::input::request_of(model, state, atoms);
            for edge in crate::edges(crate::input::Theory::HartreeFock)
                .iter()
                .filter(|e| e.output() == Kind::Scf || e.output() == Kind::Jk)
            {
                let steering = Steering { force: vec![edge.id().into()], ..Steering::default() };
                let edges = crate::edges(crate::input::Theory::HartreeFock);
                let planner = Planner::new(&edges, Accuracy::Spectroscopic, 4_000_000_000, &steering).unwrap();
                let given = request.given().unwrap();
                let basis = given.iter().find(|(k, _)| *k == Kind::Basis).unwrap().1.basis().clone();
                let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
                let Ok(plan) = planner.solve(&shapes, &[Kind::Scf, Kind::Overlap, Kind::Hcore, Kind::Orthogonalizer])
                else {
                    continue;
                };
                let out = planner.execute(&plan, given).unwrap();
                let get = |k: Kind| &out.iter().find(|(kind, _)| *kind == k).unwrap().1;
                let Value::Scf(r) = get(Kind::Scf) else { panic!() };
                if r.model != Model::HF_EXACT {
                    continue;
                }
                used.insert(edge.id());
                let err = commutator(
                    r,
                    &basis,
                    get(Kind::Overlap).mat(),
                    get(Kind::Hcore).mat(),
                    get(Kind::Orthogonalizer).mat(),
                );
                println!("{title} {}: commutator {err:.1e}, E {:.10}", edge.id(), r.energy);
                if err > 1.5e-8 {
                    wrong.push(format!("{title} {}: {err:.1e}", edge.id()));
                }
            }
        }
        // (Refused at this accuracy.)
        let approximate = ["hf.jk.df", "hf.jk.df.direct", "hf.jk.snk"];
        wrong.extend(unused(&routes_to(&[Kind::Scf, Kind::Jk]), &used, &approximate));
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Measurements, not a test: single builds of J and K on grids, on 1 and 6 threads, for a converged
    /// density, against the work their estimates count. ARGO_GRID_CASES: comma list of basis:input file.
    #[test]
    #[ignore]
    fn grid_builds() {
        for case in std::env::var("ARGO_GRID_CASES").unwrap().split(',') {
            let (name, file) = case.split_once(':').unwrap();
            let text = std::fs::read_to_string(file).unwrap();
            let request = with_basis(&text, name);
            let mol = &request.molecule;
            let basis = crate::integrals::Basis::new(mol, name).unwrap();
            let edges = crate::edges(crate::input::Theory::HartreeFock);
            let steering = Steering { force: vec!["hf.jk.df".into()], ..Steering::default() };
            let planner = Planner::new(&edges, Accuracy::Screening, 40_000_000_000, &steering).unwrap().with_cores(6);
            let given = request.given().unwrap();
            let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
            let plan = planner.solve(&shapes, &[Kind::Scf]).unwrap();
            let Value::Scf(r) = planner.execute(&plan, given).unwrap().remove(0).1 else { panic!() };
            let d = r.densities().remove(0);
            for threads in [6, 1] {
                rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                    let timed = |f: &mut dyn FnMut()| {
                        let start = std::time::Instant::now();
                        f();
                        start.elapsed().as_secs_f64()
                    };
                    let mut t = None;
                    let setup = timed(&mut || t = Some(grids(mol, &basis).unwrap()));
                    let t = t.unwrap();
                    let j = timed(&mut || drop(t.j.build(&d, 1e-13)));
                    let k = [(true, 1e-6), (false, 1e-6), (false, CORRECTION_SCREEN)]
                        .map(|(coarse, screen)| timed(&mut || drop(jk_snk::exchange(&t.k, t.k.grid(coarse), &d, screen))));
                    let points = t.k.points().map(|p| p as f64);
                    let (n, na, work) = (basis.nbf as f64, mol.natm() as f64, basis.screened_pair_work());
                    let model = points.map(|p| jk_snk::exchange_time(p, n, na, work));
                    println!("GRID {file} {name} threads {threads} atoms {na} n {n} hermite {:.3e} pairs {work:.3e} points {} {} setup {setup:.2} J {j:.2} K coarse {:.2} fine {:.2} tight {:.2} | serial model {:.1} {:.1}",
                        basis.hermite_work(), points[0], points[1], k[0], k[1], k[2], model[0], model[1]);
                });
            }
        }
    }

    /// Where the grid does not fit the basis set (functions so tight that they fall between its radial
    /// points) the routes go on with four-index builds.
    #[test]
    fn grids_that_do_not_fit_leave_the_builds_to_four_index_integrals() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/tight");
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("tight.nw");
        let sto = "H S\n  3.42525091  0.15432897\n  0.62391373  0.53532814\n  0.16885540  0.44463454\n";
        std::fs::write(&file, format!("{sto}H S\n  1e7  1.0\n")).unwrap();
        let mut request = crate::input::request_of("hf/sto-3g", "0 1", "H 0 0 0\nH 0 0 0.74");
        request.basis = file.display().to_string();
        request.molecule.basis = request.basis.clone();
        let basis = request.given().unwrap().into_iter().find(|(k, _)| *k == Kind::Basis).unwrap().1.basis().clone();
        let fits =
            rayon::ThreadPoolBuilder::new().build().unwrap().install(|| grids(&request.molecule, &basis).is_ok());
        assert!(!fits, "the grid fits: another case is needed");
        let exact = solve(&request, "hf.jk.direct").unwrap().energy;
        let mut routes = 0;
        for route in ROUTES {
            // No route without a fitting basis.
            let Some(r) = solve(&request, route) else { continue };
            routes += 1;
            assert!((r.energy - exact).abs() < 1e-8, "{route}: {:e}", r.energy - exact);
        }
        assert!(routes > 0);
    }

    /// Diffuse functions on every atom of a ring: the coarse grid is refined, and the solution stays
    /// the exact one.
    #[test]
    #[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
    fn refined_coarse_grids_keep_the_exact_energy() {
        let text = std::fs::read_to_string("tests/perf/acenes/benzene-cc-pvtz-energy/argo.toml").unwrap();
        let request = crate::input::parse(&text.replacen("cc-pvtz", "aug-cc-pvdz", 1)).unwrap();
        let exact = solve(&request, "hf.jk.direct").unwrap().energy;
        for route in ROUTES {
            let r = solve(&request, route).expect(route);
            assert!((r.energy - exact).abs() < 1e-8, "{route}: {:e}", r.energy - exact);
        }
    }

    /// The solution is that of the exact model: the derivatives of exact integrals follow, and equal
    /// those of an SCF on four-index integrals.
    #[test]
    fn derivatives_equal_those_of_four_index_scfs() {
        for (title, model, state, atoms) in [CASES[0], CASES[2]] {
            let request = crate::input::request_of(model, state, atoms);
            for target in [Kind::Gradient, Kind::Hessian] {
                let exact = derivative(&request, "hf.jk.direct", target).unwrap();
                for route in ROUTES {
                    let Some(m) = derivative(&request, route, target) else {
                        assert!(title == "methyl" && route == "hf.scf.df_refined.grid", "{title} {route}: no plan");
                        continue;
                    };
                    let off = max_abs(&(&m - &exact));
                    assert!(off < 1e-6, "{title} {route} {target:?}: {off:.1e}");
                }
            }
        }
    }

    fn derivative(request: &crate::input::Request, route: &str, target: Kind) -> Option<Mat<f64>> {
        run(request, route, target).map(|v| match v {
            Value::Gradient { gradient, .. } => Mat::from_fn(3, gradient.len(), |i, a| gradient[a][i]),
            Value::Hessian { hessian, .. } => hessian,
            _ => panic!(),
        })
    }

    const ROUTES: [&str; 2] = ["hf.scf.df_refined.grid", "hf.scf.grid_refined"];

    fn solve(request: &crate::input::Request, route: &str) -> Option<ScfResult> {
        run(request, route, Kind::Scf).map(|v| if let Value::Scf(r) = v { *r } else { panic!() })
    }

    /// The target by a route, whatever the planner would choose; `None` if there is no such plan.
    fn run(request: &crate::input::Request, route: &str, target: Kind) -> Option<Value> {
        let edges = crate::edges(crate::input::Theory::HartreeFock);
        let other = edges.iter().filter(|e| e.output() == Kind::Scf && e.id() != "hf.scf" && e.id() != route);
        let forbid: Vec<_> = other.map(|e| e.id()).collect();
        let accuracy = Accuracy::Spectroscopic;
        let route = Route { force: &[route], forbid: &forbid, memory: 4_000_000_000, ..Route::at(accuracy) };
        Some(route.solve(request, target)?.unwrap().value)
    }

    /// Estimated seconds of every SCF route (`hf.jk.direct` inside `hf.scf`) and the planner's choice,
    /// on 6 cores and 40 GB as the table above was measured.
    fn choice(directory: &str, basis: &str) -> (String, Vec<(String, f64)>) {
        let text = std::fs::read_to_string(format!("tests/perf/{directory}/argo.toml")).unwrap();
        let request = with_basis(&text, basis);
        let given = request.given().unwrap();
        let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
        let edges = crate::edges(crate::input::Theory::HartreeFock);
        let scf = |force: Vec<String>| {
            let steering = Steering { force, ..Steering::default() };
            let planner =
                Planner::new(&edges, Accuracy::Spectroscopic, 40_000_000_000, &steering).unwrap().with_cores(6);
            let plan = planner.solve(&shapes, &[Kind::Scf]).ok()?;
            Some((plan.steps.last().unwrap().id.to_string(), plan.cost().time_s))
        };
        let all = edges.iter().filter(|e| e.output() == Kind::Scf);
        let all = all.filter_map(|e| Some((e.id().to_string(), scf(vec![e.id().into()])?.1))).collect();
        (scf(vec![]).unwrap().0, all)
    }

    /// The steps make their grid builds themselves: they take the cores that make them fast, not only the
    /// dense algebra or the fitted SCF (butane and methanol in the gas phase).
    #[test]
    fn grid_builds_run_on_the_cores_that_suit_them() {
        let butane = "C 0 0 0\nC 1.53 0 0\nC 2.04 1.44 0\nC 3.57 1.44 0\n\
                     H -0.36 -1.03 0\nH -0.36 0.51 0.89\nH -0.36 0.51 -0.89\nH 1.89 -0.51 0.89\nH 1.89 -0.51 -0.89\n\
                     H 1.68 1.95 0.89\nH 1.68 1.95 -0.89\nH 3.93 2.47 0\nH 3.93 0.93 0.89\nH 3.93 0.93 -0.89\n";
        let edges = crate::edges(crate::input::Theory::HartreeFock);
        for (route, atoms) in [("hf.scf.grid_refined", butane), ("hf.scf.df_refined.grid", CASES[1].3)] {
            let given = crate::input::request_of("hf/cc-pvdz", "0 1", atoms).given().unwrap();
            let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
            let steering = Steering { force: vec![route.into()], ..Steering::default() };
            let planner = Planner::new(&edges, Accuracy::Screening, 40_000_000_000, &steering).unwrap().with_cores(8);
            let plan = planner.solve(&shapes, &[Kind::Scf]).unwrap();
            let step = plan.steps.iter().find(|s| s.id == route).unwrap();
            assert_eq!(step.cores, 8, "{route}");
        }
    }

    /// The planner takes the routes where they were measured to be clearly the fastest, and only there
    /// (glycine 8 is left out: all routes are within 30% there, the error of the estimates).
    #[test]
    fn the_planner_chooses_the_fastest_route() {
        let mut wrong = Vec::new();
        for (directory, basis, fastest) in [
            ("water/water-cc-pvtz-energy", "cc-pvtz", &["hf.scf", "hf.scf.df_refined"][..]),
            ("acenes/benzene-cc-pvtz-energy", "cc-pvtz", &["hf.scf", "hf.scf.df_refined"]),
            ("acenes/naphthalene-cc-pvtz-energy", "cc-pvtz", &["hf.scf.df_refined", "hf.scf.df_refined.grid"]),
            ("acenes/anthracene-cc-pvtz-energy", "cc-pvtz", &["hf.scf.df_refined.grid"]),
            ("peptides/gly16-cc-pvdz-energy", "cc-pvdz", &["hf.scf.grid_refined"]),
        ] {
            let (chosen, all) = choice(directory, basis);
            println!("PLAN {directory}: {chosen} {all:.1?}");
            if !fastest.contains(&chosen.as_str()) {
                wrong.push(format!("{directory}: {chosen}, not {fastest:?}: {all:.1?}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Title, model, charge and multiplicity, atoms.
    const CASES: [(&str, &str, &str, &str); 3] = [
        ("water", "hf/def2-svp", "0 1", "O 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n"),
        (
            "methanol",
            "hf/cc-pvdz",
            "0 1",
            "C -0.047 0.664 0\nO -0.047 -0.758 0\nH -1.093 0.969 0\nH 0.878 -1.046 0\nH 0.438 1.071 0.889\nH 0.438 1.071 -0.889\n",
        ),
        ("methyl", "hf/def2-svp", "0 2", "C 0 0 0\nH 0 1.079 0\nH 0.934 -0.539 0\nH -0.934 -0.539 0\n"),
    ];

    fn commutator(r: &ScfResult, basis: &crate::integrals::Basis, s: &Mat<f64>, h: &Mat<f64>, x: &Mat<f64>) -> f64 {
        let d = r.densities();
        let jk: Vec<_> = d.iter().map(|d| crate::hf::exact_jk(basis, d)).collect();
        let (jt, share) = if d.len() == 1 { (jk[0].0.clone(), 0.5) } else { (&jk[0].0 + &jk[1].0, 1.0) };
        d.iter()
            .zip(&jk)
            .map(|(d, (_, k))| {
                let fds = (h + &jt - k * faer::Scale(share)) * d * s;
                max_abs(&(x.transpose() * (&fds - fds.transpose()) * x))
            })
            .fold(0.0, f64::max)
    }
}
