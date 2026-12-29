//! `ints.eri.df.grid`: what J by density fitting and K on a grid need (`hf.jk.snk`): the
//! auxiliary metric with as many three-index integrals as the plan's memory holds (the rest is
//! computed again by every build), shell pairs for the potential integrals, and two grids: a fine
//! one for the density and a coarse one for its small changes.

use crate::papers::{Paper, used};
use faer::linalg::solvers::Solve;
use faer::{Mat, Scale, Side};

use super::ao_values::{COUNT, Extents, Work as AoWork, derivatives, values};
use super::potential::Pair;
use super::{Basis, DfDirect, SECONDS_PER_FLOP, SECONDS_PER_WORK3};
use crate::grid::{Batch, Grid, Spec};
use crate::planner::{
    Accuracy, Edge, Eri, EriLayout, EriShape, Estimate, ExchangeGridShape, Kind, PlanCtx, RunCtx, Shape, Value,
};
use crate::xc::plan::{SECONDS_PER_SHARE, steps};

/// Error of the exchange energy, in hartree per atom, that the grid of an accuracy level may leave:
/// that of its fine grid (measured for benzene and penicillin V, double and triple zeta), at or
/// below the error of the fitted J.
fn error_budget(accuracy: Accuracy) -> f64 {
    if accuracy == Accuracy::Screening { 3e-5 } else { 2e-6 }
}

/// The coarse and the fine grid of an accuracy level; the fine one of energies only, or one that is
/// good enough for their derivatives, too. The energy's error changes with the distances of the atoms: with
/// 30 radial points its derivatives were off by 3e-4 hartree/bohr with C, N and O and by 1.5e-3 with S,
/// whatever the directions; with 70 by at most 3e-5 up to Zn and Br (and with 40, for screening, by
/// 3e-4; double and triple zeta).
pub fn specs(accuracy: Accuracy, derivatives: bool) -> [Spec; 2] {
    let fine = match accuracy {
        // 110 directions in the last region left 5e-5 hartree per atom where the functions of K to Br
        // reach into it, on their neighbours' grids too (issue #14).
        Accuracy::Screening => [26, 50, 110, 194, 194],
        _ => [26, 110, 194, 302, 194],
    };
    let radial = match (derivatives, accuracy) {
        (false, _) => 30,
        (true, Accuracy::Screening) => 40,
        (true, _) => 70,
    };
    [Spec { radial: 25, angular: [14, 26, 50, 50, 26] }, Spec { radial, angular: fine }]
}

/// Error (hartree per atom) of building K on the coarse grid for a change of the density, per unit
/// of the change's largest element: measured 1.2e-6 for a change of 0.1 (penicillin V, def2-SVP).
const COARSE_ERROR: f64 = 1.2e-5;

/// The same with atoms of the fourth period and beyond: measured 1e-4 for a change of 0.05 (VH) and 4e-4
/// for 0.17 (ScH), def2-SVP and def2-TZVP.
const COARSE_ERROR_HEAVY: f64 = 2e-3;

fn heavy(charges: &[u32]) -> bool {
    charges.iter().any(|&z| z > 18)
}

/// Builds of an SCF on the fine grid when there is a coarse one: the smaller changes that atoms of the
/// fourth period allow there take one more (measured for HBr to C₆Br₆, and benzene to penicillin V).
pub fn fine_builds(charges: &[u32]) -> usize {
    if heavy(charges) { 2 } else { 1 }
}

/// Basis function values below this are left out.
pub(crate) fn value_cutoff(accuracy: Accuracy) -> f64 {
    if accuracy == Accuracy::Screening { 1e-5 } else { 1e-6 }
}

/// A grid with the correction of its overlap error.
pub struct Fitted {
    pub grid: Grid,
    /// Q = ½ (1 + S S_g⁻¹) with the overlap S_g on the grid, inverted without the linearly
    /// dependent functions (`independent`): Q S_g Qᵀ = S up to second order.
    /// Applied to both functions evaluated on the grid it removes most of the grid's error and
    /// keeps K the derivative of the energy (as PySCF's symmetric fit; the one-sided S S_g⁻¹ of
    /// Izsák, Neese, JCP 135, 144105 (2011) does not).
    pub q: Mat<f64>,
}

/// The functions on a batch: their indices and values (all points of a function together).
#[derive(Default)]
pub struct Values {
    pub shells: Vec<usize>,
    pub functions: Vec<usize>,
    pub x: Vec<f64>,
    /// First derivatives along x, y and z, then second ones (xx, xy, xz, yy, yz, zz) and third ones, as `x`.
    pub dx: Vec<Vec<f64>>,
    work: AoWork,
}

impl Values {
    fn list(&mut self, basis: &Basis, extents: &Extents, batch: &Batch) {
        self.shells = extents.shells(basis, batch);
        self.functions.clear();
        for &s in &self.shells {
            let s = &basis.shells[s];
            self.functions.extend(s.start..s.start + s.nfunc());
        }
    }

    pub fn fill(&mut self, basis: &Basis, extents: &Extents, batch: &Batch) {
        self.list(basis, extents, batch);
        self.x.clear();
        values(basis, &self.shells, batch, &mut self.work, &mut self.x);
    }

    /// With the derivatives up to `order`.
    pub fn fill_derivatives(&mut self, basis: &Basis, extents: &Extents, batch: &Batch, order: usize) {
        self.list(basis, extents, batch);
        let mut all = vec![std::mem::take(&mut self.x)];
        all.append(&mut self.dx);
        all.resize_with(COUNT[order], Vec::new);
        for x in &mut all {
            // No more than the largest batch takes: growing by doubling would.
            x.clear();
            x.reserve_exact(self.functions.len() * batch.len());
        }
        derivatives(basis, &self.shells, batch, order, &mut self.work, &mut all);
        self.x = all.remove(0);
        self.dx = all;
    }
}

pub struct DfGrid {
    /// With as many of its integrals stored as the plan says.
    pub df: DfDirect,
    pub k: ExchangeGrid,
}

pub struct ExchangeGrid {
    pub basis: Basis,
    pub extents: Extents,
    pub pairs: Vec<Pair>,
    /// Per shell: its pairs as (bound, other shell, pair), largest bound first.
    pub partners: Vec<Vec<(f64, u32, u32)>>,
    /// Coarse and fine, or a single one for every build.
    pub grids: Vec<Fitted>,
    /// Largest change of a density element that builds may put on the coarse grid within the
    /// level's error budget; infinite with a single grid.
    pub change: f64,
    /// Expected builds of an SCF on the fine grid.
    pub fine_builds: usize,
    /// The fine grid is good enough for derivatives of the energy.
    pub derivatives: bool,
}

/// Shell pairs with all potential integrals below this are left out.
const PAIR_BOUND: f64 = 1e-10;

impl DfGrid {
    pub fn new(
        mol: &crate::input::Molecule,
        basis: &Basis,
        aux: &Basis,
        accuracy: Accuracy,
        store_values: usize,
        two_grids: bool,
        derivatives: bool,
    ) -> Result<DfGrid, String> {
        let df = DfDirect::new(basis, aux, accuracy.integral_threshold());
        let k = ExchangeGrid::new(mol, basis, accuracy, two_grids, derivatives)?;
        let mut t = DfGrid { df, k };
        t.df.store(store_values);
        Ok(t)
    }
}

impl ExchangeGrid {
    pub fn new(
        mol: &crate::input::Molecule,
        basis: &Basis,
        accuracy: Accuracy,
        two_grids: bool,
        derivatives: bool,
    ) -> Result<ExchangeGrid, String> {
        let specs = &specs(accuracy, derivatives)[if two_grids { 0 } else { 1 }..];
        let mut t = ExchangeGrid::on(mol, basis, specs, value_cutoff(accuracy))?;
        t.derivatives = derivatives;
        if two_grids {
            t.change = error_budget(accuracy) / if heavy(&mol.charges()) { COARSE_ERROR_HEAVY } else { COARSE_ERROR };
        }
        Ok(t)
    }

    pub(crate) fn on(
        mol: &crate::input::Molecule,
        basis: &Basis,
        specs: &[Spec],
        cutoff: f64,
    ) -> Result<ExchangeGrid, String> {
        used(&[Paper::Neese2009, Paper::Laqua2020, Paper::ObaraSaika1986]);
        let extents = Extents::new(basis, cutoff);
        let ns = basis.shells.len();
        let pairs: Vec<Pair> = crate::par::map(ns, |a| {
            (0..=a).map(|b| Pair::new(basis, a, b)).filter(|p| p.bound() > PAIR_BOUND).collect::<Vec<_>>()
        })
        .into_iter()
        .flatten()
        .collect();
        let mut partners = vec![Vec::new(); ns];
        for (i, p) in pairs.iter().enumerate() {
            partners[p.a].push((p.bound(), p.b as u32, i as u32));
            if p.a != p.b {
                partners[p.b].push((p.bound(), p.a as u32, i as u32));
            }
        }
        for l in &mut partners {
            l.sort_by(|x, y| y.0.total_cmp(&x.0));
        }
        let s = super::overlap(basis);
        let x = super::independent(&s);
        let (atoms, charges) = (&mol.coords_bohr, mol.charges());
        let grids = specs
            .iter()
            .map(|&spec| fit_or_refine((atoms, &charges), spec, basis, &extents, &x)?.corrected(&s, &x))
            .collect::<Result<_, _>>()?;
        let fine_builds = fine_builds(&charges);
        Ok(ExchangeGrid {
            basis: basis.clone(),
            extents,
            pairs,
            partners,
            grids,
            change: f64::INFINITY,
            fine_builds,
            derivatives: false,
        })
    }

    /// The grid for a build: the coarse one, if there are two, or the fine one.
    pub fn grid(&self, coarse: bool) -> &Fitted {
        &self.grids[if coarse { 0 } else { self.grids.len() - 1 }]
    }

    /// The fine grid of energies, where that of derivatives is the finer one: for K of a molecule's many response
    /// densities, which are not differentiated along with the grid. `None` if it has no fewer points or does not
    /// fit the basis set.
    pub fn of_energies(&self, mol: &crate::input::Molecule, accuracy: Accuracy) -> Option<Fitted> {
        if !self.derivatives {
            return None;
        }
        let s = super::overlap(&self.basis);
        let x = super::independent(&s);
        let [_, spec] = specs(accuracy, false);
        let fitted = fit_or_refine((&mol.coords_bohr, &mol.charges()), spec, &self.basis, &self.extents, &x).ok()?;
        if fitted.grid.points >= self.points()[1] {
            return None;
        }
        fitted.corrected(&s, &x).ok()
    }

    /// What a plan knows of it.
    pub fn shape(&self) -> ExchangeGridShape {
        ExchangeGridShape {
            nbf: self.basis.nbf,
            natm: self.basis.shells.last().map_or(0, |s| s.atom + 1),
            screened_pair_work: self.basis.screened_pair_work(),
            points: self.points(),
            fine_builds: self.fine_builds,
            derivatives: self.derivatives,
        }
    }

    /// Points of the coarse and the fine grid.
    pub fn points(&self) -> [usize; 2] {
        [true, false].map(|c| self.grid(c).grid.points)
    }
}

/// Largest error of the grid's overlap, in the orthonormal functions, that Q can correct: a grid
/// beyond it is refused, as its energies are wrong without any other sign (0.95: 0.2 hartree per atom
/// for H₄, issue #15). It is refined first ([`fit_or_refine`]).
const MAX_OVERLAP_ERROR: f64 = 0.25;

/// The overlap matrix on the grid.
fn grid_overlap(grid: &Grid, basis: &Basis, extents: &Extents) -> Mat<f64> {
    let n = basis.nbf;
    let (sg, ..) = crate::par::accumulate(
        grid.batches.len(),
        || (Mat::<f64>::zeros(n, n), Values::default(), Vec::new(), Mat::<f64>::zeros(0, 0)),
        |(sg, v, xw, local), i| {
            let b = &grid.batches[i];
            v.fill(basis, extents, b);
            let (m, nf) = (b.len(), v.functions.len());
            weighted(&v.x, &b.w, xw);
            local.resize_with(nf, nf, |_, _| 0.0);
            let x = faer::MatRef::from_column_major_slice(&v.x, m, nf);
            let xw = faer::MatRef::from_column_major_slice(xw, m, nf);
            faer::linalg::matmul::matmul(
                local.as_mut().submatrix_mut(0, 0, nf, nf),
                faer::Accum::Replace,
                x.transpose(),
                xw,
                1.0,
                faer::Par::Seq,
            );
            for (j, &nu) in v.functions.iter().enumerate() {
                for (i, &mu) in v.functions.iter().enumerate() {
                    sg[(mu, nu)] += local[(i, j)];
                }
            }
        },
        |a, b| a.0 += &b.0,
    );
    sg
}

/// Times a grid may get more directions.
const REFINEMENTS: usize = 2;

/// A grid that fits the basis set, with its overlap in the orthonormal functions.
struct Fitting {
    grid: Grid,
    overlap: Mat<f64>,
}

/// The grid of `spec`, or one with more directions if that does not fit the basis set: nearly
/// dependent functions enlarge the error of the few directions of the coarse grid (rings in
/// def2-TZVPP: 0.4, and 0.02 with the next rules; issue #19).
fn fit_or_refine(
    (atoms, charges): (&[[f64; 3]], &[u32]),
    spec: Spec,
    basis: &Basis,
    extents: &Extents,
    x: &Mat<f64>,
) -> Result<Fitting, String> {
    let reach = basis.reach();
    let fit = |spec| fit(Grid::around(atoms, charges, spec, &reach), basis, extents, x);
    let mut spec = spec;
    let mut fitted = fit(spec);
    for _ in 0..REFINEMENTS {
        let Some(finer) = spec.finer().filter(|_| fitted.is_err()) else { break };
        spec = finer;
        fitted = fit(spec);
    }
    fitted
}

fn refused(off: f64) -> String {
    format!(
        "seminumerical exchange: the grid does not fit this basis set (its overlap is off by {off:.2}); forbid hf.jk.snk (or \
         ks.hybrid.k.snk)"
    )
}

/// The grid, if the error of its overlap can be corrected.
fn fit(grid: Grid, basis: &Basis, extents: &Extents, x: &Mat<f64>) -> Result<Fitting, String> {
    let overlap = x.transpose() * grid_overlap(&grid, basis, extents) * x;
    let off = overlap_error(&overlap);
    if off.is_nan() || off > MAX_OVERLAP_ERROR { Err(refused(off)) } else { Ok(Fitting { grid, overlap }) }
}

fn overlap_error(m: &Mat<f64>) -> f64 {
    let off = Mat::from_fn(m.nrows(), m.ncols(), |i, j| (m[(i, j)] - if i == j { 1.0 } else { 0.0 }).abs());
    (0..m.ncols()).flat_map(|j| off.col_as_slice(j)).fold(0.0f64, |a, &v| a.max(v))
}

impl Fitting {
    /// With the overlap correction.
    fn corrected(self, s: &Mat<f64>, x: &Mat<f64>) -> Result<Fitted, String> {
        used(&[Paper::IzsakNeese2011]);
        // P = S X (Xᵀ S_g X)⁻¹ Xᵀ, which is S S_g⁻¹ without the linearly dependent functions.
        let n = s.nrows();
        let llt = self.overlap.llt(Side::Lower).map_err(|_| refused(overlap_error(&self.overlap)))?;
        let pt = x * llt.solve((s * x).transpose());
        let q = (pt.transpose() + Mat::<f64>::identity(n, n)) * Scale(0.5);
        Ok(Fitted { grid: self.grid, q })
    }
}

/// Whether the coarse grid will probably be refined ([`fit_or_refine`]), guessed in no time for the
/// planner: if an atom has a ring's worth of atoms around it in a plane along two of the axes, all with
/// wide functions. The few directions of the coarse grid suit such a plane badly; turned out of it, the same ring
/// is integrated well. Measured (error of the overlap, limit 0.25): with diffuse functions single rings are above it
/// (benzene, C₆F₆ and C₆Cl₆ in aug-cc-pVDZ: 0.30 to 0.82), with exponents down to 0.10 those of three fused rings
/// (anthracene in def2-TZVP and def2-TZVPP: 0.33 and 0.30), and with 0.12 none (cc-pVTZ: at most 0.14). Molecules without
/// rings, or with rings along no axes, are below it. Missed: naphthalene in def2-TZVP and C₆F₆ (0.25 to 0.29), benzene
/// in cc-pVQZ (0.37), butadiene and pyrrole in 6-31++G**, and turned rings in aug-cc-pVDZ. A miss makes builds on the
/// coarse grid look about twice as cheap.
fn refined(charges: &[u32], atoms: &[[f64; 3]], widest: &[f64]) -> bool {
    /// Largest smallest exponent of the atoms, and how many of these there are around one of them within a distance
    /// (bohr): in a single ring for diffuse functions, in three fused ones for others.
    const WIDE: [(f64, usize, f64); 2] = [(0.06, 5, 6.0), (0.11, 10, 7.5)];
    /// Distance from the plane at most (bohr).
    const FLAT: f64 = 0.1;
    WIDE.iter().any(|&(exponent, ring, across)| {
        let wide: Vec<&[f64; 3]> =
            (0..atoms.len()).filter(|&a| charges[a] > 2 && widest[a] <= exponent).map(|a| &atoms[a]).collect();
        wide.iter().any(|a| {
            let mut flat = [0; 3];
            for b in &wide {
                let d: [f64; 3] = std::array::from_fn(|k| (a[k] - b[k]).abs());
                if d.iter().map(|x| x * x).sum::<f64>() < across * across {
                    (0..3).filter(|&k| d[k] < FLAT).for_each(|k| flat[k] += 1);
                }
            }
            // The atom itself is counted, too.
            flat.iter().any(|&n| n > ring)
        })
    })
}

/// Expected points of the coarse and of the fine grid of an accuracy level, and of all grids tried
/// to set them up. The shapes are those of the molecule and its orbital basis.
pub fn expected_points(
    accuracy: Accuracy,
    derivatives: bool,
    molecule: &Shape,
    basis: &Shape,
) -> Option<([usize; 2], usize)> {
    let (Shape::Molecule { charges, atoms, .. }, Shape::Basis { reach, widest, .. }) = (molecule, basis) else {
        return None;
    };
    let [first, fine] = specs(accuracy, derivatives);
    let fine = points(&fine, charges, reach);
    let mut coarse = points(&first, charges, reach);
    let mut tried = coarse;
    if let Some(finer) = first.finer().filter(|_| refined(charges, atoms, widest)) {
        coarse = points(&finer, charges, reach);
        tried += coarse;
    }
    Some(([coarse, fine], tried + fine))
}

/// Function values times the weights of the points.
pub fn weighted(x: &[f64], w: &[f64], out: &mut Vec<f64>) {
    out.clear();
    for x in x.chunks_exact(w.len().max(1)) {
        out.extend(x.iter().zip(w).map(|(x, w)| x * w));
    }
}

/// Seconds on one core of setting up grids of `points` in all, for `n` functions on `natm` atoms.
pub fn grid_time(points: usize, n: f64, natm: f64) -> f64 {
    let (points, local) = (points as f64, n * near(natm) / natm);
    let cells = CELLS_SHARE * SECONDS_PER_SHARE * points * steps(natm);
    SECONDS_PER_FLOP * (6.0 * n * n * n + 2.0 * points * local * local) + SECONDS_PER_VALUE * points * local + cells
}

#[cfg(test)]
thread_local! {
    /// Plan with the fine grid for every build only (tests that need energies without the errors of
    /// the coarse one).
    pub(crate) static SINGLE_GRID: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Grids for K that a plan can have.
pub struct Choice {
    /// Of the coarse and the fine grid, the same for a single one.
    pub points: [usize; 2],
    /// Of all grids tried to set them up.
    pub setup: usize,
    /// Good enough for derivatives of the energy.
    pub derivatives: bool,
}

/// Two grids, or the fine one for every build; the estimates of builds tell them apart. The finer grid only pays where
/// derivatives ask for it.
pub fn choices(accuracy: Accuracy, molecule: &Shape, basis: &Shape) -> Vec<Choice> {
    let mut choices = Vec::new();
    for derivatives in [false, true] {
        let Some((points, setup)) = expected_points(accuracy, derivatives, molecule, basis) else { continue };
        choices.push(Choice { points, setup, derivatives });
        choices.push(Choice { points: [points[1]; 2], setup: points[1], derivatives });
    }
    #[cfg(test)]
    choices.retain(|c| !SINGLE_GRID.get() || c.points[0] == c.points[1]);
    choices
}

pub struct EriDfGrid;

/// Shares of the plan's memory the three-index integrals may use (one variant each).
const BUDGET_SHARES: [f64; 4] = [0.6, 0.3, 0.1, 0.0];

/// Seconds per point and function near it of setting up a grid: fitted to water/def2-TZVP, benzene/def2-TZVP and
/// decane/def2-SVP (the three within 10%).
const SECONDS_PER_VALUE: f64 = 4.4e-9;

/// Share of the points whose cells are divided: those of the coarse grid are the fine grid's.
const CELLS_SHARE: f64 = 0.85;

/// Share of the points of the atomic grids that is left after the partition: 0.85 to 0.98, the more
/// the smaller the molecule.
const POINTS_LEFT: f64 = 0.9;

fn points(spec: &Spec, charges: &[u32], reach: &[f64]) -> usize {
    // Most atoms are alike: one atomic grid for all of a kind.
    let mut kinds: Vec<((u32, f64), usize)> = Vec::new();
    let atoms = charges.iter().zip(reach).map(|(&z, &r)| {
        kinds.iter().find(|k| k.0 == (z, r)).map(|k| k.1).unwrap_or_else(|| {
            let n = spec.atom_points(z as usize, r);
            kinds.push(((z, r), n));
            n
        })
    });
    (POINTS_LEFT * atoms.sum::<usize>() as f64) as usize
}

/// Atoms that exchange reaches from a point, in a molecule of `natm`: all of a small one, at most
/// [`REACH`] of a large one.
pub fn near(natm: f64) -> f64 {
    /// Fitted to K builds with converged densities on 12 to 62 atoms (see `hf/jk_snk.rs`).
    const REACH: f64 = 44.0;
    natm / (1.0 + natm / REACH)
}

impl Edge for EriDfGrid {
    fn id(&self) -> &'static str {
        "ints.eri.df.grid"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis, Kind::AuxBasis]
    }

    fn output(&self) -> Kind {
        Kind::Eri
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        self.variants(inputs, ctx).into_iter().next()
    }

    fn variants(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Vec<(Estimate, Shape)> {
        let [
            molecule @ Shape::Molecule { natm, charges, .. },
            basis @ Shape::Basis { nbf, screened_pair_work, screened_pair_functions, .. },
            Shape::Basis { nbf: naux, work: aux_work, .. },
        ] = inputs
        else {
            return Vec::new();
        };
        if ctx.accuracy() == Accuracy::Spectroscopic {
            return Vec::new();
        }
        let (n, na) = (*nbf as f64, *naux as f64);
        let total = (screened_pair_functions * na) as usize;
        let mut out: Vec<(Estimate, Shape)> = Vec::new();
        for Choice { points, setup, derivatives } in choices(ctx.accuracy(), molecule, basis) {
            for share in BUDGET_SHARES {
                let kept = total.min((share * ctx.memory_bytes() as f64 / 8.0) as usize);
                let values = kept + fixed(*nbf, *naux);
                if out.iter().any(|(_, s)| matches!(s, Shape::Eri(e) if e.values == values && e.points == points)) {
                    continue; // everything is kept already
                }
                let fraction = kept as f64 / total.max(1) as f64;
                let serial = SECONDS_PER_WORK3 * aux_work * (screened_pair_work * fraction + aux_work)
                    + SECONDS_PER_FLOP * na * na * na / 3.0
                    + grid_time(setup, n, *natm as f64);
                let cost = Estimate {
                    time_s: crate::par::wall_time(serial, ctx.cores(), 0.7),
                    memory_bytes: ((values as f64 + ctx.cores() as f64 * n * n + na * na) * 8.0) as u64,
                    disk_bytes: 0,
                };
                let shape = EriShape {
                    nbf: *nbf,
                    layout: EriLayout::DfGrid,
                    values,
                    aux: *naux,
                    screened_pair_work: *screened_pair_work,
                    cached_fraction: fraction,
                    disk_values: 0,
                    aux_work: *aux_work,
                    points,
                    fine_builds: fine_builds(charges),
                    derivatives,
                    natm: *natm,
                    hermite_work: 0.0,
                };
                out.push((cost, Shape::Eri(shape)));
            }
        }
        out
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let (store, two_grids, derivatives) = match ctx.shape() {
            Shape::Eri(e) => (e.values.saturating_sub(fixed(e.nbf, e.aux)), e.points[0] != e.points[1], e.derivatives),
            _ => (0, true, false),
        };
        let [mol, basis, aux] = inputs else { unreachable!() };
        let t = DfGrid::new(mol.molecule(), basis.basis(), aux.basis(), ctx.accuracy(), store, two_grids, derivatives)?;
        ctx.progress(&format!(
            "  {} auxiliary functions, {:.2} GB three-index integrals in memory, K on {} and {} points",
            t.df.naux,
            t.df.stored_values() as f64 * 8e-9,
            t.k.points()[0],
            t.k.points()[1]
        ));
        Ok(Value::Eri(Eri::DfGrid(Box::new(t))))
    }
}

/// Values held besides the three-index integrals: the metric's factor and the corrections Q.
fn fixed(nbf: usize, naux: usize) -> usize {
    naux * naux + 2 * nbf * nbf
}
