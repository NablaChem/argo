//! `ints.eri.df.grid`: what J by density fitting and K on a grid need (`hf.jk.snk`): the
//! auxiliary metric with as many three-index integrals as the plan's memory holds (the rest is
//! computed again by every build), shell pairs for the potential integrals, and two grids: a fine
//! one for the density and a coarse one for its small changes.

use crate::papers::{Paper, used};
use faer::linalg::solvers::Solve;
use faer::{Mat, Scale, Side};

use super::ao_values::{Extents, Work as AoWork, derivatives, values};
use super::eri::quartet;
use super::potential::Pair;
use super::{Basis, DfDirect, EriWork, SECONDS_PER_FLOP, SECONDS_PER_WORK3};
use crate::grid::{Batch, Grid, Spec};
use crate::planner::{Accuracy, Edge, Eri, EriLayout, EriShape, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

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
fn fine_builds(charges: &[u32]) -> usize {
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
    /// First derivatives along x, y and z, then second ones (xx, xy, xz, yy, yz, zz), as `x`.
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
        all.resize_with([1, 4, 10][order], Vec::new);
        derivatives(basis, &self.shells, batch, order, &mut self.work, &mut all);
        self.x = all.remove(0);
        self.dx = all;
    }
}

pub struct DfGrid {
    pub df: DfDirect,
    /// Three-index integrals of the first auxiliary shells, as [`DfGrid::three_index`] gives them.
    stored: Vec<Vec<f64>>,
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
        let mut t = DfGrid { df, stored: Vec::new(), k };
        // The shells that fit, from the first on.
        let mut left = store_values;
        let kept = (0..t.df.ap.len())
            .take_while(|&p| {
                let size: usize = t.df.kept(p).map(|ib| t.pair_functions(ib)).sum::<usize>() * t.df.nf(p);
                let fits = size <= left;
                left = left.saturating_sub(size);
                fits
            })
            .count();
        t.stored = crate::par::map(kept, |p| {
            let mut out = Vec::new();
            t.compute(p, &mut EriWork::default(), &mut Vec::new(), &mut out);
            out
        });
        Ok(t)
    }

    /// Function pairs of orbital shell pair `ib`.
    pub fn pair_functions(&self, ib: usize) -> usize {
        let p = &self.df.orbital.pairs()[ib];
        p.nfa * p.nfb
    }

    fn compute(&self, p: usize, w: &mut EriWork, block: &mut Vec<f64>, out: &mut Vec<f64>) {
        out.clear();
        for ib in self.df.kept(p) {
            quartet(self.df.orbital.pair(ib), &self.df.ap[p], w, block);
            out.extend_from_slice(block);
        }
    }

    /// (μν|P) for auxiliary shell p, over its kept orbital pairs one after the other, each
    /// [function of a][function of b][function of p]; from memory, else computed into `out`.
    pub fn three_index<'a>(
        &'a self,
        p: usize,
        w: &mut EriWork,
        block: &mut Vec<f64>,
        out: &'a mut Vec<f64>,
    ) -> &'a [f64] {
        if let Some(t) = self.stored.get(p) {
            return t;
        }
        self.compute(p, w, block, out);
        out
    }

    pub fn stored_values(&self) -> usize {
        self.stored.iter().map(Vec::len).sum()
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
            .map(|&spec| fit_or_refine(atoms, &charges, spec, basis, &extents, &x)?.corrected(&s, &x))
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
        let fitted = fit_or_refine(&mol.coords_bohr, &mol.charges(), spec, &self.basis, &self.extents, &x).ok()?;
        if fitted.grid.points >= self.points()[1] {
            return None;
        }
        fitted.corrected(&s, &x).ok()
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
    atoms: &[[f64; 3]],
    charges: &[u32],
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
        "seminumerical exchange: the grid does not fit this basis set (its overlap is off by {off:.2}); forbid hf.jk.snk"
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
/// is integrated well. Measured (error of the overlap, limit 0.25): benzene to anthracene,
/// halogenated benzenes and benzyl are above it with exponents down to 0.10 (def2-TZVP, def2-TZVPP,
/// cc-pVQZ: 0.25 to 0.67; only C₆Cl₆ stays below, 0.15 to 0.22) and with diffuse functions (0.27 to 1.03),
/// but not with 0.12 (cc-pVTZ: at most 0.16). Molecules without rings, or with rings along no axes, are
/// below it. Missed: butadiene and pyrrole in 6-31++G**, and turned rings in aug-cc-pVDZ. A miss makes
/// builds on the coarse grid look about twice as cheap.
fn refined(charges: &[u32], atoms: &[[f64; 3]], widest: &[f64]) -> bool {
    /// Largest smallest exponent of the atoms.
    const WIDE: f64 = 0.11;
    /// Atoms of a ring around one of them.
    const RING: usize = 5;
    /// Distance across a ring, and from its plane, at most (bohr).
    const ACROSS: f64 = 6.0;
    const FLAT: f64 = 0.1;
    let wide: Vec<&[f64; 3]> =
        (0..atoms.len()).filter(|&a| charges[a] > 2 && widest[a] <= WIDE).map(|a| &atoms[a]).collect();
    wide.iter().any(|a| {
        let mut flat = [0; 3];
        for b in &wide {
            let d: [f64; 3] = std::array::from_fn(|k| (a[k] - b[k]).abs());
            if d.iter().map(|x| x * x).sum::<f64>() < ACROSS * ACROSS {
                (0..3).filter(|&k| d[k] < FLAT).for_each(|k| flat[k] += 1);
            }
        }
        // The atom itself is counted, too.
        flat.iter().any(|&n| n > RING)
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
    SECONDS_PER_FLOP * (6.0 * n * n * n + 2.0 * points * local * local) + SECONDS_PER_VALUE * points * local
}

#[cfg(test)]
thread_local! {
    /// Plan with the fine grid for every build only (tests that need energies without the errors of
    /// the coarse one).
    pub(crate) static SINGLE_GRID: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub struct EriDfGrid;

/// Shares of the plan's memory the three-index integrals may use (one variant each).
const BUDGET_SHARES: [f64; 4] = [0.6, 0.3, 0.1, 0.0];

/// Seconds per point and function near it of setting up a grid (Ryzen 5 3600).
const SECONDS_PER_VALUE: f64 = 2.5e-8;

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
        // Two grids, or the fine one for every build; the J/K builder's estimate tells them apart. The
        // finer grid only pays where derivatives ask for it.
        let mut choices = Vec::new();
        for derivatives in [false, true] {
            let Some((grids, setup)) = expected_points(ctx.accuracy(), derivatives, molecule, basis) else { continue };
            choices.push((grids, setup, derivatives));
            choices.push(([grids[1]; 2], grids[1], derivatives));
        }
        #[cfg(test)]
        choices.retain(|(points, ..)| !SINGLE_GRID.get() || points[0] == points[1]);
        for (points, setup, derivatives) in choices {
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
            t.stored_values() as f64 * 8e-9,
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
