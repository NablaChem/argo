//! `hf.exc.direct`, `hf.exc.df` and `hf.exc.jk`: excited states from products of A ± B with trial vectors
//! (`davidson.rs`), which differ in where the products come from.
//!
//! A trial vector b (empty × occupied, per channel) is the density D = C_v b C_oᵀ. With its symmetric part twice
//! S = D + Dᵀ and its antisymmetric one T = D − Dᵀ,
//!
//!   (A + B) b = Δε b + C_vᵀ (c J[S] − K[S]) C_o,   (A − B) b = Δε b − C_vᵀ K[T] C_o,
//!
//! c = 2, 0, 1 for singlets, triplets and unrestricted orbitals (J of both spins there), and A b is half their sum.
//!
//! - `hf.exc.direct`: one pass over the exact integrals for S and T of all vectors;
//! - `hf.exc.jk`: the J/K builds the plan has, one matrix at a time, of every energy model;
//! - `hf.exc.df`: one pass over kept fitted integrals for all vectors, without matrices over functions. Per auxiliary
//!   function, with M = C_vᵀ B C_o, O = C_oᵀ B C_o, E = C_vᵀ B C_v:
//!
//!     (ai|bj) b = M tr(Mᵀ b),   (ab|ij) b = E b O,   (aj|ib) b = M bᵀ M,
//!
//!   and CIS needs only the first two.

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatMut, MatRef, Par, Scale};

use super::davidson::{self, Products, Search};
use super::dense::EFFICIENCY_EIGENVECTORS;
use super::model;
use super::moments::Moments;
use super::{Excited, Method, Spin, Wanted};
use crate::hf::jk_direct::{Symmetry, interleaved, jk_direct_mixed};
use crate::hf::orbitals::Channel;
use crate::hf::second_order::change_on_grid;
use crate::hf::{ScfResult, jk_df};
use crate::input::{Molecule, Reference};
use crate::integrals::eri_df::Real;
use crate::integrals::{Basis, DfTensor, Direct, SECONDS_PER_FLOP};
use crate::papers::{Paper, used};
use crate::planner::{
    Accuracy, Antisymmetric, Edge, Eri, EriLayout, Estimate, Kind, Model, PlanCtx, RunCtx, Shape, Value,
};

/// The excitations of a solution as one vector: channel by channel, empty orbitals fastest.
pub(super) struct Space<'a> {
    pub channels: Vec<Channel<'a>>,
    /// Per channel: where its excitations start, empty and occupied orbitals.
    pub parts: Vec<(usize, usize, usize)>,
    pub gaps: Vec<f64>,
}

impl<'a> Space<'a> {
    pub fn of(r: &'a ScfResult) -> Space<'a> {
        let channels = r.channels();
        let (mut parts, mut gaps) = (Vec::new(), Vec::new());
        for (s, &(c, no)) in channels.iter().enumerate() {
            let e = if s == 0 { &r.mo_energy } else { &r.beta.as_ref().expect("β orbitals").0 };
            parts.push((gaps.len(), c.ncols() - no, no));
            gaps.extend((0..no).flat_map(|i| e[no..].iter().map(move |a| a - e[i])));
        }
        Space { channels, parts, gaps }
    }

    /// The part of column `k` of `x` in channel `s`.
    pub fn part<'x>(&self, x: &'x Mat<f64>, k: usize, s: usize) -> MatRef<'x, f64> {
        let (start, nv, no) = self.parts[s];
        MatRef::from_column_major_slice(&x.col_as_slice(k)[start..start + nv * no], nv, no)
    }

    pub fn part_mut<'x>(&self, x: &'x mut Mat<f64>, k: usize, s: usize) -> MatMut<'x, f64> {
        let (start, nv, no) = self.parts[s];
        MatMut::from_column_major_slice_mut(&mut x.col_as_slice_mut(k)[start..start + nv * no], nv, no)
    }

    pub fn split(&self, x: &Mat<f64>, k: usize) -> Vec<Mat<f64>> {
        (0..self.parts.len()).map(|s| self.part(x, k, s).to_owned()).collect()
    }

    /// C_v b, C_o for column `k` of `b` in channel `s`.
    pub fn factors(&self, b: &Mat<f64>, k: usize, s: usize) -> (Mat<f64>, Mat<f64>) {
        let (c, no) = self.channels[s];
        (c.subcols(no, c.ncols() - no) * self.part(b, k, s), c.subcols(0, no).to_owned())
    }

    /// Channels with excitations.
    fn occupied(&self) -> Vec<usize> {
        (0..self.parts.len()).filter(|&s| self.parts[s].1 * self.parts[s].2 > 0).collect()
    }

    /// The products of all columns from J[S], K[S] and K[T] of each and each channel of [`Self::occupied`].
    fn collect(&self, method: Method, spin: Spin, built: &[Vec<Built>]) -> [Mat<f64>; 2] {
        let m = self.gaps.len();
        let zero = || Mat::<f64>::zeros(m, built.len());
        let (mut plus, mut minus) = (zero(), zero());
        for (k, of) in built.iter().enumerate() {
            let j = of
                .iter()
                .map(|b| &b.j)
                .fold(None, |sum: Option<Mat<f64>>, j| Some(sum.map_or_else(|| j.clone(), |sum| sum + j)));
            let j = j.expect("a channel") * Scale(spin.coulomb());
            for (&s, b) in self.occupied().iter().zip(of) {
                let (c, no) = self.channels[s];
                let (cv, co) = (c.subcols(no, c.ncols() - no), c.subcols(0, no));
                let block = |m: Mat<f64>| cv.transpose() * (m * co);
                self.part_mut(&mut plus, k, s).copy_from(block(&j - &b.k));
                self.part_mut(&mut minus, k, s).copy_from(block(-&b.antisymmetric));
            }
        }
        match method {
            Method::Tdhf => [plus, minus],
            Method::Cis => [(plus + minus) * Scale(0.5), Mat::zeros(m, 0)],
        }
    }
}

/// J[S], K[S] and K[T] of a vector in a channel.
pub struct Built {
    pub j: Mat<f64>,
    pub k: Mat<f64>,
    pub antisymmetric: Mat<f64>,
}

/// The states `wanted` from the products `of(ctx, space, spin, fine, b)`; if there are `coarse` ones they are looked
/// for with those (`fine` = false).
fn states(
    ctx: &mut RunCtx,
    (mol, basis, r): (&Molecule, &Basis, &ScfResult),
    wanted: Wanted,
    coarse: bool,
    mut of: impl FnMut(&mut RunCtx, &Space, Spin, bool, &Mat<f64>) -> Result<[Mat<f64>; 2], String>,
) -> Result<Excited, String> {
    let space = Space::of(r);
    let moments = Moments::new(mol, basis, r);
    let model = model::Model::new(mol, basis, &space)?;
    let mut out = Excited { method: wanted.method, states: Vec::new(), unstable: 0, model: r.model };
    for &spin in wanted.spins.each() {
        let t = std::time::Instant::now();
        let residual = davidson::residual(ctx.accuracy());
        let coarse = coarse.then_some(COARSE_RESIDUAL);
        let search = Search { method: wanted.method, spin, count: wanted.count, residual, coarse };
        let mut products = |b: &Mat<f64>, fine: bool| of(ctx, &space, spin, fine, b);
        let model = model.solve(spin);
        let found = davidson::lowest(&space.gaps, search, Some(&model), &mut products as &mut Products)?;
        let on_fine = if found.fine > 0 { format!(" and {} on the fine grid", found.fine) } else { String::new() };
        ctx.progress(&format!(
            "  {spin:?}: {} products{on_fine} in {} iterations {:.2} s",
            found.products,
            found.iterations,
            t.elapsed().as_secs_f64()
        ));
        out.unstable += found.unstable;
        for (k, &e) in found.energies.iter().enumerate() {
            out.states.push(moments.state(spin, e, space.split(&found.plus, k), space.split(&found.minus, k)));
        }
    }
    out.states.sort_by(|a, b| a.energy.total_cmp(&b.energy));
    Ok(out)
}

/// Residual at which the search goes from the coarse grid to the fine one: about the difference between them.
const COARSE_RESIDUAL: f64 = 1e-3;

/// The sizes of a calculation, for the estimates.
struct Sizes {
    nbf: f64,
    nocc: f64,
    empty: f64,
    channels: f64,
    model: Model,
    wanted: Wanted,
}

impl Sizes {
    fn of(wanted: &Shape, scf: &Shape) -> Option<Sizes> {
        let (Shape::StatesWanted(wanted), Shape::Scf { nbf, nmo, nocc, model, reference, .. }) = (wanted, scf) else {
            return None;
        };
        Some(Sizes {
            nbf: *nbf as f64,
            nocc: *nocc as f64,
            empty: (*nmo - *nocc) as f64,
            channels: if *reference == Reference::Restricted { 1.0 } else { 2.0 },
            model: *model,
            wanted: *wanted,
        })
    }

    fn excitations(&self) -> f64 {
        self.channels * self.nocc * self.empty
    }

    /// Iterations and products of all spins together.
    fn search(&self) -> (f64, f64) {
        let spins = self.wanted.spins.each().len() as f64;
        let followed = (self.wanted.count + davidson::guards(self.wanted.count)) as f64;
        let (iterations, each) = match self.wanted.method {
            Method::Cis => (ITERATIONS_CIS, PRODUCTS_CIS),
            Method::Tdhf => (ITERATIONS_TDHF, PRODUCTS_TDHF),
        };
        (spins * iterations, spins * (each * followed + 2.0).min(self.excitations()))
    }

    /// Trial vectors held, with their products and copies of them.
    fn held(&self) -> f64 {
        let (count, method) = (self.wanted.count, self.wanted.method);
        let vectors = (davidson::vectors(method, count) as f64).min(self.excitations());
        let states = (self.wanted.spins.each().len() * (count + davidson::guards(count))) as f64;
        self.excitations() * ((if method == Method::Cis { 2.0 } else { 3.0 }) * 1.5 * vectors + 8.0 * states)
    }

    /// Time of the algebra of the trial vectors.
    fn algebra(&self, cores: usize) -> f64 {
        let (iterations, products) = self.search();
        let vectors = iterations * 8.0 * self.excitations() * products * self.wanted.count as f64;
        // The model: its integrals, about a function per three of the basis, and its solution.
        let size = self.excitations().min(model::SIZE as f64);
        let spins = self.wanted.spins.each().len() as f64;
        let made = 2.0 * self.nbf * self.nbf * (self.nbf / 3.0) * (self.nocc + self.empty).min(100.0) * self.channels;
        let serial = SECONDS_PER_FLOP * (vectors + made + spins * 25.0 * size.powi(3));
        crate::par::wall_time(serial, cores, EFFICIENCY_EIGENVECTORS) + iterations * SECONDS_PER_ITERATION
    }

    fn shape(&self) -> Shape {
        let numbers = self.wanted.count * self.wanted.spins.each().len() * 2 * self.excitations() as usize;
        Shape::Property { numbers, model: self.model }
    }
}

/// Iterations, and products for each state followed.
const ITERATIONS_CIS: f64 = 9.0;
const PRODUCTS_CIS: f64 = 6.5;
const ITERATIONS_TDHF: f64 = 10.0;
const PRODUCTS_TDHF: f64 = 13.0;
/// Small matrices and parallel regions of an iteration, which only matter for small molecules.
const SECONDS_PER_ITERATION: f64 = 6e-3;

/// `hf.exc.direct`.
pub struct ExcDirect;

/// Vectors of `channels` channels a pass takes within `memory`: per matrix, buffers of J and K on every core, itself,
/// J and K.
fn vectors_per_pass(nbf: usize, channels: usize, cores: usize, memory: u64) -> usize {
    let each = (nbf * nbf * 8 * (2 * cores + 4) * 2 * channels) as u64;
    ((memory / 2 / each.max(1)) as usize).clamp(1, 24)
}

/// The products of `b` in passes over the integrals for as many vectors as `per_pass`.
pub(super) fn direct(
    eri: &Direct,
    space: &Space,
    method: Method,
    spin: Spin,
    per_pass: usize,
    threshold: f64,
    b: &Mat<f64>,
) -> [Mat<f64>; 2] {
    let occupied = space.occupied();
    let mut built: Vec<Vec<Built>> = Vec::new();
    for first in (0..b.ncols()).step_by(per_pass) {
        let ds: Vec<(Mat<f64>, Symmetry)> = (first..b.ncols().min(first + per_pass))
            .flat_map(|k| occupied.iter().map(move |&s| (k, s)))
            .flat_map(|(k, s)| {
                let (x, co) = space.factors(b, k, s);
                let d = x * co.transpose();
                [(&d + d.transpose(), Symmetry::Even), (&d - d.transpose(), Symmetry::Odd)]
            })
            .collect();
        let refs: Vec<_> = ds.iter().map(|(d, s)| (d, *s)).collect();
        let mut jk = jk_direct_mixed(eri, &refs, threshold).into_iter();
        while let Some((j, k)) = jk.next() {
            let (_, antisymmetric) = jk.next().expect("matrices come in pairs");
            if built.last().is_none_or(|of| of.len() == occupied.len()) {
                built.push(Vec::new());
            }
            built.last_mut().expect("just made").push(Built { j, k, antisymmetric });
        }
    }
    space.collect(method, spin, &built)
}

impl Edge for ExcDirect {
    fn id(&self) -> &'static str {
        "hf.exc.direct"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::StatesWanted, Kind::Molecule, Kind::Basis, Kind::Scf, Kind::Eri]
    }

    fn output(&self) -> Kind {
        Kind::ExcitedStates
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [wanted, _, Shape::Basis { screened_pair_work: w, screened_pair_functions: spf, .. }, scf, Shape::Eri(e)] =
            inputs
        else {
            return None;
        };
        let z = Sizes::of(wanted, scf)?;
        if e.layout != EriLayout::Direct {
            return None;
        }
        let (iterations, products) = z.search();
        let channels = z.channels as usize;
        let per_pass = vectors_per_pass(e.nbf, channels, ctx.cores(), ctx.memory_bytes());
        // Every iteration has a pass that is not full.
        let passes = iterations + products / per_pass as f64;
        let matrices = 2.0 * z.channels * products;
        let integrals = (1.0 - e.cached_fraction) * crate::integrals::SECONDS_PER_WORK2 * w * w / 2.0;
        let serial = passes * integrals
            + matrices * spf * spf / 2.0 * crate::hf::hess_cphf::SECONDS_PER_DIGEST
            + SECONDS_PER_FLOP * matrices * 6.0 * z.nbf * z.nbf * z.nocc;
        let in_pass = interleaved((2 * channels * per_pass).min((2.0 * z.channels * products) as usize));
        let cost = Estimate {
            time_s: z.algebra(ctx.cores()) + crate::par::wall_time(serial, ctx.cores(), crate::hf::grad::EFFICIENCY),
            memory_bytes: 8 * (z.held() + in_pass as f64 * z.nbf * z.nbf * (2 * ctx.cores() + 4) as f64) as u64,
            disk_bytes: 0,
        };
        Some((cost, z.shape()))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [Value::StatesWanted(wanted), mol, basis, Value::Scf(r), Value::Eri(Eri::Direct(eri))] = inputs else {
            unreachable!()
        };
        let per_pass = vectors_per_pass(eri.nbf(), r.channels().len(), ctx.cores(), ctx.memory_bytes());
        let threshold = ctx.accuracy().integral_threshold();
        let given = (mol.molecule(), basis.basis(), &**r);
        let found = states(ctx, given, *wanted, false, |_, space, spin, _, b| {
            Ok(direct(eri, space, wanted.method, spin, per_pass, threshold, b))
        })?;
        Ok(found.finish(ctx))
    }
}

/// `hf.exc.jk`.
pub struct ExcJk;

impl Edge for ExcJk {
    fn id(&self) -> &'static str {
        "hf.exc.jk"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::StatesWanted, Kind::Molecule, Kind::Basis, Kind::Scf, Kind::Eri]
    }

    fn output(&self) -> Kind {
        Kind::ExcitedStates
    }

    fn inner(&self) -> &'static [Kind] {
        &[Kind::Jk]
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [wanted, _, _, scf, Shape::Eri(eri)] = inputs else { return None };
        let z = Sizes::of(wanted, scf)?;
        // (Kept fitted integrals have a route of their own.)
        if eri.layout == EriLayout::Df {
            return None;
        }
        let (_, products) = z.search();
        // S and T; fitted, S is the difference of two densities, and T takes the time of two (see `jk_df_direct.rs`).
        let each = if eri.layout == EriLayout::DfDirect { 4.0 } else { 2.0 };
        // On grids those of the states themselves are made on the fine one too.
        let own = z.wanted.count * z.wanted.spins.each().len() * if z.wanted.method == Method::Cis { 1 } else { 2 };
        let fine = if eri.layout == EriLayout::DfGrid { own as f64 } else { 0.0 };
        let builds = z.channels * each * (products + fine);
        // (That of a fitted build is C Cᵀ of as many columns as there are occupied orbitals.)
        let nocc = z.nocc as usize;
        let rank = if eri.layout == EriLayout::DfDirect { nocc } else { 2 * nocc };
        let iterations = (eri.fine_builds as f64 * (products + fine) / fine.max(1.0)).round().max(1.0) as usize;
        let density = Shape::Density { nbf: eri.nbf, nocc, rank, scf_iterations: iterations };
        let given = [(Kind::Eri, Shape::Eri(eri.clone())), (Kind::Density, density)];
        let jk = ctx.subplan(Kind::Jk, &given, builds as usize)?;
        let serial = SECONDS_PER_FLOP * builds * 8.0 * z.nbf * z.nbf * z.nocc;
        let matrices = (4.0 * z.channels
            + 3.0 * z.channels * davidson::vectors(z.wanted.method, z.wanted.count) as f64 / 3.0)
            * z.nbf
            * z.nbf;
        let own = Estimate {
            time_s: crate::par::wall_time(serial, ctx.cores(), 0.6) + z.algebra(ctx.cores()),
            memory_bytes: jk.memory_bytes + 8 * (z.held() + matrices) as u64,
            disk_bytes: 0,
        };
        Some((jk.then(own), z.shape()))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [Value::StatesWanted(wanted), mol, basis, Value::Scf(r), eri] = inputs else { unreachable!() };
        let grid = matches!(eri, Value::Eri(Eri::DfGrid(_)));
        let given = (mol.molecule(), basis.basis(), &**r);
        let found = states(ctx, given, *wanted, grid, |ctx, space, spin, fine, b| {
            let mut built = Vec::new();
            for k in 0..b.ncols() {
                let mut of = Vec::new();
                for s in space.occupied() {
                    let (x, co) = space.factors(b, k, s);
                    let (j, k) = inner_jk(ctx, eri, &x, &co, Symmetry::Even, fine)?;
                    let (_, antisymmetric) = inner_jk(ctx, eri, &x, &co, Symmetry::Odd, fine)?;
                    of.push(Built { j, k, antisymmetric });
                }
                built.push(of);
            }
            Ok(space.collect(wanted.method, spin, &built))
        })?;
        Ok(found.finish(ctx))
    }
}

/// J and K of U Vᵀ + V Uᵀ or U Vᵀ − V Uᵀ from the inner plan for J and K; `fine`: on the fine grid, if there are two.
pub(super) fn inner_jk(
    ctx: &mut RunCtx,
    eri: &Value,
    u: &Mat<f64>,
    v: &Mat<f64>,
    symmetry: Symmetry,
    fine: bool,
) -> Result<(Mat<f64>, Mat<f64>), String> {
    let build = |ctx: &mut RunCtx, d: Value| match ctx.run_sub(Kind::Jk, &[(Kind::Eri, eri), (Kind::Density, &d)])? {
        Value::Jk { j, k } => Ok((j, k)),
        _ => unreachable!(),
    };
    let grid = matches!(eri, Value::Eri(Eri::DfGrid(_)));
    if symmetry == Symmetry::Odd {
        let tolerance = ctx.tolerance();
        if grid {
            ctx.set_tolerance(if fine { 0.0 } else { crate::hf::jk_snk::COARSE_TOLERANCE });
        }
        let built = build(ctx, Value::Antisymmetric(Antisymmetric { u: u.clone(), w: v.clone() }));
        ctx.set_tolerance(tolerance);
        return built;
    }
    if matches!(eri, Value::Eri(Eri::Df(_) | Eri::DfDirect(_))) {
        // (Fitted J and K factorize the density.)
        let (plus, minus) = (v + u, v - u);
        let (jp, kp) = build(ctx, Value::Mat(&plus * plus.transpose()))?;
        let (jm, km) = build(ctx, Value::Mat(&minus * minus.transpose()))?;
        return Ok(((jp - jm) * Scale(0.5), (kp - km) * Scale(0.5)));
    }
    let d = u * v.transpose();
    let d = &d + d.transpose();
    if grid {
        change_on_grid(ctx, &d, fine, &mut |ctx, d| build(ctx, Value::Mat(d.clone())))
    } else {
        build(ctx, Value::Mat(d))
    }
}

/// `hf.exc.df`.
pub struct ExcDf;

/// How `hf.exc.df` makes its products.
struct FittedWay {
    /// From integrals over all orbitals, made once, instead of those over functions.
    orbitals: bool,
    /// Operations before the first product, and in all products.
    once: f64,
    every: f64,
    /// Bytes besides the kept integrals.
    bytes: u64,
}

impl FittedWay {
    /// The way with fewer operations (in double precision, of which single precision is half) of those that fit next to the kept integrals (`kept` bytes) in `memory`.
    fn of(z: &Sizes, naux: usize, on_disk: bool, kept: u64, single: bool, cores: usize, memory: u64) -> FittedWay {
        let (n, no, nv, ch) = (z.nbf, z.nocc, z.empty, z.channels);
        let (nmo, naux, cores) = (no + nv, naux as f64, cores as f64);
        let tdhf = z.wanted.method == Method::Tdhf;
        let followed = (z.wanted.count + davidson::guards(z.wanted.count)) as f64;
        // Vectors of an iteration.
        let vectors = (if tdhf { 2.0 } else { 1.0 } * followed + 4.0).min(z.excitations());
        let (iterations, products) = z.search();
        let small = products * 2.0 * nv * no * no * if tdhf { 3.0 } else { 1.0 };
        let results = vectors * nv * no * if tdhf { 4.0 } else { 2.0 };
        let pieces = if on_disk { 2 * crate::integrals::eri_df::PIECE_BYTES as u64 } else { 0 };
        let bytes = |x: f64| (8.0 * (z.held() + ch * x)) as u64 + pieces;
        let part = if single { 0.5 } else { 1.0 };
        let orbitals = FittedWay {
            orbitals: true,
            once: part * naux * ch * 2.0 * (n * n * nmo + n * nmo * nmo),
            every: part * naux * ch * (products * 2.0 * nv * nv * no + small),
            bytes: bytes(part * naux * nmo * nmo + cores * (n * n + n * nmo + nmo * nmo).max(results)),
        };
        let functions = FittedWay {
            orbitals: false,
            once: 0.0,
            every: part * naux * ch * ((products + iterations) * 2.0 * (n * n * no + n * nv * no) + small),
            bytes: bytes(cores * (n * n + (vectors + 1.0) * n * no + results) + vectors * n * no),
        };
        let fits = orbitals.bytes + kept < memory / 10 * 9;
        if fits && orbitals.once + orbitals.every < functions.every { orbitals } else { functions }
    }
}

/// The blocks of B^P over the orbitals of a channel that a product needs.
struct Blocks<'b, T: Real> {
    /// C_vᵀ B C_o and C_oᵀ B C_o.
    m: MatRef<'b, T>,
    o: MatRef<'b, T>,
}

/// Per core and channel: for CIS A b in `plus`; for TD-HF −(aj|ib) b in `plus` and −(ab|ij) b in `minus`. And E b.
struct Work<T: Real> {
    plus: Vec<Mat<T>>,
    minus: Vec<Mat<T>>,
    /// The Coulomb part of A + B apart from the exchange, which both products need.
    coulomb: Vec<Mat<T>>,
    eb: Vec<Mat<T>>,
    small: Vec<Mat<T>>,
}

/// The columns of vector `k`.
fn columns<T: Real>(m: &mut Mat<T>, k: usize, no: usize) -> MatMut<'_, T> {
    m.as_mut().subcols_mut(k * no, no)
}

/// Adds the products of one auxiliary function, with E b in `w.eb`.
fn add_products<T: Real>(method: Method, coulomb: T, bs: &[Mat<T>], of: &[Blocks<T>], w: &mut Work<T>) {
    let nd = bs[0].ncols() / of[0].o.nrows().max(1);
    let zero = T::of(0.0);
    // c tr(Mᵀ b) of all channels.
    let mut gamma = vec![zero; nd];
    if coulomb != zero {
        for (x, b) in of.iter().zip(bs) {
            let no = x.o.nrows();
            for (k, g) in gamma.iter_mut().enumerate() {
                for i in 0..no {
                    for (&b, &m) in b.col_as_slice(k * no + i).iter().zip(x.m.col(i).iter()) {
                        *g = b.mul_add(m, *g);
                    }
                }
            }
        }
        gamma.iter_mut().for_each(|g| *g = *g * coulomb);
    }
    for (s, x) in of.iter().enumerate() {
        let no = x.o.nrows();
        let Work { plus, minus, coulomb: apart, eb, small } = w;
        let tdhf = method == Method::Tdhf;
        // Mᵀ b of all vectors at once.
        if tdhf {
            matmul(small[s].as_mut(), Accum::Replace, x.m.transpose(), bs[s].as_ref(), T::of(1.0), Par::Seq);
        }
        for (k, &g) in gamma.iter().enumerate() {
            if g != zero {
                let out = columns(if tdhf { &mut apart[s] } else { &mut plus[s] }, k, no);
                faer::zip!(out, x.m).for_each(|faer::unzip!(o, m)| *o = g.mul_add(*m, *o));
            }
            let direct = eb[s].subcols(k * no, no);
            if tdhf {
                matmul(
                    columns(&mut plus[s], k, no),
                    Accum::Add,
                    x.m,
                    small[s].subcols(k * no, no).transpose(),
                    T::of(-1.0),
                    Par::Seq,
                );
                matmul(columns(&mut minus[s], k, no), Accum::Add, direct, x.o, T::of(-1.0), Par::Seq);
            } else {
                matmul(columns(&mut plus[s], k, no), Accum::Add, direct, x.o, T::of(-1.0), Par::Seq);
            }
        }
    }
}

/// The products of all columns of `b` in one pass over the auxiliary functions: from the integrals over orbitals `mo`
/// if they are kept, else from those over functions.
pub(super) fn fitted<T: Real>(
    t: &DfTensor,
    mo: Option<&[Vec<T>]>,
    space: &Space,
    method: Method,
    spin: Spin,
    b: &Mat<f64>,
) -> Result<[Mat<f64>; 2], String> {
    used(&[Paper::Weigend2002]);
    let (nd, n) = (b.ncols(), t.nbf);
    let coulomb = T::of(spin.coulomb() * if method == Method::Tdhf { 2.0 } else { 1.0 });
    // Per channel: b of all vectors side by side.
    let bs: Vec<Mat<T>> = space
        .parts
        .iter()
        .enumerate()
        .map(|(s, &(_, nv, no))| {
            let mut out = Mat::zeros(nv, nd * no);
            for k in 0..nd {
                let part = space.part(b, k, s);
                (0..no).for_each(|i| (0..nv).for_each(|a| out[(a, k * no + i)] = T::of(part[(a, i)])));
            }
            out
        })
        .collect();
    let zero = || {
        let of = |f: &dyn Fn(usize, usize) -> Mat<T>| space.parts.iter().map(|&(_, nv, no)| f(nv, no)).collect();
        let tdhf = method == Method::Tdhf;
        Work {
            plus: of(&|nv, no| Mat::zeros(nv, nd * no)),
            minus: of(&|nv, no| Mat::zeros(nv, if tdhf { nd * no } else { 0 })),
            coulomb: of(&|nv, no| Mat::zeros(nv, if tdhf { nd * no } else { 0 })),
            eb: of(&|nv, no| Mat::zeros(nv, nd * no)),
            small: of(&|_, no| Mat::zeros(no, if tdhf { nd * no } else { 0 })),
        }
    };
    let add = |a: &mut Work<T>, b: Work<T>| {
        a.plus.iter_mut().zip(&b.plus).for_each(|(a, b)| *a += b);
        a.minus.iter_mut().zip(&b.minus).for_each(|(a, b)| *a += b);
        a.coulomb.iter_mut().zip(&b.coulomb).for_each(|(a, b)| *a += b);
    };
    let sum = match mo {
        Some(mo) => crate::par::accumulate(
            t.naux,
            zero,
            |w, p| {
                let whole: Vec<MatRef<T>> = mo
                    .iter()
                    .zip(&space.parts)
                    .map(|(v, &(_, nv, no))| {
                        let nmo = nv + no;
                        MatRef::from_column_major_slice(&v[p * nmo * nmo..][..nmo * nmo], nmo, nmo)
                    })
                    .collect();
                let mut of = Vec::new();
                for (s, x) in whole.iter().enumerate() {
                    let (_, nv, no) = space.parts[s];
                    matmul(
                        w.eb[s].as_mut(),
                        Accum::Replace,
                        x.submatrix(no, no, nv, nv),
                        bs[s].as_ref(),
                        T::of(1.0),
                        Par::Seq,
                    );
                    of.push(Blocks { m: x.submatrix(no, 0, nv, no), o: x.submatrix(0, 0, no, no) });
                }
                add_products(method, coulomb, &bs, &of, w);
            },
            add,
        ),
        None => {
            // C_v b of all vectors, then C_o; and C, over functions in the order of the tensor.
            let orbitals: Vec<(Mat<T>, Mat<T>)> = space
                .channels
                .iter()
                .zip(&bs)
                .map(|(&(c, no), b)| {
                    let c: Mat<T> = t.in_band_order(c);
                    let mut x = Mat::zeros(n, (nd + 1) * no);
                    let par = faer::get_global_parallelism();
                    let cv = c.subcols(no, c.ncols() - no);
                    matmul(x.as_mut().subcols_mut(0, nd * no), Accum::Replace, cv, b.as_ref(), T::of(1.0), par);
                    x.as_mut().subcols_mut(nd * no, no).copy_from(c.subcols(0, no));
                    (c, x)
                })
                .collect();
            let zero = || {
                let half: Vec<Mat<T>> = orbitals.iter().map(|(_, x)| Mat::zeros(n, x.ncols())).collect();
                (zero(), vec![T::of(0.0); n * n], half)
            };
            let np = t.pairs.len();
            let pass = |(w, dense, half): &mut (Work<T>, Vec<T>, Vec<Mat<T>>), _: usize, rows: &[f64]| {
                for row in rows.chunks_exact(np) {
                    t.unpack(row, dense);
                    let mut blocks = Vec::new();
                    for (s, (c, x)) in orbitals.iter().enumerate() {
                        let (_, nv, no) = space.parts[s];
                        t.band_product(dense, x.as_ref(), half[s].as_mut());
                        let (xb, xo) = half[s].split_at_col(nd * no);
                        let cv = c.subcols(no, nv);
                        matmul(w.eb[s].as_mut(), Accum::Replace, cv.transpose(), xb, T::of(1.0), Par::Seq);
                        let mut m = Mat::<T>::zeros(nv + no, no);
                        matmul(m.as_mut(), Accum::Replace, c.transpose(), xo, T::of(1.0), Par::Seq);
                        blocks.push((m, no, nv));
                    }
                    let of: Vec<Blocks<T>> = blocks
                        .iter()
                        .map(|(m, no, nv)| Blocks { m: m.subrows(*no, *nv), o: m.subrows(0, *no) })
                        .collect();
                    add_products(method, coulomb, &bs, &of, w);
                }
            };
            t.for_row_blocks(1, zero, pass, |a, b| add(&mut a.0, b.0))?.0
        }
    };
    let (m, tdhf) = (b.nrows(), method == Method::Tdhf);
    let (mut plus, mut minus) = (Mat::zeros(m, nd), Mat::zeros(m, if tdhf { nd } else { 0 }));
    for (s, &(_, _, no)) in space.parts.iter().enumerate() {
        for k in 0..nd {
            let (mut p, x) = (space.part_mut(&mut plus, k, s), sum.plus[s].subcols(k * no, no));
            let of = |m: MatRef<T>, a: usize, i: usize| -> f64 { m[(a, i)].into() };
            if !tdhf {
                (0..no).for_each(|i| (0..x.nrows()).for_each(|a| p[(a, i)] = of(x, a, i)));
                continue;
            }
            let (e, c) = (sum.minus[s].subcols(k * no, no), sum.coulomb[s].subcols(k * no, no));
            let mut d = space.part_mut(&mut minus, k, s);
            for i in 0..no {
                for a in 0..x.nrows() {
                    let (x, e) = (of(x, a, i), of(e, a, i));
                    p[(a, i)] = of(c, a, i) + x + e;
                    d[(a, i)] = e - x;
                }
            }
        }
    }
    Ok([plus, minus])
}

impl Edge for ExcDf {
    fn id(&self) -> &'static str {
        "hf.exc.df"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::StatesWanted, Kind::Molecule, Kind::Basis, Kind::Scf, Kind::Eri]
    }

    fn output(&self) -> Kind {
        Kind::ExcitedStates
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [wanted, _, _, scf, eri @ Shape::Eri(e)] = inputs else { return None };
        let z = Sizes::of(wanted, scf)?;
        if e.layout != EriLayout::Df {
            return None;
        }
        let read = match (e.disk_values, ctx.disk_speed()) {
            (0, _) => 0.0,
            (_, None) => return None,
            (values, Some(speed)) => values as f64 * 8.0 * speed.read_s_per_byte,
        };
        let way = FittedWay::of(
            &z,
            e.aux,
            e.disk_values > 0,
            eri.bytes(),
            single(ctx.accuracy()),
            ctx.cores(),
            ctx.memory_bytes(),
        );
        let wall = |serial: f64| crate::par::wall_time(serial, ctx.cores(), EFFICIENCY_FITTED);
        let passes = if way.orbitals { 1.0 } else { z.search().0 };
        let time = wall(SECONDS_PER_FLOP * (way.once + way.every)).max(passes * read);
        let cost = Estimate { time_s: 1e-4 + time + z.algebra(ctx.cores()), memory_bytes: way.bytes, disk_bytes: 0 };
        Some((cost, z.shape()))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [Value::StatesWanted(wanted), mol, basis, scf @ Value::Scf(r), eri @ Value::Eri(Eri::Df(t))] = inputs
        else {
            unreachable!()
        };
        let z = Sizes::of(&Shape::StatesWanted(*wanted), &scf.shape()).expect("a solution");
        let kept = eri.shape().bytes();
        let way =
            FittedWay::of(&z, t.naux, t.disk.is_some(), kept, single(ctx.accuracy()), ctx.cores(), ctx.memory_bytes());
        let given = (mol.molecule(), basis.basis(), &**r);
        let found = if single(ctx.accuracy()) {
            fitted_states::<f32>(ctx, t, given, *wanted, way.orbitals)?
        } else {
            fitted_states::<f64>(ctx, t, given, *wanted, way.orbitals)?
        };
        Ok(found.finish(ctx))
    }
}

pub(super) const EFFICIENCY_FITTED: f64 = 0.6;

/// Whether single precision, which costs half, is enough: rounding leaves relative errors of about 1e-6 in a product,
/// well below the residuals asked for.
pub(super) fn single(accuracy: Accuracy) -> bool {
    davidson::residual(accuracy) >= 1e-5
}

fn fitted_states<T: Real>(
    ctx: &mut RunCtx,
    t: &DfTensor,
    given: (&Molecule, &Basis, &ScfResult),
    wanted: Wanted,
    orbitals: bool,
) -> Result<Excited, String> {
    let mo = if orbitals { Some(jk_df::orbital_integrals::<T>(t, &given.2.channels())?) } else { None };
    states(ctx, given, wanted, false, |_, space, spin, _, b| fitted(t, mo.as_deref(), space, wanted.method, spin, b))
}
