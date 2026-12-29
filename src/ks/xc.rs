//! The functional on a grid: the grid, energy and potentials for the electrons of an SCF iteration by two algorithms,
//! its answers to changes of these electrons by two as well, and what the rest of the code asks of the functional ([`OnGrid`]).

use std::sync::Arc;

use faer::Mat;

use super::{Coarse, KohnSham, XcField, XcFn, XcKernel};
use crate::integrals::SECONDS_PER_FLOP;
use crate::papers::{Paper, used};
use crate::planner::{Edge, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};
use crate::xc::Functional;
use crate::xc::matrices::{Change, Electrons, Held, Points, Response, Xc, forms_bytes, kernel_bytes};
use crate::xc::plan::{self, COARSE, COARSE_CUTOFF, Work, cutoff, spec, wall_time};

/// `ks.grid`: the grid of the accuracy level. `ks.grid.coarse`: with a coarse one besides, which takes over most
/// evaluations of an SCF ([`Coarse`]).
pub struct Grid {
    pub coarse: bool,
}

impl Edge for Grid {
    fn id(&self) -> &'static str {
        if self.coarse { "ks.grid.coarse" } else { "ks.grid" }
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis]
    }

    fn output(&self) -> Kind {
        Kind::XcGrid
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [Shape::Molecule { charges, .. }, Shape::Basis { functions, .. }] = inputs else { return None };
        let accuracy = ctx.accuracy();
        let work = Work::expected(functions, charges, spec(accuracy), cutoff(accuracy));
        let coarse = self.coarse.then(|| Work::expected(functions, charges, COARSE, COARSE_CUTOFF));
        let time_s = work.setup(ctx.cores()) + coarse.map_or(0.0, |c| c.setup(ctx.cores()));
        let memory_bytes = 2 * work.grid_bytes() + coarse.map_or(0, |c| 2 * c.grid_bytes());
        Some((Estimate { time_s, memory_bytes, disk_bytes: 0 }, Shape::XcGrid(work, coarse)))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let (mol, basis) = (inputs[0].molecule(), inputs[1].basis());
        let mut points = Points::new(mol, basis, ctx.accuracy());
        ctx.progress(&format!("  {} points", points.grid.points));
        if self.coarse {
            let coarse = Points::on(mol, basis, COARSE, COARSE_CUTOFF);
            ctx.progress(&format!("  {} points on the way to the solution", coarse.grid.points));
            points.coarse = Some(Arc::new(coarse));
        }
        Ok(Value::XcGrid(Arc::new(points)))
    }
}

/// `ks.xc.density`, `ks.xc.orbitals`: energy and potentials with the density at the points from its matrix (points ×
/// functions near² operations), or from the occupied orbitals (points × functions near × orbitals; from the matrix as
/// long as an SCF has no orbitals).
pub struct Potential {
    pub orbitals: bool,
}

impl Edge for Potential {
    fn id(&self) -> &'static str {
        if self.orbitals { "ks.xc.orbitals" } else { "ks.xc.density" }
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Functional, Kind::XcGrid, Kind::Electrons]
    }

    fn output(&self) -> Kind {
        Kind::Xc
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [Shape::Functional(f), Shape::XcGrid(work, _), Shape::Electrons { nbf, occupied, builds, .. }] = inputs
        else {
            return None;
        };
        let (channels, gradient, cores) = (occupied.len(), f.gradient(), ctx.cores());
        if f.components.is_empty() {
            let nothing = Estimate { time_s: 0.0, memory_bytes: 0, disk_bytes: 0 };
            return (!self.orbitals).then_some((nothing, Shape::Xc { nbf: *nbf, channels }));
        }
        let from_matrices = work.from_matrices(channels, gradient);
        let serial = if self.orbitals {
            let first = 1.0 / (*builds).max(1) as f64;
            first * from_matrices + (1.0 - first) * work.from_orbitals(occupied, gradient)
        } else {
            from_matrices + matrices_time(*nbf, occupied)
        };
        let cost = Estimate {
            time_s: wall_time(serial, (channels * nbf * nbf) as f64, cores),
            memory_bytes: work.memory_bytes(*nbf, channels, gradient, cores),
            disk_bytes: 0,
        };
        Some((cost, Shape::Xc { nbf: *nbf, channels }))
    }

    fn run(&self, inputs: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
        let [Value::Functional(f), Value::XcGrid(points), Value::Electrons(electrons)] = inputs else { unreachable!() };
        used(&[Paper::KohnSham1965, Paper::Pople1992]);
        let xc = match electrons {
            // (Exact exchange alone.)
            _ if f.components.is_empty() => {
                Xc { energy: 0.0, electrons: Vec::new(), potentials: nothing(electrons.electrons()) }
            }
            Held::Orbitals(c) if !self.orbitals => {
                let d: Vec<_> = c.iter().map(|o| crate::hf::density_of(o, c.len())).collect();
                points.energy(f, Electrons::Matrices(&d))
            }
            _ => points.energy(f, electrons.electrons()),
        };
        Ok(Value::Xc(xc))
    }
}

/// Potentials of a functional without components.
fn nothing(electrons: Electrons) -> Vec<Mat<f64>> {
    let n = match electrons {
        Electrons::Matrices(d) => d[0].nrows(),
        Electrons::Orbitals(c) => c[0].nrows(),
    };
    vec![Mat::zeros(n, n); electrons.channels()]
}

/// Their changes.
struct NoKernel;

impl XcKernel for NoKernel {
    fn of_matrices(&self, changes: &[Vec<Mat<f64>>]) -> Vec<Vec<Mat<f64>>> {
        changes.iter().map(|d| nothing(Electrons::Matrices(d))).collect()
    }

    fn of_orbitals(&self, _: &[Mat<f64>], xs: &[Vec<Mat<f64>>]) -> Vec<Vec<Mat<f64>>> {
        xs.iter().map(|x| x.iter().map(|x| Mat::zeros(x.nrows(), x.ncols())).collect()).collect()
    }
}

/// Seconds of the density matrices of the orbitals of every channel.
pub(super) fn matrices_time(nbf: usize, occupied: &[usize]) -> f64 {
    SECONDS_PER_FLOP * 2.0 * (nbf * nbf * occupied.iter().sum::<usize>()) as f64
}

/// Energy and potentials for `electrons` as planned.
pub(super) fn evaluate(
    ctx: &mut RunCtx,
    f: &'static Functional,
    points: &Value,
    electrons: Electrons,
) -> Result<Xc, String> {
    let electrons = Value::Electrons(electrons.into());
    let given = [(Kind::Functional, &Value::Functional(f)), (Kind::XcGrid, points), (Kind::Electrons, &electrons)];
    match ctx.run_sub(Kind::Xc, &given)? {
        Value::Xc(xc) => Ok(xc),
        _ => unreachable!(),
    }
}

/// `run` with the functional on `grid`: with the coarse one of it, if there is one, for the way to solutions.
pub(super) fn with_functional<T>(
    f: &'static Functional,
    grid: &Value,
    memory: u64,
    run: impl FnOnce(KohnSham) -> T,
) -> T {
    let field = OnGrid::new(f, grid, memory);
    let fine: &XcFn = &|ctx, electrons| evaluate(ctx, f, grid, electrons);
    // (Without components there is nothing to save.)
    let coarse = OnGrid::points(grid).coarse.clone().filter(|_| !f.components.is_empty()).map(Value::XcGrid);
    let on_coarse: &XcFn = &|ctx, electrons| evaluate(ctx, f, coarse.as_ref().expect("a coarse grid"), electrons);
    let way = coarse.as_ref().map(|_| Coarse::new(on_coarse));
    run(KohnSham { field: &field, build: fine, coarse: way.as_ref() })
}

/// Share of the plan's memory the kernel may take to be kept, and the sums over the cores in a pass of the response.
const KERNEL_SHARE: f64 = 0.1;
const SUMS_SHARE: f64 = 0.1;

/// Whether the kernel is evaluated once and kept in memory.
pub(super) fn kept(points: f64, channels: usize, f: &Functional, memory: u64) -> bool {
    kernel_bytes(points, channels, f) as f64 <= KERNEL_SHARE * memory as f64
}

/// Share of the plan's memory for the derivatives of the potentials that a pass over the grid makes.
const SECOND_SHARE: f64 = 0.3;

/// Wall time and bytes of the second derivatives at a fixed density, for so many functions of so many atoms.
pub(super) fn second_derivatives(
    work: &Work,
    f: &Functional,
    channels: usize,
    (nbf, natm): (usize, usize),
    memory: u64,
    cores: usize,
) -> (f64, u64) {
    let together = plan::atoms_together(nbf, natm, channels, (SECOND_SHARE * memory as f64) as u64);
    let serial = work.second_derivatives(channels, f.gradient(), (natm, nbf), natm.div_ceil(together));
    let bytes = work.second_derivative_bytes((nbf, natm), channels, f.gradient(), (together, cores));
    (wall_time(serial, 0.0, cores), bytes)
}

/// `ks.xc.response.density`, `ks.xc.response.orbitals`: the kernel at the density of the electrons, evaluated once and
/// kept if it is a small part of the memory, else in every pass, and its products with changes of the occupied orbitals
/// (as many as the electrons have `builds`, `together` of them at once): by way of the density matrices (points × functions near²) or not (points ×
/// functions near × orbitals).
///
/// `ks.xc.response.density.coarse`, `ks.xc.response.orbitals.coarse`: the same with the kernel of the coarse grid, for
/// problems whose solution makes something stationary, and what is missing then in the products of the solutions with each
/// other ([`XcKernel::missing`]).
///
/// With κ the solution of A κ = b, the Hessian has κ·A κ − 2 κ·b. With A_c of the coarse grid, κ_c is off by A⁻¹(A − A_c) κ_c,
/// and with A in this form at κ_c the Hessian is off by the square of that only. So the fine grid takes part once, whatever
/// the number of iterations, and with half a pass: the changes of the density at its points are enough, no potential is made.
pub struct Responses {
    pub orbitals: bool,
    pub coarse: bool,
}

/// How many changes whose sums are `columns` columns over `n` functions, and that take as much themselves `with` times, are
/// made in a pass with `memory` for all sums.
fn together(n: usize, columns: usize, with: usize, memory: u64, cores: usize) -> usize {
    let one = (8 * n * columns * (cores + 1 + with)) as u64;
    ((SUMS_SHARE * memory as f64) as u64 / one.max(1)).max(1) as usize
}

impl Edge for Responses {
    fn id(&self) -> &'static str {
        match (self.orbitals, self.coarse) {
            (false, false) => "ks.xc.response.density",
            (true, false) => "ks.xc.response.orbitals",
            (false, true) => "ks.xc.response.density.coarse",
            (true, true) => "ks.xc.response.orbitals.coarse",
        }
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Functional, Kind::XcGrid, Kind::Electrons]
    }

    fn output(&self) -> Kind {
        Kind::XcResponse
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [
            Shape::Functional(f),
            Shape::XcGrid(fine, coarse),
            Shape::Electrons { nbf, occupied, builds, together: most },
        ] = inputs
        else {
            return None;
        };
        // (Fields come with the coordinates, in the place of the last atom.)
        let builds = &if self.coarse { builds * most / most.saturating_sub(3).max(1) } else { *builds };
        // (Without components there is nothing to save.)
        let work = match coarse {
            Some(coarse) if self.coarse && !f.components.is_empty() => coarse,
            _ if self.coarse => return None,
            _ => fine,
        };
        let (n, channels, gradient, cores, memory) =
            (*nbf, occupied.len(), f.gradient(), ctx.cores(), ctx.memory_bytes());
        let mut cost = if self.orbitals {
            let columns = occupied.iter().sum();
            let count = together(n, columns, 0, memory, cores).min(*most);
            let keep = kept(work.points, channels, f, memory);
            let density: f64 = occupied.iter().map(|&n| work.orbitals(n, gradient)).sum();
            let once = work.kernel(channels, gradient, density, keep);
            let pass = work.response_of_orbitals(occupied, gradient, count) + if keep { 0.0 } else { once };
            let own = if keep { kernel_bytes(work.points, channels, f) } else { 0 };
            let passes = builds.div_ceil(count.max(1)) as f64;
            Estimate {
                time_s: if keep { wall_time(once, 0.0, cores) } else { 0.0 }
                    + passes * wall_time(pass, (count * n * columns) as f64, cores),
                memory_bytes: own
                    + work.memory_bytes(n, 0, gradient, cores)
                    + (8 * count * n * columns * (cores + 1)) as u64,
                disk_bytes: 0,
            }
        } else {
            let count = together(n, channels * n, 1, memory, cores).min(*most);
            let mut cost = responses(work, f, n, occupied, [*builds, count], memory, cores);
            // (The changes of the matrices, and the potentials times the orbitals.)
            cost.time_s += crate::par::wall_time(2.0 * *builds as f64 * matrices_time(n, occupied), cores, 0.7);
            cost.memory_bytes += (8 * count * channels * n * n) as u64;
            cost
        };
        if self.coarse {
            let density: f64 = occupied.iter().map(|&n| fine.orbitals(n, gradient)).sum();
            let serial = fine.kernel(channels, gradient, density, false)
                + [fine, work].map(|w| w.forms(occupied, gradient, *most)).iter().sum::<f64>();
            cost.time_s += wall_time(serial, (most * most) as f64, cores);
            let own = if kept(work.points, channels, f, memory) { kernel_bytes(work.points, channels, f) } else { 0 };
            let forms = own + fine.memory_bytes(n, 0, gradient, cores) + forms_bytes(channels, gradient, *most, cores);
            cost.memory_bytes = cost.memory_bytes.max(forms + (8 * most * n * occupied.iter().sum::<usize>()) as u64);
        }
        Some((cost, Shape::XcResponse))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [Value::Functional(f), grid, Value::Electrons(electrons)] = inputs else { unreachable!() };
        let fine = OnGrid { functional: f, points: OnGrid::points(grid), memory: ctx.memory_bytes() };
        let (electrons, change) = (electrons.electrons(), Change::Density);
        if !self.coarse {
            return Ok(Value::XcResponse(fine.answers(electrons, change, self.orbitals)?));
        }
        let points = fine.points.coarse.clone().ok_or("planner bug: no coarse grid")?;
        let coarse = OnGrid { points, ..fine }.responses(electrons, change, self.orbitals)?;
        Ok(Value::XcResponse(Arc::new(TwoGrids { coarse, fine: fine.points })))
    }
}

/// A functional on the grid of a calculation.
#[derive(Debug)]
pub struct OnGrid {
    functional: &'static Functional,
    points: Arc<Points>,
    /// Of the plan.
    memory: u64,
}

impl OnGrid {
    /// `points`: a value of [`Kind::XcGrid`]; `memory`: what the plan may use.
    #[allow(clippy::new_ret_no_self)]
    pub fn new(functional: &'static Functional, points: &Value, memory: u64) -> Arc<dyn XcField> {
        Arc::new(OnGrid { functional, points: OnGrid::points(points), memory })
    }

    fn points(grid: &Value) -> Arc<Points> {
        let Value::XcGrid(points) = grid else { panic!("not a grid for functionals") };
        points.clone()
    }

    /// The kernel, with products by way of the orbitals or of the density matrices where changes of orbitals are given.
    fn responses(&self, electrons: Electrons, change: Change, orbitals: bool) -> Result<Kernel, String> {
        if change == Change::Spin && electrons.channels() != 1 {
            return Err("planner bug: changes of the spin alone are those of a closed shell".into());
        }
        used(&[Paper::KohnSham1965, Paper::Pople1992]);
        let points = self.points.grid.points as f64;
        let keep = kept(points, electrons.channels(), self.functional, self.memory);
        let electrons = Held::from(electrons);
        let kernel = Response::new(&self.points, self.functional, electrons.electrons(), change, keep).into_kept();
        Ok(Kernel {
            functional: self.functional,
            points: self.points.clone(),
            electrons,
            change,
            kernel,
            memory: self.memory,
            orbitals,
        })
    }
    /// The same if there is anything to answer.
    fn answers(&self, electrons: Electrons, change: Change, orbitals: bool) -> Result<Arc<dyn XcKernel>, String> {
        if self.functional.components.is_empty() {
            return Ok(Arc::new(NoKernel));
        }
        Ok(Arc::new(self.responses(electrons, change, orbitals)?))
    }
}

impl XcField for OnGrid {
    fn functional(&self) -> &'static Functional {
        self.functional
    }

    fn kernel(&self, electrons: Electrons, change: Change) -> Result<Arc<dyn XcKernel>, String> {
        self.answers(electrons, change, true)
    }

    fn gradient(&self, electrons: Electrons) -> Result<Vec<f64>, String> {
        used(&[Paper::KohnSham1965, Paper::Pople1992]);
        Ok(self.points.gradient(self.functional, electrons))
    }

    fn second_derivatives(
        &self,
        electrons: Electrons,
        fock: &mut dyn FnMut(usize, Vec<Mat<f64>>),
    ) -> Result<Mat<f64>, String> {
        used(&[Paper::KohnSham1965, Paper::Pople1992]);
        let memory = (SECOND_SHARE * self.memory as f64) as u64;
        Ok(self.points.second_derivatives(self.functional, electrons, memory, fock))
    }
}

/// The kernel at the density of `electrons`.
struct Kernel {
    functional: &'static Functional,
    points: Arc<Points>,
    electrons: Held,
    change: Change,
    kernel: Option<Vec<Vec<f64>>>,
    /// Of the plan.
    memory: u64,
    /// Whether products with changes of orbitals are made without density matrices.
    orbitals: bool,
}

impl Kernel {
    /// Bytes for the sums of a pass.
    fn sums(&self) -> u64 {
        (SUMS_SHARE * self.memory as f64) as u64
    }

    fn response(&self) -> Response<'_> {
        let r = Response::new(&self.points, self.functional, self.electrons.electrons(), self.change, false);
        match &self.kernel {
            Some(k) => r.with(k),
            None => r,
        }
    }
}

impl XcKernel for Kernel {
    fn of_matrices(&self, changes: &[Vec<Mat<f64>>]) -> Vec<Vec<Mat<f64>>> {
        self.response().of_matrices(changes, self.sums())
    }

    fn of_orbitals(&self, c: &[Mat<f64>], xs: &[Vec<Mat<f64>>]) -> Vec<Vec<Mat<f64>>> {
        if self.orbitals {
            return self.response().of_orbitals(c, xs, self.sums());
        }
        let n = self.points.basis.nbf;
        let count = together(n, c.len() * n, 1, self.memory, crate::par::cores());
        let mut out = Vec::with_capacity(xs.len());
        for xs in xs.chunks(count) {
            let change = |(c, x): (&Mat<f64>, &Mat<f64>)| {
                let half = x * c.transpose();
                &half + half.transpose()
            };
            let changes: Vec<Vec<_>> = xs.iter().map(|x| c.iter().zip(x).map(change).collect()).collect();
            let v = self.response().of_matrices(&changes, u64::MAX);
            out.extend(v.iter().map(|v| v.iter().zip(c).map(|(v, c)| v * c).collect::<Vec<_>>()));
        }
        out
    }
}

/// The kernel of the coarse grid, with what it lacks of that of the fine one in the products of solutions.
struct TwoGrids {
    coarse: Kernel,
    fine: Arc<Points>,
}

impl XcKernel for TwoGrids {
    fn of_matrices(&self, changes: &[Vec<Mat<f64>>]) -> Vec<Vec<Mat<f64>>> {
        self.coarse.of_matrices(changes)
    }

    fn of_orbitals(&self, c: &[Mat<f64>], xs: &[Vec<Mat<f64>>]) -> Vec<Vec<Mat<f64>>> {
        self.coarse.of_orbitals(c, xs)
    }

    fn missing(&self, c: &[Mat<f64>], xs: &[Vec<Mat<f64>>]) -> Option<Mat<f64>> {
        let k = &self.coarse;
        let fine = Response::new(&self.fine, k.functional, k.electrons.electrons(), k.change, false);
        Some(fine.forms(c, xs) - k.response().forms(c, xs))
    }

    fn approximate(&self) -> bool {
        true
    }
}

/// `products` of the kernel with changes of the density matrices, `count` at a time, on `cores`.
pub(super) fn responses(
    work: &Work,
    f: &Functional,
    nbf: usize,
    occupied: &[usize],
    [products, count]: [usize; 2],
    memory: u64,
    cores: usize,
) -> Estimate {
    if f.components.is_empty() {
        return Estimate { time_s: 0.0, memory_bytes: 0, disk_bytes: 0 };
    }
    let (channels, gradient) = (occupied.len(), f.gradient());
    let passes = products.div_ceil(count.max(1)) as f64;
    let density: f64 = occupied.iter().map(|&n| work.orbitals(n, gradient)).sum();
    let keep = kept(work.points, channels, f, memory);
    let once = work.kernel(channels, gradient, density, keep);
    let pass = work.response_of_matrices(channels, gradient, count) + if keep { 0.0 } else { once };
    let own = if keep { kernel_bytes(work.points, channels, f) } else { 0 };
    Estimate {
        time_s: if keep { plan::wall_time(once, 0.0, cores) } else { 0.0 }
            + passes * plan::wall_time(pass, (count * channels * nbf * nbf) as f64, cores),
        memory_bytes: own + work.memory_bytes(nbf, channels * count, gradient, cores),
        disk_bytes: 0,
    }
}
