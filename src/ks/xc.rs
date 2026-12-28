//! The functional on a grid: the grid, energy and potentials for the electrons of an SCF iteration by two algorithms,
//! and what the rest of the code asks of the functional ([`OnGrid`]).

use std::sync::Arc;

use faer::Mat;

use super::{XcField, XcKernel};
use crate::integrals::SECONDS_PER_FLOP;
use crate::papers::{Paper, used};
use crate::planner::{Edge, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};
use crate::xc::Functional;
use crate::xc::matrices::{Change, Electrons, Held, Points, Response, Xc, kernel_bytes};
use crate::xc::plan::{self, Work, cutoff, spec, wall_time};

/// `ks.grid`: the grid of the accuracy level.
pub struct Grid;

impl Edge for Grid {
    fn id(&self) -> &'static str {
        "ks.grid"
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
        let cost = Estimate {
            time_s: work.setup(charges.len(), ctx.cores()),
            memory_bytes: 2 * work.grid_bytes(),
            disk_bytes: 0,
        };
        Some((cost, Shape::XcGrid(work)))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let points = Points::new(inputs[0].molecule(), inputs[1].basis(), ctx.accuracy());
        ctx.progress(&format!("  {} points", points.grid.points));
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
        let [Shape::Functional(f), Shape::XcGrid(work), Shape::Electrons { nbf, occupied, builds }] = inputs else {
            return None;
        };
        let (channels, gradient, cores) = (occupied.len(), f.gradient(), ctx.cores());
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
            Held::Orbitals(c) if !self.orbitals => {
                let d: Vec<_> = c.iter().map(|o| crate::hf::density_of(o, c.len())).collect();
                points.energy(f, Electrons::Matrices(&d))
            }
            _ => points.energy(f, electrons.electrons()),
        };
        Ok(Value::Xc(xc))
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

/// Share of the plan's memory the kernel may take to be kept, and the sums over the cores in a pass of the response.
const KERNEL_SHARE: f64 = 0.1;
const SUMS_SHARE: f64 = 0.1;

/// Whether the kernel is evaluated once and kept in memory.
fn kept(points: f64, channels: usize, f: &Functional, memory: u64) -> bool {
    kernel_bytes(points, channels, f) as f64 <= KERNEL_SHARE * memory as f64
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
        let Value::XcGrid(points) = points else { panic!("not a grid for functionals") };
        Arc::new(OnGrid { functional, points: points.clone(), memory })
    }
}

fn not_yet(what: &str, f: &Functional) -> String {
    format!("{what} with density functionals (here {f}) are not available yet in this version of argo")
}

impl XcField for OnGrid {
    fn functional(&self) -> &'static Functional {
        self.functional
    }

    fn kernel(&self, electrons: Electrons, change: Change) -> Result<Arc<dyn XcKernel>, String> {
        if change == Change::Spin && electrons.channels() != 1 {
            return Err("planner bug: changes of the spin alone are those of a closed shell".into());
        }
        used(&[Paper::KohnSham1965, Paper::Pople1992]);
        let points = self.points.grid.points as f64;
        let keep = kept(points, electrons.channels(), self.functional, self.memory);
        let electrons = Held::from(electrons);
        let kernel = Response::new(&self.points, self.functional, electrons.electrons(), change, keep).into_kept();
        Ok(Arc::new(Kernel {
            functional: self.functional,
            points: self.points.clone(),
            electrons,
            change,
            kernel,
            sums: (SUMS_SHARE * self.memory as f64) as u64,
        }))
    }

    fn gradient(&self, electrons: Electrons) -> Result<Vec<f64>, String> {
        used(&[Paper::KohnSham1965, Paper::Pople1992]);
        Ok(self.points.gradient(self.functional, electrons))
    }

    fn second_derivatives(&self, _: Electrons, _: &mut dyn FnMut(usize, Vec<Mat<f64>>)) -> Result<Mat<f64>, String> {
        Err(not_yet("second derivatives", self.functional))
    }
}

/// The kernel at the density of `electrons`.
struct Kernel {
    functional: &'static Functional,
    points: Arc<Points>,
    electrons: Held,
    change: Change,
    kernel: Option<Vec<Vec<f64>>>,
    /// Bytes for the sums of a pass.
    sums: u64,
}

impl Kernel {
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
        self.response().of_matrices(changes, self.sums)
    }

    fn of_orbitals(&self, c: &[Mat<f64>], xs: &[Vec<Mat<f64>>]) -> Vec<Vec<Mat<f64>>> {
        self.response().of_orbitals(c, xs, self.sums)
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
