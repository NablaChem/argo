//! K by itself, on grids of its own (seminumerical exchange, `hf/jk_snk.rs`), for hybrids: what makes J is chosen apart
//! from it, exact or fitted. (Where one pass over the integrals gives both, J and K are edges together: those of `hf`.)

use crate::grid::Cells;
use crate::hf::grad::{EFFICIENCY_GRID, FIRST_FACTOR_FUSED, FIRST_FACTOR_GRID, cores_within};
use crate::hf::{jk_snk, snk_derivs, snk_fused};
use crate::integrals::eri_grid::{Choice, ExchangeGrid, choices, fine_builds, grid_time};
use crate::planner::{Accuracy, Edge, Estimate, ExchangeGridShape, Kind, PlanCtx, Repulsion, RunCtx, Shape, Value};
use crate::xc::Functional;
use crate::xc::matrices::Held;

/// Its grids are divided as that of the functional. With 30 radial points those of atoms next to hydrogen are too coarse
/// for the equal cells of Hartree-Fock's: exact exchange of HBr was off by up to 2.9e-4 hartree either way, depending
/// on the distance, and is by 1.2e-5 to 1.4e-5 at all of them (issue #69).
pub(crate) const CELLS: Cells = Cells::Sized;

/// `ks.hybrid.grid`: the grids, with the pairs of shells that potential integrals are made of.
pub struct Grid;

impl Edge for Grid {
    fn id(&self) -> &'static str {
        "ks.hybrid.grid"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis]
    }

    fn output(&self) -> Kind {
        Kind::ExchangeGrid
    }

    fn takes(&self, f: &Functional) -> bool {
        f.exact_exchange != 0.0
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        self.variants(inputs, ctx).into_iter().next()
    }

    fn variants(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Vec<(Estimate, Shape)> {
        let [molecule @ Shape::Molecule { natm, charges, .. }, basis @ Shape::Basis { nbf, screened_pair_work, .. }] =
            inputs
        else {
            return Vec::new();
        };
        if ctx.accuracy() == Accuracy::Spectroscopic {
            return Vec::new();
        }
        let n = *nbf as f64;
        let variant = |Choice { points, setup, derivatives }: Choice| {
            let shape = Shape::ExchangeGrid(ExchangeGridShape {
                nbf: *nbf,
                natm: *natm,
                screened_pair_work: *screened_pair_work,
                points,
                fine_builds: fine_builds(charges),
                derivatives,
            });
            let cost = Estimate {
                time_s: crate::par::wall_time(grid_time(setup, n, *natm as f64), ctx.cores(), 0.7),
                // An overlap matrix per core.
                memory_bytes: shape.bytes() + (8.0 * ctx.cores() as f64 * n * n) as u64,
                disk_bytes: 0,
            };
            (cost, shape)
        };
        choices(ctx.accuracy(), molecule, basis).into_iter().map(variant).collect()
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let Shape::ExchangeGrid(ExchangeGridShape { points, derivatives, .. }) = *ctx.shape() else { unreachable!() };
        let (mol, basis) = (inputs[0].molecule(), inputs[1].basis());
        let grid = ExchangeGrid::new(mol, basis, CELLS, ctx.accuracy(), points[0] != points[1], derivatives)?;
        ctx.progress(&format!("  K on {} and {} points", grid.points()[0], grid.points()[1]));
        Ok(Value::ExchangeGrid(Box::new(grid)))
    }
}

/// `ks.hybrid.k.snk`: K of any symmetric matrix, on the coarse grid if the tolerance allows.
pub struct Seminumerical;

impl Edge for Seminumerical {
    fn id(&self) -> &'static str {
        "ks.hybrid.k.snk"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::ExchangeGrid, Kind::Density]
    }

    fn output(&self) -> Kind {
        Kind::Exchange
    }

    fn takes(&self, f: &Functional) -> bool {
        f.exact_exchange != 0.0
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [Shape::ExchangeGrid(g), Shape::Density { nbf, scf_iterations, .. }] = inputs else { return None };
        if ctx.accuracy() == Accuracy::Spectroscopic {
            return None;
        }
        let (n, natm, cores) = (*nbf as f64, g.natm as f64, ctx.cores());
        let serial = jk_snk::build_time(g.points, g.fine_builds, *scf_iterations, n, natm, g.screened_pair_work);
        let cost = Estimate {
            time_s: crate::par::wall_time(serial, cores, jk_snk::EFFICIENCY),
            memory_bytes: ((cores as f64 + 4.0) * n * n * 8.0) as u64,
            disk_bytes: 0,
        };
        Some((cost, Shape::Mat { n: *nbf }))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [Value::ExchangeGrid(t), d] = inputs else { unreachable!() };
        Ok(Value::Mat(jk_snk::build(t, d.mat(), ctx, jk_snk::threshold(ctx.accuracy()))))
    }
}

/// `ks.hybrid.k.grad.snk`, `ks.hybrid.k.grad.snk.fused`: the derivatives of the energy of K on the fine grid of the SCF, with
/// those of its points and weights (`hf/snk_derivs.rs`, `hf/snk_fused.rs`).
pub struct Derivatives {
    pub fused: bool,
}

impl Edge for Derivatives {
    fn id(&self) -> &'static str {
        if self.fused { "ks.hybrid.k.grad.snk.fused" } else { "ks.hybrid.k.grad.snk" }
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::ExchangeGrid, Kind::Electrons]
    }

    fn output(&self) -> Kind {
        Kind::ExchangeGradient
    }

    fn takes(&self, f: &Functional) -> bool {
        f.exact_exchange != 0.0
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [Shape::ExchangeGrid(g), Shape::Electrons { nbf, occupied, .. }] = inputs else { return None };
        // (The grids of energies alone are too coarse.)
        if !g.derivatives || ctx.accuracy() == Accuracy::Spectroscopic {
            return None;
        }
        let (channels, n2) = (occupied.len() as u64, (8 * nbf * nbf) as u64);
        let factor = if self.fused { FIRST_FACTOR_FUSED } else { FIRST_FACTOR_GRID };
        let of_energy = jk_snk::exchange_time(g.points[1] as f64, *nbf as f64, g.natm as f64, g.screened_pair_work);
        // S, R, D Q, K of every channel and helpers, and the pairs of derived shells; K of every channel on each core.
        let fixed = (8 + 4 * channels) * n2 + snk_derivs::pair_bytes(g.screened_pair_work, 1);
        let own = channels * n2 + snk_derivs::batch_bytes(*nbf, g.natm, 1, 1);
        let (cores, memory_bytes) = cores_within(ctx, |c| fixed + c as u64 * own);
        let serial = factor * channels as f64 * of_energy;
        let time_s = crate::par::wall_time(serial, cores, EFFICIENCY_GRID);
        Some((Estimate { time_s, memory_bytes, disk_bytes: 0 }, Shape::ExchangeGradient))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [Value::ExchangeGrid(t), Value::Electrons(Held::Orbitals(orbitals))] = inputs else { unreachable!() };
        let channels: Vec<_> = orbitals.iter().map(|c| (c, c.ncols())).collect();
        let natm = t.basis.shells.iter().map(|s| s.atom + 1).max().unwrap_or(0);
        let threshold = jk_snk::threshold(ctx.accuracy());
        Ok(Value::ExchangeGradient(if self.fused {
            snk_fused::Exchange::new(t, threshold).gradient(&channels, natm)
        } else {
            snk_derivs::Exchange::new(t, threshold).gradient(&channels, natm)
        }))
    }
}

/// What J with this repulsion and K on a grid are together.
pub(super) fn repulsion(coulomb: Repulsion) -> Repulsion {
    coulomb.with_exchange_on_grid()
}
