//! Hessians of functionals with a share of exact exchange: those of Hartree-Fock (`hf/hess_cphf.rs`), which
//! take the share, the functional's derivatives at a fixed density and its answers from the solution. What comes on top is
//! planned here: the derivatives, and the answers as an inner problem (`Kind::XcResponse`), next to which J and K get the
//! memory that is left.

use std::sync::{Arc, OnceLock};

use faer::Mat;

use super::hess::occupied;
use super::xc::second_derivatives;
use super::{InFunctional, XcField, XcKernel};
use crate::hf::hess_cphf::{HessDfCphf, HessExactCphf, block_builds};
use crate::planner::{Edge, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};
use crate::xc::Functional;
use crate::xc::matrices::{Change, Electrons, Held};

/// `ks.hybrid.hess.exact`, `ks.hybrid.hess.df`: exact and fitted J and K, with the response to all displacements found
/// together (`hf/cphf_block.rs`).
///
/// Hartree-Fock's other ways to the response are no alternatives here: the functional would have to answer for every
/// pair of orbitals, or to twice the changes of the density, and that takes longer than all of J and K may save.
pub struct Hessian {
    pub fitted: bool,
}

impl Hessian {
    fn hartree_fock(&self) -> &'static dyn Edge {
        if self.fitted { &HessDfCphf { block: true } } else { &HessExactCphf { block: true } }
    }
}

impl Edge for Hessian {
    fn id(&self) -> &'static str {
        if self.fitted { "ks.hybrid.hess.df" } else { "ks.hybrid.hess.exact" }
    }

    fn inputs(&self) -> &'static [Kind] {
        // (Those of Hartree-Fock, between the grid and the functional.)
        static KINDS: [OnceLock<Vec<Kind>>; 2] = [const { OnceLock::new() }; 2];
        KINDS[self.fitted as usize]
            .get_or_init(|| [&[Kind::XcGrid], self.hartree_fock().inputs(), &[Kind::Functional]].concat())
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        // (The solution has the solvent.)
        Some(self.inputs())
    }

    fn output(&self) -> Kind {
        Kind::Hessian
    }

    fn takes(&self, f: &Functional) -> bool {
        f.exact_exchange != 0.0
    }

    fn inner(&self) -> &'static [Kind] {
        &[Kind::XcResponse]
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        self.variants(inputs, ctx).into_iter().next()
    }

    fn variants(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Vec<(Estimate, Shape)> {
        self.with_functional(inputs, ctx).unwrap_or_default()
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [grid, inputs @ .., functional] = inputs else { unreachable!() };
        let at = self.inputs().iter().position(|k| *k == Kind::Scf).expect("a solution") - 1;
        let solution = inputs[at];
        let Value::Scf(r) = solution else { unreachable!() };
        let electrons: Vec<Mat<f64>> = r.channels().iter().map(|&(c, n)| c.subcols(0, n).to_owned()).collect();
        let electrons = Value::Electrons(Held::Orbitals(electrons));
        let given = [(Kind::Functional, *functional), (Kind::XcGrid, *grid), (Kind::Electrons, &electrons)];
        let Value::XcResponse(kernel) = ctx.run_sub(Kind::XcResponse, &given)? else { unreachable!() };
        let mut answered = r.clone();
        let xc = r.xc.as_ref().expect("a functional");
        let field = Arc::new(Answered { field: xc.field.clone(), kernel });
        answered.xc = Some(InFunctional { energy: xc.energy, fine_builds: None, field });
        let answered = Value::Scf(answered);
        // (The grid may be a little larger than expected.)
        let grid = grid.shape().bytes() * 9 / 10;
        ctx.set_aside(ctx.inner_bytes(Kind::XcResponse) + solution.shape().bytes() + grid);
        let mut inputs = inputs.to_vec();
        inputs[at] = &answered;
        self.hartree_fock().run(&inputs, ctx)
    }
}

impl Hessian {
    fn with_functional(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<Vec<(Estimate, Shape)>> {
        let [grid @ Shape::XcGrid(points, _), others @ .., Shape::Functional(f)] = inputs else { return None };
        let (mut natm, mut nelec, mut solution) = (0, 0, None);
        for s in others {
            match s {
                Shape::Molecule { natm: a, nelec: e, .. } => (natm, nelec) = (*a, *e),
                Shape::Scf { .. } => solution = Some(*s),
                _ => (),
            }
        }
        let solution = solution?;
        let Shape::Scf { nbf, nocc, reference, model, .. } = solution else { return None };
        if model.functional != Some(*f) {
            return None;
        }
        let (memory, cores) = (ctx.memory_bytes(), ctx.cores());
        let occupied = occupied(*reference, *nocc, nelec);
        let together = 3 * natm;
        let builds = (block_builds(ctx.accuracy()) * together as f64).ceil() as usize;
        let given = [
            (Kind::Functional, Shape::Functional(f)),
            (Kind::XcGrid, (*grid).clone()),
            (Kind::Electrons, Shape::Electrons { nbf: *nbf, occupied: occupied.clone(), builds, together }),
        ];
        let answers = ctx.subplan(Kind::XcResponse, &given, 1)?;
        let (time, before) = second_derivatives(points, f, occupied.len(), (*nbf, natm), memory, cores);
        // (The solution comes with these answers in a copy.)
        let own = answers.memory_bytes + solution.bytes();
        ctx.set_aside(own + grid.bytes());
        let kept: u64 = others.iter().map(|s| s.bytes()).sum::<u64>() + grid.bytes();
        if kept + own + before > memory - memory / 10 {
            return None;
        }
        let mut variants = self.hartree_fock().variants(others, ctx);
        for (cost, _) in &mut variants {
            cost.time_s += time + answers.time_s;
            cost.memory_bytes = own + cost.memory_bytes.max(before);
        }
        Some(variants)
    }
}

/// A functional whose answers to changes of the density are known already.
#[derive(Clone)]
struct Answered {
    field: Arc<dyn XcField>,
    kernel: Arc<dyn XcKernel>,
}

impl std::fmt::Debug for Answered {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        self.field.fmt(f)
    }
}

impl XcField for Answered {
    fn functional(&self) -> &'static Functional {
        self.field.functional()
    }

    fn kernel(&self, electrons: Electrons, change: Change) -> Result<Arc<dyn XcKernel>, String> {
        if change == Change::Density { Ok(self.kernel.clone()) } else { self.field.kernel(electrons, change) }
    }

    fn gradient(&self, electrons: Electrons) -> Result<Vec<f64>, String> {
        self.field.gradient(electrons)
    }

    fn second_derivatives(
        &self,
        electrons: Electrons,
        fock: &mut dyn FnMut(usize, Vec<Mat<f64>>),
    ) -> Result<Mat<f64>, String> {
        self.field.second_derivatives(electrons, fock)
    }
}
