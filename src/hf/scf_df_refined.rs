//! `hf.scf.df_refined`: the exact SCF solution by iterative refinement of a density-fitted one.
//!
//! The fitted Fock matrix F_DF(D) is cheap (n² naux nocc per build) and differs from the exact
//! one by a small, slowly varying error. Iterate:
//!
//! 1. converge the SCF with F(D) = F_DF(D) + ΔF, ΔF fixed (zero at first);
//! 2. build the exact F(D) once (the J/K edge the planner chose, incremental between builds),
//!    stop if its commutator is converged, else set ΔF = F(D) − F_DF(D) and repeat.
//!
//! The model is exact at the density of the last exact build and its error grows only with the
//! fitting error times the density change, so each round reduces the orbital gradient by about
//! the relative fitting error: a few exact builds instead of the dozen of an SCF with exact
//! integrals throughout (defect correction; compare the DF guess of Psi4's direct SCF, which
//! continues with plain exact iterations).

use faer::{Mat, Scale};

use super::jk_df::{self, jk_df};
use super::linalg::{dot, max_abs};
use super::second_order::Integrals;
use super::{MAX_ITER, REBUILD, ScfResult, density, guess_sad, iterate, orthogonalize};
use crate::integrals::eri_df;
use crate::planner::{Edge, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

/// Expected fitted SCF iterations (from superposed atomic densities, then per refinement) and
/// exact J/K builds.
const DF_ITERATIONS: usize = 24;
const EXACT_BUILDS: usize = 3;

/// The first fitted SCF is converged to this commutator: its distance from the exact solution is
/// set by the fitting error anyway. Later ones go to this share of the last exact commutator, which
/// a round reduces by about the relative fitting error (measured: 3e-3), but no further than a
/// tenth of the threshold.
const CONV_FIRST: f64 = 1e-5;
const CONV_SHARE: f64 = 1e-3;

pub struct DfRefined;

impl Edge for DfRefined {
    fn id(&self) -> &'static str {
        "hf.scf.df_refined"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis, Kind::AuxBasis, Kind::Overlap, Kind::Hcore, Kind::Eri, Kind::Orthogonalizer]
    }

    fn output(&self) -> Kind {
        Kind::Scf
    }

    fn inner(&self) -> &'static [Kind] {
        &[Kind::Jk]
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [
            Shape::Molecule { nelec, multiplicity, reference: crate::input::Reference::Restricted, .. },
            Shape::Basis { nbf, screened_pair_work, screened_pair_functions, .. },
            Shape::Basis { nbf: naux, work: aux_work, .. },
            _,
            _,
            Shape::Eri(eri),
            Shape::Orthogonalizer { nmo, .. },
        ] = inputs
        else {
            return None;
        };
        if *multiplicity != 1 || nelec % 2 != 0 || nelec / 2 > *nmo {
            return None;
        }
        // The refinement's builds must be exact: on fitted integrals they would give the fitted
        // energy under the exact model's name.
        if super::model(eri.layout) != crate::planner::Model::Exact {
            return None;
        }
        let nocc = nelec / 2;
        let density = Shape::Density { nbf: *nbf, nocc, scf_iterations: EXACT_BUILDS };
        let exact =
            ctx.subplan(Kind::Jk, &[(Kind::Eri, Shape::Eri(eri.clone())), (Kind::Density, density)], EXACT_BUILDS)?;
        // The fitted part runs on this step's cores: as many as make it fastest.
        let fitted = |c: usize| {
            let dense = Estimate { disk_bytes: 0, time_s: super::dense_time(*nbf, c), memory_bytes: 0 };
            eri_df::cost(*naux as f64, *screened_pair_work, *aux_work, *screened_pair_functions, c)
                .then(jk_df::cost(*nbf, *naux, nocc, c).then(dense).times(DF_ITERATIONS))
        };
        let (cores, _) = crate::par::best_cores(ctx.cores(), |c| fitted(c).time_s);
        ctx.use_cores(cores);
        // The fitted integrals stay in memory next to the builds and the SCF's matrices.
        let mut cost = fitted(cores).then(exact);
        let tensor = (*screened_pair_functions * *naux as f64 * 8.0) as u64;
        let matrices = (2 * super::DIIS_SPACE + 8) as u64 * (nbf * nbf * 8) as u64;
        let builds = jk_df::cost(*nbf, *naux, nocc, cores).memory_bytes.max(exact.memory_bytes);
        cost.memory_bytes = cost.memory_bytes.max(tensor + matrices + builds);
        Some((cost, Shape::Scf {
                nbf: *nbf,
                nmo: *nmo,
                nocc,
                model: crate::planner::Model::Exact,
                reference: crate::input::Reference::Restricted,
            }))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, aux, s, h, eri, x] = inputs else { unreachable!() };
        let (mol, basis, s, h, x) = (mol.molecule(), basis.basis(), s.mat(), h.mat(), x.mat());
        let conv = ctx.accuracy().scf_gradient();
        let t = eri_df::build(basis, aux.basis(), ctx.accuracy().integral_threshold(), 1.0, 0)?;
        ctx.progress(&format!("  fitted SCF ({} auxiliary functions)", t.naux));
        let mut d = guess_sad::sad(mol, basis)?;
        let n = d.nrows();
        let zero = || Mat::<f64>::zeros(n, n);
        let (mut dj, mut dk) = (zero(), zero());
        let (mut d_built, mut j, mut k) = (zero(), zero(), zero());
        let mut inner = CONV_FIRST;
        // Found by any of the fitted SCFs: those after the first start at the solution, and check its
        // stability only if its gap is small.
        let mut soft = false;
        for build in 0..MAX_ITER {
            let r = iterate(ctx, mol, s, h, x, &d, inner, Integrals::Fitted(&t), |ctx, dd| {
                let (jf, kf) = jk_df(&t, dd, ctx.tolerance() >= jk_df::SINGLE_TOLERANCE)?;
                Ok((jf + &dj, kf + &dk))
            })?;
            soft |= r.soft;
            d = density(&r.mo_coeff, r.nocc);

            // Exact J and K at d, incremental from the previous exact build.
            if build % REBUILD == 0 {
                (d_built, j, k) = (zero(), zero(), zero());
            }
            let change = Value::Mat(&d - &d_built);
            let Value::Jk { j: cj, k: ck } = ctx.run_sub(Kind::Jk, &[(Kind::Eri, eri), (Kind::Density, &change)])?
            else {
                unreachable!()
            };
            j += cj;
            k += ck;
            d_built = d.clone();

            let g = &j - &k * Scale(0.5);
            let f = h + &g;
            let (e_one, e_two) = (dot(&d, h), 0.5 * dot(&d, &g));
            let energy = e_one + e_two + r.enuc;
            let fds = &f * &d * s;
            let err = max_abs(&(x.transpose() * (&fds - fds.transpose()) * x));
            ctx.progress(&format!("  exact build {:>2}  E={energy:.12}  err={err:.2e}", build + 1));
            if err < conv {
                let (mo_energy, mo_coeff) = orthogonalize::solve(x, &f);
                let mut result = ScfResult::closed(energy, e_one, e_two, r.enuc, mo_energy, mo_coeff, build + 1, r.nocc);
                result.soft = soft;
                return Ok(Value::Scf(Box::new(result)));
            }
            let (jf, kf) = jk_df(&t, &d, false)?;
            (dj, dk) = (&j - jf, &k - kf);
            inner = (CONV_SHARE * err).max(0.1 * conv);
        }
        Err(format!("refined SCF did not converge in {MAX_ITER} exact builds"))
    }
}
