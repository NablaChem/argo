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

use std::sync::Arc;

use faer::Mat;

use super::determinant::{Determinant, Known, Surroundings, each};
use super::jk_df::{self, jk_df};
use super::linalg::max_abs;
use super::reference::Occupation;
use super::scf::{Analysis, First, MAX_ITER, REBUILD, commutator, iterate};
use super::scf_grid_refined::{self, CoulombGrid, GRID_SHARE};
use super::second_order::{self, Integrals, Sizes};
use super::{ScfResult, density, guess_sad};
use crate::integrals::eri_df;
use crate::ks::KohnSham;
use crate::planner::{Edge, Estimate, Kept, Kind, PlanCtx, RunCtx, Shape, Value};

/// Expected fitted SCF iterations (from superposed atomic densities, then per refinement) and
/// exact J/K builds.
const DF_ITERATIONS: usize = 24;
pub(crate) const EXACT_BUILDS: usize = 3;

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
        &[
            Kind::Molecule,
            Kind::Basis,
            Kind::AuxBasis,
            Kind::Overlap,
            Kind::Hcore,
            Kind::Eri,
            Kind::Orthogonalizer,
            Kind::Density,
        ]
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        Some(&[
            Kind::Molecule,
            Kind::Basis,
            Kind::AuxBasis,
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
        self.variants(inputs, ctx).into_iter().next()
    }

    fn variants(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Vec<(Estimate, Shape)> {
        let nothing = |_| Estimate { disk_bytes: 0, time_s: 0.0, memory_bytes: 0 };
        variants(inputs, ctx, EXACT_BUILDS, nothing).unwrap_or_default()
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        refine(inputs, ctx, None, None)
    }
}

/// Fitted iterations from a density of which an SCF would take so many.
pub(crate) fn iterations(scf_iterations: usize, accuracy: crate::planner::Accuracy) -> usize {
    (DF_ITERATIONS * scf_iterations).div_ceil(guess_sad::scf_iterations(accuracy))
}

/// The fitted SCFs and `builds` exact ones, by what is kept for the stability analysis. `corrections`: what
/// the step does besides on a number of cores, its memory next to all else.
pub(super) fn variants(
    inputs: &[&Shape],
    ctx: &mut PlanCtx,
    builds: usize,
    corrections: impl Fn(usize) -> Estimate,
) -> Option<Vec<(Estimate, Shape)>> {
    let (inputs, field, functional) = super::split_field(inputs);
    let [
        Shape::Molecule { natm, nelec, multiplicity, reference: crate::input::Reference::Restricted, .. },
        Shape::Basis { nbf, screened_pair_work, screened_pair_functions, .. },
        Shape::Basis { nbf: naux, work: aux_work, .. },
        _,
        _,
        Shape::Eri(eri),
        Shape::Orthogonalizer { nmo, .. },
        Shape::Density { rank, scf_iterations, .. },
    ] = inputs
    else {
        return None;
    };
    if *multiplicity != 1 || nelec % 2 != 0 || nelec / 2 > *nmo {
        return None;
    }
    // The refinement's builds must be exact: on fitted integrals they would give the fitted
    // energy under the exact model's name.
    if eri.layout.repulsion() != crate::planner::Repulsion::Exact {
        return None;
    }
    let nocc = nelec / 2;
    let density = Shape::Density { nbf: *nbf, nocc, rank: nocc, scf_iterations: builds };
    let exact = ctx.subplan(Kind::Jk, &[(Kind::Eri, Shape::Eri(eri.clone())), (Kind::Density, density)], builds)?;
    // The fitted SCF takes fewer iterations from a better density.
    let rank = *rank;
    let iterations = iterations(*scf_iterations, ctx.accuracy());
    // The fitted part and the corrections run on this step's cores: as many as make them fastest.
    // The first fitted SCF analyses the stability of a solution with a small gap.
    let sizes = Sizes { nbf: *nbf, nmo: *nmo, nocc, channels: 1 };
    let ways = |c: usize| sizes.ways(*naux, true, c);
    let likely = second_order::likelihood(*natm, functional.map_or(1.0, |f| f.exact_exchange));
    let analysis = |time_s: f64| Estimate { disk_bytes: 0, time_s: likely * time_s, memory_bytes: 0 };
    let solvent = |c: usize| super::solvent_time(field, (iterations + EXACT_BUILDS) as f64, likely, c);
    let fitted = |c: usize| {
        let dense = Estimate { disk_bytes: 0, time_s: super::dense_time(*nbf, c), memory_bytes: 0 };
        eri_df::cost(*naux as f64, *screened_pair_work, *aux_work, *screened_pair_functions, c)
            .then(jk_df::cost(*nbf, *naux, nocc, rank, c).then(dense).times(iterations))
            .then(Estimate { disk_bytes: 0, time_s: solvent(c), memory_bytes: 0 })
    };
    let (cores, _) =
        crate::par::best_cores(ctx.cores(), |c| fitted(c).then(analysis(ways(c)[0].1)).time_s + corrections(c).time_s);
    ctx.use_cores(cores);
    let corrections = corrections(cores);
    // The fitted integrals stay in memory next to the builds and the SCF's matrices.
    let cost = fitted(cores).then(exact);
    let tensor = (*screened_pair_functions * *naux as f64 * 8.0) as u64;
    let matrices = super::scf::matrices_bytes(*nbf, 1);
    let build = jk_df::cost(*nbf, *naux, nocc, rank, cores).memory_bytes.max(exact.memory_bytes);
    // And the stability analysis's trial vectors and what it keeps.
    let variant = |(kept, time, bytes): (Kept, f64, u64)| {
        let mut cost = cost.then(analysis(time));
        cost.memory_bytes = cost.memory_bytes.max(tensor + matrices + build + sizes.vectors_bytes() + bytes);
        cost.time_s += corrections.time_s;
        cost.memory_bytes += corrections.memory_bytes;
        let model = crate::planner::Model { functional, repulsion: crate::planner::Repulsion::Exact };
        let reference = crate::input::Reference::Restricted;
        (cost, Shape::Scf { nbf: *nbf, nmo: *nmo, nocc, model, reference, kept, field: field.copied() })
    };
    Some(ways(cores).into_iter().map(variant).collect())
}

/// The refinement. With `grid`, builds of small changes of the density are made there. `xc`: the functional, if there is
/// one among the inputs.
pub(crate) fn refine(
    inputs: &[&Value],
    ctx: &mut RunCtx,
    grid: Option<&CoulombGrid>,
    xc: Option<KohnSham>,
) -> Result<Value, String> {
    let (inputs, field, functional) = super::split_reaction(inputs);
    super::same_functional(functional, xc.as_ref());
    let [mol, basis, aux, s, h, eri, x, d0] = inputs else { unreachable!() };
    let (mol, basis, s, x) = (mol.molecule(), basis.basis(), s.mat(), x.mat());
    let around = Surroundings::new(h.mat(), field, xc);
    let conv = ctx.scf_gradient();
    let t = eri_df::build(basis, aux.basis(), ctx.accuracy().integral_threshold(), 1.0, 0)?;
    ctx.progress(&format!("  fitted SCF ({} auxiliary functions)", t.naux));
    let occupation = Occupation::of(mol);
    let Shape::Scf { kept, .. } = *ctx.shape() else { unreachable!() };
    let det = Determinant::new(mol, &around, &occupation.nocc);
    let guess = First::of(d0);
    let mut d = Mat::zeros(0, 0);
    let n = basis.nbf;
    let zero = || Mat::<f64>::zeros(n, n);
    let (mut dj, mut dk) = (zero(), (around.exchange() != 0.0).then(zero));
    let mut built = Known::nothing(n, 1);
    let mut inner = CONV_FIRST;
    let mut grid_error = 0.0;
    // The first fitted SCF analyses the stability. The later ones start at its solution, a fitting
    // error away: they do so again only if it was soft.
    let mut soft = false;
    for build in 0..MAX_ITER {
        let analysis = match build {
            0 => guess.analysis(around.functional()),
            _ if soft => Analysis::Run,
            _ => Analysis::Skip,
        };
        let refined = First::Total(&d);
        let first = if build == 0 { &guess } else { &refined };
        let jk = each(|ctx, d| {
            let (jf, kf) = jk_df(&t, d, ctx.tolerance() >= jk_df::SINGLE_TOLERANCE)?;
            Ok((jf + &dj, dk.as_ref().map(|dk| kf + dk)))
        });
        let r = iterate(ctx, mol, basis, s, &around, x, first, inner, Integrals::Fitted { t: &t, kept }, analysis, jk)?;
        soft |= r.soft;
        d = density(&r.mo_coeff, r.nocc, 2.0);

        // Exact J and K at d, incremental from the previous exact build.
        if build % REBUILD == 0 {
            (built, grid_error) = (Known::nothing(n, 1), 0.0);
        }
        let change = &d - &built.d[0];
        // On the grid if the errors that add up there stay small enough.
        let mut corrected = None;
        if let Some(t) = grid.filter(|_| build % REBUILD > 0) {
            let error = grid_error + scf_grid_refined::grid_error(t, &change, &d, 0.5, s, x);
            if error <= conv * GRID_SHARE {
                grid_error = error;
                corrected = Some(scf_grid_refined::correction(ctx, t, &change));
                // All builds up to the first on the grid were exact.
                if built.exact.is_none() {
                    built = Known::from_exact(&Arc::new(built));
                }
            }
        }
        let change = det.build(&[change], |change| {
            let four_index = |ctx| scf_grid_refined::four_index(ctx, eri, change[0].clone());
            Ok(vec![corrected.map_or_else(|| four_index(ctx), Ok)?])
        })?;
        let xc = det.functional(ctx, None, std::slice::from_ref(&d))?;
        built.advance(vec![d.clone()], change, xc);
        let f = det.focks(&built);
        let err = max_abs(&commutator(&f[0], &d, s, x));
        ctx.progress(&format!("  exact build {:>2}  E={:.12}  err={err:.2e}", build + 1, det.total(&built, &f)));
        if err < conv {
            let solved = match around.xc {
                Some(_) => occupation.orbitals_of(x, s, &f, std::slice::from_ref(&d)),
                None => occupation.orbitals(x, &f, &f),
            };
            let mut result = ScfResult::new(&occupation, &det, &built, solved, f, s, build + 1);
            (result.soft, result.commutator) = (soft, err);
            return Ok(Value::Scf(Box::new(result)));
        }
        let (jf, kf) = jk_df(&t, &d, false)?;
        let (j, k) = &built.jk.channels[0];
        (dj, dk) = (j - jf, k.as_ref().map(|k| k - kf));
        inner = (CONV_SHARE * err).max(0.1 * conv);
    }
    Err(format!("refined SCF did not converge in {MAX_ITER} exact builds"))
}
