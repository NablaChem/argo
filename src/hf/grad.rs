//! Energy gradients and Hessians of closed-shell RHF with exact integrals.
//!
//! | edge             | inputs                | output   |
//! |------------------|-----------------------|----------|
//! | `hf.grad.exact`  | Molecule, Basis, Scf  | Gradient |
//! | `hf.hess.exact`  | Molecule, Basis, Scf  | Hessian  |
//! | `hf.grad.df`     | Molecule, Basis, AuxBasis, Scf | Gradient |
//! | `hf.hess.df`     | Molecule, Basis, AuxBasis, Scf | Hessian  |
//! | `hf.grad.snk`    | Molecule, Basis, Scf, Eri | Gradient |
//!
//! The gradients and Hessians take a solvent into account (`hess_solvent.rs`), which the solution carries
//! ([`of_surroundings`]), and a functional as well: its gradient, second derivatives and kernel, and only its share of
//! exact exchange. (Whoever makes a plan with one counts them.)
//!
//! The exact edges apply to the exact energy only, the fitted ones to the fitted energy only,
//! `hf.grad.snk` to that of `hf.jk.snk` only (the
//! planner pairs models, see [`crate::planner::Model`]). The gradients serve every reference: for
//! open shells the two-particle density has the exchange of each spin (see `derivs.rs`), and the
//! energy-weighted density is W = Σ_σ Dσ Fσ Dσ: Σ_σ C_σ ε_σ C_σᵀ for UHF; for ROHF, whose spin Fock
//! matrices are not diagonal in the orbitals, the Lagrangian of the occupied orbitals (as PySCF).

use faer::{Mat, Scale};

use super::derivs::{densities, eri_gradient, eri_hessian_and_fock};
use super::df_derivs::Fitting;
use super::dipole_derivs;
use super::hess_solvent::{self, AtFixedDensity};
use super::linalg::dot;
use super::orbitals::Orbitals;
use super::{ScfResult, mo_ints, response};
use crate::input::{Molecule, Reference};
use crate::integrals::{Basis, one_deriv};
use crate::planner::{Edge, Eri, EriLayout, Estimate, Kind, Model, PlanCtx, Repulsion, RunCtx, Shape, Value};
use crate::solvent::field::FieldShape;
use crate::xc::matrices::Electrons;

/// Derivative contributions below this share of the integral threshold are skipped.
pub(crate) const DERIV_SCREEN: f64 = 1e-2;

/// Time of a pass of first (second) derivative integrals relative to the integrals themselves,
/// measured on a Ryzen 5 3600; three-index second derivatives gain less from shared work.
pub(crate) const FIRST_FACTOR: f64 = 5.1;
pub(super) const SECOND_FACTOR: f64 = 18.0;
pub(super) const SECOND_FACTOR_FITTED: f64 = 24.0;

/// Setting up the derivative integrals' classes: seconds for first and second derivatives.
pub(crate) const SECONDS_SETUP: [f64; 2] = [1e-2, 4e-2];

/// Shares of every further core put to use: exact and fitted derivatives.
pub(crate) const EFFICIENCY: f64 = 0.74;
pub(crate) const EFFICIENCY_FITTED: f64 = 0.6;

/// Bytes of the one-electron derivatives: ∂S and ∂h for every coordinate. Making them takes no more
/// (`one_deriv::first` has no copies per core).
pub(super) fn one_electron_bytes(natm: usize, n: usize) -> u64 {
    (6 * natm * n * n * 8) as u64
}

/// Bytes of work space of derivative integrals of `order` 1 or 2: the class tables once and
/// buffers per core. They grow steeply with the angular momentum (measured in cc-pVDZ to cc-pVQZ).
pub(crate) fn work_bytes(lmax: usize, order: usize, cores: usize) -> u64 {
    let g = if order == 2 { 95e6 } else { 22e6 };
    (g * 6.5f64.powi(lmax as i32 - 4) * (cores + 1) as f64) as u64
}

/// The most cores on which a gradient that needs `memory(cores)` fits in what the plan may use (a
/// tenth is left to the values kept meanwhile), and its memory.
pub(crate) fn cores_within(ctx: &mut PlanCtx, memory: impl Fn(usize) -> u64) -> (usize, u64) {
    let limit = ctx.memory_bytes() - ctx.memory_bytes() / 10;
    let cores = (1..=ctx.cores()).rev().find(|&c| memory(c) <= limit).unwrap_or(1);
    ctx.use_cores(cores);
    (cores, memory(cores))
}

pub struct GradExact;

impl Edge for GradExact {
    fn id(&self) -> &'static str {
        "hf.grad.exact"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis, Kind::Scf]
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        // (The solution has the solvent.)
        Some(self.inputs())
    }

    fn output(&self) -> Kind {
        Kind::Gradient
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [
            Shape::Molecule { natm, .. },
            Shape::Basis { nbf, lmax, screened_pair_work: w, .. },
            Shape::Scf { model, field, .. },
        ] = inputs
        else {
            return None;
        };
        if model.repulsion != Repulsion::Exact {
            return None;
        }
        let serial = FIRST_FACTOR * crate::integrals::SECONDS_PER_WORK2 * w * w / 2.0;
        // The one-electron derivatives are kept while the integrals are made.
        let bytes = |c| solvent_bytes(field.as_ref()).max(one_electron_bytes(*natm, *nbf) + work_bytes(*lmax, 1, c));
        let (cores, memory_bytes) = cores_within(ctx, bytes);
        let cost = Estimate {
            disk_bytes: 0,
            time_s: SECONDS_SETUP[0]
                + crate::par::wall_time(serial, cores, EFFICIENCY)
                + solvent_time(field.as_ref(), cores),
            memory_bytes,
        };
        Some((cost, Shape::Gradient { natm: *natm, model: *model }))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, Value::Scf(r)] = inputs else { unreachable!() };
        let (mol, basis) = (mol.molecule(), basis.basis());
        let natm = mol.natm();
        let (d, w, spins) = all_densities(r);
        let around = of_surroundings(r, &d)?;
        let (s1, h1) = one_deriv::first(mol, basis);
        let spins = spins.as_ref().map(|[a, b]| [a, b]);
        let threshold = DERIV_SCREEN * ctx.accuracy().integral_threshold();
        let mut two = eri_gradient(basis, &d, spins, r.model.exact_exchange(), natm, threshold);
        crate::par::add_into(&mut two, &around);
        let gradient = with_one_electron(mol, &d, &w, &s1, &h1, &two);
        Ok(Value::Gradient { energy: r.energy, gradient, model: r.model })
    }
}

pub struct HessExact;

impl Edge for HessExact {
    fn id(&self) -> &'static str {
        "hf.hess.exact"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis, Kind::Scf]
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        // (The solution has the solvent.)
        Some(self.inputs())
    }

    fn output(&self) -> Kind {
        Kind::Hessian
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [
            Shape::Molecule { natm, .. },
            Shape::Basis { nbf, lmax, screened_pair_work: w, .. },
            Shape::Scf { nmo, nocc, model, reference: Reference::Restricted, field, .. },
        ] = inputs
        else {
            return None;
        };
        if model.repulsion != Repulsion::Exact {
            return None;
        }
        let (n, no, nm) = (*nbf as f64, *nocc as f64, *nmo as f64);
        let nov = (nm - no) * no;
        let ints = (FIRST_FACTOR + SECOND_FACTOR + 2.0) * crate::integrals::SECONDS_PER_WORK2 * w * w / 2.0;
        let flops = 4.0 * n * n * n * n * no + nov * nov * nov / 3.0 + 2.0 * (nm * no).powi(2) * nov;
        let serial = ints + crate::integrals::SECONDS_PER_FLOP * flops;
        // Derivative integrals: J and K derivatives on every core (as large as the one-electron
        // derivatives), next to the one-electron derivatives. MO integrals: the
        // half-transformed ones twice (as rows, then as a matrix), and the transformed ones.
        let one = one_electron_bytes(*natm, *nbf);
        let derivatives = (ctx.cores() as u64 + 1) * one + work_bytes(*lmax, 2, ctx.cores());
        let mo = 8.0 * (n * (n + 1.0) * nm * no + (nm * no).powi(2) + nov * nov);
        let memory = derivatives.max(mo as u64 + 3 * one / 2);
        let matrices = 8.0 * nov * (nov + 2.0 * no * no) + 8.0 * no.powi(4);
        let (solvent, more) = of_solvent_dense(field.as_ref(), *natm, *nocc, *nmo, matrices as u64 + one, ctx.cores());
        let memory = memory.max(more);
        let cost = Estimate {
            disk_bytes: 0,
            time_s: SECONDS_SETUP[1] + crate::par::wall_time(serial, ctx.cores(), EFFICIENCY) + solvent,
            memory_bytes: memory,
        };
        Some((cost, Shape::Hessian { natm: *natm, model: *model }))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, Value::Scf(r)] = inputs else { unreachable!() };
        let (mol, basis) = (mol.molecule(), basis.basis());
        let natm = mol.natm();
        let threshold = DERIV_SCREEN * ctx.accuracy().integral_threshold();
        let t = std::time::Instant::now();
        let (d, w) = densities(&r.mo_coeff, &r.mo_energy, r.nocc);
        let o = Orbitals::of(r)?;
        let around = hess_solvent::at_fixed_density(r, &o, &d)?;
        let mut hess = one_electron_hessian(mol, basis, &d, &w);
        let (s1, h1) = one_deriv::first(mol, basis);
        ctx.progress(&format!("  one-electron derivatives {:.2} s", t.elapsed().as_secs_f64()));
        let t = std::time::Instant::now();
        let (h2, g1) = eri_hessian_and_fock(basis, &d, None, o.exchange(), natm, threshold);
        hess += h2;
        let h1ao: Vec<Mat<f64>> = h1.iter().zip(&g1).map(|(a, b)| a + b).collect();
        let h1mo = response::to_mo(&r.mo_coeff, r.nocc, &h1ao);
        let h1mo = with_surroundings(around, &mut hess, h1mo);
        ctx.progress(&format!("  derivative integrals {:.2} s", t.elapsed().as_secs_f64()));
        let t = std::time::Instant::now();
        let ints = mo_ints::exact(basis, &r.mo_coeff, r.nocc);
        ctx.progress(&format!("  MO integrals {:.2} s", t.elapsed().as_secs_f64()));
        let t = std::time::Instant::now();
        let mut matrices = response::matrices_from_ints(&ints, &r.mo_energy, r.nocc, o.exchange());
        drop(ints);
        hess_solvent::add_to_matrices(&o, &mut matrices);
        let moments = dipole_derivs::occupied(mol, basis, &o);
        let response = response::hessian_response(
            &r.mo_coeff,
            &r.mo_energy,
            r.nocc,
            &h1mo,
            &s1,
            &moments,
            matrices,
            &response::Modes::of(r),
        )?;
        hess += response.hessian;
        let dipole = dipole_derivs::total(mol, basis, &d, &response.dipole);
        ctx.progress(&format!("  response {:.2} s", t.elapsed().as_secs_f64()));
        Ok(Value::Hessian { energy: r.energy, hessian: hess, dipole, model: r.model })
    }
}

/// Rough cost of the fitted derivatives: three-index derivative integrals (first and, for the
/// Hessian, second) and the dense algebra over auxiliary functions.
fn fitted_cost(inputs: &[&Shape], hessian: bool, ctx: &mut PlanCtx) -> Option<(Estimate, usize, Model)> {
    let [
        Shape::Molecule { natm, .. },
        Shape::Basis { nbf, screened_pair_work: w, .. },
        Shape::Basis { nbf: naux, work: aux_work, .. },
        Shape::Scf { nmo, nocc, model, reference, field, .. },
    ] = inputs
    else {
        return None;
    };
    let field = field.as_ref();
    if model.repulsion != Repulsion::Fitted || (hessian && *reference != Reference::Restricted) {
        return None;
    }
    let (n, na, no, nm, m) = (*nbf as f64, *naux as f64, *nocc as f64, *nmo as f64, 3.0 * *natm as f64);
    let nv = nm - no;
    let factor = if hessian { FIRST_FACTOR + SECOND_FACTOR_FITTED + 1.0 } else { FIRST_FACTOR + 1.0 };
    let ints = factor * crate::integrals::SECONDS_PER_WORK3 * w * aux_work;
    let npair = no * (no + 1.0) / 2.0;
    let flops = if hessian {
        na * m * 4.0 * n * n * no
            + na * na * m * npair
            + m * m * na * npair
            + (nv * no).powi(2) * na
            + 2.0 * nv * nv * no * no * na
            + (nv * no).powi(3) / 3.0
    } else {
        // Per auxiliary function: (P|μν) C_o, and Γ3 = c_P D − 2 C_o Z_P C_oᵀ.
        na * 4.0 * n * n * no
    };
    let serial = ints + crate::integrals::SECONDS_PER_FLOP * flops;
    let (cores, memory, solvent) = if hessian {
        // B over (all, occupied) and (virtual, virtual), Z over (occupied, occupied); then the
        // larger of the skeleton's t^x and the response's orbital Hessian with its helpers.
        let skeleton = na * m * npair + 3.0 * na * na;
        let (aoo, boo) = (no * no * nv * no, nm * no * no * no);
        let response = (nv * no).powi(2) + aoo + boo + aoo.max(boo);
        // (And the one-electron derivatives of all coordinates in the AO basis.)
        let memory =
            8.0 * (na * nm * no + na * no * no + na * nv * nv + skeleton.max(response) + 2.0 * m * n * n) + 4e7;
        let matrices = 8.0 * ((nv * no).powi(2) + aoo + boo + 2.0 * m * n * n);
        let (time, more) = of_solvent_dense(field, *natm, *nocc, *nmo, matrices as u64, ctx.cores());
        (ctx.cores(), (memory as u64).max(more), time)
    } else {
        // Occupied-block MO integrals (B and Z), the metric and its factor, and per core the
        // integrals of an auxiliary shell as dense matrices (up to 9 functions) and its Γ.
        // The one-electron derivatives are kept meanwhile.
        let arrays = 8.0 * (2.0 * na * no * no + 2.0 * na * na);
        let (cores, memory) = cores_within(ctx, |c| {
            let own = arrays as u64 + one_electron_bytes(*natm, *nbf) + (c * 18 * nbf * nbf * 8) as u64;
            own.max(solvent_bytes(field))
        });
        (cores, memory, solvent_time(field, cores))
    };
    Some((
        Estimate {
            disk_bytes: 0,
            time_s: SECONDS_SETUP[hessian as usize] + crate::par::wall_time(serial, cores, EFFICIENCY_FITTED) + solvent,
            memory_bytes: memory,
        },
        *natm,
        *model,
    ))
}

pub struct GradDf;

impl Edge for GradDf {
    fn id(&self) -> &'static str {
        "hf.grad.df"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis, Kind::AuxBasis, Kind::Scf]
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        // (The solution has the solvent.)
        Some(self.inputs())
    }

    fn output(&self) -> Kind {
        Kind::Gradient
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let (cost, natm, model) = fitted_cost(inputs, false, ctx)?;
        Some((cost, Shape::Gradient { natm, model }))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, aux, Value::Scf(r)] = inputs else { unreachable!() };
        let (mol, basis, aux) = (mol.molecule(), basis.basis(), aux.basis());
        let natm = mol.natm();
        let threshold = ctx.accuracy().integral_threshold();
        let (d, w, _) = all_densities(r);
        let around = of_surroundings(r, &d)?;
        let (s1, h1) = one_deriv::first(mol, basis);
        let fit = Fitting::new(basis, aux, threshold);
        let screen = DERIV_SCREEN * threshold;
        let mut two = match r.model.exact_exchange() {
            0.0 => fit.coulomb_gradient(&fit.coulomb_fit(&d), &d, natm, screen),
            share => {
                let cs = r.channels();
                let cmats: Vec<&Mat<f64>> = cs.iter().map(|c| c.0).collect();
                fit.gradient(&fit.fitted(&cs, false, false, share), &cmats, &d, natm, screen)
            }
        };
        crate::par::add_into(&mut two, &around);
        let gradient = with_one_electron(mol, &d, &w, &s1, &h1, &two);
        Ok(Value::Gradient { energy: r.energy, gradient, model: r.model })
    }
}

pub struct HessDf;

impl Edge for HessDf {
    fn id(&self) -> &'static str {
        "hf.hess.df"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis, Kind::AuxBasis, Kind::Scf]
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        // (The solution has the solvent.)
        Some(self.inputs())
    }

    fn output(&self) -> Kind {
        Kind::Hessian
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let (cost, natm, model) = fitted_cost(inputs, true, ctx)?;
        Some((cost, Shape::Hessian { natm, model }))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, aux, Value::Scf(r)] = inputs else { unreachable!() };
        let (mol, basis, aux) = (mol.molecule(), basis.basis(), aux.basis());
        let natm = mol.natm();
        let threshold = ctx.accuracy().integral_threshold();
        let (c, nocc) = (&r.mo_coeff, r.nocc);
        let t = std::time::Instant::now();
        let (d, w) = densities(c, &r.mo_energy, nocc);
        let o = Orbitals::of(r)?;
        let around = hess_solvent::at_fixed_density(r, &o, &d)?;
        let mut hess = one_electron_hessian(mol, basis, &d, &w);
        let (s1, h1) = one_deriv::first(mol, basis);
        ctx.progress(&format!("  one-electron derivatives {:.2} s", t.elapsed().as_secs_f64()));
        let t = std::time::Instant::now();
        let fit = Fitting::new(basis, aux, threshold);
        let f = fit.fitted(&[(c, nocc)], true, true, o.exchange()).pop().expect("one channel");
        ctx.progress(&format!("  fitted MO integrals {:.2} s", t.elapsed().as_secs_f64()));
        let t = std::time::Instant::now();
        let (h2, g2) = fit.hessian(&f, c, &d, natm, DERIV_SCREEN * threshold);
        hess += h2;
        let mut h1mo = response::to_mo(c, nocc, &h1);
        for (a, b) in h1mo.iter_mut().zip(&g2) {
            *a += b;
        }
        let h1mo = with_surroundings(around, &mut hess, h1mo);
        ctx.progress(&format!("  derivative integrals {:.2} s", t.elapsed().as_secs_f64()));
        let t = std::time::Instant::now();
        let (nmo, nvir, naux) = (f.nmo, f.nmo - nocc, aux.nbf);
        let bpo = faer::MatRef::from_column_major_slice(&f.bpo, naux, nmo * nocc);
        let bvv = faer::MatRef::from_column_major_slice(&f.bvv, naux, nvir * nvir);
        let mut matrices = response::matrices_fitted(bpo, bvv, &r.mo_energy, nocc, o.exchange());
        drop(f);
        hess_solvent::add_to_matrices(&o, &mut matrices);
        let moments = dipole_derivs::occupied(mol, basis, &o);
        let modes = response::Modes::of(r);
        let response = response::hessian_response(c, &r.mo_energy, nocc, &h1mo, &s1, &moments, matrices, &modes)?;
        hess += response.hessian;
        let dipole = dipole_derivs::total(mol, basis, &d, &response.dipole);
        ctx.progress(&format!("  response {:.2} s", t.elapsed().as_secs_f64()));
        Ok(Value::Hessian { energy: r.energy, hessian: hess, dipole, model: r.model })
    }
}

/// Time of `hf.grad.snk`'s pass over the potential integrals and their derivatives, relative to a K
/// build on the same grid.
pub(super) const FIRST_FACTOR_GRID: f64 = 3.5;
/// The same for `hf.grad.snk.fused` (diglycine, cc-pVDZ and cc-pVTZ, and tetraglycine: 0.69 to 0.84 of it).
pub(super) const FIRST_FACTOR_FUSED: f64 = 2.7;
pub(super) const EFFICIENCY_GRID: f64 = 0.88;

/// `hf.grad.snk`: gradients of the seminumerical energy, of every reference: J from the derivatives
/// of the three-index integrals, K on the fine grid of the SCF, which the points' and the weights'
/// derivatives belong to (see `snk_derivs.rs`).
///
/// Two edges that differ in how the exchange is made; the derivatives are the same.
pub struct GradSnk {
    /// `hf.grad.snk.fused`: by `snk_fused.rs`, not `snk_derivs.rs`.
    pub fused: bool,
}

impl Edge for GradSnk {
    fn id(&self) -> &'static str {
        if self.fused { "hf.grad.snk.fused" } else { "hf.grad.snk" }
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis, Kind::Scf, Kind::Eri]
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        // (The solution has the solvent.)
        Some(self.inputs())
    }

    fn output(&self) -> Kind {
        Kind::Gradient
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [
            Shape::Molecule { natm, .. },
            Shape::Basis { nbf, screened_pair_work: w, .. },
            Shape::Scf { model, reference, field, .. },
            Shape::Eri(e),
        ] = inputs
        else {
            return None;
        };
        if model.repulsion != Repulsion::Seminumerical || e.layout != EriLayout::DfGrid || !e.derivatives {
            return None;
        }
        let channels = if *reference == Reference::Restricted { 1 } else { 2 };
        let (n, n2) = (*nbf as f64, (nbf * nbf * 8) as u64);
        let factor = if self.fused { FIRST_FACTOR_FUSED } else { FIRST_FACTOR_GRID };
        let k = factor * super::jk_snk::exchange_time(e.points[1] as f64, n, *natm as f64, *w);
        let j = (FIRST_FACTOR + 1.0) * crate::integrals::SECONDS_PER_WORK3 * w * e.aux_work;
        // Per core K̃ of every channel, or Γ3 of an auxiliary shell (up to 9 functions); the
        // one-electron derivatives, S, R, D Q, K̃ and helpers, Γ2, and the pairs of derived shells.
        let fixed = one_electron_bytes(*natm, *nbf)
            + (8 + 4 * channels) * n2
            + (e.aux * e.aux * 8) as u64
            + super::snk_derivs::pair_bytes(*w, 1);
        let (cores, memory_bytes) = cores_within(ctx, |c| {
            let own =
                fixed + c as u64 * (9 * n2).max(channels * n2 + super::snk_derivs::batch_bytes(*nbf, *natm, 1, 1));
            own.max(solvent_bytes(field.as_ref()))
        });
        let cost = Estimate {
            disk_bytes: 0,
            time_s: SECONDS_SETUP[0]
                + crate::par::wall_time(j, cores, EFFICIENCY_FITTED)
                + crate::par::wall_time(channels as f64 * k, cores, EFFICIENCY_GRID)
                + solvent_time(field.as_ref(), cores),
            memory_bytes,
        };
        Some((cost, Shape::Gradient { natm: *natm, model: *model }))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, Value::Scf(r), Value::Eri(Eri::DfGrid(t))] = inputs else { unreachable!() };
        let (mol, basis) = (mol.molecule(), basis.basis());
        let natm = mol.natm();
        let start = std::time::Instant::now();
        let (d, w, _) = all_densities(r);
        let around = of_surroundings(r, &d)?;
        let (s1, h1) = one_deriv::first(mol, basis);
        let c = crate::integrals::fit_densities(&t.df, &[&d]);
        let threshold = DERIV_SCREEN * ctx.accuracy().integral_threshold();
        let mut two = t.df.coulomb_gradient(c.col_as_slice(0), &d, natm, threshold);
        ctx.progress(&format!("  one-electron and Coulomb derivatives {:.2} s", start.elapsed().as_secs_f64()));
        let start = std::time::Instant::now();
        let threshold = super::jk_snk::threshold(ctx.accuracy());
        let share = r.model.exact_exchange();
        let mut w = w;
        if share != 0.0 {
            let k = if self.fused {
                super::snk_fused::Exchange::new(&t.k, threshold).gradient(&r.channels(), natm)
            } else {
                super::snk_derivs::Exchange::new(&t.k, threshold).gradient(&r.channels(), natm)
            };
            two.iter_mut().zip(&k.gradient).for_each(|(g, k)| *g += share * k);
            w += k.energy_weighted * Scale(share);
        }
        crate::par::add_into(&mut two, &around);
        ctx.progress(&format!("  exchange derivatives {:.2} s", start.elapsed().as_secs_f64()));
        let gradient = with_one_electron(mol, &d, &w, &s1, &h1, &two);
        Ok(Value::Gradient { energy: r.energy, gradient, model: r.model })
    }
}

/// The derivatives (x = 3·atom + direction) of what a solvent and a functional add to the energy of the solution `r`, at
/// its density `d`: none without both. Made before the other parts, so that their work space is not needed next to
/// theirs.
fn of_surroundings(r: &ScfResult, d: &Mat<f64>) -> Result<Vec<f64>, String> {
    let solvent = of_solvent(r, d);
    let functional = r.xc.as_ref().map(|xc| xc.field.gradient(Electrons::Matrices(&r.densities()))).transpose()?;
    Ok(match (solvent, functional) {
        (Some(mut a), Some(b)) => {
            crate::par::add_into(&mut a, &b);
            a
        }
        (a, b) => a.or(b).unwrap_or_default(),
    })
}

/// The part of the solvent in them.
pub(crate) fn of_solvent(r: &ScfResult, d: &Mat<f64>) -> Option<Vec<f64>> {
    r.solvent.as_ref().map(|s| s.field.gradient(d).concat())
}

/// Seconds and bytes of the solvent's part of [`of_surroundings`].
pub(crate) fn solvent_time(field: Option<&FieldShape>, cores: usize) -> f64 {
    field.map_or(0.0, |f| f.gradient(cores))
}

pub(crate) fn solvent_bytes(field: Option<&FieldShape>) -> u64 {
    field.map_or(0, FieldShape::gradient_bytes)
}

/// Seconds and bytes of what a solvent adds to a Hessian whose response is solved with matrices over pairs of orbitals:
/// the derivatives at fixed orbitals and, next to `kept`, the matrices' part.
fn of_solvent_dense(
    field: Option<&FieldShape>,
    natm: usize,
    nocc: usize,
    nmo: usize,
    kept: u64,
    cores: usize,
) -> (f64, u64) {
    let Some(f) = field else { return (0.0, 0) };
    let bytes = f.hessian_bytes(natm, cores).max(kept + f.interactions_bytes(nocc, nmo));
    (f.hessian(natm, cores) + f.interactions(nocc, nmo, cores), bytes)
}

/// Adds solvent and functional at fixed orbitals to the Hessian and to the derivatives of the Fock matrix of closed shells.
fn with_surroundings(around: Vec<AtFixedDensity>, hessian: &mut Mat<f64>, fock: Vec<Mat<f64>>) -> Vec<Mat<f64>> {
    let mut fock: Vec<_> = fock.into_iter().map(|f| vec![f]).collect();
    around.into_iter().for_each(|s| s.add_to(hessian, &mut fock));
    fock.into_iter().flatten().collect()
}

/// The energy gradient from its two-electron part `two` (x = 3·atom + direction) and the derivatives
/// of overlap and core Hamiltonian.
pub(super) fn with_one_electron(
    mol: &Molecule,
    d: &Mat<f64>,
    w: &Mat<f64>,
    s1: &[Mat<f64>],
    h1: &[Mat<f64>],
    two: &[f64],
) -> Vec<[f64; 3]> {
    let nuclear = one_deriv::nuclear_repulsion_gradient(mol);
    let of = |a: usize, k: usize| {
        let x = 3 * a + k;
        dot(d, &h1[x]) - dot(w, &s1[x]) + two[x] + nuclear[a][k]
    };
    (0..mol.natm()).map(|a| std::array::from_fn(|k| of(a, k))).collect()
}

/// The part of the Hessian at fixed orbitals that has no two-electron integrals.
pub(super) fn one_electron_hessian(mol: &Molecule, basis: &Basis, d: &Mat<f64>, w: &Mat<f64>) -> Mat<f64> {
    one_deriv::second_contracted(mol, basis, d, w) + one_deriv::nuclear_repulsion_hessian(mol)
}

/// The total density D, the energy-weighted density W and, for open shells, the densities of the
/// two spins (W = Σ_σ Dσ Fσ Dσ).
pub(crate) fn all_densities(r: &ScfResult) -> (Mat<f64>, Mat<f64>, Option<[Mat<f64>; 2]>) {
    let Some(f) = &r.focks else {
        let (d, w) = densities(&r.mo_coeff, &r.mo_energy, r.nocc);
        return (d, w, None);
    };
    let spins: [Mat<f64>; 2] = r.densities().try_into().expect("two spins");
    let d = &spins[0] + &spins[1];
    let w = &spins[0] * &f[0] * &spins[0] + &spins[1] * &f[1] * &spins[1];
    (d, w, Some(spins))
}
