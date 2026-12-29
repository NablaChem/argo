//! Gradients of the energies of functionals without exact exchange: the derivatives of J, exact or fitted as in the
//! energy, and those of the functional on its grid, each by the algorithm that is planned for it, as in an SCF.
//!
//! Of the energy at a stationary density D, with W the energy-weighted one (`hf/grad.rs`):
//!
//!   E^x = tr D h^x − tr W S^x + ½ (D|D)^x + E_xc^x + nuclei and solvent
//!
//! Nothing here is as large as a matrix for every coordinate, and nothing is made per occupied orbital but W and, where
//! that is chosen, the density at the points of the grid.

use faer::Mat;

use super::xc::matrices_time;
use crate::hf::derivs::eri_gradient;
use crate::hf::grad::{
    DERIV_SCREEN, FIRST_FACTOR, SECONDS_SETUP, all_densities, cores_within, of_solvent, solvent_bytes, solvent_time,
    work_bytes,
};
use crate::integrals::{DfDirect, SECONDS_PER_FLOP, SECONDS_PER_WORK2, SECONDS_PER_WORK3, fit_densities, one_deriv};
use crate::papers::{Paper, used};
use crate::planner::{Accuracy, Edge, Estimate, Kind, PlanCtx, Repulsion, RunCtx, Shape, Value};
use crate::xc::matrices::{Electrons, Held};
use crate::xc::plan::wall_time;

/// `ks.xc.grad.density`, `ks.xc.grad.orbitals`: ∂E_xc/∂x at a fixed density with all that the grid changes, the density
/// taken from its matrix (points × functions near² operations) or from the occupied orbitals (points × functions near ×
/// orbitals).
pub struct Functional {
    pub orbitals: bool,
}

impl Edge for Functional {
    fn id(&self) -> &'static str {
        if self.orbitals { "ks.xc.grad.orbitals" } else { "ks.xc.grad.density" }
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Functional, Kind::XcGrid, Kind::Electrons]
    }

    fn output(&self) -> Kind {
        Kind::XcGradient
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [Shape::Functional(f), Shape::XcGrid(work), Shape::Electrons { nbf, occupied, .. }] = inputs else {
            return None;
        };
        let (channels, gradient, cores) = (occupied.len(), f.gradient(), ctx.cores());
        let (serial, matrices) = if self.orbitals {
            (work.gradient_from_orbitals(occupied, gradient), 0)
        } else {
            let made = matrices_time(*nbf, occupied);
            (made + work.gradient_from_matrices(channels, gradient), (8 * channels * nbf * nbf) as u64)
        };
        let cost = Estimate {
            time_s: wall_time(serial, 0.0, cores),
            memory_bytes: matrices + work.gradient_bytes(*nbf, channels, gradient, cores),
            disk_bytes: 0,
        };
        Some((cost, Shape::XcGradient))
    }

    fn run(&self, inputs: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
        let [Value::Functional(f), Value::XcGrid(points), Value::Electrons(electrons)] = inputs else { unreachable!() };
        used(&[Paper::KohnSham1965, Paper::Pople1992]);
        Ok(Value::XcGradient(match electrons {
            Held::Orbitals(c) if !self.orbitals => {
                let d: Vec<_> = c.iter().map(|o| crate::hf::density_of(o, c.len())).collect();
                points.gradient(f, Electrons::Matrices(&d))
            }
            _ => points.gradient(f, electrons.electrons()),
        }))
    }
}

/// `ks.grad.exact`, `ks.grad.df`: the gradient of an energy with exact J, whatever led to its density, and of one with
/// fitted J.
pub struct Gradient {
    pub fitted: bool,
}

/// Of these the fitted one needs the last, too.
const INPUTS: &[Kind] = &[Kind::Molecule, Kind::Basis, Kind::XcGrid, Kind::Functional, Kind::Scf, Kind::AuxBasis];

impl Edge for Gradient {
    fn id(&self) -> &'static str {
        if self.fitted { "ks.grad.df" } else { "ks.grad.exact" }
    }

    fn inputs(&self) -> &'static [Kind] {
        if self.fitted { INPUTS } else { &INPUTS[..INPUTS.len() - 1] }
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        // (The solution has the solvent.)
        Some(self.inputs())
    }

    fn output(&self) -> Kind {
        Kind::Gradient
    }

    fn takes(&self, f: &crate::xc::Functional) -> bool {
        f.exact_exchange == 0.0
    }

    fn inner(&self) -> &'static [Kind] {
        &[Kind::XcGradient]
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [
            Shape::Molecule { natm, nelec, .. },
            Shape::Basis { nbf, lmax, screened_pair_work: work, .. },
            Shape::XcGrid(grid),
            Shape::Functional(f),
            Shape::Scf { nocc, model, reference, field, .. },
            aux @ ..,
        ] = inputs
        else {
            return None;
        };
        let repulsion = if self.fitted { Repulsion::Fitted } else { Repulsion::Exact };
        if model.repulsion != repulsion || model.functional != Some(*f) {
            return None;
        }
        if self.fitted && ctx.accuracy() == Accuracy::Spectroscopic {
            return None;
        }
        let closed = *reference == crate::input::Reference::Restricted;
        let occupied = if closed { vec![*nocc] } else { vec![*nocc, nelec - nocc] };
        let given = [
            (Kind::Functional, Shape::Functional(f)),
            (Kind::XcGrid, Shape::XcGrid(*grid)),
            (Kind::Electrons, Shape::Electrons { nbf: *nbf, occupied, builds: 1, together: 1 }),
        ];
        let xc = ctx.subplan(Kind::XcGradient, &given, 1)?;
        let (n2, field) = ((8 * nbf * nbf) as u64, field.as_ref());
        let aux = match aux {
            [] => None,
            [Shape::Basis { nbf, work, .. }] => Some((*nbf, *work)),
            _ => return None,
        };
        // The metric, its factor and a copy; D, W and the densities of the spins stay, and are made with two helpers.
        let fit = aux.map_or(0, |(n, _)| 24 * (n * n) as u64);
        let bytes = |c| 6 * n2 + (fit + work_bytes(*lmax, 1, c)).max(solvent_bytes(field)).max(xc.memory_bytes);
        let (cores, memory_bytes) = cores_within(ctx, bytes);
        let cost = Estimate {
            time_s: coulomb_time(*work, aux, cores)
                + one_electron_time(*work, *natm, cores)
                + solvent_time(field, cores)
                + xc.time_s,
            memory_bytes,
            disk_bytes: 0,
        };
        Some((cost, Shape::Gradient { natm: *natm, model: *model }))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, grid, functional, Value::Scf(r), aux @ ..] = inputs else { unreachable!() };
        let (mol, basis) = (mol.molecule(), basis.basis());
        let natm = mol.natm();
        let start = std::time::Instant::now();
        let occupied: Vec<Mat<f64>> = r.channels().iter().map(|&(c, n)| c.subcols(0, n).to_owned()).collect();
        let electrons = Value::Electrons(Held::Orbitals(occupied));
        let given = [(Kind::Functional, *functional), (Kind::XcGrid, *grid), (Kind::Electrons, &electrons)];
        let Value::XcGradient(mut sum) = ctx.run_sub(Kind::XcGradient, &given)? else { unreachable!() };
        drop(electrons);
        ctx.progress(&format!("  derivatives of the functional {:.2} s", start.elapsed().as_secs_f64()));
        let start = std::time::Instant::now();
        let (d, w, _) = all_densities(r);
        let mut add = |part: Vec<f64>| crate::par::add_into(&mut sum, &part);
        add(one_deriv::first_contracted(mol, basis, &d, &w));
        add(one_deriv::nuclear_repulsion_gradient(mol).concat());
        if let Some(solvent) = of_solvent(r, &d) {
            add(solvent);
        }
        ctx.progress(&format!("  one-electron derivatives {:.2} s", start.elapsed().as_secs_f64()));
        let start = std::time::Instant::now();
        let threshold = ctx.accuracy().integral_threshold();
        add(match aux {
            [] => eri_gradient(basis, &d, None, 0.0, natm, DERIV_SCREEN * threshold),
            aux => {
                let fit = DfDirect::new(basis, aux[0].basis(), threshold);
                let c = fit_densities(&fit, &[&d]);
                fit.coulomb_gradient(c.col_as_slice(0), &d, natm, DERIV_SCREEN * threshold)
            }
        });
        ctx.progress(&format!("  Coulomb derivatives {:.2} s", start.elapsed().as_secs_f64()));
        let gradient = sum.chunks_exact(3).map(|g| [g[0], g[1], g[2]]).collect();
        Ok(Value::Gradient { energy: r.energy, gradient, model: r.model })
    }
}

/// Wall time of the derivatives of J, exact or with so many fitting functions of such work, for so much work of the
/// significant pairs.
pub(super) fn coulomb_time(work: f64, aux: Option<(usize, f64)>, cores: usize) -> f64 {
    let (serial, efficiency) = match aux {
        None => (FIRST_FACTOR * SECONDS_PER_WORK2 * work * work / 2.0, EFFICIENCY_COULOMB),
        Some((n, of_aux)) => {
            let n = n as f64;
            // The fit and the derivatives, of the metric as well.
            let integrals = (FIRST_FACTOR + 1.0) * SECONDS_PER_WORK3 * of_aux * (work + of_aux / 2.0);
            (integrals + SECONDS_PER_FLOP * n * n * (n / 3.0 + 2.0), EFFICIENCY_COULOMB)
        }
    };
    SECONDS_SETUP[0] + crate::par::wall_time(serial, cores, efficiency)
}

/// Wall time of the derivatives of the core Hamiltonian and the overlap.
pub(super) fn one_electron_time(work: f64, natm: usize, cores: usize) -> f64 {
    crate::par::wall_time(SECONDS_PER_NUCLEUS * work * (natm as f64 + BESIDES), cores, EFFICIENCY_ONE)
}

// Calibrated by `grad_tests::gradient_times` (water/cc-pVQZ, benzene/cc-pVTZ, hexane, icosane and Gly2 to Gly8/cc-pVDZ, on 1
// and 5 cores): J within 25%, and the fitted one of water within 50%.

/// Shares of every further core put to use.
const EFFICIENCY_COULOMB: f64 = 0.87;
const EFFICIENCY_ONE: f64 = 0.7;

/// Seconds per pair work and nucleus, and what overlap and kinetic energy take, in nuclei.
const SECONDS_PER_NUCLEUS: f64 = 3.4e-7;
const BESIDES: f64 = 2.0;
