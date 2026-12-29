//! Gradients of the energies of functionals: the derivatives of J and, with a share of exact exchange, of K, exact or fitted
//! as in the energy, and those of the functional on its grid, by the algorithm that is planned for it, as in an SCF.
//!
//! Of the energy at a stationary density D, with W the energy-weighted one (`hf/grad.rs`):
//!
//!   E^x = tr D h^x − tr W S^x + ½ (D|D)^x − ½ share Σ κ tr Dσ K[Dσ]^x + E_xc^x + nuclei and solvent
//!
//! Nothing here is as large as a matrix for every coordinate, and without exact exchange nothing is made per occupied
//! orbital but W and, where that is chosen, the density at the points of the grid.

use faer::{Mat, Scale};

use super::xc::matrices_time;
use crate::hf::derivs::eri_gradient;
use crate::hf::grad::{
    DERIV_SCREEN, EFFICIENCY, EFFICIENCY_FITTED, FIRST_FACTOR, SECONDS_SETUP, all_densities, cores_within, of_solvent,
    solvent_bytes, solvent_time, work_bytes,
};
use crate::integrals::coulomb::{self, gradient::gradient_time};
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
        let [Shape::Functional(f), Shape::XcGrid(work, _), Shape::Electrons { nbf, occupied, .. }] = inputs else {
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

/// `ks.grad.exact`, `ks.grad.exact.hermite`, `ks.grad.df`: the gradient of an energy with exact J, whatever led to its
/// density, by quartets or by the density in Hermite functions, and of one with fitted J. `ks.hybrid.grad.exact`, `ks.hybrid.grad.df`: the same for exact and for fitted J and K, which one pass over
/// the derivatives gives together. `ks.hybrid.grad.snk`, `.snk.hermite`, `.snk.df`: J in these three ways, with K on the fine
/// grid of the SCF by the edge that is planned for it.
pub struct Gradient {
    pub coulomb: Coulomb,
    pub exchange: Exchange,
}

/// How a gradient has the derivatives of J.
#[derive(Clone, Copy, PartialEq)]
pub enum Coulomb {
    Quartets,
    /// Without exchange only: quartets that are never made have none.
    Hermite,
    Fitted,
}

/// How a gradient has the derivatives of K.
#[derive(Clone, Copy, PartialEq)]
pub enum Exchange {
    Nothing,
    WithCoulomb,
    OnGrid,
}

/// Of these fitted ones need the last, too, and those with K on a grid the first.
const INPUTS: &[Kind] =
    &[Kind::ExchangeGrid, Kind::Molecule, Kind::Basis, Kind::XcGrid, Kind::Functional, Kind::Scf, Kind::AuxBasis];

impl Gradient {
    fn fitted(&self) -> bool {
        self.coulomb == Coulomb::Fitted
    }
}

impl Edge for Gradient {
    fn id(&self) -> &'static str {
        match (self.exchange, self.coulomb) {
            (Exchange::Nothing, Coulomb::Quartets) => "ks.grad.exact",
            (Exchange::Nothing, Coulomb::Hermite) => "ks.grad.exact.hermite",
            (Exchange::Nothing, Coulomb::Fitted) => "ks.grad.df",
            (Exchange::WithCoulomb, Coulomb::Fitted) => "ks.hybrid.grad.df",
            (Exchange::WithCoulomb, _) => "ks.hybrid.grad.exact",
            (Exchange::OnGrid, Coulomb::Quartets) => "ks.hybrid.grad.snk",
            (Exchange::OnGrid, Coulomb::Hermite) => "ks.hybrid.grad.snk.hermite",
            (Exchange::OnGrid, Coulomb::Fitted) => "ks.hybrid.grad.snk.df",
        }
    }

    fn inputs(&self) -> &'static [Kind] {
        let first = if self.exchange == Exchange::OnGrid { 0 } else { 1 };
        &INPUTS[first..INPUTS.len() - if self.fitted() { 0 } else { 1 }]
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        // (The solution has the solvent.)
        Some(self.inputs())
    }

    fn output(&self) -> Kind {
        Kind::Gradient
    }

    fn takes(&self, f: &crate::xc::Functional) -> bool {
        // (Fitted K is differentiated as a sum of squares.)
        let sum_of_squares = self.fitted() && self.exchange == Exchange::WithCoulomb;
        (f.exact_exchange != 0.0) == (self.exchange != Exchange::Nothing)
            && (f.exact_exchange >= 0.0 || !sum_of_squares)
    }

    fn inner(&self) -> &'static [Kind] {
        if self.exchange == Exchange::OnGrid {
            &[Kind::XcGradient, Kind::ExchangeGradient]
        } else {
            &[Kind::XcGradient]
        }
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let (grid_of_exchange, inputs) = match inputs {
            [Shape::ExchangeGrid(g), others @ ..] => (Some(g), others),
            all => (None, all),
        };
        let [
            Shape::Molecule { natm, nelec, .. },
            Shape::Basis { nbf, lmax, screened_pair_work: work, hermite_work, .. },
            Shape::XcGrid(grid, _),
            Shape::Functional(f),
            Shape::Scf { nocc, model, reference, field, .. },
            aux @ ..,
        ] = inputs
        else {
            return None;
        };
        let repulsion = if self.fitted() { Repulsion::Fitted } else { Repulsion::Exact };
        let repulsion = if grid_of_exchange.is_some() { repulsion.with_exchange_on_grid() } else { repulsion };
        if model.repulsion != repulsion || model.functional != Some(*f) {
            return None;
        }
        if self.fitted() && ctx.accuracy() == Accuracy::Spectroscopic {
            return None;
        }
        let hermite = self.coulomb == Coulomb::Hermite;
        if hermite && *lmax > coulomb::LMAX {
            return None;
        }
        let closed = *reference == crate::input::Reference::Restricted;
        let occupied = if closed { vec![*nocc] } else { vec![*nocc, nelec - nocc] };
        let given = [
            (Kind::Functional, Shape::Functional(f)),
            (Kind::XcGrid, Shape::XcGrid(*grid, None)),
            (Kind::Electrons, Shape::Electrons { nbf: *nbf, occupied: occupied.clone(), builds: 1, together: 1 }),
        ];
        let xc = ctx.subplan(Kind::XcGradient, &given, 1)?;
        let electrons = Shape::Electrons { nbf: *nbf, occupied: occupied.clone(), builds: 1, together: 1 };
        let on_grid = match grid_of_exchange {
            Some(g) => {
                let given = [(Kind::ExchangeGrid, Shape::ExchangeGrid(*g)), (Kind::Electrons, electrons)];
                Some(ctx.subplan(Kind::ExchangeGradient, &given, 1)?)
            }
            None => None,
        };
        let (n2, field) = ((8 * nbf * nbf) as u64, field.as_ref());
        let aux = match aux {
            [] => None,
            [Shape::Basis { nbf, work, .. }] => Some((*nbf, *work)),
            _ => return None,
        };
        // The metric, its factor and a copy; D, W and the densities of the spins stay, and are made with two helpers.
        let fit = aux.map_or(0, |(n, _)| 24 * (n * n) as u64);
        let exchange = match (self.exchange, aux) {
            (Exchange::WithCoulomb, Some((n, _))) => Some(FittedExchange::new(*nbf, n, &occupied)),
            _ => None,
        };
        let inner = xc.memory_bytes.max(on_grid.as_ref().map_or(0, |k| k.memory_bytes));
        let of_exchange = |c| exchange.as_ref().map_or(0, |k| k.bytes(c));
        let of_coulomb = |c| if hermite { hermite_bytes(*work, c) } else { work_bytes(*lmax, 1, c) };
        let bytes = |c| 6 * n2 + (fit + of_exchange(c) + of_coulomb(c)).max(solvent_bytes(field)).max(inner);
        let (cores, memory_bytes) = cores_within(ctx, bytes);
        let two = match &exchange {
            Some(k) => k.time(*work, aux.expect("fitting functions").1, cores),
            None if self.exchange == Exchange::WithCoulomb => exact_time(*work, cores),
            None if hermite => hermite_time(*work, *hermite_work, cores),
            None => coulomb_time(*work, aux, cores),
        };
        let cost = Estimate {
            time_s: two
                + one_electron_time(*work, *natm, cores)
                + solvent_time(field, cores)
                + xc.time_s
                + on_grid.map_or(0.0, |k| k.time_s),
            memory_bytes,
            disk_bytes: 0,
        };
        Some((cost, Shape::Gradient { natm: *natm, model: *model }))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let (grid_of_exchange, inputs) = inputs.split_at(if self.exchange == Exchange::OnGrid { 1 } else { 0 });
        let [mol, basis, grid, functional, Value::Scf(r), aux @ ..] = inputs else { unreachable!() };
        let (mol, basis) = (mol.molecule(), basis.basis());
        let natm = mol.natm();
        let start = std::time::Instant::now();
        let occupied: Vec<Mat<f64>> = r.channels().iter().map(|&(c, n)| c.subcols(0, n).to_owned()).collect();
        let electrons = Value::Electrons(Held::Orbitals(occupied));
        let given = [(Kind::Functional, *functional), (Kind::XcGrid, *grid), (Kind::Electrons, &electrons)];
        let Value::XcGradient(mut sum) = ctx.run_sub(Kind::XcGradient, &given)? else { unreachable!() };
        ctx.progress(&format!("  derivatives of the functional {:.2} s", start.elapsed().as_secs_f64()));
        let share = r.model.exact_exchange();
        // What the overlap's derivatives have to be contracted with for K.
        let mut of_overlap = None;
        if let [k] = grid_of_exchange {
            let start = std::time::Instant::now();
            let given = [(Kind::ExchangeGrid, *k), (Kind::Electrons, &electrons)];
            let Value::ExchangeGradient(k) = ctx.run_sub(Kind::ExchangeGradient, &given)? else { unreachable!() };
            sum.iter_mut().zip(&k.gradient).for_each(|(sum, k)| *sum += share * k);
            of_overlap = Some(k.energy_weighted);
            ctx.progress(&format!("  exchange derivatives {:.2} s", start.elapsed().as_secs_f64()));
        }
        drop(electrons);
        let start = std::time::Instant::now();
        let (d, mut w, spins) = all_densities(r);
        if let Some(k) = of_overlap {
            w += k * Scale(share);
        }
        let mut add = |part: Vec<f64>| crate::par::add_into(&mut sum, &part);
        add(one_deriv::first_contracted(mol, basis, &d, &w));
        add(one_deriv::nuclear_repulsion_gradient(mol).concat());
        if let Some(solvent) = of_solvent(r, &d) {
            add(solvent);
        }
        ctx.progress(&format!("  one-electron derivatives {:.2} s", start.elapsed().as_secs_f64()));
        let start = std::time::Instant::now();
        let threshold = ctx.accuracy().integral_threshold();
        let together = self.exchange == Exchange::WithCoulomb;
        add(match aux {
            [] if self.coulomb == Coulomb::Hermite => {
                coulomb::Coulomb::new(basis).gradient(&d, natm, DERIV_SCREEN * threshold)
            }
            [] => {
                let spins = spins.as_ref().filter(|_| together).map(|[a, b]| [a, b]);
                eri_gradient(basis, &d, spins, if together { share } else { 0.0 }, natm, DERIV_SCREEN * threshold)
            }
            aux if together => {
                let fit = DfDirect::new(basis, aux[0].basis(), threshold);
                let channels = r.channels();
                let orbitals: Vec<&Mat<f64>> = channels.iter().map(|c| c.0).collect();
                let fitted = fit.fitted(&channels, false, false, share);
                fit.gradient(&fitted, &orbitals, &d, natm, DERIV_SCREEN * threshold)
            }
            aux => {
                let fit = DfDirect::new(basis, aux[0].basis(), threshold);
                let c = fit_densities(&fit, &[&d]);
                fit.coulomb_gradient(c.col_as_slice(0), &d, natm, DERIV_SCREEN * threshold)
            }
        });
        let what = if together { "Coulomb and exchange" } else { "Coulomb" };
        ctx.progress(&format!("  {what} derivatives {:.2} s", start.elapsed().as_secs_f64()));
        let gradient = sum.chunks_exact(3).map(|g| [g[0], g[1], g[2]]).collect();
        Ok(Value::Gradient { energy: r.energy, gradient, model: r.model })
    }
}

/// Wall time of the derivatives of exact J and K, for so much work of the significant pairs.
fn exact_time(work: f64, cores: usize) -> f64 {
    let serial = FIRST_FACTOR * SECONDS_PER_WORK2 * work * work / 2.0;
    SECONDS_SETUP[0] + crate::par::wall_time(serial, cores, EFFICIENCY)
}

/// What the derivatives of fitted J and K take: (P|ij) of the occupied orbitals of every channel and V⁻¹ (P|ij), and a pass
/// over the derivatives with matrices of the functions for every fitting function.
struct FittedExchange {
    functions: f64,
    fitting: f64,
    /// Occupied orbitals of the channels, and the sum of their squares.
    occupied: f64,
    pairs: f64,
}

impl FittedExchange {
    fn new(functions: usize, fitting: usize, occupied: &[usize]) -> FittedExchange {
        FittedExchange {
            functions: functions as f64,
            fitting: fitting as f64,
            occupied: occupied.iter().sum::<usize>() as f64,
            pairs: occupied.iter().map(|n| (n * n) as f64).sum(),
        }
    }

    /// Next to the metric and its factor. A core has the integrals and the densities of a shell of up to 9 fitting functions.
    fn bytes(&self, cores: usize) -> u64 {
        let own = cores as f64 * 18.0 * self.functions * self.functions;
        (8.0 * (2.0 * self.fitting * self.pairs + own)) as u64
    }

    /// Wall time for so much work of the significant pairs and of the fitting functions.
    fn time(&self, work: f64, of_aux: f64, cores: usize) -> f64 {
        let (n, p) = (self.functions, self.fitting);
        let integrals = (FIRST_FACTOR + 1.0) * SECONDS_PER_WORK3 * of_aux * (work + of_aux / 2.0);
        // Halves of the products C^T M C and C Z C^T; two solves, Z Z^T, and the factor of the metric.
        let products = 4.0 * p * n * (n * self.occupied + self.pairs);
        let algebra = p * p * (4.0 * self.pairs + p / 3.0);
        let serial = integrals + SECONDS_PER_FLOP * (products + algebra);
        SECONDS_SETUP[0] + crate::par::wall_time(serial, cores, EFFICIENCY_FITTED)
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

/// Wall time of the derivatives of exact J from the density in Hermite functions.
pub(super) fn hermite_time(work: f64, hermite_work: f64, cores: usize) -> f64 {
    coulomb::setup(work).0 + gradient_time(hermite_work, cores)
}

/// What they take: the expansions, the density and, on every core, the potentials of one order more.
fn hermite_bytes(work: f64, cores: usize) -> u64 {
    let potentials = POTENTIALS_PER_WORK * (cores as f64 + 1.0) * work;
    8 * (coulomb::setup(work).1 + potentials) as u64
}

/// Hermite functions of the pairs and one order beyond per pair work, at most (that of s and p functions is smallest).
const POTENTIALS_PER_WORK: f64 = 4.0;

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
