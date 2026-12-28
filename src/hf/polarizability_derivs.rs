//! The derivatives of the static polarizability with respect to the nuclei, analytically: α_ij = −∂²E/∂F_i∂F_j, so
//! they are minus the second derivatives with respect to the field of the energy's gradient
//!
//!   E^x = tr(D h^x) + F·tr(D r^x) − tr(W S^x) + E₂^x[D],
//!
//! which depends on the orbitals through the densities D and W alone. With the densities up to second order in the
//! field (`field.rs`) that is
//!
//!   tr(D^ij h^x) + tr(D^i r_j^x) + tr(D^j r_i^x) − tr(W^ij S^x) + (the same derivative of E₂^x, bilinear in D),
//!
//! one pass over the integrals' first derivatives for all six pairs of directions, whatever the number of atoms, and
//! no response to the nuclei (2n + 1 rule). The error is linear in the residual of the responses.
//!
//! As for the gradients: `hf.dpol.exact`, `hf.dpol.df`, and for energies on grids `hf.dpol.snk` and
//! `hf.dpol.snk.potential`, which differ in the exchange: the derivative of the grid's energy, or a formula of the exact
//! integrals on the grid, with far less work.
//!
//! A solvent (`src/solvent`) adds ½ V[D]ᵀ Q V[D] to the energy, V the potential of nuclei and electrons, and so
//! V[D]ᵀ Q V[D^ij] + V[D^i]ᵀ Q V[D^j] differentiated at fixed densities, the electrons alone in the changes. It follows
//! the field as in the polarizability, at the static dielectric constant.

use faer::{Mat, Scale};

use super::ScfResult;
use super::derivs::{ORDERS, eri_gradient_in_field};
use super::df_derivs::Fitting;
use super::field::{FieldResponse, PAIRS, SecondOrder};
use super::grad::{self, DERIV_SCREEN, SECONDS_SETUP, cores_within, one_electron_bytes, work_bytes};
use super::linalg::{dot, max_abs};
use crate::input::Molecule;
use crate::integrals::eri_grid::{expected_points, grid_time};
use crate::integrals::{Basis, SECONDS_PER_FLOP, SECONDS_PER_WORK2, SECONDS_PER_WORK3, moments, one_deriv};
use crate::papers::{Paper, used};
use crate::planner::{Edge, Eri, EriLayout, Estimate, FieldExtent, Kind, Model, PlanCtx, RunCtx, Shape, Value};
use crate::prop::{Property, charge_centre};
use crate::solvent::Speed;
use crate::solvent::field::FieldShape;
use crate::solvent::gradient::{Form, Source};

/// What all routes contract the derivatives of the integrals with.
struct Densities<'a> {
    second: &'a SecondOrder,
    /// Per channel the occupied orbitals to all [`ORDERS`], and the density of one spin they make.
    orbitals: Vec<Vec<Mat<f64>>>,
    channels: Vec<Vec<Mat<f64>>>,
    /// The density of all electrons, to all orders.
    total: Vec<Mat<f64>>,
    weight: f64,
}

impl<'a> Densities<'a> {
    fn of(r: &ScfResult, response: &'a FieldResponse) -> Densities<'a> {
        let second = response.second.as_ref().expect("a response to second order");
        let cs = r.channels();
        let weight = super::orbitals::weight(cs.len());
        let orbitals: Vec<Vec<Mat<f64>>> = cs
            .iter()
            .enumerate()
            .map(|(c, &(x, n))| {
                let first = std::iter::once(x.subcols(0, n).to_owned());
                first.chain(second.orbitals.iter().map(|x| x[c].clone())).collect()
            })
            .collect();
        let twice = |m: Mat<f64>| &m + m.transpose();
        let density = |x: &Vec<Mat<f64>>| -> Vec<Mat<f64>> {
            let mut d = vec![&x[0] * x[0].transpose()];
            d.extend((1..4).map(|i| twice(&x[i] * x[0].transpose())));
            let of_pair = |(p, &(i, j)): (usize, &(usize, usize))| {
                twice(&x[4 + p] * x[0].transpose() + &x[1 + i] * x[1 + j].transpose())
            };
            d.extend(PAIRS.iter().enumerate().map(of_pair));
            d
        };
        let channels: Vec<Vec<Mat<f64>>> = orbitals.iter().map(density).collect();
        let sum = |o: usize| {
            let n = r.mo_coeff.nrows();
            channels.iter().fold(Mat::<f64>::zeros(n, n), |sum, d| sum + &d[o] * Scale(weight))
        };
        let total = (0..ORDERS).map(sum).collect();
        Densities { second, orbitals, channels, total, weight }
    }

    /// What the solvent of the solution adds to the two-electron part, for each of [`PAIRS`]. Made before the other parts, so
    /// that its work space is not needed next to theirs.
    fn of_solvent(&self, r: &ScfResult, ctx: &mut RunCtx) -> Vec<Vec<f64>> {
        let Some(s) = &r.solvent else { return vec![Vec::new(); PAIRS.len()] };
        let start = std::time::Instant::now();
        let source = |(o, d)| Source { nuclei: f64::from(u8::from(o == 0)), density: Some(d) };
        let sources: Vec<Source> = self.total.iter().enumerate().map(source).collect();
        let of_pair = |(p, &(i, j)): (usize, &(usize, usize))| [(0, 4 + p, 1.0), (1 + i, 1 + j, 1.0)];
        let forms: Vec<_> = PAIRS.iter().enumerate().map(of_pair).collect();
        let forms: Vec<Form> = forms.iter().map(|f| &f[..]).collect();
        let derivatives = s.field.derivatives(&sources, &forms, Speed::Static);
        ctx.progress(&format!("  solvent {:.2} s", start.elapsed().as_secs_f64()));
        derivatives.iter().map(|d| d.concat()).collect()
    }

    /// The derivatives from their two-electron part `two` and, for grids, what is added to the energy-weighted
    /// densities.
    fn derivatives(&self, mol: &Molecule, basis: &Basis, two: &[Vec<f64>], added: &[Mat<f64>], model: Model) -> Value {
        used(&[Paper::Frisch1986]);
        let natm = mol.natm();
        let (s1, h1) = one_deriv::first(mol, basis);
        let centre = charge_centre(mol);
        let moved: [Vec<[f64; 3]>; 3] =
            std::array::from_fn(|i| moments::dipole_derivatives(basis, natm, &self.total[1 + i], centre));
        let of_pair = |(p, &(i, j)): (usize, &(usize, usize))| -> Vec<f64> {
            let sum = added.get(p).map(|w| w + &self.second.energy_weighted[p]);
            let w = sum.as_ref().unwrap_or(&self.second.energy_weighted[p]);
            crate::par::map(3 * natm, |x| {
                let one = dot(&self.total[4 + p], &h1[x]) - dot(w, &s1[x]);
                -(one + moved[i][x][j] + moved[j][x][i] + two[p][x])
            })
        };
        let of_pairs: Vec<Vec<f64>> = PAIRS.iter().enumerate().map(of_pair).collect();
        let derivatives = Mat::from_fn(3 * natm, PAIRS.len(), |x, p| of_pairs[p][x]);
        Value::Property(Property::PolarizabilityDerivatives(derivatives), model)
    }
}

fn add(two: &mut [Vec<f64>], more: &[Vec<f64>]) {
    two.iter_mut().zip(more).for_each(|(two, more)| crate::par::add_into(two, more));
}

/// Functions, occupied orbitals and channels of a response to second order.
fn sizes(response: &Shape) -> Option<(usize, usize, usize)> {
    match *response {
        Shape::FieldResponse { nbf, nocc, channels, extent: FieldExtent::SecondOrder, .. } => {
            Some((nbf, nocc, channels))
        }
        _ => None,
    }
}

/// Bytes of the orbitals and densities.
fn density_bytes(n: usize, nocc: usize, channels: usize) -> u64 {
    (((channels + 1) * ORDERS * n * n + channels * ORDERS * n * nocc) * 8) as u64
}

/// Bytes all routes need: the one-electron derivatives, and the orbitals and densities.
fn common_bytes(natm: usize, n: usize, nocc: usize, channels: usize) -> u64 {
    one_electron_bytes(natm, n) + density_bytes(n, nocc, channels)
}

/// The sources of the solvent's forms, and how many of them all forms have: D, D^ij, D^i and D^j.
const IN_FORMS: [usize; 2] = [ORDERS, 3 * 3 + 3 * 4];

/// The estimate of a route with what the solvent adds: its time, and its memory next to that of the densities, where that
/// is more than the route needs after it.
fn with_solvent(own: Estimate, field: Option<&FieldShape>, densities: u64, cores: usize) -> Estimate {
    let Some(f) = field else { return own };
    let [sources, columns] = IN_FORMS;
    Estimate {
        time_s: own.time_s + f.derivatives(sources, columns, cores),
        memory_bytes: own.memory_bytes.max(densities + f.derivative_bytes(sources, columns)),
        ..own
    }
}

/// Time of the products that make the densities and of the traces with the one-electron derivatives.
fn common_time(natm: usize, n: usize, nocc: usize, channels: usize, cores: usize) -> f64 {
    let flops = channels * 26 * n * n * nocc + 6 * 3 * natm * 4 * n * n;
    SECONDS_SETUP[0] + crate::par::wall_time(SECONDS_PER_FLOP * flops as f64, cores, 0.5)
}

fn shape(natm: usize, model: Model) -> Shape {
    Shape::Property { numbers: 18 * natm, model }
}

/// Time of a pass over the derivatives of the exact integrals with six Γ, relative to the integrals: with one
/// channel, and for every further one. (This and those below: hexane, diglycine, benzene, allyl; cc-pVDZ and cc-pVTZ,
/// 1 and 8 cores of a Ryzen 5 3600.)
const FACTOR_EXACT: [f64; 2] = [9.5, 0.5];

/// `hf.dpol.exact`.
pub struct Exact;

impl Edge for Exact {
    fn id(&self) -> &'static str {
        "hf.dpol.exact"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis, Kind::Scf, Kind::FieldResponse]
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        // (The solution has the solvent.)
        Some(self.inputs())
    }

    fn output(&self) -> Kind {
        Kind::PolarizabilityDerivatives
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [
            Shape::Molecule { natm, .. },
            Shape::Basis { lmax, screened_pair_work: w, .. },
            Shape::Scf { model: Model::HF_EXACT, field, .. },
            response,
        ] = inputs
        else {
            return None;
        };
        let (n, nocc, channels) = sizes(response)?;
        let factor = FACTOR_EXACT[0] + (channels - 1) as f64 * FACTOR_EXACT[1];
        let serial = factor * SECONDS_PER_WORK2 * w * w / 2.0;
        // The densities of all orders side by side as well.
        let fixed = common_bytes(*natm, n, nocc, channels) + ((channels + 1) * ORDERS * n * n * 8) as u64;
        let (cores, memory_bytes) = cores_within(ctx, |c| fixed + work_bytes(*lmax, 1, c));
        let time_s =
            common_time(*natm, n, nocc, channels, cores) + crate::par::wall_time(serial, cores, grad::EFFICIENCY);
        let own = Estimate { time_s, memory_bytes, disk_bytes: 0 };
        let densities = density_bytes(n, nocc, channels);
        Some((with_solvent(own, field.as_ref(), densities, cores), shape(*natm, Model::HF_EXACT)))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, Value::Scf(r), Value::FieldResponse(response)] = inputs else { unreachable!() };
        r.without_functional()?;
        let (mol, basis) = (mol.molecule(), basis.basis());
        let start = std::time::Instant::now();
        let d = Densities::of(r, response);
        let solvent = d.of_solvent(r, ctx);
        let threshold = DERIV_SCREEN * ctx.accuracy().integral_threshold();
        let mut two = eri_gradient_in_field(basis, &d.total, &d.channels, d.weight, mol.natm(), threshold);
        add(&mut two, &solvent);
        ctx.progress(&format!("  derivative integrals {:.2} s", start.elapsed().as_secs_f64()));
        Ok(d.derivatives(mol, basis, &two, &[], Model::HF_EXACT))
    }
}

/// Time of a pass over the derivatives of the three-index integrals with six Γ, relative to the integrals.
const FACTOR_FITTED: f64 = 12.0;

/// `hf.dpol.df`.
pub struct Fitted;

impl Edge for Fitted {
    fn id(&self) -> &'static str {
        "hf.dpol.df"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis, Kind::AuxBasis, Kind::Scf, Kind::FieldResponse]
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        // (The solution has the solvent.)
        Some(self.inputs())
    }

    fn output(&self) -> Kind {
        Kind::PolarizabilityDerivatives
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [
            Shape::Molecule { natm, .. },
            Shape::Basis { screened_pair_work: w, .. },
            Shape::Basis { nbf: naux, work: aux_work, .. },
            Shape::Scf { model: Model::HF_FITTED, field, .. },
            response,
        ] = inputs
        else {
            return None;
        };
        let (n, nocc, channels) = sizes(response)?;
        let pairs = nocc * (nocc + 1) / 2;
        // Per auxiliary function: the integrals on four sets of orbitals and the products of these, six Γ3; solving
        // for Z; Γ2.
        let (nf, no, na) = (n as f64, nocc as f64, *naux as f64);
        let per_aux = channels as f64 * (2.0 * 4.0 * nf * nf * no + 6.0 * 4.0 * nf * nf * no + 80.0 * nf * no * no)
            + 6.0 * 10.0 * nf * nf;
        let dense = channels as f64 * na * na * pairs as f64 * (2.0 * ORDERS as f64 + 24.0);
        let serial = FACTOR_FITTED * SECONDS_PER_WORK3 * w * aux_work + SECONDS_PER_FLOP * (na * per_aux + dense);
        let fixed =
            common_bytes(*natm, n, nocc, channels) + ((channels * naux * pairs * ORDERS + 9 * naux * naux) * 8) as u64;
        // (Up to nine functions of an auxiliary shell, with their integrals and six Γ3.)
        let (cores, memory_bytes) = cores_within(ctx, |c| fixed + (c * (9 * 7 + 6) * n * n * 8) as u64);
        let time_s = common_time(*natm, n, nocc, channels, cores)
            + crate::par::wall_time(serial, cores, grad::EFFICIENCY_FITTED);
        let own = Estimate { time_s, memory_bytes, disk_bytes: 0 };
        let densities = density_bytes(n, nocc, channels);
        Some((with_solvent(own, field.as_ref(), densities, cores), shape(*natm, Model::HF_FITTED)))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, aux, Value::Scf(r), Value::FieldResponse(response)] = inputs else { unreachable!() };
        r.without_functional()?;
        let (mol, basis, aux) = (mol.molecule(), basis.basis(), aux.basis());
        let start = std::time::Instant::now();
        let d = Densities::of(r, response);
        let solvent = d.of_solvent(r, ctx);
        let threshold = ctx.accuracy().integral_threshold();
        let fit = Fitting::new(basis, aux, threshold);
        let f = fit.fitted_in_field(&d.orbitals, d.weight);
        let mut two = fit.gradient_in_field(&f, &d.orbitals, &d.total, mol.natm(), DERIV_SCREEN * threshold);
        add(&mut two, &solvent);
        ctx.progress(&format!("  derivative integrals {:.2} s", start.elapsed().as_secs_f64()));
        Ok(d.derivatives(mol, basis, &two, &[], Model::HF_FITTED))
    }
}

/// Densities the exchange on grids is made for, of all pairs of directions and per channel.
const FORMS: usize = 3 * 4 + 3 * 3;

/// Time of each on one core, relative to a K build on the same grid.
const FACTOR_GRID: f64 = 4.2;

/// Time of the potentials of all densities at once and of what is made of them, per channel, relative to the same.
const FACTOR_POTENTIAL: f64 = 4.3;

/// `hf.dpol.snk`: the exchange from the gradients of quadratic forms (`snk_derivs.rs`).
pub struct Seminumerical {
    /// `hf.dpol.snk.potential`: from the potentials of all densities at once (`snk_field.rs`).
    pub potential: bool,
}

impl Seminumerical {
    /// Quadratic forms X[A] with factors, whose sum is the mixed derivative of X[D] for pair `p` of [`PAIRS`]:
    /// 2 B(D, D^ij) + 2 B(D^i, D^j), with X[A] = B(A, A).
    pub(super) fn forms(d: &[Mat<f64>], p: usize) -> Vec<(Mat<f64>, f64)> {
        let (i, j) = PAIRS[p];
        let second = &d[4 + p];
        let mut forms = Vec::with_capacity(4);
        // (Of the same size, so that what is screened stays small next to either.)
        let size = max_abs(second);
        if size > 0.0 {
            let s = max_abs(&d[0]) / size;
            forms.push((&d[0] + second * Scale(s), 0.5 / s));
            forms.push((&d[0] - second * Scale(s), -0.5 / s));
        }
        if i == j {
            forms.push((d[1 + i].clone(), 2.0));
        } else {
            forms.push((&d[1 + i] + &d[1 + j], 0.5));
            forms.push((&d[1 + i] - &d[1 + j], -0.5));
        }
        forms
    }
}

impl Edge for Seminumerical {
    fn id(&self) -> &'static str {
        if self.potential { "hf.dpol.snk.potential" } else { "hf.dpol.snk" }
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis, Kind::Scf, Kind::Eri, Kind::FieldResponse]
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        // (The solution has the solvent.)
        Some(self.inputs())
    }

    fn output(&self) -> Kind {
        Kind::PolarizabilityDerivatives
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [
            molecule @ Shape::Molecule { natm, .. },
            basis @ Shape::Basis { screened_pair_work: w, .. },
            Shape::Scf { model: Model::HF_SEMINUMERICAL, field, .. },
            Shape::Eri(e),
            response,
        ] = inputs
        else {
            return None;
        };
        // (The potentials need no grid that is good enough for derivatives of the energy.)
        if e.layout != EriLayout::DfGrid || !(e.derivatives || self.potential) {
            return None;
        }
        let (n, nocc, channels) = sizes(response)?;
        let time = |points: usize| super::jk_snk::exchange_time(points as f64, n as f64, *natm as f64, *w);
        let k = if self.potential {
            // On the grid of energies, which is set up for it.
            let ([_, points], _) = expected_points(ctx.accuracy(), false, molecule, basis)?;
            let (points, setup) =
                if e.derivatives && points < e.points[1] { (points, points) } else { (e.points[1], 0) };
            FACTOR_POTENTIAL * channels as f64 * time(points) + grid_time(setup, n as f64, *natm as f64)
        } else {
            FACTOR_GRID * (channels * FORMS) as f64 * time(e.points[1])
        };
        let j = FACTOR_FITTED * SECONDS_PER_WORK3 * w * e.aux_work;
        let n2 = (n * n * 8) as u64;
        // As the gradient, with four densities per channel at once.
        let together = 4 * channels as u64;
        let fixed = common_bytes(*natm, n, nocc, channels)
            + (14 + 4 * together) * n2
            + (9 * e.aux * e.aux * 8) as u64
            + super::snk_derivs::pair_bytes(*w, 1);
        // From the potentials: the orbitals of all orders and Pᵀ C once more, and no matrix per core.
        let fixed = if self.potential { fixed + (3 * channels * ORDERS * n * nocc * 8) as u64 } else { fixed };
        let batch = super::snk_derivs::batch_bytes(n, *natm, 1, 1);
        let (cores, memory_bytes) = cores_within(ctx, |c| {
            let grid = if self.potential { batch } else { together * n2 + batch };
            fixed + c as u64 * grid
        });
        let time_s = common_time(*natm, n, nocc, channels, cores)
            + crate::par::wall_time(j, cores, grad::EFFICIENCY_FITTED)
            + crate::par::wall_time(k, cores, grad::EFFICIENCY_GRID);
        let own = Estimate { time_s, memory_bytes, disk_bytes: 0 };
        let densities = density_bytes(n, nocc, channels);
        Some((with_solvent(own, field.as_ref(), densities, cores), shape(*natm, Model::HF_SEMINUMERICAL)))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, Value::Scf(r), Value::Eri(Eri::DfGrid(t)), Value::FieldResponse(response)] = inputs else {
            unreachable!()
        };
        r.without_functional()?;
        let (mol, basis) = (mol.molecule(), basis.basis());
        let natm = mol.natm();
        let start = std::time::Instant::now();
        let d = Densities::of(r, response);
        let solvent = d.of_solvent(r, ctx);
        let c = crate::integrals::fit_densities(&t.df, &d.total.iter().collect::<Vec<_>>());
        let threshold = DERIV_SCREEN * ctx.accuracy().integral_threshold();
        let mut two = t.df.coulomb_gradient_in_field(&c, &d.total, natm, threshold);
        add(&mut two, &solvent);
        ctx.progress(&format!("  Coulomb derivatives {:.2} s", start.elapsed().as_secs_f64()));
        let start = std::time::Instant::now();
        let threshold = super::jk_snk::threshold(ctx.accuracy());
        if self.potential {
            let of_energies = t.k.of_energies(mol, ctx.accuracy());
            let grid = of_energies.as_ref().unwrap_or(t.k.grid(false));
            let ks =
                super::snk_field::gradient_in_field(&t.k, grid, &d.orbitals, &d.channels, d.weight, natm, threshold);
            add(&mut two, &ks);
            ctx.progress(&format!("  exchange derivatives {:.2} s", start.elapsed().as_secs_f64()));
            return Ok(d.derivatives(mol, basis, &two, &[], Model::HF_SEMINUMERICAL));
        }
        let exchange = super::snk_derivs::Exchange::new(&t.k, threshold);
        let mut added = Vec::with_capacity(PAIRS.len());
        for (p, two) in two.iter_mut().enumerate() {
            let forms: Vec<_> = d.channels.iter().flat_map(|d| Self::forms(d, p)).collect();
            let k = exchange.gradient_of_forms(&forms, d.weight, natm);
            crate::par::add_into(two, &k.gradient);
            added.push(k.energy_weighted);
        }
        ctx.progress(&format!("  exchange derivatives {:.2} s", start.elapsed().as_secs_f64()));
        Ok(d.derivatives(mol, basis, &two, &added, Model::HF_SEMINUMERICAL))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hf::Route;
    use crate::input::Request;
    use crate::planner::Accuracy;

    const WATER: &str = "O 0 0.03 0.1173\nH 0 0.7572 -0.4692\nH 0.1 -0.7872 -0.4392\n";

    fn with<'a>(force: &'a [&'a str], accuracy: Accuracy) -> Route<'a> {
        Route { force, memory: 4 << 30, fitting: true, ..Route::at(accuracy) }
    }

    /// ∂α/∂x of `request` by differences of polarizabilities, by steps of `step`.
    fn differences(request: &Request, route: Route, step: f64) -> Mat<f64> {
        let at = |x: usize, step: f64| {
            let mut request = request.clone();
            request.molecule.keep_frame();
            request.molecule.coords_bohr[x / 3][x % 3] += step;
            match route.solve(&request, Kind::Polarizability).unwrap().unwrap().value {
                Value::Property(Property::Polarizability(a), _) => a,
                _ => panic!("another property"),
            }
        };
        let of = |x: usize| {
            let (a, b) = (at(x, step), at(x, -step));
            PAIRS.map(|(i, j)| (a[i][j] - b[i][j]) / (2.0 * step))
        };
        let rows: Vec<[f64; 6]> = (0..3 * request.molecule.natm()).map(of).collect();
        Mat::from_fn(rows.len(), 6, |x, p| rows[x][p])
    }

    fn derivatives(request: &Request, route: Route) -> Option<(Mat<f64>, Model)> {
        match route.solve(request, Kind::PolarizabilityDerivatives)?.unwrap().value {
            Value::Property(Property::PolarizabilityDerivatives(got), model) => Some((got, model)),
            _ => panic!("another property"),
        }
    }

    const MODELS: [(Model, &str, Accuracy); 3] = [
        (Model::HF_EXACT, "hf.jk.direct", Accuracy::Spectroscopic),
        (Model::HF_FITTED, "hf.jk.df", Accuracy::Chemical),
        (Model::HF_SEMINUMERICAL, "hf.jk.snk", Accuracy::Chemical),
    ];

    /// The largest sum over the atoms: what moving the whole molecule changes.
    fn moved_as_a_whole(d: &Mat<f64>) -> f64 {
        let sum = |p: usize, k: usize| (0..d.nrows() / 3).map(|a| d[(3 * a + k, p)]).sum::<f64>().abs();
        (0..18).map(|x| sum(x / 3, x % 3)).fold(0.0, f64::max)
    }

    /// Every route to the derivatives with every route to the response and every J/K build of `jks` it can use, against
    /// differences of the polarizabilities of its own energy model; moving the whole molecule changes nothing. With all
    /// builds, every route has to apply to the cases.
    fn routes_give_the_differences(
        cases: &[(String, Request)],
        jks: &[&str],
        models: &[(Model, &str, Accuracy)],
        step: f64,
    ) {
        let edges = crate::edges(crate::input::Theory::HartreeFock);
        let of = |kind: Kind| edges.iter().filter(move |e| e.output() == kind).map(|e| e.id());
        let mut failures = Vec::new();
        for (name, request) in cases {
            let mut applied = std::collections::BTreeSet::new();
            for &(model, jk, accuracy) in models {
                let want = differences(request, with(&[jk], accuracy), step);
                let largest = max_abs(&want);
                for route in of(Kind::PolarizabilityDerivatives) {
                    for response in of(Kind::FieldResponse) {
                        for jk in jks {
                            let force = [route, response, jk];
                            let Some((got, made)) = derivatives(request, with(&force, accuracy)) else { continue };
                            if made != model {
                                continue;
                            }
                            applied.extend(force);
                            let worst = max_abs(&(&got - &want));
                            let rigid = moved_as_a_whole(&got);
                            // (The differences' own errors: of the step, and what the solutions leave.)
                            let tolerance = match model {
                                Model::HF_EXACT => 2e-4,
                                Model::HF_FITTED => 2e-3,
                                Model::HF_SEMINUMERICAL => 2e-2,
                                _ => unreachable!("Hartree-Fock"),
                            };
                            let line = format!(
                                "{force:?} {name} {accuracy:?}: {worst:.1e} of {largest:.1} (tolerance \
                                 {tolerance:.0e}), moved as a whole {rigid:.1e}"
                            );
                            println!("RESULT {line}");
                            if worst > tolerance || rigid > tolerance {
                                failures.push(line);
                            }
                        }
                    }
                }
            }
            assert!(!applied.is_empty(), "{name}: no route applies");
            for kind in [Kind::PolarizabilityDerivatives, Kind::FieldResponse] {
                let missing = of(kind).filter(|r| models.len() == MODELS.len() && !applied.contains(r));
                failures.extend(missing.map(|r| format!("{r}: does not apply to {name}")));
            }
        }
        assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
    }

    fn all_jks() -> Vec<&'static str> {
        crate::edges(crate::input::Theory::HartreeFock)
            .iter()
            .filter(|e| e.output() == Kind::Jk)
            .map(|e| e.id())
            .collect()
    }

    /// For every reference.
    #[test]
    #[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
    fn every_route_gives_the_differences_of_polarizabilities() {
        let of = |(method, state): (&str, &str)| {
            (method.to_string(), crate::input::request_of(&format!("{method}/6-31g"), state, WATER))
        };
        let cases = [("rhf", "0 1"), ("uhf", "1 2"), ("rohf", "1 2")].map(of);
        routes_give_the_differences(&cases, &all_jks(), &MODELS, 5e-3);
    }

    /// Molecules and ions of every reference in polar and nonpolar solvents.
    fn in_solvents() -> Vec<(String, Request)> {
        const HYDROXIDE: &str = "O 0 0 0\nH 0.3 0.6 0.68\n";
        const AMIDOGEN: &str = "N 0 0.03 0.14\nH 0 0.80 -0.49\nH 0.1 -0.80 -0.47\n";
        let cases = [
            ("rhf", "0 1", "water", WATER),
            ("rhf", "-1 1", "n-hexane", HYDROXIDE),
            ("uhf", "1 2", "water", WATER),
            ("rohf", "1 2", "toluene", WATER),
            ("rohf", "0 2", "water", AMIDOGEN),
        ];
        let of = |(method, state, solvent, atoms): (&str, &str, &str, &str)| {
            let request = crate::input::request_of(&format!("{method}/6-31g"), state, atoms);
            let request = Request { solvent: crate::solvent::named(solvent), ..request };
            (format!("{method} {state} in {solvent}"), request)
        };
        cases.map(of).into()
    }

    /// (Small steps, as the points of the surface come and go: see `src/solvent/intent.md`.)
    const IN_SOLVENT: f64 = 1e-3;

    #[test]
    fn derivatives_are_differences_in_a_solvent() {
        routes_give_the_differences(&in_solvents()[1..2], &["hf.jk.direct"], &MODELS[..1], IN_SOLVENT);
    }

    #[test]
    #[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
    fn every_route_gives_the_differences_of_polarizabilities_in_a_solvent() {
        routes_give_the_differences(&in_solvents(), &all_jks(), &MODELS, IN_SOLVENT);
    }

    /// Whatever makes the reaction field, on every route.
    #[test]
    #[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
    fn derivatives_agree_for_every_reaction_field() {
        let edges = crate::edges(crate::input::Theory::HartreeFock);
        let of = |kind: Kind| edges.iter().filter(move |e| e.output() == kind).map(|e| e.id());
        let (name, request) = &in_solvents()[2];
        for accuracy in [Accuracy::Spectroscopic, Accuracy::Chemical, Accuracy::Screening] {
            let allowed = match accuracy {
                Accuracy::Spectroscopic => 1e-5,
                Accuracy::Chemical => 2e-4,
                Accuracy::Screening => 5e-3,
            };
            for route in of(Kind::PolarizabilityDerivatives) {
                let of = |field| derivatives(request, with(&[route, field], accuracy)).map(|d| d.0);
                let found: Vec<_> = of_fields(&edges).into_iter().map(|f| (f, of(f))).collect();
                let Some(first) = found[0].1.as_ref() else {
                    assert!(found.iter().all(|f| f.1.is_none()) && accuracy == Accuracy::Spectroscopic, "{route}");
                    continue;
                };
                for (field, d) in &found {
                    let off = max_abs(&(d.as_ref().unwrap_or_else(|| panic!("{route} {field}: no plan")) - first));
                    println!("RESULT {name} {accuracy:?} {route} {field}: {off:.1e}");
                    assert!(off < allowed, "{accuracy:?} {route} {field}: {off:e}");
                }
            }
        }
    }

    fn of_fields(edges: &[Box<dyn Edge>]) -> Vec<&'static str> {
        edges.iter().filter(|e| e.output() == Kind::ReactionField).map(|e| e.id()).collect()
    }

    /// The estimate of every route has the solvent's part, in time and memory.
    #[test]
    fn estimates_count_the_solvent() {
        let text =
            include_str!("../../tests/perf/acenes/naphthalene-cc-pvtz-energy/argo.toml").replace("cc-pvtz", "6-31g");
        let gas = Request { solvent: None, ..crate::input::parse(&text).unwrap() };
        let water = Request { solvent: crate::solvent::named("water"), ..gas.clone() };
        let edges = crate::edges(crate::input::Theory::HartreeFock);
        for edge in edges.iter().filter(|e| e.output() == Kind::PolarizabilityDerivatives) {
            let step = |request: &Request| {
                let steering = crate::planner::Steering { force: vec![edge.id().into()], ..Default::default() };
                let planner =
                    crate::planner::Planner::new(&edges, Accuracy::Chemical, 8 << 30, &steering).unwrap().with_cores(1);
                let shapes: Vec<_> = request.given().unwrap().iter().map(|(k, v)| (*k, v.shape())).collect();
                let plan = planner.solve(&shapes, &[Kind::PolarizabilityDerivatives]).unwrap();
                let field =
                    plan.steps.iter().find_map(|s| if let Shape::Scf { field, .. } = &s.shape { *field } else { None });
                (plan.steps.last().unwrap().estimate, field)
            };
            let ((gas, _), (wet, field)) = (step(&gas), step(&water));
            let field = field.expect("a field");
            // Ten densities, of which every pair of directions has three or four.
            let own = field.derivatives(10, 21, 1);
            println!("RESULT {}: {:.2} s, {own:.2} s more in water", edge.id(), gas.time_s);
            assert!(((wet.time_s - gas.time_s) / own - 1.0).abs() < 0.05, "{}: {} {own}", edge.id(), wet.time_s);
            assert!(wet.memory_bytes >= gas.memory_bytes.max(field.derivative_bytes(10, 21)), "{}", edge.id());
        }
    }
}
