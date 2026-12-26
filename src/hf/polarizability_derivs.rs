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
//! One edge per energy model, as the gradients: `hf.dpol.exact`, `hf.dpol.df` and `hf.dpol.snk`.

use faer::{Mat, Scale};

use super::ScfResult;
use super::derivs::{ORDERS, eri_gradient_in_field};
use super::df_derivs::{FittedInField, Fitting};
use super::field::{FieldResponse, PAIRS, SecondOrder};
use super::grad::{self, DERIV_SCREEN, SECONDS_SETUP, cores_within, one_electron_bytes, work_bytes};
use super::linalg::{dot, max_abs};
use crate::input::Molecule;
use crate::integrals::{Basis, SECONDS_PER_FLOP, SECONDS_PER_WORK2, SECONDS_PER_WORK3, moments, one_deriv};
use crate::papers::{Paper, used};
use crate::planner::{Edge, Eri, EriLayout, Estimate, FieldExtent, Kind, Model, PlanCtx, RunCtx, Shape, Value};
use crate::prop::{Property, charge_centre};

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

/// Functions, occupied orbitals and channels of a response to second order.
fn sizes(response: &Shape) -> Option<(usize, usize, usize)> {
    match *response {
        Shape::FieldResponse { nbf, nocc, channels, extent: FieldExtent::SecondOrder, .. } => {
            Some((nbf, nocc, channels))
        }
        _ => None,
    }
}

/// Bytes all routes need: the one-electron derivatives, and the orbitals and densities.
fn common_bytes(natm: usize, n: usize, nocc: usize, channels: usize) -> u64 {
    let densities = (channels + 1) * ORDERS * n * n + channels * ORDERS * n * nocc;
    one_electron_bytes(natm, n) + (densities * 8) as u64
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

    fn output(&self) -> Kind {
        Kind::PolarizabilityDerivatives
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [
            Shape::Molecule { natm, .. },
            Shape::Basis { lmax, screened_pair_work: w, .. },
            Shape::Scf { model: Model::Exact, .. },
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
        Some((Estimate { time_s, memory_bytes, disk_bytes: 0 }, shape(*natm, Model::Exact)))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, Value::Scf(r), Value::FieldResponse(response)] = inputs else { unreachable!() };
        let (mol, basis) = (mol.molecule(), basis.basis());
        let start = std::time::Instant::now();
        let d = Densities::of(r, response);
        let threshold = DERIV_SCREEN * ctx.accuracy().integral_threshold();
        let two = eri_gradient_in_field(basis, &d.total, &d.channels, d.weight, mol.natm(), threshold);
        ctx.progress(&format!("  derivative integrals {:.2} s", start.elapsed().as_secs_f64()));
        Ok(d.derivatives(mol, basis, &two, &[], Model::Exact))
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

    fn output(&self) -> Kind {
        Kind::PolarizabilityDerivatives
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [
            Shape::Molecule { natm, .. },
            Shape::Basis { screened_pair_work: w, .. },
            Shape::Basis { nbf: naux, work: aux_work, .. },
            Shape::Scf { model: Model::Fitted, .. },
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
        Some((Estimate { time_s, memory_bytes, disk_bytes: 0 }, shape(*natm, Model::Fitted)))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, aux, Value::Scf(r), Value::FieldResponse(response)] = inputs else { unreachable!() };
        let (mol, basis, aux) = (mol.molecule(), basis.basis(), aux.basis());
        let start = std::time::Instant::now();
        let d = Densities::of(r, response);
        let threshold = ctx.accuracy().integral_threshold();
        let fit = Fitting::new(basis, aux, threshold);
        let f = fit.fitted_in_field(&d.orbitals, d.weight);
        let two = fit.gradient_in_field(&f, &d.orbitals, &d.total, mol.natm(), DERIV_SCREEN * threshold);
        ctx.progress(&format!("  derivative integrals {:.2} s", start.elapsed().as_secs_f64()));
        Ok(d.derivatives(mol, basis, &two, &[], Model::Fitted))
    }
}

/// Densities the exchange on grids is made for, of all pairs of directions and per channel.
const FORMS: usize = 3 * 4 + 3 * 3;

/// Time of each on one core, relative to a K build on the same grid.
const FACTOR_GRID: f64 = 4.2;

/// `hf.dpol.snk`.
pub struct Seminumerical;

impl Seminumerical {
    /// Quadratic forms X[A] with factors, whose sum is the mixed derivative of X[D] for pair `p` of [`PAIRS`]:
    /// 2 B(D, D^ij) + 2 B(D^i, D^j), with X[A] = B(A, A).
    fn forms(d: &[Mat<f64>], p: usize) -> Vec<(Mat<f64>, f64)> {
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
        "hf.dpol.snk"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis, Kind::Scf, Kind::Eri, Kind::FieldResponse]
    }

    fn output(&self) -> Kind {
        Kind::PolarizabilityDerivatives
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [
            Shape::Molecule { natm, .. },
            Shape::Basis { screened_pair_work: w, .. },
            Shape::Scf { model: Model::Seminumerical, .. },
            Shape::Eri(e),
            response,
        ] = inputs
        else {
            return None;
        };
        if e.layout != EriLayout::DfGrid || !e.derivatives {
            return None;
        }
        let (n, nocc, channels) = sizes(response)?;
        let one = super::jk_snk::exchange_time(e.points[1] as f64, n as f64, *natm as f64, *w);
        let k = FACTOR_GRID * (channels * FORMS) as f64 * one;
        let j = FACTOR_FITTED * SECONDS_PER_WORK3 * w * e.aux_work;
        let n2 = (n * n * 8) as u64;
        // As the gradient, with four densities per channel at once.
        let together = 4 * channels as u64;
        let fixed = common_bytes(*natm, n, nocc, channels)
            + (14 + 4 * together) * n2
            + (9 * e.aux * e.aux * 8) as u64
            + super::snk_derivs::pair_bytes(*w, 1);
        let (cores, memory_bytes) = cores_within(ctx, |c| {
            let grid = together * n2 + super::snk_derivs::batch_bytes(n, *natm, 1, 1);
            fixed + c as u64 * grid.max((9 * 7 + 6) * n2)
        });
        let time_s = common_time(*natm, n, nocc, channels, cores)
            + crate::par::wall_time(j, cores, grad::EFFICIENCY_FITTED)
            + crate::par::wall_time(k, cores, grad::EFFICIENCY_GRID);
        Some((Estimate { time_s, memory_bytes, disk_bytes: 0 }, shape(*natm, Model::Seminumerical)))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, Value::Scf(r), Value::Eri(Eri::DfGrid(t)), Value::FieldResponse(response)] = inputs else {
            unreachable!()
        };
        let (mol, basis) = (mol.molecule(), basis.basis());
        let natm = mol.natm();
        let start = std::time::Instant::now();
        let d = Densities::of(r, response);
        let c = super::jk_snk::fit_densities(t, &d.total.iter().collect::<Vec<_>>());
        let f = FittedInField { c, z: Vec::new(), weight: d.weight };
        let threshold = DERIV_SCREEN * ctx.accuracy().integral_threshold();
        let mut two = t.df.gradient_in_field(&f, &[], &d.total, natm, threshold);
        ctx.progress(&format!("  Coulomb derivatives {:.2} s", start.elapsed().as_secs_f64()));
        let start = std::time::Instant::now();
        let exchange = super::snk_derivs::Exchange::new(&t.k, super::jk_snk::threshold(ctx.accuracy()));
        let mut added = Vec::with_capacity(PAIRS.len());
        for (p, two) in two.iter_mut().enumerate() {
            let forms: Vec<_> = d.channels.iter().flat_map(|d| Self::forms(d, p)).collect();
            let k = exchange.gradient_of_forms(&forms, d.weight, natm);
            crate::par::add_into(two, &k.gradient);
            added.push(k.energy_weighted);
        }
        ctx.progress(&format!("  exchange derivatives {:.2} s", start.elapsed().as_secs_f64()));
        Ok(d.derivatives(mol, basis, &two, &added, Model::Seminumerical))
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

    /// ∂α/∂x of `request` by differences of polarizabilities.
    fn differences(request: &Request, route: Route) -> Mat<f64> {
        const STEP: f64 = 5e-3;
        let at = |x: usize, step: f64| {
            let mut request = request.clone();
            request.molecule.coords_bohr[x / 3][x % 3] += step;
            match route.solve(&request, Kind::Polarizability).unwrap().unwrap().value {
                Value::Property(Property::Polarizability(a), _) => a,
                _ => panic!("another property"),
            }
        };
        let of = |x: usize| {
            let (a, b) = (at(x, STEP), at(x, -STEP));
            PAIRS.map(|(i, j)| (a[i][j] - b[i][j]) / (2.0 * STEP))
        };
        let rows: Vec<[f64; 6]> = (0..3 * request.molecule.natm()).map(of).collect();
        Mat::from_fn(rows.len(), 6, |x, p| rows[x][p])
    }

    /// Every route to the derivatives with every route to the response and every J/K build it can use, for every
    /// reference, against differences of the polarizabilities of its own energy model; moving the whole molecule
    /// changes nothing.
    #[test]
    #[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
    fn every_route_gives_the_differences_of_polarizabilities() {
        let edges = crate::edges();
        let of = |kind: Kind| edges.iter().filter(move |e| e.output() == kind).map(|e| e.id());
        let mut failures = Vec::new();
        let mut applied = std::collections::BTreeSet::new();
        for (method, state) in [("rhf", "0 1"), ("uhf", "1 2"), ("rohf", "1 2")] {
            let request = crate::input::request_of(&format!("{method}/6-31g"), state, WATER);
            for (model, jk, accuracy) in [
                (Model::Exact, "hf.jk.direct", Accuracy::Spectroscopic),
                (Model::Fitted, "hf.jk.df", Accuracy::Chemical),
                (Model::Seminumerical, "hf.jk.snk", Accuracy::Chemical),
            ] {
                let want = differences(&request, with(&[jk], accuracy));
                let largest = max_abs(&want);
                for route in of(Kind::PolarizabilityDerivatives) {
                    for response in of(Kind::FieldResponse) {
                        for jk in of(Kind::Jk) {
                            let force = [route, response, jk];
                            let Some(solution) =
                                with(&force, accuracy).solve(&request, Kind::PolarizabilityDerivatives)
                            else {
                                continue;
                            };
                            let Value::Property(Property::PolarizabilityDerivatives(got), made) =
                                solution.unwrap().value
                            else {
                                panic!("another property")
                            };
                            if made != model {
                                continue;
                            }
                            applied.extend(force);
                            let worst = max_abs(&(&got - &want));
                            let moved = |p: usize, k: usize| (0..3).map(|a| got[(3 * a + k, p)]).sum::<f64>().abs();
                            let rigid = (0..18).map(|x| moved(x / 3, x % 3)).fold(0.0, f64::max);
                            // (The differences' own errors: of the step, and what the solutions leave.)
                            let tolerance = match model {
                                Model::Exact => 2e-4,
                                Model::Fitted => 2e-3,
                                Model::Seminumerical => 2e-2,
                            };
                            let line = format!(
                                "{force:?} {method} {accuracy:?}: {worst:.1e} of {largest:.1} (tolerance \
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
        }
        for kind in [Kind::PolarizabilityDerivatives, Kind::FieldResponse] {
            failures.extend(of(kind).filter(|r| !applied.contains(r)).map(|r| format!("{r}: never applies")));
        }
        assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
    }
}
