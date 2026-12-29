//! The first derivatives of the seminumerical exchange energy in a field, all six second derivatives with respect to
//! it, from the potentials G of the densities alone.
//!
//! The derivatives of `snk_derivs.rs` and `snk_fused.rs` are those of the grid's energy, with everything that moves: the
//! integrals A over r′, the points and their weights. For forces that keeps them on the energy surface. A property
//! has only to be accurate, and in the exact exchange integrals the functions of r and of r′ are equivalent, so that
//!
//!   X^x = 4 Σ_μ in x ∫ (−∂φ_μ) [D G](r) d³r = −2 Σ_g w_g u·∂φ, u = 2 (D G)
//!
//! needs only the functions at the points to move, as the gradients of Neese, Wennmohs, Hansen, Becker, Chem. Phys.
//! 356, 98 (2009). No integral is differentiated, which leaves the work of a K build of ten densities: with the
//! occupied orbitals C (`snk_fused.rs`) F = q Cᵀ, h = G C and u = 2 h Cᵀ are products, and so their derivatives to
//! second order follow from those of C, for one set of integrals.
//!
//! The functions that do not move are corrected for the overlap's error on the grid, q = φᵀ Pᵀ C with P = S S_g⁻¹
//! (Izsák, Neese, J. Chem. Phys. 135, 144105 (2011)): as the one that moves is left as it is, by all of P, not half.
//!
//! All of this is linear in changes of the density, whose core is that of the atoms: the grid of energies will do.
//! Against a large grid and all derivatives (water, diglycine, allyl, benzene; cc-pVDZ and cc-pVTZ; chemical accuracy)
//! it is off by at most 1.3e-3 a.u. of 5 to 12, no more than on the grid of derivatives, which has twice the points.

use faer::{Mat, Scale};

use super::derivs::ORDERS;
use super::field::PAIRS;
use super::jk_snk::{self, Blocks, OnBatch, functions};
use super::linalg::max_abs;
use super::snk_derivs::mul;
use super::snk_fused::{Occupied, gemm, largest_in_shells, largest_values, part, view};
use crate::grid::Batch;
use crate::integrals::eri_grid::{ExchangeGrid, Fitted, Values, weighted};
use crate::papers::{Paper, used};

/// The order in the field of each of [`ORDERS`].
fn order(k: usize) -> i32 {
    match k {
        0 => 0,
        1..=3 => 1,
        _ => 2,
    }
}

/// The derivative `k` of a product a b as (derivative of a, of b, factor).
fn product(k: usize) -> Vec<(usize, usize, f64)> {
    let mut terms = vec![(0, k, 1.0)];
    if k > 0 {
        terms.push((k, 0, 1.0));
    }
    if k > 3 {
        let (i, j) = PAIRS[k - 4];
        if i == j {
            terms.push((1 + i, 1 + i, 2.0));
        } else {
            terms.extend([(1 + i, 1 + j, 1.0), (1 + j, 1 + i, 1.0)]);
        }
    }
    terms
}

/// The occupied orbitals of a channel and their derivatives, to all [`ORDERS`], in the basis in which those of
/// zeroth order are localized.
struct InField {
    /// Of zeroth order, but with the largest elements of all orders.
    bounds: Occupied,
    c: Vec<Mat<f64>>,
    /// Pᵀ C.
    pc: Vec<Mat<f64>>,
}

impl InField {
    fn new(t: &ExchangeGrid, grid: &Fitted, s: &Mat<f64>, x: &[Mat<f64>], unit: f64) -> InField {
        let (basis, n) = (&t.basis, x[0].ncols());
        let mut bounds = Occupied::new(t, grid, (&x[0], n));
        // Orbitals that turn among each other the same way in every field change no density.
        let turn = mul(&x[0].transpose().to_owned(), &mul(s, &bounds.c));
        let c: Vec<Mat<f64>> = x.iter().enumerate().map(|(k, x)| mul(x, &turn) * Scale(unit.powi(order(k)))).collect();
        // Q = ½ (1 + P).
        let q = grid.q.transpose().to_owned();
        let pc: Vec<Mat<f64>> = c.iter().map(|c| mul(&q, c) * Scale(2.0) - c).collect();
        let largest = |xs: &[Mat<f64>]| {
            let of = xs.iter().map(|x| largest_in_shells(basis, x));
            of.reduce(|a, b| Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)].max(b[(i, j)]))).expect("orders")
        };
        (bounds.cmax, bounds.qcmax) = (largest(&c), largest(&pc));
        let top = |s: usize| t.partners[s].first().map_or(0.0, |p| p.0);
        let of = |j: usize| (0..basis.shells.len()).map(|s| bounds.cmax[(s, j)] * top(s)).fold(0.0, f64::max);
        bounds.reach = (0..n).map(of).collect();
        InField { bounds, c, pc }
    }
}

/// Per core: scratch space of a batch. What is of every order holds them one after the other.
#[derive(Default)]
struct Local {
    v: Values,
    xw: Vec<f64>,
    f: OnBatch,
    g: OnBatch,
    blocks: Blocks,
    q: Vec<f64>,
    h: Vec<f64>,
    u: Vec<f64>,
    parts: Vec<Vec<f64>>,
}

/// The exchange of a field's densities on a grid.
struct Exchange<'a> {
    t: &'a ExchangeGrid,
    grid: &'a Fitted,
    threshold: f64,
    /// [`product`] of every order.
    products: Vec<Vec<(usize, usize, f64)>>,
}

/// The second derivatives with respect to a field, for each of [`PAIRS`], of the first derivatives of −½ κ Σ_c X_c with
/// respect to the nuclei (x = 3·atom + direction), on `grid`. `orbitals` are the occupied ones per channel to all
/// [`ORDERS`], and `densities` the density they make. `threshold` is that of K builds.
pub fn gradient_in_field(
    t: &ExchangeGrid,
    grid: &Fitted,
    orbitals: &[Vec<Mat<f64>>],
    densities: &[Vec<Mat<f64>>],
    kappa: f64,
    natm: usize,
    threshold: f64,
) -> Vec<Vec<f64>> {
    used(&[Paper::Neese2009, Paper::IzsakNeese2011, Paper::Manzer2015]);
    // The field in a unit in which no density is larger than that without a field: what is left out is then small next
    // to each of them.
    let largest = |of: i32| {
        let all = densities.iter().flat_map(|d| d.iter().enumerate().filter(|(k, _)| order(*k) == of));
        all.map(|(_, d)| max_abs(d)).fold(0.0, f64::max)
    };
    let size = (largest(1) / largest(0)).powi(2).max(largest(2) / largest(0));
    let unit = if size > 0.0 && size.is_finite() { 1.0 / size.sqrt() } else { 1.0 };
    let s = crate::integrals::overlap(&t.basis);
    let os: Vec<InField> =
        orbitals.iter().filter(|x| x[0].ncols() > 0).map(|x| InField::new(t, grid, &s, x, unit)).collect();
    let ex = Exchange { t, grid, threshold, products: (0..ORDERS).map(product).collect() };
    let (grad, _) = crate::par::accumulate(
        grid.grid.batches.len(),
        || (vec![0.0; PAIRS.len() * 3 * natm], Local::default()),
        |(grad, w), i| ex.batch(&ex.grid.grid.batches[i], &os, w, grad),
        |a, b| crate::par::add_into(&mut a.0, &b.0),
    );
    // X^x = −2 Σ_g w u·∂φ, and u = 2 h Cᵀ.
    let factor = 2.0 * kappa / (unit * unit);
    grad.chunks_exact(3 * natm).map(|g| g.iter().map(|g| factor * g).collect()).collect()
}

impl Exchange<'_> {
    /// Adds Σ_g w (h Cᵀ)^ij·∂φ on a batch.
    fn batch(&self, b: &Batch, os: &[InField], w: &mut Local, grad: &mut [f64]) {
        let (basis, m) = (&self.t.basis, b.len());
        w.v.fill_derivatives(basis, &self.t.extents, b, 1);
        let nmu = w.v.functions.len();
        if nmu == 0 {
            return;
        }
        weighted(&w.v.x, &b.w, &mut w.xw);
        let need = self.threshold / jk_snk::reach(&w.xw, m);
        w.parts.resize(ORDERS, Vec::new());
        for o in os {
            self.densities(o, m, need, w);
            if w.f.functions == 0 {
                continue;
            }
            jk_snk::potentials(self.t, b, &w.f, ORDERS, need, &mut w.blocks, &mut w.g);
            let ng = w.g.functions;
            if ng == 0 {
                continue;
            }
            // h = G C over the orbitals it reaches.
            let g = &w.g;
            let of_shell = |&s: &usize| {
                let nf = basis.shells[s].nfunc();
                let of = |k: usize| &g.x[(k * ng + g.place[s]) * m..][..nf * m];
                (s, nf as f64 * (0..ORDERS).flat_map(of).fold(0.0f64, |a, v| a.max(v.abs())))
            };
            let far = o.bounds.reached(&g.shells.iter().map(of_shell).collect::<Vec<_>>(), need);
            let nh = far.len();
            if nh == 0 {
                continue;
            }
            let list = functions(basis, &g.shells);
            o.c.iter().zip(&mut w.parts).for_each(|(c, out)| part(c, &list, &far, out));
            w.h.clear();
            w.h.resize(ORDERS * m * nh, 0.0);
            for (h, terms) in w.h.chunks_exact_mut(m * nh).zip(&self.products) {
                for &(a, b, f) in terms {
                    gemm(h, true, view(&w.g.x[a * m * ng..], m, ng), view(&w.parts[b], ng, nh), f);
                }
            }
            o.c.iter().zip(&mut w.parts).for_each(|(c, out)| part(c, &w.v.functions, &far, out));
            let natm3 = grad.len() / PAIRS.len();
            for (terms, grad) in self.products[4..].iter().zip(grad.chunks_exact_mut(natm3)) {
                w.u.clear();
                w.u.resize(m * nmu, 0.0);
                for &(a, b, f) in terms {
                    let h = view(&w.h[a * m * nh..], m, nh);
                    gemm(&mut w.u, true, h, view(&w.parts[b], nmu, nh).transpose(), f);
                }
                w.u.chunks_exact_mut(m).for_each(|u| u.iter_mut().zip(&b.w).for_each(|(u, w)| *u *= w));
                let mut at = 0;
                for &s in &w.v.shells {
                    let (atom, len) = (basis.shells[s].atom, basis.shells[s].nfunc() * m);
                    for k in 0..3 {
                        let (u, dx) = (&w.u[at..][..len], &w.v.dx[k][at..][..len]);
                        grad[3 * atom + k] += u.iter().zip(dx).map(|(u, d)| u * d).sum::<f64>();
                    }
                    at += len;
                }
            }
        }
    }

    /// F = q Cᵀ of all orders over the shells for which any of them matters.
    fn densities(&self, o: &InField, m: usize, need: f64, w: &mut Local) {
        let (basis, v) = (&self.t.basis, &w.v);
        let nmu = v.functions.len();
        let (near, _) = o.bounds.near(&v.shells, &largest_values(basis, &v.shells, &v.x, m), need);
        let nq = near.len();
        w.f.clear(basis.shells.len());
        if nq == 0 {
            return;
        }
        w.q.resize(ORDERS * m * nq, 0.0);
        for ((pc, of_batch), q) in o.pc.iter().zip(&mut w.parts).zip(w.q.chunks_exact_mut(m * nq)) {
            part(pc, &v.functions, &near, of_batch);
            gemm(q, false, view(&v.x, m, nmu), view(of_batch, nmu, nq), 1.0);
        }
        let largest = |j: usize| {
            let of = |k: usize| &w.q[(k * nq + j) * m..][..m];
            (0..ORDERS).flat_map(of).fold(0.0f64, |a, v| a.max(v.abs()))
        };
        let qmax: Vec<f64> = (0..nq).map(largest).collect();
        for s in 0..basis.shells.len() {
            let Some(&(top, ..)) = self.t.partners[s].first() else { continue };
            let bound: f64 = near.iter().zip(&qmax).map(|(&j, q)| q * o.bounds.cmax.col_as_slice(j)[s]).sum();
            if bound * top > need {
                w.f.push(basis, s);
            }
        }
        let nf = w.f.functions;
        if nf == 0 {
            return;
        }
        let list = functions(basis, &w.f.shells);
        o.c.iter().zip(&mut w.parts).for_each(|(c, out)| part(c, &list, &near, out));
        w.f.x.clear();
        w.f.x.resize(ORDERS * m * nf, 0.0);
        for (f, terms) in w.f.x.chunks_exact_mut(m * nf).zip(&self.products) {
            for &(a, b, factor) in terms {
                gemm(f, true, view(&w.q[a * m * nq..], m, nq), view(&w.parts[b], nf, nq).transpose(), factor);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::orbitals::weight;
    use super::super::polarizability_derivs::Seminumerical;
    use super::super::snk_derivs;
    use super::super::snk_derivs::tests::{in_pool, molecule, orbitals};
    use super::*;
    use crate::grid::{Cells, Spec};
    use crate::integrals::{Basis, one_deriv};

    /// On a large grid the same as the derivatives of the grid's energy with everything that moves, from sums and
    /// differences of densities by `snk_derivs.rs`: for one channel and two (one of them empty), spherical and Cartesian
    /// functions, and any derivatives of the orbitals.
    #[test]
    fn exchange_gradient_in_a_field_is_that_of_quadratic_forms() {
        in_pool(|| {
            for (basis, occupied) in [("sto-3g", &[5][..]), ("cc-pvdz", &[5, 4]), ("6-31g*:cart", &[5, 0])] {
                let mol = molecule(basis, None);
                let b = Basis::new(&mol, &mol.basis).unwrap();
                let spec = Spec { radial: 60, angular: [26, 110, 194, 302, 194] };
                let t = ExchangeGrid::on(&mol, &b, Cells::Equal, &[spec], 1e-10).unwrap();
                let c = orbitals(&mol, &t.basis);
                // The occupied orbitals, and changes of very different size to first and second order.
                let of_channel = |(s, &no): (usize, &usize)| -> Vec<Mat<f64>> {
                    let change = |k: usize| {
                        let u = Mat::from_fn(c.ncols(), no, |i, j| ((i * 7 + j * 3 + k * 11 + s) as f64 * 0.61).sin());
                        &c * u * Scale(if k < 4 { 0.03 } else { 0.5 })
                    };
                    std::iter::once(c.subcols(0, no).to_owned()).chain((1..ORDERS).map(change)).collect()
                };
                let xs: Vec<Vec<Mat<f64>>> = occupied.iter().enumerate().map(of_channel).collect();
                let density = |x: &Vec<Mat<f64>>| -> Vec<Mat<f64>> {
                    let n = t.basis.nbf;
                    let of = |k: usize| {
                        let terms = product(k).into_iter();
                        terms.fold(Mat::<f64>::zeros(n, n), |d, (a, b, f)| d + &x[a] * x[b].transpose() * Scale(f))
                    };
                    (0..ORDERS).map(of).collect()
                };
                let ds: Vec<Vec<Mat<f64>>> = xs.iter().map(density).collect();
                let (kappa, natm) = (weight(occupied.len()), mol.natm());
                let got = gradient_in_field(&t, t.grid(false), &xs, &ds, kappa, natm, 1e-12);
                let exchange = snk_derivs::Exchange::new(&t, 1e-12);
                let (s1, _) = one_deriv::first(&mol, &t.basis);
                assert_eq!(got.len(), PAIRS.len());
                let of_pair = |p: usize| -> Vec<f64> {
                    let forms: Vec<_> = ds.iter().flat_map(|d| Seminumerical::forms(d, p)).collect();
                    let k = exchange.gradient_of_forms(&forms, kappa, natm);
                    let overlap = |x: usize| super::super::linalg::dot(&k.energy_weighted, &s1[x]);
                    (0..3 * natm).map(|x| k.gradient[x] - overlap(x)).collect()
                };
                let want: Vec<Vec<f64>> = (0..PAIRS.len()).map(of_pair).collect();
                let size = want.iter().flatten().fold(0.0f64, |a, x| a.max(x.abs()));
                for (p, (want, got)) in want.iter().zip(&got).enumerate() {
                    let worst = want.iter().zip(got).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                    assert!(worst < 1e-4 * size, "{basis} {p}: {worst:e} of {size}");
                }
            }
        });
    }
}
