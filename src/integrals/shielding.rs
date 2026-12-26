//! What a uniform magnetic field and the magnetic moments of the nuclei do together, over London orbitals
//! (Ditchfield, Mol. Phys. 27, 789 (1974)): the integrals of NMR shieldings, contracted with densities.
//!
//! With r_N = r − N, the orbitals' phases (`london.rs`) and all lengths in bohr, the derivatives of the energy with
//! respect to the field (k) and the moment (l), over α², are of functions μ, ν at A, B
//!
//!   D_μν ½ ⟨μ|[δ_kl (r − B)·r_N − r_N,k (r − B)_l]/r_N³|ν⟩ + D_μν ⟨g_k μ|L_l|ν⟩ − X^k_μν ⟨μ|L_l|ν⟩,
//!   L_l = (r_N × ∇)_l/r_N³,   g_k = ½ ((A − B) × (r − O))_k,
//!
//! where i X^k is the first-order density. Integrated by parts, all are electrostatic potentials at the nucleus:
//!
//!   ⟨μ|L_l|ν⟩ = ∫ (∇μ × ∇ν)_l / r_N,   ⟨μ|r_N,k/r_N³ … ν⟩ = ∂/∂N_k ∫ μ … ν / r_N.
//!
//! So each pair of primitives is nine charge densities, one per k and l, expanded once in Hermite Gaussians (McMurchie,
//! Davidson, J. Comput. Phys. 26, 218 (1978)); a nucleus then costs one recurrence for all nine.

use faer::Mat;

use super::Basis;
use super::basis::Shell;
use super::coulomb::{expansion, hermite};
use super::lanes::{LANES, V};
use super::london::{half_cross, minus};
use super::one_deriv::shell_pairs;
use super::overlap::for_prims;
use super::recur::{index, ncart, ncum, recurrence, sph_rows, tables};
use crate::papers::{Paper, used};

/// Seconds, single core, per unit of screened pair work: of the densities, and of their potentials per nucleus.
pub const SECONDS_PER_DENSITY: f64 = 7.0e-6;
pub const SECONDS_PER_NUCLEUS: f64 = 1.0e-8;

/// (function, Cartesian component, factor) of a contraction of `s`.
fn rows(s: &Shell) -> Vec<(usize, usize, f64)> {
    if s.l <= 1 || !s.pure {
        return (0..ncart(s.l)).map(|i| (i, i, 1.0)).collect();
    }
    sph_rows(s.l).iter().enumerate().flat_map(|(m, r)| r.iter().map(move |&(c, v)| (m, c, v))).collect()
}

/// Hermite expansions along one axis of products x_A^i x_B^j and their derivatives.
struct Axis {
    e: Vec<f64>,
    /// Hermite functions of an expansion, and the places from one i to the next.
    n: usize,
    stride: usize,
    alpha: f64,
    beta: f64,
}

/// A function along an axis: a power, differentiated or not.
type Factor = (usize, bool);

impl Axis {
    /// The expansion of the function on a times that on b.
    fn product(&self, (i, da): Factor, (j, db): Factor, out: &mut Vec<f64>) {
        out.clear();
        out.resize(self.n, 0.0);
        let terms = |i: usize, d: bool, exponent: f64| match d {
            false => [(i, 1.0), (0, 0.0)],
            true => [(i + 1, -2.0 * exponent), (i.saturating_sub(1), i as f64)],
        };
        for (i, f) in terms(i, da, self.alpha) {
            for (j, g) in terms(j, db, self.beta) {
                if f * g != 0.0 {
                    let e = &self.e[(i * self.stride + j) * self.n..][..self.n];
                    out.iter_mut().zip(e).for_each(|(o, e)| *o += f * g * e);
                }
            }
        }
    }
}

/// The nine densities of a pair of primitives: [k][l][Hermite function].
struct Densities {
    h: Vec<f64>,
    size: usize,
    along: [Vec<f64>; 3],
}

impl Densities {
    /// Adds `c` times a product of functions along the axes to those at `to` = 3k + l, each shifted by a Hermite
    /// function's index and times a factor.
    fn add(&mut self, axes: &[Axis; 3], a: [Factor; 3], b: [Factor; 3], c: f64, to: &[(usize, [usize; 3], f64)]) {
        for k in 0..3 {
            axes[k].product(a[k], b[k], &mut self.along[k]);
        }
        let [x, y, z] = &self.along;
        for (i, x) in x.iter().enumerate().filter(|x| *x.1 != 0.0) {
            for (j, y) in y.iter().enumerate().filter(|y| *y.1 != 0.0) {
                for (m, z) in z.iter().enumerate().filter(|z| *z.1 != 0.0) {
                    let v = c * x * y * z;
                    for &(at, up, f) in to {
                        self.h[at * self.size + index([i + up[0], j + up[1], m + up[2]])] += f * v;
                    }
                }
            }
        }
    }
}

fn unit(k: usize) -> [usize; 3] {
    std::array::from_fn(|x| usize::from(x == k))
}

/// The terms above at every one of the `nuclei`, for the density `d` of all electrons and X^k (real, antisymmetric), over
/// α²: rows field, columns moment. What is left out stays below about `threshold`.
pub fn shieldings(
    basis: &Basis,
    origin: [f64; 3],
    d: &Mat<f64>,
    x: &[Mat<f64>; 3],
    nuclei: &[[f64; 3]],
    threshold: f64,
) -> Vec<[[f64; 3]; 3]> {
    used(&[Paper::London1937, Paper::Ditchfield1974, Paper::McMurchieDavidson1978]);
    let (pairs, t) = (shell_pairs(basis), tables());
    let cut = threshold / pairs.len().max(1) as f64;
    let (sum, ..) = crate::par::accumulate(
        pairs.len(),
        || (vec![0.0; 9 * nuclei.len()], Vec::new()),
        |(sum, r): &mut (Vec<f64>, Vec<V<f64>>), ip| {
            let (a, b) = (&basis.shells[pairs[ip].0], &basis.shells[pairs[ip].1]);
            let (na, nb, l) = (ncart(a.l), ncart(b.l), a.l + b.l + 3);
            let apart = minus(a.center, b.center);
            let from = half_cross(apart, |k| a.center[k] - origin[k]);
            // D and X^k over Cartesian functions, per pair of contractions. (All is symmetric in μ and ν.)
            let twice = if pairs[ip].0 == pairs[ip].1 { 1.0 } else { 2.0 };
            let mut blocks = vec![0.0; a.nctr * b.nctr * 4 * na * nb];
            let (ra, rb) = (rows(a), rows(b));
            for (o, block) in blocks.chunks_exact_mut(4 * na * nb).enumerate() {
                let at = [a.start + o / b.nctr * a.ncomp(), b.start + o % b.nctr * b.ncomp()];
                for &(ma, ca, u) in &ra {
                    for &(mb, cb, v) in &rb {
                        for (m, block) in [d, &x[0], &x[1], &x[2]].iter().zip(block.chunks_exact_mut(na * nb)) {
                            block[ca * nb + cb] += twice * u * v * m[(at[0] + ma, at[1] + mb)];
                        }
                    }
                }
            }
            let largest = blocks.iter().fold(0.0f64, |m, x| m.max(x.abs()));
            let (rec, size) = (recurrence(l), ncum(l + 1));
            let mut density = Densities { h: vec![0.0; 9 * size], size, along: Default::default() };
            let mut w = vec![0.0; 4 * na * nb];
            for_prims(a, b, 0, |i, j, pp| {
                let p = pp.alpha + pp.beta;
                let scale = 2.0 * std::f64::consts::PI / p * pp.ex;
                w.fill(0.0);
                for (o, block) in blocks.chunks_exact(4 * na * nb).enumerate() {
                    let c = scale * a.coef(o / b.nctr)[i] * b.coef(o % b.nctr)[j];
                    w.iter_mut().zip(block).for_each(|(w, x)| *w += c * x);
                }
                if largest == 0.0 || w.iter().all(|w| *w == 0.0) {
                    return;
                }
                let centre: [f64; 3] = std::array::from_fn(|k| (pp.alpha * a.center[k] + pp.beta * b.center[k]) / p);
                let axes: [Axis; 3] = std::array::from_fn(|k| Axis {
                    e: expansion(a.l + 2, b.l + 1, centre[k] - a.center[k], centre[k] - b.center[k], p),
                    n: l + 1,
                    stride: b.l + 2,
                    alpha: pp.alpha,
                    beta: pp.beta,
                });
                density.h.fill(0.0);
                for ca in 0..na {
                    let fa = t.comp[ncum(a.l) + ca].map(usize::from);
                    for cb in 0..nb {
                        let fb = t.comp[ncum(b.l) + cb].map(usize::from);
                        let of = |m: usize| w[(m * na + ca) * nb + cb];
                        for k in 0..3 {
                            // (g_k D − X^k) μ: μ itself, and μ times components of r − A.
                            let (m, n) = ((k + 1) % 3, (k + 2) % 3);
                            let on_a = [
                                ([0; 3], of(0) * from[k] - of(1 + k)),
                                (unit(n), 0.5 * apart[m] * of(0)),
                                (unit(m), -0.5 * apart[n] * of(0)),
                            ];
                            for (up, c) in on_a.into_iter().filter(|x| x.1 != 0.0) {
                                for l in 0..3 {
                                    let (m, n) = ((l + 1) % 3, (l + 2) % 3);
                                    for (m, n, c) in [(m, n, c), (n, m, -c)] {
                                        let fa = std::array::from_fn(|x| (fa[x] + up[x], x == m));
                                        let fb = std::array::from_fn(|x| (fb[x], x == n));
                                        density.add(&axes, fa, fb, c, &[(3 * k + l, [0; 3], 1.0)]);
                                    }
                                }
                            }
                        }
                        // The potential's derivative with respect to the nucleus is −R_{t + 1_k}.
                        for l in 0..3 {
                            let fa = fa.map(|i| (i, false));
                            let fb = std::array::from_fn(|x| (fb[x] + unit(l)[x], false));
                            let mut to = [(0, [0; 3], 0.0); 6];
                            for k in 0..3 {
                                to[k] = (4 * k, unit(l), -0.5);
                                to[3 + k] = (3 * k + l, unit(k), 0.5);
                            }
                            density.add(&axes, fa, fb, of(0), &to);
                        }
                    }
                }
                // |R_t| is at most about (2p)^{|t|/2}, whatever the nucleus.
                let root = (2.0 * p).sqrt();
                let bound = |h: &[f64]| -> f64 {
                    h.iter().enumerate().map(|(t, h)| h.abs() * root.powi(i32::from(tables().level[t]))).sum()
                };
                if density.h.chunks_exact(size).all(|h| bound(h) < cut) {
                    return;
                }
                r.resize(r.len().max(rec.size), V::default());
                for (n, some) in nuclei.chunks(LANES).enumerate() {
                    let place = |i: usize| some.get(i).unwrap_or(&some[0]);
                    let x: [V<f64>; 3] = std::array::from_fn(|k| V::from_fn(|i| centre[k] - place(i)[k]));
                    hermite(rec, V::splat(p), V::splat(1.0), &x, r);
                    for (kl, h) in density.h.chunks_exact(size).enumerate() {
                        let mut total = V::<f64>::default();
                        for (h, &at) in h.iter().zip(&rec.at) {
                            total = r[at].fma(V::splat(*h), total);
                        }
                        (0..some.len()).for_each(|i| sum[9 * (n * LANES + i) + kl] += total.0[i]);
                    }
                }
            });
        },
        |a, b| crate::par::add_into(&mut a.0, &b.0),
    );
    sum.chunks_exact(9).map(|s| std::array::from_fn(|k| std::array::from_fn(|l| s[3 * k + l]))).collect()
}
