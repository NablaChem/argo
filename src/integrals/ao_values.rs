//! Values of the basis functions at batches of grid points.

use super::recur::{ncart, ncum, sph, tables};
use super::{Basis, Shell};
use crate::grid::Batch;

/// Distance from its centre beyond which every function of a shell stays below a cutoff.
pub struct Extents(Vec<f64>);

impl Extents {
    pub fn new(basis: &Basis, cutoff: f64) -> Extents {
        let bound = |s: &Shell, r: f64| -> f64 {
            (0..s.nprim()).map(|i| s.cmax(i) * (-s.exps[i] * r * r).exp()).sum::<f64>() * r.powi(s.l as i32)
        };
        // From far away inwards, a tenth of a bohr at a time.
        let extent = |s: &Shell| {
            let widest = s.exps.iter().copied().fold(f64::INFINITY, f64::min);
            let far = ((60.0 / widest).sqrt() * 10.0).ceil() as usize;
            (0..=far).rev().map(|i| 0.1 * i as f64).find(|&r| bound(s, r) > cutoff).map_or(0.0, |r| r + 0.1)
        };
        Extents(basis.shells.iter().map(extent).collect())
    }

    /// Shells with values above the cutoff somewhere in the batch.
    pub fn shells(&self, basis: &Basis, batch: &Batch) -> Vec<usize> {
        (0..basis.shells.len()).filter(|&s| batch.distance(&basis.shells[s].center) < self.0[s]).collect()
    }
}

/// Scratch space of [`values`].
#[derive(Default)]
pub struct Work {
    d: [Vec<f64>; 3],
    radial: Vec<f64>,
    cart: Vec<f64>,
    out: Vec<f64>,
}

/// Values of the functions of `shells` (in order, all functions of each) at the points of a batch,
/// appended to `out` function by function (all points of a function are contiguous).
pub fn values(basis: &Basis, shells: &[usize], batch: &Batch, w: &mut Work, out: &mut Vec<f64>) {
    let m = batch.len();
    let t = tables();
    for &s in shells {
        let s = &basis.shells[s];
        for k in 0..3 {
            w.d[k].clear();
            w.d[k].extend(batch.x[k].iter().map(|x| x - s.center[k]));
        }
        let nc = ncart(s.l);
        w.radial.clear();
        w.radial.resize(s.nctr * m, 0.0);
        for (i, &a) in s.exps.iter().enumerate() {
            for g in 0..m {
                let e = (-a * (w.d[0][g] * w.d[0][g] + w.d[1][g] * w.d[1][g] + w.d[2][g] * w.d[2][g])).exp();
                for c in 0..s.nctr {
                    w.radial[c * m + g] += s.coef(c)[i] * e;
                }
            }
        }
        w.cart.clear();
        for c in 0..s.nctr {
            for x in 0..nc {
                let start = w.cart.len();
                w.cart.extend_from_slice(&w.radial[c * m..][..m]);
                let comp = t.comp[ncum(s.l) + x];
                for k in 0..3 {
                    for _ in 0..comp[k] {
                        w.cart[start..].iter_mut().zip(&w.d[k]).for_each(|(v, d)| *v *= d);
                    }
                }
            }
        }
        sph(&w.cart, s.l, s.pure, s.nctr, m, &mut w.out);
        out.extend_from_slice(&w.out);
    }
}

/// Values of the functions of `shells` as [`values`], then their first derivatives along x, y, z and,
/// for `order` 2, the second ones xx, xy, xz, yy, yz, zz (with respect to the point), each replacing
/// what is in its vector of `out`.
pub fn derivatives(basis: &Basis, shells: &[usize], batch: &Batch, order: usize, w: &mut Work, out: &mut [Vec<f64>]) {
    let (m, t) = (batch.len(), tables());
    let count = [1, 4, 10][order];
    out[..count].iter_mut().for_each(Vec::clear);
    let mut cart = vec![Vec::new(); count];
    let mut radial = [vec![0.0; m], vec![0.0; m], vec![0.0; m]];
    for &s in shells {
        let s = &basis.shells[s];
        for k in 0..3 {
            w.d[k].clear();
            w.d[k].extend(batch.x[k].iter().map(|x| x - s.center[k]));
        }
        cart.iter_mut().for_each(Vec::clear);
        for c in 0..s.nctr {
            // The contracted Gaussian and its derivatives with respect to r²/2.
            radial.iter_mut().for_each(|r| r.fill(0.0));
            for (&a, &coef) in s.exps.iter().zip(s.coef(c)) {
                for g in 0..m {
                    let e = coef * (-a * (0..3).map(|k| w.d[k][g] * w.d[k][g]).sum::<f64>()).exp();
                    radial[0][g] += e;
                    radial[1][g] -= 2.0 * a * e;
                    radial[2][g] += 4.0 * a * a * e;
                }
            }
            for x in 0..ncart(s.l) {
                let n = t.comp[ncum(s.l) + x].map(i32::from);
                for g in 0..m {
                    let d: [f64; 3] = std::array::from_fn(|k| w.d[k][g]);
                    let r = [radial[0][g], radial[1][g], radial[2][g]];
                    // x^n and its derivatives along each axis.
                    let power = |k: usize, less: i32| match n[k] - less {
                        p if p < 0 => 0.0,
                        p => (0..less).map(|i| (n[k] - i) as f64).product::<f64>() * d[k].powi(p),
                    };
                    let p: [[f64; 3]; 3] = std::array::from_fn(|k| std::array::from_fn(|less| power(k, less as i32)));
                    let mono = |a: [usize; 3]| p[0][a[0]] * p[1][a[1]] * p[2][a[2]];
                    let one = |k: usize| std::array::from_fn(|i| (i == k) as usize);
                    let v = mono([0; 3]);
                    cart[0].push(v * r[0]);
                    let first: [f64; 3] = std::array::from_fn(|k| mono(one(k)));
                    for k in 0..3 {
                        cart[1 + k].push(first[k] * r[0] + v * d[k] * r[1]);
                    }
                    if order == 2 {
                        let mut at = 4;
                        for k in 0..3 {
                            for l in k..3 {
                                let both: [usize; 3] = std::array::from_fn(|i| (i == k) as usize + (i == l) as usize);
                                let same = if k == l { v } else { 0.0 };
                                cart[at].push(
                                    mono(both) * r[0]
                                        + (first[k] * d[l] + first[l] * d[k] + same) * r[1]
                                        + v * d[k] * d[l] * r[2],
                                );
                                at += 1;
                            }
                        }
                    }
                }
            }
        }
        for (cart, out) in cart.iter().zip(out.iter_mut()) {
            sph(cart, s.l, s.pure, s.nctr, m, &mut w.out);
            out.extend_from_slice(&w.out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::{Grid, Spec};
    use crate::input::Molecule;

    /// Derivatives of the functions are those of finite differences, up to f functions, spherical and
    /// Cartesian.
    #[test]
    fn derivatives_match_finite_differences() {
        for name in ["cc-pvtz", "cc-pvdz:cart"] {
            let mol = Molecule::new(vec!["O".into()], vec![[0.1, -0.2, 0.3]], 0, 1, name.into()).unwrap();
            let basis = Basis::new(&mol, name).unwrap();
            let shells: Vec<usize> = (0..basis.shells.len()).collect();
            let at = |shift: [f64; 3]| {
                let x: [Vec<f64>; 3] =
                    std::array::from_fn(|k| (0..8).map(|g| ((3 * g + k) as f64).sin() + shift[k]).collect());
                Batch { x, w: vec![1.0; 8], atom: vec![0; 8], lo: [-1.0; 3], hi: [1.0; 3] }
            };
            let all = |b: &Batch| {
                let mut out = vec![Vec::new(); 10];
                derivatives(&basis, &shells, b, 2, &mut Work::default(), &mut out);
                out
            };
            let d = all(&at([0.0; 3]));
            let mut plain = Vec::new();
            values(&basis, &shells, &at([0.0; 3]), &mut Work::default(), &mut plain);
            assert!(plain.iter().zip(&d[0]).all(|(a, b)| (a - b).abs() < 1e-12));
            let h = 1e-4;
            for k in 0..3 {
                let [up, down] = [h, -h].map(|h| all(&at(std::array::from_fn(|i| if i == k { h } else { 0.0 }))));
                let check = |of: usize, is: usize| {
                    for (i, v) in d[is].iter().enumerate() {
                        let fd = (up[of][i] - down[of][i]) / (2.0 * h);
                        assert!((fd - v).abs() < 1e-5 * (1.0 + v.abs()), "{name} {is} {i}: {fd} {v}");
                    }
                };
                check(0, 1 + k);
                for l in 0..3 {
                    let (a, b) = (k.min(l), k.max(l));
                    check(1 + l, 4 + [0, 3, 5][a] + b - a);
                }
            }
        }
    }

    /// The overlap matrix on a fine grid is the analytic one, also for f functions and general
    /// contractions, spherical and Cartesian.
    #[test]
    fn grid_overlap_equals_the_analytic_one() {
        for name in ["cc-pvtz", "cc-pvdz:cart"] {
            let xyz = vec![[0.0, 0.0, 0.2217], [0.0, 1.4309, -0.8867]];
            let mol = Molecule::new(vec!["O".into(), "H".into()], xyz, -1, 1, name.into()).unwrap();
            let basis = Basis::new(&mol, name).unwrap();
            let grid = Grid::new(&mol, Spec { radial: 80, angular: [110, 194, 434, 590, 434] });
            let extents = Extents::new(&basis, 1e-12);
            let mut s = faer::Mat::<f64>::zeros(basis.nbf, basis.nbf);
            for b in &grid.batches {
                let shells = extents.shells(&basis, b);
                let functions: Vec<usize> = shells
                    .iter()
                    .flat_map(|&s| basis.shells[s].start..basis.shells[s].start + basis.shells[s].nfunc())
                    .collect();
                let mut x = Vec::new();
                values(&basis, &shells, b, &mut Work::default(), &mut x);
                let m = b.len();
                for (i, &mu) in functions.iter().enumerate() {
                    for (j, &nu) in functions.iter().enumerate() {
                        s[(mu, nu)] += (0..m).map(|g| x[i * m + g] * b.w[g] * x[j * m + g]).sum::<f64>();
                    }
                }
            }
            let exact = crate::integrals::overlap(&basis);
            let worst = (0..basis.nbf)
                .flat_map(|i| (0..basis.nbf).map(move |j| (i, j)))
                .map(|(i, j)| (s[(i, j)] - exact[(i, j)]).abs())
                .fold(0.0, f64::max);
            assert!(worst < 2e-6, "{name}: {worst:e}");
        }
    }
}
