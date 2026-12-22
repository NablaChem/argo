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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::{Grid, Spec};
    use crate::input::Molecule;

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
