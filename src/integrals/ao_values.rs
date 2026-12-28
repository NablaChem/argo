//! Values of the basis functions at batches of grid points.

use super::recur::{index, ncart, ncum, sph, tables};
use super::{Basis, Shell};
use crate::grid::Batch;

/// Distance from its centre beyond which every function of a shell stays below a cutoff.
pub struct Extents {
    cutoff: f64,
    of: Vec<f64>,
}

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
        Extents { cutoff, of: basis.shells.iter().map(extent).collect() }
    }

    /// Shells with values above the cutoff somewhere in the batch.
    pub fn shells(&self, basis: &Basis, batch: &Batch) -> Vec<usize> {
        (0..basis.shells.len()).filter(|&s| batch.distance(&basis.shells[s].center) < self.of[s]).collect()
    }

    /// The distance for shell `s`.
    pub fn of(&self, s: usize) -> f64 {
        self.of[s]
    }

    pub fn cutoff(&self) -> f64 {
        self.cutoff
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

/// Arrays that [`derivatives`] up to an order fills, the values included.
pub const COUNT: [usize; 4] = [1, 4, 10, 20];

/// Place among them of the second derivative along two axes.
pub fn second(k: usize, l: usize) -> usize {
    [[4, 5, 6], [5, 7, 8], [6, 8, 9]][k][l]
}

/// Place of the third derivative along three axes.
pub fn third(k: usize, l: usize, m: usize) -> usize {
    // By how often y and z are among them.
    let of = |axis: usize| [k, l, m].iter().filter(|&&x| x == axis).count();
    let (y, z) = (of(1), of(2));
    10 + (y + z) * (y + z + 1) / 2 + z
}

/// Values of the functions of `shells` as [`values`], then their first derivatives along x, y, z and,
/// for `order` 2 and 3, the second ones xx, xy, xz, yy, yz, zz and the third ones xxx, xxy, xxz, xyy, xyz,
/// xzz, yyy, yyz, yzz, zzz (with respect to the point), each replacing what is in its vector of `out`.
pub fn derivatives(basis: &Basis, shells: &[usize], batch: &Batch, order: usize, w: &mut Work, out: &mut [Vec<f64>]) {
    let (m, t) = (batch.len(), tables());
    let count = COUNT[order];
    out[..count].iter_mut().for_each(Vec::clear);
    let mut cart = vec![Vec::new(); count];
    let (mut radial, mut powers, mut shifted) = (Vec::new(), Vec::new(), Vec::new());
    for &s in shells {
        let s = &basis.shells[s];
        for k in 0..3 {
            w.d[k].clear();
            w.d[k].extend(batch.x[k].iter().map(|x| x - s.center[k]));
        }
        // The contracted Gaussians and their derivatives with respect to r²/2: [c][derivative][point].
        radial.clear();
        radial.resize(s.nctr * (order + 1) * m, 0.0);
        w.radial.resize(m, 0.0);
        for (i, &a) in s.exps.iter().enumerate() {
            for (g, e) in w.radial.iter_mut().enumerate() {
                *e = (-a * (0..3).map(|k| w.d[k][g] * w.d[k][g]).sum::<f64>()).exp();
            }
            for c in (0..s.nctr).filter(|&c| s.coef(c)[i] != 0.0) {
                let mut factor = s.coef(c)[i];
                for r in radial[c * (order + 1) * m..].chunks_exact_mut(m).take(order + 1) {
                    r.iter_mut().zip(&w.radial).for_each(|(r, e)| *r += factor * e);
                    factor *= -2.0 * a;
                }
            }
        }
        // Powers of x, y and z up to l, or as far as third derivatives need them: [axis][power][point].
        let top = if order == 3 { s.l + 3 } else { s.l };
        powers.clear();
        for d in &w.d {
            powers.resize(powers.len() + m, 1.0);
            for _ in 0..top {
                let last = powers.len() - m;
                powers.extend_from_within(last..);
                powers[last + m..].iter_mut().zip(d).for_each(|(p, d)| *p *= d);
            }
        }
        let nc = ncart(s.l);
        cart.iter_mut().for_each(|c| c.resize(s.nctr * nc * m, 0.0));
        let [dx, dy, dz] = &w.d;
        let d = [&dx[..m], &dy[..m], &dz[..m]];
        for c in 0..s.nctr {
            let radial = &radial[c * (order + 1) * m..][..(order + 1) * m];
            if order == 3 {
                third_derivatives(s.l, &powers, radial, m, &mut shifted, &mut cart[10..], c * nc * m);
            }
            let r = |k: usize| &radial[k * m..][..m];
            for x in 0..nc {
                let n = t.comp[ncum(s.l) + x].map(usize::from);
                let place = (c * nc + x) * m;
                // The monomial x^n, derived as often as `less` says along each axis: a factor and three powers.
                let mono = |less: [usize; 3]| {
                    let power = |k: usize| &powers[(k * (top + 1) + n[k].saturating_sub(less[k])) * m..][..m];
                    let factor = |k: usize| (0..less[k]).map(|i| n[k] as f64 - i as f64).product::<f64>();
                    (factor(0) * factor(1) * factor(2), [power(0), power(1), power(2)])
                };
                let at = |(f, p): &(f64, [&[f64]; 3]), g: usize| f * p[0][g] * p[1][g] * p[2][g];
                let one = |k: usize| std::array::from_fn(|i| (i == k) as usize);
                let v = mono([0; 3]);
                let r0 = r(0);
                for (g, out) in cart[0][place..][..m].iter_mut().enumerate() {
                    *out = at(&v, g) * r0[g];
                }
                if order == 0 {
                    continue;
                }
                let (r1, first) = (r(1), [mono(one(0)), mono(one(1)), mono(one(2))]);
                for k in 0..3 {
                    for (g, out) in cart[1 + k][place..][..m].iter_mut().enumerate() {
                        *out = at(&first[k], g) * r0[g] + at(&v, g) * d[k][g] * r1[g];
                    }
                }
                if order == 1 {
                    continue;
                }
                let r2 = r(2);
                let pairs = (0..3).flat_map(|k| (k..3).map(move |l| (k, l)));
                for ((k, l), cart) in pairs.zip(&mut cart[4..]) {
                    let both = mono(std::array::from_fn(|i| (i == k) as usize + (i == l) as usize));
                    let same = if k == l { 1.0 } else { 0.0 };
                    for (g, out) in cart[place..][..m].iter_mut().enumerate() {
                        let v = at(&v, g);
                        *out = at(&both, g) * r0[g]
                            + (at(&first[k], g) * d[l][g] + at(&first[l], g) * d[k][g] + same * v) * r1[g]
                            + v * d[k][g] * d[l][g] * r2[g];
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

/// The third derivatives of the Cartesian functions x^n R₀(r²/2) of a contracted shell, from `place` on in `out`.
///
/// With R_{j+1} = R_j′ a derivative along x turns x^n R_j into n x^{n−1} R_j + x^{n+1} R_{j+1}. So the third ones are
/// sums of at most 8 of the functions x^{n′} R_j of levels l − 3 + 2j, which all derivatives share.
fn third_derivatives(
    l: usize,
    powers: &[f64],
    radial: &[f64],
    m: usize,
    shifted: &mut Vec<f64>,
    out: &mut [Vec<f64>],
    place: usize,
) {
    let t = tables();
    shifted.clear();
    let mut start = [0; 4];
    for (j, r) in radial.chunks_exact(m).enumerate() {
        start[j] = shifted.len();
        let Some(level) = (l + 2 * j).checked_sub(3) else { continue };
        for n in &t.comp[ncum(level)..ncum(level + 1)] {
            let [x, y, z]: [&[f64]; 3] = std::array::from_fn(|k| &powers[(k * (l + 4) + n[k] as usize) * m..][..m]);
            shifted.extend((0..m).map(|g| x[g] * y[g] * z[g] * r[g]));
        }
    }
    // The factor of x^{n−d+2i} R_i in the derivative of order d of x^n R₀ along x.
    fn factor(n: usize, d: usize, i: usize) -> f64 {
        match (d, i) {
            (0, 0) => 1.0,
            (0, _) => 0.0,
            _ => {
                let low = (n + 2 * i) as f64 - (d - 1) as f64;
                low * factor(n, d - 1, i) + if i == 0 { 0.0 } else { factor(n, d - 1, i - 1) }
            }
        }
    }
    let triples = (0..3).flat_map(|a| (a..3).flat_map(move |b| (b..3).map(move |c| [a, b, c])));
    for (axes, out) in triples.zip(out) {
        let d: [usize; 3] = std::array::from_fn(|k| axes.iter().filter(|&&a| a == k).count());
        for (x, n) in t.comp[ncum(l)..ncum(l + 1)].iter().enumerate() {
            let n = n.map(usize::from);
            let out = &mut out[place + x * m..][..m];
            out.fill(0.0);
            for i in 0..=d[0] {
                for j in 0..=d[1] {
                    for k in 0..=d[2] {
                        let up = [i, j, k];
                        let f: f64 = (0..3).map(|a| factor(n[a], d[a], up[a])).product();
                        if f == 0.0 {
                            continue;
                        }
                        let order = i + j + k;
                        let from = index(std::array::from_fn(|a| n[a] + 2 * up[a] - d[a])) - ncum(l + 2 * order - 3);
                        let from = &shifted[start[order] + from * m..][..m];
                        out.iter_mut().zip(from).for_each(|(o, s)| *o += f * s);
                    }
                }
            }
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
                let mut out = vec![Vec::new(); 20];
                derivatives(&basis, &shells, b, 3, &mut Work::default(), &mut out);
                out
            };
            let d = all(&at([0.0; 3]));
            let mut plain = Vec::new();
            values(&basis, &shells, &at([0.0; 3]), &mut Work::default(), &mut plain);
            assert!(plain.iter().zip(&d[0]).all(|(a, b)| (a - b).abs() < 1e-12));
            // Lower orders do not depend on the highest one asked for.
            for order in 0..3 {
                let mut low = vec![Vec::new(); COUNT[order]];
                derivatives(&basis, &shells, &at([0.0; 3]), order, &mut Work::default(), &mut low);
                assert_eq!(low, d[..COUNT[order]]);
            }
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
                    check(1 + l, second(k, l));
                    (0..3).for_each(|n| check(second(l, n), third(k, l, n)));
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
