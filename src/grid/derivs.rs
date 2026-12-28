//! Derivatives of the weights of grid points with respect to the atoms' positions. The points of
//! an atom move with it, and the partition of space changes with all atoms near a point.
//!
//! A weight is a constant times P_a / Σ_b P_b with P_b = Π_c s(μ_bc), μ_bc = (r_b − r_c)/R_bc, or
//! ν = μ + a (1 − μ²) in its place for atoms of different size. With
//! L_b = ln P_b and Z = Σ P_b,
//!
//! (ln w)^x = L_a^x − Z^x/Z, (ln w)^xy = L_a^xy − Z^xy/Z + Z^x Z^y/Z²,
//! Z^x = Σ P_b L_b^x, Z^xy = Σ P_b (L_b^x L_b^y + L_b^xy).

use super::{Distances, Grid, Group, Neighbours, TOGETHER, shifted};
use crate::papers::{Paper, used};

/// Derivatives of a weight w: those of ln w with respect to the atoms it depends on.
#[derive(Default)]
pub struct WeightDerivatives {
    /// The atoms; empty if the weight does not change.
    pub atoms: Vec<usize>,
    /// w^x / w, x = 3·(place in `atoms`) + direction.
    pub first: Vec<f64>,
    /// w^xy / w, all pairs of x and y (if asked for).
    pub second: Vec<f64>,
    space: Space,
}

/// Space to make the derivatives in: for the second ones a matrix for every cell, many times what comes out.
#[derive(Default)]
struct Space {
    cells: Vec<Cell>,
    distances: Distances,
}

/// ln P_b of a cell, over the coordinates of `WeightDerivatives::atoms`.
#[derive(Default)]
struct Cell {
    p: f64,
    first: Vec<f64>,
    second: Vec<f64>,
}

type M3 = [[f64; 3]; 3];

/// A boundary of a cell b at a point.
#[derive(Clone, Copy)]
struct At {
    /// The atom c on the other side.
    c: usize,
    mu: f64,
    shift: f64,
    /// Distances of the point from c and of b from c.
    rc: f64,
    rbc: f64,
}

/// The second derivatives of the length `r` of a vector along the unit vector `u`.
fn bend((u, r): ([f64; 3], f64)) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| (if i == j { 1.0 } else { 0.0 } - u[i] * u[j]) / r))
}

/// Space for [`Grid::add_weight_gradient`].
#[derive(Default)]
pub struct WeightGradient {
    distances: Distances,
    /// The cells that share a point, and where the boundaries of each end in `groups`.
    shares: Vec<(usize, f64, usize)>,
    groups: Vec<Group>,
}

/// |∂ ln s/∂x| of any boundary times s^¼ is below this for atoms at least 0.7 bohr apart (s ends as the fourth power of the
/// distance from the edge or a higher one).
const STEEPEST: f64 = 50.0;

impl Grid {
    /// Atoms the grid is for.
    pub fn atoms(&self) -> usize {
        self.cells.atoms.len()
    }

    /// The derivatives of the weight of point `i` of batch `b`, the second ones if `second`.
    pub fn weight_derivatives(&self, b: &super::Batch, i: usize, second: bool, out: &mut WeightDerivatives) {
        used(&[Paper::Johnson1993]);
        let p = std::array::from_fn(|k| b.x[k][i]);
        self.cells.weight_derivatives(b.atom[i] as usize, &p, second, out);
    }

    /// The derivatives of the weights of all points of batch `b`, the second ones if `second`; those of points without
    /// weight have no atoms.
    pub fn derivatives_of_weights(&self, b: &super::Batch, second: bool, out: &mut [WeightDerivatives]) {
        used(&[Paper::Johnson1993]);
        // (One space for all points.)
        let mut space = std::mem::take(&mut out[0].space);
        for (i, out) in out.iter_mut().enumerate() {
            if b.w[i] == 0.0 {
                out.atoms.clear();
                continue;
            }
            std::mem::swap(&mut space, &mut out.space);
            self.weight_derivatives(b, i, second, out);
            std::mem::swap(&mut space, &mut out.space);
        }
        out[0].space = space;
    }

    /// Adds `factor` times the derivatives of ln w of point `i` of batch `b` to `sum`, over the coordinates of all atoms.
    /// Terms below `least` are left out. The sum takes a fraction of the time of the derivatives themselves
    /// ([`Grid::weight_derivatives`]).
    pub fn add_weight_gradient(
        &self,
        b: &super::Batch,
        i: usize,
        (factor, least): (f64, f64),
        work: &mut WeightGradient,
        sum: &mut [f64],
    ) {
        used(&[Paper::Johnson1993]);
        let p = std::array::from_fn(|k| b.x[k][i]);
        self.cells.add_weight_gradient(b.atom[i] as usize, &p, (factor, least), work, sum);
    }
}

impl Neighbours {
    fn weight_derivatives(&self, a: usize, p: &[f64; 3], second: bool, out: &mut WeightDerivatives) {
        let WeightDerivatives { atoms, first, second: hess, space: Space { cells, distances: r } } = out;
        atoms.clear();
        first.clear();
        hess.clear();
        r.start(p, self.atoms.len());
        let own = self.cell(a, r, 0.0);
        if own == 0.0 || own == 1.0 {
            return;
        }
        // The cells that share the point, and the atoms at whose boundaries it is.
        // (For the derivatives, too, the cells left out are as good as nothing: they are smooth at their ends.)
        let least = self.boundary.negligible() * own;
        let front = self.front(a, r);
        let shares: Vec<(usize, f64)> = std::iter::once((a, own))
            .chain(self.sharing(a, r).map(|b| (b, self.cell_behind(b, &front, r, least))))
            .filter(|s| s.1 > 0.0)
            .collect();
        let boundaries: Vec<Vec<At>> = shares.iter().map(|&(b, _)| self.boundaries(b, r)).collect();
        atoms.extend(shares.iter().map(|s| s.0));
        for &At { c, .. } in boundaries.iter().flatten() {
            if !atoms.contains(&c) {
                atoms.push(c);
            }
        }
        let n = 3 * atoms.len();
        let at = |c: usize| 3 * atoms.iter().position(|&x| x == c).expect("listed above");
        cells.resize_with(shares.len().max(cells.len()), Cell::default);
        let cells = &mut cells[..shares.len()];
        for (place, ((&(b, pb), boundaries), cell)) in shares.iter().zip(&boundaries).zip(cells.iter_mut()).enumerate()
        {
            cell.p = pb;
            for (v, n) in [(&mut cell.first, n), (&mut cell.second, if second { n * n } else { 0 })] {
                v.clear();
                v.resize(n, 0.0);
            }
            // (The atoms begin with those of the shares.)
            let (at_a, at_b, rb) = (0, 3 * place, r.to(&self.atoms, b));
            for boundary in boundaries {
                self.add_boundary(p, (b, rb), boundary, [at_a, at_b, at(boundary.c)], n, cell);
            }
        }
        let z: f64 = cells.iter().map(|c| c.p).sum();
        let zx: Vec<f64> = (0..n).map(|x| cells.iter().map(|c| c.p * c.first[x]).sum::<f64>() / z).collect();
        first.extend((0..n).map(|x| cells[0].first[x] - zx[x]));
        if second {
            // Z^xy/Z first, cell by cell.
            // (There is one for every point of a batch: no larger than it has to be.)
            hess.reserve_exact(n * n);
            hess.resize(n * n, 0.0);
            for c in cells.iter() {
                for ((zxy, second), fx) in hess.chunks_exact_mut(n).zip(c.second.chunks_exact(n)).zip(&c.first) {
                    for ((zxy, s), fy) in zxy.iter_mut().zip(second).zip(&c.first) {
                        *zxy += c.p * (fx * fy + s);
                    }
                }
            }
            for (x, (h, own)) in hess.chunks_exact_mut(n).zip(cells[0].second.chunks_exact(n)).enumerate() {
                for (y, (h, own)) in h.iter_mut().zip(own).enumerate() {
                    *h = first[x] * first[y] + own - *h / z + zx[x] * zx[y];
                }
            }
        }
    }

    /// (ln w)^x = Σ_b q_b L_b^x with q_b = −P_b/Z, for the point's own cell 1 − P_a/Z = Σ_{b≠a} P_b/Z. So every boundary of
    /// every cell adds to three atoms, once.
    fn add_weight_gradient(
        &self,
        a: usize,
        p: &[f64; 3],
        (factor, least): (f64, f64),
        WeightGradient { distances: r, shares, groups }: &mut WeightGradient,
        sum: &mut [f64],
    ) {
        // (No term of a cell is larger, whose share is `q`.)
        let counts = |q: f64| STEEPEST * factor.abs() * q.sqrt() * q.sqrt().sqrt() > least;
        if !counts(1.0) {
            return;
        }
        r.start(p, self.atoms.len());
        groups.clear();
        let own = self.cell_in_groups(a, r, 0.0, Some(groups));
        if own == 0.0 || own == 1.0 {
            return;
        }
        // (Cells that would not count are not finished.)
        let small = least / (STEEPEST * factor.abs());
        let negligible = own * self.boundary.negligible().max(small * small.cbrt());
        let front = self.front(a, r);
        shares.clear();
        shares.push((a, 0.0, groups.len()));
        for b in self.sharing(a, r) {
            if !self.hidden(b, &front, r, negligible) {
                let share = self.cell_in_groups(b, r, negligible, Some(groups));
                if share > 0.0 {
                    shares.push((b, share, groups.len()));
                }
            }
        }
        let others: f64 = shares.iter().map(|s| s.1).sum();
        let z = own + others;
        shares[0].1 = -others;
        let mut first = 0;
        for &(b, share, end) in shares.iter() {
            let (q, groups) = (-share / z, &groups[first..end]);
            first = end;
            if !counts(q.abs()) {
                continue;
            }
            let (rb, xb, fq) = (r.to(&self.atoms, b), &self.atoms[b], factor * q);
            // By the distance of the point from b, and the rest by the point and by b.
            let (mut along, mut of_p, mut of_b) = (0.0, [0.0; 3], [0.0; 3]);
            for (some, group) in self.near[b].chunks(TOGETHER).zip(groups) {
                // (A boundary far away, where the cell is nearly 1, adds nothing. The shift at most doubles the slope.)
                let most = least * some[0].0 / (2.0 * fq.abs());
                let slopes = group.m.map(|m| self.boundary.slope_at_most(m));
                for (k, &(rbc, c, shift)) in some.iter().enumerate().filter(|(k, _)| slopes[*k] > most) {
                    let (mu, m, rc) = (group.mu[k], group.m[k], r.to(&self.atoms, c));
                    let g = self.boundary.logarithmic_derivatives(m).0;
                    let f = fq * g * (1.0 - 2.0 * shift * mu) / rbc;
                    along += f;
                    // ∂μ/∂p = (u_b − u_c)/R, ∂μ/∂b = −(u_b + μ v)/R and ∂μ/∂c = (u_c + μ v)/R, v from c to b.
                    let (by_c, by_v, xc) = (f / rc, f * mu / rbc, &self.atoms[c]);
                    for k in 0..3 {
                        let (u, v) = (by_c * (p[k] - xc[k]), by_v * (xb[k] - xc[k]));
                        of_p[k] -= u;
                        of_b[k] -= v;
                        sum[3 * c + k] += u + v;
                    }
                }
            }
            for k in 0..3 {
                let u = along * (p[k] - xb[k]) / rb;
                sum[3 * a + k] += of_p[k] + u;
                sum[3 * b + k] += of_b[k] - u;
            }
        }
    }

    /// The boundaries of cell b with −A < ν_bc < A at the point of `r`.
    fn boundaries(&self, b: usize, r: &mut Distances) -> Vec<At> {
        let rb = r.to(&self.atoms, b);
        (self.near[b].iter())
            .take_while(|(rbc, ..)| rbc * (1.0 - self.edge) < 2.0 * rb)
            .map(|&(rbc, c, shift)| {
                let rc = r.to(&self.atoms, c);
                At { c, mu: (rb - rc) / rbc, shift, rc, rbc }
            })
            .filter(|b| shifted(b.mu, b.shift).abs() < self.boundary.width())
            .collect()
    }

    /// Adds the derivatives of ln s(ν_bc) at `p`, a point of atom a, to those of cell b, `rb` away; the three
    /// atoms' coordinates start at `at`.
    fn add_boundary(
        &self,
        p: &[f64; 3],
        (b, rb): (usize, f64),
        &At { c, mu, shift, rc, rbc: r }: &At,
        at: [usize; 3],
        n: usize,
        cell: &mut Cell,
    ) {
        let (g, h) = self.boundary.logarithmic_derivatives(shifted(mu, shift) / self.boundary.width());
        // From those by ν to those by μ.
        let slope = 1.0 - 2.0 * shift * mu;
        let (g, h) = (g * slope, h * slope * slope - 2.0 * shift * g);
        let (xb, xc) = (&self.atoms[b], &self.atoms[c]);
        let ub: [f64; 3] = std::array::from_fn(|k| (p[k] - xb[k]) / rb);
        let uc: [f64; 3] = std::array::from_fn(|k| (p[k] - xc[k]) / rc);
        let v: [f64; 3] = std::array::from_fn(|k| (xb[k] - xc[k]) / r);
        // Of N = r_b − r_c and R = R_bc with respect to p, b and c; μ = N/R.
        let nd: [[f64; 3]; 3] = [std::array::from_fn(|k| ub[k] - uc[k]), ub.map(|x| -x), uc];
        let rd = [[0.0; 3], v, v.map(|x| -x)];
        let d: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|k| (nd[i][k] - mu * rd[i][k]) / r));
        for i in 0..3 {
            for k in 0..3 {
                cell.first[at[i] + k] += g * d[i][k];
            }
        }
        if cell.second.is_empty() {
            return;
        }
        let [hb, hc, hr] = [(ub, rb), (uc, rc), (v, r)].map(bend);
        // Shares of the second derivatives of r_b, r_c and R_bc in those of N and R.
        const NB: M3 = [[1.0, -1.0, 0.0], [-1.0, 1.0, 0.0], [0.0; 3]];
        const NC: M3 = [[-1.0, 0.0, 1.0], [0.0; 3], [1.0, 0.0, -1.0]];
        const RR: M3 = [[0.0; 3], [0.0, 1.0, -1.0], [0.0, -1.0, 1.0]];
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    for l in 0..3 {
                        let n2 = NB[i][j] * hb[k][l] + NC[i][j] * hc[k][l];
                        let mixed = d[i][k] * rd[j][l] + rd[i][k] * d[j][l];
                        let mu2 = (n2 - mixed - mu * RR[i][j] * hr[k][l]) / r;
                        cell.second[(at[i] + k) * n + at[j] + l] += h * d[i][k] * d[j][l] + g * mu2;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// At the very edge of a cell, where its share of a point nearly vanishes, the derivatives stay finite.
    #[test]
    fn weight_derivatives_are_finite_at_the_edge_of_a_cell() {
        let atoms = [[0.0; 3], [0.0, 0.0, 2.6]];
        let (equal, sized) = (Neighbours::new(&atoms), Neighbours::sized(&atoms, &[1, 1]));
        for (i, near) in (0..40_000).map(|i| (i / 2, if i % 2 == 0 { &equal } else { &sized })) {
            // Points of atom 0 beyond the middle: ν from 0.01 before the edge up to it.
            let p = [0.0, 0.0, 1.3 * (1.0 + near.edge - 1e-2 * 0.9988f64.powi(i))];
            let mut d = WeightDerivatives::default();
            near.weight_derivatives(0, &p, true, &mut d);
            let w = near.share(0, &p, &mut Distances::default());
            assert!(w >= 0.0, "{w}");
            let of = |v: &[f64]| v.iter().all(|x| (w * x).is_finite() && (w * x).abs() < 1.0);
            assert!(of(&d.first) && of(&d.second), "{i}: {w:e} {:?}", d.first);
        }
    }

    /// The sum over points is that of the derivatives themselves, and what is left out as small as it was asked to be.
    #[test]
    fn weight_gradients_are_sums_of_derivatives() {
        let atoms: Vec<[f64; 3]> =
            (0..14).map(|i| [(i * 7 % 11) as f64, (i * 5 % 13) as f64, (i * 3 % 7) as f64 * 1.3]).collect();
        let charges: Vec<u32> = (0..14).map(|i| [1, 6, 1, 17][i % 4]).collect();
        for near in [Neighbours::new(&atoms), Neighbours::sized(&atoms, &charges)] {
            let (mut d, mut work, mut some) = (WeightDerivatives::default(), WeightGradient::default(), 0);
            for i in 0..400 {
                let (a, r) = (i % atoms.len(), 0.2 + 0.013 * i as f64);
                let u = [(0.7 * i as f64).sin(), (1.3 * i as f64).cos(), (2.1 * i as f64).sin()];
                let p: [f64; 3] = std::array::from_fn(|k| atoms[a][k] + r * u[k]);
                let factor = near.share(a, &p, &mut Distances::default()) * -10f64.powi(-(i as i32 % 9));
                near.weight_derivatives(a, &p, false, &mut d);
                let mut want = vec![0.0; 3 * atoms.len()];
                for (b, of) in d.atoms.iter().zip(d.first.chunks_exact(3)) {
                    (0..3).for_each(|k| want[3 * b + k] += factor * of[k]);
                }
                some += (factor != 0.0 && !d.atoms.is_empty()) as usize;
                for least in [0.0, 1e-12, 1e-8] {
                    let mut got = vec![0.0; 3 * atoms.len()];
                    near.add_weight_gradient(a, &p, (factor, least), &mut work, &mut got);
                    let off = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                    assert!(off <= 1e-12 * factor.abs() + 30.0 * least, "{i} {least:e}: {off:e}");
                    assert!((0..3).all(|k| got[k..].iter().step_by(3).sum::<f64>().abs() < 1e-13), "{i}");
                }
            }
            assert!(some > 200, "{some}");
        }
    }

    /// First and second derivatives of the weights are those of finite differences, with the point
    /// moving along with its atom, and vanish when all atoms move together.
    #[test]
    fn weight_derivatives_match_finite_differences() {
        let atoms = [[0.0, 0.0, 0.2], [0.0, 1.43, -0.9], [0.1, -1.5, -0.8], [2.1, 0.3, 0.5], [-1.9, 1.1, 1.0]];
        let equal = |atoms: &[[f64; 3]]| Neighbours::new(atoms);
        let sized = |atoms: &[[f64; 3]]| Neighbours::sized(atoms, &[17, 1, 9, 35, 1]);
        for cells in [&equal as &dyn Fn(&[[f64; 3]]) -> Neighbours, &sized] {
            let near = cells(&atoms);
            let (mut checked, h) = (0, 1e-4);
            for i in 0..60 {
                let a = i % atoms.len();
                let r = [(0.7 * i as f64).sin(), (1.3 * i as f64).cos(), (2.1 * i as f64).sin()].map(|x| x * 1.6);
                let p: [f64; 3] = std::array::from_fn(|k| atoms[a][k] + r[k]);
                let mut d = WeightDerivatives::default();
                near.weight_derivatives(a, &p, true, &mut d);
                let w = near.share(a, &p, &mut Distances::default());
                if d.atoms.is_empty() || w < 1e-6 {
                    continue;
                }
                checked += 1;
                let n = d.first.len();
                let moved = |x: usize, h: f64| {
                    let mut atoms = atoms;
                    atoms[d.atoms[x / 3]][x % 3] += h;
                    let p = std::array::from_fn(|k| atoms[a][k] + r[k]);
                    (cells(&atoms), p)
                };
                let share = |cells: &Neighbours, p: &[f64; 3]| cells.share(a, p, &mut Distances::default());
                for x in 0..n {
                    let [(up, pu), (down, pd)] = [h, -h].map(|h| moved(x, h));
                    let (wu, wd) = (share(&up, &pu), share(&down, &pd));
                    let fd = (wu - wd) / (2.0 * h);
                    assert!((fd - w * d.first[x]).abs() < 1e-6, "point {i}, {x}: {fd} {}", w * d.first[x]);
                    let gradient = |cells: &Neighbours, p: &[f64; 3], w: f64| {
                        let mut e = WeightDerivatives::default();
                        cells.weight_derivatives(a, p, false, &mut e);
                        let of = |y: usize| e.atoms.iter().position(|&b| b == d.atoms[y / 3]).map(|b| 3 * b + y % 3);
                        (0..n).map(|y| of(y).map_or(0.0, |y| w * e.first[y])).collect::<Vec<_>>()
                    };
                    let (gu, gd) = (gradient(&up, &pu, wu), gradient(&down, &pd, wd));
                    for y in 0..n {
                        let (fd, v) = ((gu[y] - gd[y]) / (2.0 * h), w * d.second[x * n + y]);
                        assert!((fd - v).abs() < 1e-5 * (1.0 + v.abs()), "point {i}, ({x} {y}): {fd} {v}");
                    }
                }
                for k in 0..3 {
                    assert!((0..n / 3).map(|b| d.first[3 * b + k]).sum::<f64>().abs() < 1e-10);
                }
            }
            assert!(checked > 20, "{checked}");
        }
    }
}
