//! Derivatives of the weights of grid points with respect to the atoms' positions. The points of
//! an atom move with it, and the partition of space changes with all atoms near a point.
//!
//! A weight is a constant times P_a / Σ_b P_b with P_b = Π_c s(μ_bc), μ_bc = (r_b − r_c)/R_bc, or
//! ν = μ + a (1 − μ²) in its place for atoms of different size. With
//! L_b = ln P_b and Z = Σ P_b,
//!
//! (ln w)^x = L_a^x − Z^x/Z, (ln w)^xy = L_a^xy − Z^xy/Z + Z^x Z^y/Z²,
//! Z^x = Σ P_b L_b^x, Z^xy = Σ P_b (L_b^x L_b^y + L_b^xy).

use super::{A, Grid, Neighbours, boundary, distance, shifted};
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
    cells: Vec<Cell>,
}

/// ln P_b of a cell, over the coordinates of `WeightDerivatives::atoms`.
#[derive(Default)]
struct Cell {
    p: f64,
    first: Vec<f64>,
    second: Vec<f64>,
}

type M3 = [[f64; 3]; 3];

/// Unit vector along `v`, its length and the second derivatives of the length.
fn length(v: [f64; 3]) -> ([f64; 3], f64, M3) {
    let r = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let u = v.map(|x| x / r);
    let h = std::array::from_fn(|i| std::array::from_fn(|j| (if i == j { 1.0 } else { 0.0 } - u[i] * u[j]) / r));
    (u, r, h)
}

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
}

impl Neighbours {
    fn weight_derivatives(&self, a: usize, p: &[f64; 3], second: bool, out: &mut WeightDerivatives) {
        let WeightDerivatives { atoms, first, second: hess, cells } = out;
        atoms.clear();
        first.clear();
        hess.clear();
        cells.clear();
        let own = self.cell(a, p);
        if own == 0.0 || own == 1.0 {
            return;
        }
        // The cells that share the point, and the atoms at whose boundaries it is.
        let ra = distance(&self.atoms[a], p);
        let near = self.near[a].iter().take_while(|(rab, ..)| rab * (1.0 - self.edge) < 2.0 * ra);
        let shares: Vec<(usize, f64)> = std::iter::once((a, own))
            .chain(near.map(|&(_, b, _)| (b, self.cell(b, p))))
            .filter(|s| s.1 > 0.0)
            .collect();
        let boundaries: Vec<Vec<(usize, f64, f64)>> = shares.iter().map(|&(b, _)| self.boundaries(b, p)).collect();
        atoms.extend(shares.iter().map(|s| s.0));
        for &(c, ..) in boundaries.iter().flatten() {
            if !atoms.contains(&c) {
                atoms.push(c);
            }
        }
        let n = 3 * atoms.len();
        let at = |c: usize| 3 * atoms.iter().position(|&x| x == c).expect("listed above");
        for (&(b, pb), boundaries) in shares.iter().zip(&boundaries) {
            let mut cell = Cell { p: pb, first: vec![0.0; n], second: vec![0.0; if second { n * n } else { 0 }] };
            for &(c, mu, shift) in boundaries {
                self.add_boundary(p, [a, b, c], (mu, shift), [at(a), at(b), at(c)], n, &mut cell);
            }
            cells.push(cell);
        }
        let z: f64 = cells.iter().map(|c| c.p).sum();
        let zx: Vec<f64> = (0..n).map(|x| cells.iter().map(|c| c.p * c.first[x]).sum::<f64>() / z).collect();
        first.extend((0..n).map(|x| cells[0].first[x] - zx[x]));
        if second {
            for x in 0..n {
                for y in 0..n {
                    let xy = x * n + y;
                    let zxy: f64 =
                        cells.iter().map(|c| c.p * (c.first[x] * c.first[y] + c.second[xy])).sum::<f64>() / z;
                    hess.push(first[x] * first[y] + cells[0].second[xy] - zxy + zx[x] * zx[y]);
                }
            }
        }
    }

    /// The atoms c with −A < ν_bc < A at `p`, μ_bc and the shift of the boundary.
    fn boundaries(&self, b: usize, p: &[f64; 3]) -> Vec<(usize, f64, f64)> {
        let rb = distance(&self.atoms[b], p);
        (self.near[b].iter())
            .take_while(|(rbc, ..)| rbc * (1.0 - self.edge) < 2.0 * rb)
            .map(|&(rbc, c, shift)| (c, (rb - distance(&self.atoms[c], p)) / rbc, shift))
            .filter(|&(_, mu, shift)| shifted(mu, shift).abs() < A)
            .collect()
    }

    /// Adds the derivatives of ln s(ν_bc) at `p`, a point of atom a, to those of cell b; the three
    /// atoms' coordinates start at `at`.
    fn add_boundary(
        &self,
        p: &[f64; 3],
        [_, b, c]: [usize; 3],
        (mu, shift): (f64, f64),
        at: [usize; 3],
        n: usize,
        cell: &mut Cell,
    ) {
        let m = shifted(mu, shift) / A;
        let q = 1.0 - m * m;
        let s = boundary(m);
        // s′/s and (ln s)″.
        let g = -35.0 / 32.0 * q.powi(3) / A / s;
        let h = 105.0 / 16.0 * m * q * q / (A * A) / s - g * g;
        // From those by ν to those by μ.
        let slope = 1.0 - 2.0 * shift * mu;
        let (g, h) = (g * slope, h * slope * slope - 2.0 * shift * g);
        let (rb, rc) = (&self.atoms[b], &self.atoms[c]);
        let (ub, _, hb) = length(std::array::from_fn(|k| p[k] - rb[k]));
        let (uc, _, hc) = length(std::array::from_fn(|k| p[k] - rc[k]));
        let (v, r, hr) = length(std::array::from_fn(|k| rb[k] - rc[k]));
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
        let near = Neighbours::new(&[[0.0; 3], [0.0, 0.0, 2.6]]);
        for i in 0..20_000 {
            // Points of atom 0 beyond the middle: μ from 0.63 up to the edge at 0.64.
            let p = [0.0, 0.0, 1.3 * (1.0 + A - 1e-2 * 0.9988f64.powi(i))];
            let mut d = WeightDerivatives::default();
            near.weight_derivatives(0, &p, true, &mut d);
            let w = near.share(0, &p);
            assert!(w >= 0.0, "{w}");
            let of = |v: &[f64]| v.iter().all(|x| (w * x).is_finite() && (w * x).abs() < 1.0);
            assert!(of(&d.first) && of(&d.second), "{i}: {w:e} {:?}", d.first);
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
                let w = near.share(a, &p);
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
                for x in 0..n {
                    let [(up, pu), (down, pd)] = [h, -h].map(|h| moved(x, h));
                    let (wu, wd) = (up.share(a, &pu), down.share(a, &pd));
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
