//! The charges on the cavity that a potential induces: the integral equations of IEF-PCM (E. Cancès, B. Mennucci,
//! J. Tomasi, J. Chem. Phys. 107, 3032 (1997)) between Gaussian charges, as A. W. Lange and J. M. Herbert, J. Chem.
//! Phys. 133, 244111 (2010), write them.
//!
//! With S the Coulomb interaction of the points, A their areas, D the field of point j along its normal at point i, G = D A
//! and f = (ε − 1)/(ε + 1), a potential V induces the charges Q V with
//!
//! Q = −f [S − f/2π G S]⁻¹ [1 − G/2π] = S⁻¹ [−1 + (1 − f) (1 − f/2π G)⁻¹].
//!
//! The second form is what is computed: ε is only in f, and S, symmetric and positive, is solved with once for all ε.
//! Q itself is symmetric only for a surface of infinitely many points. The energy ½ Vᵀ Q V takes its symmetric part,
//! which therefore stands for Q everywhere: then J from the charges is the derivative of the energy.

use std::f64::consts::PI;
use std::sync::{Arc, Mutex};

use faer::linalg::solvers::{Llt, PartialPivLu, Solve};
use faer::{Mat, MatRef, Side};

use super::cavity::Cavity;
use super::orientation::Orientation;
use super::{Solvent, Speed};
use crate::integrals::lanes::{LANES, V, boys};
use crate::papers::{Paper, used};

/// Points per parallel work item.
const TASK: usize = 16;

/// 2/√π.
const TWO_OVER_ROOT_PI: f64 = std::f64::consts::FRAC_2_SQRT_PI;

/// The interaction of two Gaussian charges, g(r) = erf(ζ r)/r, and its derivatives as (1/r d/dr)ⁿ g for n up to `N` − 1,
/// at groups of points: ζ is that of both, ζ_i ζ_j / √(ζ_i² + ζ_j²). S is g, D_ij = −g₁ n_j·(r_i − r_j), and their
/// derivatives with respect to the points up to second order need g₂ and g₃.
#[inline(always)]
pub fn radial<const N: usize>(zeta: V<f64>, r2: V<f64>) -> [V<f64>; N] {
    let z2 = zeta * zeta;
    let mut f = [V::default(); 13];
    boys(N - 1, <f64 as crate::integrals::lanes::Real>::table(N - 1), z2 * r2, 1.0, &mut f);
    let mut scale = zeta * V::splat(TWO_OVER_ROOT_PI);
    std::array::from_fn(|n| {
        let g = f[n] * scale;
        scale = scale * z2 * V::splat(-2.0);
        g
    })
}

/// The points of a cavity in groups of lanes, the last one filled with points without area.
struct Groups {
    x: [Vec<V<f64>>; 3],
    normal: [Vec<V<f64>>; 3],
    zeta2: Vec<V<f64>>,
}

impl Groups {
    fn of(c: &Cavity) -> Groups {
        let n = c.len().div_ceil(LANES);
        // (Far away.)
        let group = |of: &dyn Fn(usize) -> f64, none: f64| -> Vec<V<f64>> {
            (0..n).map(|g| V::from_fn(|l| if g * LANES + l < c.len() { of(g * LANES + l) } else { none })).collect()
        };
        Groups {
            x: std::array::from_fn(|k| group(&|i| c.points[i][k], 1e10)),
            normal: std::array::from_fn(|k| group(&|i| c.normals[i][k], 0.0)),
            zeta2: group(&|i| c.zeta[i] * c.zeta[i], 1.0),
        }
    }

    /// Between point `i` and the points of group `g`: S, or the normal derivatives D_ig (`true`: D_gi) without the areas.
    /// What a point does to itself is not right here.
    #[inline(always)]
    fn between(&self, c: &Cavity, i: usize, g: usize, what: What) -> V<f64> {
        let x: [V<f64>; 3] = std::array::from_fn(|k| V::splat(c.points[i][k]) - self.x[k][g]);
        let r2 = x[2].fma(x[2], x[1].fma(x[1], x[0] * x[0]));
        let zi2 = c.zeta[i] * c.zeta[i];
        let zeta: V<f64> = V::from_fn(|l| {
            let zj2 = self.zeta2[g].0[l];
            (zi2 * zj2 / (zi2 + zj2)).sqrt()
        });
        match what {
            What::Coulomb => radial::<1>(zeta, r2)[0],
            What::Normal => {
                let [_, g1] = radial::<2>(zeta, r2);
                let along = |n: [V<f64>; 3]| n[2].fma(x[2], n[1].fma(x[1], n[0] * x[0]));
                g1 * along(std::array::from_fn(|k| self.normal[k][g])) * V::splat(-1.0)
            }
            What::Transposed => {
                let [_, g1] = radial::<2>(zeta, r2);
                // (r_j − r_i = −x.)
                let along = |n: [V<f64>; 3]| n[2].fma(x[2], n[1].fma(x[1], n[0] * x[0]));
                g1 * along(std::array::from_fn(|k| V::splat(c.normals[i][k])))
            }
        }
    }
}

/// S, G = D A or Gᵀ = A Dᵀ.
#[derive(Clone, Copy, PartialEq)]
enum What {
    Coulomb,
    Normal,
    Transposed,
}

/// What a point does to itself: S_ii and G_ii.
fn own(c: &Cavity, i: usize, what: What) -> f64 {
    let s = c.zeta[i] * (2.0 / PI).sqrt();
    match what {
        What::Coulomb => s / c.outside[i],
        What::Normal | What::Transposed => -s / (2.0 * c.radii[c.atoms[i]]) * c.area(i),
    }
}

/// S or G as a whole.
fn matrix(c: &Cavity, what: What) -> Mat<f64> {
    let (n, groups) = (c.len(), Groups::of(c));
    let mut m = Mat::zeros(n, n);
    let columns = crate::par::DisjointMat::new(&mut m);
    // Column j of G: its area times the derivative along its normal, seen from every point i.
    let what_of_column = if what == What::Normal { What::Transposed } else { what };
    crate::par::for_each(n.div_ceil(TASK), |t| {
        for j in t * TASK..((t + 1) * TASK).min(n) {
            // SAFETY: every column belongs to one item.
            let column = unsafe { columns.col(j) };
            for (g, out) in column.chunks_mut(LANES).enumerate() {
                let v = groups.between(c, j, g, what_of_column);
                out.iter_mut().zip(&v.0).for_each(|(o, v)| *o = *v);
            }
            if what == What::Normal {
                column.iter_mut().for_each(|x| *x *= c.area(j));
            }
            column[j] = own(c, j, what);
        }
    });
    m
}

/// S.
pub fn coulomb(c: &Cavity) -> Mat<f64> {
    matrix(c, What::Coulomb)
}

/// G = D A.
pub fn normal(c: &Cavity) -> Mat<f64> {
    matrix(c, What::Normal)
}

/// S x, G x or Gᵀ x for the columns of `x`, without keeping the matrix.
fn product(c: &Cavity, groups: &Groups, what: What, x: MatRef<f64>) -> Mat<f64> {
    let (n, vectors) = (c.len(), x.ncols());
    // [group][vector].
    let lanes: Vec<V<f64>> = (0..groups.zeta2.len() * vectors)
        .map(|at| {
            let (g, k) = (at / vectors, at % vectors);
            V::from_fn(|l| {
                let j = g * LANES + l;
                if j >= n {
                    return 0.0;
                }
                x[(j, k)] * if what == What::Normal { c.area(j) } else { 1.0 }
            })
        })
        .collect();
    let rows = crate::par::map(n.div_ceil(TASK), |t| {
        let mut out = Vec::with_capacity(TASK * vectors);
        let mut sums = vec![V::<f64>::default(); vectors];
        for i in t * TASK..((t + 1) * TASK).min(n) {
            sums.fill(V::default());
            for (g, x) in lanes.chunks_exact(vectors).enumerate() {
                let mut m = groups.between(c, i, g, what);
                if g == i / LANES {
                    m.0[i % LANES] = 0.0;
                }
                for (s, x) in sums.iter_mut().zip(x) {
                    *s = m.fma(*x, *s);
                }
            }
            let area = if what == What::Transposed { c.area(i) } else { 1.0 };
            let own = own(c, i, what);
            out.extend(sums.iter().enumerate().map(|(k, s)| area * s.0.iter().sum::<f64>() + own * x[(i, k)]));
        }
        out
    });
    let rows = rows.concat();
    Mat::from_fn(n, vectors, |i, k| rows[i * vectors + k])
}

/// (ε − 1)/(ε + 1).
fn f(epsilon: f64) -> f64 {
    (epsilon - 1.0) / (epsilon + 1.0)
}

/// The factors of a matrix, once they are needed.
type Factors = Mutex<Option<Arc<PartialPivLu<f64>>>>;

/// What solves with S and 1 − f/2π G.
enum Solver {
    /// Their factors.
    Dense { s: Llt<f64>, one: [Factors; 2] },
    /// Iterations, which make the matrices anew for every product, down to this residual relative to the right-hand side.
    Iterative { groups: Groups, atoms: Vec<(std::ops::Range<usize>, Llt<f64>)>, residual: f64 },
}

/// The equations of a cavity in a solvent.
pub struct Surface {
    epsilon: [f64; 2],
    solver: Solver,
}

/// The parts of Q v for potentials v (see the top of this file). The derivative of ½ vᵀ Q v with the geometry of the
/// surface follows from them: with c = f/2π,
/// ½ vᵀ Q^x v = −½ uᵀ S^x (−u + (1 − f) t) + ½ (1 − f) c zᵀ G^x w.
pub struct Solved {
    /// S⁻¹ v.
    pub u: Mat<f64>,
    /// (1 − c G)⁻¹ v.
    pub w: Mat<f64>,
    /// S⁻¹ w.
    pub t: Mat<f64>,
    /// (1 − c Gᵀ)⁻¹ u.
    pub z: Mat<f64>,
    /// 1 − f.
    pub rest: f64,
}

impl Solved {
    /// Q v, Q symmetric.
    pub fn charges(&self) -> Mat<f64> {
        let half = 0.5 * self.rest;
        Mat::from_fn(self.u.nrows(), self.u.ncols(), |i, k| half * (self.t[(i, k)] + self.z[(i, k)]) - self.u[(i, k)])
    }
}

impl Surface {
    /// With the factors of the matrices.
    pub fn dense(c: &Cavity, solvent: &Solvent) -> Surface {
        used(&[Paper::Cances1997, Paper::LangeHerbert2010]);
        let s = coulomb(c).llt(Side::Lower).expect("the interaction of the surface's charges is positive");
        Surface::of(solvent, Solver::Dense { s, one: Default::default() })
    }

    /// By iterations.
    pub fn iterative(c: &Cavity, solvent: &Solvent, residual: f64) -> Surface {
        used(&[Paper::Cances1997, Paper::LangeHerbert2010, Paper::HestenesStiefel1952, Paper::SaadSchultz1986]);
        let ranges: Vec<_> = c.ranges().into_iter().filter(|r| !r.is_empty()).collect();
        let atoms = crate::par::map(ranges.len(), |a| {
            let s = coulomb(&c.part(ranges[a].clone()));
            (ranges[a].clone(), s.llt(Side::Lower).expect("positive"))
        });
        Surface::of(solvent, Solver::Iterative { groups: Groups::of(c), atoms, residual })
    }

    fn of(solvent: &Solvent, solver: Solver) -> Surface {
        Surface { epsilon: [Speed::Static, Speed::Optical].map(|s| solvent.dielectric(s)), solver }
    }

    /// The factors of 1 − f/2π G, made on first use.
    fn factors(&self, c: &Cavity, one: &[Factors; 2], speed: Speed) -> Arc<PartialPivLu<f64>> {
        let couple = self.f(speed) / (2.0 * PI);
        let make = || {
            let mut g = normal(c);
            for j in 0..c.len() {
                g.col_as_slice_mut(j).iter_mut().for_each(|x| *x *= -couple);
                g[(j, j)] += 1.0;
            }
            Arc::new(g.partial_piv_lu())
        };
        one[speed as usize].lock().expect("no panic while held").get_or_insert_with(make).clone()
    }

    /// Makes the factors of the equations of `speed`, which else the first potential does.
    pub fn prepare(&self, c: &Cavity, speed: Speed) {
        if let Solver::Dense { one, .. } = &self.solver {
            self.factors(c, one, speed);
        }
    }

    /// Gives up the factors of the equations of `speed`, which are made again when they are needed.
    pub fn forget(&self, speed: Speed) {
        if let Solver::Dense { one, .. } = &self.solver {
            *one[speed as usize].lock().expect("no panic while held") = None;
        }
    }

    fn f(&self, speed: Speed) -> f64 {
        f(self.epsilon[speed as usize])
    }

    /// S⁻¹ x.
    fn over_coulomb(&self, c: &Cavity, x: &Mat<f64>) -> Mat<f64> {
        match &self.solver {
            Solver::Dense { s, .. } => s.solve(x),
            Solver::Iterative { groups, atoms, residual } => conjugate_gradients(c, groups, atoms, *residual, x),
        }
    }

    /// (1 − f/2π G)⁻¹ x, or with `transposed` (1 − f/2π Gᵀ)⁻¹ x.
    fn over_normal(&self, c: &Cavity, x: &Mat<f64>, speed: Speed, transposed: bool) -> Mat<f64> {
        match &self.solver {
            Solver::Dense { one, .. } => {
                let one = self.factors(c, one, speed);
                if transposed { one.solve_transpose(x) } else { one.solve(x) }
            }
            Solver::Iterative { groups, residual, .. } => {
                let couple = self.f(speed) / (2.0 * PI);
                let what = if transposed { What::Transposed } else { What::Normal };
                let apply = |x: MatRef<f64>| x - product(c, groups, what, x) * faer::Scale(couple);
                minimal_residuals(&apply, *residual, x)
            }
        }
    }

    /// Everything about the charges the potentials `v` (columns) induce in the solvent, as fast as `speed`.
    pub fn solve(&self, c: &Cavity, v: &Mat<f64>, speed: Speed) -> Solved {
        let (u, w) = (self.over_coulomb(c, v), self.over_normal(c, v, speed, false));
        let (t, z) = (self.over_coulomb(c, &w), self.over_normal(c, &u, speed, true));
        Solved { u, w, t, z, rest: 1.0 - self.f(speed) }
    }

    /// How `solved` (static, for one potential) changes with the coordinates `range`, from the change of the matrices and
    /// that of the potential (coordinates × points).
    pub fn changed(
        &self,
        c: &Cavity,
        moved: &Moved,
        potential: &Mat<f64>,
        range: std::ops::Range<usize>,
        rest: f64,
    ) -> Solved {
        let couple = (1.0 - rest) / (2.0 * PI);
        let of = |m: &Mat<f64>| m.subrows(range.start, range.len()).transpose().to_owned();
        let u = self.over_coulomb(c, &(of(potential) - of(&moved.su)));
        let w = self.over_normal(c, &(of(potential) + of(&moved.gw) * faer::Scale(couple)), Speed::Static, false);
        let t = self.over_coulomb(c, &(&w - of(&moved.st)));
        let z = self.over_normal(c, &(&u + of(&moved.gz) * faer::Scale(couple)), Speed::Static, true);
        Solved { u, w, t, z, rest }
    }
}

/// Iterations at most: far more than ever needed.
const MOST: usize = 500;

fn dots(a: &Mat<f64>, b: &Mat<f64>) -> Vec<f64> {
    (0..a.ncols()).map(|k| a.col(k).transpose() * b.col(k)).collect()
}

/// S⁻¹ b for all columns, by conjugate gradients on the equations scaled by S within every atom.
fn conjugate_gradients(
    c: &Cavity,
    groups: &Groups,
    atoms: &[(std::ops::Range<usize>, Llt<f64>)],
    residual: f64,
    b: &Mat<f64>,
) -> Mat<f64> {
    let scaled = |r: &Mat<f64>| {
        let mut z = r.clone();
        for (range, s) in atoms {
            let part = s.solve(r.subrows(range.start, range.len()));
            z.subrows_mut(range.start, range.len()).copy_from(&part);
        }
        z
    };
    let mut x = Mat::<f64>::zeros(b.nrows(), b.ncols());
    let mut r = b.clone();
    let mut z = scaled(&r);
    let mut p = z.clone();
    let mut rz = dots(&r, &z);
    let whole: Vec<f64> = rz.clone();
    for _ in 0..MOST {
        // (In the norm of the energy: it is stationary in the charges.)
        let open = |k: usize| whole[k] > 0.0 && rz[k] > residual * residual * whole[k];
        if !(0..b.ncols()).any(open) {
            return x;
        }
        let sp = product(c, groups, What::Coulomb, p.as_ref());
        let psp = dots(&p, &sp);
        let step: Vec<f64> = (0..b.ncols()).map(|k| if open(k) { rz[k] / psp[k] } else { 0.0 }).collect();
        for k in 0..b.ncols() {
            for i in 0..b.nrows() {
                x[(i, k)] += step[k] * p[(i, k)];
                r[(i, k)] -= step[k] * sp[(i, k)];
            }
        }
        z = scaled(&r);
        let new = dots(&r, &z);
        for k in 0..b.ncols() {
            let turn = if rz[k] > 0.0 { new[k] / rz[k] } else { 0.0 };
            for i in 0..b.nrows() {
                p[(i, k)] = z[(i, k)] + turn * p[(i, k)];
            }
        }
        rz = new;
    }
    crate::output::events::warning("the charges on the surface of the cavity are not fully converged");
    x
}

/// The solution of `apply`(x) = b for all columns, by GMRES (Y. Saad, M. H. Schultz, SIAM J. Sci. Stat. Comput. 7, 856
/// (1986)), without restarts: a handful of iterations do, as the operator is close to 1.
fn minimal_residuals(apply: &dyn Fn(MatRef<f64>) -> Mat<f64>, residual: f64, b: &Mat<f64>) -> Mat<f64> {
    let (n, vectors) = (b.nrows(), b.ncols());
    let norms: Vec<f64> = dots(b, b).iter().map(|x| x.sqrt()).collect();
    let unit = |k: usize| if norms[k] > 0.0 { 1.0 / norms[k] } else { 0.0 };
    // Per iteration the next vector of every column's space; per column its triangular factor, rotations and residual.
    let mut space = vec![Mat::from_fn(n, vectors, |i, k| b[(i, k)] * unit(k))];
    let mut upper: Vec<Vec<Vec<f64>>> = vec![Vec::new(); vectors];
    let mut turns: Vec<Vec<(f64, f64)>> = vec![Vec::new(); vectors];
    let mut right: Vec<Vec<f64>> = norms.iter().map(|&x| vec![x]).collect();
    for m in 0..MOST.min(n) {
        if (0..vectors).all(|k| right[k][m].abs() <= residual * norms[k]) {
            break;
        }
        let mut next = apply(space[m].as_ref());
        let mut h: Vec<Vec<f64>> = vec![Vec::new(); vectors];
        // Twice, to keep the vectors orthogonal.
        for round in 0..2 {
            for (j, v) in space.iter().enumerate() {
                for (k, x) in dots(v, &next).into_iter().enumerate() {
                    for i in 0..n {
                        next[(i, k)] -= x * v[(i, k)];
                    }
                    if round == 0 { h[k].push(x) } else { h[k][j] += x }
                }
            }
        }
        for (k, length) in dots(&next, &next).into_iter().map(f64::sqrt).enumerate() {
            let mut column = std::mem::take(&mut h[k]);
            let scale = if length > 0.0 { 1.0 / length } else { 0.0 };
            next.col_mut(k).iter_mut().for_each(|x| *x *= scale);
            for (j, &(c, s)) in turns[k].iter().enumerate() {
                (column[j], column[j + 1]) = (c * column[j] + s * column[j + 1], c * column[j + 1] - s * column[j]);
            }
            let r = column[m].hypot(length);
            let (c, s) = if r > 0.0 { (column[m] / r, length / r) } else { (1.0, 0.0) };
            column[m] = r;
            turns[k].push((c, s));
            upper[k].push(column);
            let last = right[k][m];
            right[k][m] = c * last;
            right[k].push(-s * last);
        }
        space.push(next);
    }
    let mut x = Mat::zeros(n, vectors);
    for k in 0..vectors {
        let m = upper[k].len();
        let mut y = right[k][..m].to_vec();
        for j in (0..m).rev() {
            let tail: f64 = (j + 1..m).map(|i| upper[k][i][j] * y[i]).sum();
            y[j] = if upper[k][j][j] != 0.0 { (y[j] - tail) / upper[k][j][j] } else { 0.0 };
        }
        for (v, y) in space.iter().zip(&y) {
            for i in 0..n {
                x[(i, k)] += y * v[(i, k)];
            }
        }
    }
    x
}

/// The derivatives (atoms × directions) of Σ_k a_kᵀ S b_k + z_kᵀ G w_k with fixed vectors, the columns of `a`, `b`, `z` and
/// `w`: column k counts in sum number `of`[k] of `sums`. The grids on the spheres are at rest. The matrices are made on the way.
pub fn derivatives(
    c: &Cavity,
    [a, b]: [&Mat<f64>; 2],
    [z, w]: [&Mat<f64>; 2],
    of: &[usize],
    sums: usize,
) -> Vec<Vec<[f64; 3]>> {
    let (n, vectors, atoms) = (c.len(), a.ncols(), c.centers.len());
    let groups = Groups::of(c);
    /// a, b, z and w times the area, of a group of points.
    type Values = [V<f64>; 4];
    // [group of points][vector].
    let lanes: Vec<Values> = (0..groups.zeta2.len() * vectors)
        .map(|at| {
            let (g, k) = (at / vectors, at % vectors);
            let of = |x: &dyn Fn(usize) -> f64| V::from_fn(|l| if g * LANES + l < n { x(g * LANES + l) } else { 0.0 });
            [of(&|j| a[(j, k)]), of(&|j| b[(j, k)]), of(&|j| z[(j, k)]), of(&|j| c.area(j) * w[(j, k)])]
        })
        .collect();
    let zero = || vec![vec![[0.0; 3]; atoms]; sums];
    crate::par::accumulate(
        n.div_ceil(TASK),
        zero,
        |out, t| {
            // Per vector: the force on the point along x, and what multiplies its own normal and the derivative of its area.
            let mut sums = vec![([V::<f64>::default(); 3], [V::<f64>::default(); 2]); vectors];
            for i in t * TASK..((t + 1) * TASK).min(n) {
                sums.fill(Default::default());
                let own: Vec<Values> = lanes[i / LANES * vectors..][..vectors]
                    .iter()
                    .map(|v| v.map(|v| V::splat(v.0[i % LANES])))
                    .collect();
                let normal = c.normals[i].map(V::splat);
                let zi2 = c.zeta[i] * c.zeta[i];
                for (g, others) in lanes.chunks_exact(vectors).enumerate() {
                    let x: [V<f64>; 3] = std::array::from_fn(|k| V::splat(c.points[i][k]) - groups.x[k][g]);
                    let along = |n: &[V<f64>; 3]| n[2].fma(x[2], n[1].fma(x[1], n[0] * x[0]));
                    let zeta: V<f64> = V::from_fn(|l| {
                        let zj2 = groups.zeta2[g].0[l];
                        (zi2 * zj2 / (zi2 + zj2)).sqrt()
                    });
                    let [_, mut g1, mut g2] = radial::<3>(zeta, along(&x));
                    if g == i / LANES {
                        // What a point does to itself does not change as it moves.
                        g1.0[i % LANES] = 0.0;
                        g2.0[i % LANES] = 0.0;
                    }
                    let theirs: [V<f64>; 3] = std::array::from_fn(|k| groups.normal[k][g]);
                    let (from_own, from_theirs) = (along(&normal), along(&theirs));
                    for ((sum, [ai, bi, zi, wi]), [aj, bj, zj, wj]) in sums.iter_mut().zip(&own).zip(others) {
                        // S_ij, −z_i g₁ n_j·x w_j A_j and z_j g₁ n_i·x w_i A_i.
                        let s = ai.fma(*bj, *aj * *bi);
                        let (out, back) = (*zi * *wj, *zj * *wi);
                        let radial = g1.fma(s, g2 * (back * from_own - out * from_theirs));
                        let (force, [turn, area]) = sum;
                        for k in 0..3 {
                            force[k] = radial.fma(x[k], force[k] - g1 * out * theirs[k]);
                        }
                        *turn = g1.fma(back, *turn);
                        *area = (g1 * from_own).fma(*zj, *area);
                    }
                }
                let outside = c.outside_derivatives(i);
                for (k, (force, [turn, area])) in sums.iter().enumerate() {
                    let sum = |v: &V<f64>| v.0.iter().sum::<f64>();
                    let out = &mut out[of[k]];
                    for axis in 0..3 {
                        out[c.atoms[i]][axis] += sum(&force[axis]) + sum(turn) * c.normals[i][axis];
                    }
                    // The areas are in G and in what a point does to itself in S.
                    let of_s = -a[(i, k)] * b[(i, k)] * c.zeta[i] * (2.0 / PI).sqrt() / (c.outside[i] * c.outside[i]);
                    let own = -c.zeta[i] / ((2.0 * PI).sqrt() * c.radii[c.atoms[i]]) * z[(i, k)];
                    let of_g = c.whole[i] * w[(i, k)] * (sum(area) + own);
                    for (atom, d) in &outside {
                        (0..3).for_each(|axis| out[*atom][axis] += (of_s + of_g) * d[axis]);
                    }
                }
            }
        },
        |a, b| {
            for (a, b) in a.iter_mut().zip(&b) {
                crate::par::add_into(a.as_flattened_mut(), b.as_flattened());
            }
        },
    )
}

/// How S and G change with the positions of the atoms, next to the vectors of a [`Solved`] of one potential v
/// (coordinates × points), and what stays of ½ vᵀ Q v's second derivatives when these vectors do not change. As
/// [`moved`] makes them the grids on the spheres are at rest; [`Moved::turn`] adds that they follow.
pub struct Moved {
    /// S^x u, S^x t, G^x w and (G^x)ᵀ z.
    pub su: Mat<f64>,
    pub st: Mat<f64>,
    pub gw: Mat<f64>,
    pub gz: Mat<f64>,
    /// ½ uᵀ S^xy (u − (1 − f) t) + ½ (1 − f) c zᵀ G^xy w.
    pub fixed: Mat<f64>,
}

impl Moved {
    /// The same with grids that turn with the molecule. S and G, and the vectors of `solved`, do not change when spheres
    /// and grids turn together.
    pub fn turn(&mut self, solved: &Solved, turned: &Orientation) {
        // The first derivatives that `fixed` belongs to.
        let scale = solved.rest * (1.0 - solved.rest) / (4.0 * PI);
        let half = (&solved.u - &solved.t * faer::Scale(solved.rest)) * faer::Scale(0.5);
        let first = &self.su * half + &self.gw * &solved.z * faer::Scale(scale);
        let first: Vec<[f64; 3]> = first.col_as_slice(0).chunks(3).map(|g| [g[0], g[1], g[2]]).collect();
        turned.turn_second(&first, &mut self.fixed);
        for rows in [&mut self.su, &mut self.st, &mut self.gw, &mut self.gz] {
            turned.turn_rows(rows);
        }
    }
}

/// The points in groups of lanes that all are on one sphere, the rest of the last group of a sphere filled up with points
/// far away without charge.
struct BySphere {
    x: Vec<[V<f64>; 3]>,
    normal: Vec<[V<f64>; 3]>,
    zeta2: Vec<V<f64>>,
    /// Of a group: its atom and its points.
    atom: Vec<usize>,
    points: Vec<std::ops::Range<usize>>,
    /// Of a point: its group and lane.
    place: Vec<(usize, usize)>,
}

impl BySphere {
    fn of(c: &Cavity) -> BySphere {
        let cut = |r: std::ops::Range<usize>| {
            r.clone().step_by(LANES).map(move |a| a..(a + LANES).min(r.end)).collect::<Vec<_>>()
        };
        let points: Vec<_> = c.ranges().into_iter().flat_map(cut).collect();
        let lanes = |r: &std::ops::Range<usize>, of: &dyn Fn(usize) -> f64, none: f64| {
            V::from_fn(|l| if r.start + l < r.end { of(r.start + l) } else { none })
        };
        BySphere {
            x: points.iter().map(|r| std::array::from_fn(|k| lanes(r, &|i| c.points[i][k], 1e10))).collect(),
            normal: points.iter().map(|r| std::array::from_fn(|k| lanes(r, &|i| c.normals[i][k], 0.0))).collect(),
            zeta2: points.iter().map(|r| lanes(r, &|i| c.zeta[i] * c.zeta[i], 1.0)).collect(),
            atom: points.iter().map(|r| c.atoms[r.start]).collect(),
            place: points.iter().enumerate().flat_map(|(g, r)| (0..r.len()).map(move |l| (g, l))).collect(),
            points,
        }
    }

    fn lanes(&self, x: impl Fn(usize) -> f64) -> Vec<V<f64>> {
        let of = |r: &std::ops::Range<usize>| V::from_fn(|l| if r.start + l < r.end { x(r.start + l) } else { 0.0 });
        self.points.iter().map(of).collect()
    }
}

/// Adds a block (directions of atom `a` × directions of atom `b`) to a matrix over the coordinates.
pub(super) fn add_block(m: &mut Mat<f64>, a: usize, b: usize, x: impl Fn(usize, usize) -> f64) {
    for k in 0..3 {
        for l in 0..3 {
            m[(3 * a + k, 3 * b + l)] += x(k, l);
        }
    }
}

/// Where the second derivative along k and l is among xx, xy, xz, yy, yz and zz.
const PAIR: [[usize; 3]; 3] = [[0, 1, 2], [1, 3, 4], [2, 4, 5]];

/// See [`Moved`], in one pass over the pairs of points.
pub fn moved(c: &Cavity, solved: &Solved) -> Moved {
    let (n, atoms) = (c.len(), c.centers.len());
    let nx = 3 * atoms;
    let groups = BySphere::of(c);
    let column = |m: &Mat<f64>, i: usize| m[(i, 0)];
    let (u, t, z, w) = (&solved.u, &solved.t, &solved.z, &solved.w);
    let half = |i: usize| 0.5 * (column(u, i) - solved.rest * column(t, i));
    let scale = solved.rest * (1.0 - solved.rest) / (4.0 * PI);
    let outside: Vec<Vec<(usize, [f64; 3])>> = crate::par::map(n, |i| c.outside_derivatives(i));
    let of_u = groups.lanes(|j| column(u, j));
    let of_t = groups.lanes(|j| column(t, j));
    let of_half = groups.lanes(half);
    let of_z = groups.lanes(|j| column(z, j));
    let of_w = groups.lanes(|j| c.area(j) * column(w, j));
    // w times the derivative of the area, by the atoms it depends on.
    let of_area: Vec<Vec<(usize, [V<f64>; 3])>> = (groups.points.iter())
        .map(|r| {
            let mut out: Vec<(usize, [V<f64>; 3])> = Vec::new();
            for (lane, j) in r.clone().enumerate() {
                for (atom, d) in &outside[j] {
                    let at = out.iter().position(|o| o.0 == *atom).unwrap_or_else(|| {
                        out.push((*atom, Default::default()));
                        out.len() - 1
                    });
                    (0..3).for_each(|k| out[at].1[k].0[lane] += c.whole[j] * column(w, j) * d[k]);
                }
            }
            out
        })
        .collect();
    let mut out: [Mat<f64>; 4] = std::array::from_fn(|_| Mat::zeros(nx, n));
    let columns = out.each_mut().map(crate::par::DisjointMat::new);
    /// Per atom of the other points: S^x u, S^x t, G^x w and (G^x)ᵀ z (without the own area), then G^x w from the areas.
    type Sums = [[V<f64>; 3]; 5];
    let fixed = crate::par::accumulate(
        n.div_ceil(TASK),
        || Mat::<f64>::zeros(nx, nx),
        |fixed, task| {
            let mut sums: Vec<Sums> = vec![Default::default(); atoms];
            let mut second = vec![[V::<f64>::default(); 6]; atoms];
            for i in task * TASK..((task + 1) * TASK).min(n) {
                sums.fill(Default::default());
                second.fill(Default::default());
                let own = c.atoms[i];
                let normal = c.normals[i].map(V::splat);
                let zi2 = c.zeta[i] * c.zeta[i];
                // zᵀ G^xy w and uᵀ S^xy ½(u − (1 − f) t) have these at i.
                let (ui, zi) = (V::splat(column(u, i)), V::splat(scale * column(z, i)));
                // (Dᵀ z)_i.
                let mut flux = V::<f64>::default();
                for g in 0..groups.atom.len() {
                    let x: [V<f64>; 3] = std::array::from_fn(|k| V::splat(c.points[i][k]) - groups.x[g][k]);
                    let along = |n: &[V<f64>; 3]| n[2].fma(x[2], n[1].fma(x[1], n[0] * x[0]));
                    let zeta: V<f64> = V::from_fn(|l| {
                        let zj2 = groups.zeta2[g].0[l];
                        (zi2 * zj2 / (zi2 + zj2)).sqrt()
                    });
                    let [_, mut g1, mut g2, mut g3] = radial::<4>(zeta, along(&x));
                    if groups.place[i].0 == g {
                        // What a point does to itself does not change as it moves.
                        let lane = groups.place[i].1;
                        (g1.0[lane], g2.0[lane], g3.0[lane]) = (0.0, 0.0, 0.0);
                    }
                    let theirs = &groups.normal[g];
                    let (from_own, from_theirs) = (along(&normal), along(theirs));
                    let (own_1, own_2) = (g1 * from_own, g2 * from_own);
                    let minus = V::splat(-1.0);
                    let theirs_2 = g2 * from_theirs * minus;
                    let sum = &mut sums[groups.atom[g]];
                    let (uj, tj, zj, wj) = (of_u[g], of_t[g], of_z[g], of_w[g]);
                    let (su, st) = (g1 * uj, g1 * tj);
                    for k in 0..3 {
                        sum[0][k] = su.fma(x[k], sum[0][k]);
                        sum[1][k] = st.fma(x[k], sum[1][k]);
                        // G_ij = −g₁ n_j·x A_j; D_ji = g₁ n_i·x.
                        sum[2][k] = (theirs_2.fma(x[k], g1 * theirs[k] * minus)).fma(wj, sum[2][k]);
                        sum[3][k] = (own_2.fma(x[k], g1 * normal[k])).fma(zj, sum[3][k]);
                    }
                    flux = own_1.fma(zj, flux);
                    let of_area_i = g1 * from_theirs * minus;
                    for (atom, d) in &of_area[g] {
                        for k in 0..3 {
                            sums[*atom][4][k] = of_area_i.fma(d[k], sums[*atom][4][k]);
                        }
                    }
                    // Second derivatives with respect to x.
                    let s = ui * of_half[g];
                    let q = zi * wj;
                    let across = s.fma(g1, q * theirs_2);
                    let along = s.fma(g2, q * g3 * from_theirs * minus);
                    let turned = q * g2 * minus;
                    let second = &mut second[groups.atom[g]];
                    let mut at = 0;
                    for k in 0..3 {
                        for l in k..3 {
                            let mut v = (along * x[k]).fma(x[l], turned * (x[k] * theirs[l] + x[l] * theirs[k]));
                            if k == l {
                                v += across;
                            }
                            second[at] += v;
                            at += 1;
                        }
                    }
                }
                let sum = |v: &V<f64>| v.0.iter().sum::<f64>();
                let flux = sum(&flux) - c.zeta[i] / ((2.0 * PI).sqrt() * c.radii[own]) * column(z, i);
                // SAFETY: every point writes its own columns.
                let out = columns.each_ref().map(|m| unsafe { m.col(i) });
                // The part of (G^x)ᵀ z without that of the area, over the area.
                let mut plain = vec![0.0; nx];
                for (atom, s) in sums.iter().enumerate() {
                    for k in 0..3 {
                        let v: [f64; 5] = std::array::from_fn(|m| sum(&s[m][k]));
                        for m in 0..3 {
                            out[m][3 * atom + k] -= v[m];
                            out[m][3 * own + k] += v[m];
                        }
                        out[2][3 * atom + k] += v[4];
                        plain[3 * atom + k] -= v[3];
                        plain[3 * own + k] += v[3];
                    }
                }
                out[3].iter_mut().zip(&plain).for_each(|(o, p)| *o = c.area(i) * p);
                let (o, zeta) = (c.outside[i], c.zeta[i] * (2.0 / PI).sqrt());
                let of_own = -zeta / (2.0 * c.radii[own]) * c.whole[i] * column(w, i);
                for (atom, d) in &outside[i] {
                    for k in 0..3 {
                        let (x, d) = (3 * atom + k, d[k]);
                        out[0][x] -= zeta / (o * o) * d * column(u, i);
                        out[1][x] -= zeta / (o * o) * d * column(t, i);
                        out[2][x] += of_own * d;
                        out[3][x] += c.whole[i] * d * flux;
                    }
                }
                for (atom, s) in second.iter().enumerate().filter(|(a, _)| *a != own) {
                    let s = s.each_ref().map(sum);
                    for (a, b, sign) in [(own, own, 1.0), (atom, atom, 1.0), (own, atom, -1.0), (atom, own, -1.0)] {
                        add_block(fixed, a, b, |k, l| sign * s[PAIR[k][l]]);
                    }
                }
                // What the areas do: S_ii has 1/o, column i of G has o.
                let of_s = column(u, i) * half(i) * zeta / (o * o);
                let of_g = scale * c.whole[i] * column(w, i);
                for (a, da) in &outside[i] {
                    for (b, db) in &outside[i] {
                        add_block(fixed, *a, *b, |k, l| 2.0 * of_s / o * da[k] * db[l]);
                    }
                    for x in 0..nx {
                        for k in 0..3 {
                            fixed[(x, 3 * a + k)] += of_g * plain[x] * da[k];
                            fixed[(3 * a + k, x)] += of_g * plain[x] * da[k];
                        }
                    }
                }
                for (a, b, d) in c.outside_second_derivatives(i) {
                    add_block(fixed, a, b, |k, l| (of_g * flux - of_s) * d[k][l]);
                }
            }
        },
        |a, b| *a += b,
    );
    let [su, st, gw, gz] = out;
    Moved { su, st, gw, gz, fixed }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solvent(epsilon: f64) -> Solvent {
        Solvent { epsilon, ..*crate::solvent::named("water").unwrap() }
    }

    fn lumps() -> Cavity {
        let centers = [[0.0; 3], [2.1, 0.4, 0.1], [-1.3, 1.9, 0.7], [6.0, 0.0, 0.5]];
        Cavity::new(&centers, &[2.87, 2.27, 2.5, 3.1], 110, &Orientation::fixed(&centers))
    }

    /// Potentials of charges `q` at `at`.
    fn potential(c: &Cavity, charges: &[(f64, [f64; 3])]) -> Mat<f64> {
        Mat::from_fn(c.len(), 1, |i, _| {
            let r = |at: &[f64; 3]| (0..3).map(|k| (at[k] - c.points[i][k]).powi(2)).sum::<f64>().sqrt();
            charges.iter().map(|(q, at)| q / r(at)).sum()
        })
    }

    fn energy(c: &Cavity, surface: &Surface, v: &Mat<f64>) -> f64 {
        let q = surface.solve(c, v, Speed::Static).charges();
        0.5 * (0..c.len()).map(|i| q[(i, 0)] * v[(i, 0)]).sum::<f64>()
    }

    /// An ion in the middle of a sphere: Born's energy. Off the middle: Kirkwood's series.
    #[test]
    fn charges_in_a_sphere_have_the_exact_energy() {
        let r = 3.0;
        for (epsilon, off) in [(78.355, 0.0), (2.0, 0.0), (78.355, 1.5), (4.7, 1.5), (1.8, 1.0)] {
            // Moment l of a charge at distance s from the middle: −(ε − 1)(l + 1) / ((l + 1) ε + l) s^2l / R^(2l+1) / 2.
            let exact: f64 = (0..80)
                .map(|l| {
                    let (l, s): (f64, f64) = (l as f64, off / r);
                    -0.5 / r * (epsilon - 1.0) * (l + 1.0) / ((l + 1.0) * epsilon + l) * s.powf(2.0 * l)
                })
                .sum();
            for (n, tolerance) in [(110, 3e-3), (302, 1e-3), (770, 4e-4)] {
                let c = Cavity::new(&[[0.5, 0.0, -0.2]], &[r], n, &Orientation::fixed(&[[0.5, 0.0, -0.2]]));
                let direction = [0.48, 0.6, 0.64];
                let at = std::array::from_fn(|k| c.centers[0][k] + off * direction[k]);
                let e = energy(&c, &Surface::dense(&c, &solvent(epsilon)), &potential(&c, &[(1.0, at)]));
                println!("{epsilon} {off} {n}: {e:.7} {exact:.7} {:.1e}", e / exact - 1.0);
                assert!((e / exact - 1.0).abs() < tolerance, "{epsilon} {off} {n}: {e} {exact}");
            }
        }
    }

    /// Q is what the equations say, for both dielectric constants, and symmetric.
    #[test]
    fn charges_solve_the_equations_of_the_surface() {
        let c = lumps();
        let water = solvent(78.355);
        let surface = Surface::dense(&c, &water);
        let (s, g) = (coulomb(&c), normal(&c));
        let one = Mat::<f64>::identity(c.len(), c.len());
        for speed in [Speed::Static, Speed::Optical] {
            let f = f(water.dielectric(speed));
            let k = &s - &g * &s * faer::Scale(f / (2.0 * PI));
            let r = (&g * faer::Scale(1.0 / (2.0 * PI)) - &one) * faer::Scale(f);
            let q = k.partial_piv_lu().solve(&r);
            let q = (&q + q.transpose()) * faer::Scale(0.5);
            let found = surface.solve(&c, &one, speed).charges();
            let worst = (&found - &q).norm_max() / q.norm_max();
            assert!(worst < 1e-10, "{speed:?}: {worst:e}");
            assert!((&found - found.transpose()).norm_max() < 1e-10 * q.norm_max());
        }
    }

    /// Without matrices and by iterations, for several potentials at once.
    #[test]
    fn iterations_find_the_same_charges() {
        let c = lumps();
        for epsilon in [2.0, 78.355] {
            let solvent = solvent(epsilon);
            let v = faer::concat![[
                potential(&c, &[(1.0, [0.0; 3])]),
                potential(&c, &[(1.0, [0.0; 3]), (-1.0, [2.1, 0.4, 0.1])]),
                Mat::<f64>::zeros(c.len(), 1)
            ]];
            for speed in [Speed::Static, Speed::Optical] {
                let exact = Surface::dense(&c, &solvent).solve(&c, &v, speed);
                for (residual, tolerance) in [(1e-11, 1e-9), (1e-7, 1e-5)] {
                    let q = Surface::iterative(&c, &solvent, residual).solve(&c, &v, speed);
                    for (name, a, b) in
                        [("u", &q.u, &exact.u), ("w", &q.w, &exact.w), ("t", &q.t, &exact.t), ("z", &q.z, &exact.z)]
                    {
                        let worst = (a - b).norm_max() / b.norm_max();
                        assert!(worst < tolerance, "{epsilon} {speed:?} {residual} {name}: {worst:e}");
                    }
                }
            }
        }
    }

    /// (1/r d/dr)ⁿ g.
    #[test]
    fn radial_functions_are_the_derivatives_of_the_interaction() {
        let at = |r: f64| radial::<4>(V::splat(1.3), V::splat(r * r)).map(|v| v.0[0]);
        for r in [0.05, 0.7, 2.0, 5.0, 40.0] {
            let h = 1e-4 * r;
            let (p, m, g) = (at(r + h), at(r - h), at(r));
            for n in 0..3 {
                let d = (p[n] - m[n]) / (2.0 * h) / r;
                assert!(
                    (d - g[n + 1]).abs() < 1e-5 * g[n + 1].abs().max(1e-3 * g[n].abs()),
                    "{r} {n}: {d} {}",
                    g[n + 1]
                );
            }
        }
        // 1/r far away.
        assert!((at(40.0)[0] * 40.0 - 1.0).abs() < 1e-14);
    }
}
