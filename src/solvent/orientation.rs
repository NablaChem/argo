//! How the points on the surface of the cavity turn with the molecule.
//!
//! The points of a sphere are those of a grid with the symmetry of a cube. The grids of all spheres are turned alike, by a
//! rotation R that depends on the positions of the nuclei alone and turns with them, so that turning the molecule changes
//! nothing. Two questions are separate (`intent.md`): how the grids stand at a reference geometry ([`axes`]), and how they
//! follow the nuclei away from it ([`Orientation`]).
//!
//! **Following.** With X the positions at the reference and x the present ones (both from their mean), R = Q(x) R(X) with
//! the rotation Q that best superimposes X on x, all nuclei counting alike: Σ_a x_a X_aᵀ = S Q, S symmetric (W. Kabsch, Acta
//! Cryst. A 32, 922 (1976)). For displacements δ from x it turns by a further θ, to second order
//!
//! A θ₁ = Σ_a y_a × δ_a, A θ₂ = −Σ_a δ_a × (θ₁ × y_a) + ½ θ₁ × S θ₁, y = Q X, A = tr S − S.
//!
//! For molecules that are linear at the reference A has no inverse. Those turn as their axis does: Q is the shortest rotation
//! from u, the axis at the reference, to that of m = Σ_a (u·X_a) x_a.
//!
//! **Derivatives.** With points at c + e^θ ρ, a function of the nuclei and points changes by its torque t = ∂/∂θ as well: t·∂θ₁
//! in first and t·∂²θ₂, the mixed derivatives and ∂²/∂θ² in second order. A function f(c, R) of the points and nuclei alone,
//! without basis functions, does not change when both turn, so f(c, R) = f(R⁻¹ c, 1): then its derivatives at resting
//! grids are all that is needed ([`Orientation::turn_rows`], [`Orientation::turn_second`]).

use std::sync::Arc;

use faer::Mat;

use crate::hf::linalg::eigh;
use crate::papers::{Paper, used};

type Vector = [f64; 3];
type Matrix = [[f64; 3]; 3];

/// The geometry that says how the grids stand on the spheres.
#[derive(Clone, Debug, PartialEq, Default)]
pub enum Frame {
    /// The present one: for a calculation at one geometry.
    #[default]
    Own,
    /// Another one (bohr), from which the grids follow the nuclei: for all geometries of a walk, or of differences.
    At(Arc<Vec<Vector>>),
    /// Fixed in space, as in PySCF.
    #[cfg(test)]
    Fixed,
}

/// Two second moments of the nuclei are different if they are so by more than this share of the largest one: else their axes
/// are not those of the molecule but of small differences.
const APART: f64 = 3e-2;

/// Distances within this (bohr) are taken as equal where atoms are told apart.
const ALIKE: f64 = 3e-3;

/// The same for the corners of a cube that is slightly off: any four that are nearly equal will do.
const ROUGHLY: f64 = 0.1;

/// Nuclei whose squared distances from an axis add up to less than this (bohr²) are in line.
const LINE: f64 = 1e-5;

fn dot(a: Vector, b: Vector) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Vector, b: Vector) -> Vector {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// a + x b.
fn plus(a: Vector, x: f64, b: Vector) -> Vector {
    std::array::from_fn(|k| a[k] + x * b[k])
}

fn times(a: Vector, x: f64) -> Vector {
    a.map(|a| a * x)
}

fn unit(a: Vector) -> Vector {
    times(a, 1.0 / dot(a, a).sqrt())
}

fn on(m: &Matrix, a: Vector) -> Vector {
    m.map(|row| dot(row, a))
}

fn product(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

fn transposed(m: &Matrix) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| m[j][i]))
}

/// Eigenvalues, from the smallest, and vectors.
fn eigen(m: &Matrix) -> (Vector, Matrix) {
    let (e, v) = eigh(&Mat::from_fn(3, 3, |i, j| 0.5 * (m[i][j] + m[j][i])));
    ([e[0], e[1], e[2]], std::array::from_fn(|n| std::array::from_fn(|k| v[(k, n)])))
}

/// Positions from their mean.
fn centred(at: &[Vector]) -> Vec<Vector> {
    let mean = at.iter().fold([0.0; 3], |m, r| plus(m, 1.0 / at.len() as f64, *r));
    at.iter().map(|r| plus(*r, -1.0, mean)).collect()
}

/// Σ_a w_a a_a b_aᵀ.
fn moments(a: &[Vector], b: &[Vector], w: impl Fn(usize) -> f64) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..a.len()).map(|n| w(n) * a[n][i] * b[n][j]).sum()))
}

/// The line the nuclei (from their mean) are on.
fn line(x: &[Vector]) -> Option<Vector> {
    let (e, v) = eigen(&moments(x, x, |_| 1.0));
    (e[0] + e[1] < LINE).then_some(v[2])
}

/// Atoms among which a rule of the nuclei chooses.
struct Atoms<'a> {
    x: &'a [Vector],
    /// Per atom its element and, sorted, the elements and distances of all.
    around: Vec<Vec<f64>>,
}

impl<'a> Atoms<'a> {
    fn of(z: &[u32], x: &'a [Vector]) -> Atoms<'a> {
        let around = |a: usize| {
            let distance = |b: usize| dot(plus(x[a], -1.0, x[b]), plus(x[a], -1.0, x[b])).sqrt();
            let mut all: Vec<(u32, f64)> = (0..x.len()).map(|b| (z[b], distance(b))).collect();
            all.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
            std::iter::once(f64::from(z[a])).chain(all.into_iter().map(|a| a.1)).collect()
        };
        Atoms { x, around: (0..x.len()).map(around).collect() }
    }

    /// The atoms for which `first` is largest; of these those with the largest `second`, element and so on, so that what
    /// is left are atoms that a symmetry of the molecule changes into one another. In the order of the input.
    fn furthest(&self, first: impl Fn(usize) -> f64, second: impl Fn(usize) -> f64) -> Vec<usize> {
        let mut left: Vec<usize> = (0..self.x.len()).collect();
        let mut narrow = |of: &dyn Fn(usize) -> f64| {
            let most = left.iter().map(|&a| of(a)).fold(f64::NEG_INFINITY, f64::max);
            left.retain(|&a| of(a) > most - ALIKE);
        };
        narrow(&first);
        narrow(&second);
        (0..self.around[0].len()).for_each(|k| narrow(&|a| self.around[a][k]));
        left
    }

    /// The axes with `third`, and the first one towards the atom furthest from it.
    fn about(&self, third: Vector, along: impl Fn(f64) -> f64) -> Matrix {
        let across = |a: usize| plus(self.x[a], -dot(self.x[a], third), third);
        let atom = self.furthest(|a| dot(across(a), across(a)).sqrt(), |a| along(dot(self.x[a], third)))[0];
        let first = unit(across(atom));
        [first, cross(third, first), third]
    }

    /// The axes of a molecule whose second moments are all the same: those of the cube on four of the corners of which it
    /// has equal atoms, if there are such, else the first towards the outermost atom.
    fn of_ball(&self) -> Matrix {
        let radius = |a: usize| dot(self.x[a], self.x[a]).sqrt();
        let same = |a: usize, b: usize| {
            (radius(a) - radius(b)).abs() < ROUGHLY
                && self.around[a].iter().zip(&self.around[b]).all(|(a, b)| (a - b).abs() < ROUGHLY)
        };
        let all = |a: usize| (0..self.x.len()).filter(move |&b| same(a, b)).collect::<Vec<_>>();
        let mut fours: Vec<Vec<usize>> = (0..self.x.len()).map(all).filter(|c| c.len() == 4).collect();
        let most = fours.iter().map(|c| radius(c[0])).fold(0.0, f64::max);
        fours.retain(|c| radius(c[0]) > most - ALIKE);
        if let Some(c) = fours.first() {
            // (The sum of two corners is along an edge, their difference along the diagonal of a face.)
            let (a, b) = (self.x[c[0]], self.x[c[1]]);
            let (edge, diagonal) = (plus(a, 1.0, b), plus(a, -1.0, b));
            if dot(edge, edge) > 0.1 * most * most {
                let edge = unit(edge);
                let diagonal = unit(plus(diagonal, -dot(diagonal, edge), edge));
                let first = unit(plus(diagonal, 1.0, cross(edge, diagonal)));
                return [first, cross(edge, first), edge];
            }
        }
        self.about(unit(self.x[self.furthest(radius, |_| 0.0)[0]]), |h| h)
    }
}

/// The axes of the grids at a reference geometry `x` (from its mean), as rows.
///
/// They are those of the second moments of the nuclei where these differ, which have all the symmetry the molecule has.
/// Where two or three are the same, the molecule turned by some angle is itself or nearly so, and atoms decide: that
/// furthest from the axis, and of several equal ones the first, any of which gives the same but for a symmetry of the
/// molecule. The grids have the symmetry of a cube, so order and signs of the axes do not matter, nor does it matter
/// how those of a linear molecule or of an atom are turned about it.
fn axes(z: &[u32], x: &[Vector]) -> Matrix {
    let apart = |a: f64, b: f64, all: Vector| b - a > APART * all[2];
    if let Some(third) = line(x) {
        if x.len() == 1 {
            return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        }
        let least = (0..3).min_by(|&a, &b| third[a].abs().total_cmp(&third[b].abs())).expect("three");
        let first = unit(cross(third, std::array::from_fn(|k| if k == least { 1.0 } else { 0.0 })));
        return [first, cross(third, first), third];
    }
    // (Different by accident or not at all: other weights may tell.)
    let by_charge = |a: usize| f64::from(z[a]);
    for (e, v) in [eigen(&moments(x, x, |_| 1.0)), eigen(&moments(x, x, by_charge))] {
        if apart(e[0], e[1], e) && apart(e[1], e[2], e) {
            return v;
        }
    }
    let (e, v) = eigen(&moments(x, x, |_| 1.0));
    let atoms = Atoms::of(z, x);
    match (apart(e[0], e[1], e), apart(e[1], e[2], e)) {
        (true, false) => atoms.about(v[0], f64::abs),
        (false, true) => atoms.about(v[2], f64::abs),
        _ => atoms.of_ball(),
    }
}

/// The rotation Q with S Q = `m` for a symmetric S, of those the one with the largest trace of S: the best superposition.
/// (The largest eigenvalue over quaternions: B. K. P. Horn, J. Opt. Soc. Am. A 4, 629 (1987).)
fn superposition(m: &Matrix) -> Matrix {
    // m[i][j] = Σ x_i X_j: X turns into x.
    let trace = m[0][0] + m[1][1] + m[2][2];
    let turn: Vector = std::array::from_fn(|k| m[(k + 2) % 3][(k + 1) % 3] - m[(k + 1) % 3][(k + 2) % 3]);
    let of = |i: usize, j: usize| match (i, j) {
        (0, 0) => trace,
        (0, k) | (k, 0) => turn[k - 1],
        (i, j) => m[i - 1][j - 1] + m[j - 1][i - 1] - if i == j { trace } else { 0.0 },
    };
    let (_, v) = eigh(&Mat::from_fn(4, 4, of));
    rotation(v[(0, 3)], [v[(1, 3)], v[(2, 3)], v[(3, 3)]])
}

/// Of a quaternion, not normalized.
fn rotation(s: f64, w: Vector) -> Matrix {
    let n = s * s + dot(w, w);
    std::array::from_fn(|i| {
        let e: Vector = std::array::from_fn(|k| if i == k { 1.0 } else { 0.0 });
        // (Row i of R is Rᵀ e_i.)
        let turned = plus(plus(times(e, s * s - dot(w, w)), 2.0 * dot(w, e), w), -2.0 * s, cross(w, e));
        times(turned, 1.0 / n)
    })
}

/// How the grids follow.
enum Follow {
    /// Not at all: an atom, or grids fixed in space.
    Not,
    /// y, S and the inverse of A (see the top of this file).
    Nuclei { y: Vec<Vector>, s: Matrix, inverse: Matrix },
    /// Those of a molecule in line at the reference: u·X_a, u and m.
    Axis { along: Vec<f64>, u: Vector, m: Vector },
}

/// The orientation of the grids at a geometry.
pub struct Orientation {
    /// Their axes, as rows.
    axes: Matrix,
    follow: Follow,
    /// The nuclei, from their mean.
    x: Vec<Vector>,
    /// The derivatives of θ (rows) with the position of every atom.
    slopes: Vec<Matrix>,
    /// Whether the reference is too far to go on with it.
    pub worn: bool,
}

/// How much of what holds the grids at the reference has to be left, and how far (bohr²) nuclei may leave a line.
const HOLD: f64 = 0.3;
const BENT: f64 = 0.1;

impl Orientation {
    /// Of nuclei of charges `z` at `at`.
    pub fn of(z: &[u32], at: &[Vector], frame: &Frame) -> Orientation {
        let x = centred(at);
        let reference = match frame {
            Frame::Own => x.clone(),
            Frame::At(reference) => centred(reference),
            #[cfg(test)]
            Frame::Fixed => return Orientation::fixed(at),
        };
        let stand = axes(z, &reference);
        if at.len() == 1 {
            return Orientation::fixed(at);
        }
        let own = *frame == Frame::Own;
        if !own {
            used(&[Paper::Kabsch1976]);
        }
        let (q, follow, worn) = match line(&reference) {
            Some(u) => {
                let along: Vec<f64> = reference.iter().map(|r| dot(*r, u)).collect();
                let m = x.iter().zip(&along).fold([0.0; 3], |m, (x, w)| plus(m, *w, *x));
                let length = dot(m, m).sqrt();
                let q = if own { rotation(1.0, [0.0; 3]) } else { rotation(length + dot(u, m), cross(u, m)) };
                let (e, _) = eigen(&moments(&x, &x, |_| 1.0));
                let before: f64 = along.iter().map(|w| w * w).sum();
                let worn = e[0] + e[1] > BENT || dot(u, m) < HOLD * before;
                (q, Follow::Axis { along, u, m }, worn)
            }
            None => {
                let m = moments(&x, &reference, |_| 1.0);
                let q = if own { rotation(1.0, [0.0; 3]) } else { superposition(&m) };
                let s = product(&m, &transposed(&q));
                // (The eigenvalues of A are sums of two of S.)
                let (e, v) = eigen(&s);
                let of: Vector = std::array::from_fn(|n| 1.0 / (e[(n + 1) % 3] + e[(n + 2) % 3]));
                let inverse =
                    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|n| of[n] * v[n][i] * v[n][j]).sum()));
                let (before, _) = eigen(&moments(&reference, &reference, |_| 1.0));
                let (now, _) = eigen(&moments(&x, &x, |_| 1.0));
                let least = (before[0] + before[1]).min(now[0] + now[1]);
                let worn = now[0] + now[1] < LINE
                    || e[0] + e[1] < HOLD * least
                    || now[0] + now[1] < 0.1 * (before[0] + before[1]);
                (q, Follow::Nuclei { y: reference.iter().map(|r| on(&q, *r)).collect(), s, inverse }, worn)
            }
        };
        let axes = stand.map(|a| on(&q, a));
        let mut out = Orientation { axes, follow, x, slopes: Vec::new(), worn };
        out.slopes = out.first();
        out
    }

    /// Grids that stay as they are in space.
    pub fn fixed(at: &[Vector]) -> Orientation {
        let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let slopes = vec![[[0.0; 3]; 3]; at.len()];
        Orientation { axes, follow: Follow::Not, x: centred(at), slopes, worn: false }
    }

    /// The direction `n` of the grid in space.
    pub fn direction(&self, n: &Vector) -> Vector {
        std::array::from_fn(|k| (0..3).map(|i| self.axes[i][k] * n[i]).sum())
    }

    /// Whether they turn as nuclei move.
    pub fn turns(&self) -> bool {
        !matches!(self.follow, Follow::Not)
    }

    /// The derivative of θ_j with coordinate `x`.
    pub fn slope(&self, j: usize, x: usize) -> f64 {
        self.slopes[x / 3][j][x % 3]
    }

    /// Whether the grids of `other` stand like these, but for symmetries of a cube, within `angle` (radian).
    pub fn same(&self, other: &Orientation, angle: f64) -> bool {
        let of = product(&self.axes, &transposed(&other.axes));
        of.as_flattened().iter().all(|x| x.abs().min(1.0 - x.abs()) < angle)
    }

    /// ∂θ₁ with every atom's position.
    fn first(&self) -> Vec<Matrix> {
        match &self.follow {
            Follow::Not => vec![[[0.0; 3]; 3]; self.x.len()],
            Follow::Nuclei { y, inverse, .. } => {
                // y × δ has the rows (0, −y₃, y₂), ...
                y.iter()
                    .map(|y| product(inverse, &[[0.0, -y[2], y[1]], [y[2], 0.0, -y[0]], [-y[1], y[0], 0.0]]))
                    .collect()
            }
            Follow::Axis { along, u, m } => {
                let of = Axis::of(*u, *m).first;
                along.iter().map(|w| of.map(|row| times(row, *w))).collect()
            }
        }
    }

    /// Adds what the torque `t` of the grids makes of the derivatives `g` with respect to the atoms.
    pub fn add_torque(&self, t: Vector, g: &mut [Vector]) {
        for (g, slope) in g.iter_mut().zip(&self.slopes) {
            (0..3).for_each(|k| g[k] += (0..3).map(|j| t[j] * slope[j][k]).sum::<f64>());
        }
    }

    /// The same for many torques (directions × columns), to `rows` (coordinates × columns).
    pub fn add_torques(&self, t: &Mat<f64>, rows: &mut Mat<f64>) {
        if !self.turns() {
            return;
        }
        let slopes = Mat::from_fn(rows.nrows(), 3, |x, j| self.slope(j, x));
        *rows += &slopes * t;
    }

    /// The torque on the grids of a function that does not change when nuclei and grids turn together, from its derivatives
    /// with grids at rest.
    fn torque(&self, g: &[Vector]) -> Vector {
        self.x.iter().zip(g).fold([0.0; 3], |t, (x, g)| plus(t, -1.0, cross(*x, *g)))
    }

    /// The derivatives of such a function when the grids follow, from those at rest.
    pub fn turn(&self, g: &mut [Vector]) {
        self.add_torque(self.torque(g), g);
    }

    /// The same for every column of `rows` (coordinates × columns).
    pub fn turn_rows(&self, rows: &mut Mat<f64>) {
        let torques = Mat::from_fn(3, rows.ncols(), |j, c| {
            let (k, l) = ((j + 1) % 3, (j + 2) % 3);
            let of = |(a, x): (usize, &Vector)| x[l] * rows[(3 * a + k, c)] - x[k] * rows[(3 * a + l, c)];
            self.x.iter().enumerate().map(of).sum()
        });
        self.add_torques(&torques, rows);
    }

    /// The second derivatives of such a function when the grids follow, from the first ones `g` and second ones `h` at rest.
    pub fn turn_second(&self, g: &[Vector], h: &mut Mat<f64>) {
        if !self.turns() {
            return;
        }
        // R⁻¹ x = x + δ − θ₁ × x − θ₂ × x − θ₁ × δ + ½ θ₁ × (θ₁ × x).
        self.turn_rows(h);
        let mut other = h.transpose().to_owned();
        self.turn_rows(&mut other);
        // −g·(θ₁ × δ) = θ₁·(g × δ), by direction of θ₁ and coordinate; and ½ g·(θ₁ (θ₁·x) − x θ₁²).
        let mixed = Mat::from_fn(3, h.nrows(), |j, x| {
            let e: Vector = std::array::from_fn(|k| if k == x % 3 { 1.0 } else { 0.0 });
            cross(g[x / 3], e)[j]
        });
        let gx = moments(g, &self.x, |_| 1.0);
        let trace = gx[0][0] + gx[1][1] + gx[2][2];
        let twice = std::array::from_fn(|i| {
            std::array::from_fn(|j| 0.5 * (gx[i][j] + gx[j][i]) - if i == j { trace } else { 0.0 })
        });
        *h = other;
        self.add_second(self.torque(g), &mixed, &twice, h);
    }

    /// Adds to the second derivatives `h` with respect to the atoms at grids at rest what following adds: from the torque
    /// `t` on the grids, its derivatives with the atoms (directions × coordinates), and the second derivatives with θ.
    pub fn add_second(&self, t: Vector, mixed: &Mat<f64>, twice: &Matrix, h: &mut Mat<f64>) {
        if !self.turns() {
            return;
        }
        let n = h.nrows();
        let slopes = Mat::from_fn(3, n, |j, x| self.slope(j, x));
        let half = mixed + Mat::from_fn(3, 3, |i, j| 0.5 * twice[i][j]) * &slopes;
        let one = slopes.transpose() * half + self.second(t);
        *h += &one + one.transpose();
    }

    /// G with t·θ₂ = δᵀ G δ.
    fn second(&self, t: Vector) -> Mat<f64> {
        let n = 3 * self.x.len();
        let slopes = |x: usize| -> Vector { std::array::from_fn(|j| self.slopes[x / 3][j][x % 3]) };
        match &self.follow {
            Follow::Not => Mat::zeros(n, n),
            Follow::Nuclei { y, s, inverse } => {
                let p = on(inverse, t);
                // −p·(δ × (θ × y)) = −(δ·y)(θ·p) + (δ·θ)(y·p); ½ p·(θ × S θ) = ½ θ·(S θ × p).
                let half: Vec<Vector> = (0..n).map(|x| times(cross(on(s, slopes(x)), p), 0.5)).collect();
                Mat::from_fn(n, n, |i, j| {
                    let (y, theta) = (y[i / 3], slopes(j));
                    theta[i % 3] * dot(y, p) - y[i % 3] * dot(theta, p) + dot(slopes(i), half[j])
                })
            }
            Follow::Axis { along, u, m } => {
                let of = Axis::of(*u, *m).second(t);
                Mat::from_fn(n, n, |i, j| along[i / 3] * along[j / 3] * of[i % 3][j % 3])
            }
        }
    }
}

/// The shortest rotation from u to the direction of m, as m changes by μ: with the quaternion (s, w) = (|m| + u·m, u × m),
/// θ = 2 (s ∂w − ∂s w + w × ∂w) / (s² + w² + s ∂s + w·∂w) to second order.
struct Axis {
    s: f64,
    w: Vector,
    n: f64,
    m: Vector,
    /// ∂s and ∂w (rows: components) with μ.
    ds: Vector,
    dw: Matrix,
    first: Matrix,
}

impl Axis {
    fn of(u: Vector, m: Vector) -> Axis {
        let (s, w) = (dot(m, m).sqrt() + dot(u, m), cross(u, m));
        let n = s * s + dot(w, w);
        let ds = plus(unit(m), 1.0, u);
        let dw = [[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]];
        let columns: Matrix = std::array::from_fn(|k| {
            let one: Vector = std::array::from_fn(|i| dw[i][k]);
            times(plus(plus(times(one, s), -ds[k], w), 1.0, cross(w, one)), 2.0 / n)
        });
        Axis { s, w, n, m, ds, dw, first: transposed(&columns) }
    }

    /// G with t·θ₂ = μᵀ G μ.
    fn second(&self, t: Vector) -> Matrix {
        let length = dot(self.m, self.m).sqrt();
        let v = unit(self.m);
        let first = on(&transposed(&self.first), t);
        // |m + μ| = |m| + v·μ + (μ² − (v·μ)²) / 2|m|.
        let bend = -2.0 * dot(t, self.w) / self.n / (2.0 * length);
        let change = plus(times(self.ds, self.s), 1.0, on(&transposed(&self.dw), self.w));
        std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                bend * (if i == j { 1.0 } else { 0.0 } - v[i] * v[j]) - first[i] * change[j] / self.n
            })
        })
    }
}
