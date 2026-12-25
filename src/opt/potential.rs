//! Cheap energy surfaces for the tests: a force field with ideal bond lengths and angles from the
//! elements and the number of neighbours, and wrappers that make a surface hard to optimize on.
//! Everything is written in dot and cross products with derivatives by finite chains of its own, so
//! that no error of the optimizer's internal coordinates can hide in it.

use std::ops::{Add, Mul, Sub};

use super::{Noise, Point, Surface};

const BOHR: f64 = 0.529177210903;

type V = [f64; 3];

fn at(x: &[f64], i: usize) -> V {
    [x[3 * i], x[3 * i + 1], x[3 * i + 2]]
}
fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// A value and its derivatives with respect to the inner products of the bond vectors of a term.
#[derive(Clone, Copy)]
struct J<const N: usize>(f64, [f64; N]);

impl<const N: usize> J<N> {
    fn var(v: f64, i: usize) -> Self {
        let mut d = [0.0; N];
        d[i] = 1.0;
        J(v, d)
    }
    fn map(self, v: f64, slope: f64) -> Self {
        J(v, self.1.map(|d| d * slope))
    }
    fn powf(self, p: f64) -> Self {
        self.map(self.0.powf(p), p * self.0.powf(p - 1.0))
    }
    fn plus(self, c: f64) -> Self {
        J(self.0 + c, self.1)
    }
    fn times(self, c: f64) -> Self {
        self.map(c * self.0, c)
    }
}
impl<const N: usize> Add for J<N> {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        J(self.0 + o.0, std::array::from_fn(|i| self.1[i] + o.1[i]))
    }
}
impl<const N: usize> Sub for J<N> {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        self + o.times(-1.0)
    }
}
impl<const N: usize> Mul for J<N> {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        J(self.0 * o.0, std::array::from_fn(|i| self.1[i] * o.0 + self.0 * o.1[i]))
    }
}

enum Term {
    /// Morse: depth, exponent, length.
    Bond(usize, usize, f64, f64, f64),
    /// k (cos θ − cos θ₀)²; for θ₀ = π, k (1 + cos θ).
    Angle(usize, usize, usize, f64, f64),
    /// k (1 + sign cos(nφ)) (sin θ₁ sin θ₂)^n, a polynomial in the inner products: smooth where atoms are collinear.
    Torsion(usize, usize, usize, usize, f64, f64, u8),
    /// k (volume of the unit bond vectors)²: a flat centre.
    Flat(usize, [usize; 3], f64),
    /// Lennard-Jones: depth, distance of the minimum; and charges.
    Pair(usize, usize, f64, f64, f64),
}

pub struct ForceField {
    terms: Vec<Term>,
    pub evaluations: usize,
}

impl ForceField {
    /// Bonds are those of the geometry `x`.
    pub fn new(symbols: &[String], x: &[f64]) -> ForceField {
        let n = symbols.len();
        let radius = |i: usize| match symbols[i].as_str() {
            "H" => 0.31,
            "B" => 0.84,
            "C" => 0.76,
            "N" => 0.71,
            "O" => 0.66,
            "F" => 0.57,
            "S" => 1.05,
            "Cl" => 1.02,
            "P" => 1.07,
            "Si" => 1.11,
            "Al" => 1.21,
            "Mg" => 1.41,
            "Zn" => 1.22,
            "Fe" | "Cu" => 1.32,
            "Ar" | "He" => 0.3,
            other => panic!("no parameters for {other}"),
        };
        let mut near = vec![Vec::new(); n];
        let mut terms = Vec::new();
        for i in 0..n {
            for j in 0..i {
                let r = sub(at(x, i), at(x, j));
                let r0 = (radius(i) + radius(j)) / BOHR;
                // Hydrogen is bonded to the nearest atom, however far.
                let nearest = |i: usize, j: usize| {
                    let to = |k: usize| dot(sub(at(x, i), at(x, k)), sub(at(x, i), at(x, k)));
                    symbols[i] == "H" && (0..n).all(|k| k == i || to(j) <= to(k))
                };
                if dot(r, r).sqrt() < 1.35 * r0 || nearest(i, j) || nearest(j, i) {
                    near[i].push(j);
                    near[j].push(i);
                    // (Triple bonds and those of linear chains are shorter.)
                    terms.push(Term::Bond(i, j, 0.17, 1.05, 0.98 * r0));
                }
            }
        }
        let linear = |i: usize| near[i].len() == 2 && matches!(symbols[i].as_str(), "C" | "B");
        let planar = |i: usize| near[i].len() == 3 && matches!(symbols[i].as_str(), "C" | "B");
        for (i, neighbours) in near.iter().enumerate() {
            let ideal = match (symbols[i].as_str(), neighbours.len()) {
                _ if linear(i) => 180.0,
                ("C" | "B", 3) => 120.0,
                ("S", 4) => 95.0,
                (_, 4) => 109.47,
                ("N", 3) => 107.0,
                _ => 104.5,
            };
            for (k, &a) in neighbours.iter().enumerate() {
                for &b in &neighbours[..k] {
                    let k = if linear(i) { 0.05 } else { 0.08 };
                    terms.push(Term::Angle(a, i, b, k, f64::to_radians(ideal)));
                }
            }
            if planar(i) {
                terms.push(Term::Flat(i, [neighbours[0], neighbours[1], neighbours[2]], 0.03));
            }
            for &j in neighbours.iter().filter(|&&j| j < i && !linear(i) && !linear(j)) {
                let ends = |i: usize, j: usize| near[i].iter().copied().filter(move |&k| k != j).collect::<Vec<_>>();
                let (left, right) = (ends(i, j), ends(j, i));
                let count = (left.len() * right.len()) as f64;
                for &a in &left {
                    for &b in right.iter().filter(|&&b| b != a) {
                        let (k, n, sign) = match (planar(i), planar(j)) {
                            (true, true) => (0.02, 2, -1.0),
                            (false, false) if left.len() + right.len() == 2 => (0.004, 2, 1.0),
                            (false, false) => (0.004, 3, 1.0),
                            _ => (0.0005, 2, 1.0),
                        };
                        terms.push(Term::Torsion(a, i, j, b, k / count, sign, n));
                    }
                }
            }
        }
        // Lennard-Jones and charges from the third neighbour on.
        let charge = |i: usize| -> f64 {
            near[i]
                .iter()
                .map(|&j| match (symbols[i].as_str(), symbols[j].as_str()) {
                    ("H", "O" | "N") => 0.40,
                    ("O" | "N", "H") => -0.40,
                    ("H", _) => 0.06,
                    (_, "H") => -0.06,
                    _ => 0.0,
                })
                .sum()
        };
        for i in 0..n {
            for j in 0..i {
                if near[i].contains(&j) || near[i].iter().any(|k| near[j].contains(k)) {
                    continue;
                }
                let argon = |i: usize| symbols[i] == "Ar";
                let size = |i: usize| if argon(i) { 1.9 } else { radius(i) + 0.95 };
                let polar = |i: usize| symbols[i] == "H" && charge(i) > 0.2;
                let r0 = (size(i) + size(j)) * if polar(i) || polar(j) { 0.6 } else { 1.0 } / BOHR;
                terms.push(Term::Pair(i, j, if argon(i) { 4e-4 } else { 2e-4 }, r0, charge(i) * charge(j)));
            }
        }
        ForceField { terms, evaluations: 0 }
    }

    pub fn point(&self, x: &[f64]) -> Point {
        let mut p = Point { energy: 0.0, gradient: vec![0.0; x.len()] };
        for t in &self.terms {
            t.add(x, &mut p);
        }
        p
    }
}

/// Adds to the gradient what `slope` ∂/∂(u·v) gives, u = a − b, v = c − d.
fn chain(g: &mut [f64], slope: f64, (a, b): (usize, usize), (c, d): (usize, usize), u: V, v: V) {
    for k in 0..3 {
        g[3 * a + k] += slope * v[k];
        g[3 * b + k] -= slope * v[k];
        g[3 * c + k] += slope * u[k];
        g[3 * d + k] -= slope * u[k];
    }
}

impl Term {
    fn add(&self, x: &[f64], p: &mut Point) {
        // The bond vectors of the term, as pairs of atoms, and its energy from their inner products.
        fn apply<const N: usize>(
            x: &[f64],
            p: &mut Point,
            bonds: &[(usize, usize)],
            f: impl Fn(&dyn Fn(usize, usize) -> J<N>) -> J<N>,
        ) {
            let v: Vec<V> = bonds.iter().map(|&(a, b)| sub(at(x, a), at(x, b))).collect();
            let index = |i: usize, j: usize| {
                let (i, j) = (i.max(j), i.min(j));
                i * (i + 1) / 2 + j
            };
            let e = f(&|i, j| J::var(dot(v[i], v[j]), index(i, j)));
            p.energy += e.0;
            for i in 0..v.len() {
                for j in 0..=i {
                    chain(&mut p.gradient, e.1[index(i, j)], bonds[i], bonds[j], v[i], v[j]);
                }
            }
        }
        match *self {
            Term::Bond(i, j, depth, a, r0) => apply::<1>(x, p, &[(i, j)], |s| {
                let r = s(0, 0).powf(0.5);
                let e = (-a * (r.0 - r0)).exp();
                r.map(depth * (1.0 - e).powi(2), 2.0 * depth * (1.0 - e) * a * e)
            }),
            Term::Angle(a, b, c, k, ideal) => apply::<3>(x, p, &[(a, b), (c, b)], |s| {
                let cos = s(0, 1) * (s(0, 0) * s(1, 1)).powf(-0.5);
                if ideal > 3.1 {
                    return cos.plus(1.0).times(k);
                }
                let d = cos.plus(-ideal.cos());
                (d * d).times(k)
            }),
            Term::Torsion(a, b, c, d, k, sign, n) => apply::<6>(x, p, &[(a, b), (c, b), (d, c)], |s| {
                // cos φ sin θ₁ sin θ₂ and the squares of the sines.
                let (r1, r2, r3) = (s(0, 0), s(1, 1), s(2, 2));
                let i1 = (r1 * r2).powf(-0.5);
                let i3 = (r3 * r2).powf(-0.5);
                let (c1, c3) = (s(0, 1) * i1, s(2, 1) * i3);
                let c = s(0, 2) * (r1 * r3).powf(-0.5) - c1 * c3;
                let one = c1.times(0.0).plus(1.0);
                let w = (one - c1 * c1) * (one - c3 * c3);
                if n == 2 {
                    return (w + (c * c + c * c - w).times(sign)).times(k);
                }
                // (1 + cos 3φ) w^(3/2) = w^(3/2) + 4 c³ − 3 c w
                let w32 = if w.0 > 1e-12 { w.powf(1.5) } else { w.times(0.0) };
                (w32 + ((c * c * c).times(4.0) - (c * w).times(3.0)).times(sign)).times(k)
            }),
            Term::Flat(o, [a, b, c], k) => apply::<6>(x, p, &[(a, o), (b, o), (c, o)], |s| {
                // Gram's determinant of the unit vectors.
                let u = |i: usize, j: usize| s(i, j) * (s(i, i) * s(j, j)).powf(-0.5);
                let (ab, ac, bc) = (u(0, 1), u(0, 2), u(1, 2));
                let g = (ab * ac * bc).times(2.0) - ab * ab - ac * ac - bc * bc;
                g.plus(1.0).times(k)
            }),
            Term::Pair(i, j, depth, r0, q) => apply::<1>(x, p, &[(i, j)], |s| {
                let s6 = s(0, 0).times(1.0 / (r0 * r0)).powf(-3.0);
                (s6 * s6 - s6.times(2.0)).times(depth) + s(0, 0).powf(-0.5).times(q)
            }),
        }
    }
}

impl Surface for ForceField {
    fn evaluate(&mut self, x: &[f64]) -> Result<Point, String> {
        self.evaluations += 1;
        Ok(self.point(x))
    }
}

/// A surface with reproducible errors, as those of integration grids and loosely converged SCFs.
pub struct Noisy<S> {
    pub surface: S,
    pub noise: Noise,
}

impl<S: Surface> Surface for Noisy<S> {
    fn evaluate(&mut self, x: &[f64]) -> Result<Point, String> {
        let mut p = self.surface.evaluate(x)?;
        let seed: f64 = x.iter().enumerate().map(|(i, v)| (1e6 * v + i as f64).sin()).sum();
        let random = |k: usize| ((seed + k as f64) * 12.9898).sin() * 43758.5453 % 1.0;
        p.energy += self.noise.energy * random(0);
        for (k, g) in p.gradient.iter_mut().enumerate() {
            *g += self.noise.gradient * random(k + 1);
        }
        Ok(p)
    }
    fn noise(&self) -> Noise {
        self.noise
    }
}

/// A surface that gives its exact Hessian (by differences) and counts how often it is asked.
pub struct WithHessian<S> {
    pub surface: S,
    pub hessians: usize,
}

impl<S: Surface> Surface for WithHessian<S> {
    fn evaluate(&mut self, x: &[f64]) -> Result<Point, String> {
        self.surface.evaluate(x)
    }
    fn hessian(&mut self, x: &[f64], _: usize) -> Result<Option<faer::Mat<f64>>, String> {
        self.hessians += 1;
        Ok(Some(hessian(&mut self.surface, x)))
    }
}

/// Hessian by central differences.
pub fn hessian(s: &mut dyn Surface, x: &[f64]) -> faer::Mat<f64> {
    const H: f64 = 1e-3;
    let n = x.len();
    let columns: Vec<Vec<f64>> = (0..n)
        .map(|k| {
            let mut at = |h: f64| {
                let mut y = x.to_vec();
                y[k] += h;
                s.evaluate(&y).unwrap().gradient
            };
            let (p, m) = (at(H), at(-H));
            p.iter().zip(&m).map(|(p, m)| (p - m) / (2.0 * H)).collect()
        })
        .collect();
    faer::Mat::from_fn(n, n, |i, j| 0.5 * (columns[i][j] + columns[j][i]))
}

#[test]
fn gradients_of_the_test_potential_are_those_of_its_energy() {
    for name in ["menthone", "baker/achtar10", "allene-bent", "water-hexamer", "formaldehyde-pyramidal", "hooh", "sf4"]
    {
        let (symbols, x) = super::tests::molecule(name);
        let ff = ForceField::new(&symbols, &x);
        let g = ff.point(&x).gradient;
        for k in 0..x.len() {
            let at = |h: f64| {
                let mut y = x.clone();
                y[k] += h;
                ff.point(&y).energy
            };
            let d = (at(1e-4) - at(-1e-4)) / 2e-4;
            assert!((d - g[k]).abs() < 1e-6 * (1.0 + d.abs()), "{name} {k}: {d} {}", g[k]);
        }
    }
}
