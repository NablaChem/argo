//! The cavity the molecule makes in the solvent: spheres around its atoms, and points on what of them is outside all
//! others. The points come and go smoothly as the atoms move, and their charges are Gaussians and not points, so that
//! energies are smooth functions of the geometry: the switching/Gaussian method of A. W. Lange and J. M. Herbert,
//! J. Chem. Phys. 133, 244111 (2010), after D. M. York and M. Karplus, J. Phys. Chem. A 103, 11060 (1999).

use super::orientation::Orientation;
use crate::grid::lebedev;
use crate::papers::{Paper, used};

/// Points on a sphere, and the exponent of their charges on the unit sphere, over the square root of their weights
/// (which add up to 4π): with it, equal charge everywhere on the sphere has the exact energy. From B. A. Gregersen
/// and D. M. York, J. Chem. Phys. 122, 194110 (2005), table II.
const EXPONENTS: &[(usize, f64)] = &[
    (50, 4.89250673295),
    (110, 4.90101060987),
    (194, 4.90337644248),
    (302, 4.90498088169),
    (434, 4.90567349080),
    (590, 4.90624071359),
    (770, 4.90656435779),
];

/// Points of which less than this is left are left out: their charge is as small.
const LEAST: f64 = 1e-12;

/// Points on the surface of spheres around the atoms (bohr).
#[derive(Clone, Debug)]
pub struct Cavity {
    pub centers: Vec<[f64; 3]>,
    pub radii: Vec<f64>,
    /// Points per whole sphere.
    pub per_sphere: usize,
    pub points: Vec<[f64; 3]>,
    /// The normal at every point, outwards.
    pub normals: Vec<[f64; 3]>,
    /// The atom whose sphere it is on: it moves with it.
    pub atoms: Vec<usize>,
    /// ζ of its charge q (ζ²/π)^{3/2} exp(−ζ² r²).
    pub zeta: Vec<f64>,
    /// Its share of the whole sphere, and what of it is outside the other spheres (0 to 1).
    pub whole: Vec<f64>,
    pub outside: Vec<f64>,
}

/// 10x³ − 15x⁴ + 6x⁵ from 0 at x = 0 to 1 at x = 1, with its first two derivatives.
fn switch(x: f64) -> [f64; 3] {
    if x <= 0.0 {
        return [0.0; 3];
    }
    if x >= 1.0 {
        return [1.0, 0.0, 0.0];
    }
    let y = 1.0 - x;
    [x * x * x * (10.0 + x * (6.0 * x - 15.0)), 30.0 * x * x * y * y, 60.0 * x * y * (1.0 - 2.0 * x)]
}

/// Where a sphere of radius `r` with `n` points begins to cover points of others, and over what distance.
fn shell(r: f64, n: usize) -> (f64, f64) {
    let width = r * (14.0 / n as f64).sqrt();
    let ratio = r / width;
    let alpha = 0.5 + ratio - (ratio * ratio - 1.0 / 28.0).sqrt();
    (r - alpha * width, width)
}

fn distance(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt()
}

impl Cavity {
    /// Of spheres with `per_sphere` points each, whose grids stand like `turned`.
    pub fn new(centers: &[[f64; 3]], radii: &[f64], per_sphere: usize, turned: &Orientation) -> Cavity {
        used(&[Paper::LangeHerbert2010, Paper::YorkKarplus1999, Paper::Lebedev1976]);
        let (_, exponent) = EXPONENTS.iter().find(|e| e.0 == per_sphere).expect("a rule with an exponent");
        let mut c = Cavity {
            centers: centers.to_vec(),
            radii: radii.to_vec(),
            per_sphere,
            points: Vec::new(),
            normals: Vec::new(),
            atoms: Vec::new(),
            zeta: Vec::new(),
            whole: Vec::new(),
            outside: Vec::new(),
        };
        let shells: Vec<(f64, f64)> = radii.iter().map(|&r| shell(r, per_sphere)).collect();
        for (a, (center, &r)) in centers.iter().zip(radii).enumerate() {
            let near: Vec<usize> = (0..centers.len())
                .filter(|&b| b != a && distance(center, &centers[b]) < r + shells[b].0 + shells[b].1)
                .collect();
            for (normal, weight) in lebedev::rule(per_sphere) {
                let normal = turned.direction(normal);
                let point = std::array::from_fn(|k| center[k] + r * normal[k]);
                let of = |&b: &usize| switch((distance(&point, &centers[b]) - shells[b].0) / shells[b].1)[0];
                let outside: f64 = near.iter().map(of).product();
                if outside < LEAST {
                    continue;
                }
                let weight = 4.0 * std::f64::consts::PI * weight;
                c.points.push(point);
                c.normals.push(normal);
                c.atoms.push(a);
                c.zeta.push(exponent / (r * weight.sqrt()));
                c.whole.push(weight * r * r);
                c.outside.push(outside);
            }
        }
        c
    }

    /// The part of it with the points `range`.
    pub fn part(&self, range: std::ops::Range<usize>) -> Cavity {
        Cavity {
            centers: self.centers.clone(),
            radii: self.radii.clone(),
            per_sphere: self.per_sphere,
            points: self.points[range.clone()].to_vec(),
            normals: self.normals[range.clone()].to_vec(),
            atoms: self.atoms[range.clone()].to_vec(),
            zeta: self.zeta[range.clone()].to_vec(),
            whole: self.whole[range.clone()].to_vec(),
            outside: self.outside[range].to_vec(),
        }
    }

    pub fn len(&self) -> usize {
        self.points.len()
    }

    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// The area of the surface at point `i`.
    pub fn area(&self, i: usize) -> f64 {
        self.whole[i] * self.outside[i]
    }

    /// The area of every sphere outside the others.
    pub fn areas(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.centers.len()];
        (0..self.len()).for_each(|i| out[self.atoms[i]] += self.area(i));
        out
    }

    /// Every point from the centre of its sphere.
    pub fn arms(&self) -> Vec<[f64; 3]> {
        (0..self.len()).map(|i| self.normals[i].map(|x| x * self.radii[self.atoms[i]])).collect()
    }

    /// The points on every sphere.
    pub fn ranges(&self) -> Vec<std::ops::Range<usize>> {
        let at = |a: usize| self.atoms.partition_point(|&b| b < a);
        (0..self.centers.len()).map(|a| at(a)..at(a + 1)).collect()
    }

    /// The atoms whose spheres cover part of point `i`, each with its factor of [`Cavity::outside`] and the first two
    /// derivatives of the factor with respect to the distance of the point from the atom. (All of what depends on the
    /// geometry but for the points themselves: exponents and whole areas do not.) Derivatives here and below are those
    /// with the grids at rest: what they do as they turn is up to `Orientation`.
    pub fn covering(&self, i: usize) -> Vec<(usize, [f64; 3])> {
        let of = |b: usize| {
            let (start, width) = shell(self.radii[b], self.per_sphere);
            let [f, d1, d2] = switch((distance(&self.points[i], &self.centers[b]) - start) / width);
            (b, [f, d1 / width, d2 / (width * width)])
        };
        (0..self.centers.len()).filter(|&b| b != self.atoms[i]).map(of).filter(|(_, f)| f[0] < 1.0).collect()
    }

    /// The derivatives of [`Cavity::outside`] at point `i`: of every atom that matters, the point's own first.
    pub fn outside_derivatives(&self, i: usize) -> Vec<(usize, [f64; 3])> {
        let mut out = vec![(self.atoms[i], [0.0; 3])];
        for (b, [f, slope, _]) in self.covering(i) {
            // (No factor is 0: the point would not be there.)
            let along = self.outside[i] / f * slope / distance(&self.points[i], &self.centers[b]);
            let d: [f64; 3] = std::array::from_fn(|k| along * (self.points[i][k] - self.centers[b][k]));
            (0..3).for_each(|k| out[0].1[k] += d[k]);
            out.push((b, d.map(|x| -x)));
        }
        out
    }

    /// The second derivatives of [`Cavity::outside`] at point `i`, in blocks: with respect to the directions of one atom
    /// (rows) and of another, for every two atoms (in both orders) that matter.
    pub fn outside_second_derivatives(&self, i: usize) -> Vec<(usize, usize, [[f64; 3]; 3])> {
        let own = self.atoms[i];
        // Of every factor: atom, first and second derivatives with respect to the point's position from the atom, over
        // the factor itself.
        let factors: Vec<(usize, [f64; 3], [[f64; 3]; 3])> = (self.covering(i).into_iter())
            .map(|(b, [f, d1, d2])| {
                let r = distance(&self.points[i], &self.centers[b]);
                let e: [f64; 3] = std::array::from_fn(|k| (self.points[i][k] - self.centers[b][k]) / r);
                let second = |k: usize, l: usize| {
                    let across = if k == l { 1.0 } else { 0.0 } - e[k] * e[l];
                    (d2 * e[k] * e[l] + d1 / r * across) / f
                };
                (b, e.map(|e| d1 / f * e), std::array::from_fn(|k| std::array::from_fn(|l| second(k, l))))
            })
            .collect();
        let mut out = Vec::with_capacity(4 * factors.len() * factors.len());
        for (n, (b, d, second)) in factors.iter().enumerate() {
            for (m, (c, e, _)) in factors.iter().enumerate() {
                let x: [[f64; 3]; 3] = std::array::from_fn(|k| {
                    std::array::from_fn(|l| self.outside[i] * if n == m { second[k][l] } else { d[k] * e[l] })
                });
                // A factor depends on where the point is from its atom.
                let minus = x.map(|x| x.map(|x| -x));
                out.extend([(own, own, x), (*b, own, minus), (own, *c, minus), (*b, *c, x)]);
            }
        }
        out
    }

    /// About how many points a cavity has, from few of them.
    pub fn count(centers: &[[f64; 3]], radii: &[f64], per_sphere: usize) -> usize {
        let few = EXPONENTS[0].0;
        let mut found = 0;
        for (a, (center, &r)) in centers.iter().zip(radii).enumerate() {
            let near: Vec<usize> =
                (0..centers.len()).filter(|&b| b != a && distance(center, &centers[b]) < r + radii[b]).collect();
            let free = |normal: &[f64; 3]| {
                let point = std::array::from_fn(|k| center[k] + r * normal[k]);
                // (A point counts from where its share begins.)
                near.iter().all(|&b| distance(&point, &centers[b]) > shell(radii[b], per_sphere).0)
            };
            found += lebedev::rule(few).iter().filter(|(n, _)| free(n)).count();
        }
        (found * per_sphere).div_ceil(few)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn fixed(centers: &[[f64; 3]], radii: &[f64], n: usize) -> Cavity {
        Cavity::new(centers, radii, n, &Orientation::fixed(centers))
    }

    /// The charges of a sphere with the same charge everywhere have the energy they should, ½ q²/R: this defines the
    /// exponents of every rule.
    #[test]
    fn exponents_give_an_evenly_charged_sphere_its_energy() {
        for &(n, _) in EXPONENTS {
            let c = fixed(&[[0.1, 0.2, 0.3]], &[2.5], n);
            assert_eq!(c.len(), n);
            let q: Vec<f64> = (0..n).map(|i| c.area(i) / (4.0 * PI * 2.5 * 2.5)).collect();
            let s = crate::solvent::surface::coulomb(&c);
            let energy: f64 = (0..n).map(|i| (0..n).map(|j| q[i] * s[(i, j)] * q[j]).sum::<f64>()).sum::<f64>();
            let error = energy * 2.5 - 1.0;
            println!("{n}: {error:.1e}");
            assert!(error.abs() < 3e-6, "{n}: {error:e}");
        }
    }

    #[test]
    fn switching_derivatives_are_those_of_the_shares() {
        let centers = |x: f64| [[0.0; 3], [2.1 + x, 0.3, 0.0], [0.2, -2.0, 1.0]];
        let radii = [2.3, 2.6, 3.4];
        let c = fixed(&centers(0.0), &radii, 194);
        let mut some = 0;
        for i in 0..c.len() {
            let all = c.covering(i);
            let product: f64 = all.iter().map(|(_, f)| f[0]).product();
            assert!((product - c.outside[i]).abs() < 1e-14);
            for (b, [f, d1, d2]) in all {
                let (start, width) = shell(radii[b], 194);
                let r = distance(&c.points[i], &c.centers[b]);
                let at = |h: f64| switch((r + h - start) / width);
                let h = 1e-4;
                let (p, m) = (at(h)[0], at(-h)[0]);
                assert!(((p - m) / (2.0 * h) - d1).abs() < 1e-5 && ((p + m - 2.0 * f) / (h * h) - d2).abs() < 1e-2);
                some += 1;
            }
        }
        assert!(some > 20);
    }

    /// The area of two spheres that overlap, whose exact value is known, at every number of points.
    #[test]
    fn areas_approach_the_exact_ones() {
        let (a, b) = (3.2f64, 2.6f64);
        for d in [1.0, 2.0, 2.9, 4.1, 5.5, 6.0] {
            let exact = if d >= a + b {
                4.0 * PI * (a * a + b * b)
            } else {
                // What a sphere loses is a cap.
                let cap = |r: f64, s: f64| 2.0 * PI * r * (r - (d * d + r * r - s * s) / (2.0 * d));
                4.0 * PI * (a * a + b * b) - cap(a, b) - cap(b, a)
            };
            for (n, tolerance) in [(110, 2e-2), (302, 1e-2), (770, 5e-3)] {
                let c = fixed(
                    &[[0.0; 3], [0.31 * d, -0.44 * d, d * (1.0f64 - 0.31 * 0.31 - 0.44 * 0.44).sqrt()]],
                    &[a, b],
                    n,
                );
                let area: f64 = c.areas().iter().sum();
                println!("{d} {n}: {area:.4} {exact:.4} {:.1e}", area / exact - 1.0);
                assert!((area / exact - 1.0).abs() < tolerance, "{d} {n}: {area} {exact}");
            }
        }
    }

    #[test]
    fn the_number_of_points_is_estimated() {
        let centers: Vec<[f64; 3]> = (0..12).map(|i| [2.4 * i as f64, (i % 2) as f64 * 1.6, 0.0]).collect();
        let radii: Vec<f64> = (0..12).map(|i| 2.2 + 0.15 * (i % 4) as f64).collect();
        for n in [110, 302, 590] {
            let (guess, is) = (Cavity::count(&centers, &radii, n) as f64, fixed(&centers, &radii, n).len() as f64);
            assert!((guess / is - 1.0).abs() < 0.15, "{n}: {guess} {is}");
        }
    }
}
