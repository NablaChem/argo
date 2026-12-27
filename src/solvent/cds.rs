//! The part of SMD that is not the polarization of the solvent by the charges of the molecule: what it costs to make
//! room in the solvent, dispersion and changes of the solvent's structure nearby (CDS). An energy per area, which
//! depends on the elements and, smoothly, on their neighbours:
//!
//! E = Σ_k (σ_k + σ_M) A_k,
//!
//! with A_k the area of atom k that the solvent can reach. Also the radii of the atoms in the cavity. All of it with
//! the parameters of Marenich, Cramer and Truhlar, J. Phys. Chem. B 113, 6378 (2009).
//!
//! The reference program (PySCF, `tests/solvent`) agrees with this to all digits for the same solvent descriptors and
//! points. The authors' own code has the exact area; here, as in PySCF, it is a sum over points of the smooth
//! [`Cavity`], so that its derivatives are smooth too (see [`POINTS`]).

use std::iter::Sum;
use std::ops::{Add, Mul, Sub};

use faer::Mat;

use super::Solvent;
use super::cavity::Cavity;
use super::orientation::Orientation;
use super::surface::add_block;
use crate::input::{ANGSTROM_PER_BOHR, atomic_number};
use crate::papers::{Paper, used};

/// kcal/mol per hartree, as the parameters were fitted with it.
const KCAL: f64 = 627.509451;

/// What the radius of the atoms is larger by where the area is taken (Å).
const REACH: f64 = 0.4;

/// Points per sphere for the areas, at every accuracy level: the energy must not depend on the level, and they cost
/// nothing next to those of the polarization. It changes by up to 0.03 kcal/mol from 434 points and 0.02 to 770, far
/// below what the model is good for (`tests/solvent`; the test below prints it). The same as in PySCF, to compare.
pub const POINTS: usize = 590;

/// Van der Waals radii (Å) of the elements from hydrogen: A. Bondi, J. Phys. Chem. 68, 441 (1964), and for other main
/// group elements M. Mantina et al., J. Phys. Chem. A 113, 5806 (2009). 0: none known.
#[rustfmt::skip]
const BONDI: [f64; 92] = [
    1.20, 1.40, 1.82, 1.53, 1.92, 1.70, 1.55, 1.52, 1.47, 1.54, 2.27, 1.73, 1.84, 2.10, 1.80, 1.80, 1.75, 1.88,
    2.75, 2.31, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.63, 1.40, 1.39, 1.87, 2.11, 1.85, 1.90, 1.85, 2.02,
    3.03, 2.49, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.63, 1.72, 1.58, 1.93, 2.17, 2.06, 2.06, 1.98, 2.16,
    3.43, 2.68, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 1.75, 1.66, 1.55, 1.96, 2.02, 2.07, 1.97, 2.02, 2.20, 3.48, 2.83, 0.0, 0.0, 0.0, 1.86,
];

/// The radius (Å) of an element without one.
const UNKNOWN: f64 = 2.0;

fn bondi(z: usize) -> f64 {
    BONDI.get(z - 1).copied().filter(|&r| r > 0.0).unwrap_or(UNKNOWN)
}

/// The radius (Å) of the sphere of element `z` in the cavity, in a solvent of acidity `alpha`: SMD's own for the
/// elements it was fitted for, else that of van der Waals. Bromine and iodine have those of E. Engelage et al., Chem.
/// Eur. J. 24, 15983 (2018).
fn coulomb_radius(z: usize, alpha: f64) -> f64 {
    match z {
        1 => 1.20,
        6 => 1.85,
        7 => 1.89,
        8 => 1.52 + 1.8 * (0.43 - alpha).max(0.0),
        9 => 1.73,
        14 => 2.47,
        15 => 2.12,
        16 => 2.49,
        17 => 2.38,
        35 => 2.60,
        53 => 2.74,
        _ => bondi(z),
    }
}

/// The radii (bohr) of the cavity's spheres for atoms of nuclear charges `z`. (Plans ask for them too, so they mark no
/// paper as used.)
pub fn cavity_radii(z: &[u32], solvent: &Solvent) -> Vec<f64> {
    z.iter().map(|&z| coulomb_radius(z as usize, solvent.alpha) / ANGSTROM_PER_BOHR).collect()
}

/// The elements of `symbols` that SMD has no parameters for, each once: their radii are guessed, and nothing is added
/// for the area they expose.
pub fn without_parameters(symbols: &[String]) -> Vec<&str> {
    const KNOWN: [u32; 11] = [1, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53];
    let mut out: Vec<&str> = Vec::new();
    for s in symbols.iter().filter(|s| !KNOWN.contains(&atomic_number(s).expect("validated"))) {
        if !out.contains(&s.as_str()) {
            out.push(s);
        }
    }
    out
}

/// Which surface tension: that of an element, or what neighbours of another one add to it.
#[derive(Clone, Copy, PartialEq)]
enum Of {
    Atom(u32),
    /// Element, neighbour.
    Bond(u32, u32),
    /// Nitrogen at the end of a triple bond to carbon.
    Nitrile,
}

/// Surface tensions in water (cal/mol/Å²).
const WATER: [(Of, f64); 13] = [
    (Of::Atom(1), 48.69),
    (Of::Atom(6), 129.74),
    (Of::Bond(1, 6), -60.77),
    (Of::Bond(6, 6), -72.95),
    (Of::Bond(8, 6), 68.69),
    (Of::Bond(7, 6), -48.22),
    (Of::Nitrile, 84.10),
    (Of::Bond(8, 7), 121.98),
    (Of::Atom(9), 38.18),
    (Of::Atom(17), 9.82),
    (Of::Atom(35), -8.72),
    (Of::Atom(16), -9.10),
    (Of::Bond(8, 15), 68.85),
];

/// Those in other solvents, times n, α and β.
const OTHERS: [(Of, [f64; 3]); 18] = [
    (Of::Atom(6), [58.10, 48.10, 32.87]),
    (Of::Bond(1, 6), [-36.37, 0.0, 0.0]),
    (Of::Bond(6, 6), [-62.05, 0.0, 0.0]),
    (Of::Atom(8), [-17.56, 193.06, -43.79]),
    (Of::Bond(1, 8), [-19.39, 0.0, 0.0]),
    (Of::Bond(8, 6), [-15.70, 95.99, 0.0]),
    (Of::Atom(7), [32.62, 0.0, 0.0]),
    (Of::Bond(6, 7), [-99.76, 152.20, 0.0]),
    (Of::Atom(17), [-24.31, 0.0, 0.0]),
    (Of::Atom(35), [-35.42, 0.0, 0.0]),
    (Of::Atom(16), [-33.17, 0.0, 0.0]),
    (Of::Atom(14), [-18.04, 0.0, 0.0]),
    (Of::Bond(7, 6), [0.0, -41.00, 0.0]),
    (Of::Bond(8, 8), [0.0, 0.0, -128.16]),
    (Of::Bond(8, 7), [0.0, 0.0, 79.13]),
    (Of::Atom(1), [0.0; 3]),
    (Of::Atom(9), [0.0; 3]),
    (Of::Bond(8, 15), [0.0; 3]),
];

/// Those of the whole surface in solvents other than water, times γ, φ² and ψ².
const MOLECULE: [f64; 3] = [0.35, -4.19, -6.68];

fn tension(of: Of, solvent: &Solvent) -> f64 {
    if solvent.is_water() {
        return WATER.iter().find(|t| t.0 == of).map_or(0.0, |t| t.1);
    }
    let [n, a, b] = OTHERS.iter().find(|t| t.0 == of).map_or([0.0; 3], |t| t.1);
    n * solvent.n + a * solvent.alpha + b * solvent.beta
}

/// Where a bond between two elements ends: the distance and the width (Å) of [`bonded`]. None if no surface tension
/// asks for it.
fn reach(z: u32, neighbour: u32) -> Option<(f64, f64)> {
    let pair = (z.min(neighbour), z.max(neighbour));
    Some(match pair {
        (1, 6) | (1, 8) => (1.55, 0.3),
        (6, 6) | (6, 7) | (6, 9) => (1.84, 0.3),
        (6, 8) => (1.33, 0.1),
        (6, 15) | (6, 16) => (2.2, 0.3),
        (6, 17) => (2.1, 0.3),
        (6, 35) => (2.3, 0.3),
        (6, 53) => (2.6, 0.3),
        (7, 8) => (1.5, 0.3),
        (8, 8) => (1.8, 0.3),
        (8, 15) => (2.1, 0.3),
        _ => return None,
    })
}

/// Where the bond of a nitrile ends.
const NITRILE: (f64, f64) = (1.225, 0.065);

/// Numbers the surface tensions are computed with: plain ones, and those that carry a derivative.
trait Number: Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Sum {
    fn of(x: f64) -> Self;
    fn value(self) -> f64;
    /// f(self), from its value and derivative there.
    fn map(self, value: f64, slope: f64) -> Self;

    fn times(self, x: f64) -> Self {
        self * Self::of(x)
    }

    fn inverse(self) -> Self {
        let x = 1.0 / self.value();
        self.map(x, -x * x)
    }

    fn exp(self) -> Self {
        let x = self.value().exp();
        self.map(x, x)
    }

    fn sqrt(self) -> Self {
        let x = self.value().sqrt();
        self.map(x, 0.5 / x)
    }

    /// self^n for self ≥ 0; at 0 it does not change.
    fn powf(self, n: f64) -> Self {
        let x = self.value();
        self.map(x.powf(n), if x > 0.0 { n * x.powf(n - 1.0) } else { 0.0 })
    }
}

impl Number for f64 {
    fn of(x: f64) -> f64 {
        x
    }
    fn value(self) -> f64 {
        self
    }
    fn map(self, value: f64, _: f64) -> f64 {
        value
    }
}

/// A number and its derivative with respect to one coordinate.
#[derive(Clone, Copy)]
struct Moving {
    x: f64,
    slope: f64,
}

impl Number for Moving {
    fn of(x: f64) -> Moving {
        Moving { x, slope: 0.0 }
    }
    fn value(self) -> f64 {
        self.x
    }
    fn map(self, value: f64, slope: f64) -> Moving {
        Moving { x: value, slope: slope * self.slope }
    }
}

impl Add for Moving {
    type Output = Moving;
    fn add(self, b: Moving) -> Moving {
        Moving { x: self.x + b.x, slope: self.slope + b.slope }
    }
}

impl Sub for Moving {
    type Output = Moving;
    fn sub(self, b: Moving) -> Moving {
        Moving { x: self.x - b.x, slope: self.slope - b.slope }
    }
}

impl Mul for Moving {
    type Output = Moving;
    fn mul(self, b: Moving) -> Moving {
        Moving { x: self.x * b.x, slope: self.x * b.slope + self.slope * b.x }
    }
}

impl Sum for Moving {
    fn sum<I: Iterator<Item = Moving>>(all: I) -> Moving {
        all.fold(Moving::of(0.0), |a, b| a + b)
    }
}

/// The distance (Å) of atoms `i` and `j` at `at` (bohr).
fn distance<T: Number>(at: &[[T; 3]], i: usize, j: usize) -> T {
    let square = |k: usize| (at[i][k] - at[j][k]) * (at[i][k] - at[j][k]);
    (0..3).map(square).sum::<T>().sqrt().times(ANGSTROM_PER_BOHR)
}

/// How much two atoms at distance `r` are bonded: smoothly down to 0 at `end` + `width`.
fn bonded<T: Number>(r: T, (end, width): (f64, f64)) -> T {
    if r.value() < end + width { (r - T::of(end + width)).inverse().times(width).exp() } else { T::of(0.0) }
}

/// The surface tension of every atom (cal/mol/Å²), that of the whole molecule included. `at` in bohr.
pub fn tensions(z: &[u32], at: &[[f64; 3]], solvent: &Solvent) -> Vec<f64> {
    tensions_of(z, at, solvent)
}

fn tensions_of<T: Number>(z: &[u32], at: &[[T; 3]], solvent: &Solvent) -> Vec<T> {
    let r = |i: usize, j: usize| distance(at, i, j);
    let bond = |i: usize, j: usize| reach(z[i], z[j]).map_or(T::of(0.0), |b| bonded(r(i, j), b));
    let neighbours = |i: usize, element: u32| (0..z.len()).filter(move |&j| j != i && z[j] == element);
    let bonds = |i: usize, element: u32| neighbours(i, element).map(|j| bond(i, j)).sum::<T>();
    let whole = if solvent.is_water() {
        0.0
    } else {
        let [gamma, phi, psi] = MOLECULE;
        gamma * solvent.gamma + phi * solvent.phi.powi(2) + psi * solvent.psi.powi(2)
    };
    let of = |i: usize| {
        let to = |element: u32| T::of(tension(Of::Bond(z[i], element), solvent));
        let more = match z[i] {
            1 => to(6) * bonds(i, 6) + to(8) * bonds(i, 8),
            6 => to(6) * bonds(i, 6) + to(7) * bonds(i, 7) * bonds(i, 7),
            7 => {
                // Weighted by what else is at the carbon.
                let others =
                    |j: usize| (0..z.len()).filter(|&k| k != i && k != j).map(|k| carbon(j, k, z, &r)).sum::<T>();
                let sum: T = neighbours(i, 6).map(|j| bond(i, j) * others(j) * others(j)).sum();
                let triple: T = neighbours(i, 6).map(|j| bonded(r(i, j), NITRILE)).sum();
                to(6) * sum.powf(1.3) + triple.times(tension(Of::Nitrile, solvent))
            }
            8 => [6, 7, 8, 15].map(|e| to(e) * bonds(i, e)).into_iter().sum(),
            _ => T::of(0.0),
        };
        more + T::of(tension(Of::Atom(z[i]), solvent) + whole)
    };
    (0..z.len()).map(of).collect()
}

/// How much atom `k` is bonded to the carbon `j`, as the nitrogen next to it counts it.
fn carbon<T: Number>(j: usize, k: usize, z: &[u32], r: &impl Fn(usize, usize) -> T) -> T {
    carbon_reach(z[k]).map_or(T::of(0.0), |b| bonded(r(j, k), b))
}

/// [`reach`] of a carbon and element `z` in [`carbon`]. Oxygen is taken like carbon and nitrogen here, not by its own,
/// narrower limit.
fn carbon_reach(z: u32) -> Option<(f64, f64)> {
    if z == 8 { Some((1.84, 0.3)) } else { reach(6, z) }
}

/// The surface the solvent can reach, its grids turned like `turned`.
pub fn accessible(z: &[u32], at: &[[f64; 3]], points: usize, turned: &Orientation) -> Cavity {
    let radii: Vec<f64> = z.iter().map(|&z| (bondi(z as usize) + REACH) / ANGSTROM_PER_BOHR).collect();
    Cavity::new(at, &radii, points, turned)
}

/// The energy (hartree) of atoms of nuclear charges `z` at `at` (bohr), with the areas of a sum over `points` points per
/// atom.
pub fn energy(z: &[u32], at: &[[f64; 3]], solvent: &Solvent, points: usize, turned: &Orientation) -> f64 {
    used(&[Paper::Marenich2009]);
    let areas = accessible(z, at, points, turned).areas();
    let sum: f64 = tensions(z, at, solvent).iter().zip(&areas).map(|(t, a)| t * a).sum();
    sum * UNIT
}

/// hartree per bohr² of cal/mol/Å².
const UNIT: f64 = ANGSTROM_PER_BOHR * ANGSTROM_PER_BOHR / 1000.0 / KCAL;

/// The derivative of [`bonded`] with the distance.
fn unbonding<T: Number>(r: T, (end, width): (f64, f64)) -> T {
    if r.value() < end + width {
        let left = (r - T::of(end + width)).inverse();
        (left * left * left.times(width).exp()).times(-width)
    } else {
        T::of(0.0)
    }
}

/// The derivatives (atoms × directions, per bohr) of the sum of [`tensions`], each times its `areas`.
fn tension_derivatives<T: Number>(z: &[u32], at: &[[T; 3]], solvent: &Solvent, areas: &[T]) -> Vec<[T; 3]> {
    let n = z.len();
    let r = |i: usize, j: usize| distance(at, i, j);
    let mut out = vec![[T::of(0.0); 3]; n];
    // `slope` per Å of the distance of i and j.
    let mut pull = |i: usize, j: usize, slope: T| {
        let scale = (slope * r(i, j).inverse()).times(ANGSTROM_PER_BOHR * ANGSTROM_PER_BOHR);
        for k in 0..3 {
            let x = scale * (at[i][k] - at[j][k]);
            out[i][k] = out[i][k] + x;
            out[j][k] = out[j][k] - x;
        }
    };
    let neighbours = |i: usize, element: u32| (0..n).filter(move |&j| j != i && z[j] == element);
    for i in 0..n {
        let to = |element: u32| areas[i].times(tension(Of::Bond(z[i], element), solvent));
        // The derivative of the tension with the number of bonds to an element.
        let bonds = |element: u32| -> T {
            let of = |b| neighbours(i, element).map(|j| bonded(r(i, j), b)).sum();
            reach(z[i], element).map_or(T::of(0.0), of)
        };
        let linear: Vec<(u32, T)> = match z[i] {
            1 => vec![(6, to(6)), (8, to(8))],
            6 => vec![(6, to(6)), (7, (to(7) * bonds(7)).times(2.0))],
            8 => [6, 7, 8, 15].map(|e| (e, to(e))).to_vec(),
            _ => Vec::new(),
        };
        for (element, slope) in linear {
            let Some(b) = reach(z[i], element) else { continue };
            // (Those beyond have none, and may be many.)
            for j in neighbours(i, element).filter(|&j| r(i, j).value() < b.0 + b.1) {
                pull(i, j, slope * unbonding(r(i, j), b));
            }
        }
        if z[i] != 7 {
            continue;
        }
        let Some(b) = reach(7, 6) else { continue };
        let others = |j: usize| (0..n).filter(move |&k| k != i && k != j);
        // Per carbon: how much it is bonded, and to what else.
        let carbons: Vec<(usize, T, T)> =
            neighbours(i, 6).map(|j| (j, bonded(r(i, j), b), others(j).map(|k| carbon(j, k, z, &r)).sum())).collect();
        let sum: T = carbons.iter().map(|&(_, bond, more)| bond * more * more).sum();
        let slope = (to(6) * sum.powf(0.3)).times(1.3);
        for (j, bond, more) in carbons {
            let nitrile = (areas[i] * unbonding(r(i, j), NITRILE)).times(tension(Of::Nitrile, solvent));
            pull(i, j, slope * more * more * unbonding(r(i, j), b) + nitrile);
            for k in others(j) {
                if let Some(b) = carbon_reach(z[k]) {
                    pull(j, k, (slope * bond * more * unbonding(r(j, k), b)).times(2.0));
                }
            }
        }
    }
    out
}

/// The derivatives of [`energy`] (atoms × directions, hartree/bohr).
pub fn gradient(z: &[u32], at: &[[f64; 3]], solvent: &Solvent, points: usize, turned: &Orientation) -> Vec<[f64; 3]> {
    used(&[Paper::Marenich2009]);
    let mut out = gradient_at_rest(z, at, solvent, &accessible(z, at, points, turned));
    turned.turn(&mut out);
    out
}

/// That with grids that do not turn, on `surface`.
fn gradient_at_rest(z: &[u32], at: &[[f64; 3]], solvent: &Solvent, surface: &Cavity) -> Vec<[f64; 3]> {
    let tensions = tensions(z, at, solvent);
    let mut out = tension_derivatives(z, at, solvent, &surface.areas());
    for i in 0..surface.len() {
        for (atom, d) in surface.outside_derivatives(i) {
            let scale = tensions[surface.atoms[i]] * surface.whole[i];
            (0..3).for_each(|k| out[atom][k] += scale * d[k]);
        }
    }
    out.as_flattened_mut().iter_mut().for_each(|x| *x *= UNIT);
    out
}

/// The second derivatives of [`energy`] (coordinates × coordinates, hartree/bohr²): those of the areas, and for every
/// coordinate how the tensions and their derivatives change with it.
pub fn hessian(z: &[u32], at: &[[f64; 3]], solvent: &Solvent, points: usize, turned: &Orientation) -> Mat<f64> {
    used(&[Paper::Marenich2009]);
    let (surface, tensions) = (accessible(z, at, points, turned), tensions(z, at, solvent));
    let nx = 3 * z.len();
    let mut out = Mat::<f64>::zeros(nx, nx);
    // Atoms × coordinates.
    let mut slopes = Mat::<f64>::zeros(z.len(), nx);
    for i in 0..surface.len() {
        let own = surface.atoms[i];
        for (atom, d) in surface.outside_derivatives(i) {
            (0..3).for_each(|k| slopes[(own, 3 * atom + k)] += surface.whole[i] * d[k]);
        }
        let scale = tensions[own] * surface.whole[i];
        for (a, b, d) in surface.outside_second_derivatives(i) {
            add_block(&mut out, a, b, |k, l| scale * d[k][l]);
        }
    }
    let areas = surface.areas();
    let columns = crate::par::map(nx, |y| {
        let mut moving: Vec<[Moving; 3]> = at.iter().map(|r| r.map(Moving::of)).collect();
        moving[y / 3][y % 3].slope = 1.0;
        let areas: Vec<Moving> = (0..z.len()).map(|i| Moving { x: areas[i], slope: slopes[(i, y)] }).collect();
        let first = tension_derivatives(z, &moving, solvent, &areas);
        let tensions = tensions_of(z, &moving, solvent);
        let of = |x: usize| {
            let rest: f64 = tensions.iter().enumerate().map(|(i, t)| t.slope * slopes[(i, x)]).sum();
            first[x / 3][x % 3].slope + rest
        };
        (0..nx).map(of).collect::<Vec<f64>>()
    });
    let mut out = Mat::from_fn(nx, nx, |x, y| UNIT * (out[(x, y)] + columns[y][x]));
    turned.turn_second(&gradient_at_rest(z, at, solvent, &surface), &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference;
    use crate::solvent::orientation::Frame;

    /// The energy and the area of every reference case, for the same points; and how far the points matter.
    #[test]
    fn the_cds_energy_is_that_of_the_reference() {
        for case in reference::load("solvent") {
            let request = case.request();
            let (z, at) = (request.molecule.charges(), &request.molecule.coords_bohr);
            let solvent = request.solvent.unwrap();
            let turned = &Orientation::fixed(at);
            let e = energy(&z, at, solvent, 590, turned);
            let area: f64 = accessible(&z, at, 590, turned).areas().iter().sum::<f64>() * ANGSTROM_PER_BOHR.powi(2);
            for (property, value) in [("cds", e), ("accessible_area", area)] {
                let expected = case.value(property, "pyscf");
                let tolerance = reference::tolerance(property, expected);
                assert!((value - expected).abs() < tolerance, "{}: {property} {value} {expected}", case.name);
            }
            let by_points: Vec<String> = [302, 434, 590, 770]
                .iter()
                .map(|&n| format!("{:.4}", KCAL * energy(&z, at, solvent, n, turned)))
                .collect();
            println!("{:<50} {} kcal/mol", case.name, by_points.join(" "));
        }
    }

    /// The reference cases, and atoms of all elements where bonds are half broken.
    fn cases() -> Vec<(String, Vec<u32>, Vec<[f64; 3]>)> {
        let mut cases: Vec<(String, Vec<u32>, Vec<[f64; 3]>)> = (reference::load("solvent").iter())
            .map(|c| (c.name.clone(), c.request().molecule.charges(), c.request().molecule.coords_bohr.clone()))
            .collect();
        // Every two elements at the end of a bond, a nitrogen, carbon and oxygen next to them.
        let elements = [1, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53];
        for (i, &a) in elements.iter().enumerate() {
            for &b in &elements[..=i] {
                let at = [[0.0; 3], [2.9, 0.3, -0.2], [-1.1, 2.4, 0.3], [1.1, 0.8, 2.6], [3.9, 2.5, 1.0]];
                cases.push((format!("{a}-{b}"), vec![a, b, 7, 6, 8], at.to_vec()));
            }
        }
        cases
    }

    /// The Hessian is the derivative of the gradient, and symmetric.
    #[test]
    fn the_hessian_is_the_derivative_of_the_gradient() {
        let solvents = ["water", "methanol", "dimethylsulfoxide"].map(|s| crate::solvent::named(s).unwrap());
        for (name, z, at) in cases() {
            let frame = Frame::At(at.clone().into());
            let turned = |at: &[[f64; 3]]| Orientation::of(&z, at, &frame);
            for solvent in solvents {
                let found = hessian(&z, &at, solvent, 110, &turned(&at));
                assert!((&found - found.transpose()).norm_max() < 1e-14, "{name}");
                assert!(found.norm_max() > 1e-5, "{name}");
                for y in 0..3 * z.len() {
                    let g = |h: f64| {
                        let mut at = at.clone();
                        at[y / 3][y % 3] += h;
                        gradient(&z, &at, solvent, 110, &turned(&at)).concat()
                    };
                    let h = 2e-4;
                    let [p, m, pp, mm] = [h, -h, 2.0 * h, -2.0 * h].map(g);
                    for x in 0..3 * z.len() {
                        let expected = (8.0 * (p[x] - m[x]) - pp[x] + mm[x]) / (12.0 * h);
                        let off = (found[(x, y)] - expected).abs();
                        assert!(off < 2e-7, "{name} {} {x} {y}: {} {expected}", solvent.name, found[(x, y)]);
                    }
                }
            }
        }
    }

    /// The gradient is the derivative of the energy for all elements, in water and others, also where bonds are half broken.
    #[test]
    fn the_gradient_is_the_derivative_of_the_energy() {
        let solvents = ["water", "methanol", "dimethylsulfoxide"].map(|s| crate::solvent::named(s).unwrap());
        for (name, z, at) in cases() {
            let frame = Frame::At(at.clone().into());
            let turned = |at: &[[f64; 3]]| Orientation::of(&z, at, &frame);
            for solvent in solvents {
                let g = gradient(&z, &at, solvent, 110, &turned(&at));
                let largest = g.as_flattened().iter().fold(0.0f64, |m, x| m.max(x.abs()));
                assert!(largest > 1e-5, "{name}");
                for x in 0..3 * z.len() {
                    let e = |h: f64| {
                        let mut at = at.clone();
                        at[x / 3][x % 3] += h;
                        energy(&z, &at, solvent, 110, &turned(&at))
                    };
                    let h = 1e-3;
                    let expected = (8.0 * (e(h) - e(-h)) - e(2.0 * h) + e(-2.0 * h)) / (12.0 * h);
                    let found = g[x / 3][x % 3];
                    assert!((found - expected).abs() < 1e-8, "{name} {} {x}: {found} {expected}", solvent.name);
                }
                for k in 0..3 {
                    assert!(g.iter().map(|g| g[k]).sum::<f64>().abs() < 1e-14, "{name}");
                }
            }
        }
    }

    /// Bonds that break change it smoothly, and an atom far away adds its own.
    #[test]
    fn surface_tensions_are_smooth_in_the_distances() {
        let solvent = crate::solvent::named("methanol").unwrap();
        let of = |x: f64| tensions(&[6, 8, 1], &[[0.0; 3], [x, 0.0, 0.0], [x + 1.8, 0.0, 0.0]], solvent);
        let mut last = of(2.0);
        for i in 1..4000 {
            let next = of(2.0 + 1e-3 * i as f64);
            assert!(next.iter().zip(&last).all(|(a, b)| (a - b).abs() < 1.0), "{i}");
            last = next;
        }
        let alone = tensions(&[6], &[[0.0; 3]], solvent);
        assert_eq!(last[0], alone[0]);
    }

    #[test]
    fn elements_without_parameters_are_named() {
        let symbols = |s: &str| s.split(' ').map(String::from).collect::<Vec<_>>();
        assert!(without_parameters(&symbols("H C N O F Si P S Cl Br I")).is_empty());
        assert_eq!(without_parameters(&symbols("Na C Na Fe")), ["Na", "Fe"]);
        let solvent = crate::solvent::named("water").unwrap();
        // They have a radius all the same.
        assert!(cavity_radii(&[11, 26, 79, 96], solvent).iter().all(|r| (2.0..5.0).contains(r)));
        assert_eq!(tensions(&[26], &[[0.0; 3]], solvent), [0.0]);
    }
}
