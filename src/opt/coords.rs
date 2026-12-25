//! Redundant internal coordinates: their values and derivatives, and which of them a geometry gets
//! (Pulay, Fogarasi 1992; Peng, Ayala, Schlegel, Frisch 1996).
//!
//! Bonds come from covalent radii; molecules and atoms that are not bonded are connected by contacts,
//! which are treated as bonds from there on. Every bond is a coordinate, and every angle and every
//! torsion of bonds. An angle near 180° has no direction to bend in and is replaced by two bends
//! perpendicular to its axis; torsions about it do not exist, and are those of the groups at the ends
//! of the linear chain instead.
//!
//! What is bonded or linear depends on what it was before (hysteresis), so that a geometry at a limit
//! does not change its coordinates back and forth.

use crate::papers::{Paper, used};
use faer::Mat;

use super::constraints;
use super::dual::{self, Dual, constant, position};
use super::linalg::{V3, angle, at, cross3, deflated, distance, dot, eigen, extend, perpendicular, sub3, unit3};
use super::{Constraint, Internal};

const BOHR: f64 = 0.529177210903;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Primitive {
    Distance(usize, usize),
    /// At the middle atom.
    Angle(usize, usize, usize),
    /// Bend of a (nearly) linear angle along a fixed direction perpendicular to it.
    LinearBend(usize, usize, usize, V3),
    /// About the axis of the two middle atoms, bonded or the ends of a linear chain.
    Dihedral(usize, usize, usize, usize),
    /// Volume of the unit vectors from the first atom to three neighbours: 0 where it is flat.
    OutOfPlane(usize, usize, usize, usize),
    Component(usize, usize),
}

/// The derivative of a coordinate: `n` atoms, and with respect to the position of each.
#[derive(Clone, Copy, Debug)]
pub struct Row {
    pub atoms: Atoms,
    pub d: [V3; 4],
}

/// The atoms of a coordinate, as a slice.
#[derive(Clone, Copy, Debug)]
pub struct Atoms([usize; 4], usize);

impl std::ops::Deref for Atoms {
    type Target = [usize];
    fn deref(&self) -> &[usize] {
        &self.0[..self.1]
    }
}

impl Row {
    fn new(all: [usize; 4], n: usize, d: [f64; 12], scale: f64) -> Row {
        let d = std::array::from_fn(|a| std::array::from_fn(|k| scale * d[3 * a + k]));
        Row { atoms: Atoms(all, n), d }
    }

    pub fn scaled(mut self, t: f64) -> Row {
        self.d.iter_mut().flatten().for_each(|x| *x *= t);
        self
    }

    /// Row times a displacement.
    pub fn times(&self, dx: &[f64]) -> f64 {
        (0..self.atoms.len()).map(|a| (0..3).map(|k| self.d[a][k] * dx[3 * self.atoms[a] + k]).sum::<f64>()).sum()
    }

    /// out += t rowᵀ
    pub fn add_to(&self, t: f64, out: &mut [f64]) {
        for a in 0..self.atoms.len() {
            for k in 0..3 {
                out[3 * self.atoms[a] + k] += t * self.d[a][k];
            }
        }
    }

    pub fn dense(&self, n: usize) -> Vec<f64> {
        let mut out = vec![0.0; n];
        self.add_to(1.0, &mut out);
        out
    }

    /// m += t rowᵀ row
    fn add_outer(&self, t: f64, m: &mut Mat<f64>) {
        for (a, k) in (0..self.atoms.len()).flat_map(|a| (0..3).map(move |k| (a, k))) {
            for (b, l) in (0..self.atoms.len()).flat_map(|b| (0..3).map(move |l| (b, l))) {
                m[(3 * self.atoms[a] + k, 3 * self.atoms[b] + l)] += t * self.d[a][k] * self.d[b][l];
            }
        }
    }
}

impl Primitive {
    fn atoms(&self) -> ([usize; 4], usize) {
        match *self {
            Primitive::Distance(i, j) => ([i, j, 0, 0], 2),
            Primitive::Angle(i, j, k) | Primitive::LinearBend(i, j, k, _) => ([i, j, k, 0], 3),
            Primitive::Dihedral(i, j, k, l) | Primitive::OutOfPlane(i, j, k, l) => ([i, j, k, l], 4),
            Primitive::Component(i, _) => ([i, 0, 0, 0], 1),
        }
    }

    fn eval(&self, x: &[f64]) -> Dual {
        let (atoms, n) = self.atoms();
        let r: [dual::Vec3; 4] = std::array::from_fn(|s| position(if s < n { at(x, atoms[s]) } else { [0.0; 3] }, s));
        match *self {
            Primitive::Distance(..) => {
                let d = dual::sub(r[0], r[1]);
                dual::dot(d, d).sqrt()
            }
            Primitive::Angle(i, j, k) => {
                let (u, v) = (dual::sub(r[0], r[1]), dual::sub(r[2], r[1]));
                // The normal of the plane, held fixed: the angle is stationary in it. Collinear
                // atoms bend in any plane.
                let (a, b) = (unit3(sub3(at(x, i), at(x, j))), unit3(sub3(at(x, k), at(x, j))));
                let c = cross3(a, b);
                let w = if dot(&c, &c) > 1e-16 { unit3(c) } else { perpendicular(a) };
                dual::dot(constant(w), dual::cross(u, v)).atan2(dual::dot(u, v))
            }
            Primitive::LinearBend(.., e) => {
                let (u, v) = (dual::unit(dual::sub(r[0], r[1])), dual::unit(dual::sub(r[2], r[1])));
                dual::dot(constant(e), u) + dual::dot(constant(e), v)
            }
            Primitive::Dihedral(..) => {
                let (b1, b2, b3) = (dual::sub(r[1], r[0]), dual::sub(r[2], r[1]), dual::sub(r[3], r[2]));
                let (n1, n2) = (dual::cross(b1, b2), dual::cross(b2, b3));
                (dual::dot(b1, n2) * dual::dot(b2, b2).sqrt()).atan2(dual::dot(n1, n2))
            }
            Primitive::OutOfPlane(..) => {
                let u: [dual::Vec3; 3] = std::array::from_fn(|s| dual::unit(dual::sub(r[s + 1], r[0])));
                dual::dot(u[0], dual::cross(u[1], u[2]))
            }
            Primitive::Component(_, k) => r[0][k],
        }
    }

    pub fn value(&self, x: &[f64]) -> f64 {
        self.eval(x).v
    }

    pub fn row(&self, x: &[f64]) -> Row {
        let (atoms, n) = self.atoms();
        Row::new(atoms, n, self.eval(x).d, 1.0)
    }

    /// a − b, the shorter way round for a torsion.
    pub fn difference(&self, a: f64, b: f64) -> f64 {
        let d = a - b;
        match self {
            Primitive::Dihedral(..) => d - std::f64::consts::TAU * (d / std::f64::consts::TAU).round(),
            _ => d,
        }
    }

    /// Whether the coordinate is well defined at `x`: torsions and plain angles need bent angles.
    fn sound(&self, x: &[f64]) -> bool {
        match *self {
            Primitive::Angle(i, j, k) => angle(x, i, j, k) < LIMIT,
            Primitive::Dihedral(i, j, k, l) => {
                let bent = |a: f64| a < LIMIT && a > std::f64::consts::PI - LIMIT;
                bent(angle(x, i, j, k)) && bent(angle(x, j, k, l))
            }
            Primitive::LinearBend(i, j, k, _) => angle(x, i, j, k) > 0.5 * std::f64::consts::PI,
            _ => true,
        }
    }

    /// The same coordinate, whatever the direction of a linear bend.
    fn same(&self, o: &Primitive) -> bool {
        match (self, o) {
            (Primitive::LinearBend(a, b, c, _), Primitive::LinearBend(d, e, f, _)) => (a, b, c) == (d, e, f),
            _ => self == o,
        }
    }
}

/// An angle counts as linear from the first value on, until it is below the second. No step may take
/// a plain angle beyond [`LIMIT`].
const LINEAR: [f64; 2] = [170.0 * std::f64::consts::PI / 180.0, 160.0 * std::f64::consts::PI / 180.0];
const LIMIT: f64 = 175.0 * std::f64::consts::PI / 180.0;

/// Atoms closer than the first value times the sum of their covalent radii are bonded, until they are
/// further apart than the second.
const BONDED: [f64; 2] = [1.3, 1.6];

/// Fragments are connected where they are no further apart than this many times the distance of either
/// to its nearest neighbour, by the atom pairs up to the second factor longer than their shortest.
const NEAR: f64 = 1.2;
const PAIRS: f64 = 1.15;
/// Contacts are kept until they are this many times as long as the shortest.
const KEPT: f64 = 1.5;

/// Smallest eigenvalue of BᵀB, internal motions only, that still counts as described.
const COMPLETE: f64 = 1e-7;

/// Covalent radii (Å; Cordero et al., Dalton Trans. 2832 (2008)), H to Cm.
#[rustfmt::skip]
const RADII: [f64; 96] = [
    0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58, 1.66, 1.41, 1.21, 1.11, 1.07, 1.05,
    1.02, 1.06, 2.03, 1.76, 1.70, 1.60, 1.53, 1.39, 1.39, 1.32, 1.26, 1.24, 1.32, 1.22, 1.22, 1.20,
    1.19, 1.20, 1.20, 1.16, 2.20, 1.95, 1.90, 1.75, 1.64, 1.54, 1.47, 1.46, 1.42, 1.39, 1.45, 1.44,
    1.42, 1.39, 1.39, 1.38, 1.39, 1.40, 2.44, 2.15, 2.07, 2.04, 2.03, 2.01, 1.99, 1.98, 1.98, 1.96,
    1.94, 1.92, 1.92, 1.89, 1.90, 1.87, 1.87, 1.75, 1.70, 1.62, 1.51, 1.44, 1.41, 1.36, 1.36, 1.32,
    1.45, 1.46, 1.48, 1.40, 1.50, 1.50, 2.60, 2.21, 2.15, 2.06, 2.00, 1.96, 1.90, 1.87, 1.80, 1.69,
];

/// Sum of the covalent radii of two elements (bohr).
pub fn bond_length(a: u32, b: u32) -> f64 {
    let r = |z: u32| RADII[(z.clamp(1, 96) - 1) as usize];
    (r(a) + r(b)) / BOHR
}

/// The curvature of the energy in the coordinates before anything is known about it.
#[derive(Clone)]
pub enum Stiffness {
    Diagonal(Vec<f64>),
    Matrix(Mat<f64>),
}

#[derive(Clone)]
pub struct Coords {
    pub primitives: Vec<Primitive>,
    /// Factor of every coordinate: torsions about the same axis count as one together.
    pub scale: Vec<f64>,
    pub stiffness: Stiffness,
    pub bonds: Vec<(usize, usize)>,
    pub contacts: Vec<(usize, usize)>,
}

/// Fragment of every atom and their number.
pub fn fragments(n: usize, bonds: &[(usize, usize)]) -> (Vec<usize>, usize) {
    let mut of: Vec<usize> = (0..n).collect();
    fn root(of: &mut [usize], mut i: usize) -> usize {
        while of[i] != i {
            of[i] = of[of[i]];
            i = of[i];
        }
        i
    }
    for &(i, j) in bonds {
        let (a, b) = (root(&mut of, i), root(&mut of, j));
        of[a.max(b)] = a.min(b);
    }
    let roots: Vec<usize> = (0..n).map(|i| root(&mut of, i)).collect();
    let mut names: Vec<usize> = roots.clone();
    names.sort_unstable();
    names.dedup();
    (roots.iter().map(|r| names.binary_search(r).unwrap()).collect(), names.len())
}

/// Contacts that connect the fragments: the shortest ones that connect all, and all others between
/// close fragments.
fn contacts(n: usize, x: &[f64], bonds: &[(usize, usize)], previous: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let (of, count) = fragments(n, bonds);
    if count == 1 {
        return Vec::new();
    }
    let mut nearest = Mat::from_fn(count, count, |_, _| f64::INFINITY);
    let pairs: Vec<(usize, usize, f64)> = (0..n)
        .flat_map(|j| (0..j).map(move |i| (i, j)))
        .filter(|&(i, j)| of[i] != of[j])
        .map(|(i, j)| (i, j, distance(x, i, j)))
        .collect();
    for &(i, j, r) in &pairs {
        let (a, b) = (of[i], of[j]);
        nearest[(a, b)] = nearest[(a, b)].min(r);
        nearest[(b, a)] = nearest[(a, b)];
    }
    // Known contacts stay as long as they still connect everything and none is far longer than another
    // one between the same fragments would be.
    let near = |&(i, j): &(usize, usize)| of[i] != of[j] && distance(x, i, j) <= KEPT * nearest[(of[i], of[j])];
    if previous.iter().all(near) {
        let edges: Vec<(usize, usize)> = bonds.iter().chain(previous).copied().collect();
        if fragments(n, &edges).1 == 1 {
            return previous.to_vec();
        }
    }
    let closest: Vec<f64> =
        (0..count).map(|a| nearest.col_as_slice(a).iter().fold(f64::INFINITY, |m, &r| m.min(r))).collect();
    let mut edges: Vec<(usize, usize)> = (0..count).flat_map(|b| (0..b).map(move |a| (a, b))).collect();
    edges.sort_by(|&p, &q| nearest[p].total_cmp(&nearest[q]));
    let mut joined: Vec<(usize, usize)> = Vec::new();
    for (a, b) in edges {
        let group = fragments(count, &joined).0;
        if group[a] != group[b] || nearest[(a, b)] <= NEAR * closest[a].max(closest[b]) {
            joined.push((a, b));
        }
    }
    let joined = |i: usize, j: usize| joined.contains(&(of[i].min(of[j]), of[i].max(of[j])));
    pairs
        .iter()
        .filter(|&&(i, j, r)| joined(i, j) && r <= PAIRS * nearest[(of[i], of[j])])
        .map(|p| (p.0, p.1))
        .collect()
}

/// The force constants of Fischer and Almlöf (J. Phys. Chem. 96, 9768 (1992)) for bonds, angles and torsions; contacts are soft.
mod constants {
    /// r and its value from covalent radii.
    pub fn bond(r: f64, ideal: f64, contact: bool) -> f64 {
        let k = 0.3601 * (-1.944 * (r - ideal)).exp();
        if contact { k.clamp(2e-3, 0.1) } else { k.clamp(0.05, 1.0) }
    }

    pub fn angle(r: [f64; 2], ideal: [f64; 2], contact: bool) -> f64 {
        if contact {
            return 0.015;
        }
        let k = 0.089 + 0.11 * (ideal[0] * ideal[1]).powf(0.42) * (-0.44 * (r[0] + r[1] - ideal[0] - ideal[1])).exp();
        k.clamp(0.05, 0.6)
    }

    /// Of all torsions about one bond, `others` bonds at its ends.
    pub fn torsion(r: f64, ideal: f64, others: usize, contact: bool) -> f64 {
        if contact {
            return 4e-3;
        }
        let k = 0.0015 + 14.0 * (others as f64).powf(0.57) / (r * ideal).powi(4) * (-2.85 * (r - ideal)).exp();
        k.clamp(4e-3, 0.15)
    }

    pub const OUT_OF_PLANE: f64 = 0.05;
}

impl Coords {
    /// Cartesian coordinates, each a coordinate of its own.
    pub fn cartesian(n: usize, hessian: Mat<f64>) -> Coords {
        let primitives: Vec<_> = (0..n).flat_map(|i| (0..3).map(move |k| Primitive::Component(i, k))).collect();
        Coords {
            scale: vec![1.0; primitives.len()],
            primitives,
            stiffness: Stiffness::Matrix(hessian),
            bonds: Vec::new(),
            contacts: Vec::new(),
        }
    }

    pub fn build(charges: &[u32], x: &[f64], constraints: &[Constraint], previous: Option<&Coords>) -> Coords {
        let n = charges.len();
        used(&[Paper::PulayFogarasi1992, Paper::Peng1996, Paper::FischerAlmlof1992]);
        let was_bonded = |i: usize, j: usize| previous.is_some_and(|p| p.bonds.contains(&(i, j)));
        let ideal = |i: usize, j: usize| bond_length(charges[i], charges[j]);
        let bonds: Vec<(usize, usize)> = (0..n)
            .flat_map(|j| (0..j).map(move |i| (i, j)))
            .filter(|&(i, j)| distance(x, i, j) < BONDED[was_bonded(i, j) as usize] * ideal(i, j))
            .collect();
        let contacts = contacts(n, x, &bonds, previous.map_or(&[], |p| &p.contacts));
        let mut near: Vec<Vec<(usize, bool)>> = vec![Vec::new(); n];
        for (list, contact) in [(&bonds, false), (&contacts, true)] {
            for &(i, j) in list {
                near[i].push((j, contact));
                near[j].push((i, contact));
            }
        }
        let bends = |a: usize, b: usize, c: usize| {
            let known = previous.map_or(&[][..], |p| &p.primitives);
            known.iter().filter_map(move |p| match *p {
                Primitive::LinearBend(i, j, k, e) if (i, j, k) == (a, b, c) => Some(e),
                _ => None,
            })
        };
        let linear = |a: usize, b: usize, c: usize| {
            let was = bends(a.max(c), b, a.min(c)).next().is_some();
            angle(x, a, b, c) > LINEAR[was as usize]
        };

        let mut c = Coords {
            primitives: Vec::new(),
            scale: Vec::new(),
            stiffness: Stiffness::Diagonal(Vec::new()),
            bonds,
            contacts,
        };
        for (list, contact) in [(&c.bonds.clone(), false), (&c.contacts.clone(), true)] {
            for &(i, j) in list {
                c.push(Primitive::Distance(i, j), 1.0, constants::bond(distance(x, i, j), ideal(i, j), contact));
            }
        }
        for (j, neighbours) in near.iter().enumerate() {
            for (a, &(i, ci)) in neighbours.iter().enumerate() {
                for &(k, ck) in &neighbours[..a] {
                    let (i, k) = (i.max(k), i.min(k));
                    let stiff =
                        constants::angle([distance(x, i, j), distance(x, k, j)], [ideal(i, j), ideal(k, j)], ci || ck);
                    if !linear(i, j, k) {
                        c.push(Primitive::Angle(i, j, k), 1.0, stiff);
                        continue;
                    }
                    // The directions of before, as long as they are about perpendicular to the axis.
                    let axis = unit3(sub3(at(x, k), at(x, i)));
                    let mut e: Vec<V3> = bends(i, j, k).filter(|e| dot(e, &axis).abs() < 0.2).collect();
                    if e.len() != 2 {
                        let first = perpendicular(axis);
                        e = vec![first, cross3(axis, first)];
                    }
                    for e in e {
                        c.push(Primitive::LinearBend(i, j, k, e), 1.0, stiff);
                    }
                }
            }
            if let [(a, _), (b, _), (d, _)] = neighbours[..] {
                c.push(Primitive::OutOfPlane(j, a, b, d), 1.0, constants::OUT_OF_PLANE);
            }
        }
        c.push_torsions(x, charges, &near, &linear);
        for p in constraints::primitives(constraints, x) {
            if !matches!(p, Primitive::Component(..)) && !c.primitives.iter().any(|q| q.equivalent(&p)) {
                c.push(p, 1.0, 0.1);
            }
        }
        // Whatever motion is still not described (it should not happen) is by the atoms' positions.
        let unchanged = previous.is_some_and(|p| p.same(&c));
        if !unchanged && !c.complete(x) || unchanged && previous.is_some_and(|p| p.has_components()) {
            for i in 0..n {
                for k in 0..3 {
                    c.push(Primitive::Component(i, k), 0.3, 0.1);
                }
            }
        }
        c
    }

    /// Bonds at `from` that are none at `to`, and new ones there.
    pub fn changed_bonds(charges: &[u32], from: &[f64], to: &[f64]) -> [Vec<(usize, usize)>; 2] {
        let pairs = || (0..charges.len()).flat_map(|j| (0..j).map(move |i| (i, j)));
        // (Between the two limits it is a bond if it was one.)
        let is = |x: &[f64], limit: f64, (i, j)| distance(x, i, j) < limit * bond_length(charges[i], charges[j]);
        let broken = pairs().filter(|&p| is(from, BONDED[0], p) && !is(to, BONDED[1], p)).collect();
        let formed = pairs().filter(|&p| !is(from, BONDED[1], p) && is(to, BONDED[0], p)).collect();
        [broken, formed]
    }

    /// Torsions of the bonds at both ends of every bond or linear chain.
    fn push_torsions(
        &mut self,
        x: &[f64],
        charges: &[u32],
        near: &[Vec<(usize, bool)>],
        linear: &dyn Fn(usize, usize, usize) -> bool,
    ) {
        let mut axes: Vec<(usize, usize, usize, usize, bool)> = Vec::new();
        for (first, neighbours) in near.iter().enumerate() {
            for &(second, contact) in neighbours {
                // (Each chain from one end only; the neighbours of the ends inside the chain are kept.)
                let mut chain = vec![first, second];
                let mut contact = contact;
                loop {
                    let (before, last) = (chain[chain.len() - 2], chain[chain.len() - 1]);
                    if first < last {
                        axes.push((first, second, before, last, contact));
                    }
                    let next = near[last]
                        .iter()
                        .find(|&&(k, _)| k != before && !chain.contains(&k) && linear(before, last, k));
                    match next {
                        Some(&(k, c)) => {
                            chain.push(k);
                            contact |= c;
                        }
                        None => break,
                    }
                }
            }
        }
        for (j, next, before, k, contact) in axes {
            let bent = |i: usize, j: usize, k: usize| {
                let a = angle(x, i, j, k);
                a < LINEAR[0] && a > std::f64::consts::PI - LINEAR[0]
            };
            let left: Vec<usize> =
                near[j].iter().map(|n| n.0).filter(|&i| i != next && i != k && bent(i, j, k)).collect();
            let right: Vec<usize> =
                near[k].iter().map(|n| n.0).filter(|&l| l != before && l != j && bent(j, k, l)).collect();
            let torsions: Vec<(usize, usize)> =
                left.iter().flat_map(|&i| right.iter().map(move |&l| (i, l))).filter(|(i, l)| i != l).collect();
            let r = distance(x, j, k);
            let stiff = match next == k {
                true => constants::torsion(r, bond_length(charges[j], charges[k]), left.len() + right.len(), contact),
                false => 4e-3,
            };
            let scale = 1.0 / (torsions.len() as f64).sqrt();
            for (i, l) in torsions {
                self.push(Primitive::Dihedral(i, j, k, l), scale, stiff);
            }
        }
    }

    /// `stiffness` is that of the coordinate times its scale.
    fn push(&mut self, p: Primitive, scale: f64, stiffness: f64) {
        self.primitives.push(p);
        self.scale.push(scale);
        if let Stiffness::Diagonal(d) = &mut self.stiffness {
            d.push(stiffness);
        }
    }

    fn has_components(&self) -> bool {
        self.primitives.iter().any(|p| matches!(p, Primitive::Component(..)))
    }

    /// Whether the coordinates are the same ones (components not counted, see [`Coords::build`]).
    pub fn same(&self, o: &Coords) -> bool {
        let internal = |c: &Coords| -> Vec<Primitive> {
            c.primitives.iter().copied().filter(|p| !matches!(p, Primitive::Component(..))).collect()
        };
        let (a, b) = (internal(self), internal(o));
        a.len() == b.len() && a.iter().zip(&b).all(|(a, b)| a.same(b))
    }

    pub fn values(&self, x: &[f64]) -> Vec<f64> {
        self.primitives.iter().zip(&self.scale).map(|(p, s)| s * p.value(x)).collect()
    }

    /// The scaled differences a − b.
    pub fn differences(&self, a: &[f64], b: &[f64]) -> Vec<f64> {
        let each = self.primitives.iter().zip(&self.scale).zip(a.iter().zip(b));
        each.map(|((p, s), (a, b))| s * p.difference(a / s, b / s)).collect()
    }

    pub fn rows(&self, x: &[f64]) -> Vec<Row> {
        self.primitives.iter().zip(&self.scale).map(|(p, &s)| p.row(x).scaled(s)).collect()
    }

    pub fn sound(&self, x: &[f64]) -> bool {
        self.primitives.iter().all(|p| p.sound(x))
    }

    /// Whether the coordinates change with every internal motion.
    pub fn complete(&self, x: &[f64]) -> bool {
        let m = gram(&self.rows(x), None, x.len());
        let (e, _) = eigen(&deflated(&m, &rigid(x)));
        e.first().is_none_or(|&e| e > COMPLETE)
    }
}

impl Primitive {
    /// The same coordinate with its atoms named in either order.
    fn equivalent(&self, o: &Primitive) -> bool {
        let turned = match *self {
            Primitive::Distance(i, j) => Primitive::Distance(j, i),
            Primitive::Angle(i, j, k) => Primitive::Angle(k, j, i),
            Primitive::LinearBend(i, j, k, e) => Primitive::LinearBend(k, j, i, e),
            Primitive::Dihedral(i, j, k, l) => Primitive::Dihedral(l, k, j, i),
            p => p,
        };
        self.same(o) || turned.same(o)
    }
}

/// Bᵀ D B for the rows of B and a diagonal D (1 if none).
pub fn gram(rows: &[Row], d: Option<&[f64]>, n: usize) -> Mat<f64> {
    let mut m = Mat::zeros(n, n);
    for (k, r) in rows.iter().enumerate() {
        r.add_outer(d.map_or(1.0, |d| d[k]), &mut m);
    }
    m
}

/// Orthonormal translations and rotations of the geometry: six, five of collinear atoms, three of one.
pub fn rigid(x: &[f64]) -> Vec<Vec<f64>> {
    let n = x.len() / 3;
    let mut basis = Vec::new();
    for k in 0..3 {
        let t: Vec<f64> = (0..3 * n).map(|i| (i % 3 == k) as u8 as f64).collect();
        extend(&mut basis, &t, 1e-8);
    }
    let center: V3 = std::array::from_fn(|k| (0..n).map(|i| x[3 * i + k]).sum::<f64>() / n as f64);
    let r: Vec<V3> = (0..n).map(|i| sub3(at(x, i), center)).collect();
    // About the principal axes, the one with the smallest moment last: that of collinear atoms.
    let size = r.iter().map(|r| dot(r, r)).sum::<f64>();
    let tensor = Mat::from_fn(3, 3, |a, b| r.iter().map(|r| r[a] * r[b]).sum::<f64>());
    let (_, axes) = eigen(&tensor);
    for a in 0..3 {
        let axis = [axes[(0, a)], axes[(1, a)], axes[(2, a)]];
        let t: Vec<f64> = r.iter().flat_map(|&r| cross3(axis, r)).collect();
        if dot(&t, &t) > 1e-10 * size {
            extend(&mut basis, &t, 1e-8);
        }
    }
    basis
}

impl From<Internal> for Primitive {
    fn from(w: Internal) -> Primitive {
        match w {
            Internal::Distance(i, j) => Primitive::Distance(i, j),
            Internal::Angle(i, j, k) => Primitive::Angle(i, j, k),
            Internal::Dihedral(i, j, k, l) => Primitive::Dihedral(i, j, k, l),
            Internal::Component(i, k) => Primitive::Component(i, k),
        }
    }
}
