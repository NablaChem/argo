//! Molecular integration grids: atomic grids (radial × Lebedev, fewer directions near the nucleus and
//! far from it)
//! joined by a smooth partition of space, in batches of points close to each other.
//!
//! - radial: Gauss–Chebyshev of the second kind with the map M4 of Treutler, Ahlrichs, JCP 102,
//!   346 (1995);
//! - partition: cell functions that are exactly 0 or 1 away from the boundary, so only atoms near a point matter:
//!   those of Stratmann, Scuseria, Frisch, Chem. Phys. Lett. 257, 213 (1996), or Becke's (see [`Boundary`]).

mod derivs;
pub(crate) mod lebedev;

pub use derivs::{WeightDerivatives, WeightGradient};

use crate::papers::{Paper, used};
use std::f64::consts::{LN_2, PI};

use crate::input::Molecule;

/// Size of an atomic grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spec {
    /// Radial points of an atom of the second period (fewer for H and He, more below).
    pub radial: usize,
    /// Directions in five regions from the nucleus outwards, separated at the multiples
    /// [`REGIONS`] of the element's Bragg radius (as ORCA and PySCF prune their grids).
    pub angular: [usize; 5],
}

/// Region boundaries in Bragg radii: H and He, second period, the rest.
const REGIONS: [[f64; 4]; 3] = [[0.25, 0.5, 1.0, 4.5], [0.1667, 0.5, 0.9, 3.5], [0.1, 0.4, 0.8, 2.5]];

impl Spec {
    fn radial_points(&self, z: usize) -> usize {
        match z {
            0..=2 => self.radial - self.radial / 6,
            3..=10 => self.radial,
            11..=18 => self.radial + self.radial / 6,
            // Core functions up to 1e5 and more: 4/3 of the radial points left 3e-4 hartree per atom
            // in the exchange energy of Cu and Br, 7/4 leave 1e-5 (def2-TZVP, issue #14).
            _ => self.radial + self.radial * 3 / 4,
        }
    }

    /// Directions at distance `r` from a nucleus of charge `z`.
    fn directions(&self, r: f64, z: usize) -> usize {
        let bounds = &REGIONS[match z {
            0..=2 => 0,
            3..=10 => 1,
            _ => 2,
        }];
        self.angular[bounds.iter().filter(|&&b| r > b * bragg(z)).count()]
    }

    /// The next larger rule in every region, if there is one.
    pub fn finer(&self) -> Option<Spec> {
        const RULES: [usize; 8] = [14, 26, 50, 110, 194, 302, 434, 590];
        let mut angular = self.angular;
        for n in &mut angular {
            *n = *RULES.iter().find(|&&m| m > *n)?;
        }
        Some(Spec { angular, ..*self })
    }

    /// Points of the grid of an atom that extends to `reach`, before the partition drops those deep in other atoms' cells.
    pub fn atom_points(&self, z: usize, reach: f64) -> usize {
        self.spheres(z, reach).iter().map(|s| s.1).sum()
    }

    /// Radii of that grid, from the nucleus outwards, each with its number of directions.
    pub fn spheres(&self, z: usize, reach: f64) -> Vec<(f64, usize)> {
        stretched(self.radial_points(z), scale(z), reach).iter().map(|&(r, _)| (r, self.directions(r, z))).collect()
    }
}

/// Points per batch at most.
pub const BATCH: usize = 128;

/// Batches are filled up to a multiple of this with copies of their last point of weight 0, for
/// code that works on groups of points.
pub const GROUP: usize = 8;

/// Points close to each other, coordinate by coordinate.
#[derive(Clone, Debug)]
pub struct Batch {
    pub x: [Vec<f64>; 3],
    pub w: Vec<f64>,
    /// The atom each point belongs to and moves with.
    pub atom: Vec<u32>,
    /// Corners of the box around the points.
    pub lo: [f64; 3],
    pub hi: [f64; 3],
}

impl Batch {
    pub fn len(&self) -> usize {
        self.w.len()
    }

    pub fn is_empty(&self) -> bool {
        self.w.is_empty()
    }

    /// The atoms whose points these are, each with the range of its points.
    pub fn parents(&self) -> Vec<(usize, std::ops::Range<usize>)> {
        let mut out: Vec<(usize, std::ops::Range<usize>)> = Vec::new();
        for (i, &a) in self.atom.iter().enumerate() {
            match out.last_mut() {
                Some((b, range)) if *b == a as usize => range.end = i + 1,
                _ => out.push((a as usize, i..i + 1)),
            }
        }
        out
    }

    /// Smallest distance of `c` from the box around the points.
    pub fn distance(&self, c: &[f64; 3]) -> f64 {
        (0..3).map(|k| (self.lo[k] - c[k]).max(c[k] - self.hi[k]).max(0.0).powi(2)).sum::<f64>().sqrt()
    }
}

/// Grid points with weights: ∫ f(r) d³r ≈ Σ_g w_g f(r_g).
pub struct Grid {
    pub batches: Vec<Batch>,
    pub points: usize,
    cells: Neighbours,
}

/// Which cells the partition of space gives to atoms.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cells {
    /// Boundaries half-way between atoms, by Stratmann's polynomial.
    Equal,
    /// Larger cells for larger atoms, as by Treutler and Ahlrichs: next to hydrogen the grid of a heavy atom ends where
    /// its density does, not half-way. With as many points errors for HCl and HBr are ten times smaller and more
    /// (measured for functionals of the density and for exchange). Their boundaries are Becke's, see [`Boundary`].
    Sized,
}

/// Position and weight of a point, and its atom.
type Point = ([f64; 4], u32);

/// Points of which their atom has a smaller share are left out. (Not those of small weight: the many
/// points close to a nucleus have little volume, but the densities of heavy atoms are largest there.)
const SHARE_CUTOFF: f64 = 1e-14;

impl Grid {
    /// Atoms that are within [`REACH`] at point `i` of batch `b`, its own included.
    pub fn in_reach(&self, b: &Batch, i: usize) -> usize {
        let (p, atoms) = ([b.x[0][i], b.x[1][i], b.x[2][i]], &self.cells.atoms);
        let own = &atoms[b.atom[i] as usize];
        let reach = REACH * distance(own, &p);
        atoms.iter().filter(|x| distance(own, x) < reach).count()
    }

    pub fn new(mol: &Molecule, spec: Spec) -> Grid {
        Grid::reaching(mol, spec, &vec![0.0; mol.coords_bohr.len()])
    }

    /// The grid whose atoms' radial points extend at least to the distances `reach` (bohr).
    pub fn reaching(mol: &Molecule, spec: Spec, reach: &[f64]) -> Grid {
        Grid::around(&mol.coords_bohr, &mol.charges(), Cells::Equal, spec, reach)
    }

    /// The same for nuclei of `charges` at `atoms`, divided into these `cells`.
    pub fn around(atoms: &[[f64; 3]], charges: &[u32], cells: Cells, spec: Spec, reach: &[f64]) -> Grid {
        let near = match cells {
            Cells::Equal => Neighbours::new(atoms),
            Cells::Sized => Neighbours::sized(atoms, charges),
        };
        Grid::of_cells(near, charges, spec, reach)
    }

    /// The same with [`Cells::Sized`].
    pub fn sized(mol: &Molecule, spec: Spec, reach: &[f64]) -> Grid {
        Grid::around(&mol.coords_bohr, &mol.charges(), Cells::Sized, spec, reach)
    }

    fn of_cells(near: Neighbours, charges: &[u32], spec: Spec, reach: &[f64]) -> Grid {
        used(&[Paper::TreutlerAhlrichs1995, Paper::Lebedev1976, near.boundary.paper()]);
        let atoms = &near.atoms;
        let mut points: Vec<Point> = crate::par::map(atoms.len(), |a| {
            let z = charges[a] as usize;
            let radial = stretched(spec.radial_points(z), scale(z), reach[a]);
            let (mut out, mut distances) = (Vec::new(), Distances::default());
            for &(r, wr) in &radial {
                for &(u, wu) in lebedev::rule(spec.directions(r, z)) {
                    let p: [f64; 3] = std::array::from_fn(|k| atoms[a][k] + r * u[k]);
                    let share = near.share(a, &p, &mut distances);
                    if share > SHARE_CUTOFF {
                        out.push(([p[0], p[1], p[2], 4.0 * PI * wr * wu * share], a as u32));
                    }
                }
            }
            out
        })
        .concat();
        let n = points.len();
        let mut batches = Vec::with_capacity(n / BATCH + 1);
        split(&mut points, &mut batches);
        Grid { batches, points: n, cells: near }
    }
}

/// Halve the points along the longest edge of their box (at a whole number of batches) until they
/// fit a batch.
fn split(points: &mut [Point], out: &mut Vec<Batch>) {
    if points.is_empty() {
        return;
    }
    let lo: [f64; 3] = std::array::from_fn(|k| points.iter().map(|p| p.0[k]).fold(f64::INFINITY, f64::min));
    let hi: [f64; 3] = std::array::from_fn(|k| points.iter().map(|p| p.0[k]).fold(f64::NEG_INFINITY, f64::max));
    if points.len() <= BATCH {
        // The points of an atom next to each other.
        points.sort_by_key(|p| p.1);
        let full = points.len().next_multiple_of(GROUP);
        let filled = |k: usize| (0..full).map(|i| points[i.min(points.len() - 1)].0[k]).collect();
        let atom = (0..full).map(|i| points[i.min(points.len() - 1)].1).collect();
        let mut b = Batch { x: std::array::from_fn(filled), w: filled(3), atom, lo, hi };
        b.w[points.len()..].fill(0.0);
        out.push(b);
        return;
    }
    let k = (0..3).max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b]))).expect("three axes");
    let mid = points.len().div_ceil(BATCH).div_ceil(2) * BATCH;
    points.select_nth_unstable_by(mid, |a, b| a.0[k].total_cmp(&b.0[k]));
    let (a, b) = points.split_at_mut(mid);
    split(a, out);
    split(b, out);
}

/// Radii and weights (r² included) of `n` radial points, from the nucleus outwards.
fn radial(n: usize, xi: f64) -> Vec<(f64, f64)> {
    const ALPHA: f64 = 0.6;
    (1..=n)
        .rev()
        .map(|i| {
            let theta = i as f64 * PI / (n + 1) as f64;
            let x = theta.cos();
            // 1 − x and 1 + x without cancellation.
            let (minus, plus) = (2.0 * (0.5 * theta).sin().powi(2), 2.0 * (0.5 * theta).cos().powi(2));
            let ln = (2.0 / minus).ln();
            let r = xi / LN_2 * plus.powf(ALPHA) * ln;
            let dr = xi / LN_2 * plus.powf(ALPHA) * (ALPHA * ln / plus + 1.0 / minus);
            debug_assert!(x.abs() < 1.0);
            (r, PI / (n + 1) as f64 * theta.sin() * dr * r * r)
        })
        .collect()
}

/// [`radial`], or if that ends before `reach`, stretched to it with more points: spacings near the
/// nucleus grow as the square root of the stretch at most.
fn stretched(n: usize, xi: f64, reach: f64) -> Vec<(f64, f64)> {
    let plain = radial(n, xi);
    let stretch = reach / plain.last().map_or(f64::INFINITY, |p| p.0);
    if stretch <= 1.0 { plain } else { radial((n as f64 * stretch.sqrt()).ceil() as usize, xi * stretch) }
}

/// The radial scale ξ of an element: Treutler and Ahlrichs' values for H to Kr, 1 beyond.
fn scale(z: usize) -> f64 {
    const XI: [f64; 36] = [
        0.8, 0.9, 1.8, 1.4, 1.3, 1.1, 0.9, 0.9, 0.9, 0.9, 1.4, 1.3, 1.3, 1.2, 1.1, 1.0, 1.0, 1.0, 1.5, 1.4, 1.3, 1.2,
        1.2, 1.2, 1.2, 1.2, 1.2, 1.1, 1.1, 1.1, 1.1, 1.0, 0.9, 0.9, 0.9, 0.9,
    ];
    z.checked_sub(1).and_then(|i| XI.get(i)).copied().unwrap_or(1.0)
}

/// Bragg–Slater radius in bohr (H: 0.35 Å); 1.4 Å beyond Xe.
fn bragg(z: usize) -> f64 {
    const ANGSTROM: [f64; 54] = [
        0.35, 1.40, 1.45, 1.05, 0.85, 0.70, 0.65, 0.60, 0.50, 1.50, 1.80, 1.50, 1.25, 1.10, 1.00, 1.00, 1.00, 1.80,
        2.20, 1.80, 1.60, 1.40, 1.35, 1.40, 1.40, 1.40, 1.35, 1.35, 1.35, 1.35, 1.30, 1.25, 1.15, 1.15, 1.15, 1.90,
        2.35, 2.00, 1.80, 1.55, 1.45, 1.45, 1.35, 1.30, 1.35, 1.40, 1.60, 1.55, 1.55, 1.45, 1.45, 1.40, 1.40, 2.10,
    ];
    z.checked_sub(1).and_then(|i| ANGSTROM.get(i)).copied().unwrap_or(1.4) / crate::input::ANGSTROM_PER_BOHR
}

/// Boundaries of a cell at a point that are next to each other in [`Neighbours::near`]: μ and ν/A of each, the latter
/// within ±1.
struct Group {
    mu: [f64; TOGETHER],
    m: [f64; TOGETHER],
}

const TOGETHER: usize = 8;

/// Only atoms within so many times the distance of a point to its own atom have to do with its weight, seen from that
/// atom, for boundaries half-way between atoms ([`Neighbours::share`]).
pub const REACH: f64 = 2.0 / (1.0 - Boundary::Becke.width());

/// How many atoms are looked at first ([`Neighbours::cell_behind`]).
const FRONT: usize = 3;

/// The atoms around every atom, nearest first (itself left out).
struct Neighbours {
    atoms: Vec<[f64; 3]>,
    /// Distance, atom, and the shift a_ab of the boundary to it, see [`shifted`].
    near: Vec<Vec<(f64, usize, f64)>>,
    boundary: Boundary,
    /// The distances and the shifts of `near`, for atom a and b at a·(number of atoms) + b.
    pairs: Vec<(f64, f64)>,
    /// The boundaries of all cells are within |μ| < `edge`.
    edge: f64,
}

/// ν = μ + a (1 − μ²), which takes the place of μ between atoms of different size: the boundary moves towards the
/// smaller one (Becke, JCP 88, 2547 (1988)).
fn shifted(mu: f64, a: f64) -> f64 {
    mu + a * (1.0 - mu * mu)
}

/// The shift for atoms of radii with the ratio `chi`, at most ½, up to which ν increases with μ.
fn shift(chi: f64) -> f64 {
    (0.25 * (1.0 / chi - chi)).clamp(-0.5, 0.5)
}

/// How a cell ends: s(ν) falls from 1 at ν = −A to 0 at ν = A, and is exactly that beyond.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Boundary {
    /// Stratmann's polynomial of 7th degree.
    Stratmann,
    /// Becke's polynomial p(x) = x (3 − x²)/2 applied three times, JCP 88, 2547 (1988), but with ν/A for ν: his cells
    /// never end. Steepest in the middle nearly as Stratmann's, but higher derivatives are smaller. That makes the
    /// weights easier to integrate: frequencies on a grid of functionals change by a tenth to half as much when the
    /// molecule turns, energies and electrons are more accurate. It takes a tenth more points (fewer are in a single
    /// cell), and more atoms share each.
    Becke,
}

impl Boundary {
    /// A. For Becke's: the width that left the least dependence on the orientation, among 0.7, 0.8, 0.85, 0.9 and 1, for
    /// H₂O₂ and CH₃OH (`xc/intent.md`).
    const fn width(self) -> f64 {
        match self {
            Boundary::Stratmann => 0.64,
            Boundary::Becke => 0.9,
        }
    }

    fn paper(self) -> Paper {
        match self {
            Boundary::Stratmann => Paper::Stratmann1996,
            Boundary::Becke => Paper::Becke1988Cells,
        }
    }

    /// A cell this much smaller than the point's own is left out of its shares, which it changes by less than rounding does.
    /// The many cells that reach far into others need only a few of their neighbours to be found so small. (Stratmann's
    /// end earlier, and gain less: they are summed whole.)
    const fn negligible(self) -> f64 {
        match self {
            Boundary::Stratmann => 0.0,
            Boundary::Becke => 1e-17,
        }
    }

    /// s at m = ν/A within the boundary, factored: it stays positive up to the edge m = 1, where its derivatives divide
    /// by it.
    fn value(self, m: f64) -> f64 {
        match self {
            // ½ (1 − m (35 − 35m² + 21m⁴ − 5m⁶)/16)
            Boundary::Stratmann => (1.0 - m).powi(4) * (16.0 + m * (29.0 + m * (20.0 + m * 5.0))) / 32.0,
            // ½ (1 − p(p(p(m)))), and 1 − p(x) = t² (3 − t)/2 with t = 1 − x.
            Boundary::Becke => 0.5 * (0..3).fold(1.0 - m, |t, _| 0.5 * t * t * (3.0 - t)),
        }
    }

    /// The product of a group's values.
    fn product(self, m: &[f64; TOGETHER]) -> f64 {
        let mut s = *m;
        match self {
            Boundary::Stratmann => s.iter_mut().for_each(|s| *s = self.value(*s)),
            Boundary::Becke => {
                s.iter_mut().for_each(|s| *s = 1.0 - *s);
                for _ in 0..3 {
                    s.iter_mut().for_each(|t| *t = 0.5 * *t * *t * (3.0 - *t));
                }
                s.iter_mut().for_each(|t| *t *= 0.5);
            }
        }
        let four: [f64; 4] = std::array::from_fn(|k| s[k] * s[k + 4]);
        (four[0] * four[2]) * (four[1] * four[3])
    }

    /// A bound of |s′/s|, by ν, at m = ν/A, tight far inside of the cell: where s ends as (1 + m)^k, so do its derivatives.
    fn slope_at_most(self, m: f64) -> f64 {
        let u = 1.0 + m;
        match self {
            _ if m > 0.0 => f64::INFINITY,
            Boundary::Stratmann => 17.5 * u * u * u / self.width(),
            Boundary::Becke => 137.0 * (u * u * u) * (u * u * u) * u / self.width(),
        }
    }

    /// s′/s and (ln s)″, by ν, at m = ν/A.
    fn logarithmic_derivatives(self, m: f64) -> (f64, f64) {
        let a = self.width();
        match self {
            Boundary::Stratmann => {
                let q = 1.0 - m * m;
                let s = self.value(m);
                let g = -35.0 / 32.0 * q.powi(3) / a / s;
                (g, 105.0 / 16.0 * m * q * q / (a * a) / s - g * g)
            }
            Boundary::Becke => {
                // t of `value` and its first two derivatives.
                let (t, d, h) = (0..3).fold((1.0 - m, -1.0 / a, 0.0), |(t, d, h), _| {
                    let slope = 1.5 * t * (2.0 - t);
                    (0.5 * t * t * (3.0 - t), slope * d, slope * h + 3.0 * (1.0 - t) * d * d)
                });
                let g = d / t;
                (g, h / t - g * g)
            }
        }
    }
}

/// Distances of a point from atoms, each worked out once: the cells of a point's neighbours ask for the same ones.
#[derive(Default)]
struct Distances {
    p: [f64; 3],
    /// Of the atoms with the mark of this point.
    r: Vec<(u64, f64)>,
    mark: u64,
}

impl Distances {
    /// Those from another point.
    fn start(&mut self, p: &[f64; 3], atoms: usize) {
        self.p = *p;
        self.mark += 1;
        self.r.resize(atoms, (0, 0.0));
    }

    fn to(&mut self, atoms: &[[f64; 3]], a: usize) -> f64 {
        let r = &mut self.r[a];
        if r.0 != self.mark {
            *r = (self.mark, distance(&atoms[a], &self.p));
        }
        r.1
    }
}

fn distance(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

impl Neighbours {
    /// Boundaries half-way between atoms.
    fn new(atoms: &[[f64; 3]]) -> Self {
        Neighbours::of_sizes(atoms, Boundary::Stratmann, vec![1.0; atoms.len()])
    }

    /// Boundaries by the square roots of the atoms' Bragg radii.
    fn sized(atoms: &[[f64; 3]], charges: &[u32]) -> Self {
        let sizes = charges.iter().map(|&z| bragg(z as usize).sqrt()).collect();
        Neighbours::of_sizes(atoms, Boundary::Becke, sizes)
    }

    fn of_sizes(atoms: &[[f64; 3]], boundary: Boundary, sizes: Vec<f64>) -> Self {
        let width = boundary.width();
        let near = crate::par::map(atoms.len(), |a| {
            let mut v: Vec<(f64, usize, f64)> = (0..atoms.len())
                .filter(|&b| b != a)
                .map(|b| (distance(&atoms[a], &atoms[b]), b, shift(sizes[a] / sizes[b])))
                .collect();
            v.sort_by(|x, y| x.0.total_cmp(&y.0));
            v
        });
        let mut pairs = vec![(0.0, 0.0); atoms.len() * atoms.len()];
        for (near, pairs) in near.iter().zip(pairs.chunks_exact_mut(atoms.len().max(1))) {
            near.iter().for_each(|&(r, b, shift)| pairs[b] = (r, shift));
        }
        // ν = A is furthest out for the most negative shift, where a μ² − μ + A − a = 0.
        let most = near.iter().flatten().map(|n| n.2.abs()).fold(0.0, f64::max);
        let edge = if most == 0.0 { width } else { ((1.0 + 4.0 * most * (width + most)).sqrt() - 1.0) / (2.0 * most) };
        Neighbours { atoms: atoms.to_vec(), near, boundary, pairs, edge }
    }

    /// Unnormalized cell function of atom `a` at the point of `r`: Π_b s(ν_ab), with ν = μ = (r_a − r_b)/R_ab
    /// for equal atoms. An atom b takes part only if μ > −`edge`, for which R_ab < 2 r_a / (1 − `edge`)
    /// (r_b ≥ R_ab − r_a). 0 if it is below `least`.
    fn cell(&self, a: usize, r: &mut Distances, least: f64) -> f64 {
        if self.boundary == Boundary::Becke {
            return self.cell_in_groups(a, r, least, None);
        }
        let (ra, width) = (r.to(&self.atoms, a), self.boundary.width());
        let mut c = 1.0;
        for &(rab, b, shift) in &self.near[a] {
            if rab * (1.0 - self.edge) >= 2.0 * ra {
                break;
            }
            let mu = shifted((ra - r.to(&self.atoms, b)) / rab, shift);
            if mu >= width {
                return 0.0;
            }
            if mu > -width {
                c *= self.boundary.value(mu / width);
                if c < least {
                    return 0.0;
                }
            }
        }
        c
    }

    /// The same, a group of boundaries at a time and without branches: Becke's wide ones are many. With other rounding,
    /// so that Stratmann's cells do not use it for weights. Adds the boundaries to `out` unless the result is 0.
    fn cell_in_groups(&self, a: usize, r: &mut Distances, least: f64, mut out: Option<&mut Vec<Group>>) -> f64 {
        let (ra, width) = (r.to(&self.atoms, a), self.boundary.width());
        let before = out.as_ref().map_or(0, |o| o.len());
        let mut c = 1.0;
        for some in self.near[a].chunks(TOGETHER) {
            if some[0].0 * (1.0 - self.edge) >= 2.0 * ra {
                break;
            }
            let (mut rs, mut rb, mut shifts) = ([1.0; TOGETHER], [f64::INFINITY; TOGETHER], [0.0; TOGETHER]);
            for (k, &(rab, b, shift)) in some.iter().enumerate() {
                (rs[k], rb[k], shifts[k]) = (rab, r.to(&self.atoms, b), shift);
            }
            let mut g = Group { mu: [0.0; TOGETHER], m: [0.0; TOGETHER] };
            for k in 0..TOGETHER {
                g.mu[k] = ((ra - rb[k]) / rs[k]).max(-1.0);
                // Beyond the edges it is that at the edge, 1 or 0 exactly.
                g.m[k] = (shifted(g.mu[k], shifts[k]) / width).max(-1.0).min(1.0);
            }
            c *= self.boundary.product(&g.m);
            if c == 0.0 || c < least {
                if let Some(out) = out {
                    out.truncate(before);
                }
                return 0.0;
            }
            if let Some(out) = &mut out {
                out.push(g);
            }
        }
        c
    }

    /// The share of atom `a` in point `p` of its grid. Other atoms b have a share only within
    /// r_b < r_a (1 + e)/(1 − e) with e = `edge` (else a itself excludes them), so R_ab < 2 r_a / (1 − e).
    fn share(&self, a: usize, p: &[f64; 3], r: &mut Distances) -> f64 {
        r.start(p, self.atoms.len());
        let own = self.cell(a, r, 0.0);
        if own == 0.0 || own == 1.0 {
            return own;
        }
        let least = self.boundary.negligible() * own;
        let front = self.front(a, r);
        own / (own + self.sharing(a, r).map(|b| self.cell_behind(b, &front, r, least)).sum::<f64>())
    }

    /// The atoms whose cells can have a share in the point of `r` next to that of its atom `a`.
    fn sharing(&self, a: usize, r: &mut Distances) -> impl Iterator<Item = usize> + use<'_> {
        let reach = 2.0 * r.to(&self.atoms, a);
        self.near[a].iter().take_while(move |(rab, ..)| rab * (1.0 - self.edge) < reach).map(|n| n.1)
    }

    /// The atoms closest to the point of `r`, one of the atom `a`.
    fn front(&self, a: usize, r: &mut Distances) -> [usize; FRONT] {
        let mut front = [(f64::INFINITY, usize::MAX); FRONT];
        for c in std::iter::once(a).chain(self.sharing(a, r)) {
            let mut one = (r.to(&self.atoms, c), c);
            for of in &mut front {
                if one.0 < of.0 {
                    std::mem::swap(of, &mut one);
                }
            }
        }
        front.map(|f| f.1)
    }

    /// [`Neighbours::cell`], in one or a few steps where the atoms in front of `b` leave nothing for its cell, as they do
    /// for nearly all atoms but the closest: no factor is above 1.
    fn cell_behind(&self, b: usize, front: &[usize; FRONT], r: &mut Distances, least: f64) -> f64 {
        if self.hidden(b, front, r, least) { 0.0 } else { self.cell(b, r, least) }
    }

    fn hidden(&self, b: usize, front: &[usize; FRONT], r: &mut Distances, least: f64) -> bool {
        let (rb, width, mut most) = (r.to(&self.atoms, b), self.boundary.width(), 1.0);
        for &c in front.iter().filter(|&&c| c != b && c != usize::MAX) {
            let (rbc, shift) = self.pairs[b * self.atoms.len() + c];
            let nu = shifted((rb - r.to(&self.atoms, c)) / rbc, shift);
            if nu >= width {
                return true;
            }
            if nu > -width {
                most *= self.boundary.value(nu / width);
                if most < least {
                    return true;
                }
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn water() -> Molecule {
        let xyz = vec![[0.0, 0.0, 0.2217], [0.0, 1.4309, -0.8867], [0.0, -1.4309, -0.8867]];
        Molecule::new(vec!["O".into(), "H".into(), "H".into()], xyz, 0, 1, "sto-3g".into()).unwrap()
    }

    /// Gaussians of very different widths on every atom integrate to (π/a)^{3/2} each.
    #[test]
    fn grids_integrate_gaussians_on_every_atom() {
        let mol = water();
        let g = Grid::new(&mol, Spec { radial: 60, angular: [50, 110, 302, 434, 302] });
        assert_eq!(g.points, g.batches.iter().flat_map(|b| &b.w).filter(|&&w| w > 0.0).count());
        for a in [0.2, 1.0, 30.0, 1000.0] {
            for c in &mol.coords_bohr {
                let mut sum = 0.0;
                for b in &g.batches {
                    for i in 0..b.len() {
                        let r2: f64 = (0..3).map(|k| (b.x[k][i] - c[k]).powi(2)).sum();
                        sum += b.w[i] * (-a * r2).exp();
                    }
                }
                let exact = (PI / a).powf(1.5);
                assert!((sum / exact - 1.0).abs() < 2e-5, "exponent {a}: {}", sum / exact - 1.0);
            }
        }
    }

    /// A grid told to reach further integrates diffuse functions, which the plain one cuts off, and
    /// tight ones as well as before.
    #[test]
    fn grids_reach_diffuse_functions_and_keep_tight_ones() {
        let mol = water();
        let spec = Spec { radial: 60, angular: [50, 110, 302, 434, 302] };
        let error = |g: &Grid, a: f64| {
            let c = mol.coords_bohr[1];
            let sum: f64 = (g.batches.iter())
                .flat_map(|b| {
                    (0..b.len()).map(move |i| (b.w[i], (0..3).map(|k| (b.x[k][i] - c[k]).powi(2)).sum::<f64>()))
                })
                .map(|(w, r2)| w * (-a * r2).exp())
                .sum();
            (sum / (PI / a).powf(1.5) - 1.0).abs()
        };
        let (plain, wide) = (Grid::new(&mol, spec), Grid::reaching(&mol, spec, &[60.0; 3]));
        assert!(error(&plain, 0.004) > 0.1);
        for a in [0.004, 0.2, 30.0, 1000.0] {
            assert!(error(&wide, a) < 2e-5, "exponent {a}: {}", error(&wide, a));
        }
        assert_eq!(Grid::reaching(&mol, spec, &[5.0; 3]).points, plain.points);
    }

    /// The more points, the smaller their weights near the nucleus: tight functions, like those of heavy atoms, must
    /// not lose them.
    #[test]
    fn fine_grids_keep_tight_functions() {
        let grid = Grid::around(&[[0.0; 3]], &[35], Cells::Equal, Spec { radial: 200, angular: [590; 5] }, &[0.0]);
        for a in [1e3, 1e5, 1e7] {
            let value = |b: &Batch, i: usize| b.w[i] * (-a * (0..3).map(|k| b.x[k][i].powi(2)).sum::<f64>()).exp();
            let sum: f64 = grid.batches.iter().flat_map(|b| (0..b.len()).map(move |i| value(b, i))).sum();
            assert!((sum / (PI / a).powf(1.5) - 1.0).abs() < 1e-9, "exponent {a}");
        }
    }

    /// The shares of all atoms add up to one at any point, and the shortcuts (which atoms are
    /// looked at) change nothing.
    #[test]
    fn atom_shares_add_up_to_one() {
        let atoms: Vec<[f64; 3]> =
            (0..20).map(|i| [(i * 7 % 11) as f64, (i * 5 % 13) as f64, (i * 3 % 7) as f64 * 1.3]).collect();
        let charges: Vec<u32> = (0..20).map(|i| [1, 6, 19, 35][i % 4]).collect();
        for near in [Neighbours::new(&atoms), Neighbours::sized(&atoms, &charges)] {
            for i in 0..200 {
                let p = [0.055 * i as f64, (0.7 * i as f64).sin() * 6.0 + 6.0, (0.3 * i as f64).cos() * 4.0 + 4.0];
                let mut r = Distances::default();
                let sum: f64 = (0..atoms.len()).map(|a| near.share(a, &p, &mut r)).sum();
                assert!((sum - 1.0).abs() < 1e-12, "{p:?}: {sum}");
            }
        }
    }

    /// Cells sized by their atoms have points of their own only and points without them, up to the edge of the boundary
    /// and exactly; in between the share falls smoothly.
    #[test]
    fn sized_cells_end() {
        let atoms = [[0.0; 3], [0.0, 0.0, 2.0]];
        for charges in [[1, 1], [6, 1], [1, 35]] {
            let near = Neighbours::sized(&atoms, &charges);
            let shift = near.near[0][0].2;
            let mut last = 1.0;
            for i in 0..=2000 {
                let z = 0.001 * i as f64;
                let nu = shifted(z - 1.0, shift);
                let share = near.share(0, &[0.0, 0.0, z], &mut Distances::default());
                match nu {
                    nu if nu < -0.9 - 1e-9 => assert_eq!(share, 1.0, "{charges:?} {nu}"),
                    nu if nu > 0.9 + 1e-9 => assert_eq!(share, 0.0, "{charges:?} {nu}"),
                    nu if nu.abs() < 0.8 => assert!(share > 0.0 && share < last, "{charges:?} {nu}: {share}"),
                    _ => assert!((0.0..=last).contains(&share), "{charges:?} {nu}: {share}"),
                }
                last = share;
            }
        }
    }

    #[test]
    fn batches_hold_at_most_their_size_and_stay_inside_their_box() {
        let g = Grid::new(&water(), Spec { radial: 30, angular: [14, 26, 50, 110, 50] });
        for b in &g.batches {
            assert!(!b.is_empty() && b.len() <= BATCH && b.len() % GROUP == 0);
            for i in 0..b.len() {
                assert!(b.distance(&[b.x[0][i], b.x[1][i], b.x[2][i]]) == 0.0);
            }
        }
    }
}
