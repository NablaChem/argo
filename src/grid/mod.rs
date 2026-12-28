//! Molecular integration grids: atomic grids (radial × Lebedev, fewer directions near the nucleus and
//! far from it)
//! joined by a smooth partition of space, in batches of points close to each other.
//!
//! - radial: Gauss–Chebyshev of the second kind with the map M4 of Treutler, Ahlrichs, JCP 102,
//!   346 (1995);
//! - partition: Stratmann, Scuseria, Frisch, Chem. Phys. Lett. 257, 213 (1996), whose cell
//!   functions are exactly 0 or 1 away from the boundary, so only atoms near a point matter.

mod derivs;
pub(crate) mod lebedev;

pub use derivs::WeightDerivatives;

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

/// Position and weight of a point, and its atom.
type Point = ([f64; 4], u32);

/// Points of which their atom has a smaller share are left out. (Not those of small weight: the many
/// points close to a nucleus have little volume, but the densities of heavy atoms are largest there.)
const SHARE_CUTOFF: f64 = 1e-14;

impl Grid {
    pub fn new(mol: &Molecule, spec: Spec) -> Grid {
        Grid::reaching(mol, spec, &vec![0.0; mol.coords_bohr.len()])
    }

    /// The grid whose atoms' radial points extend at least to the distances `reach` (bohr).
    pub fn reaching(mol: &Molecule, spec: Spec, reach: &[f64]) -> Grid {
        Grid::around(&mol.coords_bohr, &mol.charges(), spec, reach)
    }

    /// The same for nuclei of `charges` at `atoms`.
    pub fn around(atoms: &[[f64; 3]], charges: &[u32], spec: Spec, reach: &[f64]) -> Grid {
        Grid::of_cells(Neighbours::new(atoms), charges, spec, reach)
    }

    /// The same with larger cells for larger atoms, as by Treutler and Ahlrichs: next to hydrogen the grid of a heavy
    /// atom ends where its density does, not half-way. With as many points errors for HCl and HBr are ten times
    /// smaller (measured for functionals of the density).
    pub fn sized(mol: &Molecule, spec: Spec, reach: &[f64]) -> Grid {
        let charges = mol.charges();
        Grid::of_cells(Neighbours::sized(&mol.coords_bohr, &charges), &charges, spec, reach)
    }

    fn of_cells(near: Neighbours, charges: &[u32], spec: Spec, reach: &[f64]) -> Grid {
        used(&[Paper::TreutlerAhlrichs1995, Paper::Lebedev1976, Paper::Stratmann1996]);
        let atoms = &near.atoms;
        let mut points: Vec<Point> = crate::par::map(atoms.len(), |a| {
            let z = charges[a] as usize;
            let radial = stretched(spec.radial_points(z), scale(z), reach[a]);
            let mut out = Vec::new();
            for &(r, wr) in &radial {
                for &(u, wu) in lebedev::rule(spec.directions(r, z)) {
                    let p: [f64; 3] = std::array::from_fn(|k| atoms[a][k] + r * u[k]);
                    let share = near.share(a, &p);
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

/// The atoms around every atom, nearest first (itself left out).
struct Neighbours {
    atoms: Vec<[f64; 3]>,
    /// Distance, atom, and the shift a_ab of the boundary to it, see [`shifted`].
    near: Vec<Vec<(f64, usize, f64)>>,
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

/// Width of the boundary between two cells: s(μ) = 1 for μ ≤ −A and 0 for μ ≥ A.
const A: f64 = 0.64;

/// s at m = μ/A within the boundary, ½ (1 − m (35 − 35m² + 21m⁴ − 5m⁶)/16), factored: it stays positive
/// up to the edge m = 1, where its derivatives divide by it.
fn boundary(m: f64) -> f64 {
    (1.0 - m).powi(4) * (16.0 + m * (29.0 + m * (20.0 + m * 5.0))) / 32.0
}

fn distance(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

impl Neighbours {
    /// Boundaries half-way between atoms.
    fn new(atoms: &[[f64; 3]]) -> Self {
        Neighbours::shifted_by(atoms, |_, _| 0.0)
    }

    /// Boundaries by the square roots of the atoms' Bragg radii.
    fn sized(atoms: &[[f64; 3]], charges: &[u32]) -> Self {
        let size = |a: usize| bragg(charges[a] as usize).sqrt();
        Neighbours::shifted_by(atoms, |a, b| shift(size(a) / size(b)))
    }

    fn shifted_by(atoms: &[[f64; 3]], shift: impl Fn(usize, usize) -> f64 + Sync + Send) -> Self {
        let near = crate::par::map(atoms.len(), |a| {
            let mut v: Vec<(f64, usize, f64)> = (0..atoms.len())
                .filter(|&b| b != a)
                .map(|b| (distance(&atoms[a], &atoms[b]), b, shift(a, b)))
                .collect();
            v.sort_by(|x, y| x.0.total_cmp(&y.0));
            v
        });
        // ν = A is furthest out for the most negative shift, where a μ² − μ + A − a = 0.
        let most = near.iter().flatten().map(|n| n.2.abs()).fold(0.0, f64::max);
        let edge = if most == 0.0 { A } else { ((1.0 + 4.0 * most * (A + most)).sqrt() - 1.0) / (2.0 * most) };
        Neighbours { atoms: atoms.to_vec(), near, edge }
    }

    /// Unnormalized cell function of atom `a` at `p`: Π_b s(ν_ab), with ν = μ = (r_a − r_b)/R_ab
    /// for equal atoms. An atom b takes part only if μ > −`edge`, for which R_ab < 2 r_a / (1 − `edge`)
    /// (r_b ≥ R_ab − r_a).
    fn cell(&self, a: usize, p: &[f64; 3]) -> f64 {
        let ra = distance(&self.atoms[a], p);
        let mut c = 1.0;
        for &(rab, b, shift) in &self.near[a] {
            if rab * (1.0 - self.edge) >= 2.0 * ra {
                break;
            }
            let mu = shifted((ra - distance(&self.atoms[b], p)) / rab, shift);
            if mu >= A {
                return 0.0;
            }
            if mu > -A {
                c *= boundary(mu / A);
            }
        }
        c
    }

    /// The share of atom `a` in point `p` of its grid. Other atoms b have a share only within
    /// r_b < r_a (1 + e)/(1 − e) with e = `edge` (else a itself excludes them), so R_ab < 2 r_a / (1 − e).
    fn share(&self, a: usize, p: &[f64; 3]) -> f64 {
        let own = self.cell(a, p);
        if own == 0.0 || own == 1.0 {
            return own;
        }
        let ra = distance(&self.atoms[a], p);
        let near = self.near[a].iter().take_while(|(rab, ..)| rab * (1.0 - self.edge) < 2.0 * ra);
        own / (own + near.map(|&(_, b, _)| self.cell(b, p)).sum::<f64>())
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
        let grid = Grid::around(&[[0.0; 3]], &[35], Spec { radial: 200, angular: [590; 5] }, &[0.0]);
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
                let sum: f64 = (0..atoms.len()).map(|a| near.share(a, &p)).sum();
                assert!((sum - 1.0).abs() < 1e-12, "{p:?}: {sum}");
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
