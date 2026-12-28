//! Second derivatives of what the solvent adds to the energy with respect to the positions of the nuclei, at a fixed
//! density, and the first derivatives of what it adds to the Fock matrix. The response of the density is that of the orbitals
//! (`hf/hess_solvent.rs`).
//!
//! With V the potential of the molecule, q = Q V its charges and u, w, t and z what [`Solved`](super::surface::Solved)
//! keeps of them, the first derivatives are
//!
//! ∂_x E = q·∂_x V + ½ uᵀ ∂_x S u − ½ (1 − f) uᵀ ∂_x S t + ½ (1 − f) c zᵀ ∂_x G w, c = f/2π,
//!
//! and their derivatives have those of q and of these vectors, solutions of the same equations with other right-hand sides:
//!
//! S ∂u = ∂V − ∂S u, (1 − c G) ∂w = ∂V + c ∂G w, S ∂t = ∂w − ∂S t, (1 − c Gᵀ) ∂z = ∂u + c ∂Gᵀ z.
//!
//! So nothing is kept but vectors over the points for every coordinate, and what the surface does takes one pass over the
//! pairs of points (`surface::moved`) and the charges of one potential for each coordinate, whatever the route of the
//! reaction field. That the grids on the spheres turn with the nuclei is added to each of these parts (`orientation.rs`).

use std::ops::Range;

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Scale};

use super::cds;
use super::field::ReactionField;
use super::surface::{self, Solved, add_block, radial};
use crate::integrals::coulomb::centers::MovedCenters;
use crate::integrals::lanes::V;

/// The share of the threshold for potentials that is used for the derivatives.
const SCREEN: f64 = 1e-2;

/// Atoms whose coordinates are treated together: few, so that no more matrices are needed at a time than in an iteration
/// for a few densities.
pub(super) const ATOMS: usize = 8;
/// Their coordinates.
pub const COORDINATES: usize = 3 * ATOMS;

/// What the solvent does as the nuclei move and the density does not.
pub struct AtFixedDensity {
    /// The second derivatives of all it adds to the energy (coordinates × coordinates).
    pub hessian: Mat<f64>,
    /// The charges on the surface, and their derivatives (points × coordinates).
    charges: Mat<f64>,
    moved: Mat<f64>,
}

impl ReactionField {
    /// The second derivatives at the density `d` of all electrons.
    pub fn second_derivatives(&self, d: &Mat<f64>) -> AtFixedDensity {
        let c = &self.cavity;
        let (atoms, points) = (c.centers.len(), c.len());
        let nx = 3 * atoms;
        let d = Mat::from_fn(d.nrows(), d.ncols(), |i, j| 0.5 * (d[(i, j)] + d[(j, i)]));
        let v = &self.nuclear - self.potentials(&[&d]);
        let solved = self.solve(&v, super::Speed::Static);
        let charges = solved.charges();
        let q = charges.col_as_slice(0);
        let threshold = SCREEN * self.threshold;

        // q·∂²V, and ∂V (coordinates × points), of the electrons.
        let arms = c.arms();
        let MovedCenters { mut potential, mixed, turned, twice } =
            self.coulomb.moved_centers(&d, q, &c.atoms, &arms, self.sites(), threshold, atoms);
        let mut hessian =
            self.coulomb.center_second_derivatives(&d, charges.as_ref(), self.sites(), threshold, atoms) * Scale(-1.0);
        hessian -= &mixed + mixed.transpose();
        // Nothing changes when all moves together, points and functions.
        let mut slopes = vec![[0.0; 3]; points];
        for s in 0..points {
            for axis in 0..3 {
                let all: f64 = (0..atoms).map(|a| potential[(3 * a + axis, s)]).sum();
                potential[(3 * c.atoms[s] + axis, s)] -= all;
                slopes[s][axis] = -all;
            }
        }
        for own in 0..atoms {
            for a in 0..atoms {
                add_block(&mut hessian, own, own, |k, l| mixed[(3 * own + k, 3 * a + l)]);
            }
        }
        self.turn_electrons(q, &arms, &slopes, (turned, twice), &mut potential, &mut hessian);
        drop(slopes);
        // The nuclei: with resting grids first, too.
        let (mut of_nuclei, mut second) = (Mat::zeros(nx, points), Mat::zeros(nx, nx));
        self.add_moved_nuclei(q, &mut of_nuclei, &mut second);
        let first = &of_nuclei * &charges;
        let first: Vec<[f64; 3]> = first.col_as_slice(0).chunks(3).map(|g| [g[0], g[1], g[2]]).collect();
        self.orientation.turn_second(&first, &mut second);
        self.orientation.turn_rows(&mut of_nuclei);
        hessian += second;
        let potential = of_nuclei - potential;

        let mut moved = surface::moved(c, &solved);
        moved.turn(&solved, &self.orientation);
        hessian += &moved.fixed;
        let rest = solved.rest;
        drop(solved);
        let mut change = Mat::<f64>::zeros(points, nx);
        let couple = 0.5 * rest * (1.0 - rest) / (2.0 * std::f64::consts::PI);
        for first in (0..nx).step_by(COORDINATES) {
            let range = first..(first + COORDINATES).min(nx);
            let with = self.surface.changed(c, &moved, &potential, range.clone(), rest);
            let mut to = change.subcols_mut(first, range.len());
            to.copy_from(with.charges());
            let Solved { u, w, t, z, .. } = &with;
            let mut part = hessian.subcols_mut(first, range.len());
            let half = -0.5 * rest;
            for (a, b, x) in [
                (&potential, &with.charges(), 1.0),
                (&moved.su, u, 1.0),
                (&moved.st, u, half),
                (&moved.su, t, half),
                (&moved.gw, z, couple),
                (&moved.gz, w, couple),
            ] {
                matmul(part.as_mut(), Accum::Add, a, b, x, faer::get_global_parallelism());
            }
        }
        // (Symmetric up to the residual of iterations.)
        let hessian = (&hessian + hessian.transpose()) * Scale(0.5);
        let cds = cds::hessian(&self.charges, &c.centers, &self.solvent, cds::POINTS, &self.orientation);
        AtFixedDensity { hessian: hessian + cds, charges, moved: change }
    }

    /// Adds to the changes of the electrons' potential V (coordinates × points), and to the second derivatives of −Σ_s q_s V_s,
    /// that the grids turn as the nuclei move, from the slopes of V at the points and what
    /// [`Coulomb::moved_centers`](crate::integrals::coulomb::Coulomb::moved_centers) says of points that turn.
    fn turn_electrons(
        &self,
        q: &[f64],
        arms: &[[f64; 3]],
        slopes: &[[f64; 3]],
        (turned, mut twice): (Mat<f64>, [[f64; 3]; 3]),
        potential: &mut Mat<f64>,
        hessian: &mut Mat<f64>,
    ) {
        let atoms = self.cavity.centers.len();
        // The points turn, and their own atoms and those of the functions move.
        let mut mixed = Mat::<f64>::zeros(3, 3 * atoms);
        for (own, a) in (0..atoms).flat_map(|own| (0..atoms).map(move |a| (own, a))) {
            for (j, k) in (0..3).flat_map(|j| (0..3).map(move |k| (j, k))) {
                let one = turned[(3 * own + j, 3 * a + k)];
                mixed[(j, 3 * a + k)] += one;
                mixed[(j, 3 * own + k)] -= one;
            }
        }
        let torques = Mat::from_fn(3, arms.len(), |j, s| {
            let (k, l) = ((j + 1) % 3, (j + 2) % 3);
            arms[s][k] * slopes[s][l] - arms[s][l] * slopes[s][k]
        });
        let mut torque = [0.0; 3];
        for (s, (arm, slope)) in arms.iter().zip(slopes).enumerate() {
            let along: f64 = (0..3).map(|k| arm[k] * slope[k]).sum();
            for i in 0..3 {
                torque[i] += q[s] * torques[(i, s)];
                // (To second order the point moves by ½ θ × (θ × ρ), too.)
                twice[i][i] -= q[s] * along;
                for j in 0..3 {
                    twice[i][j] += q[s] * 0.5 * (arm[i] * slope[j] + arm[j] * slope[i]);
                }
            }
        }
        let minus = twice.map(|row| row.map(|x| -x));
        self.orientation.add_second(torque.map(|t| -t), &(mixed * Scale(-1.0)), &minus, hessian);
        self.orientation.add_torques(&torques, potential);
    }

    /// Adds how the potential of the nuclei at every point changes (coordinates × points), and Σ_s q_s ∂²V_n,s, with
    /// the grids on the spheres at rest.
    fn add_moved_nuclei(&self, q: &[f64], potential: &mut Mat<f64>, hessian: &mut Mat<f64>) {
        let c = &self.cavity;
        for s in 0..c.len() {
            let own = c.atoms[s];
            for (a, center) in c.centers.iter().enumerate().filter(|(a, _)| *a != own) {
                let x: [f64; 3] = std::array::from_fn(|k| c.points[s][k] - center[k]);
                let r2 = x.iter().map(|x| x * x).sum();
                let [_, g1, g2] =
                    radial::<3>(V::splat(c.zeta[s]), V::splat(r2)).map(|g| f64::from(self.charges[a]) * g.0[0]);
                for k in 0..3 {
                    potential[(3 * own + k, s)] += g1 * x[k];
                    potential[(3 * a + k, s)] -= g1 * x[k];
                }
                let second = |k: usize, l: usize| q[s] * (g2 * x[k] * x[l] + if k == l { g1 } else { 0.0 });
                for (a, b, sign) in [(own, own, 1.0), (a, a, 1.0), (own, a, -1.0), (a, own, -1.0)] {
                    add_block(hessian, a, b, |k, l| sign * second(k, l));
                }
            }
        }
    }

    /// Calls `each` with every coordinate and the derivative with respect to it of what the solvent adds to the Fock
    /// matrix over the functions, −Σ_s (μν|s) q_s, at the density `at` is for.
    pub fn fock_derivatives(&self, at: &AtFixedDensity, mut each: impl FnMut(usize, Mat<f64>)) {
        let c = &self.cavity;
        let threshold = SCREEN * self.threshold;
        let of_function = self.coulomb.atoms_of_functions();
        let all = self.coulomb.center_matrices(at.charges.as_ref(), self.sites(), threshold).pop().expect("one");
        // The grids turn: (ρ_s × ∂_s)(μν|s), and −∂_s is that of both functions.
        let turned = self.orientation.turns().then(|| {
            let arms = c.arms();
            let q = Mat::from_fn(c.len(), 3, |s, l| at.charges[(s, 0)] * arms[s][l]);
            let of = self.coulomb.center_matrices(q.as_ref(), self.sites(), threshold);
            [0, 1, 2].map(|j| {
                let (k, l) = ((j + 1) % 3, (j + 2) % 3);
                let one = &of[k][l] - &of[l][k];
                &one + one.transpose()
            })
        });
        let ranges = c.ranges();
        for first in (0..ranges.len()).step_by(ATOMS) {
            let atoms = first..(first + ATOMS).min(ranges.len());
            // The points of these atoms move: the functions do so against them.
            let points: Range<usize> = ranges[first].start..ranges[atoms.end - 1].end;
            let of_atom = |s: usize, a: usize| c.atoms[points.start + s] == first + a;
            let q = Mat::from_fn(points.len(), atoms.len(), |s, a| {
                if of_atom(s, a) { at.charges[(points.start + s, 0)] } else { 0.0 }
            });
            let sites = crate::integrals::coulomb::sites::Sites {
                at: &c.points[points.clone()],
                zeta: Some(&c.zeta[points.clone()]),
            };
            let against = self.coulomb.center_matrices(q.as_ref(), sites, threshold);
            drop(q);
            let changed = self.matrices(&at.moved.subcols(3 * first, 3 * atoms.len()).to_owned());
            for ((x, changed), a) in changed.into_iter().enumerate().zip(atoms.clone().flat_map(|a| [a; 3])) {
                let (all, against) = (&all[x % 3], &against[a - first][x % 3]);
                let with = |i: usize, j: usize| if of_function[i] == a { all[(i, j)] } else { 0.0 } - against[(i, j)];
                let mut out = Mat::from_fn(all.nrows(), all.ncols(), |i, j| -changed[(i, j)] - with(i, j) - with(j, i));
                for (j, turned) in turned.iter().flatten().enumerate() {
                    out += turned * Scale(self.orientation.slope(j, 3 * first + x));
                }
                each(3 * first + x, out);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::{Request, request_of};
    use crate::integrals::Basis;
    use crate::planner::{Accuracy, Kind, Value};
    use crate::solvent::field::{How, points};
    use crate::solvent::{Speed, named};

    const EXACT: How = How { per_sphere: 110, residual: None, kept: true, threshold: 1e-14 };

    fn wet(solvent: &str) -> Request {
        // (6-31G* with Cartesian d functions: every kind of transformation, contraction and three atoms.)
        let atoms = "O 0 0 0.1\nH 0 0.76 -0.47\nCl 0.1 -1.4 -0.8\n";
        let mut request = Request { solvent: named(solvent), ..request_of("hf/6-31g*:cart", "0 1", atoms) };
        request.molecule.keep_frame();
        request
    }

    fn field(request: &Request, how: How) -> ReactionField {
        let basis = Basis::new(&request.molecule, &request.basis).unwrap();
        ReactionField::new(&request.molecule, &basis, request.solvent.unwrap(), how)
    }

    fn density(n: usize) -> Mat<f64> {
        let x = |i: usize, j: usize| ((i * 7 + j * 13) as f64 * 0.37).sin();
        Mat::from_fn(n, n, |i, j| if i == j { 1.0 } else { 0.05 * (x(i, j) + x(j, i)) })
    }

    /// Differences of `of` with coordinate `x` of the molecule.
    fn slope(request: &Request, how: How, x: usize, of: impl Fn(&ReactionField) -> Mat<f64>) -> Mat<f64> {
        // (Tiny steps: the third derivatives of the switching function have jumps, to which errors are linear in them.)
        let h = 5e-5;
        let at = |h: f64| {
            let mut r = request.clone();
            r.molecule.coords_bohr[x / 3][x % 3] += h;
            of(&field(&r, how))
        };
        let [p, m, pp, mm] = [h, -h, 2.0 * h, -2.0 * h].map(at);
        ((p - m) * Scale(8.0) - pp + mm) * Scale(1.0 / (12.0 * h))
    }

    fn matrices(f: &ReactionField, at: &AtFixedDensity) -> Vec<Mat<f64>> {
        let mut out = Vec::new();
        f.fock_derivatives(at, |x, m| {
            assert_eq!(x, out.len());
            out.push(m);
        });
        out
    }

    /// The second derivatives are those of the gradient, and the derivatives of the Fock matrix those of the solvent's part
    /// of it, with polar and nonpolar solvents.
    #[test]
    fn second_derivatives_are_differences_of_first() {
        for solvent in ["water", "toluene"] {
            let request = wet(solvent);
            let f = field(&request, EXACT);
            let d = density(f.shape().nbf);
            let at = f.second_derivatives(&d);
            let fock = matrices(&f, &at);
            assert_eq!(fock.len(), 9);
            for x in 0..9 {
                let expected = slope(&request, EXACT, x, |f| Mat::from_fn(9, 1, |y, _| f.gradient(&d)[y / 3][y % 3]));
                let off = (at.hessian.subcols(x, 1) - &expected).norm_max();
                let of = |f: &ReactionField| f.core() + f.response(&[&d], Speed::Static).remove(0);
                let off_fock = (&fock[x] - slope(&request, EXACT, x, of)).norm_max();
                println!("{solvent} {x}: {off:.1e}, Fock matrix {off_fock:.1e}");
                assert!(off < 1e-9 && off_fock < 1e-9, "{solvent} {x}: {off:e} {off_fock:e}");
            }
        }
    }

    /// By every route of the planner's list, at every accuracy, they are those of the exact route; and nothing changes
    /// when all moves together.
    #[test]
    fn every_route_has_the_same_second_derivatives() {
        let ids: Vec<_> = crate::edges(crate::input::Theory::HartreeFock)
            .iter()
            .filter(|e| e.output() == Kind::ReactionField)
            .map(|e| e.id())
            .collect();
        let request = wet("water");
        for (accuracy, allowed) in
            [(Accuracy::Spectroscopic, 1e-8), (Accuracy::Chemical, 1e-6), (Accuracy::Screening, 1e-4)]
        {
            let exact = field(&request, How { per_sphere: points(accuracy), ..EXACT });
            let d = density(exact.shape().nbf);
            let expected = exact.second_derivatives(&d);
            let fock = matrices(&exact, &expected);
            for id in &ids {
                let route = crate::hf::routes::Route { force: &[id], ..crate::hf::routes::Route::at(accuracy) };
                let Value::ReactionField(f) = route.solve(&request, Kind::ReactionField).unwrap().unwrap().value else {
                    unreachable!()
                };
                let found = f.second_derivatives(&d);
                let off = (&found.hessian - &expected.hessian).norm_max();
                let of_fock = matrices(&f, &found);
                let off_fock = of_fock.iter().zip(&fock).map(|(a, b)| (a - b).norm_max()).fold(0.0, f64::max);
                println!("{id} {accuracy:?}: {off:.1e}, Fock matrix {off_fock:.1e}");
                assert!(off < allowed && off_fock < allowed, "{id} {accuracy:?}: {off:e} {off_fock:e}");
                let all = |x: usize, k: usize| (0..3).map(|a| found.hessian[(3 * a + k, x)]).sum::<f64>();
                let worst = (0..27).map(|i| all(i / 3, i % 3).abs()).fold(0.0, f64::max);
                assert!(worst < allowed, "{id} {accuracy:?}: rows add up to {worst:e}");
                for k in 0..3 {
                    let sum = &of_fock[k] + &of_fock[3 + k] + &of_fock[6 + k];
                    assert!(sum.norm_max() < allowed, "{id} {accuracy:?}: {:e}", sum.norm_max());
                }
            }
        }
    }
}
