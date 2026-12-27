//! Derivatives of what the solvent adds to energies with respect to the positions of the nuclei.
//!
//! Energies, responses and properties are quadratic forms V_iᵀ Q V_j in potentials V = a V_n − V_e[D] of nuclei and
//! densities (`field.rs`). At fixed densities (their own change is the affair of whoever made them)
//!
//! ∂(V_iᵀ Q V_j) = V_iᵀ ∂Q V_j + (Q V_j)·∂V_i + (Q V_i)·∂V_j.
//!
//! ∂Q is made of what [`Solved`](surface::Solved) keeps (`surface::derivatives`). ∂V has the motion of the points, which go with the atoms
//! of their spheres and turn as the grids there follow the molecule (`orientation.rs`), of the nuclei and of the basis functions. All of it is a sum over pairs of points, and over points
//! and pairs of functions, made on the way: nothing of the size of points², or of a matrix for every coordinate, is kept,
//! whatever the route of the reaction field.

use faer::{Mat, Scale};

use super::field::ReactionField;
use super::surface::{self, radial};
use super::{Speed, cds};
use crate::integrals::lanes::V;

/// The potential V = `nuclei` V_n − V_e[`density`]: that of the whole molecule has 1 and its density.
#[derive(Clone, Copy)]
pub struct Source<'a> {
    pub nuclei: f64,
    /// Of a matrix that is not symmetric only the symmetric part counts.
    pub density: Option<&'a Mat<f64>>,
}

/// The sum over (i, j, x) of x V_iᵀ Q V_j for sources i and j.
pub type Form<'a> = &'a [(usize, usize, f64)];

/// The share of the threshold for potentials that is used for the derivatives.
const SCREEN: f64 = 1e-2;

impl ReactionField {
    /// The derivatives (atoms × directions) of every form of `forms` in the potentials of `sources`, at fixed densities.
    pub fn derivatives(&self, sources: &[Source], forms: &[Form], speed: Speed) -> Vec<Vec<[f64; 3]>> {
        let (points, n) = (self.cavity.len(), sources.len());
        let symmetric: Vec<Mat<f64>> = (sources.iter())
            .filter_map(|s| s.density)
            .map(|d| Mat::from_fn(d.nrows(), d.ncols(), |i, j| 0.5 * (d[(i, j)] + d[(j, i)])))
            .collect();
        let densities: Vec<&Mat<f64>> = symmetric.iter().collect();
        // The sources with a density.
        let with: Vec<usize> = (0..n).filter(|&i| sources[i].density.is_some()).collect();
        let mut v = Mat::from_fn(points, n, |s, i| sources[i].nuclei * self.nuclear[(s, 0)]);
        if !with.is_empty() {
            let electrons = self.potentials(&densities);
            for (k, &i) in with.iter().enumerate() {
                v.col_mut(i).iter_mut().zip(electrons.col(k).iter()).for_each(|(v, e)| *v -= e);
            }
        }
        // Forms with symmetric coefficients: the sum of x_ij V_iᵀ Q V_j = V_iᵀ Q (Σ_j x_ij V_j), i and j over the sources
        // that are in the form. A column for every such i.
        let within = |f: usize| (0..n).filter(move |&i| forms[f].iter().any(|&(a, b, _)| a == i || b == i));
        let columns: Vec<(usize, usize)> = (0..forms.len()).flat_map(|f| within(f).map(move |i| (f, i))).collect();
        let x = Mat::from_fn(n, columns.len(), |j, k| {
            let (f, i) = columns[k];
            let of = |&(a, b, c): &(usize, usize, f64)| {
                0.5 * c * (f64::from(u8::from((a, b) == (i, j))) + f64::from(u8::from((a, b) == (j, i))))
            };
            forms[f].iter().map(of).sum::<f64>()
        });
        let of_forms: Vec<usize> = columns.iter().map(|c| c.0).collect();
        let solved = self.solve(&v, speed);
        drop(v);
        // What stands next to V_i in a form, and its charges.
        let every = |m: &Mat<f64>| Mat::from_fn(points, columns.len(), |s, k| m[(s, columns[k].1)]);
        // See `Solved`: V_iᵀ ∂Q V_j = u_iᵀ ∂S u_j − (1 − f)/2 (u_iᵀ ∂S t_j + t_iᵀ ∂S u_j) + (1 − f) c/2 (z_iᵀ ∂G w_j + z_jᵀ ∂G w_i).
        let b = (&solved.u - &solved.t * Scale(solved.rest)) * &x;
        let w = &solved.w * &x * Scale(solved.rest * (1.0 - solved.rest) / (2.0 * std::f64::consts::PI));
        let mut out = surface::derivatives(
            &self.cavity,
            [&every(&solved.u), &b],
            [&every(&solved.z), &w],
            &of_forms,
            forms.len(),
        );
        drop((b, w));
        let charges = solved.charges() * &x * Scale(2.0);
        drop(solved);
        self.add_nuclei(sources, &columns, &charges, &mut out);
        // (All so far is about points and nuclei alone.)
        out.iter_mut().for_each(|out| self.orientation.turn(out));
        if with.is_empty() {
            return out;
        }
        // −V_e: of every form with every density in it, as (column, form, density).
        let columns: Vec<(usize, usize, usize)> = (columns.iter().enumerate())
            .filter_map(|(c, &(f, i))| with.iter().position(|&w| w == i).map(|k| (c, f, k)))
            .collect();
        let q = Mat::from_fn(points, columns.len(), |s, c| -charges[(s, columns[c].0)]);
        let threshold = SCREEN * self.threshold;
        let arms = self.cavity.arms();
        let slopes = self.coulomb.at_sites::<3>(&densities, self.sites(), threshold);
        for (c, &(_, f, k)) in columns.iter().enumerate() {
            let mut torque = [0.0; 3];
            for (s, slope) in slopes[k].iter().enumerate() {
                let (force, arm) = (slope.map(|x| q[(s, c)] * x), arms[s]);
                for axis in 0..3 {
                    out[f][self.cavity.atoms[s]][axis] += force[axis];
                    let (k, l) = ((axis + 1) % 3, (axis + 2) % 3);
                    torque[axis] += arm[k] * force[l] - arm[l] * force[k];
                }
            }
            self.orientation.add_torque(torque, &mut out[f]);
        }
        drop(slopes);
        let of: Vec<usize> = columns.iter().map(|c| c.2).collect();
        let atoms = self.cavity.centers.len();
        let centers = self.coulomb.center_derivatives(&densities, &of, q.as_ref(), self.sites(), threshold, atoms);
        for (&(_, f, _), one) in columns.iter().zip(&centers) {
            crate::par::add_into(out[f].as_flattened_mut(), one.as_flattened());
        }
        out
    }

    /// Σ_s q_s ∂(a V_n)_s with the charges of `columns`, each of (form, source): points and nuclei move against each other.
    fn add_nuclei(
        &self,
        sources: &[Source],
        columns: &[(usize, usize)],
        charges: &Mat<f64>,
        out: &mut [Vec<[f64; 3]>],
    ) {
        let c = &self.cavity;
        for (f, out) in out.iter_mut().enumerate() {
            let own = || columns.iter().enumerate().filter(|(_, column)| column.0 == f);
            let q: Vec<f64> =
                (0..c.len()).map(|s| own().map(|(k, &(_, i))| sources[i].nuclei * charges[(s, k)]).sum()).collect();
            if q.iter().all(|&q| q == 0.0) {
                continue;
            }
            let forces = crate::par::map(c.centers.len(), |a| {
                let mut on = vec![[0.0; 3]; c.centers.len()];
                for s in 0..c.len() {
                    let x: [f64; 3] = std::array::from_fn(|k| c.points[s][k] - c.centers[a][k]);
                    let r2 = x.iter().map(|x| x * x).sum();
                    let [_, g1] = radial::<2>(V::splat(c.zeta[s]), V::splat(r2));
                    for k in 0..3 {
                        let force = q[s] * f64::from(self.charges[a]) * g1.0[0] * x[k];
                        on[c.atoms[s]][k] += force;
                        on[a][k] -= force;
                    }
                }
                on
            });
            forces.iter().for_each(|on| crate::par::add_into(out.as_flattened_mut(), on.as_flattened()));
        }
    }

    /// The derivatives of all the solvent adds to the energy of the density `d` of all electrons, which stays as it is.
    pub fn gradient(&self, d: &Mat<f64>) -> Vec<[f64; 3]> {
        self.gradient_of_form(&[Source { nuclei: 1.0, density: Some(d) }], &[(0, 0, 0.5)])
    }

    /// The derivatives of an energy that the polarized solvent gives as this form in equilibrium, and of CDS.
    pub fn gradient_of_form(&self, sources: &[Source], form: Form) -> Vec<[f64; 3]> {
        let mut out = self.derivatives(sources, &[form], Speed::Static).pop().expect("one form");
        let cds = cds::gradient(&self.charges, &self.cavity.centers, &self.solvent, cds::POINTS, &self.orientation);
        crate::par::add_into(out.as_flattened_mut(), cds.as_flattened());
        out
    }
}
