//! `prop.potential` and `prop.field_gradients`: the electrostatic potential at given points, and its second
//! derivatives at the nuclei.
//!
//! The electrons' part comes from their density in Hermite Gaussians (`src/integrals/coulomb.rs`), made once: a
//! point costs one recurrence for every pair of primitives.

use faer::Mat;

use super::{Property, shape};
use crate::input::Molecule;
use crate::integrals::Basis;
use crate::integrals::coulomb::{Coulomb, SECONDS_PER_POINT};
use crate::planner::{Edge, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

/// The error a value may have from what screening leaves out, over the integral threshold: potentials are
/// compared to 1e-6 hartree at best, whatever the energy needs.
const SCREEN: f64 = 100.0;

/// Seconds per unit of screened pair work for the density in Hermite Gaussians.
pub(super) const SECONDS_PER_PAIR: f64 = 6e-7;

/// Potential of the nuclei and the electrons at `points` (bohr), in hartree/e.
pub fn potential(
    m: &Molecule,
    basis: &Basis,
    d: &Mat<f64>,
    points: &[[f64; 3]],
    threshold: f64,
) -> Result<Vec<f64>, String> {
    let z = m.charges();
    let mut nuclear = Vec::with_capacity(points.len());
    for (i, p) in points.iter().enumerate() {
        let mut v = 0.0;
        for (a, r) in m.coords_bohr.iter().enumerate() {
            let distance = (0..3).map(|k| (r[k] - p[k]).powi(2)).sum::<f64>().sqrt();
            if distance < 1e-8 {
                return Err(format!(
                    "point {} of the electrostatic potential is at the nucleus of atom {}",
                    i + 1,
                    a + 1
                ));
            }
            v += f64::from(z[a]) / distance;
        }
        nuclear.push(v);
    }
    let electrons = Coulomb::new(basis).at_points::<1>(d, points, threshold);
    Ok(nuclear.iter().zip(electrons).map(|(n, [e])| n - e).collect())
}

/// Of every element of a symmetric tensor, its place in xx, xy, xz, yy, yz, zz.
pub(super) const PLACE: [[usize; 3]; 3] = [[0, 1, 2], [1, 3, 4], [2, 4, 5]];

/// ∂²V/∂r_i∂r_j of the other nuclei and of the electrons at every nucleus, without its trace (which is that of the
/// density there).
pub fn field_gradients(m: &Molecule, basis: &Basis, d: &Mat<f64>, threshold: f64) -> Vec<[[f64; 3]; 3]> {
    let z = m.charges();
    let electrons = Coulomb::new(basis).at_points::<6>(d, &m.coords_bohr, threshold);
    let at = |(a, e): (usize, &[f64; 6])| {
        let mut out: [[f64; 3]; 3] = PLACE.map(|row| row.map(|k| -e[k]));
        for (b, r) in m.coords_bohr.iter().enumerate().filter(|(b, _)| *b != a) {
            let x: [f64; 3] = std::array::from_fn(|k| r[k] - m.coords_bohr[a][k]);
            let r2: f64 = x.iter().map(|x| x * x).sum();
            for i in 0..3 {
                for j in 0..3 {
                    let trace = if i == j { r2 } else { 0.0 };
                    out[i][j] += f64::from(z[b]) * (3.0 * x[i] * x[j] - trace) / r2.powf(2.5);
                }
            }
        }
        let third = (out[0][0] + out[1][1] + out[2][2]) / 3.0;
        (0..3).for_each(|i| out[i][i] -= third);
        out
    };
    electrons.iter().enumerate().map(at).collect()
}

/// Time and memory at `points` points, each a recurrence of `functions` times the work of the potential.
fn cost(basis: &Shape, points: usize, functions: f64, ctx: &PlanCtx) -> Option<Estimate> {
    let Shape::Basis { nbf, screened_pair_work: w, .. } = *basis else { return None };
    let at_points = SECONDS_PER_POINT * functions * points as f64 * w;
    Some(Estimate {
        time_s: 1e-4 + SECONDS_PER_PAIR * w + crate::par::wall_time(at_points, ctx.cores(), 0.9),
        // The density matrix, and the shell pairs (less than a matrix over functions per primitive pair).
        memory_bytes: (12 * nbf * nbf * 8) as u64 + 1_000_000,
        disk_bytes: 0,
    })
}

pub struct Potential;

impl Edge for Potential {
    fn id(&self) -> &'static str {
        "prop.potential"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis, Kind::Scf, Kind::Points]
    }

    fn output(&self) -> Kind {
        Kind::ElectrostaticPotential
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [_, basis, Shape::Scf { model, .. }, Shape::Points(points)] = inputs else { return None };
        Some((cost(basis, *points, 1.0, ctx)?, shape(*points, *model)))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, Value::Scf(r), Value::Points(points)] = inputs else { unreachable!() };
        let threshold = SCREEN * ctx.accuracy().integral_threshold();
        let v = potential(mol.molecule(), basis.basis(), &r.density(), points, threshold)?;
        Ok(Value::Property(Property::Potential(v), r.model))
    }
}

pub struct FieldGradients;

impl Edge for FieldGradients {
    fn id(&self) -> &'static str {
        "prop.field_gradients"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis, Kind::Scf]
    }

    fn output(&self) -> Kind {
        Kind::FieldGradients
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [Shape::Molecule { natm, .. }, basis, Shape::Scf { model, .. }] = inputs else { return None };
        Some((cost(basis, *natm, 4.0, ctx)?, shape(9 * natm, *model)))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, Value::Scf(r)] = inputs else { unreachable!() };
        let threshold = SCREEN * ctx.accuracy().integral_threshold();
        let g = field_gradients(mol.molecule(), basis.basis(), &r.density(), threshold);
        Ok(Value::Property(Property::FieldGradients(g), r.model))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The derivatives of the electrons' potential are its differences, and nothing of it is lost to screening:
    /// with a threshold of zero it is the same.
    #[test]
    fn second_derivatives_are_differences_of_the_potential() {
        let r = crate::input::request_of("hf/6-31++g**", "0 1", "O 0 0 0.1\nH 0 0.75 -0.47\nH 0.1 -0.76 -0.45\n");
        let basis = Basis::new(&r.molecule, &r.basis).unwrap();
        let d = crate::hf::sad_density(&r.molecule, &basis);
        let coulomb = Coulomb::new(&basis);
        let v = |p: [f64; 3]| coulomb.at_points::<1>(&d, &[p], 0.0)[0][0];
        const H: f64 = 2e-3;
        for p in [[0.3, -0.2, 0.5], [2.0, 1.0, -3.0], [0.0, 0.0, 30.0]] {
            assert!((v(p) - coulomb.at_points::<1>(&d, &[p], 1e-9)[0][0]).abs() < 1e-8);
            let second = coulomb.at_points::<6>(&d, &[p], 0.0)[0];
            for (k, (i, j)) in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)].into_iter().enumerate() {
                let difference = |h: f64| {
                    let at = |a: f64, b: f64| {
                        let mut p = p;
                        p[i] += a * h;
                        p[j] += b * h;
                        v(p)
                    };
                    (at(1.0, 1.0) - at(1.0, -1.0) - at(-1.0, 1.0) + at(-1.0, -1.0)) / (4.0 * h * h)
                };
                // The error of a difference falls with the square of its step: two steps remove it.
                let want = (4.0 * difference(H) - difference(2.0 * H)) / 3.0;
                assert!((second[k] - want).abs() < 1e-5, "{p:?} {i}{j}: {} {want}", second[k]);
            }
        }
        // Far away: the charge over the distance.
        assert!((v([0.0, 0.0, 1000.0]) * 1000.0 - 10.0).abs() < 1e-2);
    }
}
