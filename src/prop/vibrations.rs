//! `prop.frequencies`: harmonic frequencies and normal modes.
//!
//! The Hessian over mass-weighted displacements √m x, without the translations and rotations of the whole molecule:
//! they are projected out, also where the geometry is not stationary and the rotations have a curvature of their
//! own. The eigenvalues are ω², a negative one belongs to an imaginary frequency.

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Side};

use super::{Property, shape};
use crate::input::Molecule;
use crate::planner::{Edge, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

/// Electron masses per dalton (CODATA 2018).
pub const ELECTRON_MASSES_PER_DALTON: f64 = 1822.888486209;
/// cm⁻¹ per hartree.
pub const WAVENUMBERS_PER_HARTREE: f64 = 219474.63136320;

/// The geometry is not stationary if a component of the gradient is larger (hartree/bohr); several times what an
/// optimization leaves.
const STATIONARY: f64 = 5e-4;

/// A molecule is linear if its smallest moment of inertia is below this times the largest: bent by less than 0.1°.
const LINEAR: f64 = 1e-6;

/// Harmonic vibrations.
#[derive(Clone, Debug)]
pub struct Vibrations {
    /// Ascending (cm⁻¹); imaginary ones as negative numbers.
    pub wavenumbers: Vec<f64>,
    /// Per mode a column: ∂x/∂Q over the 3N coordinates, Q the normal coordinate (dalton^−½).
    pub modes: Mat<f64>,
}

impl Vibrations {
    pub fn imaginary(&self) -> usize {
        self.wavenumbers.iter().filter(|w| **w < 0.0).count()
    }

    /// The displacements of every mode normalized to 1, mode by mode, and the reduced masses (dalton).
    pub fn cartesian(&self) -> (Vec<f64>, Vec<f64>) {
        let (mut all, mut masses) = (Vec::new(), Vec::new());
        for mode in self.modes.col_iter() {
            let n2 = mode.squared_norm_l2();
            all.extend(mode.iter().map(|x| x / n2.sqrt()));
            masses.push(1.0 / n2);
        }
        (all, masses)
    }
}

/// How a rigid molecule rotates.
#[derive(Clone, Debug)]
pub struct Rotor {
    /// Positions about the centre of mass (bohr).
    pub positions: Vec<[f64; 3]>,
    /// Principal moments of inertia (dalton·bohr²), ascending.
    pub moments: [f64; 3],
    pub kind: RotorKind,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RotorKind {
    Atom,
    Linear,
    Nonlinear,
}

impl Rotor {
    pub fn new(m: &Molecule, masses: &[f64]) -> Rotor {
        let total: f64 = masses.iter().sum();
        let centre: [f64; 3] =
            std::array::from_fn(|k| masses.iter().zip(&m.coords_bohr).map(|(m, r)| m * r[k]).sum::<f64>() / total);
        let positions: Vec<[f64; 3]> =
            m.coords_bohr.iter().map(|r| std::array::from_fn(|k| r[k] - centre[k])).collect();
        let inertia = Mat::from_fn(3, 3, |i, j| {
            let of = |(m, r): (&f64, &[f64; 3])| {
                m * (if i == j { r.iter().map(|x| x * x).sum::<f64>() } else { 0.0 } - r[i] * r[j])
            };
            masses.iter().zip(&positions).map(of).sum::<f64>()
        });
        let evd = inertia.self_adjoint_eigen(Side::Lower).expect("symmetric eigensolver failed");
        let moments: [f64; 3] = std::array::from_fn(|k| evd.S().column_vector()[k].max(0.0));
        let kind = match moments {
            _ if m.natm() == 1 => RotorKind::Atom,
            [least, _, largest] if least < LINEAR * largest => RotorKind::Linear,
            _ => RotorKind::Nonlinear,
        };
        Rotor { positions, moments, kind }
    }

    /// The axes about which a rotation leaves the nuclei where they are: of a linear molecule one, of an atom all.
    pub fn free_axes(&self) -> Vec<[f64; 3]> {
        let square = |r: &[f64; 3]| r.iter().map(|x| x * x).sum::<f64>();
        match self.kind {
            RotorKind::Atom => vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            RotorKind::Linear => {
                let far = self.positions.iter().max_by(|a, b| square(a).total_cmp(&square(b))).expect("atoms");
                vec![far.map(|x| x / square(far).sqrt())]
            }
            RotorKind::Nonlinear => Vec::new(),
        }
    }
}

/// An orthonormal basis of the translations and rotations over mass-weighted displacements, one per column.
fn rigid(rotor: &Rotor, masses: &[f64]) -> Mat<f64> {
    let n = 3 * masses.len();
    let mut found: Vec<Vec<f64>> = Vec::new();
    let directions = (0..3).map(|k| (true, k)).chain((0..3).map(|k| (false, k)));
    // Rotations of a linear molecule span two dimensions only, the third one here is what is left of rounding.
    let expected = match rotor.kind {
        RotorKind::Atom => 3,
        RotorKind::Linear => 5,
        RotorKind::Nonlinear => 6,
    };
    let mut rotations: Vec<Vec<f64>> = Vec::new();
    for (translation, k) in directions {
        let v: Vec<f64> = (0..n)
            .map(|x| {
                let (r, d) = (&rotor.positions[x / 3], x % 3);
                let u = match (translation, (d + 3 - k) % 3) {
                    (true, 0) => 1.0,
                    (true, _) | (false, 0) => 0.0,
                    // e_k × r
                    (false, 1) => -r[(k + 2) % 3],
                    (false, _) => r[(k + 1) % 3],
                };
                masses[x / 3].sqrt() * u
            })
            .collect();
        if translation { found.push(v) } else { rotations.push(v) }
    }
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let normalize = |v: &mut Vec<f64>| {
        let norm = dot(v, v).sqrt();
        v.iter_mut().for_each(|x| *x /= norm);
    };
    found.iter_mut().for_each(normalize);
    // The largest that is left first, twice against rounding.
    while found.len() < expected {
        for v in &mut rotations {
            for _ in 0..2 {
                for f in &found {
                    let c = dot(v, f);
                    v.iter_mut().zip(f).for_each(|(v, f)| *v -= c * f);
                }
            }
        }
        let largest = (0..rotations.len())
            .max_by(|&a, &b| dot(&rotations[a], &rotations[a]).total_cmp(&dot(&rotations[b], &rotations[b])));
        let mut v = rotations.swap_remove(largest.expect("a rotation is left"));
        normalize(&mut v);
        found.push(v);
    }
    Mat::from_fn(n, expected, |i, j| found[j][i])
}

/// The vibrations of `hessian` (hartree/bohr²).
pub fn vibrations(m: &Molecule, hessian: &Mat<f64>) -> Vibrations {
    let masses = m.masses();
    let n = 3 * masses.len();
    let root: Vec<f64> = (0..n).map(|x| masses[x / 3].sqrt()).collect();
    let h = Mat::from_fn(n, n, |i, j| 0.5 * (hessian[(i, j)] + hessian[(j, i)]) / (root[i] * root[j]));
    let t = rigid(&Rotor::new(m, &masses), &masses);
    // P H P + shift · (1 − P) with P = 1 − T Tᵀ: the shift, larger than any eigenvalue, puts the translations and
    // rotations behind the vibrations.
    let par = faer::get_global_parallelism();
    let shift = 1.0 + 2.0 * (0..n).map(|j| (0..n).map(|i| h[(i, j)].abs()).sum::<f64>()).fold(0.0, f64::max);
    let ht = &h * &t;
    let tht = t.transpose() * &ht;
    let mut a = h;
    matmul(a.as_mut(), Accum::Add, &ht, t.transpose(), -1.0, par);
    matmul(a.as_mut(), Accum::Add, &t, ht.transpose(), -1.0, par);
    let inner = &t * (tht + faer::Scale(shift) * Mat::<f64>::identity(t.ncols(), t.ncols()));
    matmul(a.as_mut(), Accum::Add, &inner, t.transpose(), 1.0, par);
    let evd = a.self_adjoint_eigen(Side::Lower).expect("symmetric eigensolver failed");
    let vibrations = n - t.ncols();
    let wavenumber = |k: usize| {
        let w2 = evd.S().column_vector()[k] / ELECTRON_MASSES_PER_DALTON;
        w2.signum() * w2.abs().sqrt() * WAVENUMBERS_PER_HARTREE
    };
    Vibrations {
        wavenumbers: (0..vibrations).map(wavenumber).collect(),
        modes: Mat::from_fn(n, vibrations, |i, k| evd.U()[(i, k)] / root[i]),
    }
}

pub struct Frequencies;

impl Edge for Frequencies {
    fn id(&self) -> &'static str {
        "prop.frequencies"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Gradient, Kind::Hessian]
    }

    fn output(&self) -> Kind {
        Kind::Frequencies
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let Shape::Hessian { natm, model } = inputs[2] else { return None };
        let n = 3 * natm;
        Some((super::dense(n, 4, ctx.cores()), shape(n * (n + 1), *model)))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, Value::Gradient { gradient, .. }, Value::Hessian { hessian, model, .. }] = inputs else {
            unreachable!()
        };
        let largest = gradient.as_flattened().iter().fold(0f64, |m, g| m.max(g.abs()));
        if largest > STATIONARY {
            ctx.warn(&format!(
                "the geometry is not stationary (largest gradient {largest:.1e} hartree/bohr): its harmonic \
                 frequencies mean little; optimize it first with [optimize]"
            ));
        }
        Ok(Value::Property(Property::Vibrations(vibrations(mol.molecule(), hessian)), *model))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn molecule(atoms: &str) -> Molecule {
        crate::input::request_of("hf/sto-3g", "0 1", atoms).molecule
    }

    /// Springs of force constant 0.3 between all atoms at their distances: the Hessian of a stationary geometry.
    fn springs(m: &Molecule) -> Mat<f64> {
        let mut h = Mat::zeros(3 * m.natm(), 3 * m.natm());
        for a in 0..m.natm() {
            for b in 0..a {
                let d: [f64; 3] = std::array::from_fn(|k| m.coords_bohr[a][k] - m.coords_bohr[b][k]);
                let r2: f64 = d.iter().map(|x| x * x).sum();
                for i in 0..3 {
                    for j in 0..3 {
                        let v = 0.3 * d[i] * d[j] / r2;
                        for (x, y, s) in [(a, a, v), (b, b, v), (a, b, -v), (b, a, -v)] {
                            h[(3 * x + i, 3 * y + j)] += s;
                        }
                    }
                }
            }
        }
        h
    }

    /// Two masses on a spring: ω² = k/μ. Isotopes change it, a rotation of the molecule does not; an atom has none.
    #[test]
    fn a_diatomic_has_the_frequency_of_its_reduced_mass() {
        for (atoms, masses) in [
            ("H 0 0 0\nF 0 0 0.9", [1.00782503223, 18.99840316273]),
            ("2H 0.1 0.2 0\nF 0.5 0.9 0.3", [2.01410177812, 18.99840316273]),
        ] {
            let m = molecule(atoms);
            let v = vibrations(&m, &springs(&m));
            let mu = 1.0 / (1.0 / masses[0] + 1.0 / masses[1]);
            let want = (0.3 / (mu * ELECTRON_MASSES_PER_DALTON)).sqrt() * WAVENUMBERS_PER_HARTREE;
            assert!(v.wavenumbers.len() == 1 && (v.wavenumbers[0] - want).abs() < 1e-8, "{:?} {want}", v.wavenumbers);
            assert!((v.cartesian().1[0] * (0..6).map(|i| v.modes[(i, 0)].powi(2)).sum::<f64>() - 1.0).abs() < 1e-12);
        }
        let atom = molecule("He 0 0 0");
        assert!(vibrations(&atom, &Mat::zeros(3, 3)).wavenumbers.is_empty());
    }

    /// 3N − 5 vibrations of a linear molecule, 3N − 6 of a bent one; a negative curvature gives a negative number,
    /// and none for the rotations, whatever curvature they have.
    #[test]
    fn rigid_motions_are_left_out_and_imaginary_frequencies_are_negative() {
        for (atoms, count) in [
            ("O 1 1 -1.2\nC 1 1 0\nO 1 1 1.2", 4),
            ("O 0.3 -1.2 0.3\nC 0 0 0\nO -0.3 1.2 -0.3", 4),
            ("O 0 0 0.1\nH 0 0.7 -0.5\nH 0 -0.7 -0.5", 3),
        ] {
            let m = molecule(atoms);
            let mut h = springs(&m);
            let v = vibrations(&m, &h);
            assert_eq!(v.wavenumbers.len(), count);
            assert!(v.wavenumbers.iter().all(|w| *w > -1e-3), "{:?}", v.wavenumbers);
            // Along the rigid motions: nothing changes. Everywhere: every frequency becomes imaginary.
            let unweighted = Mat::from_fn(9, 9, |i, j| if i == j { m.masses()[i / 3] } else { 0.0 });
            let t = rigid(&Rotor::new(&m, &m.masses()), &m.masses());
            let t = Mat::from_fn(9, t.ncols(), |i, j| t[(i, j)] * unweighted[(i, i)].sqrt());
            let bent = vibrations(&m, &(&h - &t * t.transpose()));
            let same = v.wavenumbers.iter().zip(&bent.wavenumbers).all(|(a, b)| (a - b).abs() < 1e-2);
            assert!(same, "{:?} {:?}", v.wavenumbers, bent.wavenumbers);
            h -= &unweighted;
            assert_eq!(vibrations(&m, &h).imaginary(), count);
        }
    }
}
