//! `prop.thermochemistry`: the ideal gas of rigid rotors with harmonic vibrations.
//!
//! In atomic units, with k T in hartree:
//! - translation q = (m k T / 2π)^{3/2} k T / p, rotation q = 2 I k T / σ (linear) or √π Π √(2 I k T) / σ;
//! - an electronic degeneracy of 2S + 1, and no excited electronic states;
//! - vibrations of real frequency only.

use super::vibrations::{ELECTRON_MASSES_PER_DALTON, Rotor, RotorKind, Vibrations, WAVENUMBERS_PER_HARTREE};
use super::{Property, shape};
use crate::input::Molecule;
use crate::planner::{Edge, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

/// Boltzmann constant (hartree/K, CODATA 2018).
const BOLTZMANN: f64 = 3.166_811_563_455_6e-6;
/// Atomic unit of pressure, hartree/bohr³, in atm.
const ATMOSPHERES: f64 = 2.942_101_569_7e13 / 101_325.0;
/// 1 mol/L, in molecules per bohr³.
const ONE_MOLAR: f64 = 6.022_140_76e26 * 1.481_847_114_721_6e-31;

/// Atoms closer than this (bohr) to the image of an atom are at the same place: twice the last
/// step of an atom that the loosest optimization allows. Codes that ask for exact symmetry count fewer rotations.
const SAME_PLACE: f64 = 0.02;

/// Temperature (K) and pressure (atm).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Conditions {
    pub temperature: f64,
    pub pressure: f64,
}

impl Default for Conditions {
    fn default() -> Self {
        Conditions { temperature: 298.15, pressure: 1.0 }
    }
}

/// The pressure (atm) of an ideal gas of 1 mol/L at a temperature (K): c R T.
pub fn pressure_of_one_molar(temperature: f64) -> f64 {
    ONE_MOLAR * BOLTZMANN * temperature * ATMOSPHERES
}

/// Energies include that of the electrons (hartree); entropy and heat capacity (constant volume) in hartree/K.
#[derive(Clone, Debug)]
pub struct Thermochemistry {
    pub conditions: Conditions,
    pub symmetry_number: usize,
    pub zero_point_energy: f64,
    pub internal_energy: f64,
    pub enthalpy: f64,
    pub entropy: f64,
    pub free_energy: f64,
    pub heat_capacity: f64,
}

/// The rotations that carry a molecule, its isotopes included, to where it was.
pub fn symmetry_number(m: &Molecule, masses: &[f64], rotor: &Rotor) -> usize {
    let r = &rotor.positions;
    let n = r.len();
    let same = |a: usize, b: usize| m.symbols[a].eq_ignore_ascii_case(&m.symbols[b]) && masses[a] == masses[b];
    let distance = |a: [f64; 3], b: [f64; 3]| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt();
    // Whether every atom comes to the place of one like it.
    let symmetric = |image: &dyn Fn([f64; 3]) -> [f64; 3]| {
        (0..n).all(|a| {
            let at = image(r[a]);
            (0..n).any(|b| same(a, b) && distance(at, r[b]) < SAME_PLACE)
        })
    };
    match rotor.kind {
        RotorKind::Atom => return 1,
        RotorKind::Linear => return if symmetric(&|x| x.map(|x| -x)) { 2 } else { 1 },
        RotorKind::Nonlinear => {}
    }
    let from_centre: Vec<f64> = r.iter().map(|x| distance(*x, [0.0; 3])).collect();
    let alike = |a: usize| -> Vec<usize> {
        (0..n).filter(|&b| same(a, b) && (from_centre[a] - from_centre[b]).abs() < SAME_PLACE).collect()
    };
    // A rotation is known from where it carries two atoms that are not on a line with the centre: two with few
    // atoms like them, among those that define it well.
    let area = |a: usize, b: usize| cross(r[a], r[b]).iter().map(|x| x * x).sum::<f64>().sqrt();
    let pairs = || (0..n).flat_map(|a| (0..a).map(move |b| (a, b)));
    let largest = pairs().map(|(a, b)| area(a, b)).fold(0.0, f64::max);
    let like: Vec<Vec<usize>> = (0..n).map(alike).collect();
    let (a, b) = pairs()
        .filter(|&(a, b)| area(a, b) > 0.3 * largest)
        .min_by_key(|&(a, b)| like[a].len() * like[b].len())
        .expect("a molecule that is not linear");
    let frame = frame(r[a], r[b]);
    let mut found = 0;
    for &x in &like[a] {
        for &y in &like[b] {
            if (distance(r[x], r[y]) - distance(r[a], r[b])).abs() > 2.0 * SAME_PLACE {
                continue;
            }
            // (Proper rotations only: both frames are right-handed.)
            let to = self::frame(r[x], r[y]);
            let rotated = |p: [f64; 3]| {
                let c: [f64; 3] = std::array::from_fn(|i| (0..3).map(|k| frame[i][k] * p[k]).sum());
                std::array::from_fn(|k| (0..3).map(|i| to[i][k] * c[i]).sum())
            };
            found += usize::from(symmetric(&rotated));
        }
    }
    found.max(1)
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|k| a[(k + 1) % 3] * b[(k + 2) % 3] - a[(k + 2) % 3] * b[(k + 1) % 3])
}

/// Right-handed orthonormal axes: along a, normal to a and b, and the third.
fn frame(a: [f64; 3], b: [f64; 3]) -> [[f64; 3]; 3] {
    let unit = |v: [f64; 3]| {
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        v.map(|x| x / norm)
    };
    let (x, z) = (unit(a), unit(cross(a, b)));
    [x, cross(z, x), z]
}

/// The gas of molecules `m` with electronic energy `energy`.
pub fn thermochemistry(m: &Molecule, energy: f64, v: &Vibrations, conditions: Conditions) -> Thermochemistry {
    let masses = m.masses();
    let rotor = Rotor::new(m, &masses);
    let sigma = symmetry_number(m, &masses, &rotor);
    let kt = BOLTZMANN * conditions.temperature;
    let mass = masses.iter().sum::<f64>() * ELECTRON_MASSES_PER_DALTON;
    let q = (mass * kt / (2.0 * std::f64::consts::PI)).powf(1.5) * kt * ATMOSPHERES / conditions.pressure;
    // Energy in k T, entropy and heat capacity in k.
    let (mut e, mut s, mut c) = (1.5, 2.5 + q.ln() + f64::from(m.multiplicity).ln(), 1.5);
    let turn = |i: f64| 2.0 * i * ELECTRON_MASSES_PER_DALTON * kt;
    let rotation = match rotor.kind {
        RotorKind::Atom => None,
        RotorKind::Linear => Some((1.0, turn(rotor.moments[2]))),
        RotorKind::Nonlinear => {
            let q = rotor.moments.iter().map(|&i| turn(i).sqrt()).product::<f64>();
            Some((1.5, std::f64::consts::PI.sqrt() * q))
        }
    };
    if let Some((half, q)) = rotation {
        e += half;
        c += half;
        s += half + (q / sigma as f64).ln();
    }
    let mut zero_point_energy = 0.0;
    for w in v.wavenumbers.iter().filter(|w| **w > 0.0) {
        let quantum = w / WAVENUMBERS_PER_HARTREE;
        zero_point_energy += 0.5 * quantum;
        let x = quantum / kt;
        // 1/(eˣ − 1), also for small x.
        let occupied = 1.0 / x.exp_m1();
        e += x * occupied;
        s += x * occupied - (-(-x).exp_m1()).ln();
        c += x * x * occupied * (1.0 + occupied);
    }
    let internal_energy = energy + zero_point_energy + e * kt;
    let (enthalpy, entropy) = (internal_energy + kt, s * BOLTZMANN);
    Thermochemistry {
        conditions,
        symmetry_number: sigma,
        zero_point_energy,
        internal_energy,
        enthalpy,
        entropy,
        free_energy: enthalpy - conditions.temperature * entropy,
        heat_capacity: c * BOLTZMANN,
    }
}

pub struct IdealGas;

impl Edge for IdealGas {
    fn id(&self) -> &'static str {
        "prop.thermochemistry"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Conditions, Kind::Scf, Kind::Frequencies]
    }

    fn output(&self) -> Kind {
        Kind::Thermochemistry
    }

    fn estimate(&self, inputs: &[&Shape], _: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [Shape::Molecule { natm, .. }, _, Shape::Scf { model, .. }, _] = inputs else { return None };
        // The search for rotations: every image of two atoms, all pairs of atoms compared.
        let time_s = 1e-5 + 1e-8 * (*natm as f64).powi(3);
        Some((Estimate { time_s, memory_bytes: (*natm * natm * 8) as u64, disk_bytes: 0 }, shape(8, *model)))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, Value::Conditions(conditions), Value::Scf(r), Value::Property(Property::Vibrations(v), _)] = inputs
        else {
            unreachable!()
        };
        if v.imaginary() > 0 {
            ctx.warn(&format!("thermochemistry without the {} imaginary frequencies", v.imaginary()));
        }
        let t = thermochemistry(mol.molecule(), r.energy, v, *conditions);
        Ok(Value::Property(Property::Thermochemistry(t), r.model))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sigma(atoms: &str) -> usize {
        let m = crate::input::request_of("hf/sto-3g", "0 1", atoms).molecule;
        let masses = m.masses();
        symmetry_number(&m, &masses, &Rotor::new(&m, &masses))
    }

    /// Molecules of known point groups, askew, with positions off by a few mÅ.
    #[test]
    fn symmetry_numbers_of_point_groups() {
        let ring = |symbol: &str, n: usize, r: f64, z: f64, turn: f64| -> String {
            let at = |i: usize| std::f64::consts::TAU * (i as f64 + turn) / n as f64;
            (0..n).map(|i| format!("{symbol} {} {} {z}\n", r * at(i).cos(), r * at(i).sin())).collect()
        };
        let tetrahedron = |labels: [&str; 4]| {
            let corners = ["1 1 1", "1 -1 -1", "-1 1 -1", "-1 -1 1"];
            let h = labels.iter().zip(corners).map(|(l, c)| {
                let c: Vec<f64> = c.split(' ').map(|x| 0.629 * x.parse::<f64>().unwrap()).collect();
                format!("{l} {} {} {}\n", c[0], c[1], c[2])
            });
            format!("C 0 0 0\n{}", h.collect::<String>())
        };
        let octahedron = "S 0 0 0\nF 1.56 0 0\nF -1.56 0 0\nF 0 1.56 0\nF 0 -1.56 0\nF 0 0 1.56\nF 0 0 -1.56\n";
        let cases = [
            ("He 0 0 0\n".to_string(), 1),
            ("H 0 0 0\nF 0 0 0.9\n".to_string(), 1),
            ("O 0 0 -1.2\nC 0 0 0\nO 0 0 1.2\n".to_string(), 2),
            ("O 0 0 -1.2\nC 0 0 0\n18O 0 0 1.2\n".to_string(), 1),
            ("O 0 0 0.1\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n".to_string(), 2),
            ("O 0 0 0.1\nH 0 0.757 -0.469\n2H 0 -0.757 -0.469\n".to_string(), 1),
            (format!("N 0 0 0.1\n{}", ring("H", 3, 0.94, -0.27, 0.0)), 3),
            (format!("B 0 0 0\n{}", ring("F", 3, 1.31, 0.0, 0.0)), 6),
            (format!("{}{}", ring("C", 6, 1.39, 0.0, 0.0), ring("H", 6, 2.48, 0.0, 0.0)), 12),
            // Staggered ethane.
            (
                format!("C 0 0 0.76\nC 0 0 -0.76\n{}{}", ring("H", 3, 1.02, 1.16, 0.0), ring("H", 3, 1.02, -1.16, 0.5)),
                6,
            ),
            (tetrahedron(["H", "H", "H", "H"]), 12),
            (tetrahedron(["2H", "H", "H", "H"]), 3),
            (tetrahedron(["F", "Cl", "Br", "H"]), 1),
            (octahedron.to_string(), 24),
        ];
        let (cu, su) = (0.7f64.cos(), 0.7f64.sin());
        for (atoms, want) in cases {
            assert_eq!(sigma(&atoms), want, "{atoms}");
            let askew: String = atoms
                .lines()
                .enumerate()
                .map(|(i, l)| {
                    let w: Vec<&str> = l.split_whitespace().collect();
                    let [x, y, z]: [f64; 3] = std::array::from_fn(|k| w[k + 1].parse().unwrap());
                    let (x, y) = (cu * x - su * y, su * x + cu * y);
                    let (y, z) = (cu * y - su * z + 3.0, su * y + cu * z);
                    // (A shift along the bonds of a linear molecule would bend it.)
                    let off = if want > 2 { 2e-3 * (i as f64).sin() } else { 0.0 };
                    format!("{} {} {y} {z}\n", w[0], x + off)
                })
                .collect();
            assert_eq!(sigma(&askew), want, "{askew}");
        }
    }

    /// Helium at 298.15 K and 1 atm: 126.15 J/(mol K); its enthalpy is 5/2 k T. Twice the pressure takes k ln 2.
    #[test]
    fn an_atom_has_the_entropy_of_sackur_and_tetrode() {
        let m = crate::input::request_of("hf/sto-3g", "0 1", "He 0 0 0").molecule;
        let v = Vibrations { wavenumbers: vec![], modes: faer::Mat::zeros(3, 0) };
        let of = |pressure| thermochemistry(&m, -2.0, &v, Conditions { pressure, ..Conditions::default() });
        let (one, two) = (of(1.0), of(2.0));
        assert!((one.entropy * 2_625_499.639 - 126.04).abs() < 0.02, "{}", one.entropy * 2_625_499.639);
        assert!((one.enthalpy + 2.0 - 2.5 * BOLTZMANN * 298.15).abs() < 1e-12);
        assert!((one.entropy - two.entropy - BOLTZMANN * 2f64.ln()).abs() < 1e-15);
    }
}
