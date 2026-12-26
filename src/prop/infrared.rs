//! `prop.ir.harmonic`: infrared intensities of the harmonic vibrations.
//!
//! The integrated absorption coefficient of a mode Q is A = N_A |∂μ/∂Q|² / (12 ε₀ c²) (both harmonic and linear in
//! the displacement), from the dipole's derivatives that come with the Hessian.

use super::vibrations::{ELECTRON_MASSES_PER_DALTON, Vibrations};
use super::{Property, shape};
use crate::planner::{Edge, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};
use faer::Mat;

/// km/mol per e²/dalton (CODATA 2018): N_A e² / (12 ε₀ c² m_u) / (1000 m/km).
const KM_PER_MOL: f64 = {
    const AVOGADRO: f64 = 6.022_140_76e23;
    const CHARGE: f64 = 1.602_176_634e-19;
    const LIGHT: f64 = 299_792_458.0;
    const PERMITTIVITY: f64 = 8.854_187_812_8e-12;
    const ELECTRON_MASS: f64 = 9.109_383_701_5e-31;
    AVOGADRO * CHARGE * CHARGE / (12e3 * PERMITTIVITY * LIGHT * LIGHT * ELECTRON_MASS * ELECTRON_MASSES_PER_DALTON)
};

/// Vibrational frequencies (cm⁻¹) and the intensity of each (km/mol).
#[derive(Clone, Debug)]
pub struct Infrared {
    pub wavenumbers: Vec<f64>,
    pub intensities: Vec<f64>,
}

/// Of the vibrations `v` with the dipole's derivatives (3N × 3).
pub fn infrared(v: &Vibrations, dipole: &Mat<f64>) -> Infrared {
    let along = v.modes.transpose() * dipole;
    let intensity = |k: usize| KM_PER_MOL * (0..3).map(|i| along[(k, i)].powi(2)).sum::<f64>();
    Infrared { wavenumbers: v.wavenumbers.clone(), intensities: (0..v.wavenumbers.len()).map(intensity).collect() }
}

pub struct Harmonic;

impl Edge for Harmonic {
    fn id(&self) -> &'static str {
        "prop.ir.harmonic"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Frequencies, Kind::Hessian]
    }

    fn output(&self) -> Kind {
        Kind::InfraredSpectrum
    }

    fn estimate(&self, inputs: &[&Shape], _: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let Shape::Hessian { natm, model } = inputs[1] else { return None };
        let n = 3 * natm;
        let time_s = 1e-6 + crate::integrals::SECONDS_PER_FLOP * (6 * n * n) as f64;
        Some((Estimate { time_s, memory_bytes: (n * 40) as u64, disk_bytes: 0 }, shape(2 * n, *model)))
    }

    fn run(&self, inputs: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
        let [Value::Property(Property::Vibrations(v), _), Value::Hessian { dipole, model, .. }] = inputs else {
            unreachable!()
        };
        Ok(Value::Property(Property::Infrared(infrared(v, dipole)), *model))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 1 (e/√u)² is 974.88 km/mol; so is that of a unit charge on a mass of 1 dalton.
    #[test]
    fn a_unit_charge_absorbs_975_km_per_mol() {
        let v = Vibrations { wavenumbers: vec![1000.0], modes: Mat::from_fn(3, 1, |i, _| f64::from(i == 2)) };
        let a = infrared(&v, &Mat::identity(3, 3));
        assert!((a.intensities[0] - 974.88).abs() < 0.01, "{}", a.intensities[0]);
    }
}
