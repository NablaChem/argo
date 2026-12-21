//! `ints.hcore.os`: core Hamiltonian H = T + V (kinetic energy and nuclear attraction).
//!
//! Kinetic energy from 1D Obara–Saika overlaps; nuclear attraction by the Obara–Saika vertical
//! recurrence on [e|V_C|0] (summed over nuclei) and the horizontal recurrence.

use std::f64::consts::PI;

use super::boys::boys;
use super::overlap::one_electron;
use super::recur::{hrr, ncum, tables};
use crate::planner::{Edge, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

/// Seconds per unit of pair work and atom, single core.
const SECONDS_PER_PAIR_WORK_ATOM: f64 = 2.0e-9;

pub struct Hcore;

impl Edge for Hcore {
    fn id(&self) -> &'static str {
        "ints.hcore.os"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis]
    }

    fn output(&self) -> Kind {
        Kind::Hcore
    }

    fn estimate(&self, inputs: &[&Shape], _: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [Shape::Molecule { natm, .. }, Shape::Basis { nbf, pair_work, .. }] = inputs else { return None };
        let cost = Estimate {
            disk_bytes: 0,
            time_s: SECONDS_PER_PAIR_WORK_ATOM * pair_work * (*natm as f64 + 1.0),
            memory_bytes: (nbf * nbf * 8) as u64,
        };
        Some((cost, Shape::Mat { n: *nbf }))
    }

    fn run(&self, inputs: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis] = inputs else { unreachable!() };
        Ok(Value::Mat(hcore(mol.molecule(), basis.basis())))
    }
}

/// The core Hamiltonian T + V.
pub fn hcore(mol: &crate::input::Molecule, basis: &super::Basis) -> faer::Mat<f64> {
    let nuclei: Vec<(f64, [f64; 3])> =
        mol.charges().iter().zip(&mol.coords_bohr).map(|(&z, c)| (z as f64, *c)).collect();
    let t = tables();
    let (mut v, mut acc, mut h0, mut h1) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut f = [0.0; 33];
    let nuclear = |a: &super::Shell, b: &super::Shell, ea: f64, eb: f64, ex: f64, block: &mut [f64]| {
        let p = ea + eb;
        let l = a.l + b.l;
        let ms = l + 1;
        let pc: [f64; 3] = std::array::from_fn(|k| (ea * a.center[k] + eb * b.center[k]) / p);
        let pa: [f64; 3] = std::array::from_fn(|k| pc[k] - a.center[k]);
        let i2p = 0.5 / p;
        let (e0, e1) = (ncum(a.l), ncum(l + 1));
        acc.clear();
        acc.resize(e1 - e0, 0.0);
        v.resize(e1 * ms, 0.0);
        for &(z, c) in &nuclei {
            let d: [f64; 3] = std::array::from_fn(|k| pc[k] - c[k]);
            boys(l, p * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]), &mut f);
            let pref = -z * 2.0 * PI / p * ex;
            for m in 0..=l {
                v[m] = pref * f[m];
            }
            // [e+1_i]^(m) = PA_i [e]^(m) − PC_i [e]^(m+1) + e_i/(2p) ([e−1_i]^(m) − [e−1_i]^(m+1)).
            for le in 1..=l {
                for e in ncum(le)..ncum(le + 1) {
                    let i = t.dir[e] as usize;
                    let s = t.m1[e] as usize * ms;
                    let o = e * ms;
                    let n = t.comp[e][i] as usize - 1;
                    for m in 0..=l - le {
                        v[o + m] = pa[i] * v[s + m] - d[i] * v[s + m + 1];
                    }
                    if n > 0 {
                        let s2 = t.m2[e] as usize * ms;
                        let c = n as f64 * i2p;
                        for m in 0..=l - le {
                            v[o + m] += c * (v[s2 + m] - v[s2 + m + 1]);
                        }
                    }
                }
            }
            for e in e0..e1 {
                acc[e - e0] += v[e * ms];
            }
        }
        let ab: [f64; 3] = std::array::from_fn(|k| a.center[k] - b.center[k]);
        hrr(&acc, a.l, b.l, ab, 1, &mut h1, &mut h0);
        for (x, y) in block.iter_mut().zip(&h0) {
            *x += y;
        }
    };
    one_electron(basis, nuclear, true)
}

/// The kinetic energy matrix on its own.
#[cfg(test)]
pub fn kinetic(basis: &super::Basis) -> faer::Mat<f64> {
    one_electron(basis, |_, _, _, _, _, _| {}, true)
}
