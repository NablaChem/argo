//! `ints.overlap.os`: overlap matrix S_μν = ⟨μ|ν⟩ by the Obara–Saika recurrence.

use std::f64::consts::PI;

use faer::{Mat, Side};

use super::basis::{Basis, Shell};
use super::recur::{PAIR_CUTOFF, ncart, ncum, sph, tables};
use crate::planner::{Edge, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

/// Seconds per unit of pair work, single core.
const SECONDS_PER_PAIR_WORK: f64 = 7.0e-8;

pub struct Overlap;

impl Edge for Overlap {
    fn id(&self) -> &'static str {
        "ints.overlap.os"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Basis]
    }

    fn output(&self) -> Kind {
        Kind::Overlap
    }

    fn estimate(&self, inputs: &[&Shape], _: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [Shape::Basis { nbf, pair_work, .. }] = inputs else { return None };
        let cost =
            Estimate { disk_bytes: 0, time_s: SECONDS_PER_PAIR_WORK * pair_work, memory_bytes: (nbf * nbf * 8) as u64 };
        Some((cost, Shape::Mat { n: *nbf }))
    }

    fn run(&self, inputs: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
        Ok(Value::Mat(overlap(inputs[0].basis())))
    }
}

/// The overlap matrix.
pub fn overlap(basis: &Basis) -> Mat<f64> {
    one_electron(basis, |_, _, _, _, _, _| {}, false)
}

/// Eigenvectors of S with a smaller eigenvalue are left out of every calculation (as in PySCF).
const LINDEP: f64 = 1e-8;

/// The space every route works in: X with Xᵀ S X = 1, from the eigenvectors of `s` without those of
/// eigenvalue below `LINDEP` (nearly linearly dependent functions). A route that inverts an overlap
/// must do so in this space.
pub fn independent(s: &Mat<f64>) -> Mat<f64> {
    let evd = s.self_adjoint_eigen(Side::Lower).expect("symmetric eigensolver failed");
    let (w, u) = (evd.S().column_vector(), evd.U());
    let keep: Vec<usize> = (0..s.nrows()).filter(|&i| w[i] > LINDEP).collect();
    Mat::from_fn(s.nrows(), keep.len(), |i, k| u[(i, keep[k])] / w[keep[k]].sqrt())
}

/// Highest l per shell for the fixed-size 1D tables (+2 on the right for the kinetic energy).
pub(super) const L1: usize = 9;
pub(super) type Table1d = [[f64; L1 + 2]; L1];

/// 1D overlaps S(i, j) / S(0, 0) for i ≤ la, j ≤ jmax (Obara–Saika).
#[inline]
pub(super) fn overlap_1d(la: usize, jmax: usize, pa: f64, pb: f64, i2p: f64, s: &mut Table1d) {
    s[0][0] = 1.0;
    for i in 0..la {
        s[i + 1][0] = pa * s[i][0] + if i > 0 { i as f64 * i2p * s[i - 1][0] } else { 0.0 };
    }
    for j in 0..jmax {
        for i in 0..=la {
            let mut v = pb * s[i][j];
            if i > 0 {
                v += i as f64 * i2p * s[i - 1][j];
            }
            if j > 0 {
                v += j as f64 * i2p * s[i][j - 1];
            }
            s[i][j + 1] = v;
        }
    }
}

/// Shared driver of the one-electron matrices: loops over shell pairs (la ≥ lb) and kept
/// primitive pairs. Per primitive pair it fills the Cartesian block (ncart(la) × ncart(lb)) with
/// the overlap (`kinetic` false) or the kinetic energy (`kinetic` true) and adds
/// `extra(a, b, ea, eb, prefactor, block)`, used for the nuclear attraction, whose prefactor
/// argument is exp(−μ R²).
pub(super) fn one_electron(
    basis: &Basis,
    mut extra: impl FnMut(&Shell, &Shell, f64, f64, f64, &mut [f64]),
    kinetic: bool,
) -> Mat<f64> {
    let n = basis.nbf;
    let t = tables();
    let mut out = Mat::zeros(n, n);
    let (mut cblock, mut prim, mut t0, mut t1) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut s: [Table1d; 3] = [[[0.0; L1 + 2]; L1]; 3];
    for ia in 0..basis.shells.len() {
        for ib in 0..=ia {
            let (a, b) = if basis.shells[ia].l >= basis.shells[ib].l {
                (&basis.shells[ia], &basis.shells[ib])
            } else {
                (&basis.shells[ib], &basis.shells[ia])
            };
            let (na, nb) = (ncart(a.l), ncart(b.l));
            let (ga, gb) = (ncum(a.l), ncum(b.l));
            let ncab = a.nctr * b.nctr;
            cblock.clear();
            cblock.resize(ncab * na * nb, 0.0);
            prim.resize(na * nb, 0.0);
            let ab: [f64; 3] = std::array::from_fn(|k| a.center[k] - b.center[k]);
            let r2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
            let jmax = b.l + if kinetic { 2 } else { 0 };
            for (i, &ea) in a.exps.iter().enumerate() {
                for (j, &eb) in b.exps.iter().enumerate() {
                    let p = ea + eb;
                    let mur2 = ea * eb / p * r2;
                    if mur2 - (a.cmax(i) * b.cmax(j)).ln() > PAIR_CUTOFF {
                        continue;
                    }
                    let i2p = 0.5 / p;
                    let ex = (-mur2).exp();
                    for k in 0..3 {
                        let pk = (ea * a.center[k] + eb * b.center[k]) / p;
                        overlap_1d(a.l, jmax, pk - a.center[k], pk - b.center[k], i2p, &mut s[k]);
                    }
                    let pref = (PI / p).powf(1.5) * ex;
                    for x in 0..na {
                        let ca = t.comp[ga + x];
                        for y in 0..nb {
                            let cb = t.comp[gb + y];
                            let (ax, ay, az) = (ca[0] as usize, ca[1] as usize, ca[2] as usize);
                            let (bx, by, bz) = (cb[0] as usize, cb[1] as usize, cb[2] as usize);
                            let (sx, sy, sz) = (s[0][ax][bx], s[1][ay][by], s[2][az][bz]);
                            prim[x * nb + y] = pref
                                * if kinetic {
                                    let tk = |k: usize, i: usize, j: usize| {
                                        let lower = if j >= 2 { (j * (j - 1)) as f64 * s[k][i][j - 2] } else { 0.0 };
                                        -0.5 * (lower - 2.0 * eb * (2 * j + 1) as f64 * s[k][i][j]
                                            + 4.0 * eb * eb * s[k][i][j + 2])
                                    };
                                    tk(0, ax, bx) * sy * sz + sx * tk(1, ay, by) * sz + sx * sy * tk(2, az, bz)
                                } else {
                                    sx * sy * sz
                                };
                        }
                    }
                    extra(a, b, ea, eb, ex, &mut prim);
                    for ca in 0..a.nctr {
                        for cb in 0..b.nctr {
                            let c = a.coef(ca)[i] * b.coef(cb)[j];
                            let dst = &mut cblock[(ca * b.nctr + cb) * na * nb..][..na * nb];
                            for (d, &v) in dst.iter_mut().zip(&prim) {
                                *d += c * v;
                            }
                        }
                    }
                }
            }
            let (sa, sb) = (a.ncomp(), b.ncomp());
            for ca in 0..a.nctr {
                for cb in 0..b.nctr {
                    let src = &cblock[(ca * b.nctr + cb) * na * nb..][..na * nb];
                    sph(src, b.l, b.pure, na, 1, &mut t0);
                    sph(&t0, a.l, a.pure, 1, sb, &mut t1);
                    for x in 0..sa {
                        for y in 0..sb {
                            let (r, c) = (a.start + ca * sa + x, b.start + cb * sb + y);
                            out[(r, c)] = t1[x * sb + y];
                            out[(c, r)] = t1[x * sb + y];
                        }
                    }
                }
            }
        }
    }
    out
}
