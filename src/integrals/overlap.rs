//! `ints.overlap.os`: overlap matrix S_μν = ⟨μ|ν⟩ by the Obara–Saika recurrence.

use crate::papers::{Paper, used};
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
    used(&[Paper::ObaraSaika1986]);
    one_electron(basis, |_, _, _, _| {}, false)
}

/// Eigenvectors of S with a smaller eigenvalue are left out of every calculation (as in PySCF).
const LINDEP: f64 = 1e-8;

/// The space every route works in: X with Xᵀ S X = 1, from the eigenvectors of `s` without those of
/// eigenvalue below `LINDEP` (nearly linearly dependent functions). A route that inverts an overlap
/// must do so in this space.
pub fn independent(s: &Mat<f64>) -> Mat<f64> {
    used(&[Paper::Lowdin1970]);
    let evd = s.self_adjoint_eigen(Side::Lower).expect("symmetric eigensolver failed");
    let (w, u) = (evd.S().column_vector(), evd.U());
    let keep: Vec<usize> = (0..s.nrows()).filter(|&i| w[i] > LINDEP).collect();
    Mat::from_fn(s.nrows(), keep.len(), |i, k| u[(i, keep[k])] / w[keep[k]].sqrt())
}

/// Highest l per shell for the fixed-size 1D tables (+2 on the right for the kinetic energy).
const L1: usize = 9;
type Table1d = [[f64; L1 + 2]; L1];

/// 1D overlaps S(i, j) / S(0, 0) for i ≤ la, j ≤ jmax (Obara–Saika).
#[inline]
fn overlap_1d(la: usize, jmax: usize, pa: f64, pb: f64, i2p: f64, s: &mut Table1d) {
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

/// Cartesian components (x, y, z exponents).
pub(super) type Comp = [usize; 3];

/// Per primitive pair: 1D overlaps and the parameters of the pair.
pub(super) struct PrimPair {
    /// Exponents of the primitives of a and b.
    pub alpha: f64,
    pub beta: f64,
    /// exp(−μ R²), and (π/p)^{3/2} times it.
    pub ex: f64,
    pub pref: f64,
    s: [Table1d; 3],
}

impl PrimPair {
    pub fn overlap(&self, a: Comp, b: Comp) -> f64 {
        self.pref * (self.s[0][a[0]][b[0]] * self.s[1][a[1]][b[1]] * self.s[2][a[2]][b[2]])
    }

    /// ⟨i|(x − C)^n|j⟩ along axis `k` for n = 0, 1, 2, over the overlap of the s functions, with `bc` = B − C.
    /// Raises the function on b by n.
    #[inline(always)]
    pub fn moments_1d(&self, k: usize, i: usize, j: usize, bc: f64) -> [f64; 3] {
        let s = &self.s[k][i];
        [s[j], s[j + 1] + bc * s[j], s[j + 2] + bc * (2.0 * s[j + 1] + bc * s[j])]
    }

    pub fn kinetic(&self, a: Comp, b: Comp) -> f64 {
        let s = &self.s;
        let eb = self.beta;
        let t = |k: usize, i: usize, j: usize| {
            let lower = if j >= 2 { (j * (j - 1)) as f64 * s[k][i][j - 2] } else { 0.0 };
            -0.5 * (lower - 2.0 * eb * (2 * j + 1) as f64 * s[k][i][j] + 4.0 * eb * eb * s[k][i][j + 2])
        };
        let (sx, sy, sz) = (s[0][a[0]][b[0]], s[1][a[1]][b[1]], s[2][a[2]][b[2]]);
        self.pref * (t(0, a[0], b[0]) * sy * sz + sx * t(1, a[1], b[1]) * sz + sx * sy * t(2, a[2], b[2]))
    }
}

/// Visit every kept primitive pair of the shells a, b, for components up to `order` above theirs:
/// f(i, j, prim pair).
pub(super) fn for_prims(a: &Shell, b: &Shell, order: usize, mut f: impl FnMut(usize, usize, &PrimPair)) {
    let r2: f64 = (0..3).map(|k| (a.center[k] - b.center[k]).powi(2)).sum();
    for (i, &ea) in a.exps.iter().enumerate() {
        for (j, &eb) in b.exps.iter().enumerate() {
            let p = ea + eb;
            let mur2 = ea * eb / p * r2;
            if mur2 - (a.cmax(i) * b.cmax(j)).ln() > PAIR_CUTOFF {
                continue;
            }
            let mut s: [Table1d; 3] = [[[0.0; L1 + 2]; L1]; 3];
            for k in 0..3 {
                let pk = (ea * a.center[k] + eb * b.center[k]) / p;
                overlap_1d(a.l + order, b.l + order + 2, pk - a.center[k], pk - b.center[k], 0.5 / p, &mut s[k]);
            }
            let ex = (-mur2).exp();
            let pp = PrimPair { alpha: ea, beta: eb, ex, pref: (PI / p).powf(1.5) * ex, s };
            f(i, j, &pp);
        }
    }
}

/// Shared driver of the one-electron matrices: loops over shell pairs (la ≥ lb) and kept
/// primitive pairs. Per primitive pair it fills the Cartesian block (ncart(la) × ncart(lb)) with
/// the overlap (`kinetic` false) or the kinetic energy (`kinetic` true) and adds
/// `extra(a, b, primitive pair, block)`, used for the nuclear attraction.
pub(super) fn one_electron(
    basis: &Basis,
    mut extra: impl FnMut(&Shell, &Shell, &PrimPair, &mut [f64]),
    kinetic: bool,
) -> Mat<f64> {
    let n = basis.nbf;
    let t = tables();
    let mut out = Mat::zeros(n, n);
    let (mut cblock, mut prim, mut t0, mut t1) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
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
            for_prims(a, b, 0, |i, j, pp| {
                for x in 0..na {
                    for y in 0..nb {
                        let (ca, cb) = (t.comp[ga + x].map(usize::from), t.comp[gb + y].map(usize::from));
                        prim[x * nb + y] = if kinetic { pp.kinetic(ca, cb) } else { pp.overlap(ca, cb) };
                    }
                }
                extra(a, b, pp, &mut prim);
                for ca in 0..a.nctr {
                    for cb in 0..b.nctr {
                        let c = a.coef(ca)[i] * b.coef(cb)[j];
                        let dst = &mut cblock[(ca * b.nctr + cb) * na * nb..][..na * nb];
                        for (d, &v) in dst.iter_mut().zip(&prim) {
                            *d += c * v;
                        }
                    }
                }
            });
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
