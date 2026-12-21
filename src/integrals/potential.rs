//! Potential integrals A_ab(r) = ∫ φ_a(r′) φ_b(r′) / |r − r′| d³r′ at many points r: the analytic
//! part of seminumerical exchange. The Obara–Saika recurrences of the nuclear attraction
//! (`hcore.rs`) with the points as the innermost, vectorized index; contraction before the
//! horizontal recurrence.

use std::f64::consts::PI;

use super::boys::boys_points;
use super::recur::{PAIR_CUTOFF, hrr, ncart, ncum, sph, tables};
use super::{Basis, Shell};

/// Points handled at a time: the recurrences of a primitive pair stay in the fastest cache.
pub const POINTS: usize = 32;

struct Prim {
    p: f64,
    center: [f64; 3],
    pa: [f64; 3],
    /// 2π/p · exp(−μ R²).
    k: f64,
    /// Bound of its contribution to any integral.
    bound: f64,
}

/// A shell pair with la ≥ lb, set up for potential integrals.
pub struct Pair {
    pub a: usize,
    pub b: usize,
    la: usize,
    lb: usize,
    pure_a: bool,
    pure_b: bool,
    nca: usize,
    ncb: usize,
    ab: [f64; 3],
    prims: Vec<Prim>,
    /// Contraction coefficients, [primitive pair][contraction of a][contraction of b].
    coefs: Vec<f64>,
    /// |A| ≤ min(near, charge / distance) with the distance from the segment between the centres.
    near: f64,
    charge: f64,
    mid: [f64; 3],
    half: f64,
}

impl Pair {
    pub fn new(basis: &Basis, a: usize, b: usize) -> Pair {
        let (a, b) = if basis.shells[a].l >= basis.shells[b].l { (a, b) } else { (b, a) };
        let (sa, sb): (&Shell, &Shell) = (&basis.shells[a], &basis.shells[b]);
        let ab: [f64; 3] = std::array::from_fn(|k| sa.center[k] - sb.center[k]);
        let r2: f64 = ab.iter().map(|x| x * x).sum();
        let (mut prims, mut coefs) = (Vec::new(), Vec::new());
        let (mut near, mut charge) = (0.0, 0.0);
        for (i, &ea) in sa.exps.iter().enumerate() {
            for (j, &eb) in sb.exps.iter().enumerate() {
                let (p, c) = (ea + eb, sa.cmax(i) * sb.cmax(j));
                let mur2 = ea * eb / p * r2;
                if mur2 - c.ln() > PAIR_CUTOFF {
                    continue;
                }
                let center: [f64; 3] = std::array::from_fn(|k| (ea * sa.center[k] + eb * sb.center[k]) / p);
                let e = (-mur2).exp();
                // |x_A^la x_B^lb| e^{−p r²} ≤ top · e^{−p r²/2}, whose potential is bounded.
                let (da, db) = (eb / p * r2.sqrt(), ea / p * r2.sqrt());
                let width = (1.0 / p).sqrt();
                let top = (0..60)
                    .map(|i| {
                        let r = 0.1 * i as f64 * width;
                        (r + da).powi(sa.l as i32) * (r + db).powi(sb.l as i32) * (-0.5 * p * r * r).exp()
                    })
                    .fold(0.0, f64::max);
                let bound = c * e * top * 4.0 * PI / p;
                near += bound;
                charge += c * e * top * (2.0 * PI / p).powf(1.5);
                prims.push(Prim {
                    p,
                    center,
                    pa: std::array::from_fn(|k| center[k] - sa.center[k]),
                    k: 2.0 * PI / p * e,
                    bound,
                });
                for ca in 0..sa.nctr {
                    for cb in 0..sb.nctr {
                        coefs.push(sa.coef(ca)[i] * sb.coef(cb)[j]);
                    }
                }
            }
        }
        Pair {
            a,
            b,
            la: sa.l,
            lb: sb.l,
            pure_a: sa.pure,
            pure_b: sb.pure,
            nca: sa.nctr,
            ncb: sb.nctr,
            ab,
            prims,
            coefs,
            near,
            charge,
            mid: std::array::from_fn(|k| 0.5 * (sa.center[k] + sb.center[k])),
            half: 0.5 * r2.sqrt(),
        }
    }

    /// Bound of every integral of the pair at any point.
    pub fn bound(&self) -> f64 {
        self.near
    }

    /// Bound of every integral at the points of a batch.
    pub fn bound_at(&self, batch: &crate::grid::Batch) -> f64 {
        let far = batch.distance(&self.mid) - self.half;
        if far * self.near > self.charge { self.charge / far } else { self.near }
    }
}

/// Scratch space of [`potential`].
#[derive(Default)]
pub struct Work {
    v: Vec<f64>,
    f: Vec<f64>,
    acc: Vec<f64>,
    h: [Vec<f64>; 2],
    s: Vec<f64>,
    ca: Vec<f64>,
}

/// A_ab at at most [`POINTS`] points `x` (coordinate by coordinate), row-major over the functions
/// of a, of b and the points, in `out`. Primitive pairs whose contribution is bounded by `cutoff`
/// are left out.
pub fn potential(pair: &Pair, x: [&[f64]; 3], cutoff: f64, w: &mut Work, out: &mut Vec<f64>) {
    let m = x[0].len();
    assert!(m <= POINTS && x[1].len() == m && x[2].len() == m);
    let t = tables();
    let l = pair.la + pair.lb;
    let (ms, e0, e1) = (l + 1, ncum(pair.la), ncum(l + 1));
    let ncab = pair.nca * pair.ncb;
    let ne = (e1 - e0) * m;
    w.acc.clear();
    w.acc.resize(ncab * ne, 0.0);
    w.v.resize(e1 * ms * m, 0.0);
    w.f.resize(ms * m, 0.0);
    let mut d = [[0.0; POINTS]; 3];
    let mut arg = [0.0; POINTS];
    for (prim, coefs) in pair.prims.iter().zip(pair.coefs.chunks_exact(ncab)) {
        if prim.bound < cutoff {
            continue;
        }
        arg[..m].fill(0.0);
        for k in 0..3 {
            for g in 0..m {
                d[k][g] = prim.center[k] - x[k][g];
                arg[g] += prim.p * d[k][g] * d[k][g];
            }
        }
        boys_points(l, &arg[..m], &mut w.f);
        for (v, f) in w.v[..ms * m].iter_mut().zip(&w.f) {
            *v = prim.k * f;
        }
        // [e+1_i]^(n) = PA_i [e]^(n) − PC_i [e]^(n+1) + e_i/(2p) ([e−1_i]^(n) − [e−1_i]^(n+1)).
        for le in 1..=l {
            for e in ncum(le)..ncum(le + 1) {
                let i = t.dir[e] as usize;
                let (done, rest) = w.v.split_at_mut(e * ms * m);
                let src = &done[t.m1[e] as usize * ms * m..][..ms * m];
                let (pa, pc) = (prim.pa[i], &d[i][..m]);
                let c = (t.comp[e][i] as usize - 1) as f64 * 0.5 / prim.p;
                for n in 0..=l - le {
                    let (s0, s1) = (&src[n * m..][..m], &src[(n + 1) * m..][..m]);
                    let o = &mut rest[n * m..][..m];
                    if c == 0.0 {
                        for g in 0..m {
                            o[g] = pa * s0[g] - pc[g] * s1[g];
                        }
                    } else {
                        let low = &done[t.m2[e] as usize * ms * m..][..ms * m];
                        let (l0, l1) = (&low[n * m..][..m], &low[(n + 1) * m..][..m]);
                        for g in 0..m {
                            o[g] = pa * s0[g] - pc[g] * s1[g] + c * (l0[g] - l1[g]);
                        }
                    }
                }
            }
        }
        for (acc, &c) in w.acc.chunks_exact_mut(ne).zip(coefs) {
            for (acc, e) in acc.chunks_exact_mut(m).zip(e0..e1) {
                for (a, v) in acc.iter_mut().zip(&w.v[e * ms * m..][..m]) {
                    *a = c.mul_add(*v, *a);
                }
            }
        }
    }
    // Horizontal recurrence and spherical functions per contraction, then the contractions of a
    // and b in the order of the functions.
    let (na, nb) = (ncart(pair.la), ncart(pair.lb));
    let fa = super::recur::nfn(pair.la, pair.pure_a);
    let fb = super::recur::nfn(pair.lb, pair.pure_b);
    out.clear();
    out.resize(ncab * fa * fb * m, 0.0);
    let [h0, h1] = &mut w.h;
    for ca in 0..pair.nca {
        for cb in 0..pair.ncb {
            hrr(&w.acc[(ca * pair.ncb + cb) * ne..][..ne], pair.la, pair.lb, pair.ab, m, h1, h0);
            sph(h0, pair.lb, pair.pure_b, na, m, &mut w.s);
            debug_assert!(nb >= fb);
            sph(&w.s, pair.la, pair.pure_a, 1, fb * m, &mut w.ca);
            for i in 0..fa {
                let row = (ca * fa + i) * pair.ncb * fb + cb * fb;
                out[row * m..][..fb * m].copy_from_slice(&w.ca[i * fb * m..][..fb * m]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::Batch;
    use crate::input::Molecule;

    /// Summed over the nuclei with their charges, the potential integrals are the nuclear
    /// attraction; every integral stays below its bound.
    #[test]
    fn potential_integrals_at_the_nuclei_give_the_nuclear_attraction() {
        for name in ["cc-pvtz", "cc-pvdz:cart"] {
            let xyz = vec![[0.0, 0.0, 0.2217], [0.0, 1.4309, -0.8867], [0.3, -1.4309, -0.8867]];
            let mol = Molecule::new(vec!["O".into(), "H".into(), "H".into()], xyz.clone(), 0, 1, name.into()).unwrap();
            let basis = Basis::new(&mol, name).unwrap();
            let x: [Vec<f64>; 3] = std::array::from_fn(|k| xyz.iter().map(|r| r[k]).collect());
            let single = |r: &[f64; 3]| Batch { x: r.map(|c| vec![c]), w: vec![1.0], lo: *r, hi: *r };
            let n = basis.nbf;
            let mut v = faer::Mat::<f64>::zeros(n, n);
            let (mut w, mut out) = (Work::default(), Vec::new());
            for a in 0..basis.shells.len() {
                for b in 0..=a {
                    let p = Pair::new(&basis, a, b);
                    potential(&p, [&x[0], &x[1], &x[2]], 0.0, &mut w, &mut out);
                    let (sa, sb) = (&basis.shells[p.a], &basis.shells[p.b]);
                    for i in 0..sa.nfunc() {
                        for j in 0..sb.nfunc() {
                            let row = &out[(i * sb.nfunc() + j) * 3..][..3];
                            for (g, r) in xyz.iter().enumerate() {
                                let bound = p.bound_at(&single(r));
                                // Spherical combinations of Cartesian ones: up to twice the bound.
                                assert!(row[g].abs() <= 2.0 * bound, "{} > {bound}", row[g]);
                            }
                            let s: f64 = row.iter().zip([-8.0, -1.0, -1.0]).map(|(a, z)| a * z).sum();
                            v[(sa.start + i, sb.start + j)] = s;
                            v[(sb.start + j, sa.start + i)] = s;
                        }
                    }
                }
            }
            let h = crate::integrals::hcore(&mol, &basis);
            let t = crate::integrals::kinetic(&basis);
            for i in 0..n {
                for j in 0..n {
                    let d = h[(i, j)] - t[(i, j)] - v[(i, j)];
                    assert!(d.abs() < 1e-11, "{name} ({i},{j}): {d:e}");
                }
            }
        }
    }
}
