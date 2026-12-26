//! `hf.jk.s8`: Coulomb and exchange matrices in one pass over 8-fold packed integrals.
//!
//! Every unique integral (ij|kl), i≥j, k≥l, ij≥kl, is read once. Its eight permutations contribute
//! to J and K; half of them are accumulated into non-symmetric buffers Jt, Kt, and J = Jt + Jtᵀ,
//! K = Kt + Ktᵀ at the end. Degenerate quartets (i=j, k=l, ij=kl) are weighted by 1/2 each.
//!
//! For fixed (i,j) and k, the integrals over l = 0..=lmax are contiguous, so all updates are dot
//! products or axpys over contiguous rows of D, Jt and Kt and vectorize.

use faer::Mat;

use super::linalg::{col, pair, sym_from_accumulator};
use crate::planner::{Edge, Eri, EriLayout, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

/// Seconds per n⁴ and build, single core (Ryzen 5 3600).
const SECONDS_PER_N4: f64 = 1.25e-10;

/// Share of every further core the build puts to use: measured on 6 and 10
/// threads of a Ryzen 5 3600 (water to hexane).
const EFFICIENCY: f64 = 0.46;

pub struct S8Packed;

impl Edge for S8Packed {
    fn id(&self) -> &'static str {
        "hf.jk.s8"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Eri, Kind::Density]
    }

    fn output(&self) -> Kind {
        Kind::Jk
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [Shape::Eri(eri), Shape::Density { nbf, .. }] = inputs else { return None };
        if eri.layout != EriLayout::S8Packed {
            return None;
        }
        let n = *nbf as f64;
        // J and K, and an accumulator pair per core.
        let (cores, time) = crate::par::best_cores(ctx.cores(), |c| {
            crate::par::wall_time(SECONDS_PER_N4 * n.powi(4), c, EFFICIENCY)
                + (c - 1) as f64 * crate::par::SECONDS_PER_ACCUMULATED * 2.0 * n * n
        });
        ctx.use_cores(cores);
        let cost =
            Estimate { disk_bytes: 0, time_s: time, memory_bytes: ((2 + 2 * cores) as f64 * n * n * 8.0) as u64 };
        Some((cost, Shape::Jk { nbf: *nbf }))
    }

    fn run(&self, inputs: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
        let [Value::Eri(Eri::S8Packed(eri)), d] = inputs else { unreachable!() };
        let (j, k) = match d {
            Value::Antisymmetric(a) => k_s8_antisymmetric(eri, &a.matrix()),
            d => jk_s8_all(eri, d.mat()),
        };
        Ok(Value::Jk { j, k })
    }
}

/// J and K on the cores of the pool the caller runs on.
pub fn jk_s8_all(eri: &[f64], d: &Mat<f64>) -> (Mat<f64>, Mat<f64>) {
    let n = d.nrows();
    let (jt, kt) = halves(eri, d);
    (sym_from_accumulator(&jt, n), sym_from_accumulator(&kt, n))
}

/// K of an antisymmetric matrix in place of a density, and J = 0. The kernel takes columns of D for rows: the sign.
pub fn k_s8_antisymmetric(eri: &[f64], d: &Mat<f64>) -> (Mat<f64>, Mat<f64>) {
    let n = d.nrows();
    let (_, kt) = halves(eri, d);
    (Mat::zeros(n, n), Mat::from_fn(n, n, |i, j| kt[j * n + i] - kt[i * n + j]))
}

/// The buffers Jt and Kt.
fn halves(eri: &[f64], d: &Mat<f64>) -> (Vec<f64>, Vec<f64>) {
    let n = d.nrows();
    // Rows i on all cores, the longest first, each core adding into J and K of its own.
    crate::par::accumulate(
        n,
        || (vec![0.0; n * n], vec![0.0; n * n]),
        |(jt, kt), x| jk_s8_row(n - 1 - x, eri, d, jt, kt),
        |(ja, ka), (jb, kb)| {
            crate::par::add_into(ja, &jb);
            crate::par::add_into(ka, &kb);
        },
    )
}

const W: usize = 4;

/// Core kernel. `jt` and `kt` are row-major n×n accumulators; D must be symmetric.
pub fn jk_s8(n: usize, eri: &[f64], d: &Mat<f64>, jt: &mut [f64], kt: &mut [f64]) {
    for i in 0..n {
        jk_s8_row(i, eri, d, jt, kt);
    }
}

/// The contributions of the integrals (ij|kl) with first index i.
fn jk_s8_row(i: usize, eri: &[f64], d: &Mat<f64>, jt: &mut [f64], kt: &mut [f64]) {
    let n = d.nrows();
    {
        let di = col(d, i);
        for j in 0..=i {
            let p = pair(i, j);
            let row = &eri[pair(p, 0)..pair(p, 0) + p + 1];
            let dij = d[(i, j)];
            let mut jsum = 0.0;
            if i == j {
                // Single row; the two symmetric K terms coincide (weight 1/2 each).
                let kti = &mut kt[i * n..i * n + n];
                for k in 0..=i {
                    let lmax = if k < i { k } else { j };
                    let g = if k < i { 0.5 } else { 0.25 };
                    let seg = &row[pair(k, 0)..pair(k, 0) + lmax + 1];
                    let dk = col(d, k);
                    let dik = di[k];
                    let jtk = &mut jt[k * n..k * n + n];
                    let (mut sj, mut sk) = (0.0, 0.0);
                    seg_one(
                        &seg[..lmax],
                        &dk[..lmax],
                        &di[..lmax],
                        &mut jtk[..lmax],
                        &mut kti[..lmax],
                        dij,
                        dik,
                        &mut sj,
                        &mut sk,
                    );
                    // Last element l = lmax: degenerate quartet, weight g.
                    let v = seg[lmax] * g;
                    let l = lmax;
                    sj += v * dk[l];
                    jtk[l] += dij * v;
                    sk += v * di[l];
                    kti[l] += dik * v;
                    jsum += sj;
                    kti[k] += sk;
                }
                jt[i * n + j] += jsum;
            } else {
                // Two distinct rows i > j of Kt.
                let (lo, hi) = kt.split_at_mut(i * n);
                let ktj = &mut lo[j * n..j * n + n];
                let kti = &mut hi[..n];
                let dj = col(d, j);
                for k in 0..=i {
                    let lmax = if k < i { k } else { j };
                    let seg = &row[pair(k, 0)..pair(k, 0) + lmax + 1];
                    let dk = col(d, k);
                    let (dik, djk) = (di[k], dj[k]);
                    let jtk = &mut jt[k * n..k * n + n];
                    let (mut sj, mut sik, mut sjk) = (0.0, 0.0, 0.0);
                    seg_two(
                        &seg[..lmax],
                        &dk[..lmax],
                        &di[..lmax],
                        &dj[..lmax],
                        &mut jtk[..lmax],
                        &mut kti[..lmax],
                        &mut ktj[..lmax],
                        dij,
                        dik,
                        djk,
                        &mut sj,
                        &mut sik,
                        &mut sjk,
                    );
                    // Last element: k=l (k<i) or ij=kl (k=i): weight 1/2.
                    let v = seg[lmax] * 0.5;
                    let l = lmax;
                    sj += v * dk[l];
                    jtk[l] += 2.0 * dij * v;
                    sik += v * dj[l];
                    sjk += v * di[l];
                    kti[l] += djk * v;
                    ktj[l] += dik * v;
                    jsum += sj;
                    kti[k] += sik;
                    ktj[k] += sjk;
                }
                jt[i * n + j] += 2.0 * jsum;
            }
        }
    }
}

/// i = j segment: sj += Σ v·dk, jtk += dij·v, sk += Σ v·di, kti += dik·v.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn seg_one(
    seg: &[f64],
    dk: &[f64],
    di: &[f64],
    jtk: &mut [f64],
    kti: &mut [f64],
    dij: f64,
    dik: f64,
    sj: &mut f64,
    sk: &mut f64,
) {
    let m = seg.len();
    let (mut aj, mut ak) = ([0.0; W], [0.0; W]);
    let chunks = m / W;
    for c in 0..chunks {
        let o = c * W;
        let s = &seg[o..o + W];
        let (dk, di) = (&dk[o..o + W], &di[o..o + W]);
        let (jtk, kti) = (&mut jtk[o..o + W], &mut kti[o..o + W]);
        for t in 0..W {
            let v = s[t];
            aj[t] += v * dk[t];
            ak[t] += v * di[t];
            jtk[t] += dij * v;
            kti[t] += dik * v;
        }
    }
    for l in chunks * W..m {
        let v = seg[l];
        aj[0] += v * dk[l];
        ak[0] += v * di[l];
        jtk[l] += dij * v;
        kti[l] += dik * v;
    }
    *sj += aj.iter().sum::<f64>();
    *sk += ak.iter().sum::<f64>();
}

/// i > j segment (all updates with full weight).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn seg_two(
    seg: &[f64],
    dk: &[f64],
    di: &[f64],
    dj: &[f64],
    jtk: &mut [f64],
    kti: &mut [f64],
    ktj: &mut [f64],
    dij: f64,
    dik: f64,
    djk: f64,
    sj: &mut f64,
    sik: &mut f64,
    sjk: &mut f64,
) {
    let m = seg.len();
    let dij2 = 2.0 * dij;
    let (mut aj, mut ai, mut ajk) = ([0.0; W], [0.0; W], [0.0; W]);
    let chunks = m / W;
    for c in 0..chunks {
        let o = c * W;
        let s = &seg[o..o + W];
        let (dk, di, dj) = (&dk[o..o + W], &di[o..o + W], &dj[o..o + W]);
        let (jtk, kti, ktj) = (&mut jtk[o..o + W], &mut kti[o..o + W], &mut ktj[o..o + W]);
        for t in 0..W {
            let v = s[t];
            aj[t] += v * dk[t];
            ai[t] += v * dj[t];
            ajk[t] += v * di[t];
            jtk[t] += dij2 * v;
            kti[t] += djk * v;
            ktj[t] += dik * v;
        }
    }
    for l in chunks * W..m {
        let v = seg[l];
        aj[0] += v * dk[l];
        ai[0] += v * dj[l];
        ajk[0] += v * di[l];
        jtk[l] += dij2 * v;
        kti[l] += djk * v;
        ktj[l] += dik * v;
    }
    *sj += aj.iter().sum::<f64>();
    *sik += ai.iter().sum::<f64>();
    *sjk += ajk.iter().sum::<f64>();
}
