//! `hf.jk.direct`: Coulomb and exchange matrices from integrals computed on demand.
//!
//! Loops over unique shell quartets (bra pair ≥ ket pair, pairs sorted by decreasing Schwarz
//! bound). A quartet is skipped when Q_ab Q_cd · max|D| over the six density blocks it touches is
//! below the integral threshold of the accuracy level; with pairs sorted, both loops stop at the
//! first negligible pair. The SCF passes density changes, so screening tightens as it converges.
//!
//! Each integral is scaled by its permutational degeneracy and added to non-symmetric buffers;
//! J = (Jt + Jtᵀ)/4 and K = (Kt + Ktᵀ)/8 at the end.

use faer::Mat;

use crate::integrals::{Direct, EriWork};
use crate::planner::{Edge, Eri, EriLayout, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

/// Seconds per kept integral value read and added to J and K: measured 2.2e-9 (benzene,
/// cc-pVTZ, all integrals kept).
const SECONDS_PER_VALUE: f64 = 2.2e-9;

/// Share of every further core the build puts to use: measured 0.87 (glycine, cc-pVDZ) and above
/// 1 (benzene, cc-pVTZ) on 4 and 10 cores.
const EFFICIENCY: f64 = 0.9;

pub struct JkDirect;

impl Edge for JkDirect {
    fn id(&self) -> &'static str {
        "hf.jk.direct"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Eri, Kind::Density]
    }

    fn output(&self) -> Kind {
        Kind::Jk
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [Shape::Eri(eri), Shape::Density { nbf, .. }] = inputs else { return None };
        if eri.layout != EriLayout::Direct {
            return None;
        }
        let w = eri.screened_pair_work;
        let n = *nbf as f64;
        let compute = crate::integrals::SECONDS_PER_WORK2 * w * w / 2.0 * (1.0 - eri.cached_fraction);
        // J and K, and an accumulator pair per core.
        let (cores, time) = crate::par::best_cores(ctx.cores(), |c| {
            crate::par::wall_time(compute + SECONDS_PER_VALUE * eri.values as f64, c, EFFICIENCY)
                + (c - 1) as f64 * crate::par::SECONDS_PER_ACCUMULATED * 2.0 * n * n
        });
        ctx.use_cores(cores);
        let cost =
            Estimate { disk_bytes: 0, time_s: time, memory_bytes: ((2 + 2 * cores) as f64 * n * n * 8.0) as u64 };
        Some((cost, Shape::Jk { nbf: *nbf }))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [Value::Eri(Eri::Direct(eri)), d] = inputs else { unreachable!() };
        let (j, k) = jk_direct(eri, d.mat(), ctx.accuracy().integral_threshold());
        Ok(Value::Jk { j, k })
    }
}

/// J_μν = Σ (μν|λσ) D_λσ and K_μν = Σ (μλ|νσ) D_λσ for a symmetric D.
pub fn jk_direct(eri: &Direct, d: &Mat<f64>, threshold: f64) -> (Mat<f64>, Mat<f64>) {
    let n = eri.nbf();
    let shells = eri.shells();
    let ns = shells.len();
    // Largest |D| per shell block.
    let mut dmax = vec![0.0f64; ns * ns];
    for (s, &(s0, sn)) in shells.iter().enumerate() {
        for (t, &(t0, tn)) in shells.iter().enumerate() {
            let mut m: f64 = 0.0;
            for i in s0..s0 + sn {
                for j in t0..t0 + tn {
                    m = m.max(d[(i, j)].abs());
                }
            }
            dmax[s * ns + t] = m;
        }
    }
    let dglobal = dmax.iter().fold(0.0f64, |a, &b| a.max(b));
    let dense: Vec<f64> = (0..n * n).map(|x| d[(x / n, x % n)]).collect();
    let pairs = eri.pairs();
    let qmax = pairs.first().map_or(0.0, |p| p.bound);
    // Bra pairs on all cores, those with the most ket pairs first, each core adding into J and K of
    // its own. Pairs are sorted by bound: none after the first negligible one matters.
    let nbra = pairs.iter().position(|p| p.bound * qmax * dglobal < threshold).unwrap_or(pairs.len());
    let (jt, kt, _, _) = crate::par::accumulate(
        nbra,
        || (vec![0.0; n * n], vec![0.0; n * n], EriWork::default(), Vec::new()),
        |(jt, kt, work, computed), x| {
            let ib = nbra - 1 - x;
            let p = &pairs[ib];
            for (ik, q) in pairs[..=ib].iter().enumerate() {
                if p.bound * q.bound * dglobal < threshold {
                    break;
                }
                let dm = |s: usize, t: usize| dmax[s * ns + t];
                let dq = (4.0 * dm(p.a, p.b))
                    .max(4.0 * dm(q.a, q.b))
                    .max(dm(p.a, q.a))
                    .max(dm(p.a, q.b))
                    .max(dm(p.b, q.a))
                    .max(dm(p.b, q.b));
                if p.bound * q.bound * dq < threshold {
                    continue;
                }
                let block: &[f64] = match eri.cached(ib, ik) {
                    Some(b) => b,
                    None => {
                        eri.quartet(ib, ik, work, computed);
                        computed
                    }
                };
                let deg = (if p.a == p.b { 1.0 } else { 2.0 })
                    * (if q.a == q.b { 1.0 } else { 2.0 })
                    * (if ib == ik { 1.0 } else { 2.0 });
                let (nb, nc, nd) = (p.nfb, q.nfa, q.nfb);
                for i in 0..p.nfa {
                    let f1 = p.start_a + i;
                    for j in 0..nb {
                        let f2 = p.start_b + j;
                        let d12 = dense[f1 * n + f2];
                        let mut j12 = 0.0;
                        for k in 0..nc {
                            let f3 = q.start_a + k;
                            let row = &block[((i * nb + j) * nc + k) * nd..][..nd];
                            let (d13, d23) = (dense[f1 * n + f3], dense[f2 * n + f3]);
                            let (mut k13, mut k23) = (0.0, 0.0);
                            for (l, &v0) in row.iter().enumerate() {
                                let f4 = q.start_b + l;
                                let v = v0 * deg;
                                j12 += dense[f3 * n + f4] * v;
                                jt[f3 * n + f4] += d12 * v;
                                k13 += dense[f2 * n + f4] * v;
                                kt[f2 * n + f4] += d13 * v;
                                k23 += dense[f1 * n + f4] * v;
                                kt[f1 * n + f4] += d23 * v;
                            }
                            kt[f1 * n + f3] += k13;
                            kt[f2 * n + f3] += k23;
                        }
                        jt[f1 * n + f2] += j12;
                    }
                }
            }
        },
        |(ja, ka, _, _), (jb, kb, _, _)| {
            crate::par::add_into(ja, &jb);
            crate::par::add_into(ka, &kb);
        },
    );
    let j = Mat::from_fn(n, n, |a, b| 0.25 * (jt[a * n + b] + jt[b * n + a]));
    let k = Mat::from_fn(n, n, |a, b| 0.125 * (kt[a * n + b] + kt[b * n + a]));
    (j, k)
}
