//! `hf.jk.direct`: Coulomb and exchange matrices from integrals computed on demand.
//!
//! Loops over unique shell quartets (bra pair ≥ ket pair, pairs sorted by decreasing Schwarz
//! bound). A quartet is skipped when Q_ab Q_cd · max|D| over the six density blocks it touches is
//! below the integral threshold of the accuracy level; with pairs sorted, both loops stop at the
//! first negligible pair. The SCF passes density changes, so screening tightens as it converges.
//!
//! Each integral is scaled by its permutational degeneracy and added to non-symmetric buffers;
//! J = (Jt + Jtᵀ)/4 and K = (Kt + Ktᵀ)/8 at the end.

use crate::papers::{Paper, used};
use faer::Mat;

use crate::integrals::{Direct, EriWork};
use crate::planner::{Edge, Eri, EriLayout, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

/// Seconds per kept integral value read and added to J and K: measured 3.0e-9 to
/// 3.4e-9 on a Ryzen 5 3600 (water to benzene, all integrals kept).
pub(super) const SECONDS_PER_VALUE: f64 = 3.2e-9;

/// Share of every further core the build puts to use: measured on 6 and 10
/// threads of a Ryzen 5 3600.
const EFFICIENCY: f64 = 0.72;

/// Work of the integrals computed again by a build against that of all significant ones: density
/// changes screen some away. Measured on a Ryzen 5 3600.
const RECOMPUTED: f64 = 0.62;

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
        let compute = RECOMPUTED * crate::integrals::SECONDS_PER_WORK2 * w * w / 2.0 * (1.0 - eri.cached_fraction);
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
        let threshold = ctx.accuracy().integral_threshold();
        let (j, k) = match d {
            Value::Antisymmetric(a) => k_direct_antisymmetric(eri, &a.matrix(), threshold),
            d => jk_direct(eri, d.mat(), threshold),
        };
        Ok(Value::Jk { j, k })
    }
}

/// J_μν = Σ (μν|λσ) D_λσ and K_μν = Σ (μλ|νσ) D_λσ for a symmetric D.
pub fn jk_direct(eri: &Direct, d: &Mat<f64>, threshold: f64) -> (Mat<f64>, Mat<f64>) {
    jk_direct_many(eri, &[d], threshold).pop().unwrap()
}

/// K of an antisymmetric matrix in place of a density, and J = 0.
fn k_direct_antisymmetric(eri: &Direct, d: &Mat<f64>, threshold: f64) -> (Mat<f64>, Mat<f64>) {
    jk_direct_mixed(eri, &[(d, Symmetry::Odd)], threshold).pop().unwrap()
}

/// Whether D is Dᵀ or −Dᵀ.
#[derive(Clone, Copy, PartialEq)]
pub enum Symmetry {
    Even,
    Odd,
}

/// J and K of several symmetric densities from one pass over the integrals: each integral is
/// computed (or read from the cache) once and added into all of them. A quartet is skipped when
/// it is negligible for every density.
pub fn jk_direct_many(eri: &Direct, ds: &[&Mat<f64>], threshold: f64) -> Vec<(Mat<f64>, Mat<f64>)> {
    let even: Vec<_> = ds.iter().map(|&d| (d, Symmetry::Even)).collect();
    jk_direct_mixed(eri, &even, threshold)
}

/// The same with antisymmetric matrices among them, which have no J. Of the eight permutations of an integral, four go
/// to the buffer of K, and the other four are its transpose, with the sign of the symmetry of D.
pub fn jk_direct_mixed(eri: &Direct, given: &[(&Mat<f64>, Symmetry)], threshold: f64) -> Vec<(Mat<f64>, Mat<f64>)> {
    let ds: Vec<&Mat<f64>> = given.iter().map(|g| g.0).collect();
    used(&[Paper::Almlof1982, Paper::HaserAhlrichs1989]);
    let n = eri.nbf();
    let nd = ds.len();
    let shells = eri.shells();
    let ns = shells.len();
    // Largest |D| per shell block, over all densities.
    let mut dmax = vec![0.0f64; ns * ns];
    for (s, &(s0, sn)) in shells.iter().enumerate() {
        for (t, &(t0, tn)) in shells.iter().enumerate() {
            let mut m: f64 = 0.0;
            for d in &ds {
                for i in s0..s0 + sn {
                    for j in t0..t0 + tn {
                        m = m.max(d[(i, j)].abs());
                    }
                }
            }
            dmax[s * ns + t] = m;
        }
    }
    let dglobal = dmax.iter().fold(0.0f64, |a, &b| a.max(b));
    let dense: Vec<Vec<f64>> =
        if nd == 1 { vec![(0..n * n).map(|x| ds[0][(x / n, x % n)]).collect()] } else { Vec::new() };
    // Several densities: interleaved, [μ][ν][density], so every integral meets them contiguously.
    let nd = interleaved(nd);
    let element = |x: usize| ds.get(x % nd).map_or(0.0, |d| d[((x / nd) / n, (x / nd) % n)]);
    let dense_t: Vec<f64> = if nd > 1 { (0..n * n * nd).map(element).collect() } else { Vec::new() };
    let pairs = eri.pairs();
    let qmax = pairs.first().map_or(0.0, |p| p.bound);
    // Bra pairs on all cores, those with the most ket pairs first, each core adding into J and K of
    // its own. Pairs are sorted by bound: none after the first negligible one matters.
    let nbra = pairs.iter().position(|p| p.bound * qmax * dglobal < threshold).unwrap_or(pairs.len());
    let (jt, kt, _, _) = crate::par::accumulate(
        nbra,
        || (vec![0.0; nd * n * n], vec![0.0; nd * n * n], EriWork::default(), (Vec::new(), vec![0.0; 3 * nd])),
        |(jt, kt, work, (computed, scratch)), x| {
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
                let deg = p.degeneracy(q, ib == ik);
                let (nb, nc, nd4) = (p.nfb, q.nfa, q.nfb);
                if nd > 1 {
                    match nd {
                        2 => digest_fixed::<2>(p, q, block, deg, n, &dense_t, jt, kt),
                        4 => digest_fixed::<4>(p, q, block, deg, n, &dense_t, jt, kt),
                        8 => digest_fixed::<8>(p, q, block, deg, n, &dense_t, jt, kt),
                        12 => digest_fixed::<12>(p, q, block, deg, n, &dense_t, jt, kt),
                        _ => digest_interleaved(p, q, block, deg, n, nd, &dense_t, jt, kt, scratch),
                    }
                    continue;
                }
                for (di, dense) in dense.iter().enumerate() {
                    let jt = &mut jt[di * n * n..][..n * n];
                    let kt = &mut kt[di * n * n..][..n * n];
                    for i in 0..p.nfa {
                        let f1 = p.start_a + i;
                        for j in 0..nb {
                            let f2 = p.start_b + j;
                            let d12 = dense[f1 * n + f2];
                            let mut j12 = 0.0;
                            for k in 0..nc {
                                let f3 = q.start_a + k;
                                let row = &block[((i * nb + j) * nc + k) * nd4..][..nd4];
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
            }
        },
        |(ja, ka, _, _), (jb, kb, _, _)| {
            crate::par::add_into(ja, &jb);
            crate::par::add_into(ka, &kb);
        },
    );
    // Density di of element (a, b): at di·n² + a·n + b for one density, (a·n + b)·nd + di for several.
    let at = |di: usize, a: usize, b: usize| if nd == 1 { a * n + b } else { (a * n + b) * nd + di };
    (0..ds.len())
        .map(|di| {
            if given[di].1 == Symmetry::Odd {
                let k = Mat::from_fn(n, n, |a, b| 0.125 * (kt[at(di, a, b)] - kt[at(di, b, a)]));
                return (Mat::zeros(n, n), k);
            }
            let j = Mat::from_fn(n, n, |a, b| 0.25 * (jt[at(di, a, b)] + jt[at(di, b, a)]));
            let k = Mat::from_fn(n, n, |a, b| 0.125 * (kt[at(di, a, b)] + kt[at(di, b, a)]));
            (j, k)
        })
        .collect()
}

/// Densities a pass handles for `nd`: a few are filled up to whole groups of four, which vector registers of every
/// size hold without remainder.
pub(super) fn interleaved(nd: usize) -> usize {
    if (3..=12).contains(&nd) { nd.next_multiple_of(4) } else { nd }
}

/// [`digest_interleaved`] of a few densities: their number known to the compiler, no loop is left over them.
#[allow(clippy::too_many_arguments)]
fn digest_fixed<const N: usize>(
    p: &crate::integrals::PairInfo,
    q: &crate::integrals::PairInfo,
    block: &[f64],
    deg: f64,
    n: usize,
    dense: &[f64],
    jt: &mut [f64],
    kt: &mut [f64],
) {
    fn add<const N: usize>(to: &mut [f64; N], d: &[f64; N], v: f64) {
        for x in 0..N {
            to[x] = d[x].mul_add(v, to[x]);
        }
    }
    let (dense, jt, kt) = (dense.as_chunks::<N>().0, jt.as_chunks_mut::<N>().0, kt.as_chunks_mut::<N>().0);
    let (nb, nc, nd) = (p.nfb, q.nfa, q.nfb);
    for i in 0..p.nfa {
        let f1 = p.start_a + i;
        for j in 0..nb {
            let f2 = p.start_b + j;
            let mut j12 = [0.0; N];
            let d12 = &dense[f1 * n + f2];
            for k in 0..nc {
                let f3 = q.start_a + k;
                let row = &block[((i * nb + j) * nc + k) * nd..][..nd];
                let (mut k13, mut k23) = ([0.0; N], [0.0; N]);
                let (d13, d23) = (&dense[f1 * n + f3], &dense[f2 * n + f3]);
                // The functions of the last shell are next to each other.
                let along = |f: usize| f * n + q.start_b..f * n + q.start_b + nd;
                let (d14, d24, d34) = (&dense[along(f1)], &dense[along(f2)], &dense[along(f3)]);
                let j34 = &mut jt[along(f3)];
                for (((&v0, d34), j34), (d14, d24)) in row.iter().zip(d34).zip(j34).zip(d14.iter().zip(d24)) {
                    let v = v0 * deg;
                    add(&mut j12, d34, v);
                    add(j34, d12, v);
                    add(&mut k13, d24, v);
                    add(&mut k23, d14, v);
                }
                for (&v0, k24) in row.iter().zip(&mut kt[along(f2)]) {
                    add(k24, d13, v0 * deg);
                }
                for (&v0, k14) in row.iter().zip(&mut kt[along(f1)]) {
                    add(k14, d23, v0 * deg);
                }
                add(&mut kt[f1 * n + f3], &k13, 1.0);
                add(&mut kt[f2 * n + f3], &k23, 1.0);
            }
            add(&mut jt[f1 * n + f2], &j12, 1.0);
        }
    }
}

/// A quartet's integrals into J and K of `nd` densities, all interleaved ([μ][ν][density]).
#[allow(clippy::too_many_arguments)]
fn digest_interleaved(
    p: &crate::integrals::PairInfo,
    q: &crate::integrals::PairInfo,
    block: &[f64],
    deg: f64,
    n: usize,
    nd: usize,
    dense: &[f64],
    jt: &mut [f64],
    kt: &mut [f64],
    scratch: &mut [f64],
) {
    let (nb, nc, nd4) = (p.nfb, q.nfa, q.nfb);
    let (j12, rest) = scratch.split_at_mut(nd);
    let (k13, k23) = rest.split_at_mut(nd);
    let row_of = |a: usize, b: usize| (a * n + b) * nd;
    for i in 0..p.nfa {
        let f1 = p.start_a + i;
        for j in 0..nb {
            let f2 = p.start_b + j;
            j12.fill(0.0);
            let d12 = &dense[row_of(f1, f2)..][..nd];
            for k in 0..nc {
                let f3 = q.start_a + k;
                let row = &block[((i * nb + j) * nc + k) * nd4..][..nd4];
                k13.fill(0.0);
                k23.fill(0.0);
                let (d13, d23) = (&dense[row_of(f1, f3)..][..nd], &dense[row_of(f2, f3)..][..nd]);
                for (l, &v0) in row.iter().enumerate() {
                    let f4 = q.start_b + l;
                    let v = v0 * deg;
                    let (d34, d24, d14) = (
                        &dense[row_of(f3, f4)..][..nd],
                        &dense[row_of(f2, f4)..][..nd],
                        &dense[row_of(f1, f4)..][..nd],
                    );
                    let j34 = &mut jt[row_of(f3, f4)..][..nd];
                    for x in 0..nd {
                        j12[x] += d34[x] * v;
                        j34[x] += d12[x] * v;
                        k13[x] += d24[x] * v;
                        k23[x] += d14[x] * v;
                    }
                    let k24 = &mut kt[row_of(f2, f4)..][..nd];
                    for x in 0..nd {
                        k24[x] += d13[x] * v;
                    }
                    let k14 = &mut kt[row_of(f1, f4)..][..nd];
                    for x in 0..nd {
                        k14[x] += d23[x] * v;
                    }
                }
                let k_13 = &mut kt[row_of(f1, f3)..][..nd];
                for x in 0..nd {
                    k_13[x] += k13[x];
                }
                let k_23 = &mut kt[row_of(f2, f3)..][..nd];
                for x in 0..nd {
                    k_23[x] += k23[x];
                }
            }
            let j_12 = &mut jt[row_of(f1, f2)..][..nd];
            for x in 0..nd {
                j_12[x] += j12[x];
            }
        }
    }
}
