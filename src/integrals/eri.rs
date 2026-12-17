//! Two-electron integrals over contracted shell quartets (Head-Gordon–Pople scheme).
//!
//! 1. Per primitive quartet: Boys function, then the Obara–Saika vertical recurrence builds
//!    [e0|f0] for e in la ..= la+lb and f in lc ..= lc+ld (bra first, then the ket).
//! 2. Contraction over primitives, staged ket then bra, for all contractions of generally
//!    contracted shells at once.
//! 3. Per contracted quartet: horizontal recurrence and spherical transformation, bra then ket.
//!
//! Primitive pairs with negligible Gaussian product prefactor are dropped when the pair data is
//! built.

use std::f64::consts::PI;

use super::basis::Basis;
use super::boys::boys;
use super::recur::{PAIR_CUTOFF, hrr, ncart, ncum, sph, tables};
use super::vrr_gen::{self, Vrr};

pub struct Prim {
    p: f64,
    center: [f64; 3],
    /// P − A.
    pa: [f64; 3],
    /// √2 π^{5/4} / p · exp(−μ R²).
    k: f64,
}

/// A shell pair with la ≥ lb (`a`, `b` are the shells in that order).
pub struct Pair {
    pub a: usize,
    pub b: usize,
    la: usize,
    lb: usize,
    /// Contractions of a and b.
    nca: usize,
    ncb: usize,
    /// A − B.
    ab: [f64; 3],
    prims: Vec<Prim>,
    /// Per kept primitive pair: nca × ncb coefficient products.
    coef: Vec<f64>,
}

impl Pair {
    pub fn new(basis: &Basis, a: usize, b: usize) -> Pair {
        let (a, b) = if basis.shells[a].l >= basis.shells[b].l { (a, b) } else { (b, a) };
        let (sa, sb) = (&basis.shells[a], &basis.shells[b]);
        let ab: [f64; 3] = std::array::from_fn(|k| sa.center[k] - sb.center[k]);
        let r2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
        let mut prims = Vec::new();
        let mut coef = Vec::new();
        for (i, &ea) in sa.exps.iter().enumerate() {
            for (j, &eb) in sb.exps.iter().enumerate() {
                let p = ea + eb;
                let mur2 = ea * eb / p * r2;
                if mur2 - (sa.cmax(i) * sb.cmax(j)).ln() > PAIR_CUTOFF {
                    continue;
                }
                let center: [f64; 3] = std::array::from_fn(|k| (ea * sa.center[k] + eb * sb.center[k]) / p);
                let pa = std::array::from_fn(|k| center[k] - sa.center[k]);
                let k = 2f64.sqrt() * PI.powf(1.25) / p * (-mur2).exp();
                prims.push(Prim { p, center, pa, k });
                for ca in 0..sa.nctr {
                    for cb in 0..sb.nctr {
                        coef.push(sa.coef(ca)[i] * sb.coef(cb)[j]);
                    }
                }
            }
        }
        Pair { a, b, la: sa.l, lb: sb.l, nca: sa.nctr, ncb: sb.nctr, ab, prims, coef }
    }

    pub fn is_empty(&self) -> bool {
        self.prims.is_empty()
    }

    /// Functions on a and b.
    pub fn nfunc(&self) -> (usize, usize) {
        (self.nca * (2 * self.la + 1), self.ncb * (2 * self.lb + 1))
    }
}

/// Scratch space reused across quartets.
#[derive(Default)]
pub struct Work {
    v: Vec<f64>,
    prim: Vec<f64>,
    kbuf: Vec<f64>,
    cbuf: Vec<f64>,
    t0: Vec<f64>,
    t1: Vec<f64>,
    t2: Vec<f64>,
}

/// Contracted spherical integrals (ab|cd) for shells (bra.a, bra.b, ket.a, ket.b), row-major
/// over their functions, written to `out` (resized).
pub fn quartet(bra: &Pair, ket: &Pair, w: &mut Work, out: &mut Vec<f64>) {
    let (la, lb, lc, ld) = (bra.la, bra.lb, ket.la, ket.lb);
    let (fa, fb) = bra.nfunc();
    let (fc, fd) = ket.nfunc();
    out.clear();
    out.resize(fa * fb * fc * fd, 0.0);
    if bra.is_empty() || ket.is_empty() {
        return;
    }
    let ne = ncum(la + lb + 1) - ncum(la);
    let nf = ncum(lc + ld + 1) - ncum(lc);
    let nef = ne * nf;
    let (nab, ncd) = (bra.nca * bra.ncb, ket.nca * ket.ncb);
    let g = if la.max(lc) <= vrr_gen::LMAX { Some(vrr_gen::get(la, lb, lc, ld)) } else { None };

    // Primitive loop and contraction into cbuf: [cab][ccd][e][f].
    w.cbuf.clear();
    w.cbuf.resize(nab * ncd * nef, 0.0);
    if nab == 1 && ncd == 1 {
        for (pp, cp) in bra.prims.iter().zip(&bra.coef) {
            for (qq, cq) in ket.prims.iter().zip(&ket.coef) {
                vrr(pp, qq, cp * cq, la, lb, lc, ld, g, &mut w.v, &mut w.cbuf);
            }
        }
    } else {
        w.kbuf.resize(ncd * nef, 0.0);
        w.prim.resize(nef, 0.0);
        for (ip, pp) in bra.prims.iter().enumerate() {
            w.kbuf.iter_mut().for_each(|x| *x = 0.0);
            for (iq, qq) in ket.prims.iter().enumerate() {
                let cq = &ket.coef[iq * ncd..(iq + 1) * ncd];
                if ncd == 1 {
                    vrr(pp, qq, cq[0], la, lb, lc, ld, g, &mut w.v, &mut w.kbuf);
                } else {
                    w.prim.iter_mut().for_each(|x| *x = 0.0);
                    vrr(pp, qq, 1.0, la, lb, lc, ld, g, &mut w.v, &mut w.prim);
                    for (c, &cv) in cq.iter().enumerate() {
                        let k = &mut w.kbuf[c * nef..(c + 1) * nef];
                        for (x, &y) in k.iter_mut().zip(&w.prim) {
                            *x += cv * y;
                        }
                    }
                }
            }
            let cp = &bra.coef[ip * nab..(ip + 1) * nab];
            for (c, &cv) in cp.iter().enumerate() {
                let dst = &mut w.cbuf[c * ncd * nef..(c + 1) * ncd * nef];
                for (x, &y) in dst.iter_mut().zip(&w.kbuf) {
                    *x += cv * y;
                }
            }
        }
    }

    // HRR and spherical transformation per contraction combination.
    let (sa, sb, sc, sd) = (2 * la + 1, 2 * lb + 1, 2 * lc + 1, 2 * ld + 1);
    let (nsab, nscd) = (sa * sb, sc * sd);
    for cab in 0..nab {
        let (ca, cb) = (cab / bra.ncb, cab % bra.ncb);
        for ccd in 0..ncd {
            let (cc, cd) = (ccd / ket.ncb, ccd % ket.ncb);
            let src = &w.cbuf[(cab * ncd + ccd) * nef..][..nef];
            // Bra: [e][f] → [a][b][f] → spherical [ma][mb][f].
            hrr(src, la, lb, bra.ab, nf, &mut w.t1, &mut w.t0);
            sph(&w.t0, lb, ncart(la), nf, &mut w.t1);
            sph(&w.t1, la, 1, sb * nf, &mut w.t0);
            // Transpose to [f][ab].
            w.t1.clear();
            w.t1.resize(nf * nsab, 0.0);
            for x in 0..nsab {
                for f in 0..nf {
                    w.t1[f * nsab + x] = w.t0[x * nf + f];
                }
            }
            // Ket: [f][ab] → [c][d][ab] → spherical [mc][md][ab].
            hrr(&w.t1, lc, ld, ket.ab, nsab, &mut w.t2, &mut w.t0);
            sph(&w.t0, ld, ncart(lc), nsab, &mut w.t1);
            sph(&w.t1, lc, 1, sd * nsab, &mut w.t0);
            for ma in 0..sa {
                let i = ca * sa + ma;
                for mb in 0..sb {
                    let j = cb * sb + mb;
                    let x = ma * sb + mb;
                    for mc in 0..sc {
                        let k = cc * sc + mc;
                        let row = &mut out[((i * fb + j) * fc + k) * fd + cd * sd..][..sd];
                        for (md, o) in row.iter_mut().enumerate() {
                            *o = w.t0[(mc * sd + md) * nsab + x];
                        }
                    }
                }
            }
        }
    }
    debug_assert_eq!(nscd * nsab, w.t0.len());
}

/// Add scale · [e0|f0] for one primitive quartet to `acc` ([e][f], e in la ..= la+lb,
/// f in lc ..= lc+ld), by the generated recurrence `g` when there is one.
#[allow(clippy::too_many_arguments)]
#[inline]
fn vrr(
    pp: &Prim,
    qq: &Prim,
    scale: f64,
    la: usize,
    lb: usize,
    lc: usize,
    ld: usize,
    g: Option<Vrr>,
    v: &mut Vec<f64>,
    acc: &mut [f64],
) {
    let (p, q) = (pp.p, qq.p);
    let pq = p + q;
    let rho = p * q / pq;
    let d: [f64; 3] = std::array::from_fn(|k| pp.center[k] - qq.center[k]);
    let t = rho * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    let lbra = la + lb;
    let lket = lc + ld;
    let l = lbra + lket;
    let pref = scale * pp.k * qq.k / pq.sqrt();
    let mut f = [0.0; 33];
    boys(l, t, &mut f);
    if l == 0 {
        acc[0] += pref * f[0];
        return;
    }
    // W − P = −q/(p+q) (P − Q), W − Q = p/(p+q) (P − Q).
    let wp: [f64; 3] = std::array::from_fn(|k| -q / pq * d[k]);
    let wq: [f64; 3] = std::array::from_fn(|k| p / pq * d[k]);
    let pa = pp.pa;
    let qc = qq.pa;
    let (i2p, i2q, i2pq) = (0.5 / p, 0.5 / q, 0.5 / pq);
    let (rp, rq) = (rho / p, rho / q);
    if let Some(g) = g {
        for x in &mut f[..=l] {
            *x *= pref;
        }
        g(&f, pa, wp, qc, wq, i2p, i2q, i2pq, rp, rq, acc);
        return;
    }
    let tb = tables();
    let ms = l + 1;
    let ne_all = ncum(lbra + 1);
    let sf = ne_all * ms;
    let nf_all = ncum(lket + 1);
    v.resize(nf_all * sf, 0.0);
    let v = &mut v[..];

    for m in 0..=l {
        v[m] = pref * f[m];
    }
    // Bra: [e+1_i 0|00]^(m) = PA_i [e]^(m) + WP_i [e]^(m+1) + e_i/(2p) ([e−1_i]^(m) − ρ/p [e−1_i]^(m+1)).
    for le in 1..=lbra {
        for e in ncum(le)..ncum(le + 1) {
            let i = tb.dir[e] as usize;
            let a = tb.m1[e] as usize * ms;
            let o = e * ms;
            let (x, y) = (pa[i], wp[i]);
            let n = tb.comp[e][i] as usize - 1;
            if n == 0 {
                for m in 0..=l - le {
                    v[o + m] = x * v[a + m] + y * v[a + m + 1];
                }
            } else {
                let aa = tb.m2[e] as usize * ms;
                let c = n as f64 * i2p;
                for m in 0..=l - le {
                    v[o + m] = x * v[a + m] + y * v[a + m + 1] + c * (v[aa + m] - rp * v[aa + m + 1]);
                }
            }
        }
    }
    // Ket: [e|f+1_i]^(m) = QC_i [e|f]^(m) + WQ_i [e|f]^(m+1)
    //      + f_i/(2q) ([e|f−1_i]^(m) − ρ/q [e|f−1_i]^(m+1)) + e_i/(2(p+q)) [e−1_i|f]^(m+1).
    for lf in 1..=lket {
        let emin = la.saturating_sub(lket - lf);
        for fi in ncum(lf)..ncum(lf + 1) {
            let i = tb.dir[fi] as usize;
            let fr = tb.m1[fi] as usize * sf;
            let nfi = tb.comp[fi][i] as usize - 1;
            let frr = if nfi > 0 { tb.m2[fi] as usize * sf } else { 0 };
            let cf = nfi as f64 * i2q;
            let (x, y) = (qc[i], wq[i]);
            let base = fi * sf;
            for e in ncum(emin)..ne_all {
                let le = tb.level[e] as usize;
                let mmax = l - le - lf;
                let o = base + e * ms;
                let s = fr + e * ms;
                let ei = tb.comp[e][i] as usize;
                for m in 0..=mmax {
                    v[o + m] = x * v[s + m] + y * v[s + m + 1];
                }
                if nfi > 0 {
                    let s2 = frr + e * ms;
                    for m in 0..=mmax {
                        v[o + m] += cf * (v[s2 + m] - rq * v[s2 + m + 1]);
                    }
                }
                if ei > 0 {
                    let s3 = fr + tb.minus[e][i] as usize * ms;
                    let ce = ei as f64 * i2pq;
                    for m in 0..=mmax {
                        v[o + m] += ce * v[s3 + m + 1];
                    }
                }
            }
        }
    }
    let (e0, e1) = (ncum(la), ne_all);
    let (f0, f1) = (ncum(lc), nf_all);
    let nf = f1 - f0;
    for e in e0..e1 {
        let row = &mut acc[(e - e0) * nf..(e - e0 + 1) * nf];
        for (k, fi) in (f0..f1).enumerate() {
            row[k] += v[fi * sf + e * ms];
        }
    }
}

/// One shell pair of a [`Direct`] integral source, as the J/K builders see it.
#[derive(Clone, Copy, Debug)]
pub struct PairInfo {
    /// Shells in the order the integral blocks use.
    pub a: usize,
    pub b: usize,
    /// First function and number of functions of each shell.
    pub start_a: usize,
    pub nfa: usize,
    pub start_b: usize,
    pub nfb: usize,
    /// Schwarz bound: max over functions of √|(ab|ab)|.
    pub bound: f64,
}

/// Two-electron integrals computed on demand: all shell pairs with significant primitive pairs,
/// sorted by decreasing Schwarz bound, so a loop over pairs can stop at the first negligible one.
///
/// Optionally the significant quartets (bound product above a threshold) are computed once and
/// kept, in loop order, up to a memory budget (semi-direct); the rest is computed on demand.
pub struct Direct {
    nbf: usize,
    /// Cached blocks: values, and per bra pair the offsets of its cached ket pairs (a prefix of
    /// the ket loop, which runs in order of decreasing bound).
    cache: Vec<f64>,
    offsets: Vec<usize>,
    row_start: Vec<usize>,
    significant_values: usize,
    /// First function and number of functions per shell.
    shells: Vec<(usize, usize)>,
    pairs: Vec<Pair>,
    info: Vec<PairInfo>,
}

impl Direct {
    /// Integral source without a cache.
    pub fn new(basis: &Basis) -> Direct {
        Direct::with_cache(basis, 0.0, 0)
    }

    /// Integral source that keeps the quartets with Q_ab Q_cd ≥ `threshold`, up to
    /// `budget_bytes` of values.
    pub fn with_cache(basis: &Basis, threshold: f64, budget_bytes: usize) -> Direct {
        let ns = basis.shells.len();
        let mut work = Work::default();
        let mut block = Vec::new();
        let mut both: Vec<(Pair, PairInfo)> = Vec::new();
        for a in 0..ns {
            for b in 0..=a {
                let p = Pair::new(basis, a, b);
                if p.is_empty() {
                    continue;
                }
                quartet(&p, &p, &mut work, &mut block);
                let (fa, fb) = p.nfunc();
                let mut m: f64 = 0.0;
                for i in 0..fa {
                    for j in 0..fb {
                        let x = i * fb + j;
                        m = m.max(block[x * fa * fb + x].abs());
                    }
                }
                let (sa, sb) = (&basis.shells[p.a], &basis.shells[p.b]);
                let info = PairInfo {
                    a: p.a,
                    b: p.b,
                    start_a: sa.start,
                    nfa: fa,
                    start_b: sb.start,
                    nfb: fb,
                    bound: m.sqrt(),
                };
                both.push((p, info));
            }
        }
        both.sort_by(|x, y| y.1.bound.total_cmp(&x.1.bound));
        let (pairs, info) = both.into_iter().unzip();
        let shells = basis.shells.iter().map(|s| (s.start, s.nfunc())).collect();
        let mut d = Direct {
            nbf: basis.nbf,
            cache: Vec::new(),
            offsets: vec![0],
            row_start: Vec::new(),
            significant_values: 0,
            shells,
            pairs,
            info,
        };
        d.fill_cache(threshold, budget_bytes, &mut work, &mut block);
        d
    }

    fn fill_cache(&mut self, threshold: f64, budget_bytes: usize, work: &mut Work, block: &mut Vec<f64>) {
        let budget = budget_bytes / 8;
        let mut full = budget == 0;
        for ib in 0..self.info.len() {
            self.row_start.push(self.offsets.len() - 1);
            let p = self.info[ib];
            for ik in 0..=ib {
                let q = self.info[ik];
                if p.bound * q.bound < threshold {
                    break;
                }
                let len = p.nfa * p.nfb * q.nfa * q.nfb;
                self.significant_values += len;
                if full || self.cache.len() + len > budget {
                    full = true;
                    continue;
                }
                quartet(&self.pairs[ib], &self.pairs[ik], work, block);
                self.cache.extend_from_slice(block);
                self.offsets.push(self.cache.len());
            }
        }
        self.row_start.push(self.offsets.len() - 1);
        self.cache.shrink_to_fit();
    }

    /// The kept block of quartet (bra, ket), if any.
    #[inline]
    pub fn cached(&self, bra: usize, ket: usize) -> Option<&[f64]> {
        let (r0, r1) = (self.row_start[bra], self.row_start[bra + 1]);
        if ket < r1 - r0 {
            let x = r0 + ket;
            Some(&self.cache[self.offsets[x]..self.offsets[x + 1]])
        } else {
            None
        }
    }

    /// Number of kept integral values.
    pub fn cached_values(&self) -> usize {
        self.cache.len()
    }

    /// Kept share of the significant integrals.
    pub fn cached_fraction(&self) -> f64 {
        if self.significant_values == 0 { 1.0 } else { self.cache.len() as f64 / self.significant_values as f64 }
    }

    pub fn nbf(&self) -> usize {
        self.nbf
    }

    /// First function and number of functions per shell.
    pub fn shells(&self) -> &[(usize, usize)] {
        &self.shells
    }

    pub fn pairs(&self) -> &[PairInfo] {
        &self.info
    }

    /// Integrals (ab|cd) for pairs `bra` and `ket`, row-major over the functions of
    /// (a, b, c, d) as given by [`PairInfo`].
    pub fn quartet(&self, bra: usize, ket: usize, work: &mut Work, out: &mut Vec<f64>) {
        quartet(&self.pairs[bra], &self.pairs[ket], work, out);
    }
}
