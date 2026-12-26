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

use crate::papers::{Paper, used};
use std::f64::consts::PI;

use super::basis::{Basis, Shell};
use super::boys::boys;
use super::recur::{PAIR_CUTOFF, PRIM_CUTOFF, hrr, ncart, ncum, nfn, sph};
use super::rys;
use super::vrr_gen::{self, Vrr};

pub struct Prim {
    pub(super) p: f64,
    pub(super) center: [f64; 3],
    /// P − A.
    pub(super) pa: [f64; 3],
    /// √2 π^{5/4} / p · exp(−μ R²).
    pub(super) k: f64,
    /// Exponents of the primitives on a and b (derivatives weight by them).
    pub(super) ea: f64,
    pub(super) eb: f64,
}

/// A shell pair with la ≥ lb (`a`, `b` are the shells in that order).
pub struct Pair {
    pub a: usize,
    pub b: usize,
    pub(super) la: usize,
    pub(super) lb: usize,
    /// Spherical (true) or Cartesian functions on a and b.
    pub(super) pure_a: bool,
    pub(super) pure_b: bool,
    /// Contractions of a and b.
    pub(super) nca: usize,
    pub(super) ncb: usize,
    /// A − B.
    pub(super) ab: [f64; 3],
    pub(super) prims: Vec<Prim>,
    /// Per kept primitive pair i: its non-zero coefficient products (contraction pair ca·ncb + cb,
    /// value) are nz[nz_off[i]..nz_off[i + 1]].
    nz_off: Vec<u32>,
    nz: Vec<(u32, f64)>,
    /// Per kept primitive pair: Schwarz bound √max (ab|ab) of the primitive pair times its largest
    /// coefficient product. A primitive quartet contributes at most the product of two bounds.
    pub(super) bound: Vec<f64>,
}

impl Pair {
    pub fn new(basis: &Basis, a: usize, b: usize) -> Pair {
        let (a, b) = if basis.shells[a].l >= basis.shells[b].l { (a, b) } else { (b, a) };
        Pair::of(&basis.shells[a], &basis.shells[b], a, b)
    }

    /// Shell `a` of `basis` times the constant function 1 (an s Gaussian of exponent 0): the
    /// pair that turns the quartet code into two- and three-centre integrals over `a`.
    pub fn with_unit(basis: &Basis, a: usize) -> Pair {
        let sa = &basis.shells[a];
        let unit = Shell {
            l: 0,
            atom: sa.atom,
            center: sa.center,
            exps: vec![0.0],
            nctr: 1,
            coefs: vec![1.0],
            pure: true,
            start: 0,
        };
        Pair::of(sa, &unit, a, usize::MAX)
    }

    pub(super) fn of(sa: &Shell, sb: &Shell, a: usize, b: usize) -> Pair {
        let ab: [f64; 3] = std::array::from_fn(|k| sa.center[k] - sb.center[k]);
        let r2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
        let mut prims = Vec::new();
        let (mut nz_off, mut nz) = (vec![0], Vec::new());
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
                prims.push(Prim { p, center, pa, k, ea, eb });
                for ca in 0..sa.nctr {
                    for cb in 0..sb.nctr {
                        let c = sa.coef(ca)[i] * sb.coef(cb)[j];
                        if c != 0.0 {
                            nz.push(((ca * sb.nctr + cb) as u32, c));
                        }
                    }
                }
                nz_off.push(nz.len() as u32);
            }
        }
        let n = prims.len();
        let mut pair = Pair {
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
            nz_off,
            nz,
            bound: vec![f64::INFINITY; n],
        };
        pair.bound = pair.prim_bounds();
        pair
    }

    /// Schwarz bound per primitive pair (see `bound`).
    fn prim_bounds(&self) -> Vec<f64> {
        let (mut w, mut out) = (Work::default(), Vec::new());
        let n = nfn(self.la, self.pure_a) * nfn(self.lb, self.pure_b);
        (0..self.prims.len())
            .map(|i| {
                let p = &self.prims[i];
                let one = Pair {
                    a: self.a,
                    b: self.b,
                    la: self.la,
                    lb: self.lb,
                    pure_a: self.pure_a,
                    pure_b: self.pure_b,
                    nca: 1,
                    ncb: 1,
                    ab: self.ab,
                    prims: vec![Prim { p: p.p, center: p.center, pa: p.pa, k: p.k, ea: p.ea, eb: p.eb }],
                    nz_off: vec![0, 1],
                    nz: vec![(0, 1.0)],
                    bound: vec![f64::INFINITY],
                };
                quartet(&one, &one, &mut w, &mut out);
                let diag = (0..n).map(|x| out[x * n + x].abs()).fold(0.0, f64::max);
                let cmax = self.coefs(i).iter().map(|c| c.1.abs()).fold(0.0, f64::max);
                diag.sqrt() * cmax
            })
            .collect()
    }

    #[inline]
    pub(super) fn coefs(&self, i: usize) -> &[(u32, f64)] {
        &self.nz[self.nz_off[i] as usize..self.nz_off[i + 1] as usize]
    }

    pub fn is_empty(&self) -> bool {
        self.prims.is_empty()
    }

    /// Schwarz bound of each primitive pair, coefficients included.
    pub(super) fn prim_bounds_kept(&self) -> &[f64] {
        &self.bound
    }

    /// Functions on a and b.
    pub fn nfunc(&self) -> (usize, usize) {
        (self.nca * nfn(self.la, self.pure_a), self.ncb * nfn(self.lb, self.pure_b))
    }
}

/// Scratch space reused across quartets.
#[derive(Default)]
pub struct Work {
    v: Vec<f64>,
    prim: Vec<f64>,
    kbuf: Vec<f64>,
    touched: Vec<bool>,
    cbuf: Vec<f64>,
    t0: Vec<f64>,
    t1: Vec<f64>,
    t2: Vec<f64>,
}

/// How [e0|f0] of a primitive quartet is computed: the generated Obara–Saika recurrences for
/// classes of s, p and d shells, Rys quadrature for anything with an f shell or higher. Measured
/// per class on benzene in cc-pVTZ, def2-TZVP and cc-pVQZ: the generated recurrences are faster
/// for every class up to d (by 10–50%), Rys for every class beyond (2–7× against the generic
/// recurrence it replaced).
#[derive(Clone, Copy)]
enum Kernel {
    /// Recurrence and total angular momentum L.
    Hgp(Vrr, usize),
    Rys(&'static rys::Plan),
}

impl Kernel {
    fn new(la: usize, lb: usize, lc: usize, ld: usize) -> Kernel {
        if la.max(lc) <= vrr_gen::LMAX {
            used(&[Paper::ObaraSaika1986, Paper::HeadGordonPople1988]);
            Kernel::Hgp(vrr_gen::get(la, lb, lc, ld), la + lb + lc + ld)
        } else {
            used(&[Paper::HeadGordonPople1988, Paper::DupuisRysKing1976, Paper::GolubWelsch1969]);
            Kernel::Rys(rys::plan(la, lb, lc, ld))
        }
    }

    /// acc += scale · [e0|f0] for one primitive quartet.
    #[inline]
    fn add(self, pp: &Prim, qq: &Prim, scale: f64, g: &mut Vec<f64>, acc: &mut [f64]) {
        match self {
            Kernel::Hgp(vrr, l) => {
                let (p, q) = (pp.p, qq.p);
                let pq = p + q;
                let rho = p * q / pq;
                let d: [f64; 3] = std::array::from_fn(|k| pp.center[k] - qq.center[k]);
                let t = rho * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                let pref = scale * pp.k * qq.k / pq.sqrt();
                let mut f = [0.0; 4 * vrr_gen::LMAX + 1];
                boys(l, t, &mut f);
                for x in &mut f[..=l] {
                    *x *= pref;
                }
                // W − P = −q/(p+q) (P − Q), W − Q = p/(p+q) (P − Q).
                let wp: [f64; 3] = std::array::from_fn(|k| -q / pq * d[k]);
                let wq: [f64; 3] = std::array::from_fn(|k| p / pq * d[k]);
                vrr(&f, pp.pa, wp, qq.pa, wq, 0.5 / p, 0.5 / q, 0.5 / pq, rho / p, rho / q, acc);
            }
            Kernel::Rys(plan) => {
                let pq: [f64; 3] = std::array::from_fn(|k| pp.center[k] - qq.center[k]);
                let u = scale * pp.k * qq.k / (pp.p + qq.p).sqrt();
                rys::add(plan, &rys::Prims { p: pp.p, q: qq.p, pq, pa: &pp.pa, qc: &qq.pa, u }, g, acc);
            }
        }
    }
}

/// Contracted spherical integrals (ab|cd) for shells (bra.a, bra.b, ket.a, ket.b), row-major
/// over their functions, written to `out` (resized).
pub fn quartet(bra: &Pair, ket: &Pair, w: &mut Work, out: &mut Vec<f64>) {
    quartet_with(Kernel::new(bra.la, bra.lb, ket.la, ket.lb), bra, ket, w, out);
}

fn quartet_with(kernel: Kernel, bra: &Pair, ket: &Pair, w: &mut Work, out: &mut Vec<f64>) {
    let (la, lb, lc, ld) = (bra.la, bra.lb, ket.la, ket.lb);
    let (fa, fb) = bra.nfunc();
    let (fc, fd) = ket.nfunc();
    if bra.is_empty() || ket.is_empty() {
        out.clear();
        out.resize(fa * fb * fc * fd, 0.0);
        return;
    }
    // Every element is written by `finish`.
    out.resize(fa * fb * fc * fd, 0.0);
    let ne = ncum(la + lb + 1) - ncum(la);
    let nf = ncum(lc + ld + 1) - ncum(lc);
    let nef = ne * nf;
    let (nab, ncd) = (bra.nca * bra.ncb, ket.nca * ket.ncb);

    // Contract: kbuf[ccd][e][f] over ket primitives, then cbuf[cab][ccd][e][f] over bra ones,
    // with only the non-zero coefficients and without primitive quartets below PRIM_CUTOFF.
    w.cbuf.clear();
    w.cbuf.resize(nab * ncd * nef, 0.0);
    w.kbuf.clear();
    w.kbuf.resize(ncd * nef, 0.0);
    w.prim.resize(nef, 0.0);
    w.touched.clear();
    w.touched.resize(ncd, false);
    for (ip, pp) in bra.prims.iter().enumerate() {
        let bound = bra.bound[ip];
        for (iq, qq) in ket.prims.iter().enumerate() {
            if bound * ket.bound[iq] < PRIM_CUTOFF {
                continue;
            }
            let cq = ket.coefs(iq);
            // A primitive in one contraction only (always for segmented ones) accumulates
            // straight into it.
            if cq.is_empty() {
                continue;
            }
            if let [(c, cv)] = cq {
                let c = *c as usize;
                kernel.add(pp, qq, *cv, &mut w.v, &mut w.kbuf[c * nef..(c + 1) * nef]);
                w.touched[c] = true;
                continue;
            }
            w.prim.iter_mut().for_each(|x| *x = 0.0);
            kernel.add(pp, qq, 1.0, &mut w.v, &mut w.prim);
            for &(c, cv) in cq {
                let c = c as usize;
                w.touched[c] = true;
                for (k, &x) in w.kbuf[c * nef..(c + 1) * nef].iter_mut().zip(&w.prim) {
                    *k = cv.mul_add(x, *k);
                }
            }
        }
        for c in 0..ncd {
            if !w.touched[c] {
                continue;
            }
            w.touched[c] = false;
            let kb = &mut w.kbuf[c * nef..(c + 1) * nef];
            for &(cab, cv) in bra.coefs(ip) {
                let dst = &mut w.cbuf[(cab as usize * ncd + c) * nef..][..nef];
                for (x, &y) in dst.iter_mut().zip(kb.iter()) {
                    *x = cv.mul_add(y, *x);
                }
            }
            kb.iter_mut().for_each(|x| *x = 0.0);
        }
    }
    finish(bra, ket, w, out);
}

/// Horizontal recurrences and spherical transforms of the contracted [e0|f0] in w.cbuf
/// ([cab][ccd][e][f]) into `out`, once for all contraction pairs (they form the inner dimension).
fn finish(bra: &Pair, ket: &Pair, w: &mut Work, out: &mut [f64]) {
    let (la, lb, lc, ld) = (bra.la, bra.lb, ket.la, ket.lb);
    let (_, fb) = bra.nfunc();
    let (fc, fd) = ket.nfunc();
    let (nab, ncd) = (bra.nca * bra.ncb, ket.nca * ket.ncb);
    let nl = nab * ncd;
    let ne = ncum(la + lb + 1) - ncum(la);
    let nf = ncum(lc + ld + 1) - ncum(lc);
    let nef = ne * nf;
    let (sa, sb, sc, sd) = (nfn(la, bra.pure_a), nfn(lb, bra.pure_b), nfn(lc, ket.pure_a), nfn(ld, ket.pure_b));
    let nsab = sa * sb;
    // [lane][e][f] → [e][f][lane].
    if nl == 1 {
        std::mem::swap(&mut w.t0, &mut w.cbuf);
    } else {
        w.t0.resize(nef * nl, 0.0); // every element is written below
        for l in 0..nl {
            for (i, &v) in w.cbuf[l * nef..][..nef].iter().enumerate() {
                w.t0[i * nl + l] = v;
            }
        }
    }
    // Bra: [e][f·lane] → [a][b][f·lane] → [ma][mb][f][lane].
    let col = nf * nl;
    // (Steps that are the identity, lb = 0, l ≤ 1 or Cartesian, swap buffers instead of copying.)
    step(&mut w.t0, &mut w.t1, lb == 0, |s, o, t| hrr(s, la, lb, bra.ab, col, t, o), &mut w.t2);
    let (pa, pb) = (bra.pure_a, bra.pure_b);
    step(&mut w.t1, &mut w.t0, lb <= 1 || !pb, |s, o, _| sph(s, lb, pb, ncart(la), col, o), &mut w.t2);
    step(&mut w.t0, &mut w.t1, la <= 1 || !pa, |s, o, _| sph(s, la, pa, 1, sb * col, o), &mut w.t2);
    // [x][f][lane] → [f][x][lane].
    w.t0.resize(nf * nsab * nl, 0.0); // every element is written below
    for x in 0..nsab {
        for f in 0..nf {
            w.t0[(f * nsab + x) * nl..][..nl].copy_from_slice(&w.t1[(x * nf + f) * nl..][..nl]);
        }
    }
    let col = nsab * nl;
    step(&mut w.t0, &mut w.t1, ld == 0, |s, o, t| hrr(s, lc, ld, ket.ab, col, t, o), &mut w.t2);
    let (pc, pd) = (ket.pure_a, ket.pure_b);
    step(&mut w.t1, &mut w.t0, ld <= 1 || !pd, |s, o, _| sph(s, ld, pd, ncart(lc), col, o), &mut w.t2);
    step(&mut w.t0, &mut w.t1, lc <= 1 || !pc, |s, o, _| sph(s, lc, pc, 1, sd * col, o), &mut w.t2);
    // [mc][md][ma][mb][lane] → out[i][j][k][l].
    let g = &w.t1;
    for cab in 0..nab {
        let (ca, cb) = (cab / bra.ncb, cab % bra.ncb);
        for ccd in 0..ncd {
            let (cc, cdd) = (ccd / ket.ncb, ccd % ket.ncb);
            let lane = cab * ncd + ccd;
            for ma in 0..sa {
                let i = ca * sa + ma;
                for mb in 0..sb {
                    let j = cb * sb + mb;
                    let x = ma * sb + mb;
                    for mc in 0..sc {
                        let k = cc * sc + mc;
                        let row = &mut out[((i * fb + j) * fc + k) * fd + cdd * sd..][..sd];
                        for (md, o) in row.iter_mut().enumerate() {
                            *o = g[((mc * sd + md) * nsab + x) * nl + lane];
                        }
                    }
                }
            }
        }
    }
}

/// out = f(src), or a swap of the buffers when f is the identity.
#[inline]
fn step(
    src: &mut Vec<f64>,
    out: &mut Vec<f64>,
    identity: bool,
    f: impl FnOnce(&[f64], &mut Vec<f64>, &mut Vec<f64>),
    tmp: &mut Vec<f64>,
) {
    if identity {
        std::mem::swap(src, out);
    } else {
        f(src, out, tmp);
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

impl PairInfo {
    /// Quartets equal to (self|q) by permutation of its shells, with it; `same`: both are one pair.
    pub fn degeneracy(&self, q: &PairInfo, same: bool) -> f64 {
        let two = |equal: bool| if equal { 1.0 } else { 2.0 };
        two(self.a == self.b) * two(q.a == q.b) * two(same)
    }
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
        d.fill_cache(threshold, budget_bytes);
        d
    }

    fn fill_cache(&mut self, threshold: f64, budget_bytes: usize) {
        // Which quartets are kept follows from their sizes alone: the loop order until the budget
        // is used up.
        let budget = budget_bytes / 8;
        let mut full = budget == 0;
        let mut total = 0;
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
                if full || total + len > budget {
                    full = true;
                    continue;
                }
                total += len;
                self.offsets.push(total);
            }
        }
        self.row_start.push(self.offsets.len() - 1);
        // Computed a bra pair at a time, the longest rows first; each writes its own blocks.
        let mut cache = vec![0.0; total];
        let out = crate::par::Disjoint::new(&mut cache);
        let rows = self.info.len();
        let this = &*self;
        crate::par::for_each_with(
            rows,
            || (Work::default(), Vec::new()),
            |(work, block), x| {
                let ib = rows - 1 - x;
                let r0 = this.row_start[ib];
                for ik in 0..this.row_start[ib + 1] - r0 {
                    quartet(&this.pairs[ib], &this.pairs[ik], work, block);
                    let (o0, o1) = (this.offsets[r0 + ik], this.offsets[r0 + ik + 1]);
                    unsafe { out.slice(o0, o1 - o0) }.copy_from_slice(block);
                }
            },
        );
        self.cache = cache;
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

    /// The shell pair behind `pairs()[i]`.
    pub fn pair(&self, i: usize) -> &Pair {
        &self.pairs[i]
    }

    /// Integrals (ab|cd) for pairs `bra` and `ket`, row-major over the functions of
    /// (a, b, c, d) as given by [`PairInfo`].
    pub fn quartet(&self, bra: usize, ket: usize, work: &mut Work, out: &mut Vec<f64>) {
        quartet(&self.pairs[bra], &self.pairs[ket], work, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rys quadrature and the generated recurrences agree on every class both can do.
    #[test]
    fn rys_agrees_with_obara_saika_up_to_d() {
        let (_, basis) = super::super::tests::tiny();
        let ns = basis.shells.len();
        let pairs: Vec<Pair> =
            (0..ns).flat_map(|a| (0..=a).map(move |b| (a, b))).map(|(a, b)| Pair::new(&basis, a, b)).collect();
        let (mut w, mut hgp, mut rys) = (Work::default(), Vec::new(), Vec::new());
        let mut n = 0;
        for p in pairs.iter().filter(|p| p.la <= 2) {
            for q in pairs.iter().filter(|q| q.la <= 2) {
                quartet_with(Kernel::new(p.la, p.lb, q.la, q.lb), p, q, &mut w, &mut hgp);
                quartet_with(Kernel::Rys(rys::plan(p.la, p.lb, q.la, q.lb)), p, q, &mut w, &mut rys);
                for (a, b) in hgp.iter().zip(&rys) {
                    assert!((a - b).abs() < 1e-14, "({}{}|{}{}): {a} vs {b}", p.la, p.lb, q.la, q.lb);
                }
                n += 1;
            }
        }
        assert_eq!(n, 21 * 21);
    }

    /// Skipping primitive quartets below PRIM_CUTOFF changes no integral by more than about it
    /// (two atoms 6 bohr apart, so that products of distant primitive pairs are negligible).
    #[test]
    fn primitive_screening_is_below_the_cutoff() {
        let mol = crate::input::Molecule::new(
            vec!["H".into(), "H".into()],
            vec![[0.0; 3], [1.0, 2.0, 5.5]],
            0,
            1,
            "custom".into(),
        )
        .unwrap();
        let exps: &[f64] = &[8.0, 1.5, 0.3];
        let basis = Basis::custom(
            &mol,
            &[(0, 0, exps, &[&[0.2, 0.5, 0.5]]), (0, 1, exps, &[&[0.3, 0.6, 0.4]]), (1, 2, exps, &[&[0.4, 0.5, 0.3]])],
        );
        let ns = basis.shells.len();
        let mut pairs: Vec<Pair> =
            (0..ns).flat_map(|a| (0..=a).map(move |b| (a, b))).map(|(a, b)| Pair::new(&basis, a, b)).collect();
        let (mut w, mut screened, mut full) = (Work::default(), Vec::new(), Vec::new());
        let mut skipped = 0;
        for i in 0..pairs.len() {
            for j in 0..=i {
                let (p, q) = (&pairs[i], &pairs[j]);
                skipped += p
                    .bound
                    .iter()
                    .flat_map(|a| q.bound.iter().map(move |b| a * b))
                    .filter(|&x| x < PRIM_CUTOFF)
                    .count();
                quartet(p, q, &mut w, &mut screened);
                let saved = (pairs[i].bound.clone(), pairs[j].bound.clone());
                pairs[i].bound.iter_mut().for_each(|x| *x = f64::INFINITY);
                pairs[j].bound.iter_mut().for_each(|x| *x = f64::INFINITY);
                quartet(&pairs[i], &pairs[j], &mut w, &mut full);
                pairs[i].bound = saved.0;
                pairs[j].bound = saved.1;
                for (a, b) in screened.iter().zip(&full) {
                    assert!((a - b).abs() < 10.0 * PRIM_CUTOFF, "{a} vs {b}");
                }
            }
        }
        assert!(skipped > 0, "nothing screened: the test would not test anything");
    }
}
