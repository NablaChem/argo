//! Derivatives of two-electron integrals over contracted shell quartets with respect to the centers
//! of the shells.
//!
//! The derivative of a primitive Cartesian Gaussian with respect to its center is
//! ∂/∂A_i g_a = 2α g_{a+1_i} − a_i g_{a−1_i}. Differentiating every primitive in a contraction thus
//! gives integrals over raised and lowered functions, contracted with the coefficients times
//! powers of 2α: the same contraction as for the integrals themselves, with weighted coefficients.
//! Per primitive quartet, [e0|f0] is computed once over the levels every term needs (Rys
//! quadrature), and added into one contracted buffer ("lane") per power of the exponents
//! (2α)^i (2β)^j (2γ)^k. Horizontal recurrences then give the raised and lowered Cartesian blocks
//! from the contracted lanes, and the derivative is assembled from them.
//!
//! Only the centers A, B and C (of shells a, b, c in (ab|cd)) are differentiated: an integral does
//! not change when all four centers move together, so ∂_D = −(∂_A + ∂_B + ∂_C).
//!
//! Two forms: derivative integrals themselves ([`first`]), and derivatives contracted with a
//! quantity Γ over all functions of the quartet ([`first_contracted`], [`second_contracted`]),
//! which never forms the derivative integrals in the spherical basis: Γ is transformed to the
//! Cartesian functions once and the terms are summed there.

use crate::papers::{Paper, used};
use std::sync::OnceLock;

use super::basis::cart;
use super::eri::Pair;
use super::recur::{PRIM_CUTOFF, hrr, ncart, ncum, nfn, sph, sph_rows, tables};
use super::rys;

/// Highest shell angular momentum with derivative integrals.
const LMAX: usize = 6;

/// One raising or lowering step of a derivative: center (0 = a, 1 = b, 2 = c), Cartesian direction.
#[derive(Clone, Copy)]
struct Op {
    center: usize,
    dir: usize,
}

/// A term of a derivative component, ready to contract: the Cartesian block it reads, its sign,
/// and per center (a, b, c) the shifted Cartesian component and lowering factor of each component
/// of the shell (factor 0: the term vanishes there). Shell d is not shifted.
struct TermPlan {
    block: usize,
    sign: f64,
    maps: [Vec<(u16, f64)>; 3],
}

/// Everything about a class (la, lb, lc, ld) and derivative order that does not depend on the
/// quartet, built at first use.
struct Class {
    order: usize,
    la: usize,
    lb: usize,
    lc: usize,
    ld: usize,
    /// Powers (i, j, k) of (2α, 2β, 2γ) of the contracted lanes.
    lanes: Vec<[usize; 3]>,
    /// [e0|f0] points by chunks of one level pair (le, lf), [e][f] within a chunk.
    elo: usize,
    flo: usize,
    nfl: usize,
    chunk_at: Vec<u32>,
    npts: usize,
    rys: rys::Plan,
    /// Runs (start, len) of points each lane, and each power of 2γ on the ket, needs.
    lane_runs: Vec<Vec<(usize, usize)>>,
    ket_runs: Vec<Vec<(usize, usize)>>,
    /// Cartesian blocks: lane and levels (a', b', c'); d stays at ld.
    blocks: Vec<(usize, [usize; 3])>,
    /// Terms per component: order 2 first (x, y) with y ≤ x in order (45), then for both orders
    /// the first derivatives x = 3·center + dir (9).
    comps: Vec<Vec<TermPlan>>,
}

const NONE: u32 = u32::MAX;

fn class(la: usize, lb: usize, lc: usize, ld: usize, order: usize) -> &'static Class {
    const L: usize = LMAX + 1;
    used(&[Paper::HeadGordonPople1988, Paper::DupuisRysKing1976, Paper::GolubWelsch1969]);
    // On the heap, built at first use: a static array would be stored in the binary.
    static C: OnceLock<Box<[OnceLock<Class>]>> = OnceLock::new();
    assert!(la.max(lb).max(lc).max(ld) <= LMAX && (1..=2).contains(&order), "derivative class out of range");
    let table = C.get_or_init(|| (0..L * L * L * L * 2).map(|_| OnceLock::new()).collect());
    table[(((la * L + lb) * L + lc) * L + ld) * 2 + order - 1].get_or_init(|| Class::new(la, lb, lc, ld, order))
}

/// For level l and Cartesian component (local index) i: the local index in level l ± 1 of the
/// component raised (lowered) in direction k, and the factor of the step (the component before
/// lowering, 1 for raising), or None if it vanishes.
fn shift(l: usize, i: usize, k: usize, raise: bool) -> Option<(usize, f64)> {
    let t = tables();
    let g = ncum(l) + i;
    if raise {
        Some((t.plus[g][k] as usize - ncum(l + 1), 1.0))
    } else {
        let n = t.comp[g][k];
        (n > 0).then(|| (t.minus[g][k] as usize - ncum(l - 1), n as f64))
    }
}

impl Class {
    fn new(la: usize, lb: usize, lc: usize, ld: usize, order: usize) -> Class {
        let mut lanes = Vec::new();
        for s in 0..=order {
            for i in (0..=s).rev() {
                for j in (0..=s - i).rev() {
                    lanes.push([i, j, s - i - j]);
                }
            }
        }
        let ops_of = |x: usize| Op { center: x / 3, dir: x % 3 };
        // Order 2 also carries the first derivatives (after the 45 second ones), so that one pass
        // over the primitives serves both.
        let mut comp_ops: Vec<Vec<Op>> = Vec::new();
        if order == 2 {
            comp_ops.extend((0..9).flat_map(|x| (0..=x).map(move |y| (x, y))).map(|(x, y)| vec![ops_of(x), ops_of(y)]));
        }
        comp_ops.extend((0..9).map(|x| vec![ops_of(x)]));
        // Terms: per component, per pattern of raises; blocks are collected as they appear.
        let mut blocks: Vec<(usize, [usize; 3])> = Vec::new();
        let mut comps = Vec::new();
        let l0 = [la, lb, lc];
        for ops in &comp_ops {
            let mut terms = Vec::new();
            'pattern: for m in 0..1usize << ops.len() {
                let raise: Vec<bool> = (0..ops.len()).map(|b| m >> b & 1 == 1).collect();
                let mut lev = l0;
                let mut power = [0usize; 3];
                let mut sign = 1.0;
                for (op, &r) in ops.iter().zip(&raise) {
                    if r {
                        lev[op.center] += 1;
                        power[op.center] += 1;
                    } else if lev[op.center] == 0 {
                        continue 'pattern;
                    } else {
                        lev[op.center] -= 1;
                        sign = -sign;
                    }
                }
                let maps = std::array::from_fn(|c| {
                    (0..ncart(l0[c]))
                        .map(|i| {
                            let (mut idx, mut l, mut f) = (i, l0[c], 1.0);
                            for (op, &r) in ops.iter().zip(&raise) {
                                if op.center != c {
                                    continue;
                                }
                                match shift(l, idx, op.dir, r) {
                                    Some((j, x)) => {
                                        idx = j;
                                        f *= x;
                                        l = if r { l + 1 } else { l - 1 };
                                    }
                                    None => return (0, 0.0),
                                }
                            }
                            (idx as u16, f)
                        })
                        .collect()
                });
                let lane = lanes.iter().position(|x| *x == power).unwrap();
                let key = (lane, lev);
                let block = blocks.iter().position(|b| *b == key).unwrap_or_else(|| {
                    blocks.push(key);
                    blocks.len() - 1
                });
                terms.push(TermPlan { block, sign, maps });
            }
            comps.push(terms);
        }
        // Points: the level pairs every block reads, by lane.
        let (lab, lcd) = (la + lb, lc + ld);
        let (elo, ehi) = (la.saturating_sub(order), lab + order);
        let (flo, fhi) = (lc.saturating_sub(order), lcd + order);
        let (nel, nfl) = (ehi - elo + 1, fhi - flo + 1);
        let mut used = vec![vec![false; nel * nfl]; lanes.len()];
        for &(lane, [a, b, c]) in &blocks {
            for le in a..=a + b {
                for lf in c..=c + ld {
                    used[lane][(le - elo) * nfl + lf - flo] = true;
                }
            }
        }
        let any: Vec<bool> = (0..nel * nfl).map(|x| used.iter().any(|u| u[x])).collect();
        let mut chunk_at = vec![NONE; nel * nfl];
        let mut points = Vec::new();
        for x in 0..nel * nfl {
            if any[x] {
                chunk_at[x] = points.len() as u32;
                let (le, lf) = (elo + x / nfl, flo + x % nfl);
                for e in cart(le) {
                    for f in cart(lf) {
                        points.push((e, f));
                    }
                }
            }
        }
        let runs = |mask: &dyn Fn(usize) -> bool| {
            let mut r: Vec<(usize, usize)> = Vec::new();
            for x in 0..nel * nfl {
                if !mask(x) {
                    continue;
                }
                let (le, lf) = (elo + x / nfl, flo + x % nfl);
                let (start, len) = (chunk_at[x] as usize, ncart(le) * ncart(lf));
                match r.last_mut() {
                    Some(last) if last.0 + last.1 == start => last.1 += len,
                    _ => r.push((start, len)),
                }
            }
            r
        };
        let lane_runs = (0..lanes.len()).map(|l| runs(&|x| used[l][x])).collect();
        let ket_runs =
            (0..=order).map(|k| runs(&|x| (0..lanes.len()).any(|l| lanes[l][2] == k && used[l][x]))).collect();
        let rys = rys::Plan::from_points(&points, ehi, fhi);
        Class {
            order,
            la,
            lb,
            lc,
            ld,
            lanes,
            elo,
            flo,
            nfl,
            chunk_at,
            npts: points.len(),
            rys,
            lane_runs,
            ket_runs,
            blocks,
            comps,
        }
    }
}

/// Scratch space reused across quartets.
#[derive(Default)]
pub struct Work {
    g: Vec<f64>,
    prim: Vec<f64>,
    kbuf: Vec<f64>,
    lanes: Vec<f64>,
    t0: Vec<f64>,
    t1: Vec<f64>,
    t2: Vec<f64>,
    /// Cartesian blocks of the current quartet, in the order of its class, layout
    /// [c][d][a][b][cab·ncd + ccd].
    blocks: Vec<Vec<f64>>,
    gamma: Vec<f64>,
}

/// Contract [e0|f0] over the primitives into w.lanes: [lane][cab][ccd][point].
fn contract(bra: &Pair, ket: &Pair, cl: &Class, w: &mut Work) {
    let nlane = cl.lanes.len();
    let np = cl.npts;
    let (nab, ncd) = (bra.nca * bra.ncb, ket.nca * ket.ncb);
    w.lanes.clear();
    w.lanes.resize(nlane * nab * ncd * np, 0.0);
    if bra.is_empty() || ket.is_empty() {
        return;
    }
    let order = cl.order;
    let nk = order + 1;
    w.kbuf.clear();
    w.kbuf.resize(nk * ncd * np, 0.0);
    w.prim.resize(np, 0.0);
    for (ip, pp) in bra.prims.iter().enumerate() {
        let bound = bra.bound[ip] * (2.0 * pp.ea.max(pp.eb)).powi(order as i32).max(1.0);
        let mut touched = false;
        for (iq, qq) in ket.prims.iter().enumerate() {
            if bound * ket.bound[iq] * (2.0 * qq.ea).powi(order as i32).max(1.0) < PRIM_CUTOFF {
                continue;
            }
            let cq = ket.coefs(iq);
            if cq.is_empty() {
                continue;
            }
            touched = true;
            w.prim.iter_mut().for_each(|x| *x = 0.0);
            let pq: [f64; 3] = std::array::from_fn(|k| pp.center[k] - qq.center[k]);
            let u = pp.k * qq.k / (pp.p + qq.p).sqrt();
            rys::add(&cl.rys, &rys::Prims { p: pp.p, q: qq.p, pq, pa: &pp.pa, qc: &qq.pa, u }, &mut w.g, &mut w.prim);
            let mut wk = 1.0;
            for k in 0..nk {
                for &(c, cv) in cq {
                    let s = cv * wk;
                    let dst = &mut w.kbuf[(k * ncd + c as usize) * np..][..np];
                    for &(r0, rl) in &cl.ket_runs[k] {
                        for (d, &x) in dst[r0..r0 + rl].iter_mut().zip(&w.prim[r0..r0 + rl]) {
                            *d = s.mul_add(x, *d);
                        }
                    }
                }
                wk *= 2.0 * qq.ea;
            }
        }
        if !touched {
            continue;
        }
        for (li, l) in cl.lanes.iter().enumerate() {
            let wb = (2.0 * pp.ea).powi(l[0] as i32) * (2.0 * pp.eb).powi(l[1] as i32);
            if wb == 0.0 {
                continue;
            }
            for &(cab, cv) in bra.coefs(ip) {
                let s = wb * cv;
                for c in 0..ncd {
                    let src = &w.kbuf[(l[2] * ncd + c) * np..][..np];
                    let dst = &mut w.lanes[((li * nab + cab as usize) * ncd + c) * np..][..np];
                    for &(r0, rl) in &cl.lane_runs[li] {
                        for (d, &x) in dst[r0..r0 + rl].iter_mut().zip(&src[r0..r0 + rl]) {
                            *d = s.mul_add(x, *d);
                        }
                    }
                }
            }
        }
        for k in 0..nk {
            for c in 0..ncd {
                let buf = &mut w.kbuf[(k * ncd + c) * np..][..np];
                for &(r0, rl) in &cl.ket_runs[k] {
                    buf[r0..r0 + rl].iter_mut().for_each(|x| *x = 0.0);
                }
            }
        }
    }
}

/// The Cartesian blocks of the class from the contracted lanes, into w.blocks.
fn blocks(bra: &Pair, ket: &Pair, cl: &Class, w: &mut Work) {
    let (nab, ncd) = (bra.nca * bra.ncb, ket.nca * ket.ncb);
    let nl = nab * ncd;
    let np = cl.npts;
    let ld = cl.ld;
    w.blocks.resize_with(cl.blocks.len(), Vec::new);
    for (bi, &(lane, [la, lb, lc])) in cl.blocks.iter().enumerate() {
        let ne = ncum(la + lb + 1) - ncum(la);
        let nf = ncum(lc + ld + 1) - ncum(lc);
        // [lane][point] → [e][f][lane] over the levels of the block.
        w.t0.clear();
        w.t0.resize(ne * nf * nl, 0.0);
        let src = &w.lanes[lane * nl * np..][..nl * np];
        for le in la..=la + lb {
            for lf in lc..=lc + ld {
                let start = cl.chunk_at[(le - cl.elo) * cl.nfl + lf - cl.flo] as usize;
                let (nce, ncf) = (ncart(le), ncart(lf));
                let (e0, f0) = (ncum(le) - ncum(la), ncum(lf) - ncum(lc));
                for x in 0..nl {
                    let s = &src[x * np + start..][..nce * ncf];
                    for ie in 0..nce {
                        for jf in 0..ncf {
                            w.t0[((e0 + ie) * nf + f0 + jf) * nl + x] = s[ie * ncf + jf];
                        }
                    }
                }
            }
        }
        // Bra: [e][f·lane] → [a][b][f][lane]; then [f][ab][lane]; ket: → [c][d][ab][lane].
        hrr(&w.t0, la, lb, bra.ab, nf * nl, &mut w.t2, &mut w.t1);
        let nabc = ncart(la) * ncart(lb);
        w.t0.clear();
        w.t0.resize(nf * nabc * nl, 0.0);
        for x in 0..nabc {
            for f in 0..nf {
                w.t0[(f * nabc + x) * nl..][..nl].copy_from_slice(&w.t1[(x * nf + f) * nl..][..nl]);
            }
        }
        hrr(&w.t0, lc, ld, ket.ab, nabc * nl, &mut w.t2, &mut w.t1);
        std::mem::swap(&mut w.blocks[bi], &mut w.t1);
    }
}

fn prepare(bra: &Pair, ket: &Pair, order: usize, w: &mut Work) -> &'static Class {
    let cl = class(bra.la, bra.lb, ket.la, ket.lb, order);
    contract(bra, ket, cl, w);
    blocks(bra, ket, cl, w);
    cl
}

/// Σ over Cartesian functions and contraction lanes of Γc (w.gamma) times the terms of one
/// component.
fn contract_terms(cl: &Class, terms: &[TermPlan], nl: usize, w: &Work) -> f64 {
    let (nca, ncb, ncc, nd) = (ncart(cl.la), ncart(cl.lb), ncart(cl.lc), ncart(cl.ld));
    let gamma = &w.gamma;
    let mut total = 0.0;
    for t in terms {
        let (_, [a2l, b2l, _]) = cl.blocks[t.block];
        let (na2, nb2) = (ncart(a2l), ncart(b2l));
        let x = &w.blocks[t.block];
        let mut s = 0.0;
        for c in 0..ncc {
            let (c2, fc) = t.maps[2][c];
            if fc == 0.0 {
                continue;
            }
            for d in 0..nd {
                for a in 0..nca {
                    let (a2, fa) = t.maps[0][a];
                    if fa == 0.0 {
                        continue;
                    }
                    let fca = fc * fa;
                    let g0 = ((c * nd + d) * nca + a) * ncb;
                    let x0 = ((c2 as usize * nd + d) * na2 + a2 as usize) * nb2;
                    for b in 0..ncb {
                        let (b2, fb) = t.maps[1][b];
                        if fb == 0.0 {
                            continue;
                        }
                        let g = &gamma[(g0 + b) * nl..][..nl];
                        let v = &x[(x0 + b2 as usize) * nl..][..nl];
                        let mut dot = 0.0;
                        for k in 0..nl {
                            dot = g[k].mul_add(v[k], dot);
                        }
                        s = (fca * fb).mul_add(dot, s);
                    }
                }
            }
        }
        total = t.sign.mul_add(s, total);
    }
    total
}

/// Transpose of the spherical transformation of the middle index: [outer][2l+1][inner] →
/// [outer][ncart(l)][inner]. For l ≤ 1 or Cartesian functions (not `pure`) a plain copy.
fn sph_t(src: &[f64], l: usize, pure: bool, outer: usize, inner: usize, out: &mut Vec<f64>) {
    out.clear();
    if l <= 1 || !pure {
        out.extend_from_slice(&src[..outer * nfn(l, pure) * inner]);
        return;
    }
    let (nc, ns) = (ncart(l), 2 * l + 1);
    out.resize(outer * nc * inner, 0.0);
    let rows = sph_rows(l);
    for o in 0..outer {
        for (m, row) in rows.iter().enumerate() {
            let s = &src[(o * ns + m) * inner..][..inner];
            for &(c, wt) in row {
                let d = &mut out[(o * nc + c) * inner..][..inner];
                for k in 0..inner {
                    d[k] = wt.mul_add(s[k], d[k]);
                }
            }
        }
    }
}

/// Γ over the quartet's functions, row-major [i][j][k][l] as [`super::eri::quartet`] writes
/// integrals, to Cartesian functions in w.gamma, layout [c][d][a][b][lane].
fn gamma_to_cart(bra: &Pair, ket: &Pair, gamma: &[f64], w: &mut Work) {
    let (la, lb, lc, ld) = (bra.la, bra.lb, ket.la, ket.lb);
    let (sa, sb, sc, sd) = (nfn(la, bra.pure_a), nfn(lb, bra.pure_b), nfn(lc, ket.pure_a), nfn(ld, ket.pure_b));
    let (nab, ncd) = (bra.nca * bra.ncb, ket.nca * ket.ncb);
    let nl = nab * ncd;
    let (fb, fc, fd) = (bra.ncb * sb, ket.nca * sc, ket.ncb * sd);
    w.t0.clear();
    w.t0.resize(sc * sd * sa * sb * nl, 0.0);
    for cab in 0..nab {
        let (ca, cb) = (cab / bra.ncb, cab % bra.ncb);
        for ccd in 0..ncd {
            let (cc, cdd) = (ccd / ket.ncb, ccd % ket.ncb);
            let lane = cab * ncd + ccd;
            for ma in 0..sa {
                for mb in 0..sb {
                    for mc in 0..sc {
                        for md in 0..sd {
                            let (i, j, k, l) = (ca * sa + ma, cb * sb + mb, cc * sc + mc, cdd * sd + md);
                            w.t0[((((mc * sd + md) * sa + ma) * sb + mb) * nl) + lane] =
                                gamma[((i * fb + j) * fc + k) * fd + l];
                        }
                    }
                }
            }
        }
    }
    sph_t(&w.t0, lc, ket.pure_a, 1, sd * sa * sb * nl, &mut w.t1);
    sph_t(&w.t1, ld, ket.pure_b, ncart(lc), sa * sb * nl, &mut w.t0);
    sph_t(&w.t0, la, bra.pure_a, ncart(lc) * ncart(ld), sb * nl, &mut w.t1);
    sph_t(&w.t1, lb, bra.pure_b, ncart(lc) * ncart(ld) * ncart(la), nl, &mut w.gamma);
}

/// First derivatives Σ Γ ∂(ab|cd) with respect to the centers of a, b and c, each in x, y, z:
/// [A_x, A_y, A_z, B_x, …, C_z]. Γ is laid out like the integrals of the quartet.
pub fn first_contracted(bra: &Pair, ket: &Pair, gamma: &[f64], w: &mut Work) -> [f64; 9] {
    let cl = prepare(bra, ket, 1, w);
    gamma_to_cart(bra, ket, gamma, w);
    let nl = bra.nca * bra.ncb * ket.nca * ket.ncb;
    std::array::from_fn(|x| contract_terms(cl, &cl.comps[x], nl, w))
}

/// [`first_contracted`] with several Γ at once, from one pass over the primitives.
pub fn first_contracted_many(bra: &Pair, ket: &Pair, gammas: &[Vec<f64>], w: &mut Work, out: &mut [[f64; 9]]) {
    let cl = prepare(bra, ket, 1, w);
    let nl = bra.nca * bra.ncb * ket.nca * ket.ncb;
    for (gamma, out) in gammas.iter().zip(out) {
        gamma_to_cart(bra, ket, gamma, w);
        *out = std::array::from_fn(|x| contract_terms(cl, &cl.comps[x], nl, w));
    }
}

/// Both [`second_contracted`] and [`first`] (into `d1`) from one pass over the primitives.
pub fn second_contracted_and_first(
    bra: &Pair,
    ket: &Pair,
    gamma: &[f64],
    w: &mut Work,
    d1: &mut Vec<f64>,
) -> [[f64; 9]; 9] {
    let cl = prepare(bra, ket, 2, w);
    first_from(cl, &cl.comps[45..], bra, ket, w, d1);
    gamma_to_cart(bra, ket, gamma, w);
    second_from(cl, bra, ket, w)
}

/// Second derivatives Σ Γ ∂²(ab|cd) with respect to the centers of a, b and c: [X][Y] for
/// X, Y = 3·center + direction over (a, b, c) (symmetric).
pub fn second_contracted(bra: &Pair, ket: &Pair, gamma: &[f64], w: &mut Work) -> [[f64; 9]; 9] {
    let cl = prepare(bra, ket, 2, w);
    gamma_to_cart(bra, ket, gamma, w);
    second_from(cl, bra, ket, w)
}

fn second_from(cl: &Class, bra: &Pair, ket: &Pair, w: &Work) -> [[f64; 9]; 9] {
    let nl = bra.nca * bra.ncb * ket.nca * ket.ncb;
    let mut out = [[0.0; 9]; 9];
    let mut i = 0;
    for x in 0..9 {
        for y in 0..=x {
            let v = contract_terms(cl, &cl.comps[i], nl, w);
            out[x][y] = v;
            out[y][x] = v;
            i += 1;
        }
    }
    out
}

/// First derivative integrals: out[x][i][j][k][l] for x in [A_x … C_z] (as in
/// [`first_contracted`]), functions as in [`super::eri::quartet`] (resized).
pub fn first(bra: &Pair, ket: &Pair, w: &mut Work, out: &mut Vec<f64>) {
    let cl = prepare(bra, ket, 1, w);
    first_from(cl, &cl.comps, bra, ket, w, out);
}

fn first_from(cl: &Class, comps: &[Vec<TermPlan>], bra: &Pair, ket: &Pair, w: &mut Work, out: &mut Vec<f64>) {
    let (la, lb, lc, ld) = (bra.la, bra.lb, ket.la, ket.lb);
    let (nab, ncd) = (bra.nca * bra.ncb, ket.nca * ket.ncb);
    let nl = nab * ncd;
    let (sa, sb, sc, sd) = (nfn(la, bra.pure_a), nfn(lb, bra.pure_b), nfn(lc, ket.pure_a), nfn(ld, ket.pure_b));
    let (fa, fb, fc, fd) = (bra.nca * sa, bra.ncb * sb, ket.nca * sc, ket.ncb * sd);
    let nq = fa * fb * fc * fd;
    out.clear();
    out.resize(9 * nq, 0.0);
    let (nca, ncb, ncc, nd) = (ncart(la), ncart(lb), ncart(lc), ncart(ld));
    let mut cart = vec![0.0; ncc * nd * nca * ncb * nl];
    for x in 0..9 {
        cart.iter_mut().for_each(|v| *v = 0.0);
        for t in &comps[x] {
            let (_, [a2l, b2l, _]) = cl.blocks[t.block];
            let (na2, nb2) = (ncart(a2l), ncart(b2l));
            let blk = &w.blocks[t.block];
            for c in 0..ncc {
                let (c2, f_c) = t.maps[2][c];
                if f_c == 0.0 {
                    continue;
                }
                for d in 0..nd {
                    for a in 0..nca {
                        let (a2, f_a) = t.maps[0][a];
                        if f_a == 0.0 {
                            continue;
                        }
                        for b in 0..ncb {
                            let (b2, f_b) = t.maps[1][b];
                            if f_b == 0.0 {
                                continue;
                            }
                            let f = t.sign * f_a * f_b * f_c;
                            let dst = &mut cart[(((c * nd + d) * nca + a) * ncb + b) * nl..][..nl];
                            let src =
                                &blk[(((c2 as usize * nd + d) * na2 + a2 as usize) * nb2 + b2 as usize) * nl..][..nl];
                            for k in 0..nl {
                                dst[k] = f.mul_add(src[k], dst[k]);
                            }
                        }
                    }
                }
            }
        }
        // Cartesian → spherical: c, d, a, b; then [mc][md][ma][mb][lane] → out[x][i][j][k][l].
        sph(&cart, lc, ket.pure_a, 1, nd * nca * ncb * nl, &mut w.t0);
        sph(&w.t0, ld, ket.pure_b, sc, nca * ncb * nl, &mut w.t1);
        sph(&w.t1, la, bra.pure_a, sc * sd, ncb * nl, &mut w.t0);
        sph(&w.t0, lb, bra.pure_b, sc * sd * sa, nl, &mut w.t1);
        let g = &w.t1;
        let o = &mut out[x * nq..][..nq];
        for cab in 0..nab {
            let (ca, cb) = (cab / bra.ncb, cab % bra.ncb);
            for ccd in 0..ncd {
                let (cc, cdd) = (ccd / ket.ncb, ccd % ket.ncb);
                let lane = cab * ncd + ccd;
                for ma in 0..sa {
                    for mb in 0..sb {
                        for mc in 0..sc {
                            for md in 0..sd {
                                let (i, j, k, l) = (ca * sa + ma, cb * sb + mb, cc * sc + mc, cdd * sd + md);
                                o[((i * fb + j) * fc + k) * fd + l] =
                                    g[((((mc * sd + md) * sa + ma) * sb + mb) * nl) + lane];
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrals::basis::Basis;
    use crate::integrals::eri::{Work as EriWork, quartet};

    /// Shell quartets of the tiny basis (s to g, general contractions): a spread-out selection
    /// of four distinct shells.
    fn quartets(basis: &Basis) -> Vec<[usize; 4]> {
        let ns = basis.shells.len();
        let mut v = Vec::new();
        for a in 0..ns {
            for b in 0..ns {
                for c in 0..ns {
                    for d in 0..ns {
                        let distinct = a != b && a != c && a != d && b != c && b != d && c != d;
                        if distinct && (a * 7 + b * 5 + c * 3 + d) % 13 == 0 {
                            v.push([a, b, c, d]);
                        }
                    }
                }
            }
        }
        v
    }

    /// Integrals of quartet q of `basis` in the order of its pairs.
    fn ints(basis: &Basis, q: [usize; 4]) -> (Vec<f64>, Pair, Pair) {
        let (bra, ket) = (Pair::new(basis, q[0], q[1]), Pair::new(basis, q[2], q[3]));
        let mut out = Vec::new();
        quartet(&bra, &ket, &mut EriWork::default(), &mut out);
        (out, bra, ket)
    }

    /// `basis` with the center of shell `s` moved by `h` in direction `dir`.
    fn moved(basis: &Basis, s: usize, dir: usize, h: f64) -> Basis {
        let mut b = basis.clone();
        b.shells[s].center[dir] += h;
        b
    }

    /// Derivative integrals agree with central finite differences, moving one shell at a time, and
    /// moving the fourth shell gives −(∂_A + ∂_B + ∂_C).
    #[test]
    fn first_derivatives_match_finite_differences() {
        let (_, basis) = crate::integrals::tests::tiny();
        let h = 1e-4;
        let mut w = Work::default();
        let mut d1 = Vec::new();
        let mut checked = 0;
        for q in quartets(&basis) {
            let (_, bra, ket) = ints(&basis, q);
            first(&bra, &ket, &mut w, &mut d1);
            let nq = d1.len() / 9;
            let shells = [bra.a, bra.b, ket.a, ket.b];
            for center in 0..4 {
                for dir in 0..3 {
                    let (p, _, _) = ints(&moved(&basis, shells[center], dir, h), q);
                    let (m, _, _) = ints(&moved(&basis, shells[center], dir, -h), q);
                    for k in 0..nq {
                        let fd = (p[k] - m[k]) / (2.0 * h);
                        let want = if center < 3 {
                            d1[(3 * center + dir) * nq + k]
                        } else {
                            -(d1[dir * nq + k] + d1[(3 + dir) * nq + k] + d1[(6 + dir) * nq + k])
                        };
                        assert!(
                            (want - fd).abs() < 1e-6 * (1.0 + fd.abs()),
                            "{q:?} center {center} dir {dir}: {want} vs {fd}"
                        );
                    }
                    checked += 1;
                }
            }
        }
        assert!(checked > 100, "only {checked} checked");
    }

    /// The contracted forms equal the derivative integrals contracted by hand, and the second
    /// derivatives are the finite differences of the contracted first derivatives.
    #[test]
    fn contracted_derivatives_match() {
        let (_, basis) = crate::integrals::tests::tiny();
        let mut w = Work::default();
        let mut d1 = Vec::new();
        let h = 1e-4;
        let mut n = 0;
        for q in quartets(&basis).into_iter().step_by(3) {
            let (i0, bra, ket) = ints(&basis, q);
            let gamma: Vec<f64> = (0..i0.len()).map(|k| ((k * 37 % 17) as f64 - 8.0) / 8.0).collect();
            first(&bra, &ket, &mut w, &mut d1);
            let c1 = first_contracted(&bra, &ket, &gamma, &mut w);
            let nq = i0.len();
            for x in 0..9 {
                let want: f64 = d1[x * nq..][..nq].iter().zip(&gamma).map(|(a, b)| a * b).sum();
                assert!((c1[x] - want).abs() < 1e-10 * (1.0 + want.abs()), "{q:?} {x}: {} vs {want}", c1[x]);
            }
            let other: Vec<f64> = gamma.iter().map(|g| 1.0 - g * g).collect();
            let mut many = [[0.0; 9]; 2];
            first_contracted_many(&bra, &ket, &[other.clone(), gamma.clone()], &mut w, &mut many);
            assert_eq!(many, [first_contracted(&bra, &ket, &other, &mut w), c1]);
            // Second derivatives with respect to the centers of a, b, c: finite differences of the
            // first, moving one shell's center only.
            let c2 = second_contracted(&bra, &ket, &gamma, &mut w);
            let shells = [bra.a, bra.b, ket.a];
            for y in 0..9 {
                let (center, dir) = (y / 3, y % 3);
                if center == 1 && bra.b == usize::MAX {
                    continue;
                }
                let shift = |s: f64| {
                    let b = moved(&basis, shells[center], dir, s);
                    let (bp, kp) = (Pair::new(&b, q[0], q[1]), Pair::new(&b, q[2], q[3]));
                    first_contracted(&bp, &kp, &gamma, &mut Work::default())
                };
                let (p, m) = (shift(h), shift(-h));
                for x in 0..9 {
                    let fd = (p[x] - m[x]) / (2.0 * h);
                    assert!((c2[x][y] - fd).abs() < 1e-5 * (1.0 + fd.abs()), "{q:?} ({x},{y}): {} vs {fd}", c2[x][y]);
                }
            }
            n += 1;
        }
        assert!(n > 10);
    }
}
