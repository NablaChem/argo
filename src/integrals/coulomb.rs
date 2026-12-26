//! Coulomb matrices from exact integrals without forming the integrals (the "J engine" of White,
//! Head-Gordon, JCP 104, 2620 (1996), in the Hermite Gaussians of McMurchie, Davidson, J. Comput.
//! Phys. 26, 218 (1978)):
//!
//! J_ab = Σ_p E^ab_p V_p, V_p = Σ_q [p|q] D_q, D_q = Σ_cd E^cd_q D_cd,
//!
//! with p and q the Hermite Gaussians of the primitive pairs. The density enters before the
//! integrals and the shells after them, so of a primitive quartet only [p|q] = ± R_{p+q} is left: no
//! contraction, no horizontal recurrence, no transformation. Each pair of primitive pairs is met
//! once and adds to both V.
//!
//! The only approximation is screening. Pairs of primitive pairs whose contribution is small enough
//! are worked on in single precision.

use crate::papers::{Paper, used};
use std::sync::OnceLock;

use super::boys::boys as boys_one;
use super::eri::Direct;
use super::lanes::{LANES, Lanes, NMAX, Real, V, boys};
use super::recur::{Recurrence, index, ncart, ncum, recurrence, sph_rows, tables};
use super::{Basis, PairInfo};

/// Highest angular momentum of a basis function: [p|q] then needs R up to 4 times this, which the
/// tables of `recur.rs` hold.
pub const LMAX: usize = 4;

/// Seconds per unit of screened pair work for the potential at a point, single core.
pub const SECONDS_PER_POINT: f64 = 2.4e-9;

/// Contributions to J below this times the threshold are left out: many of them add up.
const SCREEN: f64 = 0.1;

/// Contributions to J below the threshold times this go in single precision (relative error 1e-6).
const SINGLE: f64 = 1e5;

/// Primitive pairs, bras, per parallel work item.
const TASK: usize = 4;

/// Primitive pairs of one la + lb, largest bound first, in groups of [`LANES`]; the last group is
/// filled up with pairs of bound and density 0.
struct Class {
    l: usize,
    center: [Vec<Lanes>; 3],
    p: Vec<Lanes>,
    /// Schwarz bound (coefficients included) of the first pair of each group.
    bound: Vec<f64>,
    /// Per group: its shell pairs.
    of: Vec<[u32; LANES]>,
    /// Where its Hermite functions start: [group][function][lane].
    start: usize,
}

impl Class {
    fn functions(&self) -> usize {
        ncum(self.l + 1)
    }
}

/// A shell pair: its primitive pairs and their Hermite expansion.
struct Expansion {
    info: PairInfo,
    /// Angular momenta, spherical functions and contractions of a and b.
    l: [usize; 2],
    pure: [bool; 2],
    nctr: [usize; 2],
    prims: Vec<PrimPair>,
}

struct PrimPair {
    /// Class, group and lane.
    class: usize,
    slot: usize,
    /// √2 π^{5/4} / p · exp(−μ R²).
    k: f64,
    /// Per axis: E^{ij}_t at [(i (lb + 1) + j) (la + lb + 1) + t].
    e: [Vec<f64>; 3],
    /// Contraction pair (ca · ncb + cb) and coefficient.
    coefs: Vec<(u32, f64)>,
}

/// What Coulomb builds need of a basis.
pub struct Coulomb {
    nbf: usize,
    classes: Vec<Class>,
    pairs: Vec<Expansion>,
    size: usize,
}

/// E^{ij}_t of x_A^i x_B^j exp(−p x_P²) in Hermite Gaussians along one axis.
pub(super) fn expansion(la: usize, lb: usize, pa: f64, pb: f64, p: f64) -> Vec<f64> {
    let nt = la + lb + 1;
    let at = |i: usize, j: usize, t: usize| (i * (lb + 1) + j) * nt + t;
    let mut e = vec![0.0; (la + 1) * (lb + 1) * nt];
    e[0] = 1.0;
    for i in 0..=la {
        for j in 0..=lb {
            if i + j == 0 {
                continue;
            }
            // Raise i if there is one, else j.
            let (from, x) = if i > 0 { ((i - 1, j), pa) } else { ((i, j - 1), pb) };
            for t in 0..=i + j {
                let mut v = 0.0;
                if t > 0 {
                    v += 0.5 / p * e[at(from.0, from.1, t - 1)];
                }
                v += x * e[at(from.0, from.1, t)];
                if t + 1 < nt {
                    v += (t + 1) as f64 * e[at(from.0, from.1, t + 1)];
                }
                e[at(i, j, t)] = v;
            }
        }
    }
    e
}

impl Expansion {
    /// Calls `f(cartesian a, cartesian b, Hermite function, E)` for every nonzero E of `prim`.
    #[inline(always)]
    fn each(&self, prim: &PrimPair, mut f: impl FnMut(usize, usize, usize, f64)) {
        let t = tables();
        let [la, lb] = self.l;
        let nt = la + lb + 1;
        for a in 0..ncart(la) {
            let ca = t.comp[ncum(la) + a].map(usize::from);
            for b in 0..ncart(lb) {
                let cb = t.comp[ncum(lb) + b].map(usize::from);
                let [ex, ey, ez]: [&[f64]; 3] =
                    std::array::from_fn(|k| &prim.e[k][(ca[k] * (lb + 1) + cb[k]) * nt..][..ca[k] + cb[k] + 1]);
                for (x, ex) in ex.iter().enumerate() {
                    for (y, ey) in ey.iter().enumerate() {
                        for (z, ez) in ez.iter().enumerate() {
                            let e = ex * ey * ez;
                            if e != 0.0 {
                                f(a, b, index([x, y, z]), e);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Nonzero spherical (or Cartesian) → Cartesian coefficients (function, component, value) of a
    /// or b.
    fn rows(&self, side: usize) -> Vec<(usize, usize, f64)> {
        let l = self.l[side];
        if l <= 1 || !self.pure[side] {
            return (0..ncart(l)).map(|i| (i, i, 1.0)).collect();
        }
        sph_rows(l).iter().enumerate().flat_map(|(m, r)| r.iter().map(move |&(c, v)| (m, c, v))).collect()
    }
}

impl Coulomb {
    pub fn new(basis: &Basis) -> Coulomb {
        Coulomb::of(basis, &Direct::new(basis))
    }

    /// From the shell pairs of `direct`.
    fn of(basis: &Basis, direct: &Direct) -> Coulomb {
        let nl = 2 * basis.lmax() + 1;
        // Per class: (bound, shell pair, primitive pair).
        let mut lists: Vec<Vec<(f64, usize, usize)>> = vec![Vec::new(); nl];
        let mut pairs: Vec<Expansion> = crate::par::map(direct.pairs().len(), |i| {
            let (pair, info) = (direct.pair(i), direct.pairs()[i]);
            let (sa, sb) = (&basis.shells[pair.a], &basis.shells[pair.b]);
            let prims = (pair.prims.iter().enumerate())
                .map(|(x, p)| PrimPair {
                    class: sa.l + sb.l,
                    slot: 0,
                    k: p.k,
                    e: std::array::from_fn(|k| expansion(sa.l, sb.l, p.pa[k], p.pa[k] + pair.ab[k], p.p)),
                    coefs: pair.coefs(x).to_vec(),
                })
                .collect();
            Expansion { info, l: [sa.l, sb.l], pure: [sa.pure, sb.pure], nctr: [sa.nctr, sb.nctr], prims }
        });
        for (i, e) in pairs.iter().enumerate() {
            let bounds = direct.pair(i).prim_bounds_kept();
            lists[e.l[0] + e.l[1]]
                .extend(bounds.iter().enumerate().filter(|(_, b)| **b > 0.0).map(|(x, &b)| (b, i, x)));
            // Primitive pairs without a class slot do not matter.
        }
        let (mut classes, mut size) = (Vec::new(), 0);
        for (l, list) in lists.iter_mut().enumerate() {
            list.sort_by(|x, y| y.0.total_cmp(&x.0));
            let groups = list.len().div_ceil(LANES);
            let mut c = Class {
                l,
                center: std::array::from_fn(|_| vec![[0.0; LANES]; groups]),
                p: vec![[1.0; LANES]; groups],
                bound: list.iter().step_by(LANES).map(|x| x.0).collect(),
                of: vec![[u32::MAX; LANES]; groups],
                start: size,
            };
            for (s, &(_, i, x)) in list.iter().enumerate() {
                let p = &direct.pair(i).prims[x];
                for k in 0..3 {
                    c.center[k][s / LANES][s % LANES] = p.center[k];
                }
                c.p[s / LANES][s % LANES] = p.p;
                c.of[s / LANES][s % LANES] = i as u32;
                pairs[i].prims[x].slot = s;
            }
            size += groups * c.functions();
            classes.push(c);
        }
        for (i, e) in pairs.iter_mut().enumerate() {
            let bounds = direct.pair(i).prim_bounds_kept();
            let mut keep = bounds.iter().map(|b| *b > 0.0);
            e.prims.retain(|_| keep.next().unwrap());
        }
        Coulomb { nbf: basis.nbf, classes, pairs, size }
    }

    /// Values held.
    pub fn values(&self) -> usize {
        let e: usize =
            self.pairs.iter().flat_map(|p| &p.prims).map(|p| p.e.iter().map(Vec::len).sum::<usize>() + 16).sum();
        e + 5 * LANES * self.classes.iter().map(|c| c.p.len()).sum::<usize>()
    }

    /// J of a symmetric density, from contributions above `threshold`.
    pub fn build(&self, d: &faer::Mat<f64>, threshold: f64) -> faer::Mat<f64> {
        used(&[Paper::McMurchieDavidson1978, Paper::AhmadiAlmlof1995, Paper::WhiteHeadGordon1996]);
        let (herm, dmax) = self.density(d);
        // Per group: largest density element of its shell pairs.
        let weight: Vec<Vec<f64>> = (self.classes.iter())
            .map(|c| {
                let of = |s: &u32| dmax.get(*s as usize).copied().unwrap_or(0.0);
                c.of.iter().map(|g| 4.0 * g.iter().map(of).fold(0.0, f64::max)).collect()
            })
            .collect();
        let largest: Vec<f64> = weight.iter().map(|w| w.iter().fold(0.0f64, |a, &b| a.max(b))).collect();
        let cut = SCREEN * threshold;
        let mut tasks = Vec::new();
        for (ia, a) in self.classes.iter().enumerate() {
            for (ib, b) in self.classes[..=ia].iter().enumerate() {
                let Some(&top) = b.bound.first() else { continue };
                let top = top * largest[ia].max(largest[ib]);
                let n = a.bound.partition_point(|x| x * top >= cut);
                tasks.extend((0..n).step_by(TASK).map(|g| (ia, ib, g..(g + TASK).min(n))));
            }
        }
        let (v, _) = crate::par::accumulate(
            tasks.len(),
            || (vec![[0.0; LANES]; self.size], Work::default()),
            |(v, w), i| {
                let (ia, ib, groups) = tasks[i].clone();
                let top = largest[ia].max(largest[ib]);
                self.task(ia, ib, groups, [&weight[ia], &weight[ib]], top, cut, &herm, v, w);
            },
            |a, b| crate::par::add_into(a.0.as_flattened_mut(), b.0.as_flattened()),
        );
        self.matrix(&v)
    }

    /// The density in Hermite functions, and its largest element per shell pair.
    fn density(&self, d: &faer::Mat<f64>) -> (Vec<Lanes>, Vec<f64>) {
        let parts = crate::par::map(self.pairs.len(), |i| {
            let e = &self.pairs[i];
            let (na, nb) = (ncart(e.l[0]), ncart(e.l[1]));
            let (fa, fb) = (e.info.nfa / e.nctr[0], e.info.nfb / e.nctr[1]);
            let factor = if e.info.a == e.info.b { 1.0 } else { 2.0 };
            let mut max = 0.0f64;
            let (ra, rb) = (e.rows(0), e.rows(1));
            // [contraction pair][cartesian a][cartesian b].
            let mut c = vec![0.0; e.nctr[0] * e.nctr[1] * na * nb];
            for (cc, c) in c.chunks_exact_mut(na * nb).enumerate() {
                let (a0, b0) = (e.info.start_a + cc / e.nctr[1] * fa, e.info.start_b + cc % e.nctr[1] * fb);
                for &(ma, x, u) in &ra {
                    for &(mb, y, v) in &rb {
                        let d = d[(a0 + ma, b0 + mb)];
                        max = max.max(d.abs());
                        c[x * nb + y] += factor * u * v * d;
                    }
                }
            }
            let mut out = Vec::new();
            let mut sum = vec![0.0; na * nb];
            for p in &e.prims {
                sum.fill(0.0);
                for &(cc, x) in &p.coefs {
                    for (s, v) in sum.iter_mut().zip(&c[cc as usize * na * nb..]) {
                        *s += p.k * x * v;
                    }
                }
                let from = out.len();
                out.resize(from + ncum(e.l[0] + e.l[1] + 1), 0.0);
                e.each(p, |a, b, t, x| out[from + t] += x * sum[a * nb + b]);
            }
            (out, max)
        });
        let mut herm = vec![[0.0; LANES]; self.size];
        for (e, (part, _)) in self.pairs.iter().zip(&parts) {
            let nh = ncum(e.l[0] + e.l[1] + 1);
            for (p, h) in e.prims.iter().zip(part.chunks_exact(nh)) {
                let at = self.classes[p.class].start + p.slot / LANES * nh;
                for (o, h) in herm[at..at + nh].iter_mut().zip(h) {
                    o[p.slot % LANES] = *h;
                }
            }
        }
        (herm, parts.into_iter().map(|p| p.1).collect())
    }

    /// ∫ ρ(r') / |r' − C| at every point C of the density of `d`, or with `N` = 6 its second derivatives with
    /// respect to C (xx, xy, xz, yy, yz, zz). What is left out stays below about `threshold`.
    pub fn at_points<const N: usize>(&self, d: &faer::Mat<f64>, points: &[[f64; 3]], threshold: f64) -> Vec<[f64; N]> {
        used(&[Paper::McMurchieDavidson1978]);
        const { assert!(N == 1 || N == 6) };
        let order = if N == 6 { 2 } else { 0 };
        let (mut herm, _) = self.density(d);
        // [p|C] = 2π/p R_p(p, P − C), the pairs' k has √2 π^{5/4}/p.
        let factor = std::f64::consts::SQRT_2 * std::f64::consts::PI.powf(-0.25);
        herm.as_flattened_mut().iter_mut().for_each(|h| *h *= factor);
        let level = &tables().level;
        // Per class: its groups with the largest value they can add, those that matter.
        let groups: usize = self.classes.iter().map(|c| c.p.len()).sum();
        let cut = threshold / groups.max(1) as f64;
        let matter: Vec<Vec<usize>> = (self.classes.iter())
            .map(|c| {
                let nh = c.functions();
                let largest = |g: &usize| {
                    // |R_t| is at most about (2p)^{|t|/2}, whatever the point.
                    let of = |i: usize| -> f64 {
                        let root = (2.0 * c.p[*g][i]).sqrt();
                        let h = &herm[c.start + g * nh..][..nh];
                        h.iter().enumerate().map(|(t, h)| h[i].abs() * root.powi(level[t] as i32 + order)).sum()
                    };
                    (0..LANES).map(of).sum::<f64>()
                };
                (0..c.p.len()).filter(|g| largest(g) > cut).collect()
            })
            .collect();
        let components: [usize; N] = std::array::from_fn(|k| {
            const PAIRS: [[usize; 3]; 6] = [[2, 0, 0], [1, 1, 0], [1, 0, 1], [0, 2, 0], [0, 1, 1], [0, 0, 2]];
            if N == 1 { 0 } else { index(PAIRS[k]) }
        });
        // Places of R_{t + component}, per class.
        let places: Vec<Vec<[usize; N]>> = (self.classes.iter())
            .map(|c| {
                let r = recurrence(c.l + order as usize);
                let comp = &tables().comp;
                let sum =
                    |t: usize, k: usize| index(std::array::from_fn(|x| (comp[t][x] + comp[components[k]][x]) as usize));
                (0..c.functions()).map(|t| std::array::from_fn(|k| r.at[sum(t, k)])).collect()
            })
            .collect();
        crate::par::map(points.len(), |i| {
            let mut total = [V::<f64>::default(); N];
            let mut r: Vec<V<f64>> = Vec::new();
            for ((c, matter), places) in self.classes.iter().zip(&matter).zip(&places) {
                let rec = recurrence(c.l + order as usize);
                r.resize(r.len().max(rec.size), V::default());
                let nh = c.functions();
                for &g in matter {
                    let x: [V<f64>; 3] = std::array::from_fn(|k| V::from_fn(|l| c.center[k][g][l] - points[i][k]));
                    hermite(rec, V::of(&c.p[g]), V::splat(1.0), &x, &mut r);
                    for (h, at) in herm[c.start + g * nh..][..nh].iter().zip(places) {
                        let h = V::of(h);
                        for (total, &at) in total.iter_mut().zip(at) {
                            *total = h.fma(r[at], *total);
                        }
                    }
                }
            }
            total.map(|t| t.0.iter().sum())
        })
    }

    /// J from the potentials V of the Hermite functions.
    fn matrix(&self, v: &[Lanes]) -> faer::Mat<f64> {
        let blocks = crate::par::map(self.pairs.len(), |i| {
            let e = &self.pairs[i];
            let (na, nb) = (ncart(e.l[0]), ncart(e.l[1]));
            let (fa, fb) = (e.info.nfa / e.nctr[0], e.info.nfb / e.nctr[1]);
            let nh = ncum(e.l[0] + e.l[1] + 1);
            let mut c = vec![0.0; e.nctr[0] * e.nctr[1] * na * nb];
            let mut one = vec![0.0; na * nb];
            for p in &e.prims {
                let v = &v[self.classes[p.class].start + p.slot / LANES * nh..][..nh];
                one.fill(0.0);
                e.each(p, |a, b, t, x| one[a * nb + b] += x * v[t][p.slot % LANES]);
                for &(cc, x) in &p.coefs {
                    for (o, y) in c[cc as usize * na * nb..].iter_mut().zip(&one) {
                        *o += p.k * x * y;
                    }
                }
            }
            let (ra, rb) = (e.rows(0), e.rows(1));
            let mut out = vec![0.0; e.info.nfa * e.info.nfb];
            for (cc, c) in c.chunks_exact(na * nb).enumerate() {
                let (a0, b0) = (cc / e.nctr[1] * fa, cc % e.nctr[1] * fb);
                for &(ma, x, u) in &ra {
                    for &(mb, y, w) in &rb {
                        out[(a0 + ma) * e.info.nfb + b0 + mb] += u * w * c[x * nb + y];
                    }
                }
            }
            out
        });
        let mut j = faer::Mat::zeros(self.nbf, self.nbf);
        for (e, block) in self.pairs.iter().zip(&blocks) {
            for a in 0..e.info.nfa {
                for b in 0..e.info.nfb {
                    let x = block[a * e.info.nfb + b];
                    j[(e.info.start_a + a, e.info.start_b + b)] = x;
                    j[(e.info.start_b + b, e.info.start_a + a)] = x;
                }
            }
        }
        j
    }

    /// The primitive pairs of `groups` of class `ia` with all of class `ib` (up to their own group
    /// if it is the same class: that one adds to them only, as each of its pairs takes its turn).
    #[allow(clippy::too_many_arguments)]
    fn task(
        &self,
        ia: usize,
        ib: usize,
        groups: std::ops::Range<usize>,
        weight: [&[f64]; 2],
        top: f64,
        cut: f64,
        d: &[Lanes],
        v: &mut [Lanes],
        w: &mut Work,
    ) {
        let (a, b) = (&self.classes[ia], &self.classes[ib]);
        let (na, nb) = (a.functions(), b.functions());
        let r = recurrence(a.l + b.l);
        let sums = sums(a.l, b.l);
        for g in groups {
            let last = if ia == ib { g + 1 } else { b.p.len() };
            let last = b.bound[..last].partition_point(|x| x * a.bound[g] * top >= cut);
            for lane in 0..LANES {
                if a.of[g][lane] == u32::MAX {
                    continue;
                }
                let bra = Bra { x: std::array::from_fn(|k| a.center[k][g][lane]), p: a.p[g][lane] };
                w.double.start(&d[a.start + g * na..][..na], lane);
                w.single.start(&d[a.start + g * na..][..na], lane);
                for h in 0..last {
                    let size = a.bound[g] * b.bound[h] * weight[0][g].max(weight[1][h]);
                    if size < cut {
                        continue;
                    }
                    let ket = Ket { x: [&b.center[0][h], &b.center[1][h], &b.center[2][h]], p: &b.p[h] };
                    let at = b.start + h * nb..b.start + (h + 1) * nb;
                    let back = if ia == ib && h == g { None } else { Some(&mut v[at.clone()]) };
                    if size < SINGLE * cut {
                        w.single.add(r, sums, &bra, &ket, &d[at], back);
                    } else {
                        w.double.add(r, sums, &bra, &ket, &d[at], back);
                    }
                }
                for (t, o) in v[a.start + g * na..][..na].iter_mut().enumerate() {
                    o[lane] += w.double.sum(t) + w.single.sum(t);
                }
            }
        }
    }
}

struct Bra {
    x: [f64; 3],
    p: f64,
}

struct Ket<'a> {
    x: [&'a Lanes; 3],
    p: &'a Lanes,
}

/// Scratch space of a core.
#[derive(Default)]
struct Work {
    double: Part<f64>,
    single: Part<f32>,
}

/// The bra's density and potential in one precision.
#[derive(Default)]
struct Part<T> {
    d: Vec<V<T>>,
    v: Vec<V<T>>,
    /// Sum of v so far, in double precision.
    total: Vec<Lanes>,
    r: Vec<V<T>>,
}

/// (−1)^|c| for every component.
fn odd(c: usize) -> bool {
    tables().level[c] % 2 == 1
}

/// `scale` times R_e = ∂^e F_0(α X²) for all |e| ≤ l of `rec`, at `rec.at[e]` of `r`.
#[inline(always)]
pub(super) fn hermite<T: Real>(rec: &Recurrence, alpha: V<T>, mut scale: V<T>, x: &[V<T>; 3], r: &mut [V<T>]) {
    let l = rec.l;
    let t = alpha * x[2].fma(x[2], x[1].fma(x[1], x[0] * x[0]));
    let mut f = [V::<T>::default(); 4 * LMAX + 1];
    if l <= NMAX {
        boys(l, T::table(l), t, T::of(1.0), &mut f);
    } else {
        let mut one = [0.0; 4 * LMAX + 1];
        for i in 0..LANES {
            boys_one(l, t.0[i].f64(), &mut one);
            for (f, o) in f[..=l].iter_mut().zip(&one) {
                f.0[i] = T::of(*o);
            }
        }
    }
    // R^(n)_0 = (−2α)^n F_n(α R²).
    let step = alpha * V::splat(T::of(-2.0));
    for (r, f) in r[..=l].iter_mut().zip(&f) {
        *r = *f * scale;
        scale = scale * step;
    }
    // R^(n)_{e+1_i} = X_i R^(n+1)_e + e_i R^(n+1)_{e−1_i}.
    for s in &rec.steps {
        let (done, rest) = r.split_at_mut(s.to);
        let from = &done[s.from + 1..][..s.orders];
        let x = x[s.axis];
        if s.count == 0.0 {
            for (o, v) in rest[..s.orders].iter_mut().zip(from) {
                *o = x * *v;
            }
        } else {
            let c = V::splat(T::of(s.count));
            for ((o, v), low) in rest[..s.orders].iter_mut().zip(from).zip(&done[s.low + 1..]) {
                *o = x.fma(*v, c * *low);
            }
        }
    }
}

impl<T: Real> Part<T> {
    fn start(&mut self, d: &[Lanes], lane: usize) {
        self.d.clear();
        self.d.extend(d.iter().map(|x| V::splat(T::of(x[lane]))));
        self.v.clear();
        self.v.resize(d.len(), V::default());
        self.total.clear();
        self.total.resize(d.len(), [0.0; LANES]);
    }

    fn sum(&self, t: usize) -> f64 {
        self.total[t].iter().sum()
    }

    /// Adds the interaction of the bra with a group of kets to its potential and, with `back`, to
    /// theirs.
    #[inline(never)]
    fn add(&mut self, rec: &Recurrence, sums: &[u32], bra: &Bra, ket: &Ket, d: &[Lanes], back: Option<&mut [Lanes]>) {
        // In double precision: centres may be close to each other and far from the origin.
        let x: [V<T>; 3] = std::array::from_fn(|k| V::from_fn(|i| T::of(bra.x[k] - ket.x[k][i])));
        let sum: V<f64> = V::from_fn(|i| bra.p + ket.p[i]);
        let alpha: V<T> = V::from_fn(|i| T::of(bra.p * ket.p[i] / sum.0[i]));
        let scale: V<T> = V::from_fn(|i| T::of(1.0 / sum.0[i].sqrt()));
        self.r.resize(self.r.len().max(rec.size), V::default());
        let r = &mut self.r[..rec.size];
        hermite(rec, alpha, scale, &x, r);
        // V_p = Σ_q (−1)^|q| R_{p+q} D_q and V_q = (−1)^|q| Σ_p R_{p+q} D_p.
        let t = tables();
        let na = self.d.len();
        match back {
            Some(back) => {
                for (q, ((sums, dq), out)) in sums.chunks_exact(na).zip(d).zip(back).enumerate() {
                    let sign = V::splat(T::of(if t.level[q] % 2 == 1 { -1.0 } else { 1.0 }));
                    let dq = V::of(dq) * sign;
                    let mut vq = V::default();
                    for ((&e, dp), vp) in sums.iter().zip(&self.d).zip(&mut self.v) {
                        let r = r[e as usize];
                        *vp = r.fma(dq, *vp);
                        vq = r.fma(*dp, vq);
                    }
                    (vq * sign).add_to(out);
                }
            }
            None => {
                for (q, (sums, dq)) in sums.chunks_exact(na).zip(d).enumerate() {
                    let dq = V::of(dq);
                    let dq = if odd(q) { dq * V::splat(T::of(-1.0)) } else { dq };
                    for (&e, vp) in sums.iter().zip(&mut self.v) {
                        *vp = r[e as usize].fma(dq, *vp);
                    }
                }
            }
        }
        // Small terms are not lost in a long single-precision sum.
        for (v, o) in self.v.iter_mut().zip(&mut self.total) {
            v.add_to(o);
            *v = V::default();
        }
    }
}

/// Where R_{p+q} is, for [q up to level lq][p up to level lp].
fn sums(lp: usize, lq: usize) -> &'static [u32] {
    static S: OnceLock<Vec<Vec<u32>>> = OnceLock::new();
    const N: usize = 2 * LMAX + 1;
    &S.get_or_init(|| {
        let t = tables();
        (0..N * N)
            .map(|i| {
                let (lp, lq) = (i / N, i % N);
                let at = &recurrence(lp + lq).at;
                let sum = |p: usize, q: usize| index(std::array::from_fn(|k| (t.comp[p][k] + t.comp[q][k]) as usize));
                (0..ncum(lq + 1)).flat_map(|q| (0..ncum(lp + 1)).map(move |p| at[sum(p, q)] as u32)).collect()
            })
            .collect()
    })[lp * N + lq]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hf::exact_jk;

    const WATER: &str = "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n";

    /// A symmetric matrix with elements of all sizes, as density changes have.
    fn matrix(n: usize) -> faer::Mat<f64> {
        let x = |i: usize, j: usize| ((i * 7 + j * 13) as f64 * 0.37).sin() * 10f64.powi(-(((i + j) % 9) as i32));
        faer::Mat::from_fn(n, n, |i, j| x(i, j) + x(j, i))
    }

    /// J is the one of the four-index integrals: general contractions, Cartesian functions, g
    /// functions, any symmetric matrix.
    #[test]
    fn coulomb_equals_the_four_index_build() {
        rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap().install(|| {
            for name in ["sto-3g", "6-31g*:cart", "cc-pvdz", "def2-tzvp", "cc-pvtz", "cc-pvqz"] {
                let mol = crate::input::request_of(&format!("hf/{name}"), "0 1", WATER).molecule;
                let basis = Basis::new(&mol, name).unwrap();
                let d = matrix(basis.nbf);
                let (exact, _) = exact_jk(&basis, &d);
                let j = Coulomb::new(&basis).build(&d, 1e-13);
                let worst = (0..basis.nbf)
                    .flat_map(|a| (0..basis.nbf).map(move |b| (a, b)))
                    .map(|x| (j[x] - exact[x]).abs())
                    .fold(0.0, f64::max);
                println!("{name}: {worst:.1e}");
                assert!(worst < 1e-10, "{name}: {worst:e}");
            }
        });
    }

    /// Measurements, not a test: single builds of a fixed density against the threshold, on 1 and 6
    /// threads. ARGO_J_CASES: comma list of basis:input file.
    #[test]
    #[ignore]
    fn coulomb_builds() {
        for case in std::env::var("ARGO_J_CASES").unwrap().split(',') {
            let (name, file) = case.rsplit_once(':').unwrap();
            let text = std::fs::read_to_string(file).unwrap();
            let mol = crate::input::with_basis(&text, name).molecule;
            let basis = Basis::new(&mol, name).unwrap();
            let d = crate::hf::sad_density(&mol, &basis);
            for threads in [6, 1] {
                rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                    let start = std::time::Instant::now();
                    let t = Coulomb::new(&basis);
                    let setup = start.elapsed().as_secs_f64();
                    println!("CLASSES {:?}", t.classes.iter().map(|c| c.p.len() * LANES).collect::<Vec<_>>());
                    let tight = (threads == 6).then(|| t.build(&d, 1e-15));
                    for threshold in [1e-9, 1e-13] {
                        // The best of three: other processes disturb.
                        let mut time = f64::INFINITY;
                        let mut j = d.clone();
                        for _ in 0..3 {
                            let start = std::time::Instant::now();
                            j = t.build(&d, threshold);
                            time = time.min(start.elapsed().as_secs_f64());
                        }
                        let e = tight.as_ref().map_or(0.0, |x| {
                            (0..basis.nbf).flat_map(|b| (0..basis.nbf).map(move |a| (a, b))).map(|i| 0.5 * d[i] * (j[i] - x[i])).sum()
                        });
                        println!("CLASSES {:?}", t.classes.iter().map(|c| c.p.len() * LANES).collect::<Vec<_>>());
                println!("J {name} {} atoms {} n {} work {:.3e} threads {threads} threshold {threshold:.0e}: setup {setup:.3} build {time:.3} s, energy {:.1e} per atom, values {:.2e} size {:.2e}",
                            file.split('/').rev().nth(1).unwrap(), mol.natm(), basis.nbf, basis.screened_pair_work(), e / mol.natm() as f64, t.values() as f64, (t.size * LANES) as f64);
                    }
                });
            }
        }
    }
}
