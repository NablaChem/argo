//! Potential integrals A_ab(r) = ∫ φ_a(r′) φ_b(r′) / |r − r′| d³r′ at many points r: the analytic
//! part of seminumerical exchange. The Obara–Saika recurrences of the nuclear attraction
//! (`hcore.rs`) with the points as the innermost, vectorized index.
//!
//! Exchange needs A only multiplied with functions of the points, G_a = Σ_b A_ab F_b and
//! G_b = Σ_a A_ab F_a, so A itself is never formed ([`Pair::apply`]). F and G are over the
//! Cartesian primitives of each shell ([`to_primitives`], [`from_primitives`]: once per shell, not
//! per pair), and instead of a horizontal recurrence F_b is shifted to the centre A,
//! (x − B)^b = Σ_c t_bc (x − A)^c: G_a = Σ_c [a + c] Σ_b t_bc F_b with [e] the integrals over
//! (x − A)^e alone.
//!
//! Primitive pairs whose bound is small enough, by far most of them, are worked on in single
//! precision; for these the common classes are straight-line code (`potential_gen.rs`), twice as
//! fast. Everything else goes through one compact table-driven kernel, to keep the binary small.

use crate::papers::{Paper, used};
use std::f64::consts::PI;

use std::sync::OnceLock;

pub use super::lanes::{LANES, Lanes, Real, V};
use super::lanes::{Row, boys};
use super::potential_fused::{self, Integrals, W, WIDE, level};
use super::potential_gen::{self, classes};
use super::recur::{PAIR_CUTOFF, Recurrence, index, ncart, ncum, recurrence, sph_rows, tables};
use super::{Basis, Shell};

pub(super) struct Prim {
    /// Primitives of a and b.
    pub(super) i: usize,
    pub(super) j: usize,
    pub(super) p: f64,
    pub(super) center: [f64; 3],
    pub(super) pa: [f64; 3],
    /// 2π/p · exp(−μ R²).
    pub(super) k: f64,
    /// Bound of its contribution to any integral.
    pub(super) bound: f64,
}

/// A shell pair with la ≥ lb, set up for potential integrals.
pub struct Pair {
    pub a: usize,
    pub b: usize,
    pub(super) la: usize,
    pub(super) lb: usize,
    /// Largest bound first.
    pub(super) prims: Vec<Prim>,
    /// (x − B)^b = Σ_c t (x − A)^c: (b within its level, c, t).
    pub(super) shift: Vec<(usize, usize, f64)>,
    /// |A| ≤ min(near, charge / distance) with the distance from the segment between the centres.
    near: f64,
    charge: f64,
    mid: [f64; 3],
    half: f64,
}

impl Pair {
    pub fn new(basis: &Basis, a: usize, b: usize) -> Pair {
        Pair::with_bounds_of(basis, a, b, 0)
    }

    /// The pair with bounds (of primitive pairs and of all) that hold for its integrals' derivatives of
    /// `order` with respect to the centres, summed over both.
    pub fn with_bounds_of(basis: &Basis, a: usize, b: usize, order: usize) -> Pair {
        let (a, b) = if basis.shells[a].l >= basis.shells[b].l { (a, b) } else { (b, a) };
        let (sa, sb): (&Shell, &Shell) = (&basis.shells[a], &basis.shells[b]);
        let ab: [f64; 3] = std::array::from_fn(|k| sa.center[k] - sb.center[k]);
        let r2: f64 = ab.iter().map(|x| x * x).sum();
        let mut prims = Vec::new();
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
                // |x_A^la x_B^lb| ≤ (r + |PA|)^la (r + |PB|)^lb with r = |x − P|: the potential of
                // this spherical distribution is largest at P, and at most its charge over the
                // distance from P.
                let (da, db) = (eb / p * r2.sqrt(), ea / p * r2.sqrt());
                let [mean, all] = derived([sa.l, sb.l], [ea, eb], [da, db], order);
                let bound = c * e * mean;
                near += bound;
                charge += c * e * all;
                prims.push(Prim {
                    i,
                    j,
                    p,
                    center,
                    pa: std::array::from_fn(|k| center[k] - sa.center[k]),
                    k: 2.0 * PI / p * e,
                    bound,
                });
            }
        }
        prims.sort_by(|x: &Prim, y| y.bound.total_cmp(&x.bound));
        Pair {
            a,
            b,
            la: sa.l,
            lb: sb.l,
            prims,
            shift: shift(sb.l, ab),
            near,
            charge,
            mid: std::array::from_fn(|k| 0.5 * (sa.center[k] + sb.center[k])),
            half: 0.5 * r2.sqrt(),
        }
    }

    /// Bytes on the heap.
    pub fn heap_bytes(&self) -> usize {
        self.prims.capacity() * std::mem::size_of::<Prim>()
            + self.shift.capacity() * std::mem::size_of::<(usize, usize, f64)>()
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

/// [`spherical`] of a primitive pair's derivatives: ∂ of x^l exp(−αx²) is 2α x^{l+1} − l x^{l−1}.
fn derived([la, lb]: [usize; 2], e: [f64; 2], d: [f64; 2], order: usize) -> [f64; 2] {
    if order == 0 {
        return spherical(la, lb, d[0], d[1], e[0] + e[1]);
    }
    let mut out = [0.0; 2];
    let mut add = |c: f64, l: [usize; 2]| {
        let b = derived(l, e, d, order - 1);
        (0..2).for_each(|k| out[k] += c * b[k]);
    };
    add(2.0 * e[0], [la + 1, lb]);
    add(2.0 * e[1], [la, lb + 1]);
    if la > 0 {
        add(la as f64, [la - 1, lb]);
    }
    if lb > 0 {
        add(lb as f64, [la, lb - 1]);
    }
    out
}

/// 4π ∫ rⁿ (r + da)^la (r + db)^lb exp(−p r²) dr for n = 1 and 2.
fn spherical(la: usize, lb: usize, da: f64, db: f64, p: f64) -> [f64; 2] {
    let mut poly = vec![1.0];
    for d in std::iter::repeat_n(da, la).chain(std::iter::repeat_n(db, lb)) {
        let mut next = vec![0.0; poly.len() + 1];
        for (n, c) in poly.iter().enumerate() {
            next[n] += d * c;
            next[n + 1] += c;
        }
        poly = next;
    }
    // ∫ rⁿ exp(−p r²) dr: 1/(2p) for n = 1, √(π/p)/(4p) for n = 2, then (n − 1)/(2p) times that of
    // n − 2.
    let mut m = vec![0.0, 0.5 / p, 0.25 / p * (PI / p).sqrt()];
    for n in 3..poly.len() + 2 {
        m.push((n - 1) as f64 * 0.5 / p * m[n - 2]);
    }
    [1, 2].map(|k| 4.0 * PI * poly.iter().enumerate().map(|(n, c)| c * m[n + k]).sum::<f64>())
}

/// The nonzero t of (x − B)^b = Σ_c t_bc (x − A)^c for the components b of level `l`, AB = A − B.
fn shift(l: usize, ab: [f64; 3]) -> Vec<(usize, usize, f64)> {
    let t = tables();
    let binomial = |n: usize, k: usize| (0..k).fold(1.0, |r, i| r * (n - i) as f64 / (i + 1) as f64);
    let mut out = Vec::new();
    for b in 0..ncart(l) {
        let cb = t.comp[ncum(l) + b].map(usize::from);
        for c in 0..ncum(l + 1) {
            let cc = t.comp[c].map(usize::from);
            if (0..3).any(|k| cc[k] > cb[k]) {
                continue;
            }
            let v: f64 = (0..3).map(|k| binomial(cb[k], cc[k]) * ab[k].powi((cb[k] - cc[k]) as i32)).product();
            if v != 0.0 {
                out.push((b, c, v));
            }
        }
    }
    out
}

/// Highest la + lb (second derivatives of h functions).
pub(super) const L_PAIR: usize = 12;

/// Primitive pairs bounded by the cutoff times this go in single precision. Measured (benzene and
/// decane, cc-pVDZ and cc-pVTZ): 1e6 changes the exchange energy by at most 3e-8 hartree per atom;
/// 1e7 by six times as much for 3% less time.
pub const SINGLE: f64 = 1e6;

/// How a class of shell pairs evaluates the integrals of a primitive pair.
pub trait Class {
    fn new(la: usize, lb: usize) -> Self;
    fn levels(&self) -> [usize; 2];
    /// G_a += Σ_c [a + c] F_c and G_c += Σ_a [a + c] F_a at a group of points for one primitive
    /// pair, from `f`, 2π/p · exp(−μ R²) F_n(T) for n ≤ la + lb; `pa` = P − A, `cp` = r − P,
    /// `h` = 1/(2p).
    #[allow(clippy::too_many_arguments)]
    fn eval<T: Real>(
        &self,
        f: &[V<T>],
        pa: [V<T>; 3],
        cp: [V<T>; 3],
        h: V<T>,
        fa: &[V<T>],
        fc: &[V<T>],
        ga: &mut [V<T>],
        gc: &mut [V<T>],
        scratch: &mut Vec<V<T>>,
    );
}

/// Any class, by the tables of [`recurrence`] and [`sums`].
struct Any(usize, usize);

impl Class for Any {
    fn new(la: usize, lb: usize) -> Self {
        Any(la, lb)
    }

    fn levels(&self) -> [usize; 2] {
        [self.0, self.1]
    }

    fn eval<T: Real>(
        &self,
        f: &[V<T>],
        pa: [V<T>; 3],
        cp: [V<T>; 3],
        h: V<T>,
        fa: &[V<T>],
        fc: &[V<T>],
        ga: &mut [V<T>],
        gc: &mut [V<T>],
        v: &mut Vec<V<T>>,
    ) {
        let r = recurrence(self.0 + self.1);
        v.resize(v.len().max(r.size), V::default());
        vertical(r, f, pa, cp, h, v);
        for ((sums, fa), ga) in sums(self.0, self.1).chunks_exact(fc.len()).zip(fa).zip(ga) {
            for ((&e, fc), gc) in sums.iter().zip(fc).zip(gc.iter_mut()) {
                let v = v[r.at[e as usize]];
                *ga = v.fma(*fc, *ga);
                *gc = v.fma(*fa, *gc);
            }
        }
    }
}

/// All [e] with |e| ≤ `r.l` for one primitive pair, in `v` (see [`Class::eval`]).
#[inline(always)]
pub(super) fn vertical<T: Real>(r: &Recurrence, f: &[V<T>], pa: [V<T>; 3], cp: [V<T>; 3], h: V<T>, v: &mut [V<T>]) {
    v[..f.len()].copy_from_slice(f);
    // [e+1_i]^(n) = PA_i [e]^(n) − PC_i [e]^(n+1) + e_i/(2p) ([e−1_i]^(n) − [e−1_i]^(n+1)).
    for s in &r.steps {
        let (done, rest) = v.split_at_mut(s.to);
        let from = &done[s.from..][..s.orders + 1];
        let (pa, cp) = (pa[s.axis], cp[s.axis]);
        for (o, w) in rest[..s.orders].iter_mut().zip(from.windows(2)) {
            *o = cp.fma(w[1], pa * w[0]);
        }
        if s.count != 0.0 {
            let c = h * V::splat(T::of(s.count));
            for (o, l) in rest[..s.orders].iter_mut().zip(done[s.low..].windows(2)) {
                *o = c.fma(l[0] - l[1], *o);
            }
        }
    }
}

/// A primitive pair in the precision it is worked on.
struct Constants<T> {
    center: [f64; 3],
    pa: [T; 3],
    p: T,
    h: T,
    k: T,
    /// Where its primitives start in F and G of the shells.
    a: usize,
    c: usize,
}

/// Scratch space of [`Pair::part`]: the primitive pairs, and at one group of points F and G over
/// the primitives of a and b that take part, those of b shifted to A.
#[derive(Default)]
struct Scratch<T> {
    prims: Vec<Constants<T>>,
    /// Those primitives.
    i: Vec<usize>,
    j: Vec<usize>,
    fa: Vec<V<T>>,
    fc: Vec<V<T>>,
    ga: Vec<V<T>>,
    gc: Vec<V<T>>,
    v: Vec<V<T>>,
}

/// Scratch space of [`Pair::apply`].
#[derive(Default)]
pub struct Work {
    double: Scratch<f64>,
    single: Scratch<f32>,
}

/// Adds the contributions of all primitive pairs in `w` to its G at the points `x`.
fn run<C: Class, T: Real>(la: usize, lb: usize, table: &[Row<T>], x: [&Lanes; 3], w: &mut Scratch<T>) {
    let class = C::new(la, lb);
    let [la, lb] = class.levels();
    let (na, nc) = (ncart(la), ncum(lb + 1));
    let mut f = [V::default(); L_PAIR + 1];
    for prim in &w.prims {
        // Differences in double precision: near P they are far smaller than the coordinates.
        let cp: [V<T>; 3] = std::array::from_fn(|i| V::from_fn(|k| T::of(x[i][k] - prim.center[i])));
        let t = V::splat(prim.p) * cp[2].fma(cp[2], cp[1].fma(cp[1], cp[0] * cp[0]));
        boys(la + lb, table, t, prim.k, &mut f);
        class.eval(
            &f[..la + lb + 1],
            prim.pa.map(V::splat),
            cp,
            V::splat(prim.h),
            &w.fa[prim.a..][..na],
            &w.fc[prim.c..][..nc],
            &mut w.ga[prim.a..][..na],
            &mut w.gc[prim.c..][..nc],
            &mut w.v,
        );
    }
}

type Run<T> = fn(usize, usize, &[Row<T>], [&Lanes; 3], &mut Scratch<T>);

/// [`run`] in single precision: the generated code of the class, if there is any.
fn single(la: usize, lb: usize) -> Run<f32> {
    macro_rules! pick {
        ($(($a:literal, $b:literal, $class:ident)),*) => {
            match (la, lb) {
                $(($a, $b) => run::<potential_gen::$class, f32>,)*
                _ => run::<Any, f32>,
            }
        };
    }
    classes!(pick)
}

/// Place of `x` in `list`, put there if it is new.
pub(super) fn place(list: &mut Vec<usize>, x: usize) -> usize {
    list.iter().position(|&y| y == x).unwrap_or_else(|| {
        list.push(x);
        list.len() - 1
    })
}

/// Where the functions of a shell are in F and G; `NOWHERE` if F is negligible there.
pub const NOWHERE: usize = usize::MAX;

impl Pair {
    /// G_a += Σ_b A_ab F_b, and G_b += Σ_a A_ab F_a unless a = b, at the points `x`. F and G hold
    /// functions over Cartesian primitives, [primitive][component] from `fa`, `fb` (or [`NOWHERE`])
    /// and `ga`, `gb` on, each function as `x[0].len()` groups of points. Primitive pairs bounded
    /// by `cutoff` are left out.
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &self,
        x: [&[Lanes]; 3],
        f: &[Lanes],
        from: [usize; 2],
        g: &mut [Lanes],
        to: [usize; 2],
        cutoff: f64,
        w: &mut Work,
    ) {
        let double = self.prims.partition_point(|p| p.bound >= SINGLE * cutoff);
        let all = self.prims.partition_point(|p| p.bound >= cutoff);
        if all > double {
            used(&[Paper::Laqua2021]);
        }
        self.part(run::<Any, f64>, &self.prims[..double], x, f, from, g, to, &mut w.double);
        self.part(single(self.la, self.lb), &self.prims[double..all], x, f, from, g, to, &mut w.single);
    }

    /// [`Pair::apply`] for some of the primitive pairs, by `run`.
    #[allow(clippy::too_many_arguments)]
    fn part<T: Real>(
        &self,
        run: Run<T>,
        prims: &[Prim],
        x: [&[Lanes]; 3],
        f: &[Lanes],
        [fa, fb]: [usize; 2],
        g: &mut [Lanes],
        [ga, gb]: [usize; 2],
        w: &mut Scratch<T>,
    ) {
        if prims.is_empty() {
            return;
        }
        let m = x[0].len();
        let (na, nb, nc) = (ncart(self.la), ncart(self.lb), ncum(self.lb + 1));
        let forward = fb != NOWHERE;
        let backward = fa != NOWHERE && self.a != self.b;
        w.i.clear();
        w.j.clear();
        w.prims.clear();
        for p in prims {
            let (a, c) = (na * place(&mut w.i, p.i), nc * place(&mut w.j, p.j));
            let [p_, h, k] = [p.p, 0.5 / p.p, p.k].map(T::of);
            w.prims.push(Constants { center: p.center, pa: p.pa.map(T::of), p: p_, h, k, a, c });
        }
        let table = T::table(self.la + self.lb);
        // F stays zero where it is negligible, and G there is not used.
        for (v, n) in [(&mut w.fa, na * w.i.len()), (&mut w.fc, nc * w.j.len())] {
            v.clear();
            v.resize(n, V::default());
        }
        let shift: &[(usize, usize, f64)] = &self.shift;
        for q in 0..m {
            if backward {
                for (&i, fa_) in w.i.iter().zip(w.fa.chunks_exact_mut(na)) {
                    for (a, o) in fa_.iter_mut().enumerate() {
                        *o = V::of(&f[fa + (i * na + a) * m + q]);
                    }
                }
            }
            if forward {
                for (&j, fc) in w.j.iter().zip(w.fc.chunks_exact_mut(nc)) {
                    fc.fill(V::default());
                    for &(b, c, t) in shift {
                        fc[c] = V::splat(T::of(t)).fma(V::of(&f[fb + (j * nb + b) * m + q]), fc[c]);
                    }
                }
            }
            for (v, n) in [(&mut w.ga, w.fa.len()), (&mut w.gc, w.fc.len())] {
                v.clear();
                v.resize(n, V::default());
            }
            run(self.la, self.lb, table, [&x[0][q], &x[1][q], &x[2][q]], w);
            if forward {
                for (&i, ga_) in w.i.iter().zip(w.ga.chunks_exact(na)) {
                    for (a, v) in ga_.iter().enumerate() {
                        v.add_to(&mut g[ga + (i * na + a) * m + q]);
                    }
                }
            }
            if backward {
                for (&j, gc) in w.j.iter().zip(w.gc.chunks_exact(nc)) {
                    for &(b, c, t) in shift {
                        (V::splat(T::of(t)) * gc[c]).add_to(&mut g[gb + (j * nb + b) * m + q]);
                    }
                }
            }
        }
    }
}

/// Scratch space of [`Pair::integrals`].
#[derive(Default)]
pub struct BlockWork {
    double: BlockScratch<f64>,
    single: BlockScratch<f32>,
    /// (function pair, contraction pair · components + component e, coefficient).
    terms: Vec<(usize, usize, f64)>,
}

#[derive(Default)]
struct BlockScratch<T: Real> {
    v: Integrals<T>,
    e: Vec<W<T>>,
}

impl Pair {
    /// The integrals themselves, for potentials of many densities: A of (functions of a, functions
    /// of b) at the points `x`, each pair's groups of points together. Primitive pairs bounded by
    /// `cutoff` are left out.
    pub fn integrals(&self, basis: &Basis, x: [&[Lanes]; 3], cutoff: f64, w: &mut BlockWork, out: &mut Vec<Lanes>) {
        let (sa, sb) = (&basis.shells[self.a], &basis.shells[self.b]);
        let (nfa, nfb, m) = (sa.nfunc(), sb.nfunc(), x[0].len());
        out.clear();
        out.resize(nfa * nfb * m, [0.0; LANES]);
        let nc = ncum(self.lb + 1);
        let (first, ne) = (ncum(self.la), ncum(self.la + self.lb + 1) - ncum(self.la));
        let sums = sums(self.la, self.lb);
        w.terms.clear();
        for (s, a, wa) in components(sa) {
            for (r, b, wb) in components(sb) {
                for &(_, c, t) in self.shift.iter().filter(|s| s.0 == b) {
                    let e = sums[a * nc + c] as usize - first;
                    for ca in 0..sa.nctr {
                        for cb in 0..sb.nctr {
                            let (fa, fb) = (ca * sa.ncomp() + s, cb * sb.ncomp() + r);
                            w.terms.push((fa * nfb + fb, (ca * sb.nctr + cb) * ne + e, wa * wb * t));
                        }
                    }
                }
            }
        }
        let double = self.prims.partition_point(|p| p.bound >= SINGLE * cutoff);
        let all = self.prims.partition_point(|p| p.bound >= cutoff);
        if all > double {
            used(&[Paper::Laqua2021]);
        }
        self.block(basis, &self.prims[..double], x, &w.terms, &mut w.double, out);
        self.block(basis, &self.prims[double..all], x, &w.terms, &mut w.single, out);
    }

    fn block<T: Real>(
        &self,
        basis: &Basis,
        prims: &[Prim],
        x: [&[Lanes]; 3],
        terms: &[(usize, usize, f64)],
        w: &mut BlockScratch<T>,
        out: &mut [Lanes],
    ) {
        if prims.is_empty() {
            return;
        }
        let (sa, sb) = (&basis.shells[self.a], &basis.shells[self.b]);
        let (l, m) = (self.la + self.lb, x[0].len());
        let (first, ne) = (ncum(self.la), ncum(l + 1) - ncum(self.la));
        let (table, (make, large)) = (T::table(l), level::<T>(l));
        // With the coefficients of every pair of contracted functions.
        let prims: Vec<(potential_fused::Constants<T>, Vec<(usize, W<T>)>)> = prims
            .iter()
            .map(|p| {
                let pairs = (0..sa.nctr).flat_map(|ca| (0..sb.nctr).map(move |cb| (ca, cb)));
                let of = |(at, (ca, cb))| (at, sa.coef(ca)[p.i] * sb.coef(cb)[p.j]);
                let coefs = pairs.enumerate().map(of).filter(|c| c.1 != 0.0).map(|c| (c.0, W::splat(T::of(c.1))));
                (potential_fused::Constants::of(p, 0.0, 0, 0), coefs.collect())
            })
            .collect();
        for q in (0..m).step_by(WIDE) {
            w.e.clear();
            w.e.resize(sa.nctr * sb.nctr * ne, W::default());
            for (p, coefs) in &prims {
                make(p, table, x, q, &mut w.v);
                let v = &w.v.get(large)[first..first + ne];
                for &(at, c) in coefs {
                    w.e[at * ne..][..ne].iter_mut().zip(v).for_each(|(e, v)| *e = c.fma(*v, *e));
                }
            }
            for &(at, e, t) in terms {
                (W::splat(T::of(t)) * w.e[e]).add_to(&mut out[at * m + q..(at + 1) * m]);
            }
        }
    }
}

/// Global indices of a + c, [a in level la][c up to level lb].
pub(super) fn sums(la: usize, lb: usize) -> &'static [u32] {
    static S: OnceLock<Vec<Vec<u32>>> = OnceLock::new();
    const N: usize = L_PAIR / 2 + 2;
    &S.get_or_init(|| {
        let t = tables();
        let sum = |a: usize, c: usize| index(std::array::from_fn(|k| (t.comp[a][k] + t.comp[c][k]) as usize)) as u32;
        (0..N * N)
            .map(|i| {
                let (la, lb) = (i / N, i % N);
                (ncum(la)..ncum(la + 1)).flat_map(|a| (0..ncum(lb + 1)).map(move |c| sum(a, c))).collect()
            })
            .collect()
    })[la * N + lb]
}

#[inline(always)]
fn add(s: &mut Lanes, t: f64, a: &Lanes) {
    for k in 0..LANES {
        s[k] = t.mul_add(a[k], s[k]);
    }
}

/// Groups of points of a slice of values.
pub fn lanes(x: &[f64]) -> &[Lanes] {
    let (l, rest) = x.as_chunks();
    assert!(rest.is_empty(), "points come in whole groups");
    l
}

/// Functions of `shell` over its Cartesian primitives.
pub fn primitives(shell: &Shell) -> usize {
    shell.nprim() * ncart(shell.l)
}

/// The spherical (or Cartesian) components of a shell as (function, Cartesian component,
/// coefficient).
fn components(shell: &Shell) -> impl Iterator<Item = (usize, usize, f64)> {
    let (l, pure) = (shell.l, shell.pure && shell.l > 1);
    let rows =
        pure.then(|| sph_rows(l).iter().enumerate().flat_map(|(s, row)| row.iter().map(move |&(c, w)| (s, c, w))));
    let plain = (!pure).then(|| (0..ncart(l)).map(|c| (c, c, 1.0)));
    rows.into_iter().flatten().chain(plain.into_iter().flatten())
}

/// F over the Cartesian primitives of `shell` from F over its functions, so that
/// Σ_functions A F = Σ_primitives A F. Both hold `m` groups of points per function; `out` starts
/// at zero.
pub fn to_primitives(shell: &Shell, f: &[Lanes], m: usize, out: &mut [Lanes]) {
    each(shell, |function, primitive, c| {
        for (o, f) in out[primitive * m..][..m].iter_mut().zip(&f[function * m..][..m]) {
            add(o, c, f);
        }
    });
}

/// Adds G over the functions of `shell` from G over its Cartesian primitives.
pub fn from_primitives(shell: &Shell, g: &[Lanes], m: usize, out: &mut [Lanes]) {
    each(shell, |function, primitive, c| {
        for (o, g) in out[function * m..][..m].iter_mut().zip(&g[primitive * m..][..m]) {
            add(o, c, g);
        }
    });
}

/// Calls `f` with every (function, Cartesian primitive, coefficient) of a shell.
fn each(shell: &Shell, mut f: impl FnMut(usize, usize, f64)) {
    for c in 0..shell.nctr {
        for (i, &coef) in shell.coef(c).iter().enumerate() {
            if coef != 0.0 {
                for (s, x, w) in components(shell) {
                    f(c * shell.ncomp() + s, i * ncart(shell.l) + x, coef * w);
                }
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
    /// attraction, in both directions; every integral stays below its bound.
    #[test]
    fn potential_integrals_at_the_nuclei_give_the_nuclear_attraction() {
        for name in ["cc-pvtz", "cc-pvdz:cart"] {
            let xyz = vec![[0.0, 0.0, 0.2217], [0.0, 1.4309, -0.8867], [0.3, -1.4309, -0.8867]];
            let mol = Molecule::new(vec!["O".into(), "H".into(), "H".into()], xyz.clone(), 0, 1, name.into()).unwrap();
            let basis = Basis::new(&mol, name).unwrap();
            // The three nuclei, and the first again to fill the group.
            let x: [[Lanes; 1]; 3] =
                std::array::from_fn(|k| [std::array::from_fn(|g| xyz[if g < 3 { g } else { 0 }][k])]);
            let single = |r: &[f64; 3]| Batch { x: r.map(|c| vec![c]), w: vec![1.0], atom: vec![0], lo: *r, hi: *r };
            let h = crate::integrals::hcore(&mol, &basis);
            let t = crate::integrals::kinetic(&basis);
            let mut w = Work::default();
            for a in 0..basis.shells.len() {
                for b in 0..=a {
                    let p = Pair::new(&basis, a, b);
                    for (from, to) in [(p.b, p.a), (p.a, p.b)] {
                        let (sf, st) = (&basis.shells[from], &basis.shells[to]);
                        for j in 0..sf.nfunc() {
                            // F = 1 for function j: G is column j of A.
                            let mut f = vec![[0.0; LANES]; sf.nfunc()];
                            f[j] = [1.0; LANES];
                            let mut fp = vec![[0.0; LANES]; primitives(sf)];
                            to_primitives(sf, &f, 1, &mut fp);
                            let mut gp = vec![[0.0; LANES]; primitives(st)];
                            let (f_at, g_at) =
                                if from == p.b { ([NOWHERE, 0], [0, NOWHERE]) } else { ([0, NOWHERE], [NOWHERE, 0]) };
                            if a == b && from == p.a && f_at[0] == 0 {
                                continue;
                            }
                            p.apply([&x[0], &x[1], &x[2]], &fp, f_at, &mut gp, g_at, 0.0, &mut w);
                            let mut g = vec![[0.0; LANES]; st.nfunc()];
                            from_primitives(st, &gp, 1, &mut g);
                            for (i, g) in g.iter().enumerate() {
                                for (g, r) in g.iter().zip(&xyz) {
                                    // Spherical combinations of Cartesian ones: up to twice the bound.
                                    assert!(
                                        g.abs() <= 2.0 * p.bound_at(&single(r)),
                                        "{g} > {}",
                                        p.bound_at(&single(r))
                                    );
                                }
                                let v = -8.0 * g[0] - g[1] - g[2];
                                let (i, j) = (st.start + i, sf.start + j);
                                let d = h[(i, j)] - t[(i, j)] - v;
                                assert!(d.abs() < 1e-8, "{name} ({i},{j}): {d:e}");
                            }
                        }
                    }
                }
            }
        }
    }

    /// Single precision, generated code or not, agrees with double precision for every class.
    #[test]
    fn single_precision_agrees_with_double() {
        let xyz = vec![[0.0, 0.0, 0.0], [0.4, -0.3, 2.6]];
        let mol = Molecule::new(vec!["C".into(), "C".into()], xyz, 0, 1, "cc-pvtz".into()).unwrap();
        let basis = Basis::new(&mol, "cc-pvtz").unwrap();
        let x: [[Lanes; 1]; 3] = std::array::from_fn(|i| [std::array::from_fn(|k| 0.7 * (k * (i + 1)) as f64 - 2.0)]);
        let half = basis.shells.len() / 2;
        for a in 0..basis.shells.len() {
            for b in (0..=a).filter(|b| a < half || *b >= half || a - half >= *b) {
                let p = Pair::new(&basis, a, b);
                let n = [p.a, p.b].map(|s| primitives(&basis.shells[s]));
                let f: Vec<Lanes> =
                    (0..n[0] + n[1]).map(|i| std::array::from_fn(|k| ((3 * i + k) as f64).sin())).collect();
                let points = [&x[0][..], &x[1], &x[2]];
                let mut double = vec![[0.0; LANES]; f.len()];
                p.part(
                    run::<Any, f64>,
                    &p.prims,
                    points,
                    &f,
                    [0, n[0]],
                    &mut double,
                    [0, n[0]],
                    &mut Scratch::default(),
                );
                for run in [single(p.la, p.lb), run::<Any, f32>] {
                    let mut g = vec![[0.0; LANES]; f.len()];
                    p.part(run, &p.prims, points, &f, [0, n[0]], &mut g, [0, n[0]], &mut Scratch::default());
                    let scale = double.iter().flatten().fold(0.0f64, |m, x| m.max(x.abs()));
                    let worst =
                        g.iter().flatten().zip(double.iter().flatten()).fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
                    assert!(worst < 1e-5 * scale, "({} {}): {worst:e} of {scale:e}", p.la, p.lb);
                }
            }
        }
    }

    /// The integrals of a block are those applied to F, in both directions.
    #[test]
    fn blocks_of_integrals_are_those_applied() {
        for name in ["cc-pvtz", "6-31g*:cart"] {
            let xyz = vec![[0.0, 0.0, 0.0], [0.4, -0.3, 2.6]];
            let mol = Molecule::new(vec!["C".into(), "C".into()], xyz, 0, 1, name.into()).unwrap();
            let basis = Basis::new(&mol, name).unwrap();
            let x: [[Lanes; 2]; 3] = std::array::from_fn(|i| {
                std::array::from_fn(|q| std::array::from_fn(|k| 0.7 * (k * (i + 1) + q) as f64 - 2.0))
            });
            let points = [&x[0][..], &x[1], &x[2]];
            let (mut w, mut block, mut out) = (Work::default(), BlockWork::default(), Vec::new());
            for a in 0..basis.shells.len() {
                for b in 0..=a {
                    let p = Pair::new(&basis, a, b);
                    let (sa, sb) = (&basis.shells[p.a], &basis.shells[p.b]);
                    for (cutoff, tol) in [(0.0, 1e-10), (1e-9, 1e-6)] {
                        p.integrals(&basis, points, cutoff, &mut block, &mut out);
                        for j in 0..sb.nfunc() {
                            let mut f = vec![[0.0; LANES]; 2 * sb.nfunc()];
                            f[2 * j..2 * j + 2].fill([1.0; LANES]);
                            let mut fp = vec![[0.0; LANES]; 2 * primitives(sb)];
                            to_primitives(sb, &f, 2, &mut fp);
                            let mut gp = vec![[0.0; LANES]; 2 * primitives(sa)];
                            p.apply(points, &fp, [NOWHERE, 0], &mut gp, [0, NOWHERE], 0.0, &mut w);
                            let mut g = vec![[0.0; LANES]; 2 * sa.nfunc()];
                            from_primitives(sa, &gp, 2, &mut g);
                            for i in 0..sa.nfunc() {
                                let ours = out[(i * sb.nfunc() + j) * 2..][..2].as_flattened();
                                for (x, y) in ours.iter().zip(g[2 * i..][..2].as_flattened()) {
                                    assert!((x - y).abs() < tol, "{name} ({a} {b}) {i} {j}: {x} {y}");
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Measurement, not a test: time per point for each class of shell pairs.
    #[test]
    #[ignore]
    fn potential_times() {
        let xyz = vec![[0.0, 0.0, 0.0], [0.0, 0.0, 2.6]];
        let mol = Molecule::new(vec!["C".into(), "C".into()], xyz, 0, 1, "cc-pvtz".into()).unwrap();
        let basis = Basis::new(&mol, "cc-pvtz").unwrap();
        const M: usize = 16;
        let x: [Vec<Lanes>; 3] = std::array::from_fn(|i| {
            (0..M).map(|q| std::array::from_fn(|k| 1.0 + 0.01 * ((q * LANES + k) * (i + 1)) as f64)).collect()
        });
        let points = (M * LANES) as f64;
        fn boys_times<T: Real>(nmax: usize, t0: f64) -> f64 {
            let t = V::from_fn(|k| T::of(t0 + 0.1 * k as f64));
            let mut f = [V::default(); L_PAIR + 1];
            let start = std::time::Instant::now();
            for _ in 0..1_000_000 {
                boys(nmax, std::hint::black_box(T::table(nmax)), std::hint::black_box(t), T::of(1.0), &mut f);
                std::hint::black_box(&f);
            }
            start.elapsed().as_secs_f64() * 1e3 / LANES as f64
        }
        for (nmax, t0) in [(0, 1.0), (2, 1.0), (6, 1.0), (0, 50.0), (6, 50.0), (2, 19.7), (2, 35.7)] {
            println!(
                "Boys to order {nmax} at {t0}: {:.2} ns per point, single precision {:.2}",
                boys_times::<f64>(nmax, t0),
                boys_times::<f32>(nmax, t0)
            );
        }
        let mut w = Work::default();
        let half = basis.shells.len() / 2;
        for a in 0..half {
            for b in half..=half + a {
                let p = Pair::new(&basis, a, b);
                let f = vec![[0.5; LANES]; 1000 * M];
                let mut g = vec![[0.0; LANES]; 1000 * M];
                let reps = 500;
                // All in double, all in single precision.
                let largest = p.prims[0].bound;
                let ns = [0.0, 1.01 * largest / SINGLE].map(|cutoff| {
                    let start = std::time::Instant::now();
                    for _ in 0..reps {
                        p.apply([&x[0], &x[1], &x[2]], &f, [0, 500 * M], &mut g, [0, 500 * M], cutoff, &mut w);
                    }
                    let left = p.prims.iter().filter(|p| p.bound >= cutoff).count();
                    start.elapsed().as_secs_f64() * 1e9 / (reps as f64 * points * left as f64)
                });
                println!(
                    "({} {}) {} primitives: {:.2} ns per point and primitive, single precision {:.2}",
                    p.la,
                    p.lb,
                    p.prims.len(),
                    ns[0],
                    ns[1]
                );
            }
        }
    }
}
