//! Derivatives of the potential integrals (`potential.rs`) contracted with F, all of them from one vertical
//! recurrence per primitive pair. (`potential_deriv.rs` puts derived shells in the place of a shell instead,
//! with a recurrence for each of them and for each direction.)
//!
//! At a point, F_a and F_b turn a primitive pair into one charge distribution, a polynomial times a Gaussian,
//! as in the J matrix engines (Ahmadi, Almlöf, Chem. Phys. Lett. 246, 364 (1995); White, Head-Gordon, J. Chem.
//! Phys. 104, 2620 (1996)); here it depends on the point, and is written in powers of x − A instead of in
//! Hermite functions. With f(x − A) the polynomial of F_b shifted to A and
//!
//!   H_c = Σ_a F_a [a + c], (D_k f)(x) = 2β (x_k + AB_k) f − ∂_k f, AB = A − B,
//!
//! the derivative along B_k is Σ_c (D_k f)_c H_c, that along A_k is Σ_c f_c (2α H_{c+1_k} − Σ_a a_k F_a
//! [a − 1_k + c]), and second ones follow in the same way: the integrals [e] up to |e| = la + lb + order serve
//! all of them, and what depends on the direction is work on short polynomials. (The derivative with respect to
//! the point is minus the sum of both.)
//!
//! Pairs are screened by the bounds of their derivatives ([`Pair::with_bounds_of`]).

use super::lanes::{LANES, Lanes, Real, Row, V, boys};
use super::potential::{NOWHERE, Pair, SINGLE, place, sums, vertical};
use super::potential_fused_gen::{self, levels};
use super::recur::{ncart, ncum, recurrence, tables};

/// Second derivatives of a pair: AA (xx, xy, xz, yy, yz, zz), AB (A along k, B along l at 3k + l), BB (as AA).
pub const SECOND: usize = 21;

/// Directions of the second derivatives xx, xy, xz, yy, yz, zz.
pub const BOTH: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];

/// Groups of points handled together: what the tables cost is shared by more values.
pub(super) const WIDE: usize = 2;

/// Values at [`WIDE`] groups of points.
#[derive(Clone, Copy, Default)]
pub struct W<T>(pub [V<T>; WIDE]);

impl<T: Real> W<T> {
    #[inline(always)]
    pub(super) fn splat(x: T) -> W<T> {
        W([V::splat(x); WIDE])
    }

    /// `x` at groups `q` and on, where there are none any more zero.
    #[inline(always)]
    fn of(x: &[Lanes], q: usize) -> W<T> {
        W(std::array::from_fn(|i| x.get(q + i).map_or(V::default(), V::of)))
    }

    /// self · b + c.
    #[inline(always)]
    pub(super) fn fma(self, b: W<T>, c: W<T>) -> W<T> {
        W(std::array::from_fn(|i| self.0[i].fma(b.0[i], c.0[i])))
    }

    #[inline(always)]
    pub(super) fn add_to(self, o: &mut [Lanes]) {
        self.0.iter().zip(o).for_each(|(v, o)| v.add_to(o));
    }
}

impl<T: Real> std::ops::Add for W<T> {
    type Output = W<T>;
    #[inline(always)]
    fn add(self, b: W<T>) -> W<T> {
        W(std::array::from_fn(|i| self.0[i] + b.0[i]))
    }
}

impl<T: Real> std::ops::Sub for W<T> {
    type Output = W<T>;
    #[inline(always)]
    fn sub(self, b: W<T>) -> W<T> {
        W(std::array::from_fn(|i| self.0[i] - b.0[i]))
    }
}

impl<T: Real> std::ops::Mul for W<T> {
    type Output = W<T>;
    #[inline(always)]
    fn mul(self, b: W<T>) -> W<T> {
        W(std::array::from_fn(|i| self.0[i] * b.0[i]))
    }
}

/// Neighbours of the components in `recur.rs`'s tables, below [`PLACES`] and without checks.
struct Neighbours {
    /// c + 1_k, c − 1_k and c_k.
    plus: [[u8; 3]; PLACES],
    minus: [[u8; 3]; PLACES],
    count: [[u8; 3]; PLACES],
}

impl Neighbours {
    fn get() -> &'static Neighbours {
        static N: std::sync::OnceLock<Neighbours> = std::sync::OnceLock::new();
        N.get_or_init(|| {
            let t = tables();
            let of = |x: &Vec<[u32; 3]>| std::array::from_fn(|c| x[c].map(|x| x.min(PLACES as u32) as u8));
            Neighbours { plus: of(&t.plus), minus: of(&t.minus), count: std::array::from_fn(|c| t.comp[c]) }
        })
    }

    #[inline(always)]
    fn plus(&self, c: usize, k: usize) -> usize {
        self.plus[c % PLACES][k] as usize
    }
}

/// D_k as an operator on polynomials, and its transpose.
#[derive(Clone, Copy)]
struct Derive<T> {
    k: usize,
    /// 2β, and that times AB_k.
    b2: W<T>,
    shift: W<T>,
}

impl<T: Real> Derive<T> {
    fn all(b: f64, ab: &[f64; 3]) -> [Derive<T>; 3] {
        std::array::from_fn(|k| Derive { k, b2: W::splat(T::of(2.0 * b)), shift: W::splat(T::of(2.0 * b * ab[k])) })
    }

    /// out ← D_k f of a polynomial f; `out` has one degree more.
    #[inline(always)]
    fn apply(&self, n: &Neighbours, f: &[W<T>], out: &mut [W<T>]) {
        out.fill(W::default());
        for (c, &f) in f.iter().enumerate() {
            let up = n.plus(c, self.k);
            out[up] = self.b2.fma(f, out[up]);
            out[c] = self.shift.fma(f, out[c]);
            let count = n.count[c % PLACES][self.k];
            if count > 0 {
                let down = n.minus[c % PLACES][self.k] as usize;
                out[down] = out[down] - W::splat(T::of(count as f64)) * f;
            }
        }
    }

    /// (D_kᵀ H)_c: what c contributes to Σ (D_k f)_c H_c per f_c.
    #[inline(always)]
    fn transposed(&self, n: &Neighbours, h: &[W<T>], c: usize) -> W<T> {
        let v = self.b2.fma(h[n.plus(c, self.k)], self.shift * h[c]);
        match n.count[c % PLACES][self.k] {
            0 => v,
            count => v - W::splat(T::of(count as f64)) * h[n.minus[c % PLACES][self.k] as usize],
        }
    }
}

/// out ← Σ_a a_k F_a x^{a − 1_k}: F over level `l`, the result over level l − 1.
#[inline(always)]
fn lower<T: Real>(t: &Neighbours, f: &[W<T>], l: usize, k: usize, out: &mut [W<T>]) {
    for (a, o) in out[..ncart(l - 1)].iter_mut().enumerate() {
        let g = ncum(l - 1) + a;
        *o = f[t.plus(g, k) - ncum(l)] * W::splat(T::of(t.count[g % PLACES][k] as f64 + 1.0));
    }
}

#[inline(always)]
fn dot<T: Real>(a: &[W<T>], b: &[W<T>]) -> W<T> {
    a.iter().zip(b).fold(W::default(), |s, (a, b)| a.fma(*b, s))
}

/// Places of the integrals [e] of a primitive pair: those of `recur.rs`, up to |e| = 7 of the generated code
/// ([`potential_fused_gen`]), and a power of two.
pub const PLACES: usize = 128;

/// The [e] of a primitive pair, and room for those of any level.
pub(super) struct Integrals<T> {
    /// (Not in place: accumulators with this scratch space pass through the stacks of the cores.)
    v: Box<[W<T>; PLACES]>,
    /// The same for levels without generated code, and all their orders at one group.
    all: Vec<W<T>>,
    orders: Vec<V<T>>,
}

impl<T> Integrals<T> {
    /// The integrals, `large` as [`level`] says.
    #[inline(always)]
    pub(super) fn get(&self, large: bool) -> &[W<T>] {
        if large { &self.all } else { &self.v[..] }
    }
}

impl<T: Real> Default for Integrals<T> {
    fn default() -> Self {
        Integrals {
            v: vec![W::default(); PLACES].try_into().unwrap_or_else(|_| unreachable!()),
            all: Vec::new(),
            orders: Vec::new(),
        }
    }
}

/// Where the integrals [a + c] are, [c up to level `lc`][a in level `la`].
fn places(la: usize, lc: usize) -> Vec<u32> {
    let (s, nc) = (sums(la, lc), ncum(lc + 1));
    (0..nc).flat_map(|c| (0..ncart(la)).map(move |a| s[a * nc + c])).collect()
}

/// Calls `$f::<N>` for the number of components N of a level.
macro_rules! with_components {
    ($n:expr, $f:ident($($x:expr),*)) => {
        match $n {
            1 => $f::<T, 1>($($x),*),
            3 => $f::<T, 3>($($x),*),
            6 => $f::<T, 6>($($x),*),
            10 => $f::<T, 10>($($x),*),
            15 => $f::<T, 15>($($x),*),
            21 => $f::<T, 21>($($x),*),
            28 => $f::<T, 28>($($x),*),
            n => unreachable!("{n} components"),
        }
    };
}

/// H_c = Σ_a F_a [a + c] for every c of `at`.
#[inline(always)]
fn contract<T: Real>(at: &[u32], f: &[W<T>], v: &Integrals<T>, large: bool, out: &mut [W<T>]) {
    if large {
        for (at, o) in at.chunks_exact(f.len()).zip(out) {
            *o = at.iter().zip(f).fold(W::default(), |s, (&i, f)| v.all[i as usize].fma(*f, s));
        }
        return;
    }
    #[inline(always)]
    fn of<T: Real, const N: usize>(at: &[u32], f: &[W<T>], v: &[W<T>; PLACES], out: &mut [W<T>]) {
        let f: &[W<T>; N] = f.try_into().expect("a level's components");
        for (at, o) in at.as_chunks::<N>().0.iter().zip(out) {
            let mut s = v[at[0] as usize % PLACES] * f[0];
            for a in 1..N {
                s = v[at[a] as usize % PLACES].fma(f[a], s);
            }
            *o = s;
        }
    }
    with_components!(f.len(), of(at, f, &v.v, out))
}

/// out_a += Σ_c [a + c] f_c, over the c of `f`.
#[inline(always)]
fn contract_add<T: Real>(at: &[u32], f: &[W<T>], v: &Integrals<T>, large: bool, out: &mut [W<T>]) {
    if large {
        for (at, f) in at.chunks_exact(out.len()).zip(f) {
            at.iter().zip(out.iter_mut()).for_each(|(&i, o)| *o = v.all[i as usize].fma(*f, *o));
        }
        return;
    }
    #[inline(always)]
    fn of<T: Real, const N: usize>(at: &[u32], f: &[W<T>], v: &[W<T>; PLACES], out: &mut [W<T>]) {
        let out: &mut [W<T>; N] = out.try_into().expect("a level's components");
        let mut s = *out;
        for (at, f) in at.as_chunks::<N>().0.iter().zip(f) {
            for a in 0..N {
                s[a] = v[at[a] as usize % PLACES].fma(*f, s[a]);
            }
        }
        *out = s;
    }
    with_components!(out.len(), of(at, f, &v.v, out))
}

/// Any level, by the tables of [`recurrence`]: the [e] at the places of `recur.rs`, for group `at`.
fn any_level<T: Real>(l: usize, f: &[V<T>], pa: [V<T>; 3], cp: [V<T>; 3], h: V<T>, at: usize, v: &mut Integrals<T>) {
    let r = recurrence(l);
    v.all.resize(v.all.len().max(r.at.len()), W::default());
    v.orders.resize(v.orders.len().max(r.size), V::default());
    vertical(r, f, pa, cp, h, &mut v.orders);
    v.all.iter_mut().zip(&r.at).for_each(|(e, &from)| e.0[at] = v.orders[from]);
}

/// The integrals [e] up to |e| = L of a primitive pair at the groups of points from `q` on, by `make`, which
/// makes them of the Boys function for one group.
#[inline(always)]
fn integrals<T: Real, const L: usize>(
    p: &Constants<T>,
    table: &[Row<T>],
    x: [&[Lanes]; 3],
    q: usize,
    v: &mut Integrals<T>,
    make: impl Fn(&[V<T>], [V<T>; 3], [V<T>; 3], V<T>, usize, &mut Integrals<T>),
) {
    for at in 0..WIDE.min(x[0].len() - q) {
        let mut f = [V::default(); super::potential::L_PAIR + 1];
        let cp: [V<T>; 3] = std::array::from_fn(|i| V::from_fn(|k| T::of(x[i][q + at][k] - p.center[i])));
        let t = V::splat(p.p) * cp[2].fma(cp[2], cp[1].fma(cp[1], cp[0] * cp[0]));
        boys(L, table, t, p.k, &mut f);
        make(&f[..L + 1], p.pa.map(V::splat), cp, V::splat(p.h), at, v);
    }
}

pub(super) type Make<T> = fn(&Constants<T>, &[Row<T>], [&[Lanes]; 3], usize, &mut Integrals<T>);

/// [`integrals`] of level `l`, and whether they are in `all`.
pub(super) fn level<T: Real>(l: usize) -> (Make<T>, bool) {
    macro_rules! pick {
        ($(($l:literal, $f:ident)),*) => {
            match l {
                $($l => (|p, t, x, q, v| integrals::<T, $l>(p, t, x, q, v, |f, pa, cp, h, at, v| {
                    potential_fused_gen::$f(f, pa, cp, h, at, &mut v.v)
                }), false),)*
                0 => (|p, t, x, q, v| integrals::<T, 0>(p, t, x, q, v, |f, _, _, _, i, v| v.v[0].0[i] = f[0]), false),
                8 => (|p, t, x, q, v| integrals::<T, 8>(p, t, x, q, v, |f, a, c, h, i, v| any_level(8, f, a, c, h, i, v)), true),
                9 => (|p, t, x, q, v| integrals::<T, 9>(p, t, x, q, v, |f, a, c, h, i, v| any_level(9, f, a, c, h, i, v)), true),
                10 => (|p, t, x, q, v| integrals::<T, 10>(p, t, x, q, v, |f, a, c, h, i, v| any_level(10, f, a, c, h, i, v)), true),
                11 => (|p, t, x, q, v| integrals::<T, 11>(p, t, x, q, v, |f, a, c, h, i, v| any_level(11, f, a, c, h, i, v)), true),
                12 => (|p, t, x, q, v| integrals::<T, 12>(p, t, x, q, v, |f, a, c, h, i, v| any_level(12, f, a, c, h, i, v)), true),
                _ => unreachable!("level {l}"),
            }
        };
    }
    levels!(pick)
}

/// h0 += h and h1 += a h.
#[inline(always)]
fn add_scaled<T: Real>(h: &[W<T>], a: W<T>, h0: &mut [W<T>], h1: &mut [W<T>]) {
    for ((h, h0), h1) in h.iter().zip(h0).zip(h1) {
        *h0 = *h0 + *h;
        *h1 = a.fma(*h, *h1);
    }
}

/// Adds sums at some groups of points to the numbers at each.
#[inline(always)]
fn add_all<T: Real, const N: usize>(sum: &[W<T>; N], out: &mut [[Lanes; N]]) {
    for (at, out) in out.iter_mut().take(WIDE).enumerate() {
        sum.iter().zip(out).for_each(|(s, o)| s.0[at].add_to(o));
    }
}

/// The tables of a class of pairs: [a + c] for a in level la − 2 to la + 1.
struct Class {
    la: usize,
    lb: usize,
    l: usize,
    /// Of level la + i − 2, c up to the level the derivatives take.
    at: [Vec<u32>; 4],
}

impl Class {
    fn build(la: usize, lb: usize, order: usize) -> Class {
        let l = la + lb + order;
        let of = |i: usize| {
            let level = la + i;
            // A sum's level is at most l.
            if level < 2 || (i == 3 && order == 2) {
                return Vec::new();
            }
            let lc = if i == 3 { lb } else { lb + order + i - 2 };
            if i == 0 && order == 1 { Vec::new() } else { places(level - 2, lc) }
        };
        Class { la, lb, l, at: std::array::from_fn(of) }
    }

    fn of(la: usize, lb: usize, order: usize) -> &'static Class {
        const N: usize = 8;
        static C: [std::sync::OnceLock<Class>; 2 * N * N] = [const { std::sync::OnceLock::new() }; 2 * N * N];
        C[((order - 1) * N + la) * N + lb].get_or_init(|| Class::build(la, lb, order))
    }
}

/// A primitive pair in the precision it is worked on.
pub(super) struct Constants<T> {
    center: [f64; 3],
    pa: [T; 3],
    p: T,
    h: T,
    k: T,
    /// 2α, and the places of its primitives among those that take part.
    a2: T,
    i: usize,
    j: usize,
}

impl<T: Real> Constants<T> {
    /// Of a pair with exponent `a` and place `i` on a, and place `j` on b.
    pub(super) fn of(p: &super::potential::Prim, a: f64, i: usize, j: usize) -> Self {
        let [p_, h, k, a2] = [p.p, 0.5 / p.p, p.k, 2.0 * a].map(T::of);
        Constants { center: p.center, pa: p.pa.map(T::of), p: p_, h, k, a2, i, j }
    }
}

/// G over the primitives of a and of b.
pub type Sides = [Vec<Lanes>; 2];

struct Scratch<T> {
    prims: Vec<Constants<T>>,
    i: Vec<usize>,
    j: Vec<usize>,
    v: Integrals<T>,
    /// F of a and its derivatives' lower parts; f of b, D_k f and D_l D_k f.
    fa: Vec<W<T>>,
    down: Vec<W<T>>,
    fc: Vec<W<T>>,
    /// Sums over the primitives of a, for each of b, and the other way round.
    hb: Vec<W<T>>,
    ha: Vec<W<T>>,
    ga: Vec<W<T>>,
}

impl<T: Real> Default for Scratch<T> {
    fn default() -> Self {
        Scratch {
            prims: Vec::new(),
            i: Vec::new(),
            j: Vec::new(),
            v: Integrals::default(),
            fa: Vec::new(),
            down: Vec::new(),
            fc: Vec::new(),
            hb: Vec::new(),
            ha: Vec::new(),
            ga: Vec::new(),
        }
    }
}

/// Scratch space of the functions below.
#[derive(Default)]
pub struct FusedWork {
    double: Scratch<f64>,
    single: Scratch<f32>,
}

/// G of a pair with a derivative on one of its shells, over Cartesian primitives, x, y and z one after the
/// other: [direction][primitive function][group].
#[derive(Default)]
pub struct MovedPair {
    /// (∂A) F_b, the derivative on a, and that on b.
    pub a: [Vec<Lanes>; 2],
    /// (∂A) F_a: the derivative on b, and that on a.
    pub b: [Vec<Lanes>; 2],
}

/// Exponents of the pair's shells.
pub struct Exponents<'a> {
    pub a: &'a [f64],
    pub b: &'a [f64],
    /// A − B.
    pub ab: [f64; 3],
}

impl<'a> Exponents<'a> {
    pub fn of(basis: &'a super::Basis, pair: &Pair) -> Exponents<'a> {
        let (a, b) = (&basis.shells[pair.a], &basis.shells[pair.b]);
        Exponents { a: &a.exps, b: &b.exps, ab: std::array::from_fn(|k| a.center[k] - b.center[k]) }
    }
}

impl<T: Real> Scratch<T> {
    fn setup(&mut self, pair: &Pair, prims: std::ops::Range<usize>, e: &Exponents) {
        self.i.clear();
        self.j.clear();
        self.prims.clear();
        for p in &pair.prims[prims] {
            let (i, j) = (place(&mut self.i, p.i), place(&mut self.j, p.j));
            self.prims.push(Constants::of(p, e.a[p.i], i, j));
        }
    }

    /// F of the primitives of a at group `q`.
    #[inline(always)]
    fn load_a(&mut self, f: &[Lanes], na: usize, m: usize, q: usize) {
        self.fa.clear();
        for &i in &self.i {
            self.fa.extend((0..na).map(|a| W::<T>::of(&f[(i * na + a) * m..][..m], q)));
        }
    }

    /// The polynomials f of the primitives of b at group `q` and, if `derived`, D_x f, D_y f and D_z f: in `n`
    /// places each.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn load_c(&mut self, pair: &Pair, e: &Exponents, f: &[Lanes], m: usize, q: usize, n: usize, derived: bool) {
        let (nb, nc, sets) = (ncart(pair.lb), ncum(pair.lb + 1), if derived { 4 } else { 1 });
        let t = Neighbours::get();
        self.fc.clear();
        self.fc.resize(self.j.len() * sets * n, W::default());
        for (&j, fc) in self.j.iter().zip(self.fc.chunks_exact_mut(sets * n)) {
            let (plain, first) = fc.split_at_mut(n);
            for &(b, c, t) in &pair.shift {
                plain[c] = W::splat(T::of(t)).fma(W::of(&f[(j * nb + b) * m..][..m], q), plain[c]);
            }
            if derived {
                for (d, first) in Derive::all(e.b[j], &e.ab).iter().zip(first.chunks_exact_mut(n)) {
                    d.apply(t, &plain[..nc], first);
                }
            }
        }
    }

    /// The first derivatives of F_aᵀ A F_b along A and B at every group of points, and to `g`, if any,
    /// A F_b and A F_a over the primitives of a and of b: of these the second is a part of the sums for the
    /// derivatives, and the first takes a contraction, but no integrals of its own.
    #[allow(clippy::too_many_arguments)]
    fn first(
        &mut self,
        class: &Class,
        pair: &Pair,
        e: &Exponents,
        x: [&[Lanes]; 3],
        f: [&[Lanes]; 2],
        out: &mut [[Lanes; 6]],
        mut g: Option<&mut Sides>,
    ) {
        let (la, lb, m) = (class.la, class.lb, x[0].len());
        let nb = ncart(lb);
        let (na, n, nc) = (ncart(la), ncum(lb + 2), ncum(lb + 1));
        let nd = if la > 0 { ncart(la - 1) } else { 0 };
        let (table, t) = (T::table(class.l), Neighbours::get());
        let (make, large) = level::<T>(class.l);
        let mut h = [W::<T>::default(); PLACES];
        for q in (0..m).step_by(WIDE) {
            self.load_a(f[0], na, m, q);
            self.load_c(pair, e, f[1], m, q, nc, false);
            // Per primitive of b: Σ_i H and Σ_i 2α H; per primitive of a: Σ_j Σ_c f_c [a′ + c], a′ in level la − 1.
            self.hb.clear();
            self.hb.resize(self.j.len() * 2 * n, W::default());
            self.ha.clear();
            self.ha.resize(self.i.len() * nd, W::default());
            self.ga.clear();
            self.ga.resize(if g.is_some() { self.i.len() * na } else { 0 }, W::default());
            for p in &self.prims {
                make(p, table, x, q, &mut self.v);
                contract(&class.at[2], &self.fa[p.i * na..][..na], &self.v, large, &mut h[..n]);
                let (h0, h1) = self.hb[p.j * 2 * n..][..2 * n].split_at_mut(n);
                add_scaled(&h[..n], W::splat(p.a2), h0, h1);
                if g.is_some() {
                    let fc = &self.fc[p.j * nc..][..nc];
                    contract_add(&class.at[2][..nc * na], fc, &self.v, large, &mut self.ga[p.i * na..][..na]);
                }
                if nd > 0 {
                    let fc = &self.fc[p.j * nc..][..nc];
                    contract_add(&class.at[1], fc, &self.v, large, &mut self.ha[p.i * nd..][..nd]);
                }
            }
            let mut sum = [W::<T>::default(); 6];
            for ((&j, fc), h) in self.j.iter().zip(self.fc.chunks_exact(nc)).zip(self.hb.chunks_exact(2 * n)) {
                let (h0, h1) = h.split_at(n);
                for d in Derive::all(e.b[j], &e.ab) {
                    for (c, f) in fc.iter().enumerate() {
                        sum[d.k] = f.fma(h1[t.plus(c, d.k)], sum[d.k]);
                        sum[3 + d.k] = f.fma(d.transposed(t, h0, c), sum[3 + d.k]);
                    }
                }
            }
            if nd > 0 {
                let mut down = [W::<T>::default(); 28];
                for (fa, w) in self.fa.chunks_exact(na).zip(self.ha.chunks_exact(nd)) {
                    for (k, sum) in sum[..3].iter_mut().enumerate() {
                        lower(t, fa, la, k, &mut down);
                        *sum = *sum - dot(&down[..nd], w);
                    }
                }
            }
            add_all(&sum, &mut out[q..]);
            let Some([ga, gb]) = g.as_deref_mut() else { continue };
            for (&i, x) in self.i.iter().zip(self.ga.chunks_exact(na)) {
                x.iter().enumerate().for_each(|(a, x)| x.add_to(&mut ga[(i * na + a) * m + q..(i * na + a + 1) * m]));
            }
            for (&j, h) in self.j.iter().zip(self.hb.chunks_exact(2 * n)) {
                let mut sums = [W::<T>::default(); 28];
                for &(b, c, t) in &pair.shift {
                    sums[b] = W::splat(T::of(t)).fma(h[c], sums[b]);
                }
                for (b, x) in sums[..nb].iter().enumerate() {
                    x.add_to(&mut gb[(j * nb + b) * m + q..(j * nb + b + 1) * m]);
                }
            }
        }
    }

    /// The second derivatives of F_aᵀ A F_b (see [`SECOND`]) at every group of points.
    fn second(
        &mut self,
        class: &Class,
        pair: &Pair,
        e: &Exponents,
        x: [&[Lanes]; 3],
        f: [&[Lanes]; 2],
        out: &mut [[Lanes; SECOND]],
    ) {
        let (la, lb, m) = (class.la, class.lb, x[0].len());
        // Terms of polynomials up to degree lb + 2, lb + 1 and lb.
        let (na, n, n1, nc) = (ncart(la), ncum(lb + 3), ncum(lb + 2), ncum(lb + 1));
        let (nd, ndd) = (if la > 0 { ncart(la - 1) } else { 0 }, if la > 1 { ncart(la - 2) } else { 0 });
        let (table, t) = (T::table(class.l), Neighbours::get());
        let (make, large) = level::<T>(class.l);
        let mut h = [W::<T>::default(); PLACES];
        // Per primitive of b: Σ_i (2α)^p H for p = 0, 1, 2; for each direction Σ_i (2α)^p of the lowered F,
        // p = 0, 1; and of the F lowered twice.
        let size = 3 * n + if nd > 0 { 6 * n1 } else { 0 } + if ndd > 0 { 6 * nc } else { 0 };
        for q in (0..m).step_by(WIDE) {
            self.load_a(f[0], na, m, q);
            self.load_c(pair, e, f[1], m, q, n1, true);
            self.down.clear();
            self.down.resize(self.i.len() * (3 * nd + 6 * ndd), W::default());
            if nd > 0 {
                for (fa, down) in self.fa.chunks_exact(na).zip(self.down.chunks_exact_mut(3 * nd + 6 * ndd)) {
                    let (one, two) = down.split_at_mut(3 * nd);
                    for (k, one) in one.chunks_exact_mut(nd).enumerate() {
                        lower(t, fa, la, k, one);
                    }
                    if ndd > 0 {
                        for (&(k, l), two) in BOTH.iter().zip(two.chunks_exact_mut(ndd)) {
                            lower(t, &one[k * nd..][..nd], la - 1, l, two);
                        }
                    }
                }
            }
            self.hb.clear();
            self.hb.resize(self.j.len() * size, W::default());
            for p in &self.prims {
                make(p, table, x, q, &mut self.v);
                contract(&class.at[2], &self.fa[p.i * na..][..na], &self.v, large, &mut h[..n]);
                let (h0, rest) = self.hb[p.j * size..][..size].split_at_mut(n);
                let (h1, rest) = rest.split_at_mut(n);
                let (h2, rest) = rest.split_at_mut(n);
                let a2 = W::splat(p.a2);
                add_scaled(&h[..n], a2, h0, h1);
                let a4 = a2 * a2;
                h.iter().zip(h2).for_each(|(h, h2)| *h2 = a4.fma(*h, *h2));
                if nd == 0 {
                    continue;
                }
                let (one, two) = rest.split_at_mut(6 * n1);
                let down = &self.down[p.i * (3 * nd + 6 * ndd)..][..3 * nd + 6 * ndd];
                for (f, one) in down[..3 * nd].chunks_exact(nd).zip(one.chunks_exact_mut(2 * n1)) {
                    contract(&class.at[1], f, &self.v, large, &mut h[..n1]);
                    let (d0, d1) = one.split_at_mut(n1);
                    add_scaled(&h[..n1], a2, d0, d1);
                }
                if ndd > 0 {
                    for (f, two) in down[3 * nd..].chunks_exact(ndd).zip(two.chunks_exact_mut(nc)) {
                        contract(&class.at[0], f, &self.v, large, &mut h[..nc]);
                        two.iter_mut().zip(&h).for_each(|(o, h)| *o = *o + *h);
                    }
                }
            }
            let mut sum = [W::<T>::default(); SECOND];
            for ((&j, fc), hj) in self.j.iter().zip(self.fc.chunks_exact(4 * n1)).zip(self.hb.chunks_exact(size)) {
                let (h0, h1, h2) = (&hj[..n], &hj[n..2 * n], &hj[2 * n..3 * n]);
                let one = |k: usize, p: usize| &hj[3 * n + (2 * k + p) * n1..][..n1];
                let ds = Derive::all(e.b[j], &e.ab);
                for (kl, &(k, l)) in BOTH.iter().enumerate() {
                    for (c, f) in fc[..nc].iter().enumerate() {
                        let mut s = h2[t.plus(t.plus(c, k), l)];
                        if nd > 0 {
                            s = s - one(k, 1)[t.plus(c, l)] - one(l, 1)[t.plus(c, k)];
                        }
                        if ndd > 0 {
                            s = s + hj[3 * n + 6 * n1 + kl * nc + c];
                        }
                        if k == l {
                            s = s - h1[c];
                        }
                        sum[kl] = f.fma(s, sum[kl]);
                    }
                }
                // Σ (D_l D_k f)_c H_c = Σ (D_k f)_c (D_lᵀ H)_c, on a polynomial of one degree less.
                for d in ds {
                    for (c, o) in h[..n1].iter_mut().enumerate() {
                        *o = d.transposed(t, h0, c);
                    }
                    for (kl, &(k, l)) in BOTH.iter().enumerate() {
                        if l == d.k {
                            sum[15 + kl] = sum[15 + kl] + dot(&fc[(1 + k) * n1..][..n1], &h);
                        }
                    }
                }
                for k in 0..3 {
                    for (c, o) in h[..n1].iter_mut().enumerate() {
                        *o = h1[t.plus(c, k)];
                        if nd > 0 {
                            *o = *o - one(k, 0)[c];
                        }
                    }
                    for l in 0..3 {
                        sum[6 + 3 * k + l] = sum[6 + 3 * k + l] + dot(&fc[(1 + l) * n1..][..n1], &h);
                    }
                }
            }
            add_all(&sum, &mut out[q..]);
        }
    }

    /// Adds to `out` (see [`MovedPair`]); where F of a shell is missing, G of the other is not made.
    fn moved(
        &mut self,
        class: &Class,
        pair: &Pair,
        e: &Exponents,
        x: [&[Lanes]; 3],
        f: [Option<&[Lanes]>; 2],
        out: &mut MovedPair,
    ) {
        let (la, lb, m) = (class.la, class.lb, x[0].len());
        let (na, nb, n, nc) = (ncart(la), ncart(lb), ncum(lb + 2), ncum(lb + 1));
        let (nd, nu) = (if la > 0 { ncart(la - 1) } else { 0 }, ncart(la + 1));
        let (table, t) = (T::table(class.l), Neighbours::get());
        let (make, large) = level::<T>(class.l);
        let [prims_a, prims_b] = [e.a.len(), e.b.len()];
        let mut h = [W::<T>::default(); PLACES];
        // Per primitive of a: three times G with D_k f, then the sums over f of levels la − 1 and la + 1.
        let sa = 3 * na + nd + nu;
        // Per primitive of b: Σ_i H, Σ_i 2α H, and of the lowered F for each direction.
        let sb = 2 * n + 3 * nc;
        let mut at_c = [[W::<T>::default(); 2]; PLACES];
        for q in (0..m).step_by(WIDE) {
            if let Some(fb) = f[1] {
                self.load_c(pair, e, fb, m, q, n, true);
                self.ha.clear();
                self.ha.resize(self.i.len() * sa, W::default());
            }
            if let Some(fa) = f[0] {
                self.load_a(fa, na, m, q);
                self.down.clear();
                self.down.resize(self.i.len() * 3 * nd, W::default());
                if nd > 0 {
                    for (fa, down) in self.fa.chunks_exact(na).zip(self.down.chunks_exact_mut(3 * nd)) {
                        down.chunks_exact_mut(nd).enumerate().for_each(|(k, d)| lower(t, fa, la, k, d));
                    }
                }
                self.hb.clear();
                self.hb.resize(self.j.len() * sb, W::default());
            }
            for p in &self.prims {
                make(p, table, x, q, &mut self.v);
                if f[1].is_some() {
                    let (moved, rest) = self.ha[p.i * sa..][..sa].split_at_mut(3 * na);
                    let (down, up) = rest.split_at_mut(nd);
                    let fc = &self.fc[p.j * 4 * n..][..4 * n];
                    for (k, moved) in moved.chunks_exact_mut(na).enumerate() {
                        contract_add(&class.at[2], &fc[(1 + k) * n..][..n], &self.v, large, moved);
                    }
                    if nd > 0 {
                        contract_add(&class.at[1], &fc[..nc], &self.v, large, down);
                    }
                    contract_add(&class.at[3], &fc[..nc], &self.v, large, up);
                }
                if f[0].is_some() {
                    contract(&class.at[2], &self.fa[p.i * na..][..na], &self.v, large, &mut h[..n]);
                    let (h0, rest) = self.hb[p.j * sb..][..sb].split_at_mut(n);
                    let (h1, low) = rest.split_at_mut(n);
                    add_scaled(&h[..n], W::splat(p.a2), h0, h1);
                    if nd > 0 {
                        for (f, low) in
                            self.down[p.i * 3 * nd..][..3 * nd].chunks_exact(nd).zip(low.chunks_exact_mut(nc))
                        {
                            contract(&class.at[1], f, &self.v, large, &mut h[..nc]);
                            low.iter_mut().zip(&h).for_each(|(o, h)| *o = *o + *h);
                        }
                    }
                }
            }
            if f[1].is_some() {
                for (&i, s) in self.i.iter().zip(self.ha.chunks_exact(sa)) {
                    let a2 = W::splat(T::of(2.0 * e.a[i]));
                    let (down, up) = s[3 * na..].split_at(nd);
                    for k in 0..3 {
                        for a in 0..na {
                            let at = ((k * prims_a + i) * na + a) * m + q;
                            s[k * na + a].add_to(&mut out.a[1][at..][..m - q]);
                            let g = ncum(la) + a;
                            let mut own = a2 * up[t.plus(g, k) - ncum(la + 1)];
                            let count = t.count[g % PLACES][k];
                            if count > 0 {
                                let d = down[t.minus[g % PLACES][k] as usize - ncum(la - 1)];
                                own = own - W::splat(T::of(count as f64)) * d;
                            }
                            own.add_to(&mut out.a[0][at..][..m - q]);
                        }
                    }
                }
            }
            if f[0].is_some() {
                for (&j, s) in self.j.iter().zip(self.hb.chunks_exact(sb)) {
                    let (h0, rest) = s.split_at(n);
                    let (h1, low) = rest.split_at(n);
                    for d in Derive::all(e.b[j], &e.ab) {
                        // By powers of x − A, then as components of b.
                        let mut both = [[W::<T>::default(); 28]; 2];
                        for (c, o) in at_c[..nc].iter_mut().enumerate() {
                            *o = [d.transposed(t, h0, c), h1[t.plus(c, d.k)] - low[d.k * nc + c]];
                        }
                        for &(b, c, w) in &pair.shift {
                            let w = W::splat(T::of(w));
                            (0..2).for_each(|i| both[i][b] = w.fma(at_c[c][i], both[i][b]));
                        }
                        for (both, out) in both.iter().zip(&mut out.b) {
                            for (b, v) in both[..nb].iter().enumerate() {
                                v.add_to(&mut out[((d.k * prims_b + j) * nb + b) * m + q..][..m - q]);
                            }
                        }
                    }
                }
            }
        }
    }
}

impl Pair {
    /// The primitive pairs worked on in double and in single precision for a cutoff (as in [`Pair::apply`]).
    pub fn precisions(&self, cutoff: f64) -> [std::ops::Range<usize>; 2] {
        let double = self.prims.partition_point(|p| p.bound >= SINGLE * cutoff);
        [0..double, double..self.prims.partition_point(|p| p.bound >= cutoff)]
    }

    /// Adds the first derivatives of F_aᵀ A F_b, along A and then along B, at every group of points `x`. `f`
    /// holds F over the primitives of a and of b. Adds to `g`, if any, G = A F over them.
    #[allow(clippy::too_many_arguments)]
    pub fn energy_first(
        &self,
        e: &Exponents,
        x: [&[Lanes]; 3],
        f: [&[Lanes]; 2],
        cutoff: f64,
        w: &mut FusedWork,
        out: &mut [[Lanes; 6]],
        mut g: Option<&mut Sides>,
    ) {
        let (class, [double, single]) = (Class::of(self.la, self.lb, 1), self.precisions(cutoff));
        if !double.is_empty() {
            w.double.setup(self, double, e);
            w.double.first(class, self, e, x, f, out, g.as_deref_mut());
        }
        if !single.is_empty() {
            w.single.setup(self, single, e);
            w.single.first(class, self, e, x, f, out, g);
        }
    }

    /// The same for the second derivatives (see [`SECOND`]).
    pub fn energy_second(
        &self,
        e: &Exponents,
        x: [&[Lanes]; 3],
        f: [&[Lanes]; 2],
        cutoff: f64,
        w: &mut FusedWork,
        out: &mut [[Lanes; SECOND]],
    ) {
        let (class, [double, single]) = (Class::of(self.la, self.lb, 2), self.precisions(cutoff));
        if !double.is_empty() {
            w.double.setup(self, double, e);
            w.double.second(class, self, e, x, f, out);
        }
        if !single.is_empty() {
            w.single.setup(self, single, e);
            w.single.second(class, self, e, x, f, out);
        }
    }

    /// G with a derivative on either shell, from F over the primitives of a and of b at `from` in `f` (or
    /// [`NOWHERE`]).
    #[allow(clippy::too_many_arguments)]
    pub fn moved(
        &self,
        e: &Exponents,
        x: [&[Lanes]; 3],
        f: &[Lanes],
        from: [usize; 2],
        cutoff: f64,
        w: &mut FusedWork,
        out: &mut MovedPair,
    ) {
        let m = x[0].len();
        let sizes = [e.a.len() * ncart(self.la), e.b.len() * ncart(self.lb)];
        for (o, n) in out.a.iter_mut().map(|o| (o, sizes[0])).chain(out.b.iter_mut().map(|o| (o, sizes[1]))) {
            o.clear();
            o.resize(3 * n * m, [0.0; LANES]);
        }
        let f = [0, 1].map(|s| (from[s] != NOWHERE).then(|| &f[from[s]..][..sizes[s] * m]));
        let (class, [double, single]) = (Class::of(self.la, self.lb, 1), self.precisions(cutoff));
        if !double.is_empty() {
            w.double.setup(self, double, e);
            w.double.moved(class, self, e, x, f, out);
        }
        if !single.is_empty() {
            w.single.setup(self, single, e);
            w.single.moved(class, self, e, x, f, out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::Basis;
    use super::super::potential::{Work, primitives};
    use super::*;
    use crate::input::Molecule;

    /// Two atoms with the pairs of all their shells, one coordinate moved.
    fn basis(name: &str, shift: Option<(usize, f64)>) -> Basis {
        let mut xyz = vec![[0.0, 0.1, 0.2], [0.9, 1.3, -0.6]];
        if let Some((x, h)) = shift {
            xyz[x / 3][x % 3] += h;
        }
        Basis::new(&Molecule::new(vec!["O".into(), "N".into()], xyz, 1, 1, name.into()).unwrap(), name).unwrap()
    }

    fn numbers(n: usize, seed: usize) -> Vec<Lanes> {
        (0..n).map(|i| std::array::from_fn(|k| ((i * 7 + k * 3 + seed * 11) as f64 * 0.61).sin())).collect()
    }

    /// Every derivative is that of finite differences, for all pairs of shells on two atoms, up to f functions.
    #[test]
    fn fused_derivatives_match_finite_differences() {
        let x: [[Lanes; 1]; 3] = std::array::from_fn(|k| [std::array::from_fn(|g| (g * (k + 2)) as f64 * 0.17 - 0.6)]);
        let x: [&[Lanes]; 3] = [&x[0], &x[1], &x[2]];
        for name in ["cc-pvtz", "cc-pvdz:cart"] {
            let b0 = basis(name, None);
            let on = |a: usize| (0..b0.shells.len()).filter(|&s| b0.shells[s].atom == a).collect::<Vec<_>>();
            let of = |b: &Basis, s: usize, o: usize, f: &[Vec<Lanes>; 2]| -> ([Vec<Lanes>; 2], Vec<[Lanes; 6]>) {
                let p = Pair::new(b, s, o);
                let mut w = Work::default();
                let all: Vec<Lanes> = f.concat();
                let mut g = vec![[0.0; LANES]; all.len()];
                let at = [0, f[0].len()];
                p.apply(x, &all, at, &mut g, at, 1e-30, &mut w);
                let mut first = vec![[[0.0; LANES]; 6]];
                let mut sides = [0, 1].map(|i| vec![[0.0; LANES]; f[i].len()]);
                let w = &mut FusedWork::default();
                p.energy_first(&Exponents::of(b, &p), x, [&f[0], &f[1]], 1e-30, w, &mut first, Some(&mut sides));
                for (a, b) in sides.iter().flatten().flatten().zip(g.iter().flatten()) {
                    assert!((a - b).abs() < 1e-10 * (1.0 + b.abs()), "{name} {s} {o} potential: {a} {b}");
                }
                let gb = g.split_off(at[1]);
                ([g, gb], first)
            };
            let mut checked = 0;
            for &s in &on(0) {
                for &o in &on(1) {
                    let p = Pair::new(&b0, s, o);
                    let e = Exponents::of(&b0, &p);
                    let f = [numbers(primitives(&b0.shells[p.a]), 1), numbers(primitives(&b0.shells[p.b]), 2)];
                    let mut w = FusedWork::default();
                    let first = of(&b0, s, o, &f).1;
                    let mut second = vec![[[0.0; LANES]; SECOND]];
                    p.energy_second(&e, x, [&f[0], &f[1]], 1e-30, &mut w, &mut second);
                    let mut moved = MovedPair::default();
                    p.moved(&e, x, &f.concat(), [0, f[0].len()], 1e-30, &mut w, &mut moved);
                    let h = 1e-3;
                    for y in 0..6 {
                        // Along A (0–2) and B (3–5).
                        let atom = b0.shells[if y < 3 { p.a } else { p.b }].atom;
                        let at = |h: f64| of(&basis(name, Some((3 * atom + y % 3, h))), s, o, &f);
                        let v = [at(h), at(-h), at(2.0 * h), at(-2.0 * h)];
                        let fd = |g: &dyn Fn(&([Vec<Lanes>; 2], Vec<[Lanes; 6]>)) -> f64| {
                            (8.0 * (g(&v[0]) - g(&v[1])) - (g(&v[2]) - g(&v[3]))) / (12.0 * h)
                        };
                        for k in 0..LANES {
                            let same = |what: &str, a: f64, b: f64| {
                                assert!((a - b).abs() < 1e-7 * (1.0 + b.abs()), "{name} {s} {o} {what} {y}: {a} {b}")
                            };
                            let energy = |v: &([Vec<Lanes>; 2], Vec<[Lanes; 6]>)| {
                                f[0].iter().zip(&v.0[0]).map(|(f, g)| f[k] * g[k]).sum()
                            };
                            same("first", first[0][y][k], fd(&energy));
                            for z in 0..6 {
                                let place =
                                    |k: usize, l: usize| BOTH.iter().position(|&b| b == (k.min(l), k.max(l))).unwrap();
                                let i = match (z < 3, y < 3) {
                                    (true, true) => place(z, y),
                                    (false, false) => 15 + place(z - 3, y - 3),
                                    (true, false) => 6 + 3 * z + y - 3,
                                    (false, true) => 6 + 3 * y + z - 3,
                                };
                                same("second", second[0][i][k], fd(&|v| v.1[0][z][k]));
                            }
                            for (side, own) in [(0, y < 3), (1, y >= 3)] {
                                let n = f[side].len();
                                let g = if side == 0 { &moved.a } else { &moved.b };
                                for i in 0..n {
                                    let a = g[if own { 0 } else { 1 }][y % 3 * n + i][k];
                                    same("moved", a, fd(&|v| v.0[side][i][k]));
                                }
                            }
                        }
                    }
                    checked += 1;
                }
            }
            assert!(checked >= 9, "{checked}");
        }
    }
}
