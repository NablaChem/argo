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

use std::f64::consts::PI;

use std::sync::OnceLock;

use super::boys::{LANES, boys_lanes};
pub use super::boys::Lanes;
use super::recur::{NONE, PAIR_CUTOFF, index, ncart, ncum, sph_rows, tables};
use super::{Basis, Shell};

struct Prim {
    /// Primitives of a and b.
    i: usize,
    j: usize,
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
    /// Primitives of b.
    nb: usize,
    prims: Vec<Prim>,
    /// (x − B)^b = Σ_c t (x − A)^c: (b within its level, c, t).
    shift: Vec<(usize, usize, f64)>,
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
                let [mean, all] = spherical(sa.l, sb.l, da, db, p);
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
        Pair {
            a,
            b,
            la: sa.l,
            lb: sb.l,
            nb: sb.nprim(),
            prims,
            shift: shift(sb.l, ab),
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

/// A step of the vertical recurrence: [e+1_i]^(n) from [e]^(n), [e]^(n+1) at `from` and
/// `count`/(2p) times [e−1_i] at `low`, for n < `orders`.
struct Step {
    to: usize,
    from: usize,
    low: usize,
    count: f64,
    axis: usize,
    orders: usize,
}

/// The recurrence up to level L: its steps, and where [e]^(0) is. [e]^(n) for n ≤ L − |e| are next
/// to each other.
struct Recurrence {
    steps: Vec<Step>,
    at: Vec<usize>,
    size: usize,
}

/// Highest la + lb.
const L_PAIR: usize = 12;

fn recurrence(l: usize) -> &'static Recurrence {
    static R: OnceLock<Vec<Recurrence>> = OnceLock::new();
    &R.get_or_init(|| {
        let t = tables();
        (0..=L_PAIR)
            .map(|l| {
                let (mut at, mut size) = (Vec::new(), 0);
                for e in 0..ncum(l + 1) {
                    at.push(size);
                    size += l + 1 - t.level[e] as usize;
                }
                let steps = (1..ncum(l + 1))
                    .map(|e| {
                        let axis = t.dir[e] as usize;
                        Step {
                            to: at[e],
                            from: at[t.m1[e] as usize],
                            low: if t.m2[e] == NONE { 0 } else { at[t.m2[e] as usize] },
                            count: (t.comp[e][axis] - 1) as f64,
                            axis,
                            orders: l + 1 - t.level[e] as usize,
                        }
                    })
                    .collect();
                Recurrence { steps, at, size }
            })
            .collect()
    })[l]
}

/// Scratch space of [`Pair::apply`].
#[derive(Default)]
pub struct Work {
    v: Vec<Lanes>,
    /// F_b shifted to A and G over (x − A)^c, [primitive of b][c].
    fc: Vec<Lanes>,
    gc: Vec<Lanes>,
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
        [fa, fb]: [usize; 2],
        g: &mut [Lanes],
        [ga, gb]: [usize; 2],
        cutoff: f64,
        w: &mut Work,
    ) {
        let m = x[0].len();
        let r = recurrence(self.la + self.lb);
        let (na, nb, nc) = (ncart(self.la), ncart(self.lb), ncum(self.lb + 1));
        // [a + c] for a in its level and every c up to level lb.
        let sums = sums(self.la, self.lb);
        let forward = fb != NOWHERE;
        let backward = fa != NOWHERE && self.a != self.b;
        w.v.resize(w.v.len().max(r.size), [0.0; LANES]);
        let v = &mut w.v[..r.size];
        for q in 0..m {
            w.fc.clear();
            w.fc.resize(self.nb * nc, [0.0; LANES]);
            w.gc.clear();
            w.gc.resize(self.nb * nc, [0.0; LANES]);
            if forward {
                for j in 0..self.nb {
                    for &(b, c, t) in &self.shift {
                        add(&mut w.fc[j * nc + c], t, &f[fb + (j * nb + b) * m + q]);
                    }
                }
            }
            for prim in &self.prims {
                if prim.bound < cutoff {
                    continue;
                }
                prim.integrals(r, self.la + self.lb, [&x[0][q], &x[1][q], &x[2][q]], v);
                let fc: &[Lanes] = &w.fc[prim.j * nc..][..nc];
                let gc = &mut w.gc[prim.j * nc..][..nc];
                for (a, sums) in sums.chunks_exact(nc).enumerate() {
                    if forward {
                        let mut s = [0.0; LANES];
                        for (&e, fc) in sums.iter().zip(fc) {
                            fma(&mut s, &v[r.at[e as usize]], fc);
                        }
                        let g = &mut g[ga + (prim.i * na + a) * m + q];
                        for k in 0..LANES {
                            g[k] += s[k];
                        }
                    }
                    if backward {
                        let fa = &f[fa + (prim.i * na + a) * m + q];
                        for (&e, gc) in sums.iter().zip(gc.iter_mut()) {
                            fma(gc, &v[r.at[e as usize]], fa);
                        }
                    }
                }
            }
            if backward {
                for j in 0..self.nb {
                    for &(b, c, t) in &self.shift {
                        add(&mut g[gb + (j * nb + b) * m + q], t, &w.gc[j * nc + c]);
                    }
                }
            }
        }
    }
}

/// Global indices of a + c, [a in level la][c up to level lb].
fn sums(la: usize, lb: usize) -> &'static [u32] {
    static S: OnceLock<Vec<Vec<u32>>> = OnceLock::new();
    const N: usize = L_PAIR / 2 + 1;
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
fn fma(s: &mut Lanes, a: &Lanes, b: &Lanes) {
    let (mut o, a, b) = (*s, *a, *b);
    for k in 0..LANES {
        o[k] = a[k].mul_add(b[k], o[k]);
    }
    *s = o;
}

#[inline(always)]
fn add(s: &mut Lanes, t: f64, a: &Lanes) {
    for k in 0..LANES {
        s[k] = t.mul_add(a[k], s[k]);
    }
}

impl Prim {
    /// [e]^(0) = ∫ (x − A)^e exp(−p (x − P)²) / |r − x| for all |e| ≤ l, in `v` (see
    /// [`Recurrence`]).
    #[inline]
    fn integrals(&self, r: &Recurrence, l: usize, x: [&Lanes; 3], v: &mut [Lanes]) {
        let mut d = [[0.0; LANES]; 3];
        let mut t = [0.0; LANES];
        for i in 0..3 {
            for k in 0..LANES {
                d[i][k] = self.center[i] - x[i][k];
                t[k] += self.p * d[i][k] * d[i][k];
            }
        }
        boys_lanes(l, &t, v);
        for v in &mut v[..=l] {
            for v in v {
                *v *= self.k;
            }
        }
        // [e+1_i]^(n) = PA_i [e]^(n) − PC_i [e]^(n+1) + e_i/(2p) ([e−1_i]^(n) − [e−1_i]^(n+1)).
        // Values go through local copies: with references the compiler stays scalar.
        let cp = d.map(|d| d.map(|x| -x));
        for s in &r.steps {
            let (done, rest) = v.split_at_mut(s.to);
            let out = &mut rest[..s.orders];
            let from = &done[s.from..][..s.orders + 1];
            let (pa, cp) = (self.pa[s.axis], cp[s.axis]);
            if s.count == 0.0 {
                for (o, w) in out.iter_mut().zip(from.windows(2)) {
                    *o = step(pa, w[0], cp, w[1]);
                }
            } else {
                let low = &done[s.low..][..s.orders + 1];
                let c = s.count * 0.5 / self.p;
                for ((o, w), l) in out.iter_mut().zip(from.windows(2)).zip(low.windows(2)) {
                    let (x, l0, l1) = (step(pa, w[0], cp, w[1]), l[0], l[1]);
                    let mut y = [0.0; LANES];
                    for k in 0..LANES {
                        y[k] = c.mul_add(l0[k] - l1[k], x[k]);
                    }
                    *o = y;
                }
            }
        }
    }
}

/// a x + b y.
#[inline(always)]
fn step(a: f64, x: Lanes, b: Lanes, y: Lanes) -> Lanes {
    let mut o = [0.0; LANES];
    for k in 0..LANES {
        o[k] = b[k].mul_add(y[k], a * x[k]);
    }
    o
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
    let rows = pure.then(|| sph_rows(l).iter().enumerate().flat_map(|(s, row)| row.iter().map(move |&(c, w)| (s, c, w))));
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
            let x: [[Lanes; 1]; 3] = std::array::from_fn(|k| [std::array::from_fn(|g| xyz[if g < 3 { g } else { 0 }][k])]);
            let single = |r: &[f64; 3]| Batch { x: r.map(|c| vec![c]), w: vec![1.0], lo: *r, hi: *r };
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
                            let (f_at, g_at) = if from == p.b { ([NOWHERE, 0], [0, NOWHERE]) } else { ([0, NOWHERE], [NOWHERE, 0]) };
                            if a == b && from == p.a && f_at[0] == 0 {
                                continue;
                            }
                            p.apply([&x[0], &x[1], &x[2]], &fp, f_at, &mut gp, g_at, 0.0, &mut w);
                            let mut g = vec![[0.0; LANES]; st.nfunc()];
                            from_primitives(st, &gp, 1, &mut g);
                            for (i, g) in g.iter().enumerate() {
                                for (g, r) in g.iter().zip(&xyz) {
                                    // Spherical combinations of Cartesian ones: up to twice the bound.
                                    assert!(g.abs() <= 2.0 * p.bound_at(&single(r)), "{g} > {}", p.bound_at(&single(r)));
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

    /// Measurement, not a test: time per point for each class of shell pairs.
    #[test]
    #[ignore]
    fn potential_times() {
        let xyz = vec![[0.0, 0.0, 0.0], [0.0, 0.0, 2.6]];
        let mol = Molecule::new(vec!["C".into(), "C".into()], xyz, 0, 1, "cc-pvtz".into()).unwrap();
        let basis = Basis::new(&mol, "cc-pvtz").unwrap();
        const M: usize = 16;
        let x: [Vec<Lanes>; 3] =
            std::array::from_fn(|i| (0..M).map(|q| std::array::from_fn(|k| 1.0 + 0.01 * ((q * LANES + k) * (i + 1)) as f64)).collect());
        let points = (M * LANES) as f64;
        for (nmax, t0) in [(0, 1.0), (2, 1.0), (6, 1.0), (0, 50.0), (6, 50.0)] {
            let t: Lanes = std::array::from_fn(|k| t0 + 0.1 * k as f64);
            let mut f = [[0.0; LANES]; 7];
            let start = std::time::Instant::now();
            for _ in 0..1_000_000 {
                boys_lanes(nmax, std::hint::black_box(&t), &mut f);
                std::hint::black_box(&f);
            }
            println!("Boys to order {nmax} at {t0}: {:.2} ns primitives per point", start.elapsed().as_secs_f64() * 1e3 / LANES as f64);
        }
        let mut w = Work::default();
        let half = basis.shells.len() / 2;
        for a in 0..half {
            for b in half..=half + a {
                let p = Pair::new(&basis, a, b);
                let f = vec![[0.5; LANES]; 1000 * M];
                let mut g = vec![[0.0; LANES]; 1000 * M];
                let reps = 500;
                let start = std::time::Instant::now();
                for _ in 0..reps {
                    p.apply([&x[0], &x[1], &x[2]], &f, [0, 500 * M], &mut g, [0, 500 * M], 0.0, &mut w);
                }
                let ns = start.elapsed().as_secs_f64() * 1e9 / (reps as f64 * points);
                let pairs = basis.shells[p.a].nfunc() * basis.shells[p.b].nfunc();
                println!("({} {}) {} primitives: {ns:.1} ns per point, {:.2} per primitive, {:.2} per function pair",
                    p.la, p.lb, p.prims.len(), ns / p.prims.len() as f64, ns / pairs as f64);
            }
        }
    }
}
