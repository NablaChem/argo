//! Values at a group of points in single or double precision, and the Boys function of them: the
//! arithmetic of the potential integrals (`potential.rs`).

use std::ops::{Add, AddAssign, Mul, Sub};
use std::sync::OnceLock;

use super::boys::series;

/// Points handled together.
pub const LANES: usize = 8;

/// One double-precision value at each of [`LANES`] points, as the callers store them.
pub type Lanes = [f64; LANES];

/// A row of the Boys table for one highest order n: e^{−T₀}, then F_{n+k}(T₀)/k!.
pub type Row<T> = [T; 8];

/// Highest order the table serves.
pub const NMAX: usize = 12;

/// Rows per unit of T, a power of two: T₀ and T₀ − T are exact.
const PER_UNIT: usize = 8;

/// f32 or f64.
pub trait Real:
    Copy + Default + PartialOrd + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Send + Sync + 'static
{
    /// From here on e^{−T} is left out: below the last bits of F_0.
    const T_LARGE: usize;
    /// Terms of the Taylor expansions over at most 1/16: relative error below 16^−TERMS/TERMS!.
    const TERMS: usize;
    fn of(x: f64) -> Self;
    /// i / 2ᵏ with 2ᵏ = [`PER_UNIT`].
    fn table_point(i: i32) -> Self;
    fn f64(self) -> f64;
    fn fma(self, b: Self, c: Self) -> Self;
    fn sqrt(self) -> Self;
    fn inverse(self) -> Self;
    /// Truncated, for 0 ≤ x < 2³¹ only.
    ///
    /// # Safety
    /// x is a number within that range.
    unsafe fn int(self) -> i32;
    /// Table rows for highest order `n`, one per 1/[`PER_UNIT`] up to T_LARGE.
    fn table(n: usize) -> &'static [Row<Self>];
}

macro_rules! real {
    ($t:ident, $large:literal, $terms:literal) => {
        impl Real for $t {
            const T_LARGE: usize = $large;
            const TERMS: usize = $terms;
            #[inline(always)]
            fn of(x: f64) -> $t {
                x as $t
            }
            #[inline(always)]
            fn table_point(i: i32) -> $t {
                i as $t * (1.0 / PER_UNIT as $t)
            }
            #[inline(always)]
            fn f64(self) -> f64 {
                self as f64
            }
            #[inline(always)]
            fn fma(self, b: $t, c: $t) -> $t {
                self.mul_add(b, c)
            }
            #[inline(always)]
            fn sqrt(self) -> $t {
                $t::sqrt(self)
            }
            #[inline(always)]
            fn inverse(self) -> $t {
                1.0 / self
            }
            #[inline(always)]
            unsafe fn int(self) -> i32 {
                // SAFETY: the caller's.
                unsafe { self.to_int_unchecked() }
            }
            fn table(n: usize) -> &'static [Row<$t>] {
                static T: [OnceLock<Vec<Row<$t>>>; NMAX + 1] = [const { OnceLock::new() }; NMAX + 1];
                T[n].get_or_init(|| rows(n))
            }
        }
    };
}
real!(f32, 20, 4);
real!(f64, 36, 7);

fn rows<T: Real>(n: usize) -> Vec<Row<T>> {
    let mut f = [0.0; NMAX + 8];
    (0..=T::T_LARGE * PER_UNIT)
        .map(|i| {
            let t = i as f64 / PER_UNIT as f64;
            series(n + 7, t, &mut f);
            let mut factorial = 1.0;
            std::array::from_fn(|j| {
                if j == 0 {
                    return T::of((-t).exp());
                }
                factorial *= (j - 1).max(1) as f64;
                T::of(f[n + j - 1] / factorial)
            })
        })
        .collect()
}

/// One value at each of [`LANES`] points. Everything works on copies, which the compiler keeps in
/// vector registers.
#[derive(Clone, Copy, Default)]
#[repr(align(32))]
pub struct V<T>(pub [T; LANES]);

impl<T: Real> V<T> {
    #[inline(always)]
    pub fn from_fn(mut f: impl FnMut(usize) -> T) -> V<T> {
        let mut o = [T::default(); LANES];
        for (k, o) in o.iter_mut().enumerate() {
            *o = f(k);
        }
        V(o)
    }

    #[inline(always)]
    pub fn splat(x: T) -> V<T> {
        V([x; LANES])
    }

    #[inline(always)]
    pub fn of(x: &Lanes) -> V<T> {
        let x = *x;
        V::from_fn(|k| T::of(x[k]))
    }

    /// self · b + c.
    #[inline(always)]
    pub fn fma(self, b: V<T>, c: V<T>) -> V<T> {
        V::from_fn(|k| self.0[k].fma(b.0[k], c.0[k]))
    }

    #[inline(always)]
    pub fn add_to(self, o: &mut Lanes) {
        for k in 0..LANES {
            o[k] += self.0[k].f64();
        }
    }
}

macro_rules! op {
    ($op:ident, $f:ident, $s:tt) => {
        impl<T: Real> $op for V<T> {
            type Output = V<T>;
            #[inline(always)]
            fn $f(self, b: V<T>) -> V<T> {
                V::from_fn(|k| self.0[k] $s b.0[k])
            }
        }
    };
}
op!(Add, add, +);
op!(Sub, sub, -);
op!(Mul, mul, *);

impl<T: Real> AddAssign for V<T> {
    #[inline(always)]
    fn add_assign(&mut self, b: V<T>) {
        *self = *self + b;
    }
}

/// `out[n]` = `scale` · F_n(t) for n ≤ nmax; `table` is that of nmax.
#[inline(always)]
pub fn boys<T: Real>(nmax: usize, table: &[Row<T>], t: V<T>, scale: T, out: &mut [V<T>]) {
    let out = &mut out[..=nmax];
    let table = &table[..T::T_LARGE * PER_UNIT + 1];
    let large = T::of(T::T_LARGE as f64);
    let (mut below, mut above) = (false, false);
    for k in 0..LANES {
        below |= t.0[k] < large;
        above |= t.0[k] >= large;
    }
    if below {
        // T₀ the nearest table point: F_nmax from its Taylor expansion, then downward recursion
        // F_n = (2T F_{n+1} + e^{−T}) / (2n + 1). Points beyond the table stay at its end.
        let t = V::from_fn(|k| if t.0[k] < large { t.0[k] } else { large });
        // SAFETY: 0 ≤ t ≤ T_LARGE (a NaN became T_LARGE).
        let i: [i32; LANES] =
            std::array::from_fn(|k| unsafe { (t.0[k].fma(T::of(PER_UNIT as f64), T::of(0.5))).int() });
        let d = V::from_fn(|k| T::table_point(i[k]) - t.0[k]);
        // For the compiler only: every row is inside the table.
        let i = i.map(|i| i.clamp(0, (T::T_LARGE * PER_UNIT) as i32));
        let mut c = [V([T::default(); LANES]); 8];
        for k in 0..LANES {
            let row = &table[i[k] as usize];
            for j in 0..=T::TERMS {
                c[j].0[k] = row[j];
            }
        }
        let mut f = c[T::TERMS];
        for j in (1..T::TERMS).rev() {
            f = f.fma(d, c[j]);
        }
        let s = V::splat(scale);
        out[nmax] = f * s;
        if nmax > 0 {
            let mut e = V::splat(T::of(1.0));
            for j in (1..T::TERMS).rev() {
                e = e.fma(d * V::splat(T::of(1.0 / j as f64)), V::splat(T::of(1.0)));
            }
            let e = e * c[0] * s;
            let t2 = t + t;
            for n in (0..nmax).rev() {
                out[n] = t2.fma(out[n + 1], e) * V::splat(T::of(1.0 / (2 * n + 1) as f64));
            }
        }
    }
    if above {
        // F_0 = ½ √(π/T), upward recursion without e^{−T}.
        let h = V::from_fn(|k| T::of(0.5) * t.0[k].inverse());
        let s = T::of(0.5) * scale;
        let mut f = V::from_fn(|k| s * (T::of(std::f64::consts::TAU) * h.0[k]).sqrt());
        for n in 0..=nmax {
            if n > 0 {
                f = f * h * V::splat(T::of((2 * n - 1) as f64));
            }
            let o = out[n];
            out[n] = V::from_fn(|k| if t.0[k] < large { o.0[k] } else { f.0[k] });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check<T: Real>(tolerance: f64) {
        for start in 0..60 {
            // All below, above and across the table's end.
            let t: [f64; LANES] = std::array::from_fn(|k| 0.7 * start as f64 + 0.31 * k as f64);
            for nmax in [0, 3, 8, NMAX] {
                let mut all = [V::<T>::default(); NMAX + 1];
                boys(nmax, T::table(nmax), V::of(&t), T::of(2.0), &mut all);
                let mut one = [0.0; NMAX + 1];
                for (k, &t) in t.iter().enumerate() {
                    series(nmax, t, &mut one);
                    for n in 0..=nmax {
                        let e = (all[n].0[k].f64() - 2.0 * one[n]).abs();
                        assert!(e < tolerance * one[0], "F_{n}({t}) to {nmax}: error {e:e} of {:e}", one[n]);
                    }
                }
            }
        }
    }

    #[test]
    fn boys_function_at_points_equals_the_series() {
        check::<f64>(3e-12);
        check::<f32>(2e-6);
    }
}
