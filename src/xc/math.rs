//! The elementary functions of the kernels (`kernels_gen.rs`), at a group of points each.
//!
//! As vector instructions on x86-64 and ARM, like the arithmetic in `integrals/lanes.rs` and for the same reason, and
//! as plain loops elsewhere. The longer functions stand for themselves (`inline(never)`): in loops this short the
//! compiler finds the vector instructions for the work on exponents.

use crate::integrals::lanes::{LANES, V};

/// A value at each point of a group.
pub type Values = V<f64>;

/// The points where a condition holds: all bits set, or none.
#[derive(Clone, Copy)]
#[repr(align(32))]
pub struct Mask(pub [u64; LANES]);

#[inline(always)]
pub fn c(x: f64) -> Values {
    V::splat(x)
}

/// What any processor can do.
#[cfg(any(test, not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
mod plain {
    use super::*;

    #[inline(always)]
    pub fn inverse(x: Values) -> Values {
        V::from_fn(|k| 1.0 / x.0[k])
    }
    #[inline(always)]
    pub fn sqrt(x: Values) -> Values {
        V::from_fn(|k| x.0[k].sqrt())
    }
    #[inline(always)]
    pub fn less_product(a: Values, b: Values, c: Values) -> Values {
        V::from_fn(|k| (-b.0[k]).mul_add(c.0[k], a.0[k]))
    }
    #[inline(always)]
    pub fn less(a: Values, b: Values) -> Mask {
        Mask(std::array::from_fn(|k| if a.0[k] < b.0[k] { !0 } else { 0 }))
    }
    #[inline(always)]
    pub fn at_most(a: Values, b: Values) -> Mask {
        Mask(std::array::from_fn(|k| if a.0[k] <= b.0[k] { !0 } else { 0 }))
    }
    #[inline(always)]
    pub fn select(m: Mask, a: Values, b: Values) -> Values {
        V::from_fn(|k| if m.0[k] != 0 { a.0[k] } else { b.0[k] })
    }
}
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub use plain::*;

#[cfg(target_arch = "x86_64")]
pub use x86::*;
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;
    use std::mem::transmute;

    use super::*;

    /// Applies an operation to both halves.
    macro_rules! halves {
        (|$($x:ident),*| $op:expr) => {{
            // SAFETY: arrays and vectors of the same size, for any value; argo is built for processors with AVX2 and
            // FMA only (`.cargo/config.toml`).
            unsafe {
                $(let $x: [__m256d; 2] = transmute($x.0);)*
                transmute(std::array::from_fn::<__m256d, 2, _>(|k| {
                    $(let $x = $x[k];)*
                    $op
                }))
            }
        }};
    }

    /// 1/x.
    #[inline(always)]
    pub fn inverse(x: Values) -> Values {
        V(halves!(|x| _mm256_div_pd(_mm256_set1_pd(1.0), x)))
    }
    #[inline(always)]
    pub fn sqrt(x: Values) -> Values {
        V(halves!(|x| _mm256_sqrt_pd(x)))
    }
    /// a − b · c.
    #[inline(always)]
    pub fn less_product(a: Values, b: Values, c: Values) -> Values {
        V(halves!(|a, b, c| _mm256_fnmadd_pd(b, c, a)))
    }
    /// Where a < b.
    #[inline(always)]
    pub fn less(a: Values, b: Values) -> Mask {
        Mask(halves!(|a, b| _mm256_cmp_pd::<_CMP_LT_OQ>(a, b)))
    }
    /// Where a ≤ b.
    #[inline(always)]
    pub fn at_most(a: Values, b: Values) -> Mask {
        Mask(halves!(|a, b| _mm256_cmp_pd::<_CMP_LE_OQ>(a, b)))
    }
    /// a where the mask is set, else b.
    #[inline(always)]
    pub fn select(m: Mask, a: Values, b: Values) -> Values {
        V(halves!(|m, a, b| _mm256_blendv_pd(b, a, m)))
    }
}

#[cfg(target_arch = "aarch64")]
pub use arm::*;
#[cfg(target_arch = "aarch64")]
mod arm {
    use std::arch::aarch64::*;
    use std::mem::transmute;

    use super::*;

    /// Applies an operation to all quarters.
    macro_rules! quarters {
        (|$($x:ident),*| $op:expr) => {{
            // SAFETY: arrays and vectors of the same size, for any value; every aarch64 processor has them.
            unsafe {
                $(let $x: [float64x2_t; 4] = transmute($x.0);)*
                transmute(std::array::from_fn::<_, 4, _>(|k| {
                    $(let $x = $x[k];)*
                    $op
                }))
            }
        }};
    }

    /// 1/x.
    #[inline(always)]
    pub fn inverse(x: Values) -> Values {
        V(quarters!(|x| vdivq_f64(vdupq_n_f64(1.0), x)))
    }
    #[inline(always)]
    pub fn sqrt(x: Values) -> Values {
        V(quarters!(|x| vsqrtq_f64(x)))
    }
    /// a − b · c.
    #[inline(always)]
    pub fn less_product(a: Values, b: Values, c: Values) -> Values {
        V(quarters!(|a, b, c| vfmsq_f64(a, b, c)))
    }
    /// Where a < b.
    #[inline(always)]
    pub fn less(a: Values, b: Values) -> Mask {
        Mask(quarters!(|a, b| vcltq_f64(a, b)))
    }
    /// Where a ≤ b.
    #[inline(always)]
    pub fn at_most(a: Values, b: Values) -> Mask {
        Mask(quarters!(|a, b| vcleq_f64(a, b)))
    }
    /// a where the mask is set, else b.
    #[inline(always)]
    pub fn select(m: Mask, a: Values, b: Values) -> Values {
        V(quarters!(|m, a, b| vbslq_f64(vreinterpretq_u64_f64(m), a, b)))
    }
}

/// Σ aᵢ xⁱ.
#[inline(always)]
fn polynomial<const N: usize>(x: Values, a: [f64; N]) -> Values {
    let mut o = c(a[N - 1]);
    for &a in a[..N - 1].iter().rev() {
        o = o.fma(x, c(a));
    }
    o
}

/// x^(−1/3) for normal x > 0, within 2 units in the last place. No division: from a third of the exponent (4% off) two
/// steps of fourth order, by the series of (1 − h)^(−1/3) with h = 1 − x y³.
#[inline(never)]
pub fn inverse_cube_root(x: Values) -> Values {
    let mut y = V::from_fn(|k| {
        let third = ((x.0[k].to_bits() >> 32) * 0xAAAA_AAAB) >> 33;
        f64::from_bits((0x553E_E800_u64.wrapping_sub(third)) << 32)
    });
    for _ in 0..2 {
        let h = less_product(c(1.0), x * y, y * y);
        let s = polynomial(h, [1.0 / 3.0, 2.0 / 9.0, 14.0 / 81.0]);
        y = (y * h).fma(s, y);
    }
    y
}

const LN2_HIGH: f64 = 6.93147180369123816490e-01;
const LN2_LOW: f64 = 1.90821492927058770002e-10;

/// log(1 + x) for x > −1, accurate for small x too. 1 + x = 2ᵏ (1 + f) with √½ < 1 + f < √2, and log(1 + f) from
/// s = f/(2 + f), with the coefficients of FreeBSD's msun.
#[inline(never)]
pub fn log1p(x: Values) -> Values {
    let one = c(1.0);
    let u = one + x;
    // What the sum has lost.
    let part = u - one;
    let lost = (one - (u - part)) + (x - part);
    const SHIFT: u64 = 0x3ff0_0000_0000_0000 - 0x3fe6_a09e_0000_0000;
    let shifted: [u64; LANES] = std::array::from_fn(|k| u.0[k].to_bits().wrapping_add(SHIFT));
    // (An integer below 2⁵² as the last bits of 2⁵².)
    let k = V::from_fn(|k| f64::from_bits((shifted[k] >> 52) | 0x4330_0000_0000_0000)) - c(4503599627370496.0 + 1023.0);
    let f = V::from_fn(|k| f64::from_bits((shifted[k] & 0x000f_ffff_ffff_ffff) + 0x3fe6_a09e_0000_0000)) - one;
    // One division for f/(2 + f) and lost/u.
    let g = c(2.0) + f;
    let q = inverse(u * g);
    let s = f * u * q;
    let lost = lost * g * q;
    let z = s * s;
    let r = z * polynomial(
        z,
        [
            6.666666666666735130e-01,
            3.999999999940941908e-01,
            2.857142874366239149e-01,
            2.222219843214978396e-01,
            1.818357216161805012e-01,
            1.531383769920937332e-01,
            1.479819860511658591e-01,
        ],
    );
    let half = c(0.5) * f * f;
    let small = s.fma(half + r, k.fma(c(LN2_LOW), lost));
    k.fma(c(LN2_HIGH), f - (half - small))
}

/// eˣ − 1 for |x| < 700, accurate for small x too: x = k log 2 + r, and the Taylor series of eʳ − 1.
#[inline(never)]
pub fn expm1(x: Values) -> Values {
    // Adding 1.5 · 2⁵² leaves the nearest integer in the last bits.
    let shift = c(6755399441055744.0);
    let t = x.fma(c(std::f64::consts::LOG2_E), shift);
    let k = t - shift;
    let power = V::from_fn(|k| f64::from_bits(t.0[k].to_bits().wrapping_add(1023) << 52));
    let r = less_product(less_product(x, k, c(LN2_HIGH)), k, c(LN2_LOW));
    const TAYLOR: [f64; 12] = {
        let mut a = [0.5; 12];
        let mut i = 1;
        while i < 12 {
            a[i] = a[i - 1] / (i + 2) as f64;
            i += 1;
        }
        a
    };
    let p = (r * r).fma(polynomial(r, TAYLOR), r);
    power.fma(p, power - c(1.0))
}

/// atan(x) for x ≥ 0: brought below tan(π/8) by the angles π/4 and π/2, then the polynomial of FreeBSD's msun.
#[inline(never)]
pub fn atan(x: Values) -> Values {
    let one = c(1.0);
    let steep = less(c(2.414213562373095), x);
    let middle = less(c(0.4142135623730951), x);
    let above = select(steep, c(-1.0), select(middle, x - one, x));
    let below = select(steep, x, select(middle, x + one, one));
    let angle = select(steep, c(1.5707963267948966), select(middle, c(0.7853981633974483), c(0.0)));
    let rest = select(steep, c(6.123233995736766e-17), select(middle, c(3.061616997868383e-17), c(0.0)));
    let t = above * inverse(below);
    let z = t * t;
    let s = z * polynomial(
        z,
        [
            3.33333333333329318027e-01,
            -1.99999999998764832476e-01,
            1.42857142725034663711e-01,
            -1.11111104054623557880e-01,
            9.09088713343650656196e-02,
            -7.69187620504482999495e-02,
            6.66107313738753120669e-02,
            -5.83357013379057348645e-02,
            4.97687799461593236017e-02,
            -3.65315727442169155270e-02,
            1.62858201153657823623e-02,
        ],
    );
    angle + (t - (t * s - rest))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The largest relative error of `f` against `exact` over 80 000 arguments, in units of 2⁻⁵³.
    fn worst(f: fn(Values) -> Values, exact: fn(f64) -> f64, argument: fn(f64) -> f64) -> f64 {
        let mut worst = 0.0f64;
        for i in 0..10_000 {
            let x = V::from_fn(|k| argument((8 * i + k) as f64 / 80_000.0));
            let y = f(x);
            for k in 0..LANES {
                let e = exact(x.0[k]);
                worst = worst.max(((y.0[k] - e) / if e == 0.0 { 1.0 } else { e }).abs());
            }
        }
        worst / f64::EPSILON * 2.0
    }

    #[test]
    fn functions_are_accurate_to_the_last_bits() {
        let errors = [
            ("inverse cube root", worst(inverse_cube_root, |x| 1.0 / x.cbrt(), |t| 10f64.powf(60.0 * t - 30.0)), 8.0),
            ("log1p, large", worst(log1p, f64::ln_1p, |t| 10f64.powf(30.0 * t - 10.0)), 6.0),
            ("log1p, small", worst(log1p, f64::ln_1p, |t| 10f64.powf(-30.0 * t)), 6.0),
            ("log1p, negative", worst(log1p, f64::ln_1p, |t| -10f64.powf(-20.0 * t - 1e-6)), 6.0),
            ("expm1, positive", worst(expm1, f64::exp_m1, |t| 10f64.powf(22.0 * t - 20.0)), 6.0),
            ("expm1, negative", worst(expm1, f64::exp_m1, |t| -10f64.powf(22.0 * t - 20.0)), 6.0),
            ("atan", worst(atan, f64::atan, |t| 10f64.powf(30.0 * t - 15.0)), 6.0),
            ("atan, middle", worst(atan, f64::atan, |t| 6.0 * t), 6.0),
        ];
        for (name, error, limit) in errors {
            assert!(error < limit, "{name}: {error}");
        }
        assert_eq!(log1p(c(0.0)).0[0], 0.0);
        assert_eq!(expm1(c(0.0)).0[0], 0.0);
        assert_eq!(atan(c(0.0)).0[0], 0.0);
    }

    #[test]
    fn vector_instructions_do_what_plain_loops_do() {
        let a = V([0.1, 2.0, -3.0, 4e10, 5.0, 1e-300, 7.0, 0.0]);
        let b = V([0.2, 1.0, -3.0, 4e-10, 6.0, 2e-300, -7.0, 0.0]);
        let s = V(a.0.map(f64::abs));
        assert_eq!(inverse(b).0, plain::inverse(b).0);
        assert_eq!(sqrt(s).0, plain::sqrt(s).0);
        assert_eq!(less_product(a, b, s).0, plain::less_product(a, b, s).0);
        assert_eq!(less(a, b).0, plain::less(a, b).0);
        assert_eq!(at_most(a, b).0, plain::at_most(a, b).0);
        assert_eq!(select(less(a, b), a, b).0, plain::select(less(a, b), a, b).0);
    }
}
