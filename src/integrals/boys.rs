//! Boys function F_n(T) = ∫₀¹ t²ⁿ exp(−T t²) dt.
//!
//! T < 36: F_nmax from an eight-term Taylor expansion around the nearest point of a 0.1-spaced
//! table (truncation error below 10⁻¹⁵ relative), then downward recursion (stable).
//! T ≥ 36: F_0 from its asymptotic form (erf(√T) = 1 to machine precision) and upward
//! recursion; absolute errors shrink along it while 2n + 1 < 2T. Where e^{−T} is below the last
//! bit of every recursion step it is left out.
//! The table itself is filled from the series, which is also the fallback for very high n.

use std::sync::OnceLock;

const T_LARGE: f64 = 36.0;
const STEP: f64 = 0.1;
const NPOINT: usize = 361;
const TAYLOR: usize = 8;
/// Orders the table serves directly.
pub const NMAX: usize = 24;
const NCOL: usize = NMAX + TAYLOR;

const NO_EXP: usize = 16;

/// Per order n: the T (≥ T_LARGE) from which e^{−T} < 2⁻⁵⁴ · 2T F_n(T) in the upward recursion
/// (F_n from its asymptotic form), so the exponential can be left out.
fn no_exp_from() -> &'static [f64; NO_EXP] {
    static T: OnceLock<[f64; NO_EXP]> = OnceLock::new();
    T.get_or_init(|| {
        std::array::from_fn(|n| {
            let ln_f = |t: f64| {
                let dfact: f64 = (1..=n).map(|k| ((2 * k - 1) as f64).ln()).sum();
                dfact - n as f64 * (2.0 * t).ln() + (0.5 * (std::f64::consts::PI / t).sqrt()).ln()
            };
            let mut t = T_LARGE;
            while -t >= -54.0 * std::f64::consts::LN_2 + (2.0 * t).ln() + ln_f(t) {
                t += 0.5;
            }
            t
        })
    })
}

fn table() -> &'static [f64] {
    static T: OnceLock<Vec<f64>> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = vec![0.0; NPOINT * NCOL];
        for i in 0..NPOINT {
            series(NCOL - 1, i as f64 * STEP, &mut t[i * NCOL..(i + 1) * NCOL]);
        }
        t
    })
}

/// Fill `out[0..=nmax]` with F_0(T) … F_nmax(T).
#[inline]
pub fn boys(nmax: usize, t: f64, out: &mut [f64]) {
    debug_assert!(out.len() > nmax && t >= 0.0);
    if t >= T_LARGE {
        out[0] = 0.5 * (std::f64::consts::PI / t).sqrt();
        if nmax > 0 {
            // e^{−T} only matters while it reaches the last bit of 2T F_nmax.
            let e = if nmax < NO_EXP && t >= no_exp_from()[nmax] { 0.0 } else { (-t).exp() };
            let h = 0.5 / t;
            for n in 0..nmax {
                out[n + 1] = h * ((2 * n + 1) as f64 * out[n] - e);
            }
        }
        return;
    }
    if nmax > NMAX {
        series(nmax, t, out);
        return;
    }
    let i = (t * (1.0 / STEP) + 0.5) as usize;
    let d = i as f64 * STEP - t;
    let row = &table()[i * NCOL + nmax..][..TAYLOR];
    // Σ_k F_{n+k}(T₀) (T₀ − T)^k / k!, Horner.
    let mut f = row[TAYLOR - 1];
    for k in (0..TAYLOR - 1).rev() {
        f = row[k] + f * d * (1.0 / (k + 1) as f64);
    }
    out[nmax] = f;
    if nmax > 0 {
        let e = (-t).exp();
        let t2 = 2.0 * t;
        for n in (0..nmax).rev() {
            out[n] = (t2 * out[n + 1] + e) * (1.0 / (2 * n + 1) as f64);
        }
    }
}

/// Points the vectorized integral code handles together.
pub const LANES: usize = 8;

/// One value at each of [`LANES`] points.
pub type Lanes = [f64; LANES];

/// Taylor terms of [`boys_lanes`]: relative error below 0.05⁶/6! = 2·10⁻¹¹.
const TERMS: usize = 6;

/// `out[n]` = F_n(t) for n ≤ nmax at [`LANES`] points, to about 2·10⁻¹¹. Written so that the
/// compiler vectorizes over the points.
#[inline]
pub fn boys_lanes(nmax: usize, t: &Lanes, out: &mut [Lanes]) {
    static EXP: OnceLock<Vec<f64>> = OnceLock::new();
    let out = &mut out[..=nmax];
    let (mut least, mut most) = (f64::INFINITY, 0.0);
    for &t in t {
        least = if t < least { t } else { least };
        most = if t > most { t } else { most };
    }
    if least >= T_LARGE {
        // e^{−T} < 3·10⁻¹⁶ is left out of the upward recursion.
        let mut h = [0.0; LANES];
        for k in 0..LANES {
            h[k] = 0.5 / t[k];
            out[0][k] = 0.5 * (std::f64::consts::TAU * h[k]).sqrt();
        }
        for j in 0..nmax {
            let c = (2 * j + 1) as f64;
            for k in 0..LANES {
                out[j + 1][k] = h[k] * c * out[j][k];
            }
        }
    } else if most < T_LARGE {
        assert!(nmax <= NMAX);
        let table = table();
        let (mut d, mut i) = ([0.0; LANES], [0i32; LANES]);
        for k in 0..LANES {
            // SAFETY: 0 ≤ t < 36 (a NaN fails both comparisons above and reaches the last branch).
            i[k] = unsafe { (t[k] * (1.0 / STEP) + 0.5).to_int_unchecked::<i32>() };
            d[k] = i[k] as f64 * STEP - t[k];
        }
        let mut c = [[0.0; LANES]; TERMS];
        for k in 0..LANES {
            let row: &[f64; TERMS] = table[i[k] as usize * NCOL + nmax..].first_chunk().expect("inside the table");
            for j in 0..TERMS {
                c[j][k] = row[j];
            }
        }
        const R: [f64; TERMS] = [1.0, 1.0 / 2.0, 1.0 / 3.0, 1.0 / 4.0, 1.0 / 5.0, 1.0 / 6.0];
        let mut p = c[TERMS - 1];
        for j in (0..TERMS - 1).rev() {
            for k in 0..LANES {
                p[k] = p[k].mul_add(d[k] * R[j], c[j][k]);
            }
        }
        out[nmax] = p;
        if nmax > 0 {
            let exp = EXP.get_or_init(|| (0..NPOINT).map(|i| (-(i as f64) * STEP).exp()).collect());
            let mut e = [1.0f64; LANES];
            for j in (0..TERMS).rev() {
                for k in 0..LANES {
                    e[k] = e[k].mul_add(d[k] * R[j], 1.0);
                }
            }
            for k in 0..LANES {
                e[k] *= exp[i[k] as usize];
            }
            for j in (0..nmax).rev() {
                let r = 1.0 / (2 * j + 1) as f64;
                for k in 0..LANES {
                    out[j][k] = (2.0 * t[k]).mul_add(out[j + 1][k], e[k]) * r;
                }
            }
        }
    } else {
        let mut one = [0.0; 33];
        for k in 0..LANES {
            boys(nmax, t[k], &mut one);
            for j in 0..=nmax {
                out[j][k] = one[j];
            }
        }
    }
}

/// Series for the highest order, then downward recursion: accurate for any T, slow for large T.
pub fn series(nmax: usize, t: f64, out: &mut [f64]) {
    // F_n(T) = e^{−T} Σ_k (2T)^k / ((2n+1)(2n+3)…(2n+2k+1)).
    let e = (-t).exp();
    let mut term = 1.0 / (2 * nmax + 1) as f64;
    let mut sum = term;
    let mut k = 1;
    while term > 1e-17 * sum {
        term *= 2.0 * t / (2 * nmax + 2 * k + 1) as f64;
        sum += term;
        k += 1;
    }
    out[nmax] = e * sum;
    for n in (0..nmax).rev() {
        out[n] = (2.0 * t * out[n + 1] + e) / (2 * n + 1) as f64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// F_n by numerical quadrature (composite Simpson, fine grid).
    fn quad(n: usize, t: f64) -> f64 {
        let m = 20000;
        let h = 1.0 / m as f64;
        let f = |x: f64| x.powi(2 * n as i32) * (-t * x * x).exp();
        let mut s = f(0.0) + f(1.0);
        for i in 1..m {
            s += f(i as f64 * h) * if i % 2 == 1 { 4.0 } else { 2.0 };
        }
        s * h / 3.0
    }

    /// Points together, all below, above and across the table's end.
    #[test]
    fn points_together_equal_points_one_by_one() {
        for start in 0..60 {
            let t: Lanes = std::array::from_fn(|k| 0.7 * start as f64 + 0.31 * k as f64);
            for nmax in [0, 3, 8] {
                let (mut all, mut one) = ([[0.0; LANES]; 9], [0.0; 9]);
                boys_lanes(nmax, &t, &mut all);
                for k in 0..LANES {
                    boys(nmax, t[k], &mut one);
                    for n in 0..=nmax {
                        assert!((all[n][k] - one[n]).abs() < 3e-11, "F_{n}({})", t[k]);
                    }
                }
            }
        }
    }

    #[test]
    fn series_matches_quadrature_across_regimes() {
        let mut out = [0.0; 17];
        for &t in &[0.0, 1e-8, 0.3, 2.0, 9.5, 20.0, 35.9, 36.1, 50.0, 120.0] {
            series(16, t, &mut out);
            for (n, &f) in out.iter().enumerate() {
                let r = quad(n, t);
                assert!((f - r).abs() <= 1e-13 * r.max(1e-300) + 1e-16, "n={n} T={t}: {f} vs {r}");
            }
        }
    }

    #[test]
    fn fast_boys_matches_series_to_near_machine_precision() {
        let mut fast = [0.0; 33];
        let mut slow = [0.0; 33];
        for i in 0..4000 {
            let t = i as f64 * 0.0137;
            for nmax in [0, 1, 2, 5, 8, 16, 24, 30] {
                boys(nmax, t, &mut fast);
                series(nmax, t, &mut slow);
                for n in 0..=nmax {
                    // Relative inside the table range; above it absolute (F_n is not yet
                    // asymptotic for n close to T, errors there are ~1e-18).
                    let tol = 2e-14 * slow[n] + if t >= T_LARGE { 1e-17 } else { 0.0 };
                    assert!((fast[n] - slow[n]).abs() <= tol, "n={n} nmax={nmax} T={t}: {} vs {}", fast[n], slow[n]);
                }
            }
        }
    }
}
