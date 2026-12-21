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

/// Values handled together by [`boys_points`].
const LANES: usize = 8;

/// F_0 … F_nmax at many T: `out[n · t.len() + g]` = F_n(t[g]), to about 10⁻¹⁵ absolute. Written so
/// that the compiler vectorizes over the points.
pub fn boys_points(nmax: usize, t: &[f64], out: &mut [f64]) {
    assert!(nmax <= NMAX && out.len() >= (nmax + 1) * t.len());
    static EXP: OnceLock<Vec<f64>> = OnceLock::new();
    let exp = EXP.get_or_init(|| (0..NPOINT).map(|i| (-(i as f64) * STEP).exp()).collect());
    let table = table();
    let m = t.len();
    for start in (0..m).step_by(LANES) {
        let n = LANES.min(m - start);
        // A short last group is filled up with its first value.
        let mut x = [t[start]; LANES];
        x[..n].copy_from_slice(&t[start..start + n]);
        let mut f = [[0.0; LANES]; NMAX + 1];
        let large = x.iter().filter(|&&x| x >= T_LARGE).count();
        if large == LANES {
            // e^{−T} < 3·10⁻¹⁶ is left out of the upward recursion.
            let h: [f64; LANES] = std::array::from_fn(|k| 0.5 / x[k]);
            f[0] = std::array::from_fn(|k| 0.5 * (std::f64::consts::TAU * h[k]).sqrt());
            for j in 0..nmax {
                f[j + 1] = std::array::from_fn(|k| h[k] * (2 * j + 1) as f64 * f[j][k]);
            }
        } else if large == 0 {
            let i: [usize; LANES] = std::array::from_fn(|k| (x[k] * (1.0 / STEP) + 0.5) as usize);
            let d: [f64; LANES] = std::array::from_fn(|k| i[k] as f64 * STEP - x[k]);
            let mut c = [[0.0; LANES]; TAYLOR];
            for k in 0..LANES {
                let row = &table[i[k] * NCOL + nmax..][..TAYLOR];
                for j in 0..TAYLOR {
                    c[j][k] = row[j];
                }
            }
            let mut p = c[TAYLOR - 1];
            // e^{−T} = e^{−T₀} e^{d}, |d| ≤ 0.05: seven terms.
            let mut e = [1.0f64; LANES];
            for j in (0..TAYLOR - 1).rev() {
                let r = 1.0 / (j + 1) as f64;
                for k in 0..LANES {
                    p[k] = p[k].mul_add(d[k] * r, c[j][k]);
                    e[k] = e[k].mul_add(d[k] * r, 1.0);
                }
            }
            for k in 0..LANES {
                e[k] *= exp[i[k]];
            }
            f[nmax] = p;
            for j in (0..nmax).rev() {
                let r = 1.0 / (2 * j + 1) as f64;
                for k in 0..LANES {
                    f[j][k] = (2.0 * x[k] * f[j + 1][k] + e[k]) * r;
                }
            }
        } else {
            let mut one = [0.0; NMAX + 1];
            for k in 0..n {
                boys(nmax, x[k], &mut one);
                for j in 0..=nmax {
                    f[j][k] = one[j];
                }
            }
        }
        for j in 0..=nmax {
            out[j * m + start..][..n].copy_from_slice(&f[j][..n]);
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

    /// Many points at once, in groups below, above and across the table's end.
    #[test]
    fn points_together_equal_points_one_by_one() {
        let t: Vec<f64> = (0..83).map(|i| if i < 20 { 0.31 * i as f64 } else { 0.9 * i as f64 }).collect();
        for nmax in [0, 3, 8] {
            let (mut all, mut one) = (vec![0.0; (nmax + 1) * t.len()], [0.0; 9]);
            boys_points(nmax, &t, &mut all);
            for (g, &t0) in t.iter().enumerate() {
                boys(nmax, t0, &mut one);
                for n in 0..=nmax {
                    assert!((all[n * t.len() + g] - one[n]).abs() < 2e-15, "F_{n}({t0})");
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
