//! Rys quadrature for primitive [e0|f0] integrals (used for shells beyond the generated
//! Obara–Saika recurrences).
//!
//! [e0|f0] = U Σ_a w_a I_x(a) I_y(a) I_z(a), with N = ⌊L/2⌋ + 1 roots of the weight
//! exp(−T t²) on t ∈ [0, 1] and per-direction 2D integrals I(e, f) built by
//!   I(e+1, 0) = C00 I(e, 0) + e B10 I(e−1, 0)
//!   I(e, f+1) = D00 I(e, f) + f B01 I(e, f−1) + e B00 I(e−1, f).
//!
//! Roots and weights: Chebyshev fits (degree 16 on unit segments of T) of the exact values,
//! computed at first use by the discretized Stieltjes procedure (160-point Gauss–Legendre) and
//! Golub–Welsch. Above a per-N limit the large-T form (Gauss–Hermite, x = x_H/T, w = w_H/√T) is
//! exact to double precision and replaces the table.

use std::sync::OnceLock;

use super::basis::cart;

/// Most roots supported: shells up to l = 6 (L = 24).
pub const NMAX: usize = 13;
const DEG: usize = 16;

// ===================================================================================== roots

/// Gauss–Legendre nodes and weights on [0, 1].
fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let (mut x, mut w) = (vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        let mut z = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut dp = 0.0;
        for _ in 0..100 {
            let (mut p0, mut p1) = (1.0, 0.0);
            for j in 0..n {
                let p2 = p1;
                p1 = p0;
                p0 = ((2 * j + 1) as f64 * z * p1 - j as f64 * p2) / (j + 1) as f64;
            }
            dp = n as f64 * (z * p0 - p1) / (z * z - 1.0);
            let dz = p0 / dp;
            z -= dz;
            if dz.abs() < 1e-16 {
                break;
            }
        }
        x[i] = 0.5 * (1.0 - z);
        w[i] = 1.0 / ((1.0 - z * z) * dp * dp);
    }
    (x, w)
}

/// Eigenvalues of a symmetric tridiagonal matrix (diagonal d, off-diagonal e[0..n−1]) and the
/// squared first components of its eigenvectors (implicit QL).
fn tridiag(d: &mut [f64], e: &mut [f64]) -> Vec<f64> {
    let n = d.len();
    let mut z = vec![0.0; n];
    z[0] = 1.0;
    for l in 0..n {
        let mut iter = 0;
        loop {
            let mut m = l;
            while m + 1 < n {
                if e[m].abs() <= 1e-17 * (d[m].abs() + d[m + 1].abs()) {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            assert!(iter < 60, "tridiagonal QL did not converge");
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + r.copysign(g));
            let (mut s, mut c, mut p) = (1.0, 1.0, 0.0);
            let mut i = m;
            let mut deflated = false;
            while i > l {
                i -= 1;
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    deflated = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                let zf = z[i + 1];
                z[i + 1] = s * z[i] + c * zf;
                z[i] = c * z[i] - s * zf;
            }
            if deflated {
                continue;
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
    z.iter().map(|v| v * v).collect()
}

/// Gauss rule (nodes ascending, weights) from three-term recurrence coefficients a_j, b_j.
fn golub_welsch(a: &[f64], b: &[f64], mu0: f64) -> (Vec<f64>, Vec<f64>) {
    let n = a.len();
    let mut d = a.to_vec();
    let mut e = vec![0.0; n];
    for j in 1..n {
        e[j - 1] = b[j].sqrt();
    }
    let z2 = tridiag(&mut d, &mut e);
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&i, &j| d[i].total_cmp(&d[j]));
    (idx.iter().map(|&i| d[i]).collect(), idx.iter().map(|&i| mu0 * z2[i]).collect())
}

/// Exact roots x = t² and weights for n roots at T (slow: for building the table and tests).
pub fn reference(n: usize, t: f64) -> (Vec<f64>, Vec<f64>) {
    static GL: OnceLock<(Vec<f64>, Vec<f64>)> = OnceLock::new();
    let (gx, gw) = GL.get_or_init(|| gauss_legendre(160));
    // Measure in x = t²: nodes s², weights w exp(−T s²).
    let xs: Vec<f64> = gx.iter().map(|&s| s * s).collect();
    let ws: Vec<f64> = gx.iter().zip(gw).map(|(&s, &w)| w * (-t * s * s).exp()).collect();
    let mu0: f64 = ws.iter().sum();
    let (mut a, mut b) = (vec![0.0; n], vec![0.0; n]);
    let mut p0 = vec![1.0; xs.len()];
    let mut pm = vec![0.0; xs.len()];
    let mut norm_prev = 1.0;
    for j in 0..n {
        let norm: f64 = p0.iter().zip(&ws).map(|(p, w)| w * p * p).sum();
        let xn: f64 = p0.iter().zip(&ws).zip(&xs).map(|((p, w), x)| w * x * p * p).sum();
        a[j] = xn / norm;
        b[j] = if j == 0 { mu0 } else { norm / norm_prev };
        norm_prev = norm;
        let p1: Vec<f64> =
            (0..xs.len()).map(|k| (xs[k] - a[j]) * p0[k] - if j == 0 { 0.0 } else { b[j] * pm[k] }).collect();
        pm = p0;
        p0 = p1;
    }
    golub_welsch(&a, &b, mu0)
}

/// Large-T limit for n roots at T = 1: positive Gauss–Hermite nodes² (2n points) and weights.
fn hermite(n: usize) -> (Vec<f64>, Vec<f64>) {
    let m = 2 * n;
    let a = vec![0.0; m];
    let b: Vec<f64> = (0..m).map(|j| if j == 0 { std::f64::consts::PI.sqrt() } else { j as f64 / 2.0 }).collect();
    let (x, w) = golub_welsch(&a, &b, std::f64::consts::PI.sqrt());
    (x[n..].iter().map(|s| s * s).collect(), w[n..].to_vec())
}

struct Table {
    /// Segments [s, s+1) of T below `tmax`: [segment][root][x or w][DEG] Chebyshev coefficients.
    coef: Vec<f64>,
    tmax: f64,
    herm: (Vec<f64>, Vec<f64>),
}

fn table(n: usize) -> &'static Table {
    static T: [OnceLock<Table>; NMAX + 1] = [const { OnceLock::new() }; NMAX + 1];
    T[n].get_or_init(|| {
        let herm = hermite(n);
        // First T (in steps of 5) from which the large-T form agrees with the exact roots and
        // weights over the next 20 units, to 5e-14 relative: the accuracy of the reference itself
        // (the error of the large-T form falls like e^{−T} and is below 1e-15 a few units later).
        let close = |t: f64| {
            let (x, w) = reference(n, t);
            (0..n).all(|r| {
                let (hx, hw) = (herm.0[r] / t, herm.1[r] / t.sqrt());
                (hx - x[r]).abs() <= 5e-14 * x[r] && (hw - w[r]).abs() <= 5e-14 * w[r]
            })
        };
        let mut tmax = 20;
        while !(0..=20).all(|k| close((tmax + k) as f64)) {
            tmax += 5;
            assert!(tmax <= 300, "Rys: no large-T limit found for {n} roots");
        }
        let nodes: Vec<f64> = (0..DEG).map(|j| (std::f64::consts::PI * (j as f64 + 0.5) / DEG as f64).cos()).collect();
        let mut coef = vec![0.0; tmax * n * 2 * DEG];
        for seg in 0..tmax {
            let vals: Vec<(Vec<f64>, Vec<f64>)> =
                nodes.iter().map(|&u| reference(n, seg as f64 + 0.5 + 0.5 * u)).collect();
            for r in 0..n {
                for xw in 0..2 {
                    for k in 0..DEG {
                        let mut s = 0.0;
                        for (j, v) in vals.iter().enumerate() {
                            let y = if xw == 0 { v.0[r] } else { v.1[r] };
                            s += y * (std::f64::consts::PI * k as f64 * (j as f64 + 0.5) / DEG as f64).cos();
                        }
                        let scale = if k == 0 { 1.0 } else { 2.0 };
                        coef[((seg * n + r) * 2 + xw) * DEG + k] = s * scale / DEG as f64;
                    }
                }
            }
        }
        Table { coef, tmax: tmax as f64, herm }
    })
}

/// Roots x = t² and weights of n roots at T into x[..n], w[..n].
#[inline]
pub fn roots(n: usize, t: f64, x: &mut [f64], w: &mut [f64]) {
    let tab = table(n);
    if t >= tab.tmax {
        let (hx, hw) = &tab.herm;
        let it = 1.0 / t;
        let sq = it.sqrt();
        for r in 0..n {
            x[r] = hx[r] * it;
            w[r] = hw[r] * sq;
        }
        return;
    }
    let seg = t as usize;
    let u = 2.0 * (t - seg as f64) - 1.0;
    let u2 = 2.0 * u;
    let c = &tab.coef[seg * n * 2 * DEG..];
    for r in 0..n {
        for xw in 0..2 {
            // Clenshaw.
            let a = &c[(r * 2 + xw) * DEG..][..DEG];
            let (mut b1, mut b2) = (0.0, 0.0);
            for k in (1..DEG).rev() {
                let b0 = u2.mul_add(b1, a[k] - b2);
                b2 = b1;
                b1 = b0;
            }
            let v = u.mul_add(b1, a[0] - b2);
            if xw == 0 { x[r] = v } else { w[r] = v }
        }
    }
}

// ================================================================================ integrals

/// Per-class plan: the 2D-table offsets (x, y, z) of each target [e][f] (acc order).
pub struct Plan {
    nroots: usize,
    lab: usize,
    lcd: usize,
    targets: Vec<[u16; 3]>,
}

impl Plan {
    /// Targets [e0|f0] for the given Cartesian components (e, f), e up to level lab and f up to
    /// level lcd, in this order.
    pub fn from_points(points: &[([usize; 3], [usize; 3])], lab: usize, lcd: usize) -> Plan {
        let off = |e: usize, f: usize| (e * (lcd + 1) + f) as u16;
        let targets = points.iter().map(|(e, f)| [off(e[0], f[0]), off(e[1], f[1]), off(e[2], f[2])]).collect();
        Plan { nroots: (lab + lcd) / 2 + 1, lab, lcd, targets }
    }

    /// Targets [e0|f0] for e in levels elo..=lab and f in levels flo..=lcd.
    fn new(elo: usize, lab: usize, flo: usize, lcd: usize) -> Plan {
        let off = |e: usize, f: usize| (e * (lcd + 1) + f) as u16;
        let mut targets = Vec::new();
        for le in elo..=lab {
            for e in cart(le) {
                for lf in flo..=lcd {
                    for f in cart(lf) {
                        targets.push([off(e[0], f[0]), off(e[1], f[1]), off(e[2], f[2])]);
                    }
                }
            }
        }
        Plan { nroots: (lab + lcd) / 2 + 1, lab, lcd, targets }
    }
}

/// The plan for class (la, lb, lc, ld), built at first use.
pub fn plan(la: usize, lb: usize, lc: usize, ld: usize) -> &'static Plan {
    plan_range(la, la + lb, lc, lc + ld)
}

/// The plan for [e0|f0] with e in levels elo..=ehi and f in flo..=fhi (derivative integrals need
/// levels beyond a class), built at first use.
pub fn plan_range(elo: usize, ehi: usize, flo: usize, fhi: usize) -> &'static Plan {
    const L: usize = 15;
    // On the heap, built at first use: a static array would be stored in the binary.
    static P: OnceLock<Box<[OnceLock<Plan>]>> = OnceLock::new();
    assert!(ehi.max(fhi) < L && elo <= ehi && flo <= fhi, "Rys: levels out of range");
    let table = P.get_or_init(|| (0..L * L * L * L).map(|_| OnceLock::new()).collect());
    table[((elo * L + ehi) * L + flo) * L + fhi].get_or_init(|| Plan::new(elo, ehi, flo, fhi))
}

/// The primitive quartet's geometry, as the Obara–Saika code sees it.
pub struct Prims<'a> {
    pub p: f64,
    pub q: f64,
    /// P − Q.
    pub pq: [f64; 3],
    /// P − A, Q − C.
    pub pa: &'a [f64; 3],
    pub qc: &'a [f64; 3],
    /// Prefactor of [00|00]^(0) = U F_0(T), times the contraction scale.
    pub u: f64,
}

/// acc[t] += [e0|f0] for every target of `plan`, for one primitive quartet; `g` is scratch.
pub fn add(plan: &Plan, pr: &Prims, g: &mut Vec<f64>, acc: &mut [f64]) {
    macro_rules! go {
        ($($n:literal)*) => {
            match plan.nroots {
                $($n => add_n::<$n>(plan, pr, g, acc),)*
                n => panic!("Rys: {n} roots not supported"),
            }
        };
    }
    go!(1 2 3 4 5 6 7 8 9 10 11 12 13);
}

#[inline(always)]
fn add_n<const N: usize>(plan: &Plan, pr: &Prims, g: &mut Vec<f64>, acc: &mut [f64]) {
    let (p, q) = (pr.p, pr.q);
    let s = p + q;
    let rho = p * q / s;
    let d = pr.pq;
    let t = rho * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    let (mut r, mut w) = ([0.0; N], [0.0; N]);
    roots(N, t, &mut r, &mut w);
    let (lab, lcd) = (plan.lab, plan.lcd);
    let nef = (lab + 1) * (lcd + 1);
    g.resize(3 * nef * N, 0.0);
    let g: &mut [[f64; N]] = as_rows(&mut g[..3 * nef * N]);
    let (mut b00, mut b10, mut b01) = ([0.0; N], [0.0; N], [0.0; N]);
    let (is, ip, iq) = (0.5 / s, 0.5 / p, 0.5 / q);
    for a in 0..N {
        b00[a] = r[a] * is;
        b10[a] = ip - q * r[a] * is / p;
        b01[a] = iq - p * r[a] * is / q;
    }
    let cols = lcd + 1;
    for dir in 0..3 {
        let gd = &mut g[dir * nef..(dir + 1) * nef];
        let (mut c00, mut d00) = ([0.0; N], [0.0; N]);
        for a in 0..N {
            let k = r[a] / s * d[dir];
            c00[a] = (-q).mul_add(k, pr.pa[dir]);
            d00[a] = p.mul_add(k, pr.qc[dir]);
        }
        gd[0] = if dir == 2 { std::array::from_fn(|a| w[a] * pr.u) } else { [1.0; N] };
        for e in 0..lab {
            let (lo, hi) = gd.split_at_mut((e + 1) * cols);
            let v: [f64; N] = if e > 0 {
                let ef = e as f64;
                std::array::from_fn(|a| c00[a].mul_add(lo[e * cols][a], ef * b10[a] * lo[(e - 1) * cols][a]))
            } else {
                std::array::from_fn(|a| c00[a] * lo[0][a])
            };
            hi[0] = v;
        }
        for e in 0..=lab {
            for f in 0..lcd {
                let ff = f as f64;
                let ef = e as f64;
                let mut v: [f64; N] = std::array::from_fn(|a| d00[a] * gd[e * cols + f][a]);
                if f > 0 {
                    for a in 0..N {
                        v[a] = (ff * b01[a]).mul_add(gd[e * cols + f - 1][a], v[a]);
                    }
                }
                if e > 0 {
                    for a in 0..N {
                        v[a] = (ef * b00[a]).mul_add(gd[(e - 1) * cols + f][a], v[a]);
                    }
                }
                gd[e * cols + f + 1] = v;
            }
        }
    }
    for (o, k) in acc.iter_mut().zip(&plan.targets) {
        let (gx, gy, gz) = (&g[k[0] as usize], &g[nef + k[1] as usize], &g[2 * nef + k[2] as usize]);
        let mut v = *o;
        for a in 0..N {
            v = (gx[a] * gy[a]).mul_add(gz[a], v);
        }
        *o = v;
    }
}

fn as_rows<const N: usize>(v: &mut [f64]) -> &mut [[f64; N]] {
    let (rows, rest) = v.as_chunks_mut::<N>();
    debug_assert!(rest.is_empty());
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The table and the large-T form reproduce the moments Σ w x^k = F_k(T), k < 2N, which the
    /// Boys function gives independently.
    #[test]
    fn roots_reproduce_boys_moments() {
        let mut f = [0.0; 40];
        let (mut x, mut w) = ([0.0; NMAX], [0.0; NMAX]);
        for n in 1..=NMAX {
            for i in 0..400 {
                let t = i as f64 * 0.37 + 1e-3 * (i % 7) as f64;
                roots(n, t, &mut x, &mut w);
                super::super::boys::boys(2 * n - 1, t, &mut f);
                for (k, &fk) in f[..2 * n].iter().enumerate() {
                    let m: f64 = (0..n).map(|r| w[r] * x[r].powi(k as i32)).sum();
                    assert!((m - fk).abs() <= 1e-13 * fk, "n={n} T={t} k={k}: {m} vs {fk}");
                }
            }
        }
    }
}
