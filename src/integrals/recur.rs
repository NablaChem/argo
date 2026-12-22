//! Shared building blocks of the Obara–Saika integrals: Cartesian index tables, the horizontal
//! recurrence (HRR) and the transformation to real spherical functions.
//!
//! Cartesian components of all angular momenta share one global index: level l occupies
//! `ncum(l) .. ncum(l + 1)`, within a level in the order of [`super::basis::cart`].

use std::sync::OnceLock;

use super::basis::cart_to_sph;

/// Primitive pairs with c_a c_b exp(−μ R²) below e^{−PAIR_CUTOFF} (about 10⁻²⁰) are dropped.
pub const PAIR_CUTOFF: f64 = 46.0;

/// Primitive quartets whose Schwarz bound (with coefficients) is below this are skipped: far below
/// any integral threshold, and summed over all skipped quartets still negligible.
pub const PRIM_CUTOFF: f64 = 1e-15;

/// Highest angular momentum (of a single index after recurrences) the tables cover.
pub const LMAX: usize = 16;

pub fn ncart(l: usize) -> usize {
    (l + 1) * (l + 2) / 2
}

/// Functions of angular momentum `l`: 2l+1 spherical (`pure`) or all Cartesian ones.
pub fn nfn(l: usize, pure: bool) -> usize {
    if pure { 2 * l + 1 } else { ncart(l) }
}

/// Number of Cartesian components with total angular momentum below `l`.
pub fn ncum(l: usize) -> usize {
    l * (l + 1) * (l + 2) / 6
}

/// Global index of the Cartesian component (lx, ly, lz).
pub fn index(c: [usize; 3]) -> usize {
    let l = c[0] + c[1] + c[2];
    let r = l - c[0];
    ncum(l) + r * (r + 1) / 2 + (r - c[1])
}

pub const NONE: u32 = u32::MAX;

pub struct Tables {
    /// Components (lx, ly, lz).
    pub comp: Vec<[u8; 3]>,
    pub level: Vec<u8>,
    /// Recurrence direction: the first non-zero component.
    pub dir: Vec<u8>,
    /// Index of c − 1_dir and c − 2_dir (or NONE).
    pub m1: Vec<u32>,
    pub m2: Vec<u32>,
    /// Index of c − 1_k for each k (or NONE).
    pub minus: Vec<[u32; 3]>,
    /// Index of c + 1_k for each k (only below level LMAX).
    pub plus: Vec<[u32; 3]>,
}

pub fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let n = ncum(LMAX + 1);
        let mut t = Tables {
            comp: vec![[0; 3]; n],
            level: vec![0; n],
            dir: vec![0; n],
            m1: vec![NONE; n],
            m2: vec![NONE; n],
            minus: vec![[NONE; 3]; n],
            plus: vec![[NONE; 3]; n],
        };
        for l in 0..=LMAX {
            for c in super::basis::cart(l) {
                let g = index(c);
                t.comp[g] = [c[0] as u8, c[1] as u8, c[2] as u8];
                t.level[g] = l as u8;
                for k in 0..3 {
                    if c[k] > 0 {
                        let mut d = c;
                        d[k] -= 1;
                        t.minus[g][k] = index(d) as u32;
                    }
                    if l < LMAX {
                        let mut u = c;
                        u[k] += 1;
                        t.plus[g][k] = index(u) as u32;
                    }
                }
                if l > 0 {
                    let k = (0..3).find(|&k| c[k] > 0).unwrap();
                    t.dir[g] = k as u8;
                    t.m1[g] = t.minus[g][k];
                    if c[k] >= 2 {
                        let mut d = c;
                        d[k] -= 2;
                        t.m2[g] = index(d) as u32;
                    }
                }
            }
        }
        t
    })
}

/// Spherical rows of one l, each a sparse list of (Cartesian index, coefficient).
type SphRows = Vec<Vec<(usize, f64)>>;

/// Sparse Cartesian → spherical rows for each l: (Cartesian index within the level, coefficient).
pub fn sph_rows(l: usize) -> &'static [Vec<(usize, f64)>] {
    static S: OnceLock<Vec<SphRows>> = OnceLock::new();
    &S.get_or_init(|| {
        (0..=8)
            .map(|l| {
                cart_to_sph(l)
                    .into_iter()
                    .map(|row| row.into_iter().enumerate().filter(|(_, c)| *c != 0.0).collect())
                    .collect()
            })
            .collect()
    })[l]
}

/// Horizontal recurrence (a, b+1_i| = (a+1_i, b| + AB_i (a, b|, AB = A − B.
///
/// `src`: [e][col] for e over levels la ..= la+lb (global indices from `ncum(la)`).
/// Result: [a][b][col] for a in level la and b in level lb, in `out` (resized).
pub fn hrr(src: &[f64], la: usize, lb: usize, ab: [f64; 3], ncol: usize, tmp: &mut Vec<f64>, out: &mut Vec<f64>) {
    let base = ncum(la);
    if lb == 0 {
        out.clear();
        out.extend_from_slice(&src[..ncart(la) * ncol]);
        return;
    }
    let t = tables();
    if ab == [0.0; 3] {
        // A = B: (a, b| = (a+b, 0|, one gather.
        let (na, nb) = (ncart(la), ncart(lb));
        out.clear();
        out.resize(na * nb * ncol, 0.0);
        for ia in 0..na {
            let ca = t.comp[base + ia];
            for ib in 0..nb {
                let cb = t.comp[ncum(lb) + ib];
                let e = index(std::array::from_fn(|k| (ca[k] + cb[k]) as usize)) - base;
                out[(ia * nb + ib) * ncol..][..ncol].copy_from_slice(&src[e * ncol..][..ncol]);
            }
        }
        return;
    }
    // cur: [a in levels la..=la+lb-(j-1)][b in level j-1][col]
    let mut cur = std::mem::take(tmp);
    cur.clear();
    cur.extend_from_slice(&src[..(ncum(la + lb + 1) - base) * ncol]);
    let mut next = std::mem::take(out);
    for j in 1..=lb {
        let na = ncum(la + lb - j + 1) - base;
        let (nbp, nb) = (ncart(j - 1), ncart(j));
        next.clear();
        next.resize(na * nb * ncol, 0.0);
        for ib in 0..nb {
            let b = ncum(j) + ib;
            let i = t.dir[b] as usize;
            let ibp = t.m1[b] as usize - ncum(j - 1);
            let x = ab[i];
            for ia in 0..na {
                let up = t.plus[base + ia][i] as usize - base;
                let s1 = &cur[(up * nbp + ibp) * ncol..][..ncol];
                let s0 = &cur[(ia * nbp + ibp) * ncol..][..ncol];
                let d = &mut next[(ia * nb + ib) * ncol..][..ncol];
                for c in 0..ncol {
                    d[c] = x.mul_add(s0[c], s1[c]);
                }
            }
        }
        std::mem::swap(&mut cur, &mut next);
    }
    *out = cur;
    *tmp = next;
}

/// Transform the middle index of `src` laid out as [outer][ncart(l)][inner] to spherical
/// functions: [outer][2l+1][inner], written to `out` (resized). For l ≤ 1 or Cartesian functions
/// (not `pure`) a plain copy.
pub fn sph(src: &[f64], l: usize, pure: bool, outer: usize, inner: usize, out: &mut Vec<f64>) {
    let nc = ncart(l);
    out.clear();
    if l <= 1 || !pure {
        out.extend_from_slice(&src[..outer * nc * inner]);
        return;
    }
    let ns = 2 * l + 1;
    out.resize(outer * ns * inner, 0.0);
    let rows = sph_rows(l);
    for o in 0..outer {
        for (m, row) in rows.iter().enumerate() {
            let d = &mut out[(o * ns + m) * inner..][..inner];
            for &(c, w) in row {
                let s = &src[(o * nc + c) * inner..][..inner];
                for k in 0..inner {
                    d[k] = w.mul_add(s[k], d[k]);
                }
            }
        }
    }
}

/// A step of a vertical recurrence over components e and orders n: element e at `to`, for
/// n < `orders`, from orders n and n + 1 of e − 1_axis at `from` and `count` times those of
/// e − 2_axis at `low`.
pub struct Step {
    pub to: usize,
    pub from: usize,
    pub low: usize,
    pub count: f64,
    pub axis: usize,
    pub orders: usize,
}

/// A vertical recurrence up to |e| = l: its steps, and where order 0 of each e is; the orders
/// n ≤ l − |e| of an e are next to each other.
pub struct Recurrence {
    pub l: usize,
    pub steps: Vec<Step>,
    pub at: Vec<usize>,
    pub size: usize,
}

pub fn recurrence(l: usize) -> &'static Recurrence {
    static R: OnceLock<Vec<Recurrence>> = OnceLock::new();
    &R.get_or_init(|| {
        let t = tables();
        (0..=LMAX)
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
                Recurrence { l, steps, at, size }
            })
            .collect()
    })[l]
}

/// The vertical recurrence of the nuclear attraction [e|V_C|0]^(m) up to |e| = l: from [0]^(m) in
/// `v[m]` to `v[e·(l + 1) + m]` for m ≤ l − |e|, with `pa` = P − A, `pc` = P − C, `i2p` = 1/(2p):
/// [e+1_i]^(m) = PA_i [e]^(m) − PC_i [e]^(m+1) + e_i/(2p) ([e−1_i]^(m) − [e−1_i]^(m+1)).
pub fn attraction(l: usize, pa: [f64; 3], pc: [f64; 3], i2p: f64, v: &mut [f64]) {
    let (t, ms) = (tables(), l + 1);
    for le in 1..=l {
        for e in ncum(le)..ncum(le + 1) {
            let i = t.dir[e] as usize;
            let s = t.m1[e] as usize * ms;
            let o = e * ms;
            let n = t.comp[e][i] as usize - 1;
            for m in 0..=l - le {
                v[o + m] = pa[i] * v[s + m] - pc[i] * v[s + m + 1];
            }
            if n > 0 {
                let s2 = t.m2[e] as usize * ms;
                let c = n as f64 * i2p;
                for m in 0..=l - le {
                    v[o + m] += c * (v[s2 + m] - v[s2 + m + 1]);
                }
            }
        }
    }
}
