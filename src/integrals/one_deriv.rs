//! Nuclear-coordinate derivatives of the one-electron integrals: overlap S, kinetic energy T and
//! nuclear attraction V (whose operator moves with the nuclei).
//!
//! Per primitive pair, the Cartesian integrals of raised and lowered functions come from the same
//! Obara–Saika tables as the integrals (1D overlaps for S and T, the vertical and horizontal
//! recurrences for V), and ∂/∂A_i g_a = 2α g_{a+1_i} − a_i g_{a−1_i} is applied to them. The
//! nucleus of V is differentiated by translational invariance: ∂_C = −(∂_A + ∂_B).
//!
//! Coordinates are numbered x = 3·atom + direction.

use crate::papers::{Paper, used};
use std::f64::consts::PI;

use faer::Mat;

use super::basis::{Basis, Shell};
use super::boys::boys;
use super::overlap::{Comp, PrimPair, for_prims};
use super::recur::{attraction, hrr, ncart, ncum, sph, tables};
use crate::input::Molecule;
use crate::par::DisjointMat;

/// A derivative step: center (0 = a, 1 = b, 2 = the nucleus of V) and direction.
#[derive(Clone, Copy)]
pub(super) struct Op {
    pub center: usize,
    pub dir: usize,
}

/// Σ over the terms of ops applied to the integral `get(a, b)` of a primitive pair with
/// exponents (α, β). Ops on the nucleus are rewritten as −(on a) − (on b).
pub(super) fn apply(ops: &[Op], a: Comp, b: Comp, alpha: f64, beta: f64, get: &impl Fn(Comp, Comp) -> f64) -> f64 {
    let Some((op, rest)) = ops.split_first() else { return get(a, b) };
    let k = op.dir;
    match op.center {
        0 => {
            let mut up = a;
            up[k] += 1;
            let mut v = 2.0 * alpha * apply(rest, up, b, alpha, beta, get);
            if a[k] > 0 {
                let mut dn = a;
                dn[k] -= 1;
                v -= a[k] as f64 * apply(rest, dn, b, alpha, beta, get);
            }
            v
        }
        1 => {
            let mut up = b;
            up[k] += 1;
            let mut v = 2.0 * beta * apply(rest, a, up, alpha, beta, get);
            if b[k] > 0 {
                let mut dn = b;
                dn[k] -= 1;
                v -= b[k] as f64 * apply(rest, a, dn, alpha, beta, get);
            }
            v
        }
        _ => {
            let mut on_a = ops.to_vec();
            on_a[0].center = 0;
            let mut on_b = ops.to_vec();
            on_b[0].center = 1;
            -apply(&on_a, a, b, alpha, beta, get) - apply(&on_b, a, b, alpha, beta, get)
        }
    }
}

/// Nuclear attraction of one nucleus over Cartesian components of all levels the derivatives
/// need, for one primitive pair.
pub(super) struct NuclearTable {
    /// Per (level of a, level of b): the block [a][b], or empty.
    blocks: Vec<Vec<f64>>,
    lmax: usize,
}

impl NuclearTable {
    pub(super) fn get(&self, a: Comp, b: Comp) -> f64 {
        let (la, lb) = (a[0] + a[1] + a[2], b[0] + b[1] + b[2]);
        let blk = &self.blocks[la * (self.lmax + 1) + lb];
        let ia = super::recur::index(a) - ncum(la);
        let ib = super::recur::index(b) - ncum(lb);
        blk[ia * ncart(lb) + ib]
    }
}

/// Shell pairs (a ≥ b) in an order that balances work over cores: larger shells first.
pub(super) fn shell_pairs(basis: &Basis) -> Vec<(usize, usize)> {
    let mut v: Vec<(usize, usize)> = (0..basis.shells.len()).flat_map(|a| (0..=a).map(move |b| (a, b))).collect();
    let cost = |&(a, b): &(usize, usize)| {
        let (x, y) = (&basis.shells[a], &basis.shells[b]);
        x.exps.len() * y.exps.len() * ncart(x.l) * ncart(y.l)
    };
    v.sort_by_key(|p| std::cmp::Reverse(cost(p)));
    v
}

/// Nuclear attraction of the nucleus (z, c) for a primitive pair of shells a, b: Cartesian blocks
/// for levels la − order ..= la + order and lb − order ..= lb + order.
pub(super) fn nuclear(
    a: &Shell,
    b: &Shell,
    pp: &PrimPair,
    z: f64,
    c: [f64; 3],
    order: usize,
    tmp: &mut [Vec<f64>; 3],
) -> NuclearTable {
    let (alpha, beta) = (pp.alpha, pp.beta);
    let p = alpha + beta;
    let lmax = a.l.max(b.l) + order;
    let l = a.l + b.l + 2 * order;
    let ms = l + 1;
    let pc: [f64; 3] = std::array::from_fn(|k| (alpha * a.center[k] + beta * b.center[k]) / p);
    let pa: [f64; 3] = std::array::from_fn(|k| pc[k] - a.center[k]);
    let d: [f64; 3] = std::array::from_fn(|k| pc[k] - c[k]);
    let i2p = 0.5 / p;
    let mut f = [0.0; 40];
    boys(l, p * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]), &mut f);
    let r2: f64 = (0..3).map(|k| (a.center[k] - b.center[k]).powi(2)).sum();
    let pref = -z * 2.0 * PI / p * (-alpha * beta / p * r2).exp();
    let v = &mut tmp[0];
    v.clear();
    v.resize(ncum(l + 1) * ms, 0.0);
    for m in 0..=l {
        v[m] = pref * f[m];
    }
    attraction(l, pa, d, i2p, v);
    let e0: Vec<f64> = (0..ncum(l + 1)).map(|e| v[e * ms]).collect();
    let ab: [f64; 3] = std::array::from_fn(|k| a.center[k] - b.center[k]);
    let mut blocks = vec![Vec::new(); (lmax + 1) * (lmax + 1)];
    for la in a.l.saturating_sub(order)..=a.l + order {
        for lb in b.l.saturating_sub(order)..=b.l + order {
            let [_, t1, t2] = tmp;
            hrr(&e0[ncum(la)..], la, lb, ab, 1, t1, t2);
            blocks[la * (lmax + 1) + lb] = t2.clone();
        }
    }
    NuclearTable { blocks, lmax }
}

/// Cartesian block [ca·ncb + cb][x][na][nb] → spherical, scattered into the matrices
/// `out[x]` (and mirrored), x = target index of each component.
///
/// # Safety
/// No other core works on the same shell pair, in either order: the blocks (a, b) and (b, a) are
/// the only elements touched.
pub(super) unsafe fn scatter(
    a: &Shell,
    b: &Shell,
    cblock: &[f64],
    targets: &[usize],
    out: &[DisjointMat],
    t: &mut [Vec<f64>; 3],
) {
    let (na, nb) = (ncart(a.l), ncart(b.l));
    let (sa, sb) = (a.ncomp(), b.ncomp());
    let ncomp = targets.len();
    for ca in 0..a.nctr {
        for cb in 0..b.nctr {
            for (x, &target) in targets.iter().enumerate() {
                let src = &cblock[((ca * b.nctr + cb) * ncomp + x) * na * nb..][..na * nb];
                let [t0, t1, _] = t;
                sph(src, b.l, b.pure, na, 1, t0);
                sph(t0, a.l, a.pure, 1, sb, t1);
                let m = &out[target];
                for i in 0..sa {
                    for j in 0..sb {
                        let (r, c) = (a.start + ca * sa + i, b.start + cb * sb + j);
                        unsafe {
                            m.add(r, c, t1[i * sb + j]);
                            if a.start != b.start {
                                m.add(c, r, t1[i * sb + j]);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// First derivatives of S and of the core Hamiltonian H = T + V with respect to every nuclear
/// coordinate: (S^x, H^x) for x = 0 .. 3N. Shell pairs fill disjoint blocks, so all cores write into
/// the same matrices: the memory is that of the result, on any number of cores.
pub fn first(mol: &Molecule, basis: &Basis) -> (Vec<Mat<f64>>, Vec<Mat<f64>>) {
    used(&[Paper::Pulay1969, Paper::ObaraSaika1986]);
    let n = basis.nbf;
    let natm = mol.natm();
    let nuclei: Vec<(f64, [f64; 3])> =
        mol.charges().iter().zip(&mol.coords_bohr).map(|(&z, c)| (z as f64, *c)).collect();
    let pairs = shell_pairs(basis);
    let t = tables();
    let ncomp_s = 6;
    let ncomp_h = 6 + 3 * natm;
    let zeros = || vec![Mat::<f64>::zeros(n, n); 3 * natm];
    let (mut s1, mut h1) = (zeros(), zeros());
    {
        let [s1, h1] = [&mut s1, &mut h1].map(|m| m.iter_mut().map(DisjointMat::new).collect::<Vec<_>>());
        crate::par::for_each(pairs.len(), |ip| {
            let (a, b) = (&basis.shells[pairs[ip].0], &basis.shells[pairs[ip].1]);
            let (na, nb) = (ncart(a.l), ncart(b.l));
            let (ga, gb) = (ncum(a.l), ncum(b.l));
            let ncab = a.nctr * b.nctr;
            // Contracted Cartesian blocks of the shell pair: S (A, B) and H (A, B, nuclei).
            let mut cs = vec![0.0; ncab * ncomp_s * na * nb];
            let mut ch = vec![0.0; ncab * ncomp_h * na * nb];
            let mut ps = vec![0.0; ncomp_s * na * nb];
            let mut ph = vec![0.0; ncomp_h * na * nb];
            let mut tmp: [Vec<f64>; 3] = Default::default();
            let comp = |g: usize| t.comp[g].map(|x| x as usize);
            for_prims(a, b, 1, |i, j, pp| {
                // Primitive blocks [x][a][b].
                ph.iter_mut().for_each(|x| *x = 0.0);
                let ov = |x: Comp, y: Comp| pp.overlap(x, y);
                let ke = |x: Comp, y: Comp| pp.kinetic(x, y);
                for xa in 0..na {
                    for xb in 0..nb {
                        let (ca, cb) = (comp(ga + xa), comp(gb + xb));
                        for x in 0..6 {
                            let op = [Op { center: x / 3, dir: x % 3 }];
                            ps[(x * na + xa) * nb + xb] = apply(&op, ca, cb, pp.alpha, pp.beta, &ov);
                            ph[(x * na + xa) * nb + xb] = apply(&op, ca, cb, pp.alpha, pp.beta, &ke);
                        }
                    }
                }
                for (ic, &(z, c)) in nuclei.iter().enumerate() {
                    let tab = nuclear(a, b, pp, z, c, 1, &mut tmp);
                    let get = |x: Comp, y: Comp| tab.get(x, y);
                    for xa in 0..na {
                        for xb in 0..nb {
                            let (ca, cb) = (comp(ga + xa), comp(gb + xb));
                            for k in 0..3 {
                                let va = apply(&[Op { center: 0, dir: k }], ca, cb, pp.alpha, pp.beta, &get);
                                let vb = apply(&[Op { center: 1, dir: k }], ca, cb, pp.alpha, pp.beta, &get);
                                ph[(k * na + xa) * nb + xb] += va;
                                ph[((3 + k) * na + xa) * nb + xb] += vb;
                                ph[((6 + 3 * ic + k) * na + xa) * nb + xb] -= va + vb;
                            }
                        }
                    }
                }
                for ca in 0..a.nctr {
                    for cb in 0..b.nctr {
                        let cf = a.coef(ca)[i] * b.coef(cb)[j];
                        if cf == 0.0 {
                            continue;
                        }
                        let o = ca * b.nctr + cb;
                        for (d, &v) in cs[o * ncomp_s * na * nb..][..ncomp_s * na * nb].iter_mut().zip(&ps) {
                            *d = cf.mul_add(v, *d);
                        }
                        for (d, &v) in ch[o * ncomp_h * na * nb..][..ncomp_h * na * nb].iter_mut().zip(&ph) {
                            *d = cf.mul_add(v, *d);
                        }
                    }
                }
            });
            let mut ts: [Vec<f64>; 3] = Default::default();
            let st: Vec<usize> = (0..6).map(|x| 3 * if x < 3 { a.atom } else { b.atom } + x % 3).collect();
            // SAFETY: every pair of shells is one item.
            unsafe { scatter(a, b, &cs, &st, &s1, &mut ts) };
            let ht: Vec<usize> =
                (0..6).map(|x| 3 * if x < 3 { a.atom } else { b.atom } + x % 3).chain(0..3 * natm).collect();
            unsafe { scatter(a, b, &ch, &ht, &h1, &mut ts) };
        });
    }
    (s1, h1)
}

/// The first derivatives Σ_μν D_μν H^x_μν − Σ_μν W_μν S^x_μν for every nuclear coordinate x, D and W symmetric, without
/// the matrices of [`first`]: for whoever needs them for one pair of densities only.
pub fn first_contracted(mol: &Molecule, basis: &Basis, d: &Mat<f64>, w: &Mat<f64>) -> Vec<f64> {
    used(&[Paper::Pulay1969, Paper::ObaraSaika1986]);
    let natm = mol.natm();
    let pairs = shell_pairs(basis);
    let t = tables();
    crate::par::accumulate(
        pairs.len(),
        || vec![0.0; 3 * natm],
        |sum: &mut Vec<f64>, ip| {
            let (a, b) = (&basis.shells[pairs[ip].0], &basis.shells[pairs[ip].1]);
            let (na, nb) = (ncart(a.l), ncart(b.l));
            // (Both orders of a pair of different shells.)
            let f = if a.start == b.start { 1.0 } else { 2.0 };
            let (dc, wc) = (to_cart(a, b, d, f), to_cart(a, b, w, f));
            let (mut dp, mut wp) = (vec![0.0; na * nb], vec![0.0; na * nb]);
            let mut tmp: [Vec<f64>; 3] = Default::default();
            let comp = |l: usize, x: usize| t.comp[ncum(l) + x].map(|x| x as usize);
            // What a derivative by each of the coordinates of a and b makes of the weights of a primitive pair: those of
            // integrals over raised and lowered functions.
            let moved = |weights: &[f64], pp: &PrimPair| -> [Vec<(Comp, Comp, f64)>; 6] {
                std::array::from_fn(|x| {
                    let mut out = Vec::with_capacity(2 * weights.len());
                    for (i, &v) in weights.iter().enumerate().filter(|(_, v)| **v != 0.0) {
                        let centers = [comp(a.l, i / nb), comp(b.l, i % nb)];
                        for (step, by) in [(1, 2.0 * [pp.alpha, pp.beta][x / 3]), (-1, -(centers[x / 3][x % 3] as f64))]
                        {
                            if by != 0.0 {
                                let mut at = centers;
                                at[x / 3][x % 3] = at[x / 3][x % 3].wrapping_add_signed(step);
                                out.push((at[0], at[1], by * v));
                            }
                        }
                    }
                    out
                })
            };
            for_prims(a, b, 1, |i, j, pp| {
                prim_weights(a, b, i, j, &dc, &mut dp);
                prim_weights(a, b, i, j, &wc, &mut wp);
                let of_d = moved(&dp, pp);
                for (x, terms) in moved(&wp, pp).iter().enumerate() {
                    let at = 3 * [a.atom, b.atom][x / 3] + x % 3;
                    sum[at] += of_d[x].iter().map(|&(p, q, v)| v * pp.kinetic(p, q)).sum::<f64>();
                    sum[at] -= terms.iter().map(|&(p, q, v)| v * pp.overlap(p, q)).sum::<f64>();
                }
                for (nucleus, (&z, c)) in mol.charges().iter().zip(&mol.coords_bohr).enumerate() {
                    let table = nuclear(a, b, pp, z as f64, *c, 1, &mut tmp);
                    for (x, terms) in of_d.iter().enumerate() {
                        let v = terms.iter().map(|&(p, q, v)| v * table.get(p, q)).sum::<f64>();
                        sum[3 * [a.atom, b.atom][x / 3] + x % 3] += v;
                        sum[3 * nucleus + x % 3] -= v;
                    }
                }
            });
        },
        |a, b| crate::par::add_into(a, &b),
    )
}

/// Second derivatives Σ_μν D_μν H^{xy}_μν − Σ_μν W_μν S^{xy}_μν for all coordinate pairs (3N × 3N),
/// D and W symmetric.
pub fn second_contracted(mol: &Molecule, basis: &Basis, d: &Mat<f64>, w: &Mat<f64>) -> Mat<f64> {
    used(&[Paper::ObaraSaika1986]);
    let natm = mol.natm();
    let nuclei: Vec<(f64, [f64; 3])> =
        mol.charges().iter().zip(&mol.coords_bohr).map(|(&z, c)| (z as f64, *c)).collect();
    let pairs = shell_pairs(basis);
    let t = tables();
    crate::par::accumulate(
        pairs.len(),
        || Mat::<f64>::zeros(3 * natm, 3 * natm),
        |hess, ip| {
            let (a, b) = (&basis.shells[pairs[ip].0], &basis.shells[pairs[ip].1]);
            let (na, nb) = (ncart(a.l), ncart(b.l));
            // D and W of the shell pair as Cartesian blocks per contraction pair:
            // [ca·ncb + cb][a][b], doubled off the diagonal shell pair (both orders appear in Σ_μν).
            let f = if a.start == b.start { 1.0 } else { 2.0 };
            let (dc, wc) = (to_cart(a, b, d, f), to_cart(a, b, w, f));
            let mut tmp: [Vec<f64>; 3] = Default::default();
            let (ga, gb) = (ncum(a.l), ncum(b.l));
            let comp = |g: usize| t.comp[g].map(|x| x as usize);
            for_prims(a, b, 2, |i, j, pp| {
                // Coefficient-weighted Cartesian D and W of this primitive pair.
                let mut dp = vec![0.0; na * nb];
                let mut wp = vec![0.0; na * nb];
                for ca in 0..a.nctr {
                    for cb in 0..b.nctr {
                        let cf = a.coef(ca)[i] * b.coef(cb)[j];
                        let o = (ca * b.nctr + cb) * na * nb;
                        for k in 0..na * nb {
                            dp[k] += cf * dc[o + k];
                            wp[k] += cf * wc[o + k];
                        }
                    }
                }
                let atom_of = |c: usize, nucleus: usize| match c {
                    0 => a.atom,
                    1 => b.atom,
                    _ => nucleus,
                };
                // Sum over ordered pairs of centers among (a, b) for S and T, (a, b, nucleus) for
                // V; the operators commute, so y ≤ x suffices.
                let mut add = |ncenter: usize, nucleus: usize, get: &dyn Fn(Comp, Comp) -> f64, weights: &[f64]| {
                    for x in 0..3 * ncenter {
                        for y in 0..=x {
                            let ops = [Op { center: x / 3, dir: x % 3 }, Op { center: y / 3, dir: y % 3 }];
                            let mut v = 0.0;
                            for xa in 0..na {
                                for xb in 0..nb {
                                    let wt = weights[xa * nb + xb];
                                    if wt != 0.0 {
                                        v += wt
                                            * apply(&ops, comp(ga + xa), comp(gb + xb), pp.alpha, pp.beta, &|p, q| {
                                                get(p, q)
                                            });
                                    }
                                }
                            }
                            let (r, c) = (3 * atom_of(x / 3, nucleus) + x % 3, 3 * atom_of(y / 3, nucleus) + y % 3);
                            hess[(r, c)] += v;
                            if x != y {
                                hess[(c, r)] += v;
                            }
                        }
                    }
                };
                let minus_w: Vec<f64> = wp.iter().map(|x| -x).collect();
                add(2, 0, &|p, q| pp.overlap(p, q), &minus_w);
                add(2, 0, &|p, q| pp.kinetic(p, q), &dp);
                for (ic, &(z, c)) in nuclei.iter().enumerate() {
                    let tab = nuclear(a, b, pp, z, c, 2, &mut tmp);
                    add(3, ic, &|p, q| tab.get(p, q), &dp);
                }
            });
        },
        |acc, other| *acc += other,
    )
}

/// The block of the symmetric matrix m for shells a, b, transformed to Cartesian functions per
/// contraction pair and scaled by f: [ca·ncb + cb][a][b].
pub(super) fn to_cart(a: &Shell, b: &Shell, m: &Mat<f64>, f: f64) -> Vec<f64> {
    let (na, nb) = (ncart(a.l), ncart(b.l));
    let (sa, sb) = (a.ncomp(), b.ncomp());
    let rows_a = super::recur::sph_rows(a.l);
    let rows_b = super::recur::sph_rows(b.l);
    let mut out = vec![0.0; a.nctr * b.nctr * na * nb];
    for ca in 0..a.nctr {
        for cb in 0..b.nctr {
            let o = &mut out[(ca * b.nctr + cb) * na * nb..][..na * nb];
            for i in 0..sa {
                for j in 0..sb {
                    let v = f * m[(a.start + ca * sa + i, b.start + cb * sb + j)];
                    // Spherical function i = Σ_c w_ic (Cartesian c); l ≤ 1 and Cartesian shells are the identity.
                    let ra: Vec<(usize, f64)> = if a.l <= 1 || !a.pure { vec![(i, 1.0)] } else { rows_a[i].clone() };
                    let rb: Vec<(usize, f64)> = if b.l <= 1 || !b.pure { vec![(j, 1.0)] } else { rows_b[j].clone() };
                    for &(x, wx) in &ra {
                        for &(y, wy) in &rb {
                            o[x * nb + y] += v * wx * wy;
                        }
                    }
                }
            }
        }
    }
    out
}

/// The Cartesian block `c` of a contracted shell pair ([`to_cart`]) in the primitives i of a and j of b: [a][b] in `out`.
pub(super) fn prim_weights(a: &Shell, b: &Shell, i: usize, j: usize, c: &[f64], out: &mut [f64]) {
    out.fill(0.0);
    for (o, c) in c.chunks_exact(out.len()).enumerate() {
        let f = a.coef(o / b.nctr)[i] * b.coef(o % b.nctr)[j];
        out.iter_mut().zip(c).for_each(|(o, c)| *o += f * c);
    }
}

/// Gradient of the nuclear repulsion (N × 3, row = atom).
pub fn nuclear_repulsion_gradient(mol: &Molecule) -> Vec<[f64; 3]> {
    let z = mol.charges();
    let r = &mol.coords_bohr;
    let mut g = vec![[0.0; 3]; r.len()];
    for i in 0..r.len() {
        for j in 0..r.len() {
            if i == j {
                continue;
            }
            let d: [f64; 3] = std::array::from_fn(|k| r[i][k] - r[j][k]);
            let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            for k in 0..3 {
                g[i][k] -= (z[i] * z[j]) as f64 * d[k] / dist.powi(3);
            }
        }
    }
    g
}

/// Hessian of the nuclear repulsion (3N × 3N).
pub fn nuclear_repulsion_hessian(mol: &Molecule) -> Mat<f64> {
    let z = mol.charges();
    let r = &mol.coords_bohr;
    let n = r.len();
    let mut h = Mat::zeros(3 * n, 3 * n);
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let d: [f64; 3] = std::array::from_fn(|k| r[i][k] - r[j][k]);
            let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let zz = (z[i] * z[j]) as f64;
            for a in 0..3 {
                for b in 0..3 {
                    // ∂²/∂r_ia ∂r_jb of Z_i Z_j / |r_i − r_j|, i ≠ j.
                    let v = zz * ((if a == b { 1.0 } else { 0.0 }) / dist.powi(3) - 3.0 * d[a] * d[b] / dist.powi(5));
                    h[(3 * i + a, 3 * j + b)] += v;
                    h[(3 * i + a, 3 * i + b)] -= v;
                }
            }
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrals::{hcore, overlap};

    fn moved(atom: usize, dir: usize, h: f64) -> (Molecule, Basis) {
        let (mut mol, _) = crate::integrals::tests::tiny();
        mol.coords_bohr[atom][dir] += h;
        let basis = crate::integrals::tests::tiny_on(&mol);
        (mol, basis)
    }

    /// S^x and H^x are the finite differences of S and H when atom x moves (with its nucleus).
    #[test]
    fn first_derivatives_match_finite_differences() {
        let (mol, basis) = crate::integrals::tests::tiny();
        let (s1, h1) = first(&mol, &basis);
        let h = 1e-4;
        for atom in 0..mol.natm() {
            for dir in 0..3 {
                let (mp, bp) = moved(atom, dir, h);
                let (mm, bm) = moved(atom, dir, -h);
                let fs = (overlap(&bp) - overlap(&bm)) / (2.0 * h);
                let fh = (hcore(&mp, &bp) - hcore(&mm, &bm)) / (2.0 * h);
                let x = 3 * atom + dir;
                for i in 0..basis.nbf {
                    for j in 0..basis.nbf {
                        assert!(
                            (s1[x][(i, j)] - fs[(i, j)]).abs() < 1e-6 * (1.0 + fs[(i, j)].abs()),
                            "S x={x} ({i},{j})"
                        );
                        assert!(
                            (h1[x][(i, j)] - fh[(i, j)]).abs() < 1e-5 * (1.0 + fh[(i, j)].abs()),
                            "H x={x} ({i},{j}): {} vs {}",
                            h1[x][(i, j)],
                            fh[(i, j)]
                        );
                    }
                }
            }
        }
    }

    /// The contracted first derivatives are the matrices' with the same densities.
    #[test]
    fn contracted_first_derivatives_are_those_of_the_matrices() {
        let (mol, basis) = crate::integrals::tests::tiny();
        let n = basis.nbf;
        let d = Mat::from_fn(n, n, |i, j| (((i * 7 + j * 7 + i * j) % 11) as f64 - 5.0) / 10.0);
        let w = Mat::from_fn(n, n, |i, j| (((i + j + 3 * i * j) % 7) as f64 - 3.0) / 5.0);
        let (s1, h1) = first(&mol, &basis);
        let of = |a: &Mat<f64>, b: &Mat<f64>| -> f64 { (0..n).map(|j| a.col(j).transpose() * b.col(j)).sum() };
        for (x, v) in first_contracted(&mol, &basis, &d, &w).iter().enumerate() {
            let expected = of(&d, &h1[x]) - of(&w, &s1[x]);
            assert!((v - expected).abs() < 1e-11 * (1.0 + expected.abs()), "{x}: {v} {expected}");
        }
    }

    /// The contracted second derivatives are the finite differences of the contracted first.
    #[test]
    fn second_derivatives_match_finite_differences() {
        let (mol, basis) = crate::integrals::tests::tiny();
        let n = basis.nbf;
        let d = Mat::from_fn(n, n, |i, j| (((i * 7 + j * 7 + i * j) % 11) as f64 - 5.0) / 10.0);
        let w = Mat::from_fn(n, n, |i, j| (((i + j + 3 * i * j) % 7) as f64 - 3.0) / 5.0);
        let hess = second_contracted(&mol, &basis, &d, &w);
        let grad = |mol: &Molecule, basis: &Basis| -> Vec<f64> {
            let (s1, h1) = first(mol, basis);
            (0..3 * mol.natm())
                .map(|x| {
                    let mut v = 0.0;
                    for i in 0..n {
                        for j in 0..n {
                            v += d[(i, j)] * h1[x][(i, j)] - w[(i, j)] * s1[x][(i, j)];
                        }
                    }
                    v
                })
                .collect()
        };
        let h = 1e-4;
        for atom in 0..mol.natm() {
            for dir in 0..3 {
                let (mp, bp) = moved(atom, dir, h);
                let (mm, bm) = moved(atom, dir, -h);
                let (gp, gm) = (grad(&mp, &bp), grad(&mm, &bm));
                let y = 3 * atom + dir;
                for x in 0..3 * mol.natm() {
                    let fd = (gp[x] - gm[x]) / (2.0 * h);
                    assert!((hess[(x, y)] - fd).abs() < 1e-5 * (1.0 + fd.abs()), "({x},{y}): {} vs {fd}", hess[(x, y)]);
                }
            }
        }
    }

    /// The nuclear repulsion derivatives are its finite differences.
    #[test]
    fn nuclear_repulsion_derivatives() {
        let (mol, _) = crate::integrals::tests::tiny();
        let g = nuclear_repulsion_gradient(&mol);
        let hs = nuclear_repulsion_hessian(&mol);
        let h = 1e-5;
        for atom in 0..mol.natm() {
            for dir in 0..3 {
                let (mp, _) = moved(atom, dir, h);
                let (mm, _) = moved(atom, dir, -h);
                let fd = (mp.nuclear_repulsion() - mm.nuclear_repulsion()) / (2.0 * h);
                assert!((g[atom][dir] - fd).abs() < 1e-6);
                let (gp, gm) = (nuclear_repulsion_gradient(&mp), nuclear_repulsion_gradient(&mm));
                for b in 0..mol.natm() {
                    for k in 0..3 {
                        let fd = (gp[b][k] - gm[b][k]) / (2.0 * h);
                        assert!((hs[(3 * b + k, 3 * atom + dir)] - fd).abs() < 1e-5, "nuc hess");
                    }
                }
            }
        }
    }
}
