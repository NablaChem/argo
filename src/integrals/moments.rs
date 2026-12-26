//! Moments of the electron density: ⟨μ|(r − C)|ν⟩ and ⟨μ|(r − C)(r − C)|ν⟩ from the 1D overlaps of
//! `overlap.rs` ((x − C) χ_j = χ_{j+1} + (B − C) χ_j), by themselves or contracted with a density. A
//! contraction takes the density into the primitives of a pair, so it needs no matrix besides the density.

use faer::Mat;

use super::Basis;
use super::one_deriv::{Op, apply, prim_weights, scatter, shell_pairs, to_cart};
use super::overlap::{Comp, PrimPair, for_prims};
use super::recur::{ncart, ncum, tables};
use crate::papers::{Paper, used};
use crate::par::DisjointMat;

/// Seconds per unit of pair work of a contraction or of three matrices, single core.
pub const SECONDS_PER_PAIR_WORK: f64 = 1.5e-7;

/// Σ_μν D_μν ⟨μ|…|ν⟩ of the first moments x, y, z and the second ones xx, xy, xz, yy, yz, zz about a
/// centre.
#[derive(Clone, Copy, Debug, Default)]
pub struct Moments {
    pub first: [f64; 3],
    pub second: [f64; 6],
}

/// Where the shells of a pair are, seen from the centre of the moments.
fn from(c: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|k| b[k] - c[k])
}

/// The first moments of a component pair of a primitive pair, `bc` = B − C.
fn first(pp: &PrimPair, a: Comp, b: Comp, bc: [f64; 3]) -> [f64; 3] {
    let m: [[f64; 3]; 3] = std::array::from_fn(|k| pp.moments_1d(k, a[k], b[k], bc[k]));
    let f = pp.pref;
    [f * m[0][1] * m[1][0] * m[2][0], f * m[0][0] * m[1][1] * m[2][0], f * m[0][0] * m[1][0] * m[2][1]]
}

/// The moments of the symmetric density `d` about `c`.
pub fn moments(basis: &Basis, d: &Mat<f64>, c: [f64; 3]) -> Moments {
    used(&[Paper::ObaraSaika1986]);
    let pairs = shell_pairs(basis);
    let t = tables();
    crate::par::accumulate(
        pairs.len(),
        Moments::default,
        |out, ip| {
            let (a, b) = (&basis.shells[pairs[ip].0], &basis.shells[pairs[ip].1]);
            let dc = to_cart(a, b, d, if a.start == b.start { 1.0 } else { 2.0 });
            let bc = from(c, b.center);
            let (na, nb) = (ncart(a.l), ncart(b.l));
            let mut w = vec![0.0; na * nb];
            for_prims(a, b, 0, |i, j, pp| {
                prim_weights(a, b, i, j, &dc, &mut w);
                for (x, w) in w.chunks_exact(nb).enumerate() {
                    let ca = t.comp[ncum(a.l) + x].map(usize::from);
                    for (y, w) in w.iter().enumerate() {
                        let cb = t.comp[ncum(b.l) + y].map(usize::from);
                        let [x, y, z]: [[f64; 3]; 3] = std::array::from_fn(|k| pp.moments_1d(k, ca[k], cb[k], bc[k]));
                        let w = w * pp.pref;
                        let (xw, yw, zw) = (w * x[0], w * y[0], w * z[0]);
                        out.first[0] += x[1] * yw * z[0];
                        out.first[1] += y[1] * xw * z[0];
                        out.first[2] += z[1] * xw * y[0];
                        out.second[0] += x[2] * yw * z[0];
                        out.second[1] += x[1] * y[1] * zw;
                        out.second[2] += x[1] * z[1] * yw;
                        out.second[3] += y[2] * xw * z[0];
                        out.second[4] += y[1] * z[1] * xw;
                        out.second[5] += z[2] * xw * y[0];
                    }
                }
            });
        },
        |a, b| {
            a.first.iter_mut().zip(b.first).for_each(|(a, b)| *a += b);
            a.second.iter_mut().zip(b.second).for_each(|(a, b)| *a += b);
        },
    )
}

/// The symmetric matrices of `N` operators from their integrals over a component pair of a primitive pair, `of(pair,
/// a, b, B − C)`, on functions raised by `order` at most.
fn matrices<const N: usize>(
    basis: &Basis,
    c: [f64; 3],
    order: usize,
    of: impl Fn(&PrimPair, Comp, Comp, [f64; 3]) -> [f64; N] + Sync + Send,
) -> [Mat<f64>; N] {
    used(&[Paper::ObaraSaika1986]);
    let pairs = shell_pairs(basis);
    let t = tables();
    let targets: Vec<usize> = (0..N).collect();
    let mut out: [Mat<f64>; N] = std::array::from_fn(|_| Mat::zeros(basis.nbf, basis.nbf));
    {
        let out: Vec<DisjointMat> = out.iter_mut().map(DisjointMat::new).collect();
        crate::par::for_each(pairs.len(), |ip| {
            let (a, b) = (&basis.shells[pairs[ip].0], &basis.shells[pairs[ip].1]);
            let (na, nb) = (ncart(a.l), ncart(b.l));
            let bc = from(c, b.center);
            let mut block = vec![0.0; a.nctr * b.nctr * N * na * nb];
            let mut prim = vec![0.0; N * na * nb];
            for_prims(a, b, order, |i, j, pp| {
                for x in 0..na {
                    for y in 0..nb {
                        let (ca, cb) = (t.comp[ncum(a.l) + x], t.comp[ncum(b.l) + y]);
                        let m = of(pp, ca.map(usize::from), cb.map(usize::from), bc);
                        for (k, m) in m.into_iter().enumerate() {
                            prim[(k * na + x) * nb + y] = m;
                        }
                    }
                }
                for (o, block) in block.chunks_exact_mut(N * na * nb).enumerate() {
                    let f = a.coef(o / b.nctr)[i] * b.coef(o % b.nctr)[j];
                    block.iter_mut().zip(&prim).for_each(|(o, p)| *o += f * p);
                }
            });
            // SAFETY: every pair of shells is one item.
            unsafe { scatter(a, b, &block, &targets, &out, &mut Default::default()) };
        });
    }
    out
}

/// The matrices ⟨μ|(r − C)_k|ν⟩ for k = x, y, z.
pub fn dipole(basis: &Basis, c: [f64; 3]) -> [Mat<f64>; 3] {
    matrices(basis, c, 0, first)
}

/// The matrices of the gradient ⟨μ|∇_k|ν⟩ and of ⟨μ|((r − C) × ∇)_k|ν⟩ for k = x, y, z: −i times the first is the
/// momentum, −i times the second the angular momentum about C. All are antisymmetric.
pub fn gradient_and_rotation(basis: &Basis, c: [f64; 3]) -> [[Mat<f64>; 3]; 2] {
    // The electron's ∇ on a function is −∂/∂B.
    let on_b = |pp: &PrimPair, a, b, dir, get: &dyn Fn(Comp, Comp) -> f64| {
        -apply(&[Op { center: 1, dir }], a, b, pp.alpha, pp.beta, &|x, y| get(x, y))
    };
    let all: [Mat<f64>; 6] = matrices(basis, c, 1, |pp, a, b, bc| {
        // r_j ∇_k, for j ≠ k.
        let turn = |j: usize, k: usize| on_b(pp, a, b, k, &|x, y| first(pp, x, y, bc)[j]);
        std::array::from_fn(|k| match k {
            0..3 => on_b(pp, a, b, k, &|x, y| pp.overlap(x, y)),
            _ => turn((k + 1) % 3, (k + 2) % 3) - turn((k + 2) % 3, (k + 1) % 3),
        })
    });
    // (`matrices` mirrors what it makes of a pair of shells: the lower half is right.)
    let mut all = all.into_iter().map(|m| {
        Mat::from_fn(m.nrows(), m.ncols(), |i, j| match i.cmp(&j) {
            std::cmp::Ordering::Greater => m[(i, j)],
            std::cmp::Ordering::Equal => 0.0,
            std::cmp::Ordering::Less => -m[(j, i)],
        })
    });
    std::array::from_fn(|_| std::array::from_fn(|_| all.next().expect("six matrices")))
}

/// Σ_μν D_μν ∂⟨μ|r_k|ν⟩/∂x for every nuclear coordinate x = 3·atom + direction and k: one row per x. (It does
/// not depend on the centre of the moments but for the change of the overlap, which is taken about `c`.)
pub fn dipole_derivatives(basis: &Basis, natm: usize, d: &Mat<f64>, c: [f64; 3]) -> Vec<[f64; 3]> {
    used(&[Paper::ObaraSaika1986]);
    let pairs = shell_pairs(basis);
    let t = tables();
    crate::par::accumulate(
        pairs.len(),
        || vec![[0.0; 3]; 3 * natm],
        |out, ip| {
            let (a, b) = (&basis.shells[pairs[ip].0], &basis.shells[pairs[ip].1]);
            let dc = to_cart(a, b, d, if a.start == b.start { 1.0 } else { 2.0 });
            let bc = from(c, b.center);
            let (na, nb) = (ncart(a.l), ncart(b.l));
            let mut w = vec![0.0; na * nb];
            for_prims(a, b, 1, |i, j, pp| {
                prim_weights(a, b, i, j, &dc, &mut w);
                for (xy, w) in w.iter().enumerate().filter(|(_, w)| **w != 0.0) {
                    let ca = t.comp[ncum(a.l) + xy / nb].map(usize::from);
                    let cb = t.comp[ncum(b.l) + xy % nb].map(usize::from);
                    for center in 0..2 {
                        for dir in 0..3 {
                            let row = &mut out[3 * [a.atom, b.atom][center] + dir];
                            for (k, o) in row.iter_mut().enumerate() {
                                let get = |x: Comp, y: Comp| first(pp, x, y, bc)[k];
                                *o += w * apply(&[Op { center, dir }], ca, cb, pp.alpha, pp.beta, &get);
                            }
                        }
                    }
                }
            });
        },
        |a, b| crate::par::add_into(a.as_flattened_mut(), b.as_flattened()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn water(shift: f64) -> (crate::input::Molecule, Basis) {
        let atoms = format!("O 0 0.1 {}\nH 0 0.8 {}\nH 0.1 -0.7 {}\n", 0.1 + shift, -0.4 + shift, -0.5 + shift);
        let m = crate::input::request_of("hf/cc-pvtz", "0 1", &atoms).molecule;
        let b = Basis::new(&m, "cc-pvtz").unwrap();
        (m, b)
    }

    fn density(n: usize) -> Mat<f64> {
        let x = Mat::from_fn(n, n, |i, j| ((i * 7 + j * 3) as f64).sin());
        (&x + x.transpose()) * faer::Scale(0.1)
    }

    /// Contracting while integrating is the trace with the matrices.
    #[test]
    fn contracted_moments_are_those_of_the_matrices() {
        let (_, b) = water(0.0);
        let (d, c) = (density(b.nbf), [0.3, -0.2, 0.5]);
        let (m, r) = (moments(&b, &d, c), dipole(&b, c));
        for k in 0..3 {
            let trace: f64 = (0..b.nbf).map(|j| (0..b.nbf).map(|i| d[(i, j)] * r[k][(i, j)]).sum::<f64>()).sum();
            assert!((trace - m.first[k]).abs() < 1e-11 * trace.abs().max(1.0), "{trace} {}", m.first[k]);
        }
    }

    /// ⟨μ|∇|ν⟩ is how the overlap changes when μ moves, and a rotation about another centre C' differs from that about
    /// C by (C − C') × ∇.
    #[test]
    fn gradient_and_rotation_follow_from_the_overlap_and_the_centre() {
        let (mol, b) = water(0.0);
        let (c, c2) = ([0.3, -0.2, 0.5], [-0.4, 0.9, 0.1]);
        let ([g, l], [_, l2]) = (gradient_and_rotation(&b, c), gradient_and_rotation(&b, c2));
        let (s1, _) = super::super::one_deriv::first(&mol, &b);
        let atom: Vec<usize> = b.shells.iter().flat_map(|s| std::iter::repeat_n(s.atom, s.nctr * s.ncomp())).collect();
        let shift: [f64; 3] = std::array::from_fn(|k| c[k] - c2[k]);
        for i in 0..b.nbf {
            for j in 0..b.nbf {
                for k in 0..3 {
                    if atom[i] != atom[j] {
                        let want = s1[3 * atom[i] + k][(i, j)];
                        assert!((g[k][(i, j)] - want).abs() < 1e-11, "{i} {j} {k}: {} {want}", g[k][(i, j)]);
                    }
                    let (m, n) = ((k + 1) % 3, (k + 2) % 3);
                    let want = l[k][(i, j)] + shift[m] * g[n][(i, j)] - shift[n] * g[m][(i, j)];
                    assert!((l2[k][(i, j)] - want).abs() < 1e-11, "{i} {j} {k}: {} {want}", l2[k][(i, j)]);
                }
            }
        }
    }

    /// The derivatives of the integrals are those of finite differences.
    #[test]
    fn derivatives_match_differences() {
        let (mol, b) = water(0.0);
        let (d, c, h) = (density(b.nbf), [0.3, -0.2, 0.5], 1e-3);
        let got = dipole_derivatives(&b, 3, &d, c);
        for (x, got) in got.iter().enumerate() {
            let at = |s: f64| {
                let mut m = mol.clone();
                m.coords_bohr[x / 3][x % 3] += s * h;
                moments(&Basis::new(&m, "cc-pvtz").unwrap(), &d, c).first
            };
            let v = [at(-2.0), at(-1.0), at(1.0), at(2.0)];
            for k in 0..3 {
                let want = (8.0 * (v[2][k] - v[1][k]) - (v[3][k] - v[0][k])) / (12.0 * h);
                assert!((want - got[k]).abs() < 1e-7, "{x} {k}: {want} {}", got[k]);
            }
        }
    }
}
