//! Integrals over London orbitals (London, J. Phys. Radium 8, 397 (1937); Ditchfield, Mol. Phys. 27, 789 (1974)):
//! functions that carry the phase a uniform magnetic field B gives to an orbital about their own centre,
//!
//!   ω_μ = exp[−(i/2) (B × (R_μ − O)) · (r − O)] χ_μ.
//!
//! In a product ω_μ* ω_ν only R_μ − R_ν is left of the phases, so no integral over them needs an origin of the field.
//! Its derivative at B = 0 is i times the real function
//!
//!   Ω^k_μν = ½ ((R_μ − R_ν) × (r − O))_k χ_μ χ_ν,
//!
//! antisymmetric in μ and ν, and zero for functions of the same atom. All matrices here are such real antisymmetric
//! ones, without the factor i.
//!
//! r − R_μ times a function is a combination of Cartesian functions of the same primitives with one more unit of
//! angular momentum: a *raised shell* in the place of a shell makes the code for ordinary integrals give those over
//! Ω, as derived shells do for nuclear derivatives (`potential_deriv.rs`), and the same for all of them.

use faer::Mat;

use super::basis::{Basis, Shell};
use super::coulomb::Coulomb;
use super::coulomb::sites::Sites;
use super::eri::{Pair, Work, quartet};
use super::moments;
use super::one_deriv::{nuclear, scatter, shell_pairs};
use super::overlap::{Comp, for_prims};
use super::recur::{index, ncart, ncum, sph_rows, tables};
use crate::input::Molecule;
use crate::papers::{Paper, used};
use crate::par::DisjointMat;

/// ½ V × x, whose component k is ½ (V_{k+1} x_{k+2} − V_{k+2} x_{k+1}).
pub(super) fn half_cross(v: [f64; 3], x: impl Fn(usize) -> f64) -> [f64; 3] {
    std::array::from_fn(|k| 0.5 * (v[(k + 1) % 3] * x((k + 2) % 3) - v[(k + 2) % 3] * x((k + 1) % 3)))
}

pub(super) fn minus(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|k| a[k] - b[k])
}

/// Where every function sits, seen from `origin`.
pub fn centres(basis: &Basis, origin: [f64; 3]) -> Vec<[f64; 3]> {
    basis.shells.iter().flat_map(|s| std::iter::repeat_n(minus(s.center, origin), s.nfunc())).collect()
}

/// S^k: the derivatives of the overlap with respect to the field.
pub fn overlap(basis: &Basis, origin: [f64; 3]) -> [Mat<f64>; 3] {
    let (r, at) = (moments::dipole(basis, origin), centres(basis, origin));
    std::array::from_fn(|k| {
        Mat::from_fn(basis.nbf, basis.nbf, |i, j| half_cross(minus(at[i], at[j]), |x| r[x][(i, j)])[k])
    })
}

/// ½ ⟨μ|((R_ν − O) × (r − O))_k|ν⟩ = i ⟨ω_μ|∂ω_ν/∂B_k⟩: how functions change with a field, for fields that depend on
/// time. (Neither symmetric nor antisymmetric.)
pub fn moving(basis: &Basis, origin: [f64; 3]) -> [Mat<f64>; 3] {
    let (r, at) = (moments::dipole(basis, origin), centres(basis, origin));
    std::array::from_fn(|k| Mat::from_fn(basis.nbf, basis.nbf, |i, j| half_cross(at[j], |x| r[x][(i, j)])[k]))
}

/// h^k: the derivatives of the core Hamiltonian ½ (p + A)² + V, A = ½ B × (r − O):
///
///   ⟨Ω^k_μν (T + V)⟩, both acting on ν, − ½ ⟨μ|((r − R_ν) × ∇)_k|ν⟩.
pub fn hcore(mol: &Molecule, basis: &Basis, origin: [f64; 3]) -> [Mat<f64>; 3] {
    used(&[Paper::London1937, Paper::Ditchfield1974, Paper::ObaraSaika1986]);
    let nuclei: Vec<(f64, [f64; 3])> =
        mol.charges().iter().zip(&mol.coords_bohr).map(|(&z, c)| (f64::from(z), *c)).collect();
    let (pairs, t) = (shell_pairs(basis), tables());
    let mut out: [Mat<f64>; 3] = std::array::from_fn(|_| Mat::zeros(basis.nbf, basis.nbf));
    {
        let out: Vec<DisjointMat> = out.iter_mut().map(DisjointMat::new).collect();
        crate::par::for_each(pairs.len(), |ip| {
            let (a, b) = (&basis.shells[pairs[ip].0], &basis.shells[pairs[ip].1]);
            let (na, nb) = (ncart(a.l), ncart(b.l));
            let (apart, from) = (minus(a.center, b.center), minus(a.center, origin));
            let two = a.atom != b.atom;
            let mut block = vec![0.0; a.nctr * b.nctr * 3 * na * nb];
            let mut prim = vec![0.0; 3 * na * nb];
            let mut tmp = Default::default();
            for_prims(a, b, 1, |i, j, pp| {
                let potentials: Vec<_> = if two {
                    nuclei.iter().map(|&(z, c)| nuclear(a, b, pp, z, c, 1, &mut tmp)).collect()
                } else {
                    Vec::new()
                };
                let energy = |x: Comp, y: Comp| pp.kinetic(x, y) + potentials.iter().map(|v| v.get(x, y)).sum::<f64>();
                for x in 0..na {
                    for y in 0..nb {
                        let ca = t.comp[ncum(a.l) + x].map(usize::from);
                        let cb = t.comp[ncum(b.l) + y].map(usize::from);
                        // r_m ∇_n on b about its own centre (m ≠ n): the exponential parts of a rotation cancel.
                        let turn = |m: usize, n: usize| match cb[n] {
                            0 => 0.0,
                            power => {
                                let mut c = cb;
                                c[n] -= 1;
                                c[m] += 1;
                                power as f64 * pp.overlap(ca, c)
                            }
                        };
                        let mut v: [f64; 3] = std::array::from_fn(|k| {
                            let (m, n) = ((k + 1) % 3, (k + 2) % 3);
                            -0.5 * (turn(m, n) - turn(n, m))
                        });
                        if two {
                            let here = energy(ca, cb);
                            let up: [f64; 3] = std::array::from_fn(|m| {
                                let mut c = ca;
                                c[m] += 1;
                                energy(c, cb) + from[m] * here
                            });
                            let phase = half_cross(apart, |m| up[m]);
                            (0..3).for_each(|k| v[k] += phase[k]);
                        }
                        (0..3).for_each(|k| prim[(k * na + x) * nb + y] = v[k]);
                    }
                }
                for (o, block) in block.chunks_exact_mut(3 * na * nb).enumerate() {
                    let f = a.coef(o / b.nctr)[i] * b.coef(o % b.nctr)[j];
                    block.iter_mut().zip(&prim).for_each(|(o, p)| *o += f * p);
                }
            });
            // SAFETY: every pair of shells is one item.
            unsafe { scatter(a, b, &block, &[0, 1, 2], &out, &mut Default::default()) };
        });
    }
    // (`scatter` mirrors the lower half.)
    out.map(|m| antisymmetric(&m))
}

/// Σ_s q_s (Ω^k|φ_s): the derivatives of the matrix of the potential of charges `q` at `sites`. What is left out of the
/// potential stays below about `threshold`.
pub fn of_charges(
    basis: &Basis,
    coulomb: &Coulomb,
    q: &[f64],
    sites: Sites,
    threshold: f64,
    origin: [f64; 3],
) -> [Mat<f64>; 3] {
    used(&[Paper::London1937, Paper::Ditchfield1974]);
    let at = centres(basis, origin);
    // (½ (R_μ − R_ν) × (r − O) is no larger than this.)
    let far = at.iter().map(|x| x.iter().map(|x| x * x).sum::<f64>()).fold(1.0, f64::max);
    let r = coulomb.moments_of_charges(q, sites, threshold / far, origin);
    std::array::from_fn(|k| {
        Mat::from_fn(basis.nbf, basis.nbf, |i, j| half_cross(minus(at[i], at[j]), |x| r[x][(i, j)])[k])
    })
}

/// The antisymmetric matrix with the lower half of `m`.
fn antisymmetric(m: &Mat<f64>) -> Mat<f64> {
    Mat::from_fn(m.nrows(), m.ncols(), |i, j| match i.cmp(&j) {
        std::cmp::Ordering::Greater => m[(i, j)],
        std::cmp::Ordering::Equal => 0.0,
        std::cmp::Ordering::Less => -m[(j, i)],
    })
}

/// Ω^k of the functions of a pair of shells on different atoms.
pub struct LondonPair {
    pub a: usize,
    pub b: usize,
    /// First function and number of functions of each shell.
    pub start_a: usize,
    pub nfa: usize,
    pub start_b: usize,
    pub nfb: usize,
    /// At least √(Ω|Ω) for every function of the pair.
    pub bound: f64,
    /// (r − R_a) χ_a over raised functions with χ_b, and χ_a χ_b.
    raised: Pair,
    plain: Pair,
    /// Per direction and function of a: raised functions and their factors.
    terms: [Vec<Vec<(usize, f64)>>; 3],
    /// Factor of the plain pair.
    shift: [f64; 3],
}

/// The raised shell of `s`: Cartesian functions of its primitives.
fn raise(s: &Shell) -> Shell {
    Shell { l: s.l + 1, pure: false, ..s.clone() }
}

/// (r − R)_k times every function of `s`, over the functions of [`raise`].
fn raised_terms(s: &Shell) -> [Vec<Vec<(usize, f64)>>; 3] {
    let t = tables();
    let of = |k: usize, f: usize| {
        let (c, m) = (f / s.ncomp(), f % s.ncomp());
        let cartesian = if s.l <= 1 || !s.pure { vec![(m, 1.0)] } else { sph_rows(s.l)[m].clone() };
        let up = |(x, w): (usize, f64)| {
            let mut comp = t.comp[ncum(s.l) + x].map(usize::from);
            comp[k] += 1;
            (c * ncart(s.l + 1) + index(comp) - ncum(s.l + 1), w)
        };
        cartesian.into_iter().map(up).collect()
    };
    std::array::from_fn(|k| (0..s.nfunc()).map(|f| of(k, f)).collect())
}

/// Largest √(ij|ij) of a pair.
fn schwarz(p: &Pair, w: &mut Work, block: &mut Vec<f64>) -> f64 {
    quartet(p, p, w, block);
    let (fa, fb) = p.nfunc();
    (0..fa * fb).map(|x| block[x * fa * fb + x].abs()).fold(0.0, f64::max).sqrt()
}

/// Scratch space of [`LondonPair::with`].
#[derive(Default)]
pub struct LondonWork {
    work: Work,
    raised: Vec<f64>,
    plain: Vec<f64>,
}

impl LondonPair {
    fn new(basis: &Basis, a: usize, b: usize, origin: [f64; 3]) -> Option<LondonPair> {
        // (Integral code takes the higher angular momentum first: the one to be raised.)
        let (a, b) = if basis.shells[a].l >= basis.shells[b].l { (a, b) } else { (b, a) };
        let (sa, sb) = (&basis.shells[a], &basis.shells[b]);
        let raised = Pair::of(&raise(sa), sb, a, b);
        let plain = Pair::of(sa, sb, a, b);
        if raised.is_empty() && plain.is_empty() {
            return None;
        }
        let apart = minus(sa.center, sb.center);
        let single = raised_terms(sa);
        // ½ V × x over the three directions x of the raised functions.
        let terms = std::array::from_fn(|k| {
            let (m, n) = ((k + 1) % 3, (k + 2) % 3);
            let of = |f: usize| {
                let part = |x: usize, v: f64| single[x][f].iter().map(move |&(i, w)| (i, 0.5 * v * w));
                part(n, apart[m]).chain(part(m, -apart[n])).filter(|t| t.1 != 0.0).collect()
            };
            (0..sa.nfunc()).map(of).collect::<Vec<Vec<(usize, f64)>>>()
        });
        let from = minus(sa.center, origin);
        let shift = half_cross(apart, |x| from[x]);
        let (mut w, mut block) = (Work::default(), Vec::new());
        let [qr, qp] = [&raised, &plain].map(|p| if p.is_empty() { 0.0 } else { schwarz(p, &mut w, &mut block) });
        let sizes = terms.iter().flatten().map(|t| t.iter().map(|t| t.1.abs()).sum::<f64>()).fold(0.0, f64::max);
        let bound = sizes * qr + shift.iter().fold(0.0f64, |m, s| m.max(s.abs())) * qp;
        let (nfa, nfb) = (sa.nfunc(), sb.nfunc());
        Some(LondonPair { a, b, start_a: sa.start, nfa, start_b: sb.start, nfb, bound, raised, plain, terms, shift })
    }

    /// (Ω^k|ket) for k = x, y, z: `out`[k][a][b][ket].
    pub fn with(&self, ket: &Pair, w: &mut LondonWork, out: &mut Vec<f64>) {
        let ket_size = ket.nfunc().0 * ket.nfunc().1;
        let row = self.nfb * ket_size;
        out.clear();
        out.resize(3 * self.nfa * row, 0.0);
        let mut add = |k: usize, f: usize, c: f64, from: &[f64]| {
            out[(k * self.nfa + f) * row..][..row].iter_mut().zip(from).for_each(|(o, x)| *o = x.mul_add(c, *o));
        };
        if !self.raised.is_empty() {
            quartet(&self.raised, ket, &mut w.work, &mut w.raised);
            for (k, functions) in self.terms.iter().enumerate() {
                for (f, terms) in functions.iter().enumerate() {
                    terms.iter().for_each(|&(i, c)| add(k, f, c, &w.raised[i * row..][..row]));
                }
            }
        }
        if !self.plain.is_empty() && self.shift != [0.0; 3] {
            quartet(&self.plain, ket, &mut w.work, &mut w.plain);
            for (k, &c) in self.shift.iter().enumerate() {
                (0..self.nfa).for_each(|f| add(k, f, c, &w.plain[f * row..][..row]));
            }
        }
    }
}

/// Ω of all pairs of shells on different atoms, those of the largest bounds first.
pub fn pairs(basis: &Basis, origin: [f64; 3]) -> Vec<LondonPair> {
    used(&[Paper::London1937, Paper::Ditchfield1974]);
    let all: Vec<(usize, usize)> = (0..basis.shells.len())
        .flat_map(|a| (0..a).map(move |b| (a, b)))
        .filter(|&(a, b)| basis.shells[a].atom != basis.shells[b].atom)
        .collect();
    let made = crate::par::map(all.len(), |x| LondonPair::new(basis, all[x].0, all[x].1, origin));
    let mut made: Vec<LondonPair> = made.into_iter().flatten().collect();
    made.sort_by(|x, y| y.bound.total_cmp(&x.bound));
    made
}
