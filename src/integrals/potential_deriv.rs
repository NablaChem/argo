//! Derivatives of the potential integrals (`potential.rs`) with respect to the centres of their
//! functions: ∂/∂A_k of a primitive x^a exp(−αx²) at A is 2α x^{a+1_k} − a_k x^{a−1_k}, functions of
//! the same primitives with other angular momenta. These *derived shells* take the place of a
//! shell in the integrals of a [`Pair`], so the code of the integrals serves the derivatives, too.
//! (With respect to the point, the derivative is minus those of both centres.)

use super::potential::{LANES, Lanes, Pair};
use super::recur::{ncart, ncum, tables};
use super::{Basis, Shell};

/// Angular momenta of derived shells relative to the shell: −2 to 2.
pub const LEVELS: usize = 5;

/// A derivative of the primitives of a shell in terms of those of a derived shell: component
/// `from` contributes `c`·(2α)^`alphas` times component `to` of the level.
#[derive(Clone, Copy)]
struct Term {
    level: usize,
    from: usize,
    to: usize,
    c: f64,
    alphas: i32,
}

/// Derivatives with respect to the centre along x, y, z, or two of them.
pub struct Derivative(Vec<Term>);

/// The derivatives of a shell: first ones (x, y, z) and second ones (xx, xy, xz, yy, yz, zz).
pub struct Derivatives {
    pub first: Vec<Derivative>,
    pub second: Vec<Derivative>,
}

/// Place of the second derivative along k and l in xx, xy, xz, yy, yz, zz.
pub fn second(k: usize, l: usize) -> usize {
    [[0, 1, 2], [1, 3, 4], [2, 4, 5]][k][l]
}

impl Derivatives {
    pub fn new(l: usize) -> Derivatives {
        let t = tables();
        // One more derivative of the component `g` (its global index).
        let one = |g: usize, k: usize| {
            let up = Some((t.plus[g][k] as usize, 1.0, 1));
            let down = (t.comp[g][k] > 0).then(|| (t.minus[g][k] as usize, -(t.comp[g][k] as f64), 0));
            [up, down].into_iter().flatten()
        };
        let term = |from: usize, to: usize, c: f64, alphas: i32| {
            let level = t.level[to] as usize;
            Term { level: level + 2 - l, from, to: to - ncum(level), c, alphas }
        };
        let all = || 0..ncart(l);
        let first = (0..3)
            .map(|k| {
                let of = |a: usize| one(ncum(l) + a, k).map(move |(to, c, n)| term(a, to, c, n));
                Derivative(all().flat_map(of).collect())
            })
            .collect();
        let both = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];
        let second = both
            .iter()
            .map(|&(k, m)| {
                let mut terms = Vec::new();
                for a in all() {
                    for (mid, c, n) in one(ncum(l) + a, k) {
                        terms.extend(one(mid, m).map(|(to, d, o)| term(a, to, c * d, n + o)));
                    }
                }
                Derivative(terms)
            })
            .collect();
        Derivatives { first, second }
    }
}

impl Derivative {
    /// Calls `f` with (level, primitive function of the shell, that of the derived shell, factor).
    fn each(&self, shell: &Shell, mut f: impl FnMut(usize, usize, usize, f64)) {
        for t in &self.0 {
            let l = shell.l + t.level - 2;
            for (i, a) in shell.exps.iter().enumerate() {
                f(t.level, i * ncart(shell.l) + t.from, i * ncart(l) + t.to, t.c * (2.0 * a).powi(t.alphas));
            }
        }
    }

    /// Adds F over the derived shells (at `to` of each level in `out`) from F over the shell's
    /// Cartesian primitives, `m` groups of points per function.
    pub fn apply(&self, shell: &Shell, f: &[Lanes], m: usize, to: &[usize; LEVELS], out: &mut [Lanes]) {
        self.each(shell, |level, from, derived, c| {
            add(&mut out[to[level] + derived * m..][..m], c, &f[from * m..][..m]);
        });
    }

    /// Adds the derivative of G over the shell's primitives from G over the derived shells.
    pub fn collect(&self, shell: &Shell, g: &[Lanes], m: usize, at: &[usize; LEVELS], out: &mut [Lanes]) {
        self.each(shell, |level, from, derived, c| {
            add(&mut out[from * m..][..m], c, &g[at[level] + derived * m..][..m]);
        });
    }

    /// Adds Σ F · (derivative of G) at every point, F over the shell's primitives and G over the
    /// derived shells.
    pub fn dot(&self, shell: &Shell, f: &[Lanes], g: &[Lanes], m: usize, at: &[usize; LEVELS], out: &mut [Lanes]) {
        self.each(shell, |level, from, derived, c| {
            let (f, g) = (&f[from * m..][..m], &g[at[level] + derived * m..][..m]);
            for ((o, f), g) in out.iter_mut().zip(f).zip(g) {
                for k in 0..LANES {
                    o[k] += c * f[k] * g[k];
                }
            }
        });
    }
}

fn add(out: &mut [Lanes], c: f64, x: &[Lanes]) {
    for (o, x) in out.iter_mut().zip(x) {
        for k in 0..LANES {
            o[k] = c.mul_add(x[k], o[k]);
        }
    }
}

/// A basis with its derived shells: the shells of the basis first, then those derived from each.
pub struct Derived {
    basis: Basis,
    shells: usize,
    /// The derivatives of every angular momentum.
    of_l: Vec<Derivatives>,
}

impl Derived {
    pub fn new(basis: &Basis) -> Derived {
        let mut b = basis.clone();
        let shells = b.shells.len();
        for s in 0..shells {
            for level in 0..LEVELS {
                // (A derived shell that does not exist is there, but never used.)
                let shell = &basis.shells[s];
                let l = (shell.l + level).saturating_sub(2);
                // Coefficients that bound the factors of its functions, for the bounds of pairs.
                let ls = shell.l as f64;
                let coefs = shell.coefs.iter().enumerate().map(|(i, c)| {
                    let a = 2.0 * shell.exps[i % shell.nprim()];
                    c * [ls * (ls - 1.0).max(0.0), ls, a * (2.0 * ls + 1.0), a, a * a][level]
                });
                b.shells.push(Shell { l, coefs: coefs.collect(), ..shell.clone() });
            }
        }
        let of_l = (0..=basis.lmax()).map(Derivatives::new).collect();
        Derived { basis: b, shells, of_l }
    }

    pub fn of(&self, shell: &Shell) -> &Derivatives {
        &self.of_l[shell.l]
    }

    fn shell(&self, s: usize, level: Option<usize>) -> usize {
        level.map_or(s, |level| self.shells + s * LEVELS + level)
    }

    /// Whether shell `s` has derived shells of this level.
    pub fn exists(&self, s: usize, level: usize) -> bool {
        self.basis.shells[s].l + level >= 2
    }

    /// Cartesian primitive functions of the derived shell.
    pub fn primitives(&self, s: usize, level: usize) -> usize {
        super::potential::primitives(&self.basis.shells[self.shell(s, Some(level))])
    }

    /// The pair of derived shells of `a` and `b` (or the shells themselves: `None`).
    pub fn pair(&self, (a, la): (usize, Option<usize>), (b, lb): (usize, Option<usize>)) -> DerivedPair {
        let first = self.shell(a, la);
        let pair = Pair::new(&self.basis, first, self.shell(b, lb));
        DerivedPair { a, b, la, lb, swapped: pair.a != first, pair }
    }
}

/// A pair of shells or shells derived from them.
pub struct DerivedPair {
    pub a: usize,
    pub b: usize,
    pub la: Option<usize>,
    pub lb: Option<usize>,
    /// The pair holds b first.
    swapped: bool,
    pub pair: Pair,
}

impl DerivedPair {
    /// The places of a and b in the order of the pair.
    pub fn order<T: Copy>(&self, [a, b]: [T; 2]) -> [T; 2] {
        if self.swapped { [b, a] } else { [a, b] }
    }

    /// Bytes it takes.
    pub fn bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.pair.heap_bytes()
    }
}
