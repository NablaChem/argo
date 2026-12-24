//! Potentials G = A F of the densities of many displaced atoms on a batch of points: the integrals of a pair of
//! shells are made once for all of them, but every atom has its own lists of shells, as what its displacement changes
//! is near it. What is small enough is contracted in single precision, by the bound that `potential.rs` has for
//! primitives (for K builds: Laqua, Kussmann, Ochsenfeld, J. Chem. Phys. 154, 214116 (2021)).

use super::jk_snk::{Blocks, OnBatch, points};
use crate::grid::{Batch, GROUP};
use crate::integrals::eri_grid::ExchangeGrid;
use crate::integrals::potential::{Lanes, NOWHERE, Real, SINGLE, V, lanes};

/// F and G of the three displacements of an atom, as [function][direction][point].
#[derive(Default)]
pub(super) struct OfAtom {
    pub(super) f: OnBatch,
    pub(super) g: OnBatch,
    /// Largest F of every shell.
    fmax: Vec<f64>,
    /// F and G in single precision.
    f32: Vec<V<f32>>,
    g32: Vec<V<f32>>,
}

/// Scratch space of [`potentials`].
#[derive(Default)]
pub(super) struct Stacked {
    blocks: Blocks,
    /// All shells of any F.
    all: OnBatch,
    /// The integrals in single precision.
    ints: Vec<V<f32>>,
}

/// Makes G of all `atoms` from their F. Pairs that change G by less than `need` are left out.
pub(super) fn potentials(t: &ExchangeGrid, b: &Batch, atoms: &mut [OfAtom], need: f64, w: &mut Stacked) {
    let (basis, m, ns) = (&t.basis, b.len(), t.basis.shells.len());
    let Stacked { blocks, all, ints } = w;
    all.clear(ns);
    blocks.fmax.clear();
    for a in atoms.iter_mut() {
        a.fmax.clear();
        a.fmax.resize(ns, 0.0);
        for &s in &a.f.shells {
            let x = &a.f.x[a.f.place[s] * 3 * m..][..basis.shells[s].nfunc() * 3 * m];
            a.fmax[s] = x.iter().fold(0.0, |a, x| a.max(x.abs()));
            if all.place[s] == NOWHERE {
                all.push(basis, s);
            }
        }
        blocks.fmax.extend_from_slice(&a.fmax);
        a.g.clear(ns);
    }
    blocks.select(t, b, all, need, &mut OnBatch::default());
    // A pair takes F on one shell to G on the other.
    let sides = |pair: u32| {
        let p = &t.pairs[pair as usize];
        [(p.b, p.a, false), (p.a, p.b, true)].into_iter().take(if p.a == p.b { 1 } else { 2 })
    };
    for &(pair, at, _) in &blocks.pairs {
        for (from, to, _) in sides(pair) {
            for a in atoms.iter_mut().filter(|a| at * a.fmax[from] > need) {
                if a.g.place[to] == NOWHERE {
                    a.g.push(basis, to);
                }
            }
        }
    }
    let (x, groups) = (points(b), m / GROUP);
    for a in atoms.iter_mut() {
        a.g.x.clear();
        a.g.x.resize(3 * a.g.functions * m, 0.0);
        a.f32.clear();
        a.f32.extend(lanes(&a.f.x).iter().map(V::of));
        a.g32.clear();
        a.g32.resize(3 * a.g.functions * groups, V::default());
    }
    for &(pair, at, cutoff) in &blocks.pairs {
        let p = &t.pairs[pair as usize];
        p.integrals(basis, x, cutoff, &mut blocks.work, &mut blocks.ints);
        let single = at < SINGLE * cutoff;
        if single {
            ints.clear();
            ints.extend(blocks.ints.iter().map(V::of));
        }
        let (na, nb) = (basis.shells[p.a].nfunc(), basis.shells[p.b].nfunc());
        for (from, to, transposed) in sides(pair) {
            // Functions of G and F, and their steps in the integrals.
            let shape = if transposed { [(nb, 1), (na, nb)] } else { [(na, nb), (nb, 1)] };
            for a in atoms.iter_mut().filter(|a| at * a.fmax[from] > need) {
                let (f, g) = (a.f.place[from] * 3 * groups, a.g.place[to] * 3 * groups);
                if single {
                    contract(shape, groups, ints, &a.f32[f..], &mut a.g32[g..], |v| *v, |v, g| *g = v);
                } else {
                    let to: &mut [Lanes] = &mut a.g.x.as_chunks_mut().0[g..];
                    contract(shape, groups, &blocks.ints, &lanes(&a.f.x)[f..], to, |v| V(*v), |v, g| *g = v.0);
                }
            }
        }
    }
    for a in atoms {
        a.g.x.as_chunks_mut().0.iter_mut().zip(&a.g32).for_each(|(g, s)| s.add_to(g));
    }
}

/// G += A F of a pair of shells for the three directions; per side its functions and their step in the integrals.
#[inline(always)]
fn contract<T: Real, X>(
    [(nt, step_t), (nf, step_f)]: [(usize, usize); 2],
    groups: usize,
    ints: &[X],
    f: &[X],
    g: &mut [X],
    load: impl Fn(&X) -> V<T>,
    store: impl Fn(V<T>, &mut X),
) {
    let size = 3 * groups;
    for (i, g) in g.chunks_exact_mut(size).enumerate().take(nt) {
        for (at, g) in g.iter_mut().enumerate() {
            let mut s = load(g);
            for j in 0..nf {
                let a = load(&ints[(i * step_t + j * step_f) * groups + at % groups]);
                s = a.fma(load(&f[j * size + at]), s);
            }
            store(s, g);
        }
    }
}
