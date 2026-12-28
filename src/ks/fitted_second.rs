//! Second derivatives of fitted J at a fixed density, and the derivatives of its matrix, without anything that only
//! exchange needs: no integral meets an orbital.
//!
//! With d_P = Σ (P|μν) D_μν, V the metric, c = V⁻¹ d and E = ½ dᵀ c (notation of `hf/df_derivs.rs`),
//!
//!   E^{xy} = Σ (P|μν)^{xy} c_P D_μν − ½ cᵀ V^{xy} c + u^xᵀ V⁻¹ u^y,   u^x = d^x − V^x c,
//!   J^x_μν = Σ_P (P|μν)^x c_P + Σ_P (P|μν) (V⁻¹ u^x)_P.
//!
//! The derivatives of the integrals are contracted at once. For J^x it is enough to know, for the fitting functions of
//! each atom A in turn, R^A_k,μν = Σ_{P∈A} c_P ∂(P|μν)/∂(centre of μ)_k: three matrices, whatever the number of atoms. A
//! coordinate x = (B, k) gets the rows of the functions on B of Σ_A R^A_k and, as the fitting functions of an atom move
//! against those of all others, −R^B_k, both with their transposes.

use faer::linalg::matmul::matmul;
use faer::linalg::triangular_solve::{solve_lower_triangular_in_place, solve_upper_triangular_in_place};
use faer::{Accum, Mat};

use crate::hf::derivs::add_hessian;
use crate::integrals::deriv::{self, Work};
use crate::integrals::{Basis, DfDirect, fitted_coulomb};
use crate::papers::{Paper, used};

/// Shell pairs with a shell of fitting functions that make a parallel work item.
const TASK: usize = 64;

/// Sums of a core.
struct Sums {
    /// Second derivatives.
    h: Vec<f64>,
    /// R^A, row by row.
    r: Vec<f64>,
    /// d^x of the fitting functions of the atom, coordinate by coordinate.
    d: Vec<f64>,
    work: Work,
    gamma: Vec<f64>,
    first: Vec<f64>,
}

/// Bytes on `cores` for `n` functions, `naux` fitting functions and `nx` coordinates, with `together` matrices J^x at
/// a time.
pub(super) fn bytes(n: u64, naux: u64, nx: u64, together: u64, cores: u64) -> u64 {
    let fixed = 2 * nx * naux + 2 * nx * nx;
    let first = 6 * n * n + cores * (3 * n * n + nx * nx + naux * nx);
    let last = together * n * n * (cores + 3) / 2;
    8 * (fixed + first.max(last))
}

/// The second derivatives of J's energy at the fixed density `d`, with those integrals left out that are below
/// `threshold`. `fock` gets parts of the derivatives of its matrix, for each coordinate one or more: J^x is their sum.
/// `together`: how many of these are made in a pass over the integrals.
pub(super) fn second_derivatives(
    t: &DfDirect,
    d: &Mat<f64>,
    natm: usize,
    threshold: f64,
    together: usize,
    fock: &mut dyn FnMut(usize, &Mat<f64>),
) -> Mat<f64> {
    used(&[Paper::Whitten1973, Paper::Dunlap1979, Paper::Vahtras1993]);
    let (n, naux, nx) = (t.basis.nbf, t.naux, 3 * natm);
    let c = crate::integrals::fit_densities(t, &[d]);
    let c = c.col_as_slice(0);
    let of_atom = |a: usize| (0..t.ap.len()).filter(move |&p| t.aatom[p] == a);
    let mut h = vec![0.0; nx * nx];
    let mut u = Mat::<f64>::zeros(naux, nx);
    let mut r_all = vec![0.0; 3 * n * n];
    for a in 0..natm {
        // Where the fitting functions of the atom are among each other.
        let mut size = 0;
        let mut shells = Vec::new();
        for p in of_atom(a) {
            shells.push((p, size));
            size += t.nf(p);
        }
        let mut tasks: Vec<(usize, usize, Vec<usize>)> = Vec::new();
        for &(p, at) in &shells {
            let kept: Vec<usize> =
                t.kept(p).filter(|&ib| t.orbital.pairs()[ib].bound * t.qaux[p] >= threshold).collect();
            tasks.extend(kept.chunks(TASK).map(|k| (p, at, k.to_vec())));
        }
        let sums = crate::par::accumulate(
            tasks.len(),
            || Sums {
                h: vec![0.0; nx * nx],
                r: vec![0.0; 3 * n * n],
                d: vec![0.0; size * nx],
                work: Work::default(),
                gamma: Vec::new(),
                first: Vec::new(),
            },
            |s, i| {
                let (p, at, pairs) = &tasks[i];
                pairs.iter().for_each(|&ib| of_block(t, c, d, ib, *p, (*at, size), s));
            },
            |a, b| {
                crate::par::add_into(&mut a.h, &b.h);
                crate::par::add_into(&mut a.r, &b.r);
                crate::par::add_into(&mut a.d, &b.d);
            },
        );
        crate::par::add_into(&mut h, &sums.h);
        crate::par::add_into(&mut r_all, &sums.r);
        for &(p, at) in &shells {
            for x in 0..nx {
                let of = &sums.d[x * size + at..][..t.nf(p)];
                u.col_as_slice_mut(x)[t.astart[p]..][..t.nf(p)].copy_from_slice(of);
            }
        }
        for (k, r) in sums.r.chunks_exact(n * n).enumerate() {
            fock(3 * a + k, &Mat::from_fn(n, n, |i, j| -r[i * n + j] - r[j * n + i]));
        }
    }
    for (a, functions) in functions(&t.basis, natm).into_iter().enumerate() {
        for (k, r) in r_all.chunks_exact(n * n).enumerate() {
            let of = |i: usize, j: usize| if functions.contains(&i) { r[i * n + j] } else { 0.0 };
            fock(3 * a + k, &Mat::from_fn(n, n, |i, j| of(i, j) + of(j, i)));
        }
    }
    drop(r_all);
    metric(t, c, natm, &mut h, &mut u);
    let par = faer::get_global_parallelism();
    let mut hessian = Mat::from_fn(nx, nx, |x, y| h[x * nx + y]);
    solve_lower_triangular_in_place(t.l.as_ref(), u.as_mut(), par);
    matmul(hessian.as_mut(), Accum::Add, u.transpose(), &u, 1.0, par);
    solve_upper_triangular_in_place(t.l.transpose(), u.as_mut(), par);
    for x0 in (0..nx).step_by(together.max(1)) {
        let part = u.subcols(x0, together.max(1).min(nx - x0)).to_owned();
        fitted_coulomb(t, &part).iter().enumerate().for_each(|(x, j)| fock(x0 + x, j));
    }
    hessian
}

/// The functions on every atom, one after the other in the order of the shells.
fn functions(basis: &Basis, natm: usize) -> Vec<std::ops::Range<usize>> {
    let mut out = vec![0..0; natm];
    for s in &basis.shells {
        let (first, end) = (s.start, s.start + s.nfunc());
        let of = &mut out[s.atom];
        *of = if of.end == of.start { first..end } else { of.start.min(first)..of.end.max(end) };
    }
    assert_eq!(out.iter().map(|r| r.len()).sum::<usize>(), basis.nbf, "functions of an atom one after the other");
    out
}

/// The integrals of orbital pair `ib` with shell `p` of fitting functions, which are those from `at.0` on of the `at.1` on
/// its atom.
fn of_block(t: &DfDirect, c: &[f64], d: &Mat<f64>, ib: usize, p: usize, at: (usize, usize), s: &mut Sums) {
    let (n, nx) = (t.basis.nbf, s.d.len() / at.1);
    let (pi, nf) = (&t.orbital.pairs()[ib], t.nf(p));
    let (c, one) = (&c[t.astart[p]..][..nf], pi.a == pi.b);
    let degeneracy = if one { 1.0 } else { 2.0 };
    let density = |ij: usize| degeneracy * d[(pi.start_a + ij / pi.nfb, pi.start_b + ij % pi.nfb)];
    s.gamma.clear();
    s.gamma.extend((0..pi.nfa * pi.nfb).flat_map(|ij| c.iter().map(move |c| density(ij) * c)));
    let atoms = [t.basis.shells[pi.a].atom, t.basis.shells[pi.b].atom, t.aatom[p], t.aatom[p]];
    let h9 = deriv::second_contracted_and_first(t.orbital.pair(ib), &t.ap[p], &s.gamma, &mut s.work, &mut s.first);
    add_hessian(&mut s.h, nx, &h9, &atoms);
    let size = pi.nfa * pi.nfb * nf;
    let mut sum = [0.0; 16];
    let mut long = Vec::new();
    for (centre, k) in (0..2).flat_map(|c| (0..3).map(move |k| (c, k))) {
        let first = &s.first[(3 * centre + k) * size..][..size];
        // d^x: the fitting functions move against both others.
        let sum = if nf <= sum.len() {
            sum.fill(0.0);
            &mut sum[..nf]
        } else {
            long.clear();
            long.resize(nf, 0.0);
            &mut long[..]
        };
        for (ij, of) in first.chunks_exact(nf).enumerate() {
            let x = density(ij);
            sum.iter_mut().zip(of).for_each(|(s, v)| *s += x * v);
            // R: a block within one shell has both orders already.
            if centre == 0 || !one {
                let (i, j) = (pi.start_a + ij / pi.nfb, pi.start_b + ij % pi.nfb);
                let at = if centre == 0 { i * n + j } else { j * n + i };
                s.r[k * n * n + at] += of.iter().zip(c).map(|(v, c)| v * c).sum::<f64>();
            }
        }
        for (atom, sign) in [(atoms[centre], 1.0), (atoms[2], -1.0)] {
            let of = &mut s.d[(3 * atom + k) * at.1 + at.0..][..nf];
            of.iter_mut().zip(&*sum).for_each(|(d, s)| *d += sign * s);
        }
    }
}

/// The metric's part: −½ cᵀ V^{xy} c to `h`, and −V^x c to `u`.
fn metric(t: &DfDirect, c: &[f64], natm: usize, h: &mut [f64], u: &mut Mat<f64>) {
    let (naux, nx) = (t.naux, 3 * natm);
    let (second, first, ..) = crate::par::accumulate(
        t.ap.len(),
        || (vec![0.0; nx * nx], vec![0.0; naux * nx], Work::default(), Vec::new(), Vec::new()),
        |(h, u, w, gamma, d1), p| {
            let (nf, ap) = (t.nf(p), t.aatom[p]);
            let cp = &c[t.astart[p]..][..nf];
            for q in 0..=p {
                let (nq, aq) = (t.nf(q), t.aatom[q]);
                let cq = &c[t.astart[q]..][..nq];
                // Two of one atom move together.
                if ap == aq {
                    continue;
                }
                gamma.clear();
                gamma.extend(cp.iter().flat_map(|x| cq.iter().map(move |y| -x * y)));
                let h9 = deriv::second_contracted_and_first(&t.ap[p], &t.ap[q], gamma, w, d1);
                add_hessian(h, nx, &h9, &[ap, ap, aq, aq]);
                for k in 0..3 {
                    let v = &d1[k * nf * nq..][..nf * nq];
                    for (i, v) in v.chunks_exact(nq).enumerate() {
                        for (j, v) in v.iter().enumerate() {
                            for (atom, sign) in [(ap, -1.0), (aq, 1.0)] {
                                let u = &mut u[(3 * atom + k) * naux..][..naux];
                                u[t.astart[p] + i] += sign * v * cq[j];
                                u[t.astart[q] + j] += sign * v * cp[i];
                            }
                        }
                    }
                }
            }
        },
        |a, b| {
            crate::par::add_into(&mut a.0, &b.0);
            crate::par::add_into(&mut a.1, &b.1);
        },
    );
    crate::par::add_into(h, &second);
    for (x, part) in first.chunks_exact(naux).enumerate() {
        crate::par::add_into(u.col_as_slice_mut(x), part);
    }
}
