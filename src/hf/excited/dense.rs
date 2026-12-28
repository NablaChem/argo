//! `hf.exc.dense` and `hf.exc.dense.df`: excited states from the whole matrices A ± B.
//!
//! With M the number of excitations, A ± B take M² numbers each and their eigenvectors about 10 M³ operations, whatever
//! the number of states: for small molecules, or many states. TD-HF is one symmetric eigenproblem: with the Cholesky
//! factor A − B = L Lᵀ, Lᵀ (A + B) L T = ω² T, X + Y = L T / √ω and X − Y = (A + B)(X + Y)/ω.

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatRef, Side};

use super::moments::Moments;
use super::solvent::{self, Around, Costs};
use super::{Excited, Method, Spin, Wanted, degenerate, with_degenerate};
use crate::hf::ScfResult;
use crate::hf::linalg::eigh;
use crate::hf::{jk_df, mo_ints};
use crate::input::Reference;
use crate::integrals::Basis;
use crate::papers::{Paper, used};
use crate::planner::{Edge, Eri, EriLayout, Estimate, Kind, Model, PlanCtx, RunCtx, Shape, Value};

/// The two-electron integrals of A ± B over orbitals.
pub struct Integrals {
    /// (ai|bj) for channels σ ≤ τ, at σ + τ: rows a + n_v i of σ, columns b + n_v j of τ.
    pub coulomb: Vec<Mat<f64>>,
    /// (ab|ij) of every channel: rows a + n_v b, columns i + n_o j.
    pub exchange: Vec<Mat<f64>>,
}

/// Empty and occupied orbitals of every channel.
type Sizes = Vec<(usize, usize)>;

fn sizes(r: &ScfResult) -> Sizes {
    r.channels().iter().map(|&(c, no)| (c.ncols() - no, no)).collect()
}

/// A + B and A − B (the latter without its zero blocks between spins) for states of `spin`.
pub(super) fn matrices(r: &ScfResult, ints: &Integrals, spin: Spin) -> (Mat<f64>, Mat<f64>) {
    let sizes = sizes(r);
    let starts: Vec<usize> = sizes
        .iter()
        .scan(0, |s, &(nv, no)| {
            let start = *s;
            *s += nv * no;
            Some(start)
        })
        .collect();
    let m = sizes.iter().map(|&(nv, no)| nv * no).sum();
    let (mut plus, mut minus) = (Mat::<f64>::zeros(m, m), Mat::<f64>::zeros(m, m));
    let j = 2.0 * spin.coulomb();
    let energies = r.channel_energies();
    for (s, &(nv, no)) in sizes.iter().enumerate() {
        let (w, v, s0) = (&ints.coulomb[2 * s], &ints.exchange[s], starts[s]);
        let e = &energies[s];
        for j2 in 0..no {
            for b in 0..nv {
                let col = b + nv * j2;
                for i in 0..no {
                    for a in 0..nv {
                        let direct = v[(a + nv * b, i + no * j2)];
                        // (aj|ib).
                        let crossed = w[(a + nv * j2, b + nv * i)];
                        let gap = if a == b && i == j2 { e[no + a] - e[i] } else { 0.0 };
                        let row = a + nv * i;
                        plus[(s0 + row, s0 + col)] = gap + j * w[(row, col)] - direct - crossed;
                        minus[(s0 + row, s0 + col)] = gap - direct + crossed;
                    }
                }
            }
        }
    }
    if let [s0, t0] = starts[..] {
        let w = &ints.coulomb[1];
        for col in 0..w.ncols() {
            for row in 0..w.nrows() {
                plus[(s0 + row, t0 + col)] = j * w[(row, col)];
                plus[(t0 + col, s0 + row)] = j * w[(row, col)];
            }
        }
    }
    (plus, minus)
}

/// ω² below this (hartree²) is a zero mode: a rotation of a solution of broken symmetry, or its mirror image on
/// the other side of zero, and no excitation.
pub(super) const ZERO: f64 = 1e-7;
/// The same in a solvent in equilibrium, whose surface gives rotations a small curvature of either sign (a hole in one of
/// two orbitals of the same energy, in small radicals in water: up to 2e-7).
const ZERO_IN_SOLVENT: f64 = 1e-6;

/// ω² below this is a zero mode of the solution `r`.
pub(super) fn zero(r: &ScfResult) -> f64 {
    if r.solvent.is_some() { ZERO_IN_SOLVENT } else { ZERO }
}

/// All solutions of A ± B: energies, X + Y and X − Y as columns, and how many have no real energy. ω² below `zero` is none.
pub fn solve(
    plus: &Mat<f64>,
    minus: &Mat<f64>,
    method: Method,
    spin: Spin,
    zero: f64,
) -> Result<(Vec<f64>, Mat<f64>, Mat<f64>, usize), String> {
    let par = faer::get_global_parallelism();
    if method == Method::Cis {
        let (e, x) = eigh(&((plus + minus) * faer::Scale(0.5)));
        return Ok((e, x.clone(), x, 0));
    }
    let l = match minus.llt(Side::Lower) {
        Ok(f) => f.L().to_owned(),
        Err(_) => return Err(COMPLEX.into()),
    };
    let m = plus.nrows();
    let mut t = Mat::<f64>::zeros(m, m);
    matmul(t.as_mut(), Accum::Replace, plus, &l, 1.0, par);
    let mut s = Mat::<f64>::zeros(m, m);
    matmul(s.as_mut(), Accum::Replace, l.transpose(), &t, 1.0, par);
    let (w2, u) = eigh(&s);
    let unstable = w2.iter().filter(|w| **w < -zero).count();
    if unstable > 0 && spin != Spin::Triplet {
        return Err(NO_MINIMUM.into());
    }
    let first = w2.iter().filter(|w| **w < zero).count();
    let e: Vec<f64> = w2[first..].iter().map(|w| w.sqrt()).collect();
    let u = u.subcols(first, m - first);
    let (mut xpy, mut xmy) = (Mat::<f64>::zeros(m, m - first), Mat::<f64>::zeros(m, m - first));
    matmul(xpy.as_mut(), Accum::Replace, &l, u, 1.0, par);
    matmul(xmy.as_mut(), Accum::Replace, &t, u, 1.0, par);
    for (k, e) in e.iter().enumerate() {
        xpy.col_as_slice_mut(k).iter_mut().for_each(|x| *x /= e.sqrt());
        xmy.col_as_slice_mut(k).iter_mut().for_each(|x| *x /= e * e.sqrt());
    }
    Ok((e, xpy, xmy, unstable))
}

/// Why there are no states: A − B is not positive definite.
pub const COMPLEX: &str = "TD-HF is not valid here: the Hartree-Fock solution is unstable, complex orbitals have a lower \
                           energy, so no state has a well-defined energy. CIS (method \"cis\") still has one";
/// The same: A + B of the solution's own kind is not.
pub const NO_MINIMUM: &str = "TD-HF is not valid here: the Hartree-Fock solution is not a minimum of the energy, so its \
                              excitations are not those of the ground state. CIS (method \"cis\") still gives states \
                              relative to this solution";

/// The states `wanted` from the integrals over orbitals.
fn states(r: &ScfResult, ints: &Integrals, moments: &Moments, wanted: Wanted) -> Result<Excited, String> {
    let sizes = sizes(r);
    used(&[Paper::Casida1995]);
    let same = degenerate(r);
    let mut out =
        Excited { method: wanted.method, states: Vec::new(), unstable: 0, same, model: r.model, speed: wanted.speed };
    for &spin in wanted.spins.each() {
        // (One spin at most has a part of the solvent in its matrices, which is not needed any more when they are solved.)
        let around = if spin.coulomb() == 0.0 { None } else { Around::of(r, &wanted) };
        let (mut plus, minus) = matrices(r, ints, spin);
        if let Some(around) = around {
            around.add_to_matrix(r, spin, &mut plus);
        }
        let (e, xpy, xmy, unstable) = solve(&plus, &minus, wanted.method, spin, zero(r))?;
        out.unstable += unstable;
        let per_channel = |x: &Mat<f64>, k: usize| {
            let mut x = x.col_as_slice(k);
            sizes
                .iter()
                .map(|&(nv, no)| {
                    let (own, rest) = x.split_at(nv * no);
                    x = rest;
                    Mat::from_fn(nv, no, |a, i| own[a + nv * i])
                })
                .collect::<Vec<_>>()
        };
        let state = |k: usize| moments.state(spin, e[k], per_channel(&xpy, k), per_channel(&xmy, k));
        out.states.extend((0..with_degenerate(&e, wanted.count, same)).map(state));
    }
    out.states.sort_by(|a, b| a.energy.total_cmp(&b.energy));
    Ok(out)
}

/// `hf.exc.dense` (exact) and `hf.exc.dense.df` (with the fitted integrals the SCF kept).
pub struct Dense {
    pub fitting: bool,
}

/// The estimate of a task from its inputs: the task, Molecule, Basis, Scf and, for `fitting`, Eri.
pub(super) fn estimate(fitting: bool, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
    let [
        task,
        _,
        Shape::Basis { screened_pair_work: w, .. },
        Shape::Scf { nbf, nmo, nocc, reference, model, field, .. },
        eri @ ..,
    ] = inputs
    else {
        return None;
    };
    if *model != if fitting { Model::HF_FITTED } else { Model::HF_EXACT } {
        return None;
    }
    let channels = if *reference == Reference::Restricted { 1.0 } else { 2.0 };
    let (n, no, nv) = (*nbf as f64, *nocc as f64, (*nmo - *nocc) as f64);
    let m = channels * nv * no;
    let spins = if let Shape::StatesWanted(w) = task { w.spins.each().len() } else { 1 };
    // Per spin: matrices, Cholesky factor, products and eigenvectors.
    // (Of the response to a magnetic field: one Cholesky factor.)
    let each = if matches!(task, Shape::MagneticField { .. }) { 1.0 / 3.0 } else { EIGENVECTORS };
    let solve = spins as f64 * each * m * m * m;
    let (flops, ints, made) = match eri {
        [] => {
            // One pass over all quartets; the half-transformed integrals as rows and as a matrix.
            let columns = channels * no * (nv + no);
            let flops = channels * 2.0 * n * n * n * n * no + columns * 2.0 * n * n * (no + nv);
            (flops, crate::integrals::SECONDS_PER_WORK2 * w * w, n * (n + 1.0) * columns)
        }
        [Shape::Eri(e)] if e.layout == EriLayout::Df => {
            let naux = e.aux as f64;
            let flops = naux * (channels * 4.0 * n * n * n + 2.0 * m * m + channels * 2.0 * (nv * no).powi(2));
            (flops, 0.0, channels * naux * (n - no) * (n + no))
        }
        _ => return None,
    };
    let flop = |x: f64| crate::integrals::SECONDS_PER_FLOP * x;
    // (ai|bj) and (ab|ij) next to what makes them, then to A ± B and the matrices of the solution.
    let held = m * m + channels * (nv * no).powi(2);
    let solution = if matches!(task, Shape::StatesWanted(_)) { 9.5 } else { 7.0 };
    let around = match (task, field) {
        (Shape::StatesWanted(w), Some(field)) => {
            solvent::of_matrix(w, field, (*nmo - *nocc, *nocc, channels as usize), ctx.cores())
        }
        (Shape::Light(_), Some(field)) => {
            let of = super::dynamic::excited(channels == 1.0);
            solvent::of_matrix(&of, field, (*nmo - *nocc, *nocc, channels as usize), ctx.cores())
        }
        _ => Costs::default(),
    };
    let cost = Estimate {
        time_s: 1e-4
            + around.time_s
            + crate::par::wall_time(ints + flop(flops), ctx.cores(), 0.6)
            + crate::par::wall_time(flop(solve), ctx.cores(), EFFICIENCY_EIGENVECTORS),
        // (The solvent's part comes when there is A ± B, before the solution.)
        memory_bytes: (8 * (made + held).max(held + solution * m * m) as u64)
            .max(8 * held as u64 + around.first)
            .max(8 * (held + 2.0 * m * m) as u64 + around.bytes),
        disk_bytes: 0,
    };
    let shape = match task {
        Shape::StatesWanted(w) => Shape::Property { numbers: w.count * spins * 2 * m as usize, model: *model },
        Shape::Light(wavelengths) => super::dynamic::shape(m, m, *wavelengths, *model),
        Shape::MagneticField { .. } => super::magnetic_response::shape(m, *model),
        _ => return None,
    };
    Some((cost, shape))
}

impl Edge for Dense {
    fn id(&self) -> &'static str {
        if self.fitting { "hf.exc.dense.df" } else { "hf.exc.dense" }
    }

    fn inputs(&self) -> &'static [Kind] {
        const EXACT: &[Kind] = &[Kind::StatesWanted, Kind::Molecule, Kind::Basis, Kind::Scf];
        const FITTED: &[Kind] = &[Kind::StatesWanted, Kind::Molecule, Kind::Basis, Kind::Scf, Kind::Eri];
        if self.fitting { FITTED } else { EXACT }
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        Some(self.inputs())
    }

    fn output(&self) -> Kind {
        Kind::ExcitedStates
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        estimate(self.fitting, inputs, ctx)
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [Value::StatesWanted(wanted), mol, basis, Value::Scf(r), eri @ ..] = inputs else { unreachable!() };
        r.without_functional()?;
        let (mol, basis) = (mol.molecule(), basis.basis());
        let ints = integrals(ctx, basis, r, eri)?;
        Ok(states(r, &ints, &Moments::new(mol, basis, r), *wanted)?.finish(ctx))
    }
}

/// The integrals over orbitals: from the fitted ones `eri`, or exact.
pub(super) fn integrals(ctx: &mut RunCtx, basis: &Basis, r: &ScfResult, eri: &[&Value]) -> Result<Integrals, String> {
    let (t, channels) = (std::time::Instant::now(), r.channels());
    let ints = match eri {
        [Value::Eri(Eri::Df(t))] => fitted(&jk_df::orbital_integrals(t, &channels)?, t.naux, &sizes(r)),
        _ => mo_ints::excitations(basis, &channels),
    };
    ctx.progress(&format!("  MO integrals {:.2} s", t.elapsed().as_secs_f64()));
    Ok(ints)
}

/// Operations of the eigenvectors and the products around them, per M³.
const EIGENVECTORS: f64 = 20.0;
/// Share of every further core that eigenvectors put to use.
pub(super) const EFFICIENCY_EIGENVECTORS: f64 = 0.22;

/// The integrals from C_σᵀ B^P C_σ (nmo × nmo per auxiliary function) of every channel.
fn fitted(b: &[Vec<f64>], naux: usize, sizes: &Sizes) -> Integrals {
    let par = faer::get_global_parallelism();
    let block = |s: usize, (p0, np): (usize, usize), (q0, nq): (usize, usize)| {
        let nmo = sizes[s].0 + sizes[s].1;
        Mat::from_fn(np * nq, naux, |pq, aux| b[s][(aux * nmo + q0 + pq / np) * nmo + p0 + pq % np])
    };
    let product = |a: MatRef<f64>, b: MatRef<f64>| {
        let mut out = Mat::zeros(a.nrows(), b.nrows());
        matmul(out.as_mut(), Accum::Replace, a, b.transpose(), 1.0, par);
        out
    };
    let vo: Vec<Mat<f64>> = sizes.iter().enumerate().map(|(s, &(nv, no))| block(s, (no, nv), (0, no))).collect();
    let mut coulomb = Vec::new();
    for t in 0..vo.len() {
        coulomb.extend((0..=t).map(|s| product(vo[s].as_ref(), vo[t].as_ref())));
    }
    drop(vo);
    let of = |(s, &(nv, no)): (usize, &(usize, usize))| {
        product(block(s, (no, nv), (no, nv)).as_ref(), block(s, (0, no), (0, no)).as_ref())
    };
    Integrals { coulomb, exchange: sizes.iter().enumerate().map(of).collect() }
}
