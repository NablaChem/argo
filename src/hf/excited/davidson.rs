//! The lowest excited states from products of A ± B with trial vectors: Davidson's method on blocks of vectors.
//!
//! X + Y and X − Y are expanded in one orthonormal space V (Olsen, Jensen, Jørgensen, J. Comput. Phys. 74, 265 (1988);
//! Stratmann, Scuseria, Frisch, J. Chem. Phys. 109, 8218 (1998)). The small matrices Vᵀ(A ± B)V are solved as the whole
//! ones are (`dense.rs`), so what the instabilities of the solution mean is said in one place; if A − B is positive
//! definite, so is every projection of it. The residuals of each state, divided by a model of A (`model.rs`)
//! ∓ ω, extend the space.
//!
//! A space can hide a state: it holds the symmetries of its vectors only, and the states found converge without the
//! one missed. So a few more states than asked for are followed, and a probe without any symmetry starts along with them.
//! The lowest solution that comes from it and is none of the states followed is improved as well, until its energy is
//! above those of the states by more than its residual.

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatRef};

use super::dense::solve;
use super::model::{Solved, away};
use super::{Method, SPLIT, Spin, with_degenerate};
use crate::hf::linalg::eigh;
use crate::papers::{Paper, used};
use crate::planner::Accuracy;

/// The two-electron parts of (A + B) b and (A − B) b for every column of b; for CIS of A b, and an empty matrix.
/// The second argument: whether on the fine grid, for routes that have two.
pub type Products<'a> = dyn FnMut(&Mat<f64>, bool) -> Result<[Mat<f64>; 2], String> + 'a;

/// What is looked for.
#[derive(Clone, Copy)]
pub struct Search {
    pub method: Method,
    pub spin: Spin,
    pub count: usize,
    /// The largest norm of a residual left. Energies are quadratic in it, amplitudes linear.
    pub residual: f64,
    /// Search with the coarse grid, and go to the fine one at this residual: about the difference between them.
    pub coarse: Option<f64>,
    /// States closer than this (hartree) are degenerate.
    pub same: f64,
    /// ω² below this (hartree²) is a zero mode and no state.
    pub zero: f64,
}

/// States found: energies, X + Y and X − Y as columns, how many have no real energy, and the products made.
pub struct Found {
    pub energies: Vec<f64>,
    pub plus: Mat<f64>,
    pub minus: Mat<f64>,
    pub unstable: usize,
    /// Products made, and those of them on the fine grid if there are two.
    pub products: usize,
    pub fine: usize,
    pub iterations: usize,
}

/// The largest residual left, by accuracy.
pub fn residual(accuracy: Accuracy) -> f64 {
    match accuracy {
        Accuracy::Spectroscopic => 1e-6,
        Accuracy::Chemical => 1e-5,
        Accuracy::Screening => 1e-4,
    }
}

/// States followed besides those asked for; they only have to converge to [`GUARD_RESIDUAL`].
pub fn guards(count: usize) -> usize {
    2 + count / 4
}
const GUARD_RESIDUAL: f64 = 3e-2;
/// Distance of a state from the others for the bound of its error.
const SEPARATION: f64 = 0.05;
/// The least part of a solution that comes from the probe for it to be the probe's.
const PROBED: f64 = 0.3;
/// Iterations after which the search does not go on for the probe alone.
const PROBE_ITERATIONS: usize = 8;
const MAX_ITERATIONS: usize = 100;
/// A new direction of which less than this is left outside of the space adds nothing.
const DEPENDENT: f64 = 1e-6;

/// Trial vectors held at most for `count` states of `method`.
pub fn vectors(method: Method, count: usize) -> usize {
    let each = if method == Method::Cis { 1 } else { 2 };
    each * 8 * (count + guards(count)) + 20
}

fn times(a: MatRef<f64>, b: MatRef<f64>) -> Mat<f64> {
    let mut out = Mat::zeros(a.nrows(), b.ncols());
    matmul(out.as_mut(), Accum::Replace, a, b, 1.0, faer::get_global_parallelism());
    out
}

pub(super) fn append(a: &mut Mat<f64>, b: &Mat<f64>) {
    let (m, k) = (a.ncols(), b.ncols());
    a.resize_with(b.nrows(), m + k, |i, j| b[(i, j - m)]);
}

/// The part of the columns of `new` outside of the orthonormal `v`, orthonormal.
pub(super) fn orthonormal(v: &Mat<f64>, mut new: Mat<f64>) -> Mat<f64> {
    for x in 0..new.ncols() {
        let norm = new.col(x).norm_l2();
        new.col_as_slice_mut(x).iter_mut().for_each(|x| *x /= norm.max(1e-300));
    }
    for _ in 0..2 {
        let inside = times(v.transpose(), new.as_ref());
        new -= times(v.as_ref(), inside.as_ref());
        // Principal directions of what is left: no column is preferred, and dependent ones drop out.
        let (s, u) = eigh(&times(new.transpose(), new.as_ref()));
        let kept: Vec<usize> = (0..s.len()).filter(|&k| s[k] > DEPENDENT * DEPENDENT).collect();
        let u = Mat::from_fn(u.nrows(), kept.len(), |i, k| u[(i, kept[k])] / s[kept[k]].sqrt());
        new = times(new.as_ref(), u.as_ref());
    }
    new
}

/// +1 or −1 from a fixed hash: without the symmetry of the molecule, and the same in every run.
fn sign(seed: usize, i: usize) -> f64 {
    let mut h = (seed as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (i as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 31;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    if (h >> 40) & 1 == 0 { 1.0 } else { -1.0 }
}

/// The expansion: vectors, their products with A + B (or A) and A − B, and the matrices of these between them.
struct Subspace {
    tdhf: bool,
    v: Mat<f64>,
    p: [Mat<f64>; 2],
    m: [Mat<f64>; 2],
    /// Whether a vector comes from the probe.
    probed: Vec<bool>,
}

impl Subspace {
    /// Adds the orthonormal vectors `new` with their products.
    fn extend(&mut self, new: &Mat<f64>, made: [Mat<f64>; 2], probed: &[bool]) {
        let old = self.v.ncols();
        append(&mut self.v, new);
        self.probed.extend(probed);
        for ((p, m), made) in self.p.iter_mut().zip(&mut self.m).zip(&made).take(1 + usize::from(self.tdhf)) {
            append(p, made);
            // Below the diagonal: a new vector with the products of all up to it. (Those of the first vectors can be
            // better than the others, see `refine`.)
            let below = times(new.transpose(), p.as_ref());
            let of = |i: usize, j: usize| below[(i - old, j)];
            m.resize_with(p.ncols(), p.ncols(), |i, j| match (i >= old, j >= old) {
                (true, true) => 0.5 * (of(i, j) + of(j, i)),
                (true, false) => of(i, j),
                _ => of(j, i),
            });
        }
    }

    /// Goes to the combinations `y` (orthonormal columns) of the vectors.
    fn rotate(&mut self, y: &Mat<f64>) {
        self.v = times(self.v.as_ref(), y.as_ref());
        for k in 0..1 + usize::from(self.tdhf) {
            self.p[k] = times(self.p[k].as_ref(), y.as_ref());
            self.m[k] = y.transpose() * (&self.m[k] * y);
        }
    }
}

/// The products of `b` with the whole matrices: with the orbital energy differences.
fn with_gaps(mut made: [Mat<f64>; 2], b: &Mat<f64>, gaps: &[f64]) -> [Mat<f64>; 2] {
    for out in &mut made {
        for k in 0..out.ncols() {
            let b = b.col_as_slice(k);
            out.col_as_slice_mut(k).iter_mut().zip(b).zip(gaps).for_each(|((o, b), g)| *o += g * b);
        }
    }
    made
}

/// The lowest states with the orbital energy differences `gaps`. With a `model` of A they start from its solutions and
/// are corrected with it, else with the orbital energy differences alone.
pub fn lowest(gaps: &[f64], search: Search, model: Option<&Solved>, products: &mut Products) -> Result<Found, String> {
    used(&[Paper::Davidson1975, Paper::Olsen1988, Paper::Stratmann1998]);
    let Search { method, spin, count, residual, coarse, same: apart, zero } = search;
    let (m, tdhf) = (gaps.len(), method == Method::Tdhf);
    let followed = (count + guards(count)).min(m);
    let limit = vectors(method, count);

    let start = match model {
        Some(model) => model.lowest(followed, m),
        None => {
            // Those of the same gap (degenerate orbitals) come together.
            let mut order: Vec<usize> = (0..m).collect();
            order.sort_by(|&a, &b| gaps[a].total_cmp(&gaps[b]));
            let last = gaps[order[(followed + 2).min(m) - 1]] + 1e-4;
            let n = order.iter().take_while(|&&i| gaps[i] <= last).count();
            Mat::from_fn(m, n, |i, k| f64::from(u8::from(order[k] == i)))
        }
    };
    let none = || Mat::<f64>::zeros(m, 0);
    let mut new = orthonormal(&none(), start);
    // The excitations of small gaps weigh more.
    let probe = Mat::from_fn(m, 1, |i, _| sign(0, i) / gaps[i].max(1e-2).powi(2));
    let probe = orthonormal(&new, probe);
    let mut origin = [vec![false; new.ncols()], vec![true; probe.ncols()]].concat();
    append(&mut new, &probe);
    let mut space =
        Subspace { tdhf, v: none(), p: [none(), none()], m: [Mat::zeros(0, 0), Mat::zeros(0, 0)], probed: Vec::new() };
    // The solutions of the iteration before, in the vectors it had.
    let mut before: Option<Mat<f64>> = None;
    let (mut made, mut fine, mut on_coarse) = (0, 0, coarse.is_some());
    for iteration in 1..=MAX_ITERATIONS {
        if new.ncols() > 0 {
            space.extend(&new, with_gaps(products(&new, coarse.is_none())?, &new, gaps), &origin);
            made += new.ncols();
        }
        let size = space.v.ncols();
        let (e, yp, ym, unstable) = if tdhf {
            solve(&space.m[0], &space.m[1], method, spin, zero)?
        } else {
            let (e, y) = eigh(&space.m[0]);
            (e, y.clone(), y, 0)
        };
        let roots = followed.min(e.len());
        let from_probe = |k: &usize| {
            let part = |of: &dyn Fn(usize) -> bool| -> f64 {
                (0..size).filter(|&i| of(i)).map(|i| (yp[(i, *k)] + ym[(i, *k)]).powi(2)).sum()
            };
            part(&|i| space.probed[i]) > PROBED * part(&|_| true)
        };
        let probe = (roots..e.len()).find(from_probe);
        let looked_at: Vec<usize> = (0..roots).chain(probe).collect();
        let pick = |y: &Mat<f64>| Mat::from_fn(y.nrows(), looked_at.len(), |i, k| y[(i, looked_at[k])]);
        let (yp, ym) = (pick(&yp), pick(&ym));
        let e: Vec<f64> = looked_at.iter().map(|&k| e[k]).collect();
        let (xp, xm) = (times(space.v.as_ref(), yp.as_ref()), times(space.v.as_ref(), ym.as_ref()));
        let mut rp = times(space.p[0].as_ref(), yp.as_ref());
        let mut rm = if tdhf { times(space.p[1].as_ref(), ym.as_ref()) } else { none() };
        for k in 0..e.len() {
            let less = |r: &mut Mat<f64>, x: &Mat<f64>| {
                r.col_as_slice_mut(k).iter_mut().zip(x.col_as_slice(k)).for_each(|(r, x)| *r -= e[k] * x);
            };
            less(&mut rp, &xm);
            if tdhf {
                less(&mut rm, &xp);
            }
        }
        // (On the coarse grid by as much as the grids differ.)
        let same = match coarse {
            Some(difference) if on_coarse => difference,
            Some(_) => apart.max(SPLIT),
            None => apart,
        };
        let given = with_degenerate(&e[..roots], count, same);
        let last = e[count.min(roots) - 1] + same;
        let square = |k: usize| rp.col(k).squared_norm_l2() + if tdhf { rm.col(k).squared_norm_l2() } else { 0.0 };
        let residual = if on_coarse { residual.max(coarse.unwrap_or(0.0)) } else { residual };
        let need = |k: usize| match k {
            k if k < given => residual,
            // It may turn out to be degenerate with the last one asked for: the error of an energy is quadratic.
            k if k < roots && e[k] - square(k) / SEPARATION < last => residual,
            k if k < roots => residual.max(GUARD_RESIDUAL),
            // The probe: nothing if it is far enough above the states asked for.
            k if e[k] - square(k).sqrt() > e[given - 1] => f64::INFINITY,
            _ => residual.max(GUARD_RESIDUAL),
        };
        // Corrections: of X and, in TD-HF, of Y, each where its part of the residual matters.
        let (mut of_states, mut of_probe): (Vec<Vec<f64>>, Vec<Vec<f64>>) = Default::default();
        let correct = |to: &mut Vec<Vec<f64>>, r: Vec<f64>, need: f64, shift: f64| {
            if r.iter().map(|x| x * x).sum::<f64>().sqrt() > need {
                to.push(match model {
                    Some(model) => model.divide(&r, gaps, shift),
                    None => r.iter().zip(gaps).map(|(r, g)| r / away(g - shift)).collect(),
                });
            }
        };
        for k in 0..e.len() {
            let to = if k < roots { &mut of_states } else { &mut of_probe };
            let a = rp.col_as_slice(k);
            if !tdhf {
                correct(to, a.to_vec(), need(k), e[k]);
                continue;
            }
            // (Residuals of the sum and the difference: those of X and Y are halves of theirs.)
            let b = rm.col_as_slice(k);
            let half = |s: f64| a.iter().zip(b).map(|(a, b)| 0.5 * (a + s * b)).collect::<Vec<f64>>();
            correct(to, half(1.0), 0.7 * need(k), e[k]);
            correct(to, half(-1.0), 0.7 * need(k), -e[k]);
        }
        if unstable > 0 {
            // The states without an energy are counted by the negative eigenvalues of A + B, which have to be found too.
            let (l, y) = eigh(&space.m[0]);
            for k in 0..unstable {
                let y = y.subcols(k, 1);
                let r = times(space.p[0].as_ref(), y) - times(space.v.as_ref(), y) * faer::Scale(l[k]);
                correct(&mut of_states, r.col_as_slice(0).to_vec(), GUARD_RESIDUAL * l[k].abs(), l[k]);
            }
        }
        if of_states.is_empty() && iteration > PROBE_ITERATIONS {
            of_probe.clear();
        }
        let columns = |of: &[Vec<f64>]| Mat::from_fn(m, of.len(), |i, k| of[k][i]);
        let extend = |v: &Mat<f64>, of: Mat<f64>| if of.ncols() == 0 { of } else { orthonormal(v, of) };
        new = extend(&space.v, columns(&of_states));
        origin = vec![false; new.ncols()];
        if !of_probe.is_empty() {
            let mut all = space.v.clone();
            append(&mut all, &new);
            let more = extend(&all, columns(&of_probe));
            origin.resize(new.ncols() + more.ncols(), true);
            append(&mut new, &more);
        }
        // The solutions of both sums side by side: of the states in a range.
        let both = |range: std::ops::Range<usize>| {
            let part = |y: &Mat<f64>| y.subcols(range.start, range.len()).to_owned();
            let mut y = part(&yp);
            if tdhf {
                append(&mut y, &part(&ym));
            }
            y
        };
        let nothing = Mat::zeros(size, 0);
        if new.ncols() == 0 && on_coarse {
            // The states are small changes away from those of the fine grid. So only their own products are made on it:
            // what the others get wrong comes with the small weights of the others.
            on_coarse = false;
            let mut y = orthonormal(&nothing, both(0..given));
            let n = y.ncols();
            let rest = orthonormal(&y, Mat::identity(size, size));
            append(&mut y, &rest);
            space.rotate(&y);
            let states = space.v.subcols(0, n).to_owned();
            let rest = Subspace {
                tdhf,
                v: space.v.subcols(n, size - n).to_owned(),
                p: [0, 1].map(|k| if k == 0 || tdhf { space.p[k].subcols(n, size - n).to_owned() } else { none() }),
                m: [Mat::zeros(0, 0), Mat::zeros(0, 0)],
                probed: vec![false; size - n],
            };
            space = Subspace {
                v: none(),
                p: [none(), none()],
                m: [Mat::zeros(0, 0), Mat::zeros(0, 0)],
                probed: Vec::new(),
                tdhf,
            };
            space.extend(&states, with_gaps(products(&states, true)?, &states, gaps), &vec![false; n]);
            space.extend(&rest.v, rest.p, &rest.probed);
            (before, fine) = (None, n);
            continue;
        }
        if new.ncols() == 0 {
            let columns = |x: &Mat<f64>| x.subcols(0, given).to_owned();
            return Ok(Found {
                energies: e[..given].to_vec(),
                plus: columns(&xp),
                minus: columns(&xm),
                unstable,
                products: made,
                fine,
                iterations: iteration,
            });
        }
        let mut now = both(0..e.len());
        if size + new.ncols() > limit && size > 5 * now.ncols() / 2 && !(fine > 0) {
            // The space of the present states and those of the iteration before, which hold most of what the search
            // has learnt; their products are known.
            let mut kept = orthonormal(&nothing, both(0..roots));
            if let Some(before) = &before {
                let old =
                    Mat::from_fn(size, before.ncols(), |i, k| if i < before.nrows() { before[(i, k)] } else { 0.0 });
                let old = orthonormal(&kept, old);
                append(&mut kept, &old);
            }
            let mut probed = vec![false; kept.ncols()];
            if e.len() > roots {
                let probe = orthonormal(&kept, both(roots..e.len()));
                probed.resize(kept.ncols() + probe.ncols(), true);
                append(&mut kept, &probe);
            }
            space.rotate(&kept);
            space.probed = probed;
            now = kept.transpose() * now;
        }
        before = Some(now);
    }
    Err(format!("the excited states did not converge in {MAX_ITERATIONS} iterations"))
}
