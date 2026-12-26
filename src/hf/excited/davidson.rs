//! The lowest excited states from products of A ± B with trial vectors: Davidson's method on blocks of vectors.
//!
//! X + Y and X − Y are expanded in one orthonormal space V (Olsen, Jensen, Jørgensen, J. Comput. Phys. 74, 265 (1988);
//! Stratmann, Scuseria, Frisch, J. Chem. Phys. 109, 8218 (1998)). The small matrices Vᵀ(A ± B)V are solved as the whole
//! ones are (`dense.rs`), so what the instabilities of the solution mean is said in one place; if A − B is positive
//! definite, so is every projection of it. The residuals of each state, divided by the differences of orbital energies
//! ∓ ω, extend the space.
//!
//! A space can hide a state: it holds the symmetries of its vectors only, and the states found converge without the
//! one missed. So a few more states than asked for are followed, and a probe without any symmetry starts along with them.
//! The lowest solution that comes from it and is none of the states followed is improved as well, until its energy is
//! above those of the states by more than its residual.

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatRef};

use super::dense::solve;
use super::{Method, Spin, with_degenerate};
use crate::hf::linalg::eigh;
use crate::papers::{Paper, used};
use crate::planner::Accuracy;

/// The two-electron parts of (A + B) b and (A − B) b for every column of b; for CIS of A b, and an empty matrix.
pub type Products<'a> = dyn FnMut(&Mat<f64>) -> Result<[Mat<f64>; 2], String> + 'a;

/// What is looked for.
#[derive(Clone, Copy)]
pub struct Search {
    pub method: Method,
    pub spin: Spin,
    pub count: usize,
    /// The largest norm of a residual left. Energies are quadratic in it, amplitudes linear.
    pub residual: f64,
}

/// States found: energies, X + Y and X − Y as columns, how many have no real energy, and the products made.
pub struct Found {
    pub energies: Vec<f64>,
    pub plus: Mat<f64>,
    pub minus: Mat<f64>,
    pub unstable: usize,
    pub products: usize,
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
const MAX_ITERATIONS: usize = 100;
/// A new direction of which less than this is left outside of the space adds nothing.
const DEPENDENT: f64 = 1e-6;

/// Trial vectors held at most for `count` states of `method`.
pub fn vectors(method: Method, count: usize) -> usize {
    let each = if method == Method::Cis { 1 } else { 2 };
    each * 6 * (count + guards(count)) + 10
}

fn times(a: MatRef<f64>, b: MatRef<f64>) -> Mat<f64> {
    let mut out = Mat::zeros(a.nrows(), b.ncols());
    matmul(out.as_mut(), Accum::Replace, a, b, 1.0, faer::get_global_parallelism());
    out
}

fn append(a: &mut Mat<f64>, b: &Mat<f64>) {
    let (m, k) = (a.ncols(), b.ncols());
    a.resize_with(b.nrows(), m + k, |i, j| b[(i, j - m)]);
}

/// The part of the columns of `new` outside of the orthonormal `v`, orthonormal.
fn orthonormal(v: &Mat<f64>, mut new: Mat<f64>) -> Mat<f64> {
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

/// The lowest states with the orbital energy differences `gaps`, from the vectors `start` or else those of the
/// lowest gaps.
pub fn lowest(gaps: &[f64], search: Search, start: Option<Mat<f64>>, products: &mut Products) -> Result<Found, String> {
    used(&[Paper::Davidson1975, Paper::Olsen1988, Paper::Stratmann1998]);
    let Search { method, spin, count, residual } = search;
    let m = gaps.len();
    let followed = (count + guards(count)).min(m);
    let limit = vectors(method, count);
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| gaps[a].total_cmp(&gaps[b]));

    let start = start.unwrap_or_else(|| {
        // Those of the same gap (degenerate orbitals) come together.
        let n = followed + 2;
        let last = gaps[order[n.min(m) - 1]] + 1e-4;
        let n = order.iter().take_while(|&&i| gaps[i] <= last).count();
        Mat::from_fn(m, n, |i, k| f64::from(u8::from(order[k] == i)))
    });
    let mut v = Mat::<f64>::zeros(m, 0);
    let mut new = orthonormal(&v, start);
    // The excitations of small gaps weigh more.
    let probe = Mat::from_fn(m, 1, |i, _| sign(0, i) / gaps[i].max(1e-2).powi(2));
    let probe = orthonormal(&new, probe);
    // Whether a vector of the space comes from the probe.
    let mut probed = [vec![false; new.ncols()], vec![true; probe.ncols()]].concat();
    append(&mut new, &probe);
    let [mut p, mut q] = [Mat::<f64>::zeros(m, 0), Mat::<f64>::zeros(m, 0)];
    let mut made = 0;
    for iteration in 1..=MAX_ITERATIONS {
        let [mut pn, mut qn] = products(&new)?;
        made += new.ncols();
        for out in [&mut pn, &mut qn] {
            for k in 0..out.ncols() {
                let b = new.col_as_slice(k);
                out.col_as_slice_mut(k).iter_mut().zip(b).zip(gaps).for_each(|((o, b), g)| *o += g * b);
            }
        }
        append(&mut v, &new);
        append(&mut p, &pn);
        if method == Method::Tdhf {
            append(&mut q, &qn);
        }
        let project = |x: &Mat<f64>| {
            let s = times(v.transpose(), x.as_ref());
            (&s + s.transpose()) * faer::Scale(0.5)
        };
        let pr = project(&p);
        let (e, yp, ym, unstable) = if method == Method::Cis {
            let (e, y) = eigh(&pr);
            (e, y.clone(), y, 0)
        } else {
            solve(&pr, &project(&q), method, spin)?
        };
        let roots = followed.min(e.len());
        let from_probe = |k: &usize| {
            let part = |of: &dyn Fn(usize) -> bool| -> f64 {
                (0..v.ncols()).filter(|&i| of(i)).map(|i| (yp[(i, *k)] + ym[(i, *k)]).powi(2)).sum()
            };
            part(&|i| probed[i]) > PROBED * part(&|_| true)
        };
        let probe = (roots..e.len()).find(from_probe);
        let looked_at: Vec<usize> = (0..roots).chain(probe).collect();
        let pick = |y: &Mat<f64>| Mat::from_fn(y.nrows(), looked_at.len(), |i, k| y[(i, looked_at[k])]);
        let (yp, ym) = (pick(&yp), pick(&ym));
        let e: Vec<f64> = looked_at.iter().map(|&k| e[k]).collect();
        let (xp, xm) = (times(v.as_ref(), yp.as_ref()), times(v.as_ref(), ym.as_ref()));
        let mut rp = times(p.as_ref(), yp.as_ref());
        let mut rm = if method == Method::Tdhf { times(q.as_ref(), ym.as_ref()) } else { Mat::zeros(m, 0) };
        for k in 0..e.len() {
            let (r, x) = (rp.col_as_slice_mut(k), xm.col_as_slice(k));
            r.iter_mut().zip(x).for_each(|(r, x)| *r -= e[k] * x);
            if method == Method::Tdhf {
                let (r, x) = (rm.col_as_slice_mut(k), xp.col_as_slice(k));
                r.iter_mut().zip(x).for_each(|(r, x)| *r -= e[k] * x);
            }
        }
        let given = with_degenerate(&e[..roots], count);
        let size = |r: &Mat<f64>, k: usize| if r.ncols() > 0 { r.col(k).squared_norm_l2() } else { 0.0 };
        let need = |k: usize| match k {
            k if k < given => residual,
            // It may turn out to be degenerate with the last one asked for: the error of an energy is quadratic.
            k if k < roots && e[k] - (size(&rp, k) + size(&rm, k)) / SEPARATION < e[given - 1] + 1e-6 => residual,
            k if k < roots => residual.max(GUARD_RESIDUAL),
            // The probe: nothing if it is far enough above the states asked for.
            k if e[k] - (size(&rp, k) + size(&rm, k)).sqrt() > e[given - 1] => f64::INFINITY,
            _ => residual.max(GUARD_RESIDUAL),
        };
        // Corrections: of X and, in TD-HF, of Y, each where its part of the residual matters.
        let (mut of_states, mut of_probe): (Vec<Vec<f64>>, Vec<Vec<f64>>) = Default::default();
        let correct = |to: &mut Vec<Vec<f64>>, r: Vec<f64>, need: f64, shift: f64| {
            if r.iter().map(|x| x * x).sum::<f64>().sqrt() > need {
                let divide = |(r, g): (&f64, &f64)| {
                    let d = g - shift;
                    r / if d.abs() < 1e-2 { 1e-2_f64.copysign(d) } else { d }
                };
                to.push(r.iter().zip(gaps).map(divide).collect());
            }
        };
        for k in 0..e.len() {
            let to = if k < roots { &mut of_states } else { &mut of_probe };
            let a = rp.col_as_slice(k);
            if method == Method::Cis {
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
            let (l, y) = eigh(&pr);
            for k in 0..unstable {
                let y = y.subcols(k, 1);
                let r = times(p.as_ref(), y) - times(v.as_ref(), y) * faer::Scale(l[k]);
                correct(&mut of_states, r.col_as_slice(0).to_vec(), GUARD_RESIDUAL * l[k].abs(), l[k]);
            }
        }
        let columns = |of: &[Vec<f64>]| Mat::from_fn(m, of.len(), |i, k| of[k][i]);
        let extend = |v: &Mat<f64>, of: Mat<f64>| if of.ncols() == 0 { of } else { orthonormal(v, of) };
        new = extend(&v, columns(&of_states));
        let mut origin = vec![false; new.ncols()];
        if !of_probe.is_empty() {
            let mut all = v.clone();
            append(&mut all, &new);
            let more = extend(&all, columns(&of_probe));
            origin.resize(new.ncols() + more.ncols(), true);
            append(&mut new, &more);
        }
        if new.ncols() == 0 {
            let columns = |x: &Mat<f64>| x.subcols(0, given).to_owned();
            return Ok(Found {
                energies: e[..given].to_vec(),
                plus: columns(&xp),
                minus: columns(&xm),
                unstable,
                products: made,
                iterations: iteration,
            });
        }
        if v.ncols() + new.ncols() > limit && v.ncols() > 2 * e.len() {
            // The space of the present states alone; their products are known.
            let both = |range: std::ops::Range<usize>| {
                let part = |y: &Mat<f64>| y.subcols(range.start, range.len()).to_owned();
                let mut y = part(&yp);
                if method == Method::Tdhf {
                    append(&mut y, &part(&ym));
                }
                y
            };
            let mut kept = orthonormal(&Mat::zeros(v.ncols(), 0), both(0..roots));
            probed = vec![false; kept.ncols()];
            if e.len() > roots {
                let probe = orthonormal(&kept, both(roots..e.len()));
                probed.resize(kept.ncols() + probe.ncols(), true);
                append(&mut kept, &probe);
            }
            v = times(v.as_ref(), kept.as_ref());
            p = times(p.as_ref(), kept.as_ref());
            if method == Method::Tdhf {
                q = times(q.as_ref(), kept.as_ref());
            }
        }
        probed.extend(origin);
    }
    Err(format!("the excited states did not converge in {MAX_ITERATIONS} iterations"))
}
