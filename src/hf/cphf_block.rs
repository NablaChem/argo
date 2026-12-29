//! The equations of `cphf.rs`, solved for all coordinates together: one operator, many right-hand sides.
//!
//! In a block method every coordinate's solution takes from the directions of all of them (O'Leary, Linear Algebra
//! Appl. 29, 293 (1980)), so fewer J/K builds are needed, and the solution is closer when the last coordinate is
//! done. Here:
//!
//! - Start: κ₀ from the derivatives at fixed orbitals alone. Its response is made together with that of Ū, which
//!   takes one build where `cphf.rs` needs two.
//! - Directions: the principal ones of the residuals (scaled by the preconditioner) of the unsolved coordinates.
//!   They are orthogonal, so residuals that depend on each other give fewer directions and no singular matrix.
//!   Those too small to keep any coordinate from converging are left out. Each keeps its size, by
//!   which the builds decide what they may neglect.
//! - Recurrence: conjugate residuals. A step finds the smallest residual the directions allow, so errors of the
//!   response, as from screened integrals, can stall the residual but not make it grow (as in conjugate
//!   gradients). Three blocks of vectors are kept from one step to the next, whatever their number.

use crate::papers::{Paper, used};
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Side};

use super::cphf::{Quality, second_order};
use super::dipole_derivs::{self, Response};
use super::orbitals::{Orbitals, antisym, axpy, over};

/// Gives the products of all U with all v\[U\], w Σ_c 2 U_c · v_c[U'], for [`Last::Forms`].
pub type Forms<'a> = dyn FnMut(&[Vec<Mat<f64>>]) -> Result<Mat<f64>, String> + 'a;

/// Where the response of the solution, which the Hessian is made with, comes from.
pub enum Last<'a> {
    /// From the iterations: their response is good enough.
    Kept,
    /// Made again with [`Quality::Full`].
    Again,
    /// The same, but only its products with the solutions are made: the Hessian needs no more.
    Forms(&'a mut Forms<'a>),
}

/// [`super::cphf::hessian_response`] by the block method, with the same arguments but `last`.
pub fn hessian_response(
    o: &Orbitals,
    f1: &[Vec<Mat<f64>>],
    s1: &[Vec<Mat<f64>>],
    moments: &[Vec<Mat<f64>>; 3],
    tol: f64,
    batch: usize,
    last: Last,
    vresp: impl FnMut(&[Vec<Mat<f64>>], Quality) -> Result<Vec<Vec<Mat<f64>>>, String>,
) -> Result<Response, String> {
    solve(o, f1, s1, moments, tol, batch, last, vresp, |_| ())
}

/// A block of directions, their response, and the operator on them (scaled by the preconditioner).
struct Block {
    p: Mat<f64>,
    vp: Mat<f64>,
    ap: Mat<f64>,
}

/// [`hessian_response`], calling `report` with the largest residual after every step.
#[allow(clippy::too_many_arguments)]
fn solve(
    o: &Orbitals,
    f1: &[Vec<Mat<f64>>],
    s1: &[Vec<Mat<f64>>],
    moments: &[Vec<Mat<f64>>; 3],
    tol: f64,
    batch: usize,
    last: Last,
    mut vresp: impl FnMut(&[Vec<Mat<f64>>], Quality) -> Result<Vec<Vec<Mat<f64>>>, String>,
    mut report: impl FnMut(f64),
) -> Result<Response, String> {
    let wanted = f1.len();
    if wanted == 0 {
        return Ok(Response { hessian: Mat::zeros(0, 0), dipole: Mat::zeros(0, 3), builds: 0.0 });
    }
    used(&[Paper::GerrattMills1968, Paper::Pople1979, Paper::OLeary1980, Paper::Stiefel1955]);
    let tol = tol * o.weight;
    // If the kernel is approximate, the responses to fields come with the others: they have in the products with these what
    // is missing in the derivatives of the dipole.
    let fields: &[Vec<Mat<f64>>] = if o.approximate() { moments } else { &[] };
    let still: Vec<Mat<f64>> = s1[0].iter().map(|s| Mat::zeros(s.nrows(), s.ncols())).collect();
    let nx = wanted + fields.len();
    let perturbation = |x: usize| match x.checked_sub(wanted) {
        None => (&f1[x], &s1[x]),
        Some(k) => (&fields[k], &still),
    };
    let mut made = 0;
    let mut response = |us: Vec<Vec<Mat<f64>>>, quality: Quality| -> Result<Vec<Vec<Mat<f64>>>, String> {
        made += us.len();
        let mut out = Vec::with_capacity(us.len());
        for us in us.chunks(batch) {
            out.extend(vresp(us, quality)?);
        }
        Ok(out)
    };
    let ubar =
        |x: usize| -> Vec<Mat<f64>> { perturbation(x).1.iter().enumerate().map(|(s, s1)| o.ubar(s, s1)).collect() };
    // The occupied columns of U = Ū + κ − κᵀ, and the residual for its response v.
    let columns = |x: usize, k: &[Mat<f64>]| axpy(&o.columns(&ubar(x)), 1.0, &o.rotation_columns(k));
    let residual = |x: usize, k: &[Mat<f64>], v: &[Mat<f64>]| -> Vec<Mat<f64>> {
        let u = ubar(x).into_iter().zip(k).map(|(u, k)| u + antisym(k));
        u.enumerate().map(|(s, u)| -o.conditions(s, &u, v, Some(perturbation(x).0))).collect()
    };
    let m = o.preconditioner();
    let root: Vec<Mat<f64>> = m.iter().map(|m| Mat::from_fn(m.nrows(), m.ncols(), |p, q| m[(p, q)].sqrt())).collect();
    let nothing: Vec<Mat<f64>> = f1[0].iter().map(|f| Mat::zeros(f.nrows(), f.ncols())).collect();
    let none = o.rotation(|_, _, _| 0.0);
    let k: Vec<Vec<Mat<f64>>> = (0..nx).map(|x| over(&residual(x, &none, &nothing), &m)).collect();
    let v = response(k.iter().enumerate().map(|(x, k)| columns(x, k)).collect(), Quality::Iteration)?;

    // Every coordinate a column; κ times and residuals over the root of the preconditioner.
    let (of_k, of_v) = (shapes(&k[0]), shapes(&v[0]));
    let scale = pack(std::slice::from_ref(&root));
    let scale = scale.col_as_slice(0);
    let mut r = pack(&(0..nx).map(|x| over(&residual(x, &k[x], &v[x]), &root)).collect::<Vec<_>>());
    let (mut k, mut v) = (pack(&k), pack(&v));
    for x in 0..nx {
        k.col_as_slice_mut(x).iter_mut().zip(scale).for_each(|(k, s)| *k *= s);
    }
    let largest =
        |r: &Mat<f64>, x: usize| r.col_as_slice(x).iter().zip(scale).fold(0.0, |a: f64, (r, s)| a.max((r * s).abs()));
    let mut before: Option<(Block, Mat<f64>)> = None;
    let mut steps = 0;
    loop {
        let unsolved: Vec<usize> = (0..nx).filter(|&x| largest(&r, x) >= tol).collect();
        if unsolved.is_empty() {
            break;
        }
        steps += 1;
        if steps > 100 {
            return Err("coupled-perturbed equations did not converge in 100 iterations".to_string());
        }
        // Principal directions, the largest first. A residual is a sum over the directions with coefficients of
        // norm 1: those with elements below tol / √(their number) make at most tol of it.
        let of = Mat::from_fn(r.nrows(), unsolved.len(), |i, j| r[(i, unsolved[j])]);
        let evd = times(&of, &of).self_adjoint_eigen(Side::Lower).map_err(|e| format!("response: {e:?}"))?;
        let all = &of * evd.U();
        let small = tol / (unsolved.len() as f64).sqrt();
        let kept: Vec<usize> = (0..unsolved.len()).rev().filter(|&j| largest(&all, j) >= small).collect();
        let p = Mat::from_fn(r.nrows(), kept.len(), |i, j| all[(i, kept[j])]);
        drop((of, all));

        let unscaled = |j: usize| over(&unpack(&p, j, &of_k), &root);
        let vp = response((0..kept.len()).map(|j| o.rotation_columns(&unscaled(j))).collect(), Quality::Iteration)?;
        let ap: Vec<_> = vp.iter().enumerate().map(|(j, v)| over(&o.hessian(&unscaled(j), v), &root)).collect();
        let mut new = Block { ap: pack(&ap), vp: pack(&vp), p };
        drop((ap, vp));
        // Conjugate to the block before: the A p of the two are orthogonal.
        if let Some((old, inverse)) = &before {
            let c = -(inverse * times(&old.ap, &new.ap));
            add(&mut new.p, &old.p, &c);
            add(&mut new.vp, &old.vp, &c);
            add(&mut new.ap, &old.ap, &c);
        }
        let inverse = inverse(&times(&new.ap, &new.ap))?;
        let c = &inverse * times(&new.ap, &r);
        add(&mut k, &new.p, &c);
        add(&mut v, &new.vp, &c);
        add(&mut r, &new.ap, &(-c));
        before = Some((new, inverse));
        report((0..nx).map(|x| largest(&r, x)).fold(0.0, f64::max));
    }
    drop(before);

    let mut dipole: Vec<[f64; 3]> = (0..wanted)
        .map(|x| {
            // (Scaled as both are, the preconditioner's step is the residual itself.)
            let next = axpy(&unpack(&k, x, &of_k), 1.0, &unpack(&r, x, &of_k));
            dipole_derivs::contract(o, &columns(x, &over(&next, &root)), moments)
        })
        .collect();
    let k: Vec<Vec<Mat<f64>>> = (0..nx).map(|x| over(&unpack(&k, x, &of_k), &root)).collect();
    let mut u: Vec<Vec<Mat<f64>>> = (0..nx).map(|x| columns(x, &k[x])).collect();
    let missing = o.missing(&u).map(|m| (&m + m.transpose()) * faer::Scale(0.5));
    if let Some(m) = &missing {
        dipole.iter_mut().enumerate().for_each(|(x, d)| (0..3).for_each(|k| d[k] += m[(x, wanted + k)]));
    }
    let dipole = Mat::from_fn(wanted, 3, |x, k| dipole[x][k]);
    u.truncate(wanted);
    let mut hessian = match last {
        Last::Kept => {
            let v: Vec<_> = (0..wanted).map(|x| unpack(&v, x, &of_v)).collect();
            let r: Vec<_> = (0..wanted).map(|x| super::orbitals::times(&unpack(&r, x, &of_k), &root)).collect();
            second_order(o, f1, s1, &u, &k, &v, &r)
        }
        Last::Again => {
            drop((v, r));
            let v = response(u.clone(), Quality::Full)?;
            let r: Vec<_> = (0..wanted).map(|x| residual(x, &k[x], &v[x])).collect();
            second_order(o, f1, s1, &u, &k, &v, &r)
        }
        Last::Forms(forms) => {
            // v enters linearly, by the products alone.
            drop((v, r));
            made += wanted;
            let r: Vec<_> = (0..wanted).map(|x| residual(x, &k[x], &nothing)).collect();
            let v = vec![nothing; wanted];
            let forms = forms(&u)?;
            second_order(o, f1, s1, &u, &k, &v, &r) + (&forms + forms.transpose()) * faer::Scale(0.5)
        }
    };
    if let Some(m) = missing {
        hessian += m.submatrix(0, 0, wanted, wanted);
    }
    Ok(Response { hessian, dipole, builds: made as f64 / wanted as f64 })
}

/// Aᵀ B.
fn times(a: &Mat<f64>, b: &Mat<f64>) -> Mat<f64> {
    a.transpose() * b
}

/// a += b c.
fn add(a: &mut Mat<f64>, b: &Mat<f64>, c: &Mat<f64>) {
    matmul(a.as_mut(), Accum::Add, b, c, 1.0, faer::get_global_parallelism());
}

/// The inverse of a symmetric, positive semidefinite matrix on the space in which it is not zero to rounding,
/// relative to its diagonal.
fn inverse(s: &Mat<f64>) -> Result<Mat<f64>, String> {
    let n = s.nrows();
    let d: Vec<f64> = (0..n).map(|i| if s[(i, i)] > 0.0 { 1.0 / s[(i, i)].sqrt() } else { 0.0 }).collect();
    let scaled = Mat::from_fn(n, n, |i, j| d[i] * d[j] * s[(i, j)]);
    let evd = scaled.self_adjoint_eigen(Side::Lower).map_err(|e| format!("response: {e:?}"))?;
    let (e, u) = (evd.S().column_vector(), evd.U());
    let rounding = f64::EPSILON * (n * n) as f64;
    let kept: Vec<usize> = (0..n).filter(|&j| e[j] > rounding).collect();
    let half = Mat::from_fn(n, kept.len(), |i, j| d[i] * u[(i, kept[j])] / e[kept[j]].sqrt());
    Ok(&half * half.transpose())
}

fn shapes(x: &[Mat<f64>]) -> Vec<(usize, usize)> {
    x.iter().map(|m| (m.nrows(), m.ncols())).collect()
}

/// Every vector's matrices, one after the other, as a column.
fn pack(xs: &[Vec<Mat<f64>>]) -> Mat<f64> {
    let size = xs.first().map_or(0, |x| shapes(x).iter().map(|(n, m)| n * m).sum());
    let mut out = Mat::zeros(size, xs.len());
    for (j, x) in xs.iter().enumerate() {
        let values = x.iter().flat_map(|m| (0..m.ncols()).flat_map(|c| m.col_as_slice(c)));
        out.col_as_slice_mut(j).iter_mut().zip(values).for_each(|(o, v)| *o = *v);
    }
    out
}

/// Column `j` of [`pack`].
fn unpack(x: &Mat<f64>, j: usize, shapes: &[(usize, usize)]) -> Vec<Mat<f64>> {
    let mut rest = x.col_as_slice(j);
    let of_shape = |&(n, m): &(usize, usize)| {
        let (now, later) = rest.split_at(n * m);
        rest = later;
        Mat::from_fn(n, m, |p, q| now[q * n + p])
    };
    shapes.iter().map(of_shape).collect()
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering::Relaxed;

    use faer::Mat;

    use super::*;
    use crate::hf::hess_cphf::TEST_ATOMS_PER_PASS;
    use crate::hf::routes::Route;
    use crate::input::Reference;
    use crate::planner::{Accuracy, Kind, Value};

    const WATER: &str = "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0.1 -0.7572 -0.4692\n";
    const H2: &str = "H 0 0 0\nH 0.1 0.2 0.8\n";

    fn hessian(state: &str, xyz: &str, reference: Reference, accuracy: Accuracy, force: &[&str]) -> Mat<f64> {
        let request = crate::input::request_of("hf/6-31g", state, xyz);
        let route = Route { reference: Some(reference), force, fitting: true, ..Route::at(accuracy) };
        let solution = route.solve(&request, Kind::Hessian).expect("no such plan").unwrap();
        let Value::Hessian { hessian, .. } = solution.value else { panic!() };
        hessian
    }

    /// Solving all coordinates together gives the Hessian of solving each, on every route that has both, for
    /// every reference, with all coordinates in a pass and with few, and with more of them than unknowns (H₂).
    #[test]
    #[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
    fn block_routes_give_the_hessians_of_the_others() {
        let edges = crate::edges(crate::input::Theory::HartreeFock);
        let blocks = edges.iter().filter_map(|e| e.id().strip_prefix("hf.hess.")?.strip_suffix(".block"));
        let blocks: Vec<&str> = blocks.collect();
        assert_eq!(blocks, ["exact", "df", "snk"]);
        for model in blocks {
            // (Of the seminumerical routes the errors of two grids and of screening remain.)
            let (accuracy, jk, other, within) = match model {
                "exact" => (Accuracy::Spectroscopic, "hf.scf", "cphf", 1e-7),
                "df" => (Accuracy::Chemical, "hf.jk.df", "cphf", 3e-6),
                _ => (Accuracy::Chemical, "hf.jk.snk", "fused", 2e-5),
            };
            let ids = [other, "block"].map(|kind| format!("hf.hess.{model}.{kind}"));
            for (state, xyz, reference) in [
                ("0 1", WATER, Reference::Restricted),
                ("1 2", WATER, Reference::Unrestricted),
                ("1 2", WATER, Reference::RestrictedOpen),
                ("0 1", H2, Reference::Restricted),
            ] {
                let of = |id: &str| hessian(state, xyz, reference, accuracy, &[jk, id]);
                let each = of(&ids[0]);
                for atoms in [0, 1] {
                    TEST_ATOMS_PER_PASS.store(atoms, Relaxed);
                    let block = of(&ids[1]);
                    TEST_ATOMS_PER_PASS.store(0, Relaxed);
                    let off = (&block - &each).norm_max();
                    assert!(off < within, "{model} {reference:?} {xyz:?}, {atoms} atoms per pass: {off:e}");
                }
            }
        }
    }

    /// With noise in the response, as from screening, the residual falls to about the noise and does not grow
    /// again, however long the iterations go on (conjugate gradients in the same block do grow).
    #[test]
    fn noise_in_the_response_does_not_make_the_residual_grow() {
        let request = crate::input::request_of("hf/6-31g", "0 1", WATER);
        let (r, _) = Route::at(Accuracy::Spectroscopic).scf(&request);
        let o = Orbitals::of(&r).unwrap();
        let (nmo, no) = (r.mo_coeff.ncols(), r.nocc);
        let wave = |x: usize| Mat::from_fn(nmo, no, |p, q| 0.1 * ((3 * p + 7 * q + x * (p + 1)) as f64).sin());
        let f1: Vec<Vec<Mat<f64>>> = (0..9).map(|x| vec![wave(x)]).collect();
        let s1: Vec<Vec<Mat<f64>>> =
            (0..9).map(|x| vec![Mat::from_fn(nmo, no, |p, q| 0.01 * ((p + q + x) as f64).cos())]).collect();
        // A response of rank 1 with an error of the same size whatever U, another one in every build.
        let (noise, g) = (1e-6, wave(20));
        let mut made = 0;
        let vresp = |us: &[Vec<Mat<f64>>], _: Quality| -> Result<Vec<Vec<Mat<f64>>>, String> {
            let mut of = |u: &Mat<f64>| {
                made += 1;
                let t = crate::hf::linalg::dot(&g, u);
                let error = |p: usize, q: usize| noise * ((made * (17 * p + 5 * q + 1)) as f64).sin();
                Mat::from_fn(nmo, no, |p, q| g[(p, q)] * t + 0.2 * u[(p, q)] + error(p, q))
            };
            Ok(us.iter().map(|u| vec![of(&u[0])]).collect())
        };
        let mut residuals = Vec::new();
        let moments = std::array::from_fn(|k| f1[k].clone());
        let out = solve(&o, &f1, &s1, &moments, 1e-9, 9, Last::Kept, vresp, |r| residuals.push(r));
        assert!(out.is_err() && residuals.len() == 100, "{residuals:?}");
        let last = residuals[20..].iter().fold(0.0f64, |a, r| a.max(*r));
        assert!(last < 100.0 * noise, "{residuals:?}");
    }
}
