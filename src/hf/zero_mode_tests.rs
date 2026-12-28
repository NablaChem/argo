//! Hessians of solutions with a zero mode the SCF missed (issue #17), by every Hessian route of the
//! planner: the solutions break the symmetry of a linear molecule, and the rotation about its bond
//! costs no energy. Converged and marked as soft they give the reference. The same solutions, no
//! longer marked, less converged (as one is that nobody knows to be soft) and with the mode's
//! eigenvalue shifted to either side of zero, must give the same Hessian.

use faer::linalg::solvers::DenseSolveCore;
use faer::{Mat, Scale};

use super::ScfResult;
use super::linalg::max_abs;
use super::orbitals::antisym;
use crate::input::Request;
use crate::planner::{Accuracy, Edge, Kind, Planner, Steering, Value};

/// Method and basis, charge and multiplicity, element, bond length (Å).
const CASES: [(&str, &str, &str, f64); 3] =
    [("rhf/6-31g", "0 1", "N", 2.0), ("rohf/6-31g*", "0 3", "O", 1.8), ("uhf/6-31g", "0 1", "N", 2.0)];

fn request((method, state, x, r): (&str, &str, &str, f64)) -> Request {
    crate::input::request_of(method, state, &format!("{x} 0 0 0\n{x} 0 0 {r}"))
}

/// Adds `shift` to the orbital Hessian's eigenvalues, by the energies of the empty orbitals (for
/// ROHF, up to twice that where both spins move to another orbital).
fn shift_hessian(r: &mut ScfResult, shift: f64) {
    let nocc = r.nocc;
    r.mo_energy[nocc..].iter_mut().for_each(|e| *e += shift);
    let channels: Vec<(Mat<f64>, usize)> = r.channels().iter().map(|&(c, n)| (c.clone(), n)).collect();
    for (f, (c, n)) in r.focks.iter_mut().flatten().zip(&channels) {
        // S C_v = (C⁻¹)ᵀ_v: no linearly dependent functions here.
        let sc = c.partial_piv_lu().inverse().transpose().to_owned();
        let empty = sc.subcols(*n, c.ncols() - n);
        *f += empty * empty.transpose() * Scale(shift);
    }
}

/// Rotates the orbitals by angles up to `size` between occupied and empty ones, as those of an SCF
/// that stopped early.
fn rotate(r: &mut ScfResult, size: f64) {
    let turn = |c: &Mat<f64>, n: usize| {
        let angle = |p: usize, q: usize| if p >= n { size * ((7 * p + 13 * q + 3 * p * q) as f64).sin() } else { 0.0 };
        let k = antisym(&Mat::from_fn(c.ncols(), n, angle));
        c + c * &k + c * (&k * &k) * Scale(0.5)
    };
    r.mo_coeff = turn(&r.mo_coeff, r.nbeta);
    if let Some((_, c)) = &mut r.beta {
        *c = turn(c, r.nbeta);
    }
}

/// The Hessian of the solution `r` by the route `edge`.
fn hessian(request: &Request, edge: &dyn Edge, accuracy: Accuracy, r: &ScfResult) -> Option<Result<Mat<f64>, String>> {
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    let steering = Steering { force: vec![edge.id().to_string()], forbid: Vec::new() };
    let planner = Planner::new(&edges, accuracy, 4 << 30, &steering).unwrap();
    let mut given = request.given().unwrap();
    if !given.iter().any(|(k, _)| *k == Kind::AuxBasis) {
        let aux = crate::integrals::Basis::new(&request.molecule, crate::integrals::JKFIT).unwrap();
        given.push((Kind::AuxBasis, Value::Basis(aux)));
    }
    given.push((Kind::Scf, Value::Scf(Box::new(r.clone()))));
    let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
    let plan = planner.solve(&shapes, &[Kind::Hessian]).ok()?;
    Some(planner.execute(&plan, given).map(|mut out| match out.remove(0).1 {
        Value::Hessian { hessian, .. } => hessian,
        _ => unreachable!(),
    }))
}

/// The SCF of a plan for the Hessian by the route `edge`: of its energy model and on its grid.
fn solution(request: &Request, edge: &dyn Edge, accuracy: Accuracy) -> Option<Box<ScfResult>> {
    let jk = match edge.id() {
        id if id.starts_with("hf.hess.snk") => "hf.jk.snk",
        _ if edge.inputs().contains(&Kind::AuxBasis) => "hf.jk.df",
        _ => "hf.jk.s8",
    };
    let target = if jk == "hf.jk.snk" { vec![Kind::Scf, Kind::Hessian] } else { vec![Kind::Scf] };
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    let force = if target.len() == 2 { vec![jk.to_string(), edge.id().to_string()] } else { vec![jk.to_string()] };
    let planner = Planner::new(&edges, accuracy, 4 << 30, &Steering { force, forbid: Vec::new() }).unwrap();
    let mut given = request.given().unwrap();
    if !given.iter().any(|(k, _)| *k == Kind::AuxBasis) {
        let aux = crate::integrals::Basis::new(&request.molecule, crate::integrals::JKFIT).unwrap();
        given.push((Kind::AuxBasis, Value::Basis(aux)));
    }
    let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
    let plan = planner.solve(&shapes, &target).ok()?;
    planner.execute(&plan, given).unwrap().into_iter().find_map(|(_, v)| match v {
        Value::Scf(r) => Some(r),
        _ => None,
    })
}

/// Every Hessian route, in every case it applies to, with orbitals `size` times the threshold of the
/// SCF off and the zero mode shifted by `shifts`; `fault` finds fault with a result, given the
/// largest difference from the reference.
fn check(size: f64, shifts: &[f64], fault: impl Fn(&Result<f64, String>, &dyn Edge, Accuracy) -> bool) {
    let mut failures = Vec::new();
    for edge in crate::edges(crate::input::Theory::HartreeFock).iter().filter(|e| e.output() == Kind::Hessian) {
        let mut applies = false;
        for (case, accuracy) in
            CASES.iter().flat_map(|&c| [Accuracy::Spectroscopic, Accuracy::Chemical].map(|a| (c, a)))
        {
            let request = request(case);
            // (No fitted or seminumerical routes at spectroscopic accuracy.)
            let Some(solution) = solution(&request, edge.as_ref(), accuracy) else { continue };
            if !solution.soft {
                // (UHF finds another minimum, without a zero mode, at spectroscopic accuracy.)
                continue;
            }
            let Some(reference) = hessian(&request, edge.as_ref(), accuracy, &solution) else { continue };
            let reference = reference.unwrap();
            applies = true;
            for &shift in shifts {
                let mut r = (*solution).clone();
                rotate(&mut r, size * accuracy.scf_gradient());
                shift_hessian(&mut r, shift);
                (r.soft, r.commutator) = (false, size * accuracy.scf_gradient());
                let out = hessian(&request, edge.as_ref(), accuracy, &r).expect("the same plan");
                let out = out.map(|h| max_abs(&(h - &reference)));
                let line = format!("{} {accuracy:?} {case:?} shift {shift:+.0e}: {out:?}", edge.id());
                println!("RESULT {line}");
                if fault(&out, edge.as_ref(), accuracy) {
                    failures.push(line);
                }
            }
        }
        if !applies {
            failures.push(format!("{}: applies to no case", edge.id()));
        }
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// Shifts beside the eigenvalue's own error (up to 1e-7 at chemical accuracy), of either sign. The
/// Hessian changes by about 0.25 times the shift itself, and by the rotation of the orbitals.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn missed_zero_modes_of_either_sign_do_no_harm_on_any_hessian_route() {
    let shifts = [-5e-7, -1e-7, -1e-8, 0.0, 1e-8, 1e-7, 5e-7];
    check(1.0, &shifts, |out, _, accuracy| {
        let tolerance = 2e-7 + 1.5 * accuracy.scf_gradient();
        !out.as_ref().is_ok_and(|&diff| diff < tolerance)
    });
}

/// The routes that see the orbital Hessian's matrix refuse a solution that is clearly no minimum.
/// (The iterative ones do not enter the mode, so they cannot tell.)
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn clearly_negative_modes_are_an_error_where_the_matrix_is_known() {
    check(1.0, &[-1e-3], |out, edge, _| match out {
        Err(e) => !e.contains("unstable"),
        Ok(_) => ![".cphf", ".block"].iter().any(|s| edge.id().ends_with(s)) && !edge.id().starts_with("hf.hess.snk"),
    });
}
