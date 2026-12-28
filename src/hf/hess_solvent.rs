//! What a solvent and a functional add to a Hessian, for every route: the second derivatives of their energies and the
//! derivatives of their parts of the Fock matrix at a fixed density (`solvent/hessian.rs`, [`crate::ks::XcField`]),
//! which are ready before the route begins with its own, and their answers to the changes of the density in the
//! coupled-perturbed equations. Solvers that iterate get these with every build ([`Orbitals::add_response`]). Those with
//! a matrix over pairs of orbitals get, for the solvent, Xᵀ Q X, of the rank of the surface's points at most, with X the
//! potentials of the pairs' products and Q what turns potentials into charges, and for the functional its kernel's
//! answers to all pairs.

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat};

use super::ScfResult;
use super::orbitals::Orbitals;
use super::response::ResponseMatrices;
use crate::ks::InFunctional;
use crate::solvent::Speed;
use crate::solvent::field::FieldShape;
use crate::solvent::hessian::COORDINATES;
use crate::xc::matrices::Electrons;

/// What a solvent or a functional adds to a Hessian and to the derivatives of the Fock matrix (per coordinate the occupied
/// columns of every channel) at the density of the orbitals.
pub(crate) struct AtFixedDensity {
    hessian: Mat<f64>,
    fock: Vec<Vec<Mat<f64>>>,
}

/// Of solvent and functional of the solution `r`, one after the other; none without both. Made before anything else, so
/// that their work space is not needed next to the route's own.
pub(crate) fn at_fixed_density(r: &ScfResult, o: &Orbitals, d: &Mat<f64>) -> Result<Vec<AtFixedDensity>, String> {
    let functional = r.xc.as_ref().map(|xc| of_functional(xc, r, o)).transpose()?;
    Ok(of_solvent(o, d).into_iter().chain(functional).collect())
}

/// The second derivatives of E_xc and the first ones of the potentials, at fixed density matrices.
fn of_functional(xc: &InFunctional, r: &ScfResult, o: &Orbitals) -> Result<AtFixedDensity, String> {
    let mut fock = Vec::new();
    let mut keep = |x: usize, v: Vec<Mat<f64>>| {
        assert_eq!(x, fock.len(), "coordinates in order");
        fock.push(v.iter().enumerate().map(|(c, v)| o.occupied_columns(c, v)).collect());
    };
    let hessian = xc.field.second_derivatives(Electrons::Matrices(&r.densities()), &mut keep)?;
    Ok(AtFixedDensity { hessian, fock })
}

fn of_solvent(o: &Orbitals, d: &Mat<f64>) -> Option<AtFixedDensity> {
    let field = o.field()?;
    let at = field.second_derivatives(d);
    let mut fock = Vec::with_capacity(at.hessian.nrows());
    field.fock_derivatives(&at, |_, f| fock.push((0..o.channels().len()).map(|c| o.occupied_columns(c, &f)).collect()));
    Some(AtFixedDensity { hessian: at.hessian, fock })
}

impl AtFixedDensity {
    /// Adds both to the Hessian and to the Fock matrix's derivatives without them.
    pub(crate) fn add_to(self, hessian: &mut Mat<f64>, fock: &mut [Vec<Mat<f64>>]) {
        *hessian += self.hessian;
        for (f, more) in fock.iter_mut().flatten().zip(self.fock.into_iter().flatten()) {
            *f += more;
        }
    }
}

/// Adds what solvent and functional make of the response of closed shells to its matrices.
pub(crate) fn add_to_matrices(o: &Orbitals, m: &mut ResponseMatrices) {
    add_functional(o, m);
    let Some(field) = o.field() else { return };
    let (c, nocc) = o.channels()[0];
    // (Columns p·nocc + k.)
    let x = field.products(&c.subcols(0, nocc).to_owned(), c);
    let q = field.charges_of(&x, Speed::Static);
    let noo = nocc * nocc;
    let nov = x.ncols() - noo;
    let (oo, vo) = (x.subcols(0, noo), x.subcols(noo, nov));
    let par = faer::get_global_parallelism();
    matmul(m.a.as_mut(), Accum::Add, vo.transpose(), q.subcols(noo, nov), 4.0, par);
    matmul(m.aoo.as_mut(), Accum::Add, oo.transpose(), q.subcols(noo, nov), 4.0, par);
    matmul(m.boo.as_mut(), Accum::Add, x.transpose(), q.subcols(0, noo), -2.0, par);
}

/// The functional's part: the potentials of the density w (c_p c_jᵀ + c_j c_pᵀ) of every pair of an orbital p with an
/// occupied one j, for all p of a j at a time.
fn add_functional(o: &Orbitals, m: &mut ResponseMatrices) {
    let (c, nocc) = o.channels()[0];
    let nmo = c.ncols();
    for j in 0..nocc {
        let unit = |p: usize| vec![Mat::from_fn(nmo, nocc, |q, k| if (q, k) == (p, j) { 1.0 } else { 0.0 })];
        let units: Vec<_> = (0..nmo).map(unit).collect();
        for (p, v) in o.of_functional(&units).iter().enumerate() {
            for k in 0..nocc {
                for q in 0..nmo {
                    let (row, x) = (q * nocc + k, v[0][(q, k)]);
                    // (Occupied pairs answer to U_oo = −½ S^x.)
                    match (q.checked_sub(nocc), p.checked_sub(nocc)) {
                        (_, None) => m.boo[(row, p * nocc + j)] -= 0.5 * x,
                        (Some(q), Some(p)) => m.a[(q * nocc + k, p * nocc + j)] += x,
                        (None, Some(p)) => m.aoo[(row, p * nocc + j)] += x,
                    }
                }
            }
        }
    }
}

/// What the points of a surface may be more than expected when the memory is planned.
pub(crate) const MARGIN: f64 = 1.2;

/// Bytes next to which a route has to fit: what the solution keeps of the solvent, times `margin`, with what the
/// response to the changes of some densities takes, and what it takes at the start, when there is nothing else.
pub(crate) struct Bytes {
    pub next_to: u64,
    pub first: u64,
}

pub(crate) fn bytes(field: Option<&FieldShape>, natm: usize, cores: usize, margin: f64) -> Bytes {
    let Some(f) = field else { return Bytes { next_to: 0, first: 0 } };
    let together = COORDINATES.min(3 * natm);
    // (With the densities and the matrices themselves.)
    let response = f.response_bytes(together) + (2 * together * f.nbf * f.nbf * 8) as u64;
    let times = |b: u64| (margin * b as f64) as u64;
    Bytes { next_to: times(f.bytes() + response), first: times(f.bytes() + f.hessian_bytes(natm, cores)) }
}

/// The memory of a route whose own plan, made next to `kept` and [`Bytes::next_to`], takes `planned`, without `kept` and
/// what the field keeps. `None` if the start does not fit.
pub(crate) fn total(planned: u64, kept: u64, b: &Bytes, field: Option<&FieldShape>, memory: u64) -> Option<u64> {
    let Some(f) = field else { return Some(planned - kept) };
    let peak = planned.max(kept + b.first);
    (kept + b.first <= memory - memory / 10).then(|| peak - kept - f.bytes())
}

/// Seconds the solvent adds to a route that makes `builds` responses to all coordinates.
pub(crate) fn time(field: Option<&FieldShape>, natm: usize, builds: f64, cores: usize) -> f64 {
    let Some(f) = field else { return 0.0 };
    let passes = 3.0 * natm as f64 / COORDINATES as f64;
    f.hessian(natm, cores) + builds * passes * f.response(COORDINATES, cores)
}
