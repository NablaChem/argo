//! The functional on a coarse grid on the way to the solution on the fine one.
//!
//! At a density D₀ the fine grid is asked, and near it the coarse one for what has changed since:
//!
//! E[D] = E_c[D] + (E_f − E_c)[D₀] + tr (V_f − V_c)[D₀] (D − D₀),  V[D] = V_c[D] + (V_f − V_c)[D₀]
//!
//! V is the derivative of this E, whose error is of second order in D − D₀, with what the grids differ by in the kernel
//! as its factor. An SCF of N iterations on P_f points takes N P_f evaluations of the functional. With a coarse grid
//! until the solution on it, and the fine one from there, it is N P_c + n P_f with n about N/2, as iterations from the
//! other grid's solution start at its error; with the correction, n is 2: one evaluation at a D₀ about half-way to
//! convergence, and one at the solution, which only shows that it is one (3 for the tightest thresholds, where the error of
//! the first is still above them). So the result has E and V of the fine grid at
//! its own density, and all that follows is as if there had been no other grid.

use std::cell::{Cell, RefCell};

use faer::{Mat, Scale};

use super::XcFn;
use crate::hf::linalg::dot;
use crate::planner::{Accuracy, RunCtx};
use crate::xc::matrices::{Electrons, Xc};

/// Evaluations on the fine grid to expect in an SCF.
pub(super) fn fine_builds(accuracy: Accuracy) -> usize {
    if accuracy == Accuracy::Spectroscopic { 3 } else { 2 }
}

/// Iterations it takes more: what the grids differ by comes late. (Seven small molecules at every accuracy: 0 or 1, and 2
/// once.)
pub(super) const MORE: usize = 1;

/// The fine grid is asked first below this commutator. There the potentials of the two grids differ by about as much.
/// (Asked at 2e-2 it refused every other solution at chemical accuracy.)
const NEAR: f64 = 3e-3;

/// What the grids answer differently to a change of the density, as a share of the answer (anthracene: 1e-3).
const DIFFERENT: f64 = 1e-3;

/// Solutions with the coarse grid that the fine one may refuse before it takes over. (What the grids differ by exceeds
/// the curvature of a soft mode then, and the way along it is not the right one.)
const REFUSED: usize = 3;

/// The evaluation on the coarse grid, and what the fine one gave last.
pub struct Coarse<'a> {
    build: &'a XcFn<'a>,
    at: RefCell<Option<At>>,
    /// The last evaluation of the coarse grid itself.
    last: RefCell<Option<(Vec<Mat<f64>>, Xc)>>,
    refused: Cell<usize>,
    fine: Cell<usize>,
    /// The commutator where the fine one was asked last.
    err: Cell<f64>,
}

/// Both grids at one density.
struct At {
    d: Vec<Mat<f64>>,
    fine: Xc,
    /// Once it is needed.
    coarse: Option<Xc>,
}

impl<'a> Coarse<'a> {
    pub fn new(build: &'a XcFn<'a>) -> Coarse<'a> {
        Coarse {
            build,
            at: RefCell::new(None),
            last: RefCell::new(None),
            refused: Cell::new(0),
            fine: Cell::new(0),
            err: Cell::new(0.0),
        }
    }

    /// Evaluations of the fine grid so far.
    pub fn fine_builds(&self) -> usize {
        self.fine.get()
    }

    /// What the fine grid gives for the densities `d`.
    pub fn learn(&self, d: &[Mat<f64>], fine: &Xc) {
        self.fine.set(self.fine.get() + 1);
        self.err.set(0.0);
        let coarse = self.last.take().filter(|(of, _)| of == d).map(|(_, xc)| xc);
        *self.at.borrow_mut() = Some(At { d: d.to_vec(), fine: fine.clone(), coarse });
    }

    /// The fine grid refused what the coarse one took for the solution.
    pub fn refused(&self) {
        self.refused.set(self.refused.get() + 1);
    }

    /// The fine grid takes over: the solution has a soft mode.
    pub fn give_way(&self) {
        self.refused.set(REFUSED);
    }

    /// The commutator was `err` at the density for which the fine grid was asked last.
    pub fn asked_at(&self, err: f64) {
        self.err.set(err);
    }

    /// Whether the fine grid is to be asked on the way, with the commutator at `err` and `conv` wanted: near the solution
    /// ([`NEAR`]), and again where what the grids answer differently to the way from there ([`DIFFERENT`]) is all that is
    /// left, if that is well above `conv`. Iterations below it would lead to the solution of another functional.
    pub fn wanted(&self, err: f64, conv: f64) -> bool {
        match *self.at.borrow() {
            None => err < NEAR,
            Some(_) => err < DIFFERENT * self.err.get() && DIFFERENT * self.err.get() > 10.0 * conv,
        }
    }

    /// Energy and potentials for the electrons with the densities `d` on the way, and whether they are those of the fine
    /// grid; `None` where only that one serves.
    pub fn evaluate(
        &self,
        ctx: &mut RunCtx,
        electrons: Electrons,
        d: &[Mat<f64>],
    ) -> Result<Option<(Xc, bool)>, String> {
        let mut at = self.at.borrow_mut();
        if let Some(at) = at.as_ref().filter(|at| at.d == d) {
            return Ok(Some((at.fine.clone(), true)));
        }
        if self.refused.get() >= REFUSED {
            return Ok(None);
        }
        let mut xc = (self.build)(ctx, electrons)?;
        *self.last.borrow_mut() = Some((d.to_vec(), xc.clone()));
        if let Some(At { d: d0, fine, coarse }) = at.as_mut() {
            if coarse.is_none() {
                *coarse = Some((self.build)(ctx, Electrons::Matrices(d0))?);
            }
            let coarse = coarse.as_ref().expect("just made");
            xc.energy += fine.energy - coarse.energy;
            for (((v, f), c), (d, d0)) in
                xc.potentials.iter_mut().zip(&fine.potentials).zip(&coarse.potentials).zip(d.iter().zip(&*d0))
            {
                let more = f + c * Scale(-1.0);
                xc.energy += dot(&more, &(d - d0));
                *v += more;
            }
        }
        Ok(Some((xc, false)))
    }
}
