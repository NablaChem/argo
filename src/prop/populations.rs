//! Electrons shared out by basis functions: Mulliken charges, and the bond orders of Mayer and Wiberg.
//!
//! With the density D_c of a channel (α, β, or all electrons of a closed shell) and its weight w (electrons per
//! orbital):
//! - Mulliken: q_A = Z_A − Σ_c Σ_{μ∈A} (D_c S)_μμ.
//! - Mayer: B_AB = (2/w) Σ_c Σ_{μ∈A, ν∈B} (D_c S)_μν (D_c S)_νμ, that is Σ (DS)(DS) of a closed shell and
//!   2 Σ [(D_α S)(D_α S) + (D_β S)(D_β S)] of an open one.
//! - Wiberg: the same with S^½ D_c S^½, the density over Löwdin's orthogonal functions, in place of D_c S.
//!
//! Löwdin's functions depend on the normalization of Cartesian d functions and higher ones (here as in Psi4: xx has
//! norm 1, xy does not), and with them Wiberg's bond orders on the orientation of the molecule: a known defect of
//! such bases. Those of spherical functions and Mayer's do not.
//!
//! All follow from the occupied orbitals, D_c = w C Cᵀ.

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Side};

use super::{Property, dense, shape};
use crate::integrals::Basis;
use crate::papers::{Paper, used};
use crate::planner::{Edge, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

pub struct Mulliken;

pub struct BondOrders {
    pub wiberg: bool,
}

const INPUTS: &[Kind] = &[Kind::Molecule, Kind::Basis, Kind::Overlap, Kind::Scf];

fn estimate(inputs: &[&Shape], numbers: usize, matrices: u64, ctx: &PlanCtx) -> Option<(Estimate, Shape)> {
    let [_, Shape::Basis { nbf, .. }, _, Shape::Scf { model, .. }] = inputs else { return None };
    Some((dense(*nbf, matrices, ctx.cores()), shape(numbers, *model)))
}

/// The atom of every basis function.
pub(crate) fn atoms(basis: &Basis) -> Vec<usize> {
    let mut of = vec![0; basis.nbf];
    basis.shells.iter().for_each(|s| of[s.start..s.start + s.nfunc()].fill(s.atom));
    of
}

fn product(a: faer::MatRef<f64>, b: faer::MatRef<f64>, factor: f64) -> Mat<f64> {
    let mut out = Mat::zeros(a.nrows(), b.ncols());
    matmul(out.as_mut(), Accum::Replace, a, b, factor, faer::get_global_parallelism());
    out
}

impl Edge for Mulliken {
    fn id(&self) -> &'static str {
        "prop.charges.mulliken"
    }

    fn inputs(&self) -> &'static [Kind] {
        INPUTS
    }

    fn output(&self) -> Kind {
        Kind::MullikenCharges
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let Shape::Molecule { natm, .. } = inputs[0] else { return None };
        estimate(inputs, *natm, 1, ctx)
    }

    fn run(&self, inputs: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
        used(&[Paper::Mulliken1955]);
        let [mol, basis, s, Value::Scf(r)] = inputs else { unreachable!() };
        let of = atoms(basis.basis());
        let mut q: Vec<f64> = mol.molecule().charges().iter().map(|&z| f64::from(z)).collect();
        let channels = r.channels();
        let weight = 2.0 / channels.len() as f64;
        for (c, nocc) in channels {
            let c = c.subcols(0, nocc);
            let sc = product(s.mat().as_ref(), c, weight);
            for i in 0..nocc {
                for (m, atom) in of.iter().enumerate() {
                    q[*atom] -= c[(m, i)] * sc[(m, i)];
                }
            }
        }
        Ok(Value::Property(Property::Charges(q), r.model))
    }
}

impl Edge for BondOrders {
    fn id(&self) -> &'static str {
        if self.wiberg { "prop.bonds.wiberg" } else { "prop.bonds.mayer" }
    }

    fn inputs(&self) -> &'static [Kind] {
        INPUTS
    }

    fn output(&self) -> Kind {
        if self.wiberg { Kind::WibergBondOrders } else { Kind::MayerBondOrders }
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let Shape::Molecule { natm, .. } = inputs[0] else { return None };
        estimate(inputs, natm * natm, 4, ctx)
    }

    fn run(&self, inputs: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, s, Value::Scf(r)] = inputs else { unreachable!() };
        let (of, natm) = (atoms(basis.basis()), mol.molecule().natm());
        let root = self.wiberg.then(|| root(s.mat()));
        used(if self.wiberg { &[Paper::Wiberg1968, Paper::Lowdin1950] } else { &[Paper::Mayer1983] });
        let mut b = Mat::zeros(natm, natm);
        let channels = r.channels();
        let weight = 2.0 / channels.len() as f64;
        for (c, nocc) in channels {
            let c = c.subcols(0, nocc);
            let p = match &root {
                Some(root) => {
                    let l = product(root.as_ref(), c, 1.0);
                    product(l.as_ref(), l.transpose(), weight)
                }
                None => product(c, product(s.mat().as_ref(), c, 1.0).transpose(), weight),
            };
            for (n, &y) in of.iter().enumerate() {
                for (m, &x) in of.iter().enumerate().filter(|(_, x)| **x != y) {
                    b[(x, y)] += 2.0 / weight * p[(m, n)] * p[(n, m)];
                }
            }
        }
        Ok(Value::Property(Property::BondOrders(b), r.model))
    }
}

/// S^½.
pub(crate) fn root(s: &Mat<f64>) -> Mat<f64> {
    let evd = s.self_adjoint_eigen(Side::Lower).expect("symmetric eigensolver failed");
    let (w, u) = (evd.S().column_vector(), evd.U());
    let scaled = Mat::from_fn(s.nrows(), s.nrows(), |i, k| u[(i, k)] * w[k].max(0.0).sqrt());
    product(scaled.as_ref(), u.transpose(), 1.0)
}
