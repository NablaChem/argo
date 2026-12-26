//! `hf.resp.magnetic.*`: the response of the orbitals to a static uniform magnetic field.
//!
//! The first-order density of an imaginary perturbation is antisymmetric, so it makes no Coulomb potential, and with
//! the right-hand side b of `hf/magnetic.rs` for each direction of the field (Ditchfield, Mol. Phys. 27, 789 (1974))
//!
//!   (A − B) u = −b,   i X = i [C_v u C_oᵀ − (C_v u C_oᵀ)ᵀ − C_o S_oo C_oᵀ] the change of a channel's density.
//!
//! | edge                      | integrals and products     | equations        |
//! |---------------------------|----------------------------|------------------|
//! | `hf.resp.magnetic.dense`    | those of `hf.exc.dense`    | the whole matrix |
//! | `hf.resp.magnetic.dense.df` | those of `hf.exc.dense.df` | the whole matrix |
//! | `hf.resp.magnetic.direct`   | those of `hf.exc.direct`   | one space for all directions |
//! | `hf.resp.magnetic.df`       | those of `hf.exc.df`       | one space for all directions |
//! | `hf.resp.magnetic.jk`       | those of `hf.exc.jk`       | one space for all directions |
//!
//! A product takes one exchange matrix per channel, of the antisymmetric density. The space is extended by the residuals
//! divided by a model of A without Coulomb integrals (`model.rs`).

use faer::prelude::Solve;
use faer::{Mat, Side};

use super::iterative::{self, Space};
use super::{Method, Spin, davidson, dense, model};
use crate::hf::magnetic::MagneticField;
use crate::hf::{ScfResult, jk_df};
use crate::input::Molecule;
use crate::integrals::Basis;
use crate::papers::{Paper, used};
use crate::planner::{Edge, Eri, Estimate, Kind, Model, PlanCtx, RunCtx, Shape, Value};

/// The response to a field along x, y and z.
pub struct MagneticResponse {
    /// u: a column per direction over all excitations (channel by channel, empty orbitals fastest).
    pub u: Mat<f64>,
    pub model: Model,
}

impl MagneticResponse {
    /// X of all electrons, per direction.
    pub fn densities(&self, r: &ScfResult, field: &MagneticField) -> [Mat<f64>; 3] {
        let space = Space::of(r);
        let weight = crate::hf::orbitals::weight(space.channels.len());
        std::array::from_fn(|k| {
            let n = field.overlap[k].nrows();
            let mut x = Mat::<f64>::zeros(n, n);
            for s in 0..space.channels.len() {
                let (change, co) = space.factors(&self.u, k, s);
                let kept = co.transpose() * (&field.overlap[k] * &co);
                // (−½ C_o S_oo on both sides: S_oo is antisymmetric.)
                let half = (change - &co * kept * faer::Scale(0.5)) * co.transpose();
                x += (&half - half.transpose()) * faer::Scale(weight);
            }
            x
        })
    }
}

/// Iterations and products of the search.
pub(super) const ITERATIONS: f64 = 6.0;
pub(super) const PRODUCTS: f64 = 16.0;
const MAX_ITERATIONS: usize = 60;

pub(super) fn shape(excitations: f64, model: Model) -> Shape {
    Shape::MagneticResponse { excitations: excitations as usize, model }
}

const UNSTABLE: &str = "the response to a magnetic field is not defined here: the Hartree-Fock solution is unstable, \
                        complex orbitals have a lower energy";

/// b: a column per direction.
fn right(space: &Space, field: &MagneticField) -> Mat<f64> {
    let mut b = Mat::zeros(space.gaps.len(), 3);
    for (s, blocks) in field.right.iter().enumerate() {
        blocks.iter().enumerate().for_each(|(k, m)| space.part_mut(&mut b, k, s).copy_from(m));
    }
    b
}

/// The solution of `m` x = −`b`, if `m` is positive definite.
fn solve(m: &Mat<f64>, b: &Mat<f64>) -> Result<Mat<f64>, String> {
    let l = m.llt(Side::Lower).map_err(|_| UNSTABLE.to_string())?;
    Ok(-l.solve(b))
}

/// The two-electron part of (A − B) b for every column of b.
type Products<'a> = dyn FnMut(&mut RunCtx, &Space, &Mat<f64>) -> Result<Mat<f64>, String> + 'a;

/// The response from products with trial vectors.
fn search(
    ctx: &mut RunCtx,
    (mol, basis, scf): (&Molecule, &Basis, &ScfResult),
    field: &MagneticField,
    products: &mut Products,
) -> Result<MagneticResponse, String> {
    let start = std::time::Instant::now();
    let space = Space::of(scf);
    let b = right(&space, field);
    let m = b.nrows();
    let size = |x: &Mat<f64>, k: usize| x.col(k).norm_l2();
    let largest = (0..3).map(|k| size(&b, k)).fold(0.0, f64::max);
    // (Atoms, and molecules without excitations, have no response.)
    if largest < 1e-12 {
        return Ok(MagneticResponse { u: Mat::zeros(m, 3), model: scf.model });
    }
    let model = model::Model::new(mol, basis, &space)?.solve(Spin::Triplet);
    let tolerance = davidson::residual(ctx.accuracy()) * largest;
    let (mut v, mut h) = (Mat::<f64>::zeros(m, 0), Mat::<f64>::zeros(m, 0));
    let (mut u, mut residual) = (Mat::<f64>::zeros(m, 3), b.clone());
    for iteration in 0..MAX_ITERATIONS {
        let open: Vec<usize> = (0..3).filter(|&k| size(&residual, k) > tolerance).collect();
        if open.is_empty() {
            ctx.progress(&format!(
                "  magnetic field: {} products in {iteration} iterations {:.2} s",
                v.ncols(),
                start.elapsed().as_secs_f64()
            ));
            return Ok(MagneticResponse { u, model: scf.model });
        }
        let mut new = Mat::<f64>::zeros(m, open.len());
        for (c, &k) in open.iter().enumerate() {
            new.col_as_slice_mut(c).copy_from_slice(&model.divide(residual.col_as_slice(k), &space.gaps, 0.0));
        }
        let new = davidson::orthonormal(&v, new);
        if new.ncols() == 0 {
            break;
        }
        let mut made = products(ctx, &space, &new)?;
        for k in 0..new.ncols() {
            let of = new.col_as_slice(k).iter().zip(&space.gaps);
            made.col_as_slice_mut(k).iter_mut().zip(of).for_each(|(o, (x, gap))| *o += gap * x);
        }
        davidson::append(&mut v, &new);
        davidson::append(&mut h, &made);
        let inside = v.transpose() * &h;
        let c = solve(&((&inside + inside.transpose()) * faer::Scale(0.5)), &(v.transpose() * &b))?;
        u = &v * &c;
        // Inside the space the equations are solved, but for the products' lack of symmetry (on grids), which no further
        // vector changes.
        residual = &b + &h * &c;
        let known = v.transpose() * &residual;
        residual -= &v * known;
    }
    Err("the response to the magnetic field does not converge".into())
}

const INPUTS: &[Kind] = &[Kind::MagneticField, Kind::Molecule, Kind::Basis, Kind::Scf, Kind::Eri];

/// Whether the field's equations are those of the solution.
fn fits(inputs: &[&Shape]) -> bool {
    matches!((inputs[0], inputs[3]), (Shape::MagneticField { model: a, .. }, Shape::Scf { model: b, .. }) if a == b)
}

/// `hf.resp.magnetic.dense` (exact) and `hf.resp.magnetic.dense.df` (with the fitted integrals the SCF kept).
pub struct Dense {
    pub fitting: bool,
}

impl Edge for Dense {
    fn id(&self) -> &'static str {
        if self.fitting { "hf.resp.magnetic.dense.df" } else { "hf.resp.magnetic.dense" }
    }

    fn inputs(&self) -> &'static [Kind] {
        if self.fitting { INPUTS } else { &[Kind::MagneticField, Kind::Molecule, Kind::Basis, Kind::Scf] }
    }

    fn output(&self) -> Kind {
        Kind::MagneticResponse
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        if fits(inputs) { dense::estimate(self.fitting, inputs, ctx) } else { None }
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [Value::MagneticField(field), _, basis, Value::Scf(r), eri @ ..] = inputs else { unreachable!() };
        used(&[Paper::Ditchfield1974]);
        let b = right(&Space::of(r), field);
        let u = if b.nrows() == 0 {
            b
        } else {
            let ints = dense::integrals(ctx, basis.basis(), r, eri)?;
            let (_, minus) = dense::matrices(r, &ints, Spin::Triplet);
            drop(ints);
            solve(&minus, &b)?
        };
        Ok(Value::MagneticResponse(Box::new(MagneticResponse { u, model: r.model })))
    }
}

fn run_search(ctx: &mut RunCtx, inputs: &[&Value], products: &mut Products) -> Result<Value, String> {
    let [Value::MagneticField(field), mol, basis, Value::Scf(r), ..] = inputs else { unreachable!() };
    used(&[Paper::Ditchfield1974, Paper::Pople1979]);
    let found = search(ctx, (mol.molecule(), basis.basis(), r), field, products)?;
    Ok(Value::MagneticResponse(Box::new(found)))
}

/// `hf.resp.magnetic.direct`.
pub struct Direct;

impl Edge for Direct {
    fn id(&self) -> &'static str {
        "hf.resp.magnetic.direct"
    }

    fn inputs(&self) -> &'static [Kind] {
        INPUTS
    }

    fn output(&self) -> Kind {
        Kind::MagneticResponse
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        if fits(inputs) { iterative::estimate_direct(inputs, ctx) } else { None }
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [_, _, _, Value::Scf(r), Value::Eri(Eri::Direct(eri))] = inputs else { unreachable!() };
        let per_pass = iterative::vectors_per_pass(eri.nbf(), r.channels().len(), ctx.cores(), ctx.memory_bytes());
        let threshold = ctx.accuracy().integral_threshold();
        run_search(ctx, inputs, &mut |_, space, b| Ok(iterative::direct_odd(eri, space, per_pass, threshold, b)))
    }
}

/// `hf.resp.magnetic.jk`.
pub struct Builds;

impl Edge for Builds {
    fn id(&self) -> &'static str {
        "hf.resp.magnetic.jk"
    }

    fn inputs(&self) -> &'static [Kind] {
        INPUTS
    }

    fn output(&self) -> Kind {
        Kind::MagneticResponse
    }

    fn inner(&self) -> &'static [Kind] {
        &[Kind::Jk]
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        if fits(inputs) { iterative::estimate_builds(inputs, ctx) } else { None }
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let eri = inputs[4];
        run_search(ctx, inputs, &mut |ctx, space, b| iterative::by_builds_odd(ctx, eri, space, b))
    }
}

/// `hf.resp.magnetic.df`.
pub struct Kept;

impl Edge for Kept {
    fn id(&self) -> &'static str {
        "hf.resp.magnetic.df"
    }

    fn inputs(&self) -> &'static [Kind] {
        INPUTS
    }

    fn output(&self) -> Kind {
        Kind::MagneticResponse
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        if fits(inputs) { iterative::estimate_fitted(inputs, ctx) } else { None }
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [Value::MagneticField(field), _, _, scf, eri @ Value::Eri(Eri::Df(t))] = inputs else { unreachable!() };
        let Value::Scf(r) = scf else { unreachable!() };
        let orbitals = iterative::over_orbitals(&field.shape(), &scf.shape(), eri, ctx);
        let mo = if orbitals { Some(jk_df::orbital_integrals::<f64>(t, &r.channels())?) } else { None };
        // (Triplets have no Coulomb part.)
        run_search(ctx, inputs, &mut |_, space, b| {
            let [_, minus] = iterative::fitted(t, mo.as_deref(), space, Method::Tdhf, Spin::Triplet, b)?;
            Ok(minus)
        })
    }
}
