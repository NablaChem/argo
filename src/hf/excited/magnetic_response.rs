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
//! ROHF has one set of orbitals for both spins: a rotation between two of them, of different occupation, is an unknown of
//! its own and an excitation of either spin or of both. With T from these unknowns to the excitations of the spins,
//! the equations are Tᵀ (…) T, and the orbital energy differences become the commutators of the rotation with the Fock matrix
//! of each spin, which the orbitals do not diagonalize.
//!
//! In a solvent (`inputs_in_solvent`) the equations are the same: a density without a Coulomb potential does not polarize
//! it, so it is only in the orbitals, their energies or Fock matrices, and b.
//!
//! A product takes one exchange matrix per channel, of the antisymmetric density. The space is extended by the residuals
//! divided by a model of A without Coulomb integrals (`model.rs`).

use faer::prelude::Solve;
use faer::{Mat, Side};

use super::iterative::{self, Space};
use super::{Method, Spin, davidson, dense, model};
use crate::hf::magnetic::MagneticField;
use crate::hf::{ScfResult, jk_df};
use crate::input::{Molecule, Reference};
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

/// The unknowns of the equations: the excitations of every channel, or for ROHF the rotations of its orbitals.
struct Unknowns<'a> {
    space: &'a Space<'a>,
    shared: Option<Shared>,
}

/// Of ROHF.
struct Shared {
    /// (p, q), p of lower occupation.
    pairs: Vec<(usize, usize)>,
    /// Per pair: its excitations in the space.
    places: Vec<Vec<usize>>,
    /// Fock matrices of the spins over the orbitals.
    focks: [Mat<f64>; 2],
}

impl<'a> Unknowns<'a> {
    fn new(r: &ScfResult, space: &'a Space<'a>) -> Unknowns<'a> {
        let shared = (r.reference == Reference::RestrictedOpen).then(|| {
            let c = &r.mo_coeff;
            let place = |s: usize, p: usize, q: usize| {
                let (start, nv, no) = space.parts[s];
                (p >= no && q < no).then(|| start + nv * q + p - no)
            };
            let all = (0..r.nalpha).flat_map(|q| (r.nbeta..c.ncols()).map(move |p| (p, q)));
            let (pairs, places) = all
                .map(|(p, q)| ((p, q), [0, 1].into_iter().filter_map(|s| place(s, p, q)).collect::<Vec<_>>()))
                .filter(|x| !x.1.is_empty())
                .unzip();
            let focks = r.focks.as_ref().expect("Fock matrices of an open shell");
            Shared { pairs, places, focks: [0, 1].map(|s| c.transpose() * (&focks[s] * c)) }
        });
        Unknowns { space, shared }
    }

    /// T x.
    fn excitations(&self, x: &Mat<f64>) -> Mat<f64> {
        let Some(shared) = &self.shared else { return x.clone() };
        let mut out = Mat::zeros(self.space.gaps.len(), x.ncols());
        for k in 0..x.ncols() {
            for (row, places) in shared.places.iter().enumerate() {
                places.iter().for_each(|&i| out[(i, k)] = x[(row, k)]);
            }
        }
        out
    }

    /// Tᵀ x.
    fn rotations(&self, x: Mat<f64>) -> Mat<f64> {
        let Some(shared) = &self.shared else { return x };
        let sum = |row: usize, k: usize| shared.places[row].iter().map(|&i| x[(i, k)]).sum();
        Mat::from_fn(shared.pairs.len(), x.ncols(), sum)
    }

    /// Adds the part of the Fock matrices at fixed density, for `x` over the unknowns, to `out` over the excitations.
    fn add_one_electron(&self, x: &Mat<f64>, out: &mut Mat<f64>) {
        let Some(shared) = &self.shared else {
            for k in 0..x.ncols() {
                let of = x.col_as_slice(k).iter().zip(&self.space.gaps);
                out.col_as_slice_mut(k).iter_mut().zip(of).for_each(|(o, (x, gap))| *o += gap * x);
            }
            return;
        };
        let n = shared.focks[0].nrows();
        for k in 0..x.ncols() {
            // [F, U] of the symmetric U.
            let mut u = Mat::<f64>::zeros(n, n);
            for (&(p, q), x) in shared.pairs.iter().zip(x.col_as_slice(k)) {
                u[(p, q)] = *x;
                u[(q, p)] = *x;
            }
            for (s, f) in shared.focks.iter().enumerate() {
                let (_, nv, no) = self.space.parts[s];
                let fu = f * &u;
                let commutator = &fu - fu.transpose();
                let mut to = self.space.part_mut(out, k, s);
                to += commutator.submatrix(no, 0, nv, no);
            }
        }
    }

    /// The whole matrix of the equations of ROHF from A − B of the spins.
    fn whole(&self, shared: &Shared, mut minus: Mat<f64>) -> Mat<f64> {
        for (i, gap) in self.space.gaps.iter().enumerate() {
            minus[(i, i)] -= gap;
        }
        // Per column (p, q): [F, U] of U = E_pq + E_qp, whose elements are in the rows and columns p and q.
        let m = shared.pairs.len();
        let mut out = Mat::<f64>::zeros(m, m);
        for (col, (&(p, q), from)) in shared.pairs.iter().zip(&shared.places).enumerate() {
            for (row, (&(a, i), to)) in shared.pairs.iter().zip(&shared.places).enumerate() {
                let two: f64 = to.iter().flat_map(|&x| from.iter().map(move |&y| (x, y))).map(|at| minus[at]).sum();
                let mut one = 0.0;
                if [a, i].iter().any(|x| *x == p || *x == q) {
                    for (s, f) in shared.focks.iter().enumerate() {
                        let no = self.space.parts[s].2;
                        if a >= no && i < no {
                            let of = |x: usize, y: usize, v: f64| if x == y { v } else { 0.0 };
                            one +=
                                of(i, q, f[(a, p)]) + of(i, p, f[(a, q)]) - of(a, p, f[(q, i)]) - of(a, q, f[(p, i)]);
                        }
                    }
                }
                out[(row, col)] = one + two;
            }
        }
        out
    }

    /// Divides the residual `r` by about the matrix of the equations.
    fn corrected(&self, r: &[f64], model: Option<&model::Solved>) -> Vec<f64> {
        let gaps = &self.space.gaps;
        match (&self.shared, model) {
            (None, Some(model)) => model.divide(r, gaps, 0.0),
            (Some(shared), _) => {
                let gap = |places: &Vec<usize>| places.iter().map(|&i| gaps[i]).sum::<f64>();
                r.iter().zip(&shared.places).map(|(r, places)| r / gap(places).max(1e-1)).collect()
            }
            _ => unreachable!("channels of their own have a model"),
        }
    }
}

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
    let unknowns = Unknowns::new(scf, &space);
    let b = unknowns.rotations(right(&space, field));
    let m = b.nrows();
    let size = |x: &Mat<f64>, k: usize| x.col(k).norm_l2();
    let largest = (0..3).map(|k| size(&b, k)).fold(0.0, f64::max);
    // (Atoms, and molecules without excitations, have no response.)
    if largest < 1e-12 {
        return Ok(MagneticResponse { u: Mat::zeros(space.gaps.len(), 3), model: scf.model });
    }
    let model = match unknowns.shared {
        None => Some(model::Model::new(mol, basis, &space)?.solve(Spin::Triplet)),
        Some(_) => None,
    };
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
            return Ok(MagneticResponse { u: unknowns.excitations(&u), model: scf.model });
        }
        let mut new = Mat::<f64>::zeros(m, open.len());
        for (c, &k) in open.iter().enumerate() {
            new.col_as_slice_mut(c).copy_from_slice(&unknowns.corrected(residual.col_as_slice(k), model.as_ref()));
        }
        let new = davidson::orthonormal(&v, new);
        if new.ncols() == 0 {
            break;
        }
        let mut made = products(ctx, &space, &unknowns.excitations(&new))?;
        unknowns.add_one_electron(&new, &mut made);
        let made = unknowns.rotations(made);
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

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        Some(self.inputs())
    }

    fn output(&self) -> Kind {
        Kind::MagneticResponse
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        if fits(inputs) { dense::estimate(self.fitting, inputs, ctx) } else { None }
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [Value::MagneticField(field), _, basis, Value::Scf(r), eri @ ..] = inputs else { unreachable!() };
        r.without_functional()?;
        used(&[Paper::Ditchfield1974]);
        let space = Space::of(r);
        let b = right(&space, field);
        let u = if b.nrows() == 0 {
            b
        } else {
            let ints = dense::integrals(ctx, basis.basis(), r, eri)?;
            let (_, minus) = dense::matrices(r, &ints, Spin::Triplet);
            drop(ints);
            let unknowns = Unknowns::new(r, &space);
            match &unknowns.shared {
                None => solve(&minus, &b)?,
                Some(shared) => {
                    let u = solve(&unknowns.whole(shared, minus), &unknowns.rotations(b))?;
                    unknowns.excitations(&u)
                }
            }
        };
        Ok(Value::MagneticResponse(Box::new(MagneticResponse { u, model: r.model })))
    }
}

fn run_search(ctx: &mut RunCtx, inputs: &[&Value], products: &mut Products) -> Result<Value, String> {
    let [Value::MagneticField(field), mol, basis, Value::Scf(r), ..] = inputs else { unreachable!() };
    r.without_functional()?;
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

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        Some(self.inputs())
    }

    fn output(&self) -> Kind {
        Kind::MagneticResponse
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        if fits(inputs) { iterative::estimate_direct(inputs, ctx) } else { None }
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [_, _, _, Value::Scf(r), Value::Eri(Eri::Direct(eri))] = inputs else { unreachable!() };
        r.without_functional()?;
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

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        Some(self.inputs())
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

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        Some(self.inputs())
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
