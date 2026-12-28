//! `hf.dynamic.*`: the response of the orbitals to the electric field of light, for many wavelengths at once.
//!
//! With H± = A ± B of the excitations that keep the spin (`mod.rs`), the dipole r_ai = ⟨a|r − O|i⟩ about the centre of
//! the nuclear charge and the frequency z = ω + iγ, the parts of the response that are even and odd in time are
//!
//!   (H₊ H₋ − z²) y = r,   p = H₋ y.
//!
//! γ, the half width of every excitation's line at half its height, keeps them finite at resonance, and their imaginary
//! part is what the light loses. Nothing is summed over excited states.
//!
//! A solvent answers to what the light does to the density as fast as to a vertical excitation, with n², around a ground
//! state in equilibrium: its part is in H₊ (`solvent.rs`), at all wavelengths. The light is that at the molecule: a factor
//! for the field in the cavity would be one for comparisons with measurements.
//!
//! | edge                  | integrals and products | equations        |
//! |-----------------------|------------------------|------------------|
//! | `hf.dynamic.dense`    | those of `hf.exc.dense`    | the whole matrix |
//! | `hf.dynamic.dense.df` | those of `hf.exc.dense.df` | the whole matrix |
//! | `hf.dynamic.direct`   | those of `hf.exc.direct`   | one space for all wavelengths |
//! | `hf.dynamic.df`       | those of `hf.exc.df`       | one space for all wavelengths |
//! | `hf.dynamic.jk`       | those of `hf.exc.jk`       | one space for all wavelengths |
//!
//! The matrices do not depend on the wavelength. Whole, they are diagonalized once. Otherwise y and p of all wavelengths
//! and directions are expanded in one space V, in which a further wavelength costs no product. The space is
//! extended by the residuals R₁ = H₊ p − z² y − r and R₂ = H₋ y − p, corrected with a model of A (`model.rs`) in
//! place of both H±: δy = −(A² − z²)⁻¹ (R₁ + A R₂), δp = A δy + R₂. The corrections of neighbouring wavelengths are much
//! alike: only the few directions that matter in all of them become new vectors.

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatRef};

use super::iterative::{self, Space};
use super::model::Solved;
use super::solvent::Around;
use super::{Method, Spin, Spins, Wanted, davidson, dense, model};
use crate::hf::linalg::eigh;
use crate::hf::{ScfResult, jk_df};
use crate::input::Molecule;
use crate::integrals::{Basis, moments};
use crate::papers::{Paper, used};
use crate::planner::{Edge, Eri, Estimate, Kind, Model, PlanCtx, RunCtx, Shape, Value};
use crate::prop::Light;
use crate::solvent::Speed;

/// The response at every wavelength.
pub struct DynamicResponse {
    /// The spaces y and p are expanded in: columns over all excitations (channel by channel, empty orbitals fastest).
    pub y_space: Mat<f64>,
    pub p_space: Mat<f64>,
    /// Per wavelength.
    pub at: Vec<Coefficients>,
    pub model: Model,
}

/// y and p in their spaces, real and imaginary part, a column per direction of the field.
pub struct Coefficients {
    pub y: [Mat<f64>; 2],
    pub p: [Mat<f64>; 2],
}

/// Iterations and products of the search: they grow little with the molecule, and less with the wavelengths.
pub(super) const ITERATIONS: f64 = 11.0;
pub(super) const PRODUCTS: f64 = 170.0;
/// Vectors held per wavelength: residuals and corrections of y and p, real and imaginary, of three directions.
pub(super) const COLUMNS: usize = 24;
const MAX_ITERATIONS: usize = 60;
/// Directions of all corrections together smaller than this share of the largest one are left for later. (From 0.02
/// to 0.2 the products are as many.)
const SMALL: f64 = 0.05;

pub(super) fn shape(excitations: f64, vectors: f64, wavelengths: usize, model: Model) -> Shape {
    let numbers = 2.0 * excitations * vectors + 12.0 * vectors * wavelengths as f64;
    Shape::DynamicResponse { numbers: numbers as usize, model }
}

/// The spin of the excitations light makes.
fn spin(r: &ScfResult) -> Spin {
    if r.channels().len() == 1 { Spin::Singlet } else { Spin::Mixed }
}

/// What light excites, for the solvent: it is as fast as light, for all of the response to it.
pub(super) fn excited(closed: bool) -> Wanted {
    let spins = if closed { Spins::Singlet } else { Spins::Mixed };
    Wanted { method: Method::Tdhf, count: 0, spins, speed: Speed::Optical }
}

/// The solvent around the solution, for the response to light.
fn around(r: &ScfResult) -> Option<Around<'_>> {
    Around::of(r, &excited(r.channels().len() == 1))
}

/// r: a column per direction.
fn dipoles(mol: &Molecule, basis: &Basis, space: &Space) -> Mat<f64> {
    let blocks = moments::dipole(basis, crate::prop::charge_centre(mol));
    let mut out = Mat::zeros(space.gaps.len(), 3);
    for (k, m) in blocks.iter().enumerate() {
        for (s, &(c, no)) in space.channels.iter().enumerate() {
            let block = c.subcols(no, c.ncols() - no).transpose() * (m * c.subcols(0, no));
            space.part_mut(&mut out, k, s).copy_from(block);
        }
    }
    out
}

fn mul(a: MatRef<f64>, b: MatRef<f64>) -> Mat<f64> {
    let mut out = Mat::zeros(a.nrows(), b.ncols());
    matmul(out.as_mut(), Accum::Replace, a, b, 1.0, faer::get_global_parallelism());
    out
}

/// 1/(e² − z²), real and imaginary part.
fn resolvent(e: f64, (w, g): (f64, f64)) -> [f64; 2] {
    let (a, b) = (e * e - w * w + g * g, 2.0 * w * g);
    let size = a * a + b * b;
    [a / size, b / size]
}

/// The coefficients over the solutions (energies `e`, X + Y = `plus`, X − Y = `minus`) of H± for the right side `r`:
/// of y over X − Y, of p over X + Y.
fn over_solutions(e: &[f64], plus: &Mat<f64>, r: &Mat<f64>, light: &Light) -> Vec<Coefficients> {
    let c = mul(plus.transpose(), r.as_ref());
    let at = |z: (f64, f64)| {
        let f: Vec<[f64; 2]> = e.iter().map(|&e| resolvent(e, z)).collect();
        let y = [0, 1].map(|x| Mat::from_fn(c.nrows(), c.ncols(), |n, k| f[n][x] * c[(n, k)]));
        let p = [0, 1].map(|x: usize| Mat::from_fn(c.nrows(), c.ncols(), |n, k| e[n] * y[x][(n, k)]));
        Coefficients { y, p }
    };
    light.frequencies().into_iter().map(at).collect()
}

/// All solutions of H± of the solution `r`, or why there is no response.
fn solutions(r: &ScfResult, plus: &Mat<f64>, minus: &Mat<f64>) -> Result<(Vec<f64>, Mat<f64>, Mat<f64>), String> {
    let (e, xpy, xmy, _) =
        dense::solve(plus, minus, Method::Tdhf, spin(r), dense::zero(r)).map_err(|_| UNSTABLE.to_string())?;
    Ok((e, xpy, xmy))
}

const UNSTABLE: &str = "the response to light is not defined here: the Hartree-Fock solution is not a minimum of the \
                        energy, other orbitals have a lower one. For a closed shell, method \"uhf\" may find them";

/// The two-electron parts of H₊ b and H₋ b for every column of b.
type Products<'a> = dyn FnMut(&mut RunCtx, &Space, &Mat<f64>) -> Result<[Mat<f64>; 2], String> + 'a;

/// The response from products with trial vectors.
fn search(
    ctx: &mut RunCtx,
    (mol, basis, scf): (&Molecule, &Basis, &ScfResult),
    light: &Light,
    products: &mut Products,
) -> Result<DynamicResponse, String> {
    let start = std::time::Instant::now();
    let around = around(scf);
    let (space, spin) = (Space::of(scf), spin(scf));
    let model = model::Model::new(mol, basis, &space)?.solve(spin);
    let r = dipoles(mol, basis, &space);
    let tolerance = davidson::residual(ctx.accuracy());
    let m = r.nrows();
    let (mut v, mut hp, mut hm) = (Mat::<f64>::zeros(m, 0), Mat::<f64>::zeros(m, 0), Mat::<f64>::zeros(m, 0));
    let mut at: Vec<Coefficients> = Vec::new();
    for iteration in 0..MAX_ITERATIONS {
        let new = corrections(&space, &model, &r, light, (&v, &hp, &hm), &at, tolerance);
        let new = if new.ncols() == 0 { new } else { davidson::orthonormal(&v, new) };
        if new.ncols() == 0 {
            let left = largest_residual(&r, light, (&v, &hp, &hm), &at);
            if left > tolerance {
                return Err(format!("the response to light does not converge: a residual of {left:.0e} is left"));
            }
            ctx.progress(&format!(
                "  {} wavelengths: {} products in {iteration} iterations {:.2} s",
                light.wavelengths.len(),
                v.ncols(),
                start.elapsed().as_secs_f64()
            ));
            return Ok(DynamicResponse { p_space: v.clone(), y_space: v, at, model: scf.model });
        }
        let [mut p, mut q] = products(ctx, &space, &new)?;
        if let Some(around) = &around {
            around.add_to_products(&space, Method::Tdhf, spin, &new, &mut p);
        }
        for k in 0..new.ncols() {
            for ((p, q), (b, gap)) in (p.col_as_slice_mut(k).iter_mut())
                .zip(q.col_as_slice_mut(k))
                .zip(new.col_as_slice(k).iter().zip(&space.gaps))
            {
                *p += gap * b;
                *q += gap * b;
            }
        }
        for (all, new) in [(&mut v, &new), (&mut hp, &p), (&mut hm, &q)] {
            *all = beside(all, new);
        }
        let projected = |h: &Mat<f64>| {
            let h = mul(v.transpose(), h.as_ref());
            (&h + h.transpose()) * faer::Scale(0.5)
        };
        let (e, plus, minus) = solutions(scf, &projected(&hp), &projected(&hm))?;
        // From the solutions in the space to the space.
        at = over_solutions(&e, &plus, &mul(v.transpose(), r.as_ref()), light);
        for c in &mut at {
            c.y = [0, 1].map(|x| &minus * &c.y[x]);
            c.p = [0, 1].map(|x| &plus * &c.p[x]);
        }
    }
    Err(format!("the response to light does not converge in {MAX_ITERATIONS} iterations"))
}

fn beside(a: &Mat<f64>, b: &Mat<f64>) -> Mat<f64> {
    let mut out = Mat::zeros(b.nrows(), a.ncols() + b.ncols());
    out.as_mut().subcols_mut(0, a.ncols()).copy_from(a);
    out.as_mut().subcols_mut(a.ncols(), b.ncols()).copy_from(b);
    out
}

type Expanded<'a> = (&'a Mat<f64>, &'a Mat<f64>, &'a Mat<f64>);

/// R₁ and R₂ of all wavelengths, side by side: for each the real parts of three directions, then the imaginary ones.
/// Only what lies outside of the space, so without the terms of y and p themselves: inside, the equations are solved, but
/// for the products' lack of symmetry (on grids), which no further vector changes.
fn residuals(r: &Mat<f64>, light: &Light, (v, hp, hm): Expanded, at: &[Coefficients]) -> [Mat<f64>; 2] {
    let frequencies = light.frequencies();
    let (k, n) = (v.ncols(), 6 * frequencies.len());
    let side_by_side = |f: &(dyn Fn(usize, usize, usize, usize) -> f64 + Sync)| {
        Mat::from_fn(k, n, |i, c| f(c / 6, c % 6 / 3, i, c % 3))
    };
    let mut first = Mat::zeros(r.nrows(), n);
    let mut second = Mat::zeros(r.nrows(), n);
    if k > 0 {
        let p = side_by_side(&|l, x, i, d| at[l].p[x][(i, d)]);
        let y = side_by_side(&|l, x, i, d| at[l].y[x][(i, d)]);
        first = mul(hp.as_ref(), p.as_ref());
        second = mul(hm.as_ref(), y.as_ref());
    }
    for l in 0..frequencies.len() {
        for d in 0..3 {
            first.col_as_slice_mut(6 * l + d).iter_mut().zip(r.col_as_slice(d)).for_each(|(x, r)| *x -= r);
        }
    }
    if k > 0 {
        for m in [&mut first, &mut second] {
            *m -= mul(v.as_ref(), mul(v.transpose(), m.as_ref()).as_ref());
        }
    }
    [first, second]
}

/// The norms of the residuals at wavelength `l` in direction `d` against that of the right side.
fn size(r: &Mat<f64>, residuals: &[Mat<f64>; 2], l: usize, d: usize) -> f64 {
    let square = |x: &[f64]| x.iter().map(|x| x * x).sum::<f64>();
    let all: f64 =
        residuals.iter().map(|m| square(m.col_as_slice(6 * l + d)) + square(m.col_as_slice(6 * l + 3 + d))).sum();
    // (A direction without a response, as along an atom's missing functions, has nothing to converge.)
    let whole = square(r.col_as_slice(d));
    if whole < 1e-20 { 0.0 } else { (all / whole).sqrt() }
}

fn largest_residual(r: &Mat<f64>, light: &Light, space: Expanded, at: &[Coefficients]) -> f64 {
    let all = residuals(r, light, space, at);
    (0..3 * light.wavelengths.len()).map(|x| size(r, &all, x / 3, x % 3)).fold(0.0, f64::max)
}

/// The directions to extend the space by: none if all residuals are below `tolerance`.
fn corrections(
    space: &Space,
    model: &Solved,
    r: &Mat<f64>,
    light: &Light,
    expanded: Expanded,
    at: &[Coefficients],
    tolerance: f64,
) -> Mat<f64> {
    let all = residuals(r, light, expanded, at);
    let open: Vec<(usize, usize)> = (0..light.wavelengths.len())
        .flat_map(|l| [0, 1, 2].map(|d| (l, d)))
        .filter(|&(l, d)| size(r, &all, l, d) > tolerance)
        .collect();
    let m = r.nrows();
    if open.is_empty() {
        return Mat::zeros(m, 0);
    }
    let frequencies = light.frequencies();
    // Real, then imaginary part of every open one.
    let pick = |from: &Mat<f64>| {
        let picked = Mat::from_fn(m, 2 * open.len(), |i, c| {
            let (l, d) = open[c / 2];
            from[(i, 6 * l + 3 * (c % 2) + d)]
        });
        model.turned(&picked, false)
    };
    let (first, second) = (pick(&all[0]), pick(&all[1]));
    drop(all);
    let e = model.all_energies(&space.gaps);
    // δy, then δp.
    let mut step = Mat::<f64>::zeros(m, 4 * open.len());
    for (c, &(l, _)) in open.iter().enumerate() {
        for i in 0..m {
            let w = [0, 1].map(|x| first[(i, 2 * c + x)] + e[i] * second[(i, 2 * c + x)]);
            let f = resolvent(e[i], frequencies[l]);
            let y = [f[1] * w[1] - f[0] * w[0], -f[0] * w[1] - f[1] * w[0]];
            for x in 0..2 {
                step[(i, 4 * c + x)] = y[x];
                step[(i, 4 * c + 2 + x)] = e[i] * y[x] + second[(i, 2 * c + x)];
            }
        }
    }
    let (squares, u) = eigh(&mul(step.transpose(), step.as_ref()));
    let largest = squares.last().copied().unwrap_or(0.0);
    let kept: Vec<usize> = (0..squares.len()).rev().filter(|&x| squares[x] > SMALL * SMALL * largest).collect();
    let directions = Mat::from_fn(u.nrows(), kept.len(), |i, x| u[(i, kept[x])] / squares[kept[x]].sqrt());
    model.turned(&mul(step.as_ref(), directions.as_ref()), true)
}

const INPUTS: &[Kind] = &[Kind::Light, Kind::Molecule, Kind::Basis, Kind::Scf, Kind::Eri];

/// Whether there is TD-HF for the solution.
fn has_response(scf: &Shape) -> bool {
    matches!(scf, Shape::Scf { reference, .. } if *reference != crate::input::Reference::RestrictedOpen)
}

/// `hf.dynamic.dense` (exact) and `hf.dynamic.dense.df` (with the fitted integrals the SCF kept).
pub struct Dense {
    pub fitting: bool,
}

impl Edge for Dense {
    fn id(&self) -> &'static str {
        if self.fitting { "hf.dynamic.dense.df" } else { "hf.dynamic.dense" }
    }

    fn inputs(&self) -> &'static [Kind] {
        if self.fitting { INPUTS } else { &[Kind::Light, Kind::Molecule, Kind::Basis, Kind::Scf] }
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        Some(self.inputs())
    }

    fn output(&self) -> Kind {
        Kind::DynamicResponse
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        if has_response(inputs[3]) { dense::estimate(self.fitting, inputs, ctx) } else { None }
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [Value::Light(light), mol, basis, Value::Scf(r), eri @ ..] = inputs else { unreachable!() };
        r.without_functional()?;
        used(&[Paper::Casida1995, Paper::Norman2001]);
        let (mol, basis) = (mol.molecule(), basis.basis());
        let ints = dense::integrals(ctx, basis, r, eri)?;
        let around = around(r);
        let (mut plus, minus) = dense::matrices(r, &ints, spin(r));
        drop(ints);
        if let Some(around) = around {
            around.add_to_matrix(r, spin(r), &mut plus);
        }
        let (e, xpy, xmy) = solutions(r, &plus, &minus)?;
        let at = over_solutions(&e, &xpy, &dipoles(mol, basis, &Space::of(r)), light);
        Ok(Value::DynamicResponse(Box::new(DynamicResponse { y_space: xmy, p_space: xpy, at, model: r.model })))
    }
}

fn run_search(ctx: &mut RunCtx, inputs: &[&Value], products: &mut Products) -> Result<Value, String> {
    let [Value::Light(light), mol, basis, Value::Scf(r), ..] = inputs else { unreachable!() };
    r.without_functional()?;
    used(&[Paper::Olsen1988, Paper::Norman2001]);
    let found = search(ctx, (mol.molecule(), basis.basis(), r), light, products)?;
    Ok(Value::DynamicResponse(Box::new(found)))
}

/// `hf.dynamic.direct`.
pub struct Direct;

impl Edge for Direct {
    fn id(&self) -> &'static str {
        "hf.dynamic.direct"
    }

    fn inputs(&self) -> &'static [Kind] {
        INPUTS
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        Some(self.inputs())
    }

    fn output(&self) -> Kind {
        Kind::DynamicResponse
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        if has_response(inputs[3]) { iterative::estimate_direct(inputs, ctx) } else { None }
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [_, _, _, Value::Scf(r), Value::Eri(Eri::Direct(eri))] = inputs else { unreachable!() };
        r.without_functional()?;
        let per_pass = iterative::vectors_per_pass(eri.nbf(), r.channels().len(), ctx.cores(), ctx.memory_bytes());
        let (threshold, spin) = (ctx.accuracy().integral_threshold(), spin(r));
        run_search(ctx, inputs, &mut |_, space, b| {
            Ok(iterative::direct(eri, space, Method::Tdhf, spin, per_pass, threshold, b))
        })
    }
}

/// `hf.dynamic.jk`.
pub struct Builds;

impl Edge for Builds {
    fn id(&self) -> &'static str {
        "hf.dynamic.jk"
    }

    fn inputs(&self) -> &'static [Kind] {
        INPUTS
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        Some(self.inputs())
    }

    fn output(&self) -> Kind {
        Kind::DynamicResponse
    }

    fn inner(&self) -> &'static [Kind] {
        &[Kind::Jk]
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        if has_response(inputs[3]) { iterative::estimate_builds(inputs, ctx) } else { None }
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [_, _, _, Value::Scf(r), eri] = inputs else { unreachable!() };
        r.without_functional()?;
        let of = (Method::Tdhf, spin(r));
        run_search(ctx, inputs, &mut |ctx, space, b| iterative::by_builds(ctx, eri, space, of, true, b))
    }
}

/// `hf.dynamic.df`.
pub struct Kept;

impl Edge for Kept {
    fn id(&self) -> &'static str {
        "hf.dynamic.df"
    }

    fn inputs(&self) -> &'static [Kind] {
        INPUTS
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        Some(self.inputs())
    }

    fn output(&self) -> Kind {
        Kind::DynamicResponse
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        if has_response(inputs[3]) { iterative::estimate_fitted(inputs, ctx) } else { None }
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [light, _, _, scf, eri @ Value::Eri(Eri::Df(t))] = inputs else { unreachable!() };
        let Value::Scf(r) = scf else { unreachable!() };
        let orbitals = iterative::over_orbitals(&light.shape(), &scf.shape(), eri, ctx);
        let mo = if orbitals { Some(jk_df::orbital_integrals::<f64>(t, &r.channels())?) } else { None };
        let spin = spin(r);
        run_search(ctx, inputs, &mut |_, space, b| iterative::fitted(t, mo.as_deref(), space, Method::Tdhf, spin, b))
    }
}
