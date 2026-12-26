//! The response of the orbitals to a uniform electric field, of every reference.
//!
//! The field F adds F·r to the core Hamiltonian of the electrons and leaves the functions where they are, so the
//! equations are those of `cphf.rs` with S^x = 0 and F_c^(x) = r_x, three of them. The second derivative of the
//! energy is minus the polarizability; its error is quadratic in the residual. The hyperpolarizability follows from
//! the same solutions (`prop/polarizabilities.rs`), linearly in the residual, and needs the potentials J − K they
//! make between all functions: one more build.
//!
//! Three routes, which differ in where the potentials come from:
//! - `hf.resp.field.jk`: from the J/K builds the plan has for one density at a time, of every energy model;
//! - `hf.resp.field.direct`: from one pass over the exact integrals for all densities;
//! - `hf.resp.field.df`: from one pass over kept fitted integrals for all orbitals.

use faer::{Mat, Scale};

use super::cphf::{Quality, Solution, second_order, solve};
use super::hess_cphf::{OPEN_FACTOR, SECONDS_PER_DIGEST, channels, residual};
use super::orbitals::{Orbitals, dot};
use super::second_order::{self, Integrals};
use super::{ScfResult, dipole_derivs, jk_df, jk_direct};
use crate::input::Reference;
use crate::planner::{Accuracy, Edge, Eri, EriLayout, Estimate, Kind, Model, PlanCtx, RunCtx, Shape, Value};

/// Curvatures of the energy below this cannot be told from zero (as in the stability analysis).
const FLAT: f64 = 1e-4;

/// Builds expected for all three directions, closed shells: at the residual the polarizability asks for, and at that
/// of the potentials.
fn builds(accuracy: Accuracy, potentials: bool) -> f64 {
    match (accuracy, potentials) {
        (Accuracy::Spectroscopic, false) => 8.0,
        (Accuracy::Spectroscopic, true) => 12.0,
        (Accuracy::Chemical, false) => 6.0,
        (Accuracy::Chemical, true) => 9.0,
        (_, false) => 5.0,
        (_, true) => 8.0,
    }
}

/// The largest residual left: what is linear in it needs a smaller one.
fn threshold(ctx: &RunCtx, potentials: bool) -> f64 {
    if potentials { 10.0 * ctx.accuracy().scf_gradient() } else { residual(ctx) }
}

/// First-order response to a field along x, y and z.
#[derive(Clone, Debug)]
pub struct FieldResponse {
    /// ∂μ_i/∂F_j.
    pub polarizability: [[f64; 3]; 3],
    /// κ per direction and set of orbitals (see `orbitals.rs`).
    pub rotations: Vec<Vec<Mat<f64>>>,
    /// J − K_c (functions × functions) per direction and channel, if asked for.
    pub potentials: Option<Vec<Vec<Mat<f64>>>>,
    pub model: Model,
}

/// Solves the equations. `make` gives the potentials' occupied columns, as `vresp` in `cphf.rs`, and with
/// [`Quality::Full`] adds the potentials themselves to its last argument if they are asked for. Without
/// `approximate` that quality is only asked for if the potentials are.
fn respond(
    ctx: &mut RunCtx,
    r: &ScfResult,
    basis: &Value,
    mol: &Value,
    approximate: bool,
    mut make: impl FnMut(&mut RunCtx, &Orbitals, &[Vec<Mat<f64>>], Quality) -> Result<Made, String>,
) -> Result<Value, String> {
    let Shape::FieldResponse { potentials: wanted, .. } = *ctx.shape() else { unreachable!() };
    let start = std::time::Instant::now();
    let o = Orbitals::of(r);
    let moments = dipole_derivs::occupied(mol.molecule(), basis.basis(), &o);
    let nothing: Vec<Mat<f64>> = o.sets.iter().map(|c| Mat::zeros(c.ncols(), c.ncols())).collect();
    let s1 = vec![nothing; 3];
    let tol = threshold(ctx, wanted);
    let mut potentials = Vec::new();
    let mut vresp = |us: &[Vec<Mat<f64>>], quality| -> Result<Vec<Vec<Mat<f64>>>, String> {
        Ok(match make(ctx, &o, us, quality)? {
            Made::Columns(v) => v,
            Made::Potentials(g) => {
                let columns = g.iter().map(|g| g.iter().enumerate().map(|(c, g)| o.occupied_columns(c, g)).collect());
                let columns = columns.collect();
                if quality == Quality::Full {
                    potentials.extend(g);
                }
                columns
            }
        })
    };
    let Solution { k, u, v, r: left, builds } = solve(&o, &moments, &s1, tol, 3, approximate || wanted, &mut vresp)?;
    for (k, v) in k.iter().zip(&v) {
        // The curvature along the solution, at least the lowest one if that is in it.
        let size = dot(k, k);
        let curvature = if size > 0.0 { dot(k, &o.hessian(k, v)) / size } else { f64::INFINITY };
        if curvature < FLAT {
            return Err(format!(
                "the field turns orbitals almost without a change of the energy (curvature {curvature:.0e} hartree): \
                 this solution has no polarizability"
            ));
        }
    }
    let e = second_order(&o, &moments, &s1, &u, &k, &v, &left);
    ctx.progress(&format!("  response {:.2} s ({builds} builds)", start.elapsed().as_secs_f64()));
    Ok(Value::FieldResponse(Box::new(FieldResponse {
        polarizability: std::array::from_fn(|i| std::array::from_fn(|j| -e[(i, j)])),
        rotations: k,
        potentials: wanted.then_some(potentials),
        model: r.model,
    })))
}

/// What a build makes: the occupied columns of J − K, or all of it.
enum Made {
    Columns(Vec<Vec<Mat<f64>>>),
    Potentials(Vec<Vec<Mat<f64>>>),
}

/// The sizes all routes start from: functions, orbitals, occupied ones, channels.
struct Sizes {
    nbf: usize,
    nmo: usize,
    nocc: usize,
    channels: usize,
    model: Model,
    reference: Reference,
}

impl Sizes {
    fn of(scf: &Shape) -> Option<Sizes> {
        let Shape::Scf { nbf, nmo, nocc, model, reference, .. } = *scf else { return None };
        Some(Sizes { nbf, nmo, nocc, channels: channels(reference), model, reference })
    }

    /// Bytes of the solver: ten vectors per direction and channel, and matrices over functions.
    fn bytes(&self, potentials: bool) -> u64 {
        let vectors = 30 * self.channels * self.nmo * self.nocc;
        let matrices = (4 + if potentials { 3 * self.channels } else { 0 }) * self.nbf * self.nbf;
        ((vectors + matrices) * 8) as u64
    }

    /// Builds of all three directions, but the last if that is another one.
    fn builds(&self, accuracy: Accuracy, potentials: bool) -> f64 {
        // (Per channel, which are counted apart.)
        let open = if self.reference == Reference::Restricted { 1.0 } else { OPEN_FACTOR / 2.0 };
        open * builds(accuracy, potentials)
    }

    /// Time of the products over orbitals in `builds` steps.
    fn dense(&self, builds: f64) -> f64 {
        let products = 3 * self.channels * self.nbf * self.nbf * self.nocc * 12;
        crate::integrals::SECONDS_PER_FLOP * builds * products as f64
    }

    fn shape(&self, potentials: bool) -> Shape {
        let Sizes { nbf, nmo, nocc, channels, model, .. } = *self;
        Shape::FieldResponse { nbf, nmo, nocc, channels, model, potentials }
    }
}

const WAYS: [bool; 2] = [false, true];

/// `hf.resp.field.jk`.
pub struct FieldJk;

impl Edge for FieldJk {
    fn id(&self) -> &'static str {
        "hf.resp.field.jk"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis, Kind::Scf, Kind::Eri]
    }

    fn output(&self) -> Kind {
        Kind::FieldResponse
    }

    fn inner(&self) -> &'static [Kind] {
        &[Kind::Jk]
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        self.variants(inputs, ctx).into_iter().next()
    }

    fn variants(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Vec<(Estimate, Shape)> {
        let [_, _, scf, Shape::Eri(eri)] = inputs else { return Vec::new() };
        let Some(z) = Sizes::of(scf) else { return Vec::new() };
        // (Kept fitted integrals have a route of their own.)
        if eri.layout == EriLayout::Df {
            return Vec::new();
        }
        let density = Shape::Density { nbf: z.nbf, nocc: z.nocc, rank: z.nocc, scf_iterations: 1 };
        // Fitted J and K need two densities for a change (see `second_order.rs`).
        let densities = 3 * z.channels * if eri.layout == EriLayout::DfDirect { 2 } else { 1 };
        let given = [(Kind::Eri, Shape::Eri(eri.clone())), (Kind::Density, density)];
        let last = |potentials: bool| f64::from(potentials || eri.layout == EriLayout::DfGrid);
        let count = |p: bool| ((z.builds(ctx.accuracy(), p) + last(p)) * densities as f64).round() as usize;
        let counts = WAYS.map(count);
        let Some(one) = ctx.subplan(Kind::Jk, &given, counts[0]) else { return Vec::new() };
        let way = |(potentials, count): (bool, usize)| {
            let own = Estimate {
                time_s: one.time_s * (count as f64 / counts[0] as f64 - 1.0)
                    + z.dense(z.builds(ctx.accuracy(), potentials)),
                memory_bytes: one.memory_bytes + z.bytes(potentials),
                disk_bytes: 0,
            };
            (one.then(own), z.shape(potentials))
        };
        WAYS.into_iter().zip(counts).map(way).collect()
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, Value::Scf(r), eri] = inputs else { unreachable!() };
        let on_grid =
            |fine| Integrals::Seminumerical { change: 0.0, fine, whole: 0.0, start: second_order::Start::Nothing };
        let ints = |quality| match eri {
            Value::Eri(Eri::DfDirect(_)) => Integrals::FittedDirect,
            Value::Eri(Eri::DfGrid(_)) => on_grid(quality == Quality::Full),
            _ => Integrals::Exact,
        };
        let mut jk = |ctx: &mut RunCtx, d: &Mat<f64>| match ctx
            .run_sub(Kind::Jk, &[(Kind::Eri, eri), (Kind::Density, &Value::Mat(d.clone()))])?
        {
            Value::Jk { j, k } => Ok((j, k)),
            _ => unreachable!(),
        };
        let approximate = matches!(eri, Value::Eri(Eri::DfGrid(_)));
        respond(ctx, r, basis, mol, approximate, |ctx, o, us, quality| {
            Ok(Made::Potentials(second_order::potentials(ctx, o, us, ints(quality), &mut jk)?))
        })
    }
}

/// `hf.resp.field.direct`.
pub struct FieldDirect;

impl Edge for FieldDirect {
    fn id(&self) -> &'static str {
        "hf.resp.field.direct"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis, Kind::Scf, Kind::Eri]
    }

    fn output(&self) -> Kind {
        Kind::FieldResponse
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        self.variants(inputs, ctx).into_iter().next()
    }

    fn variants(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Vec<(Estimate, Shape)> {
        let [_, Shape::Basis { screened_pair_work: w, screened_pair_functions: spf, .. }, scf, Shape::Eri(e)] = inputs
        else {
            return Vec::new();
        };
        let Some(z) = Sizes::of(scf) else { return Vec::new() };
        if e.layout != EriLayout::Direct {
            return Vec::new();
        }
        let densities = 3 * z.channels;
        let w2 = crate::integrals::SECONDS_PER_WORK2 * w * w / 2.0;
        let values = spf * spf / 2.0;
        let build = (1.0 - e.cached_fraction) * w2 + densities as f64 * values * SECONDS_PER_DIGEST;
        let way = |potentials: bool| {
            let steps = z.builds(ctx.accuracy(), potentials) + f64::from(potentials);
            let serial = steps * build + z.dense(steps);
            // Per density: J and K buffers on every core, the density, J and K.
            let buffers = jk_direct::interleaved(densities) * z.nbf * z.nbf * 8 * (2 * ctx.cores() + 3);
            let cost = Estimate {
                time_s: crate::par::wall_time(serial, ctx.cores(), super::grad::EFFICIENCY),
                memory_bytes: z.bytes(potentials) + buffers as u64,
                disk_bytes: 0,
            };
            (cost, z.shape(potentials))
        };
        WAYS.map(way).into()
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, Value::Scf(r), Value::Eri(Eri::Direct(eri))] = inputs else { unreachable!() };
        let threshold = ctx.accuracy().integral_threshold();
        respond(ctx, r, basis, mol, false, |_, o, us, _| {
            let ds: Vec<Vec<Option<Mat<f64>>>> = us.iter().map(|u| o.densities(u)).collect();
            let refs: Vec<&Mat<f64>> = ds.iter().flatten().flatten().collect();
            let mut jk = jk_direct::jk_direct_many(eri, &refs, threshold).into_iter();
            let mut next = |d: &Option<Mat<f64>>| d.as_ref().map(|_| jk.next().expect("one J/K per density"));
            Ok(Made::Potentials(ds.iter().map(|d| o.potentials(d.iter().map(&mut next).collect())).collect()))
        })
    }
}

/// `hf.resp.field.df`.
pub struct FieldDf;

/// Whether the products of the fitted integrals with the occupied orbitals, the same in every build, fit in memory
/// next to the rest.
fn keeps_blocks(z: &Sizes, naux: usize, others: u64, memory: u64) -> bool {
    jk_df::blocks_bytes(z.nmo, naux, z.nocc, z.channels) + others < memory / 10 * 9
}

/// Bytes besides the kept integrals and the blocks.
fn fitted_bytes(z: &Sizes, rows_on_disk: bool, potentials: bool, cores: usize) -> u64 {
    let (n, no, ch) = (z.nbf, z.nocc, z.channels);
    let responses = 3 * ch * no * (n + cores * (2 * z.nmo + n)) + cores * (n * n + ch * (n + z.nmo) * no);
    let pieces = if rows_on_disk { 2 * crate::integrals::eri_df::PIECE_BYTES as u64 } else { 0 };
    z.bytes(potentials) + (responses * 8) as u64 + pieces
}

impl Edge for FieldDf {
    fn id(&self) -> &'static str {
        "hf.resp.field.df"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis, Kind::Scf, Kind::Eri]
    }

    fn output(&self) -> Kind {
        Kind::FieldResponse
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        self.variants(inputs, ctx).into_iter().next()
    }

    fn variants(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Vec<(Estimate, Shape)> {
        let [_, _, scf, eri @ Shape::Eri(e)] = inputs else { return Vec::new() };
        let Some(z) = Sizes::of(scf) else { return Vec::new() };
        if e.layout != EriLayout::Df {
            return Vec::new();
        }
        let read = match (e.disk_values, ctx.disk_speed()) {
            (0, _) => 0.0,
            (_, None) => return Vec::new(),
            (values, Some(speed)) => values as f64 * 8.0 * speed.read_s_per_byte,
        };
        let (n, nm, no, m) = (z.nbf as f64, z.nmo as f64, z.nocc as f64, (3 * z.channels) as f64);
        let way = |potentials: bool| {
            let others = fitted_bytes(&z, e.disk_values > 0, potentials, ctx.cores());
            let blocks = keeps_blocks(&z, e.aux, others + eri.bytes(), ctx.memory_bytes());
            // Per auxiliary function: B X and Cᵀ B X of every response, B C_o and Cᵀ B C_o, and small products.
            let of_occupied = z.channels as f64 * (2.0 * n * n * no + 2.0 * n * nm * no);
            let per_aux = m * (2.0 * n * n * no + 2.0 * n * nm * no + 4.0 * nm * no * no);
            let flop = |x: f64| crate::integrals::SECONDS_PER_FLOP * e.aux as f64 * x;
            let steps = z.builds(ctx.accuracy(), potentials);
            let (once, every) = if blocks { (of_occupied, 0.0) } else { (0.0, of_occupied) };
            let wall = |serial: f64| crate::par::wall_time(serial, ctx.cores(), 0.58).max(read);
            let mut cost = Estimate {
                time_s: steps * wall(flop(per_aux + every)) + f64::from(blocks) * wall(flop(once)),
                memory_bytes: others + if blocks { jk_df::blocks_bytes(z.nmo, e.aux, z.nocc, z.channels) } else { 0 },
                disk_bytes: 0,
            };
            if potentials {
                let one = jk_df::cost(z.nbf, e.aux, z.nocc, z.nocc, ctx.cores());
                cost.time_s += 2.0 * m * one.time_s.max(read);
                cost.memory_bytes += one.memory_bytes;
            }
            (cost, z.shape(potentials))
        };
        WAYS.map(way).into()
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, Value::Scf(r), eri @ Value::Eri(Eri::Df(t))] = inputs else { unreachable!() };
        let shape = ctx.shape().clone();
        let Shape::FieldResponse { nbf, nmo, nocc, channels, model, potentials } = shape else { unreachable!() };
        let z = Sizes { nbf, nmo, nocc, channels, model, reference: r.reference };
        let others = fitted_bytes(&z, t.disk.is_some(), potentials, ctx.cores()) + eri.shape().bytes();
        let cs = r.channels();
        let blocks = if keeps_blocks(&z, t.naux, others, ctx.memory_bytes()) {
            Some(jk_df::occupied_blocks(t, &cs)?)
        } else {
            None
        };
        let mut jk = |_: &mut RunCtx, d: &Mat<f64>| jk_df::jk_df(t, d, false);
        respond(ctx, r, basis, mol, false, |ctx, o, us, quality| match quality {
            Quality::Iteration => Ok(Made::Columns(jk_df::response_df(t, &cs, blocks.as_deref(), us, false)?)),
            Quality::Full => {
                Ok(Made::Potentials(second_order::potentials(ctx, o, us, Integrals::FittedDirect, &mut jk)?))
            }
        })
    }
}

/// The third derivatives of the energy with respect to the field from the first-order response (2n + 1 rule), with
/// the sign of the hyperpolarizability ∂²μ_i/∂F_j∂F_k.
///
/// The density of a channel is e^K n e^−K with K = Σ F_x (κ^x − κ^xᵀ) and n the occupation, and rotations of second
/// order do not matter, as those of first order are stationary. The energy's part cubic in K and F is
///
///   w Σ_c tr(F_c [K,[K,[K,n]]]/6 + (r + v_c[K]) [K,[K,n]]/2),
///
/// and tr(F [K, Q]) = tr([F, K] Q).
pub fn hyperpolarizability(r: &ScfResult, moments: &[Mat<f64>; 3], response: &FieldResponse) -> [[[f64; 3]; 3]; 3] {
    let o = Orbitals::of(r);
    let potentials = response.potentials.as_ref().expect("a response with potentials");
    let mut e = [[[0.0; 3]; 3]; 3];
    for (c, &(coefficients, n)) in o.channels().iter().enumerate() {
        let f = o.fock(c);
        let k: [Mat<f64>; 3] = std::array::from_fn(|x| super::orbitals::antisym(&response.rotations[x][o.set_of(c)]));
        // [F, K_x]/6 + (r_x + v_x)/2, and [K_x, n].
        let a: [Mat<f64>; 3] = std::array::from_fn(|x| {
            let full = coefficients.transpose() * ((&moments[x] + &potentials[x][c]) * coefficients);
            (f * &k[x] - &k[x] * f) * Scale(1.0 / 6.0) + full * Scale(0.5)
        });
        let occupied = |i: usize| if i < n { 1.0 } else { 0.0 };
        let first: [Mat<f64>; 3] = std::array::from_fn(|x| {
            Mat::from_fn(k[x].nrows(), k[x].ncols(), |p, q| k[x][(p, q)] * (occupied(q) - occupied(p)))
        });
        for y in 0..3 {
            for z in 0..3 {
                let second = &k[y] * &first[z] - &first[z] * &k[y];
                for x in 0..3 {
                    let t = o.weight * super::linalg::dot(&a[x], &second);
                    // Of every order of the three directions.
                    for [i, j, l] in [[x, y, z], [x, z, y], [y, x, z], [y, z, x], [z, x, y], [z, y, x]] {
                        e[i][j][l] -= t;
                    }
                }
            }
        }
    }
    e
}
