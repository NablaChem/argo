//! The response of the orbitals to a uniform electric field, of every reference.
//!
//! The field F adds F·r to the core Hamiltonian of the electrons and leaves the functions where they are, so the
//! equations are those of `cphf.rs` with S^x = 0 and F_c^(x) = r_x, three of them. The second derivative of the
//! energy is minus the polarizability; its error is quadratic in the residual. The hyperpolarizability follows from
//! the same solutions (`prop/polarizabilities.rs`), linearly in the residual, and needs the potentials J − K they
//! make between all functions: one more build.
//!
//! The second-order response is that of C e^K with K = Σ F_i K^i + ½ Σ F_i F_j K^ij, K = κ − κᵀ. In the orbitals
//! that turn along, the Fock matrix is F̃ = e^−K F e^K, and the solution stays stationary when its blocks between
//! orbitals of different levels vanish in every order. The mixed second derivative is
//!
//!   F̃^ij = v[K^ij] + [F, K^ij] + v[D₂] + [F^i, K^j] + [F^j, K^i] + ½ ([[F, K^i], K^j] + [[F, K^j], K^i]),
//!
//! F^i = r_i + v[K^i], with D₂ what the first order leaves in the second-order density. So K^ij solves the
//! equations of the first order with the last terms for F^(x): six more of them, and the potentials of six densities.
//!
//! Three routes, which differ in where the potentials come from:
//! - `hf.resp.field.jk`: from the J/K builds the plan has for one density at a time, of every energy model;
//! - `hf.resp.field.direct`: from one pass over the exact integrals for all densities;
//! - `hf.resp.field.df`: from one pass over kept fitted integrals for all orbitals.
//!
//! In a solvent J has the part of the solvent on every route and to every order (`Orbitals::add_around`): a uniform field
//! acts on the molecule, and the solvent follows its density at the static dielectric constant. It feels the field
//! only through the molecule, and how a cavity changes a field from outside is not counted.

use faer::{Mat, Scale};

use super::cphf::{Quality, Solution, second_order, solve};
use super::determinant::each;
use super::hess_cphf::{OPEN_FACTOR, SECONDS_PER_DIGEST, channels, residual};
use super::orbitals::{Orbitals, antisym, dot};
use super::second_order::{self, Integrals};
use super::{ScfResult, dipole_derivs, jk_df, jk_direct};
use crate::input::Reference;
use crate::integrals::eri_grid::FINE_BUILDS;
use crate::integrals::moments;
use crate::planner::{
    Accuracy, Edge, Eri, EriLayout, Estimate, FieldExtent, Kind, Model, PlanCtx, RunCtx, Shape, Value,
};
use crate::solvent::field::FieldShape;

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
    pub second: Option<SecondOrder>,
    pub model: Model,
}

/// The pairs of directions the second derivatives are kept for, in order.
pub const PAIRS: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];

/// The orbitals and densities up to second order in the field.
#[derive(Clone, Debug)]
pub struct SecondOrder {
    /// The derivatives of the occupied orbitals (functions × n_c) per channel: along x, y and z, then of every pair of
    /// [`PAIRS`]. The density of a channel is that of the orbitals C_o + Σ F_i X^i + ½ Σ F_i F_j X^ij.
    pub orbitals: Vec<Vec<Mat<f64>>>,
    /// Second derivatives of the energy-weighted density Σ_σ D_σ F_σ D_σ, per pair.
    pub energy_weighted: Vec<Mat<f64>>,
}

/// A density A Aᵀ − B Bᵀ of a channel.
pub(super) type Difference = [Mat<f64>; 2];

/// What a route is asked the potentials J − K of, per direction and channel.
enum Of<'a> {
    /// The response densities of the occupied columns of U.
    Response(&'a [Vec<Mat<f64>>], Quality),
    /// Any densities (`None`: no electrons), as accurately as the route can.
    Densities(&'a [Vec<Option<Difference>>]),
}

/// Solves the equations. `make` gives the potentials, or their occupied columns only, as `vresp` in `cphf.rs`, where
/// the quality allows. Without `approximate` the full quality is only asked for if the potentials are.
fn respond(
    ctx: &mut RunCtx,
    r: &ScfResult,
    basis: &Value,
    mol: &Value,
    approximate: bool,
    mut make: impl FnMut(&mut RunCtx, &Orbitals, Of) -> Result<Made, String>,
) -> Result<Value, String> {
    let Shape::FieldResponse { extent, .. } = *ctx.shape() else { unreachable!() };
    let wanted = extent >= FieldExtent::Potentials;
    let start = std::time::Instant::now();
    let o = Orbitals::of(r)?;
    let moments = dipole_derivs::occupied(mol.molecule(), basis.basis(), &o);
    let nothing: Vec<Mat<f64>> = o.sets.iter().map(|c| Mat::zeros(c.ncols(), c.ncols())).collect();
    let s1 = vec![nothing; 3];
    let tol = threshold(ctx, wanted);
    let mut potentials = Vec::new();
    let mut vresp = |us: &[Vec<Mat<f64>>], quality| -> Result<Vec<Vec<Mat<f64>>>, String> {
        Ok(match make(ctx, &o, Of::Response(us, quality))? {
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
    let second = if extent >= FieldExtent::SecondOrder {
        let start = std::time::Instant::now();
        let centre = crate::prop::charge_centre(mol.molecule());
        let moments = moments::dipole(basis.basis(), centre);
        let (second, builds) = second_response(ctx, &o, &moments, &k, &potentials, tol, approximate, &mut make)?;
        ctx.progress(&format!("  second-order response {:.2} s ({builds} builds)", start.elapsed().as_secs_f64()));
        Some(second)
    } else {
        None
    };
    Ok(Value::FieldResponse(Box::new(FieldResponse {
        polarizability: std::array::from_fn(|i| std::array::from_fn(|j| -e[(i, j)])),
        rotations: k,
        potentials: wanted.then_some(potentials),
        second,
        model: r.model,
    })))
}

/// [A, B].
fn commutator(a: &Mat<f64>, b: &Mat<f64>) -> Mat<f64> {
    a * b - b * a
}

/// The mixed second derivative of e^−K A(F) e^K (`sign` 1) or e^K A(F) e^−K (−1) but for the terms of K^ij and A^ij,
/// from A, its first derivatives and those of K.
fn turned(sign: f64, a: &Mat<f64>, [ai, aj]: [&Mat<f64>; 2], [ki, kj]: [&Mat<f64>; 2]) -> Mat<f64> {
    let twice = commutator(&commutator(a, ki), kj) + commutator(&commutator(a, kj), ki);
    (commutator(ai, kj) + commutator(aj, ki)) * Scale(sign) + twice * Scale(0.5)
}

/// The second-order response (see the module documentation) from the first-order rotations `k` and their potentials
/// J − K, and how many builds it took.
#[allow(clippy::too_many_arguments)]
fn second_response(
    ctx: &mut RunCtx,
    o: &Orbitals,
    moments: &[Mat<f64>; 3],
    k: &[Vec<Mat<f64>>],
    potentials: &[Vec<Mat<f64>>],
    tol: f64,
    approximate: bool,
    make: &mut impl FnMut(&mut RunCtx, &Orbitals, Of) -> Result<Made, String>,
) -> Result<(SecondOrder, usize), String> {
    let channels = o.channels();
    let nc = channels.len();
    let full: Vec<Vec<Mat<f64>>> = k.iter().map(|k| k.iter().map(antisym).collect()).collect();
    let turn = |i: usize, c: usize| &full[i][o.set_of(c)];
    // F^i in the orbitals, per direction and channel, and ½ (K^i K^j + K^j K^i) on the occupied columns.
    let fock1: Vec<Vec<Mat<f64>>> = (0..3)
        .map(|i| {
            let of =
                |(c, (x, _)): (usize, &(&Mat<f64>, usize))| x.transpose() * ((&moments[i] + &potentials[i][c]) * *x);
            channels.iter().enumerate().map(of).collect()
        })
        .collect();
    let squares = |(i, j): (usize, usize), c: usize| -> Mat<f64> {
        let n = channels[c].1;
        let half = |a: &Mat<f64>, b: &Mat<f64>| (a * b.subcols(0, n)) * Scale(0.5);
        half(turn(i, c), turn(j, c)) + half(turn(j, c), turn(i, c))
    };
    // D₂ = X^i X^jᵀ + X^j X^iᵀ + X C_oᵀ + C_o Xᵀ, X = C ½ (K^i K^j + K^j K^i).
    let left = |pair: (usize, usize)| -> Vec<Option<Difference>> {
        let of = |(c, &(x, n)): (usize, &(&Mat<f64>, usize))| {
            (n > 0).then(|| {
                let first = |i: usize| x * turn(i, c).subcols(0, n);
                let (a, b, s) = (first(pair.0), first(pair.1), x * squares(pair, c));
                let co = x.subcols(0, n);
                let half = Scale(0.5f64.sqrt());
                let beside = |a: Mat<f64>, b: Mat<f64>| super::linalg::side_by_side(&[a * half, b * half]);
                [beside(&a + &b, co + &s), beside(&a - &b, co - &s)]
            })
        };
        channels.iter().enumerate().map(of).collect()
    };
    let mut f1 = Vec::with_capacity(PAIRS.len());
    for pairs in PAIRS.chunks(3) {
        let densities: Vec<_> = pairs.iter().map(|&p| left(p)).collect();
        let Made::Potentials(g) = make(ctx, o, Of::Densities(&densities))? else { unreachable!() };
        for (&(i, j), g) in pairs.iter().zip(&g) {
            let of = |c: usize| {
                let n = channels[c].1;
                let terms = turned(1.0, o.fock(c), [&fock1[i][c], &fock1[j][c]], [turn(i, c), turn(j, c)]);
                o.occupied_columns(c, &g[c]) + terms.subcols(0, n)
            };
            f1.push((0..nc).map(of).collect::<Vec<_>>());
        }
    }
    let nothing: Vec<Mat<f64>> = o.sets.iter().map(|c| Mat::zeros(c.ncols(), c.ncols())).collect();
    let mut vresp = |us: &[Vec<Mat<f64>>], quality| -> Result<Vec<Vec<Mat<f64>>>, String> {
        Ok(match make(ctx, o, Of::Response(us, quality))? {
            Made::Columns(v) => v,
            Made::Potentials(g) => {
                g.iter().map(|g| g.iter().enumerate().map(|(c, g)| o.occupied_columns(c, g)).collect()).collect()
            }
        })
    };
    let solved = solve(o, &f1, &vec![nothing; PAIRS.len()], tol, 3, approximate, &mut vresp)?;

    let occupied =
        |m: &Mat<f64>, n: usize| Mat::from_fn(o.nmo(), o.nmo(), |p, q| if p < n && q < n { m[(p, q)] } else { 0.0 });
    let nbf = o.sets[0].nrows();
    let mut energy_weighted = Vec::with_capacity(PAIRS.len());
    let mut orbitals: Vec<Vec<Mat<f64>>> = (0..3)
        .map(|i| channels.iter().enumerate().map(|(c, &(x, n))| x * turn(i, c).subcols(0, n)).collect())
        .collect();
    for (p, &(i, j)) in PAIRS.iter().enumerate() {
        let mut w = Mat::<f64>::zeros(nbf, nbf);
        let mut columns = Vec::with_capacity(nc);
        for (c, &(x, n)) in channels.iter().enumerate() {
            let (ki, kj, kij) = (turn(i, c), turn(j, c), antisym(&solved.k[p][o.set_of(c)]));
            let f = o.fock(c);
            // W = e^K P e^−K, P the occupied block of F̃.
            let first = |a: usize| occupied(&(&fock1[a][c] + commutator(f, turn(a, c))), n);
            let (p0, pi, pj) = (occupied(f, n), first(i), first(j));
            let last = f * kij.subcols(0, n) - &kij * f.subcols(0, n);
            let pij = occupied(&(&f1[p][c] + &solved.v[p][c] + last), n);
            let all = pij + turned(-1.0, &p0, [&pi, &pj], [ki, kj]) + commutator(&kij, &p0);
            w += (x * all) * x.transpose() * Scale(o.weight);
            columns.push(x * (kij.subcols(0, n) + squares((i, j), c)));
        }
        energy_weighted.push(w);
        orbitals.push(columns);
    }
    Ok((SecondOrder { orbitals, energy_weighted }, solved.builds + 2))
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
    field: Option<FieldShape>,
}

impl Sizes {
    fn of(scf: &Shape) -> Option<Sizes> {
        let Shape::Scf { nbf, nmo, nocc, model, reference, field, .. } = *scf else { return None };
        Some(Sizes { nbf, nmo, nocc, channels: channels(reference), model, reference, field })
    }

    /// Bytes of the solver: ten vectors per direction and channel, and matrices over functions; and what the solvent
    /// needs to follow three densities.
    fn bytes(&self, extent: FieldExtent) -> u64 {
        let (vectors, matrices) = match extent {
            FieldExtent::Polarizability => (30, 4),
            FieldExtent::Potentials => (30, 4 + 3 * self.channels),
            // (The first order; F^i, the turned matrices and the potentials of three densities; W.)
            FieldExtent::SecondOrder => (90, 24 + 9 * self.channels),
        };
        let own = ((vectors * self.channels * self.nmo * self.nocc + matrices * self.nbf * self.nbf) * 8) as u64;
        own + self.field.map_or(0, |f| f.response_bytes(3))
    }

    /// Builds of three directions, but the last if that is another one.
    fn builds(&self, accuracy: Accuracy, extent: FieldExtent) -> f64 {
        // (Per channel, which are counted apart.)
        let open = if self.reference == Reference::Restricted { 1.0 } else { OPEN_FACTOR / 2.0 };
        let once = open * builds(accuracy, extent >= FieldExtent::Potentials);
        // (Six directions in the second order.)
        if extent >= FieldExtent::SecondOrder { 3.0 * once } else { once }
    }

    /// Builds of three densities at full quality: the last one of every solution (`last`), or for the potentials, and
    /// those of what the first order leaves in the second.
    fn full_builds(extent: FieldExtent, last: bool) -> f64 {
        match extent {
            FieldExtent::Polarizability => f64::from(last),
            FieldExtent::Potentials => 1.0,
            FieldExtent::SecondOrder => 3.0 + 2.0 * f64::from(last),
        }
    }

    /// Wall time that the solvent adds: in every build it follows the densities of all electrons, three at a time.
    fn solvent(&self, accuracy: Accuracy, extent: FieldExtent, last: bool, cores: usize) -> f64 {
        let builds = self.builds(accuracy, extent) + Sizes::full_builds(extent, last);
        self.field.map_or(0.0, |f| builds * f.response(3, cores))
    }

    /// Time of the products over orbitals in `builds` steps.
    fn dense(&self, builds: f64, extent: FieldExtent) -> f64 {
        let products = 3 * self.channels * self.nbf * self.nbf * self.nocc * 12;
        // Per pair of directions and channel about forty products of matrices over all orbitals.
        let second = if extent >= FieldExtent::SecondOrder { 480 * self.channels * self.nbf.pow(3) } else { 0 };
        crate::integrals::SECONDS_PER_FLOP * (builds * products as f64 + second as f64)
    }

    fn shape(&self, extent: FieldExtent) -> Shape {
        let Sizes { nbf, nmo, nocc, channels, model, .. } = *self;
        Shape::FieldResponse { nbf, nmo, nocc, channels, model, extent }
    }
}

const WAYS: [FieldExtent; 3] = [FieldExtent::Polarizability, FieldExtent::Potentials, FieldExtent::SecondOrder];

/// `hf.resp.field.jk`.
pub struct FieldJk;

impl Edge for FieldJk {
    fn id(&self) -> &'static str {
        "hf.resp.field.jk"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis, Kind::Scf, Kind::Eri]
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        // (The solution has the solvent.)
        Some(self.inputs())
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
        // Fitted J and K need two densities for a change (see `second_order.rs`).
        let densities = 3 * z.channels * if eri.layout == EriLayout::DfDirect { 2 } else { 1 };
        let builds = WAYS.map(|e| z.builds(ctx.accuracy(), e));
        let approximate = eri.layout == EriLayout::DfGrid;
        let last = WAYS.map(|e| Sizes::full_builds(e, approximate));
        let solvent = WAYS.map(|e| z.solvent(ctx.accuracy(), e, approximate, ctx.cores()));
        let counts = [0, 1, 2].map(|w| ((builds[w] + last[w]) * densities as f64).round());
        // On grids only the builds of full quality are on the fine one, about the same share in all ways: that of an
        // SCF of this many iterations.
        let scf_iterations = (FINE_BUILDS as f64 * (builds[0] + last[0]) / last[0].max(1.0)).round().max(1.0);
        let density =
            Shape::Density { nbf: z.nbf, nocc: z.nocc, rank: z.nocc, scf_iterations: scf_iterations as usize };
        let given = [(Kind::Eri, Shape::Eri(eri.clone())), (Kind::Density, density)];
        let Some(jk) = ctx.subplan(Kind::Jk, &given, counts[0] as usize) else { return Vec::new() };
        let way = |w: usize| {
            let own = Estimate {
                time_s: jk.time_s * (counts[w] / counts[0] - 1.0) + z.dense(builds[w], WAYS[w]) + solvent[w],
                memory_bytes: jk.memory_bytes + z.bytes(WAYS[w]),
                disk_bytes: 0,
            };
            (jk.then(own), z.shape(WAYS[w]))
        };
        (0..WAYS.len()).map(way).collect()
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
        let mut jk = each(|ctx, d| {
            match ctx.run_sub(Kind::Jk, &[(Kind::Eri, *eri), (Kind::Density, &Value::Mat(d.clone()))])? {
                Value::Jk { j, k } => Ok((j, Some(k))),
                _ => unreachable!(),
            }
        });
        let approximate = matches!(eri, Value::Eri(Eri::DfGrid(_)));
        respond(ctx, r, basis, mol, approximate, |ctx, o, of| {
            Ok(Made::Potentials(match of {
                Of::Response(us, quality) => second_order::potentials(ctx, o, us, ints(quality), &mut jk)?,
                Of::Densities(ds) => second_order::potentials_of(ctx, o, ds, ints(Quality::Full), &mut jk)?,
            }))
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

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        // (The solution has the solvent.)
        Some(self.inputs())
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
        let way = |extent: FieldExtent| {
            let steps = z.builds(ctx.accuracy(), extent) + Sizes::full_builds(extent, false);
            let serial = steps * build + z.dense(steps, extent);
            // Per density: J and K buffers on every core, the density, J and K.
            let buffers = jk_direct::interleaved(densities) * z.nbf * z.nbf * 8 * (2 * ctx.cores() + 3);
            let cost = Estimate {
                time_s: crate::par::wall_time(serial, ctx.cores(), super::grad::EFFICIENCY)
                    + z.solvent(ctx.accuracy(), extent, false, ctx.cores()),
                memory_bytes: z.bytes(extent) + buffers as u64,
                disk_bytes: 0,
            };
            (cost, z.shape(extent))
        };
        WAYS.map(way).into()
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, Value::Scf(r), Value::Eri(Eri::Direct(eri))] = inputs else { unreachable!() };
        let threshold = ctx.accuracy().integral_threshold();
        respond(ctx, r, basis, mol, false, |_, o, of| {
            let ds: Vec<Vec<Option<Mat<f64>>>> = match of {
                Of::Response(us, _) => us.iter().map(|u| o.densities(u)).collect(),
                Of::Densities(ds) => {
                    let density = |[a, b]: &Difference| a * a.transpose() - b * b.transpose();
                    ds.iter().map(|d| d.iter().map(|d| d.as_ref().map(density)).collect()).collect()
                }
            };
            // (First, so that what it takes is gone when J and K are there.)
            let around = o.around_of(ds.iter().cloned());
            let refs: Vec<&Mat<f64>> = ds.iter().flatten().flatten().collect();
            let mut jk = jk_direct::jk_direct_many(eri, &refs, threshold).into_iter();
            let mut next = |d: &Option<Mat<f64>>| {
                let whole = |(j, k)| (j, Some(k));
                d.as_ref().map(|_| whole(jk.next().expect("one J/K per density")))
            };
            let mut all: Vec<_> = ds.iter().map(|d| o.potentials(d.iter().map(&mut next).collect())).collect();
            Orbitals::add_around(&mut all, around);
            Ok(Made::Potentials(all))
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
fn fitted_bytes(z: &Sizes, rows_on_disk: bool, extent: FieldExtent, cores: usize) -> u64 {
    let (n, no, ch) = (z.nbf, z.nocc, z.channels);
    let responses = 3 * ch * no * (n + cores * (2 * z.nmo + n)) + cores * (n * n + ch * (n + z.nmo) * no);
    let pieces = if rows_on_disk { 2 * crate::integrals::eri_df::PIECE_BYTES as u64 } else { 0 };
    z.bytes(extent) + (responses * 8) as u64 + pieces
}

impl Edge for FieldDf {
    fn id(&self) -> &'static str {
        "hf.resp.field.df"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis, Kind::Scf, Kind::Eri]
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        // (The solution has the solvent.)
        Some(self.inputs())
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
        let way = |extent: FieldExtent| {
            let others = fitted_bytes(&z, e.disk_values > 0, extent, ctx.cores());
            let blocks = keeps_blocks(&z, e.aux, others + eri.bytes(), ctx.memory_bytes());
            // Per auxiliary function: B X and Cᵀ B X of every response, B C_o and Cᵀ B C_o, and small products.
            let of_occupied = z.channels as f64 * (2.0 * n * n * no + 2.0 * n * nm * no);
            let per_aux = m * (2.0 * n * n * no + 2.0 * n * nm * no + 4.0 * nm * no * no);
            let flop = |x: f64| crate::integrals::SECONDS_PER_FLOP * e.aux as f64 * x;
            let steps = z.builds(ctx.accuracy(), extent);
            let (once, every) = if blocks { (of_occupied, 0.0) } else { (0.0, of_occupied) };
            let wall = |serial: f64| crate::par::wall_time(serial, ctx.cores(), 0.58).max(read);
            let mut cost = Estimate {
                time_s: steps * wall(flop(per_aux + every))
                    + f64::from(blocks) * wall(flop(once))
                    + z.solvent(ctx.accuracy(), extent, false, ctx.cores()),
                memory_bytes: others + if blocks { jk_df::blocks_bytes(z.nmo, e.aux, z.nocc, z.channels) } else { 0 },
                disk_bytes: 0,
            };
            if extent >= FieldExtent::Potentials {
                // (The densities of the second order have twice the rank.)
                let rank = if extent >= FieldExtent::SecondOrder { 2 * z.nocc } else { z.nocc };
                let one = jk_df::cost(z.nbf, e.aux, rank, rank, ctx.cores());
                cost.time_s += 2.0 * m * Sizes::full_builds(extent, false) * one.time_s.max(read);
                cost.time_s += crate::par::wall_time(z.dense(0.0, extent), ctx.cores(), 0.58);
                cost.memory_bytes += one.memory_bytes;
            }
            (cost, z.shape(extent))
        };
        WAYS.map(way).into()
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, Value::Scf(r), eri @ Value::Eri(Eri::Df(t))] = inputs else { unreachable!() };
        let shape = ctx.shape().clone();
        let Shape::FieldResponse { nbf, nmo, nocc, channels, model, extent } = shape else { unreachable!() };
        let field = r.solvent.as_ref().map(|s| s.field.shape());
        let z = Sizes { nbf, nmo, nocc, channels, model, reference: r.reference, field };
        let others = fitted_bytes(&z, t.disk.is_some(), extent, ctx.cores()) + eri.shape().bytes();
        let cs = r.channels();
        let blocks = if keeps_blocks(&z, t.naux, others, ctx.memory_bytes()) {
            Some(jk_df::occupied_blocks(t, &cs)?)
        } else {
            None
        };
        let mut jk = each(|_, d| jk_df::jk_df(t, d, false).map(|(j, k)| (j, Some(k))));
        let ints = Integrals::FittedDirect;
        respond(ctx, r, basis, mol, false, |ctx, o, of| match of {
            Of::Response(us, Quality::Iteration) => {
                let mut v = jk_df::response_df(t, &cs, blocks.as_deref(), us, o.exchange(), false)?;
                o.add_response(us, &mut v);
                Ok(Made::Columns(v))
            }
            Of::Response(us, Quality::Full) => {
                Ok(Made::Potentials(second_order::potentials(ctx, o, us, ints, &mut jk)?))
            }
            Of::Densities(ds) => Ok(Made::Potentials(second_order::potentials_of(ctx, o, ds, ints, &mut jk)?)),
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
///
/// With a functional K also changes its potentials in second order, which takes its third derivatives: an error.
pub fn hyperpolarizability(
    r: &ScfResult,
    moments: &[Mat<f64>; 3],
    response: &FieldResponse,
) -> Result<[[[f64; 3]; 3]; 3], String> {
    if r.xc.is_some() {
        return Err("the hyperpolarizability needs third derivatives of functionals, which argo does not have".into());
    }
    let o = Orbitals::of(r)?;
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
    Ok(e)
}
