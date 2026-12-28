//! `hf.magnetic.*`: the Fock matrix and the overlap in a uniform magnetic field, to first order, over London orbitals
//! (`integrals/london.rs`): the right-hand side of every response to a magnetic field. The optical rotation
//! (`prop/rotation.rs`) needs it; so do NMR shieldings.
//!
//! All first derivatives are i times real antisymmetric matrices, which stand for them. With P = C_o C_oᵀ of a
//! channel, D the density of all electrons and Ω^k the derivative of a product of functions, those of the Fock matrix
//! at fixed orbitals are
//!
//!   F^k = h^k + J^k − K^k,  J^k_μν = Σ (Ω^k_μν|λσ) D_λσ,  K^k = M − Mᵀ,  M_μν = Σ (Ω^k_μλ|σν) P_λσ.
//!
//! (Σ (μν|Ω^k_λσ) D_λσ is zero: D is symmetric.) Orbitals stay orthonormal if the occupied ones change by −½ S^k
//! among themselves, which changes P by −C_o S^k_oo C_oᵀ. The empty × occupied block of all that is
//!
//!   b_ai = (F^k + K[C_o S^k_oo C_oᵀ])_ai − S^k_ai ε_i.
//!
//! In a solvent F has the potential φ of all charges on its surface, those the nuclei induce and those the electrons do, at
//! the static dielectric constant. F^k then has Σ_s q_s (Ω^k_μν|φ_s), one more part of h^k, the same on every route. The
//! change of P is antisymmetric: it has no potential, and the charges stay as they are.
//!
//! ROHF orbitals do not diagonalize the Fock matrices F of the spins, so there −S^k_ai ε_i is (F Y − Yᵀ F)_ai, with Y the
//! change i Y of the orbitals that keeps them orthonormal and only takes from those of higher occupation.
//!
//! | edge                | integrals                         | energy model   |
//! |---------------------|-----------------------------------|----------------|
//! | `hf.magnetic.exact` | (Ω|λσ), in one pass               | exact          |
//! | `hf.magnetic.df`    | (P|Ω) and (P|μν), in a pass each  | fitted         |
//! | `hf.magnetic.snk`   | (P|Ω); K on the grid of the SCF   | seminumerical  |
//!
//! Fitting: (Ω|λσ) ≈ (Ω|P) V⁻¹ (P|λσ); auxiliary functions describe densities, and carry no phase.
//!
//! On the grid the phases need no integrals: they are factors at the points. With φ̃ = Q φ (`jk_snk.rs`) and all
//! positions from the origin,
//!
//!   M_μν = ½ Σ_g w [(R_μ × r_g)_k φ̃_μ G_ν − φ̃_μ G^k_ν],  G = A P φ̃,  G^k = A P (R × r_g)_k φ̃.

use faer::linalg::matmul::matmul;
use faer::linalg::triangular_solve::solve_upper_triangular_in_place;
use faer::{Accum, Mat, MatMut, MatRef, Par, Scale};

use super::ScfResult;
use super::df_derivs::Fitting;
use super::grad::{EFFICIENCY, EFFICIENCY_FITTED, EFFICIENCY_GRID, cores_within, work_bytes};
use super::hess_solvent::MARGIN;
use super::jk_direct::{Symmetry, jk_direct_mixed};
use super::jk_snk;
use super::orbitals::{Channel, weight};
use crate::input::{Molecule, Reference};
use crate::integrals::eri_grid::{ExchangeGrid, Fitted, Values, weighted};
use crate::integrals::london::{self, LondonPair, LondonWork};
use crate::integrals::{Basis, Direct, SECONDS_PER_FLOP, SECONDS_PER_WORK2, SECONDS_PER_WORK3};
use crate::papers::{Paper, used};
use crate::planner::{Edge, Eri, EriLayout, Estimate, Kind, Model, PlanCtx, RunCtx, Shape, Value};
use crate::solvent::field::FieldShape;

/// The first-order change of the equations of the orbitals in a uniform magnetic field, x, y, z.
pub struct MagneticField {
    /// Positions are counted from here.
    pub origin: [f64; 3],
    /// S^k over functions.
    pub overlap: [Mat<f64>; 3],
    /// Per channel: b, empty × occupied orbitals.
    pub right: Vec<[Mat<f64>; 3]>,
    pub model: Model,
}

impl MagneticField {
    pub fn shape(&self) -> Shape {
        let excitations = self.right.iter().map(|b| b[0].nrows() * b[0].ncols()).sum();
        Shape::MagneticField { nbf: self.overlap[0].nrows(), excitations, model: self.model }
    }
}

/// Contributions of a pair of shells bounded by this share of the integral threshold are left out.
const SCREEN: f64 = 1.0;

fn mul(a: MatRef<f64>, b: MatRef<f64>) -> Mat<f64> {
    let mut out = Mat::zeros(a.nrows(), b.ncols());
    matmul(out.as_mut(), Accum::Replace, a, b, 1.0, faer::get_global_parallelism());
    out
}

fn on_one_core(a: MatRef<f64>, b: MatRef<f64>) -> Mat<f64> {
    let mut out = Mat::zeros(a.nrows(), b.ncols());
    matmul(out.as_mut(), Accum::Replace, a, b, 1.0, Par::Seq);
    out
}

/// Empty and occupied orbitals of a channel.
fn split<'a>((c, no): Channel<'a>) -> (MatRef<'a, f64>, MatRef<'a, f64>) {
    (c.subcols(no, c.ncols() - no), c.subcols(0, no))
}

/// S^k, and its occupied block per channel.
struct Overlaps {
    s: [Mat<f64>; 3],
    occupied: Vec<[Mat<f64>; 3]>,
}

impl Overlaps {
    fn new(basis: &Basis, origin: [f64; 3], r: &ScfResult) -> Overlaps {
        let s = london::overlap(basis, origin);
        let block = |ch: Channel| {
            let co = split(ch).1;
            std::array::from_fn(|k| mul(co.transpose(), mul(s[k].as_ref(), co).as_ref()))
        };
        Overlaps { occupied: r.channels().into_iter().map(block).collect(), s }
    }

    /// C_o S^k_oo C_oᵀ of channel `c`.
    fn density(&self, ch: Channel, c: usize, k: usize) -> Mat<f64> {
        let co = split(ch).1;
        mul(mul(co, self.occupied[c][k].as_ref()).as_ref(), co.transpose())
    }
}

/// F Y − Yᵀ F over the orbitals of ROHF, for the Fock matrices of both spins and the derivative `s` of the overlap:
/// Y − Yᵀ = −S, with no part of an orbital in those of higher occupation.
fn orthonormal_changes(r: &ScfResult, s: &Mat<f64>) -> [Mat<f64>; 2] {
    let c = &r.mo_coeff;
    let over = |m: &Mat<f64>| mul(c.transpose(), mul(m.as_ref(), c.as_ref()).as_ref());
    let s = over(s);
    let level = |p: usize| usize::from(p >= r.nbeta) + usize::from(p >= r.nalpha);
    let y = Mat::from_fn(s.nrows(), s.ncols(), |p, q| match level(p).cmp(&level(q)) {
        std::cmp::Ordering::Greater => 0.0,
        std::cmp::Ordering::Equal => -0.5 * s[(p, q)],
        std::cmp::Ordering::Less => -s[(p, q)],
    });
    let focks = r.focks.as_ref().expect("Fock matrices of an open shell");
    [0, 1].map(|spin| {
        let fy = mul(over(&focks[spin]).as_ref(), y.as_ref());
        &fy - fy.transpose()
    })
}

/// b from `two`, the two-electron part of each channel between empty and occupied orbitals.
fn finish(
    (mol, basis, r): (&Molecule, &Basis, &ScfResult),
    origin: [f64; 3],
    overlaps: Overlaps,
    mut two: Vec<[Mat<f64>; 3]>,
) -> MagneticField {
    let mut h = london::hcore(mol, basis, origin);
    // (That of the gas phase: all of the solvent is here, its answer to the nuclei, too.)
    if let Some(solvent) = &r.solvent {
        let more = solvent.field.in_magnetic_field(basis, &r.density(), origin);
        h.iter_mut().zip(&more).for_each(|(h, more)| *h += more);
    }
    // Of ROHF: per direction F Y − Yᵀ F of both spins.
    let kept: Option<Vec<[Mat<f64>; 2]>> = (r.reference == Reference::RestrictedOpen)
        .then(|| overlaps.s.iter().map(|s| orthonormal_changes(r, s)).collect());
    let energies = r.channel_energies();
    for (c, (ch, two)) in r.channels().into_iter().zip(&mut two).enumerate() {
        let (cv, co) = split(ch);
        let e = &energies[c];
        for (k, b) in two.iter_mut().enumerate() {
            let of = |m: &Mat<f64>| mul(cv.transpose(), mul(m.as_ref(), co).as_ref());
            let (h, s) = (of(&h[k]), of(&overlaps.s[k]));
            let no = co.ncols();
            let orthonormal = |a: usize, i: usize| match &kept {
                Some(m) => m[k][c][(no + a, i)],
                None => -s[(a, i)] * e[i],
            };
            *b = Mat::from_fn(b.nrows(), b.ncols(), |a, i| b[(a, i)] + h[(a, i)] + orthonormal(a, i));
        }
    }
    MagneticField { origin, overlap: overlaps.s, right: two, model: r.model }
}

/// Largest element of every pair of shells, over all of `ms`, times `factors`.
fn largest(basis: &Basis, ms: &[(&Mat<f64>, f64)]) -> Mat<f64> {
    let ns = basis.shells.len();
    let each: Vec<Mat<f64>> = ms.iter().map(|(m, f)| jk_snk::largest_of_shells(basis, m) * Scale(*f)).collect();
    Mat::from_fn(ns, ns, |a, b| each.iter().fold(0.0, |x: f64, m| x.max(m[(a, b)])))
}

/// J^k of `d`, and M of every one of `ps`, from the exact integrals.
fn exact(
    basis: &Basis,
    eri: &Direct,
    origin: [f64; 3],
    d: &Mat<f64>,
    ps: &[Mat<f64>],
    threshold: f64,
) -> ([Mat<f64>; 3], Vec<[Mat<f64>; 3]>) {
    let n = basis.nbf;
    let bras = london::pairs(basis, origin);
    let kets = eri.pairs();
    let qmax = kets.first().map_or(0.0, |q| q.bound);
    let coulomb = largest(basis, &[(d, 2.0)]);
    let exchange = largest(basis, &ps.iter().map(|p| (p, 1.0)).collect::<Vec<_>>());
    let top = super::linalg::max_abs(&coulomb).max(super::linalg::max_abs(&exchange));
    // By rows.
    let rows = |m: &Mat<f64>| (0..n * n).map(|x| m[(x / n, x % n)]).collect::<Vec<f64>>();
    let (d, ps): (Vec<f64>, Vec<Vec<f64>>) = (rows(d), ps.iter().map(rows).collect());
    let nbra = bras.iter().take_while(|p| p.bound * qmax * top >= threshold).count();
    let size = 3 * n * n;
    let (sum, ..) = crate::par::accumulate(
        nbra,
        || (vec![0.0; size * (1 + ps.len())], LondonWork::default(), Vec::new()),
        |(sum, work, block), x| {
            let p = &bras[x];
            let (j, ms) = sum.split_at_mut(size);
            for (iq, q) in kets.iter().enumerate() {
                let both = p.bound * q.bound;
                if both * top < threshold {
                    break;
                }
                let part = [(p.a, q.a), (p.a, q.b), (p.b, q.a), (p.b, q.b)]
                    .iter()
                    .fold(coulomb[(q.a, q.b)], |m, &at| m.max(exchange[at]));
                if both * part < threshold {
                    continue;
                }
                p.with(eri.pair(iq), work, block);
                digest(p, q, block, n, &d, &ps, j, ms);
            }
        },
        |a, b| crate::par::add_into(&mut a.0, &b.0),
    );
    let matrix = |x: usize| Mat::from_fn(n, n, |a, b| sum[x * n * n + a * n + b]);
    let j = std::array::from_fn(|k| {
        let j = matrix(k);
        &j - j.transpose()
    });
    (j, (0..ps.len()).map(|c| std::array::from_fn(|k| matrix(3 * (c + 1) + k))).collect())
}

/// Adds the integrals (Ω^k|ket) of a quartet to J^k (between its own functions in this order only) and M.
#[allow(clippy::too_many_arguments)]
fn digest(
    p: &LondonPair,
    q: &crate::integrals::PairInfo,
    block: &[f64],
    n: usize,
    d: &[f64],
    ps: &[Vec<f64>],
    j: &mut [f64],
    ms: &mut [f64],
) {
    let (twice, len) = (if q.a == q.b { 1.0 } else { 2.0 }, q.nfb);
    let mut rows = block.chunks_exact(len);
    let axpy = |to: &mut [f64], f: f64, x: &[f64]| to.iter_mut().zip(x).for_each(|(t, x)| *t = f.mul_add(*x, *t));
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    for k in 0..3 {
        for f1 in p.start_a..p.start_a + p.nfa {
            for f2 in p.start_b..p.start_b + p.nfb {
                let mut j12 = 0.0;
                for f3 in q.start_a..q.start_a + q.nfa {
                    let row = rows.next().expect("a row of integrals");
                    let along = |f: usize| f * n + q.start_b..f * n + q.start_b + len;
                    j12 += dot(row, &d[along(f3)]);
                    for (p, m) in ps.iter().zip(ms.chunks_exact_mut(3 * n * n)) {
                        let m = &mut m[k * n * n..][..n * n];
                        axpy(&mut m[along(f1)], p[f2 * n + f3], row);
                        axpy(&mut m[along(f2)], -p[f1 * n + f3], row);
                        if q.a != q.b {
                            m[f1 * n + f3] += dot(row, &p[along(f2)]);
                            m[f2 * n + f3] -= dot(row, &p[along(f1)]);
                        }
                    }
                }
                j[(k * n + f1) * n + f2] += twice * j12;
            }
        }
    }
}

/// The two-electron part of b from matrices over functions: J^k, M and K[C_o S^k_oo C_oᵀ].
fn project(r: &ScfResult, j: &[Mat<f64>; 3], m: &[[Mat<f64>; 3]], k_of: &[Vec<Mat<f64>>]) -> Vec<[Mat<f64>; 3]> {
    let channels = r.channels().into_iter().enumerate();
    let of = |(c, ch): (usize, Channel)| {
        let (cv, co) = split(ch);
        std::array::from_fn(|k| {
            let all = &j[k] - &m[c][k] + m[c][k].transpose() + &k_of[c][k];
            mul(cv.transpose(), mul(all.as_ref(), co).as_ref())
        })
    };
    channels.map(of).collect()
}

/// P of every channel.
fn projectors(r: &ScfResult) -> Vec<Mat<f64>> {
    r.channels().into_iter().map(|ch| mul(split(ch).1, split(ch).1.transpose())).collect()
}

/// The sizes of a calculation, for the estimates.
struct Sizes {
    natm: usize,
    nbf: usize,
    lmax: usize,
    pair_work: f64,
    nmo: usize,
    nocc: usize,
    channels: usize,
    model: Model,
    field: Option<FieldShape>,
}

impl Sizes {
    fn of(mol: &Shape, basis: &Shape, scf: &Shape, wanted: Model) -> Option<Sizes> {
        let (
            Shape::Molecule { natm, .. },
            Shape::Basis { nbf, lmax, screened_pair_work, .. },
            Shape::Scf { nmo, nocc, model, reference, field, .. },
        ) = (mol, basis, scf)
        else {
            return None;
        };
        if *model != wanted {
            return None;
        }
        Some(Sizes {
            natm: *natm,
            nbf: *nbf,
            lmax: *lmax,
            pair_work: *screened_pair_work,
            nmo: *nmo,
            nocc: *nocc,
            channels: if *reference == Reference::Restricted { 1 } else { 2 },
            model: *model,
            field: *field,
        })
    }

    fn shape(&self) -> Shape {
        let excitations = self.channels * self.nocc * (self.nmo - self.nocc);
        Shape::MagneticField { nbf: self.nbf, excitations, model: self.model }
    }

    /// Time on one core of the core Hamiltonian's derivatives, and of products with the orbitals.
    fn one_electron(&self) -> f64 {
        let n = self.nbf as f64;
        SECONDS_PER_ONE_ELECTRON * self.pair_work * (self.natm as f64 + 1.0)
            + SECONDS_PER_FLOP * (self.channels * 3 * 12) as f64 * n * n * self.nocc as f64
    }

    /// The estimate of a route with what a solvent adds, which comes last, next to the results: `time_s` and `memory_bytes`
    /// are without it.
    fn estimate(&self, time_s: f64, memory_bytes: u64, cores: usize) -> Estimate {
        let (more, bytes) = self.field.map_or((0.0, 0), |f| (f.magnetic(cores), f.magnetic_bytes()));
        let results = (9 + 3 * self.channels as u64) * self.matrix_bytes();
        let next_to = if bytes > 0 { results + (MARGIN * bytes as f64) as u64 } else { 0 };
        Estimate { time_s: time_s + more, memory_bytes: memory_bytes.max(next_to), disk_bytes: 0 }
    }

    fn matrix_bytes(&self) -> u64 {
        (self.nbf * self.nbf * 8) as u64
    }
}

const SECONDS_PER_ONE_ELECTRON: f64 = 1.0e-7;
/// Work of (Ω|λσ) for all pairs of pairs, against that of half of the plain integrals.
const EXACT_FACTOR: f64 = 5.0;
/// Work of a pass over (P|Ω) and one over (P|μν), against that of the plain ones.
const FITTED_FACTOR: f64 = 5.0;
/// Work of K^k on the grid, against that of K of a density.
const GRID_FACTOR: f64 = 2.2;
const SECONDS_SETUP: f64 = 2e-3;

/// `hf.magnetic.exact`.
pub struct Exact;

impl Edge for Exact {
    fn id(&self) -> &'static str {
        "hf.magnetic.exact"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis, Kind::Scf]
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        // (The solution has the solvent.)
        Some(self.inputs())
    }

    fn output(&self) -> Kind {
        Kind::MagneticField
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let z = Sizes::of(inputs[0], inputs[1], inputs[2], Model::HF_EXACT)?;
        let w = z.pair_work;
        let serial = EXACT_FACTOR * SECONDS_PER_WORK2 * w * w / 2.0 + z.one_electron();
        let per_core = (3 * (1 + z.channels)) as u64 * z.matrix_bytes();
        let (cores, memory_bytes) = cores_within(ctx, |c| {
            // (K of three antisymmetric matrices per channel takes buffers of J and K for four.)
            (c as u64 + 3) * per_core.max(8 * z.channels as u64 * z.matrix_bytes()) + work_bytes(z.lmax, 1, c)
        });
        let time_s = SECONDS_SETUP + crate::par::wall_time(serial, cores, EFFICIENCY);
        Some((z.estimate(time_s, memory_bytes, cores), z.shape()))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, Value::Scf(r)] = inputs else { unreachable!() };
        r.without_functional()?;
        let (mol, basis) = (mol.molecule(), basis.basis());
        let (origin, threshold) = (crate::prop::charge_centre(mol), SCREEN * ctx.accuracy().integral_threshold());
        Ok(Value::MagneticField(Box::new(exactly((mol, basis, r), origin, threshold))))
    }
}

/// The first-order equations from exact integrals, for a field about any `origin`.
pub(super) fn exactly(
    (mol, basis, r): (&Molecule, &Basis, &ScfResult),
    origin: [f64; 3],
    threshold: f64,
) -> MagneticField {
    let overlaps = Overlaps::new(basis, origin, r);
    let eri = Direct::new(basis);
    let (j, m) = exact(basis, &eri, origin, &r.density(), &projectors(r), threshold);
    let channels = r.channels();
    let changes: Vec<Mat<f64>> =
        channels.iter().enumerate().flat_map(|(c, &ch)| [0, 1, 2].map(|k| overlaps.density(ch, c, k))).collect();
    let odd: Vec<(&Mat<f64>, Symmetry)> = changes.iter().map(|m| (m, Symmetry::Odd)).collect();
    let mut ks = jk_direct_mixed(&eri, &odd, threshold).into_iter().map(|(_, k)| k);
    let k_of: Vec<Vec<Mat<f64>>> = channels.iter().map(|_| ks.by_ref().take(3).collect()).collect();
    let two = project(r, &j, &m, &k_of);
    finish((mol, basis, r), origin, overlaps, two)
}

/// Adds `each`(state, P, (P|Ω^k) as a matrix over functions) over all auxiliary functions P and k.
fn over_fitted<A: Send>(
    fit: &Fitting,
    pairs: &[LondonPair],
    zero: impl Fn() -> A + Sync + Send,
    each: impl Fn(&mut A, usize, usize, &Mat<f64>) + Sync + Send,
    add: impl Fn(&mut A, A) + Sync + Send,
) -> A {
    let n = fit.basis.nbf;
    crate::par::accumulate(
        fit.ap.len(),
        || (zero(), LondonWork::default(), Vec::new()),
        |(sum, work, block), p| {
            let fp = fit.nf(p);
            let mut out = vec![Mat::<f64>::zeros(n, n); 3 * fp];
            for pair in pairs.iter().take_while(|x| x.bound * fit.qaux[p] >= SCREEN * fit.threshold) {
                pair.with(&fit.ap[p], work, block);
                for (x, v) in block.iter().enumerate() {
                    let (at, f) = (x / fp, x % fp);
                    let (at, j) = (at / pair.nfb, at % pair.nfb);
                    let (k, i) = (at / pair.nfa, at % pair.nfa);
                    let m = &mut out[3 * f + k];
                    m[(pair.start_a + i, pair.start_b + j)] = *v;
                    m[(pair.start_b + j, pair.start_a + i)] = -v;
                }
            }
            out.iter().enumerate().for_each(|(x, m)| each(sum, fit.astart[p] + x / 3, x % 3, m));
        },
        |a, b| add(&mut a.0, b.0),
    )
    .0
}

/// `hf.magnetic.df`.
pub struct FittedField;

impl Edge for FittedField {
    fn id(&self) -> &'static str {
        "hf.magnetic.df"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis, Kind::AuxBasis, Kind::Scf]
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        // (The solution has the solvent.)
        Some(self.inputs())
    }

    fn output(&self) -> Kind {
        Kind::MagneticField
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let z = Sizes::of(inputs[0], inputs[1], inputs[3], Model::HF_FITTED)?;
        let Shape::Basis { nbf: naux, work: aux_work, .. } = inputs[2] else { return None };
        let (n, no, nm, na, ch) = (z.nbf as f64, z.nocc as f64, z.nmo as f64, *naux as f64, z.channels as f64);
        let flops = ch * na * (4.0 * (2.0 * n * n * no + 2.0 * n * nm * no) + na * nm * no + 3.0 * 6.0 * nm * no * no);
        let serial =
            FITTED_FACTOR * SECONDS_PER_WORK3 * z.pair_work * aux_work + z.one_electron() + SECONDS_PER_FLOP * flops;
        let kept = 8.0 * (2.0 * ch * na * nm * no + 2.0 * na * na);
        let (cores, memory_bytes) =
            cores_within(ctx, |c| kept as u64 + (30 * c as u64 + 6) * z.matrix_bytes() + work_bytes(z.lmax, 1, c));
        let time_s = SECONDS_SETUP + crate::par::wall_time(serial, cores, EFFICIENCY_FITTED);
        Some((z.estimate(time_s, memory_bytes, cores), z.shape()))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, aux, Value::Scf(r)] = inputs else { unreachable!() };
        r.without_functional()?;
        let (mol, basis) = (mol.molecule(), basis.basis());
        used(&[Paper::Weigend2002]);
        let origin = crate::prop::charge_centre(mol);
        let overlaps = Overlaps::new(basis, origin, r);
        let fit = Fitting::new(basis, aux.basis(), ctx.accuracy().integral_threshold());
        let two = fitted(&fit, basis, origin, r, &overlaps);
        Ok(Value::MagneticField(Box::new(finish((mol, basis, r), origin, overlaps, two))))
    }
}

/// The two-electron part of b from fitted integrals over orbitals.
fn fitted(fit: &Fitting, basis: &Basis, origin: [f64; 3], r: &ScfResult, overlaps: &Overlaps) -> Vec<[Mat<f64>; 3]> {
    let (channels, naux) = (r.channels(), fit.naux);
    // Per channel V⁻¹ (P|qj) for all orbitals q and occupied j: column q n_o + j; and L⁻¹ (P|qj).
    let halves: Vec<Vec<f64>> = fit.fitted(&channels, true, false, 1.0).into_iter().map(|f| f.bpo).collect();
    let solved: Vec<Vec<f64>> = halves
        .iter()
        .map(|b| {
            let mut z = b.clone();
            let columns = z.len() / naux;
            let all = MatMut::from_column_major_slice_mut(&mut z, naux, columns);
            solve_upper_triangular_in_place(fit.l.transpose(), all, faer::get_global_parallelism());
            z
        })
        .collect();
    let of = |v: &[f64], no: usize, p: usize| Mat::from_fn(v.len() / naux / no, no, |q, j| v[(q * no + j) * naux + p]);
    // V⁻¹ (P|D).
    let d: Vec<f64> = (0..naux)
        .map(|p| {
            let trace = |(&(_, no), z): (&Channel, &Vec<f64>)| -> f64 {
                (0..no).map(|i| z[(i * no + i) * naux + p]).sum::<f64>() * weight(channels.len())
            };
            channels.iter().zip(&solved).map(trace).sum()
        })
        .collect();
    let pairs = london::pairs(basis, origin);
    let zero = || -> Vec<[Mat<f64>; 3]> {
        channels.iter().map(|(c, no)| std::array::from_fn(|_| Mat::zeros(c.ncols() - no, *no))).collect()
    };
    let add = |a: &mut Vec<[Mat<f64>; 3]>, b: Vec<[Mat<f64>; 3]>| {
        a.iter_mut().flatten().zip(b.iter().flatten()).for_each(|(a, b)| *a += b);
    };
    let phases = over_fitted(
        fit,
        &pairs,
        zero,
        |sum, p, k, omega| {
            for (c, &(orbitals, no)) in channels.iter().enumerate().filter(|(_, ch)| ch.1 > 0) {
                // (P|Ω) and V⁻¹ (P|·) between all orbitals and the occupied ones.
                let o = on_one_core(omega.as_ref(), orbitals.subcols(0, no));
                let o = on_one_core(orbitals.transpose(), o.as_ref());
                let z = of(&solved[c], no, p);
                let nv = orbitals.ncols() - no;
                let (oo, ov) = (o.subrows(0, no), o.subrows(no, nv));
                let (zo, zv) = (z.subrows(0, no), z.subrows(no, nv));
                let out = &mut sum[c][k];
                // J − M + Mᵀ, M_pq = Σ (P|Ω)_pj Z_qj.
                *out += ov * Scale(d[p]);
                matmul(out.as_mut(), Accum::Add, ov, zo.transpose(), -1.0, Par::Seq);
                matmul(out.as_mut(), Accum::Add, zv, oo.transpose(), 1.0, Par::Seq);
            }
        },
        add,
    );
    // K[C_o S_oo C_oᵀ]_ai = Σ B_aj S_jl B_il.
    let change = crate::par::accumulate(
        naux,
        zero,
        |sum, p| {
            for (c, &(orbitals, no)) in channels.iter().enumerate().filter(|(_, ch)| ch.1 > 0) {
                let b = of(&halves[c], no, p);
                let (bo, bv) = (b.subrows(0, no), b.subrows(no, orbitals.ncols() - no));
                for (out, s) in sum[c].iter_mut().zip(&overlaps.occupied[c]) {
                    let half = on_one_core(bv, s.as_ref());
                    matmul(out.as_mut(), Accum::Add, &half, bo.transpose(), 1.0, Par::Seq);
                }
            }
        },
        add,
    );
    let mut out = phases;
    add(&mut out, change);
    out
}

/// `hf.magnetic.snk`.
pub struct GridField;

impl Edge for GridField {
    fn id(&self) -> &'static str {
        "hf.magnetic.snk"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis, Kind::Scf, Kind::Eri]
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        // (The solution has the solvent.)
        Some(self.inputs())
    }

    fn output(&self) -> Kind {
        Kind::MagneticField
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let z = Sizes::of(inputs[0], inputs[1], inputs[2], Model::HF_SEMINUMERICAL)?;
        let Shape::Eri(e) = inputs[3] else { return None };
        if e.layout != EriLayout::DfGrid {
            return None;
        }
        let build = jk_snk::exchange_time(e.points[1] as f64, z.nbf as f64, z.natm as f64, z.pair_work);
        // (Three more builds per channel for the change of the density.)
        let k = z.channels as f64 * (GRID_FACTOR + 3.0) * build;
        let j = FITTED_FACTOR * SECONDS_PER_WORK3 * z.pair_work * e.aux_work + z.one_electron();
        let (cores, memory_bytes) = cores_within(ctx, |c| (30 * c as u64 + 20) * z.matrix_bytes());
        let time_s = SECONDS_SETUP
            + crate::par::wall_time(j, cores, EFFICIENCY_FITTED)
            + crate::par::wall_time(k, cores, EFFICIENCY_GRID);
        Some((z.estimate(time_s, memory_bytes, cores), z.shape()))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, Value::Scf(r), Value::Eri(Eri::DfGrid(t))] = inputs else { unreachable!() };
        r.without_functional()?;
        let (mol, basis) = (mol.molecule(), basis.basis());
        let origin = crate::prop::charge_centre(mol);
        let overlaps = Overlaps::new(basis, origin, r);
        let c = crate::integrals::fit_densities(&t.df, &[&r.density()]);
        let n = basis.nbf;
        let j = over_fitted(
            &t.df,
            &london::pairs(basis, origin),
            || -> [Mat<f64>; 3] { std::array::from_fn(|_| Mat::zeros(n, n)) },
            |sum, p, k, omega| sum[k] += omega * Scale(c[(p, 0)]),
            |a, b| a.iter_mut().zip(&b).for_each(|(a, b)| *a += b),
        );
        let threshold = jk_snk::threshold(ctx.accuracy());
        let grid = t.k.grid(false);
        let ps = projectors(r);
        let m: Vec<[Mat<f64>; 3]> = ps.iter().map(|p| on_grid(&t.k, grid, p, origin, threshold)).collect();
        let k_of: Vec<Vec<Mat<f64>>> = (r.channels().into_iter().enumerate())
            .map(|(c, ch)| {
                let k_of = |k| jk_snk::exchange_antisymmetric(&t.k, grid, &overlaps.density(ch, c, k), threshold);
                (0..3).map(k_of).collect()
            })
            .collect();
        let two = project(r, &j, &m, &k_of);
        Ok(Value::MagneticField(Box::new(finish((mol, basis, r), origin, overlaps, two))))
    }
}

/// M of `p` on the grid (see the module documentation).
fn on_grid(t: &ExchangeGrid, grid: &Fitted, p: &Mat<f64>, origin: [f64; 3], threshold: f64) -> [Mat<f64>; 3] {
    let basis = &t.basis;
    let n = basis.nbf;
    let at = london::centres(basis, origin);
    // P Q, and P R_x Q for the positions x, y, z of the functions.
    let pq: Vec<Mat<f64>> = (0..4)
        .map(|x| match x {
            0 => mul(p.as_ref(), grid.q.as_ref()),
            _ => mul(Mat::from_fn(n, n, |i, j| p[(i, j)] * at[j][x - 1]).as_ref(), grid.q.as_ref()),
        })
        .collect();
    let sizes: Vec<Mat<f64>> = pq.iter().map(|m| jk_snk::largest_of_shells(basis, m)).collect();
    // Σ_g w φ r_x Gᵀ, x = x, y, z, and Σ_g w φ G^kᵀ.
    let zero = || -> Vec<Mat<f64>> { (0..6).map(|_| Mat::zeros(n, n)).collect() };
    let (sums, ..) = crate::par::accumulate(
        grid.grid.batches.len(),
        || (zero(), Values::default(), Vec::new(), jk_snk::Blocks::default(), [(); 2].map(|_| Default::default())),
        |(sums, v, xw, blocks, [f, g]): &mut (_, _, _, _, [jk_snk::OnBatch; 2]), i| {
            let b = &grid.grid.batches[i];
            let m = b.len();
            v.fill(basis, &t.extents, b);
            if v.functions.is_empty() {
                return;
            }
            weighted(&v.x, &b.w, xw);
            let place = |k: usize, g: usize| b.x[k][g] - origin[k];
            let far: [f64; 3] = std::array::from_fn(|k| (0..m).map(|g| place(k, g).abs()).fold(0.0, f64::max));
            let need = threshold / jk_snk::reach(xw, m);
            // The shells λ of F that matter.
            let mut start = 0;
            let tops: Vec<f64> = (v.shells.iter())
                .map(|&s| {
                    let len = basis.shells[s].nfunc() * m;
                    start += len;
                    v.x[start - len..start].iter().fold(0.0f64, |a, x| a.max(x.abs()))
                })
                .collect();
            f.clear(basis.shells.len());
            for l in 0..basis.shells.len() {
                let Some(&(top, ..)) = t.partners[l].first() else { continue };
                let of = |x: usize| v.shells.iter().zip(&tops).map(|(&s, t)| sizes[x][(l, s)] * t).sum::<f64>();
                let turned: [f64; 3] = std::array::from_fn(|k| of(k + 1));
                let phase =
                    (0..3).map(|k| turned[(k + 1) % 3] * far[(k + 2) % 3] + turned[(k + 2) % 3] * far[(k + 1) % 3]);
                if phase.fold(of(0), f64::max) * top > need {
                    f.push(basis, l);
                }
            }
            if f.functions == 0 {
                return;
            }
            let phi = MatRef::from_column_major_slice(&v.x, m, v.functions.len());
            let list = jk_snk::functions(basis, &f.shells);
            let plain: Vec<Mat<f64>> = pq
                .iter()
                .map(|pq| {
                    let local = Mat::from_fn(v.functions.len(), list.len(), |j, l| pq[(list[l], v.functions[j])]);
                    on_one_core(phi, local.as_ref())
                })
                .collect();
            f.x.clear();
            for x in 0..4 {
                for l in 0..list.len() {
                    f.x.extend((0..m).map(|g| match x {
                        0 => plain[0][(g, l)],
                        _ => {
                            // (R × r)_k, k = x − 1.
                            let (p, q) = (x % 3, (x + 1) % 3);
                            plain[p + 1][(g, l)] * place(q, g) - plain[q + 1][(g, l)] * place(p, g)
                        }
                    }));
                }
            }
            jk_snk::potentials(t, b, f, 4, need, blocks, g);
            if g.functions == 0 {
                return;
            }
            let to = jk_snk::functions(basis, &g.shells);
            let phiw = MatRef::from_column_major_slice(&xw[..], m, v.functions.len());
            let g0 = g.of(0, m);
            for (x, sum) in sums.iter_mut().enumerate() {
                let local = if x < 3 {
                    let far = Mat::from_fn(m, to.len(), |g, nu| place(x, g) * g0[(g, nu)]);
                    on_one_core(phiw.transpose(), far.as_ref())
                } else {
                    on_one_core(phiw.transpose(), g.of(x - 2, m))
                };
                for (j, &nu) in to.iter().enumerate() {
                    let column = sum.col_as_slice_mut(nu);
                    v.functions.iter().zip(local.col_as_slice(j)).for_each(|(&mu, v)| column[mu] += v);
                }
            }
        },
        |a, b| a.0.iter_mut().zip(&b.0).for_each(|(a, b)| *a += b),
    );
    let sums: Vec<Mat<f64>> = sums.iter().map(|s| mul(grid.q.as_ref(), s.as_ref())).collect();
    std::array::from_fn(|k| {
        let (p, q) = ((k + 1) % 3, (k + 2) % 3);
        let phase = |i: usize, j: usize| at[i][p] * sums[q][(i, j)] - at[i][q] * sums[p][(i, j)];
        Mat::from_fn(n, n, |i, j| 0.5 * (phase(i, j) - sums[3 + k][(i, j)]))
    })
}
