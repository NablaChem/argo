//! `ints.eri.df`: density-fitted two-electron integrals (Vahtras, Almlöf, Feyereisen 1993;
//! Weigend 2002), (μν|λσ) ≈ Σ_P B^P_μν B^P_λσ with B = L⁻¹ (Q|μν) and the Coulomb metric
//! (P|Q) = L Lᵀ.
//!
//! Three- and two-centre integrals come from the quartet code, with each auxiliary shell paired
//! with the constant function 1. Orbital shell pairs are Schwarz-screened against the auxiliary
//! shells. The fitted tensor is stored unpacked for the J/K builder.

use faer::{Mat, MatRef, Par, Side};

use super::basis::Basis;
use super::eri::{Direct, Pair, Work, quartet};
use crate::planner::{Edge, Eri, EriLayout, EriShape, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

/// Seconds per (orbital pair work × auxiliary shell work) for the three-centre integrals.
pub const SECONDS_PER_WORK3: f64 = 1.0e-8;

/// Fixed cost of a fitted build: setting up the high angular momenta of the fitting basis.
const SECONDS_SETUP: f64 = 5e-3;

/// Seconds per floating-point operation of dense matrix products (single core).
pub const SECONDS_PER_FLOP: f64 = 3.0e-11;

/// Fitted three-index integrals.
pub struct DfTensor {
    pub nbf: usize,
    pub naux: usize,
    /// B^P_μν at `b[μ + n P + n naux ν]`: column-major (n naux) × n, row μ + n P.
    pub b: Vec<f64>,
    /// The same in single precision, for J/K builds that may be less precise.
    pub b32: Vec<f32>,
}

pub struct EriDf;

impl Edge for EriDf {
    fn id(&self) -> &'static str {
        "ints.eri.df"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Basis, Kind::AuxBasis]
    }

    fn output(&self) -> Kind {
        Kind::Eri
    }

    fn estimate(&self, inputs: &[&Shape], _: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [
            Shape::Basis { nbf, screened_pair_work, screened_pair_functions, .. },
            Shape::Basis { nbf: naux, work: aux_work, .. },
        ] = inputs
        else {
            return None;
        };
        let (n, na) = (*nbf as f64, *naux as f64);
        let cost = cost(n, na, *screened_pair_work, *aux_work, *screened_pair_functions);
        Some((cost, Shape::Eri(shape(*nbf, *naux, *screened_pair_work))))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let t = build(inputs[0].basis(), inputs[1].basis(), ctx.accuracy().integral_threshold());
        ctx.progress(&format!("  {} auxiliary functions, {:.2} GB fitted integrals", t.naux, t.b.len() as f64 * 8e-9));
        Ok(Value::Eri(Eri::Df(t)))
    }
}

/// Cost of building the fitted integrals; `pairs` is the number of significant function pairs.
pub fn cost(n: f64, naux: f64, pair_work: f64, aux_work: f64, pairs: f64) -> Estimate {
    Estimate {
        time_s: SECONDS_SETUP + SECONDS_PER_WORK3 * pair_work * aux_work + SECONDS_PER_FLOP * naux * naux * pairs,
        memory_bytes: ((1.5 * n * n + pairs) * naux * 8.0) as u64,
    }
}

pub fn shape(nbf: usize, naux: usize, screened_pair_work: f64) -> EriShape {
    EriShape { nbf, layout: EriLayout::Df, values: nbf * nbf * naux, screened_pair_work, cached_fraction: 1.0 }
}

/// The fitted integrals of `basis` with auxiliary basis `aux`. Three-centre integrals whose
/// Schwarz bound is below `threshold` are left out.
pub fn build(basis: &Basis, aux: &Basis, threshold: f64) -> DfTensor {
    let n = basis.nbf;
    let npair = n * (n + 1) / 2;
    let (mut w, mut block) = (Work::default(), Vec::new());
    let ap: Vec<Pair> = (0..aux.shells.len()).map(|p| Pair::with_unit(aux, p)).collect();
    let start: Vec<usize> = aux.shells.iter().map(|s| s.start).collect();

    // Metric (P|Q) and the auxiliary Schwarz bounds √max (P|P).
    let na = aux.nbf;
    let mut v = Mat::<f64>::zeros(na, na);
    for p in 0..ap.len() {
        for q in 0..=p {
            quartet(&ap[p], &ap[q], &mut w, &mut block);
            let (fp, fq) = (ap[p].nfunc().0, ap[q].nfunc().0);
            for i in 0..fp {
                for j in 0..fq {
                    let x = block[i * fq + j];
                    v[(start[p] + i, start[q] + j)] = x;
                    v[(start[q] + j, start[p] + i)] = x;
                }
            }
        }
    }
    let qaux: Vec<f64> = (0..ap.len())
        .map(|p| (0..ap[p].nfunc().0).map(|i| v[(start[p] + i, start[p] + i)]).fold(0.0, f64::max).sqrt())
        .collect();

    // (P|μν) for μ ≥ ν, a column per function pair of the significant shell pairs only (the
    // fitting acts on the auxiliary index, so negligible pairs stay negligible).
    let orbital = Direct::new(basis);
    let qmax = qaux.iter().fold(0.0f64, |a, &b| a.max(b));
    let mut column = vec![u32::MAX; npair];
    let mut ncol = 0;
    for pi in orbital.pairs().iter().filter(|pi| pi.bound * qmax >= threshold) {
        for i in 0..pi.nfa {
            for j in 0..pi.nfb {
                let (mu, nu) = (pi.start_a + i, pi.start_b + j);
                let c = &mut column[if mu >= nu { mu * (mu + 1) / 2 + nu } else { nu * (nu + 1) / 2 + mu }];
                if *c == u32::MAX {
                    *c = ncol;
                    ncol += 1;
                }
            }
        }
    }
    let mut t = Mat::<f64>::zeros(na, ncol as usize);
    for (ib, pi) in orbital.pairs().iter().enumerate() {
        for p in 0..ap.len() {
            if pi.bound * qaux[p] < threshold {
                continue;
            }
            quartet(orbital.pair(ib), &ap[p], &mut w, &mut block);
            let fp = ap[p].nfunc().0;
            for i in 0..pi.nfa {
                for j in 0..pi.nfb {
                    let (mu, nu) = (pi.start_a + i, pi.start_b + j);
                    let col = column[if mu >= nu { mu * (mu + 1) / 2 + nu } else { nu * (nu + 1) / 2 + mu }] as usize;
                    let src = &block[(i * pi.nfb + j) * fp..][..fp];
                    for (k, &x) in src.iter().enumerate() {
                        t[(start[p] + k, col)] = x;
                    }
                }
            }
        }
    }

    // B = L⁻¹ T; if the metric is numerically singular, its eigenvectors above a cutoff instead.
    let t = match v.llt(Side::Lower) {
        Ok(llt) => {
            faer::linalg::triangular_solve::solve_lower_triangular_in_place(llt.L(), t.as_mut(), Par::Seq);
            t
        }
        Err(_) => {
            let evd = v.self_adjoint_eigen(Side::Lower).expect("symmetric eigensolver failed");
            let (s, u) = (evd.S().column_vector(), evd.U());
            let smax = (0..na).map(|k| s[k]).fold(0.0, f64::max);
            let keep: Vec<usize> = (0..na).filter(|&k| s[k] > 1e-12 * smax).collect();
            let m = Mat::from_fn(keep.len(), na, |k, q| u[(q, keep[k])] / s[keep[k]].sqrt());
            &m * &t
        }
    };
    let naux = t.nrows();

    // Unpack to b[μ + n P + n naux ν].
    let mut b = vec![0.0; n * naux * n];
    for nu in 0..n {
        let dst = &mut b[n * naux * nu..][..n * naux];
        for mu in 0..n {
            let col = column[if mu >= nu { mu * (mu + 1) / 2 + nu } else { nu * (nu + 1) / 2 + mu }];
            if col == u32::MAX {
                continue;
            }
            for (p, &x) in t.col_as_slice(col as usize).iter().enumerate() {
                dst[mu + n * p] = x;
            }
        }
    }
    let b32 = b.iter().map(|&x| x as f32).collect();
    DfTensor { nbf: n, naux, b, b32 }
}

impl DfTensor {
    /// B as a column-major (n naux) × n matrix.
    pub fn mat(&self) -> MatRef<'_, f64> {
        MatRef::from_column_major_slice(&self.b, self.nbf * self.naux, self.nbf)
    }
}
