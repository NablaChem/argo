//! Density fitting without a stored tensor: the auxiliary metric, its Cholesky factor and the
//! three-index integrals (P|μν), computed again whenever they are needed, with the screening of
//! `ints.eri.df` (so the fitted energy is the same).

use faer::{Mat, Side};

use super::eri::{Pair, quartet};
use super::{Basis, Direct, EriWork, SECONDS_PER_FLOP};
use crate::planner::{Edge, Eri, EriLayout, EriShape, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

/// Three-index integral setup over the orbital and auxiliary bases.
pub struct DfDirect {
    pub(crate) basis: Basis,
    pub(crate) orbital: Direct,
    pub(crate) ap: Vec<Pair>,
    pub(crate) astart: Vec<usize>,
    pub(crate) aatom: Vec<usize>,
    pub(crate) qaux: Vec<f64>,
    pub(crate) naux: usize,
    /// Cholesky factor of the metric, V = L Lᵀ.
    pub(crate) l: Mat<f64>,
    /// Integrals left out of the fitted energy (as `ints.eri.df` does).
    pub(crate) threshold: f64,
}

impl DfDirect {
    pub fn new(basis: &Basis, aux: &Basis, threshold: f64) -> Result<DfDirect, String> {
        let ap: Vec<Pair> = (0..aux.shells.len()).map(|p| Pair::with_unit(aux, p)).collect();
        let astart: Vec<usize> = aux.shells.iter().map(|s| s.start).collect();
        let aatom: Vec<usize> = aux.shells.iter().map(|s| s.atom).collect();
        let na = aux.nbf;
        let rows = crate::par::map(ap.len(), |p| {
            let (mut w, mut block) = (EriWork::default(), Vec::new());
            let mut row = Vec::new();
            for q in 0..=p {
                quartet(&ap[p], &ap[q], &mut w, &mut block);
                row.extend_from_slice(&block);
            }
            row
        });
        let mut v = Mat::<f64>::zeros(na, na);
        for (p, row) in rows.iter().enumerate() {
            let mut x = row.iter();
            for q in 0..=p {
                for i in 0..ap[p].nfunc().0 {
                    for j in 0..ap[q].nfunc().0 {
                        let x = *x.next().unwrap();
                        v[(astart[p] + i, astart[q] + j)] = x;
                        v[(astart[q] + j, astart[p] + i)] = x;
                    }
                }
            }
        }
        let qaux = (0..ap.len())
            .map(|p| (0..ap[p].nfunc().0).map(|i| v[(astart[p] + i, astart[p] + i)]).fold(0.0, f64::max).sqrt())
            .collect();
        let l = v
            .llt(Side::Lower)
            .map_err(|_| "fitted derivatives need a positive definite auxiliary metric".to_string())?
            .L()
            .to_owned();
        Ok(DfDirect {
            basis: basis.clone(),
            orbital: Direct::new(basis),
            ap,
            astart,
            aatom,
            qaux,
            naux: na,
            l,
            threshold,
        })
    }

    /// Orbital shell pairs kept with auxiliary shell p.
    pub(crate) fn kept(&self, p: usize) -> impl Iterator<Item = usize> + '_ {
        let q = self.qaux[p];
        (0..self.orbital.pairs().len()).filter(move |&ib| self.orbital.pairs()[ib].bound * q >= self.threshold)
    }

    pub(crate) fn nf(&self, p: usize) -> usize {
        self.ap[p].nfunc().0
    }

    /// (P|μν) of aux shell p as dense symmetric n × n matrices, one per function of the shell.
    pub(crate) fn ao_blocks(&self, p: usize, w: &mut EriWork, block: &mut Vec<f64>) -> Vec<Mat<f64>> {
        let (n, fp) = (self.basis.nbf, self.nf(p));
        let mut m = vec![Mat::<f64>::zeros(n, n); fp];
        for ib in self.kept(p) {
            let pi = &self.orbital.pairs()[ib];
            quartet(self.orbital.pair(ib), &self.ap[p], w, block);
            for i in 0..pi.nfa {
                for j in 0..pi.nfb {
                    let (mu, nu) = (pi.start_a + i, pi.start_b + j);
                    for (k, mk) in m.iter_mut().enumerate() {
                        let x = block[(i * pi.nfb + j) * fp + k];
                        mk[(mu, nu)] = x;
                        mk[(nu, mu)] = x;
                    }
                }
            }
        }
        m
    }
}

/// `ints.eri.df.direct`: the auxiliary metric and its Cholesky factor, for J/K builds that
/// compute the three-index integrals again each time. Memory is naux², not naux · pairs: the
/// route for fitted integrals that do not fit in memory when the disk is missing or slower
/// than recomputing them.
pub struct EriDfDirect;

impl Edge for EriDfDirect {
    fn id(&self) -> &'static str {
        "ints.eri.df.direct"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Basis, Kind::AuxBasis]
    }

    fn output(&self) -> Kind {
        Kind::Eri
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [Shape::Basis { nbf, screened_pair_work, .. }, Shape::Basis { nbf: naux, work: aux_work, .. }] = inputs
        else {
            return None;
        };
        let na = *naux as f64;
        // The metric's integrals are few; its factor na³/3.
        let serial = SECONDS_PER_FLOP * na * na * na / 3.0 + super::SECONDS_PER_WORK3 * aux_work * aux_work;
        let cost = Estimate {
            time_s: super::eri_df::SECONDS_SETUP + crate::par::wall_time(serial, ctx.cores(), 0.5),
            // The metric, its factor and a copy, and the shell pairs.
            memory_bytes: (3.0 * na * na * 8.0) as u64 + 8_000_000,
            disk_bytes: 0,
        };
        Some((cost, Shape::Eri(shape(*nbf, *naux, *screened_pair_work, *aux_work))))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let t = DfDirect::new(inputs[0].basis(), inputs[1].basis(), ctx.accuracy().integral_threshold())?;
        ctx.progress(&format!("  {} auxiliary functions, three-index integrals computed when needed", t.naux));
        Ok(Value::Eri(Eri::DfDirect(t)))
    }
}

pub fn shape(nbf: usize, naux: usize, screened_pair_work: f64, aux_work: f64) -> EriShape {
    EriShape {
        nbf,
        layout: EriLayout::DfDirect,
        values: naux * naux,
        aux: naux,
        screened_pair_work,
        cached_fraction: 0.0,
        disk_values: 0,
        aux_work,
        points: [0; 2],
        natm: 0,
    }
}
