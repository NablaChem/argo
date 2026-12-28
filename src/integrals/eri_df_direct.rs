//! Density fitting without a stored tensor: the auxiliary metric, its Cholesky factor and the
//! three-index integrals (P|μν), computed again whenever they are needed, with the screening of
//! `ints.eri.df` (so the fitted energy is the same).

use faer::linalg::triangular_solve::{solve_lower_triangular_in_place, solve_upper_triangular_in_place};
use faer::{Mat, MatMut};

use super::eri::{Pair, quartet};
use super::eri_df::{AuxMetric, metric};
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
    /// Cholesky factor of the metric, V = L Lᵀ, without linearly dependent functions.
    pub(crate) l: Mat<f64>,
    /// Integrals left out of the fitted energy (as `ints.eri.df` does).
    pub(crate) threshold: f64,
    /// Three-index integrals of the first auxiliary shells, as [`DfDirect::three_index`] gives them.
    stored: Vec<Vec<f64>>,
}

impl DfDirect {
    pub fn new(basis: &Basis, aux: &Basis, threshold: f64) -> DfDirect {
        let AuxMetric { pairs: ap, start: astart, l, bounds: qaux } = metric(aux);
        let aatom = aux.shells.iter().map(|s| s.atom).collect();
        DfDirect {
            basis: basis.clone(),
            orbital: Direct::new(basis),
            ap,
            astart,
            aatom,
            qaux,
            naux: aux.nbf,
            l,
            threshold,
            stored: Vec::new(),
        }
    }

    /// Keeps up to so many values of the three-index integrals: those of the auxiliary shells that fit, from the first on.
    pub fn store(&mut self, values: usize) {
        let mut left = values;
        let kept = (0..self.ap.len())
            .take_while(|&p| {
                let size: usize = self.kept(p).map(|ib| self.pair_functions(ib)).sum::<usize>() * self.nf(p);
                let fits = size <= left;
                left = left.saturating_sub(size);
                fits
            })
            .count();
        self.stored = crate::par::map(kept, |p| {
            let mut out = Vec::new();
            self.compute(p, &mut EriWork::default(), &mut Vec::new(), &mut out);
            out
        });
    }

    pub fn stored_values(&self) -> usize {
        self.stored.iter().map(Vec::len).sum()
    }

    /// Function pairs of orbital shell pair `ib`.
    fn pair_functions(&self, ib: usize) -> usize {
        let p = &self.orbital.pairs()[ib];
        p.nfa * p.nfb
    }

    fn compute(&self, p: usize, w: &mut EriWork, block: &mut Vec<f64>, out: &mut Vec<f64>) {
        out.clear();
        for ib in self.kept(p) {
            quartet(self.orbital.pair(ib), &self.ap[p], w, block);
            out.extend_from_slice(block);
        }
    }

    /// (μν|P) for auxiliary shell p, over its kept orbital pairs one after the other, each
    /// [function of a][function of b][function of p]; from memory, else computed into `out`.
    pub fn three_index<'a>(
        &'a self,
        p: usize,
        w: &mut EriWork,
        block: &mut Vec<f64>,
        out: &'a mut Vec<f64>,
    ) -> &'a [f64] {
        if let Some(t) = self.stored.get(p) {
            return t;
        }
        self.compute(p, w, block, out);
        out
    }

    /// x ← V⁻¹ x over the auxiliary index (rows).
    pub(crate) fn solve_metric(&self, mut x: MatMut<f64>) {
        let par = faer::get_global_parallelism();
        solve_lower_triangular_in_place(self.l.as_ref(), x.as_mut(), par);
        solve_upper_triangular_in_place(self.l.transpose(), x, par);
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
        let t = DfDirect::new(inputs[0].basis(), inputs[1].basis(), ctx.accuracy().integral_threshold());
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
        fine_builds: 0,
        derivatives: false,
        natm: 0,
        hermite_work: 0.0,
    }
}
