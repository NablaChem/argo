//! J from density fitting without K: no factor of the metric is applied to the integrals and no density is factorized, so
//! a density or a change of one of any sign costs two passes over (μν|P), kept in memory or computed again.

use faer::Mat;

use super::{DfDirect, EriWork};

/// J of a symmetric density: d_P = Σ (P|μν) D_μν, J_μν = Σ_P (μν|P) (V⁻¹ d)_P, over the
/// significant shell pairs.
pub fn coulomb(t: &DfDirect, d: &Mat<f64>) -> Mat<f64> {
    fitted_coulomb(t, &fit_densities(t, &[d])).remove(0)
}

/// Where the functions of every kept orbital shell pair start, one pair after the other.
fn pair_starts(t: &DfDirect) -> Vec<usize> {
    let sizes = t.orbital.pairs().iter().scan(0, |at, p| {
        *at += p.nfa * p.nfb;
        Some(*at)
    });
    std::iter::once(0).chain(sizes).collect()
}

/// V⁻¹ d (auxiliary functions × densities) of symmetric densities, in one pass over the integrals.
pub fn fit_densities(t: &DfDirect, ds: &[&Mat<f64>]) -> Mat<f64> {
    let start = pair_starts(t);
    // Every pair's functions one after the other, D doubled for pairs of different shells.
    let dps: Vec<Vec<f64>> = crate::par::map(ds.len(), |x| {
        let mut dp = Vec::with_capacity(start[start.len() - 1]);
        for p in t.orbital.pairs() {
            let f = if p.a == p.b { 1.0 } else { 2.0 };
            for i in 0..p.nfa {
                dp.extend((0..p.nfb).map(|j| f * ds[x][(p.start_a + i, p.start_b + j)]));
            }
        }
        dp
    });
    let parts = crate::par::map(t.ap.len(), |p| {
        let (mut w, mut block, mut out) = (EriWork::default(), Vec::new(), Vec::new());
        let ints = t.three_index(p, &mut w, &mut block, &mut out);
        let fp = t.nf(p);
        let mut dvs = vec![0.0; fp * ds.len()];
        for (dv, dp) in dvs.chunks_exact_mut(fp).zip(&dps) {
            let mut at = 0;
            for ib in t.kept(p) {
                for &x in &dp[start[ib]..start[ib + 1]] {
                    for (s, v) in dv.iter_mut().zip(&ints[at..at + fp]) {
                        *s = x.mul_add(*v, *s);
                    }
                    at += fp;
                }
            }
        }
        dvs
    });
    let mut c = Mat::zeros(t.naux, ds.len());
    for (p, dvs) in parts.iter().enumerate() {
        let fp = t.nf(p);
        for (x, dv) in dvs.chunks_exact(fp).enumerate() {
            c.col_as_slice_mut(x)[t.astart[p]..][..fp].copy_from_slice(dv);
        }
    }
    t.solve_metric(c.as_mut());
    c
}

/// Σ_P (μν|P) c_P for every column c, in one pass over the integrals.
pub fn fitted_coulomb(t: &DfDirect, c: &Mat<f64>) -> Vec<Mat<f64>> {
    let start = pair_starts(t);
    let (size, nd) = (start[start.len() - 1], c.ncols());
    let (jp, ..) = crate::par::accumulate(
        t.ap.len(),
        || (vec![0.0; size * nd], EriWork::default(), Vec::new(), Vec::new()),
        |(jp, w, block, out), p| {
            let ints = t.three_index(p, w, block, out);
            for (x, jp) in jp.chunks_exact_mut(size).enumerate() {
                let c = &c.col_as_slice(x)[t.astart[p]..][..t.nf(p)];
                let mut at = 0;
                for ib in t.kept(p) {
                    for j in &mut jp[start[ib]..start[ib + 1]] {
                        *j += c.iter().zip(&ints[at..]).map(|(c, v)| c * v).sum::<f64>();
                        at += c.len();
                    }
                }
            }
        },
        |a, b| crate::par::add_into(&mut a.0, &b.0),
    );
    let n = t.basis.nbf;
    let matrix = |jp: &[f64]| {
        let mut j = Mat::zeros(n, n);
        for (ib, p) in t.orbital.pairs().iter().enumerate() {
            for i in 0..p.nfa {
                for k in 0..p.nfb {
                    let v = jp[start[ib] + i * p.nfb + k];
                    j[(p.start_a + i, p.start_b + k)] = v;
                    j[(p.start_b + k, p.start_a + i)] = v;
                }
            }
        }
        j
    };
    crate::par::map(nd, |x| matrix(&jp[x * size..][..size]))
}
