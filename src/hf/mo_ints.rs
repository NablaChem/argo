//! Molecular-orbital two-electron integrals for the coupled-perturbed equations of RHF Hessians:
//! (pq|rj) for all orbitals p, r and occupied q, j, and (ab|kj) for virtual a, b and occupied k, j.
//! Every integral the response of a closed-shell density needs is one of these.
//!
//! Exact integrals: per bra shell pair, all (μν|λσ) over the ket functions, half-transformed with
//! two matrix products to (μν|rj); then per (r, j) the bra is transformed. Fitted integrals:
//! products of the three-index integrals over orbital pairs.

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatRef};

use super::excited::dense::Integrals;
use super::orbitals::Channel;

use crate::integrals::eri::{Pair, Work, quartet};
use crate::integrals::{Basis, Direct};

/// (pq|rj) as a matrix: row p·nocc + q, column r·nocc + j; (ab|kj): row a·nvir + b, column k·nocc + j
/// (a, b counted from the first virtual).
pub struct MoInts {
    pub w: Mat<f64>,
    pub v: Mat<f64>,
}

#[inline]
fn packed(i: usize, j: usize) -> usize {
    let (a, b) = (i.max(j), i.min(j));
    a * (a + 1) / 2 + b
}

/// Exact MO integrals for orbitals `c` (columns, occupied first).
pub fn exact(basis: &Basis, c: &Mat<f64>, nocc: usize) -> MoInts {
    let x = first_half(basis, &[(c.as_ref(), c.subcols(0, nocc))]);
    second_half(&x, c, nocc, basis.nbf, faer::get_global_parallelism())
}

/// The exact integrals of excited states, for the orbitals of every channel.
pub fn excitations(basis: &Basis, channels: &[Channel]) -> Integrals {
    let n = basis.nbf;
    let split = |&(c, no): &Channel<'_>| (c.subcols(no, c.ncols() - no).to_owned(), c.subcols(0, no).to_owned());
    let orbitals: Vec<(Mat<f64>, Mat<f64>)> = channels.iter().map(split).collect();
    let kets: Vec<_> =
        orbitals.iter().flat_map(|(cv, co)| [(cv.as_ref(), co.as_ref()), (co.as_ref(), co.as_ref())]).collect();
    let x = first_half(basis, &kets);
    // (p q|…) of a column of X.
    let bra = |col: usize, p: &Mat<f64>, q: &Mat<f64>| {
        let src = x.col_as_slice(col);
        let m = Mat::from_fn(n, n, |a, b| src[packed(a, b)]);
        let mut half = Mat::<f64>::zeros(n, q.ncols());
        matmul(half.as_mut(), Accum::Replace, &m, q, 1.0, faer::Par::Seq);
        let mut out = Mat::<f64>::zeros(p.ncols(), q.ncols());
        matmul(out.as_mut(), Accum::Replace, p.transpose(), &half, 1.0, faer::Par::Seq);
        out
    };
    // Columns r + n_r j of a block of X, which has them as r·n_o + j.
    let block = |start: usize, nr: usize, no: usize, p: &Mat<f64>, q: &Mat<f64>| {
        let cols = crate::par::map(nr * no, |rj| bra(start + (rj % nr) * no + rj / nr, p, q));
        let mut out = Mat::zeros(p.ncols() * q.ncols(), nr * no);
        for (k, m) in cols.iter().enumerate() {
            for (j, to) in out.col_as_slice_mut(k).chunks_exact_mut(p.ncols().max(1)).enumerate() {
                to.copy_from_slice(m.col_as_slice(j));
            }
        }
        out
    };
    let (mut coulomb, mut exchange, mut start) = (Vec::new(), Vec::new(), 0);
    for (t, (cv, co)) in orbitals.iter().enumerate() {
        let (nv, no) = (cv.ncols(), co.ncols());
        coulomb.extend(orbitals[..=t].iter().map(|(sv, so)| block(start, nv, no, sv, so)));
        exchange.push(block(start + nv * no, no, no, cv, cv));
        start += (nv + no) * no;
    }
    Integrals { coulomb, exchange }
}

/// First half: X[(μν)][r·n_j + j] = (μν|rj), the columns of all `kets` (orbitals r, orbitals j) one after the other.
fn first_half(basis: &Basis, kets: &[(MatRef<f64>, MatRef<f64>)]) -> Mat<f64> {
    let n = basis.nbf;
    let direct = Direct::new(basis);
    let pairs: Vec<&Pair> = (0..direct.pairs().len()).map(|i| direct.pair(i)).collect();
    let info = direct.pairs();
    let npack = n * (n + 1) / 2;
    let ncol = kets.iter().map(|(r, j)| r.ncols() * j.ncols()).sum();
    // A bra shell pair per item.
    let rows = crate::par::map(pairs.len(), |ib| {
        let p = &info[ib];
        let nf = p.nfa * p.nfb;
        let mut ints = Mat::<f64>::zeros(nf * n, n); // rows (f, λ), columns σ
        let (mut w, mut blk) = (Work::default(), Vec::new());
        for (ik, q) in info.iter().enumerate() {
            quartet(pairs[ib], pairs[ik], &mut w, &mut blk);
            for f in 0..nf {
                for k in 0..q.nfa {
                    for l in 0..q.nfb {
                        let x = blk[(f * q.nfa + k) * q.nfb + l];
                        let (lam, sig) = (q.start_a + k, q.start_b + l);
                        ints[(f * n + lam, sig)] = x;
                        ints[(f * n + sig, lam)] = x;
                    }
                }
            }
        }
        // (μν|λj) then (μν|rj).
        let halves: Vec<Mat<f64>> = kets
            .iter()
            .map(|(_, cj)| {
                let mut half = Mat::<f64>::zeros(nf * n, cj.ncols());
                matmul(half.as_mut(), Accum::Replace, &ints, cj, 1.0, faer::Par::Seq);
                half
            })
            .collect();
        let mut out = Vec::new();
        for f in 0..nf {
            let (i, j) = (f / p.nfb, f % p.nfb);
            let (mu, nu) = (p.start_a + i, p.start_b + j);
            if p.a == p.b && mu < nu {
                continue;
            }
            let mut row = Vec::with_capacity(ncol);
            for ((cr, cj), half) in kets.iter().zip(&halves) {
                let mut t = Mat::<f64>::zeros(cr.ncols(), cj.ncols());
                matmul(t.as_mut(), Accum::Replace, cr.transpose(), half.subrows(f * n, n), 1.0, faer::Par::Seq);
                row.extend((0..cr.ncols()).flat_map(|r| (0..cj.ncols()).map(move |j| (r, j))).map(|rj| t[rj]));
            }
            out.push((packed(mu, nu), row));
        }
        out
    });
    let mut x = Mat::<f64>::zeros(npack, ncol);
    for blockrows in rows {
        for (pk, row) in blockrows {
            for (col, v) in row.into_iter().enumerate() {
                x[(pk, col)] = v;
            }
        }
    }
    x
}

/// From X[(μν packed)][(r, j)] to the MO integrals.
fn second_half(x: &Mat<f64>, c: &Mat<f64>, nocc: usize, n: usize, _par: faer::Par) -> MoInts {
    let nmo = c.ncols();
    let nvir = nmo - nocc;
    let ncol = nmo * nocc;
    let co = c.subcols(0, nocc);
    let cv = c.subcols(nocc, nvir);
    let cols = crate::par::map(ncol, |col| {
        let r = col / nocc;
        let src = x.col_as_slice(col);
        let m = Mat::from_fn(n, n, |a, b| src[packed(a, b)]);
        let mut t = Mat::<f64>::zeros(n, nocc);
        matmul(t.as_mut(), Accum::Replace, &m, co, 1.0, faer::Par::Seq);
        let mut pq = Mat::<f64>::zeros(nmo, nocc);
        matmul(pq.as_mut(), Accum::Replace, c.transpose(), &t, 1.0, faer::Par::Seq);
        let wcol: Vec<f64> = (0..nmo).flat_map(|p| (0..nocc).map(move |q| (p, q))).map(|(p, q)| pq[(p, q)]).collect();
        let vcol = (r < nocc).then(|| {
            let mut tv = Mat::<f64>::zeros(n, nvir);
            matmul(tv.as_mut(), Accum::Replace, &m, cv, 1.0, faer::Par::Seq);
            let mut ab = Mat::<f64>::zeros(nvir, nvir);
            matmul(ab.as_mut(), Accum::Replace, cv.transpose(), &tv, 1.0, faer::Par::Seq);
            (0..nvir).flat_map(|a| (0..nvir).map(move |b| (a, b))).map(|(a, b)| ab[(a, b)]).collect::<Vec<f64>>()
        });
        (wcol, vcol)
    });
    let mut w = Mat::<f64>::zeros(ncol, ncol);
    let mut v = Mat::<f64>::zeros(nvir * nvir, nocc * nocc);
    for (col, (wcol, vcol)) in cols.into_iter().enumerate() {
        w.col_as_slice_mut(col).copy_from_slice(&wcol);
        if let Some(vc) = vcol {
            v.col_as_slice_mut(col).copy_from_slice(&vc);
        }
    }
    MoInts { w, v }
}
