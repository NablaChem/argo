//! `ints.eri.s8.hgp`: all unique two-electron integrals (μν|λσ), 8-fold packed.
//!
//! Every unique shell quartet once, by the Head-Gordon–Pople scheme of [`super::eri`].

use super::basis::Basis;
use super::eri::{Pair, Work, quartet};
use crate::planner::{Edge, Eri, EriLayout, EriShape, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

/// Seconds per (pair work)² / 2, single core.
const SECONDS_PER_PAIR_WORK2: f64 = 2.6e-9;

pub struct EriS8;

impl Edge for EriS8 {
    fn id(&self) -> &'static str {
        "ints.eri.s8.hgp"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Basis]
    }

    fn output(&self) -> Kind {
        Kind::Eri
    }

    fn estimate(&self, inputs: &[&Shape], _: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [Shape::Basis { nbf, pair_work, screened_pair_work, .. }] = inputs else { return None };
        let np = nbf * (nbf + 1) / 2;
        let values = np * (np + 1) / 2;
        let cost = Estimate {
            time_s: SECONDS_PER_PAIR_WORK2 * pair_work * pair_work / 2.0,
            memory_bytes: (values * 8) as u64,
        };
        Some((
            cost,
            Shape::Eri(EriShape {
                nbf: *nbf,
                layout: EriLayout::S8Packed,
                values,
                screened_pair_work: *screened_pair_work,
                cached_fraction: 1.0,
            }),
        ))
    }

    fn run(&self, inputs: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
        Ok(Value::Eri(Eri::S8Packed(eri_s8(inputs[0].basis()))))
    }
}

#[inline]
fn pair(i: usize, j: usize) -> usize {
    if i >= j { i * (i + 1) / 2 + j } else { j * (j + 1) / 2 + i }
}

fn shell_pairs(basis: &Basis) -> Vec<Pair> {
    let ns = basis.shells.len();
    (0..ns).flat_map(|a| (0..=a).map(move |b| (a, b))).map(|(a, b)| Pair::new(basis, a, b)).collect()
}

/// All unique integrals, packed as eri[pair(pair(i,j), pair(k,l))].
pub fn eri_s8(basis: &Basis) -> Vec<f64> {
    let n = basis.nbf;
    let np = n * (n + 1) / 2;
    let mut eri = vec![0.0; np * (np + 1) / 2];
    let pairs = shell_pairs(basis);
    let mut work = Work::default();
    let mut block = Vec::new();
    for (ib, bra) in pairs.iter().enumerate() {
        if bra.is_empty() {
            continue;
        }
        for ket in &pairs[..=ib] {
            if ket.is_empty() {
                continue;
            }
            quartet(bra, ket, &mut work, &mut block);
            let s = [bra.a, bra.b, ket.a, ket.b].map(|x| basis.shells[x].start);
            let (fa, fb) = bra.nfunc();
            let (fc, fd) = ket.nfunc();
            for i in 0..fa {
                for j in 0..fb {
                    let ij = pair(s[0] + i, s[1] + j);
                    for k in 0..fc {
                        for l in 0..fd {
                            let kl = pair(s[2] + k, s[3] + l);
                            eri[pair(ij, kl)] = block[((i * fb + j) * fc + k) * fd + l];
                        }
                    }
                }
            }
        }
    }
    eri
}
