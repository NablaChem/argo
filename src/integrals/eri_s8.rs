//! `ints.eri.s8.hgp`: all unique two-electron integrals (μν|λσ), 8-fold packed.
//!
//! Every unique shell quartet once, by the Head-Gordon–Pople scheme of [`super::eri`].

use super::basis::Basis;
use super::eri::{Pair, Work, quartet};
use crate::par::wall_time;
use crate::planner::{Edge, Eri, EriLayout, EriShape, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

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

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [Shape::Basis { nbf, screened_pair_work, .. }] = inputs else { return None };
        let np = nbf * (nbf + 1) / 2;
        let values = np * (np + 1) / 2;
        let cost = Estimate {
            disk_bytes: 0,
            time_s: wall_time(
                super::SECONDS_PER_WORK2 * screened_pair_work * screened_pair_work / 2.0,
                ctx.cores(),
                EFFICIENCY,
            ),
            memory_bytes: (values * 8) as u64,
        };
        Some((
            cost,
            Shape::Eri(EriShape {
                nbf: *nbf,
                layout: EriLayout::S8Packed,
                values,
                aux: 0,
                screened_pair_work: *screened_pair_work,
                cached_fraction: 1.0,
                disk_values: 0,
                aux_work: 0.0,
                points: [0; 2],
                fine_builds: 0,
                derivatives: false,
                natm: 0,
                hermite_work: 0.0,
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

/// Share of every further core the integral loop puts to use: measured on 6 and
/// 10 threads of a Ryzen 5 3600.
const EFFICIENCY: f64 = 0.74;

/// All unique integrals, packed as eri[pair(pair(i,j), pair(k,l))].
pub fn eri_s8(basis: &Basis) -> Vec<f64> {
    let n = basis.nbf;
    let np = n * (n + 1) / 2;
    let mut eri = vec![0.0; np * (np + 1) / 2];
    let pairs = shell_pairs(basis);
    let out = crate::par::Disjoint::new(&mut eri);
    // One bra pair per item, the most expensive (most ket pairs) first. A bra pair's functions
    // own the rows ij of the packed array: no other item writes them.
    crate::par::for_each_with(
        pairs.len(),
        || (Work::default(), Vec::new()),
        |(work, block), x| {
            let ib = pairs.len() - 1 - x;
            let bra = &pairs[ib];
            if bra.is_empty() {
                return;
            }
            for ket in &pairs[..=ib] {
                if ket.is_empty() {
                    continue;
                }
                quartet(bra, ket, work, block);
                let s = [bra.a, bra.b, ket.a, ket.b].map(|x| basis.shells[x].start);
                let (fa, fb) = bra.nfunc();
                let (fc, fd) = ket.nfunc();
                for i in 0..fa {
                    for j in 0..fb {
                        let ij = pair(s[0] + i, s[1] + j);
                        for k in 0..fc {
                            for l in 0..fd {
                                let kl = pair(s[2] + k, s[3] + l);
                                unsafe { out.write(pair(ij, kl), block[((i * fb + j) * fc + k) * fd + l]) };
                            }
                        }
                    }
                }
            }
        },
    );
    eri
}
