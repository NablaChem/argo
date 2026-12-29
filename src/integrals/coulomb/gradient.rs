//! Derivatives of the repulsion of a density with itself, ½ (D|D), with the J engine: the potentials V of the density at the
//! Hermite functions, one order beyond those of J, take the derivatives of every pair of functions as those of charges
//! would (`centers.rs`). So of a primitive quartet there is again only R, and derivatives of integrals are never made.
//!
//! dE = Σ_ab D_ab d(ab| V, as (D|D) is quadratic, with V_p = Σ_q (−1)^|q| R_{p+q} D_q for |p| up to la + lb + 1.
//!
//! A quartet counts for as much as the density takes of it on both sides, so there are fewer of them than for J.

use super::*;
use faer::Mat;

/// Seconds relative to a build of J, by `gradient_times` in `ks/grad_tests.rs` (water/cc-pVQZ, benzene and anthracene/cc-pVTZ,
/// decane, icosane and Gly4/cc-pVDZ on 1 and 4 cores): within 25%.
const OF_A_BUILD: f64 = 1.75;

/// Wall time of [`Coulomb::gradient`], without the expansions.
pub fn gradient_time(hermite_work: f64, cores: usize) -> f64 {
    OF_A_BUILD * build_time(hermite_work, cores)
}

impl Coulomb {
    /// The derivatives (3·atom + direction) of ½ Σ D_μν (μν|λσ) D_λσ for a symmetric `d`, from quartets that add more than
    /// `threshold` to the energy.
    pub fn gradient(&self, d: &Mat<f64>, atoms: usize, threshold: f64) -> Vec<f64> {
        used(&[Paper::McMurchieDavidson1978, Paper::AhmadiAlmlof1995, Paper::WhiteHeadGordon1996]);
        let v = [self.raised_potentials(d, SCREEN * threshold)];
        self.contracted(&[d], &[0], &v, atoms).pop().expect("one density").concat()
    }

    /// The potentials of the density at Hermite functions of up to one order more than its own, laid out by
    /// [`Coulomb::starts`]`(1)`, from interactions of more than `cut`.
    fn raised_potentials(&self, d: &Mat<f64>, cut: f64) -> Vec<Lanes> {
        let (herm, dmax) = self.density(d);
        let weight = self.weights(&dmax);
        let largest: Vec<f64> = weight.iter().map(|w| w.iter().fold(0.0f64, |a, &b| a.max(b))).collect();
        let starts = self.starts(1);
        let mut tasks = Vec::new();
        for (ia, a) in self.classes.iter().enumerate() {
            for (ib, b) in self.classes[..=ia].iter().enumerate() {
                let Some(&top) = b.bound.first() else { continue };
                let top = top * largest[ia] * largest[ib];
                let n = a.bound.partition_point(|x| x * top >= cut);
                tasks.extend((0..n).step_by(TASK).map(|g| (ia, ib, g..(g + TASK).min(n))));
            }
        }
        crate::par::accumulate(
            tasks.len(),
            || (vec![[0.0; LANES]; *starts.last().unwrap()], Work::default()),
            |(v, w), i| {
                let (ia, ib, groups) = tasks[i].clone();
                for g in groups {
                    self.raised_task([ia, ib], g, [&weight[ia], &weight[ib]], largest[ib], cut, &herm, &starts, v, w);
                }
            },
            |a, b| crate::par::add_into(a.0.as_flattened_mut(), b.0.as_flattened()),
        )
        .0
    }

    /// Group `g` of class `ia` with class `ib`, as in [`Coulomb::task`].
    #[allow(clippy::too_many_arguments)]
    fn raised_task(
        &self,
        [ia, ib]: [usize; 2],
        g: usize,
        weight: [&[f64]; 2],
        largest: f64,
        cut: f64,
        d: &[Lanes],
        starts: &[usize],
        v: &mut [Lanes],
        w: &mut Work,
    ) {
        let (a, b) = (&self.classes[ia], &self.classes[ib]);
        let (na, nb) = (a.functions(), b.functions());
        let (more_a, more_b) = (ncum(a.l + 2), ncum(b.l + 2));
        let rec = recurrence(a.l + b.l + 1);
        // R_{p+q}, for the potential of the kets at the bra and for that of the bra at the kets.
        let (at_bra, at_kets) = (sums(a.l + 1, b.l), sums(a.l, b.l + 1));
        let of_bra = a.bound[g] * weight[0][g];
        let last = if ia == ib { g + 1 } else { b.p.len() };
        let last = b.bound[..last].partition_point(|x| x * of_bra * largest >= cut);
        for lane in (0..LANES).filter(|l| a.of[g][*l] != u32::MAX) {
            let bra = Bra { x: std::array::from_fn(|k| a.center[k][g][lane]), p: a.p[g][lane] };
            let own = &d[a.start + g * na..][..na];
            w.double.begin(own, lane, more_a);
            w.single.begin(own, lane, more_a);
            for h in 0..last {
                let size = of_bra * b.bound[h] * weight[1][h];
                if size < cut {
                    continue;
                }
                let ket = Ket { x: [&b.center[0][h], &b.center[1][h], &b.center[2][h]], p: &b.p[h] };
                let dq = &d[b.start + h * nb..][..nb];
                let back = (ia != ib || h != g).then(|| &mut v[starts[ib] + h * more_b..][..more_b]);
                if size < SINGLE * cut {
                    w.single.interact(rec, &bra, &ket);
                    w.single.raise(at_bra, dq, at_kets, back);
                } else {
                    w.double.interact(rec, &bra, &ket);
                    w.double.raise(at_bra, dq, at_kets, back);
                }
            }
            for (t, o) in v[starts[ia] + g * more_a..][..more_a].iter_mut().enumerate() {
                o[lane] += w.double.sum(t) + w.single.sum(t);
            }
        }
    }
}

impl<T: Real> Part<T> {
    /// A bra of density `d` in lane `lane`, with `n` potentials.
    fn begin(&mut self, d: &[Lanes], lane: usize, n: usize) {
        self.d.clear();
        self.d.extend(d.iter().map(|x| V::splat(T::of(x[lane]))));
        self.v.clear();
        self.v.resize(n, V::default());
        self.total.clear();
        self.total.resize(n, [0.0; LANES]);
    }

    /// Adds the potentials of the kets `dq` of [`Part::interact`] to those of the bra and, with `back`, the other way round.
    #[inline(never)]
    fn raise(&mut self, at_bra: &[u32], dq: &[Lanes], at_kets: &[u32], back: Option<&mut [Lanes]>) {
        let sign = |q: usize| V::splat(T::of(if odd(q) { -1.0 } else { 1.0 }));
        let r = &self.r;
        for (q, (sums, dq)) in at_bra.chunks_exact(self.v.len()).zip(dq).enumerate() {
            let dq = V::of(dq) * sign(q);
            for (&e, vp) in sums.iter().zip(&mut self.v) {
                *vp = r[e as usize].fma(dq, *vp);
            }
        }
        for (v, o) in self.v.iter_mut().zip(&mut self.total) {
            v.add_to(o);
            *v = V::default();
        }
        let Some(back) = back else { return };
        for (q, (sums, out)) in at_kets.chunks_exact(self.d.len()).zip(back).enumerate() {
            let mut vq = V::default();
            for (&e, dp) in sums.iter().zip(&self.d) {
                vq = r[e as usize].fma(*dp, vq);
            }
            (vq * sign(q)).add_to(out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hf::derivs::eri_gradient;

    /// The derivatives are those of the quartets: general contractions, Cartesian functions, g functions; and the forces add
    /// up to zero.
    #[test]
    fn the_gradient_equals_that_of_the_quartets() {
        let water = "O 0 0.1 0.1173\nH 0 0.7572 -0.4692\nH 0.2 -0.7572 -0.4692\n";
        rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap().install(|| {
            for name in ["sto-3g", "6-31g*:cart", "cc-pvdz", "def2-tzvp", "cc-pvqz"] {
                let mol = crate::input::request_of(&format!("hf/{name}"), "0 1", water).molecule;
                let basis = Basis::new(&mol, name).unwrap();
                let d = super::super::tests::matrix(basis.nbf);
                let expected = eri_gradient(&basis, &d, None, 0.0, 3, 1e-13);
                for (threshold, limit) in [(1e-13, 1e-10), (1e-10, 1e-8)] {
                    let g = Coulomb::new(&basis).gradient(&d, 3, threshold);
                    let worst = g.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                    let net = (0..3).map(|k| (g[k] + g[3 + k] + g[6 + k]).abs()).fold(0.0, f64::max);
                    println!("RESULT {name} {threshold:.0e}: off by {worst:.1e}, net {net:.1e}");
                    assert!(worst < limit && net < limit, "{name}: {worst:e}, net {net:e}");
                }
            }
        });
    }
}
