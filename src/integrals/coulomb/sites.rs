//! Potentials of densities at sites, and what charges at the sites do to the basis functions: with φ(r) the potential of
//! a unit charge at a site C, a point or a Gaussian of exponent ζ², all are made of
//!
//! (μν|φ) = Σ_p E^μν_p k 2^{1/2} π^{−1/4} √(α/p) R_p(α, P − C), α = p ζ²/(p + ζ²) (p for a point).
//!
//! Sums over densities or charges are taken in Hermite functions, before or after the integrals, so that a site costs one
//! recurrence for every pair of primitives and nothing is stored. [`Coulomb::site_integrals`] are the (μν|φ) themselves.

use faer::{Mat, MatRef};

use super::*;

/// Where charges are.
#[derive(Clone, Copy)]
pub struct Sites<'a> {
    pub at: &'a [[f64; 3]],
    /// √ of the exponents of the charges, each (ζ²/π)^{3/2} exp(−ζ² r²); points if `None`.
    pub zeta: Option<&'a [f64]>,
}

/// √2 π^{−1/4}: [p|C] = 2π/p R_p(p, P − C), and the pairs' k has √2 π^{5/4}/p.
pub(super) fn factor() -> f64 {
    std::f64::consts::SQRT_2 * std::f64::consts::PI.powf(-0.25)
}

/// Primitive pairs at a time in [`Coulomb::of_charges`].
const PAIRS: usize = 16;

impl Sites<'_> {
    pub fn len(&self) -> usize {
        self.at.len()
    }

    pub fn is_empty(&self) -> bool {
        self.at.is_empty()
    }

    /// α and √(α/p) for site `i`.
    #[inline(always)]
    pub(super) fn exponent(&self, i: usize, p: V<f64>) -> (V<f64>, V<f64>) {
        match self.zeta {
            None => (p, V::splat(1.0)),
            Some(zeta) => smeared(V::splat(zeta[i] * zeta[i]), p),
        }
    }
}

#[inline(always)]
fn smeared(z2: V<f64>, p: V<f64>) -> (V<f64>, V<f64>) {
    let share = V::from_fn(|l| z2.0[l] / (p.0[l] + z2.0[l]));
    (p * share, V::from_fn(|l| share.0[l].sqrt()))
}

/// The function pairs that have integrals: all those of significant pairs of shells a ≥ b.
pub struct FunctionPairs {
    /// Of every shell pair its functions, and its first row.
    shells: Vec<(PairInfo, usize)>,
    nbf: usize,
    pub len: usize,
}

impl FunctionPairs {
    /// What multiplies the integrals of every pair in the trace with a matrix, of which only the symmetric part counts.
    pub fn pack(&self, d: &Mat<f64>) -> Vec<f64> {
        let mut out = vec![0.0; self.len];
        for (s, row) in &self.shells {
            for a in 0..s.nfa {
                for b in 0..s.nfb {
                    let (i, j) = (s.start_a + a, s.start_b + b);
                    let x = if s.a == s.b { d[(i, j)] } else { d[(i, j)] + d[(j, i)] };
                    out[row + a * s.nfb + b] = x;
                }
            }
        }
        out
    }

    /// The symmetric matrix with these elements.
    pub fn unpack(&self, x: &[f64]) -> Mat<f64> {
        let mut out = Mat::zeros(self.nbf, self.nbf);
        for (s, row) in &self.shells {
            for a in 0..s.nfa {
                for b in 0..s.nfb {
                    let (i, j) = (s.start_a + a, s.start_b + b);
                    let x = x[row + a * s.nfb + b];
                    out[(i, j)] = x;
                    out[(j, i)] = x;
                }
            }
        }
        out
    }
}

impl Coulomb {
    /// ∫ ρ(r') φ(r') at every site for each density of `d` (symmetric matrices), or with `N` = 3 its derivatives with
    /// respect to the site, with `N` = 6 its second ones (xx, xy, xz, yy, yz, zz). What is left out stays below about
    /// `threshold`.
    pub fn at_sites<const N: usize>(&self, d: &[&Mat<f64>], sites: Sites, threshold: f64) -> Vec<Vec<[f64; N]>> {
        used(&[Paper::McMurchieDavidson1978]);
        const { assert!(N == 1 || N == 3 || N == 6) };
        let order = [0, 1, 1, 2][N / 2];
        let factor = if N == 3 { -factor() } else { factor() };
        let herm: Vec<Vec<Lanes>> = (d.iter())
            .map(|d| {
                let mut herm = self.density(d).0;
                herm.as_flattened_mut().iter_mut().for_each(|h| *h *= factor);
                herm
            })
            .collect();
        let level = &tables().level;
        // Per class: its groups with the largest value they can add, those that matter.
        let groups: usize = self.classes.iter().map(|c| c.p.len()).sum();
        let cut = threshold / groups.max(1) as f64;
        let matter: Vec<Vec<usize>> = (self.classes.iter())
            .map(|c| {
                let nh = c.functions();
                let largest = |herm: &Vec<Lanes>, g: usize| {
                    // |R_t| is at most about (2p)^{|t|/2}, whatever the site.
                    let of = |i: usize| -> f64 {
                        let root = (2.0 * c.p[g][i]).sqrt();
                        let h = &herm[c.start + g * nh..][..nh];
                        h.iter().enumerate().map(|(t, h)| h[i].abs() * root.powi(level[t] as i32 + order)).sum()
                    };
                    (0..LANES).map(of).sum::<f64>()
                };
                (0..c.p.len()).filter(|&g| herm.iter().any(|h| largest(h, g) > cut)).collect()
            })
            .collect();
        let components: [usize; N] = std::array::from_fn(|k| {
            const SECOND: [[usize; 3]; 6] = [[2, 0, 0], [1, 1, 0], [1, 0, 1], [0, 2, 0], [0, 1, 1], [0, 0, 2]];
            const FIRST: [[usize; 3]; 3] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
            match N {
                1 => 0,
                3 => index(FIRST[k]),
                _ => index(SECOND[k]),
            }
        });
        // Places of R_{t + component}, per class.
        let places: Vec<Vec<[usize; N]>> = (self.classes.iter())
            .map(|c| {
                let r = recurrence(c.l + order as usize);
                let comp = &tables().comp;
                let sum =
                    |t: usize, k: usize| index(std::array::from_fn(|x| (comp[t][x] + comp[components[k]][x]) as usize));
                (0..c.functions()).map(|t| std::array::from_fn(|k| r.at[sum(t, k)])).collect()
            })
            .collect();
        let of_site = crate::par::map(sites.len(), |i| {
            let mut totals = vec![[V::<f64>::default(); N]; d.len()];
            let mut r: Vec<V<f64>> = Vec::new();
            for ((c, matter), places) in self.classes.iter().zip(&matter).zip(&places) {
                let rec = recurrence(c.l + order as usize);
                r.resize(r.len().max(rec.size), V::default());
                let nh = c.functions();
                for &g in matter {
                    let x: [V<f64>; 3] = std::array::from_fn(|k| V::from_fn(|l| c.center[k][g][l] - sites.at[i][k]));
                    let (alpha, scale) = sites.exponent(i, V::of(&c.p[g]));
                    hermite(rec, alpha, scale, &x, &mut r);
                    for (total, herm) in totals.iter_mut().zip(&herm) {
                        for (h, at) in herm[c.start + g * nh..][..nh].iter().zip(places) {
                            let h = V::of(h);
                            for (total, &at) in total.iter_mut().zip(at) {
                                *total = h.fma(r[at], *total);
                            }
                        }
                    }
                }
            }
            totals.into_iter().map(|t| t.map(|t| t.0.iter().sum())).collect::<Vec<[f64; N]>>()
        });
        (0..d.len()).map(|k| of_site.iter().map(|s| s[k]).collect()).collect()
    }

    /// Σ_s q_s (μν|φ_s) for the charges in every column of `q`. What is left out stays below about `threshold`.
    pub fn of_charges(&self, q: MatRef<f64>, sites: Sites, threshold: f64) -> Vec<Mat<f64>> {
        self.potentials_of_charges(q, sites, threshold, 0).iter().map(|v| self.matrix(v)).collect()
    }

    /// Σ_s q_s (μ (r − O)_k ν|φ_s), k = x, y, z, for one set of charges `q` and O = `origin`. What is left out stays below about
    /// `threshold`.
    ///
    /// (r − O)_k Λ_t = Λ_{t+1_k}/2p + (P − O)_k Λ_t + t_k Λ_{t−1_k} takes the potentials at Hermite functions of one order more
    /// to those with the position, for every pair of primitives.
    pub fn moments_of_charges(&self, q: &[f64], sites: Sites, threshold: f64, origin: [f64; 3]) -> [Mat<f64>; 3] {
        let v = self.potentials_of_charges(MatRef::from_column_major_slice(q, q.len(), 1), sites, threshold, 1);
        let (v, starts) = (&v[0], self.starts(1));
        let t = tables();
        std::array::from_fn(|k| {
            let mut out = vec![[0.0; LANES]; self.size];
            for (c, from) in self.classes.iter().zip(&starts) {
                let (nh, more) = (c.functions(), ncum(c.l + 2));
                for g in 0..c.p.len() {
                    let v = &v[from + g * more..][..more];
                    let to = &mut out[c.start + g * nh..][..nh];
                    for (i, to) in to.iter_mut().enumerate() {
                        let (up, count) = (&v[t.plus[i][k] as usize], t.comp[i][k]);
                        for l in 0..LANES {
                            to[l] = up[l] / (2.0 * c.p[g][l]) + (c.center[k][g][l] - origin[k]) * v[i][l];
                        }
                        if count > 0 {
                            let down = &v[t.minus[i][k] as usize];
                            (0..LANES).for_each(|l| to[l] += f64::from(count) * down[l]);
                        }
                    }
                }
            }
            self.matrix(&out)
        })
    }

    /// Where the Hermite functions of every class start if there are those of `more` orders more, and after the last one.
    pub(super) fn starts(&self, more: usize) -> Vec<usize> {
        let mut starts = vec![0];
        for c in &self.classes {
            starts.push(starts.last().unwrap() + c.p.len() * ncum(c.l + more + 1));
        }
        starts
    }

    /// The potential of the charges in every column of `q` at the Hermite functions of the primitive pairs, up to `more`
    /// orders beyond those of the density: [class][group][function][lane].
    pub(super) fn potentials_of_charges(
        &self,
        q: MatRef<f64>,
        sites: Sites,
        threshold: f64,
        more: usize,
    ) -> Vec<Vec<Lanes>> {
        used(&[Paper::McMurchieDavidson1978]);
        assert_eq!(q.nrows(), sites.len());
        let nq = q.ncols();
        let starts = self.starts(more);
        // |(μν|φ)| ≤ √(μν|μν) √(φ|φ), and (φ|φ) = ζ √(2/π); a point has no such bound: then for all as if ζ² = 100.
        let own = |s: usize| (sites.zeta.map_or(10.0, |z| z[s]) * std::f64::consts::FRAC_2_PI.sqrt()).sqrt();
        let most = (0..nq).map(|k| (0..q.nrows()).map(|s| q[(s, k)].abs() * own(s)).sum::<f64>()).fold(0.0, f64::max);
        let tasks: Vec<(usize, usize, usize)> = (self.classes.iter().enumerate())
            .flat_map(|(ic, c)| {
                let n = c.bound.partition_point(|b| b * most > SCREEN * threshold);
                (0..n).step_by(PAIRS / LANES).map(move |g| (ic, g, (g + PAIRS / LANES).min(n)))
            })
            .collect();
        let charges: Vec<f64> = (0..sites.len()).flat_map(|s| (0..nq).map(move |k| q[(s, k)] * factor())).collect();
        let parts = crate::par::map(tasks.len(), |i| {
            let (ic, from, to) = tasks[i];
            let c = &self.classes[ic];
            let (rec, nh) = (recurrence(c.l + more), ncum(c.l + more + 1));
            let mut r = vec![V::<f64>::default(); rec.size];
            // [group][charges][Hermite function].
            let mut out = vec![V::<f64>::default(); (to - from) * nq * nh];
            for (g, out) in (from..to).zip(out.chunks_exact_mut(nq * nh)) {
                let center: [V<f64>; 3] = std::array::from_fn(|k| V::of(&c.center[k][g]));
                let p = V::of(&c.p[g]);
                for (s, q) in charges.chunks_exact(nq).enumerate() {
                    let x: [V<f64>; 3] = std::array::from_fn(|k| center[k] - V::splat(sites.at[s][k]));
                    let (alpha, scale) = sites.exponent(s, p);
                    hermite(rec, alpha, scale, &x, &mut r);
                    for (out, &q) in out.chunks_exact_mut(nh).zip(q) {
                        let q = V::splat(q);
                        for (o, &at) in out.iter_mut().zip(&rec.at) {
                            *o = q.fma(r[at], *o);
                        }
                    }
                }
            }
            out
        });
        let mut v = vec![vec![[0.0; LANES]; starts[self.classes.len()]]; nq];
        for (&(ic, from, to), part) in tasks.iter().zip(&parts) {
            let nh = ncum(self.classes[ic].l + more + 1);
            for (g, part) in (from..to).zip(part.chunks_exact(nq * nh)) {
                for (v, part) in v.iter_mut().zip(part.chunks_exact(nh)) {
                    for (v, part) in v[starts[ic] + g * nh..].iter_mut().zip(part) {
                        *v = part.0;
                    }
                }
            }
        }
        v
    }

    /// The rows of [`Coulomb::site_integrals`].
    pub fn function_pairs(&self) -> FunctionPairs {
        let mut len = 0;
        let shells = (self.pairs.iter())
            .filter(|e| !e.prims.is_empty())
            .map(|e| {
                len += e.info.nfa * e.info.nfb;
                (e.info, len - e.info.nfa * e.info.nfb)
            })
            .collect();
        FunctionPairs { shells, nbf: self.nbf, len }
    }

    /// (μν|φ_s) of the function pairs (rows, [`Coulomb::function_pairs`]) with every site (columns).
    pub fn site_integrals(&self, sites: Sites) -> Mat<f64> {
        used(&[Paper::McMurchieDavidson1978]);
        let rows = self.function_pairs().len;
        let mut out = Mat::zeros(rows, sites.len());
        let columns = crate::par::DisjointMat::new(&mut out);
        crate::par::for_each_with(
            sites.len().div_ceil(LANES),
            || (vec![V::<f64>::default(); rows], Vec::new(), [Vec::new(), Vec::new()]),
            |(values, r, scratch), g| {
                let of = |l: usize| (g * LANES + l).min(sites.len() - 1);
                let at: [V<f64>; 3] = std::array::from_fn(|k| V::from_fn(|l| sites.at[of(l)][k]));
                let z2 = sites.zeta.map(|z| V::from_fn(|l| z[of(l)] * z[of(l)]));
                let mut row = 0;
                for e in self.pairs.iter().filter(|e| !e.prims.is_empty()) {
                    let n = e.info.nfa * e.info.nfb;
                    self.pair_at(e, &at, z2, r, scratch, &mut values[row..row + n]);
                    row += n;
                }
                for l in 0..LANES.min(sites.len() - g * LANES) {
                    // Every group writes its own columns.
                    let column = unsafe { columns.col(g * LANES + l) };
                    for (o, v) in column.iter_mut().zip(values.iter()) {
                        *o = v.0[l];
                    }
                }
            },
        );
        out
    }

    /// (μν|φ) of one shell pair at a group of sites.
    fn pair_at(
        &self,
        e: &Expansion,
        at: &[V<f64>; 3],
        z2: Option<V<f64>>,
        r: &mut Vec<V<f64>>,
        [one, c]: &mut [Vec<V<f64>>; 2],
        out: &mut [V<f64>],
    ) {
        let rec = recurrence(e.l[0] + e.l[1]);
        r.resize(r.len().max(rec.size), V::default());
        let (na, nb) = (ncart(e.l[0]), ncart(e.l[1]));
        let (fa, fb) = (e.info.nfa / e.nctr[0], e.info.nfb / e.nctr[1]);
        c.clear();
        c.resize(e.nctr[0] * e.nctr[1] * na * nb, V::default());
        for prim in &e.prims {
            let class = &self.classes[prim.class];
            let (g, l) = (prim.slot / LANES, prim.slot % LANES);
            let p = V::splat(class.p[g][l]);
            let x: [V<f64>; 3] = std::array::from_fn(|k| V::splat(class.center[k][g][l]) - at[k]);
            let (alpha, scale) = z2.map_or((p, V::splat(1.0)), |z2| smeared(z2, p));
            hermite(rec, alpha, scale * V::splat(prim.k * factor()), &x, r);
            one.clear();
            one.resize(na * nb, V::default());
            e.each(prim, |a, b, t, x| one[a * nb + b] = V::splat(x).fma(r[rec.at[t]], one[a * nb + b]));
            for &(cc, x) in &prim.coefs {
                for (o, y) in c[cc as usize * na * nb..].iter_mut().zip(one.iter()) {
                    *o = V::splat(x).fma(*y, *o);
                }
            }
        }
        out.fill(V::default());
        let (ra, rb) = (e.rows(0), e.rows(1));
        for (cc, c) in c.chunks_exact(na * nb).enumerate() {
            let (a0, b0) = (cc / e.nctr[1] * fa, cc % e.nctr[1] * fb);
            for &(ma, x, u) in &ra {
                for &(mb, y, w) in &rb {
                    let o = &mut out[(a0 + ma) * e.info.nfb + b0 + mb];
                    *o = V::splat(u * w).fma(c[x * nb + y], *o);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WATER: &str = "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n";

    fn density(n: usize, phase: f64) -> Mat<f64> {
        let x = |i: usize, j: usize| ((i * 7 + j * 13) as f64 * 0.37 + phase).sin();
        Mat::from_fn(n, n, |i, j| x(i, j) + x(j, i))
    }

    /// Integrals with charges, Gaussians and points: the potentials of densities and the matrices of charges are their
    /// contractions. (Those with Gaussians are compared with a reference in `src/solvent/field.rs`.)
    #[test]
    fn potentials_and_matrices_are_contractions_of_the_integrals() {
        for name in ["6-31g*:cart", "cc-pvtz"] {
            let mol = crate::input::request_of(&format!("hf/{name}"), "0 1", WATER).molecule;
            let basis = Basis::new(&mol, name).unwrap();
            let n = basis.nbf;
            let coulomb = Coulomb::new(&basis);
            let at: Vec<[f64; 3]> =
                (0..11).map(|i| [0.3 * i as f64 - 1.0, 2.5 - 0.4 * i as f64, (i as f64).sin() * 3.0]).collect();
            let zeta: Vec<f64> = (0..11).map(|i| 0.4 + 0.7 * i as f64).collect();
            let d = [density(n, 0.0), density(n, 1.0)];
            let q = Mat::from_fn(at.len(), 3, |s, k| (s as f64 * 1.3 + k as f64).cos());
            let pairs = coulomb.function_pairs();
            for zeta in [None, Some(&zeta[..])] {
                let sites = Sites { at: &at, zeta };
                let b = coulomb.site_integrals(sites);
                let v = coulomb.at_sites::<1>(&[&d[0], &d[1]], sites, 0.0);
                for (d, v) in d.iter().zip(&v) {
                    let packed = pairs.pack(d);
                    for (s, v) in v.iter().enumerate() {
                        let expected: f64 = packed.iter().zip(b.col_as_slice(s)).map(|(d, b)| d * b).sum();
                        assert!((v[0] - expected).abs() < 1e-11, "{name} site {s}: {} {expected}", v[0]);
                    }
                }
                for (k, m) in coulomb.of_charges(q.as_ref(), sites, 0.0).iter().enumerate() {
                    let sum = &b * q.col(k);
                    let expected = pairs.unpack(sum.try_as_col_major().unwrap().as_slice());
                    assert!((m - &expected).norm_max() < 1e-11, "{name} charges {k}");
                }
            }
            // Those of narrow Gaussians are those of points.
            let narrow = coulomb.at_sites::<1>(&[&d[0]], Sites { at: &at, zeta: Some(&[1e6; 11]) }, 0.0);
            let points = coulomb.at_points::<1>(&d[0], &at, 0.0);
            let worst = narrow[0].iter().zip(&points).map(|(a, b)| (a[0] - b[0]).abs()).fold(0.0, f64::max);
            assert!(worst < 1e-7, "{name}: {worst:e}");
        }
    }

    /// Derivatives with respect to the site are differences.
    #[test]
    fn derivatives_with_respect_to_sites_are_differences() {
        let mol = crate::input::request_of("hf/def2-tzvp", "0 1", WATER).molecule;
        let basis = Basis::new(&mol, "def2-tzvp").unwrap();
        let d = density(basis.nbf, 0.3);
        let coulomb = Coulomb::new(&basis);
        let (p, h) = ([0.4, 1.1, -0.7], 1e-4);
        let zeta = [1.7];
        let moved = |k: usize, by: f64| {
            let mut q = p;
            q[k] += by;
            q
        };
        for zeta in [None, Some(&zeta[..])] {
            let v = |p: [f64; 3]| coulomb.at_sites::<1>(&[&d], Sites { at: &[p], zeta }, 0.0)[0][0][0];
            let g = |p: [f64; 3]| coulomb.at_sites::<3>(&[&d], Sites { at: &[p], zeta }, 0.0)[0][0];
            let second = coulomb.at_sites::<6>(&[&d], Sites { at: &[p], zeta }, 0.0)[0][0];
            let of = |i: usize, j: usize| second[[[0, 1, 2], [1, 3, 4], [2, 4, 5]][i][j]];
            for i in 0..3 {
                let first = (v(moved(i, h)) - v(moved(i, -h))) / (2.0 * h);
                assert!((first - g(p)[i]).abs() < 1e-5, "{i}: {first} {}", g(p)[i]);
                for j in 0..3 {
                    let change = (g(moved(i, h))[j] - g(moved(i, -h))[j]) / (2.0 * h);
                    assert!((change - of(i, j)).abs() < 1e-4, "{i}{j}: {change} {}", of(i, j));
                }
            }
        }
    }
}
