//! Derivatives of the interaction of densities with charges at sites, with respect to the centres of the basis functions.
//!
//! The Hermite expansion Ω_ab = Σ_t E_t Λ_t(P) of a primitive pair moves in two ways. If a and b move together, Λ_t
//! becomes Λ_{t+1}: ∂_A + ∂_B. If only a does, Ω_ab becomes 2α Ω_(a+1)b − a Ω_(a−1)b, whose expansions are those of functions
//! of other angular momentum: ∂_A. Both meet the charges' potentials at Hermite functions of one order more
//! ([`Coulomb::of_charges`] has those of the integrals themselves), so that every site costs one recurrence for every pair
//! of primitives, as for the potentials, and no derivatives of integrals are ever made.
//!
//! The same for the second derivatives, one order higher, and for the first ones with the density or the charges left open:
//! the potential's change at every site ([`Coulomb::moved_centers`]), and the matrix of charges with one function of every
//! pair differentiated ([`Coulomb::center_matrices`]).

use super::sites::{Sites, factor};
use super::*;
use faer::{Mat, MatRef};

/// Per axis and number of derivatives with respect to A: E^{ij}_t for i up to la.
struct Moving {
    l: [usize; 2],
    nt: usize,
    e: [Vec<Vec<f64>>; 3],
}

/// Second derivatives, xx, xy, xz, yy, yz and zz: how often along each axis.
const TWICE: [[usize; 3]; 6] = [[2, 0, 0], [1, 1, 0], [1, 0, 1], [0, 2, 0], [0, 1, 1], [0, 0, 2]];

/// Where in [`TWICE`] the derivative along `k` and `l` is.
const PAIR: [[usize; 3]; 3] = [[0, 1, 2], [1, 3, 4], [2, 4, 5]];

fn once(k: usize) -> [usize; 3] {
    std::array::from_fn(|x| usize::from(x == k))
}

/// The Hermite function t with `way` more derivatives.
fn raised(t: usize, way: [usize; 3]) -> usize {
    let c = tables().comp[t];
    index(std::array::from_fn(|k| usize::from(c[k]) + way[k]))
}

impl Moving {
    /// Of the primitive pair `p` of `e`, for up to `order` derivatives.
    fn new(coulomb: &Coulomb, e: &Expansion, p: &PrimPair, order: usize) -> Moving {
        let [la, lb] = e.l;
        let class = &coulomb.classes[p.class];
        let (group, lane) = (p.slot / LANES, p.slot % LANES);
        let from = |side: usize, k: usize| class.center[k][group][lane] - e.centers[side][k];
        let nt = la + lb + order + 1;
        let place = |i: usize, j: usize| (i * (lb + 1) + j) * nt;
        let of = |k: usize| {
            let mut all = vec![expansion(la + order, lb, from(0, k), from(1, k), class.p[group][lane])];
            for n in 1..=order {
                let last = &all[n - 1];
                let mut out = vec![0.0; (la + order - n + 1) * (lb + 1) * nt];
                for i in 0..=la + order - n {
                    for j in 0..=lb {
                        for t in 0..nt {
                            let below = if i > 0 { i as f64 * last[place(i - 1, j) + t] } else { 0.0 };
                            out[place(i, j) + t] = 2.0 * p.alpha * last[place(i + 1, j) + t] - below;
                        }
                    }
                }
                all.push(out);
            }
            all
        };
        Moving { l: e.l, nt, e: std::array::from_fn(of) }
    }

    /// Calls `f(cartesian a, cartesian b, Hermite function, E)` for the products with a differentiated `way` times.
    #[inline(always)]
    fn each(&self, way: [usize; 3], mut f: impl FnMut(usize, usize, usize, f64)) {
        let t = tables();
        let [la, lb] = self.l;
        for a in 0..ncart(la) {
            let ca = t.comp[ncum(la) + a].map(usize::from);
            for b in 0..ncart(lb) {
                let cb = t.comp[ncum(lb) + b].map(usize::from);
                let [ex, ey, ez]: [&[f64]; 3] = std::array::from_fn(|k| {
                    &self.e[k][way[k]][(ca[k] * (lb + 1) + cb[k]) * self.nt..][..ca[k] + cb[k] + 1 + way[k]]
                });
                for (x, ex) in ex.iter().enumerate() {
                    for (y, ey) in ey.iter().enumerate() {
                        for (z, ez) in ez.iter().enumerate() {
                            f(a, b, index([x, y, z]), ex * ey * ez);
                        }
                    }
                }
            }
        }
    }

    /// Adds the density in Hermite functions, from its elements `sum` over [a][b], with a differentiated `way` times.
    fn density(&self, way: [usize; 3], sum: &[f64], out: &mut [f64]) {
        let nb = ncart(self.l[1]);
        self.each(way, |a, b, t, x| out[t] += x * sum[a * nb + b]);
    }
}

impl PrimPair {
    /// The elements of a density `c` ([contraction pair][a][b]) that this pair has, with its factors.
    fn elements(&self, c: &[f64], size: usize) -> Vec<f64> {
        let mut out = vec![0.0; size];
        for &(cc, x) in &self.coefs {
            out.iter_mut().zip(&c[cc as usize * size..]).for_each(|(o, c)| *o += self.k * x * c);
        }
        out
    }
}

/// Adds the block `x` (a direction of one atom, a direction of another) to a matrix over the coordinates.
fn add_block(m: &mut Mat<f64>, a: usize, b: usize, sign: f64, x: impl Fn(usize, usize) -> f64) {
    for k in 0..3 {
        for l in 0..3 {
            m[(3 * a + k, 3 * b + l)] += sign * x(k, l);
        }
    }
}

fn across(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// See [`Coulomb::moved_centers`].
pub struct MovedCenters {
    pub potential: Mat<f64>,
    pub mixed: Mat<f64>,
    pub turned: Mat<f64>,
    pub twice: [[f64; 3]; 3],
}

impl Coulomb {
    /// For every column k of `q` Σ_s q_sk Σ_μν D_μν ∂(μν|φ_s), D being the density number `of`[k] of `d` (symmetric), as the
    /// `atoms` with the functions μ and ν move but the sites do not. What is left out of the potential matrices stays below
    /// about `threshold`.
    pub fn center_derivatives(
        &self,
        d: &[&Mat<f64>],
        of: &[usize],
        q: MatRef<f64>,
        sites: Sites,
        threshold: f64,
        atoms: usize,
    ) -> Vec<Vec<[f64; 3]>> {
        assert_eq!(q.ncols(), of.len());
        self.contracted(d, of, &self.potentials_of_charges(q, sites, threshold, 1), atoms)
    }

    /// Σ_μν D_μν ∂(μν| V[k] of the density number `of`[k] of `d` with the potentials number k at Hermite functions of one order
    /// more than those of the pairs, for every k.
    pub(super) fn contracted(
        &self,
        d: &[&Mat<f64>],
        of: &[usize],
        v: &[Vec<Lanes>],
        atoms: usize,
    ) -> Vec<Vec<[f64; 3]>> {
        let starts = self.starts(1);
        let zero = || vec![vec![[0.0; 3]; atoms]; of.len()];
        crate::par::accumulate(
            self.pairs.len(),
            zero,
            |out, i| {
                let e = &self.pairs[i];
                let densities: Vec<Vec<f64>> = d.iter().map(|d| e.cartesian(d).0).collect();
                // The derivatives with respect to A, then those with respect to A and B together.
                let mut one = vec![[0.0; 6]; of.len()];
                for p in &e.prims {
                    self.primitive(e, p, &densities, of, v, &starts, &mut one);
                }
                for (out, one) in out.iter_mut().zip(&one) {
                    for k in 0..3 {
                        out[e.atoms[0]][k] += one[k];
                        out[e.atoms[1]][k] += one[3 + k] - one[k];
                    }
                }
            },
            |a, b| {
                for (a, b) in a.iter_mut().zip(&b) {
                    crate::par::add_into(a.as_flattened_mut(), b.as_flattened());
                }
            },
        )
    }

    /// Adds what the primitive pair `p` of `e` gives for each column: the derivatives with respect to A, then those with
    /// respect to A and B together.
    #[allow(clippy::too_many_arguments)]
    fn primitive(
        &self,
        e: &Expansion,
        p: &PrimPair,
        densities: &[Vec<f64>],
        of: &[usize],
        v: &[Vec<Lanes>],
        starts: &[usize],
        out: &mut [[f64; 6]],
    ) {
        let (l, size) = (e.l[0] + e.l[1], ncart(e.l[0]) * ncart(e.l[1]));
        let moving = Moving::new(self, e, p, 1);
        let (group, lane) = (p.slot / LANES, p.slot % LANES);
        let (nh, more) = (ncum(l + 1), ncum(l + 2));
        // Densities in Hermite functions: with ∂_A along each axis, and as they are.
        let mut herm = vec![0.0; (3 * more + nh) * densities.len()];
        for (c, herm) in densities.iter().zip(herm.chunks_exact_mut(3 * more + nh)) {
            let sum = p.elements(c, size);
            (0..3).for_each(|k| moving.density(once(k), &sum, &mut herm[k * more..]));
            moving.density([0; 3], &sum, &mut herm[3 * more..]);
        }
        for ((out, v), &d) in out.iter_mut().zip(v).zip(of) {
            let v = &v[starts[p.class] + group * more..][..more];
            let herm = &herm[d * (3 * more + nh)..][..3 * more + nh];
            for k in 0..3 {
                out[k] += herm[k * more..][..more].iter().zip(v).map(|(h, v)| h * v[lane]).sum::<f64>();
                let plain = herm[3 * more..].iter().enumerate();
                out[3 + k] += plain.map(|(t, h)| h * v[raised(t, once(k))][lane]).sum::<f64>();
            }
        }
    }

    /// The second derivatives (coordinates × coordinates) of Σ_s q_s Σ_μν D_μν (μν|φ_s), as in
    /// [`Coulomb::center_derivatives`].
    pub fn center_second_derivatives(
        &self,
        d: &Mat<f64>,
        q: MatRef<f64>,
        sites: Sites,
        threshold: f64,
        atoms: usize,
    ) -> Mat<f64> {
        let v = self.potentials_of_charges(q, sites, threshold, 2).pop().expect("one set of charges");
        let starts = self.starts(2);
        crate::par::accumulate(
            self.pairs.len(),
            || Mat::<f64>::zeros(3 * atoms, 3 * atoms),
            |out, i| {
                let e = &self.pairs[i];
                let (l, size) = (e.l[0] + e.l[1], ncart(e.l[0]) * ncart(e.l[1]));
                let c = e.cartesian(d).0;
                // ∂_A ∂_A, ∂_A (∂_A + ∂_B) and (∂_A + ∂_B)².
                let (mut aa, mut at, mut tt) = ([0.0; 6], [[0.0; 3]; 3], [0.0; 6]);
                let mut herm = vec![0.0; ncum(l + 3)];
                for p in &e.prims {
                    let moving = Moving::new(self, e, p, 2);
                    let sum = p.elements(&c, size);
                    let (group, lane) = (p.slot / LANES, p.slot % LANES);
                    let v = &v[starts[p.class] + group * herm.len()..][..herm.len()];
                    let mut of = |way: [usize; 3], n: usize, more: &mut dyn FnMut(usize, f64)| {
                        herm.fill(0.0);
                        moving.density(way, &sum, &mut herm);
                        herm[..n].iter().enumerate().for_each(|(t, h)| more(t, *h));
                    };
                    for (aa, way) in aa.iter_mut().zip(TWICE) {
                        of(way, ncum(l + 3), &mut |t, h| *aa += h * v[t][lane]);
                    }
                    for (k, at) in at.iter_mut().enumerate() {
                        of(once(k), ncum(l + 2), &mut |t, h| {
                            at.iter_mut().enumerate().for_each(|(m, at)| *at += h * v[raised(t, once(m))][lane]);
                        });
                    }
                    of([0; 3], ncum(l + 1), &mut |t, h| {
                        tt.iter_mut().zip(TWICE).for_each(|(tt, way)| *tt += h * v[raised(t, way)][lane]);
                    });
                }
                let [a, b] = e.atoms;
                let aa = |k: usize, l: usize| aa[PAIR[k][l]];
                add_block(out, a, a, 1.0, aa);
                add_block(out, a, b, 1.0, |k, l| at[k][l] - aa(k, l));
                add_block(out, b, a, 1.0, |k, l| at[l][k] - aa(k, l));
                add_block(out, b, b, 1.0, |k, l| tt[PAIR[k][l]] - at[k][l] - at[l][k] + aa(k, l));
            },
            |a, b| *a += b,
        )
    }

    /// How the potential of the density `d` (symmetric) at every site changes as the `atoms` with the functions move:
    /// coordinates × sites. With it Σ_s q_s ∂_s ∂_A V over the sites s that move with an atom, which `with` names: the
    /// directions of that atom are rows, those of the atoms of the functions columns. And where the sites are at the ends of
    /// `arms` that turn: the same with ρ_s × ∂_s in place of ∂_s, and Σ_s q_s (ρ_s × ∂_s)(ρ_s × ∂_s)ᵀ V.
    #[allow(clippy::too_many_arguments)]
    pub fn moved_centers(
        &self,
        d: &Mat<f64>,
        q: &[f64],
        with: &[usize],
        arms: &[[f64; 3]],
        sites: Sites,
        threshold: f64,
        atoms: usize,
    ) -> MovedCenters {
        used(&[Paper::McMurchieDavidson1978]);
        // [class][group][function of ∂_x, ∂_y, ∂_z, itself][lane].
        let sizes = |c: &Class| (ncum(c.l + 2), ncum(c.l + 1));
        let mut starts = vec![0];
        for c in &self.classes {
            let (more, nh) = sizes(c);
            starts.push(starts.last().unwrap() + c.p.len() * (3 * more + nh));
        }
        let mut herm = vec![[0.0; LANES]; starts[self.classes.len()]];
        let parts = crate::par::map(self.pairs.len(), |i| {
            let e = &self.pairs[i];
            let (l, size) = (e.l[0] + e.l[1], ncart(e.l[0]) * ncart(e.l[1]));
            let c = e.cartesian(d).0;
            let (more, nh) = (ncum(l + 2), ncum(l + 1));
            let mut out = vec![0.0; (3 * more + nh) * e.prims.len()];
            for (p, out) in e.prims.iter().zip(out.chunks_exact_mut(3 * more + nh)) {
                let (moving, sum) = (Moving::new(self, e, p, 1), p.elements(&c, size));
                (0..3).for_each(|k| moving.density(once(k), &sum, &mut out[k * more..]));
                moving.density([0; 3], &sum, &mut out[3 * more..]);
            }
            out
        });
        for (e, part) in self.pairs.iter().zip(&parts) {
            let n = 3 * ncum(e.l[0] + e.l[1] + 2) + ncum(e.l[0] + e.l[1] + 1);
            for (p, h) in e.prims.iter().zip(part.chunks_exact(n)) {
                let at = starts[p.class] + p.slot / LANES * n;
                herm[at..at + n].iter_mut().zip(h).for_each(|(o, h)| o[p.slot % LANES] = h * factor());
            }
        }
        drop(parts);
        // As in `at_sites`: the groups that matter, by the largest they can add to a derivative.
        let groups: usize = self.classes.iter().map(|c| c.p.len()).sum();
        let cut = threshold / groups.max(1) as f64;
        let level = &tables().level;
        let matter: Vec<Vec<usize>> = (self.classes.iter().zip(&starts))
            .map(|(c, start)| {
                let (more, nh) = sizes(c);
                let largest = |g: usize| -> f64 {
                    let of = |i: usize| -> f64 {
                        let root = (2.0 * c.p[g][i]).sqrt();
                        let h = &herm[start + g * (3 * more + nh)..][..3 * more + nh];
                        let one = |(t, h): (usize, &Lanes)| {
                            let (t, order) = if t < 3 * more { (t % more, 1) } else { (t - 3 * more, 2) };
                            h[i].abs() * root.powi(level[t] as i32 + order)
                        };
                        h.iter().enumerate().map(one).sum()
                    };
                    (0..LANES).map(of).sum()
                };
                (0..c.p.len()).filter(|&g| largest(g) > cut).collect()
            })
            .collect();
        // Places of R_t and of R_{t + 1_m} for ∂_A, and of R_{t + 1_k}, R_{t + 1_k + 1_m} for ∂_A + ∂_B, per class.
        type Places = (Vec<[usize; 4]>, Vec<[usize; 9]>);
        let places: Vec<Places> = (self.classes.iter())
            .map(|c| {
                let (r, (more, nh)) = (recurrence(c.l + 2), sizes(c));
                let of_a = |t: usize| std::array::from_fn(|m| r.at[if m == 0 { t } else { raised(t, once(m - 1)) }]);
                let of_all =
                    |t: usize| std::array::from_fn(|m| r.at[raised(t, if m < 3 { once(m) } else { TWICE[m - 3] })]);
                ((0..more).map(of_a).collect(), (0..nh).map(of_all).collect())
            })
            .collect();
        let mut values = Mat::<f64>::zeros(3 * atoms, sites.len());
        let columns = crate::par::DisjointMat::new(&mut values);
        // (All sums over the sites in one matrix, one below the other.)
        let sums = crate::par::accumulate(
            sites.len(),
            || Mat::<f64>::zeros(6 * atoms + 3, 3 * atoms),
            |mixed, s| {
                // SAFETY: every site writes its own column.
                let column = unsafe { columns.col(s) };
                // −∂_s ∂ of every atom of the functions: [direction of the atom][direction of the site].
                let mut slopes = vec![[[0.0; 3]; 3]; atoms];
                let mut r: Vec<V<f64>> = Vec::new();
                for ((c, matter), ((of_a, of_all), start)) in
                    self.classes.iter().zip(&matter).zip(places.iter().zip(&starts))
                {
                    let (rec, (more, nh)) = (recurrence(c.l + 2), sizes(c));
                    r.resize(r.len().max(rec.size), V::default());
                    for &g in matter {
                        let x: [V<f64>; 3] =
                            std::array::from_fn(|k| V::from_fn(|l| c.center[k][g][l] - sites.at[s][k]));
                        let (alpha, scale) = sites.exponent(s, V::of(&c.p[g]));
                        hermite(rec, alpha, scale, &x, &mut r);
                        let herm = &herm[start + g * (3 * more + nh)..][..3 * more + nh];
                        let mut a = [[V::<f64>::default(); 4]; 3];
                        for (a, herm) in a.iter_mut().zip(herm.chunks_exact(more)) {
                            for (h, at) in herm.iter().zip(of_a) {
                                let h = V::of(h);
                                a.iter_mut().zip(at).for_each(|(a, &at)| *a = h.fma(r[at], *a));
                            }
                        }
                        let mut all = [V::<f64>::default(); 9];
                        for (h, at) in herm[3 * more..].iter().zip(of_all) {
                            let h = V::of(h);
                            all.iter_mut().zip(at).for_each(|(a, &at)| *a = h.fma(r[at], *a));
                        }
                        for (l, &pair) in c.of[g].iter().enumerate().filter(|(_, p)| **p != u32::MAX) {
                            let [i, j] = self.pairs[pair as usize].atoms;
                            for k in 0..3 {
                                let one = a[k][0].0[l];
                                column[3 * i + k] += one;
                                column[3 * j + k] += all[k].0[l] - one;
                                for m in 0..3 {
                                    let one = a[k][1 + m].0[l];
                                    slopes[i][k][m] += one;
                                    slopes[j][k][m] += all[3 + PAIR[k][m]].0[l] - one;
                                }
                            }
                        }
                    }
                }
                for (atom, slope) in slopes.iter().enumerate() {
                    add_block(mixed, with[s], atom, -q[s], |m, k| slope[k][m]);
                    add_block(mixed, atoms + with[s], atom, -q[s], |j, k| across(arms[s], slope[k])[j]);
                }
                // (All moving together changes nothing: ∂_s ∂_s V = −Σ_A ∂_s ∂_A V.)
                let own: [[f64; 3]; 3] = std::array::from_fn(|k| {
                    across(arms[s], std::array::from_fn(|m| slopes.iter().map(|slope| slope[k][m]).sum()))
                });
                add_block(mixed, 2 * atoms, 0, q[s], |i, j| across(arms[s], own.map(|row| row[i]))[j]);
            },
            |a, b| *a += b,
        );
        MovedCenters {
            potential: values,
            mixed: sums.subrows(0, 3 * atoms).to_owned(),
            turned: sums.subrows(3 * atoms, 3 * atoms).to_owned(),
            twice: std::array::from_fn(|i| std::array::from_fn(|j| sums[(6 * atoms + i, j)])),
        }
    }

    /// Σ_s q_s (∂_k μ ν|φ_s) for the charges in every column of `q`: only the function of the row moves, along x, y and z.
    /// What is left out stays below about `threshold`.
    pub fn center_matrices(&self, q: MatRef<f64>, sites: Sites, threshold: f64) -> Vec<[Mat<f64>; 3]> {
        let vs = self.potentials_of_charges(q, sites, threshold, 1);
        let starts = self.starts(1);
        let of = |v: &Vec<Lanes>| {
            let blocks = crate::par::map(self.pairs.len(), |i| {
                let e = &self.pairs[i];
                let l = e.l[0] + e.l[1];
                let (na, nb) = (ncart(e.l[0]), ncart(e.l[1]));
                let (fa, fb) = (e.info.nfa / e.nctr[0], e.info.nfb / e.nctr[1]);
                let (contractions, nh) = (e.nctr[0] * e.nctr[1], ncum(l + 2));
                // With a moved along each axis, and with both.
                let mut c = vec![0.0; 6 * contractions * na * nb];
                let mut one = vec![0.0; na * nb];
                for p in &e.prims {
                    let v = &v[starts[p.class] + p.slot / LANES * nh..][..nh];
                    let moving = Moving::new(self, e, p, 1);
                    for (way, c) in c.chunks_exact_mut(contractions * na * nb).enumerate() {
                        let k = once(way % 3);
                        one.fill(0.0);
                        if way < 3 {
                            moving.each(k, |a, b, t, x| one[a * nb + b] += x * v[t][p.slot % LANES]);
                        } else {
                            moving.each([0; 3], |a, b, t, x| one[a * nb + b] += x * v[raised(t, k)][p.slot % LANES]);
                        }
                        for &(cc, x) in &p.coefs {
                            c[cc as usize * na * nb..].iter_mut().zip(&one).for_each(|(o, y)| *o += p.k * x * y);
                        }
                    }
                }
                let (ra, rb) = (e.rows(0), e.rows(1));
                let mut out = vec![0.0; 6 * e.info.nfa * e.info.nfb];
                for (c, out) in
                    c.chunks_exact(contractions * na * nb).zip(out.chunks_exact_mut(e.info.nfa * e.info.nfb))
                {
                    for (cc, c) in c.chunks_exact(na * nb).enumerate() {
                        let (a0, b0) = (cc / e.nctr[1] * fa, cc % e.nctr[1] * fb);
                        for &(ma, x, u) in &ra {
                            for &(mb, y, w) in &rb {
                                out[(a0 + ma) * e.info.nfb + b0 + mb] += u * w * c[x * nb + y];
                            }
                        }
                    }
                }
                out
            });
            let mut m: [Mat<f64>; 3] = std::array::from_fn(|_| Mat::zeros(self.nbf, self.nbf));
            for (e, block) in self.pairs.iter().zip(&blocks) {
                let size = e.info.nfa * e.info.nfb;
                for (k, m) in m.iter_mut().enumerate() {
                    for a in 0..e.info.nfa {
                        for b in 0..e.info.nfb {
                            let (i, j) = (e.info.start_a + a, e.info.start_b + b);
                            let moved = block[k * size + a * e.info.nfb + b];
                            m[(i, j)] = moved;
                            if e.info.a != e.info.b {
                                m[(j, i)] = block[(3 + k) * size + a * e.info.nfb + b] - moved;
                            }
                        }
                    }
                }
            }
            m
        };
        vs.iter().map(of).collect()
    }

    /// The atom of every function.
    pub fn atoms_of_functions(&self) -> Vec<usize> {
        let mut out = vec![0; self.nbf];
        for e in self.pairs.iter().filter(|e| e.info.a == e.info.b) {
            out[e.info.start_a..e.info.start_a + e.info.nfa].fill(e.atoms[0]);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::Molecule;
    use faer::Mat;

    /// The derivatives are differences of the interaction, for densities apart and charges of both kinds, functions of all
    /// kinds; and with those of the sites they add up to zero.
    #[test]
    fn derivatives_with_respect_to_centers_are_differences() {
        for name in ["6-31g*:cart", "cc-pvtz"] {
            let of = |x: usize, h: f64| -> (Molecule, Basis) {
                let atoms = "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n";
                let mut mol = crate::input::request_of(&format!("hf/{name}"), "0 1", atoms).molecule;
                mol.coords_bohr[x / 3][x % 3] += h;
                let basis = Basis::new(&mol, name).unwrap();
                (mol, basis)
            };
            let n = of(0, 0.0).1.nbf;
            let density = |phase: f64| {
                let x = |i: usize, j: usize| ((i * 7 + j * 13) as f64 * 0.37 + phase).sin();
                Mat::from_fn(n, n, |i, j| x(i, j) + x(j, i))
            };
            let d = [density(0.0), density(1.0)];
            let at: Vec<[f64; 3]> =
                (0..7).map(|i| [0.3 * i as f64 - 1.0, 2.5 - 0.4 * i as f64, (i as f64).sin() * 3.0]).collect();
            let zeta: Vec<f64> = (0..7).map(|i| 0.4 + 0.7 * i as f64).collect();
            let q = Mat::from_fn(at.len(), 3, |s, k| (s as f64 * 1.3 + k as f64).cos());
            let which = [1, 0, 1];
            for zeta in [None, Some(&zeta[..])] {
                let sites = Sites { at: &at, zeta };
                let coulomb = Coulomb::new(&of(0, 0.0).1);
                let found = coulomb.center_derivatives(&[&d[0], &d[1]], &which, q.as_ref(), sites, 0.0, 3);
                let energies = |x: usize, h: f64| -> Vec<f64> {
                    let v = Coulomb::new(&of(x, h).1).at_sites::<1>(&[&d[0], &d[1]], sites, 0.0);
                    (0..3).map(|k| (0..at.len()).map(|s| q[(s, k)] * v[which[k]][s][0]).sum()).collect()
                };
                for x in 0..9 {
                    let h = 1e-3;
                    let [p, m, pp, mm] = [h, -h, 2.0 * h, -2.0 * h].map(|h| energies(x, h));
                    for k in 0..3 {
                        let expected = (8.0 * (p[k] - m[k]) - pp[k] + mm[k]) / (12.0 * h);
                        let found = found[k][x / 3][x % 3];
                        assert!((found - expected).abs() < 1e-7, "{name} {x} {k}: {found} {expected}");
                    }
                }
                let slopes = coulomb.at_sites::<3>(&[&d[0], &d[1]], sites, 0.0);
                for k in 0..3 {
                    for axis in 0..3 {
                        let of_sites: f64 = (0..at.len()).map(|s| q[(s, k)] * slopes[which[k]][s][axis]).sum();
                        let sum = of_sites + found[k].iter().map(|f| f[axis]).sum::<f64>();
                        assert!(sum.abs() < 1e-10, "{name}: {sum:e}");
                    }
                }
            }
        }
    }

    /// Water, a coordinate moved, with charges at sites that go with atoms 0, 1, 2, 0, ...
    fn moved(name: &str, x: usize, h: f64, with: &[usize]) -> (Coulomb, Vec<[f64; 3]>) {
        let atoms = "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n";
        let mut mol = crate::input::request_of(&format!("hf/{name}"), "0 1", atoms).molecule;
        mol.coords_bohr[x / 3][x % 3] += h;
        let mut at: Vec<[f64; 3]> =
            (0..with.len()).map(|i| [0.3 * i as f64 - 1.0, 2.5 - 0.4 * i as f64, (i as f64).sin() * 3.0]).collect();
        at.iter_mut().zip(with).filter(|(_, a)| **a == x / 3).for_each(|(at, _)| at[x % 3] += h);
        (Coulomb::new(&Basis::new(&mol, name).unwrap()), at)
    }

    /// Second derivatives, the change of the potential at every site and the matrices with one function differentiated are
    /// differences of what they are derivatives of, when functions and sites move.
    #[test]
    fn second_derivatives_and_matrices_are_differences() {
        for name in ["6-31g*:cart", "cc-pvtz"] {
            let with = [0, 1, 2, 0, 1, 2, 0];
            let still = [9; 7];
            let zeta: Vec<f64> = (0..7).map(|i| 0.4 + 0.7 * i as f64).collect();
            let q = Mat::from_fn(7, 2, |s, k| (s as f64 * 1.3 + k as f64).cos());
            let (coulomb, at) = moved(name, 0, 0.0, &still);
            let n = coulomb.nbf;
            let x = |i: usize, j: usize| ((i * 7 + j * 13) as f64 * 0.37).sin();
            let d = Mat::from_fn(n, n, |i, j| x(i, j) + x(j, i));
            for zeta in [None, Some(&zeta[..])] {
                let sites = Sites { at: &at, zeta };
                let q0 = q.subcols(0, 1);
                let second = coulomb.center_second_derivatives(&d, q0, sites, 0.0, 3);
                let found = coulomb.moved_centers(&d, q.col_as_slice(0), &with, &at, sites, 0.0, 3);
                let (values, mixed) = (found.potential, found.mixed);
                let matrices = coulomb.center_matrices(q.as_ref(), sites, 0.0);
                let atom = coulomb.atoms_of_functions();
                for x in 0..9 {
                    let difference = |of: &dyn Fn(f64) -> Mat<f64>| {
                        let h = 1e-3;
                        let [p, m, pp, mm] = [h, -h, 2.0 * h, -2.0 * h].map(of);
                        ((p - m) * faer::Scale(8.0) - pp + mm) * faer::Scale(1.0 / (12.0 * h))
                    };
                    let close = |what: &str, found: &dyn Fn(usize, usize) -> f64, expected: Mat<f64>| {
                        let off =
                            Mat::from_fn(expected.nrows(), expected.ncols(), |i, j| found(i, j) - expected[(i, j)]);
                        assert!(off.norm_max() < 1e-6, "{name} {what} {x}: {:e}", off.norm_max());
                    };
                    let slope = |h: f64| {
                        let (c, at) = moved(name, x, h, &still);
                        let g = c.center_derivatives(&[&d], &[0], q0, Sites { at: &at, zeta }, 0.0, 3);
                        Mat::from_fn(9, 1, |i, _| g[0][i / 3][i % 3])
                    };
                    close("second", &|i, _| second[(i, x)], difference(&slope));
                    let potential = |h: f64| {
                        let (c, at) = moved(name, x, h, &still);
                        let v = c.at_sites::<1>(&[&d], Sites { at: &at, zeta }, 0.0);
                        Mat::from_fn(7, 1, |s, _| v[0][s][0])
                    };
                    close("potential", &|s, _| values[(x, s)], difference(&potential));
                    // The sites of an atom move, and the functions of all.
                    let of_sites = |h: f64| {
                        let mut at = at.clone();
                        at.iter_mut().zip(&with).filter(|(_, a)| **a == x / 3).for_each(|(r, _)| r[x % 3] += h);
                        let g = coulomb.center_derivatives(&[&d], &[0], q0, Sites { at: &at, zeta }, 0.0, 3);
                        Mat::from_fn(9, 1, |i, _| g[0][i / 3][i % 3])
                    };
                    close("mixed", &|i, _| mixed[(x, i)], difference(&of_sites));
                    for k in 0..2 {
                        let matrix = |h: f64| {
                            let (c, at) = moved(name, x, h, &still);
                            c.of_charges(q.as_ref(), Sites { at: &at, zeta }, 0.0).swap_remove(k)
                        };
                        let m = &matrices[k][x % 3];
                        let of = |i: usize, j: usize| if atom[i] == x / 3 { m[(i, j)] } else { 0.0 };
                        close("matrix", &|i, j| of(i, j) + of(j, i), difference(&matrix));
                    }
                }
            }
        }
    }
}
