//! Derivatives of the interaction of densities with charges at sites, with respect to the centres of the basis functions.
//!
//! The Hermite expansion Ω_ab = Σ_t E_t Λ_t(P) of a primitive pair moves in two ways. If a and b move together, Λ_t
//! becomes Λ_{t+1}: ∂_A + ∂_B. If only a does, Ω_ab becomes 2α Ω_(a+1)b − a Ω_(a−1)b, whose expansions are those of functions
//! of other angular momentum: ∂_A. Both meet the charges' potentials at Hermite functions of one order more
//! ([`Coulomb::of_charges`] has those of the integrals themselves), so that every site costs one recurrence for every pair
//! of primitives, as for the potentials, and no derivatives of integrals are ever made.

use super::sites::Sites;
use super::*;

impl Coulomb {
    /// For every column k of `q` Σ_s q_sk Σ_μν D_μν ∂(μν|φ_s), D being the density number `of`[k] of `d` (symmetric), as the
    /// `atoms` with the functions μ and ν move but the sites do not. What is left out of the potential matrices stays below
    /// about `threshold`.
    pub fn center_derivatives(
        &self,
        d: &[&faer::Mat<f64>],
        of: &[usize],
        q: faer::MatRef<f64>,
        sites: Sites,
        threshold: f64,
        atoms: usize,
    ) -> Vec<Vec<[f64; 3]>> {
        assert_eq!(q.ncols(), of.len());
        let v = self.potentials_of_charges(q, sites, threshold, 1);
        let starts = self.starts(1);
        let zero = || vec![vec![[0.0; 3]; atoms]; of.len()];
        crate::par::accumulate(
            self.pairs.len(),
            zero,
            |out, i| {
                let e = &self.pairs[i];
                let densities: Vec<Vec<f64>> = d.iter().map(|d| e.cartesian(d).0).collect();
                let mut one = vec![[0.0; 6]; of.len()];
                for p in &e.prims {
                    self.primitive(e, p, &densities, of, &v, &starts, &mut one);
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
        let t = tables();
        let [la, lb] = e.l;
        let (na, nb) = (ncart(la), ncart(lb));
        let class = &self.classes[p.class];
        let (group, lane) = (p.slot / LANES, p.slot % LANES);
        let from = |side: usize, k: usize| class.center[k][group][lane] - e.centers[side][k];
        let nt = la + lb + 2;
        // Per axis: E^{ij}_t for i up to la + 1, and with 2α E^{i+1,j}_t − i E^{i−1,j}_t for i up to la.
        let plain: [Vec<f64>; 3] =
            std::array::from_fn(|k| expansion(la + 1, lb, from(0, k), from(1, k), class.p[group][lane]));
        let place = |i: usize, j: usize| (i * (lb + 1) + j) * nt;
        let derived: [Vec<f64>; 3] = std::array::from_fn(|k| {
            let mut out = vec![0.0; (la + 1) * (lb + 1) * nt];
            for i in 0..=la {
                for j in 0..=lb {
                    for t in 0..nt {
                        let below = if i > 0 { i as f64 * plain[k][place(i - 1, j) + t] } else { 0.0 };
                        out[place(i, j) + t] = 2.0 * p.alpha * plain[k][place(i + 1, j) + t] - below;
                    }
                }
            }
            out
        });
        let (nh, more) = (ncum(la + lb + 1), ncum(la + lb + 2));
        // Densities in Hermite functions: with ∂_A along each axis, and as they are.
        let mut herm = vec![0.0; (3 * more + nh) * densities.len()];
        for (c, herm) in densities.iter().zip(herm.chunks_exact_mut(3 * more + nh)) {
            for a in 0..na {
                let ca = t.comp[ncum(la) + a].map(usize::from);
                for b in 0..nb {
                    let cb = t.comp[ncum(lb) + b].map(usize::from);
                    let sum: f64 = p.coefs.iter().map(|&(cc, x)| x * c[(cc as usize * na + a) * nb + b]).sum();
                    if sum == 0.0 {
                        continue;
                    }
                    let sum = sum * p.k;
                    for way in 0..4 {
                        let axis = |k: usize| {
                            let table = if k == way { &derived[k] } else { &plain[k] };
                            &table[place(ca[k], cb[k])..][..ca[k] + cb[k] + 1 + usize::from(k == way)]
                        };
                        let [ex, ey, ez] = [axis(0), axis(1), axis(2)];
                        let herm = &mut herm[way * more..];
                        for (x, ex) in ex.iter().enumerate() {
                            for (y, ey) in ey.iter().enumerate() {
                                for (z, ez) in ez.iter().enumerate() {
                                    herm[index([x, y, z])] += sum * ex * ey * ez;
                                }
                            }
                        }
                    }
                }
            }
        }
        for ((out, v), &d) in out.iter_mut().zip(v).zip(of) {
            let v = &v[starts[p.class] + group * more..][..more];
            let herm = &herm[d * (3 * more + nh)..][..3 * more + nh];
            for k in 0..3 {
                out[k] += herm[k * more..][..more].iter().zip(v).map(|(h, v)| h * v[lane]).sum::<f64>();
                let up = |t_: usize| {
                    let mut c = t.comp[t_].map(usize::from);
                    c[k] += 1;
                    index(c)
                };
                out[3 + k] += herm[3 * more..].iter().enumerate().map(|(t, h)| h * v[up(t)][lane]).sum::<f64>();
            }
        }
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
}
