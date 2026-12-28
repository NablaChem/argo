//! Two-electron parts of Hartree-Fock energy derivatives with exact integrals, from derivative integrals over
//! the unique shell quartets (8-fold permutational symmetry, translational invariance for the fourth
//! center). Nothing here depends on point-group symmetry.
//!
//! With the symmetrized two-particle density Γ_μνλσ = D_μν D_λσ − ¼ (D_μλ D_νσ + D_μσ D_νλ), the
//! two-electron energy is E₂ = ½ Σ (μν|λσ) Γ_μνλσ; its derivatives at fixed density are the
//! derivative integrals contracted with Γ, quartet by quartet. Open shells (densities Dα, Dβ of
//! the spins, D = Dα + Dβ) have the exchange of each spin instead:
//! Γ = D_μν D_λσ − ½ Σ_σ (Dσ_μλ Dσ_νσ + Dσ_μσ Dσ_νλ).
//!
//! With a functional, only its share of exact exchange (`exchange`, all of it in Hartree-Fock) is in Γ; without any,
//! nothing is made for K.

use faer::Mat;

use super::field::PAIRS;
use crate::integrals::deriv::{self, Work};
use crate::integrals::{Basis, Direct, PairInfo};

/// Closed-shell density D = 2 C_occ C_occᵀ and energy-weighted density W = 2 C_occ ε C_occᵀ.
pub fn densities(c: &Mat<f64>, eps: &[f64], nocc: usize) -> (Mat<f64>, Mat<f64>) {
    let n = c.nrows();
    let d = Mat::from_fn(n, n, |i, j| 2.0 * (0..nocc).map(|k| c[(i, k)] * c[(j, k)]).sum::<f64>());
    let w = Mat::from_fn(n, n, |i, j| 2.0 * (0..nocc).map(|k| eps[k] * c[(i, k)] * c[(j, k)]).sum::<f64>());
    (d, w)
}

/// The densities of the two spins, α and β (open shells).
pub type SpinDensities<'a> = Option<[&'a Mat<f64>; 2]>;

/// Shell-pair data of a quartet loop: the pairs, D row-major (and the spin densities of an open
/// shell), and the largest |D| per shell block.
struct Loop<'a> {
    eri: &'a Direct,
    n: usize,
    ns: usize,
    d: Vec<f64>,
    /// Open shells: Dα and Dβ, row-major.
    spins: Option<[Vec<f64>; 2]>,
    dmax: Vec<f64>,
    atom: Vec<usize>,
    /// The share of exact exchange.
    exchange: f64,
}

impl<'a> Loop<'a> {
    /// The loop for density `d`, with the exchange of the spin densities where given. The largest
    /// |D| of a block is that of D, or of 2 Dσ if larger, which bounds the exchange of either.
    fn new(eri: &'a Direct, basis: &Basis, d: &Mat<f64>, spins: SpinDensities, exchange: f64) -> Loop<'a> {
        let n = eri.nbf();
        let shells = eri.shells();
        let ns = shells.len();
        let mut dmax = vec![0.0f64; ns * ns];
        for (s, &(s0, sn)) in shells.iter().enumerate() {
            for (t, &(t0, tn)) in shells.iter().enumerate() {
                let mut m: f64 = 0.0;
                for i in s0..s0 + sn {
                    for j in t0..t0 + tn {
                        m = m.max(d[(i, j)].abs());
                        for ds in spins.iter().flatten() {
                            m = m.max(2.0 * ds[(i, j)].abs());
                        }
                    }
                }
                dmax[s * ns + t] = m;
            }
        }
        let atom = basis.shells.iter().map(|s| s.atom).collect();
        let row_major = |d: &Mat<f64>| (0..n * n).map(|x| d[(x / n, x % n)]).collect::<Vec<f64>>();
        Loop {
            eri,
            n,
            ns,
            d: row_major(d),
            spins: spins.map(|[a, b]| [row_major(a), row_major(b)]),
            dmax,
            atom,
            exchange,
        }
    }

    /// Bound on |Γ| over the quartet, times its degeneracy.
    fn gamma_bound(&self, p: &PairInfo, q: &PairInfo) -> f64 {
        let dm = |s: usize, t: usize| self.dmax[s * self.ns + t];
        let coul = dm(p.a, p.b) * dm(q.a, q.b);
        let exch = (dm(p.a, q.a) * dm(p.b, q.b)).max(dm(p.a, q.b) * dm(p.b, q.a));
        4.0 * (coul + 0.5 * self.exchange * exch)
    }

    /// Bound on the D blocks the J and K derivatives of quartet (p|q) contract with, times the
    /// degeneracy: J needs D_ab and D_cd, K the four cross blocks.
    fn fock_bound(&self, p: &PairInfo, q: &PairInfo) -> f64 {
        let dm = |s: usize, t: usize| self.dmax[s * self.ns + t];
        let j = dm(p.a, p.b).max(dm(q.a, q.b));
        let k = dm(p.a, q.a).max(dm(p.b, q.b)).max(dm(p.a, q.b)).max(dm(p.b, q.a));
        4.0 * j.max(0.5 * self.exchange * k)
    }

    /// Γ of quartet (p|q) times ½ · degeneracy, laid out like its integrals.
    fn gamma(&self, ib: usize, ik: usize, out: &mut Vec<f64>) {
        let (p, q) = (&self.eri.pairs()[ib], &self.eri.pairs()[ik]);
        let deg = p.degeneracy(q, ib == ik);
        let s = 0.5 * deg;
        let (n, d) = (self.n, &self.d);
        out.clear();
        if self.exchange == 0.0 {
            for x in (p.start_a..p.start_a + p.nfa).flat_map(|i| (p.start_b..p.start_b + p.nfb).map(move |j| i * n + j))
            {
                for k in q.start_a..q.start_a + q.nfa {
                    out.extend(d[k * n + q.start_b..][..q.nfb].iter().map(|y| s * d[x] * y));
                }
            }
            return;
        }
        let Some([a, b]) = &self.spins else {
            let quarter = 0.25 * self.exchange;
            for i in p.start_a..p.start_a + p.nfa {
                for j in p.start_b..p.start_b + p.nfb {
                    for k in q.start_a..q.start_a + q.nfa {
                        for l in q.start_b..q.start_b + q.nfb {
                            let g = d[i * n + j] * d[k * n + l]
                                - quarter * (d[i * n + k] * d[j * n + l] + d[i * n + l] * d[j * n + k]);
                            out.push(s * g);
                        }
                    }
                }
            }
            return;
        };
        let half = 0.5 * self.exchange;
        for i in p.start_a..p.start_a + p.nfa {
            for j in p.start_b..p.start_b + p.nfb {
                for k in q.start_a..q.start_a + q.nfa {
                    for l in q.start_b..q.start_b + q.nfb {
                        let x = a[i * n + k] * a[j * n + l]
                            + a[i * n + l] * a[j * n + k]
                            + b[i * n + k] * b[j * n + l]
                            + b[i * n + l] * b[j * n + k];
                        out.push(s * (d[i * n + j] * d[k * n + l] - half * x));
                    }
                }
            }
        }
    }

    /// Exchange densities: 1, or 2 for the spins of an open shell.
    fn channels(&self) -> usize {
        if self.spins.is_some() { 2 } else { 1 }
    }

    /// Buffers for K per coordinate: none without exact exchange.
    fn exchange_buffers(&self) -> usize {
        if self.exchange == 0.0 { 0 } else { self.channels() }
    }

    /// Atoms of the four shells of quartet (p|q), in the order a, b, c, d.
    fn atoms(&self, p: &PairInfo, q: &PairInfo) -> [usize; 4] {
        [self.atom[p.a], self.atom[p.b], self.atom[q.a], self.atom[q.b]]
    }

    /// Unique quartets (bra pair ib ≥ ket pair ik) whose bound × `weight(p, q)` reaches
    /// `threshold`, on all cores: f(state, ib, ik) per quartet, bra pairs with the most work first.
    fn for_quartets<S: Send>(
        &self,
        threshold: f64,
        weight: impl Fn(&PairInfo, &PairInfo) -> f64 + Sync,
        init: impl Fn() -> S + Sync + Send,
        f: impl Fn(&mut S, usize, usize) + Sync + Send,
        add: impl Fn(&mut S, S) + Sync + Send,
    ) -> S {
        let pairs = self.eri.pairs();
        let np = pairs.len();
        crate::par::accumulate(
            np,
            init,
            |state, x| {
                let ib = np - 1 - x;
                let p = &pairs[ib];
                for (ik, q) in pairs[..=ib].iter().enumerate() {
                    if p.bound * q.bound * weight(p, q) < threshold {
                        continue;
                    }
                    f(state, ib, ik);
                }
            },
            add,
        )
    }
}

/// Derivatives with respect to the centers a, b, c of a quartet extended to d by translational
/// invariance: g[center][dir] for centers a, b, c, d.
fn four_centers(g3: &[f64; 9]) -> [[f64; 3]; 4] {
    let mut g = [[0.0; 3]; 4];
    for c in 0..3 {
        for k in 0..3 {
            g[c][k] = g3[3 * c + k];
            g[3][k] -= g3[3 * c + k];
        }
    }
    g
}

/// Two-electron part of the energy gradient, ½ Σ (μν|λσ)^x Γ_μνλσ, for x = 3·atom + dir.
pub fn eri_gradient(
    basis: &Basis,
    d: &Mat<f64>,
    spins: SpinDensities,
    exchange: f64,
    natm: usize,
    threshold: f64,
) -> Vec<f64> {
    let eri = Direct::new(basis);
    let lp = Loop::new(&eri, basis, d, spins, exchange);
    let (grad, _, _) = lp.for_quartets(
        threshold,
        |p, q| lp.gamma_bound(p, q),
        || (vec![0.0; 3 * natm], Work::default(), Vec::new()),
        |(grad, w, gamma), ib, ik| {
            lp.gamma(ib, ik, gamma);
            let g3 = deriv::first_contracted(eri.pair(ib), eri.pair(ik), gamma, w);
            let atoms = lp.atoms(&eri.pairs()[ib], &eri.pairs()[ik]);
            for (c, gc) in four_centers(&g3).iter().enumerate() {
                for k in 0..3 {
                    grad[3 * atoms[c] + k] += gc[k];
                }
            }
        },
        |a, b| crate::par::add_into(&mut a.0, &b.0),
    );
    grad
}

/// The derivatives (x = 3·atom + dir) of Σ f tr(A J[A]) + Σ f tr(Bᵀ K[B]) at fixed matrices, for (A, f) in `coulomb`, A
/// symmetric, and (B, f) in `exchange`, B symmetric or antisymmetric.
pub fn eri_gradient_of_forms(
    basis: &Basis,
    coulomb: &[(Mat<f64>, f64)],
    exchange: &[(Mat<f64>, f64)],
    natm: usize,
    threshold: f64,
) -> Vec<f64> {
    let eri = Direct::new(basis);
    // The largest elements of all matrices, with their factors, bound every term.
    let n = eri.nbf();
    let of = |forms: &[(Mat<f64>, f64)]| -> Mat<f64> {
        Mat::from_fn(n, n, |i, j| forms.iter().map(|(m, f)| f.abs() * m[(i, j)].powi(2)).sum::<f64>().sqrt())
    };
    let bounds = [of(coulomb), of(exchange)].map(|m| Loop::new(&eri, basis, &m, None, 1.0));
    let bound = |p: &PairInfo, q: &PairInfo| {
        let dm = |l: &Loop, s: usize, t: usize| l.dmax[s * l.ns + t];
        let [j, k] = &bounds;
        let exch = (dm(k, p.a, q.a) * dm(k, p.b, q.b)).max(dm(k, p.a, q.b) * dm(k, p.b, q.a));
        8.0 * (dm(j, p.a, p.b) * dm(j, q.a, q.b) + exch)
    };
    let row_major = |(m, f): &(Mat<f64>, f64)| ((0..n * n).map(|x| m[(x / n, x % n)]).collect::<Vec<f64>>(), *f);
    let coulomb: Vec<(Vec<f64>, f64)> = coulomb.iter().map(row_major).collect();
    let exchange: Vec<(Vec<f64>, f64)> = exchange.iter().map(row_major).collect();
    // ½ · degeneracy · Γ, Γ = Σ 2 f A_ij A_kl + Σ f (B_ik B_jl + B_il B_jk).
    let gamma = |ib: usize, ik: usize, out: &mut Vec<f64>| {
        let (p, q) = (&eri.pairs()[ib], &eri.pairs()[ik]);
        let half = 0.5 * p.degeneracy(q, ib == ik);
        out.clear();
        out.resize(p.nfa * p.nfb * q.nfa * q.nfb, 0.0);
        let mut places = out.iter_mut();
        for i in p.start_a..p.start_a + p.nfa {
            for j in p.start_b..p.start_b + p.nfb {
                for k in q.start_a..q.start_a + q.nfa {
                    for l in q.start_b..q.start_b + q.nfb {
                        let mut g = 0.0;
                        for (a, f) in &coulomb {
                            g += 2.0 * f * a[i * n + j] * a[k * n + l];
                        }
                        for (b, f) in &exchange {
                            g += f * (b[i * n + k] * b[j * n + l] + b[i * n + l] * b[j * n + k]);
                        }
                        *places.next().expect("as many as elements") = half * g;
                    }
                }
            }
        }
    };
    bounds[0]
        .for_quartets(
            threshold,
            bound,
            || (vec![0.0; 3 * natm], Work::default(), Vec::new()),
            |(grad, w, g), ib, ik| {
                gamma(ib, ik, g);
                let g3 = deriv::first_contracted(eri.pair(ib), eri.pair(ik), g, w);
                let atoms = bounds[0].atoms(&eri.pairs()[ib], &eri.pairs()[ik]);
                for (c, gc) in four_centers(&g3).iter().enumerate() {
                    for k in 0..3 {
                        grad[3 * atoms[c] + k] += gc[k];
                    }
                }
            },
            |a, b| crate::par::add_into(&mut a.0, &b.0),
        )
        .0
}

/// Densities up to second order in a field: at the solution, the first derivatives along x, y and z, and the second
/// ones of every pair of [`PAIRS`].
pub const ORDERS: usize = 10;

/// The mixed second derivatives, one per pair of [`PAIRS`], of the product of two quantities given to all [`ORDERS`].
#[inline(always)]
pub fn second_of_product(a: &[f64; ORDERS], b: &[f64; ORDERS]) -> [f64; 6] {
    std::array::from_fn(|p| {
        let (i, j) = (1 + PAIRS[p].0, 1 + PAIRS[p].1);
        a[0] * b[4 + p] + a[4 + p] * b[0] + a[i] * b[j] + a[j] * b[i]
    })
}

/// The second derivatives with respect to a field of [`eri_gradient`], one row of all coordinates per pair of
/// [`PAIRS`], from the `total` density and that of one spin per channel, to all [`ORDERS`]. `weight`: electrons per
/// occupied orbital of a channel.
pub fn eri_gradient_in_field(
    basis: &Basis,
    total: &[Mat<f64>],
    channels: &[Vec<Mat<f64>>],
    weight: f64,
    natm: usize,
    threshold: f64,
) -> Vec<Vec<f64>> {
    let eri = Direct::new(basis);
    let lp = Loop::new(&eri, basis, &total[0], None, 1.0);
    let (n, ns) = (lp.n, lp.ns);
    // The densities of all orders side by side, and their largest elements per block of shells: of the solution, the
    // first and the second order (twice those of a channel, as in `Loop::new`).
    let together = |d: &[Mat<f64>]| -> Vec<[f64; ORDERS]> {
        (0..n * n).map(|x| std::array::from_fn(|o| d[o][(x / n, x % n)])).collect()
    };
    let t = together(total);
    let ps: Vec<_> = channels.iter().map(|d| together(d)).collect();
    let mut dmax = vec![[0.0f64; 3]; ns * ns];
    for (s, &(s0, sn)) in eri.shells().iter().enumerate() {
        for (u, &(u0, un)) in eri.shells().iter().enumerate() {
            let m = &mut dmax[s * ns + u];
            for x in (s0..s0 + sn).flat_map(|i| (u0..u0 + un).map(move |j| i * n + j)) {
                for (d, f) in std::iter::once((&t, 1.0)).chain(ps.iter().map(|p| (p, 2.0))) {
                    for (o, v) in d[x].iter().enumerate() {
                        let order = [0, 1, 1, 1, 2, 2, 2, 2, 2, 2][o];
                        m[order] = m[order].max(f * v.abs());
                    }
                }
            }
        }
    }
    let bound = |p: &PairInfo, q: &PairInfo| {
        let of = |a: usize, b: usize, c: usize, d: usize| {
            let (x, y) = (&dmax[a * ns + b], &dmax[c * ns + d]);
            x[0] * y[2] + x[2] * y[0] + 2.0 * x[1] * y[1]
        };
        4.0 * (of(p.a, p.b, q.a, q.b) + 0.5 * of(p.a, q.a, p.b, q.b).max(of(p.a, q.b, p.b, q.a)))
    };
    let gamma = |ib: usize, ik: usize, out: &mut [Vec<f64>; 6]| {
        let (p, q) = (&eri.pairs()[ib], &eri.pairs()[ik]);
        let s = 0.5 * p.degeneracy(q, ib == ik);
        out.iter_mut().for_each(Vec::clear);
        for i in p.start_a..p.start_a + p.nfa {
            for j in p.start_b..p.start_b + p.nfb {
                for k in q.start_a..q.start_a + q.nfa {
                    for l in q.start_b..q.start_b + q.nfb {
                        let mut g = second_of_product(&t[i * n + j], &t[k * n + l]);
                        for d in &ps {
                            let x = second_of_product(&d[i * n + k], &d[j * n + l]);
                            let y = second_of_product(&d[i * n + l], &d[j * n + k]);
                            (0..6).for_each(|e| g[e] -= 0.5 * weight * (x[e] + y[e]));
                        }
                        out.iter_mut().zip(g).for_each(|(out, g)| out.push(s * g));
                    }
                }
            }
        }
    };
    let (grad, ..) = lp.for_quartets(
        threshold,
        bound,
        || (vec![0.0; 6 * 3 * natm], Work::default(), <[Vec<f64>; 6]>::default()),
        |(grad, w, gammas), ib, ik| {
            gamma(ib, ik, gammas);
            let mut g3 = [[0.0; 9]; 6];
            deriv::first_contracted_many(eri.pair(ib), eri.pair(ik), gammas, w, &mut g3);
            let atoms = lp.atoms(&eri.pairs()[ib], &eri.pairs()[ik]);
            for (g3, grad) in g3.iter().zip(grad.chunks_exact_mut(3 * natm)) {
                for (c, gc) in four_centers(g3).iter().enumerate() {
                    (0..3).for_each(|k| grad[3 * atoms[c] + k] += gc[k]);
                }
            }
        },
        |a, b| crate::par::add_into(&mut a.0, &b.0),
    );
    grad.chunks_exact(3 * natm).map(<[f64]>::to_vec).collect()
}

/// Two-electron part of the Hessian at fixed density, ½ Σ (μν|λσ)^{xy} Γ_μνλσ (3N × 3N), and the
/// derivatives of the two-electron Fock matrix at fixed density, G^x = J^x[D] − ½ K^x[D] with
/// J^x_μν = Σ (μν|λσ)^x D_λσ and K^x_μν = Σ (μλ|νσ)^x D_λσ, from one pass over the quartets.
/// Open shells (`spins`): G^x_σ = J^x[D] − K^x[Dσ], those of α for all coordinates, then β.
pub fn eri_hessian_and_fock(
    basis: &Basis,
    d: &Mat<f64>,
    spins: SpinDensities,
    exchange: f64,
    natm: usize,
    threshold: f64,
) -> (Mat<f64>, Vec<Mat<f64>>) {
    let eri = Direct::new(basis);
    let lp = Loop::new(&eri, basis, d, spins, exchange);
    let n = lp.n;
    let m = 3 * natm;
    let nk = lp.exchange_buffers();
    let (h, jt, kt, _, _, _) = lp.for_quartets(
        threshold,
        |p, q| lp.gamma_bound(p, q).max(lp.fock_bound(p, q)),
        || (vec![0.0; m * m], vec![0.0; m * n * n], vec![0.0; nk * m * n * n], Work::default(), Vec::new(), Vec::new()),
        |(h, jt, kt, w, gamma, d1), ib, ik| {
            let (p, q) = (&eri.pairs()[ib], &eri.pairs()[ik]);
            lp.gamma(ib, ik, gamma);
            let h3 = deriv::second_contracted_and_first(eri.pair(ib), eri.pair(ik), gamma, w, d1);
            let atoms = lp.atoms(p, q);
            add_hessian(h, m, &h3, &atoms);
            let deg = p.degeneracy(q, ib == ik);
            digest_first(&lp, p, q, &atoms, &(0..natm), deg, d1, jt, kt);
        },
        |a, b| {
            crate::par::add_into(&mut a.0, &b.0);
            crate::par::add_into(&mut a.1, &b.1);
            crate::par::add_into(&mut a.2, &b.2);
        },
    );
    (Mat::from_fn(m, m, |i, j| h[i * m + j]), fock_from(&lp, &jt, &kt, m))
}

/// Two-electron part of the Hessian at fixed density, ½ Σ (μν|λσ)^{xy} Γ_μνλσ (3N × 3N), alone.
pub fn eri_hessian(
    basis: &Basis,
    d: &Mat<f64>,
    spins: SpinDensities,
    exchange: f64,
    natm: usize,
    threshold: f64,
) -> Mat<f64> {
    let eri = Direct::new(basis);
    let lp = Loop::new(&eri, basis, d, spins, exchange);
    let m = 3 * natm;
    let (h, _, _) = lp.for_quartets(
        threshold,
        |p, q| lp.gamma_bound(p, q),
        || (vec![0.0; m * m], Work::default(), Vec::new()),
        |(h, w, gamma), ib, ik| {
            let (p, q) = (&eri.pairs()[ib], &eri.pairs()[ik]);
            lp.gamma(ib, ik, gamma);
            let h3 = deriv::second_contracted(eri.pair(ib), eri.pair(ik), gamma, w);
            add_hessian(h, m, &h3, &lp.atoms(p, q));
        },
        |a, b| crate::par::add_into(&mut a.0, &b.0),
    );
    Mat::from_fn(m, m, |i, j| h[i * m + j])
}

/// Derivatives of the two-electron Fock matrix at fixed density, G^x = J^x[D] − ½ K^x[D], for the
/// coordinates of the atoms in `atoms` only (3 per atom, in order), from the quartets with a
/// center on one of them; open shells as [`eri_hessian_and_fock`]. Memory per core: two n × n
/// buffers per coordinate (three for open shells).
pub fn eri_fock_derivatives(
    basis: &Basis,
    d: &Mat<f64>,
    spins: SpinDensities,
    exchange: f64,
    atoms: std::ops::Range<usize>,
    threshold: f64,
) -> Vec<Mat<f64>> {
    let eri = Direct::new(basis);
    let lp = Loop::new(&eri, basis, d, spins, exchange);
    let n = lp.n;
    let m = 3 * atoms.len();
    let nk = lp.exchange_buffers();
    let (jt, kt, _, _) = lp.for_quartets(
        threshold,
        |p, q| lp.fock_bound(p, q),
        || (vec![0.0; m * n * n], vec![0.0; nk * m * n * n], Work::default(), Vec::new()),
        |(jt, kt, w, d1), ib, ik| {
            let (p, q) = (&eri.pairs()[ib], &eri.pairs()[ik]);
            let at = lp.atoms(p, q);
            if !at.iter().any(|a| atoms.contains(a)) {
                return;
            }
            deriv::first(eri.pair(ib), eri.pair(ik), w, d1);
            let deg = p.degeneracy(q, ib == ik);
            digest_first(&lp, p, q, &at, &atoms, deg, d1, jt, kt);
        },
        |a, b| {
            crate::par::add_into(&mut a.0, &b.0);
            crate::par::add_into(&mut a.1, &b.1);
        },
    );
    fock_from(&lp, &jt, &kt, m)
}

/// Add a quartet's second derivatives over centers a, b, c ([X][Y]) to the Hessian, extended to d
/// by translational invariance (row and column d are minus the sums over a, b, c).
pub(super) fn add_hessian(h: &mut [f64], m: usize, h3: &[[f64; 9]; 9], atoms: &[usize; 4]) {
    let mut h4 = [[0.0f64; 12]; 12];
    for x in 0..9 {
        h4[x][..9].copy_from_slice(&h3[x]);
    }
    for x in 0..9 {
        for k in 0..3 {
            let s: f64 = (0..3).map(|c| h3[x][3 * c + k]).sum();
            h4[x][9 + k] = -s;
            h4[9 + k][x] = -s;
        }
    }
    for k in 0..3 {
        for l in 0..3 {
            h4[9 + k][9 + l] =
                (0..3).flat_map(|c| (0..3).map(move |e| (c, e))).map(|(c, e)| h3[3 * c + k][3 * e + l]).sum();
        }
    }
    for x in 0..12 {
        for y in 0..12 {
            h[(3 * atoms[x / 3] + x % 3) * m + 3 * atoms[y / 3] + y % 3] += h4[x][y];
        }
    }
}

/// Digest a quartet's first derivative integrals (d1: [A_x … C_z][functions]) into the J and K
/// derivative buffers of the atoms of its centers (d by translational invariance).
#[allow(clippy::too_many_arguments)]
fn digest_first(
    lp: &Loop,
    p: &PairInfo,
    q: &PairInfo,
    atoms: &[usize; 4],
    range: &std::ops::Range<usize>,
    deg: f64,
    d1: &[f64],
    jt: &mut [f64],
    kt: &mut [f64],
) {
    let n = lp.n;
    let nq = p.nfa * p.nfb * q.nfa * q.nfb;
    let mut done = [false; 4];
    let mut v = vec![0.0; nq];
    for c in 0..4 {
        if done[c] {
            continue;
        }
        let on: Vec<usize> = (c..4).filter(|&e| atoms[e] == atoms[c]).collect();
        on.iter().for_each(|&e| done[e] = true);
        if !range.contains(&atoms[c]) {
            continue;
        }
        for k in 0..3 {
            v.iter_mut().for_each(|x| *x = 0.0);
            for &e in &on {
                if e < 3 {
                    for (x, &y) in v.iter_mut().zip(&d1[(3 * e + k) * nq..][..nq]) {
                        *x += deg * y;
                    }
                } else {
                    for e2 in 0..3 {
                        for (x, &y) in v.iter_mut().zip(&d1[(3 * e2 + k) * nq..][..nq]) {
                            *x -= deg * y;
                        }
                    }
                }
            }
            let xo = (3 * (atoms[c] - range.start) + k) * n * n;
            match &lp.spins {
                _ if lp.exchange == 0.0 => digest_coulomb(&lp.d, n, p, q, &v, &mut jt[xo..xo + n * n]),
                None => digest(&lp.d, n, p, q, &v, &mut jt[xo..xo + n * n], &mut kt[xo..xo + n * n]),
                // J is linear: that of Dα plus that of Dβ is that of D.
                Some(spins) => {
                    for (s, ds) in spins.iter().enumerate() {
                        let ko = s * jt.len() + xo;
                        digest(ds, n, p, q, &v, &mut jt[xo..xo + n * n], &mut kt[ko..ko + n * n]);
                    }
                }
            }
        }
    }
}

/// G^x = J^x − ½ K^x from the digest buffers (J = (jt + jtᵀ)/4, K = (kt + ktᵀ)/8); for open
/// shells G^x_σ = J^x − K^x_σ, α for all coordinates, then β. Of K the share of exact exchange.
fn fock_from(lp: &Loop, jt: &[f64], kt: &[f64], m: usize) -> Vec<Mat<f64>> {
    let (n, channels) = (lp.n, lp.channels());
    let kscale = lp.exchange * if channels == 1 { 0.0625 } else { 0.125 };
    (0..channels * m)
        .map(|sx| {
            let j = &jt[(sx % m) * n * n..][..n * n];
            if lp.exchange == 0.0 {
                return Mat::from_fn(n, n, |a, b| 0.25 * (j[a * n + b] + j[b * n + a]));
            }
            let k = &kt[sx * n * n..][..n * n];
            Mat::from_fn(n, n, |a, b| 0.25 * (j[a * n + b] + j[b * n + a]) - kscale * (k[a * n + b] + k[b * n + a]))
        })
        .collect()
}

/// [`digest`] of J alone.
fn digest_coulomb(dense: &[f64], n: usize, p: &PairInfo, q: &PairInfo, v: &[f64], jt: &mut [f64]) {
    let mut rows = v.chunks_exact(q.nfb);
    for x in (p.start_a..p.start_a + p.nfa).flat_map(|i| (p.start_b..p.start_b + p.nfb).map(move |j| i * n + j)) {
        let (d12, mut j12) = (dense[x], 0.0);
        for k in q.start_a..q.start_a + q.nfa {
            let row = rows.next().expect("a value per element");
            let at = k * n + q.start_b;
            for ((y, d34), j34) in row.iter().zip(&dense[at..]).zip(&mut jt[at..]) {
                j12 += d34 * y;
                *j34 += d12 * y;
            }
        }
        jt[x] += j12;
    }
}

/// Add the J and K contributions of one quartet's values v (already times the degeneracy) to the
/// non-symmetric buffers jt and kt (J = (jt + jtᵀ)/4, K = (kt + ktᵀ)/8), as in `jk_direct`.
fn digest(dense: &[f64], n: usize, p: &PairInfo, q: &PairInfo, v: &[f64], jt: &mut [f64], kt: &mut [f64]) {
    let (nb, nc, nd) = (p.nfb, q.nfa, q.nfb);
    for i in 0..p.nfa {
        let f1 = p.start_a + i;
        for j in 0..nb {
            let f2 = p.start_b + j;
            let d12 = dense[f1 * n + f2];
            let mut j12 = 0.0;
            for k in 0..nc {
                let f3 = q.start_a + k;
                let row = &v[((i * nb + j) * nc + k) * nd..][..nd];
                let (d13, d23) = (dense[f1 * n + f3], dense[f2 * n + f3]);
                let (mut k13, mut k23) = (0.0, 0.0);
                for (l, &x) in row.iter().enumerate() {
                    let f4 = q.start_b + l;
                    j12 += dense[f3 * n + f4] * x;
                    jt[f3 * n + f4] += d12 * x;
                    k13 += dense[f2 * n + f4] * x;
                    kt[f2 * n + f4] += d13 * x;
                    k23 += dense[f1 * n + f4] * x;
                    kt[f1 * n + f4] += d23 * x;
                }
                kt[f1 * n + f3] += k13;
                kt[f2 * n + f3] += k23;
            }
            jt[f1 * n + f2] += j12;
        }
    }
}
