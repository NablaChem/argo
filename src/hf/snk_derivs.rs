//! Derivatives of the seminumerical exchange energy (`jk_snk.rs`), those of the energy itself:
//! points and weights move with the atoms, and so does the correction Q of the functions.
//!
//! With the density D = C_o C_oᵀ of a channel (one spin) and F_g = D Q φ(r_g), the energy is
//! −½ Σ_c κ_c X_c with
//!
//!   X = tr(D K[D]) = Σ_g w_g F_gᵀ A(r_g) F_g, Q = ½ (1 + P), P = S R,
//!
//! R the inverse of the grid's overlap S_g (without linearly dependent functions). With
//! G = A F, K̃ = Σ_g w φ Gᵀ (so K = sym(Q K̃)), M = sym(R K̃ D), Z = sym(R K̃ D S R) and P^x = (S^x − P S_g^x) R,
//!
//!   X^x = Σ_g [w^x e + w (u·φ^x + Fᵀ A^x F)] + tr(S^x M),
//!   e = F·G − φᵀ Z φ, u = 2 (D Q)ᵀ G − 2 Z φ,
//!
//! as S_g^x = Σ_g [w^x φ φᵀ + w (φ^x φᵀ + φ φ^xᵀ)]. A function φ_μ(r_g) changes with the atom of μ
//! (−∇φ) and with that of the point (+∇φ), A_μν(r_g) with those of μ and ν and the point (minus the
//! two). K̃ takes a K build, with the terms of A^x in the same pass over the points; Z a second
//! pass over the functions alone.

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatMut, MatRef, Par, Scale};

use super::jk_snk::{self, OnBatch, Primitives};
use super::orbitals::{Channel, weight};
use crate::grid::{Batch, GROUP, WeightDerivatives};
use crate::integrals::Basis;
use crate::integrals::eri_grid::{ExchangeGrid, Fitted, Values, weighted};
use crate::integrals::potential::{Lanes, NOWHERE};
use crate::integrals::potential_deriv::{Derived, DerivedPair, LEVELS};

/// Levels of the first derivatives' derived shells.
const FIRST: [usize; 2] = [1, 3];

/// Bytes of the pairs of derived shells for derivatives of `order` 1 or 2, for a molecule's pair work.
pub fn pair_bytes(pair_work: f64, order: usize) -> u64 {
    (BYTES_PER_PAIR_WORK[order - 1] * pair_work) as u64
}

/// Measured for water: up to 212 and 722 (6-31G), less in larger and contracted basis sets.
const BYTES_PER_PAIR_WORK: [f64; 2] = [220.0, 750.0];

/// Scratch space of a core for a batch of points, for derivatives of `order` 1 or 2: values over the
/// functions near it, with `together` densities at once.
pub fn batch_bytes(n: usize, natm: usize, order: usize, together: usize) -> u64 {
    let near = crate::integrals::eri_grid::near(natm as f64);
    let local = n as f64 * near / natm as f64;
    // Values, F and G over functions and over primitives; T of three directions for every atom.
    let sets = if order == 1 { 40.0 } else { 110.0 + 3.0 * near + 2.0 * together as f64 };
    (8.0 * crate::grid::BATCH as f64 * local * sets) as u64 + 1_000_000
}

/// What the derivatives need besides the grid of the energy.
pub struct Exchange<'a> {
    pub(super) t: &'a ExchangeGrid,
    pub(super) grid: &'a Fitted,
    /// The overlap S, and R.
    pub(super) s: Mat<f64>,
    pub(super) r: Mat<f64>,
    pub(super) derived: Derived,
    /// Per pair of shells: those with one shell derived once.
    pub(super) pairs: Vec<Vec<DerivedPair>>,
    /// Shell pairs that change an element of K by less on a batch are left out.
    pub(super) threshold: f64,
    /// The same for the energy's derivatives.
    pub(super) energy_threshold: f64,
}

/// A channel's density: D Q, its largest elements per pair of shells.
struct Density {
    dq: Mat<f64>,
    dmax: Mat<f64>,
    /// What its energy counts with.
    factor: f64,
}

/// The first derivatives of the exchange energy.
pub struct Gradient {
    /// Without the derivatives of the overlap of the functions: x = 3·atom + direction.
    pub gradient: Vec<f64>,
    /// What the overlap's derivatives are contracted with, to be added to W in −tr(W S^x).
    pub energy_weighted: Mat<f64>,
}

/// Per core: scratch space of a batch.
#[derive(Default)]
struct Local {
    v: Values,
    xw: Vec<f64>,
    f: OnBatch,
    g: OnBatch,
    d: Vec<f64>,
    /// F·G per point.
    e: Vec<f64>,
    p: Primitives,
    k: Vec<f64>,
    /// G over derived shells.
    gd: Vec<Lanes>,
    u: Vec<f64>,
    weights: WeightDerivatives,
}

pub(super) fn mul(a: &Mat<f64>, b: &Mat<f64>) -> Mat<f64> {
    let mut out = Mat::zeros(a.nrows(), b.ncols());
    matmul(out.as_mut(), Accum::Replace, a, b, 1.0, faer::get_global_parallelism());
    out
}

pub(super) fn symmetric(a: &Mat<f64>) -> Mat<f64> {
    (a + a.transpose()) * Scale(0.5)
}

/// Σ_i a_i b_i.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let (a8, ar) = a.as_chunks::<8>();
    let (b8, br) = b.as_chunks::<8>();
    let mut s = [0.0; 8];
    for (a, b) in a8.iter().zip(b8) {
        for k in 0..8 {
            s[k] = a[k].mul_add(b[k], s[k]);
        }
    }
    s.iter().sum::<f64>() + ar.iter().zip(br).map(|(a, b)| a * b).sum::<f64>()
}

/// The overlap S, and R.
pub(super) fn grid_fit(t: &ExchangeGrid, grid: &Fitted) -> (Mat<f64>, Mat<f64>) {
    let (basis, s) = (&t.basis, crate::integrals::overlap(&t.basis));
    let x = crate::integrals::independent(&s);
    let p = &grid.q * Scale(2.0) - Mat::<f64>::identity(basis.nbf, basis.nbf);
    // P = S R, and X Xᵀ S is the projection on the independent functions, which R stays within.
    let r = symmetric(&mul(&x, &mul(&x.transpose().to_owned(), &p)));
    (s, r)
}

impl<'a> Exchange<'a> {
    /// For the fine grid of `t`. `threshold` is that of its K builds.
    pub fn new(t: &'a ExchangeGrid, threshold: f64) -> Exchange<'a> {
        let (basis, grid) = (&t.basis, t.grid(false));
        let (s, r) = grid_fit(t, grid);
        let derived = Derived::new(basis);
        let pairs = crate::par::map(t.pairs.len(), |i| {
            let (a, b) = (t.pairs[i].a, t.pairs[i].b);
            let one = |a: usize, b: usize| {
                let levels = FIRST.into_iter().filter(|&l| derived.exists(a, l)).collect::<Vec<_>>();
                levels.into_iter().map(|l| derived.pair((a, Some(l)), (b, None))).collect::<Vec<_>>()
            };
            let mut out = one(a, b);
            if a != b {
                out.extend(one(b, a));
            }
            out
        });
        Exchange { t, grid, s, r, derived, pairs, threshold, energy_threshold: ENERGY_SHARE * threshold }
    }

    fn densities(&self, cs: &[Channel]) -> Vec<Density> {
        cs.iter()
            .map(|&(c, n)| {
                let co = c.subcols(0, n).to_owned();
                let dq = mul(&co, &mul(&co.transpose().to_owned(), &self.grid.q));
                let dmax = jk_snk::largest_of_shells(&self.t.basis, &dq);
                Density { dq, dmax, factor: 1.0 }
            })
            .collect()
    }

    /// The first derivatives of −½ Σ_c κ X_c for the channels `cs` at fixed orbitals.
    pub fn gradient(&self, cs: &[Channel], natm: usize) -> Gradient {
        self.gradient_of(&self.densities(cs), weight(cs.len()), |ks| self.corrections(cs, ks), natm)
    }

    /// The first derivatives of −½ κ Σ f X[D] for matrices D, symmetric or antisymmetric, and factors f, with
    /// X = tr(Dᵀ K[D]). (The sign of F is that of Dᵀ Q φ or its opposite, and so is that of G: it drops out.) X is quadratic in D, so that
    /// sums and differences of densities give what is bilinear in them.
    pub fn gradient_of_forms(&self, ds: &[(Mat<f64>, f64)], kappa: f64, natm: usize) -> Gradient {
        let density = |(d, factor): &(Mat<f64>, f64)| {
            let dq = mul(d, &self.grid.q);
            let dmax = jk_snk::largest_of_shells(&self.t.basis, &dq);
            Density { dq, dmax, factor: *factor }
        };
        let corrections = |ks: &[Mat<f64>]| {
            let n = self.s.nrows();
            let sum = ds.iter().zip(ks).fold(Mat::<f64>::zeros(n, n), |m, ((d, f), k)| m + mul(k, d) * Scale(*f));
            self.corrections_of(&mul(&self.r, &sum))
        };
        self.gradient_of(&ds.iter().map(density).collect::<Vec<_>>(), kappa, corrections, natm)
    }

    /// `corrections` makes M and Z from the densities' K̃.
    fn gradient_of(
        &self,
        densities: &[Density],
        kappa: f64,
        corrections: impl Fn(&[Mat<f64>]) -> [Mat<f64>; 2],
        natm: usize,
    ) -> Gradient {
        let (n, basis) = (self.t.basis.nbf, &self.t.basis);
        let batches = &self.grid.grid.batches;
        // κ e per point, batch by batch.
        let start: Vec<usize> = std::iter::once(0)
            .chain(batches.iter().scan(0, |at, b| {
                *at += b.len();
                Some(*at)
            }))
            .collect();
        let mut e = vec![0.0; start[batches.len()]];
        let (mut grad, ks) = {
            let out = crate::par::Disjoint::new(&mut e);
            let (grad, ks, _) = crate::par::accumulate(
                batches.len(),
                || (vec![0.0; 3 * natm], vec![Mat::<f64>::zeros(n, n); densities.len()], Local::default()),
                |(grad, ks, w), i| {
                    // SAFETY: the points of batch i are this item's alone.
                    let e = unsafe { out.slice(start[i], batches[i].len()) };
                    self.first_pass(&batches[i], densities, w, ks, e, grad);
                },
                |a, b| {
                    crate::par::add_into(&mut a.0, &b.0);
                    a.1.iter_mut().zip(b.1).for_each(|(a, b)| *a += b);
                },
            );
            (grad, ks)
        };
        let [m, z] = corrections(&ks);
        let (second, _) = crate::par::accumulate(
            batches.len(),
            || (vec![0.0; 3 * natm], Local::default()),
            |(grad, w), i| self.second_pass(&batches[i], &z, &e[start[i]..start[i + 1]], w, grad),
            |a, b| crate::par::add_into(&mut a.0, &b.0),
        );
        crate::par::add_into(&mut grad, &second);
        debug_assert_eq!(basis.nbf, m.nrows());
        // −½ κ X, and −tr(W S^x) takes the overlap's part with the opposite sign.
        grad.iter_mut().for_each(|g| *g *= -0.5 * kappa);
        Gradient { gradient: grad, energy_weighted: m * Scale(0.5 * kappa) }
    }

    /// Σ_c M and Σ_c Z from the channels' K̃.
    pub(super) fn corrections(&self, cs: &[Channel], ks: &[Mat<f64>]) -> [Mat<f64>; 2] {
        let n = self.s.nrows();
        let mut rkd = Mat::<f64>::zeros(n, n);
        for (&(c, no), k) in cs.iter().zip(ks) {
            let co = c.subcols(0, no).to_owned();
            rkd += mul(&mul(&self.r, &mul(k, &co)), &co.transpose().to_owned());
        }
        self.corrections_of(&rkd)
    }

    /// M and Z from Σ R K̃ D.
    fn corrections_of(&self, rkd: &Mat<f64>) -> [Mat<f64>; 2] {
        [symmetric(rkd), symmetric(&mul(rkd, &mul(&self.s, &self.r)))]
    }

    /// Per channel: K̃ of the batch, F·G at its points (added to `e`), and the terms of D Q and A^x.
    fn first_pass(
        &self,
        b: &Batch,
        ds: &[Density],
        w: &mut Local,
        ks: &mut [Mat<f64>],
        e: &mut [f64],
        grad: &mut [f64],
    ) {
        let (basis, m) = (&self.t.basis, b.len());
        w.v.fill_derivatives(basis, &self.t.extents, b, 1);
        let nmu = w.v.functions.len();
        if nmu == 0 {
            return;
        }
        weighted(&w.v.x, &b.w, &mut w.xw);
        let need = self.threshold / jk_snk::reach(&w.xw, m);
        for (d, k) in ds.iter().zip(ks) {
            let values = (&w.v.shells[..], &w.v.functions[..], &w.v.x[..]);
            jk_snk::density(self.t, m, values, &d.dq, &d.dmax, need, &mut w.d, &mut w.f);
            jk_snk::potential(self.t, b, &w.f, need, &mut w.p, &mut w.g);
            if w.g.functions == 0 {
                continue;
            }
            jk_snk::add_exchange(basis, m, &w.v.functions, &w.xw, &w.g, &mut w.k, k);
            w.e.clear();
            w.e.resize(m, 0.0);
            add_energy(basis, &w.f, &w.g, m, &mut w.e);
            e.iter_mut().zip(&w.e).for_each(|(e, x)| *e += d.factor * x);
            // u = 2 (D Q)ᵀ G.
            w.d.clear();
            for &mu in &w.v.functions {
                for &s in &w.g.shells {
                    let s = &basis.shells[s];
                    w.d.extend_from_slice(&d.dq.col_as_slice(mu)[s.start..s.start + s.nfunc()]);
                }
            }
            w.u.resize(m * nmu, 0.0);
            matmul(
                MatMut::from_column_major_slice_mut(&mut w.u, m, nmu),
                Accum::Replace,
                w.g.view(m),
                MatRef::from_column_major_slice(&w.d, w.g.functions, nmu),
                2.0 * d.factor,
                Par::Seq,
            );
            add_functions(basis, b, &w.v, &w.u, grad);
            self.add_potential(b, d.factor, w, grad);
        }
    }

    /// Adds `factor` Σ_g w Fᵀ A^x F.
    fn add_potential(&self, b: &Batch, factor: f64, w: &mut Local, grad: &mut [f64]) {
        let (basis, m, groups) = (&self.t.basis, b.len(), b.len() / GROUP);
        // Σ_g w |F| of each shell, its largest function's.
        let mass: Vec<f64> =
            w.f.shells
                .iter()
                .map(|&s| {
                    let f = &w.f.x[w.f.place[s] * m..][..basis.shells[s].nfunc() * m];
                    f.chunks_exact(m).map(|f| f.iter().zip(&b.w).map(|(f, w)| f.abs() * w).sum()).fold(0.0, f64::max)
                })
                .collect();
        // (Per shell: its derived shells' places in `gd`.)
        let mut slots = vec![[NOWHERE; LEVELS]; w.f.shells.len()];
        w.gd.clear();
        let x = jk_snk::points(b);
        let mut index = vec![NOWHERE; basis.shells.len()];
        w.f.shells.iter().enumerate().for_each(|(i, &s)| index[s] = i);
        for &s in &w.f.shells {
            for &(_, o, pair) in &self.t.partners[s] {
                let o = o as usize;
                if o > s || index[o] == NOWHERE {
                    continue;
                }
                for p in &self.pairs[pair as usize] {
                    // The energy's change per unit of the integrals.
                    let size = (mass[index[p.a]] * w.p.fmax[p.b]).min(w.p.fmax[p.a] * mass[index[p.b]]);
                    let need = self.energy_threshold / size;
                    if p.pair.bound() <= need || p.pair.bound_at(b) <= need {
                        continue;
                    }
                    let level = p.la.expect("a is derived");
                    let slot = &mut slots[index[p.a]][level];
                    if *slot == NOWHERE {
                        *slot = w.gd.len();
                        w.gd.resize(w.gd.len() + self.derived.primitives(p.a, level) * groups, [0.0; GROUP]);
                    }
                    let (from, to) = (p.order([NOWHERE, w.p.fplace[p.b]]), p.order([*slot, NOWHERE]));
                    p.pair.apply(x, &w.p.f, from, &mut w.gd, to, 0.1 * need, &mut w.p.work);
                }
            }
        }
        let mut t = vec![[0.0; GROUP]; groups];
        for (&s, slots) in w.f.shells.iter().zip(&mut slots) {
            if slots.iter().all(|&s| s == NOWHERE) {
                continue;
            }
            // A level without a pair that matters is zero.
            for level in FIRST.into_iter().filter(|&l| self.derived.exists(s, l)) {
                if slots[level] == NOWHERE {
                    slots[level] = w.gd.len();
                    w.gd.resize(w.gd.len() + self.derived.primitives(s, level) * groups, [0.0; GROUP]);
                }
            }
            let shell = &basis.shells[s];
            for (k, derivative) in self.derived.of(shell).first.iter().enumerate() {
                t.fill([0.0; GROUP]);
                derivative.dot(shell, &w.p.f[w.p.fplace[s]..], &w.gd, groups, slots, &mut t);
                for ((t, w), &a) in t.as_flattened().iter().zip(&b.w).zip(&b.atom) {
                    // Both functions of the integrals.
                    grad[3 * shell.atom + k] += 2.0 * factor * w * t;
                    grad[3 * a as usize + k] -= 2.0 * factor * w * t;
                }
            }
        }
    }

    /// The terms of Z and of the weights: `e` holds F·G.
    fn second_pass(&self, b: &Batch, z: &Mat<f64>, e: &[f64], w: &mut Local, grad: &mut [f64]) {
        let (basis, m) = (&self.t.basis, b.len());
        w.v.fill_derivatives(basis, &self.t.extents, b, 1);
        let nmu = w.v.functions.len();
        times_functions(z, &w.v, m, -2.0, &mut w.d, &mut w.u);
        add_functions(basis, b, &w.v, &w.u, grad);
        for (i, e) in e.iter().enumerate() {
            if b.w[i] == 0.0 {
                continue;
            }
            self.grid.grid.weight_derivatives(b, i, false, &mut w.weights);
            if w.weights.atoms.is_empty() {
                continue;
            }
            let zz: f64 = (0..nmu).map(|mu| w.v.x[mu * m + i] * w.u[mu * m + i]).sum();
            let we = b.w[i] * (e + 0.5 * zz);
            for (a, f) in w.weights.atoms.iter().zip(w.weights.first.chunks_exact(3)) {
                (0..3).for_each(|k| grad[3 * a + k] += we * f[k]);
            }
        }
    }
}

/// Contributions to the energy's derivatives bounded by this share of the threshold of K are left
/// out. (Benzene, naphthalene, hexane, def2-TZVP: a tenth changes the gradient by less than 1e-5
/// against a hundredth, and all of it by 1e-4.)
pub(super) const ENERGY_SHARE: f64 = 1e-1;

/// Adds F·G at every point to `e`.
pub(super) fn add_energy(basis: &Basis, f: &OnBatch, g: &OnBatch, m: usize, e: &mut [f64]) {
    for &s in f.shells.iter().filter(|&&s| g.place[s] != NOWHERE) {
        let len = basis.shells[s].nfunc() * m;
        let (f, g) = (&f.x[f.place[s] * m..][..len], &g.x[g.place[s] * m..][..len]);
        for (f, g) in f.chunks_exact(m).zip(g.chunks_exact(m)) {
            e.iter_mut().zip(f).zip(g).for_each(|((e, f), g)| *e += f * g);
        }
    }
}

/// u = `c` Z φ at the points, over the batch's functions.
pub(super) fn times_functions(z: &Mat<f64>, v: &Values, m: usize, c: f64, local: &mut Vec<f64>, u: &mut Vec<f64>) {
    let nmu = v.functions.len();
    local.clear();
    for &nu in &v.functions {
        let column = z.col_as_slice(nu);
        local.extend(v.functions.iter().map(|&mu| column[mu]));
    }
    u.resize(m * nmu, 0.0);
    matmul(
        MatMut::from_column_major_slice_mut(u, m, nmu),
        Accum::Replace,
        MatRef::from_column_major_slice(&v.x, m, nmu),
        MatRef::from_column_major_slice(local, nmu, nmu),
        c,
        Par::Seq,
    );
}

/// Adds Σ_g w u·φ^x.
pub(super) fn add_functions(basis: &Basis, b: &Batch, v: &Values, u: &[f64], grad: &mut [f64]) {
    let m = b.len();
    let mut uw = vec![0.0; m];
    let mut mu = 0;
    for &s in &v.shells {
        let shell = &basis.shells[s];
        for _ in 0..shell.nfunc() {
            uw.iter_mut().zip(&u[mu * m..]).zip(&b.w).for_each(|((o, u), w)| *o = u * w);
            for k in 0..3 {
                let d = &v.dx[k][mu * m..][..m];
                grad[3 * shell.atom + k] -= dot(&uw, d);
                for ((u, d), &a) in uw.iter().zip(d).zip(&b.atom) {
                    grad[3 * a as usize + k] += u * d;
                }
            }
            mu += 1;
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::grid::{Cells, Spec};
    use crate::input::Molecule;
    use crate::integrals::one_deriv;

    const ATOMS: [(&str, [f64; 3]); 3] =
        [("O", [0.0, 0.0, 0.2217]), ("H", [0.0, 1.4309, -0.8867]), ("H", [0.19, -1.4309, -0.8867])];
    const SPEC: Spec = Spec { radial: 20, angular: [14, 26, 50, 50, 26] };

    pub fn molecule(basis: &str, shift: Option<(usize, f64)>) -> Molecule {
        let mut xyz: Vec<[f64; 3]> = ATOMS.iter().map(|a| a.1).collect();
        if let Some((x, h)) = shift {
            xyz[x / 3][x % 3] += h;
        }
        Molecule::new(ATOMS.iter().map(|a| a.0.into()).collect(), xyz, 0, 1, basis.into()).unwrap()
    }

    /// Orbitals to differentiate at: orthonormal, of the core Hamiltonian.
    pub fn orbitals(mol: &Molecule, basis: &Basis) -> Mat<f64> {
        let x = crate::integrals::independent(&crate::integrals::overlap(basis));
        let h = x.transpose() * crate::integrals::hcore(mol, basis) * &x;
        &x * h.self_adjoint_eigen(faer::Side::Lower).unwrap().U()
    }

    pub fn grid(basis: &str, shift: Option<(usize, f64)>) -> (Molecule, ExchangeGrid) {
        grid_of(molecule(basis, shift))
    }

    pub fn grid_of(mol: Molecule) -> (Molecule, ExchangeGrid) {
        let b = Basis::new(&mol, &mol.basis).unwrap();
        let t = ExchangeGrid::on(&mol, &b, Cells::Equal, &[SPEC], 1e-13).unwrap();
        (mol, t)
    }

    /// −½ Σ κ X.
    fn energy(t: &ExchangeGrid, cs: &[Channel]) -> f64 {
        let of = |&(c, n): &Channel| {
            let d = c.subcols(0, n) * c.subcols(0, n).transpose();
            super::super::linalg::dot(&jk_snk::exchange(t, t.grid(false), &d, 1e-14), &d)
        };
        -0.5 * weight(cs.len()) * cs.iter().map(of).sum::<f64>()
    }

    pub fn full_gradient(mol: &Molecule, t: &ExchangeGrid, cs: &[Channel]) -> Vec<f64> {
        let Gradient { gradient, energy_weighted } = Exchange::new(t, 1e-14).gradient(cs, mol.natm());
        let (s1, _) = one_deriv::first(mol, &t.basis);
        gradient.iter().zip(&s1).map(|(g, s)| g - super::super::linalg::dot(&energy_weighted, s)).collect()
    }

    /// Measurement, not a test: errors of the gradient over grids, against a large one, at the orbitals
    /// of the core Hamiltonian. ARGO_DERIV_CASES as in `deriv_tests.rs`.
    #[test]
    #[ignore]
    fn exchange_gradient_over_grids() {
        for case in std::env::var("ARGO_DERIV_CASES").unwrap().split(',') {
            let (basis, file) = case.split_once(':').unwrap();
            let text = std::fs::read_to_string(file).unwrap();
            let xyz: Vec<&str> = text.lines().filter(|l| l.split_whitespace().count() == 4).collect();
            let request = crate::input::request_of(&format!("hf/{basis}"), "0 1", &xyz.join("\n"));
            let mol = request.molecule.clone();
            let route = super::super::routes::Route {
                force: &["hf.jk.df"],
                ..super::super::routes::Route::at(crate::planner::Accuracy::Chemical)
            };
            let r = route.scf(&request).0;
            in_pool(|| {
                let b = Basis::new(&mol, basis).unwrap();
                let run = |radial, angular| {
                    let t = ExchangeGrid::on(&mol, &b, Cells::Equal, &[Spec { radial, angular }], 1e-9).unwrap();
                    let start = std::time::Instant::now();
                    let g = full_gradient(&mol, &t, &r.channels());
                    (energy(&t, &r.channels()), g, t.points()[1], start.elapsed().as_secs_f64())
                };
                let exact = run(90, [194, 302, 434, 590, 590]);
                for (radial, angular) in [
                    (30, [26, 110, 194, 302, 194]),
                    (45, [26, 110, 194, 302, 194]),
                    (50, [26, 110, 194, 302, 194]),
                    (60, [26, 110, 194, 302, 194]),
                    (70, [26, 110, 194, 302, 194]),
                    (60, [50, 194, 302, 434, 302]),
                    (30, [26, 50, 110, 194, 194]),
                    (40, [26, 50, 110, 194, 194]),
                ] {
                    let (e, g, points, time) = run(radial, angular);
                    let d: Vec<f64> = g.iter().zip(&exact.1).map(|(a, b)| (a - b).abs()).collect();
                    let rms = (d.iter().map(|x| x * x).sum::<f64>() / d.len() as f64).sqrt();
                    println!(
                        "GRID {case} {radial} {angular:?}: {points} points, E {:.1e}/atom, max {:.1e} rms {rms:.1e}, {time:.2} s",
                        (e - exact.0) / mol.natm() as f64,
                        d.iter().fold(0.0f64, |m, &x| m.max(x))
                    );
                }
            });
        }
    }

    pub fn in_pool<T: Send>(f: impl FnOnce() -> T + Send) -> T {
        rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap().install(f)
    }

    /// On a grid far too coarse for the exact energy, the gradient at fixed orbitals is that of the
    /// grid's energy, for one channel and two, spherical and Cartesian functions up to f.
    #[test]
    fn exchange_gradient_is_that_of_the_grids_energy() {
        in_pool(|| {
            for (basis, occupied) in
                [("sto-3g", &[5][..]), ("cc-pvdz", &[5, 4]), ("6-31g*:cart", &[5]), ("cc-pvtz", &[5])]
            {
                let (mol, t) = grid(basis, None);
                let c = orbitals(&mol, &t.basis);
                let cs: Vec<Channel> = occupied.iter().map(|&n| (&c, n)).collect();
                let g = full_gradient(&mol, &t, &cs);
                let sum: [f64; 3] = std::array::from_fn(|k| (0..3).map(|a| g[3 * a + k]).sum());
                assert!(sum.iter().all(|s| s.abs() < 1e-9), "{basis}: not invariant to translation: {sum:?}");
                for x in [0, 2, 4, 5] {
                    let at = |h: f64| energy(&grid(basis, Some((x, h))).1, &cs);
                    let h = 2e-3;
                    let fd = (8.0 * (at(h) - at(-h)) - (at(2.0 * h) - at(-2.0 * h))) / (12.0 * h);
                    assert!((fd - g[x]).abs() < 1e-7, "{basis} {x}: {} {fd}", g[x]);
                }
            }
        });
    }
}
