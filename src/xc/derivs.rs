//! Derivatives of E_xc and of the potentials by the positions of the nuclei, at fixed density matrices: exactly those
//! of what [`Points::energy`] sums up on its grid.
//!
//! A point moves with its atom P, so that a function of atom A changes by (δ_CP − δ_CA) ∇φ when atom C moves, and its
//! weight changes with all atoms whose cells meet near it. It is enough to work out what moving functions alone would
//! change, [A] below, point by point: atom P gets the negative of their sum. Nothing is done for atoms that have no
//! function near a batch, nor a cell there.
//!
//! With Y = X D as in `matrices.rs`, the potential's field (a, b) on ρ and ∇ρ, and m points × n near functions of N
//! atoms in a batch, for each channel:
//!
//! **Gradient.** e^{[A]x} = −2 Σ_{μ∈A} ∂_xφ_μ (a Y + (b·∇X) D)_μ + (b·∇∂_xφ_μ) Y_μ. From matrices the products cost m n²
//! each, one for LDA and two for GGA; from o occupied orbitals 2 m n o in place of m n². The rest is of order m n.
//!
//! **Second derivatives.** ρ^{[A]x} = −2 Σ_{μ∈A} ∂_xφ_μ Y_μ and the like for ∇ρ need three products more, m n², made
//! atom by atom as R^{Ax} = ∂_xX_A D_A. These also give the part with D between two moving functions, 2 (S + Sᵀ) with
//! S(Ax, By) = Σ_g Σ_{ν∈B} R^{Ax}_ν (½ a ∂_yφ + b·∇∂_yφ)_ν: m n 9 N. The kernel turns the changes of the densities into
//! those of the field, m 3N, which times the changes again are a product over 9 N² m.
//!
//! **Derivatives of the potentials.** The changed fields make a matrix like the potential each: 3 N m n², the bulk of
//! all. The moving functions add six products (LDA: three), once for all atoms.

use std::ops::Range;
use std::sync::Mutex;

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatMut, MatRef, Par, Scale};

use super::matrices::{
    Change, Density, Electrons, Field, Points, add_products, add_scaled, evaluate, gather_block, gather_orbitals,
    kernel, mirrored, multiply, potential, respond, view, zeros,
};
use super::plan::atoms_together;
use super::{Functional, Order};
use crate::grid::{Batch, WeightDerivatives};
use crate::integrals::Basis;
use crate::integrals::ao_values::{second, third};
use crate::integrals::eri_grid::Values;

/// Products with the density matrix of a channel among the functions near a batch.
#[derive(Default)]
struct Products {
    /// That matrix, or occupied orbitals with so many electrons each.
    local: Vec<f64>,
    orbitals: Option<f64>,
    psi: Vec<f64>,
}

impl Products {
    fn on(&mut self, electrons: &Electrons, channel: usize, v: &Values, m: usize, least: f64) {
        match electrons {
            Electrons::Matrices(d) => {
                gather_block(&d[channel], &v.functions, &mut self.local);
                self.orbitals = None;
            }
            Electrons::Orbitals(c) => {
                gather_orbitals(v, m, &c[channel], least, &mut self.local);
                self.orbitals = Some(if c.len() == 1 { 2.0 } else { 1.0 });
            }
        }
    }

    /// x D for values `x` of all near functions at `m` points.
    fn of(&mut self, x: &[f64], m: usize, out: &mut Vec<f64>) {
        let nf = x.len() / m;
        match self.orbitals {
            _ if self.local.is_empty() => zeros(out, x.len()),
            None => multiply(view(x, m), view(&self.local, nf), out),
            Some(electrons) => {
                multiply(view(x, m), view(&self.local, nf), &mut self.psi);
                multiply(view(&self.psi, m), view(&self.local, nf).transpose(), out);
                out.iter_mut().for_each(|y| *y *= electrons);
            }
        }
    }
}

/// The atoms of functions near a batch, in ascending order, with their places among these.
fn atoms_of(basis: &Basis, shells: &[usize]) -> Vec<(usize, Range<usize>)> {
    let mut out: Vec<(usize, Range<usize>)> = Vec::new();
    let mut at = 0;
    for s in shells.iter().map(|&s| &basis.shells[s]) {
        let next = at + s.nfunc();
        match out.last_mut() {
            Some((a, places)) if *a == s.atom => places.end = next,
            _ => out.push((s.atom, at..next)),
        }
        at = next;
    }
    assert!(out.is_sorted_by(|a, b| a.0 < b.0), "shells in the order of the atoms");
    out
}

/// The columns `of` of `x`, `m` values each.
fn columns<'a>(x: &'a [f64], of: &Range<usize>, m: usize) -> &'a [f64] {
    &x[of.start * m..of.end * m]
}

/// `out` += `factor` b·Σ_μ x_jμ y_μ for the three x_j, point by point.
fn add_along(factor: f64, b: &[Vec<f64>; 3], x: [&[f64]; 3], y: &[f64], some: &mut Vec<f64>, out: &mut [f64]) {
    for (b, x) in b.iter().zip(x) {
        zeros(some, out.len());
        add_products(factor, x, y, some);
        add_products(1.0, b, some, out);
    }
}

/// Space of a core for the gradient.
#[derive(Default)]
struct First {
    values: Values,
    products: Products,
    y: Vec<Vec<f64>>,
    z: Vec<f64>,
    p: Vec<f64>,
    some: Vec<f64>,
    change: Vec<f64>,
    densities: Vec<Density>,
    fields: Vec<Field>,
    sigma: [Vec<f64>; 3],
    results: Vec<f64>,
    weights: WeightDerivatives,
}

impl Points {
    /// ∂E_xc/∂x at fixed density matrices for every coordinate x of the nuclei, atom by atom, with all that the grid
    /// changes: the exact derivative of [`Points::energy`].
    pub fn gradient(&self, functional: &Functional, electrons: Electrons) -> Vec<f64> {
        let nx = 3 * self.grid.atoms();
        let (sum, _) = crate::par::accumulate(
            self.grid.batches.len(),
            || (vec![0.0; nx], First::default()),
            |(sum, w), i| self.gradient_of_batch(functional, &electrons, &self.grid.batches[i], w, sum),
            |a, b| a.0.iter_mut().zip(b.0).for_each(|(a, b)| *a += b),
        );
        sum
    }

    fn gradient_of_batch(&self, f: &Functional, electrons: &Electrons, b: &Batch, w: &mut First, sum: &mut [f64]) {
        let (m, gradient, channels) = (b.len(), f.gradient(), electrons.channels());
        let v = &mut w.values;
        v.fill_derivatives(&self.basis, &self.extents, b, 1 + gradient as usize);
        if v.functions.is_empty() {
            return;
        }
        let (v, near) = (&*v, atoms_of(&self.basis, &v.shells));
        w.densities.resize_with(channels, Density::default);
        w.fields.resize_with(channels, Field::default);
        w.y.resize_with(channels, Vec::new);
        zeros(&mut w.change, 3 * near.len() * m);
        // The products of the density, those of its slope only after the functional: b is in the latter.
        for (c, (y, d)) in w.y.iter_mut().zip(&mut w.densities).enumerate() {
            w.products.on(electrons, c, v, m, self.extents.cutoff());
            w.products.of(&v.x, m, y);
            d.of_products(v, m, y, gradient);
        }
        evaluate(f, Order::First, Change::Density, &w.densities, &mut w.sigma, &mut w.results);
        potential(&w.results, &w.densities, &b.w, &mut w.fields);
        for (c, (y, field)) in w.y.iter().zip(&w.fields).enumerate() {
            zeros(&mut w.p, y.len());
            if gradient {
                if channels > 1 {
                    w.products.on(electrons, c, v, m, self.extents.cutoff());
                }
                zeros(&mut w.z, y.len());
                field.b.iter().zip(&v.dx).for_each(|(b, dx)| add_scaled(b, dx, &mut w.z));
                w.products.of(&w.z, m, &mut w.p);
            }
            add_scaled(&field.a, y, &mut w.p);
            for ((_, of), change) in near.iter().zip(w.change.chunks_exact_mut(3 * m)) {
                for (x, change) in change.chunks_exact_mut(m).enumerate() {
                    add_products(-2.0, columns(&v.dx[x], of, m), columns(&w.p, of, m), change);
                    if gradient {
                        let along = std::array::from_fn(|j| columns(&v.dx[second(x, j) - 1], of, m));
                        add_along(-2.0, &field.b, along, columns(y, of, m), &mut w.some, change);
                    }
                }
            }
        }
        let parents = b.parents();
        for ((atom, _), change) in near.iter().zip(w.change.chunks_exact(3 * m)) {
            for (x, change) in change.chunks_exact(m).enumerate() {
                for (parent, points) in &parents {
                    let t: f64 = change[points.clone()].iter().sum();
                    sum[3 * atom + x] += t;
                    sum[3 * parent + x] -= t;
                }
            }
        }
        for (i, (weight, e)) in b.w.iter().zip(&w.results).enumerate() {
            let e = weight * e;
            if e == 0.0 {
                continue;
            }
            self.grid.weight_derivatives(b, i, false, &mut w.weights);
            for (a, of) in w.weights.atoms.iter().zip(w.weights.first.chunks_exact(3)) {
                (0..3).for_each(|x| sum[3 * a + x] += e * of[x]);
            }
        }
    }
}

/// Changes of the field of a batch that add less than this times the cutoff of the functions to any element of a
/// potential's derivative are left out: less than the functions that are left out do.
const FIELD_SHARE: f64 = 1e-2;

/// Space of a core for the second derivatives.
#[derive(Default)]
struct Second {
    values: Values,
    weights: Vec<WeightDerivatives>,
    /// Of every channel: the density matrix among the near functions, X D, ∂X D along x, y and z.
    local: Vec<Vec<f64>>,
    y: Vec<Vec<f64>>,
    dy: [Vec<f64>; 3],
    /// ½ a ∂X + b·∇∂X, and X in the field.
    g: [Vec<f64>; 3],
    k: Vec<f64>,
    r: Vec<f64>,
    q: Vec<f64>,
    some: Vec<f64>,
    more: Vec<f64>,
    out: Vec<f64>,
    densities: Vec<Density>,
    fields: Vec<Field>,
    sigma: [Vec<f64>; 3],
    results: Vec<f64>,
    kernel: Vec<f64>,
    /// w^x/w by coordinate and point.
    of_weights: Vec<f64>,
    /// Of all channels for each coordinate of the atoms of the batch.
    changes: Vec<Density>,
    changed: Vec<Field>,
    flat: [Vec<f64>; 2],
    e: Vec<f64>,
    /// Second derivatives by these coordinates, and those of moving functions by the points' atom.
    h: Vec<f64>,
    apart: Vec<f64>,
}

/// What a pass over the grid is for.
struct Pass<'a> {
    functional: &'a Functional,
    densities: &'a [Mat<f64>],
    /// The atoms whose coordinates change the potentials, and the sums for these: by coordinate, then channel. Cores
    /// add to them in turn: that takes a hundredth of the time their parts do, and there is one of each, not one per
    /// core.
    atoms: Range<usize>,
    sums: Vec<Mutex<Mat<f64>>>,
}

impl Points {
    /// ∂²E_xc/∂x∂y at fixed density matrices for all coordinates of the nuclei, with all that the grid changes: the
    /// exact derivatives of [`Points::gradient`]. `fock` gets every coordinate, in ascending order, with the
    /// derivatives of the potentials of all channels by it; those for as many atoms at once as `memory` has bytes for
    /// (one at least) are made in a pass over the grid.
    ///
    /// Orbitals are turned into density matrices: whatever they could save is little next to the potentials.
    pub fn second_derivatives(
        &self,
        functional: &Functional,
        electrons: Electrons,
        memory: u64,
        fock: &mut dyn FnMut(usize, Vec<Mat<f64>>),
    ) -> Mat<f64> {
        let own: Vec<Mat<f64>>;
        let densities = match electrons {
            Electrons::Matrices(d) => d,
            Electrons::Orbitals(c) => {
                let each = if c.len() == 1 { 2.0 } else { 1.0 };
                own = c.iter().map(|c| c * c.transpose() * Scale(each)).collect();
                &own
            }
        };
        let (n, natoms, channels) = (self.basis.nbf, self.grid.atoms(), densities.len());
        let (nx, together) = (3 * natoms, atoms_together(n, natoms, channels, memory));
        let mut h = vec![0.0; nx * nx];
        for first in (0..natoms).step_by(together) {
            let atoms = first..natoms.min(first + together);
            let sums = (0..3 * atoms.len() * channels).map(|_| Mutex::new(Mat::zeros(n, n))).collect();
            let pass = Pass { functional, densities, atoms, sums };
            // Those of the energy come with the first pass.
            let size = if first == 0 { nx * nx } else { 0 };
            let parts = crate::par::for_each_with(
                self.grid.batches.len(),
                || (vec![0.0; size], Second::default()),
                |(h, w), i| self.second_of_batch(&pass, &self.grid.batches[i], w, h),
            );
            parts.iter().for_each(|(part, _)| h.iter_mut().zip(part).for_each(|(h, p)| *h += p));
            drop(parts);
            let mut sums = pass.sums.into_iter().map(|s| mirrored(s.into_inner().unwrap()));
            for x in 3 * pass.atoms.start..3 * pass.atoms.end {
                fock(x, sums.by_ref().take(channels).collect());
            }
        }
        Mat::from_fn(nx, nx, |i, j| 0.5 * (h[j * nx + i] + h[i * nx + j]))
    }

    /// A batch's share: of the second derivatives of the energy unless `h` is empty, and of the potentials.
    fn second_of_batch(&self, pass: &Pass, b: &Batch, w: &mut Second, h: &mut [f64]) {
        let (m, gradient, channels) = (b.len(), pass.functional.gradient(), pass.densities.len());
        let energy = !h.is_empty();
        let near = atoms_of(&self.basis, &self.extents.shells(&self.basis, b));
        if near.is_empty() {
            return;
        }
        // The atoms that anything depends on, those with functions first.
        let parents = b.parents();
        let mut atoms: Vec<usize> = near.iter().map(|a| a.0).collect();
        let mut add = |a: usize| {
            if !atoms.contains(&a) {
                atoms.push(a);
            }
        };
        parents.iter().for_each(|p| add(p.0));
        w.weights.resize_with(m.max(w.weights.len()), WeightDerivatives::default);
        for (i, of) in w.weights[..m].iter_mut().enumerate() {
            if b.w[i] == 0.0 {
                of.atoms.clear();
            } else {
                self.grid.weight_derivatives(b, i, energy, of);
            }
            of.atoms.iter().for_each(|&a| add(a));
        }
        if !energy && !atoms.iter().any(|a| pass.atoms.contains(a)) {
            return;
        }
        let place = |a: usize| atoms.iter().position(|&b| a == b).expect("listed above");
        let nl = 3 * atoms.len();
        zeros(&mut w.of_weights, nl * m);
        for (i, of) in w.weights[..m].iter().enumerate() {
            for (&a, first) in of.atoms.iter().zip(of.first.chunks_exact(3)) {
                let at = place(a);
                (0..3).for_each(|x| w.of_weights[(3 * at + x) * m + i] = first[x]);
            }
        }
        let mut v = std::mem::take(&mut w.values);
        v.fill_derivatives(&self.basis, &self.extents, b, 1 + gradient as usize + energy as usize);
        self.densities(pass, b, &v, w);
        w.changes.resize_with(w.changes.len().max(nl * channels), Density::default);
        w.changes[..nl * channels].iter_mut().for_each(|d| d.clear(m, gradient));
        // Of moving functions: by the atom of the points, 3N × 3N each.
        let nn = 3 * near.len();
        zeros(&mut w.apart, if energy { parents.len() * nn * nn } else { 0 });
        for c in 0..channels {
            self.first_changes(b, &v, &near, &parents, c, energy, w);
        }
        // The points of an atom move against all functions.
        for x in 0..3 {
            for c in 0..channels {
                let [mut rho, mut slope] = [vec![0.0; m], vec![0.0; if gradient { 3 * m } else { 0 }]];
                let sum = |to: &mut [f64], from: &[f64]| to.iter_mut().zip(from).for_each(|(t, f)| *t += f);
                for a in 0..near.len() {
                    let d = &w.changes[(3 * a + x) * channels + c];
                    sum(&mut rho, &d.rho);
                    slope.chunks_exact_mut(m).zip(&d.gradient).for_each(|(s, g)| sum(s, g));
                }
                for (parent, points) in &parents {
                    let d = &mut w.changes[(3 * place(*parent) + x) * channels + c];
                    points.clone().for_each(|p| d.rho[p] -= rho[p]);
                    for (g, s) in d.gradient.iter_mut().zip(slope.chunks_exact(m)) {
                        points.clone().for_each(|p| g[p] -= s[p]);
                    }
                }
            }
        }
        w.changed.resize_with(w.changed.len().max(nl * channels), Field::default);
        let wanted = |at: usize| energy || pass.atoms.contains(&atoms[at / 3]);
        for at in (0..nl).filter(|&at| wanted(at)) {
            let of = at * channels..(at + 1) * channels;
            respond(&w.kernel, &w.changes[of.clone()], &mut w.changed[of]);
        }
        if energy {
            self.second_changes(b, &near, &parents, &atoms, w);
            for i in 0..nl {
                for j in 0..nl {
                    let [x, y] = [i, j].map(|i| 3 * atoms[i / 3] + i % 3);
                    h[y * 3 * self.grid.atoms() + x] += w.h[j * nl + i];
                }
            }
        }
        self.potentials(pass, b, &v, &near, &parents, &atoms, w);
        w.values = v;
    }

    /// Densities, potential and kernel.
    fn densities(&self, pass: &Pass, b: &Batch, v: &Values, w: &mut Second) {
        let (m, nf, gradient) = (b.len(), v.functions.len(), pass.functional.gradient());
        let channels = pass.densities.len();
        w.local.resize_with(channels, Vec::new);
        w.y.resize_with(channels, Vec::new);
        w.densities.resize_with(channels, Density::default);
        w.fields.resize_with(channels, Field::default);
        for (c, d) in pass.densities.iter().enumerate() {
            gather_block(d, &v.functions, &mut w.local[c]);
            multiply(view(&v.x, m), view(&w.local[c], nf), &mut w.y[c]);
            w.densities[c].of_products(v, m, &w.y[c], gradient);
        }
        evaluate(pass.functional, Order::Second, Change::Density, &w.densities, &mut w.sigma, &mut w.results);
        kernel(&w.densities, &w.results, &b.w, &mut w.kernel);
        potential(&w.results, &w.densities, &b.w, &mut w.fields);
    }

    /// The first changes of the density of a channel with moving functions, and for the `energy` what only these change
    /// to second order.
    #[allow(clippy::too_many_arguments)]
    fn first_changes(
        &self,
        b: &Batch,
        v: &Values,
        near: &[(usize, Range<usize>)],
        parents: &[(usize, Range<usize>)],
        c: usize,
        energy: bool,
        w: &mut Second,
    ) {
        let (m, nf, channels) = (b.len(), v.functions.len(), w.y.len());
        let gradient = !w.densities[0].gradient[0].is_empty();
        let nn = 3 * near.len();
        let (field, y, local) = (&w.fields[c], &w.y[c], view(&w.local[c], nf));
        if energy {
            for (k, g) in w.g.iter_mut().enumerate() {
                zeros(g, m * nf);
                add_scaled(&field.a, &v.dx[k], g);
                g.iter_mut().for_each(|g| *g *= 0.5);
                if gradient {
                    field.b.iter().enumerate().for_each(|(j, b)| add_scaled(b, &v.dx[second(k, j) - 1], g));
                }
            }
            w.dy.iter_mut().for_each(|d| zeros(d, if gradient { m * nf } else { 0 }));
            for (i, (_, own)) in near.iter().enumerate() {
                for k in 0..3 {
                    let rows = local.subrows(own.start, own.len());
                    multiply(view(columns(&v.dx[k], own, m), m), rows, &mut w.r);
                    w.dy[k].iter_mut().zip(&w.r).for_each(|(d, r)| *d += r);
                    for (j, (_, other)) in near.iter().enumerate() {
                        for l in 0..3 {
                            zeros(&mut w.some, m);
                            add_products(2.0, columns(&w.r, other, m), columns(&w.g[l], other, m), &mut w.some);
                            for ((_, points), h) in parents.iter().zip(w.apart.chunks_exact_mut(nn * nn)) {
                                let t: f64 = w.some[points.clone()].iter().sum();
                                h[(3 * i + k) * nn + 3 * j + l] += t;
                                h[(3 * j + l) * nn + 3 * i + k] += t;
                            }
                        }
                    }
                }
            }
        } else if gradient {
            w.dy.iter_mut().zip(&v.dx).for_each(|(d, dx)| multiply(view(dx, m), local, d));
        }
        for (i, (_, own)) in near.iter().enumerate() {
            let y = columns(y, own, m);
            for k in 0..3 {
                let change = &mut w.changes[(3 * i + k) * channels + c];
                let dx = columns(&v.dx[k], own, m);
                add_products(-2.0, dx, y, &mut change.rho);
                for (j, g) in change.gradient.iter_mut().enumerate().filter(|_| gradient) {
                    add_products(-2.0, columns(&v.dx[second(k, j) - 1], own, m), y, g);
                    add_products(-2.0, dx, columns(&w.dy[j], own, m), g);
                }
            }
        }
        if !energy {
            return;
        }
        // Both changes in the same function: 2 Σ ∂∂φ (a Y + b·∇X D) + (b·∇∂∂φ) Y.
        zeros(&mut w.q, m * nf);
        add_scaled(&field.a, y, &mut w.q);
        field.b.iter().zip(&w.dy).filter(|_| gradient).for_each(|(b, dy)| add_scaled(b, dy, &mut w.q));
        for (i, (_, own)) in near.iter().enumerate() {
            for (k, l) in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)] {
                zeros(&mut w.some, m);
                add_products(2.0, columns(&v.dx[second(k, l) - 1], own, m), columns(&w.q, own, m), &mut w.some);
                if gradient {
                    let along = std::array::from_fn(|j| columns(&v.dx[third(k, l, j) - 1], own, m));
                    add_along(2.0, &field.b, along, columns(y, own, m), &mut w.more, &mut w.some);
                }
                for ((_, points), h) in parents.iter().zip(w.apart.chunks_exact_mut(nn * nn)) {
                    let t: f64 = w.some[points.clone()].iter().sum();
                    h[(3 * i + k) * nn + 3 * i + l] += t;
                    if k != l {
                        h[(3 * i + l) * nn + 3 * i + k] += t;
                    }
                }
            }
        }
    }

    /// The second derivatives of the energy by the coordinates of `atoms`, from the changes of densities and fields.
    fn second_changes(
        &self,
        b: &Batch,
        near: &[(usize, Range<usize>)],
        parents: &[(usize, Range<usize>)],
        atoms: &[usize],
        w: &mut Second,
    ) {
        let (m, channels, nl, nn) = (b.len(), w.y.len(), 3 * atoms.len(), 3 * near.len());
        let place = |a: usize| atoms.iter().position(|&b| a == b).expect("one of them");
        // The kernel between two changes.
        let [fields, changes] = &mut w.flat;
        fields.clear();
        changes.clear();
        for f in &w.changed[..nl * channels] {
            [&f.a, &f.b[0], &f.b[1], &f.b[2]].iter().for_each(|x| fields.extend_from_slice(x));
        }
        for d in &w.changes[..nl * channels] {
            [&d.rho, &d.gradient[0], &d.gradient[1], &d.gradient[2]].iter().for_each(|x| changes.extend_from_slice(x));
        }
        let rows = fields.len() / nl;
        multiply(view(fields, rows).transpose(), view(changes, rows), &mut w.h);
        // A change of the weight with one of the energy density, twice.
        zeros(&mut w.e, nl * m);
        for (at, e) in w.e.chunks_exact_mut(m).enumerate() {
            for (d, f) in w.changes[at * channels..].iter().zip(&w.fields) {
                add_products(1.0, &d.rho, &f.a, e);
                d.gradient
                    .iter()
                    .zip(&f.b)
                    .filter(|(g, _)| !g.is_empty())
                    .for_each(|(g, b)| add_products(1.0, g, b, e));
            }
        }
        multiply(view(&w.of_weights, m).transpose(), view(&w.e, m), &mut w.out);
        for i in 0..nl {
            (0..nl).for_each(|j| w.h[j * nl + i] += w.out[j * nl + i] + w.out[i * nl + j]);
        }
        for (i, of) in w.weights[..m].iter().enumerate() {
            let (e, n) = (b.w[i] * w.results[i], of.first.len());
            if of.atoms.is_empty() || e == 0.0 {
                continue;
            }
            let at: Vec<usize> = of.atoms.iter().flat_map(|&a| [0, 1, 2].map(|x| 3 * place(a) + x)).collect();
            for x in 0..n {
                (0..n).for_each(|y| w.h[at[y] * nl + at[x]] += e * of.second[x * n + y]);
            }
        }
        // Moving functions, against which the points move.
        for ((parent, _), apart) in parents.iter().zip(w.apart.chunks_exact(nn * nn)) {
            let p = 3 * place(*parent);
            for i in 0..nn {
                for j in 0..nn {
                    let (t, pi, pj) = (apart[j * nn + i], p + i % 3, p + j % 3);
                    w.h[j * nl + i] += t;
                    w.h[j * nl + pi] -= t;
                    w.h[pj * nl + i] -= t;
                    w.h[pj * nl + pi] += t;
                }
            }
        }
    }

    /// Adds the derivatives of the potentials by the coordinates of the atoms of this pass.
    #[allow(clippy::too_many_arguments)]
    fn potentials(
        &self,
        pass: &Pass,
        b: &Batch,
        v: &Values,
        near: &[(usize, Range<usize>)],
        parents: &[(usize, Range<usize>)],
        atoms: &[usize],
        w: &mut Second,
    ) {
        let (m, nf, channels) = (b.len(), v.functions.len(), w.y.len());
        let gradient = pass.functional.gradient();
        let sum = |atom: usize, x: usize, c: usize| {
            pass.sums[(3 * (atom - pass.atoms.start) + x) * channels + c].lock().unwrap()
        };
        // The largest function at every point, and the largest first derivative.
        let largest = |x: &[&Vec<f64>]| {
            let mut out = vec![0.0f64; m];
            for x in x.iter().flat_map(|x| x.chunks_exact(m)) {
                out.iter_mut().zip(x).for_each(|(o, x)| *o = o.max(x.abs()));
            }
            out
        };
        let (most, steepest) = (largest(&[&v.x]), largest(&[&v.dx[0], &v.dx[1], &v.dx[2]]));
        for (at, &atom) in atoms.iter().enumerate().filter(|a| pass.atoms.contains(a.1)) {
            for x in 0..3 {
                let of_weight = &w.of_weights[(3 * at + x) * m..][..m];
                for c in 0..channels {
                    let (field, potential) = (&mut w.changed[(3 * at + x) * channels + c], &w.fields[c]);
                    add_products(1.0, of_weight, &potential.a, &mut field.a);
                    let slopes = field.b.iter_mut().zip(&potential.b).filter(|_| gradient);
                    slopes.for_each(|(f, p)| add_products(1.0, of_weight, p, f));
                    let mut bound: f64 = field.a.iter().zip(&most).map(|(a, x)| a.abs() * x * x).sum();
                    for f in &field.b {
                        let each = f.iter().zip(&most).zip(&steepest).map(|((b, x), d)| 2.0 * b.abs() * x * d);
                        bound += each.sum::<f64>();
                    }
                    if bound <= FIELD_SHARE * self.extents.cutoff() {
                        continue;
                    }
                    field.matrix(v, &mut w.r, &mut w.out);
                    field.scatter(v, &w.out, &mut sum(atom, x, c));
                }
            }
        }
        // The potential between moving functions, W = Σ_g ∂φ_μ (a + b·∇) φ_ν + (b·∇∂φ_μ) φ_ν with its transpose. Points
        // that move need all of W, functions only their rows.
        let own: Vec<&(usize, Range<usize>)> = near.iter().filter(|a| pass.atoms.contains(&a.0)).collect();
        let rows = own.first().map_or(0..0, |a| a.1.start..own[own.len() - 1].1.end);
        for c in 0..channels {
            let field = &w.fields[c];
            zeros(&mut w.k, m * nf);
            add_scaled(&field.a, &v.x, &mut w.k);
            field.b.iter().zip(&v.dx).filter(|_| gradient).for_each(|(b, dx)| add_scaled(b, dx, &mut w.k));
            for x in 0..3 {
                if gradient {
                    zeros(&mut w.q, m * nf);
                    field.b.iter().enumerate().for_each(|(j, b)| add_scaled(b, &v.dx[second(x, j) - 1], &mut w.q));
                }
                // The rows of all points together.
                zeros(&mut w.some, rows.len() * nf);
                for (parent, points) in parents {
                    let moves = pass.atoms.contains(parent);
                    let of = if moves { 0..nf } else { rows.clone() };
                    if of.is_empty() {
                        continue;
                    }
                    zeros(&mut w.out, of.len() * nf);
                    add_overlap(&v.dx[x], &w.k, m, points, &of, &mut w.out);
                    if gradient {
                        add_overlap(&w.q, &v.x, m, points, &of, &mut w.out);
                    }
                    let skip = rows.start - of.start;
                    for (to, from) in w.some.chunks_exact_mut(rows.len().max(1)).zip(w.out.chunks_exact(of.len())) {
                        to.iter_mut().zip(&from[skip..]).for_each(|(t, f)| *t += f);
                    }
                    if moves {
                        let mut sum = sum(*parent, x, c);
                        for (j, &nu) in v.functions.iter().enumerate() {
                            let column = sum.col_as_slice_mut(nu);
                            for (i, &mu) in v.functions.iter().enumerate().skip(j) {
                                column[mu] += w.out[j * nf + i] + w.out[i * nf + j];
                            }
                        }
                    }
                }
                for (atom, of) in &own {
                    let mut sum = sum(*atom, x, c);
                    for (j, &nu) in v.functions.iter().enumerate() {
                        for i in of.clone() {
                            let (mu, t) = (v.functions[i], w.some[j * rows.len() + i - rows.start]);
                            sum[(mu.max(nu), mu.min(nu))] -= if mu == nu { 2.0 * t } else { t };
                        }
                    }
                }
            }
        }
    }
}

/// `out` += Σ_g x_gμ y_gν over the points `points` of the `m` of a batch, for the functions μ in `rows` and all ν.
fn add_overlap(x: &[f64], y: &[f64], m: usize, points: &Range<usize>, rows: &Range<usize>, out: &mut [f64]) {
    let of = |x| -> MatRef<f64> { view(x, m).subrows(points.start, points.len()) };
    let (x, y) = (of(columns(x, rows, m)), of(y));
    let to = MatMut::from_column_major_slice_mut(out, rows.len(), y.ncols());
    matmul(to, Accum::Add, x.transpose(), y, 1.0, Par::Seq);
}
