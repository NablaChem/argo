//! Energies, potentials and responses of functionals in a basis set, integrated on a grid.
//!
//! There is one channel for a closed shell, with the density of all electrons, and two for an open one, α and β.
//! Two algorithms give the density on a batch of points, by what the electrons are given as ([`Electrons`]):
//!
//! - density matrices: Y = X D over the functions X near the batch, points × near functions²;
//! - occupied orbitals: ψ = X C, and for gradients Y = ψ Cᵀ, points × near functions × occupied orbitals.
//!
//! With them ρ = Σ_μ X Y (or Σ_i ψ²) and ∇ρ = 2 Σ_μ ∇X Y. Whatever the functional, it acts on a density by a [`Field`]:
//! a change δD changes the integral by Σ_g (a δρ + b·∇δρ). So everything has the matrix Σ_g a φφ + b·∇(φφ), the
//! potential as well as the [`Response`] of it, which again comes in two ways: for density matrices in full, or for the
//! changes of occupied orbitals only the columns that an orbital response needs, without a step that is quadratic in
//! the near functions.

use std::borrow::Cow;
use std::ops::Range;

use faer::linalg::matmul::{matmul, triangular};
use faer::{Accum, Mat, MatMut, MatRef, Par};

use super::plan::{Work, cutoff, spec, steps};
use super::{Functional, Order, closed, open};
use crate::grid::{Batch, Grid, Spec};
use crate::input::Molecule;
use crate::integrals::Basis;
use crate::integrals::ao_values::Extents;
use crate::integrals::eri_grid::Values;
use crate::planner::Accuracy;

/// A grid and the functions of a basis set on it.
pub struct Points {
    pub basis: Basis,
    pub grid: Grid,
    pub(super) extents: Extents,
    /// The same on a coarser grid, for the way to a solution on this one (`ks/coarse.rs`).
    pub coarse: Option<std::sync::Arc<Points>>,
}

/// The electrons of every channel: one for a closed shell, α and β for an open one.
#[derive(Clone, Copy)]
pub enum Electrons<'a> {
    /// Density matrices, of all electrons of the channel.
    Matrices(&'a [Mat<f64>]),
    /// Occupied orbitals, functions × orbitals: with two electrons each in a closed shell, one in an open one.
    Orbitals(&'a [Mat<f64>]),
}

/// [`Electrons`] that own their matrices.
#[derive(Clone, Debug)]
pub enum Held {
    Matrices(Vec<Mat<f64>>),
    Orbitals(Vec<Mat<f64>>),
}

impl From<Electrons<'_>> for Held {
    fn from(electrons: Electrons) -> Held {
        match electrons {
            Electrons::Matrices(d) => Held::Matrices(d.to_vec()),
            Electrons::Orbitals(c) => Held::Orbitals(c.to_vec()),
        }
    }
}

impl Held {
    pub fn electrons(&self) -> Electrons<'_> {
        match self {
            Held::Matrices(d) => Electrons::Matrices(d),
            Held::Orbitals(c) => Electrons::Orbitals(c),
        }
    }

    fn matrices(&self) -> &[Mat<f64>] {
        match self {
            Held::Matrices(m) | Held::Orbitals(m) => m,
        }
    }

    /// Basis functions.
    pub fn functions(&self) -> usize {
        self.matrices()[0].nrows()
    }

    /// Orbitals of every channel (of a density matrix: at most).
    pub fn occupied(&self) -> Vec<usize> {
        self.matrices().iter().map(|m| m.ncols()).collect()
    }
}

/// What a functional gives for a density.
#[derive(Clone, Debug)]
pub struct Xc {
    /// E_xc, without exact exchange.
    pub energy: f64,
    /// The density integrated on the grid, per channel: how far it is from the number of electrons tells how good the
    /// grid is.
    pub electrons: Vec<f64>,
    /// ∂E/∂D of every channel.
    pub potentials: Vec<Mat<f64>>,
}

/// Which change of a closed shell a response is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Change {
    /// The densities of the channels themselves.
    Density,
    /// The difference D_α − D_β of a closed shell, as for triplets: the response is that of the α electrons, and that
    /// of the β electrons is its negative.
    Spin,
}

/// Density of a channel on a batch, and its gradient.
#[derive(Default)]
pub(super) struct Density {
    pub(super) rho: Vec<f64>,
    pub(super) gradient: [Vec<f64>; 3],
}

/// What acts on a density and its gradient, with the weights of the points: Σ_g a ρ + b·∇ρ.
#[derive(Default)]
pub(super) struct Field {
    pub(super) a: Vec<f64>,
    pub(super) b: [Vec<f64>; 3],
}

/// Space of a core.
#[derive(Default)]
struct Scratch {
    values: Values,
    local: Vec<f64>,
    /// Points × functions, and points × orbitals.
    y: Vec<f64>,
    psi: Vec<f64>,
    z: Vec<f64>,
    out: Vec<f64>,
    densities: Vec<Density>,
    changes: Vec<Density>,
    fields: Vec<Field>,
    sigma: [Vec<f64>; 3],
    results: Vec<f64>,
    kernel: Vec<f64>,
}

pub(super) fn view(x: &[f64], rows: usize) -> MatRef<'_, f64> {
    MatRef::from_column_major_slice(x, rows, x.len() / rows.max(1))
}

/// a b, into `out`.
pub(super) fn multiply(a: MatRef<f64>, b: MatRef<f64>, out: &mut Vec<f64>) {
    out.resize(a.nrows() * b.ncols(), 0.0);
    let to = MatMut::from_column_major_slice_mut(out, a.nrows(), b.ncols());
    matmul(to, Accum::Replace, a, b, 1.0, Par::Seq);
}

/// `out`_p = `factor` Σ_k x_pk y_pk (added to it) over the columns of `x` and `y`, each of as many values as `out`.
pub(super) fn add_products(factor: f64, x: &[f64], y: &[f64], out: &mut [f64]) {
    let m = out.len().max(1);
    for (x, y) in x.chunks_exact(m).zip(y.chunks_exact(m)) {
        for ((o, x), y) in out.iter_mut().zip(x).zip(y) {
            *o += factor * x * y;
        }
    }
}

/// `out` += every column of `x` times `factor`, point by point.
pub(super) fn add_scaled(factor: &[f64], x: &[f64], out: &mut [f64]) {
    let m = factor.len();
    for (x, o) in x.chunks_exact(m).zip(out.chunks_exact_mut(m)) {
        for ((o, x), f) in o.iter_mut().zip(x).zip(factor) {
            *o += f * x;
        }
    }
}

pub(super) fn zeros(out: &mut Vec<f64>, n: usize) {
    out.clear();
    // No more than the largest batch takes: growing by doubling would.
    out.reserve_exact(n);
    out.resize(n, 0.0);
}

/// The rows `functions` of `c`, and of its columns those that `keep`.
fn gather(c: &Mat<f64>, functions: &[usize], keep: impl Fn(&[f64]) -> bool, out: &mut Vec<f64>) {
    out.clear();
    for j in 0..c.ncols() {
        let (start, column) = (out.len(), c.col_as_slice(j));
        out.extend(functions.iter().map(|&i| column[i]));
        if !keep(&out[start..]) {
            out.truncate(start);
        }
    }
}

/// The rows and columns `functions` of `d`.
pub(super) fn gather_block(d: &Mat<f64>, functions: &[usize], out: &mut Vec<f64>) {
    out.clear();
    for &j in functions {
        let column = d.col_as_slice(j);
        out.extend(functions.iter().map(|&i| column[i]));
    }
}

/// The coefficients of the orbitals `c` in the functions near a batch, without orbitals that stay below `least` on it.
pub(super) fn gather_orbitals(v: &Values, m: usize, c: &Mat<f64>, least: f64, out: &mut Vec<f64>) {
    let largest: Vec<f64> = v.x.chunks_exact(m).map(|x| x.iter().fold(0.0, |a, x| x.abs().max(a))).collect();
    let bound = |c: &[f64]| c.iter().zip(&largest).map(|(c, x)| c.abs() * x).sum::<f64>();
    gather(c, &v.functions, |c| bound(c) > least, out);
}

impl Density {
    pub(super) fn clear(&mut self, m: usize, gradient: bool) {
        zeros(&mut self.rho, m);
        self.gradient.iter_mut().for_each(|g| zeros(g, if gradient { m } else { 0 }));
    }

    /// Those of the symmetric matrix `d`.
    fn of_matrix(
        &mut self,
        v: &Values,
        m: usize,
        d: &Mat<f64>,
        gradient: bool,
        local: &mut Vec<f64>,
        y: &mut Vec<f64>,
    ) {
        self.clear(m, gradient);
        let (nf, x) = (v.functions.len(), view(&v.x, m));
        gather_block(d, &v.functions, local);
        if gradient {
            multiply(x, view(local, nf), y);
            add_products(1.0, &v.x, y, &mut self.rho);
            self.slope(v, y);
        } else {
            // ρ = 2 Σ X (X L), D = L + Lᵀ: half the work.
            (0..nf).for_each(|i| local[i * nf + i] *= 0.5);
            y.resize(m * nf, 0.0);
            triangular::matmul(
                MatMut::from_column_major_slice_mut(y, m, nf),
                triangular::BlockStructure::Rectangular,
                Accum::Replace,
                x,
                triangular::BlockStructure::Rectangular,
                view(local, nf),
                triangular::BlockStructure::TriangularLower,
                1.0,
                Par::Seq,
            );
            add_products(2.0, &v.x, y, &mut self.rho);
        }
    }

    /// Those of the orbitals `c` with `electrons` each, leaving out orbitals that stay below `least` on the batch.
    #[allow(clippy::too_many_arguments)]
    fn of_orbitals(
        &mut self,
        v: &Values,
        m: usize,
        (c, electrons): (&Mat<f64>, f64),
        least: f64,
        gradient: bool,
        (local, psi, y): (&mut Vec<f64>, &mut Vec<f64>, &mut Vec<f64>),
    ) {
        self.clear(m, gradient);
        let nf = v.functions.len();
        gather_orbitals(v, m, c, least, local);
        if local.is_empty() {
            return;
        }
        multiply(view(&v.x, m), view(local, nf), psi);
        add_products(electrons, psi, psi, &mut self.rho);
        if gradient {
            multiply(view(psi, m), view(local, nf).transpose(), y);
            y.iter_mut().for_each(|y| *y *= electrons);
            self.slope(v, y);
        }
    }

    /// Those of Y = X D.
    pub(super) fn of_products(&mut self, v: &Values, m: usize, y: &[f64], gradient: bool) {
        self.clear(m, gradient);
        add_products(1.0, &v.x, y, &mut self.rho);
        if gradient {
            self.slope(v, y);
        }
    }

    /// ∇ρ += 2 Σ_μ ∇φ_μ Y_μ.
    fn slope(&mut self, v: &Values, y: &[f64]) {
        for (g, dx) in self.gradient.iter_mut().zip(&v.dx) {
            add_products(2.0, dx, y, g);
        }
    }
}

/// Products of two gradients at every point.
fn dot(a: &[Vec<f64>; 3], b: &[Vec<f64>; 3], out: &mut Vec<f64>) {
    zeros(out, a[0].len());
    a.iter().zip(b).for_each(|(a, b)| add_products(1.0, a, b, out));
}

/// Results of the functional for the densities of all channels, [`Order::closed`] or [`Order::open`] of them, or the
/// kernel of triplets.
pub(super) fn evaluate(
    f: &Functional,
    order: Order,
    change: Change,
    densities: &[Density],
    sigma: &mut [Vec<f64>; 3],
    out: &mut Vec<f64>,
) {
    let m = densities[0].rho.len();
    match densities {
        [d] => {
            dot(&d.gradient, &d.gradient, &mut sigma[0]);
            out.resize(order.closed() * m, 0.0);
            match change {
                Change::Density => f.closed(order, &d.rho, &sigma[0], out),
                Change::Spin => f.triplet(&d.rho, &sigma[0], out),
            }
        }
        [a, b] => {
            let [aa, ab, bb] = sigma;
            dot(&a.gradient, &a.gradient, aa);
            dot(&a.gradient, &b.gradient, ab);
            dot(&b.gradient, &b.gradient, bb);
            out.resize(order.open() * m, 0.0);
            f.open(order, [&a.rho, &b.rho], [aa, ab, bb], out);
        }
        _ => unreachable!("one or two channels"),
    }
}

impl Field {
    pub(super) fn clear(&mut self, m: usize, gradient: bool) {
        zeros(&mut self.a, m);
        self.b.iter_mut().for_each(|b| zeros(b, if gradient { m } else { 0 }));
    }

    /// Σ_g a φ_μ φ_ν + b·∇(φ_μ φ_ν), added to the lower triangle of `sum`.
    fn add_matrix(&self, v: &Values, z: &mut Vec<f64>, out: &mut Vec<f64>, sum: &mut Mat<f64>) {
        self.matrix(v, z, out);
        self.scatter(v, out, sum);
    }

    /// That matrix over the near functions, into `out`, the way [`Field::scatter`] takes it.
    pub(super) fn matrix(&self, v: &Values, z: &mut Vec<f64>, out: &mut Vec<f64>) {
        let (m, nf) = (self.a.len(), v.functions.len());
        zeros(z, m * nf);
        add_scaled(&self.a, &v.x, z);
        let gradient = !self.b[0].is_empty();
        if gradient {
            // Z = ½ a X + b·∇X, and the matrix is Xᵀ Z and its transpose.
            z.iter_mut().for_each(|z| *z *= 0.5);
            self.b.iter().zip(&v.dx).for_each(|(b, dx)| add_scaled(b, dx, z));
            multiply(view(&v.x, m).transpose(), view(z, m), out);
        } else {
            out.resize(nf * nf, 0.0);
            triangular::matmul(
                MatMut::from_column_major_slice_mut(out, nf, nf),
                triangular::BlockStructure::TriangularLower,
                Accum::Replace,
                view(&v.x, m).transpose(),
                triangular::BlockStructure::Rectangular,
                view(z, m),
                triangular::BlockStructure::Rectangular,
                1.0,
                Par::Seq,
            );
        }
    }

    pub(super) fn scatter(&self, v: &Values, out: &[f64], sum: &mut Mat<f64>) {
        let (nf, gradient) = (v.functions.len(), !self.b[0].is_empty());
        // The functions are in ascending order.
        for (j, &nu) in v.functions.iter().enumerate() {
            let column = sum.col_as_slice_mut(nu);
            for (i, &mu) in v.functions.iter().enumerate().skip(j) {
                column[mu] += out[j * nf + i] + if gradient { out[i * nf + j] } else { 0.0 };
            }
        }
    }
}

/// The matrix whose lower triangle this is.
pub(super) fn mirrored(mut a: Mat<f64>) -> Mat<f64> {
    for j in 0..a.ncols() {
        for i in 0..j {
            a[(i, j)] = a[(j, i)];
        }
    }
    a
}

/// Per point: the kernel of a functional with all that belongs to the density it is taken at, weights included.
fn kernel_values(channels: usize, gradient: bool) -> usize {
    match (channels, gradient) {
        (1, false) => 1,
        (1, true) => 7,
        (_, false) => 3,
        (_, true) => 24,
    }
}

/// Places of the second derivatives in the upper triangle over (ρα, ρβ, σαα, σαβ, σββ), row by row, from the first one.
const SECOND: [[usize; 5]; 5] = {
    use open::*;
    let mut t = [
        [A_A, A_B, A_AA, A_AB, A_BB],
        [A_B, B_B, B_AA, B_AB, B_BB],
        [A_AA, B_AA, AA_AA, AA_AB, AA_BB],
        [A_AB, B_AB, AA_AB, AB_AB, AB_BB],
        [A_BB, B_BB, AA_BB, AB_BB, BB_BB],
    ];
    let mut i = 0;
    while i < 25 {
        t[i / 5][i % 5] -= A_A;
        i += 1;
    }
    t
};

/// The kernel at the points of a batch, [`kernel_values`] arrays: for gradients those of the density of each channel
/// and the first derivatives by σ, then the second derivatives.
pub(super) fn kernel(densities: &[Density], results: &[f64], w: &[f64], out: &mut Vec<f64>) {
    let m = w.len();
    out.clear();
    let gradient = !densities[0].gradient[0].is_empty();
    let (first, second) = match densities.len() {
        1 => (closed::S..closed::RR, closed::RR..closed::SS + 1),
        _ => (open::AA..open::A_A, open::A_A..open::BB_BB + 1),
    };
    let mut weighted = |k: Range<usize>| {
        for r in results[k.start * m..k.end * m].chunks_exact(m) {
            out.extend(r.iter().zip(w).map(|(r, w)| r * w));
        }
    };
    if gradient {
        weighted(first);
        weighted(second);
        densities.iter().flat_map(|d| &d.gradient).for_each(|g| out.extend_from_slice(g));
    } else {
        weighted(second.start..second.start + kernel_values(densities.len(), false));
    }
}

/// What the kernel makes of changes of the densities of all channels.
pub(super) fn respond(kernel: &[f64], changes: &[Density], fields: &mut [Field]) {
    let m = changes[0].rho.len();
    let gradient = !changes[0].gradient[0].is_empty();
    fields.iter_mut().for_each(|f| f.clear(m, gradient));
    let k = |i: usize, p: usize| kernel[i * m + p];
    match (changes, fields) {
        ([d], [f]) if !gradient => {
            for p in 0..m {
                f.a[p] = k(0, p) * d.rho[p];
            }
        }
        ([d], [f]) => {
            for p in 0..m {
                let r: [f64; 3] = std::array::from_fn(|x| k(4 + x, p));
                let s: [f64; 3] = std::array::from_fn(|x| d.gradient[x][p]);
                let g = 2.0 * (r[0] * s[0] + r[1] * s[1] + r[2] * s[2]);
                f.a[p] = k(1, p) * d.rho[p] + k(2, p) * g;
                let along = 2.0 * (k(2, p) * d.rho[p] + k(3, p) * g);
                (0..3).for_each(|x| f.b[x][p] = along * r[x] + 2.0 * k(0, p) * s[x]);
            }
        }
        ([a, b], [fa, fb]) if !gradient => {
            for p in 0..m {
                let (da, db) = (a.rho[p], b.rho[p]);
                fa.a[p] = k(0, p) * da + k(1, p) * db;
                fb.a[p] = k(1, p) * da + k(2, p) * db;
            }
        }
        ([a, b], [fa, fb]) => {
            for p in 0..m {
                let [ra, rb]: [[f64; 3]; 2] = [18, 21].map(|at| std::array::from_fn(|x| k(at + x, p)));
                let [sa, sb]: [[f64; 3]; 2] = [a, b].map(|d| std::array::from_fn(|x| d.gradient[x][p]));
                let dot = |a: &[f64; 3], b: &[f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
                let change =
                    [a.rho[p], b.rho[p], 2.0 * dot(&ra, &sa), dot(&ra, &sb) + dot(&rb, &sa), 2.0 * dot(&rb, &sb)];
                let d: [f64; 5] =
                    std::array::from_fn(|i| (0..5).map(|j| k(3 + SECOND[i][j], p) * change[j]).sum::<f64>());
                let (aa, ab, bb) = (k(0, p), k(1, p), k(2, p));
                (fa.a[p], fb.a[p]) = (d[0], d[1]);
                for x in 0..3 {
                    fa.b[x][p] = 2.0 * (d[2] * ra[x] + aa * sa[x]) + d[3] * rb[x] + ab * sb[x];
                    fb.b[x][p] = 2.0 * (d[4] * rb[x] + bb * sb[x]) + d[3] * ra[x] + ab * sa[x];
                }
            }
        }
        _ => unreachable!("one or two channels"),
    }
}

/// The potential of the functional from its first derivatives.
pub(super) fn potential(results: &[f64], densities: &[Density], w: &[f64], fields: &mut [Field]) {
    let m = w.len();
    let gradient = !densities[0].gradient[0].is_empty();
    fields.iter_mut().for_each(|f| f.clear(m, gradient));
    let r = |k: usize, p: usize| results[k * m + p] * w[p];
    match (densities, fields) {
        ([d], [f]) => {
            (0..m).for_each(|p| f.a[p] = r(closed::R, p));
            for (b, g) in f.b.iter_mut().zip(&d.gradient) {
                b.iter_mut().zip(g).enumerate().for_each(|(p, (b, g))| *b = 2.0 * r(closed::S, p) * g);
            }
        }
        (both, fields) => {
            for (c, f) in fields.iter_mut().enumerate() {
                let (own, other) = (&both[c], &both[1 - c]);
                let (by_rho, by_own) = ([open::A, open::B][c], [open::AA, open::BB][c]);
                (0..m).for_each(|p| f.a[p] = r(by_rho, p));
                for (b, (g, h)) in f.b.iter_mut().zip(own.gradient.iter().zip(&other.gradient)) {
                    for p in 0..b.len() {
                        b[p] = 2.0 * r(by_own, p) * g[p] + r(open::AB, p) * h[p];
                    }
                }
            }
        }
    }
}

impl Electrons<'_> {
    pub fn channels(&self) -> usize {
        match self {
            Electrons::Matrices(d) => d.len(),
            Electrons::Orbitals(c) => c.len(),
        }
    }

    fn on_batch(&self, v: &Values, m: usize, least: f64, gradient: bool, w: &mut Scratch) {
        let channels = self.channels();
        w.densities.resize_with(channels, Density::default);
        for (c, out) in w.densities.iter_mut().enumerate() {
            match self {
                Electrons::Matrices(d) => out.of_matrix(v, m, &d[c], gradient, &mut w.local, &mut w.y),
                Electrons::Orbitals(o) => {
                    let orbitals = (&o[c], if channels == 1 { 2.0 } else { 1.0 });
                    out.of_orbitals(v, m, orbitals, least, gradient, (&mut w.local, &mut w.psi, &mut w.y));
                }
            }
        }
    }
}

/// Room for sums of so many matrices on every core.
fn matrices(rows: usize, cols: &[usize]) -> Vec<Mat<f64>> {
    cols.iter().map(|&c| Mat::zeros(rows, c)).collect()
}

fn add(a: &mut [Mat<f64>], b: &[Mat<f64>]) {
    a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
}

impl std::fmt::Debug for Points {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{} points for {}", self.grid.points, self.basis.name)
    }
}

impl Points {
    /// The grid of an accuracy level.
    pub fn new(mol: &Molecule, basis: &Basis, accuracy: Accuracy) -> Points {
        Points::on(mol, basis, spec(accuracy), cutoff(accuracy))
    }

    /// The grid `spec`; basis functions count as far as they exceed `cutoff`.
    pub fn on(mol: &Molecule, basis: &Basis, spec: Spec, cutoff: f64) -> Points {
        Points {
            grid: Grid::sized(mol, spec, &basis.reach()),
            extents: Extents::new(basis, cutoff),
            basis: basis.clone(),
            coarse: None,
        }
    }

    /// The work this grid is, which [`Work::expected`] is to foresee.
    pub fn work(&self) -> Work {
        let of = |b: &Batch| {
            let shells = self.extents.shells(&self.basis, b);
            let near = shells.iter().map(|&s| self.basis.shells[s].nfunc()).sum::<usize>() as f64;
            let points = b.len() as f64;
            let (near, near2, near3) = (points * near, points * near.powi(2), points * near.powi(3));
            let (mut divided, mut pairs) = (0.0, 0.0);
            for i in 0..b.len() {
                let close = self.grid.in_reach(b, i) as f64;
                divided += steps(close);
                pairs += close.powi(2);
            }
            Work { points, near, near2, near3, steps: divided, pairs }
        };
        self.grid.batches.iter().map(of).fold(Work::default(), |a, b| Work {
            points: a.points + b.points,
            near: a.near + b.near,
            near2: a.near2 + b.near2,
            near3: a.near3 + b.near3,
            steps: a.steps + b.steps,
            pairs: a.pairs + b.pairs,
        })
    }

    /// Values of the functions near batch `b`, and for `gradient` their first derivatives.
    fn fill(&self, b: &Batch, gradient: bool, v: &mut Values) {
        if gradient {
            v.fill_derivatives(&self.basis, &self.extents, b, 1);
        } else {
            v.fill(&self.basis, &self.extents, b);
        }
    }

    /// Energy, electrons and potentials of the functional for these electrons.
    pub fn energy(&self, functional: &Functional, electrons: Electrons) -> Xc {
        let (n, channels, gradient) = (self.basis.nbf, electrons.channels(), functional.gradient());
        let (mut parts, sums, _) = crate::par::accumulate(
            self.grid.batches.len(),
            || (Vec::new(), matrices(n, &vec![n; channels]), Scratch::default()),
            |(parts, sums, w), i| {
                let (b, mut v) = (&self.grid.batches[i], std::mem::take(&mut w.values));
                let m = b.len();
                self.fill(b, gradient, &mut v);
                if !v.functions.is_empty() {
                    electrons.on_batch(&v, m, self.extents.cutoff(), gradient, w);
                    evaluate(functional, Order::First, Change::Density, &w.densities, &mut w.sigma, &mut w.results);
                    let integral = |x: &[f64]| x.iter().zip(&b.w).map(|(x, w)| x * w).sum::<f64>();
                    let mut part = [integral(&w.results[..m]), 0.0, 0.0];
                    w.densities.iter().zip(&mut part[1..]).for_each(|(d, n)| *n = integral(&d.rho));
                    parts.push((i, part));
                    w.fields.resize_with(channels, Field::default);
                    potential(&w.results, &w.densities, &b.w, &mut w.fields);
                    for (f, sum) in w.fields.iter().zip(sums) {
                        f.add_matrix(&v, &mut w.z, &mut w.out, sum);
                    }
                }
                w.values = v;
            },
            |a, b| {
                a.0.extend(b.0);
                add(&mut a.1, &b.1);
            },
        );
        // In the order of the batches, whichever core had them.
        parts.sort_unstable_by_key(|p| p.0);
        let total = |k: usize| parts.iter().map(|p| p.1[k]).sum::<f64>();
        Xc {
            energy: total(0),
            electrons: (1..=channels).map(total).collect(),
            potentials: sums.into_iter().map(mirrored).collect(),
        }
    }
}

impl Scratch {
    /// ψ and, for gradients, ∇ψ of the orbitals of every channel at the points of a batch, which serve all their changes.
    /// (Nothing for a channel without orbitals.)
    fn orbitals(&mut self, v: &Values, m: usize, c: &[Mat<f64>], gradient: bool) -> Vec<Vec<Vec<f64>>> {
        let nf = v.functions.len();
        let mut of_channel = |c: &Mat<f64>| {
            gather(c, &v.functions, |_| true, &mut self.local);
            let of = |x: &Vec<f64>| {
                let mut out = Vec::new();
                if !self.local.is_empty() {
                    multiply(view(x, m), view(&self.local, nf), &mut out);
                }
                out
            };
            std::iter::once(&v.x).chain(v.dx.iter().filter(|_| gradient)).map(of).collect()
        };
        c.iter().map(&mut of_channel).collect()
    }

    /// The changes of the densities of all channels there with those `x` of the orbitals `psi`.
    fn changes_of_orbitals(&mut self, v: &Values, m: usize, psi: &[Vec<Vec<f64>>], x: &[Mat<f64>], gradient: bool) {
        self.changes.resize_with(psi.len(), Density::default);
        self.fields.resize_with(psi.len(), Field::default);
        for ((x, psi), out) in x.iter().zip(psi).zip(&mut self.changes) {
            out.clear(m, gradient);
            gather(x, &v.functions, |_| true, &mut self.local);
            if self.local.is_empty() {
                continue;
            }
            // δρ = 2 Σ ψ δψ, and of its gradient 2 Σ ∇ψ δψ + 2 Σ_μ ∇φ_μ Σ_i ψ_i X_μi.
            let local = view(&self.local, v.functions.len());
            multiply(view(&v.x, m), local, &mut self.y);
            add_products(2.0, &psi[0], &self.y, &mut out.rho);
            if gradient {
                out.gradient.iter_mut().zip(&psi[1..]).for_each(|(g, d)| add_products(2.0, d, &self.y, g));
                multiply(view(&psi[0], m), local.transpose(), &mut self.y);
                out.slope(v, &self.y);
            }
        }
    }
}

/// How the potentials of all channels change with the densities, to first order: the second derivatives of the
/// functional at the density of `electrons`.
pub struct Response<'a> {
    points: &'a Points,
    functional: &'a Functional,
    electrons: Electrons<'a>,
    change: Change,
    /// [`kernel`] of every batch, unless every pass evaluates it again.
    kept: Option<Cow<'a, [Vec<f64>]>>,
}

/// Bytes of a kept kernel.
pub fn kernel_bytes(points: f64, channels: usize, functional: &Functional) -> u64 {
    points as u64 * kernel_values(channels, functional.gradient()) as u64 * 8
}

/// Bytes of [`Response::forms`] for so many changes, next to those of the values of the functions.
pub fn forms_bytes(channels: usize, gradient: bool, count: usize, cores: usize) -> u64 {
    let of_batch = 2 * crate::grid::BATCH * channels * if gradient { 4 } else { 1 };
    (8 * count * (cores * of_batch + (cores + 1) * count)) as u64
}

impl<'a> Response<'a> {
    /// For changes of the kind `change` of these electrons. With `keep` the kernel is evaluated now and stays in
    /// memory ([`kernel_bytes`]), else every pass over the grid evaluates it for all its changes. ([`Change::Spin`]
    /// is for closed shells only.)
    pub fn new(
        points: &'a Points,
        functional: &'a Functional,
        electrons: Electrons<'a>,
        change: Change,
        keep: bool,
    ) -> Response<'a> {
        assert!(change == Change::Density || electrons.channels() == 1);
        let mut r = Response { points, functional, electrons, change, kept: None };
        if keep {
            let batches = points.grid.batches.len();
            let mut kept: Vec<Vec<f64>> = vec![Vec::new(); batches];
            let slots = crate::par::Disjoint::new(&mut kept);
            crate::par::for_each_with(batches, Scratch::default, |w, i| {
                let mut v = std::mem::take(&mut w.values);
                points.fill(&points.grid.batches[i], functional.gradient(), &mut v);
                if !v.functions.is_empty() {
                    r.evaluate(i, &v, w);
                    // SAFETY: every batch has a place of its own.
                    unsafe { slots.slice(i, 1)[0] = w.kernel.clone() };
                }
                w.values = v;
            });
            r.kept = Some(kept.into());
        }
        r
    }

    /// The kernel kept, for [`Response::with`].
    pub fn into_kept(self) -> Option<Vec<Vec<f64>>> {
        self.kept.map(Cow::into_owned)
    }

    /// With the kernel that an earlier one for the same points, functional and electrons has kept.
    pub fn with(self, kept: &'a [Vec<f64>]) -> Response<'a> {
        Response { kept: Some(kept.into()), ..self }
    }

    fn evaluate(&self, i: usize, v: &Values, w: &mut Scratch) {
        let b = &self.points.grid.batches[i];
        let gradient = self.functional.gradient();
        self.electrons.on_batch(v, b.len(), self.points.extents.cutoff(), gradient, w);
        evaluate(self.functional, Order::Second, self.change, &w.densities, &mut w.sigma, &mut w.results);
        kernel(&w.densities, &w.results, &b.w, &mut w.kernel);
    }

    /// Runs `f` on every batch with its functions and its kernel, for `count` changes in as many passes as it takes to
    /// keep the sums of all cores, of shapes `columns` for each change, within `memory` bytes (one change at least).
    fn passes(
        &self,
        count: usize,
        columns: &[usize],
        memory: u64,
        f: impl Fn(&mut Scratch, &Values, &[f64], Range<usize>, &mut [Mat<f64>]) + Sync + Send,
    ) -> Vec<Vec<Mat<f64>>> {
        let n = self.points.basis.nbf;
        let one = (8 * n * columns.iter().sum::<usize>() * (crate::par::cores() + 1)) as u64;
        let together = ((memory / one.max(1)) as usize).clamp(1, count.max(1));
        let mut out = Vec::with_capacity(count);
        for first in (0..count).step_by(together) {
            let range = first..count.min(first + together);
            let (sums, _) = crate::par::accumulate(
                self.points.grid.batches.len(),
                || (matrices(n, &columns.repeat(range.len())), Scratch::default()),
                |(sums, w), i| {
                    let mut v = std::mem::take(&mut w.values);
                    self.points.fill(&self.points.grid.batches[i], self.functional.gradient(), &mut v);
                    if !v.functions.is_empty() {
                        let own = match &self.kept {
                            Some(_) => Vec::new(),
                            None => {
                                self.evaluate(i, &v, w);
                                std::mem::take(&mut w.kernel)
                            }
                        };
                        f(w, &v, self.kept.as_ref().map_or(&own, |k| &k[i]), range.clone(), sums);
                        w.kernel = own;
                    }
                    w.values = v;
                },
                |a, b| add(&mut a.0, &b.0),
            );
            let mut sums = sums.into_iter();
            out.extend(range.map(|_| sums.by_ref().take(columns.len()).collect::<Vec<_>>()));
        }
        out
    }

    /// Changes of the potentials of all channels with the changes `ds` of the density matrices, all of them
    /// symmetric: points × near functions² for each. The sums take up to `memory` bytes.
    pub fn of_matrices(&self, ds: &[Vec<Mat<f64>>], memory: u64) -> Vec<Vec<Mat<f64>>> {
        let (n, channels, gradient) = (self.points.basis.nbf, self.electrons.channels(), self.functional.gradient());
        assert!(ds.iter().all(|d| d.len() == channels));
        let out = self.passes(ds.len(), &vec![n; channels], memory, |w, v, kernel, range, sums| {
            let m = kernel.len() / kernel_values(channels, gradient);
            w.changes.resize_with(channels, Density::default);
            w.fields.resize_with(channels, Field::default);
            for (d, sums) in ds[range].iter().zip(sums.chunks_exact_mut(channels)) {
                for (d, out) in d.iter().zip(&mut w.changes) {
                    out.of_matrix(v, m, d, gradient, &mut w.local, &mut w.y);
                }
                respond(kernel, &w.changes, &mut w.fields);
                for (f, sum) in w.fields.iter().zip(sums) {
                    f.add_matrix(v, &mut w.z, &mut w.out, sum);
                }
            }
        });
        out.into_iter().map(|o| o.into_iter().map(mirrored).collect()).collect()
    }

    /// tr δP_i v[δP_j], summed over the channels, for all pairs of the changes δP = X Cᵀ + C Xᵀ of [`Response::of_orbitals`]:
    /// what these do at the points is enough for that, without the potentials' matrices. All changes of a batch are held
    /// at once ([`forms_bytes`]).
    pub fn forms(&self, c: &[Mat<f64>], xs: &[Vec<Mat<f64>>]) -> Mat<f64> {
        let (channels, gradient, count) = (self.electrons.channels(), self.functional.gradient(), xs.len());
        assert!(c.len() == channels && xs.iter().all(|x| x.len() == channels));
        let (sum, _) = crate::par::accumulate(
            self.points.grid.batches.len(),
            || (vec![Mat::zeros(count, count)], (Scratch::default(), Vec::new(), Vec::new())),
            |(sum, (w, changes, fields)), i| {
                let mut v = std::mem::take(&mut w.values);
                self.points.fill(&self.points.grid.batches[i], gradient, &mut v);
                if !v.functions.is_empty() {
                    let own = match &self.kept {
                        Some(_) => Vec::new(),
                        None => {
                            self.evaluate(i, &v, w);
                            std::mem::take(&mut w.kernel)
                        }
                    };
                    let kernel = self.kept.as_ref().map_or(&own, |k| &k[i]);
                    let m = kernel.len() / kernel_values(channels, gradient);
                    let psi = w.orbitals(&v, m, c, gradient);
                    changes.clear();
                    fields.clear();
                    for x in xs {
                        w.changes_of_orbitals(&v, m, &psi, x, gradient);
                        respond(kernel, &w.changes, &mut w.fields);
                        for (d, f) in w.changes.iter().zip(&w.fields) {
                            changes.extend_from_slice(&d.rho);
                            fields.extend_from_slice(&f.a);
                            if gradient {
                                d.gradient.iter().for_each(|g| changes.extend_from_slice(g));
                                f.b.iter().for_each(|b| fields.extend_from_slice(b));
                            }
                        }
                    }
                    let rows = m * channels * if gradient { 4 } else { 1 };
                    let (a, b) = (view(changes, rows), view(fields, rows));
                    matmul(sum[0].as_mut(), Accum::Add, a.transpose(), b, 1.0, Par::Seq);
                    w.kernel = own;
                }
                w.values = v;
            },
            |a, b| add(&mut a.0, &b.0),
        );
        sum.into_iter().next().expect("one matrix")
    }

    /// The same for the changes X Cᵀ + C Xᵀ, with the occupied orbitals `c` of every channel and an X of their shape
    /// per change and channel, and of the results V only V C: points × near functions × occupied orbitals.
    pub fn of_orbitals(&self, c: &[Mat<f64>], xs: &[Vec<Mat<f64>>], memory: u64) -> Vec<Vec<Mat<f64>>> {
        let (channels, gradient) = (self.electrons.channels(), self.functional.gradient());
        assert!(c.len() == channels && xs.iter().all(|x| x.len() == channels));
        let columns: Vec<usize> = c.iter().map(|c| c.ncols()).collect();
        self.passes(xs.len(), &columns, memory, |w, v, kernel, range, sums| {
            let m = kernel.len() / kernel_values(channels, gradient);
            let nf = v.functions.len();
            let psi = w.orbitals(v, m, c, gradient);
            for (x, sums) in xs[range].iter().zip(sums.chunks_exact_mut(channels)) {
                w.changes_of_orbitals(v, m, &psi, x, gradient);
                respond(kernel, &w.changes, &mut w.fields);
                for ((f, psi), sum) in w.fields.iter().zip(&psi).zip(sums) {
                    if psi[0].is_empty() {
                        continue;
                    }
                    let mut scatter = |out: &[f64]| {
                        for (j, out) in out.chunks_exact(nf).enumerate() {
                            let column = sum.col_as_slice_mut(j);
                            v.functions.iter().zip(out).for_each(|(&mu, v)| column[mu] += v);
                        }
                    };
                    zeros(&mut w.z, psi[0].len());
                    add_scaled(&f.a, &psi[0], &mut w.z);
                    if gradient {
                        f.b.iter().zip(&psi[1..]).for_each(|(b, d)| add_scaled(b, d, &mut w.z));
                    }
                    multiply(view(&v.x, m).transpose(), view(&w.z, m), &mut w.out);
                    scatter(&w.out);
                    if gradient {
                        zeros(&mut w.z, m * nf);
                        f.b.iter().zip(&v.dx).for_each(|(b, dx)| add_scaled(b, dx, &mut w.z));
                        multiply(view(&w.z, m).transpose(), view(&psi[0], m), &mut w.out);
                        scatter(&w.out);
                    }
                }
            }
        })
    }
}
