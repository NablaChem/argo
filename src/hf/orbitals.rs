//! The orbitals of an SCF solution, of any reference, and their rotations.
//!
//! The orbitals form *sets*: UHF has two, one per spin; ROHF and closed shells have one that both
//! spins share. Electrons are counted in *channels*, each with its own Fock matrix F_c and its own
//! occupied orbitals, the first n_c of its set: one per spin for open shells, and a single one of
//! weight 2 (both spins alike) for closed shells. This is all that tells the references apart.
//!
//! In every set each orbital has a level: 0 is occupied in all channels of the set, 1 only in some
//! (the ROHF open shell), 2 empty. Rotations κ_pq between orbitals of different levels (p above q)
//! change the energy and are the unknowns of `cphf.rs` and `second_order.rs`; rotations within a
//! level are redundant. q is thus always occupied in some channel, so κ is stored as nmo × n, n the
//! largest n_c of the set.

use std::sync::Arc;

use faer::{Mat, Scale};

use super::ScfResult;
use super::determinant::Jk;
use crate::ks::{XcField, XcKernel};
use crate::solvent::Speed;
use crate::solvent::field::ReactionField;
use crate::solvent::hessian::COORDINATES;
use crate::xc::matrices::{Change, Electrons};

/// Orbitals (columns) of an exchange channel and how many, the first ones, are occupied.
pub type Channel<'a> = (&'a Mat<f64>, usize);

/// Electrons per occupied orbital when there are this many channels.
pub(crate) fn weight(channels: usize) -> f64 {
    2.0 / channels as f64
}

/// J and K of every channel, `None` for channels without electrons.
pub(crate) type ChannelJk = Vec<Option<Jk>>;

/// The orbitals of a solution, arranged as sets and channels.
pub struct Orbitals<'a> {
    pub sets: Vec<&'a Mat<f64>>,
    /// Per channel: its set and its count of occupied orbitals.
    chans: Vec<(usize, usize)>,
    /// Electrons per occupied orbital of a channel.
    pub weight: f64,
    /// Per set: the level of each orbital (see the module documentation).
    level: Vec<Vec<u8>>,
    /// Per channel: its Fock matrix in the orbitals of its set (nmo × nmo).
    fmo: Vec<Mat<f64>>,
    /// The solvent around them, if any.
    field: Option<&'a ReactionField>,
    /// How their functional responds, if they have one.
    kernel: Option<Arc<dyn XcKernel>>,
    /// The share of exact exchange, once it is known how they respond ([`Self::surrounded`]).
    exchange: Option<f64>,
}

/// What solvent and functional make of changes of the density, over the functions.
pub(crate) struct Around {
    /// The solvent: the same for all channels.
    solvent: Vec<Mat<f64>>,
    /// The functional: per channel.
    functional: Vec<Vec<Mat<f64>>>,
}

impl<'a> Orbitals<'a> {
    /// Those of a converged SCF.
    pub fn of(r: &'a ScfResult) -> Result<Orbitals<'a>, String> {
        Orbitals::alone(r).surrounded(r.solvent.as_ref().map(|s| &s.field), r.xc.as_ref().map(|xc| &xc.field))
    }

    /// The same without the answers of the functional: [`Self::answered_by`] says these.
    pub fn unanswered(r: &'a ScfResult) -> Orbitals<'a> {
        let field = r.solvent.as_ref().map(|s| &*s.field);
        let exchange = r.xc.as_ref().map(|xc| xc.field.functional().exact_exchange);
        Orbitals { field, exchange, ..Orbitals::alone(r) }
    }

    pub fn answered_by(self, kernel: Arc<dyn XcKernel>) -> Orbitals<'a> {
        Orbitals { kernel: Some(kernel), ..self }
    }

    /// Without what is around them.
    fn alone(r: &'a ScfResult) -> Orbitals<'a> {
        let mut sets = vec![&r.mo_coeff];
        sets.extend(r.beta.as_ref().map(|(_, c)| c));
        match &r.focks {
            Some(f) => Orbitals::new(sets, &[r.nalpha, r.nbeta], f),
            None => {
                let e = &r.mo_energy;
                let fmo = Mat::from_fn(e.len(), e.len(), |p, q| if p == q { e[p] } else { 0.0 });
                Orbitals::in_mo_basis(sets, &[r.nocc], vec![fmo])
            }
        }
    }

    /// The same as they respond to changes of the density: with a solvent and a functional that follow it, if there are
    /// any. Without a functional all of the exchange is exact.
    pub(crate) fn surrounded(
        self,
        field: Option<&'a Arc<ReactionField>>,
        xc: Option<&Arc<dyn XcField>>,
    ) -> Result<Orbitals<'a>, String> {
        let kernel = xc.map(|xc| xc.kernel(Electrons::Orbitals(&self.occupied()), Change::Density)).transpose()?;
        let exchange = Some(xc.map_or(1.0, |xc| xc.functional().exact_exchange));
        Ok(Orbitals { field: field.map(|f| &**f), kernel, exchange, ..self })
    }

    /// The share of exact exchange.
    pub(crate) fn exchange(&self) -> f64 {
        self.exchange.expect("orbitals that respond")
    }

    /// The occupied orbitals of every channel.
    pub(crate) fn occupied(&self) -> Vec<Mat<f64>> {
        self.channels().into_iter().map(|(c, n)| c.subcols(0, n).to_owned()).collect()
    }

    /// The sets, each with its occupied orbitals first, and per channel the count of occupied
    /// orbitals and the Fock matrix (AO basis).
    pub fn new(sets: Vec<&'a Mat<f64>>, nocc: &[usize], focks: &[Mat<f64>]) -> Orbitals<'a> {
        let last = sets.len() - 1;
        let fmo = focks.iter().enumerate().map(|(c, f)| sets[c.min(last)].transpose() * f * sets[c.min(last)]);
        let fmo = fmo.collect();
        Orbitals::in_mo_basis(sets, nocc, fmo)
    }

    fn in_mo_basis(sets: Vec<&'a Mat<f64>>, nocc: &[usize], fmo: Vec<Mat<f64>>) -> Orbitals<'a> {
        let chans: Vec<_> = nocc.iter().enumerate().map(|(c, &n)| (c.min(sets.len() - 1), n)).collect();
        let level = (0..sets.len())
            .map(|s| {
                let of_set = || chans.iter().filter(|c| c.0 == s);
                let level = |p| match of_set().filter(|c| p < c.1).count() {
                    0 => 2,
                    n if n == of_set().count() => 0,
                    _ => 1,
                };
                (0..sets[s].ncols()).map(level).collect()
            })
            .collect();
        Orbitals { sets, weight: weight(chans.len()), chans, level, fmo, field: None, kernel: None, exchange: None }
    }

    pub(crate) fn nmo(&self) -> usize {
        self.sets[0].ncols()
    }

    /// Orbitals and occupied count of every channel.
    pub fn channels(&self) -> Vec<Channel<'a>> {
        self.chans.iter().map(|&(s, n)| (self.sets[s], n)).collect()
    }

    /// Channels of set `s`.
    fn of_set(&self, s: usize) -> impl Iterator<Item = usize> + '_ {
        (0..self.chans.len()).filter(move |&c| self.chans[c].0 == s)
    }

    /// Whether every set belongs to one channel: rotations are between occupied and empty orbitals.
    pub(crate) fn one_channel_per_set(&self) -> bool {
        self.sets.len() == self.chans.len()
    }

    /// Columns of κ of set `s`: its orbitals occupied in some channel.
    fn columns_of(&self, s: usize) -> usize {
        self.of_set(s).map(|c| self.chans[c].1).max().unwrap_or(0)
    }

    /// Whether κ_pq of set `s` is an unknown (p above q).
    fn free(&self, s: usize, p: usize, q: usize) -> bool {
        self.level[s][p] > self.level[s][q]
    }

    /// The free pairs (p, q) of set `s`, column by column.
    pub(crate) fn pairs(&self, s: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        let nmo = self.nmo();
        (0..self.columns_of(s))
            .flat_map(move |q| (0..nmo).map(move |p| (p, q)))
            .filter(move |&(p, q)| self.free(s, p, q))
    }

    /// A rotation with `value(s, p, q)` on the free pairs of every set.
    pub(crate) fn rotation(&self, value: impl Fn(usize, usize, usize) -> f64) -> Vec<Mat<f64>> {
        (0..self.sets.len())
            .map(|s| {
                let mut k = Mat::zeros(self.nmo(), self.columns_of(s));
                for (p, q) in self.pairs(s) {
                    k[(p, q)] = value(s, p, q);
                }
                k
            })
            .collect()
    }

    /// Cᵀ M C_o (nmo × n_c) of a matrix M over functions, for channel `c`.
    pub fn occupied_columns(&self, c: usize, m: &Mat<f64>) -> Mat<f64> {
        let (s, n) = self.chans[c];
        self.sets[s].transpose() * (m * self.sets[s].subcols(0, n))
    }

    /// Per set, Cᵀ S^x C of an overlap derivative: the occupied columns, or all where channels of
    /// different occupation share the set (only there the empty orbitals' block enters).
    pub fn overlap(&self, s1: &Mat<f64>) -> Vec<Mat<f64>> {
        let width = |s| {
            let same = self.of_set(s).all(|c| self.chans[c].1 == self.columns_of(s));
            if same { self.columns_of(s) } else { self.nmo() }
        };
        self.sets.iter().enumerate().map(|(s, c)| c.transpose() * (s1 * c.subcols(0, width(s)))).collect()
    }

    /// Ū of set `s` (see `cphf.rs`) for the overlap derivative `s1` from [`Self::overlap`].
    pub(crate) fn ubar(&self, s: usize, s1: &Mat<f64>) -> Mat<f64> {
        let (l, n) = (&self.level[s], s1.ncols());
        let s1 = |p: usize, q: usize| match (p < n, q < n) {
            (_, true) => s1[(p, q)],
            (true, _) => s1[(q, p)],
            _ => 0.0,
        };
        Mat::from_fn(self.nmo(), self.nmo(), |p, q| match l[p].cmp(&l[q]) {
            std::cmp::Ordering::Greater => 0.0,
            std::cmp::Ordering::Less => -s1(p, q),
            std::cmp::Ordering::Equal => -0.5 * s1(p, q),
        })
    }

    /// The densities D¹_c = X C_oᵀ + C_o Xᵀ (X = C U_c, AO basis, one spin) of the occupied
    /// columns of U of every channel (empty channels give none: `None`).
    pub fn densities(&self, u: &[Mat<f64>]) -> Vec<Option<Mat<f64>>> {
        let density = |((c, n), u): (Channel, &Mat<f64>)| {
            (n > 0).then(|| {
                let xc = (c * u) * c.subcols(0, n).transpose();
                &xc + xc.transpose()
            })
        };
        self.channels().into_iter().zip(u).map(density).collect()
    }

    /// The Fock matrix of channel `c` in the orbitals of its set.
    pub(crate) fn fock(&self, c: usize) -> &Mat<f64> {
        &self.fmo[c]
    }

    /// v_c = Cᵀ (J − K_c) C_o of every channel (nmo × n_c) for the same matrices as [`Self::potentials`].
    pub(crate) fn response(&self, jk: ChannelJk) -> Vec<Mat<f64>> {
        self.potentials(jk).iter().enumerate().map(|(c, g)| self.occupied_columns(c, g)).collect()
    }

    /// J − K_c of every channel over the functions, J of both spins and of K the share of exact exchange, from the Coulomb and exchange matrices of
    /// the channels' [`Self::densities`].
    pub(crate) fn potentials(&self, jk: ChannelJk) -> Vec<Mat<f64>> {
        let nbf = self.sets[0].nrows();
        let mut jt = Mat::<f64>::zeros(nbf, nbf);
        for (j, _) in jk.iter().flatten() {
            jt += j * Scale(self.weight);
        }
        let exchange = self.exchange();
        let without = |(_, k): Jk| match exchange {
            0.0 => jt.clone(),
            1.0 => &jt - k.expect("exact exchange"),
            share => &jt - k.expect("exact exchange") * Scale(share),
        };
        jk.into_iter().map(|jk| jk.map_or_else(|| jt.clone(), without)).collect()
    }

    /// What solvent and functional add to J − K of the change of the density of every U (occupied columns per channel).
    pub(crate) fn around(&self, us: &[Vec<Mat<f64>>]) -> Around {
        self.around_of(us.iter().map(|u| self.densities(u)))
    }

    /// The same for densities of the channels, one spin each (`None`: no electrons).
    pub(crate) fn around_of(&self, densities: impl Iterator<Item = Vec<Option<Mat<f64>>>>) -> Around {
        let densities: Vec<_> =
            if self.field.is_some() || self.kernel.is_some() { densities.collect() } else { Vec::new() };
        let solvent = self.field.map_or_else(Vec::new, |field| {
            field.response(&self.totals(densities.iter()).iter().collect::<Vec<_>>(), Speed::Static)
        });
        let functional = self.kernel.as_ref().map_or_else(Vec::new, |kernel| {
            let n = self.sets[0].nrows();
            let whole = |d: Option<Mat<f64>>| d.map_or_else(|| Mat::zeros(n, n), |d| d * Scale(self.weight));
            let changes: Vec<Vec<_>> = densities.into_iter().map(|d| d.into_iter().map(whole).collect()).collect();
            kernel.of_matrices(&changes)
        });
        Around { solvent, functional }
    }

    /// Of all electrons, for densities of the channels, one spin each.
    fn totals<'d>(&self, densities: impl Iterator<Item = &'d Vec<Option<Mat<f64>>>>) -> Vec<Mat<f64>> {
        let n = self.sets[0].nrows();
        let total = |d: &Vec<Option<Mat<f64>>>| {
            d.iter().flatten().fold(Mat::zeros(n, n), |sum, d| sum + d * Scale(self.weight))
        };
        densities.map(total).collect()
    }

    /// The solvent around them.
    pub(crate) fn field(&self) -> Option<&'a ReactionField> {
        self.field
    }

    /// Adds what solvent and functional make of the densities to the potentials J − K_c over the functions, per density
    /// and channel, that they have without them.
    pub(crate) fn add_around(potentials: &mut [Vec<Mat<f64>>], around: Around) {
        for (v, j) in potentials.iter_mut().zip(around.solvent) {
            v.iter_mut().for_each(|v| *v += &j);
        }
        for (v, more) in potentials.iter_mut().flatten().zip(around.functional.into_iter().flatten()) {
            *v += more;
        }
    }

    /// Adds what solvent and functional make of the change of the density of every U to the columns Cᵀ (J − K_c) C_o
    /// of [`Self::response`]. The solvent does so for few of them at a time, so that no more matrices over the
    /// functions are needed the more of them there are.
    pub(crate) fn add_response(&self, us: &[Vec<Mat<f64>>], columns: &mut [Vec<Mat<f64>>]) {
        if let Some(field) = self.field {
            for (us, columns) in us.chunks(COORDINATES).zip(columns.chunks_mut(COORDINATES)) {
                let densities: Vec<_> = us.iter().map(|u| self.densities(u)).collect();
                let totals = self.totals(densities.iter());
                drop(densities);
                for (v, j) in columns.iter_mut().zip(field.response(&totals.iter().collect::<Vec<_>>(), Speed::Static))
                {
                    v.iter_mut().enumerate().for_each(|(c, v)| *v += self.occupied_columns(c, &j));
                }
            }
        }
        for (v, more) in columns.iter_mut().flatten().zip(self.of_functional(us).into_iter().flatten()) {
            *v += more;
        }
    }

    /// X of the changes X Cᵀ + C Xᵀ of the densities with every U.
    fn changes(&self, us: &[Vec<Mat<f64>>]) -> Vec<Vec<Mat<f64>>> {
        let channels = self.channels();
        let x = |u: &Vec<Mat<f64>>| u.iter().zip(&channels).map(|(u, (c, _))| *c * u * Scale(self.weight)).collect();
        us.iter().map(x).collect()
    }

    /// The functional's part of the columns of [`Self::response`] of every U; nothing without one.
    pub(crate) fn of_functional(&self, us: &[Vec<Mat<f64>>]) -> Vec<Vec<Mat<f64>>> {
        let Some(kernel) = &self.kernel else { return Vec::new() };
        let channels = self.channels();
        let xs = self.changes(us);
        let columns = |v: Vec<Mat<f64>>| v.iter().zip(&channels).map(|(v, (c, _))| c.transpose() * v).collect();
        kernel.of_orbitals(&self.occupied(), &xs).into_iter().map(columns).collect()
    }

    /// What the functional's part lacks in the products w Σ_c 2 U_c · v_c[U'] of all U with each other, if its answers are
    /// approximate.
    pub(crate) fn missing(&self, us: &[Vec<Mat<f64>>]) -> Option<Mat<f64>> {
        let kernel = self.kernel.as_ref().filter(|_| self.approximate())?;
        kernel.missing(&self.occupied(), &self.changes(us))
    }

    /// Whether they are.
    pub(crate) fn approximate(&self) -> bool {
        self.kernel.as_ref().is_some_and(|k| k.approximate())
    }

    /// The part of solvent and functional in the products w Σ_c 2 U_c · v_c[U'] of all U with each other: for the
    /// solvent Vᵀ Q V of the potentials V of their densities.
    pub(crate) fn forms_around(&self, us: &[Vec<Mat<f64>>]) -> Option<Mat<f64>> {
        let solvent = self.field.map(|field| {
            let mut v = Mat::<f64>::zeros(field.cavity.len(), us.len());
            for (i, us) in us.chunks(COORDINATES).enumerate() {
                let densities: Vec<_> = us.iter().map(|u| self.densities(u)).collect();
                let some = field.potentials(&self.totals(densities.iter()).iter().collect::<Vec<_>>());
                v.subcols_mut(i * COORDINATES, us.len()).copy_from(some);
            }
            v.transpose() * field.charges_of(&v, Speed::Static)
        });
        let functional = self.kernel.is_some().then(|| {
            let v = self.of_functional(us);
            Mat::from_fn(us.len(), us.len(), |i, j| 2.0 * self.weight * dot(&us[i], &v[j]))
        });
        match (solvent, functional) {
            (Some(a), Some(b)) => Some(a + b),
            (a, b) => a.or(b),
        }
    }

    /// The columns of the occupied orbitals of every channel of U (one U per set).
    pub(crate) fn columns(&self, us: &[Mat<f64>]) -> Vec<Mat<f64>> {
        self.chans.iter().map(|&(s, n)| us[s].subcols(0, n).to_owned()).collect()
    }

    /// [`Self::columns`] of U = κ − κᵀ.
    pub(crate) fn rotation_columns(&self, k: &[Mat<f64>]) -> Vec<Mat<f64>> {
        self.columns(&k.iter().map(antisym).collect::<Vec<_>>())
    }

    /// The stationarity conditions (see `cphf.rs`) of set `s` on its free pairs, for U and its
    /// response v (per channel, nmo × n_c), and the derivatives of the Fock matrices `f1` (per
    /// channel, nmo × n_c), if any.
    pub(crate) fn conditions(&self, s: usize, u: &Mat<f64>, v: &[Mat<f64>], f1: Option<&[Mat<f64>]>) -> Mat<f64> {
        let nmo = self.nmo();
        let mut r = Mat::<f64>::zeros(nmo, self.columns_of(s));
        for c in self.of_set(s) {
            let n = self.chans[c].1;
            let f = &self.fmo[c];
            // (Uᵀ F + F U) on the occupied columns.
            let ut_f = u.transpose() * f.subcols(0, n);
            let f_u = f * u.subcols(0, n);
            for q in 0..n {
                for p in n..nmo {
                    let f1 = f1.map_or(0.0, |f1| f1[c][(p, q)]);
                    r[(p, q)] += self.weight * (v[c][(p, q)] + ut_f[(p, q)] + f_u[(p, q)] + f1);
                }
            }
        }
        r
    }

    /// The conditions of every set for U = κ − κᵀ and its response: half the orbital Hessian
    /// applied to κ.
    pub(crate) fn hessian(&self, k: &[Mat<f64>], v: &[Mat<f64>]) -> Vec<Mat<f64>> {
        k.iter().enumerate().map(|(s, k)| self.conditions(s, &antisym(k), v, None)).collect()
    }

    /// The energy gradient on the free pairs of every set, Σ_c (n_c(q) − n_c(p)) F_c,pq: half of
    /// dE/dκ, on the scale of [`Self::conditions`] (E(κ) ≈ E + 2 g·κ + κ·Aκ).
    pub(crate) fn gradient(&self) -> Vec<Mat<f64>> {
        self.rotation(|s, p, q| self.over_change(s, p, q, |c| self.fmo[c][(p, q)]))
    }

    /// Σ_c (n_c(q) − n_c(p)) (F_c,pp − F_c,qq) on the free pairs: the orbital Hessian's diagonal
    /// without its two-electron part.
    pub(crate) fn diagonal(&self) -> Vec<Mat<f64>> {
        self.rotation(|s, p, q| self.over_change(s, p, q, |c| self.fmo[c][(p, p)] - self.fmo[c][(q, q)]))
    }

    /// Σ_c (n_c(q) − n_c(p)) x(c) for a free pair of set `s`, n_c the electrons in an orbital.
    fn over_change(&self, s: usize, p: usize, q: usize, x: impl Fn(usize) -> f64) -> f64 {
        let changes = |&c: &usize| q < self.chans[c].1 && p >= self.chans[c].1;
        self.weight * self.of_set(s).filter(changes).map(x).sum::<f64>()
    }

    /// The electrons that a rotation of a free pair moves.
    pub(crate) fn moved(&self, s: usize, p: usize, q: usize) -> f64 {
        self.over_change(s, p, q, |_| 1.0)
    }

    /// The preconditioner of the equations: [`Self::diagonal`] kept positive, 1 off the free pairs.
    pub(crate) fn preconditioner(&self) -> Vec<Mat<f64>> {
        let mut m = self.diagonal();
        for (s, m) in m.iter_mut().enumerate() {
            *m = Mat::from_fn(m.nrows(), m.ncols(), |p, q| if self.free(s, p, q) { m[(p, q)].max(1e-2) } else { 1.0 });
        }
        m
    }

    /// F_c^(x) − F_c n S^x − S^x n F_c of channel `c` (nmo × n_c), from F_c^(x) = `f1` and the
    /// overlap derivatives `s1` of the sets.
    pub(crate) fn energy_weighted(&self, c: usize, f1: &Mat<f64>, s1: &[Mat<f64>]) -> Mat<f64> {
        let (s, n) = self.chans[c];
        let (f, s1) = (&self.fmo[c], &s1[s]);
        f1 - f.subcols(0, n) * s1.submatrix(0, 0, n, n) - s1.subcols(0, n) * f.submatrix(0, 0, n, n)
    }

    /// The set of channel `c`.
    pub(crate) fn set_of(&self, c: usize) -> usize {
        self.chans[c].0
    }
}

/// U = κ − κᵀ (nmo × nmo) for κ stored by its first columns.
pub(crate) fn antisym(k: &Mat<f64>) -> Mat<f64> {
    let (nmo, n) = (k.nrows(), k.ncols());
    let at = |p: usize, q: usize| if q < n { k[(p, q)] } else { 0.0 };
    Mat::from_fn(nmo, nmo, |p, q| at(p, q) - at(q, p))
}

/// a · b over the pairs of all sets. (Rotations are zero off the free pairs.)
pub(crate) fn dot(a: &[Mat<f64>], b: &[Mat<f64>]) -> f64 {
    a.iter().zip(b).map(|(a, b)| super::linalg::dot(a, b)).sum()
}

/// a + t b.
pub(crate) fn axpy(a: &[Mat<f64>], t: f64, b: &[Mat<f64>]) -> Vec<Mat<f64>> {
    a.iter().zip(b).map(|(a, b)| a + b * Scale(t)).collect()
}

/// t a.
pub(crate) fn scaled(a: &[Mat<f64>], t: f64) -> Vec<Mat<f64>> {
    a.iter().map(|a| a * Scale(t)).collect()
}

/// κ ∘ M.
pub(crate) fn times(k: &[Mat<f64>], m: &[Mat<f64>]) -> Vec<Mat<f64>> {
    let product = |(k, m): (&Mat<f64>, &Mat<f64>)| Mat::from_fn(k.nrows(), k.ncols(), |p, q| k[(p, q)] * m[(p, q)]);
    k.iter().zip(m).map(product).collect()
}

/// κ ∘ M⁻¹.
pub(crate) fn over(k: &[Mat<f64>], m: &[Mat<f64>]) -> Vec<Mat<f64>> {
    let ratio = |(k, m): (&Mat<f64>, &Mat<f64>)| Mat::from_fn(k.nrows(), k.ncols(), |p, q| k[(p, q)] / m[(p, q)]);
    k.iter().zip(m).map(ratio).collect()
}

/// The largest element.
pub(crate) fn largest(a: &[Mat<f64>]) -> f64 {
    a.iter().map(super::linalg::max_abs).fold(0.0, f64::max)
}
