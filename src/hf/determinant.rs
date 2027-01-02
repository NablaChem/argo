//! Densities, Fock matrices and energy of a determinant of any reference, by channels (see
//! `orbitals.rs`): the density of a channel is that of all its electrons, D_c = w C_o C_oᵀ, so a
//! closed shell's one is the total density, and
//!
//! F_c = h + Σ J[D_c'] − K[D_c] / w,  E = ½ Σ_c tr D_c (h + F_c) + E_nuc
//!
//! (with changes of J and K from grids: [`Determinant::energy`]).
//!
//! With a functional K has the share a of exact exchange it asks for (none: K is not needed at all), F_c the potential
//! V_c = ∂E_xc/∂D_c besides, and E is ½ Σ_c tr D_c (h + F_c − V_c) + E_nuc + E_xc. E_xc is not quadratic in the density,
//! nor V_c linear: both are made for every density anew, never from its changes.
//!
//! In a solvent h has the matrix of the charges that the nuclei induce, J that of those that all electrons do, and
//! E_nuc the solvent's constant (`solvent/field.rs`). J and K of the electrons themselves stay as they are built.

use std::borrow::Cow;
use std::sync::Arc;

use faer::{Mat, Scale};

use super::linalg::dot;
use super::orbitals::{Orbitals, antisym, axpy, weight};
use crate::input::Molecule;
use crate::ks::{Coarse, KohnSham};
use crate::planner::RunCtx;
use crate::solvent::Speed;
use crate::solvent::field::ReactionField;
use crate::xc::Functional;
use crate::xc::matrices::{Electrons, Xc};

/// J and K of a density. K only where there is exact exchange.
pub(crate) type Jk = (Mat<f64>, Option<Mat<f64>>);

/// Builds of J and K of the densities of several channels by one of J and K of a single density.
pub(crate) fn each(
    mut one: impl FnMut(&mut RunCtx, &Mat<f64>) -> Result<Jk, String>,
) -> impl FnMut(&mut RunCtx, &[&Mat<f64>]) -> Result<Vec<Jk>, String> {
    move |ctx, ds| ds.iter().map(|d| one(ctx, d)).collect()
}

/// J and K of the densities of all channels.
#[derive(Clone)]
pub(crate) struct Jks {
    pub channels: Vec<Jk>,
    /// What the solvent adds to the J of all channels together.
    pub solvent: Option<Mat<f64>>,
}

/// Densities of all channels and their J and K.
#[derive(Clone)]
pub(crate) struct Known {
    pub d: Vec<Mat<f64>>,
    pub jk: Jks,
    /// Energy and potentials of the functional at these densities, if there is one.
    pub xc: Option<Xc>,
    /// The exact ones, or those of the fine grid, that these differ from by changes built on a coarser one, if they do;
    /// those of the fine grid may in turn differ from exact ones ([`Determinant::energy`]).
    pub exact: Option<Arc<Known>>,
}

impl Known {
    /// J and K of no electrons, to add changes to.
    pub fn nothing(n: usize, channels: usize) -> Known {
        let zero = || Mat::zeros(n, n);
        let jk = Jks { channels: (0..channels).map(|_| (zero(), None)).collect(), solvent: None };
        Known { d: (0..channels).map(|_| zero()).collect(), jk, xc: None, exact: None }
    }

    /// What changes on a coarser grid start from: these J and K.
    pub fn from_exact(exact: &Arc<Known>) -> Known {
        Known { exact: Some(exact.clone()), ..Known::clone(exact) }
    }

    /// Adds J and K of the change that leads to the densities `d`; `xc` is what the functional gives for `d` itself.
    pub fn advance(&mut self, d: Vec<Mat<f64>>, change: Jks, xc: Option<Xc>) {
        (self.d, self.xc) = (d, xc);
        for ((j, k), (dj, dk)) in self.jk.channels.iter_mut().zip(change.channels) {
            *j += dj;
            *k = match (k.take(), dk) {
                (Some(k), Some(dk)) => Some(k + dk),
                (None, dk) => dk,
                (Some(_), None) => panic!("exchange of a part of the density only"),
            };
        }
        self.jk.solvent = match (self.jk.solvent.take(), change.solvent) {
            (Some(j), Some(dj)) => Some(j + dj),
            (j, dj) => j.or(dj),
        };
    }
}

/// The electronic energy: one- and two-electron part, and that of the functional.
#[derive(Clone, Copy)]
pub(crate) struct Energy {
    pub one: f64,
    pub two: f64,
    pub xc: f64,
}

/// Relative error of a sum over the points of a grid, far more than it is.
const ROUNDING: f64 = 1e-13;

/// a − b, channel by channel.
pub(super) fn minus(a: &[Mat<f64>], b: &[Mat<f64>]) -> Vec<Mat<f64>> {
    a.iter().zip(b).map(|(a, b)| a - b).collect()
}

/// Those with these occupied orbitals, if they are known, and densities.
fn electrons<'e>(occupied: &'e Option<Vec<Mat<f64>>>, d: &'e [Mat<f64>]) -> Electrons<'e> {
    occupied.as_ref().map_or(Electrons::Matrices(d), |c| Electrons::Orbitals(c))
}

/// w C_o C_oᵀ over the first `nocc` orbitals.
pub(crate) fn density(c: &Mat<f64>, nocc: usize, weight: f64) -> Mat<f64> {
    let co = c.subcols(0, nocc);
    co * co.transpose() * Scale(weight)
}

/// What acts on the electrons besides their own J and K: the core Hamiltonian, the solvent if there is one, and the
/// functional if there is one.
pub(crate) struct Surroundings<'a> {
    /// Kinetic energy and nuclei.
    pub gas: &'a Mat<f64>,
    /// The same with the charges that the nuclei induce in the solvent.
    pub h: Cow<'a, Mat<f64>>,
    pub field: Option<&'a Arc<ReactionField>>,
    pub xc: Option<KohnSham<'a>>,
}

impl<'a> Surroundings<'a> {
    pub fn new(gas: &'a Mat<f64>, field: Option<&'a Arc<ReactionField>>, xc: Option<KohnSham<'a>>) -> Self {
        let h = field.map_or(Cow::Borrowed(gas), |f| Cow::Owned(gas + f.core()));
        Surroundings { gas, h, field, xc }
    }

    /// The functional (none: Hartree-Fock).
    pub fn functional(&self) -> Option<&'static Functional> {
        self.xc.map(|xc| xc.field.functional())
    }

    /// The share of exact exchange: all of it in Hartree-Fock.
    pub fn exchange(&self) -> f64 {
        self.functional().map_or(1.0, |f| f.exact_exchange)
    }
}

/// A determinant but for its orbitals, which come as sets (two for UHF, else one).
#[derive(Clone, Copy)]
pub(crate) struct Determinant<'a> {
    pub around: &'a Surroundings<'a>,
    /// The repulsion of the nuclei.
    pub enuc: f64,
    /// Occupied orbitals of every channel.
    pub nocc: &'a [usize],
}

impl<'a> Determinant<'a> {
    pub fn new(mol: &Molecule, around: &'a Surroundings<'a>, nocc: &'a [usize]) -> Self {
        Determinant { around, enuc: mol.nuclear_repulsion(), nocc }
    }

    /// Orbitals of it as they respond to changes of the density.
    pub fn respond<'o>(&self, o: Orbitals<'o>) -> Result<Orbitals<'o>, String>
    where
        'a: 'o,
    {
        o.surrounded(self.around.field, self.around.xc.map(|xc| xc.field))
    }

    /// The densities of the orbitals `cs`.
    pub fn densities(&self, cs: &[Mat<f64>]) -> Vec<Mat<f64>> {
        let w = weight(self.nocc.len());
        self.nocc.iter().enumerate().map(|(c, &n)| density(&cs[c.min(cs.len() - 1)], n, w)).collect()
    }

    /// J and K of the densities (or their changes) `d`, from the builds `jk` of the electrons' own; channels without
    /// electrons take no build. Without exact exchange there is a single build, of J of all electrons. (Only the sum of
    /// the J counts: `jk` may give all of it for any channel.)
    pub fn build(
        &self,
        d: &[Mat<f64>],
        jk: impl FnOnce(&[&Mat<f64>]) -> Result<Vec<Jk>, String>,
    ) -> Result<Jks, String> {
        let zero = || Mat::zeros(d[0].nrows(), d[0].nrows());
        let exchange = self.around.exchange() != 0.0;
        let channels = if exchange {
            let some: Vec<&Mat<f64>> = d.iter().zip(self.nocc).filter(|(_, n)| **n > 0).map(|(d, _)| d).collect();
            let mut built = jk(&some)?.into_iter();
            let of = |&n: &usize| if n > 0 { built.next().expect("a build") } else { (zero(), Some(zero())) };
            self.nocc.iter().map(of).collect()
        } else {
            // J is linear, and that of all electrons is all there is: it goes with the first channel.
            let total = d[1..].iter().fold(d[0].clone(), |sum, d| sum + d);
            let mut of_all = vec![(jk(&[&total])?.remove(0).0, None)];
            of_all.resize_with(d.len(), || (zero(), None));
            of_all
        };
        let solvent = self.around.field.map(|f| {
            let total = d.iter().fold(zero(), |sum, d| sum + d);
            f.response(&[&total], Speed::Static).remove(0)
        });
        Ok(Jks { channels, solvent })
    }

    /// What the functional gives, if there is one, for the densities `d`: those of the orbitals `cs`, if these are known.
    pub fn functional(&self, ctx: &mut RunCtx, cs: Option<&[Mat<f64>]>, d: &[Mat<f64>]) -> Result<Option<Xc>, String> {
        let Some(xc) = &self.around.xc else { return Ok(None) };
        let occupied = self.occupied(cs);
        let made = (xc.build)(ctx, electrons(&occupied, d))?;
        if let Some(coarse) = xc.coarse {
            coarse.learn(d, &made);
        }
        Ok(Some(made))
    }

    /// The same on the way to a solution, where a coarse grid may serve, and whether it is no approximation.
    pub fn functional_on_the_way(
        &self,
        ctx: &mut RunCtx,
        cs: Option<&[Mat<f64>]>,
        d: &[Mat<f64>],
    ) -> Result<(Option<Xc>, bool), String> {
        if let Some(coarse) = self.coarse() {
            let occupied = self.occupied(cs);
            if let Some((xc, fine)) = coarse.evaluate(ctx, electrons(&occupied, d), d)? {
                return Ok((Some(xc), fine));
            }
        }
        Ok((self.functional(ctx, cs, d)?, true))
    }

    /// The functional on a coarse grid, if it is to serve on the way.
    pub fn coarse(&self) -> Option<&'a Coarse<'a>> {
        self.around.xc.and_then(|xc| xc.coarse)
    }

    /// The occupied ones of the orbitals `cs`, by channels.
    fn occupied(&self, cs: Option<&[Mat<f64>]>) -> Option<Vec<Mat<f64>>> {
        let of = |cs: &[Mat<f64>], c: usize, n: usize| cs[c.min(cs.len() - 1)].subcols(0, n).to_owned();
        cs.map(|cs| self.nocc.iter().enumerate().map(|(c, &n)| of(cs, c, n)).collect())
    }

    /// The Fock matrices of `known`.
    pub fn focks(&self, known: &Known) -> Vec<Mat<f64>> {
        let mut f = self.without_functional(&known.jk);
        if self.around.xc.is_some() {
            let xc = known.xc.as_ref().expect("the functional at these densities");
            f.iter_mut().zip(&xc.potentials).for_each(|(f, v)| *f += v);
        }
        f
    }

    /// h + J − K, with the share of exact exchange.
    pub fn without_functional(&self, jks: &Jks) -> Vec<Mat<f64>> {
        let mut hj = self.around.h.as_ref().clone();
        for j in jks.channels.iter().map(|(j, _)| j).chain(&jks.solvent) {
            hj += j;
        }
        let exchange = self.around.exchange();
        if exchange == 0.0 {
            return vec![hj; jks.channels.len()];
        }
        let share = Scale(exchange / weight(self.nocc.len()));
        jks.channels.iter().map(|(_, k)| &hj - k.as_ref().expect("exact exchange") * share).collect()
    }

    /// The energy of `known` with its Fock matrices `f`.
    ///
    /// If it differs from exact J and K (or those of a fine grid), G₀ = F₀ − h of the density D₀, by a change δ built on a grid, G = G₀ + G'[δ],
    /// then ½ tr D G has the grid's error in first order, from ½ tr D₀ G'[δ]. The exact G is symmetric, so the latter
    /// is ½ tr δ G₀, which is known. With that in its place, E₂ = ½ tr D₀ G₀ + tr δ G₀ + ½ tr δ G'[δ]: the error is of
    /// second order, and h + G is the gradient of this energy.
    ///
    /// G₀ may itself differ from exact ones by a change on a finer grid. Then E₂ starts from that of D₀, found the same way:
    /// E₂[D] = E₂[D₀] + ½ tr δ (G₀ + G). With δ from the exact density at once, the error of the coarser grid would be of
    /// first order in the change built on it, times the one on the finer grid (1e-7 for O₂, ROHF; issue #77).
    ///
    /// The functional has no part in this: its energy is that of the densities themselves.
    pub fn energy(&self, known: &Known, f: &[Mat<f64>]) -> Energy {
        let h = self.around.h.as_ref();
        let xc = known.xc.as_ref();
        assert_eq!(xc.is_some(), self.around.xc.is_some(), "a functional and its energy go together");
        // Without the functional's potentials.
        let of_f: Vec<Mat<f64>>;
        let f = match xc {
            Some(xc) => {
                of_f = minus(f, &xc.potentials);
                &of_f
            }
            None => f,
        };
        let one = known.d.iter().map(|d| dot(d, h)).sum::<f64>();
        Energy { one, two: self.two(known, f), xc: xc.map_or(0.0, |xc| xc.energy) }
    }

    /// The two-electron part of `energy`; `f` without the functional's potentials.
    fn two(&self, known: &Known, f: &[Mat<f64>]) -> f64 {
        let h = self.around.h.as_ref();
        let Some(exact) = &known.exact else {
            return 0.5 * known.d.iter().zip(f).map(|(d, f)| dot(d, &(f - h))).sum::<f64>();
        };
        let f0 = self.without_functional(&exact.jk);
        let changes = known.d.iter().zip(&exact.d).zip(f.iter().zip(&f0));
        let change = changes.map(|((d, d0), (f, f0))| dot(&(d - d0), &(&(f - h) + &(f0 - h)))).sum::<f64>();
        self.two(exact, &f0) + 0.5 * change
    }

    /// How much the energy changes by a change `change` of the densities, from `from` to `to` with their Fock matrices.
    ///
    /// All of it but the functional is quadratic in the density, so its change is exactly ½ Σ_c tr[(F_c + F'_c) δD_c],
    /// where the difference of two total energies has lost its digits near convergence. For the functional that is only
    /// the first two orders in δD: it gets the difference of its energies, but where what the difference tells beyond
    /// that is less than its own rounding.
    pub fn change(&self, change: &[Mat<f64>], from: (&Known, &[Mat<f64>]), to: (&Known, &[Mat<f64>])) -> f64 {
        let mean = |a: &[Mat<f64>], b: &[Mat<f64>]| 0.5 * super::orbitals::dot(change, &axpy(a, 1.0, b));
        let all = mean(from.1, to.1);
        let (Some(a), Some(b)) = (&from.0.xc, &to.0.xc) else {
            assert!(self.around.xc.is_none(), "a functional and its energy go together");
            return all;
        };
        let more = b.energy - a.energy - mean(&a.potentials, &b.potentials);
        if more.abs() > ROUNDING * a.energy.abs().max(b.energy.abs()) { all + more } else { all }
    }

    /// All that does not depend on the electrons.
    fn constant(&self) -> f64 {
        self.enuc + self.around.field.map_or(0.0, |f| f.constant())
    }

    /// The part of `energy` that is the electrons' interaction with the charges in the solvent, those that the nuclei
    /// induce (one-electron) and their own (two-electron).
    pub fn of_solvent(&self, known: &Known) -> Energy {
        let sum = |m: &Mat<f64>| known.d.iter().map(|d| dot(d, m)).sum::<f64>();
        match (self.around.field, &known.jk.solvent) {
            (Some(_), Some(j)) => {
                Energy { one: sum(&(self.around.h.as_ref() - self.around.gas)), two: 0.5 * sum(j), xc: 0.0 }
            }
            _ => Energy { one: 0.0, two: 0.0, xc: 0.0 },
        }
    }

    pub fn total(&self, known: &Known, f: &[Mat<f64>]) -> f64 {
        let e = self.energy(known, f);
        e.one + e.two + self.constant() + e.xc
    }

    /// The orbitals `cs` rotated by exp(κ − κᵀ), and the change of the densities. With
    /// W = exp(κ − κᵀ) − 1 the latter is w C (W_o 1_oᵀ + 1_o W_oᵀ + W_o W_oᵀ) Cᵀ: no difference of
    /// two densities, so it keeps its digits however small the rotation.
    pub fn step(&self, cs: &[Mat<f64>], k: &[Mat<f64>]) -> (Vec<Mat<f64>>, Vec<Mat<f64>>) {
        let cw: Vec<Mat<f64>> = cs.iter().zip(k).map(|(c, k)| c * expm1(&antisym(k))).collect();
        let change = |(c, &n): (usize, &usize)| {
            let s = c.min(cs.len() - 1);
            let (co, wo) = (cs[s].subcols(0, n), cw[s].subcols(0, n));
            let x = wo * co.transpose();
            (&x + x.transpose() + wo * wo.transpose()) * Scale(weight(self.nocc.len()))
        };
        let change = self.nocc.iter().enumerate().map(change).collect();
        (cs.iter().zip(&cw).map(|(c, w)| c + w).collect(), change)
    }
}

/// exp(A) − 1 by scaling and squaring with a Taylor series (A small, antisymmetric: exp(A) is
/// orthogonal to machine precision). Without the 1, small rotations keep all their digits.
fn expm1(a: &Mat<f64>) -> Mat<f64> {
    let n = a.nrows();
    let norm = (0..n).map(|i| (0..n).map(|j| a[(i, j)].abs()).sum::<f64>()).fold(0.0, f64::max);
    let squarings = if norm > 0.5 { (norm / 0.5).log2().ceil() as i32 } else { 0 };
    let a = a * faer::Scale(0.5f64.powi(squarings));
    let mut e = Mat::<f64>::zeros(n, n);
    let mut term = Mat::<f64>::identity(n, n);
    for k in 1..=12 {
        term = &term * &a * faer::Scale(1.0 / k as f64);
        e += &term;
    }
    for _ in 0..squarings {
        e = &e * &e + &e * faer::Scale(2.0);
    }
    e
}
