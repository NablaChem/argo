//! Second-order tools of the SCF: is a solution a minimum, and the way there when DIIS fails.
//!
//! DIIS finds stationary points of the energy, and some of them are saddle points: stretched N₂
//! (cc-pVDZ, 2 Å) converges 0.14 Eh above the RHF minimum, and PySCF lands there too; so do C₂,
//! TiO, triplet O₂ and B₂ ROHF, ScH and stretched water UHF. At a stationary point the orbital
//! Hessian (half of it, over the rotations that change the energy, as in `orbitals.rs`) has a
//! negative eigenvalue exactly when a rotation of the same reference lowers the energy (an
//! internal instability). Its lowest eigenpairs come from Davidson iterations, each a J/K build
//! per trial vector and spin. When one is negative the orbitals are rotated along its eigenvector
//! (by a unit step, as PySCF's `stability()` does) and the SCF continues from there.
//!
//! The analysis costs about as many J/K builds as the SCF, so it runs where saddle points are
//! found: for every open shell, and for closed shells whose gap between the highest occupied and
//! the lowest empty orbital is below [`CLOSED_GAP`]. Hartree–Fock gaps are Koopmans gaps, several
//! eV above DFT ones: in a survey of 39 closed shells (cc-pVDZ, def2-SVP for metals; PySCF's
//! stability analysis) the smallest was 6.0 eV (Cr₂), the unstable solutions had gaps of
//! 6.0–12.2 eV (Cr₂ 6.0, TiO 8.5, N₂ at 2 Å 8.6, C₂ 9.5, N₂ at 1.6 Å 12.2), the stable ones
//! 6.1–21.3 eV (p-benzyne 6.1, Be₂ 7.2, butadiene 9.7, ozone 11.9, benzene 12.8, water 18.5).
//! A threshold of a few eV would miss every instability; checked are gaps below 12.5 eV.
//! Davidson stops once the sign is clear.
//!
//! A minimum with modes almost without curvature may lie behind a barrier lower than the analysis can
//! resolve. The solution 3d⁷4s¹ of iron (quintet, def2-SVP, UHF; issue #24) has three zero modes and
//! two of 3d → 4s with a curvature of 1e-4 (elsewhere on the same almost flat valley −3e-4), and
//! 3d⁶4s², 0.09 Eh lower, lies beyond. So the energy is searched a finite step away along such modes
//! ([`beyond_barrier`]).
//!
//! DIIS also stalls: Fe (quintet, def2-SVP, UHF) crawls from a commutator of 1e-4 to 1e-7 in a
//! hundred iterations, 0.15 Eh above the minimum. When it stalls ([`stalled`]) the SCF switches to
//! trust-region Newton steps on the same orbital Hessian ([`newton`]) until converged, and hands
//! back to DIIS, which confirms the solution and checks its stability.

use std::sync::Arc;

use crate::papers::{Paper, used};
use faer::Mat;

use super::determinant::{Determinant, Jk, Known, minus};
use super::linalg::{eigh, max_abs};
use super::orbitals::{Orbitals, axpy, dot, largest, over, scaled, times};
use super::pair_repulsion::{Centers, Pair};
use crate::planner::{Kept, RunCtx};

/// Eigenvalues of the half orbital Hessian below this are an instability (hartree). Davidson
/// stops at this residual too (as PySCF's stability analysis).
pub(super) const UNSTABLE: f64 = -1e-4;
const RESIDUAL: f64 = 1e-4;
/// A minimum is soft when its lowest eigenvalue is below this (hartree; zero modes of broken
/// symmetry, as rotating the spin density of triplet O₂ ROHF about the bond). Such minima have
/// soft modes besides (C₂ RHF: 1.3e-3), along which the orbitals respond to the remaining
/// commutator g by about g/λ, and so do forces and Hessians: soft minima are converged a hundred
/// times tighter. Measured against PySCF, forces were off by 1.6e-6 (O₂ ROHF, fitted) at
/// Chemical's 1e-6, and by 1.8e-6 (C₂ RHF, fitted) even at a tenth of it.
pub(super) const SOFT: f64 = 1e-3;

/// The threshold soft minima are converged to (see [`SOFT`]).
pub(crate) fn soft_convergence(conv: f64) -> f64 {
    0.01 * conv
}

/// Closed shells are checked below this gap between the frontier orbitals (hartree; 12.5 eV).
pub(super) const CLOSED_GAP: f64 = 0.46;
/// The same without exact exchange (hartree; 1.1 eV): gaps of pure functionals are about the energies of excitations,
/// those of Hartree-Fock lack the attraction of electron and hole. Of the solutions of SVWN and PBE for 27 molecules
/// (PySCF), stretched and twisted ones, diradicals and oxides among them, those that rotations of closed shells can
/// lower had an empty orbital 0.7 eV or more below an occupied one (C₂, TiO); of those with a positive gap, from
/// 0.09 eV (BN) on, none had a curvature below 0.0128. Those of Hartree-Fock had gaps up to 12.2 eV (N₂ at 1.6 Å).
const CLOSED_GAP_PURE: f64 = 0.04;

/// The gap below which closed shells are checked with this share of exact exchange: [`CLOSED_GAP`] with all of it, and
/// [`CLOSED_GAP_PURE`] without any.
pub(super) fn closed_gap(exchange: f64) -> f64 {
    let exchange = exchange.max(0.0);
    exchange * CLOSED_GAP + (1.0 - exchange) * CLOSED_GAP_PURE
}

/// J/K builds a stability analysis takes the time of, about (per spin): for the planner's
/// estimate. Measured 19–37 (allyl, benzyl and vinyl UHF, cc-pVDZ, fitted; 1 and 4 cores).
pub(crate) const BUILDS: usize = 30;
/// The same for a closed shell whose integrals are fitted and made again by every build: its
/// responses take about two passes over them. Measured in units of the planner's estimate of a
/// build (naphthalene and anthracene, cc-pVDZ and def2-TZVPP, 10 cores): 48–64, on the other
/// routes 22–42.
const BUILDS_FITTED_DIRECT: usize = 55;
/// Atoms of a closed shell at which every second one is checked (see [`expected_builds`]).
const HALF_CHECKED: f64 = 37.0;
/// The same without exact exchange.
const HALF_CHECKED_PURE: f64 = 300.0;

/// J/K builds to expect for the stability analysis of a closed shell of `natm` atoms, for the
/// planner's estimates: the cost of one, times how likely it is with this share of exact exchange.
pub(super) fn expected_builds(natm: usize, layout: crate::planner::EriLayout, exchange: f64) -> usize {
    let builds = if layout == crate::planner::EriLayout::DfDirect { BUILDS_FITTED_DIRECT } else { BUILDS };
    (builds as f64 * likelihood(natm, exchange)).round() as usize
}

#[cfg(test)]
thread_local! {
    /// Estimates of this thread leave out the analysis of closed shells, to see what it adds.
    pub(super) static NEVER_ANALYSED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// How likely the gap of a closed shell of `natm` atoms is below [`closed_gap`].
///
/// The gap is not known when planning. It depends on the bonding (naphthalene is checked, decane
/// and Gly₁₆ are not), which the planner does not see, but it also shrinks with size: of 200 QM9
/// molecules (cc-pVDZ, 14 atoms on average) 25 were checked; of 12 larger ones (acenes, alkanes,
/// glycine peptides, penicillin V, pheophytin a; 18–138 atoms) 6. The curve n²/(n² + 37²) gives
/// 12% at 14 atoms and 6.3 of these 12. That is Hartree-Fock's; for other shares of exact exchange the half-way size is interpolated between that and the one of pure
/// functionals. Of 7 closed shells of 3 to 62 atoms with PBE0 (def2-SVP, cc-pVDZ) one was checked (anthracene: 24 atoms, 1.8%
/// expected), so it takes 2 to 4 times the estimate: what the gap is, the planner does not see (issue filed).
pub(crate) fn likelihood(natm: usize, exchange: f64) -> f64 {
    #[cfg(test)]
    if NEVER_ANALYSED.get() {
        return 0.0;
    }
    let half = HALF_CHECKED_PURE * (HALF_CHECKED / HALF_CHECKED_PURE).powf(exchange.clamp(0.0, 1.0));
    let n2 = (natm * natm) as f64;
    n2 / (n2 + half * half)
}

/// Trial vectors a stability analysis is expected to hold at most, for the planner's estimates.
const VECTORS: usize = 40;

/// The sizes of an SCF with kept fitted integrals or others, for the planner's estimates.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sizes {
    pub nbf: usize,
    pub nmo: usize,
    /// Occupied orbitals of the channel with the most.
    pub nocc: usize,
    pub channels: usize,
}

impl Sizes {
    /// Bytes of the trial vectors of a stability analysis and their products.
    pub(crate) fn vectors_bytes(self) -> u64 {
        (2 * VECTORS * self.channels * self.nmo * self.nocc * 8) as u64
    }

    /// The ways to run the stability analysis with kept fitted integrals: what is kept, the time on
    /// `cores` and the bytes of it. The planner takes the fastest that fits. `one_channel_per_set`:
    /// UHF or a closed shell, whose rotations are between occupied and empty orbitals only, as
    /// [`Kept::Whole`] needs. Newton steps keep the blocks unless it is [`Kept::Nothing`].
    pub(super) fn ways(self, naux: usize, one_channel_per_set: bool, cores: usize) -> Vec<(Kept, f64, u64)> {
        let blocks = super::jk_df::blocks_bytes(self.nmo, naux, self.nocc, self.channels);
        let way = |kept| {
            let bytes = match kept {
                Kept::Whole => blocks.max(super::jk_df::mo_bytes(self.nmo, naux, self.channels)),
                Kept::Blocks => blocks,
                Kept::Nothing => 0,
            };
            let time = super::jk_df::products_time(self.nbf, naux, self.nocc, self.channels, BUILDS, kept, cores);
            (kept, time, bytes)
        };
        let possible = |&kept: &Kept| kept != Kept::Whole || one_channel_per_set;
        let mut ways: Vec<_> =
            [Kept::Whole, Kept::Blocks, Kept::Nothing].into_iter().filter(possible).map(way).collect();
        ways.sort_by(|a, b| a.1.total_cmp(&b.1));
        // More memory must buy time.
        let mut least = u64::MAX;
        ways.retain(|w| {
            w.2 < least && {
                least = w.2;
                true
            }
        });
        ways
    }
}

/// Davidson iterations at most, and start vectors besides the two dense ones.
const MAX_ITERATIONS: usize = 40;
const START: usize = 3;
/// Ritz pairs Davidson converges. One settled on the fourth eigenvector of NO₂ (UHF,
/// aug-cc-pVDZ), at 0.10, and called a saddle point (−7.6e-4) stable on one core, though not on
/// four; two did the same without the mixed start vector. Checked against dense orbital Hessians
/// at the end points of 101 SCFs (39 closed shells, 31 open ones as UHF and as ROHF; 1 and 4
/// cores), three with the mixed start vector missed no saddle point.
const ROOTS: usize = 3;
/// Davidson stops once the residuals of its Ritz pairs are below this part of their values. A
/// lower eigenvector can hide behind it: a part c of it in the Ritz vector of θ adds only c·|θ − λ|
/// to the residual, so 0.1 lets up to a tenth of it pass unnoticed.
const RELATIVE: f64 = 0.1;
/// Ritz pairs at most where there are more soft modes than [`ROOTS`]: all are converged, and the
/// next one, which shows that there are no more (zero modes hide others: iron has five).
const MAX_ROOTS: usize = 10;
/// That is enough to call a solution unstable: the Ritz value bounds the lowest eigenvalue from
/// above. To call it stable, the search goes on once more from [`PROBES`] directions it has hardly
/// looked at (see [`probes`]) and with this limit. In a simulation on the dense orbital Hessians of
/// 390 SCF solutions (diatomics, small molecules and atoms, RHF, UHF and ROHF, three basis sets)
/// with random signs of the orbitals, the first limit alone missed 534 of 22,950 zero modes and 2
/// of 26,400 saddle points, this none, for about four products more (21 to 25) and none more where
/// the solution is unstable. (More where a mode was missed: 34 for 16 for the benzyl radical, UHF,
/// cc-pVTZ, whose lowest eigenvalue is 0.11, not 0.18.) Either measure alone still missed some. Stretched N₂ (issue #2) and O₂
/// are tested in `stability_tests.rs`.
const CONFIRMED: f64 = 0.03;
const PROBES: usize = 2;
/// Pairs of the lowest diagonals the probes are made of.
const PROBE_PAIRS: usize = 60;

/// An orbital rotation: κ per set, on the free pairs.
pub(super) type Rotation = Vec<Mat<f64>>;

/// The integrals of the SCF: exact (J/K of any density), fitted and kept (responses in one pass
/// over them, [`super::jk_df::response_df`]), or fitted and made again by every J/K build.
/// Fitted J/K need positive semidefinite densities and are not built incrementally.
#[derive(Clone, Copy)]
pub(crate) enum Integrals<'a> {
    Exact,
    /// Changes of the density from one near the solution whose J and K are exact, with approximate builds that are
    /// linear.
    Changes(&'a Arc<Known>),
    Fitted {
        t: &'a crate::integrals::DfTensor,
        /// What the plan keeps for the responses (see [`Sizes::ways`]).
        kept: Kept,
    },
    FittedDirect,
    /// Fitted or exact J, K on grids: linear builds, on the coarse grid if the tolerance allows.
    Seminumerical {
        /// Largest change of the density allowed on the coarse grid.
        change: f64,
        /// Responses on the fine grid (Newton steps), not on the coarse one (stability analysis).
        fine: bool,
        /// Newton steps converge the whole gradient to this, and below it only the modes with a
        /// curvature of their own (see [`newton`]).
        whole: f64,
        start: Start<'a>,
    },
    /// Fitted and kept, with the occupied blocks of the orbitals
    /// ([`super::jk_df::occupied_blocks`]): made once for the many responses of the same orbitals.
    Blocks(&'a crate::integrals::DfTensor, &'a [Vec<f64>]),
    /// Fitted and kept in the orbitals' basis ([`super::jk_df::MoTensor`], single precision), for
    /// the many products of a stability analysis.
    Mo(&'a super::jk_df::MoTensor),
}

/// What an SCF with K on grids starts from.
#[derive(Clone, Copy)]
pub(crate) enum Start<'a> {
    /// Nothing: J and K of the density are all from the grid.
    Nothing,
    /// Exact J and K at a density near the solution: the grid only serves changes from it.
    Exact(&'a Arc<Known>),
}

impl<'a> Integrals<'a> {
    pub(super) fn known(self) -> Option<&'a Arc<Known>> {
        match self {
            Integrals::Seminumerical { start: Start::Exact(known), .. } | Integrals::Changes(known) => Some(known),
            _ => None,
        }
    }

    /// The occupied blocks of `o`'s orbitals, with kept fitted integrals if the plan keeps them: pass
    /// them to [`Integrals::with`].
    fn blocks(self, o: &Orbitals) -> Result<Option<Vec<Vec<f64>>>, String> {
        match self {
            Integrals::Fitted { t, kept } if kept != Kept::Nothing => {
                Ok(Some(super::jk_df::occupied_blocks(t, &o.channels())?))
            }
            _ => Ok(None),
        }
    }

    fn with(self, blocks: &'a Option<Vec<Vec<f64>>>) -> Self {
        match (self, blocks) {
            (Integrals::Fitted { t, .. }, Some(b)) => Integrals::Blocks(t, b),
            _ => self,
        }
    }

    /// With responses on the fine grid, if on grids.
    fn on_fine_grid(self) -> Self {
        match self {
            Integrals::Seminumerical { change, whole, start, .. } => {
                Integrals::Seminumerical { change, fine: true, whole, start }
            }
            _ => self,
        }
    }
}

fn difference(plus: Option<Mat<f64>>, minus: Option<Mat<f64>>) -> Option<Mat<f64>> {
    Some(plus? - minus?)
}

/// J and K of the densities of some channels, as the SCF builds them. (K only where there is exact exchange. Of the J
/// only the sum counts, as in [`Determinant::build`].)
pub(super) type JkFn<'a> = dyn FnMut(&mut RunCtx, &[&Mat<f64>]) -> Result<Vec<Jk>, String> + 'a;

/// The response v_c[U] of every channel, those of solvent and functional included, for every U (occupied columns per channel): with kept
/// fitted integrals all in one pass over them, else from J/K builds of `jk`, one per channel. Fitted
/// J/K factorize the density: the response density X C_oᵀ + C_o Xᵀ is built as
/// ½ [(C_o + X)(C_o + X)ᵀ − (C_o − X)(C_o − X)ᵀ], from two positive semidefinite densities.
/// `single`: kept fitted integrals may work in single precision (see [`super::jk_df::response_df`]).
fn response(
    ctx: &mut RunCtx,
    o: &Orbitals,
    us: &[Vec<Mat<f64>>],
    ints: Integrals,
    single: bool,
    jk: &mut JkFn,
) -> Result<Vec<Vec<Mat<f64>>>, String> {
    let fitted = match ints {
        Integrals::Mo(m) => Some(super::jk_df::response_mo(m, us, o.exchange())),
        Integrals::Blocks(t, blocks) => {
            Some(super::jk_df::response_df(t, &o.channels(), Some(blocks), us, o.exchange(), single)?)
        }
        Integrals::Fitted { t, .. } => {
            Some(super::jk_df::response_df(t, &o.channels(), None, us, o.exchange(), single)?)
        }
        _ => None,
    };
    if let Some(mut v) = fitted {
        o.add_response(us, &mut v);
        return Ok(v);
    }
    // (One at a time: the potentials are large.)
    let mut out = Vec::with_capacity(us.len());
    for u in us {
        let g = potentials(ctx, o, std::slice::from_ref(u), ints, jk)?.remove(0);
        out.push(g.iter().enumerate().map(|(c, g)| o.occupied_columns(c, g)).collect());
    }
    Ok(out)
}

/// The potentials J − K_c over the functions of every channel for every U (see [`response`]), from J/K builds. They have
/// the parts of solvent and functional.
pub(super) fn potentials(
    ctx: &mut RunCtx,
    o: &Orbitals,
    us: &[Vec<Mat<f64>>],
    ints: Integrals,
    jk: &mut JkFn,
) -> Result<Vec<Vec<Mat<f64>>>, String> {
    if coulomb_alone(o, ints) {
        let mut all = us.iter().map(|u| of_all_electrons(ctx, o, o.densities(u), jk)).collect::<Result<Vec<_>, _>>()?;
        Orbitals::add_around(&mut all, o.around(us));
        return Ok(all);
    }
    let mut all = Vec::with_capacity(us.len());
    for u in us {
        let responses = o.channels().into_iter().zip(u).map(|((c, n), u)| (n > 0).then(|| (c * u, c.subcols(0, n))));
        let jks = if matches!(ints, Integrals::FittedDirect) {
            let halves = responses.map(|r| r.map(|(x, co)| [co + &x, co - &x]));
            let mut jks = of_channels(ctx, halves.collect(), jk)?;
            jks.iter_mut().flatten().for_each(|(j, k)| {
                *j *= faer::Scale(0.5);
                k.iter_mut().for_each(|k| *k *= faer::Scale(0.5));
            });
            jks
        } else {
            let change = |(x, co): (Mat<f64>, faer::MatRef<f64>)| {
                let xc = &x * co.transpose();
                &xc + xc.transpose()
            };
            of_changes(ctx, responses.map(|r| r.map(change)).collect(), ints, jk)?
        };
        all.push(o.potentials(jks));
    }
    Orbitals::add_around(&mut all, o.around(us));
    Ok(all)
}

/// The potentials J − K_c of any densities A Aᵀ − B Bᵀ of the channels (`None`: no electrons). They have the
/// parts of solvent and functional.
pub(super) fn potentials_of(
    ctx: &mut RunCtx,
    o: &Orbitals,
    densities: &[Vec<Option<[Mat<f64>; 2]>>],
    ints: Integrals,
    jk: &mut JkFn,
) -> Result<Vec<Vec<Mat<f64>>>, String> {
    let change = |[a, b]: &[Mat<f64>; 2]| a * a.transpose() - b * b.transpose();
    let changes = |d: &Vec<Option<_>>| d.iter().map(|d| d.as_ref().map(change)).collect::<Vec<_>>();
    if coulomb_alone(o, ints) {
        let mut all =
            densities.iter().map(|d| of_all_electrons(ctx, o, changes(d), jk)).collect::<Result<Vec<_>, _>>()?;
        Orbitals::add_around(&mut all, o.around_of(densities.iter().map(changes)));
        return Ok(all);
    }
    let mut all = Vec::with_capacity(densities.len());
    for d in densities {
        let jks = match ints {
            Integrals::Exact | Integrals::Changes(_) | Integrals::Seminumerical { .. } => {
                of_changes(ctx, changes(d), ints, jk)?
            }
            _ => of_channels(ctx, d.clone(), jk)?,
        };
        all.push(o.potentials(jks));
    }
    let around = o.around_of(densities.iter().map(changes));
    Orbitals::add_around(&mut all, around);
    Ok(all)
}

/// J and K of the changes `ds` of the densities of the channels (`None`: no electrons), in one call.
fn of_changes(
    ctx: &mut RunCtx,
    ds: Vec<Option<Mat<f64>>>,
    ints: Integrals,
    jk: &mut JkFn,
) -> Result<Vec<Option<Jk>>, String> {
    let some: Vec<&Mat<f64>> = ds.iter().flatten().collect();
    let mut built = match ints {
        Integrals::Seminumerical { fine, .. } => changes_on_grid(ctx, &some, fine, jk)?,
        _ => jk(ctx, &some)?,
    }
    .into_iter();
    Ok(ds.iter().map(|d| d.as_ref().and_then(|_| built.next())).collect())
}

/// J and K of the densities A Aᵀ − B Bᵀ of the channels (`None`: no electrons), from fitted integrals, which factorize
/// the densities: they have to be positive.
fn of_channels(ctx: &mut RunCtx, ds: Vec<Option<[Mat<f64>; 2]>>, jk: &mut JkFn) -> Result<Vec<Option<Jk>>, String> {
    let mut of = |a: &Mat<f64>| Ok::<_, String>(jk(ctx, &[&(a * a.transpose())])?.remove(0));
    let mut one = |[a, b]: [Mat<f64>; 2]| {
        let ((jp, kp), (jm, km)) = (of(&a)?, of(&b)?);
        Ok((jp - jm, difference(kp, km)))
    };
    ds.into_iter().map(|d| d.map(&mut one).transpose()).collect()
}

/// Whether the change of the density of all electrons is all that J and K are to be built of: without exact exchange, by
/// builds that take any density.
fn coulomb_alone(o: &Orbitals, ints: Integrals) -> bool {
    o.exchange() == 0.0 && matches!(ints, Integrals::Exact | Integrals::Changes(_))
}

/// The potentials of all channels from one build, for the changes `ds` of their densities.
fn of_all_electrons(
    ctx: &mut RunCtx,
    o: &Orbitals,
    ds: Vec<Option<Mat<f64>>>,
    jk: &mut JkFn,
) -> Result<Vec<Mat<f64>>, String> {
    let mut all: Vec<Option<Jk>> = ds.iter().map(|_| None).collect();
    if let Some(total) = ds.into_iter().flatten().reduce(|a, b| a + b) {
        all[0] = Some((jk(ctx, &[&total])?.remove(0).0, None));
    }
    Ok(o.potentials(all))
}

/// Seminumerical J and K of changes of the densities of some channels, on the fine or the coarse grid. The changes are
/// scaled to a largest element of one for the builds, so that what screening leaves out is relative
/// to them however small they are: the build is as linear as the Newton steps take it to be.
pub(super) fn changes_on_grid(
    ctx: &mut RunCtx,
    ds: &[&Mat<f64>],
    fine: bool,
    jk: &mut JkFn,
) -> Result<Vec<Jk>, String> {
    let size = ds.iter().map(|d| max_abs(d)).fold(0.0, f64::max);
    if size == 0.0 {
        return Ok(ds.iter().map(|d| ((*d).clone(), Some((*d).clone()))).collect());
    }
    let tolerance = ctx.tolerance();
    ctx.set_tolerance(if fine { 0.0 } else { super::jk_snk::COARSE_TOLERANCE });
    let scaled: Vec<Mat<f64>> = ds.iter().map(|d| *d * faer::Scale(1.0 / size)).collect();
    let built = jk(ctx, &scaled.iter().collect::<Vec<_>>());
    ctx.set_tolerance(tolerance);
    let size = faer::Scale(size);
    Ok(built?.into_iter().map(|(j, k)| (j * size, k.map(|k| k * size))).collect())
}

/// The half orbital Hessian A of `o` applied to rotations κ (per set, on the free pairs), in
/// single precision if `single` (see [`response`]).
fn hessian(
    ctx: &mut RunCtx,
    o: &Orbitals,
    b: &[Vec<Mat<f64>>],
    ints: Integrals,
    single: bool,
    jk: &mut JkFn,
) -> Result<Vec<Vec<Mat<f64>>>, String> {
    let us: Vec<Vec<Mat<f64>>> = b.iter().map(|k| o.rotation_columns(k)).collect();
    let v = response(ctx, o, &us, ints, single, jk)?;
    Ok(b.iter().zip(&v).map(|(k, v)| o.hessian(k, v)).collect())
}

/// [`hessian`] of one rotation with all that the integrals `ints` keep for many.
#[cfg(test)]
pub(super) fn product(
    ctx: &mut RunCtx,
    o: &Orbitals,
    k: &Rotation,
    ints: Integrals,
    jk: &mut JkFn,
) -> Result<Rotation, String> {
    let (mo, blocks) = (mo_tensor(o, ints)?, ints.blocks(o)?);
    let ints = mo.as_ref().map_or(ints.with(&blocks), Integrals::Mo);
    Ok(hessian(ctx, o, std::slice::from_ref(k), ints, false, jk)?.remove(0))
}

/// `v` orthogonalized against `b` and `new` (twice) and normalized; `None` if nothing is left of it.
fn orthonormal(b: &[Rotation], new: &[Rotation], mut v: Rotation) -> Option<Rotation> {
    for _ in 0..2 {
        for bk in b.iter().chain(new) {
            v = axpy(&v, -dot(bk, &v), bk);
        }
    }
    let n = dot(&v, &v).sqrt();
    (n > 1e-8).then(|| scaled(&v, 1.0 / n))
}

/// The [`super::jk_df::MoTensor`] of `o` for a stability analysis, with kept fitted integrals and
/// if the plan keeps it.
fn mo_tensor(o: &Orbitals, ints: Integrals) -> Result<Option<super::jk_df::MoTensor>, String> {
    match ints {
        Integrals::Fitted { t, kept: Kept::Whole } if o.one_channel_per_set() => {
            super::jk_df::mo_tensor(t, &o.channels()).map(Some)
        }
        _ => Ok(None),
    }
}

/// [`PROBES`] directions among the pairs of the lowest diagonals (`pairs`, sorted, with their two-electron
/// part: without it they missed the zero mode of triplet N₂, issue #80) that the space
/// `b` covers least, where an eigenvector it has missed is most likely to be: the largest
/// eigenvectors of w (1 − b bᵀ) w over these pairs, w the inverse square root of the diagonal.
/// Orthonormal to `b`; they cost no product to find.
fn probes(o: &Orbitals, pairs: &[Pair], b: &[Vec<Mat<f64>>]) -> Vec<Vec<Mat<f64>>> {
    let pairs = &pairs[..pairs.len().min(PROBE_PAIRS)];
    let w: Vec<f64> = pairs.iter().map(|p| p.0.max(1e-2).sqrt().recip()).collect();
    let covered = Mat::from_fn(pairs.len(), b.len(), |i, k| b[k][pairs[i].1][(pairs[i].2, pairs[i].3)]);
    let covered = &covered * covered.transpose();
    let left =
        Mat::from_fn(pairs.len(), pairs.len(), |i, j| w[i] * (if i == j { 1.0 } else { 0.0 } - covered[(i, j)]) * w[j]);
    let (_, y) = eigh(&left);
    let mut new: Vec<Vec<Mat<f64>>> = Vec::new();
    for k in (0..pairs.len()).rev().take(PROBES) {
        let mut v = o.rotation(|_, _, _| 0.0);
        for (i, &(_, s, p, q)) in pairs.iter().enumerate() {
            v[s][(p, q)] = w[i] * y[(i, k)];
        }
        new.extend(orthonormal(b, &new, v));
    }
    new
}

/// What the stability analysis finds. Rotations are κ per set on the free pairs, of unit norm.
pub(super) struct Curvature {
    /// The lowest eigenvalue of the half orbital Hessian (an upper bound).
    pub lowest: f64,
    /// The rotation that leads away from an instability, if it is one.
    pub down: Option<Rotation>,
    /// Else the modes with an eigenvalue below [`SOFT`], orthonormal.
    pub soft: Vec<Rotation>,
}

/// The stability analysis of the orbitals `o`.
pub(super) fn instability(
    ctx: &mut RunCtx,
    o: &Orbitals,
    centers: &Centers,
    ints: Integrals,
    jk: &mut JkFn,
) -> Result<Curvature, String> {
    let t = std::time::Instant::now();
    let nsets = o.sets.len();
    let diag = o.diagonal();
    let mut pairs: Vec<Pair> = (0..nsets)
        .flat_map(|s| o.pairs(s).map(move |(p, q)| (s, p, q)))
        .map(|(s, p, q)| (diag[s][(p, q)], s, p, q))
        .collect();
    if pairs.is_empty() {
        return Ok(Curvature { lowest: f64::INFINITY, down: None, soft: Vec::new() });
    }
    used(&[Paper::SeegerPople1977, Paper::Davidson1975]);
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let zero = || o.rotation(|_, _, _| 0.0);
    let weighted = |s: usize, p: usize, q: usize| 1.0 / diag[s][(p, q)].abs().max(1e-2);
    // Start: the pairs of the lowest diagonals, and every pair weighted by its inverse diagonal
    // (as PySCF). Without that one, instabilities behind zero eigenvalues (rotations among
    // degenerate orbitals of a linear molecule, say) were missed: N₂ at 2 Å, B₂ triplet ROHF.
    let mut b: Vec<Vec<Mat<f64>>> = pairs
        .iter()
        .take(START)
        .map(|&(_, s, p, q)| {
            let mut v = zero();
            v[s][(p, q)] = 1.0;
            v
        })
        .collect();
    b.extend(orthonormal(&b, &[], o.rotation(weighted)));
    // And the same with signs from a fixed hash of the pair: deterministic, and without the
    // symmetry of the molecule, which the dense vector has and Davidson keeps (a mode that breaks
    // it, the difference of two degenerate pairs, was found only by rounding noise: N₂ triplet
    // ROHF at 2 Å, on some core counts).
    let sign = |s: usize, p: usize, q: usize| {
        let mut h = (s as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (p as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
            ^ (q as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= h >> 31;
        h = h.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        if (h >> 40) & 1 == 0 { 1.0 } else { -1.0 }
    };
    b.extend(orthonormal(&b, &[], o.rotation(|s, p, q| sign(s, p, q) * weighted(s, p, q))));
    let mo = mo_tensor(o, ints)?;
    let blocks = if mo.is_some() { None } else { ints.blocks(o)? };
    let ints = match &mo {
        Some(m) => Integrals::Mo(m),
        None => ints.with(&blocks),
    };
    // Single precision: its errors (about 10⁻⁶ of the products) are far below the residual
    // Davidson stops at.
    let mut ab = hessian(ctx, o, &b, ints, true, jk)?;
    let mut limit = RELATIVE;
    for it in 1..=MAX_ITERATIONS {
        let m = b.len();
        let g = Mat::from_fn(m, m, |i, j| 0.5 * (dot(&b[i], &ab[j]) + dot(&b[j], &ab[i])));
        let (thetas, y) = eigh(&g);
        let combine = |vs: &[Vec<Mat<f64>>], root: usize| -> Vec<Mat<f64>> {
            vs.iter().enumerate().fold(zero(), |sum, (i, v)| axpy(&sum, y[(i, root)], v))
        };
        // The lowest ROOTS Ritz pairs, each corrected until its residual is small against its value:
        // θ₀ bounds the lowest eigenvalue from above, and below the threshold it is an
        // instability; above it only the sign matters, but a single root can settle on a higher
        // eigenvector that the start vectors favour while the lowest has hardly entered the space.
        let (mut lowest, mut new) = (None, Vec::<Vec<Mat<f64>>>::new());
        let nsoft = thetas.iter().filter(|&&theta| theta < SOFT).count().min(MAX_ROOTS);
        for root in 0..ROOTS.max(nsoft + 1).min(MAX_ROOTS).min(m) {
            let theta = thetas[root];
            let (x, ax) = (combine(&b, root), combine(&ab, root));
            let r = axpy(&ax, -theta, &x);
            let rn = dot(&r, &r).sqrt();
            if rn >= RESIDUAL.max(limit * theta.abs()) {
                // Davidson: r / (diag − θ), orthogonalized against the space.
                let t = o.rotation(|s, p, q| {
                    let den = diag[s][(p, q)] - theta;
                    r[s][(p, q)] / if den.abs() < 1e-2 { 1e-2_f64.copysign(den) } else { den }
                });
                new.extend(orthonormal(&b, &new, t));
            }
            lowest.get_or_insert((theta, x, rn));
        }
        let (theta, x, rn) = lowest.expect("a root");
        // An instability is followed only once its vector has converged like the other roots: a
        // Ritz vector at the first θ below the threshold (residual 2e-1 for stretched water,
        // 6-31G) points somewhere different on every run, and a rotation along it ends in either
        // of two minima 1e-2 apart. (To follow any converged root, not the lowest one, saves products but takes as
        // many iterations more.)
        let leave = theta < UNSTABLE && rn < RESIDUAL.max(RELATIVE * theta.abs());
        // Stable so far: look for a lower eigenvector once more before saying so.
        if new.is_empty() && !leave && limit == RELATIVE {
            limit = CONFIRMED;
            new = probes(o, &centers.lowest(o, &pairs), &b);
        }
        if leave || new.is_empty() || it == MAX_ITERATIONS {
            ctx.progress(&format!(
                "  stability: lowest orbital Hessian eigenvalue {theta:.2e} (residual {rn:.0e}, {} vectors) {:.2} s",
                b.len(),
                t.elapsed().as_secs_f64()
            ));
            if theta >= UNSTABLE {
                let soft = (0..nsoft).map(|root| combine(&b, root)).collect();
                return Ok(Curvature { lowest: theta, down: None, soft });
            }
            let norm = dot(&x, &x).sqrt();
            return Ok(Curvature { lowest: theta, down: Some(scaled(&x, 1.0 / norm)), soft: Vec::new() });
        }
        ab.extend(hessian(ctx, o, &new, ints, true, jk)?);
        b.extend(new);
    }
    unreachable!("Davidson returns by its last iteration")
}

/// The way down from a saddle point along the unstable direction κ (unit norm): the orbitals
/// rotated by ±t κ at the lowest energy of t = ¼, ½, 1, … (doubled while the energy falls, up to
/// [`MAX_STEP`]) on either side.
///
/// Both the side and the length matter. Stretched water (RHF/6-31G) has minima 1.1e-2 apart on
/// the two sides of its saddle point, and a unit step went to either; steps below 0.25 let DIIS
/// return to the saddle point. The side reaching lower along the line led to the lower minimum.
pub(super) fn descend(
    ctx: &mut RunCtx,
    det: &Determinant,
    sets: &[&Mat<f64>],
    k: &[Mat<f64>],
    jk: &mut JkFn,
) -> Result<Vec<Mat<f64>>, String> {
    let cs: Vec<Mat<f64>> = sets.iter().map(|&c| c.clone()).collect();
    let mut best: Option<(f64, f64, Vec<Mat<f64>>)> = None;
    for side in [1.0, -1.0] {
        let mut t = FIRST_STEP;
        let mut previous = f64::INFINITY;
        while t <= MAX_STEP {
            let (c, _) = det.step(&cs, &scaled(k, side * t));
            let d = det.densities(&c);
            let jks = det.build(&d, |d| jk(ctx, d))?;
            let xc = det.functional(ctx, Some(&c), &d)?;
            let built = Known { d, jk: jks, xc, exact: None };
            let e = det.total(&built, &det.focks(&built));
            if best.as_ref().is_none_or(|b| e < b.0) {
                best = Some((e, side * t, c));
            }
            if e >= previous {
                break;
            }
            previous = e;
            t *= 2.0;
        }
    }
    let (e, t, c) = best.expect("a step");
    ctx.decide(&format!("  unstable: the orbitals rotated by {t:+.2} along the lowest eigenvector, E={e:.12}"));
    Ok(c)
}

/// Orbitals of lower energy at the distance [`BEYOND`] from the minimum `sets`, rotated along its
/// `soft` modes; `None` if there are none.
///
/// The modes are searched together, not one by one: the analysis cannot tell a curvature of 1e-4 from
/// zero, so its modes are any mixture of those that lead down and those that lead nowhere. The energy
/// is minimized on the sphere of their unit vectors y by conjugate gradients along great circles, from
/// two opposite points (the energy differs between them by its odd terms, which lead down at one of
/// them). A single mode has only these two.
///
/// Second-order steps have to follow: they only go down, while DIIS returned to the minimum (iron).
pub(super) fn beyond_barrier(
    ctx: &mut RunCtx,
    det: &Determinant,
    sets: &[&Mat<f64>],
    soft: &[Rotation],
    ints: Integrals,
    jk: &mut JkFn,
) -> Result<Option<Vec<Mat<f64>>>, String> {
    if soft.is_empty() {
        return Ok(None);
    }
    let ints = ints.on_fine_grid();
    let cs: Vec<Mat<f64>> = sets.iter().map(|&c| c.clone()).collect();
    let here = build_all(ctx, det, ints, &cs, jk)?;
    let f = det.focks(&here);
    // The change of the energy at y, its gradient there (within the soft modes) and the orbitals.
    let mut at = |y: &[f64]| -> Result<(f64, Vec<f64>, Vec<Mat<f64>>), String> {
        let zero = scaled(&soft[0], 0.0);
        let kappa = soft.iter().zip(y).fold(zero, |sum, (k, y)| axpy(&sum, BEYOND * y, k));
        let (c, dd) = det.step(&cs, &kappa);
        let there = build_all(ctx, det, ints, &c, jk)?;
        let f_new = det.focks(&there);
        let de = det.change(&dd, (&here, &f), (&there, &f_new));
        let g = Orbitals::new(c.iter().collect(), det.nocc, &f_new).gradient();
        // dE = 2 g·dκ, as in [`newton`].
        let g = soft.iter().map(|k| 2.0 * BEYOND * dot(&g, k)).collect();
        Ok((de, g, c))
    };
    let vdot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let plus =
        |a: f64, x: &[f64], b: f64, y: &[f64]| -> Vec<f64> { x.iter().zip(y).map(|(x, y)| a * x + b * y).collect() };
    let (mut lowest, mut builds) = (f64::INFINITY, 0);
    for side in [1.0, -1.0] {
        let mut y = vec![side / (soft.len() as f64).sqrt(); soft.len()];
        let (mut e, mut g, mut c) = at(&y)?;
        let mut left = BEYOND_BUILDS - 1;
        // The angle of the next step, and the last direction with the gradient it was made from.
        let mut angle = 0.5f64;
        let mut last: Option<(Vec<f64>, Vec<f64>)> = None;
        while e > -BELOW && soft.len() > 1 && left > 0 {
            // Downhill, tangential to the sphere (Polak–Ribière).
            let down = plus(-1.0, &g, vdot(&g, &y), &y);
            if vdot(&down, &down).sqrt() < 0.1 * BELOW {
                break;
            }
            let mut u = down.clone();
            if let Some((direction, before)) = &last {
                let beta = vdot(&down, &plus(1.0, &down, -1.0, before)) / vdot(before, before);
                let conjugate = plus(1.0, &down, beta.max(0.0), direction);
                let conjugate = plus(1.0, &conjugate, -vdot(&conjugate, &y), &y);
                if vdot(&conjugate, &down) > 0.0 {
                    u = conjugate;
                }
            }
            let length = vdot(&u, &u).sqrt();
            let slope = -vdot(&down, &u) / length;
            let u: Vec<f64> = u.iter().map(|u| u / length).collect();
            let mut moved = false;
            while left > 0 && !moved {
                left -= 1;
                let (sin, cos) = angle.sin_cos();
                let z = plus(cos, &y, sin, &u);
                let (e_new, g_new, c_new) = at(&z)?;
                // The minimum of the parabola through both energies and the slope.
                let quadratic = (e_new - e - slope * angle) / (angle * angle);
                let best = if quadratic > 0.0 { -0.5 * slope / quadratic } else { 2.0 * angle };
                moved = e_new < e;
                if moved {
                    last = Some((plus(-sin, &y, cos, &u).iter().map(|x| x * length).collect(), down.clone()));
                    (y, e, g, c) = (z, e_new, g_new, c_new);
                    angle = best.clamp(0.25 * angle, 1.2);
                } else {
                    angle = best.clamp(0.1 * angle, 0.5 * angle);
                }
            }
        }
        builds += BEYOND_BUILDS - left;
        lowest = lowest.min(e);
        if e < -BELOW {
            ctx.progress(&format!(
                "  lower beyond a barrier along {} soft modes: dE={e:+.1e}, {builds} builds",
                soft.len()
            ));
            return Ok(Some(c));
        }
    }
    ctx.progress(&format!("  nothing lower along {} soft modes: dE={lowest:+.1e}, {builds} builds", soft.len()));
    Ok(None)
}

/// Where [`beyond_barrier`] looks, in units of the unit-norm rotation. For iron (3d⁷4s¹), searches
/// from six random starts found the way down in 2–10 builds each at 0.35, and missed it once at 0.25
/// and at 0.5; at 0.1 it is not beyond the barrier.
const BEYOND: f64 = 0.35;
/// J/K builds of each of its two searches at most.
const BEYOND_BUILDS: usize = 12;
/// How much lower the energy has to be there (hartree): clear of [`ENERGY_NOISE`] and of what grids
/// make of a zero mode. Iron: 2.4e-5.
const BELOW: f64 = 1e-5;

/// First and largest step of [`descend`], in units of the unit-norm rotation.
const FIRST_STEP: f64 = 0.25;
const MAX_STEP: f64 = 2.0;

/// DIIS has stalled, given (error, energy) of every iteration since the last restart, when
///
/// - the smallest error of the last [`STALL_WINDOW`] iterations is not half the smallest one
///   before them, or
/// - the energy oscillates: it turns (a local extremum) at least [`TURNS`] times in the last
///   [`OSCILLATION_WINDOW`] iterations while the error falls less than tenfold over them. The
///   number of turns of the energy in a window of ten iterations is the strongest early sign of a
///   failing SCF in Dong, Liu, JCTC (2026), doi:10.1021/acs.jctc.6c00928 (doublet anions of QM9,
///   UHF/6-31++G**). Changes below [`ENERGY_NOISE`] are noise of the J/K builds, not turns.
///
/// `enuc` (the nuclear repulsion) identifies the molecule to tests that declare a stall.
pub(super) fn stalled(history: &[(f64, f64)], enuc: f64) -> bool {
    let n = history.len();
    #[cfg(test)]
    if tests::STALLS.lock().unwrap().contains(&(enuc.to_bits(), n)) {
        return true;
    }
    #[cfg(not(test))]
    let _ = enuc;
    let min = |h: &[(f64, f64)]| h.iter().map(|x| x.0).fold(f64::INFINITY, f64::min);
    if n >= 2 * STALL_WINDOW && min(&history[n - STALL_WINDOW..]) > 0.5 * min(&history[..n - STALL_WINDOW]) {
        return true;
    }
    // The first iteration (from the guess) is no part of the trend.
    if n < OSCILLATION_WINDOW + 1 {
        return false;
    }
    used(&[Paper::DongLiu2026]);
    let window = &history[n - OSCILLATION_WINDOW..];
    let de: Vec<f64> = window.windows(2).map(|w| w[1].1 - w[0].1).collect();
    let turns =
        de.windows(2).filter(|d| d[0].abs() > ENERGY_NOISE && d[1].abs() > ENERGY_NOISE && d[0] * d[1] < 0.0).count();
    turns >= TURNS && min(window) > 0.1 * window[0].0
}
const STALL_WINDOW: usize = 12;
const OSCILLATION_WINDOW: usize = 10;
const TURNS: usize = 4;
pub(super) const ENERGY_NOISE: f64 = 1e-6;

/// J and K, and what the functional gives, of the whole densities of the orbitals `cs`: J and K on grids from known ones
/// on, if there are any.
fn build_all(
    ctx: &mut RunCtx,
    det: &Determinant,
    ints: Integrals,
    cs: &[Mat<f64>],
    jk: &mut JkFn,
) -> Result<Known, String> {
    let d = det.densities(cs);
    let mut built = ints.known().map(Known::from_exact).unwrap_or_else(|| Known::nothing(d[0].nrows(), d.len()));
    let change = det.build(&minus(&d, &built.d), |d| jk(ctx, d))?;
    let xc = det.functional(ctx, Some(cs), &d)?;
    built.advance(d, change, xc);
    Ok(built)
}

/// Gradient norm from which the Newton steps' Hessian products are in single precision: the
/// conjugate gradients then stop at a residual of √‖g‖ ≥ 1% of ‖g‖.
const SINGLE_GRADIENT: f64 = 1e-4;

/// Newton steps at most, and the first trust radius.
pub(crate) const NEWTON_STEPS: usize = 64;
const RADIUS: f64 = 0.5;

/// Part of the gradient below which the share of the determined modes (see [`newton`]) is taken for
/// that of the others: the Ritz vectors do not separate them better. Where `whole` is the threshold of
/// the accuracy level, 1% of it is that of soft minima ([`soft_convergence`]).
const UNDETERMINED: f64 = 0.01;

/// Curvature (hartree, either sign) from which on a mode is told from a zero mode, whose curvature
/// is an error of the grids.
const DETERMINED: f64 = -UNSTABLE / 9.0;

/// Second-order SCF from the orbitals `cs` (sets as in [`Determinant`]), until the largest
/// element of the energy gradient is below `conv`: trust-region Newton steps, each solved by
/// truncated conjugate gradients (Steihaug) on the orbital Hessian, preconditioned by its
/// diagonal; a step is kept only if it lowers the energy. Returns the orbitals, and with
/// seminumerical integrals J and K.
///
/// The steps need energies, gradients and Hessians of one smooth function:
///
/// - The energy is quadratic in the density but for a functional, so a step ΔD changes it by exactly
///   ½ Σ_σ tr[(F_σ + F'_σ) ΔD_σ]. The difference of two total energies has lost these digits
///   near convergence. (With a functional: [`Determinant::change`].)
/// - Seminumerical J and K follow the density by its changes. Built from the full density at every
///   step, which pairs were screened out changed from step to step: energies scattered by 1e-9
///   hartree, and steps were rejected until the trust radius vanished.
/// - Changes and Hessian are on the fine grid, that of the first build. The coarse grid does not
///   do: soft modes have curvatures as small as the grids' errors. Where the exact energy does not
///   change (the open shell of triplet B₂ or O₂, ROHF, turned about the bond) the grids disagree
///   even on the sign, and steps on the coarse one leave the minimum of the fine one.
///
/// Even so grid, cutoffs and screening do not have the symmetry of the molecule: along such a zero
/// mode the energy varies by some 1e-8 hartree, and plain Newton steps creep down that slope
/// without end. (Finer grids do not help; all sources would have to be tightened together.) So:
///
/// - The steps solve (A + μ) κ = −g. μ starts at the curvature below which the stability analysis
///   tells a mode from an instability (−[`UNSTABLE`]), and falls while the model holds.
/// - Once the whole gradient is below `whole` (see [`Integrals::Seminumerical`]; with other integrals only with a
///   functional, there the threshold of the accuracy level, and in a solvent, whose surface has points and so such zero
///   modes, there what a soft minimum needs, as the slope along them is more than noise above it), only modes with a
///   curvature of their own ([`DETERMINED`]) are converged on to `conv`, and the others stay where
///   they are. With μ = −[`UNSTABLE`] again, the conjugate gradients span the space the modes are
///   found in ([`Path::determined`]). The step goes to the stationary point of the determined ones,
///   uphill along those of slightly negative curvature, so it is kept if the model holds, not if the
///   energy falls. Their share of the gradient is what is tested (see [`UNDETERMINED`]).
///
/// Valleys almost without curvature are bent: a step along the floor ends on the wall, where the
/// energy is higher although the floor falls, and a radius small enough to avoid that takes dozens
/// of steps (iron, issue #26; the Maratos effect of constrained minimization). So a step whose model
/// is poor is not judged alone but with a second one from where it ends, which leads back to the
/// floor, against the model of the first (the watchdog technique: Chamberlain, Powell, Lemaréchal,
/// Pedersen, Math. Program. Study 16, 1 (1982)). The second one is cheap: the wall is steep, so few
/// conjugate gradients solve for it. If the pair fails too, the shorter step lies on the path
/// of the first one's conjugate gradients ([`Path::shorter`]) and costs no products.
pub(super) fn newton(
    ctx: &mut RunCtx,
    det: &Determinant,
    ints: Integrals,
    mut cs: Vec<Mat<f64>>,
    conv: f64,
    jk: &mut JkFn,
) -> Result<(Vec<Mat<f64>>, Option<Known>), String> {
    #[cfg(test)]
    tests::NEWTON_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    used(&[Paper::Bacskay1981, Paper::Steihaug1983]);
    let ints = ints.on_fine_grid();
    let by_changes = matches!(ints, Integrals::Seminumerical { .. });
    let whole = match ints {
        Integrals::Seminumerical { whole, .. } => Some(whole),
        // (A functional's grid leaves a gradient of a few 1e-10 along a zero mode: more than a soft minimum is to have at
        // the level that asks for the most.)
        _ if det.around.xc.is_some() => Some(ctx.scf_gradient()),
        _ => det.around.field.map(|_| soft_convergence(ctx.scf_gradient())),
    };
    // Zero modes have a curvature that is an error of the grids.
    let on_grids = by_changes || det.around.xc.is_some();
    let mut shift = if on_grids { -UNSTABLE } else { 0.0 };
    let mut built = build_all(ctx, det, ints, &cs, jk)?;
    let mut f = det.focks(&built);
    let mut e = det.total(&built, &f);
    let mut radius = RADIUS;
    let mut watch: Option<Watch> = None;
    // The conjugate gradients' path from these orbitals, after a step along it that failed.
    let mut known: Option<Path> = None;
    // What the determined modes had of the gradient before the last step, if that was one along them
    // and was kept.
    let mut share = f64::INFINITY;
    for step in 1..=NEWTON_STEPS {
        let t_step = std::time::Instant::now();
        let o = Orbitals::new(cs.iter().collect(), det.nocc, &f);
        let g = o.gradient();
        let gmax = largest(&g);
        if gmax < conv && watch.is_none() {
            return Ok((cs, by_changes.then_some(built)));
        }
        let precond = o.preconditioner();
        let last = watch.is_none() && whole.is_some_and(|whole| gmax < whole);
        let mu = if last { -UNSTABLE } else { shift };
        // What the determined modes may have left of the gradient, and no need to solve for much less.
        let left = conv.max(UNDETERMINED * gmax);
        let enough = if last { 0.1 * left } else { 0.0 };
        let shorter = known.take().and_then(|path| path.shorter(radius, &precond));
        let (o, mut solution) = match shorter {
            Some(step) => (o, step),
            None => {
                let o = det.respond(o)?;
                let step = steihaug(ctx, &o, &g, &precond, radius, mu, enough, ints, jk)?;
                (o, step)
            }
        };
        let iterations = solution.iterations;
        let before = std::mem::replace(&mut share, f64::INFINITY);
        let mut now = f64::INFINITY;
        // Whether the step is one to the stationary point of the determined modes.
        let filtered = last && solution.inside;
        if filtered {
            solution = solution.path.determined(&g, &o);
            // These steps solve for the share exactly, so what does not shrink is noise of the grids.
            now = largest(&solution.a_kappa);
            if now < left || now >= before {
                return Ok((cs, Some(built)));
            }
            let length = norm(&solution.kappa, &precond);
            if length > radius {
                let t = radius / length;
                (solution.kappa, solution.a_kappa) = (scaled(&solution.kappa, t), scaled(&solution.a_kappa, t));
            }
        }
        let Step { kappa, a_kappa, inside, path, .. } = solution;
        let model = dot(&g, &kappa) + 0.5 * dot(&kappa, &a_kappa);
        let (trial, dd) = det.step(&cs, &kappa);
        let new = if by_changes {
            let change = det.build(&dd, |d| changes_on_grid(ctx, d, true, jk))?;
            let mut new = built.clone();
            let d = axpy(&built.d, 1.0, &dd);
            let xc = det.functional(ctx, Some(&trial), &d)?;
            new.advance(d, change, xc);
            new
        } else {
            build_all(ctx, det, ints, &trial, jk)?
        };
        let f_new = det.focks(&new);
        let de = det.change(&dd, (&built, &f), (&new, &f_new));
        // The quadratic model predicts ΔE = 2 (g·κ + ½ κ·Aκ).
        let ratio = quality(de, 2.0 * model);
        ctx.progress(&format!(
            "  newton {step:>3}  E={:.12}  dE={de:+.2e}  grad={gmax:.2e}  ratio={ratio:.2}  radius={radius:.2e}  cg={iterations}  {:.2} s",
            e + de,
            t_step.elapsed().as_secs_f64()
        ));
        #[cfg(test)]
        tests::STEPS.lock().unwrap().push((det.enuc.to_bits(), step, iterations));
        let length = norm(&kappa, &precond);
        // The second step of a pair is judged with the first, by the model of the first.
        if let Some(start) = watch.take() {
            let ratio = quality(start.de + de, start.model);
            if start.de + de < 0.0 {
                (cs, built, f, e) = (trial, new, f_new, e + de);
            } else {
                (cs, built, f, e) = (start.cs, start.built, start.f, start.e);
                known = Some(start.path);
            }
            if ratio < 0.25 {
                radius = 0.25 * start.length;
                if on_grids {
                    shift = (4.0 * shift).min(-UNSTABLE);
                }
            } else if ratio > 0.75 && start.length > 0.9 * radius {
                radius = (2.0 * radius).min(1.0);
            }
            continue;
        }
        if !filtered && ratio < 0.75 {
            used(&[Paper::Chamberlain1982]);
            watch = Some(Watch { cs, built, f, e, de, model: 2.0 * model, length, path });
            (cs, built, f, e) = (trial, new, f_new, e + de);
            continue;
        }
        let scale = dot(&kappa, &a_kappa) + mu * dot(&kappa, &kappa);
        let holds = (de - 2.0 * model).abs() < 0.75 * scale;
        if if filtered { !holds } else { ratio < 0.25 } {
            radius = 0.25 * length;
        } else if ratio > 0.75 && length > 0.9 * radius {
            radius = (2.0 * radius).min(1.0);
        }
        if on_grids && !last {
            if ratio < 0.25 {
                shift = (4.0 * shift).min(-UNSTABLE);
            } else if ratio > 0.75 && inside {
                shift *= 0.25;
            }
        }
        if if filtered { holds } else { de < 0.0 } {
            share = now;
            (cs, built, f, e) = (trial, new, f_new, e + de);
        }
    }
    #[cfg(test)]
    tests::UNCONVERGED.lock().unwrap().push(det.enuc.to_bits());
    Err(format!("second-order SCF did not converge in {NEWTON_STEPS} steps"))
}

/// How well a model that predicts the change `model` of the energy does where it is `de`: 1 is best. One that predicts no
/// descent is no good, however much the energy rises.
fn quality(de: f64, model: f64) -> f64 {
    if model < 0.0 { de / model } else { f64::NEG_INFINITY }
}

/// Where a step of [`newton`] with a poor model started, while a second one goes on from it.
struct Watch {
    cs: Vec<Mat<f64>>,
    built: Known,
    f: Vec<Mat<f64>>,
    e: f64,
    /// The change of the energy by the first step, and what its model predicted.
    de: f64,
    model: f64,
    /// The length of the first step.
    length: f64,
    path: Path,
}

/// ‖κ‖ in the metric of the preconditioner M.
fn norm(k: &[Mat<f64>], m: &[Mat<f64>]) -> f64 {
    dot(k, &times(k, m)).sqrt()
}

/// A step κ of [`steihaug`].
struct Step {
    kappa: Vec<Mat<f64>>,
    a_kappa: Vec<Mat<f64>>,
    /// The equations are solved: not stopped at the boundary.
    inside: bool,
    iterations: usize,
    path: Path,
}

/// The iterates κ of [`steihaug`] with their Aκ, each longer than the one before (‖κ‖_M). The
/// solution within a smaller radius lies on the lines between them (from zero on), so a step that
/// failed is shortened without another product.
#[derive(Default)]
struct Path(Vec<(Rotation, Rotation)>);

impl Path {
    /// The step to where the path leaves the radius; `None` if it does not.
    fn shorter(self, radius: f64, m: &[Mat<f64>]) -> Option<Step> {
        let end = self.0.iter().position(|(k, _)| norm(k, m) >= radius)?;
        let mut path = self.0;
        path.truncate(end + 1);
        let (z1, az1) = path.pop().expect("the point outside");
        let (z, az) = match path.last() {
            Some((z, az)) => (z.clone(), az.clone()),
            None => (scaled(&z1, 0.0), scaled(&z1, 0.0)),
        };
        let (d, ad) = (axpy(&z1, -1.0, &z), axpy(&az1, -1.0, &az));
        let tau = to_boundary(&z, &d, m, radius);
        let (kappa, a_kappa) = (axpy(&z, tau, &d), axpy(&az, tau, &ad));
        path.push((kappa.clone(), a_kappa.clone()));
        Some(Step { kappa, a_kappa, inside: false, iterations: 0, path: Path(path) })
    }
}

impl Path {
    /// The Newton step −A⁻¹g along the modes with a curvature of their own, |λ| above
    /// [`DETERMINED`], and none along the others: the modes are the Ritz vectors of A in the space
    /// the path spans, so they cost no product.
    fn determined(self, g: &[Mat<f64>], o: &Orbitals) -> Step {
        // An orthonormal basis v of the space, with A v: twice Gram–Schmidt, the same on both.
        let (mut v, mut av): (Vec<Rotation>, Vec<Rotation>) = (Vec::new(), Vec::new());
        let mut before: Option<&(Rotation, Rotation)> = None;
        for point in &self.0 {
            let (mut d, mut ad) = match before {
                Some((z, az)) => (axpy(&point.0, -1.0, z), axpy(&point.1, -1.0, az)),
                None => point.clone(),
            };
            before = Some(point);
            let size = dot(&d, &d).sqrt();
            for _ in 0..2 {
                for (b, ab) in v.iter().zip(&av) {
                    let c = -dot(b, &d);
                    (d, ad) = (axpy(&d, c, b), axpy(&ad, c, ab));
                }
            }
            let left = dot(&d, &d).sqrt();
            // (Nearly) in the space already: A d would be mostly rounding.
            if left > 1e-6 * size {
                v.push(scaled(&d, 1.0 / left));
                av.push(scaled(&ad, 1.0 / left));
            }
        }
        let a = Mat::from_fn(v.len(), v.len(), |i, j| 0.5 * (dot(&v[i], &av[j]) + dot(&v[j], &av[i])));
        let (lambda, y) = eigh(&a);
        let gv: Vec<f64> = v.iter().map(|v| dot(v, g)).collect();
        let mut c = vec![0.0; v.len()];
        for (k, &lambda) in lambda.iter().enumerate().filter(|(_, l)| l.abs() > DETERMINED) {
            let share: f64 = (0..v.len()).map(|i| y[(i, k)] * gv[i]).sum();
            c.iter_mut().enumerate().for_each(|(i, c)| *c -= y[(i, k)] * share / lambda);
        }
        let zero = || o.rotation(|_, _, _| 0.0);
        let sum = |vs: &[Rotation]| vs.iter().zip(&c).fold(zero(), |sum, (v, &c)| axpy(&sum, c, v));
        Step { kappa: sum(&v), a_kappa: sum(&av), inside: true, iterations: 0, path: Path::default() }
    }
}

/// The τ ≥ 0 with ‖z + τ d‖_M = radius.
fn to_boundary(z: &[Mat<f64>], d: &[Mat<f64>], m: &[Mat<f64>], radius: f64) -> f64 {
    let (zz, zd, dd) = (dot(z, &times(z, m)), dot(z, &times(d, m)), dot(d, &times(d, m)));
    (-zd + (zd * zd + dd * (radius * radius - zz)).max(0.0).sqrt()) / dd
}

/// Minimizes g·κ + ½ κ·(A + shift)κ within ‖κ‖_M ≤ radius by preconditioned conjugate gradients,
/// stopping at the boundary, on negative curvature, or once the residual is small relative to g or
/// below `enough`.
#[allow(clippy::too_many_arguments)]
fn steihaug(
    ctx: &mut RunCtx,
    o: &Orbitals,
    g: &[Mat<f64>],
    m: &[Mat<f64>],
    radius: f64,
    shift: f64,
    enough: f64,
    ints: Integrals,
    jk: &mut JkFn,
) -> Result<Step, String> {
    let gn = dot(g, g).sqrt();
    let tol = (gn * gn.sqrt().min(0.5)).max(enough);
    let mut path = Path::default();
    let mut z = scaled(g, 0.0);
    let mut az = z.clone();
    let mut r = g.to_vec();
    let mut y = over(&r, m);
    let mut d = scaled(&y, -1.0);
    let mut ry = dot(&r, &y);
    let blocks = ints.blocks(o)?;
    let ints = ints.with(&blocks);
    // Single precision while the conjugate gradients stop at a residual of 1% of g or more, far
    // above its errors; the last steps, at small gradients, in double.
    let single = gn >= SINGLE_GRADIENT;
    // In exact arithmetic they end after as many steps as there are unknowns. Stopped earlier, they
    // would start again from nothing at the next step.
    let most = (0..o.sets.len()).map(|s| o.pairs(s).count()).sum::<usize>().max(1);
    for it in 1..=most {
        // Exact integrals are screened by absolute contributions: products of small d are not linear in it, so that the
        // residual stays above `enough`, and along a zero mode the model is noise, which steps then follow without end
        // (issue #78). So near convergence they are of a d of size one.
        let size = if single { 1.0 } else { largest(&d) };
        let ad = hessian(ctx, o, &[scaled(&d, 1.0 / size)], ints, single, jk)?.pop().expect("one");
        let ad = scaled(&ad, size);
        let dad = dot(&d, &ad) + shift * dot(&d, &d);
        let alpha = ry / dad;
        let z1 = axpy(&z, alpha, &d);
        if dad <= 0.0 || norm(&z1, m) >= radius {
            let tau = to_boundary(&z, &d, m, radius);
            let (kappa, a_kappa) = (axpy(&z, tau, &d), axpy(&az, tau, &ad));
            path.0.push((kappa.clone(), a_kappa.clone()));
            return Ok(Step { kappa, a_kappa, inside: false, iterations: it, path });
        }
        (z, az) = (z1, axpy(&az, alpha, &ad));
        path.0.push((z.clone(), az.clone()));
        r = axpy(&r, alpha, &axpy(&ad, shift, &d));
        let solved = dot(&r, &r).sqrt() < tol;
        if solved || it == most {
            return Ok(Step { kappa: z, a_kappa: az, inside: solved, iterations: it, path });
        }
        y = over(&r, m);
        let ry1 = dot(&r, &y);
        d = axpy(&scaled(&y, -1.0), ry1 / ry, &d);
        ry = ry1;
    }
    unreachable!("the conjugate gradients return by their last step")
}

#[cfg(test)]
pub(super) mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    use crate::hf::routes::Route;
    use crate::input::Reference;
    use crate::planner::{Accuracy, Kind, Value};

    /// Tests declare DIIS stalled at an iteration, for the molecule of a nuclear repulsion (its
    /// bits). Plans run on a thread pool, so this is process-wide: the test molecules are used by no
    /// other test.
    pub(super) static STALLS: Mutex<Vec<(u64, usize)>> = Mutex::new(Vec::new());
    /// The molecules (as in [`STALLS`]) of second-order solutions that ran out of steps.
    pub(super) static UNCONVERGED: Mutex<Vec<u64>> = Mutex::new(Vec::new());

    /// The molecule (as in [`STALLS`]), the number within its run and the Hessian products of every
    /// second-order step.
    pub(super) static STEPS: Mutex<Vec<(u64, usize, usize)>> = Mutex::new(Vec::new());

    /// The second-order steps of the longest run for the molecule of nuclear repulsion `enuc` since
    /// the last call, and the Hessian products of all runs.
    pub(in crate::hf) fn steps_made(enuc: f64) -> (usize, usize) {
        let mut steps = STEPS.lock().unwrap();
        let of_it: Vec<_> = steps.iter().filter(|s| s.0 == enuc.to_bits()).copied().collect();
        steps.retain(|s| s.0 != enuc.to_bits());
        (of_it.iter().map(|s| s.1).max().unwrap_or(0), of_it.iter().map(|s| s.2).sum())
    }

    /// `run` with DIIS declared stalled at iteration `stall` for the molecule of nuclear repulsion
    /// `enuc`, and how many of its second-order solutions ran out of steps.
    pub(in crate::hf) fn with_stall<T>(enuc: f64, stall: usize, run: impl FnOnce() -> T) -> (T, usize) {
        let declared = (enuc.to_bits(), stall);
        STALLS.lock().unwrap().push(declared);
        let out = run();
        STALLS.lock().unwrap().retain(|s| *s != declared);
        let mut unconverged = UNCONVERGED.lock().unwrap();
        let before = unconverged.len();
        unconverged.retain(|e| *e != declared.0);
        (out, before - unconverged.len())
    }
    /// Second-order solutions started.
    pub(super) static NEWTON_RUNS: AtomicUsize = AtomicUsize::new(0);

    /// The SCF energy of `text` solved as `reference`, with DIIS declared stalled at iteration
    /// `stall` (0: never).
    fn energy(text: &str, reference: Reference, accuracy: Accuracy, force: &[&str], stall: usize) -> f64 {
        let request = crate::input::parse(text).unwrap();
        let route = Route { reference: Some(reference), force, ..Route::at(accuracy) };
        let enuc = request.molecule.nuclear_repulsion();
        let (result, _) = with_stall(enuc, stall, || route.solve(&request, Kind::Scf).unwrap());
        let Value::Scf(r) = result.unwrap().value else { panic!() };
        r.energy
    }

    /// Issue #7: with kept fitted integrals the planner is offered the stability analysis at several
    /// prices, each faster for more memory than the next, on every route that has one. It takes the
    /// fastest with ample memory, a slower one when that does not fit, and the last one needs
    /// nothing besides. All find the same solution.
    #[test]
    fn a_stability_analysis_takes_memory_for_speed_where_there_is_some() {
        use crate::planner::{Kept, Planner, Shape, Steering};
        let text = include_str!("../../tests/perf/acenes/naphthalene-cc-pvtz-energy/argo.toml");
        let closed = crate::input::parse(&text.replace("cc-pvtz", "6-31g")).unwrap();
        let radical = "C 0 0 0\nH 1.08 0 0\nH -0.54 0.935 0\nH -0.54 -0.935 0\n";
        let open = |method: &str| crate::input::request_of(&format!("{method}/cc-pvdz"), "0 2", radical);
        let all = &[Kept::Whole, Kept::Blocks, Kept::Nothing][..];
        let edges = crate::edges(crate::input::Theory::HartreeFock);
        for (request, force, expected) in [
            (&closed, &["hf.scf", "hf.jk.df"][..], all),
            (&closed, &["hf.scf.df_refined"], all),
            (&closed, &["hf.scf.df_refined.grid"], all),
            (&open("uhf"), &["hf.scf", "hf.jk.df"], all),
            (&open("rohf"), &["hf.scf", "hf.jk.df"], &all[1..]),
        ] {
            let mut given = request.given().unwrap();
            if !given.iter().any(|(k, _)| *k == Kind::AuxBasis) {
                let aux = crate::integrals::Basis::new(&request.molecule, crate::integrals::JKFIT).unwrap();
                given.push((Kind::AuxBasis, Value::Basis(aux)));
            }
            let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
            let steering = Steering { force: force.iter().map(|f| f.to_string()).collect(), ..Steering::default() };
            let mut memory = 8 << 30;
            let mut found: Vec<(Kept, f64, u64)> = Vec::new();
            while let Ok(plan) =
                Planner::new(&edges, Accuracy::Chemical, memory, &steering).unwrap().solve(&shapes, &[Kind::Scf])
            {
                let step = plan.steps.last().unwrap();
                let Shape::Scf { kept, .. } = step.shape else { unreachable!() };
                if found.last().is_none_or(|f| f.0 != kept) {
                    found.push((kept, step.estimate.time_s, step.estimate.memory_bytes));
                }
                if found.len() == expected.len() {
                    break;
                }
                memory = plan.cost().memory_bytes - 1;
            }
            println!("RESULT {force:?} {:?}: {found:?}", request.molecule.reference);
            assert_eq!(found.iter().map(|f| f.0).collect::<Vec<_>>(), expected, "{force:?}");
            assert!(found.windows(2).all(|w| w[0].1 < w[1].1 && w[0].2 > w[1].2), "{force:?}: {found:?}");
        }
    }

    /// Second-order steps from an early iterate (third DIIS iteration) reach the DIIS solution of
    /// every reference, with exact and with fitted J/K (whose response densities are built
    /// differently).
    #[test]
    fn second_order_steps_reach_the_diis_solution() {
        // Water, distorted as in no other test (see `STALLS`).
        let water = "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0.137 -0.7572 -0.4692";
        for (accuracy, force) in [(Accuracy::Spectroscopic, &[][..]), (Accuracy::Chemical, &["hf.jk.df"][..])] {
            for (reference, spin) in
                [(Reference::Restricted, "0 1"), (Reference::Unrestricted, "1 2"), (Reference::RestrictedOpen, "1 2")]
            {
                let text = crate::input::text_of("hf/cc-pvdz", spin, water);
                let diis = energy(&text, reference, accuracy, force, 0);
                let runs = NEWTON_RUNS.load(Relaxed);
                let newton = energy(&text, reference, accuracy, force, 3);
                assert!(NEWTON_RUNS.load(Relaxed) > runs, "{reference:?} {accuracy:?}: no second-order steps");
                assert!(
                    (diis - newton).abs() < 1e-9,
                    "{reference:?} {accuracy:?}: DIIS {diis:.12}, second order {newton:.12}"
                );
            }
        }
    }

    /// Stretched water (RHF/6-31G) converges to a saddle point with minima on both sides, 1.1e-2
    /// apart; the way down leads to the lower one on every run. PySCF, following the instability
    /// from any of its guesses: −75.4739098537 (the saddle point: −75.4460693906; the other
    /// minimum −75.4631440; PySCF's own 6-31G digits move these by 2e-8).
    #[test]
    fn an_instability_is_left_towards_the_lower_minimum() {
        let water = crate::input::text_of("rhf/6-31g", "0 1", "O 0 0 0\nH 0 -1.757 1.587\nH 0 1.757 1.587");
        for _ in 0..5 {
            let e = energy(&water, Reference::Restricted, Accuracy::Spectroscopic, &[], 0);
            assert!((e - -75.4739098537).abs() < 1e-6, "{e:.10}");
        }
    }
}
