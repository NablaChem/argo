//! Second-order tools of the SCF: is a solution a minimum, and the way there when DIIS fails.
//!
//! DIIS finds stationary points of the energy, and some of them are saddle points: stretched N₂
//! (cc-pVDZ, 2 Å) converges 0.14 Eh above the RHF minimum, and PySCF lands there too; so do C₂,
//! TiO, triplet O₂ and B₂ ROHF, ScH and stretched water UHF. At a stationary point the orbital
//! Hessian (half of it, over the rotations that change the energy, as in `open_response.rs`) has a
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
//! DIIS also stalls: Fe (quintet, def2-SVP, UHF) crawls from a commutator of 1e-4 to 1e-7 in a
//! hundred iterations, 0.15 Eh above the minimum. When it stalls ([`stalled`]) the SCF switches to
//! trust-region Newton steps on the same orbital Hessian ([`newton`]) until converged, and hands
//! back to DIIS, which confirms the solution and checks its stability.

use faer::Mat;

use super::linalg::{dot, eigh, max_abs};
use super::open_response::OpenOrbitals;
use crate::planner::RunCtx;

/// Eigenvalues of the half orbital Hessian below this are an instability (hartree). Davidson
/// stops at this residual too (as PySCF's stability analysis).
const UNSTABLE: f64 = -1e-4;
const RESIDUAL: f64 = 1e-4;
/// A minimum is soft when its lowest eigenvalue is below this (hartree; zero modes of broken
/// symmetry, as rotating the spin density of triplet O₂ ROHF about the bond). Such minima have
/// soft modes besides (C₂ RHF: 1.3e-3), along which the orbitals respond to the remaining
/// commutator g by about g/λ, and so do forces and Hessians: soft minima are converged a hundred
/// times tighter. Measured against PySCF, forces were off by 1.6e-6 (O₂ ROHF, fitted) at
/// Chemical's 1e-6, and by 1.8e-6 (C₂ RHF, fitted) even at a tenth of it.
pub(super) const SOFT: f64 = 1e-3;

/// The threshold soft minima are converged to (see [`SOFT`]).
pub(super) fn soft_convergence(conv: f64) -> f64 {
    0.01 * conv
}

/// Closed shells are checked below this gap between the frontier orbitals (hartree; 12.5 eV).
pub(super) const CLOSED_GAP: f64 = 0.46;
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

/// J/K builds to expect for the stability analysis of a closed shell of `natm` atoms, for the
/// planner's estimates: the cost of one, times how likely the gap is below [`CLOSED_GAP`].
///
/// The gap is not known when planning. It depends on the bonding (naphthalene is checked, decane
/// and Gly₁₆ are not), which the planner does not see, but it also shrinks with size: of 200 QM9
/// molecules (cc-pVDZ, 14 atoms on average) 25 were checked; of 12 larger ones (acenes, alkanes,
/// glycine peptides, penicillin V, pheophytin a; 18–138 atoms) 6. The curve n²/(n² + 37²) gives
/// 12% at 14 atoms and 6.3 of these 12.
pub(super) fn expected_builds(natm: usize, layout: crate::planner::EriLayout) -> usize {
    let builds = if layout == crate::planner::EriLayout::DfDirect { BUILDS_FITTED_DIRECT } else { BUILDS };
    let n2 = (natm * natm) as f64;
    (builds as f64 * n2 / (n2 + HALF_CHECKED * HALF_CHECKED)).round() as usize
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
/// over them, [`super::jk_df::response_df_open`]), or fitted and made again by every J/K build.
/// Fitted J/K need positive semidefinite densities and are not built incrementally.
#[derive(Clone, Copy)]
pub(super) enum Integrals<'a> {
    Exact,
    Fitted(&'a crate::integrals::DfTensor),
    FittedDirect,
    /// Fitted or exact J, K on grids: linear builds, on the coarse grid if the tolerance allows.
    Seminumerical {
        /// Largest change of the density allowed on the coarse grid.
        change: f64,
        /// Responses on the fine grid (Newton steps), not on the coarse one (stability analysis).
        fine: bool,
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
pub(super) enum Start<'a> {
    /// Nothing: J and K of the density are all from the grid.
    Nothing,
    /// Exact J and K at a density near the solution: the grid only serves changes from it.
    Exact(&'a Known),
}

/// J and K at the densities `d`: the total one of a closed shell or those of both spins.
pub(super) struct Known {
    pub d: Vec<Mat<f64>>,
    pub jk: Vec<(Mat<f64>, Mat<f64>)>,
}

impl<'a> Integrals<'a> {
    pub(super) fn known(self) -> Option<&'a Known> {
        match self {
            Integrals::Seminumerical { start: Start::Exact(known), .. } => Some(known),
            _ => None,
        }
    }

    /// The occupied blocks of `o`'s orbitals (one channel of a closed shell), with kept fitted
    /// integrals: pass them to [`Integrals::with`].
    fn blocks(self, o: &OpenOrbitals, closed: bool) -> Result<Option<Vec<Vec<f64>>>, String> {
        match self {
            Integrals::Fitted(t) => Ok(Some(super::jk_df::occupied_blocks(t, &channels(o, closed))?)),
            _ => Ok(None),
        }
    }

    fn with(self, blocks: &'a Option<Vec<Vec<f64>>>) -> Self {
        match (self, blocks) {
            (Integrals::Fitted(t), Some(b)) => Integrals::Blocks(t, b),
            _ => self,
        }
    }

    /// With responses on the fine grid, if on grids.
    fn on_fine_grid(self) -> Self {
        match self {
            Integrals::Seminumerical { change, start, .. } => Integrals::Seminumerical { change, fine: true, start },
            _ => self,
        }
    }
}

/// Orbitals and occupied count of the channels of `o`: both, or one of a closed shell.
fn channels<'a>(o: &'a OpenOrbitals, closed: bool) -> Vec<(&'a Mat<f64>, usize)> {
    (0..if closed { 1 } else { 2 }).map(|c| (o.sets[o.chans[c].0], o.chans[c].1)).collect()
}

/// J and K of a density, as the SCF builds them.
pub(super) type JkFn<'a> = dyn FnMut(&mut RunCtx, &Mat<f64>) -> Result<(Mat<f64>, Mat<f64>), String> + 'a;

/// The response v_c[U] of both channels for every U (occupied columns per channel): with kept
/// fitted integrals all in one pass over them, else from J/K builds of `jk`. A closed shell
/// (`closed`, both channels alike) needs one build per U. Fitted J/K factorize the density: the
/// response density X C_oᵀ + C_o Xᵀ is built as ½ [(C_o + X)(C_o + X)ᵀ − (C_o − X)(C_o − X)ᵀ],
/// from two positive semidefinite densities. `single`: kept fitted integrals may work in single
/// precision (see [`super::jk_df::response_df_kept`]).
fn response(
    ctx: &mut RunCtx,
    o: &OpenOrbitals,
    us: &[[Mat<f64>; 2]],
    closed: bool,
    ints: Integrals,
    single: bool,
    jk: &mut JkFn,
) -> Result<Vec<[Mat<f64>; 2]>, String> {
    match ints {
        Integrals::Mo(m) => return Ok(super::jk_df::response_mo(m, us)),
        Integrals::Blocks(t, blocks) => {
            return super::jk_df::response_df_kept(t, &channels(o, closed), blocks, us, single);
        }
        Integrals::Fitted(t) => {
            let cs = channels(o, closed);
            return super::jk_df::response_df_kept(t, &cs, &super::jk_df::occupied_blocks(t, &cs)?, us, single);
        }
        _ => {}
    }
    let psd = matches!(ints, Integrals::FittedDirect);
    let mut out = Vec::with_capacity(us.len());
    for u in us {
        let mut pair: [Option<(Mat<f64>, Mat<f64>)>; 2] = [None, None];
        for c in 0..if closed { 1 } else { 2 } {
            let (s, n) = o.chans[c];
            if n == 0 {
                continue;
            }
            let cs = o.sets[s];
            let (x, co) = (cs * &u[c], cs.subcols(0, n));
            pair[c] = Some(if psd {
                let (plus, minus) = (co + &x, co - &x);
                let (jp, kp) = jk(ctx, &(&plus * plus.transpose()))?;
                let (jm, km) = jk(ctx, &(&minus * minus.transpose()))?;
                ((jp - jm) * faer::Scale(0.5), (kp - km) * faer::Scale(0.5))
            } else {
                let xc = &x * co.transpose();
                let d = &xc + xc.transpose();
                match ints {
                    Integrals::Seminumerical { fine, .. } => change_on_grid(ctx, &d, fine, jk)?,
                    _ => jk(ctx, &d)?,
                }
            });
        }
        if closed {
            pair[1] = pair[0].clone();
        }
        out.push(o.response(pair));
    }
    Ok(out)
}

/// Seminumerical J and K of a change of the density, on the fine or the coarse grid. The change is
/// scaled to a largest element of one for the build, so that what screening leaves out is relative
/// to it however small it is: the build is as linear as the Newton steps take it to be.
fn change_on_grid(ctx: &mut RunCtx, d: &Mat<f64>, fine: bool, jk: &mut JkFn) -> Result<(Mat<f64>, Mat<f64>), String> {
    let size = max_abs(d);
    if size == 0.0 {
        return Ok((d.clone(), d.clone()));
    }
    let tolerance = ctx.tolerance();
    ctx.set_tolerance(if fine { 0.0 } else { super::jk_snk::COARSE_TOLERANCE });
    let built = jk(ctx, &(d * faer::Scale(1.0 / size)));
    ctx.set_tolerance(tolerance);
    let (j, k) = built?;
    Ok((j * faer::Scale(size), k * faer::Scale(size)))
}

/// The half orbital Hessian A of `o` applied to rotations κ (per set, on the free pairs), in
/// single precision if `single` (see [`response`]).
fn hessian(
    ctx: &mut RunCtx,
    o: &OpenOrbitals,
    b: &[Vec<Mat<f64>>],
    closed: bool,
    ints: Integrals,
    single: bool,
    jk: &mut JkFn,
) -> Result<Vec<Vec<Mat<f64>>>, String> {
    let us: Vec<[Mat<f64>; 2]> =
        b.iter().map(|k| o.columns(&k.iter().map(OpenOrbitals::antisym).collect::<Vec<_>>())).collect();
    let v = response(ctx, o, &us, closed, ints, single, jk)?;
    Ok(b.iter()
        .zip(&v)
        .map(|(k, v)| (0..o.sets.len()).map(|s| o.conditions(s, &OpenOrbitals::antisym(&k[s]), v, None)).collect())
        .collect())
}

/// `v` orthogonalized against `b` (twice) and normalized; `None` if nothing is left of it.
fn orthonormal(o: &OpenOrbitals, b: &[Vec<Mat<f64>>], mut v: Vec<Mat<f64>>) -> Option<Vec<Mat<f64>>> {
    for _ in 0..2 {
        for bk in b {
            let c = o.dot(bk, &v);
            for (v, bk) in v.iter_mut().zip(bk) {
                *v -= bk * faer::Scale(c);
            }
        }
    }
    let n = o.dot(&v, &v).sqrt();
    (n > 1e-8).then(|| v.into_iter().map(|m| m * faer::Scale(1.0 / n)).collect())
}

/// The [`super::jk_df::MoTensor`] of `o` for a stability analysis, where it applies (kept fitted
/// integrals; UHF or a closed shell, whose rotations are between occupied and empty orbitals
/// only), pays for [`BUILDS`] products and fits, with the kept integrals, in 80% of the memory.
fn mo_tensor(
    ctx: &RunCtx,
    o: &OpenOrbitals,
    closed: bool,
    ints: Integrals,
) -> Result<Option<super::jk_df::MoTensor>, String> {
    let Integrals::Fitted(t) = ints else { return Ok(None) };
    if !(closed || o.sets.len() == 2) {
        return Ok(None);
    }
    let cs = channels(o, closed);
    let nocc = cs.iter().map(|c| c.1).min().unwrap_or(0);
    let bytes = super::jk_df::mo_bytes(o.nmo(), t.naux, cs.len()) + (t.b.len() * 8) as u64;
    if !super::jk_df::mo_pays(t.nbf, nocc, BUILDS) || bytes as f64 > 0.8 * ctx.memory_bytes() as f64 {
        return Ok(None);
    }
    super::jk_df::mo_tensor(t, &cs).map(Some)
}

/// [`PROBES`] directions among the pairs of the lowest diagonals (`pairs`, sorted) that the space
/// `b` covers least, where an eigenvector it has missed is most likely to be: the largest
/// eigenvectors of w (1 − b bᵀ) w over these pairs, w the inverse square root of the diagonal.
/// Orthonormal to `b`; they cost no product to find.
fn probes(o: &OpenOrbitals, pairs: &[(f64, usize, usize, usize)], b: &[Vec<Mat<f64>>]) -> Vec<Vec<Mat<f64>>> {
    let pairs = &pairs[..pairs.len().min(PROBE_PAIRS)];
    let w: Vec<f64> = pairs.iter().map(|p| p.0.max(1e-2).sqrt().recip()).collect();
    let covered = Mat::from_fn(pairs.len(), b.len(), |i, k| b[k][pairs[i].1][(pairs[i].2, pairs[i].3)]);
    let covered = &covered * covered.transpose();
    let left =
        Mat::from_fn(pairs.len(), pairs.len(), |i, j| w[i] * (if i == j { 1.0 } else { 0.0 } - covered[(i, j)]) * w[j]);
    let (_, y) = eigh(&left);
    let mut new: Vec<Vec<Mat<f64>>> = Vec::new();
    for k in (0..pairs.len()).rev().take(PROBES) {
        let mut v: Vec<Mat<f64>> = o.sets.iter().map(|_| Mat::zeros(o.nmo(), o.nmo())).collect();
        for (i, &(_, s, p, q)) in pairs.iter().enumerate() {
            v[s][(p, q)] = w[i] * y[(i, k)];
        }
        new.extend(orthonormal(o, &[b, new.as_slice()].concat(), v));
    }
    new
}

/// The lowest eigenvalue of the half orbital Hessian of `o` (an upper bound) and, if it is an
/// instability, the rotation that leads away from it: κ per set on the free pairs, unit norm.
pub(super) fn instability(
    ctx: &mut RunCtx,
    o: &OpenOrbitals,
    closed: bool,
    ints: Integrals,
    jk: &mut JkFn,
) -> Result<(f64, Option<Rotation>), String> {
    let t = std::time::Instant::now();
    let nsets = o.sets.len();
    let nmo = o.nmo();
    let diag: Vec<Mat<f64>> = (0..nsets).map(|s| o.diagonal_raw(s)).collect();
    let mut pairs: Vec<(f64, usize, usize, usize)> = (0..nsets)
        .flat_map(|s| (0..nmo).flat_map(move |q| (0..nmo).map(move |p| (s, p, q))))
        .filter(|&(s, p, q)| o.free(s, p, q))
        .map(|(s, p, q)| (diag[s][(p, q)], s, p, q))
        .collect();
    if pairs.is_empty() {
        return Ok((f64::INFINITY, None));
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let zero = || -> Vec<Mat<f64>> { (0..nsets).map(|_| Mat::zeros(nmo, nmo)).collect() };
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
    let dense = (0..nsets)
        .map(|s| {
            Mat::from_fn(nmo, nmo, |p, q| if o.free(s, p, q) { 1.0 / diag[s][(p, q)].abs().max(1e-2) } else { 0.0 })
        })
        .collect();
    b.extend(orthonormal(o, &b, dense));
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
    let mixed =
        (0..nsets)
            .map(|s| {
                Mat::from_fn(nmo, nmo, |p, q| {
                    if o.free(s, p, q) { sign(s, p, q) / diag[s][(p, q)].abs().max(1e-2) } else { 0.0 }
                })
            })
            .collect();
    b.extend(orthonormal(o, &b, mixed));
    let mo = mo_tensor(ctx, o, closed, ints)?;
    let blocks = if mo.is_some() { None } else { ints.blocks(o, closed)? };
    let ints = match &mo {
        Some(m) => Integrals::Mo(m),
        None => ints.with(&blocks),
    };
    // Single precision: its errors (about 10⁻⁶ of the products) are far below the residual
    // Davidson stops at.
    let mut ab = hessian(ctx, o, &b, closed, ints, true, jk)?;
    let mut limit = RELATIVE;
    for it in 1..=MAX_ITERATIONS {
        let m = b.len();
        let g = Mat::from_fn(m, m, |i, j| 0.5 * (o.dot(&b[i], &ab[j]) + o.dot(&b[j], &ab[i])));
        let (thetas, y) = eigh(&g);
        let combine = |vs: &[Vec<Mat<f64>>], root: usize| -> Vec<Mat<f64>> {
            let mut out = zero();
            for (i, v) in vs.iter().enumerate() {
                for s in 0..nsets {
                    out[s] += &v[s] * faer::Scale(y[(i, root)]);
                }
            }
            out
        };
        // The lowest ROOTS Ritz pairs, each corrected until its residual is small against its value:
        // θ₀ bounds the lowest eigenvalue from above, and below the threshold it is an
        // instability; above it only the sign matters, but a single root can settle on a higher
        // eigenvector that the start vectors favour while the lowest has hardly entered the space.
        let (mut lowest, mut new) = (None, Vec::<Vec<Mat<f64>>>::new());
        for root in 0..ROOTS.min(m) {
            let theta = thetas[root];
            let (x, ax) = (combine(&b, root), combine(&ab, root));
            let r: Vec<Mat<f64>> = (0..nsets).map(|s| &ax[s] - &x[s] * faer::Scale(theta)).collect();
            let rn = o.dot(&r, &r).sqrt();
            if rn >= RESIDUAL.max(limit * theta.abs()) {
                // Davidson: r / (diag − θ), orthogonalized against the space.
                let t = (0..nsets)
                    .map(|s| {
                        Mat::from_fn(nmo, nmo, |p, q| {
                            if !o.free(s, p, q) {
                                return 0.0;
                            }
                            let den = diag[s][(p, q)] - theta;
                            r[s][(p, q)] / if den.abs() < 1e-2 { 1e-2_f64.copysign(den) } else { den }
                        })
                    })
                    .collect();
                new.extend(orthonormal(o, &[b.as_slice(), new.as_slice()].concat(), t));
            }
            lowest.get_or_insert((theta, x, rn));
        }
        let (theta, x, rn) = lowest.expect("a root");
        // An instability is followed only once its vector has converged like the other roots: a
        // Ritz vector at the first θ below the threshold (residual 2e-1 for stretched water,
        // 6-31G) points somewhere different on every run, and a rotation along it ends in either
        // of two minima 1e-2 apart.
        let leave = theta < UNSTABLE && rn < RESIDUAL.max(RELATIVE * theta.abs());
        // Stable so far: look for a lower eigenvector once more before saying so.
        if new.is_empty() && !leave && limit == RELATIVE {
            limit = CONFIRMED;
            new = probes(o, &pairs, &b);
        }
        if leave || new.is_empty() || it == MAX_ITERATIONS {
            ctx.progress(&format!(
                "  stability: lowest orbital Hessian eigenvalue {theta:.2e} (residual {rn:.0e}, {} vectors) {:.2} s",
                b.len(),
                t.elapsed().as_secs_f64()
            ));
            if theta >= UNSTABLE {
                return Ok((theta, None));
            }
            let norm = o.dot(&x, &x).sqrt();
            return Ok((theta, Some(x.iter().map(|k| k * faer::Scale(1.0 / norm)).collect())));
        }
        ab.extend(hessian(ctx, o, &new, closed, ints, true, jk)?);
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
    let mut best: Option<(f64, f64, Vec<Mat<f64>>)> = None;
    for side in [1.0, -1.0] {
        let mut t = FIRST_STEP;
        let mut previous = f64::INFINITY;
        while t <= MAX_STEP {
            let kt: Vec<Mat<f64>> = k.iter().map(|k| k * faer::Scale(side * t)).collect();
            let c = rotate(sets, &kt);
            let (e, _) = det.evaluate(ctx, &c, jk)?;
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
    ctx.progress(&format!("  unstable: the orbitals rotated by {t:+.2} along the lowest eigenvector, E={e:.12}"));
    Ok(c)
}

/// First and largest step of [`descend`], in units of the unit-norm rotation.
const FIRST_STEP: f64 = 0.25;
const MAX_STEP: f64 = 2.0;

/// The orbitals of each set rotated by exp(κ − κᵀ).
pub(super) fn rotate(sets: &[&Mat<f64>], k: &[Mat<f64>]) -> Vec<Mat<f64>> {
    sets.iter().zip(k).map(|(c, k)| *c + *c * expm1(&OpenOrbitals::antisym(k))).collect()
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
    if *tests::STALL.lock().unwrap() == Some((enuc.to_bits(), n)) {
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
    let window = &history[n - OSCILLATION_WINDOW..];
    let de: Vec<f64> = window.windows(2).map(|w| w[1].1 - w[0].1).collect();
    let turns =
        de.windows(2).filter(|d| d[0].abs() > ENERGY_NOISE && d[1].abs() > ENERGY_NOISE && d[0] * d[1] < 0.0).count();
    turns >= TURNS && min(window) > 0.1 * window[0].0
}
const STALL_WINDOW: usize = 12;
const OSCILLATION_WINDOW: usize = 10;
const TURNS: usize = 4;
const ENERGY_NOISE: f64 = 1e-6;

/// The determinant of the orbitals of every set (two for UHF, one for ROHF and closed shells),
/// `na` and `nb` occupied orbitals of the spins.
pub(super) struct Determinant<'a> {
    pub h: &'a Mat<f64>,
    pub enuc: f64,
    pub na: usize,
    pub nb: usize,
    /// A closed shell (one set, na = nb): one J/K build per density.
    pub closed: bool,
    pub ints: Integrals<'a>,
}

/// J and K of both spins.
type SpinJk = [(Mat<f64>, Mat<f64>); 2];

impl Determinant<'_> {
    /// Energy and Fock matrices of both spins of the orbitals `cs`.
    fn evaluate(&self, ctx: &mut RunCtx, cs: &[Mat<f64>], jk: &mut JkFn) -> Result<(f64, [Mat<f64>; 2]), String> {
        let d = self.densities(cs);
        let f = self.focks(&self.build(&d, |d| jk(ctx, d))?);
        Ok((self.energy(&d, &f), f))
    }

    fn densities(&self, cs: &[Mat<f64>]) -> [Mat<f64>; 2] {
        let cb = cs.last().expect("a set");
        [super::spin_density(&cs[0], self.na), super::spin_density(cb, self.nb)]
    }

    /// J and K of the densities (or their changes) `d` of the spins.
    fn build(
        &self,
        d: &[Mat<f64>; 2],
        mut jk: impl FnMut(&Mat<f64>) -> Result<(Mat<f64>, Mat<f64>), String>,
    ) -> Result<SpinJk, String> {
        let n = self.h.nrows();
        let mut jks = [(Mat::zeros(n, n), Mat::zeros(n, n)), (Mat::zeros(n, n), Mat::zeros(n, n))];
        for c in 0..if self.closed { 1 } else { 2 } {
            if [self.na, self.nb][c] > 0 {
                jks[c] = jk(&d[c])?;
            }
        }
        if self.closed {
            jks[1] = jks[0].clone();
        }
        Ok(jks)
    }

    /// The same for whole densities: on grids from known ones on, if there are any.
    fn build_all(
        &self,
        d: &[Mat<f64>; 2],
        jk: impl FnMut(&Mat<f64>) -> Result<(Mat<f64>, Mat<f64>), String>,
    ) -> Result<SpinJk, String> {
        let Some(known) = self.ints.known() else { return self.build(d, jk) };
        // A closed shell's are of both spins together.
        let (last, share) = if self.closed { (0, faer::Scale(0.5)) } else { (1, faer::Scale(1.0)) };
        let changes = [0, 1].map(|c: usize| &d[c] - &known.d[c.min(last)] * share);
        let built = self.build(&changes, jk)?;
        Ok([0, 1].map(|c: usize| {
            let (j, k) = &known.jk[c.min(last)];
            (&built[c].0 + j * share, &built[c].1 + k * share)
        }))
    }

    fn focks(&self, jks: &SpinJk) -> [Mat<f64>; 2] {
        let jt = &jks[0].0 + &jks[1].0;
        [0, 1].map(|c| self.h + &jt - &jks[c].1)
    }

    fn energy(&self, d: &[Mat<f64>; 2], f: &[Mat<f64>; 2]) -> f64 {
        (0..2).map(|c| 0.5 * dot(&d[c], &(self.h + &f[c]))).sum::<f64>() + self.enuc
    }

    /// The orbitals `cs` rotated by exp(κ − κᵀ), and the change of both spin densities. With
    /// W = exp(κ − κᵀ) − 1 the latter is C (W_o 1_oᵀ + 1_o W_oᵀ + W_o W_oᵀ) Cᵀ: no difference of
    /// two densities, so it keeps its digits however small the rotation.
    fn step(&self, cs: &[Mat<f64>], k: &[Mat<f64>]) -> (Vec<Mat<f64>>, [Mat<f64>; 2]) {
        let cw: Vec<Mat<f64>> = cs.iter().zip(k).map(|(c, k)| c * expm1(&OpenOrbitals::antisym(k))).collect();
        let change = [0, 1].map(|spin| {
            let (s, n) = (if spin == 0 { 0 } else { cs.len() - 1 }, [self.na, self.nb][spin]);
            let (co, wo) = (cs[s].subcols(0, n), cw[s].subcols(0, n));
            let x = wo * co.transpose();
            &x + x.transpose() + wo * wo.transpose()
        });
        (cs.iter().zip(&cw).map(|(c, w)| c + w).collect(), change)
    }
}

/// The spin densities and their J and K (on the fine grid) at the end of Newton steps with
/// seminumerical integrals, for the SCF to go on from the same ones.
pub(super) struct Built {
    pub d: [Mat<f64>; 2],
    pub jk: SpinJk,
}

/// Gradient norm from which the Newton steps' Hessian products are in single precision: the
/// conjugate gradients then stop at a residual of √‖g‖ ≥ 1% of ‖g‖.
const SINGLE_GRADIENT: f64 = 1e-4;

/// Newton steps and conjugate gradients per step at most, and the first trust radius.
const NEWTON_STEPS: usize = 64;
const CG_STEPS: usize = 30;
const RADIUS: f64 = 0.5;

/// Second-order SCF from the orbitals `cs` (sets as in [`Determinant`]), until the largest
/// element of the energy gradient is below `conv`: trust-region Newton steps, each solved by
/// truncated conjugate gradients (Steihaug) on the orbital Hessian, preconditioned by its
/// diagonal; a step is kept only if it lowers the energy. Returns the orbitals, and with
/// seminumerical integrals J and K.
///
/// The steps need energies, gradients and Hessians of one smooth function:
///
/// - The energy is quadratic in the density, so a step ΔD changes it by exactly
///   ½ Σ_σ tr[(F_σ + F'_σ) ΔD_σ]. The difference of two total energies has lost these digits
///   near convergence.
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
/// - Once the whole gradient is below the threshold of the accuracy level, only modes with a
///   curvature of their own are converged on to `conv`. With μ = −[`UNSTABLE`] again, the step is
///   that of a second solution, (A + μ) κ' = A κ, which is λ/(λ + μ) times κ along a mode of
///   curvature λ and so leaves undetermined ones where they are. What it takes off the gradient,
///   A κ', is their share of it still to go, and is what is tested. It leads to the stationary point, uphill along
///   modes of slightly negative curvature, so it is kept if the model holds, not if the energy falls.
pub(super) fn newton(
    ctx: &mut RunCtx,
    det: &Determinant,
    mut cs: Vec<Mat<f64>>,
    conv: f64,
    jk: &mut JkFn,
) -> Result<(Vec<Mat<f64>>, Option<Built>), String> {
    #[cfg(test)]
    tests::NEWTON_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let det = &Determinant { ints: det.ints.on_fine_grid(), ..*det };
    let by_changes = matches!(det.ints, Integrals::Seminumerical { .. });
    let mut shift = if by_changes { -UNSTABLE } else { 0.0 };
    let mut d = det.densities(&cs);
    let mut jks = det.build_all(&d, |d| jk(ctx, d))?;
    let mut f = det.focks(&jks);
    let mut e = det.energy(&d, &f);
    let mut radius = RADIUS;
    for step in 1..=NEWTON_STEPS {
        let t_step = std::time::Instant::now();
        let o = OpenOrbitals::from_parts(cs.iter().collect(), det.na, det.nb, &f);
        let g = o.gradient();
        let largest = |g: &[Mat<f64>]| g.iter().map(max_abs).fold(0.0, f64::max);
        let gmax = largest(&g);
        if gmax < conv {
            return Ok((cs, by_changes.then_some(Built { d, jk: jks })));
        }
        let precond: Vec<Mat<f64>> = (0..cs.len()).map(|s| o.diagonal(s)).collect();
        let last = by_changes && gmax < ctx.accuracy().scf_gradient();
        let mu = if last { -UNSTABLE } else { shift };
        let mut solution = steihaug(ctx, &o, &g, &precond, radius, mu, det, jk)?;
        let mut iterations = solution.iterations;
        // Whether the step is one to the stationary point of the determined modes.
        let filtered = last && solution.inside;
        if filtered {
            let rhs: Vec<Mat<f64>> = solution.a_kappa.iter().map(|x| x * faer::Scale(-1.0)).collect();
            solution = steihaug(ctx, &o, &rhs, &precond, radius, mu, det, jk)?;
            iterations += solution.iterations;
            if solution.inside && largest(&solution.a_kappa) < conv {
                return Ok((cs, Some(Built { d, jk: jks })));
            }
        }
        let Step { kappa, a_kappa, inside, .. } = solution;
        let model = o.dot(&g, &kappa) + 0.5 * o.dot(&kappa, &a_kappa);
        let (trial, dd) = det.step(&cs, &kappa);
        let d_new = [0, 1].map(|s| &d[s] + &dd[s]);
        let jks_new = if by_changes {
            let djk = det.build(&dd, |d| change_on_grid(ctx, d, true, jk))?;
            [0, 1].map(|s| (&jks[s].0 + &djk[s].0, &jks[s].1 + &djk[s].1))
        } else {
            det.build(&det.densities(&trial), |d| jk(ctx, d))?
        };
        let f_new = det.focks(&jks_new);
        let de: f64 = (0..2).map(|s| 0.5 * dot(&dd[s], &(&f[s] + &f_new[s]))).sum();
        // The quadratic model predicts ΔE = 2 (g·κ + ½ κ·Aκ).
        let ratio = de / (2.0 * model);
        ctx.progress(&format!(
            "  newton {step:>3}  E={:.12}  dE={de:+.2e}  grad={gmax:.2e}  ratio={ratio:.2}  radius={radius:.2e}  cg={iterations}  {:.2} s",
            e + de,
            t_step.elapsed().as_secs_f64()
        ));
        let length = norm(&o, &kappa, &precond);
        let scale = o.dot(&kappa, &a_kappa) + mu * o.dot(&kappa, &kappa);
        let holds = (de - 2.0 * model).abs() < 0.75 * scale;
        if if filtered { !holds } else { ratio < 0.25 } {
            radius = 0.25 * length;
        } else if ratio > 0.75 && length > 0.9 * radius {
            radius = (2.0 * radius).min(1.0);
        }
        if by_changes && !last {
            if ratio < 0.25 {
                shift = (4.0 * shift).min(-UNSTABLE);
            } else if ratio > 0.75 && inside {
                shift *= 0.25;
            }
        }
        if if filtered { holds } else { de < 0.0 } {
            (cs, d, jks, f, e) = (trial, d_new, jks_new, f_new, e + de);
        }
    }
    Err(format!("second-order SCF did not converge in {NEWTON_STEPS} steps"))
}

/// ‖κ‖ in the metric of the preconditioner M.
fn norm(o: &OpenOrbitals, k: &[Mat<f64>], m: &[Mat<f64>]) -> f64 {
    o.dot(k, &scale(k, m, false)).sqrt()
}

/// κ ∘ M, or κ ∘ M⁻¹.
fn scale(k: &[Mat<f64>], m: &[Mat<f64>], inverse: bool) -> Vec<Mat<f64>> {
    k.iter()
        .zip(m)
        .map(|(k, m)| {
            Mat::from_fn(
                k.nrows(),
                k.ncols(),
                |p, q| if inverse { k[(p, q)] / m[(p, q)] } else { k[(p, q)] * m[(p, q)] },
            )
        })
        .collect()
}

/// a + t b.
fn axpy(a: &[Mat<f64>], t: f64, b: &[Mat<f64>]) -> Vec<Mat<f64>> {
    a.iter().zip(b).map(|(a, b)| a + b * faer::Scale(t)).collect()
}

/// A step κ of [`steihaug`].
struct Step {
    kappa: Vec<Mat<f64>>,
    a_kappa: Vec<Mat<f64>>,
    /// The equations are solved: not stopped at the boundary or by the count of iterations.
    inside: bool,
    iterations: usize,
}

/// Minimizes g·κ + ½ κ·(A + shift)κ within ‖κ‖_M ≤ radius by preconditioned conjugate gradients,
/// stopping at the boundary, on negative curvature, or once the residual is small relative to g.
#[allow(clippy::too_many_arguments)]
fn steihaug(
    ctx: &mut RunCtx,
    o: &OpenOrbitals,
    g: &[Mat<f64>],
    m: &[Mat<f64>],
    radius: f64,
    shift: f64,
    det: &Determinant,
    jk: &mut JkFn,
) -> Result<Step, String> {
    // The τ ≥ 0 with ‖z + τ d‖_M = radius.
    let to_boundary = |z: &[Mat<f64>], d: &[Mat<f64>]| {
        let (zz, zd, dd) =
            (o.dot(z, &scale(z, m, false)), o.dot(z, &scale(d, m, false)), o.dot(d, &scale(d, m, false)));
        (-zd + (zd * zd + dd * (radius * radius - zz)).max(0.0).sqrt()) / dd
    };
    let gn = o.dot(g, g).sqrt();
    let tol = gn * gn.sqrt().min(0.5);
    let mut z: Vec<Mat<f64>> = g.iter().map(|x| x * faer::Scale(0.0)).collect();
    let mut az = z.clone();
    let mut r = g.to_vec();
    let mut y = scale(&r, m, true);
    let mut d: Vec<Mat<f64>> = y.iter().map(|x| x * faer::Scale(-1.0)).collect();
    let mut ry = o.dot(&r, &y);
    let blocks = det.ints.blocks(o, det.closed)?;
    let ints = det.ints.with(&blocks);
    // Single precision while the conjugate gradients stop at a residual of 1% of g or more, far
    // above its errors; the last steps, at small gradients, in double.
    let single = gn >= SINGLE_GRADIENT;
    for it in 1..=CG_STEPS {
        let ad = hessian(ctx, o, std::slice::from_ref(&d), det.closed, ints, single, jk)?.pop().expect("one");
        let dad = o.dot(&d, &ad) + shift * o.dot(&d, &d);
        let alpha = ry / dad;
        let z1 = axpy(&z, alpha, &d);
        if dad <= 0.0 || norm(o, &z1, m) >= radius {
            let tau = to_boundary(&z, &d);
            return Ok(Step { kappa: axpy(&z, tau, &d), a_kappa: axpy(&az, tau, &ad), inside: false, iterations: it });
        }
        (z, az) = (z1, axpy(&az, alpha, &ad));
        r = axpy(&r, alpha, &axpy(&ad, shift, &d));
        let solved = o.dot(&r, &r).sqrt() < tol;
        if solved || it == CG_STEPS {
            return Ok(Step { kappa: z, a_kappa: az, inside: solved, iterations: it });
        }
        y = scale(&r, m, true);
        let ry1 = o.dot(&r, &y);
        d = axpy(&y.iter().map(|x| x * faer::Scale(-1.0)).collect::<Vec<_>>(), ry1 / ry, &d);
        ry = ry1;
    }
    unreachable!("the conjugate gradients return by their last step")
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    use crate::input::Reference;
    use crate::planner::{Accuracy, Kind, Planner, Steering, Value};

    /// Tests declare DIIS stalled at an iteration, for the molecule of a nuclear repulsion (its
    /// bits). Plans run on a thread pool, so this is process-wide: the test molecule is used by no
    /// other test.
    pub(super) static STALL: Mutex<Option<(u64, usize)>> = Mutex::new(None);
    /// Second-order solutions started.
    pub(super) static NEWTON_RUNS: AtomicUsize = AtomicUsize::new(0);

    /// The SCF energy of `text` solved as `reference`, with DIIS declared stalled at iteration
    /// `stall` (0: never).
    fn energy(text: &str, reference: Reference, accuracy: Accuracy, force: &[&str], stall: usize) -> f64 {
        let request = crate::input::parse(text).unwrap();
        let mut given = request.given().unwrap();
        for (_, v) in given.iter_mut() {
            if let Value::Molecule(m) = v {
                m.reference = reference;
            }
        }
        let edges = crate::edges();
        let steering = Steering { force: force.iter().map(|s| s.to_string()).collect(), ..Steering::default() };
        let planner = Planner::new(&edges, accuracy, u64::MAX, &steering).unwrap();
        let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
        let plan = planner.solve(&shapes, &[Kind::Scf]).unwrap();
        let enuc =
            given.iter().find_map(|(_, v)| if let Value::Molecule(m) = v { Some(m.nuclear_repulsion()) } else { None });
        // Only a declared stall takes the slot: tests run in parallel, and one that declares none
        // must not clear another's.
        if stall > 0 {
            *STALL.lock().unwrap() = Some((enuc.unwrap().to_bits(), stall));
        }
        let result = planner.execute(&plan, given);
        if stall > 0 {
            *STALL.lock().unwrap() = None;
        }
        let Value::Scf(r) = result.unwrap().pop().unwrap().1 else { panic!() };
        r.energy
    }

    /// Second-order steps from an early iterate (third DIIS iteration) reach the DIIS solution of
    /// every reference, with exact and with fitted J/K (whose response densities are built
    /// differently).
    #[test]
    fn second_order_steps_reach_the_diis_solution() {
        // Water, distorted as in no other test (see `STALL`).
        let water = "hf/cc-pvdz\n{}\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0.137 -0.7572 -0.4692\n";
        for (accuracy, force) in [(Accuracy::Spectroscopic, &[][..]), (Accuracy::Chemical, &["hf.jk.df"][..])] {
            for (reference, spin) in
                [(Reference::Restricted, "0 1"), (Reference::Unrestricted, "1 2"), (Reference::RestrictedOpen, "1 2")]
            {
                let text = water.replace("{}", spin);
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
        let water = "rhf/6-31g\n0 1\nO 0 0 0\nH 0 -1.757 1.587\nH 0 1.757 1.587\n";
        for _ in 0..5 {
            let e = energy(water, Reference::Restricted, Accuracy::Spectroscopic, &[], 0);
            assert!((e - -75.4739098537).abs() < 1e-6, "{e:.10}");
        }
    }
}
