//! The SCF iteration of open shells: unrestricted (UHF) and restricted open-shell (ROHF)
//! Hartree-Fock, with the J/K builds and DIIS of the closed-shell iteration.
//!
//! Both have densities Dα, Dβ of their own, Fock matrices F_σ = h + J[Dα + Dβ] − K[D_σ] and the
//! energy E = ½ Σ_σ tr D_σ (h + F_σ) + E_nuc.
//!
//! UHF: separate orbitals per spin, each the eigenvectors of its Fock matrix; DIIS extrapolates
//! the pair (Fα, Fβ) on the pair of commutators.
//!
//! ROHF: one set of orbitals, the lowest nβ doubly occupied (closed, c), the next nα − nβ singly
//! (open, o, spin α), the rest empty (virtual, v). The energy is stationary when the off-diagonal
//! blocks of Roothaan's effective Fock matrix vanish (in the current orbitals):
//!
//! |   | c  | o  | v  |
//! |---|----|----|----|
//! | c | Fc | Fβ | Fc |
//! | o | Fβ | Fc | Fα |
//! | v | Fc | Fα | Fc |
//!
//! with Fc = (Fα + Fβ)/2 (PySCF's choice of the diagonal blocks, so orbital energies compare).
//! The orbitals are its eigenvectors (occupied as [`rohf_occupation`] says); DIIS works on it with
//! the commutator against Dα + Dβ, whose orthogonalized elements are the orbital gradient on the
//! c–o, c–v and o–v rotations.

use faer::{Mat, Scale};

use super::diis::Diis;
use super::linalg::{dot, max_abs};
use super::open_response::OpenOrbitals;
use super::{Builds, 
    DIIS_SPACE, MAX_ITER, MAX_STABILITY_CHECKS, ScfResult, orthogonalize, second_order,
    spin_density,
};
use crate::input::{Molecule, Reference};
use crate::planner::{Model, RunCtx};

/// Roothaan's effective Fock matrix (AO basis, see the module comment) for orbitals `c`, the
/// first `nb` doubly and the next `na − nb` singly occupied: in the orbitals' own basis the blocks
/// of Cᵀ F_σ C, brought back with S C (Cᵀ S C = 1).
pub(super) fn roothaan(c: &Mat<f64>, f: &[Mat<f64>; 2], s: &Mat<f64>, na: usize, nb: usize) -> Mat<f64> {
    let (fa, fb) = (c.transpose() * &f[0] * c, c.transpose() * &f[1] * c);
    let block = |p: usize| (p >= nb) as usize + (p >= na) as usize;
    let mo = Mat::from_fn(c.ncols(), c.ncols(), |p, q| match (block(p), block(q)) {
        (0, 1) | (1, 0) => fb[(p, q)],
        (1, 2) | (2, 1) => fa[(p, q)],
        _ => 0.5 * (fa[(p, q)] + fb[(p, q)]),
    });
    let sc = s * c;
    &sc * mo * sc.transpose()
}

/// ROHF occupation of the eigenvectors `c` (eigenvalues `eps`, ascending) of the effective Fock
/// matrix: the lowest `nb` are doubly occupied; of the others the `na − nb` lowest in the energy of
/// the α electrons (Cᵀ Fα C) are singly occupied, since the effective matrix gives the open shell
/// the mean of its α and β energies. (Aufbau on the effective eigenvalues instead finds excited
/// states of NH₂ and H₂O⁺; this is PySCF's rule.) Orbitals are ordered closed, open, virtual,
/// each by energy.
fn rohf_occupation(eps: Vec<f64>, c: Mat<f64>, fa: &Mat<f64>, na: usize, nb: usize) -> (Vec<f64>, Mat<f64>) {
    let nmo = eps.len();
    let fc = fa * &c;
    let ea = |p: usize| (0..c.nrows()).map(|mu| c[(mu, p)] * fc[(mu, p)]).sum::<f64>();
    let mut rest: Vec<(f64, usize)> = (nb..nmo).map(|p| (ea(p), p)).collect();
    rest.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut open: Vec<usize> = rest[..na - nb].iter().map(|&(_, p)| p).collect();
    open.sort_unstable();
    let order: Vec<usize> = (0..nb).chain(open.iter().copied()).chain((nb..nmo).filter(|p| !open.contains(p))).collect();
    (order.iter().map(|&p| eps[p]).collect(), Mat::from_fn(c.nrows(), nmo, |mu, k| c[(mu, order[k])]))
}

/// ⟨S²⟩ of a UHF determinant: S_z(S_z + 1) + nβ − Σ_ij |⟨iα|jβ⟩|².
fn spin_square(ca: &Mat<f64>, cb: &Mat<f64>, s: &Mat<f64>, na: usize, nb: usize) -> f64 {
    let sz = 0.5 * (na - nb) as f64;
    let o = ca.subcols(0, na).transpose() * s * cb.subcols(0, nb);
    sz * (sz + 1.0) + nb as f64 - dot(&o, &o)
}

/// The open-shell SCF iteration from the total density `d0` (shared evenly by the spins) until the
/// largest orthogonalized commutator element is below `conv`; `jk` as in the closed-shell
/// [`super::iterate`], called once per spin.
#[allow(clippy::too_many_arguments)]
pub(super) fn iterate(
    ctx: &mut RunCtx,
    mol: &Molecule,
    s: &Mat<f64>,
    h: &Mat<f64>,
    x: &Mat<f64>,
    d0: &Mat<f64>,
    mut conv: f64,
    ints: second_order::Integrals,
    analyse: bool,
    mut jk: impl FnMut(&mut RunCtx, &Mat<f64>) -> Result<(Mat<f64>, Mat<f64>), String>,
) -> Result<ScfResult, String> {
    let rohf = match mol.reference {
        Reference::Unrestricted => false,
        Reference::RestrictedOpen => true,
        Reference::Restricted => unreachable!("closed shells take the closed-shell iteration"),
    };
    let enuc = mol.nuclear_repulsion();
    let mut builds = Builds::new(ints);
    let (na, nb) = (mol.nalpha(), mol.nbeta());
    let n = d0.nrows();
    if na > x.ncols() {
        return Err(format!("{na} occupied orbitals but only {} functions", x.ncols()));
    }
    let zero = || Mat::<f64>::zeros(n, n);
    let mut d = match ints.known() {
        Some(known) => [known.d[0].clone(), known.d[1].clone()],
        None => [d0 * Scale(0.5), d0 * Scale(0.5)],
    };
    // What builds of the whole density start from.
    let start = || match ints.known() {
        Some(known) => (
            [0, 1].map(|s| known.d[s].clone()),
            [0, 1].map(|s| known.jk[s].0.clone()),
            [0, 1].map(|s| known.jk[s].1.clone()),
        ),
        None => ([zero(), zero()], [zero(), zero()], [zero(), zero()]),
    };
    let (mut built, mut j, mut k) = start();
    let mut diis = Diis::new(DIIS_SPACE);
    // ROHF: the orbitals the effective Fock matrix is built in (none before the first step).
    let mut orbitals: Option<Mat<f64>> = None;
    let mut e_old = 0.0;
    let mut err_max = f64::INFINITY;
    // As in the closed-shell iteration.
    let (mut checks, mut stable, mut soft, mut converged_soft) = (0, false, false, false);
    let mut errors = Vec::new();
    // The densities are those second-order steps on grids converged to (by their own measure, see
    // `second_order::newton`), J and K included.
    let mut settled = false;
    // MAX_ITER iterations from the start and from every restart (rotation, second-order steps).
    for iter in 1..=MAX_ITER * (MAX_STABILITY_CHECKS + 2) {
        let t_iter = std::time::Instant::now();
        let build = builds.next(iter, err_max, conv, &d);
        if build.full {
            (built, j, k) = start();
        }
        ctx.set_tolerance(build.tolerance);
        for spin in 0..2 {
            // No β electrons: no β density, no J and K of it.
            if spin == 1 && nb == 0 {
                continue;
            }
            let (dj, dk) = jk(ctx, &(&d[spin] - &built[spin]))?;
            j[spin] += dj;
            k[spin] += dk;
            built[spin] = d[spin].clone();
        }
        ctx.set_tolerance(0.0);

        let jt = &j[0] + &j[1];
        let f = [h + &jt - &k[0], h + &jt - &k[1]];
        let dt = &d[0] + &d[1];
        let e_one = dot(&dt, h);
        let e_two = 0.5 * (dot(&d[0], &(&jt - &k[0])) + dot(&d[1], &(&jt - &k[1])));
        let e = e_one + e_two + enuc;
        // The matrix DIIS extrapolates and its error: ROHF's effective Fock matrix, UHF's pair
        // (Fα | Fβ) side by side.
        let (fx, err) = if rohf {
            let feff = match &orbitals {
                Some(c) => roothaan(c, &f, s, na, nb),
                None => (&f[0] + &f[1]) * Scale(0.5),
            };
            let fds = &feff * &dt * s;
            let err = x.transpose() * (&fds - fds.transpose()) * x;
            (feff, err)
        } else {
            let m = x.ncols();
            let (mut fx, mut err) = (Mat::<f64>::zeros(n, 2 * n), Mat::<f64>::zeros(m, 2 * m));
            for spin in 0..2 {
                let fds = &f[spin] * &d[spin] * s;
                err.as_mut().subcols_mut(spin * m, m).copy_from(x.transpose() * (&fds - fds.transpose()) * x);
                fx.as_mut().subcols_mut(spin * n, n).copy_from(&f[spin]);
            }
            (fx, err)
        };
        err_max = max_abs(&err);
        ctx.progress(&format!(
            "  it {iter:>3}  E={e:.12}  dE={:+.2e}  err={err_max:.2e}  {:.2} s",
            e - e_old,
            t_iter.elapsed().as_secs_f64()
        ));
        e_old = e;

        if iter > 1 && (err_max < conv || settled) && build.accurate {
            settled = false;
            let (mo_energy, mo_coeff, beta, s2) = if rohf {
                let (eps, c) = orthogonalize::solve(x, &fx);
                let (eps, c) = rohf_occupation(eps, c, &f[0], na, nb);
                let sz = 0.5 * (na - nb) as f64;
                (eps, c, None, sz * (sz + 1.0))
            } else {
                let (ea, ca) = orthogonalize::solve(x, &f[0]);
                let (eb, cb) = orthogonalize::solve(x, &f[1]);
                let s2 = spin_square(&ca, &cb, s, na, nb);
                (ea, ca, Some((eb, cb)), s2)
            };
            // A minimum, or the way down from a saddle point (see `second_order.rs`).
            if analyse && !stable && checks == MAX_STABILITY_CHECKS {
                ctx.warn(&format!("stability not checked: {MAX_STABILITY_CHECKS} unstable solutions left already"));
            }
            let mut lowest = f64::INFINITY;
            if analyse && !stable && checks < MAX_STABILITY_CHECKS {
                checks += 1;
                let sets: Vec<&Mat<f64>> = match &beta {
                    Some((_, cb)) => vec![&mo_coeff, cb],
                    None => vec![&mo_coeff],
                };
                let o = OpenOrbitals::from_parts(sets.clone(), na, nb, &f);
                let rotation;
                (lowest, rotation) = second_order::instability(ctx, &o, false, ints, &mut jk)?;
                if let Some(k) = rotation {
                    let det = second_order::Determinant { h, enuc, na, nb, closed: false, ints };
                    let c = second_order::descend(ctx, &det, &sets, &k, &mut jk)?;
                    let cb = c.last().expect("a set");
                    d = [spin_density(&c[0], na), spin_density(cb, nb)];
                    if rohf {
                        orbitals = Some(c[0].clone());
                    }
                    (diis, errors) = (Diis::new(DIIS_SPACE), Vec::new());
                    continue;
                }
                stable = true;
            }
            let tight = second_order::soft_convergence(conv);
            soft |= lowest < second_order::SOFT;
            if !soft || converged_soft {
                return Ok(ScfResult {
                    energy: e,
                    e_one,
                    e_two,
                    enuc,
                    mo_energy,
                    mo_coeff,
                    beta,
                    iterations: iter,
                    nocc: na,
                    nalpha: na,
                    nbeta: nb,
                    reference: mol.reference,
                    focks: Some(f),
                    s2,
                    soft,
                    model: Model::Exact,
                });
            }
            ctx.progress(&format!("  soft minimum: converging to {tight:.0e}"));
            (conv, converged_soft) = (tight, true);
        }

        settled = false;

        // DIIS stalled: second-order steps to convergence, then the final DIIS iteration.
        errors.push((err_max, e));
        if errors.len() >= MAX_ITER {
            break;
        }
        if second_order::stalled(&errors, enuc) {
            ctx.progress("  DIIS stalled: second-order steps");
            let det = second_order::Determinant { h, enuc, na, nb, closed: false, ints };
            let cs = if rohf {
                let (eps, c) = orthogonalize::solve(x, &fx);
                vec![rohf_occupation(eps, c, &f[0], na, nb).1]
            } else {
                vec![orthogonalize::solve(x, &f[0]).1, orthogonalize::solve(x, &f[1]).1]
            };
            let (c, resumed) = second_order::newton(ctx, &det, cs, 0.1 * conv, &mut jk)?;
            if let Some(b) = resumed {
                let [(ja, ka), (jb, kb)] = b.jk;
                (built, j, k) = (b.d, [ja, jb], [ka, kb]);
                builds.resume(&built);
                settled = true;
            }
            // The next build is of a converged solution: exact, not at the precision the error
            // before the second-order steps allowed (in single precision the commutator of a
            // doublet anion with diffuse functions came out at 2e-2 where it was 5e-9, and DIIS
            // left the solution again).
            err_max = 0.0;
            let cb = c.last().expect("a set");
            d = [spin_density(&c[0], na), spin_density(cb, nb)];
            if rohf {
                orbitals = Some(c[0].clone());
            }
            (diis, errors) = (Diis::new(DIIS_SPACE), Vec::new());
            continue;
        }
        // ADIIS needs the energy's derivative: UHF's Fock pair is, ROHF's effective matrix is not.
        // Nor does the guess density (see `diis.rs`), that of the first iteration only.
        let dx = (!rohf && iter > 1).then(|| {
            let mut dx = Mat::<f64>::zeros(n, 2 * n);
            for spin in 0..2 {
                dx.as_mut().subcols_mut(spin * n, n).copy_from(&d[spin]);
            }
            dx
        });
        let fx = diis.extrapolate(fx, err, dx);
        if rohf {
            let (eps, c) = orthogonalize::solve(x, &fx);
            let (_, c) = rohf_occupation(eps, c, &f[0], na, nb);
            d = [spin_density(&c, na), spin_density(&c, nb)];
            orbitals = Some(c);
        } else {
            for (spin, (ds, nocc)) in d.iter_mut().zip([na, nb]).enumerate() {
                let (_, c) = orthogonalize::solve(x, &fx.subcols(spin * n, n).to_owned());
                *ds = spin_density(&c, nocc);
            }
        }
    }
    Err(format!("SCF did not converge: {MAX_ITER} iterations without convergence"))
}
