//! `hf.hess.exact.cphf`: exact Hessians in little memory, of every reference.
//!
//! The same Hessian as `hf.hess.exact`, by another route: the orbital response is solved
//! iteratively (see [`super::response::hessian_response_iterative`]), each iteration one J/K build
//! for the response densities of all coordinates from the integrals the SCF kept (the `Eri` input:
//! cached quartets are read, the rest computed), and the derivatives of the Fock matrix are made
//! for a batch of atoms at a time, from the quartets with a center on them. Memory: per coordinate
//! a few nmo × nocc matrices, plus what the batches of atoms and densities take, which are as large
//! as the plan's memory allows. MO integrals and the orbital Hessian matrix are never formed.
//! Open shells (UHF, ROHF) solve the response of `open_response.rs` instead, with J/K of the
//! response densities of both spins and the Fock derivatives of both.

use faer::Mat;

use super::derivs::{densities, eri_fock_derivatives, eri_hessian, eri_hessian_and_fock};
use super::jk_direct::jk_direct_many;
use super::open_response::{OpenOrbitals, hessian_response_open};
use super::response;
use crate::input::Reference;
use crate::integrals::one_deriv;
use crate::planner::{Accuracy, Edge, Eri, EriLayout, Estimate, Kind, Model, PlanCtx, RunCtx, Shape, Value};

/// J/K builds of the response, expected: the occupied block, the start and the iterations to the
/// residual the accuracy asks for (measured on closed shells of 3 to 32 atoms: 8 to 10
/// builds at spectroscopic accuracy, 6 to 8 at chemical).
fn response_builds(accuracy: Accuracy) -> f64 {
    match accuracy {
        Accuracy::Spectroscopic => 10.0,
        Accuracy::Chemical => 8.0,
        _ => 6.0,
    }
}

/// Response of an open shell against a closed shell of the same size: two densities per coordinate
/// in every J/K build, and more iterations (radicals and anions of 5 to 14 atoms). The derivative
/// integrals take the same time.
const OPEN_FACTOR: f64 = 3.0;

/// Seconds per integral value added into J and K of one more density.
/// (Ryzen 5 3600.)
const SECONDS_PER_DIGEST: f64 = 1.2e-9;

/// How the work is split to fit in memory.
#[derive(Debug, PartialEq)]
struct Layout {
    /// Atoms whose Fock derivatives are made in one pass over the quartets.
    atoms: usize,
    /// Densities a J/K pass is made for.
    densities: usize,
    /// Memory at the peak.
    memory_bytes: u64,
}

/// The largest batches that fit in `memory` next to the integrals the SCF kept and the work space
/// of the derivative integrals (together `kept_bytes`).
fn layout(natm: usize, n: usize, nmo: usize, nocc: usize, kept_bytes: u64, memory: u64, cores: usize) -> Option<Layout> {
    let (n2, nx) = ((n * n * 8) as u64, 3 * natm as u64);
    // Per coordinate: h1, s1, U_oo, its response, the right-hand side, U, v[U], r, z and p.
    let resident = kept_bytes + 10 * nx * (nmo * nocc * 8) as u64 + 4 * n2;
    // A tenth of the memory stays for the values other steps keep meanwhile.
    let free = (memory - memory / 10).checked_sub(resident)?;
    // The one-electron derivatives of all coordinates are made at once.
    if 2 * nx * n2 > free {
        return None;
    }
    let c = cores as u64;
    // Per atom: three coordinates with J and K buffers on every core, and the result.
    let atoms = (free / (3 * n2 * (2 * c + 1))).min(natm as u64) as usize;
    // Per density: J and K buffers on every core, the density, J and K.
    let densities = (free / (n2 * (2 * c + 3))).min(nx) as usize;
    // Passes of equal size: as many as needed, none smaller than the others.
    let densities = if densities == 0 { 0 } else { (nx as usize).div_ceil((nx as usize).div_ceil(densities)) };
    if atoms == 0 || densities == 0 {
        return None;
    }
    let peak = (2 * nx * n2).max(3 * atoms as u64 * n2 * (2 * c + 1)).max(densities as u64 * n2 * (2 * c + 3));
    Some(Layout { atoms, densities, memory_bytes: resident + peak })
}

/// `hf.hess.exact.cphf` (see the module documentation).
pub struct HessExactCphf;

impl Edge for HessExactCphf {
    fn id(&self) -> &'static str {
        "hf.hess.exact.cphf"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis, Kind::Scf, Kind::Eri]
    }

    fn output(&self) -> Kind {
        Kind::Hessian
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [
            Shape::Molecule { natm, .. },
            Shape::Basis { nbf, lmax, screened_pair_work: w, screened_pair_functions: spf, .. },
            Shape::Scf { nmo, nocc, model: Model::Exact, reference, .. },
            eri @ Shape::Eri(e),
        ] = inputs
        else {
            return None;
        };
        if e.layout != EriLayout::Direct {
            return None;
        }
        // Open shells: full nmo × nmo matrices per coordinate and set, two densities per
        // coordinate, and about twice the work (see `open_factor`).
        let open = *reference != Reference::Restricted;
        let nocc = if open { 2 * nmo } else { *nocc };
        let work = super::grad::work_bytes(*lmax, 2, ctx.cores());
        let l = layout(*natm, *nbf, *nmo, nocc, eri.bytes() + work, ctx.memory_bytes(), ctx.cores())?;
        let w2 = crate::integrals::SECONDS_PER_WORK2 * w * w / 2.0;
        let nx = 3 * natm;
        // Fock derivatives: a quartet is visited once per batch holding one of its atoms.
        let batches = natm.div_ceil(l.atoms) as f64;
        // (All in one batch: one pass for both.)
        let ints = if l.atoms == *natm {
            (super::grad::SECOND_FACTOR + super::grad::FIRST_FACTOR) * w2
        } else {
            (super::grad::SECOND_FACTOR * 1.1 + super::grad::FIRST_FACTOR * batches.min(2.5)) * w2
        };
        // Response: per build, the integrals not kept are computed once per pass, every value is
        // added into every density.
        let values = spf * spf / 2.0;
        let passes = nx.div_ceil(l.densities) as f64;
        let build = passes * (1.0 - e.cached_fraction) * w2 + nx as f64 * values * SECONDS_PER_DIGEST;
        let dense = crate::integrals::SECONDS_PER_FLOP * (nx * nx * nmo * nocc * 2 + nx * 6 * nbf * nbf * nocc) as f64;
        let response = response_builds(ctx.accuracy()) * build + dense;
        let serial = ints + if open { OPEN_FACTOR * response } else { response };
        // Either the one-electron derivatives on every core, or the batches and the integrals' buffers.
        let one = super::grad::one_electron_bytes(*natm, *nbf, ctx.cores());
        let memory_bytes = (l.memory_bytes - eri.bytes()).max(one);
        let cost = Estimate {
            time_s: crate::par::wall_time(serial, ctx.cores(), super::grad::EFFICIENCY),
            memory_bytes,
            disk_bytes: 0,
        };
        Some((cost, Shape::Hessian { natm: *natm, model: Model::Exact }))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, Value::Scf(r), eri_value @ Value::Eri(Eri::Direct(eri))] = inputs else { unreachable!() };
        let (mol, basis) = (mol.molecule(), basis.basis());
        let (natm, n, nocc, c) = (mol.natm(), basis.nbf, r.nocc, &r.mo_coeff);
        let open = r.reference != Reference::Restricted;
        let lmax = basis.shells.iter().map(|s| s.l).max().unwrap_or(0);
        let kept = eri_value.shape().bytes() + super::grad::work_bytes(lmax, 2, ctx.cores());
        let l = layout(natm, n, c.ncols(), if open { 2 * c.ncols() } else { nocc }, kept, ctx.memory_bytes(), ctx.cores())
            .ok_or("planner bug: the Hessian does not fit in memory")?;
        if open {
            let hessian = exact_open(mol, basis, r, eri, &l, ctx)?;
            return Ok(Value::Hessian { energy: r.energy, hessian, model: Model::Exact });
        }
        let threshold = ctx.accuracy().integral_threshold();
        let t = std::time::Instant::now();
        let (d, w) = densities(c, &r.mo_energy, nocc);
        let mut hess = one_deriv::second_contracted(mol, basis, &d, &w) + one_deriv::nuclear_repulsion_hessian(mol);
        let (s1, h1) = one_deriv::first(mol, basis);
        let s1mo = response::to_mo(c, nocc, &s1);
        drop(s1);
        let mut h1mo = response::to_mo(c, nocc, &h1);
        drop(h1);
        ctx.progress(&format!("  one-electron derivatives {:.2} s", t.elapsed().as_secs_f64()));
        let t = std::time::Instant::now();
        let screen = super::grad::DERIV_SCREEN * threshold;
        if l.atoms == natm {
            // All atoms at once: second derivatives and Fock derivatives in one pass.
            let (h2, g) = eri_hessian_and_fock(basis, &d, None, natm, screen);
            hess += h2;
            for (k, gmo) in response::to_mo(c, nocc, &g).into_iter().enumerate() {
                h1mo[k] += gmo;
            }
        } else {
            hess += eri_hessian(basis, &d, None, natm, screen);
        }
        for a0 in (0..natm).step_by(l.atoms).filter(|_| l.atoms < natm) {
            let atoms = a0..(a0 + l.atoms).min(natm);
            let g = eri_fock_derivatives(basis, &d, None, atoms, screen);
            for (k, gmo) in response::to_mo(c, nocc, &g).into_iter().enumerate() {
                h1mo[3 * a0 + k] += gmo;
            }
        }
        ctx.progress(&format!(
            "  derivative integrals {:.2} s ({} atoms per pass)",
            t.elapsed().as_secs_f64(),
            l.atoms
        ));
        let t = std::time::Instant::now();
        let co = c.subcols(0, nocc);
        // Response densities D¹ = X C_oᵀ + C_o Xᵀ with X = C U, a pass of J/K per batch.
        let vresp = |us: &[Mat<f64>]| -> Result<Vec<Mat<f64>>, String> {
            let mut out = Vec::with_capacity(us.len());
            for batch in us.chunks(l.densities) {
                let ds: Vec<Mat<f64>> = batch
                    .iter()
                    .map(|u| {
                        let x = c * u;
                        let xc = &x * co.transpose();
                        &xc + xc.transpose()
                    })
                    .collect();
                let refs: Vec<&Mat<f64>> = ds.iter().collect();
                for (j, k) in jk_direct_many(eri, &refs, threshold) {
                    let g = &j * faer::Scale(2.0) - k;
                    out.push(c.transpose() * (&g * co));
                }
            }
            Ok(out)
        };
        // The Hessian's error is quadratic in the residual.
        let tol = 0.1 * ctx.accuracy().scf_gradient().sqrt();
        let (resp, builds) = response::hessian_response_iterative(c, &r.mo_energy, nocc, &h1mo, &s1mo, tol, vresp)?;
        hess += resp;
        ctx.progress(&format!(
            "  response {:.2} s ({builds} J/K builds of {} densities in passes of {})",
            t.elapsed().as_secs_f64(),
            3 * natm,
            l.densities
        ));
        Ok(Value::Hessian { energy: r.energy, hessian: hess, model: Model::Exact })
    }
}

/// The exact Hessian of an open shell, as the closed-shell route but with the response of
/// `open_response.rs`.
fn exact_open(
    mol: &crate::input::Molecule,
    basis: &crate::integrals::Basis,
    r: &super::ScfResult,
    eri: &crate::integrals::Direct,
    l: &Layout,
    ctx: &mut RunCtx,
) -> Result<Mat<f64>, String> {
    let natm = mol.natm();
    let threshold = ctx.accuracy().integral_threshold();
    let screen = super::grad::DERIV_SCREEN * threshold;
    let t = std::time::Instant::now();
    let (d, w, spins) = super::grad::all_densities(r);
    let spins = spins.ok_or("planner bug: an open-shell Hessian of a closed shell")?;
    let sp = Some([&spins[0], &spins[1]]);
    let mut hess = one_deriv::second_contracted(mol, basis, &d, &w) + one_deriv::nuclear_repulsion_hessian(mol);
    let (s1, h1) = one_deriv::first(mol, basis);
    let focks = r.focks.as_ref().ok_or("planner bug: open shell without spin Fock matrices")?;
    let o = OpenOrbitals::new(r, focks);
    let s1mo: Vec<Vec<Mat<f64>>> = s1.iter().map(|s| o.sets.iter().map(|&c| c.transpose() * s * c).collect()).collect();
    drop(s1);
    ctx.progress(&format!("  one-electron derivatives {:.2} s", t.elapsed().as_secs_f64()));
    // F_c^(x) = h^x + G_c^x on the occupied columns of every channel.
    let t = std::time::Instant::now();
    let m = 3 * natm;
    let mut f1: Vec<[Mat<f64>; 2]> = h1.into_iter().map(|h| [h.clone(), h]).collect();
    let mut add = |x0: usize, g: Vec<Mat<f64>>| {
        let mb = g.len() / 2;
        for (i, g) in g.into_iter().enumerate() {
            f1[x0 + i % mb][i / mb] += g;
        }
    };
    if l.atoms == natm {
        let (h2, g) = eri_hessian_and_fock(basis, &d, sp, natm, screen);
        hess += h2;
        add(0, g);
    } else {
        hess += eri_hessian(basis, &d, sp, natm, screen);
        for a0 in (0..natm).step_by(l.atoms) {
            add(3 * a0, eri_fock_derivatives(basis, &d, sp, a0..(a0 + l.atoms).min(natm), screen));
        }
    }
    let f1: Vec<[Mat<f64>; 2]> = f1
        .into_iter()
        .map(|f| {
            let [fa, fb] = f;
            [(0, fa), (1, fb)].map(|(ch, f)| {
                let (s, n) = o.chans[ch];
                let cs = o.sets[s];
                cs.transpose() * (f * cs.subcols(0, n))
            })
        })
        .collect();
    ctx.progress(&format!("  derivative integrals {:.2} s ({} atoms per pass)", t.elapsed().as_secs_f64(), l.atoms));
    let t = std::time::Instant::now();
    // J/K of the response densities of both spins, coordinates in batches.
    let per_pass = (l.densities / 2).max(1);
    let vresp = |us: &[[Mat<f64>; 2]]| -> Result<Vec<[Mat<f64>; 2]>, String> {
        let mut out = Vec::with_capacity(us.len());
        for batch in us.chunks(per_pass) {
            let ds: Vec<[Option<Mat<f64>>; 2]> = batch.iter().map(|u| o.densities(u)).collect();
            let refs: Vec<&Mat<f64>> = ds.iter().flatten().flatten().collect();
            let mut jk = jk_direct_many(eri, &refs, threshold).into_iter();
            for d in &ds {
                let pair = [0, 1].map(|c| d[c].as_ref().map(|_| jk.next().expect("one J/K per density")));
                out.push(o.response(pair));
            }
        }
        Ok(out)
    };
    let tol = 0.1 * ctx.accuracy().scf_gradient().sqrt();
    let (resp, builds) = hessian_response_open(&o, &f1, &s1mo, tol, vresp)?;
    hess += resp;
    ctx.progress(&format!(
        "  response {:.2} s ({builds} J/K builds of {} densities in passes of {})",
        t.elapsed().as_secs_f64(),
        2 * m,
        2 * per_pass
    ));
    Ok(hess)
}

#[cfg(test)]
mod tests {
    use super::layout;

    #[test]
    fn batches_shrink_with_memory_and_vanish_when_nothing_fits() {
        let big = layout(10, 100, 100, 10, 0, 1 << 30, 1).unwrap();
        assert_eq!((big.atoms, big.densities), (10, 30));
        let small = layout(10, 100, 100, 10, 0, 10_000_000, 1).unwrap();
        assert!(small.atoms < 10 && small.densities < 30, "{small:?}");
        assert!(small.memory_bytes <= 10_000_000);
        assert!(layout(10, 100, 100, 10, 0, 100_000, 1).is_none());
    }
}

/// How the fitted route is split to fit in memory.
#[derive(Debug, PartialEq)]
struct FittedLayout {
    /// Atoms whose t^x and ŵ^x are made in one pass over the three-index derivatives.
    atoms: usize,
    /// Orbital responses a pass over the fitted integrals is made for.
    densities: usize,
    /// ŵ of earlier batches kept on disk (else made again for every later batch).
    disk: bool,
    memory_bytes: u64,
    disk_bytes: u64,
}

/// Sizes of the fitted route: n, naux, nmo, nocc, the largest auxiliary shell, atoms, cores.
#[derive(Clone, Copy)]
struct FittedSizes {
    n: u64,
    naux: u64,
    nmo: u64,
    nocc: u64,
    natm: u64,
    cores: u64,
}

impl FittedSizes {
    fn np(&self) -> u64 {
        self.nocc * (self.nocc + 1) / 2
    }

    /// Bytes of ŵ and û of one atom's coordinates.
    fn w_atom(&self) -> u64 {
        3 * self.naux * (self.np() + 1) * 8
    }
}

/// The largest batches that fit in `memory` next to the fitted integrals (`kept_bytes`), for
/// ŵ kept on disk (`disk`) or made again.
fn fitted_layout(z: FittedSizes, kept_bytes: u64, rows_on_disk: bool, memory: u64, disk: Option<u64>) -> Option<FittedLayout> {
    let FittedSizes { n, naux, nmo, nocc, natm, cores } = z;
    let (nx, n2, po) = (3 * natm, n * n * 8, nmo * nocc * 8);
    // B over (all, occupied) and Z over (occupied, occupied), the metric's factor and derivatives, the per-coordinate
    // vectors of the response, the one-electron derivatives of all coordinates, û of all.
    let resident = kept_bytes + naux * (po + nocc * nocc * 8) + 4 * naux * naux * 8 + 10 * nx * po + 2 * nx * n2 + nx * naux * 8;
    let free = (memory - memory / 10).checked_sub(resident)?;
    // Per core in the derivative pass: R of an auxiliary shell (up to 11 functions, 3
    // directions), the Hessian, the occupied blocks of all atoms.
    let per_core = 33 * n2 + nx * nx * 8 + natm * nocc * nocc * 8;
    let free = free.checked_sub(cores * per_core)?;
    // Per atom: ŵ and û (twice, with the batch it is paired with), GA on every core and G.
    let per_atom = |copies: u64| copies * z.w_atom() + 3 * (cores + 1) * n * nocc * 8;
    // (A single batch has no other to be paired with.)
    let single = natm * per_atom(1) <= free;
    let atom = per_atom(if single { 1 } else { 2 });
    let atoms = if single { natm } else { (free / atom).min(natm - 1) };
    // Per response: X, and on every core v, Z and Cᵀ Z.
    let per_density = nocc * 8 * (n + cores * (2 * nmo + n));
    // (Rows of the fitted integrals on disk are read two pieces at a time.)
    let pieces = if rows_on_disk { 2 * crate::integrals::eri_df::PIECE_BYTES as u64 } else { 0 };
    let fixed = cores * (n2 + (n + nmo) * nocc * 8) + pieces;
    let densities = free.checked_sub(fixed)? / per_density;
    let densities = densities.min(nx);
    if atoms == 0 || densities == 0 {
        return None;
    }
    let densities = nx.div_ceil(nx.div_ceil(densities));
    let disk = atoms < natm && disk.is_some_and(|d| d >= natm * z.w_atom());
    let peak = (atoms * atom).max(fixed + densities * per_density);
    Some(FittedLayout {
        atoms: atoms as usize,
        densities: densities as usize,
        disk,
        memory_bytes: resident + cores * per_core + peak,
        disk_bytes: if disk { natm * z.w_atom() } else { 0 },
    })
}

/// Atoms per pass of the fitted route regardless of memory, if not 0 (tests of the batches).
#[cfg(test)]
pub static TEST_ATOMS_PER_PASS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `hf.hess.df.cphf`: fitted Hessians of every reference, the response solved iteratively with
/// passes over the fitted integrals (open shells: both spins in each, see `jk_df::response_df_open`).
pub struct HessDfCphf;

impl Edge for HessDfCphf {
    fn id(&self) -> &'static str {
        "hf.hess.df.cphf"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis, Kind::AuxBasis, Kind::Scf, Kind::Eri]
    }

    fn output(&self) -> Kind {
        Kind::Hessian
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [
            Shape::Molecule { natm, .. },
            Shape::Basis { nbf, screened_pair_work: w, .. },
            Shape::Basis { nbf: naux, work: aux_work, .. },
            Shape::Scf { nmo, nocc, model: Model::Fitted, reference, .. },
            eri @ Shape::Eri(e),
        ] = inputs
        else {
            return None;
        };
        if e.layout != EriLayout::Df || e.aux != *naux {
            return None;
        }
        let open = *reference != Reference::Restricted;
        let z = FittedSizes {
            n: *nbf as u64,
            naux: *naux as u64,
            nmo: *nmo as u64,
            nocc: *nocc as u64,
            natm: *natm as u64,
            cores: ctx.cores() as u64,
        };
        let disk = ctx.disk_speed().map(|_| ctx.disk_bytes());
        let l = fitted_layout(z, eri.bytes(), e.disk_values > 0, ctx.memory_bytes(), disk)?;
        let (n, na, no, nm, m) = (*nbf as f64, *naux as f64, *nocc as f64, *nmo as f64, 3.0 * *natm as f64);
        let np = no * (no + 1.0) / 2.0;
        // Derivative integrals: second derivatives once, first derivatives once per batch and,
        // without disk, again for every pair of batches.
        let batches = natm.div_ceil(l.atoms) as f64;
        let passes = if l.disk { batches } else { batches * (batches + 1.0) / 2.0 };
        let w3 = crate::integrals::SECONDS_PER_WORK3 * w * aux_work;
        let ints = (super::grad::SECOND_FACTOR_FITTED + 1.0) * w3 + super::grad::FIRST_FACTOR * passes * w3;
        // MO integrals, t^x and G^x per pass, the products of ŵ.
        let skeleton = na * (2.0 * n * n * no + 2.0 * n * nm * no)
            + passes / batches * (na * m * 4.0 * n * n * no + na * na * m * np)
            + m * m * na * np
            + m * na * nm * no * no * 2.0;
        // Response builds: per auxiliary function, Z and B C_o, Cᵀ Z and the small products.
        let per_aux = 2.0 * n * n * (m * no + no) + 2.0 * n * nm * (m * no + no) + 4.0 * nm * no * no * m;
        let rpasses = (3 * natm).div_ceil(l.densities) as f64;
        let mut build = crate::integrals::SECONDS_PER_FLOP * (na * per_aux + (rpasses - 1.0) * na * 2.0 * n * n * no);
        if e.disk_values > 0 {
            let read = e.disk_values as f64 * 8.0 * ctx.disk_speed()?.read_s_per_byte;
            build = build.max(rpasses * read);
        }
        let mut serial = ints + crate::integrals::SECONDS_PER_FLOP * skeleton + response_builds(ctx.accuracy()) * if open { OPEN_FACTOR * build } else { build };
        if l.disk {
            let speed = ctx.disk_speed()?;
            let bytes = l.disk_bytes as f64;
            serial += speed.write_s(bytes, batches) + bytes * (batches - 1.0) / 2.0 * speed.read_s_per_byte;
        }
        // Open shells: both spins in every step, and per coordinate the nmo × nmo matrices of
        // the response.
        let (serial, extra) = if open { (serial, 10 * 3 * *natm as u64 * (nmo * nmo * 8) as u64) } else { (serial, 0) };
        let cost = Estimate {
            time_s: crate::par::wall_time(serial, ctx.cores(), 0.58),
            memory_bytes: (l.memory_bytes - eri.bytes() + extra)
                .max(super::grad::one_electron_bytes(*natm, *nbf, ctx.cores())),
            disk_bytes: l.disk_bytes,
        };
        Some((cost, Shape::Hessian { natm: *natm, model: Model::Fitted }))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, aux, Value::Scf(r), eri_value @ Value::Eri(Eri::Df(t))] = inputs else { unreachable!() };
        let (mol, basis, aux) = (mol.molecule(), basis.basis(), aux.basis());
        let (natm, nocc, c) = (mol.natm(), r.nocc, &r.mo_coeff);
        let z = FittedSizes {
            n: basis.nbf as u64,
            naux: aux.nbf as u64,
            nmo: c.ncols() as u64,
            nocc: nocc as u64,
            natm: natm as u64,
            cores: ctx.cores() as u64,
        };
        let disk = Some(ctx.disk_bytes()).filter(|&d| d > 0);
        #[cfg_attr(not(test), allow(unused_mut))]
        let mut l = fitted_layout(z, eri_value.shape().bytes(), t.disk.is_some(), ctx.memory_bytes(), disk)
            .ok_or("planner bug: the fitted Hessian does not fit in memory")?;
        #[cfg(test)]
        if let atoms @ 1.. = TEST_ATOMS_PER_PASS.load(std::sync::atomic::Ordering::Relaxed) {
            l.atoms = atoms;
            l.disk = disk.is_some();
        }
        let threshold = ctx.accuracy().integral_threshold();
        let screen = super::grad::DERIV_SCREEN * threshold;
        let t0 = std::time::Instant::now();
        let open = r.reference != Reference::Restricted;
        let (d, w, _) = super::grad::all_densities(r);
        let mut hess = one_deriv::second_contracted(mol, basis, &d, &w) + one_deriv::nuclear_repulsion_hessian(mol);
        let (s1, h1) = one_deriv::first(mol, basis);
        let fit = super::df_derivs::Fitting::new(basis, aux, threshold)?;
        // Exchange channels: the doubly occupied orbitals, or each spin with the orbitals of its set.
        let cs: Vec<(&Mat<f64>, usize)> = if open { vec![r.spin(0), r.spin(1)] } else { vec![(c, nocc)] };
        let cmats: Vec<&Mat<f64>> = cs.iter().map(|x| x.0).collect();
        let f = if open { fit.fitted_open([cs[0], cs[1]], true) } else { vec![fit.fitted(c, nocc, true, false)] };
        // Fock derivatives per channel (one-electron part here), in the orbitals of its set.
        let mut h1mo: Vec<Vec<Mat<f64>>> = cs.iter().map(|&(cm, no)| response::to_mo(cm, no, &h1)).collect();
        drop(h1);
        ctx.progress(&format!("  one-electron derivatives and MO integrals {:.2} s", t0.elapsed().as_secs_f64()));

        // Batches of atoms; ŵ of earlier batches on disk, or made again.
        let t0 = std::time::Instant::now();
        let (m, naux) = (3 * natm, aux.nbf);
        let np = super::df_derivs::Fitting::packed_pairs(&f);
        let batches: Vec<std::ops::Range<usize>> =
            (0..natm).step_by(l.atoms).map(|a| a..(a + l.atoms).min(natm)).collect();
        let mut u_all = Mat::<f64>::zeros(naux, m);
        let mut scratch = if l.disk { Some(crate::scratch::Scratch::new(m * naux * np)?) } else { None };
        let par = faer::get_global_parallelism();
        for (bi, batch) in batches.iter().enumerate() {
            let part = fit.hessian_part(&f, &cmats, &d, natm, batch.clone(), bi == 0, screen);
            hess += &part.hess;
            let x0 = 3 * batch.start;
            let mb = 3 * batch.len();
            for (k, g) in part.g.into_iter().enumerate() {
                h1mo[k / mb][x0 + k % mb] += g;
            }
            for k in 0..mb {
                for p in 0..naux {
                    u_all[(p, x0 + k)] = part.u[k * naux + p];
                }
            }
            // −2 ŵ_Iᵀ ŵ_J for J = I and the batches before it.
            let wi = faer::MatRef::from_row_major_slice(&part.w, mb, naux * np);
            let mut block = Mat::<f64>::zeros(mb, mb);
            faer::linalg::matmul::matmul(block.as_mut(), faer::Accum::Replace, wi, wi.transpose(), -2.0, par);
            for a in 0..mb {
                for b in 0..mb {
                    hess[(x0 + a, x0 + b)] += block[(a, b)];
                }
            }
            for earlier in &batches[..bi] {
                let (y0, mj) = (3 * earlier.start, 3 * earlier.len());
                let wj = match scratch.as_mut() {
                    Some(s) => {
                        let mut v = vec![0.0; mj * naux * np];
                        s.read(y0 * naux * np, &mut v)?;
                        v
                    }
                    None => fit.hessian_part(&f, &cmats, &d, natm, earlier.clone(), false, screen).w,
                };
                let wj = faer::MatRef::from_row_major_slice(&wj, mj, naux * np);
                let mut cross = Mat::<f64>::zeros(mb, mj);
                faer::linalg::matmul::matmul(cross.as_mut(), faer::Accum::Replace, wi, wj.transpose(), -2.0, par);
                for a in 0..mb {
                    for b in 0..mj {
                        hess[(x0 + a, y0 + b)] += cross[(a, b)];
                        hess[(y0 + b, x0 + a)] += cross[(a, b)];
                    }
                }
            }
            if let Some(s) = scratch.as_mut() {
                s.write(x0 * naux * np, &part.w)?;
            }
        }
        drop(scratch);
        // ûᵀ û over all coordinates.
        faer::linalg::matmul::matmul(hess.as_mut(), faer::Accum::Add, u_all.transpose(), &u_all, 1.0, par);
        drop(f);
        ctx.progress(&format!(
            "  derivative integrals {:.2} s ({} atoms per pass{})",
            t0.elapsed().as_secs_f64(),
            l.atoms,
            if batches.len() > 1 && l.disk { ", earlier ones from disk" } else { "" }
        ));

        let t0 = std::time::Instant::now();
        let tol = 0.1 * ctx.accuracy().scf_gradient().sqrt();
        if open {
            let focks = r.focks.as_ref().ok_or("planner bug: open shell without spin Fock matrices")?;
            let o = OpenOrbitals::new(r, focks);
            let s1mo: Vec<Vec<Mat<f64>>> = s1.iter().map(|s| o.sets.iter().map(|&c| c.transpose() * s * c).collect()).collect();
            drop(s1);
            let f1: Vec<[Mat<f64>; 2]> = (0..m).map(|x| [h1mo[0][x].clone(), h1mo[1][x].clone()]).collect();
            drop(h1mo);
            let per_pass = (l.densities / 2).max(1);
            let vresp = |us: &[[Mat<f64>; 2]]| -> Result<Vec<[Mat<f64>; 2]>, String> {
                let mut out = Vec::with_capacity(us.len());
                for batch in us.chunks(per_pass) {
                    out.extend(super::jk_df::response_df_open(t, [cs[0], cs[1]], batch)?);
                }
                Ok(out)
            };
            let (resp, builds) = hessian_response_open(&o, &f1, &s1mo, tol, vresp)?;
            hess += resp;
            ctx.progress(&format!(
                "  response {:.2} s ({builds} passes over the fitted integrals for {} responses of both spins in batches of {})",
                t0.elapsed().as_secs_f64(),
                m,
                per_pass
            ));
            return Ok(Value::Hessian { energy: r.energy, hessian: hess, model: Model::Fitted });
        }
        let s1mo = response::to_mo(c, nocc, &s1);
        drop(s1);
        let h1mo = h1mo.pop().expect("one channel");
        let vresp = |us: &[Mat<f64>]| -> Result<Vec<Mat<f64>>, String> {
            let mut out = Vec::with_capacity(us.len());
            for batch in us.chunks(l.densities) {
                out.extend(super::jk_df::response_df(t, c, nocc, batch)?);
            }
            Ok(out)
        };
        let (resp, builds) = response::hessian_response_iterative(c, &r.mo_energy, nocc, &h1mo, &s1mo, tol, vresp)?;
        hess += resp;
        ctx.progress(&format!(
            "  response {:.2} s ({builds} passes over the fitted integrals for {} responses in batches of {})",
            t0.elapsed().as_secs_f64(),
            3 * natm,
            l.densities
        ));
        Ok(Value::Hessian { energy: r.energy, hessian: hess, model: Model::Fitted })
    }
}
