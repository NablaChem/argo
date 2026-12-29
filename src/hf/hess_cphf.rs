//! `hf.hess.exact.cphf`: exact Hessians in little memory, of every reference.
//!
//! The same Hessian as `hf.hess.exact`, by another route: the orbital response is solved
//! iteratively (see `cphf.rs`), each iteration one J/K build
//! for the response densities of all coordinates from the integrals the SCF kept (the `Eri` input:
//! cached quartets are read, the rest computed), and the derivatives of the Fock matrix are made
//! for a batch of atoms at a time, from the quartets with a center on them. Memory: per coordinate
//! a few nmo × nocc matrices, plus what the batches of atoms and densities take, which are as large
//! as the plan's memory allows. MO integrals and the orbital Hessian matrix are never formed.
//! Open shells (UHF, ROHF) need the Fock derivatives and response densities of both spins.
//!
//! `hf.hess.exact.block` and, for the fitted energy, `hf.hess.df.block` solve the response of all coordinates
//! together (`cphf_block.rs`): fewer builds, for some more vectors per coordinate.

use faer::Mat;

use super::cphf::hessian_response;
use super::cphf_block::{self, Last};
use super::derivs::{eri_fock_derivatives, eri_hessian, eri_hessian_and_fock};
use super::dipole_derivs::{self, Response};
use super::jk_direct::jk_direct_many;
use super::orbitals::Orbitals;
use super::{ScfResult, hess_solvent};
use crate::input::Reference;
use crate::integrals::one_deriv;
use crate::planner::{Accuracy, Edge, Eri, EriLayout, Estimate, Kind, PlanCtx, Repulsion, RunCtx, Shape, Value};
use crate::solvent::field::FieldShape;

/// J/K builds of the response, expected: the occupied block, the start and the iterations to the
/// residual the accuracy asks for (measured on closed shells of 3 to 32 atoms: 8 to 10
/// builds at spectroscopic accuracy, 6 to 8 at chemical).
pub(super) fn response_builds(accuracy: Accuracy) -> f64 {
    match accuracy {
        Accuracy::Spectroscopic => 10.0,
        Accuracy::Chemical => 8.0,
        _ => 6.0,
    }
}

/// The same with all coordinates solved together, in builds for all of them (glycine and diglycine).
pub(super) fn block_builds(accuracy: Accuracy) -> f64 {
    match accuracy {
        Accuracy::Spectroscopic => 5.2,
        Accuracy::Chemical => 4.2,
        _ => 3.5,
    }
}

/// Vectors of nmo × nocc per coordinate the response needs, with h1 and s1, of either solver.
pub(crate) fn vectors(block: bool) -> u64 {
    if block { 13 } else { 10 }
}

/// Response of an open shell against a closed shell of the same size: two densities per coordinate
/// in every J/K build, and more iterations (radicals and anions of 5 to 14 atoms). The derivative
/// integrals take the same time.
pub(super) const OPEN_FACTOR: f64 = 3.0;

/// The same with all coordinates solved together: the iterations are about as many.
pub(super) const OPEN_FACTOR_BLOCK: f64 = 2.2;

/// Builds of a response, with those of an open shell counted as the closed shell's.
fn builds(accuracy: Accuracy, block: bool, open: bool) -> f64 {
    let (builds, factor) =
        if block { (block_builds(accuracy), OPEN_FACTOR_BLOCK) } else { (response_builds(accuracy), OPEN_FACTOR) };
    if open { factor * builds } else { builds }
}

/// Seconds per integral value added into J and K of one more density.
/// (Ryzen 5 3600.)
pub(crate) const SECONDS_PER_DIGEST: f64 = 1.2e-9;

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

/// The solvent the solution is in, if any.
pub(crate) fn shape_of(r: &ScfResult) -> Option<FieldShape> {
    r.solvent.as_ref().map(|s| s.field.shape())
}

/// The channels of a reference: one for closed shells, one per spin for open shells. Each stores
/// what the one of closed shells does.
pub(crate) fn channels(reference: Reference) -> usize {
    if reference == Reference::Restricted { 1 } else { 2 }
}

/// The largest batches that fit in `memory` next to the integrals the SCF kept and the work space
/// of the derivative integrals (together `kept_bytes`), for `channels` channels of at most `nocc`
/// orbitals each (see [`channels`]).
#[allow(clippy::too_many_arguments)]
fn layout(
    natm: usize,
    n: usize,
    nmo: usize,
    nocc: usize,
    channels: usize,
    vectors: u64,
    kept_bytes: u64,
    memory: u64,
    cores: usize,
) -> Option<Layout> {
    let (n2, nx) = ((n * n * 8) as u64, 3 * natm as u64);
    // Per coordinate and channel: h1, s1, and the vectors of the solver (each: U_oo, its response, the right-hand
    // side, U, v[U], r, z and p; together: κ, v[U], r, p, v[p] and A p of two steps, and what goes through a build).
    let resident = kept_bytes + vectors * nx * (channels * nmo * nocc * 8) as u64 + 4 * n2;
    // A tenth of the memory stays for the values other steps keep meanwhile.
    let free = (memory - memory / 10).checked_sub(resident)?;
    // The one-electron derivatives of all coordinates are made at once.
    if 2 * nx * n2 > free {
        return None;
    }
    let (c, ch) = (cores as u64, channels as u64);
    // Per atom: three coordinates with J and every channel's K on every core, and the results.
    let per_atom = 3 * n2 * ((1 + ch) * c + ch);
    let atoms = (free / per_atom).min(natm as u64) as usize;
    // Per density: J and K buffers on every core, the density, J and K.
    let densities = match free / (n2 * (2 * c + 3)) {
        3 => 2,
        few @ 4..12 => few / 4 * 4, // (see `interleaved`)
        d => d,
    }
    .min(nx) as usize;
    // Passes of equal size: as many as needed, none smaller than the others.
    let densities = if densities == 0 { 0 } else { (nx as usize).div_ceil((nx as usize).div_ceil(densities)) };
    // (A pass takes the densities of every channel of a coordinate.)
    if atoms == 0 || densities < channels {
        return None;
    }
    let peak = (2 * nx * n2)
        .max(atoms as u64 * per_atom)
        .max(super::jk_direct::interleaved(densities) as u64 * n2 * (2 * c + 3));
    Some(Layout { atoms, densities, memory_bytes: resident + peak })
}

/// `hf.hess.exact.cphf` and `hf.hess.exact.block` (see the module documentation).
pub struct HessExactCphf {
    pub block: bool,
}

impl Edge for HessExactCphf {
    fn id(&self) -> &'static str {
        if self.block { "hf.hess.exact.block" } else { "hf.hess.exact.cphf" }
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis, Kind::Scf, Kind::Eri]
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        // (The solution has the solvent.)
        Some(self.inputs())
    }

    fn output(&self) -> Kind {
        Kind::Hessian
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [
            Shape::Molecule { natm, .. },
            Shape::Basis { nbf, lmax, screened_pair_work: w, screened_pair_functions: spf, .. },
            Shape::Scf { nmo, nocc, model, reference, field, .. },
            eri @ Shape::Eri(e),
        ] = inputs
        else {
            return None;
        };
        if model.repulsion != Repulsion::Exact || e.layout != EriLayout::Direct {
            return None;
        }
        // Open shells: more work (see [`OPEN_FACTOR`]).
        let open = *reference != Reference::Restricted;
        let work = super::grad::work_bytes(*lmax, 2, ctx.cores());
        let field = field.as_ref();
        let around = hess_solvent::bytes(field, *natm, ctx.cores(), hess_solvent::MARGIN);
        let l = layout(
            *natm,
            *nbf,
            *nmo,
            *nocc,
            channels(*reference),
            vectors(self.block),
            eri.bytes() + work + around.next_to,
            ctx.memory_bytes(),
            ctx.cores(),
        )?;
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
        // (The time of open shells was measured with 2 nmo for nocc here.)
        let nocc = if open { 2 * nmo } else { *nocc };
        let dense = crate::integrals::SECONDS_PER_FLOP * (nx * nx * nmo * nocc * 2 + nx * 6 * nbf * nbf * nocc) as f64;
        let count = builds(ctx.accuracy(), self.block, open);
        let serial = ints + count * build + count / response_builds(ctx.accuracy()) * dense;
        let memory_bytes = hess_solvent::total(l.memory_bytes, eri.bytes(), &around, field, ctx.memory_bytes())?;
        // (One density of all electrons for every coordinate, whatever the channels.)
        let solvent = hess_solvent::time(field, *natm, if open { count / 2.0 } else { count }, ctx.cores());
        let cost = Estimate {
            time_s: crate::par::wall_time(serial, ctx.cores(), super::grad::EFFICIENCY) + solvent,
            memory_bytes,
            disk_bytes: 0,
        };
        Some((cost, Shape::Hessian { natm: *natm, model: *model }))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, Value::Scf(r), eri_value @ Value::Eri(Eri::Direct(eri))] = inputs else { unreachable!() };
        let (mol, basis) = (mol.molecule(), basis.basis());
        let (natm, n, nmo) = (mol.natm(), basis.nbf, r.mo_coeff.ncols());
        let lmax = basis.shells.iter().map(|s| s.l).max().unwrap_or(0);
        let around = hess_solvent::bytes(shape_of(r).as_ref(), natm, ctx.cores(), 1.0);
        let kept = eri_value.shape().bytes() + super::grad::work_bytes(lmax, 2, ctx.cores()) + around.next_to;
        let l = layout(
            natm,
            n,
            nmo,
            r.nocc,
            channels(r.reference),
            vectors(self.block),
            kept,
            ctx.memory_bytes(),
            ctx.cores(),
        )
        .ok_or("planner bug: the Hessian does not fit in memory")?;
        let threshold = ctx.accuracy().integral_threshold();
        let screen = super::grad::DERIV_SCREEN * threshold;
        let t = std::time::Instant::now();
        let o = Orbitals::of(r)?;
        let (d, w, spins) = super::grad::all_densities(r);
        let spins = spins.as_ref().map(|[a, b]| [a, b]);
        let fixed = hess_solvent::at_fixed_density(r, &o, &d)?;
        let (mut hess, s1, mut f1) = one_electron(mol, basis, &o, &d, &w);
        fixed.into_iter().for_each(|s| s.add_to(&mut hess, &mut f1));
        ctx.progress(&format!("  one-electron derivatives {:.2} s", t.elapsed().as_secs_f64()));
        // F_c^(x) = h^x + G_c^x on the occupied columns of every channel.
        let t = std::time::Instant::now();
        let mut add = |x0: usize, g: Vec<Mat<f64>>| {
            let batch = g.len() / f1[0].len();
            for (i, g) in g.iter().enumerate() {
                let c = i / batch;
                f1[x0 + i % batch][c] += o.occupied_columns(c, g);
            }
        };
        if l.atoms == natm {
            // All atoms at once: second derivatives and Fock derivatives in one pass.
            let (h2, g) = eri_hessian_and_fock(basis, &d, spins, o.exchange(), natm, screen);
            hess += h2;
            add(0, g);
        } else {
            hess += eri_hessian(basis, &d, spins, o.exchange(), natm, screen);
            for a0 in (0..natm).step_by(l.atoms) {
                let atoms = a0..(a0 + l.atoms).min(natm);
                add(3 * a0, eri_fock_derivatives(basis, &d, spins, o.exchange(), atoms, screen));
            }
        }
        ctx.progress(&format!(
            "  derivative integrals {:.2} s ({} atoms per pass)",
            t.elapsed().as_secs_f64(),
            l.atoms
        ));
        // Response: J/K of the densities of every channel, coordinates in batches.
        let t = std::time::Instant::now();
        let channels = f1[0].len();
        let batch = (l.densities / channels).max(1);
        let vresp = |us: &[Vec<Mat<f64>>], _| -> Result<Vec<Vec<Mat<f64>>>, String> {
            let ds: Vec<Vec<Option<Mat<f64>>>> = us.iter().map(|u| o.densities(u)).collect();
            let refs: Vec<&Mat<f64>> = ds.iter().flatten().flatten().collect();
            let mut jk = jk_direct_many(eri, &refs, threshold).into_iter();
            let mut next = |d: &Option<Mat<f64>>| {
                d.as_ref().map(|_| jk.next().expect("one J/K per density")).map(|(j, k)| (j, Some(k)))
            };
            let mut v: Vec<_> = ds.iter().map(|d| o.response(d.iter().map(&mut next).collect())).collect();
            drop(ds);
            o.add_response(us, &mut v);
            Ok(v)
        };
        let moments = dipole_derivs::occupied(mol, basis, &o);
        let Response { hessian: response, dipole, builds } = if self.block {
            cphf_block::hessian_response(&o, &f1, &s1, &moments, residual(ctx), batch, Last::Kept, vresp)?
        } else {
            hessian_response(&o, &f1, &s1, &moments, residual(ctx), batch, false, vresp)?
        };
        hess += response;
        ctx.progress(&format!(
            "  response {:.2} s ({builds:.1} J/K builds of {} densities in passes of {})",
            t.elapsed().as_secs_f64(),
            channels * f1.len(),
            channels * batch
        ));
        let dipole = dipole_derivs::total(mol, basis, &d, &dipole);
        Ok(Value::Hessian { energy: r.energy, hessian: hess, dipole, model: r.model })
    }
}

/// The one-electron part of a Hessian, and what the response starts from: per coordinate the
/// overlap derivative of every set and the core Hamiltonian's on the occupied columns of every
/// channel.
#[allow(clippy::type_complexity)]
pub(crate) fn one_electron(
    mol: &crate::input::Molecule,
    basis: &crate::integrals::Basis,
    o: &Orbitals,
    d: &Mat<f64>,
    w: &Mat<f64>,
) -> (Mat<f64>, Vec<Vec<Mat<f64>>>, Vec<Vec<Mat<f64>>>) {
    let hess = super::grad::one_electron_hessian(mol, basis, d, w);
    let (s1, h1) = one_deriv::first(mol, basis);
    let s1 = s1.iter().map(|s| o.overlap(s)).collect();
    let channels = o.channels().len();
    let h1 = h1.iter().map(|h| (0..channels).map(|c| o.occupied_columns(c, h)).collect()).collect();
    (hess, s1, h1)
}

/// The residual the response is solved to: the Hessian's error is quadratic in it.
pub(crate) fn residual(ctx: &RunCtx) -> f64 {
    0.1 * ctx.accuracy().scf_gradient().sqrt()
}

#[cfg(test)]
mod tests {
    use super::layout;

    #[test]
    fn batches_shrink_with_memory_and_vanish_when_nothing_fits() {
        let big = layout(10, 100, 100, 10, 1, 10, 0, 1 << 30, 1).unwrap();
        assert_eq!((big.atoms, big.densities), (10, 30));
        let small = layout(10, 100, 100, 10, 1, 10, 0, 10_000_000, 1).unwrap();
        assert!(small.atoms < 10 && small.densities < 30, "{small:?}");
        assert!(small.memory_bytes <= 10_000_000);
        assert!(layout(10, 100, 100, 10, 1, 10, 0, 100_000, 1).is_none());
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

/// Sizes of the fitted route: n, naux, nmo, nocc (the most of a channel), channels, atoms, cores.
#[derive(Clone, Copy)]
struct FittedSizes {
    n: u64,
    naux: u64,
    nmo: u64,
    nocc: u64,
    channels: u64,
    natm: u64,
    cores: u64,
    /// Of the response, per coordinate (see [`vectors`]).
    vectors: u64,
}

impl FittedSizes {
    /// Pairs of occupied orbitals, of all channels.
    fn np(&self) -> u64 {
        self.channels * self.nocc * (self.nocc + 1) / 2
    }

    /// Bytes of ŵ and û of one atom's coordinates.
    fn w_atom(&self) -> u64 {
        3 * self.naux * (self.np() + 1) * 8
    }
}

/// The largest batches that fit in `memory` next to the fitted integrals (`kept_bytes`), for
/// ŵ kept on disk (`disk`) or made again.
fn fitted_layout(
    z: FittedSizes,
    kept_bytes: u64,
    rows_on_disk: bool,
    memory: u64,
    disk: Option<u64>,
) -> Option<FittedLayout> {
    let FittedSizes { n, naux, nmo, nocc, channels, natm, cores, vectors } = z;
    // (po, oo: of all channels.)
    let (nx, n2, po, oo) = (3 * natm, n * n * 8, channels * nmo * nocc * 8, channels * nocc * nocc * 8);
    // B over (all, occupied) and Z over (occupied, occupied), the metric's factor and derivatives, the per-coordinate
    // vectors of the response, the one-electron derivatives of all coordinates, û of all.
    let resident =
        kept_bytes + naux * (po + oo) + 4 * naux * naux * 8 + vectors * nx * po + 2 * nx * n2 + nx * naux * 8;
    let free = (memory - memory / 10).checked_sub(resident)?;
    // Per core in the derivative pass: R of an auxiliary shell (up to 11 functions, 3
    // directions), the Hessian, the occupied blocks of all atoms.
    let per_core = 33 * n2 + nx * nx * 8 + natm * oo;
    let free = free.checked_sub(cores * per_core)?;
    // Per atom: ŵ and û (twice, with the batch it is paired with), GA on every core and G.
    let per_atom = |copies: u64| copies * z.w_atom() + 3 * (cores + 1) * channels * n * nocc * 8;
    // (A single batch has no other to be paired with.)
    let single = natm * per_atom(1) <= free;
    let atom = per_atom(if single { 1 } else { 2 });
    let atoms = if single { natm } else { (free / atom).min(natm - 1) };
    // Per response of a channel: X, and on every core v, Z and Cᵀ Z.
    let per_density = nocc * 8 * (n + cores * (2 * nmo + n));
    // (Rows of the fitted integrals on disk are read two pieces at a time.)
    let pieces = if rows_on_disk { 2 * crate::integrals::eri_df::PIECE_BYTES as u64 } else { 0 };
    let fixed = cores * (n2 + channels * (n + nmo) * nocc * 8) + pieces;
    let densities = free.checked_sub(fixed)? / per_density;
    let densities = densities.min(nx);
    if atoms == 0 || densities < channels {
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
/// passes over the fitted integrals (open shells: both spins in each, see `jk_df::response_df`).
pub struct HessDfCphf {
    /// `hf.hess.df.block`: all coordinates solved together.
    pub block: bool,
}

impl Edge for HessDfCphf {
    fn id(&self) -> &'static str {
        if self.block { "hf.hess.df.block" } else { "hf.hess.df.cphf" }
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis, Kind::AuxBasis, Kind::Scf, Kind::Eri]
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        // (The solution has the solvent.)
        Some(self.inputs())
    }

    fn output(&self) -> Kind {
        Kind::Hessian
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [
            Shape::Molecule { natm, .. },
            Shape::Basis { nbf, screened_pair_work: w, .. },
            Shape::Basis { nbf: naux, work: aux_work, .. },
            Shape::Scf { nmo, nocc, model, reference, field, .. },
            eri @ Shape::Eri(e),
        ] = inputs
        else {
            return None;
        };
        if model.repulsion != Repulsion::Fitted || e.layout != EriLayout::Df || e.aux != *naux {
            return None;
        }
        let open = *reference != Reference::Restricted;
        let z = FittedSizes {
            n: *nbf as u64,
            naux: *naux as u64,
            nmo: *nmo as u64,
            nocc: *nocc as u64,
            channels: channels(*reference) as u64,
            natm: *natm as u64,
            cores: ctx.cores() as u64,
            vectors: vectors(self.block),
        };
        let disk = ctx.disk_speed().map(|_| ctx.disk_bytes());
        let field = field.as_ref();
        let around = hess_solvent::bytes(field, *natm, ctx.cores(), hess_solvent::MARGIN);
        let l = fitted_layout(z, eri.bytes() + around.next_to, e.disk_values > 0, ctx.memory_bytes(), disk)?;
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
        let count = builds(ctx.accuracy(), self.block, open);
        let mut serial = ints + crate::integrals::SECONDS_PER_FLOP * skeleton + count * build;
        if l.disk {
            let speed = ctx.disk_speed()?;
            let bytes = l.disk_bytes as f64;
            serial += bytes * speed.write_s_per_byte + bytes * (batches - 1.0) / 2.0 * speed.read_s_per_byte;
        }
        let solvent = hess_solvent::time(field, *natm, if open { count / 2.0 } else { count }, ctx.cores());
        let cost = Estimate {
            time_s: crate::par::wall_time(serial, ctx.cores(), 0.58) + solvent,
            memory_bytes: hess_solvent::total(l.memory_bytes, eri.bytes(), &around, field, ctx.memory_bytes())?,
            disk_bytes: l.disk_bytes,
        };
        Some((cost, Shape::Hessian { natm: *natm, model: *model }))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, aux, Value::Scf(r), eri_value @ Value::Eri(Eri::Df(t))] = inputs else { unreachable!() };
        let (mol, basis, aux) = (mol.molecule(), basis.basis(), aux.basis());
        let natm = mol.natm();
        let z = FittedSizes {
            n: basis.nbf as u64,
            naux: aux.nbf as u64,
            nmo: r.mo_coeff.ncols() as u64,
            nocc: r.nocc as u64,
            channels: channels(r.reference) as u64,
            natm: natm as u64,
            cores: ctx.cores() as u64,
            vectors: vectors(self.block),
        };
        let disk = Some(ctx.disk_bytes()).filter(|&d| d > 0);
        let around = hess_solvent::bytes(shape_of(r).as_ref(), natm, ctx.cores(), 1.0);
        #[cfg_attr(not(test), allow(unused_mut))]
        let mut l =
            fitted_layout(z, eri_value.shape().bytes() + around.next_to, t.disk.is_some(), ctx.memory_bytes(), disk)
                .ok_or("planner bug: the fitted Hessian does not fit in memory")?;
        #[cfg(test)]
        if let atoms @ 1.. = TEST_ATOMS_PER_PASS.load(std::sync::atomic::Ordering::Relaxed) {
            l.atoms = atoms;
            l.disk = disk.is_some();
        }
        let threshold = ctx.accuracy().integral_threshold();
        let screen = super::grad::DERIV_SCREEN * threshold;
        let t0 = std::time::Instant::now();
        let o = Orbitals::of(r)?;
        let (d, w, _) = super::grad::all_densities(r);
        let fixed = hess_solvent::at_fixed_density(r, &o, &d)?;
        let (mut hess, s1, mut f1) = one_electron(mol, basis, &o, &d, &w);
        fixed.into_iter().for_each(|s| s.add_to(&mut hess, &mut f1));
        let fit = super::df_derivs::Fitting::new(basis, aux, threshold);
        let cs = o.channels();
        let cmats: Vec<&Mat<f64>> = cs.iter().map(|x| x.0).collect();
        let f = fit.fitted(&cs, true, false, o.exchange());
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
                f1[x0 + k % mb][k / mb] += g;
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
        let batch = (l.densities / cs.len()).max(1);
        let vresp = |us: &[Vec<Mat<f64>>], _| {
            let mut v = super::jk_df::response_df(t, &cs, None, us, o.exchange(), false)?;
            o.add_response(us, &mut v);
            Ok(v)
        };
        let moments = dipole_derivs::occupied(mol, basis, &o);
        let Response { hessian: response, dipole, builds } = if self.block {
            cphf_block::hessian_response(&o, &f1, &s1, &moments, residual(ctx), batch, Last::Kept, vresp)?
        } else {
            hessian_response(&o, &f1, &s1, &moments, residual(ctx), batch, false, vresp)?
        };
        hess += response;
        ctx.progress(&format!(
            "  response {:.2} s ({builds:.1} passes over the fitted integrals for {m} responses in batches of {batch})",
            t0.elapsed().as_secs_f64()
        ));
        let dipole = dipole_derivs::total(mol, basis, &d, &dipole);
        Ok(Value::Hessian { energy: r.energy, hessian: hess, dipole, model: r.model })
    }
}
