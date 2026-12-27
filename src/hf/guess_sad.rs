//! `hf.guess.sad`: superposition of atomic densities.
//!
//! For every element, a spherically averaged atomic SCF in the molecule's basis set: electrons
//! fill orbitals by energy, the last partly filled degenerate shell fractionally and evenly. The
//! molecular guess is the block-diagonal sum of the atomic densities, scaled to the molecule's
//! electron count. Much closer to the solution than the core guess, so the SCF needs fewer
//! iterations; the atomic calculations are small. A spherically averaged atom's Fock matrix does
//! not mix angular momenta, so each atomic SCF uses only the shells up to the highest occupied
//! angular momentum (polarization functions stay empty).

use crate::papers::{Paper, used};
use std::collections::HashMap;

use faer::{Mat, Scale};

use super::diis::Diis;
use super::jk_s8::jk_s8;
use super::linalg::{max_abs, sym_from_accumulator};
use super::orthogonalize;
use crate::input::Molecule;
use crate::integrals::{Basis, eri_s8, hcore, overlap};
use crate::planner::{Accuracy, Edge, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

/// Typical SCF iterations of a closed shell from this guess (water to tetraglycine: 9 to 16 at
/// chemical, 12 to 21 at spectroscopic accuracy).
pub(super) fn scf_iterations(accuracy: Accuracy) -> usize {
    match accuracy {
        Accuracy::Spectroscopic => 15,
        Accuracy::Chemical => 12,
        Accuracy::Screening => 10,
    }
}

/// Seconds of the atomic SCFs, and per atom to place its density. Measured on a Ryzen 5 3600.
const SECONDS_SETUP: f64 = 2.0e-3;
const SECONDS_PER_ATOM: f64 = 1.0e-4;

pub struct SadGuess;

impl Edge for SadGuess {
    fn id(&self) -> &'static str {
        "hf.guess.sad"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis, Kind::Orthogonalizer]
    }

    fn output(&self) -> Kind {
        Kind::Density
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [Shape::Molecule { natm, nelec, multiplicity, charges, .. }, _, Shape::Orthogonalizer { nbf, nmo }] =
            inputs
        else {
            return None;
        };
        // The occupied orbitals (of the α electrons) must fit.
        let nalpha = (nelec + *multiplicity as usize - 1) / 2;
        if nalpha > *nmo {
            return None;
        }
        let n = *nbf as f64;
        let cost = Estimate {
            disk_bytes: 0,
            time_s: SECONDS_SETUP + SECONDS_PER_ATOM * *natm as f64,
            memory_bytes: (2.0 * n * n * 8.0) as u64,
        };
        let rank = rank(charges).min(*nbf);
        Some((cost, Shape::Density { nbf: *nbf, nocc: nalpha, rank, scf_iterations: scf_iterations(ctx.accuracy()) }))
    }

    fn run(&self, inputs: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, _] = inputs else { unreachable!() };
        Ok(Value::Mat(sad(mol.molecule(), basis.basis())?))
    }
}

/// Rank of the superposed atomic densities: every orbital of an atom's occupied subshells counts,
/// however few electrons it has (5 for carbon, with 3 pairs).
pub(super) fn rank(charges: &[u32]) -> usize {
    /// Orbitals of the subshells in the order they are filled: 1s 2s 2p 3s 3p 4s 3d 4p …
    const FILLED: [usize; 19] = [1, 1, 3, 1, 3, 1, 5, 3, 1, 5, 3, 1, 7, 5, 3, 1, 7, 5, 3];
    let atom = |z: u32| {
        let mut orbitals = 0;
        for shell in FILLED {
            if 2 * orbitals >= z as usize {
                break;
            }
            orbitals += shell;
        }
        orbitals
    };
    charges.iter().map(|&z| atom(z)).sum()
}

/// The superposed atomic densities of `mol` in `basis`, scaled to its electron count.
pub fn sad(mol: &Molecule, basis: &Basis) -> Result<Mat<f64>, String> {
    used(&[Paper::Almlof1982, Paper::VanLenthe2006]);
    let protons: u32 = mol.charges().iter().sum();
    Ok(superpose(mol, basis, atomic_density)? * Scale(mol.nelec() as f64 / f64::from(protons)))
}

/// The densities of the free neutral atoms of `mol`, a block for each.
pub(super) fn free_atoms(mol: &Molecule, basis: &Basis) -> Result<Mat<f64>, String> {
    superpose(mol, basis, |symbol, name| match crate::input::atomic_number(symbol) {
        // The closed-shell equations let half of an electron repel the other half: harmless in a guess, but a
        // single electron has the lowest orbital of the nucleus alone.
        Some(1) => atomic_density_up_to(symbol, name, 0, false),
        _ => atomic_density(symbol, name),
    })
}

/// The densities that `atomic` gives for the elements, each in the block of its atom.
fn superpose(
    mol: &Molecule,
    basis: &Basis,
    atomic_density: impl Fn(&str, &str) -> Result<Mat<f64>, String>,
) -> Result<Mat<f64>, String> {
    let n = basis.nbf;
    let mut d = Mat::zeros(n, n);
    let mut atomic: HashMap<String, Mat<f64>> = HashMap::new();
    for (atom, symbol) in mol.symbols.iter().enumerate() {
        let key = symbol.to_ascii_lowercase();
        if !atomic.contains_key(&key) {
            atomic.insert(key.clone(), atomic_density(symbol, &mol.basis)?);
        }
        let da = &atomic[&key];
        let start = basis.shells.iter().find(|s| s.atom == atom).map_or(0, |s| s.start);
        for i in 0..da.nrows() {
            for j in 0..da.ncols() {
                d[(start + i, start + j)] = da[(i, j)];
            }
        }
    }
    Ok(d)
}

/// Spherically averaged density of a neutral atom (total density, trace(DS) = Z).
fn atomic_density(symbol: &str, basis_name: &str) -> Result<Mat<f64>, String> {
    let lmax = match crate::input::atomic_number(symbol).unwrap_or(0) {
        0..=20 => 1,
        21..=56 => 2,
        _ => 3,
    };
    atomic_density_up_to(symbol, basis_name, lmax, true)
}

/// The atomic density from the shells up to angular momentum `lmax`, of electrons that repel each other or do not.
pub(super) fn atomic_density_up_to(
    symbol: &str,
    basis_name: &str,
    lmax: usize,
    repulsion: bool,
) -> Result<Mat<f64>, String> {
    let atom = Molecule {
        symbols: vec![symbol.to_string()],
        isotopes: vec![None],
        coords_bohr: vec![[0.0; 3]],
        charge: 0,
        multiplicity: 1,
        basis: basis_name.to_string(),
        reference: crate::input::Reference::Restricted,
        frame: Default::default(),
    };
    let full = Basis::new(&atom, basis_name)?;
    let z = crate::input::atomic_number(symbol).unwrap() as f64;
    // The shells up to lmax, renumbered, and where their functions are in the full basis.
    let (mut shells, mut map) = (Vec::new(), Vec::new());
    for sh in full.shells.iter().filter(|sh| sh.l <= lmax) {
        let size = sh.nfunc();
        let mut sh = sh.clone();
        map.extend(sh.start..sh.start + size);
        sh.start = map.len() - size;
        shells.push(sh);
    }
    let basis = Basis { name: full.name.clone(), shells, nbf: map.len(), papers: full.papers.clone() };
    let n = basis.nbf;
    let (s, h, eri) = (overlap(&basis), hcore(&atom, &basis), eri_s8(&basis));
    let x = crate::integrals::independent(&s);
    let occupy = |e: &[f64], c: &Mat<f64>| {
        let mut d = Mat::zeros(n, n);
        let mut left = z;
        let mut i = 0;
        while left > 1e-12 && i < e.len() {
            let mut g = i + 1;
            while g < e.len() && (e[g] - e[i]).abs() < 1e-4 * (1.0 + e[i].abs()) {
                g += 1;
            }
            let occ = (left / (g - i) as f64).min(2.0);
            for k in i..g {
                for a in 0..n {
                    for b in 0..n {
                        d[(a, b)] += occ * c[(a, k)] * c[(b, k)];
                    }
                }
            }
            left -= occ * (g - i) as f64;
            i = g;
        }
        d
    };
    let (e, c) = orthogonalize::solve(&x, &h);
    let mut d = occupy(&e, &c);
    let mut diis = Diis::new(8);
    for _ in 0..if repulsion { 100 } else { 0 } {
        let (mut jt, mut kt) = (vec![0.0; n * n], vec![0.0; n * n]);
        jk_s8(n, &eri, &d, &mut jt, &mut kt);
        let f = &h + sym_from_accumulator(&jt, n) - sym_from_accumulator(&kt, n) * Scale(0.5);
        let fds = &f * &d * &s;
        let err = x.transpose() * (&fds - fds.transpose()) * &x;
        if max_abs(&err) < 1e-6 {
            break;
        }
        let f = diis.extrapolate(f, err, None);
        let (e, c) = orthogonalize::solve(&x, &f);
        d = occupy(&e, &c);
    }
    let mut out = Mat::zeros(full.nbf, full.nbf);
    for (i, &a) in map.iter().enumerate() {
        for (j, &b) in map.iter().enumerate() {
            out[(a, b)] = d[(i, j)];
        }
    }
    Ok(out)
}
