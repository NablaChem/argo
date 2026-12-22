//! Basis sets: data files (embedded in the binary), shells placed on atoms, and the transformation
//! from Cartesian to real spherical functions.
//!
//! Every shell is contracted and normalized. A shell may be generally contracted: several
//! contracted functions (coefficient columns) over the same primitives, whose primitive integrals
//! are computed once. Functions are spherical (2l+1 per contraction), or Cartesian (all
//! (l+1)(l+2)/2 components, each normalized like x^l) when the basis name ends in [`CARTESIAN`].

use super::recur::{ncart, nfn};
use crate::input::Molecule;

/// Embedded basis set files (see tools/export_basis.py).
const DATA: &[(&str, &str)] = &[
    ("sto-3g", include_str!("../../data/basis/sto-3g.nw")),
    ("3-21g", include_str!("../../data/basis/3-21g.nw")),
    ("6-31g", include_str!("../../data/basis/6-31g.nw")),
    ("6-31g*", include_str!("../../data/basis/6-31gs.nw")),
    ("6-31g**", include_str!("../../data/basis/6-31gss.nw")),
    ("6-31+g*", include_str!("../../data/basis/6-31+gs.nw")),
    ("6-31++g**", include_str!("../../data/basis/6-31++gss.nw")),
    ("dz", include_str!("../../data/basis/dz.nw")),
    ("cc-pvdz", include_str!("../../data/basis/cc-pvdz.nw")),
    ("cc-pvdz-dk", include_str!("../../data/basis/cc-pvdz-dk.nw")),
    ("cc-pvtz", include_str!("../../data/basis/cc-pvtz.nw")),
    ("cc-pvqz", include_str!("../../data/basis/cc-pvqz.nw")),
    ("aug-cc-pvdz", include_str!("../../data/basis/aug-cc-pvdz.nw")),
    ("def2-svp", include_str!("../../data/basis/def2-svp.nw")),
    ("def2-tzvp", include_str!("../../data/basis/def2-tzvp.nw")),
    ("def2-tzvpp", include_str!("../../data/basis/def2-tzvpp.nw")),
    ("def2-universal-jkfit", include_str!("../../data/basis/def2-universal-jkfit.nw")),
];

const LETTERS: &str = "SPDFGHI";

/// Auxiliary basis for density-fitted J and K, used with every orbital basis.
pub const JKFIT: &str = "def2-universal-jkfit";

/// Other names of basis sets: (alias, name in [`DATA`]).
const ALIASES: &[(&str, &str)] =
    &[("6-31g(d)", "6-31g*"), ("6-31g(d,p)", "6-31g**"), ("6-31+g(d)", "6-31+g*"), ("6-31++g(d,p)", "6-31++g**")];

/// Suffix of a basis name that asks for Cartesian functions (`6-31g*:cart`).
pub const CARTESIAN: &str = ":cart";

/// The auxiliary basis for density fitting with the orbital basis `name`: [`JKFIT`], with
/// Cartesian functions if the orbital basis has them (as PySCF's `cart` and Psi4's `puream`
/// apply to every basis set of a calculation).
pub fn aux_name(name: &str) -> String {
    if name.to_ascii_lowercase().ends_with(CARTESIAN) { format!("{JKFIT}{CARTESIAN}") } else { JKFIT.to_string() }
}

/// Names of the available basis sets.
pub fn names() -> Vec<&'static str> {
    DATA.iter().map(|(n, _)| *n).collect()
}

/// The data file of a basis name (an alias resolved, without the Cartesian suffix), and whether
/// the functions are spherical (pure).
fn lookup(name: &str) -> Result<(&'static str, bool), String> {
    let lower = name.to_ascii_lowercase();
    let (name, pure) = match lower.strip_suffix(CARTESIAN) {
        Some(_) => (&name[..name.len() - CARTESIAN.len()], false),
        None => (name, true),
    };
    if is_file(name) {
        return Ok((read_file(name)?, pure));
    }
    let name = name.to_ascii_lowercase();
    let name = ALIASES.iter().find(|(a, _)| *a == name).map_or(name.as_str(), |(_, n)| *n);
    let text = DATA.iter().find(|(n, _)| *n == name).map(|(_, t)| *t).ok_or_else(|| {
        format!(
            "unknown basis set '{name}'; known: {} (append '{CARTESIAN}' for Cartesian functions)",
            names().join(", ")
        )
    })?;
    Ok((text, pure))
}

/// Extension of a basis set file in argo's format (that of `data/basis/`), named instead of a
/// basis set: `hf/basis.nw`.
pub const FILE_EXTENSION: &str = ".nw";

/// Whether a basis name (without the Cartesian suffix) is a file.
pub fn is_file(name: &str) -> bool {
    name.to_ascii_lowercase().ends_with(FILE_EXTENSION)
}

/// The text of a basis set file, read once per path: every atom and every atomic guess asks again.
fn read_file(path: &str) -> Result<&'static str, String> {
    static FILES: std::sync::Mutex<Vec<(String, &'static str)>> = std::sync::Mutex::new(Vec::new());
    let mut files = FILES.lock().unwrap();
    if let Some((_, text)) = files.iter().find(|(p, _)| p == path) {
        return Ok(text);
    }
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read basis set file {path}: {e}"))?;
    check_file(&text).map_err(|e| format!("basis set file {path}: {e}"))?;
    let text: &'static str = Box::leak(text.into_boxed_str());
    files.push((path.to_string(), text));
    Ok(text)
}

/// A basis set file is lines 'Element L' (L one of S P D F G H I), each followed by lines
/// 'exponent coefficient...'; '#' starts a comment.
fn check_file(text: &str) -> Result<(), String> {
    let mut columns = None;
    for (no, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap().trim();
        if line.is_empty() {
            continue;
        }
        let at = |m: String| format!("line {}: {m}", no + 1);
        let words: Vec<&str> = line.split_whitespace().collect();
        if words[0].starts_with(|c: char| c.is_ascii_alphabetic()) {
            if words.len() != 2 || words[1].len() != 1 || !LETTERS.contains(&words[1].to_ascii_uppercase()) {
                return Err(at(format!("expected 'Element L' (L one of {LETTERS}), got '{line}'")));
            }
            columns = Some(0);
            continue;
        }
        let Some(n) = columns.as_mut() else {
            return Err(at(format!("numbers before the first 'Element L' line: '{line}'")));
        };
        if words.len() < 2 || words.iter().any(|w| w.parse::<f64>().is_err()) {
            return Err(at(format!("expected 'exponent coefficient...', got '{line}'")));
        }
        if *n != 0 && *n != words.len() {
            return Err(at(format!("{} coefficients after {} in the shell before", words.len() - 1, *n - 1)));
        }
        *n = words.len();
    }
    Ok(())
}

/// One contracted shell on one center.
#[derive(Clone, Debug)]
pub struct Shell {
    pub l: usize,
    /// Index of the atom the shell sits on.
    pub atom: usize,
    pub center: [f64; 3],
    pub exps: Vec<f64>,
    /// Number of contracted functions over these primitives.
    pub nctr: usize,
    /// Contraction coefficients, `coefs[c * nprim + i]` for contraction c and primitive i,
    /// including primitive normalization, normalized such that the x^l Cartesian component of
    /// each contraction has unit norm.
    pub coefs: Vec<f64>,
    /// Spherical functions (2l+1 per contraction); otherwise Cartesian ((l+1)(l+2)/2).
    pub pure: bool,
    /// Index of the first function of this shell; contraction c occupies
    /// `start + c ncomp() ..`.
    pub start: usize,
}

impl Shell {
    pub fn nprim(&self) -> usize {
        self.exps.len()
    }

    /// Functions per contraction: 2l+1 spherical or (l+1)(l+2)/2 Cartesian ones.
    pub fn ncomp(&self) -> usize {
        nfn(self.l, self.pure)
    }

    /// All functions of the shell.
    pub fn nfunc(&self) -> usize {
        self.nctr * self.ncomp()
    }

    pub fn coef(&self, c: usize) -> &[f64] {
        &self.coefs[c * self.exps.len()..(c + 1) * self.exps.len()]
    }

    /// Largest coefficient magnitude of primitive i over the contractions.
    pub fn cmax(&self, i: usize) -> f64 {
        (0..self.nctr).map(|c| self.coef(c)[i].abs()).fold(0.0, f64::max)
    }
}

#[derive(Clone, Debug)]
pub struct Basis {
    pub name: String,
    pub shells: Vec<Shell>,
    pub nbf: usize,
}

impl Basis {
    /// Place the named basis set on the atoms of `mol`.
    pub fn new(mol: &Molecule, name: &str) -> Result<Self, String> {
        let (text, pure) = lookup(name)?;
        let name = name.to_string();
        let mut shells = Vec::new();
        let mut nbf = 0;
        for (atom, (symbol, center)) in mol.symbols.iter().zip(&mol.coords_bohr).enumerate() {
            let raw = element_shells(text, symbol);
            if raw.is_empty() {
                return Err(format!("basis set '{name}' has no functions for {symbol}"));
            }
            for (l, exps, columns) in raw {
                // Drop primitives that no contraction uses.
                let used: Vec<usize> = (0..exps.len()).filter(|&i| columns.iter().any(|c| c[i] != 0.0)).collect();
                let exps: Vec<f64> = used.iter().map(|&i| exps[i]).collect();
                let mut coefs = Vec::with_capacity(exps.len() * columns.len());
                for col in &columns {
                    let col: Vec<f64> = used.iter().map(|&i| col[i]).collect();
                    coefs.extend(normalize(l, &exps, &col));
                }
                let nctr = columns.len();
                shells.push(Shell { l, atom, center: *center, exps, nctr, coefs, pure, start: nbf });
                nbf += nctr * nfn(l, pure);
            }
        }
        Ok(Basis { name, shells, nbf })
    }

    /// How far from each atom its integration grid must extend (bohr), from the exponents: to where
    /// the widest function on it or on an atom near it has decayed. The partition of space gives
    /// every atom within a function's range a share of the points there, hence the atoms near it.
    pub fn reach(&self) -> Vec<f64> {
        /// α r² at the end of the grid. 4 leaves grid errors of 1e-7 hartree per atom for exponents
        /// of 0.002 and 0.01, 2.4 leaves 5e-6 (H₄ and LiH, issue #15).
        const DECAY: f64 = 4.0;
        let natm = self.shells.iter().map(|s| s.atom + 1).max().unwrap_or(0);
        let mut own = vec![([0.0; 3], 0.0f64); natm];
        for s in &self.shells {
            let widest = s.exps.iter().copied().fold(f64::INFINITY, f64::min);
            own[s.atom] = (s.center, own[s.atom].1.max((DECAY / widest).sqrt()));
        }
        let near =
            |a: &[f64; 3], b: &[f64; 3], r: f64| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>() < 4.0 * r * r;
        own.iter().map(|(c, r)| own.iter().filter(|(o, q)| near(c, o, *q)).fold(*r, |m, (_, q)| m.max(*q))).collect()
    }

    /// A hand-made basis: per shell (atom, l, exponents, coefficient columns), coefficients
    /// referring to normalized primitives.
    #[cfg(test)]
    #[allow(clippy::type_complexity)]
    pub fn custom(mol: &Molecule, shells: &[(usize, usize, &[f64], &[&[f64]])]) -> Self {
        let mut out = Vec::new();
        let mut nbf = 0;
        for &(atom, l, exps, columns) in shells {
            let coefs = columns.iter().flat_map(|c| normalize(l, exps, c)).collect();
            out.push(Shell {
                l,
                atom,
                center: mol.coords_bohr[atom],
                exps: exps.to_vec(),
                nctr: columns.len(),
                coefs,
                pure: true,
                start: nbf,
            });
            nbf += columns.len() * (2 * l + 1);
        }
        Basis { name: "custom".into(), shells: out, nbf }
    }

    /// Σ over shells of primitives × Cartesian functions.
    pub fn work(&self) -> f64 {
        self.shells.iter().map(|s| (s.nprim() * ncart(s.l)) as f64).sum()
    }

    pub fn lmax(&self) -> usize {
        self.shells.iter().map(|s| s.l).max().unwrap_or(0)
    }

    /// Work measure for two-electron integrals: Σ over shell pairs a ≥ b of primitive pairs times
    /// Cartesian function pairs. ERI cost grows with its square.
    pub fn pair_work(&self) -> f64 {
        let w: Vec<f64> = self.shells.iter().map(|s| (s.nprim() * ncart(s.l)) as f64).collect();
        let mut sum = 0.0;
        for a in 0..w.len() {
            for b in 0..=a {
                sum += w[a] * w[b];
            }
        }
        sum
    }
}

impl Basis {
    /// Like [`Basis::pair_work`], over the primitive pairs whose Gaussian product prefactor
    /// exceeds 10⁻¹⁰: the pairs that survive integral screening.
    pub fn screened_pair_work(&self) -> f64 {
        self.screened_pairs().0
    }

    /// Function pairs (a ≥ b shells) of the shell pairs with a significant primitive pair.
    pub fn screened_pair_functions(&self) -> f64 {
        self.screened_pairs().1
    }

    /// Work measure of exact J in Hermite functions (`coulomb.rs`): Σ over primitive pairs of
    /// (their Hermite functions)^0.6. Fitted to single builds, see
    /// `hf/scf_grid_refined.rs`.
    pub fn hermite_work(&self) -> f64 {
        let mut sum = 0.0;
        for (ia, a) in self.shells.iter().enumerate() {
            for b in &self.shells[..=ia] {
                let r2: f64 = (0..3).map(|k| (a.center[k] - b.center[k]).powi(2)).sum();
                let pairs = (a.exps.iter().enumerate())
                    .flat_map(|(i, &ea)| b.exps.iter().enumerate().map(move |(j, &eb)| (i, j, ea * eb / (ea + eb))))
                    .filter(|&(i, j, mu)| mu * r2 - (a.cmax(i) * b.cmax(j)).ln() <= super::recur::PAIR_CUTOFF)
                    .count();
                sum += pairs as f64 * (super::recur::ncum(a.l + b.l + 1) as f64).powf(0.6);
            }
        }
        sum
    }

    fn screened_pairs(&self) -> (f64, f64) {
        let mut sum = 0.0;
        let mut functions = 0.0;
        for (ia, a) in self.shells.iter().enumerate() {
            for b in &self.shells[..=ia] {
                let r2: f64 = (0..3).map(|k| (a.center[k] - b.center[k]).powi(2)).sum();
                let mut n = 0usize;
                for (i, &ea) in a.exps.iter().enumerate() {
                    for (j, &eb) in b.exps.iter().enumerate() {
                        if ea * eb / (ea + eb) * r2 - (a.cmax(i) * b.cmax(j)).ln() < 23.0 {
                            n += 1;
                        }
                    }
                }
                sum += (n * ncart(a.l) * ncart(b.l)) as f64;
                if n > 0 {
                    functions += (a.nfunc() * b.nfunc()) as f64;
                }
            }
        }
        (sum, functions)
    }
}

/// (l, exponents, coefficient columns) for one element.
fn element_shells(text: &str, symbol: &str) -> Vec<(usize, Vec<f64>, Vec<Vec<f64>>)> {
    let mut out: Vec<(usize, Vec<f64>, Vec<Vec<f64>>)> = Vec::new();
    let mut current = false;
    for line in text.lines() {
        let line = line.split('#').next().unwrap().trim();
        if line.is_empty() {
            continue;
        }
        let words: Vec<&str> = line.split_whitespace().collect();
        if words.len() == 2 && words[0].chars().all(|c| c.is_ascii_alphabetic()) {
            current = words[0].eq_ignore_ascii_case(symbol);
            if current {
                let l = LETTERS.find(&words[1].to_ascii_uppercase()).expect("bad shell letter in basis data");
                out.push((l, Vec::new(), Vec::new()));
            }
            continue;
        }
        if !current {
            continue;
        }
        let nums: Vec<f64> = words.iter().map(|w| w.parse().expect("bad number in basis data")).collect();
        let (_, exps, cols) = out.last_mut().unwrap();
        if cols.is_empty() {
            cols.resize(nums.len() - 1, Vec::new());
        }
        exps.push(nums[0]);
        for (c, v) in cols.iter_mut().zip(&nums[1..]) {
            c.push(*v);
        }
    }
    out
}

/// Double factorial n!!, with (−1)!! = 0!! = 1.
pub fn dfact(n: i64) -> f64 {
    let mut r = 1.0;
    let mut k = n;
    while k > 1 {
        r *= k as f64;
        k -= 2;
    }
    r
}

/// Multiply in primitive normalization (for x^l) and normalize the contraction.
fn normalize(l: usize, exps: &[f64], coefs: &[f64]) -> Vec<f64> {
    let pi = std::f64::consts::PI;
    let df = dfact(2 * l as i64 - 1);
    let mut c: Vec<f64> = exps
        .iter()
        .zip(coefs)
        .map(|(&a, &c)| c * (2.0 * a / pi).powf(0.75) * (4.0 * a).powf(l as f64 / 2.0) / df.sqrt())
        .collect();
    let mut s = 0.0;
    for i in 0..exps.len() {
        for j in 0..exps.len() {
            let p = exps[i] + exps[j];
            s += c[i] * c[j] * df / (2.0 * p).powi(l as i32) * (pi / p).powf(1.5);
        }
    }
    let f = 1.0 / s.sqrt();
    c.iter_mut().for_each(|x| *x *= f);
    c
}

/// Cartesian exponents (lx, ly, lz) of a shell, lx descending, then ly descending.
pub fn cart(l: usize) -> Vec<[usize; 3]> {
    let mut v = Vec::with_capacity(ncart(l));
    for lx in (0..=l).rev() {
        for ly in (0..=l - lx).rev() {
            v.push([lx, ly, l - lx - ly]);
        }
    }
    v
}

fn binom(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    (0..k).fold(1.0, |r, i| r * (n - i) as f64 / (i + 1) as f64)
}

/// One-center overlap of Cartesian components a and b of a shell normalized for x^l.
pub fn cart_overlap(a: [usize; 3], b: [usize; 3], l: usize) -> f64 {
    let mut r = 1.0 / dfact(2 * l as i64 - 1);
    for k in 0..3 {
        let s = a[k] + b[k];
        if s % 2 == 1 {
            return 0.0;
        }
        r *= dfact(s as i64 - 1);
    }
    r
}

/// Rows: real spherical functions m = −l…l (for l = 1: x, y, z); columns: Cartesian components
/// in the order of [`cart`]. Each row has unit norm.
pub fn cart_to_sph(l: usize) -> Vec<Vec<f64>> {
    let comps = cart(l);
    if l == 1 {
        return (0..3).map(|i| (0..3).map(|j| if i == j { 1.0 } else { 0.0 }).collect()).collect();
    }
    let index = |e: [usize; 3]| comps.iter().position(|c| *c == e).unwrap();
    let mut rows = Vec::new();
    for m in -(l as i64)..=(l as i64) {
        let am = m.unsigned_abs() as usize;
        let km = if m < 0 { 1 } else { 0 };
        let mut row = vec![0.0; comps.len()];
        // Real solid harmonics (Helgaker, Jørgensen, Olsen, eq. 6.4.47–6.4.50).
        for t in 0..=(l - am) / 2 {
            for u in 0..=t {
                let mut k = km;
                while k <= am {
                    let sign = if (t + (k - km) / 2) % 2 == 0 { 1.0 } else { -1.0 };
                    let c =
                        sign * 0.25f64.powi(t as i32) * binom(l, t) * binom(l - t, am + t) * binom(t, u) * binom(am, k);
                    row[index([2 * t + am - 2 * u - k, 2 * u + k, l - 2 * t - am])] += c;
                    k += 2;
                }
            }
        }
        let mut norm = 0.0;
        for i in 0..comps.len() {
            for j in 0..comps.len() {
                norm += row[i] * row[j] * cart_overlap(comps[i], comps[j], l);
            }
        }
        row.iter_mut().for_each(|x| *x /= norm.sqrt());
        rows.push(row);
    }
    rows
}
