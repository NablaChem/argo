//! Basis sets: data files (embedded in the binary), shells placed on atoms, and the transformation
//! from Cartesian to real spherical functions.
//!
//! Every shell is contracted and normalized. A shell may be generally contracted: several
//! contracted functions (coefficient columns) over the same primitives, whose primitive integrals
//! are computed once. Functions are spherical (2l+1 per contraction), or Cartesian (all
//! (l+1)(l+2)/2 components, each normalized like x^l) when the basis name ends in [`CARTESIAN`].

use super::recur::{ncart, nfn};
use crate::input::Molecule;
use crate::papers::{self, Paper};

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

/// The one name of a basis set argo has, whatever its case or alias, with [`CARTESIAN`] where that changes its functions.
pub fn canonical_name(name: &str) -> Option<String> {
    let (text, pure) = lookup(name).ok()?;
    let name = DATA.iter().find(|(_, t)| std::ptr::eq(*t, text))?.0;
    let beyond_p = |l: &str| ["D", "F", "G", "H", "I"].contains(&l.split_whitespace().nth(1).unwrap_or(""));
    let cartesian = !pure && text.lines().any(beyond_p);
    Some(format!("{name}{}", if cartesian { CARTESIAN } else { "" }))
}

/// Whether there is a basis set of this name, or a valid file.
pub fn check_name(name: &str) -> Result<(), String> {
    lookup(name).map(|_| ())
}

/// Extension of a basis set file in argo's format (that of `data/basis/`), named instead of a
/// basis set.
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

    /// Whether two shells differ in nothing but their place.
    fn same(&self, o: &Shell) -> bool {
        (self.l, self.pure, self.nctr) == (o.l, o.pure, o.nctr) && self.exps == o.exps && self.coefs == o.coefs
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
    /// The papers its functions on these atoms come from.
    pub papers: Vec<Paper>,
}

/// The functions of a basis set as a planner's shape has them: cheap to copy, and by name in what is printed.
#[derive(Clone)]
pub struct Functions(std::sync::Arc<Basis>);

impl From<Basis> for Functions {
    fn from(basis: Basis) -> Functions {
        Functions(basis.into())
    }
}

impl std::ops::Deref for Functions {
    type Target = Basis;

    fn deref(&self) -> &Basis {
        &self.0
    }
}

impl std::fmt::Debug for Functions {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}", self.0.name)
    }
}

impl PartialEq for Functions {
    fn eq(&self, other: &Functions) -> bool {
        let alike = |(a, b): (&Shell, &Shell)| a.center == b.center && a.same(b);
        std::sync::Arc::ptr_eq(&self.0, &other.0)
            || self.shells.len() == other.shells.len() && self.shells.iter().zip(&other.shells).all(alike)
    }
}

impl Basis {
    /// The same functions with the atoms at `coords` (bohr).
    pub fn moved(&self, coords: &[[f64; 3]]) -> Basis {
        let mut b = self.clone();
        b.shells.iter_mut().for_each(|s| s.center = coords[s.atom]);
        b
    }

    /// Place the named basis set on the atoms of `mol`.
    pub fn new(mol: &Molecule, name: &str) -> Result<Self, String> {
        let (text, pure) = lookup(name)?;
        let name = name.to_string();
        let mut elements: Vec<(&str, Vec<Shell>)> = Vec::new();
        let mut shells = Vec::new();
        let mut nbf = 0;
        for (atom, (symbol, center)) in mol.symbols.iter().zip(&mol.coords_bohr).enumerate() {
            let known = elements.iter().position(|(s, _)| s == symbol).unwrap_or_else(|| {
                elements.push((symbol, atom_shells(text, symbol, pure)));
                elements.len() - 1
            });
            if elements[known].1.is_empty() {
                return Err(format!("basis set '{name}' has no functions for {symbol}"));
            }
            for shell in &elements[known].1 {
                shells.push(Shell { atom, center: *center, start: nbf, ..shell.clone() });
                nbf += shell.nfunc();
            }
        }
        let papers = elements.iter().flat_map(|(symbol, _)| cited(text, symbol)).collect();
        Ok(Basis { name, shells, nbf, papers })
    }

    /// Smallest exponent on each atom (infinite without functions).
    pub fn widest(&self) -> Vec<f64> {
        let mut widest = vec![f64::INFINITY; self.shells.iter().map(|s| s.atom + 1).max().unwrap_or(0)];
        for s in &self.shells {
            widest[s.atom] = s.exps.iter().copied().fold(widest[s.atom], f64::min);
        }
        widest
    }

    /// How far from each atom its integration grid must extend (bohr), from the exponents: to where
    /// the widest function on it or on an atom near it has decayed. The partition of space gives
    /// every atom within a function's range a share of the points there, hence the atoms near it.
    pub fn reach(&self) -> Vec<f64> {
        /// α r² at the end of the grid. 4 leaves grid errors of 1e-7 hartree per atom for exponents
        /// of 0.002 and 0.01, 2.4 leaves 5e-6 (H₄ and LiH, issue #15).
        const DECAY: f64 = 4.0;
        let mut own: Vec<([f64; 3], f64)> = self.widest().iter().map(|e| ([0.0; 3], (DECAY / e).sqrt())).collect();
        for s in &self.shells {
            own[s.atom].0 = s.center;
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
        Basis { name: "custom".into(), shells: out, nbf, papers: Vec::new() }
    }

    /// Uncontracted functions: per shell (atom, l, exponent).
    pub fn primitives(mol: &Molecule, shells: &[(usize, usize, f64)]) -> Self {
        let mut nbf = 0;
        let mut shell = |&(atom, l, exponent): &(usize, usize, f64)| {
            let (exps, start) = (vec![exponent], nbf);
            nbf += 2 * l + 1;
            let coefs = normalize(l, &exps, &[1.0]);
            Shell { l, atom, center: mol.coords_bohr[atom], exps, nctr: 1, coefs, pure: true, start }
        };
        let shells = shells.iter().map(&mut shell).collect();
        Basis { name: "primitives".into(), shells, nbf, papers: Vec::new() }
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
        let squares: f64 = self.shells.iter().map(|s| ((s.nprim() * ncart(s.l)) as f64).powi(2)).sum();
        0.5 * (self.work().powi(2) + squares)
    }

    /// Sums over the significant primitive pairs, for the cost estimates of the planner. They depend
    /// only on the two elements and the distance of the atoms, so they are tabulated once per pair of
    /// elements: planning must take no noticeable time (issue #28).
    pub fn pair_sums(&self) -> PairSums {
        let natm = self.shells.iter().map(|s| s.atom + 1).max().unwrap_or(0);
        let mut on: Vec<Vec<&Shell>> = vec![Vec::new(); natm];
        self.shells.iter().for_each(|s| on[s.atom].push(s));
        // Atoms with the same functions.
        let mut kinds: Vec<&[&Shell]> = Vec::new();
        let mut atoms: Vec<(usize, [f64; 3])> = Vec::new();
        for shells in on.iter().filter(|s| !s.is_empty()) {
            let same = |k: &&[&Shell]| k.len() == shells.len() && k.iter().zip(shells).all(|(a, b)| a.same(b));
            let kind = kinds.iter().position(same).unwrap_or_else(|| {
                kinds.push(shells);
                kinds.len() - 1
            });
            atoms.push((kind, shells[0].center));
        }
        let tables: Vec<Vec<PairTable>> =
            (0..kinds.len()).map(|a| (0..=a).map(|b| PairTable::new(kinds[a], kinds[b])).collect()).collect();
        let mut sum = [0.0; 3];
        let mut add = |t: [f64; 3]| (0..3).for_each(|k| sum[k] += t[k]);
        for (i, (a, x)) in atoms.iter().enumerate() {
            for (b, y) in &atoms[..i] {
                let r2 = (0..3).map(|k| (x[k] - y[k]).powi(2)).sum();
                add(tables[*a.max(b)][*a.min(b)].at(r2));
            }
        }
        for (k, shells) in kinds.iter().enumerate() {
            let count = atoms.iter().filter(|a| a.0 == k).count() as f64;
            for (i, a) in shells.iter().enumerate() {
                for b in &shells[..=i] {
                    add(PairTable::new(&[a], &[b]).at(0.0).map(|t| t * count));
                }
            }
        }
        PairSums { work: sum[0], functions: sum[1], hermite: sum[2] }
    }

    /// [`PairSums::work`].
    pub fn screened_pair_work(&self) -> f64 {
        self.pair_sums().work
    }

    /// [`PairSums::functions`].
    pub fn screened_pair_functions(&self) -> f64 {
        self.pair_sums().functions
    }

    /// [`PairSums::hermite`].
    pub fn hermite_work(&self) -> f64 {
        self.pair_sums().hermite
    }
}

/// Sums over shell pairs a ≥ b, see [`Basis::pair_sums`].
#[derive(Clone, Copy, Debug)]
pub struct PairSums {
    /// Like [`Basis::pair_work`], over the primitive pairs whose Gaussian product prefactor
    /// exceeds 10⁻¹⁰: the pairs that survive integral screening.
    pub work: f64,
    /// Function pairs of the shell pairs with such a primitive pair.
    pub functions: f64,
    /// Work measure of exact J in Hermite functions (`coulomb.rs`): Σ over the primitive pairs it
    /// keeps of (their Hermite functions)^0.6. Fitted to single builds, see
    /// `hf/scf_grid_refined.rs`.
    pub hermite: f64,
}

/// The terms of [`PairSums`] of the shells of two atoms, as steps in their squared distance.
struct PairTable {
    /// (r², work, functions, Hermite work): ascending in r², the sums of all terms that end at this r² or
    /// beyond it.
    steps: Vec<(f64, [f64; 3])>,
}

impl PairTable {
    fn new(a: &[&Shell], b: &[&Shell]) -> PairTable {
        /// −ln of the smallest significant prefactor.
        const SIGNIFICANT: f64 = 23.0;
        let largest = |s: &Shell| (0..s.nprim()).map(|i| s.cmax(i).ln()).collect::<Vec<f64>>();
        let b: Vec<(&Shell, Vec<f64>)> = b.iter().map(|s| (*s, largest(s))).collect();
        let mut steps = Vec::new();
        for a in a {
            let la = largest(a);
            for (b, lb) in &b {
                let work = (ncart(a.l) * ncart(b.l)) as f64;
                let hermite = (super::recur::ncum(a.l + b.l + 1) as f64).powf(0.6);
                let mut last = f64::NEG_INFINITY;
                for (ea, ca) in a.exps.iter().zip(&la) {
                    for (eb, cb) in b.exps.iter().zip(lb) {
                        // The pair counts up to the distance where μ r² − ln c reaches the cutoff.
                        let (mu, ln) = (ea * eb / (ea + eb), ca + cb);
                        let end = (SIGNIFICANT + ln) / mu;
                        last = last.max(end);
                        steps.push((end, [work, 0.0, 0.0]));
                        steps.push(((super::recur::PAIR_CUTOFF + ln) / mu, [0.0, 0.0, hermite]));
                    }
                }
                steps.push((last, [0.0, (a.nfunc() * b.nfunc()) as f64, 0.0]));
            }
        }
        steps.sort_unstable_by(|x, y| x.0.total_cmp(&y.0));
        let mut sum = [0.0; 3];
        for (_, terms) in steps.iter_mut().rev() {
            (0..3).for_each(|k| sum[k] += terms[k]);
            *terms = sum;
        }
        PairTable { steps }
    }

    /// The sums at the squared distance `r2`.
    fn at(&self, r2: f64) -> [f64; 3] {
        self.steps.get(self.steps.partition_point(|s| s.0 <= r2)).map_or([0.0; 3], |s| s.1)
    }
}

/// The papers of an element's functions, from the lines `# cite <DOI>: <elements>` of a basis set file.
fn cited(text: &str, symbol: &str) -> Vec<Paper> {
    let lines = text.lines().filter_map(|l| l.strip_prefix("# cite ")?.rsplit_once(':'));
    lines
        .filter(|(_, elements)| elements.split_whitespace().any(|e| e.eq_ignore_ascii_case(symbol)))
        .filter_map(|(doi, _)| papers::of_doi(doi))
        .collect()
}

/// The normalized shells of one element, not yet placed on an atom.
fn atom_shells(text: &str, symbol: &str, pure: bool) -> Vec<Shell> {
    let place = |(l, exps, columns): (usize, Vec<f64>, Vec<Vec<f64>>)| {
        // Drop primitives that no contraction uses.
        let used: Vec<usize> = (0..exps.len()).filter(|&i| columns.iter().any(|c| c[i] != 0.0)).collect();
        let exps: Vec<f64> = used.iter().map(|&i| exps[i]).collect();
        let mut coefs = Vec::with_capacity(exps.len() * columns.len());
        for col in &columns {
            let col: Vec<f64> = used.iter().map(|&i| col[i]).collect();
            coefs.extend(normalize(l, &exps, &col));
        }
        Shell { l, atom: 0, center: [0.0; 3], exps, nctr: columns.len(), coefs, pure, start: 0 }
    };
    element_shells(text, symbol).into_iter().map(place).collect()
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Every element of every basis set has its papers, but for the few whose functions were published with a
    /// program only, and every paper named is known.
    #[test]
    fn every_basis_set_names_its_papers() {
        let mut failures = Vec::new();
        for (name, text) in DATA {
            for line in text.lines().filter_map(|l| l.strip_prefix("# cite ")) {
                let doi = line.rsplit_once(':').unwrap().0;
                if papers::of_doi(doi).is_none() {
                    failures.push(format!("{name}: {doi} is not in papers.rs"));
                }
            }
            let shells = text.lines().filter(|l| l.starts_with(|c: char| c.is_ascii_alphabetic()));
            let mut elements: Vec<&str> = shells.map(|l| l.split_whitespace().next().unwrap()).collect();
            elements.dedup();
            for e in elements {
                let program_only = name.starts_with("6-31") && ["He", "Ne"].contains(&e);
                if cited(text, e).is_empty() && !program_only {
                    failures.push(format!("{name}: no paper for {e}"));
                }
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}
