//! Reference values from other codes, for tests.
//!
//! Each case is a directory `tests/<module>/<case>/` with an argo input `argo.toml` and, per
//! reference code, a self-contained input `run_<code>.py` and its output `<code>.out`: a line
//! `# <Code> <version>`, then one `<property> <value>` line per property. `tools/references.py`
//! writes and runs the inputs; only these text files are kept.
//!
//! Tests load a module's cases with [`load`], compare argo's values through a [`Report`], and
//! [`Report::finish`] writes the comparison to `target/references/<module>.jsonl`, one line per
//! case and property with the value of every code, argo included.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::json;

/// Directory holding the cases of all modules.
pub fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests")
}

/// One reference case.
pub struct Case {
    pub name: String,
    /// Contents of `argo.toml`.
    pub input: String,
    /// Code name → version.
    pub versions: BTreeMap<String, String>,
    /// Property → (code → value).
    pub values: BTreeMap<String, BTreeMap<String, f64>>,
}

impl Case {
    pub fn request(&self) -> crate::input::Request {
        let mut request = crate::input::parse(&self.input).unwrap_or_else(|e| panic!("{}: {e}", self.name));
        // (The points of PySCF's cavities do not turn with the molecule.)
        request.molecule.frame = crate::solvent::orientation::Frame::Fixed;
        request
    }

    /// The value of `property` from `code`.
    pub fn value(&self, property: &str, code: &str) -> f64 {
        self.values[property][code]
    }
}

/// All cases of `module`, sorted by name.
pub fn load(module: &str) -> Vec<Case> {
    let dir = root().join(module);
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|e| e.unwrap().path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    dirs.iter().map(|d| read_case(d)).collect()
}

fn read_case(dir: &Path) -> Case {
    let name = dir.file_name().unwrap().to_string_lossy().into_owned();
    let input = std::fs::read_to_string(dir.join("argo.toml")).unwrap_or_else(|e| panic!("{name}/argo.toml: {e}"));
    let mut case = Case { name, input, versions: BTreeMap::new(), values: BTreeMap::new() };
    let mut outs: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "out"))
        .collect();
    outs.sort();
    for out in outs {
        let code = out.file_stem().unwrap().to_string_lossy().into_owned();
        let (version, values) = parse_output(&std::fs::read_to_string(&out).unwrap())
            .unwrap_or_else(|e| panic!("{}/{code}.out: {e}", case.name));
        case.versions.insert(code.clone(), version);
        for (property, v) in values {
            case.values.entry(property).or_default().insert(code.clone(), v);
        }
    }
    case
}

/// Version and `(property, value)` lines of one output.
pub fn parse_output(text: &str) -> Result<(String, Vec<(String, f64)>), String> {
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let version =
        lines.next().and_then(|l| l.strip_prefix("# ")).ok_or("first line must be '# <code> <version>'")?.to_string();
    let mut values = Vec::new();
    for line in lines {
        let mut words = line.split_whitespace();
        let (Some(p), Some(v), None) = (words.next(), words.next(), words.next()) else {
            return Err(format!("not '<property> <value>': {line}"));
        };
        let v: f64 = v.parse().map_err(|_| format!("not a number: {line}"))?;
        if values.iter().any(|(q, _)| q == p) {
            return Err(format!("{p} given twice"));
        }
        values.push((p.to_string(), v));
    }
    Ok((version, values))
}

/// How closely energies of a functional must agree with those on a grid without an error of its own, per atom: the errors
/// PySCF has with 50, 75 and 99 radial points and 194, 302 and 590 directions, up to a factor of 4.
pub fn functional_tolerance(accuracy: crate::planner::Accuracy) -> f64 {
    use crate::planner::Accuracy::*;
    match accuracy {
        Screening => 2e-4,
        Chemical => 3e-6,
        Spectroscopic => 3e-7,
    }
}

/// The same for the electrons on the grid, of the whole molecule.
pub fn electrons_tolerance(accuracy: crate::planner::Accuracy) -> f64 {
    use crate::planner::Accuracy::*;
    match accuracy {
        Screening => 5e-5,
        Chemical => 1e-5,
        Spectroscopic => 1e-7,
    }
}

/// How much fitted J may change the energy of a functional without exact exchange, per atom.
pub fn fitted_coulomb_tolerance(accuracy: crate::planner::Accuracy) -> f64 {
    if accuracy == crate::planner::Accuracy::Screening { 3e-4 } else { 1e-4 }
}

/// How much K on grids may change such an energy, per atom, times the share of exact exchange (as in
/// `hf/snk_tests.rs`, for all of it).
pub fn exchange_grid_tolerance(accuracy: crate::planner::Accuracy) -> f64 {
    if accuracy == crate::planner::Accuracy::Screening { 1e-4 } else { 4e-5 }
}

/// The same for the elements of gradients (hartree/bohr) as [`functional_tolerance`], the change of the grid counted.
pub fn functional_gradient_tolerance(accuracy: crate::planner::Accuracy) -> f64 {
    use crate::planner::Accuracy::*;
    match accuracy {
        Screening => 1.5e-4,
        Chemical => 2e-5,
        Spectroscopic => 1.5e-6,
    }
}

/// How much fitted J may change an element of such a gradient.
pub fn fitted_coulomb_gradient_tolerance(accuracy: crate::planner::Accuracy) -> f64 {
    if accuracy == crate::planner::Accuracy::Screening { 4e-4 } else { 3e-4 }
}

/// The same with K on grids, times the share of exact exchange (as in `hf/deriv_tests.rs`, for all of it).
pub fn exchange_grid_gradient_tolerance(accuracy: crate::planner::Accuracy) -> f64 {
    if accuracy == crate::planner::Accuracy::Screening { 4e-4 } else { 1e-4 }
}

/// The same for second derivatives: elements of the Hessian (hartree/bohr²) and of the derivatives of the dipole (e),
/// frequencies (cm⁻¹) and infrared intensities (km/mol). Those of dipoles are linear in the residual of the orbitals'
/// response, for which the solvers stop at 0.1 √(that of the SCF).
pub fn functional_hessian_tolerances(accuracy: crate::planner::Accuracy, fitted: bool) -> [f64; 4] {
    use crate::planner::Accuracy::*;
    let of_grid = match accuracy {
        Screening => [1.5e-3, 1e-3, 4.0, 1.0],
        Chemical => [3e-4, 1e-4, 1.5, 0.1],
        Spectroscopic => [4e-5, 1e-5, 0.15, 0.02],
    };
    let of_fit = match accuracy {
        _ if !fitted => [0.0; 4],
        Screening => [2e-3, 1e-3, 4.0, 1.0],
        _ => [1e-3, 5e-4, 4.0, 0.5],
    };
    std::array::from_fn(|k| of_grid[k] + of_fit[k])
}

/// How closely argo (and the reference codes among themselves) must agree, per property. Elements
/// of a gradient or Hessian (`gradient_<x>`, `hessian_<x>_<y>`) share the tolerance of the whole.
pub fn tolerance(property: &str, reference: f64) -> f64 {
    let mut name = property;
    while let Some((head, index)) = name.rsplit_once('_')
        && !index.is_empty()
        && index.bytes().all(|b| b.is_ascii_digit())
    {
        name = head;
    }
    match name {
        "nbf" => 0.0,
        // Of the same points: what is linear in the density follows the residual of the SCF.
        "cavity_area" | "accessible_area" => 1e-9 * reference,
        "cds" => 1e-12,
        "nuclear_flux" | "electronic_flux" => 1e-8 * reference,
        "nuclear_static" | "mixed_static" | "electronic_static" => 1e-7,
        "nuclear_optical" | "mixed_optical" | "electronic_optical" => 1e-7,
        // Integral norms: relative.
        "overlap_norm" | "hcore_norm" | "eri_norm" => 1e-10 * reference.abs(),
        // Quadratic in the density error.
        "energy" | "nuclear_repulsion" => 1e-9,
        "energy_in_solvent" => 2e-9,
        // Linear in the density error.
        "one_electron_energy" | "homo" | "lumo" | "homo_alpha" | "lumo_alpha" | "homo_beta" | "lumo_beta" | "s2" => {
            1e-7
        }
        "gradient" => 1e-7,
        "hessian" => 1e-6,
        // Density fitting is used at chemical accuracy only, where the SCF is converged less
        // tightly: the energy is still exact to second order, its derivatives only to first.
        "energy_df" => 1e-8,
        "gradient_df" => 1e-6,
        "hessian_df" => 1e-5,
        // Linear in the density error.
        "frequency" => 1e-2,
        "ir_intensity" => 1e-2,
        "ir_intensity_df" => 1e-1,
        // (The grids of the references; free atoms converged to 1e-6.)
        "hirshfeld" => 1e-5,
        "potential" | "field_gradient" => 1e-6,
        "polarizability" => 1e-5,
        // Densities are first order in the residual of the SCF.
        "polarizability_df" => 1e-4,
        "hyperpolarizability" => 1e-3,
        "hyperpolarizability_df" => 1e-2,
        // Linear in the residual of the SCF, which a resonance magnifies like the response itself: times the largest
        // element at the wavelength.
        "beta" | "beta_imag" | "tensor" | "tensor_imag" => 1e-5,
        "beta_df" | "beta_imag_df" | "tensor_df" | "tensor_imag_df" => 3e-4,
        // ppm; linear in the residuals of the SCF and of the response.
        "shielding" => 1e-3,
        "shielding_df" => 1e-2,
        // Of unpaired spins: 1e5 ppm per unit of spin density at the nucleus, which is linear in the residual of the SCF.
        "spin_shielding" => 1e-6 * reference.abs().max(1e4),
        "spin_shielding_df" => 2e-5 * reference.abs().max(1e5),
        "raman_activity" => 1e-1,
        "raman_activity_df" => 5e-1,
        "symmetry_number" => 0.0,
        "zero_point_energy" | "internal_energy" | "enthalpy" | "free_energy" => 1e-7,
        "entropy" | "heat_capacity" => 1e-10,
        "frequency_df" => 1e-1,
        // Excited states: energies are quadratic in the residual of the states, but linear in that of the density.
        _ if ["tdhf_", "cis_"].iter().any(|m| name.starts_with(m)) => {
            let fitted = name.ends_with("_df");
            let exact = if name.contains("energy") { 1e-7 } else { 1e-6 };
            if fitted { 10.0 * exact } else { exact }
        }
        "dipole" | "quadrupole" | "mulliken" | "mayer" | "wiberg" => 1e-6,
        _ => panic!("no tolerance for property '{property}'"),
    }
}

/// Collects argo's values for one module, compares them with every reference code, and writes the
/// comparison. Every reference property of every case must be compared.
pub struct Report {
    module: String,
    rows: Vec<serde_json::Value>,
    failures: Vec<String>,
    unchecked: Vec<String>,
    /// The route that makes the values compared now, if the test chose it.
    route: Option<&'static str>,
}

impl Report {
    pub fn new(module: &str, cases: &[Case]) -> Self {
        let unchecked =
            cases.iter().flat_map(|c| c.values.keys().map(move |p| format!("{}/{p}", c.name))).collect::<Vec<_>>();
        Self { module: module.to_string(), rows: Vec::new(), failures: Vec::new(), unchecked, route: None }
    }

    /// The values compared from now on are made by `route`; `None`: by the planner's choice.
    pub fn by(&mut self, route: Option<&'static str>) {
        self.route = route;
    }

    /// Something else that went wrong.
    pub fn fail(&mut self, what: String) {
        self.failures.push(what);
    }

    /// Compare argo's `value` of `property` with every code that computed it.
    pub fn compare(&mut self, case: &Case, property: &str, value: f64) {
        self.compare_scaled(case, property, value, 1.0);
    }

    /// The same with `scale` times the tolerance.
    pub fn compare_scaled(&mut self, case: &Case, property: &str, value: f64, scale: f64) {
        let Some(refs) = case.values.get(property) else {
            self.failures.push(format!("{}: no reference for {property}", case.name));
            return;
        };
        self.unchecked.retain(|u| *u != format!("{}/{property}", case.name));
        let mut row = json!({ "case": case.name, "property": property, "argo": value });
        if let Some(route) = self.route {
            row["route"] = route.into();
        }
        let by = self.route.map(|r| format!(" by {r}")).unwrap_or_default();
        for (code, &r) in refs {
            row[code] = r.into();
            let tol = scale * tolerance(property, r);
            if (value - r).abs() > tol {
                self.failures.push(format!(
                    "{}: {property}{by} = {value:.12} vs {code} {r:.12} (diff {:.1e}, tolerance {tol:.0e})",
                    case.name,
                    value - r
                ));
            }
        }
        self.rows.push(row);
    }

    /// Write `target/references/<module>.jsonl` and fail on any mismatch or unchecked property.
    pub fn finish(self) {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/references");
        std::fs::create_dir_all(&dir).unwrap();
        let text: String = self.rows.iter().map(|r| format!("{r}\n")).collect();
        std::fs::write(dir.join(format!("{}.jsonl", self.module)), text).unwrap();
        assert!(self.unchecked.is_empty(), "reference values never compared: {:?}", self.unchecked);
        assert!(self.failures.is_empty(), "{} mismatches:\n{}", self.failures.len(), self.failures.join("\n"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Modules with reference cases and the codes each is compared with.
    const MODULES: &[(&str, &[&str])] = &[
        ("integrals", &["pyscf", "psi4"]),
        ("hf", &["pyscf", "psi4"]),
        ("scf", &["pyscf"]),
        ("prop", &["pyscf", "psi4"]),
        ("rotation", &["pyscf"]),
        ("nmr", &["pyscf"]),
        ("solvent", &["pyscf"]),
        ("exc_solvent", &["pyscf"]),
    ];

    /// The case directories hold small text files only: an argo input, and per reference code a
    /// script and its output. Nothing else is committed.
    #[test]
    fn reference_cases_are_small_complete_text_files() {
        for (module, codes) in MODULES {
            for entry in std::fs::read_dir(root().join(module)).unwrap() {
                let dir = entry.unwrap().path();
                assert!(dir.is_dir(), "{} is not a case directory", dir.display());
                let mut expected = vec!["argo.toml".to_string()];
                for code in *codes {
                    expected.push(format!("run_{code}.py"));
                    expected.push(format!("{code}.out"));
                }
                let mut found: Vec<String> =
                    std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into()).collect();
                found.sort();
                expected.sort();
                assert_eq!(found, expected, "{}", dir.display());
                for f in &found {
                    let bytes = std::fs::read(dir.join(f)).unwrap();
                    assert!(bytes.len() < 20_000, "{}/{f} is {} bytes", dir.display(), bytes.len());
                    assert!(std::str::from_utf8(&bytes).is_ok(), "{}/{f} is not text", dir.display());
                }
            }
        }
    }

    /// The reference codes agree with each other on every property, within argo's tolerances: the
    /// references are consistent before argo is compared with them.
    #[test]
    fn reference_codes_agree_with_each_other() {
        let mut failures = Vec::new();
        for (module, codes) in MODULES.iter().filter(|(_, codes)| codes.len() > 1) {
            for case in load(module) {
                for (property, refs) in &case.values {
                    // (Psi4 lacks some properties.)
                    if module == &"prop" && refs.len() == 1 {
                        continue;
                    }
                    for code in *codes {
                        assert!(refs.contains_key(*code), "{module}/{}: {code} lacks {property}", case.name);
                    }
                    let (p, q) = (refs["pyscf"], refs["psi4"]);
                    if (p - q).abs() > tolerance(property, p) {
                        failures.push(format!("{module}/{}: {property} pyscf {p} vs psi4 {q}", case.name));
                    }
                }
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    #[test]
    fn outputs_are_parsed_strictly() {
        let (v, values) = parse_output("# PySCF 2.13.1\nenergy -1.5\nnbf 7\n").unwrap();
        assert_eq!(v, "PySCF 2.13.1");
        assert_eq!(values, [("energy".to_string(), -1.5), ("nbf".to_string(), 7.0)]);
        assert!(parse_output("energy -1.5\n").is_err());
        assert!(parse_output("# X 1\nenergy\n").is_err());
        assert!(parse_output("# X 1\nenergy one\n").is_err());
        assert!(parse_output("# X 1\nenergy 1 2\n").is_err());
        assert!(parse_output("# X 1\nenergy 1\nenergy 2\n").is_err());
    }
}
