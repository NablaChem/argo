//! `prop.nmr.shieldings`: NMR shieldings of all nuclei over London orbitals, and the signals they give.
//!
//! σ_kl = ∂²E/∂B_k∂m_l of the field B and the moment m of a nucleus follows from the density and its change with the field
//! (`hf/excited/magnetic_response.rs`): the energy depends on m through the Hamiltonian alone, so its derivative with
//! respect to m is an expectation value (Ditchfield, Mol. Phys. 27, 789 (1974)). No response to any nucleus is needed. σ does
//! not depend on the origin.
//!
//! In an open shell the field also aligns the spins of the unpaired electrons, which shift the signals much further. By the
//! law of Curie, with the g factor of the free electron and the density ρ of the unpaired spins (normalized to 2S),
//!
//!   σ_kl = −α² g² (S+1) / (24 kT) · (8π/3 ρ(N) δ_kl + ∫ ρ (3 r_k r_l − r² δ_kl) / r⁵).
//!
//! Both follow from the second derivatives of the potential of ρ at the nucleus: their trace is −4π ρ(N).
//!
//! A signal's area is proportional to the number of its nuclei: absorption between spin states does not depend on the
//! electrons. So intensities follow from which nuclei have the same shielding.

use faer::Mat;

use super::Property;
use super::potentials::{PLACE, SECONDS_PER_PAIR};
use crate::input::{ANGSTROM_PER_BOHR, Molecule, atomic_number};
use crate::integrals::coulomb::{Coulomb, SECONDS_PER_POINT};
use crate::integrals::shielding::{self, SECONDS_PER_DENSITY, SECONDS_PER_NUCLEUS};
use crate::integrals::{Basis, canonical_name};
use crate::planner::{Edge, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

/// α² in ppm (CODATA 2018).
const PPM: f64 = 1e6 / (137.035999084 * 137.035999084);

/// The error a shielding (over α²) may have from what screening leaves out, over the integral threshold.
const SCREEN: f64 = 100.0;

/// g factor of the free electron (CODATA 2018).
const G: f64 = 2.00231930436256;

/// Boltzmann's constant in hartree/K (CODATA 2018).
const BOLTZMANN: f64 = 3.1668115634556e-6;

/// Lines of basis set, element, compound, shielding (ppm), without solvents; see tools/nmr_references.py.
const TABLE: &str = include_str!("../../data/nmr-references.txt");

/// The same with the solvent before the shielding.
const TABLE_IN_SOLVENTS: &str = include_str!("../../data/nmr-references-in-solvents.txt");

/// A compound that shifts are counted from, for one of its elements.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reference {
    pub element: &'static str,
    pub compound: &'static str,
    /// The solvent it is in, or `vacuum`.
    pub medium: &'static str,
    /// ppm.
    pub shielding: f64,
}

/// What shifts are counted from, and the temperature of the unpaired electrons.
#[derive(Clone, Debug, PartialEq)]
pub struct Standards {
    /// Shieldings (ppm) by element, of the user.
    pub given: Vec<(String, f64)>,
    /// Those argo has for the basis set.
    pub table: Vec<Reference>,
    /// K.
    pub temperature: f64,
}

impl Default for Standards {
    fn default() -> Standards {
        Standards { given: Vec::new(), table: Vec::new(), temperature: 298.15 }
    }
}

impl Standards {
    /// With what argo has for the basis set `basis`, each compound alone in vacuum or `in_solvents`, always in the same one
    /// whatever the molecule is in; nothing for a basis set from a file.
    pub fn with_table(&self, basis: &str, in_solvents: bool) -> Standards {
        let basis = canonical_name(basis);
        let line = |l: &'static str| {
            let w: Vec<&'static str> = l.split_whitespace().collect();
            let mine = !l.starts_with('#') && w.first().copied() == basis.as_deref();
            mine.then(|| Reference {
                element: w[1],
                compound: w[2],
                medium: if in_solvents { w[3] } else { "vacuum" },
                shielding: w[w.len() - 1].parse().expect("a shielding"),
            })
        };
        let table = if in_solvents { TABLE_IN_SOLVENTS } else { TABLE };
        Standards { table: table.lines().filter_map(line).collect(), ..self.clone() }
    }

    /// Shielding of the reference of an element, and what it is of (none: one of the user).
    fn reference(&self, symbol: &str) -> Option<(f64, Option<Reference>)> {
        let given = self.given.iter().find(|s| s.0.eq_ignore_ascii_case(symbol)).map(|s| (s.1, None));
        let known = || self.table.iter().find(|s| s.element.eq_ignore_ascii_case(symbol));
        given.or_else(|| known().map(|x| (x.shielding, Some(*x))))
    }

    pub fn of(&self, symbol: &str) -> Option<f64> {
        self.reference(symbol).map(|r| r.0)
    }
}

/// Nuclei whose signals coincide.
#[derive(Clone, Debug, PartialEq)]
pub struct Signal {
    pub element: String,
    pub atoms: Vec<usize>,
    /// ppm, their average.
    pub shielding: f64,
    /// ppm, if there is a reference for the element.
    pub shift: Option<f64>,
    /// What the shift is counted from: a compound, or `given`.
    pub reference: Option<&'static str>,
    /// The solvent that compound is in, or `vacuum`.
    pub medium: Option<&'static str>,
}

#[derive(Clone, Debug)]
pub struct Shieldings {
    /// Per atom (ppm): rows field, columns moment.
    pub tensors: Vec<[[f64; 3]; 3]>,
    /// The part of the unpaired electrons in them, and its temperature (K); of open shells.
    pub spin: Option<(Vec<[[f64; 3]; 3]>, f64)>,
    /// By element in the order of the molecule, then by shielding.
    pub signals: Vec<Signal>,
}

fn isotropic(t: &[[f64; 3]; 3]) -> f64 {
    (t[0][0] + t[1][1] + t[2][2]) / 3.0
}

impl Shieldings {
    pub fn isotropic(&self) -> Vec<f64> {
        self.tensors.iter().map(isotropic).collect()
    }
}

/// Atoms closer than this times the sum of their covalent radii are bonded.
const BONDED: f64 = 1.3;

/// Shieldings (ppm) of an element that differ by less make one signal, up to the grids and the geometry.
fn same(symbol: &str) -> f64 {
    if atomic_number(symbol) == Some(1) { 0.02 } else { 0.2 }
}

/// The same for nuclei whose places differ in nothing, so that only grids make their shieldings differ. The points on the
/// surface of a solvent do so by up to 0.005 ppm for hydrogen, 0.03 for carbon, fluorine and phosphorus and 0.4 for oxygen
/// in nitrate, at the accuracy `screening`, and a fifth of that at the others.
fn same_for_equivalent(symbol: &str) -> f64 {
    if atomic_number(symbol) == Some(1) { 0.05 } else { 1.0 }
}

/// Distances (Å) of two nuclei to all others that differ by less are the same.
const SAME_DISTANCE: f64 = 1e-3;

/// What the shielding of the nuclei `g` depends on: the distances of all atoms from their centre (bohr) with their
/// elements, sorted. (In mirror images they are the same, as shieldings are.)
fn surroundings(mol: &Molecule, g: &[usize]) -> Vec<(u32, f64)> {
    let x = &mol.coords_bohr;
    let centre: [f64; 3] = std::array::from_fn(|k| g.iter().map(|&a| x[a][k]).sum::<f64>() / g.len() as f64);
    let distance = |x: &[f64; 3]| (0..3).map(|k| (x[k] - centre[k]).powi(2)).sum::<f64>().sqrt();
    let mut out: Vec<(u32, f64)> = mol.charges().into_iter().zip(x.iter().map(distance)).collect();
    out.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
    out
}

/// The hydrogen atoms of every CH₃, SiH₃ and NH₃⁺ group: they turn too fast to be told from each other.
fn rotors(mol: &Molecule) -> Vec<Vec<usize>> {
    let (z, x) = (mol.charges(), &mol.coords_bohr);
    let bonded = |a: usize, b: usize| {
        let r2: f64 = (0..3).map(|k| (x[a][k] - x[b][k]).powi(2)).sum();
        a != b && r2.sqrt() < BONDED * crate::opt::coords::bond_length(z[a], z[b])
    };
    let neighbours: Vec<Vec<usize>> = (0..z.len()).map(|a| (0..z.len()).filter(|&b| bonded(a, b)).collect()).collect();
    (0..z.len())
        .filter(|&a| [6, 7, 14].contains(&z[a]) && neighbours[a].len() == 4)
        .map(|a| neighbours[a].iter().copied().filter(|&b| z[b] == 1 && neighbours[b].len() == 1).collect())
        .filter(|h: &Vec<usize>| h.len() == 3)
        .collect()
}

/// The part of the unpaired electrons in the shieldings (ppm), from their density `d`.
fn spin_part(mol: &Molecule, basis: &Basis, d: &Mat<f64>, temperature: f64, threshold: f64) -> Vec<[[f64; 3]; 3]> {
    let s = f64::from(mol.multiplicity - 1) / 2.0;
    let factor = PPM * G * G * (s + 1.0) / (24.0 * BOLTZMANN * temperature);
    let second = Coulomb::new(basis).at_points::<6>(d, &mol.coords_bohr, threshold / factor.max(1.0));
    let of = |m: &[f64; 6]| {
        // Contact 8π/3 ρ = −⅔ trace, and the second derivatives without their trace.
        let trace = m[0] + m[3] + m[5];
        std::array::from_fn(|k| std::array::from_fn(|l| -factor * (m[PLACE[k][l]] - if k == l { trace } else { 0.0 })))
    };
    second.iter().map(of).collect()
}

/// The signals of nuclei with the shieldings `s`, of which the unpaired electrons make `spin`.
fn signals(mol: &Molecule, s: &[f64], spin: &[f64], standards: &Standards) -> Vec<Signal> {
    let mut groups = rotors(mol);
    let turning: Vec<usize> = groups.concat();
    groups.extend((0..s.len()).filter(|a| !turning.contains(a)).map(|a| vec![a]));
    let average = |g: &[usize]| g.iter().map(|&a| s[a]).sum::<f64>() / g.len() as f64;
    // (Isotopes are different nuclei.)
    let nuclide = |a: usize| (mol.symbols[a].clone(), mol.isotopes[a]);
    let mut kinds: Vec<_> = (0..s.len()).map(nuclide).collect();
    let mut seen = Vec::new();
    kinds.retain(|k| !seen.contains(k) && (seen.push(k.clone()), true).1);
    let mut out: Vec<Signal> = Vec::new();
    for kind in &kinds {
        let mut mine: Vec<(f64, &Vec<usize>)> =
            groups.iter().filter(|g| nuclide(g[0]) == *kind).map(|g| (average(g), g)).collect();
        mine.sort_by(|a, b| a.0.total_cmp(&b.0));
        // (The part of the spins is as exact as their density: relative to its size.)
        let near = |a: usize, b: usize, tolerance: f64| {
            mine[b].0 - mine[a].0 < tolerance + spin.get(mine[a].1[0]).map_or(0.0, |s| 1e-3 * s.abs())
        };
        let places: Vec<_> = mine.iter().map(|g| surroundings(mol, g.1)).collect();
        let equivalent = |a: usize, b: usize| {
            let same =
                |x: &(u32, f64), y: &(u32, f64)| x.0 == y.0 && (x.1 - y.1).abs() < SAME_DISTANCE / ANGSTROM_PER_BOHR;
            mine[a].1.len() == mine[b].1.len() && places[a].iter().zip(&places[b]).all(|(x, y)| same(x, y))
        };
        let start = out.len();
        // Per group the first one of its signal.
        let mut first: Vec<usize> = (0..mine.len()).collect();
        for b in 1..mine.len() {
            let with = |a: usize| {
                let next = a + 1 == b && near(a, b, same(&kind.0));
                next || (near(a, b, same_for_equivalent(&kind.0)) && equivalent(a, b))
            };
            for a in (0..b).filter(|&a| with(a)) {
                let (x, y) = (first[a].min(first[b]), first[a].max(first[b]));
                first.iter_mut().filter(|f| **f == y).for_each(|f| *f = x);
            }
        }
        for of in (0..mine.len()).filter(|&g| first[g] == g) {
            let some = mine.iter().zip(&first).filter(|(_, f)| **f == of).map(|(g, _)| g);
            let mut atoms: Vec<usize> = some.flat_map(|g| g.1.iter().copied()).collect();
            atoms.sort_unstable();
            let shielding = average(&atoms);
            let reference = standards.reference(&kind.0);
            let shift = reference.map(|(r, _)| (r - shielding) / (1.0 - 1e-6 * r));
            let known = reference.and_then(|r| r.1);
            let reference = reference.map(|_| known.map_or("given", |r| r.compound));
            let medium = known.map(|r| r.medium);
            out.push(Signal { element: kind.0.clone(), atoms, shielding, shift, reference, medium });
        }
        out[start..].sort_by(|a, b| a.shielding.total_cmp(&b.shielding));
    }
    out
}

/// `prop.nmr.shieldings`.
pub struct Nmr;

impl Edge for Nmr {
    fn id(&self) -> &'static str {
        "prop.nmr.shieldings"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::NmrStandards, Kind::Molecule, Kind::Basis, Kind::Scf, Kind::MagneticField, Kind::MagneticResponse]
    }

    fn output(&self) -> Kind {
        Kind::NmrShieldings
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [
            _,
            Shape::Molecule { natm, multiplicity, .. },
            Shape::Basis { nbf, screened_pair_work: w, .. },
            _,
            Shape::MagneticField { model: a, .. },
            Shape::MagneticResponse { model: b, .. },
        ] = inputs
        else {
            return None;
        };
        if a != b {
            return None;
        }
        let mut cost = super::dense(*nbf, 12, ctx.cores());
        let mut serial = w * (SECONDS_PER_DENSITY + SECONDS_PER_NUCLEUS * *natm as f64);
        if *multiplicity > 1 {
            cost.time_s += SECONDS_PER_PAIR * w;
            serial += 6.0 * SECONDS_PER_POINT * *natm as f64 * w;
        }
        cost.time_s += crate::par::wall_time(serial, ctx.cores(), 0.9);
        cost.memory_bytes += (ctx.cores() * (72 * natm + 1_000_000)) as u64;
        Some((cost, super::shape(9 * natm, *a)))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [
            Value::NmrStandards(standards),
            mol,
            basis,
            Value::Scf(r),
            Value::MagneticField(field),
            Value::MagneticResponse(response),
        ] = inputs
        else {
            unreachable!()
        };
        let mol = mol.molecule();
        if mol.multiplicity > 1 {
            crate::output::events::warning(
                "NMR shieldings of an open shell: the part of the unpaired spins follows the law of Curie with the g factor of the \
                 free electron; Hartree-Fock spin densities at nuclei are rough, those of ROHF lack spin polarization",
            );
        }
        let x: [Mat<f64>; 3] = response.densities(r, field);
        let threshold = SCREEN * ctx.accuracy().integral_threshold();
        let mut tensors =
            shielding::shieldings(basis.basis(), field.origin, &r.density(), &x, &mol.coords_bohr, threshold);
        tensors.as_flattened_mut().as_flattened_mut().iter_mut().for_each(|s| *s *= PPM);
        let spin = (mol.multiplicity > 1).then(|| {
            let t = standards.temperature;
            (spin_part(mol, basis.basis(), &r.spin_density(), t, threshold), t)
        });
        for (t, s) in tensors.iter_mut().zip(spin.iter().flat_map(|s| &s.0)) {
            t.as_flattened_mut().iter_mut().zip(s.as_flattened()).for_each(|(t, s)| *t += s);
        }
        let total: Vec<f64> = tensors.iter().map(isotropic).collect();
        let of_spin: Vec<f64> = spin.iter().flat_map(|s| &s.0).map(isotropic).collect();
        let shieldings = Shieldings { signals: signals(mol, &total, &of_spin, standards), tensors, spin };
        Ok(Value::Property(Property::Shieldings(shieldings), r.model))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hf::Route;
    use crate::input::{Request, parse};
    use crate::planner::{Accuracy, Model};
    use crate::reference::{self, Report};

    fn of(route: Route, request: &Request) -> Option<(Shieldings, Model)> {
        match route.solve(request, Kind::NmrShieldings)?.unwrap().value {
            Value::Property(Property::Shieldings(s), model) => Some((s, model)),
            _ => panic!("another property"),
        }
    }

    fn numbers(s: &Shieldings) -> &[f64] {
        s.tensors.as_flattened().as_flattened()
    }

    /// Without the part of the unpaired spins.
    fn orbital(s: &Shieldings) -> Vec<f64> {
        let spin = s.spin.iter().flat_map(|x| x.0.as_flattened().as_flattened());
        numbers(s).iter().zip(spin.chain(std::iter::repeat(&0.0))).map(|(t, s)| t - s).collect()
    }

    fn apart(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
    }

    fn request(method: &str, basis: &str, state: (i32, u32), nmr: &str, atoms: &str) -> Request {
        let text = format!(
            "method = \"{method}\"\nbasis = \"{basis}\"\n[properties]\nnmr.shieldings = {nmr}\n[molecule]\n\
             charge = {}\nmultiplicity = {}\nxyz = \"\"\"\n{atoms}\"\"\"\n",
            state.0, state.1
        );
        parse(&text).unwrap_or_else(|p| panic!("{p}"))
    }

    #[test]
    fn shieldings_match_pyscf() {
        let cases = reference::load("nmr");
        let mut report = Report::new("nmr", &cases);
        for case in &cases {
            let request = case.request();
            for (accuracy, force, suffix) in
                [(Accuracy::Spectroscopic, &[][..], ""), (Accuracy::Chemical, &["hf.jk.df", "hf.magnetic.df"], "_df")]
            {
                // (The energy has no use for the edge to the field.)
                let scf = Route { force: &force[..force.len().min(1)], ..Route::at(accuracy) };
                report.compare(case, &format!("energy{suffix}"), scf.scf(&request).0.energy);
                let (s, _) = of(Route { force, ..Route::at(accuracy) }, &request).expect("no plan");
                for (i, v) in orbital(&s).into_iter().enumerate() {
                    report.compare(case, &format!("shielding{suffix}_{}_{}", i / 9, i % 9), v);
                }
                for (i, v) in s.spin.iter().flat_map(|x| x.0.as_flattened().as_flattened()).enumerate() {
                    report.compare(case, &format!("spin_shielding{suffix}_{}_{}", i / 9, i % 9), *v);
                }
            }
        }
        report.finish();
    }

    /// HNOH, turned about its bond.
    const RADICAL: &str = "N 0.0 0.0 0.05\nO 0.0 1.37 0.0\nH 0.95 -0.3 0.1\nH -0.4 1.6 0.8\n";
    const METHANOL: &str = "C 0.05 0.02 0.0\nO 0.0 1.42 0.1\nH 1.03 -0.35 0.0\nH -0.51 -0.36 0.89\nH -0.51 -0.36 -0.89\n\
                            H -0.90 1.70 0.05\n";

    /// Every edge to the field, to the response and to J and K, together, for closed and open shells.
    #[test]
    #[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
    fn every_route_gives_the_shieldings() {
        let edges = crate::edges(crate::input::Theory::HartreeFock);
        let of_kind = |kind: Kind| edges.iter().filter(move |e| e.output() == kind).map(|e| e.id());
        let mut failures = Vec::new();
        let mut applied = std::collections::BTreeSet::new();
        for (method, state, atoms) in [("rhf", (0, 1), METHANOL), ("uhf", (0, 2), RADICAL), ("rohf", (0, 2), RADICAL)] {
            let request = request(method, "6-31g*", state, "true", atoms);
            let exact = of(Route::at(Accuracy::Spectroscopic), &request).unwrap().0;
            for (accuracy, fields) in [(Accuracy::Spectroscopic, 1), (Accuracy::Chemical, 3), (Accuracy::Screening, 3)]
            {
                for field in of_kind(Kind::MagneticField).take(fields) {
                    for response in of_kind(Kind::MagneticResponse) {
                        for jk in of_kind(Kind::Jk) {
                            let force = [field, response, jk];
                            let route = Route { force: &force, memory: 4 << 30, fitting: true, ..Route::at(accuracy) };
                            let Some((s, model)) = of(route, &request) else { continue };
                            applied.extend(force);
                            // ppm (the error of the fit, and that of the grids).
                            let tolerance = match (model, accuracy) {
                                (Model::HF_EXACT, Accuracy::Spectroscopic) => 1e-3,
                                (Model::HF_EXACT, Accuracy::Chemical) => 1e-2,
                                (Model::HF_EXACT, _) => 1e-1,
                                (_, Accuracy::Chemical) => 2e-1,
                                _ => 1.0,
                            };
                            let worst = apart(&orbital(&s), &orbital(&exact));
                            let line =
                                format!("{force:?} {method} {accuracy:?}: {worst:.1e} (tolerance {tolerance:.0e})");
                            println!("RESULT {line}");
                            if worst > tolerance {
                                failures.push(line);
                            }
                        }
                    }
                }
            }
        }
        failures.extend(
            of_kind(Kind::MagneticResponse).filter(|r| !applied.contains(r)).map(|r| format!("{r}: never applies")),
        );
        assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
    }

    /// Orbitals of their own for either spin, or of an open shell without unpaired electrons, change nothing.
    #[test]
    fn closed_shells_have_the_same_shifts_by_every_method() {
        for accuracy in [Accuracy::Spectroscopic, Accuracy::Chemical] {
            let of =
                |method: &str| of(Route::at(accuracy), &request(method, "6-31g*", (0, 1), "true", METHANOL)).unwrap().0;
            let rhf = of("rhf");
            assert!(rhf.signals.iter().all(|s| s.shift.is_some()));
            for method in ["uhf", "rohf"] {
                let other = of(method);
                let worst = apart(numbers(&other), numbers(&rhf));
                let tolerance = if accuracy == Accuracy::Spectroscopic { 1e-3 } else { 2e-1 };
                assert!(worst < tolerance && other.spin.is_none(), "{method} {accuracy:?}: {worst:e}");
                for (a, b) in other.signals.iter().zip(&rhf.signals) {
                    assert_eq!((&a.atoms, a.reference), (&b.atoms, b.reference));
                    assert!((a.shift.unwrap() - b.shift.unwrap()).abs() < tolerance, "{method}: {a:?} {b:?}");
                }
            }
        }
    }

    /// The part of the unpaired spins goes with the inverse of the temperature, that of the orbitals does not change.
    #[test]
    fn spins_follow_the_law_of_curie() {
        let of = |nmr: &str| {
            of(Route::at(Accuracy::Spectroscopic), &request("rohf", "sto-3g", (0, 2), nmr, RADICAL)).unwrap().0
        };
        let (a, b) = (of("true"), of("{ temperature = 596.3 }"));
        assert!(apart(&orbital(&a), &orbital(&b)) < 1e-3);
        let (a, b) = (a.spin.unwrap(), b.spin.unwrap());
        assert_eq!((a.1, b.1), (298.15, 596.3));
        let twice: Vec<f64> = b.0.as_flattened().as_flattened().iter().map(|x| 2.0 * x).collect();
        assert!(apart(a.0.as_flattened().as_flattened(), &twice) < 1e-2);
    }

    /// Moved, the tensors are the same.
    #[test]
    fn shieldings_do_not_depend_on_the_place() {
        let moved: String = (METHANOL.lines())
            .map(|l| {
                let w: Vec<&str> = l.split_whitespace().collect();
                let [x, y, z] = [1, 2, 3].map(|k| w[k].parse::<f64>().unwrap());
                format!("{} {:.12} {:.12} {:.12}\n", w[0], x + 7.0, y - 5.0, z + 11.0)
            })
            .collect();
        for (force, tolerance) in
            [(["hf.magnetic.exact"], 1e-3), (["hf.magnetic.df"], 1e-3), (["hf.magnetic.snk"], 3e-2)]
        {
            for (method, charge, multiplicity) in [("rhf", 0, 1), ("rohf", 1, 2)] {
                let of = |atoms: &str| {
                    let route = Route { force: &force, fitting: true, ..Route::at(Accuracy::Chemical) };
                    of(route, &request(method, "6-31g", (charge, multiplicity), "true", atoms)).expect("a plan").0
                };
                let worst = apart(&orbital(&of(METHANOL)), &orbital(&of(&moved)));
                assert!(worst < tolerance, "{force:?} {method}: {worst:e}");
            }
        }
    }

    /// An atom has no response: ⅓ α² ⟨1/r⟩, of hydrogen ⅓ α² (Lamb, Phys. Rev. 60, 817 (1941)).
    #[test]
    fn free_atoms_have_the_shielding_of_lamb() {
        let s =
            of(Route::at(Accuracy::Spectroscopic), &request("uhf", "cc-pvqz", (0, 2), "true", "H 0 0 1\n")).unwrap().0;
        let mean = |x: &[f64]| (x[0] + x[4] + x[8]) / 3.0;
        assert!((mean(&orbital(&s)) - PPM / 3.0).abs() < 0.02, "{:?}", s.tensors);
        // And the contact with 1/π at the nucleus, less what Gaussian functions lack at the cusp.
        let contact = -PPM * G * G * 1.5 / (24.0 * BOLTZMANN * 298.15) * 8.0 / 3.0;
        let spin = mean(s.spin.as_ref().unwrap().0[0].as_flattened());
        assert!((0.93..1.0).contains(&(spin / contact)), "{spin} {contact}");
        let s =
            of(Route::at(Accuracy::Spectroscopic), &request("rhf", "cc-pvqz", (0, 1), "true", "He 0 0 1\n")).unwrap().0;
        assert!((s.isotropic()[0] - 59.90).abs() < 0.05, "{:?}", s.tensors);
    }

    /// The hydrogen atoms of a methyl group make one signal of three, equivalent carbon atoms one of two; shifts are counted
    /// from the references given, else from those of the basis set.
    #[test]
    fn equivalent_nuclei_make_one_signal() {
        let nmr = "{ reference_ppm = { H = 32.0 } }";
        let s = of(Route::at(Accuracy::Chemical), &request("rhf", "sto-3g", (0, 1), nmr, METHANOL)).unwrap().0;
        let isotropic = s.isotropic();
        let atoms: Vec<(&str, Vec<usize>)> = s.signals.iter().map(|x| (&*x.element, x.atoms.clone())).collect();
        assert_eq!(atoms.len(), 4, "{atoms:?}");
        assert!(atoms.contains(&("H", vec![2, 3, 4])) && atoms.contains(&("H", vec![5])), "{atoms:?}");
        for x in &s.signals {
            let mean = x.atoms.iter().map(|&a| isotropic[a]).sum::<f64>() / x.atoms.len() as f64;
            assert!((x.shielding - mean).abs() < 1e-10);
            let given = x.element == "H";
            assert_eq!(x.reference == Some("given"), given);
            assert!(!given || (x.shift.unwrap() - (32.0 - mean) / (1.0 - 32e-6)).abs() < 1e-10);
        }
        let ethene =
            "C 0 0 0.667\nC 0 0 -0.667\nH 0 0.923 1.238\nH 0 -0.923 1.238\nH 0 0.923 -1.238\nH 0 -0.923 -1.238\n";
        let s = of(Route::at(Accuracy::Chemical), &request("rhf", "sto-3g", (0, 1), "true", ethene)).unwrap().0;
        let atoms: Vec<Vec<usize>> = s.signals.iter().map(|x| x.atoms.clone()).collect();
        assert_eq!(atoms, [vec![0, 1], vec![2, 3, 4, 5]]);
        // An isotope is another nucleus.
        let request = request("rhf", "sto-3g", (0, 1), "true", &ethene.replacen("H ", "2H ", 1));
        assert_eq!(of(Route::at(Accuracy::Chemical), &request).unwrap().0.signals.len(), 3);
    }

    /// Shieldings of nuclei in places that differ in nothing may be further apart, as grids do not have the symmetry of the
    /// molecule; those of nuclei in different places never make one signal for that.
    #[test]
    fn equivalent_nuclei_are_found_by_their_places() {
        let of = |atoms: &str, s: &[f64]| -> Vec<Vec<usize>> {
            let mol = request("rhf", "sto-3g", (-1, 1), "true", atoms).molecule;
            signals(&mol, s, &[], &Standards::default()).into_iter().map(|x| x.atoms).collect()
        };
        let nitrate = "N 0 0 0\nO 1.2250 0 0\nO -0.6125 1.06088 0\nO -0.6125 -1.06088 0\n";
        assert_eq!(of(nitrate, &[-155.0, -44.9, -44.6, -45.3]), [vec![0], vec![1, 2, 3]]);
        // One bond longer than the others, by 0.01 Å.
        let longer = nitrate.replace("1.2250", "1.2350");
        assert_eq!(of(&longer, &[-155.0, -44.9, -44.6, -45.3]), [vec![0], vec![2, 3], vec![1]]);
        assert_eq!(of(&longer, &[-155.0, -44.6, -45.0, -45.3]), [vec![0], vec![2, 3], vec![1]]);
        // With one of another place in between.
        assert_eq!(of(&longer, &[-155.0, -45.05, -44.7, -45.3]), [vec![0], vec![1], vec![2, 3]]);
        // Too far apart for a grid: a solution without the symmetry of the molecule.
        assert_eq!(of(nitrate, &[-155.0, -44.9, -44.6, -60.0]), [vec![0], vec![3], vec![1, 2]]);
    }

    /// Both tables have the same compounds for every basis set, the one in solvents in one that argo knows.
    #[test]
    fn references_in_solvents_are_those_of_the_gas_phase() {
        let names = |table: &'static str| -> Vec<Vec<&str>> {
            table.lines().filter(|l| !l.starts_with('#')).map(|l| l.split(' ').take(3).collect()).collect()
        };
        let mut both = [names(TABLE), names(TABLE_IN_SOLVENTS)];
        both.iter_mut().for_each(|x| x.sort());
        assert_eq!(both[0], both[1]);
        let of = |in_solvents| Standards::default().with_table("cc-pVTZ", in_solvents).table;
        assert_eq!(of(true).len(), 7);
        for (gas, wet) in of(false).iter().zip(&of(true)) {
            assert_eq!((gas.element, gas.compound, gas.medium), (wet.element, wet.compound, "vacuum"));
            assert_eq!(crate::solvent::named(wet.medium).expect(wet.medium).name, wet.medium);
            let off = (gas.shielding - wet.shielding).abs();
            assert!(off > 1e-3 && off < 30.0, "{gas:?} {wet:?}");
        }
    }

    /// Measurements, not a test: planned and measured time of the edges to the response and the shieldings, for alkanes.
    /// `cargo test --release nmr_measure -- --ignored --nocapture`, with ARGO_CHAINS, ARGO_BASIS, ARGO_CORES.
    #[test]
    #[ignore]
    fn nmr_measure() {
        use crate::planner::{Planner, Steering};
        let var = |name: &str, default: &str| std::env::var(name).unwrap_or(default.into());
        let cores = var("ARGO_CORES", "8").parse().unwrap();
        let edges = crate::edges(crate::input::Theory::HartreeFock);
        for n in var("ARGO_CHAINS", "2,4,8").split(',').map(|n| n.parse::<usize>().unwrap()) {
            let mut atoms = String::from("H 0 -0.51 -1.03\n");
            for i in 0..n {
                let (y, z) = (if i % 2 == 0 { 0.0 } else { 0.84 }, 1.27 * i as f64);
                let out = if i % 2 == 0 { -0.63 } else { 0.63 };
                atoms += &format!("C 0 {y} {z}\nH 0.89 {} {z}\nH -0.89 {} {z}\n", y + out, y + out);
            }
            let (y, z) = (if n % 2 == 1 { 0.51 } else { 0.33 }, 1.27 * (n - 1) as f64 + 0.95);
            atoms += &format!("H 0 {y} {z}\n");
            let request = request("rhf", &var("ARGO_BASIS", "cc-pvdz"), (0, 1), "true", &atoms);
            let mut ids: Vec<(Kind, &str)> = vec![(Kind::NmrShieldings, "prop.nmr.shieldings")];
            ids.extend(edges.iter().filter(|e| e.output() == Kind::MagneticResponse).map(|e| (e.output(), e.id())));
            for (kind, id) in ids {
                let steering = Steering { force: vec![id.into()], forbid: Vec::new() };
                let planner = Planner::new(&edges, Accuracy::Chemical, 24 << 30, &steering).unwrap().with_cores(cores);
                let given = request.given().unwrap();
                let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
                let Ok(plan) = planner.solve(&shapes, &[Kind::NmrShieldings]) else { continue };
                let step = plan.steps.iter().find(|s| s.kind == kind).unwrap();
                if step.estimate.time_s > 120.0 {
                    println!("MEASURE C{n} {id}: planned {:.3} s, skipped", step.estimate.time_s);
                    continue;
                }
                planner.execute(&plan, given).unwrap();
                let took = planner.timings().into_iter().find(|(path, _)| path == &[id]).unwrap().1;
                println!(
                    "MEASURE C{n} {id}: planned {:.4} s, took {took:.4} s, ratio {:.2} ({})",
                    step.estimate.time_s,
                    took / step.estimate.time_s,
                    plan.ids().iter().filter(|i| i.contains("jk")).copied().collect::<Vec<_>>().join(" ")
                );
            }
        }
    }
}
