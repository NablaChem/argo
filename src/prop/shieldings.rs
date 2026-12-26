//! `prop.nmr.shieldings`: NMR shieldings of all nuclei over London orbitals, and the signals they give.
//!
//! σ_kl = ∂²E/∂B_k∂m_l of the field B and the moment m of a nucleus follows from the density and its change with the field
//! (`hf/excited/magnetic_response.rs`): the energy depends on m through the Hamiltonian alone, so its derivative with
//! respect to m is an expectation value (Ditchfield, Mol. Phys. 27, 789 (1974)). No response to any nucleus is needed. σ does
//! not depend on the origin.
//!
//! A signal's area is proportional to the number of its nuclei: absorption between spin states does not depend on the
//! electrons. So intensities follow from which nuclei have the same shielding.

use faer::Mat;

use super::Property;
use crate::input::{Molecule, atomic_number};
use crate::integrals::shielding::{self, SECONDS_PER_DENSITY, SECONDS_PER_NUCLEUS};
use crate::planner::{Edge, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

/// α² in ppm (CODATA 2018).
const PPM: f64 = 1e6 / (137.035999084 * 137.035999084);

/// The error a shielding (over α²) may have from what screening leaves out, over the integral threshold.
const SCREEN: f64 = 100.0;

/// Shieldings (ppm) by element that shifts are counted from.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Standards(pub Vec<(String, f64)>);

impl Standards {
    pub fn of(&self, symbol: &str) -> Option<f64> {
        self.0.iter().find(|s| s.0.eq_ignore_ascii_case(symbol)).map(|s| s.1)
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
}

#[derive(Clone, Debug)]
pub struct Shieldings {
    /// Per atom (ppm): rows field, columns moment.
    pub tensors: Vec<[[f64; 3]; 3]>,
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

/// Shieldings (ppm) of an element that differ by less are those of equivalent nuclei, up to the grids and the geometry.
fn same(symbol: &str) -> f64 {
    if atomic_number(symbol) == Some(1) { 0.02 } else { 0.2 }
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

/// The signals of nuclei with the shieldings `s`.
fn signals(mol: &Molecule, s: &[f64], standards: &Standards) -> Vec<Signal> {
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
        for some in mine.chunk_by(|a, b| b.0 - a.0 < same(&kind.0)) {
            let mut atoms: Vec<usize> = some.iter().flat_map(|g| g.1.iter().copied()).collect();
            atoms.sort_unstable();
            let shielding = average(&atoms);
            let shift = standards.of(&kind.0).map(|r| (r - shielding) / (1.0 - 1e-6 * r));
            out.push(Signal { element: kind.0.clone(), atoms, shielding, shift });
        }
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
            Shape::Molecule { natm, .. },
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
        let serial = w * (SECONDS_PER_DENSITY + SECONDS_PER_NUCLEUS * *natm as f64);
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
                "NMR shieldings of an open shell: only the part of the orbitals; the spins of the unpaired electrons shift \
                 real signals much further, with the temperature",
            );
        }
        let x: [Mat<f64>; 3] = response.densities(r, field);
        let threshold = SCREEN * ctx.accuracy().integral_threshold();
        let mut tensors =
            shielding::shieldings(basis.basis(), field.origin, &r.density(), &x, &mol.coords_bohr, threshold);
        tensors.as_flattened_mut().as_flattened_mut().iter_mut().for_each(|s| *s *= PPM);
        let isotropic: Vec<f64> = tensors.iter().map(isotropic).collect();
        let shieldings = Shieldings { signals: signals(mol, &isotropic, standards), tensors };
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
                for (atom, t) in s.tensors.iter().enumerate() {
                    for (x, v) in t.as_flattened().iter().enumerate() {
                        report.compare(case, &format!("shielding{suffix}_{atom}_{x}"), *v);
                    }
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
        let edges = crate::edges();
        let of_kind = |kind: Kind| edges.iter().filter(move |e| e.output() == kind).map(|e| e.id());
        let mut failures = Vec::new();
        let mut applied = std::collections::BTreeSet::new();
        for (method, state, atoms) in [("rhf", (0, 1), METHANOL), ("uhf", (0, 2), RADICAL)] {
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
                                (Model::Exact, Accuracy::Spectroscopic) => 1e-3,
                                (Model::Exact, Accuracy::Chemical) => 1e-2,
                                (Model::Exact, _) => 1e-1,
                                (_, Accuracy::Chemical) => 2e-1,
                                _ => 1.0,
                            };
                            let worst = apart(numbers(&s), numbers(&exact));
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
            let of = |atoms: &str| {
                let route = Route { force: &force, fitting: true, ..Route::at(Accuracy::Chemical) };
                of(route, &request("rhf", "6-31g", (0, 1), "true", atoms)).expect("a plan").0
            };
            let worst = apart(numbers(&of(METHANOL)), numbers(&of(&moved)));
            assert!(worst < tolerance, "{force:?}: {worst:e}");
        }
    }

    /// An atom has no response: ⅓ α² ⟨1/r⟩, of hydrogen ⅓ α² (Lamb, Phys. Rev. 60, 817 (1941)).
    #[test]
    fn free_atoms_have_the_shielding_of_lamb() {
        let s =
            of(Route::at(Accuracy::Spectroscopic), &request("uhf", "cc-pvqz", (0, 2), "true", "H 0 0 1\n")).unwrap().0;
        assert!((s.isotropic()[0] - PPM / 3.0).abs() < 0.02, "{:?}", s.tensors);
        let s =
            of(Route::at(Accuracy::Spectroscopic), &request("rhf", "cc-pvqz", (0, 1), "true", "He 0 0 1\n")).unwrap().0;
        assert!((s.isotropic()[0] - 59.90).abs() < 0.05, "{:?}", s.tensors);
    }

    /// The hydrogen atoms of a methyl group make one signal of three, equivalent carbon atoms one of two; shifts are counted
    /// from the references given.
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
            let shift = (x.element == "H").then(|| (32.0 - mean) / (1.0 - 32e-6));
            assert_eq!(x.shift.is_some(), shift.is_some());
            assert!((x.shift.unwrap_or(0.0) - shift.unwrap_or(0.0)).abs() < 1e-10);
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

    /// Measurements, not a test: planned and measured time of the edges to the response and the shieldings, for alkanes.
    /// `cargo test --release nmr_measure -- --ignored --nocapture`, with ARGO_CHAINS, ARGO_BASIS, ARGO_CORES.
    #[test]
    #[ignore]
    fn nmr_measure() {
        use crate::planner::{Planner, Steering};
        let var = |name: &str, default: &str| std::env::var(name).unwrap_or(default.into());
        let cores = var("ARGO_CORES", "8").parse().unwrap();
        let edges = crate::edges();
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
