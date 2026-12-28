//! `prop.optical_rotation`: optical rotation and electronic circular dichroism of an isotropic sample at given
//! wavelengths.
//!
//! The electric dipole that a changing magnetic field makes, μ_k = −Σ_l G_kl Ḃ_l (atomic units), follows from the
//! response to the electric field (`hf/excited/dynamic.rs`) and the first-order equations of the magnetic field
//! (`hf/magnetic.rs`). With y_k, p_k of field direction k and b_l of magnetic field direction l,
//!
//!   G_kl = f [y_k·b_l − p_k·s_l],   s_l,ai = −½ ⟨a|((R_ν − O) × (r − O))_l|i⟩,   β = tr G/3,
//!
//! f = 4 for closed shells and 2 per spin otherwise (as in the static polarizability, f r·H₊⁻¹ r). s is there because the phases of London orbitals change with
//! the field in time. β does not depend on the origin O. In the limit of a complete basis it is Rosenfeld's
//! ⅔ Σ_n R_n/(ω_n² − z²), whose imaginary part is the circular dichroism.

use faer::{Mat, MatRef};

use super::{Property, charge_centre};
use crate::hf::excited::iterative::Space;
use crate::input::Molecule;
use crate::integrals::{Basis, london};
use crate::papers::{Paper, used};
use crate::planner::{Edge, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

/// Hartree in eV, and the wavelength (nm) of light of one hartree (CODATA 2018).
const EV: f64 = 27.211386245988;
const NM: f64 = 45.563352529;

/// Light: its wavelengths, and how broad the excitations are that it makes.
#[derive(Clone, Debug, PartialEq)]
pub struct Light {
    /// nm.
    pub wavelengths: Vec<f64>,
    /// Half the width of a line at half its height (eV).
    pub broadening: f64,
}

/// The sodium D line (nm), at which rotations are tabulated.
pub const SODIUM: f64 = 589.3;
/// First, last and step of the wavelengths if none are given (nm): the visible.
pub const VISIBLE: [f64; 3] = [380.0, 780.0, 10.0];

impl Default for Light {
    fn default() -> Light {
        let mut wavelengths = Light::range(VISIBLE);
        wavelengths.push(SODIUM);
        wavelengths.sort_by(f64::total_cmp);
        Light { wavelengths, broadening: 0.1 }
    }
}

impl Light {
    /// From the first to the last one, which counts if a step ends there.
    pub fn range([from, to, step]: [f64; 3]) -> Vec<f64> {
        let steps = ((to - from) / step + 1e-9).floor() as usize;
        (0..=steps).map(|k| from + k as f64 * step).collect()
    }

    /// ω and γ of every wavelength (hartree).
    pub fn frequencies(&self) -> Vec<(f64, f64)> {
        self.wavelengths.iter().map(|l| (NM / l, self.broadening / EV)).collect()
    }
}

/// Optical rotation and circular dichroism, per wavelength.
#[derive(Clone, Debug)]
pub struct OpticalRotation {
    pub light: Light,
    /// G (atomic units), real and imaginary part: rows electric, columns magnetic field, x, y, z.
    pub tensors: Vec<[[[f64; 3]; 3]; 2]>,
    /// The centre of the nuclear charge (bohr), which single elements of the tensors depend on.
    pub origin: [f64; 3],
    /// Molar mass (g/mol).
    pub mass: f64,
}

impl OpticalRotation {
    /// β, a third of the trace: its real (`part` = 0) or imaginary part.
    pub fn beta(&self, part: usize) -> Vec<f64> {
        self.tensors.iter().map(|g| (g[part][0][0] + g[part][1][1] + g[part][2][2]) / 3.0).collect()
    }

    /// 288 π² N_A a₀⁴ ν̃² β: the molar rotation, and with the imaginary part the molar ellipticity (deg cm²/dmol).
    fn molar(&self, part: usize) -> Vec<f64> {
        const AVOGADRO: f64 = 6.02214076e23;
        const BOHR_CM: f64 = 0.529177210903e-8;
        let factor = 288.0 * std::f64::consts::PI.powi(2) * AVOGADRO * BOHR_CM.powi(4);
        self.beta(part).iter().zip(&self.light.wavelengths).map(|(b, l)| factor * (1e7 / l).powi(2) * b).collect()
    }

    /// [α] (deg/(dm·g/mL)), without a factor for the field of light in a medium.
    pub fn specific(&self) -> Vec<f64> {
        self.molar(0).iter().map(|m| 100.0 * m / self.mass).collect()
    }

    /// Δε = ε_L − ε_R (L/(mol·cm)).
    pub fn dichroism(&self) -> Vec<f64> {
        // [θ] = 4500 ln 10/π Δε.
        let ellipticity = 4500.0 * std::f64::consts::LN_10 / std::f64::consts::PI;
        self.molar(1).iter().map(|m| m / ellipticity).collect()
    }
}

/// `prop.optical_rotation`.
pub struct Rotation;

/// Smallest exponent of an atom times its covalent radius squared: above this the basis ends where the electrons that
/// light moves begin. (Sets with diffuse functions are at 0.10 to 0.13, those without at 0.2 to 0.5.)
const DIFFUSE: f64 = 0.15;

/// The elements without diffuse functions, hydrogen apart.
fn without_diffuse(mol: &Molecule, basis: &Basis) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for (atom, z) in mol.charges().into_iter().enumerate().filter(|(_, z)| *z > 1) {
        let r = 0.5 * crate::opt::coords::bond_length(z, z);
        let exponents = basis.shells.iter().filter(|s| s.atom == atom).flat_map(|s| s.exps.iter().copied());
        let symbol = &mol.symbols[atom];
        if exponents.fold(f64::INFINITY, f64::min) * r * r > DIFFUSE && !out.contains(symbol) {
            out.push(symbol.clone());
        }
    }
    out
}

impl Edge for Rotation {
    fn id(&self) -> &'static str {
        "prop.optical_rotation"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Light, Kind::Molecule, Kind::Basis, Kind::Scf, Kind::MagneticField, Kind::DynamicResponse]
    }

    fn output(&self) -> Kind {
        Kind::OpticalRotation
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [
            Shape::Light(wavelengths),
            _,
            Shape::Basis { nbf, .. },
            _,
            field,
            Shape::DynamicResponse { numbers, model },
        ] = inputs
        else {
            return None;
        };
        let Shape::MagneticField { model: same, .. } = field else { return None };
        if same != model {
            return None;
        }
        let mut cost = super::dense(*nbf, 12, ctx.cores());
        cost.time_s += crate::integrals::SECONDS_PER_FLOP * 12.0 * *numbers as f64;
        Some((cost, super::shape(18 * wavelengths, *model)))
    }

    fn run(&self, inputs: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
        let [Value::Light(light), mol, basis, Value::Scf(r), Value::MagneticField(field), Value::DynamicResponse(at)] =
            inputs
        else {
            unreachable!()
        };
        used(&[Paper::Rosenfeld1929, Paper::Cheeseman2000]);
        let (mol, basis) = (mol.molecule(), basis.basis());
        let missing = without_diffuse(mol, basis);
        if !missing.is_empty() {
            crate::output::events::recommendation(&format!(
                "optical rotations need diffuse functions, which the basis lacks for {}: expect wrong sizes and perhaps \
                 signs; aug-cc-pvdz is the usual choice",
                missing.join(", ")
            ));
        }
        let space = Space::of(r);
        let m = space.gaps.len();
        // b and s over all excitations.
        let (mut b, mut s) = (Mat::<f64>::zeros(m, 3), Mat::<f64>::zeros(m, 3));
        for (l, moving) in london::moving(basis, field.origin).iter().enumerate() {
            for (c, &(orbitals, no)) in space.channels.iter().enumerate() {
                space.part_mut(&mut b, l, c).copy_from(&field.right[c][l]);
                let (cv, co) = (orbitals.subcols(no, orbitals.ncols() - no), orbitals.subcols(0, no));
                space.part_mut(&mut s, l, c).copy_from(-(cv.transpose() * (moving * co)));
            }
        }
        let f = if space.channels.len() == 1 { 4.0 } else { 2.0 };
        let (b, s) = (at.y_space.transpose() * b, at.p_space.transpose() * s);
        let product = |a: MatRef<f64>, b: &Mat<f64>| a.transpose() * b;
        let tensors = at.at.iter().map(|c| {
            [0, 1].map(|x| {
                let g = product(c.y[x].as_ref(), &b) - product(c.p[x].as_ref(), &s);
                std::array::from_fn(|k| std::array::from_fn(|l| f * g[(k, l)]))
            })
        });
        let mass = mol.masses().iter().sum();
        let rotation =
            OpticalRotation { light: light.clone(), tensors: tensors.collect(), origin: charge_centre(mol), mass };
        Ok(Value::Property(Property::OpticalRotation(rotation), at.model))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hf::Route;
    use crate::input::{Request, parse};
    use crate::planner::{Accuracy, Model};
    use crate::reference::{self, Case, Report};

    fn of(route: Route, request: &Request) -> Option<(OpticalRotation, Model)> {
        match route.solve(request, Kind::OpticalRotation)?.unwrap().value {
            Value::Property(Property::OpticalRotation(o), model) => Some((o, model)),
            _ => panic!("another property"),
        }
    }

    fn compare(report: &mut Report, case: &Case, o: &OpticalRotation, suffix: &str) {
        for (part, name) in ["", "_imag"].iter().enumerate() {
            for (k, beta) in o.beta(part).iter().enumerate() {
                let all = o.tensors[k].as_flattened().as_flattened();
                let scale = all.iter().fold(1.0, |m: f64, g| m.max(g.abs()));
                report.compare_scaled(case, &format!("beta{name}{suffix}_{k}"), *beta, scale);
                for (x, g) in o.tensors[k][part].as_flattened().iter().enumerate() {
                    report.compare_scaled(case, &format!("tensor{name}{suffix}_{k}_{x}"), *g, scale);
                }
            }
        }
    }

    #[test]
    fn rotations_match_pyscf() {
        let cases = reference::load("rotation");
        let mut report = Report::new("rotation", &cases);
        for case in &cases {
            let request = case.request();
            for (accuracy, force, suffix) in
                [(Accuracy::Spectroscopic, &[][..], ""), (Accuracy::Chemical, &["hf.jk.df", "hf.magnetic.df"], "_df")]
            {
                let route = Route { force, ..Route::at(accuracy) };
                // (The energy has no use for the edge to the field.)
                let scf = Route { force: &force[..force.len().min(1)], ..Route::at(accuracy) };
                let energy = match scf.solve(&request, Kind::Scf).expect("no plan").unwrap().value {
                    Value::Scf(r) => r.energy,
                    _ => unreachable!(),
                };
                report.compare(case, &format!("energy{suffix}"), energy);
                compare(&mut report, case, &of(route, &request).expect("no plan").0, suffix);
            }
        }
        report.finish();
    }

    const PEROXIDE: &str = "O 0.0 0.7 0.05\nO 0.0 -0.7 0.0\nH 0.85 0.9 0.4\nH -0.8 -0.95 0.45\n";

    /// HNOH, turned about its bond. (The hole of the cation above is on one oxygen atom or the other: two solutions.)
    const RADICAL: &str = "N 0.0 0.0 0.05\nO 0.0 1.37 0.0\nH 0.95 -0.3 0.1\nH -0.4 1.6 0.8\n";

    fn request(method: &str, state: (i32, u32), light: &str, atoms: &str) -> Request {
        let text = format!(
            "method = \"{method}\"\nbasis = \"6-31g\"\n[properties]\noptical_rotation = {light}\n[molecule]\n\
             charge = {}\nmultiplicity = {}\nxyz = \"\"\"\n{atoms}\"\"\"\n",
            state.0, state.1
        );
        parse(&text).unwrap_or_else(|p| panic!("{p}"))
    }

    fn atoms(f: impl Fn([f64; 3]) -> [f64; 3]) -> String {
        let line = |l: &str| {
            let w: Vec<&str> = l.split_whitespace().collect();
            let [x, y, z] = f([1, 2, 3].map(|k| w[k].parse().unwrap()));
            format!("{} {x:.12} {y:.12} {z:.12}\n", w[0])
        };
        PEROXIDE.lines().map(line).collect()
    }

    /// Every edge to the field, to the response and to J and K, together, for closed and open shells and wavelengths far
    /// from and in the absorption, against the exact rotation.
    #[test]
    #[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
    fn every_route_gives_the_rotation() {
        let edges = crate::edges(crate::input::Theory::HartreeFock);
        let of_kind = |kind: Kind| edges.iter().filter(move |e| e.output() == kind).map(|e| e.id());
        let mut failures = Vec::new();
        let mut applied = std::collections::BTreeSet::new();
        for (method, state, atoms) in [("rhf", (0, 1), PEROXIDE), ("uhf", (0, 2), RADICAL)] {
            let request = request(method, state, "{ wavelengths_nm = [589.3, 200, 110] }", atoms);
            let exact = of(Route::at(Accuracy::Spectroscopic), &request).unwrap().0;
            for (accuracy, fields) in [(Accuracy::Spectroscopic, 1), (Accuracy::Chemical, 3), (Accuracy::Screening, 3)]
            {
                for field in of_kind(Kind::MagneticField).take(fields) {
                    for response in of_kind(Kind::DynamicResponse) {
                        for jk in of_kind(Kind::Jk) {
                            let force = [field, response, jk];
                            let route = Route { force: &force, memory: 4 << 30, fitting: true, ..Route::at(accuracy) };
                            let Some((o, model)) = of(route, &request) else { continue };
                            applied.extend(force);
                            // (The error of the fit, and that of the grids.)
                            let tolerance = match (model, accuracy) {
                                (Model::HF_EXACT, Accuracy::Spectroscopic) => 1e-5,
                                (Model::HF_EXACT, Accuracy::Chemical) => 1e-4,
                                (Model::HF_EXACT, _) => 1e-3,
                                (_, Accuracy::Chemical) => 1e-2,
                                _ => 2e-2,
                            };
                            let numbers = |o: &OpticalRotation| -> Vec<f64> {
                                o.tensors.iter().flat_map(|g| g.as_flattened().as_flattened().to_vec()).collect()
                            };
                            let (a, b) = (numbers(&o), numbers(&exact));
                            let largest = b.iter().fold(1.0, |m: f64, x| m.max(x.abs()));
                            let worst = a.iter().zip(&b).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) / largest;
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
        for kind in [Kind::MagneticField, Kind::DynamicResponse] {
            failures.extend(of_kind(kind).filter(|r| !applied.contains(r)).map(|r| format!("{r}: never applies")));
        }
        assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
    }

    /// Every edge to a response at frequencies or to a magnetic field makes all its builds on grids on the fine one: it is
    /// planned as if there were no coarse grid (issue #50).
    #[test]
    fn responses_on_grids_are_planned_on_the_fine_one() {
        use crate::planner::{Planner, Shape, Steering};
        let edges = crate::edges(crate::input::Theory::HartreeFock);
        let mut checked = Vec::new();
        for (method, state, atoms) in [("rhf", (0, 1), PEROXIDE), ("uhf", (0, 2), RADICAL)] {
            let request = request(method, state, "{ wavelengths_nm = [589.3] }", atoms);
            let given: Vec<_> = request.given().unwrap().iter().map(|(k, v)| (*k, v.shape())).collect();
            for kind in [Kind::DynamicResponse, Kind::MagneticResponse] {
                for id in edges.iter().filter(|e| e.output() == kind).map(|e| e.id()) {
                    let steering = Steering { force: vec![id.into(), "hf.jk.snk".into()], ..Steering::default() };
                    let planner = Planner::new(&edges, Accuracy::Chemical, 4 << 30, &steering).unwrap().with_cores(1);
                    let Ok(plan) = planner.solve(&given, &[kind]) else { continue };
                    let step = plan.steps.iter().find(|s| s.kind == Kind::Eri).unwrap();
                    let Shape::Eri(eri) = &step.shape else { panic!() };
                    assert!(eri.points[0] < eri.points[1], "{id}: {:?}", eri.points);
                    let time = |points: [usize; 2]| {
                        let mut eri = eri.clone();
                        eri.points = points;
                        let mut given = given.clone();
                        given.push((Kind::Eri, Shape::Eri(eri)));
                        let plan = planner.solve(&given, &[kind]).unwrap();
                        plan.steps.iter().find(|s| s.id == id).unwrap().estimate.time_s
                    };
                    let (planned, fine) = (time(eri.points), time([eri.points[1]; 2]));
                    assert!((planned / fine - 1.0).abs() < 1e-9, "{id} {method}: planned {planned} s, fine {fine} s");
                    checked.push(id);
                }
            }
        }
        assert!(checked.contains(&"hf.dynamic.jk") && checked.contains(&"hf.resp.magnetic.jk"), "{checked:?}");
    }

    /// Measurements, not a test: the response to light by `hf.dynamic.jk` on grids against its estimate. ARGO_LIGHT_CASES:
    /// comma list of basis:file; ARGO_LIGHT_CORES.
    #[test]
    #[ignore]
    fn light_on_grids() {
        use crate::planner::{Planner, Shape, Steering};
        let var = |name: &str, default: &str| std::env::var(name).unwrap_or(default.into());
        let edges = crate::edges(crate::input::Theory::HartreeFock);
        for case in var("ARGO_LIGHT_CASES", "").split(',') {
            let (basis, file) = case.split_once(':').unwrap();
            let text = std::fs::read_to_string(file).unwrap();
            let atoms: String =
                text.lines().filter(|l| l.split_whitespace().count() == 4).map(|l| format!("{l}\n")).collect();
            let request = crate::input::request_of(&format!("hf/{basis}"), "0 1", &atoms);
            let light = self::request("rhf", (0, 1), "{ wavelengths_nm = [589.3] }", PEROXIDE).light;
            let steering = Steering { force: vec!["hf.dynamic.jk".into(), "hf.jk.snk".into()], ..Steering::default() };
            let cores = var("ARGO_LIGHT_CORES", "6").parse().unwrap();
            let planner =
                Planner::new(&edges, Accuracy::Chemical, 40_000_000_000, &steering).unwrap().with_cores(cores);
            let mut given = request.given().unwrap();
            given.push((Kind::Light, Value::Light(light)));
            let mut shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
            let plan = planner.solve(&shapes, &[Kind::DynamicResponse]).unwrap();
            planner.execute(&plan, given).unwrap();
            let of = |plan: &crate::planner::Plan| {
                plan.steps.iter().find(|s| s.id == "hf.dynamic.jk").unwrap().estimate.time_s
            };
            let expected = of(&plan);
            let Shape::Eri(mut eri) = plan.steps.iter().find(|s| s.kind == Kind::Eri).unwrap().shape.clone() else {
                panic!()
            };
            eri.points[1] = eri.points[0];
            shapes.push((Kind::Eri, Shape::Eri(eri)));
            let coarse = of(&planner.solve(&shapes, &[Kind::DynamicResponse]).unwrap());
            let time = planner.timings().iter().find(|t| t.0 == ["hf.dynamic.jk"]).unwrap().1;
            println!(
                "LIGHT {case} {cores} cores: {time:.2} s, expected {expected:.2} s ({:.2}), on the coarse grid {coarse:.2} s",
                time / expected
            );
        }
    }

    /// Every edge to the field: moved, the rotation is the same; a mirror image has the opposite one; turned, too.
    #[test]
    fn rotation_does_not_depend_on_place_and_changes_sign_with_the_mirror() {
        let (c, s) = (0.6, 0.8);
        let changes: [(&str, f64, String); 3] = [
            ("moved", 1.0, atoms(|[x, y, z]| [x + 7.0, y - 5.0, z + 11.0])),
            ("turned", 1.0, atoms(|[x, y, z]| [c * x - s * y, s * x + c * y, z])),
            ("mirrored", -1.0, atoms(|[x, y, z]| [x, y, -z])),
        ];
        let light = "{ wavelengths_nm = [400, 120] }";
        for (force, tolerance) in
            [(["hf.magnetic.exact"], 1e-6), (["hf.magnetic.df"], 1e-6), (["hf.magnetic.snk"], 3e-4)]
        {
            let of = |atoms: &str| {
                let route = Route { force: &force, fitting: true, ..Route::at(Accuracy::Chemical) };
                let o = of(route, &request("rhf", (0, 1), light, atoms)).expect("a plan").0;
                [o.beta(0), o.beta(1)].concat()
            };
            let here = of(PEROXIDE);
            assert!(here[0].abs() > 1e-2 && here[3].abs() > 1e-2, "{here:?}");
            for (name, sign, atoms) in &changes {
                for (a, b) in of(atoms).iter().zip(&here) {
                    assert!((a - sign * b).abs() < 30.0 * tolerance * b.abs().max(1.0), "{force:?} {name}: {a} {b}");
                }
            }
        }
    }

    /// A molecule that is its own mirror image does not turn light.
    #[test]
    fn achiral_molecules_have_no_rotation() {
        let water = "O 0 0.05 0.10\nH 0 0.85 -0.45\nH 0.0 -0.70 -0.50\n";
        let o = of(Route::at(Accuracy::Spectroscopic), &request("rhf", (0, 1), "true", water)).unwrap().0;
        assert_eq!(o.light.wavelengths.len(), 42);
        assert!([o.beta(0), o.beta(1)].concat().iter().all(|b| b.abs() < 1e-7), "{:?}", o.beta(0));
        assert!(o.tensors[0][0].as_flattened().iter().any(|g| g.abs() > 1e-3));
    }

    /// Units: β of one atomic unit at the sodium line for 100 g/mol, by hand.
    #[test]
    fn units() {
        let g = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let light = Light { wavelengths: vec![589.3], broadening: 0.1 };
        let o = OpticalRotation { light, tensors: vec![[g, g]], origin: [0.0; 3], mass: 100.0 };
        // 1.3423e-4 ν̃² β/M, ν̃ = 16969.3 cm⁻¹; Δε = that · M/100/3298.2.
        assert!((o.specific()[0] - 386.52).abs() < 0.05, "{:?}", o.specific());
        assert!((o.dichroism()[0] - 0.11719).abs() < 2e-5, "{:?}", o.dichroism());
    }

    #[test]
    fn wavelengths_of_a_range() {
        assert_eq!(Light::range([400.0, 401.0, 0.25]), [400.0, 400.25, 400.5, 400.75, 401.0]);
        assert_eq!(Light::range([400.0, 409.0, 5.0]), [400.0, 405.0]);
        assert_eq!(Light::default().wavelengths.len(), 42);
    }

    /// Sets with diffuse functions are told from those without.
    #[test]
    fn diffuse_functions_are_found() {
        let of = |basis: &str| {
            let r = crate::input::request_of(
                &format!("hf/{basis}"),
                "0 1",
                "C 0 0 0\nO 0 0 1.2\nH 0.9 0 -0.6\nH -0.9 0 -0.6",
            );
            without_diffuse(&r.molecule, &Basis::new(&r.molecule, basis).unwrap())
        };
        assert_eq!(of("cc-pvdz"), ["C", "O"]);
        assert_eq!(of("def2-tzvp"), ["C", "O"]);
        assert!(of("aug-cc-pvdz").is_empty());
        assert!(of("6-31++g**").is_empty());
    }

    /// Measurements, not a test: planned and measured time of every edge to the field and the response, for
    /// twisted chains of carbon atoms. `cargo test --release rotation_measure -- --ignored --nocapture`,
    /// with ARGO_CHAINS=2,4 for others and ARGO_BASIS, ARGO_CORES, ARGO_ONLY.
    #[test]
    #[ignore]
    fn rotation_measure() {
        use crate::planner::{Planner, Steering};
        let var = |name: &str, default: &str| std::env::var(name).unwrap_or(default.into());
        let cores = var("ARGO_CORES", "8").parse().unwrap();
        let edges = crate::edges(crate::input::Theory::HartreeFock);
        for n in var("ARGO_CHAINS", "2,4,8").split(',').map(|n| n.parse::<usize>().unwrap()) {
            // A helix of CHF groups, capped with H.
            let mut atoms = String::new();
            for i in 0..n {
                let (a, z) = (1.1 * i as f64, 1.25 * i as f64);
                let (c, s) = (a.cos(), a.sin());
                atoms += &format!("C {} {} {z}\nF {} {} {}\n", 0.75 * c, 0.75 * s, 2.0 * c, 2.0 * s, z + 0.3);
                let (c, s) = ((a + 2.6).cos(), (a + 2.6).sin());
                atoms += &format!("H {} {} {}\n", 0.55 * c, 0.55 * s, z - 0.55);
            }
            atoms += &format!("H 0.6 -0.6 -0.95\nH 0 0 {}\n", 1.25 * n as f64 + 0.35);
            let basis = var("ARGO_BASIS", "cc-pvdz");
            let mut request = crate::input::request_of(&format!("hf/{basis}"), "0 1", &atoms);
            request.properties.extend(crate::input::PROPERTIES.iter().filter(|p| p.name == "optical_rotation"));
            let of = |kind: Kind| edges.iter().filter(move |e| e.output() == kind).map(|e| e.id());
            let kinds = [Kind::MagneticField, Kind::DynamicResponse];
            let only = var("ARGO_ONLY", "");
            for (kind, id) in kinds.into_iter().flat_map(|k| of(k).map(move |id| (k, id))) {
                if !id.contains(&only) {
                    continue;
                }
                let steering = Steering { force: vec![id.into()], forbid: Vec::new() };
                let planner = Planner::new(&edges, Accuracy::Chemical, 24 << 30, &steering).unwrap().with_cores(cores);
                let given = request.given().unwrap();
                let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
                let Ok(plan) = planner.solve(&shapes, &[Kind::OpticalRotation]) else { continue };
                let step = plan.steps.iter().find(|s| s.kind == kind).unwrap();
                if step.estimate.time_s > 120.0 {
                    println!("MEASURE C{n} {id}: planned {:.3} s, skipped", step.estimate.time_s);
                    continue;
                }
                planner.execute(&plan, given).unwrap();
                let took = planner.timings().into_iter().find(|(path, _)| path == &[id]).unwrap().1;
                println!(
                    "MEASURE C{n} {id}: planned {:.3} s, took {took:.3} s, ratio {:.2} ({})",
                    step.estimate.time_s,
                    took / step.estimate.time_s,
                    plan.ids().iter().filter(|i| i.contains("jk")).copied().collect::<Vec<_>>().join(" ")
                );
            }
        }
    }
}
