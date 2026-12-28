//! Raman activities of the harmonic vibrations, from the derivatives of the static polarizability along them.
//!
//! Three routes to these derivatives, two of them numerical:
//! - `prop.raman.geometries`: central differences of polarizabilities along every vibration, two for each;
//! - `prop.raman.field`: ∂α_ij/∂x = −∂²(∂E/∂x)/∂F_i∂F_j, second differences of gradients in a uniform field for all
//!   coordinates at once: 13 SCFs and gradients whatever the size (Komornicki and McIver). They divide the errors of
//!   the gradients by the square of the field, which is too much for spectroscopic accuracy and for those of grids.
//!
//! - `prop.raman.analytic`: from the first- and second-order responses to a field and one pass over the derivatives
//!   of the integrals (`src/hf/polarizability_derivs.rs`): six more responses whatever the size, and no step.
//!
//! The numerical ones are there twice, with the auxiliary basis (`.df`) and without. All steps inside are of the
//! energy model of the frequencies.
//!
//! A solvent is in the derivatives the analytic route takes. The numerical ones pass it on to the steps inside: the
//! solvent itself for other geometries, each with a cavity of its own, and the reaction field as it is for fields.

use faer::Scale;

use super::vibrations::Vibrations;
use super::{Property, charge_centre, shape};
use crate::hf::field::PAIRS;
use crate::hf::{RESTARTED_ITERATIONS, Restart};
use crate::integrals::moments;
use crate::papers::{Paper, used};
use crate::planner::{Accuracy, Edge, Estimate, Kind, Model, PlanCtx, RunCtx, Shape, Value};

const BOHR: f64 = 0.529_177_210_903;

/// Vibrational frequencies (cm⁻¹), the Raman activity of each (Å⁴/dalton) and its depolarization ratio for linearly
/// polarized light.
#[derive(Clone, Debug)]
pub struct Raman {
    pub wavenumbers: Vec<f64>,
    pub activities: Vec<f64>,
    pub depolarization: Vec<f64>,
}

/// From ∂α/∂Q of every vibration (bohr²/√dalton).
fn raman(v: &Vibrations, derivatives: &[[[f64; 3]; 3]]) -> Raman {
    let (mut activities, mut depolarization) = (Vec::new(), Vec::new());
    for a in derivatives {
        let mean = (a[0][0] + a[1][1] + a[2][2]) / 3.0;
        let squares = |pairs: [(usize, usize); 3], x: &dyn Fn(usize, usize) -> f64| -> f64 {
            pairs.iter().map(|&(i, j)| x(i, j).powi(2)).sum()
        };
        let pairs = [(0, 1), (1, 2), (2, 0)];
        let anisotropy =
            0.5 * squares(pairs, &|i, j| a[i][i] - a[j][j]) + 3.0 * squares(pairs, &|i, j| 0.5 * (a[i][j] + a[j][i]));
        let total = 45.0 * mean * mean + 4.0 * anisotropy;
        activities.push(BOHR.powi(4) * (45.0 * mean * mean + 7.0 * anisotropy));
        // (Nothing is scattered where nothing changes: no ratio.)
        depolarization.push(if total > 1e-10 { 3.0 * anisotropy / total } else { 0.0 });
    }
    Raman { wavenumbers: v.wavenumbers.clone(), activities, depolarization }
}

/// Largest displacement of a coordinate (bohr). A cavity that moves along bends the polarizability more, and the third
/// derivatives of its surface have jumps, but errors stay quadratic in the step. Deviations from the analytic activities
/// over those of the strongest line, water with its ions, amidogen and hydrogen peroxide in water, toluene and n-hexane,
/// by steps of 0.02, 0.01, 0.005 and 0.002: spectroscopic 4e-4, 2e-4, 3e-5, 6e-6; chemical 4e-4, 2e-4, 1e-4, 2e-4;
/// screening, where the solutions leave more, 4e-4, 1e-3, 4e-3, 1e-2.
fn displacement(accuracy: Accuracy, in_solvent: bool) -> f64 {
    match (accuracy, in_solvent) {
        (Accuracy::Spectroscopic, false) => 0.01,
        (Accuracy::Spectroscopic, true) => 0.002,
        (Accuracy::Chemical, true) => 0.01,
        _ => 0.02,
    }
}

/// `prop.raman.geometries` (see the module documentation).
pub struct Geometries {
    pub fitting: bool,
}

impl Edge for Geometries {
    fn id(&self) -> &'static str {
        if self.fitting { "prop.raman.geometries.df" } else { "prop.raman.geometries" }
    }

    fn inputs(&self) -> &'static [Kind] {
        const INPUTS: &[Kind] = &[Kind::Molecule, Kind::Basis, Kind::Scf, Kind::Frequencies, Kind::AuxBasis];
        if self.fitting { INPUTS } else { &INPUTS[..4] }
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        // (Every geometry has a cavity of its own.)
        const INPUTS: &[Kind] =
            &[Kind::Molecule, Kind::Basis, Kind::Scf, Kind::Frequencies, Kind::Solvent, Kind::AuxBasis];
        Some(if self.fitting { INPUTS } else { &INPUTS[..5] })
    }

    fn output(&self) -> Kind {
        Kind::RamanSpectrum
    }

    fn inner(&self) -> &'static [Kind] {
        &[Kind::Polarizability]
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let Shape::Molecule { natm, .. } = inputs[0] else { return None };
        let Shape::Scf { nbf, nocc, model, .. } = inputs[2] else { return None };
        let density = Shape::Density { nbf: *nbf, nocc: *nocc, rank: *nocc, scf_iterations: RESTARTED_ITERATIONS };
        let mut given =
            vec![(Kind::Molecule, inputs[0].clone()), (Kind::Basis, inputs[1].clone()), (Kind::Density, density)];
        for more in &inputs[4..] {
            let kind = if matches!(more, Shape::Solvent(_)) { Kind::Solvent } else { Kind::AuxBasis };
            given.push((kind, (*more).clone()));
        }
        let cost = ctx.subplan_of(*model, Kind::Polarizability, &given, 6 * natm)?;
        // (The basis sets, the molecule and the density are small next to an SCF.)
        Some((cost, shape(9 * natm, *model)))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, Value::Scf(r), Value::Property(Property::Vibrations(v), model), more @ ..] = inputs else {
            unreachable!()
        };
        let solvent = more.iter().copied().find(|v| matches!(v, Value::Solvent(_)));
        let aux = more.iter().find(|v| matches!(v, Value::Basis(_)));
        let (mut mol, basis) = (mol.molecule().clone(), basis.basis());
        mol.keep_frame();
        let mut restart = Restart::default();
        restart.learn(&mol, basis, r);
        let accuracy = ctx.accuracy();
        let mut polarizability = |along: &[f64], step: f64| -> Result<[[f64; 3]; 3], String> {
            let mut m = mol.clone();
            m.coords_bohr.as_flattened_mut().iter_mut().zip(along).for_each(|(x, d)| *x += step * d);
            let b = basis.moved(&m.coords_bohr);
            let guess = restart.guess(&m, &b, true).expect("a solution to start from");
            let fitting = aux.map(|a| Value::Basis(a.basis().moved(&m.coords_bohr)));
            let (m, b, guess) = (Value::Molecule(m), Value::Basis(b), Value::Guess(guess));
            let mut given = vec![(Kind::Molecule, &m), (Kind::Basis, &b), (Kind::Density, &guess)];
            given.extend(fitting.as_ref().map(|f| (Kind::AuxBasis, f)));
            given.extend(solvent.map(|s| (Kind::Solvent, s)));
            match ctx.run_sub(Kind::Polarizability, &given)? {
                Value::Property(Property::Polarizability(a), _) => Ok(a),
                _ => unreachable!(),
            }
        };
        let mut derivatives = Vec::with_capacity(v.wavenumbers.len());
        for k in 0..v.wavenumbers.len() {
            let along = v.modes.col_as_slice(k);
            let h = displacement(accuracy, solvent.is_some()) / along.iter().fold(0.0, |m: f64, x| m.max(x.abs()));
            let (plus, minus) = (polarizability(along, h)?, polarizability(along, -h)?);
            derivatives.push(std::array::from_fn(|i| std::array::from_fn(|j| (plus[i][j] - minus[i][j]) / (2.0 * h))));
        }
        Ok(Value::Property(Property::Raman(raman(v, &derivatives)), *model))
    }
}

/// The field (atomic units).
const FIELD: f64 = 4e-3;

/// Share of the accuracy level's SCF commutator that the solutions in a field may have: what it leaves in the
/// gradients is divided by the square of the field (water, chemical accuracy: activities 0.7 % off without this,
/// 0.05 % with it).
const TIGHTENED: f64 = 0.1;
/// The iterations this takes, on top of those of a restart.
const MORE_ITERATIONS: usize = 2;

/// `prop.raman.field` (see the module documentation).
pub struct Fields {
    pub fitting: bool,
}

impl Fields {
    /// The inputs, with or without a solvent: the cavity stays as it is in a field.
    fn kinds(&self, in_solvent: bool) -> &'static [Kind] {
        const INPUTS: &[Kind] = &[
            Kind::Molecule,
            Kind::Basis,
            Kind::Scf,
            Kind::Frequencies,
            Kind::Overlap,
            Kind::Hcore,
            Kind::Orthogonalizer,
            Kind::Eri,
            Kind::AuxBasis,
        ];
        const IN_SOLVENT: &[Kind] = &[
            Kind::Molecule,
            Kind::Basis,
            Kind::Scf,
            Kind::Frequencies,
            Kind::Overlap,
            Kind::Hcore,
            Kind::Orthogonalizer,
            Kind::Eri,
            Kind::ReactionField,
            Kind::AuxBasis,
        ];
        let all = if in_solvent { IN_SOLVENT } else { INPUTS };
        if self.fitting { all } else { &all[..all.len() - 1] }
    }
}

impl Edge for Fields {
    fn id(&self) -> &'static str {
        if self.fitting { "prop.raman.field.df" } else { "prop.raman.field" }
    }

    fn inputs(&self) -> &'static [Kind] {
        self.kinds(false)
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        Some(self.kinds(true))
    }

    fn output(&self) -> Kind {
        Kind::RamanSpectrum
    }

    fn inner(&self) -> &'static [Kind] {
        &[Kind::Scf, Kind::Gradient]
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        if ctx.accuracy() == Accuracy::Spectroscopic {
            return None;
        }
        let Shape::Molecule { natm, .. } = inputs[0] else { return None };
        let Shape::Scf { nbf, nocc, model, .. } = inputs[2] else { return None };
        // (Gradients from grids are not smooth enough: activities were off by a tenth and more.)
        if *model == Model::HF_SEMINUMERICAL {
            return None;
        }
        let density = Shape::Density {
            nbf: *nbf,
            nocc: *nocc,
            rank: *nocc,
            scf_iterations: RESTARTED_ITERATIONS + MORE_ITERATIONS,
        };
        let mut given: Vec<(Kind, Shape)> = self
            .kinds(inputs.iter().any(|s| matches!(s, Shape::ReactionField(_))))
            .iter()
            .zip(inputs)
            .filter(|(k, _)| **k != Kind::Frequencies)
            .map(|(k, s)| (*k, (*s).clone()))
            .collect();
        let gradient = ctx.subplan_of(*model, Kind::Gradient, &given, 13)?;
        given.retain(|(k, _)| *k != Kind::Scf);
        given.push((Kind::Density, density));
        let scf = ctx.subplan_of(*model, Kind::Scf, &given, 13)?;
        let matrices = (4 * nbf * nbf + 13 * 3 * natm) * 8;
        let own = super::dense(*nbf, 4, ctx.cores());
        let own =
            Estimate { time_s: 13.0 * own.time_s, memory_bytes: scf.memory_bytes + matrices as u64, disk_bytes: 0 };
        Some((scf.then(gradient).then(own), shape(9 * natm, *model)))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        used(&[Paper::KomornickiMcIver1979]);
        let [mol, basis, Value::Scf(r), Value::Property(Property::Vibrations(v), model), _, hcore, ..] = inputs else {
            unreachable!()
        };
        let (molecule, functions) = (mol.molecule(), basis.basis());
        let natm = molecule.natm();
        let centre = charge_centre(molecule);
        let moments = moments::dipole(functions, centre);
        let mut restart = Restart::default();
        restart.learn(molecule, functions, r);
        let given: Vec<(Kind, &Value)> = self
            .kinds(inputs.iter().any(|v| matches!(v, Value::ReactionField(_))))
            .iter()
            .copied()
            .zip(inputs.iter().copied())
            .filter(|(k, _)| *k != Kind::Frequencies)
            .collect();
        ctx.tighten(TIGHTENED);
        // The gradient in a field, but for the nuclei's part, which is linear in it.
        let mut gradient = |field: [f64; 3]| -> Result<Vec<f64>, String> {
            let solved = {
                let h = (0..3).fold(hcore.mat().clone(), |h, k| h + &moments[k] * Scale(field[k]));
                let (h, guess) = (Value::Mat(h), restart.guess(molecule, functions, true));
                let guess = Value::Guess(guess.expect("a solution to start from"));
                let mut given: Vec<(Kind, &Value)> =
                    given.iter().copied().filter(|(k, _)| ![Kind::Scf, Kind::Hcore].contains(k)).collect();
                given.extend([(Kind::Hcore, &h), (Kind::Density, &guess)]);
                ctx.run_sub(Kind::Scf, &given)?
            };
            let scf = &solved;
            let given: Vec<(Kind, &Value)> =
                given.iter().map(|&(k, v)| (k, if k == Kind::Scf { scf } else { v })).collect();
            let Value::Gradient { gradient, .. } = ctx.run_sub(Kind::Gradient, &given)? else { unreachable!() };
            let Value::Scf(solution) = scf else { unreachable!() };
            let moved = moments::dipole_derivatives(functions, natm, &solution.density(), centre);
            let field_part = moved.iter().map(|m| (0..3).map(|k| field[k] * m[k]).sum::<f64>());
            Ok(gradient.as_flattened().iter().zip(field_part).map(|(g, f)| g + f).collect())
        };
        let zero = gradient([0.0; 3])?;
        let mut pair = |field: [f64; 3]| -> Result<Vec<f64>, String> {
            let (plus, minus) = (gradient(field)?, gradient(field.map(|f| -f))?);
            Ok((0..zero.len()).map(|x| (plus[x] + minus[x] - 2.0 * zero[x]) / (FIELD * FIELD)).collect())
        };
        let along = |axes: &[usize]| std::array::from_fn(|k| if axes.contains(&k) { FIELD } else { 0.0 });
        let one = [pair(along(&[0]))?, pair(along(&[1]))?, pair(along(&[2]))?];
        // d²g/dF_i dF_j for every coordinate.
        let mut second: [[Vec<f64>; 3]; 3] = Default::default();
        for i in 0..3 {
            second[i][i] = one[i].clone();
            for j in 0..i {
                let both = pair(along(&[i, j]))?;
                let mixed: Vec<f64> = (0..both.len()).map(|x| 0.5 * (both[x] - one[i][x] - one[j][x])).collect();
                second[j][i] = mixed.clone();
                second[i][j] = mixed;
            }
        }
        let along_mode = |k: usize| -> [[f64; 3]; 3] {
            let mode = v.modes.col_as_slice(k);
            let of = |g: &Vec<f64>| -g.iter().zip(mode).map(|(g, m)| g * m).sum::<f64>();
            std::array::from_fn(|i| std::array::from_fn(|j| of(&second[i][j])))
        };
        let derivatives: Vec<_> = (0..v.wavenumbers.len()).map(along_mode).collect();
        Ok(Value::Property(Property::Raman(raman(v, &derivatives)), *model))
    }
}

/// `prop.raman.analytic` (see the module documentation).
pub struct Analytic;

impl Edge for Analytic {
    fn id(&self) -> &'static str {
        "prop.raman.analytic"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Frequencies, Kind::PolarizabilityDerivatives]
    }

    fn output(&self) -> Kind {
        Kind::RamanSpectrum
    }

    fn estimate(&self, inputs: &[&Shape], _: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [Shape::Molecule { natm, .. }, _, Shape::Property { model, .. }] = inputs else { return None };
        Some((Estimate { time_s: 1e-6, memory_bytes: 0, disk_bytes: 0 }, shape(9 * natm, *model)))
    }

    fn run(&self, inputs: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
        let [
            _,
            Value::Property(Property::Vibrations(v), model),
            Value::Property(Property::PolarizabilityDerivatives(d), _),
        ] = inputs
        else {
            unreachable!()
        };
        let along = v.modes.transpose() * d;
        let derivatives: Vec<[[f64; 3]; 3]> = (0..along.nrows())
            .map(|k| {
                let mut a = [[0.0; 3]; 3];
                for (x, &(i, j)) in PAIRS.iter().enumerate() {
                    (a[i][j], a[j][i]) = (along[(k, x)], along[(k, x)]);
                }
                a
            })
            .collect();
        Ok(Value::Property(Property::Raman(raman(v, &derivatives)), *model))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hf::Route;
    use crate::input::Request;
    use faer::Mat;

    /// A breathing sphere scatters light without a change of its polarization; without a trace it is depolarized by 3/4.
    #[test]
    fn depolarization_of_the_two_extremes() {
        let v = Vibrations { wavenumbers: vec![1.0, 2.0], modes: Mat::zeros(3, 2) };
        let sphere = [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]];
        let shear = [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let r = raman(&v, &[sphere, shear]);
        assert!((r.activities[0] / BOHR.powi(4) - 180.0).abs() < 1e-10 && r.depolarization[0].abs() < 1e-14);
        assert!((r.activities[1] / BOHR.powi(4) - 21.0).abs() < 1e-10 && (r.depolarization[1] - 0.75).abs() < 1e-14);
    }

    const ATOMS: &str = "O 0 0.03 0.1173\nH 0 0.7572 -0.4692\nH 0.1 -0.7872 -0.4392\n";

    fn spectrum(request: &Request, route: Route) -> Option<(Raman, Model)> {
        match route.solve(request, Kind::RamanSpectrum)?.unwrap().value {
            Value::Property(Property::Raman(r), model) => Some((r, model)),
            _ => panic!("another property"),
        }
    }

    /// The largest deviation of the activities relative to the strongest line, and of the depolarization ratios of all
    /// but the weakest lines.
    fn deviation(a: &Raman, b: &Raman) -> [f64; 2] {
        let largest = b.activities.iter().fold(0.0, |a: f64, b| a.max(*b));
        let of =
            |x: &[f64], y: &[f64], k: usize| if b.activities[k] > 1e-2 * largest { (x[k] - y[k]).abs() } else { 0.0 };
        let all = 0..b.activities.len();
        let activities = all.clone().map(|k| (a.activities[k] - b.activities[k]).abs() / largest).fold(0.0, f64::max);
        [activities, all.map(|k| of(&a.depolarization, &b.depolarization, k)).fold(0.0, f64::max)]
    }

    /// Every route with every energy model against differences of exact polarizabilities.
    #[test]
    #[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
    fn every_route_gives_the_raman_activities() {
        let mut failures = Vec::new();
        for (method, state) in [("rhf", "0 1"), ("uhf", "1 2"), ("rohf", "1 2")] {
            let request = crate::input::request_of(&format!("{method}/6-31g"), state, ATOMS);
            let differences = ["prop.raman.geometries"];
            let route = Route { force: &differences, ..Route::at(Accuracy::Spectroscopic) };
            let (exact, _) = spectrum(&request, route).unwrap();
            for edge in
                crate::edges(crate::input::Theory::HartreeFock).iter().filter(|e| e.output() == Kind::RamanSpectrum)
            {
                let mut applies = false;
                for hessian in HESSIANS {
                    let force = [edge.id(), hessian];
                    let route =
                        Route { force: &force, memory: 4 << 30, fitting: true, ..Route::at(Accuracy::Chemical) };
                    let Some((found, model)) = spectrum(&request, route) else { continue };
                    applies = true;
                    let [worst, _] = deviation(&found, &exact);
                    let line = format!(
                        "{force:?} {method} {model:?}: {worst:.1e} {:?} {:?}",
                        found.activities, exact.activities
                    );
                    println!("RESULT {line}");
                    if worst > 2e-3 {
                        failures.push(line);
                    }
                }
                if !applies {
                    failures.push(format!("{} {method}: applies to no case", edge.id()));
                }
            }
        }
        assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
    }

    const HESSIANS: [&str; 3] = ["hf.hess.exact.cphf", "hf.hess.df.cphf", "hf.hess.snk"];

    /// Method, charge and multiplicity, solvent, atoms.
    const IN_SOLVENTS: [(&str, &str, &str, &str); 6] = [
        ("rhf", "0 1", "water", ATOMS),
        ("rhf", "-1 1", "water", "O 0 0 0\nH 0.3 0.6 0.68\n"),
        ("uhf", "1 2", "water", ATOMS),
        ("rohf", "1 2", "n-hexane", ATOMS),
        ("uhf", "0 2", "toluene", "N 0 0.03 0.14\nH 0 0.80 -0.49\nH 0.1 -0.80 -0.47\n"),
        ("rhf", "0 1", "water", "O 0 0.70 0\nO 0 -0.70 0\nH 0.80 0.88 0.47\nH -0.80 -0.88 0.47\n"),
    ];

    /// The numerical routes against the analytic one of the same level, energy model and Hessian. (Levels have different
    /// points on the surface, and so slightly different vibrations.)
    fn numerical_routes_agree(
        cases: &[(&str, &str, &str, &str)],
        levels: &[Accuracy],
        hessians: &[&str],
        forbid: &[&str],
    ) {
        const ANALYTIC: &str = "prop.raman.analytic";
        let edges = crate::edges(crate::input::Theory::HartreeFock);
        let numerical: Vec<_> = edges
            .iter()
            .filter(|e| e.output() == Kind::RamanSpectrum)
            .map(|e| e.id())
            .filter(|id| *id != ANALYTIC)
            .collect();
        let (mut failures, mut applied) = (Vec::new(), std::collections::BTreeSet::new());
        for (method, state, solvent, atoms) in cases {
            let request = crate::input::request_of(&format!("{method}/6-31g"), state, atoms);
            let request = Request { solvent: crate::solvent::named(solvent), ..request };
            for &accuracy in levels {
                for hessian in hessians {
                    let of = |id: &str| {
                        let force = [id, hessian];
                        let fitting = accuracy != Accuracy::Spectroscopic;
                        spectrum(
                            &request,
                            Route { force: &force, forbid, memory: 4 << 30, fitting, ..Route::at(accuracy) },
                        )
                    };
                    let Some((analytic, model)) = of(ANALYTIC) else { continue };
                    for id in &numerical {
                        let Some((found, made)) = of(id) else { continue };
                        assert_eq!(made, model);
                        applied.insert(*id);
                        let [activities, ratios] = deviation(&found, &analytic);
                        // Of the strongest line, and of a ratio. (The field's errors are the same in the gas phase.)
                        let allowed = match accuracy {
                            Accuracy::Spectroscopic => [2e-5, 2e-5],
                            Accuracy::Chemical => [1e-3, 1e-3],
                            Accuracy::Screening => [6e-3, 6e-3],
                        };
                        let line = format!(
                            "{id} {hessian} {method} {state} {solvent} {accuracy:?}: {activities:.1e} {ratios:.1e}"
                        );
                        println!("RESULT {line}");
                        if activities > allowed[0] || ratios > allowed[1] {
                            failures.push(format!("{line} {:?} {:?}", found.activities, analytic.activities));
                        }
                    }
                }
            }
        }
        failures.extend(numerical.iter().filter(|id| !applied.contains(*id)).map(|id| format!("{id}: never applies")));
        assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
    }

    #[test]
    fn numerical_routes_agree_in_a_solvent() {
        numerical_routes_agree(&IN_SOLVENTS[1..2], &[Accuracy::Screening], &HESSIANS[..2], &[]);
    }

    #[test]
    #[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
    fn numerical_routes_agree_in_solvents_with_every_model() {
        use Accuracy::*;
        numerical_routes_agree(&IN_SOLVENTS, &[Screening, Chemical, Spectroscopic], &HESSIANS, &[]);
    }

    /// Whatever makes the reaction fields, also those of the steps inside.
    #[test]
    #[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
    fn numerical_routes_agree_with_every_reaction_field() {
        use Accuracy::*;
        let fields: Vec<_> = crate::edges(crate::input::Theory::HartreeFock)
            .iter()
            .filter(|e| e.output() == Kind::ReactionField)
            .map(|e| e.id())
            .collect();
        for field in &fields {
            println!("RESULT {field}");
            let others: Vec<_> = fields.iter().copied().filter(|f| f != field).collect();
            numerical_routes_agree(&IN_SOLVENTS[1..2], &[Screening, Chemical, Spectroscopic], &HESSIANS[..2], &others);
        }
    }

    /// The estimate of a numerical route has the solvent in all the calculations inside; that of the analytic one has
    /// nothing of it.
    #[test]
    fn estimates_count_the_solvent_inside() {
        let text =
            include_str!("../../tests/perf/acenes/naphthalene-cc-pvtz-energy/argo.toml").replace("cc-pvtz", "6-31g");
        let gas = Request { solvent: None, ..crate::input::parse(&text).unwrap() };
        let water = Request { solvent: crate::solvent::named("water"), ..gas.clone() };
        let edges = crate::edges(crate::input::Theory::HartreeFock);
        for id in edges.iter().filter(|e| e.output() == Kind::RamanSpectrum).map(|e| e.id()) {
            let step = |request: &Request| {
                let steering = crate::planner::Steering { force: vec![id.into()], ..Default::default() };
                let planner =
                    crate::planner::Planner::new(&edges, Accuracy::Chemical, 8 << 30, &steering).unwrap().with_cores(1);
                let shapes: Vec<_> = request.given().unwrap().iter().map(|(k, v)| (*k, v.shape())).collect();
                let plan = planner.solve(&shapes, &[Kind::RamanSpectrum]).unwrap();
                let field =
                    plan.steps.iter().find_map(|s| if let Shape::Scf { field, .. } = &s.shape { *field } else { None });
                (plan.steps.last().unwrap().estimate.time_s, field)
            };
            let ((gas, _), (wet, field)) = (step(&gas), step(&water));
            let field = field.expect("a field");
            // At least a response for each of 6 · 18 polarizabilities, or 13 gradients.
            let least = match id {
                "prop.raman.analytic" => 0.0,
                id if id.contains("geometries") => 108.0 * field.response(3, 1),
                _ => 13.0 * field.gradient(1),
            };
            println!("RESULT {id}: {gas:.2} s, in water {wet:.2} s, at least {least:.2} s more");
            assert!(wet - gas >= least, "{id}: {gas} {wet} {least}");
        }
    }
}
