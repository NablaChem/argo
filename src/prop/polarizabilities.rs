//! `prop.polarizability` and `prop.hyperpolarizability`: static, from the response to a uniform field
//! (`src/hf/field.rs`).

use super::{Property, charge_centre, shape};
use crate::integrals::moments;
use crate::papers::{Paper, used};
use crate::planner::{Edge, Estimate, FieldExtent, Kind, PlanCtx, RunCtx, Shape, Value};

/// α_ij = ∂μ_i/∂F_j, minus the second derivatives of the energy the response gives.
pub struct Polarizability;

impl Edge for Polarizability {
    fn id(&self) -> &'static str {
        "prop.polarizability"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::FieldResponse]
    }

    fn output(&self) -> Kind {
        Kind::Polarizability
    }

    fn estimate(&self, inputs: &[&Shape], _: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let Shape::FieldResponse { model, .. } = inputs[0] else { return None };
        Some((Estimate { time_s: 1e-6, memory_bytes: 0, disk_bytes: 0 }, shape(9, *model)))
    }

    fn run(&self, inputs: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
        let [Value::FieldResponse(r)] = inputs else { unreachable!() };
        Ok(Value::Property(Property::Polarizability(r.polarizability), r.model))
    }
}

/// β_ijk = ∂²μ_i/∂F_j∂F_k, by the 2n + 1 rule: no second-order response.
pub struct Hyperpolarizability;

impl Edge for Hyperpolarizability {
    fn id(&self) -> &'static str {
        "prop.hyperpolarizability"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis, Kind::Scf, Kind::FieldResponse]
    }

    fn output(&self) -> Kind {
        Kind::Hyperpolarizability
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let Shape::FieldResponse { nbf, channels, model, extent, .. } = inputs[3] else { return None };
        if *extent < FieldExtent::Potentials {
            return None;
        }
        let n = *nbf as f64;
        // Per channel and direction: two matrices to the orbitals' basis and two commutators; nine more of those.
        let products = (*channels * (3 * 6 + 9 * 2)) as f64;
        let serial = crate::integrals::SECONDS_PER_FLOP * products * 2.0 * n * n * n;
        let time_s = 1e-5 + crate::par::wall_time(serial, ctx.cores(), 0.6);
        Some((Estimate { time_s, memory_bytes: (20 * nbf * nbf * 8) as u64, disk_bytes: 0 }, shape(27, *model)))
    }

    fn run(&self, inputs: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, Value::Scf(r), Value::FieldResponse(response)] = inputs else { unreachable!() };
        used(&[Paper::KarnaDupuis1991]);
        let moments = moments::dipole(basis.basis(), charge_centre(mol.molecule()));
        let beta = crate::hf::field::hyperpolarizability(r, &moments, response)?;
        Ok(Value::Property(Property::Hyperpolarizability(beta), response.model))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hf::Route;
    use crate::planner::Accuracy;

    fn numbers(value: Value) -> Vec<f64> {
        match value {
            Value::Property(Property::Polarizability(a), _) => a.concat(),
            Value::Property(Property::Hyperpolarizability(b), _) => b.as_flattened().as_flattened().to_vec(),
            _ => panic!("another property"),
        }
    }

    /// Every route to the response with every J/K build it can use, for every reference, against the exact one at
    /// spectroscopic accuracy (which `prop/tests.rs` compares with PySCF).
    #[test]
    #[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
    fn every_route_gives_the_polarizabilities() {
        let edges = crate::edges(crate::input::Theory::HartreeFock);
        let of = |kind: Kind| edges.iter().filter(move |e| e.output() == kind).map(|e| e.id());
        let mut failures = Vec::new();
        let mut applied = std::collections::BTreeSet::new();
        for (method, state) in [("rhf", "0 1"), ("uhf", "1 2"), ("rohf", "1 2")] {
            let atoms = "O 0 0.03 0.1173\nH 0 0.7572 -0.4692\nH 0.1 -0.7872 -0.4392\n";
            let request = crate::input::request_of(&format!("{method}/6-31g"), state, atoms);
            for target in [Kind::Polarizability, Kind::Hyperpolarizability] {
                let exact = Route::at(Accuracy::Spectroscopic).solve(&request, target).unwrap().unwrap();
                let exact = numbers(exact.value);
                for route in of(Kind::FieldResponse) {
                    for jk in of(Kind::Jk) {
                        let force = [route, jk];
                        let route =
                            Route { force: &force, memory: 4 << 30, fitting: true, ..Route::at(Accuracy::Chemical) };
                        let Some(solution) = route.solve(&request, target) else { continue };
                        applied.extend(force);
                        let solution = solution.unwrap();
                        let Value::Property(_, model) = &solution.value else { panic!() };
                        // (The error of the fit, and that of the grids.)
                        let tolerance = match (*model, target) {
                            (crate::planner::Model::HF_EXACT, Kind::Polarizability) => 1e-4,
                            (_, Kind::Polarizability) => 2e-2,
                            (crate::planner::Model::HF_EXACT, _) => 2e-3,
                            _ => 1e-1,
                        };
                        let pairs = numbers(solution.value).into_iter().zip(&exact);
                        let worst = pairs.map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                        let line = format!("{force:?} {method} {target:?}: {worst:.1e} (tolerance {tolerance:.0e})");
                        println!("RESULT {line}");
                        if worst > tolerance {
                            failures.push(line);
                        }
                    }
                }
            }
        }
        failures
            .extend(of(Kind::FieldResponse).filter(|r| !applied.contains(r)).map(|r| format!("{r}: never applies")));
        assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
    }

    /// An atom is polarized alike in all directions and has no hyperpolarizability.
    #[test]
    fn an_atom_is_polarized_alike_in_all_directions() {
        let request = crate::input::request_of("hf/6-31++g**", "0 1", "He 0.3 0 0");
        let of = |target| numbers(Route::at(Accuracy::Spectroscopic).solve(&request, target).unwrap().unwrap().value);
        let a = of(Kind::Polarizability);
        for (i, a_i) in a.iter().enumerate() {
            let want = if i % 4 == 0 { a[0] } else { 0.0 };
            assert!((a_i - want).abs() < 1e-7 && a[0] > 0.1, "{a:?}");
        }
        assert!(of(Kind::Hyperpolarizability).iter().all(|b| b.abs() < 1e-5));
    }
}
