//! An energy, response or derivative of the gas phase never passes for one in solvent: every edge of the planner says
//! itself whether it takes the solvent into account.

use crate::input::{Request, parse};
use crate::planner::{Accuracy, Kind, Plan, Planner, Shape, Steering, Value};

/// A water molecule with everything any edge may want.
fn request(method: &str, solvent: &str) -> Request {
    let open = if method == "rhf" { "" } else { "multiplicity = 3\n" };
    let environment =
        if solvent.is_empty() { String::new() } else { format!("[environment]\nsolvent = \"{solvent}\"\n") };
    parse(&format!(
        "method = \"{method}\"\nbasis = \"cc-pvdz\"\n{environment}\
         [excited_states]\nmethod = \"tdhf\"\ncount = 2\n[properties]\nnmr = true\noptical_rotation = true\n\
         thermochemistry = true\nelectrostatic_potential = {{ points = [[0, 0, 3]] }}\n\
         [molecule]\n{open}xyz = \"\"\"\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n\"\"\"\n"
    ))
    .unwrap()
}

fn plan(request: &Request, force: &[&str], target: Kind) -> Result<Plan, String> {
    let edges = crate::edges();
    let steering = Steering { force: force.iter().map(|s| s.to_string()).collect(), forbid: Vec::new() };
    let planner = Planner::new(&edges, Accuracy::Chemical, 8 << 30, &steering).unwrap();
    let given = request.given().unwrap();
    let mut shapes: Vec<_> = given.iter().map(|(k, v): &(Kind, Value)| (*k, v.shape())).collect();
    shapes.push((Kind::Followed, Shape::Followed));
    planner.solve(&shapes, &[target]).map_err(|e| e.to_string())
}

/// Whatever is planned with a solvent, no step of the plan makes an energy, a response or a derivative without having
/// said that it knows of solvents. Forcing the ones that do not know gives an error.
#[test]
fn edges_that_do_not_know_solvents_refuse_them() {
    let (gas, wet) = (request("uhf", ""), request("uhf", "water"));
    let (closed_gas, closed_wet) = (request("rhf", ""), request("rhf", "water"));
    let mut refusing = 0;
    for edge in crate::edges() {
        let refuses = edge.inputs_in_solvent().is_none();
        let feels = edge.output().feels_solvent() || !edge.inner().is_empty();
        assert!(feels || !refuses, "{}: a solvent does not matter to it", edge.id());
        if !refuses {
            // Knowing of solvents means to be told of the one there is.
            let told = edge.inputs_in_solvent().unwrap();
            let through_the_solution = told.contains(&Kind::Scf) || told.contains(&Kind::Solvent);
            assert!(!feels || told != edge.inputs() || through_the_solution, "{}", edge.id());
            if edge.output() == Kind::Scf {
                assert!(told.contains(&Kind::ReactionField), "{}", edge.id());
            }
            continue;
        }
        refusing += 1;
        for (gas, wet) in [(&gas, &wet), (&closed_gas, &closed_wet)] {
            if plan(gas, &[edge.id()], edge.output()).is_err() {
                continue; // no plan with it for this molecule
            }
            assert!(plan(wet, &[edge.id()], edge.output()).is_err(), "{} is used in solvent", edge.id());
        }
    }
    println!("{refusing} edges refuse solvents");
}

/// An energy, its gradient, the orbitals, all that is made of the density alone, static polarizabilities, Raman spectra, excited
/// states and their gradients, and the optical rotation are there in a solvent.
#[test]
fn properties_are_available_in_solvents() {
    use Kind::*;
    let wet = request("uhf", "water");
    let kinds = [
        Scf,
        Gradient,
        Dipole,
        Quadrupole,
        MullikenCharges,
        HirshfeldCharges,
        MayerBondOrders,
        WibergBondOrders,
        ElectrostaticPotential,
        FieldGradients,
        SolvationFreeEnergy,
        Polarizability,
        Hyperpolarizability,
        PolarizabilityDerivatives,
        RamanSpectrum,
        Hessian,
        Frequencies,
        InfraredSpectrum,
        Thermochemistry,
        ExcitedStates,
        RelaxedState,
        StateGradient,
        MagneticField,
        DynamicResponse,
        OpticalRotation,
    ];
    for kind in kinds {
        plan(&wet, &[], kind).unwrap_or_else(|e| panic!("{kind:?}: {e}"));
    }
    // The second SCF of the free energy is planned without the reaction field, whatever the first one uses.
    let plan = plan(&wet, &[], SolvationFreeEnergy).unwrap();
    let inner = &plan.steps.last().unwrap().sub[0].1;
    assert!(inner.steps.iter().all(|s| s.kind != ReactionField && !s.inputs.contains(&ReactionField)));
    assert!(plan.steps.iter().any(|s| s.kind == Scf && s.inputs.contains(&ReactionField)));
}

/// The graph of a plan with and without the solvent in it can be drawn.
#[test]
fn plans_in_solvents_are_drawn() {
    let wet = request("rhf", "water");
    let shapes: Vec<_> = wet.given().unwrap().iter().map(|(k, v)| (*k, v.shape())).collect();
    let edges = crate::edges();
    let planner = Planner::new(&edges, Accuracy::Chemical, 8 << 30, &Steering::default()).unwrap();
    let (dot, plan) = crate::planner::graph::estimated(&planner, &shapes, &[Kind::SolvationFreeEnergy]);
    assert!(plan.is_ok() && dot.contains("inner sub-problem of solvent.free_energy"), "{dot}");
}

/// The message names what is missing, and what to do.
#[test]
fn a_solvent_that_is_not_supported_is_said_clearly() {
    for target in request("rhf", "water").targets() {
        let known = plan(&request("rhf", "water"), &[], target);
        let gas = plan(&request("rhf", ""), &[], target).unwrap();
        let Err(e) = known else { continue };
        assert!(e.contains("not available in a solvent yet") && e.contains("environment.solvent"), "{target:?}: {e}");
        let edges = crate::edges();
        let refuse = |id: &&str| edges.iter().any(|x| x.id() == *id && x.inputs_in_solvent().is_none());
        assert!(gas.ids().iter().filter(|id| refuse(id)).all(|id| e.contains(id)), "{target:?}: {e}");
    }
}
