//! An energy, response or derivative of the gas phase never passes for one in solvent: every edge of the planner says
//! itself whether it takes the solvent into account.

use crate::input::{Request, parse};
use crate::planner::{Accuracy, Edge, Estimate, Kind, Plan, PlanCtx, Planner, RunCtx, Shape, Steering, Value};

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
    plan_with(&crate::edges(crate::input::Theory::HartreeFock), request, force, target)
}

fn plan_with(edges: &[Box<dyn Edge>], request: &Request, force: &[&str], target: Kind) -> Result<Plan, String> {
    let steering = Steering { force: force.iter().map(|s| s.to_string()).collect(), forbid: Vec::new() };
    let planner = Planner::new(edges, Accuracy::Chemical, 8 << 30, &steering).unwrap();
    let given = request.given().unwrap();
    let mut shapes: Vec<_> = given.iter().map(|(k, v): &(Kind, Value)| (*k, v.shape())).collect();
    shapes.push((Kind::Followed, Shape::Followed));
    planner.solve(&shapes, &[target]).map_err(|e| e.to_string())
}

/// Every edge that makes an energy, a response or a derivative says itself that it knows of solvents, and is told of the
/// one there is. (One that does not would refuse, by default: see below.)
#[test]
fn every_edge_knows_of_solvents() {
    for edge in crate::edges(crate::input::Theory::HartreeFock) {
        let told = edge.inputs_in_solvent().unwrap_or_else(|| panic!("{} refuses solvents", edge.id()));
        let feels = edge.output().feels_solvent() || !edge.inner().is_empty();
        let through_the_solution = told.contains(&Kind::Scf) || told.contains(&Kind::Solvent);
        assert!(!feels || told != edge.inputs() || through_the_solution, "{}", edge.id());
        if edge.output() == Kind::Scf {
            assert!(told.contains(&Kind::ReactionField), "{}", edge.id());
        }
    }
}

/// An edge that says nothing about solvents.
struct Unaware(Box<dyn Edge>);

impl Edge for Unaware {
    fn id(&self) -> &'static str {
        self.0.id()
    }
    fn inputs(&self) -> &'static [Kind] {
        self.0.inputs()
    }
    fn output(&self) -> Kind {
        self.0.output()
    }
    fn inner(&self) -> &'static [Kind] {
        self.0.inner()
    }
    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        self.0.estimate(inputs, ctx)
    }
    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        self.0.run(inputs, ctx)
    }
}

/// Edges that make an energy, a response or a derivative without having said that they know of solvents are not used in
/// one, forced or not, and the message names them and what to do.
#[test]
fn edges_that_do_not_know_solvents_refuse_them() {
    for (kind, target) in [
        (Kind::MagneticResponse, Kind::NmrShieldings),
        (Kind::FieldResponse, Kind::Polarizability),
        (Kind::Gradient, Kind::Gradient),
        (Kind::Scf, Kind::Dipole),
    ] {
        let unaware = |e: Box<dyn Edge>| if e.output() == kind { Box::new(Unaware(e)) as Box<dyn Edge> } else { e };
        let edges: Vec<Box<dyn Edge>> =
            crate::edges(crate::input::Theory::HartreeFock).into_iter().map(unaware).collect();
        for method in ["rhf", "uhf"] {
            let (gas, wet) = (request(method, ""), request(method, "water"));
            let used = plan_with(&edges, &gas, &[], target).unwrap();
            let e = plan_with(&edges, &wet, &[], target).err().unwrap_or_else(|| panic!("{kind:?} in a solvent"));
            assert!(e.contains("not available in a solvent yet") && e.contains("environment.solvent"), "{kind:?}: {e}");
            let makes = |id: &&&str| edges.iter().any(|x| x.id() == **id && x.output() == kind);
            assert!(used.ids().iter().filter(makes).all(|id| e.contains(id)), "{kind:?}: {e}");
            for edge in edges.iter().filter(|e| e.output() == kind) {
                assert!(plan_with(&edges, &wet, &[edge.id()], target).is_err(), "{} is used in solvent", edge.id());
            }
        }
    }
}

/// Everything argo can calculate is there in a solvent.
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
        MagneticResponse,
        NmrShieldings,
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
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    let planner = Planner::new(&edges, Accuracy::Chemical, 8 << 30, &Steering::default()).unwrap();
    let (dot, plan) = crate::planner::graph::estimated(&planner, &shapes, &[Kind::SolvationFreeEnergy]);
    assert!(plan.is_ok() && dot.contains("inner sub-problem of solvent.free_energy"), "{dot}");
}

/// What follows from a Hessian alone does not know of solvents: with the same energy and second derivatives,
/// frequencies and thermochemistry are the same to the last digit, whatever the molecule is in.
#[test]
fn what_is_made_of_a_hessian_does_not_know_the_solvent() {
    let steering = Steering::default();
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    let planner = Planner::new(&edges, Accuracy::Chemical, 8 << 30, &steering).unwrap();
    let (gas, wet) = (request("rhf", ""), request("rhf", "water"));
    let solve = |given: Vec<(Kind, Value)>, targets: &[Kind]| {
        let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
        let plan = planner.solve(&shapes, targets).unwrap();
        let steps = plan.ids();
        (planner.execute(&plan, given).unwrap(), steps)
    };
    let copy = |v: &Value| match v {
        Value::Scf(r) => Value::Scf(r.clone()),
        Value::Gradient { energy, gradient, model } => {
            Value::Gradient { energy: *energy, gradient: gradient.clone(), model: *model }
        }
        Value::Hessian { energy, hessian, dipole, model } => {
            Value::Hessian { energy: *energy, hessian: hessian.clone(), dipole: dipole.clone(), model: *model }
        }
        _ => unreachable!(),
    };
    for source in [&gas, &wet] {
        let (made, _) = solve(source.given().unwrap(), &[Kind::Scf, Kind::Gradient, Kind::Hessian]);
        let results = [&gas, &wet].map(|around| {
            // (Conditions of the gas phase: the standard state is a choice of the input.)
            let mut given = Request { conditions: gas.conditions, ..around.clone() }.given().unwrap();
            given.extend(made.iter().map(|(kind, v)| (*kind, copy(v))));
            let (found, steps) = solve(given, &[Kind::Frequencies, Kind::Thermochemistry]);
            assert_eq!(steps, ["prop.frequencies", "prop.thermochemistry"]);
            let shown = |(_, v): &(Kind, Value)| match v {
                Value::Property(p, _) => format!("{p:?}"),
                _ => unreachable!(),
            };
            found.iter().map(shown).collect::<Vec<String>>()
        });
        assert_eq!(results[0], results[1]);
    }
}
