//! Solves requests by chosen routes, for the tests.

use std::collections::BTreeSet;

use crate::input::{Reference, Request, Theory};
use crate::planner::{Accuracy, Kind, Planner, Steering, Value};

/// How a request is solved. `Route { force: &["hf.jk.df"], ..Route::at(accuracy) }`
#[derive(Clone, Copy)]
pub struct Route<'a> {
    pub accuracy: Accuracy,
    pub force: &'a [&'a str],
    pub forbid: &'a [&'a str],
    pub memory: u64,
    /// Solve the molecule as this reference, not as the request says.
    pub reference: Option<Reference>,
    /// Offer a fitting basis also where the request has none.
    pub fitting: bool,
    /// Add (almost) exact copies of functions to the fitting basis.
    pub fitting_copies: bool,
    /// Share of the accuracy level's commutator to which SCFs are converged, for differences of their results.
    pub tighten: f64,
}

/// The value asked for and the edges that made it.
pub struct Solution {
    pub ids: Vec<&'static str>,
    pub value: Value,
}

/// The routes to `kinds`, from the planner's list of edges.
pub fn routes_to(kinds: &[Kind]) -> Vec<&'static str> {
    routes_of(Theory::HartreeFock, kinds)
}

/// The same with this theory.
pub fn routes_of(theory: Theory, kinds: &[Kind]) -> Vec<&'static str> {
    crate::edges(theory).iter().filter(|e| kinds.contains(&e.output())).map(|e| e.id()).collect()
}

/// Those that energies with this functional can take.
pub fn routes_with(functional: &crate::xc::Functional, kinds: &[Kind]) -> Vec<&'static str> {
    let edges = crate::edges(Theory::KohnSham);
    edges.iter().filter(|e| kinds.contains(&e.output()) && e.takes(functional)).map(|e| e.id()).collect()
}

/// What is wrong with a test meant to run each of `routes` (forced, so that no change of the estimates can take
/// one out) that ran those of `used`: a route that never ran, except for those of `except`, which cannot in
/// its cases, and an exception that did run.
pub fn unused(routes: &[&'static str], used: &BTreeSet<&str>, except: &[&str]) -> Vec<String> {
    let never = routes.iter().filter(|r| !used.contains(*r) && !except.contains(r));
    let stale = except.iter().filter(|r| used.contains(*r) || !routes.contains(r));
    never.map(|r| format!("{r}: applies to no case")).chain(stale.map(|r| format!("{r}: no exception"))).collect()
}

/// Copies two of three shells of `basis`: one exactly, the other with its exponents off by 1e-8.
fn add_copies(basis: &mut crate::integrals::Basis) {
    for i in (0..basis.shells.len()).filter(|i| i % 3 < 2) {
        let mut shell = basis.shells[i].clone();
        let functions = shell.nctr * shell.ncomp();
        if i % 3 == 1 {
            shell.exps.iter_mut().for_each(|e| *e *= 1.0 + 1e-8);
        }
        shell.start = basis.nbf;
        basis.nbf += functions;
        basis.shells.push(shell);
    }
}

impl Route<'_> {
    /// The planner's choice at this accuracy.
    pub fn at(accuracy: Accuracy) -> Route<'static> {
        Route {
            accuracy,
            force: &[],
            forbid: &[],
            memory: u64::MAX,
            reference: None,
            fitting: false,
            fitting_copies: false,
            tighten: 1.0,
        }
    }

    /// `target` of `request`; `None` if there is no such plan.
    pub fn solve(&self, request: &Request, target: Kind) -> Option<Result<Solution, String>> {
        self.solve_from(request, target, None)
    }

    /// The same, the SCF starting from `guess`.
    pub fn solve_from(
        &self,
        request: &Request,
        target: Kind,
        guess: Option<super::Guess>,
    ) -> Option<Result<Solution, String>> {
        let known = guess.map(|g| (Kind::Density, Value::Guess(g))).into_iter().collect();
        let solved = self.solve_with(request, &[target], known)?;
        Some(solved.map(|(ids, mut out)| Solution { ids, value: out.remove(0).1 }))
    }

    /// All `targets` in one plan and the edges that made them, with `known` values given besides the request's:
    /// an SCF solution, for example, to calculate its derivatives by several routes.
    #[allow(clippy::type_complexity)]
    pub fn solve_with(
        &self,
        request: &Request,
        targets: &[Kind],
        known: Vec<(Kind, Value)>,
    ) -> Option<Result<(Vec<&'static str>, Vec<(Kind, Value)>), String>> {
        let edges = crate::edges(request.theory());
        let names = |ids: &[&str]| ids.iter().map(|s| s.to_string()).collect();
        let steering = Steering { force: names(self.force), forbid: names(self.forbid) };
        let planner = Planner::new(&edges, self.accuracy, self.memory, &steering).unwrap();
        let mut given = request.given().unwrap();
        if targets.contains(&Kind::Thermochemistry) && !given.iter().any(|(k, _)| *k == Kind::Conditions) {
            given.push((Kind::Conditions, Value::Conditions(request.conditions)));
        }
        given.extend(known);
        if self.fitting && !given.iter().any(|(k, _)| *k == Kind::AuxBasis) {
            let aux = crate::integrals::Basis::new(&request.molecule, crate::integrals::JKFIT).unwrap();
            given.push((Kind::AuxBasis, Value::Basis(aux)));
        }
        for (k, v) in given.iter_mut() {
            if let (Kind::AuxBasis, Value::Basis(aux), true) = (*k, &mut *v, self.fitting_copies) {
                add_copies(aux);
            }
            if let (Value::Molecule(m), Some(reference)) = (v, self.reference) {
                m.reference = reference;
            }
        }
        let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
        let plan = planner.solve(&shapes, targets).ok()?;
        let ids = plan.ids();
        Some(planner.execute_tightened(&plan, given, self.tighten).map(|out| (ids, out)))
    }

    /// The SCF solution of `request`, which there must be, and the edges that made it.
    pub fn scf(&self, request: &Request) -> (super::ScfResult, Vec<&'static str>) {
        let Solution { ids, value } = self.solve(request, Kind::Scf).expect("no such plan").unwrap();
        let Value::Scf(r) = value else { panic!("not an SCF result") };
        (*r, ids)
    }
}
