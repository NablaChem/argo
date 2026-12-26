//! Solves requests by chosen routes, for the tests.

use crate::input::{Reference, Request};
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
}

/// The value asked for and the edges that made it.
pub struct Solution {
    pub ids: Vec<&'static str>,
    pub value: Value,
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
        let edges = crate::edges();
        let names = |ids: &[&str]| ids.iter().map(|s| s.to_string()).collect();
        let steering = Steering { force: names(self.force), forbid: names(self.forbid) };
        let planner = Planner::new(&edges, self.accuracy, self.memory, &steering).unwrap();
        let mut given = request.given().unwrap();
        if target == Kind::Thermochemistry && !given.iter().any(|(k, _)| *k == Kind::Conditions) {
            given.push((Kind::Conditions, Value::Conditions(request.conditions)));
        }
        given.extend(guess.map(|g| (Kind::Density, Value::Guess(g))));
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
        let plan = planner.solve(&shapes, &[target]).ok()?;
        let ids = plan.ids();
        Some(planner.execute(&plan, given).map(|mut out| Solution { ids, value: out.remove(0).1 }))
    }

    /// The SCF solution of `request`, which there must be, and the edges that made it.
    pub fn scf(&self, request: &Request) -> (super::ScfResult, Vec<&'static str>) {
        let Solution { ids, value } = self.solve(request, Kind::Scf).expect("no such plan").unwrap();
        let Value::Scf(r) = value else { panic!("not an SCF result") };
        (*r, ids)
    }
}
