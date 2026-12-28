//! What a solvent adds to the first-order equations of a magnetic field, on every route of the planner, against integrals over
//! four functions. (What is made of them: `excited/light_solvent_tests.rs`.)

use faer::Mat;

use super::ScfResult;
use crate::input::{PROPERTIES, Request, request_of};
use crate::integrals::london::{self, LondonWork};
use crate::integrals::{Basis, Direct, JKFIT, Shell};
use crate::planner::{Accuracy, Kind, Planner, Steering, Value};
use crate::prop::Light;
use crate::solvent::{Speed, named};

pub(super) const PEROXIDE: &str = "O 0.0 0.7 0.05\nO 0.0 -0.7 0.0\nH 0.85 0.9 0.4\nH -0.8 -0.95 0.45\n";
/// Protonated, and chiral.
pub(super) const CATION: &str = "O 0.0 0.7 0.05\nO 0.0 -0.7 0.0\nH 0.85 0.9 0.4\nH -0.8 -0.95 0.45\nH 0.6 -1.0 0.65\n";
/// HNOH, turned about its bond.
pub(super) const RADICAL: &str = "N 0.0 0.0 0.05\nO 0.0 1.37 0.0\nH 0.95 -0.3 0.1\nH -0.4 1.6 0.8\n";

/// Method and basis, charge and multiplicity, atoms, solvent: closed and open shells, neutral and charged, in water and in
/// a solvent without a dipole.
pub(super) type Case = (&'static str, &'static str, &'static str, &'static str);
pub(super) const CASES: [Case; 4] = [
    ("rhf/6-31g", "0 1", PEROXIDE, "water"),
    ("uhf/6-31g", "0 2", RADICAL, "n-hexane"),
    ("rhf/6-31g", "1 1", CATION, "water"),
    ("uhf/6-31g", "1 2", RADICAL_CATION, "water"),
];
/// The cation of hydroxylamine, without a plane of symmetry.
pub(super) const RADICAL_CATION: &str =
    "N 0.0 0.0 0.05\nO 0.0 1.37 0.0\nH 0.95 -0.3 0.1\nH -0.4 1.6 0.8\nH -0.5 -0.5 -0.7\n";

pub(super) fn wet((model, state, atoms, solvent): (&str, &str, &str, &str), wavelengths: &[f64]) -> Request {
    let mut request = request_of(model, state, atoms);
    request.solvent = named(solvent);
    request.light = Light { wavelengths: wavelengths.to_vec(), broadening: 0.1 };
    request.properties.extend(PROPERTIES.iter().filter(|p| p.name == "optical_rotation"));
    request
}

/// `atoms` with `f` of their positions.
pub(super) fn mapped(atoms: &str, f: impl Fn([f64; 3]) -> [f64; 3]) -> String {
    let line = |l: &str| {
        let w: Vec<&str> = l.split_whitespace().collect();
        let [x, y, z] = f([1, 2, 3].map(|k| w[k].parse().unwrap()));
        format!("{} {x:.12} {y:.12} {z:.12}\n", w[0])
    };
    atoms.lines().map(line).collect()
}

pub(super) fn ids(kind: Kind) -> Vec<&'static str> {
    crate::edges(crate::input::Theory::HartreeFock).iter().filter(|e| e.output() == kind).map(|e| e.id()).collect()
}

/// `target` with the edges `force`, from the nodes `known`; `None` if there is no such plan.
pub(super) fn make(
    request: &Request,
    accuracy: Accuracy,
    force: &[&str],
    known: Vec<(Kind, Value)>,
    target: Kind,
) -> Option<Value> {
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    let steering = Steering { force: force.iter().map(|s| s.to_string()).collect(), ..Default::default() };
    let planner = Planner::new(&edges, accuracy, 4 << 30, &steering).unwrap();
    let mut given = request.given().unwrap();
    if !given.iter().any(|(k, _)| *k == Kind::AuxBasis) {
        given.push((Kind::AuxBasis, Value::Basis(Basis::new(&request.molecule, JKFIT).unwrap())));
    }
    given.extend(known);
    let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
    let plan = planner.solve(&shapes, &[target]).ok()?;
    let mut out = planner.execute(&plan, given).unwrap_or_else(|e| panic!("{force:?}: {e}"));
    Some(out.remove(0).1)
}

/// Σ_s q_s (Ω^k|φ_s) from the integrals over four functions, a charge φ_s on the surface being the square of an s function; q the
/// charges of the ground state in equilibrium, signs as for electrons.
fn magnetic_term_from_four_functions(basis: &Basis, r: &ScfResult, origin: [f64; 3]) -> [Mat<f64>; 3] {
    let field = &r.solvent.as_ref().unwrap().field;
    let q = field.solve(&(field.potentials(&[&r.density()]) - &field.nuclear), Speed::Static).charges();
    let at = |s: usize| {
        let z2 = field.cavity.zeta[s].powi(2);
        Shell {
            l: 0,
            atom: s,
            center: field.cavity.points[s],
            exps: vec![z2 / 2.0],
            nctr: 1,
            coefs: vec![(z2 / std::f64::consts::PI).powf(0.75)],
            pure: false,
            start: 0,
        }
    };
    let pairs = london::pairs(basis, origin);
    let n = basis.nbf;
    let parts = crate::par::map(field.cavity.len(), |s| {
        let one = Direct::new(&Basis { name: String::new(), shells: vec![at(s)], nbf: 1, papers: Vec::new() });
        let (mut work, mut block) = (LondonWork::default(), Vec::new());
        let mut out: [Mat<f64>; 3] = std::array::from_fn(|_| Mat::zeros(n, n));
        for p in &pairs {
            p.with(one.pair(0), &mut work, &mut block);
            for (x, v) in block.iter().enumerate() {
                let (k, i, j) = (x / (p.nfa * p.nfb), p.start_a + x / p.nfb % p.nfa, p.start_b + x % p.nfb);
                out[k][(i, j)] = q[(s, 0)] * v;
                out[k][(j, i)] = -q[(s, 0)] * v;
            }
        }
        out
    });
    std::array::from_fn(|k| parts.iter().fold(Mat::zeros(n, n), |sum, p| sum + &p[k]))
}

/// What the solvent adds to the first-order equations, on every edge and for every kind of orbitals: the integrals over
/// the field's change of the products of functions with the charges' potential, once, and nothing else. The same solution
/// without its solvent has the rest.
#[test]
fn the_magnetic_term_of_a_solvent_is_that_of_the_charges_on_its_surface() {
    check_magnetic_terms(&[(CASES[3], Accuracy::Chemical)]);
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn the_magnetic_term_of_a_solvent_is_that_of_the_charges_for_every_kind_of_orbitals() {
    check_magnetic_terms(&[
        (("rhf/6-31g*", "0 1", PEROXIDE, "water"), Accuracy::Spectroscopic),
        (("rhf/6-31g*", "1 1", CATION, "n-hexane"), Accuracy::Chemical),
        (("rohf/6-31g", "0 2", RADICAL, "water"), Accuracy::Chemical),
        (("rohf/6-31g", "0 2", RADICAL, "n-hexane"), Accuracy::Screening),
    ]);
}

fn check_magnetic_terms(cases: &[(Case, Accuracy)]) {
    let mut used = std::collections::BTreeSet::new();
    for &(case, accuracy) in cases {
        let request = wet(case, &[589.3]);
        let gas = Request { solvent: None, ..request.clone() };
        let basis = Basis::new(&request.molecule, &request.basis).unwrap();
        for id in ids(Kind::MagneticField) {
            for jk in ["hf.jk.s8", "hf.jk.df", "hf.jk.snk"] {
                let Some(scf) = make(&request, accuracy, &["hf.scf", jk], Vec::new(), Kind::Scf) else { continue };
                let Value::Scf(r) = scf else { unreachable!() };
                let dry = ScfResult { solvent: None, ..(*r).clone() };
                let of = |request: &Request, r: &ScfResult| {
                    let known = vec![(Kind::Scf, Value::Scf(Box::new(r.clone())))];
                    make(request, accuracy, &[id], known, Kind::MagneticField)
                };
                let Some(Value::MagneticField(without)) = of(&gas, &dry) else { continue };
                let Some(Value::MagneticField(with)) = of(&request, &r) else { panic!("{id} refuses solvents") };
                used.insert(id);
                let term = magnetic_term_from_four_functions(&basis, &r, with.origin);
                let (mut worst, mut largest) = (0.0f64, 0.0f64);
                for (c, (orbitals, no)) in r.channels().into_iter().enumerate() {
                    for (k, term) in term.iter().enumerate() {
                        let (cv, co) = (orbitals.subcols(no, orbitals.ncols() - no), orbitals.subcols(0, no));
                        let expected = cv.transpose() * term * co;
                        largest = largest.max(expected.norm_max());
                        worst = worst.max((&with.right[c][k] - &without.right[c][k] - &expected).norm_max());
                    }
                }
                println!("RESULT {id} {} {} {accuracy:?}: {worst:.1e} of {largest:.1e}", case.0, case.3);
                assert!(worst < 1e-10 && largest > 1e-3, "{id} {case:?}: {worst:e} of {largest:e}");
            }
        }
    }
    assert_eq!(used.len(), ids(Kind::MagneticField).len(), "{used:?}");
}
