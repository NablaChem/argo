//! The place of a functional in SCFs, responses and derivatives, with one that is made up: a polynomial of the
//! electrons' kinetic energy t = tr D T and that of the spin density m = tr (D_α − D_β) T,
//!
//! E_xc = g t³/3 + s m² t/2.
//!
//! It is not quadratic in the density, its potentials are not linear, and all its derivatives are known, so what the
//! shared code makes of a functional is tested apart from grids.

use std::sync::Arc;

use faer::{Mat, Scale};

use super::determinant::{Determinant, Known, Surroundings};
use super::linalg::dot;
use super::orbitals::{Orbitals, largest};
use super::scf_df_refined::{self, DfRefined};
use super::scf_grid_refined::{DfGridRefined, GridRefined};
use super::{Scf, ScfResult, exact_jk};
use crate::input::{Molecule, Request};
use crate::integrals::{Basis, kinetic};
use crate::ks::{KohnSham, XcField, XcKernel};
use crate::planner::{Accuracy, Edge, Estimate, Kind, PlanCtx, Planner, RunCtx, Shape, Steering, Value};
use crate::prop::Property;
use crate::xc::matrices::{Change, Electrons, Xc};
use crate::xc::{Functional, Mix};

/// All tests here are in this basis set.
const BASIS: &str = "6-31g";
const G: f64 = 3e-6;
const S: f64 = 2e-4;

/// The functional for a molecule.
#[derive(Debug)]
pub(super) struct Toy {
    functional: &'static Functional,
    mol: Molecule,
    t: Mat<f64>,
}

#[derive(Debug)]
struct Kernel {
    /// The second derivatives with respect to t and m: tt, tm, mm.
    second: [f64; 3],
    t: Mat<f64>,
}

/// +1 for α and the electrons of a closed shell, −1 for β.
fn sign(channel: usize) -> f64 {
    1.0 - 2.0 * channel as f64
}

/// t and m.
fn moments(d: &[Mat<f64>], t: &Mat<f64>) -> [f64; 2] {
    let of: Vec<f64> = d.iter().map(|d| dot(d, t)).collect();
    [of.iter().sum(), if let [a, b] = of[..] { a - b } else { 0.0 }]
}

fn densities(electrons: Electrons) -> Vec<Mat<f64>> {
    match electrons {
        Electrons::Matrices(d) => d.to_vec(),
        Electrons::Orbitals(c) => c.iter().map(|x| x * x.transpose() * Scale(2.0 / c.len() as f64)).collect(),
    }
}

/// Derivatives of E_xc with respect to t and m.
fn first([t, m]: [f64; 2]) -> [f64; 2] {
    [G * t * t + 0.5 * S * m * m, S * m * t]
}

impl Toy {
    pub(super) fn new(mol: &Molecule, functional: &'static Functional) -> Arc<dyn XcField> {
        Arc::new(Toy::of(mol, functional))
    }

    pub(super) fn of(mol: &Molecule, functional: &'static Functional) -> Toy {
        let t = kinetic(&Basis::new(mol, BASIS).unwrap());
        Toy { functional, mol: mol.clone(), t }
    }

    /// Energy and potentials.
    pub(super) fn evaluate(&self, electrons: Electrons) -> Xc {
        let d = densities(electrons);
        let [t, m] = moments(&d, &self.t);
        let [dt, dm] = first([t, m]);
        let potentials = (0..d.len()).map(|c| &self.t * Scale(dt + sign(c) * dm)).collect();
        Xc { energy: G * t.powi(3) / 3.0 + 0.5 * S * m * m * t, electrons: Vec::new(), potentials }
    }
}

impl XcField for Toy {
    fn functional(&self) -> &'static Functional {
        self.functional
    }

    fn kernel(&self, electrons: Electrons, change: Change) -> Result<Arc<dyn XcKernel>, String> {
        let [t, m] = moments(&densities(electrons), &self.t);
        let second = match change {
            Change::Density => [2.0 * G * t, S * m, S * t],
            Change::Spin => [S * t, 0.0, 0.0],
        };
        Ok(Arc::new(Kernel { second, t: self.t.clone() }))
    }

    fn gradient(&self, electrons: Electrons) -> Result<Vec<f64>, String> {
        let d = densities(electrons);
        let [dt, dm] = first(moments(&d, &self.t));
        let of = |x: usize| {
            let [t, m] = moments(&d, &self.derivative(x));
            dt * t + dm * m
        };
        Ok((0..3 * self.mol.natm()).map(of).collect())
    }

    fn second_derivatives(
        &self,
        electrons: Electrons,
        fock: &mut dyn FnMut(usize, Vec<Mat<f64>>),
    ) -> Result<Mat<f64>, String> {
        let d = densities(electrons);
        let [t, m] = moments(&d, &self.t);
        let [dt, dm] = first([t, m]);
        let [tt, tm, mm] = [2.0 * G * t, S * m, S * t];
        let nx = 3 * self.mol.natm();
        let firsts: Vec<Mat<f64>> = (0..nx).map(|x| self.derivative(x)).collect();
        let along: Vec<[f64; 2]> = firsts.iter().map(|f| moments(&d, f)).collect();
        for (x, (tx, [t, m])) in firsts.iter().zip(&along).enumerate() {
            let of = |c: usize| {
                tx * Scale(dt + sign(c) * dm) + &self.t * Scale(tt * t + tm * m + sign(c) * (tm * t + mm * m))
            };
            fock(x, (0..d.len()).map(of).collect());
        }
        let h = Mat::from_fn(nx, nx, |x, y| {
            let ([tx, mx], [ty, my]) = (along[x], along[y]);
            let [t, m] = moments(&d, &five_points(|h| self.displaced(x, h).derivative(y)));
            dt * t + dm * m + tt * tx * ty + tm * (tx * my + mx * ty) + mm * mx * my
        });
        Ok(h)
    }
}

/// The derivative of `of` at 0.
fn five_points(of: impl Fn(f64) -> Mat<f64>) -> Mat<f64> {
    let h = 1e-2;
    ((of(h) - of(-h)) * Scale(8.0) - (of(2.0 * h) - of(-2.0 * h))) * Scale(1.0 / (12.0 * h))
}

impl Toy {
    /// With coordinate x moved by h.
    fn displaced(&self, x: usize, h: f64) -> Toy {
        let mut mol = self.mol.clone();
        mol.coords_bohr[x / 3][x % 3] += h;
        Toy::of(&mol, self.functional)
    }

    /// ∂T/∂x.
    fn derivative(&self, x: usize) -> Mat<f64> {
        five_points(|h| self.displaced(x, h).t)
    }
}

impl XcKernel for Kernel {
    fn of_matrices(&self, changes: &[Vec<Mat<f64>>]) -> Vec<Vec<Mat<f64>>> {
        let of = |d: &Vec<Mat<f64>>| {
            let ([t, m], [tt, tm, mm]) = (moments(d, &self.t), self.second);
            (0..d.len()).map(|c| &self.t * Scale(tt * t + tm * m + sign(c) * (tm * t + mm * m))).collect()
        };
        changes.iter().map(of).collect()
    }

    fn of_orbitals(&self, c: &[Mat<f64>], xs: &[Vec<Mat<f64>>]) -> Vec<Vec<Mat<f64>>> {
        let change = |(x, c): (&Mat<f64>, &Mat<f64>)| x * c.transpose() + c * x.transpose();
        let changes: Vec<Vec<_>> = xs.iter().map(|x| x.iter().zip(c).map(change).collect()).collect();
        let columns = |v: Vec<Mat<f64>>| v.iter().zip(c).map(|(v, c)| v * c).collect();
        self.of_matrices(&changes).into_iter().map(columns).collect()
    }
}

/// The SCFs with a functional: those of Hartree-Fock with it among their inputs.
#[derive(Clone, Copy, PartialEq)]
enum ToyScf {
    Any,
    DfRefined,
    DfRefinedGrid,
    GridRefined,
}

const SCFS: [ToyScf; 4] = [ToyScf::Any, ToyScf::DfRefined, ToyScf::DfRefinedGrid, ToyScf::GridRefined];

impl ToyScf {
    fn hartree_fock(self) -> &'static dyn Edge {
        match self {
            ToyScf::Any => &Scf,
            ToyScf::DfRefined => &DfRefined,
            ToyScf::DfRefinedGrid => &DfGridRefined,
            ToyScf::GridRefined => &GridRefined,
        }
    }

    fn with(kinds: &[Kind]) -> &'static [Kind] {
        Vec::leak([kinds, &[Kind::Functional]].concat())
    }
}

impl Edge for ToyScf {
    fn id(&self) -> &'static str {
        match self {
            ToyScf::Any => "toy.scf",
            ToyScf::DfRefined => "toy.scf.df_refined",
            ToyScf::DfRefinedGrid => "toy.scf.df_refined.grid",
            ToyScf::GridRefined => "toy.scf.grid_refined",
        }
    }

    fn inputs(&self) -> &'static [Kind] {
        ToyScf::with(self.hartree_fock().inputs())
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        self.hartree_fock().inputs_in_solvent().map(ToyScf::with)
    }

    fn output(&self) -> Kind {
        Kind::Scf
    }

    fn inner(&self) -> &'static [Kind] {
        &[Kind::Jk]
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        self.variants(inputs, ctx).into_iter().next()
    }

    fn variants(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Vec<(Estimate, Shape)> {
        self.hartree_fock().variants(inputs, ctx)
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let Some(Value::Functional(f)) = inputs.last() else { unreachable!() };
        let toy = Toy::of(inputs[0].molecule(), f);
        let build = |_: &mut RunCtx, e: Electrons| Ok(toy.evaluate(e));
        let field = Toy::new(inputs[0].molecule(), f);
        let xc = Some(KohnSham { field: &field, build: &build, coarse: None });
        match self {
            ToyScf::Any => Scf::run_with(inputs, ctx, xc),
            ToyScf::DfRefined => scf_df_refined::refine(inputs, ctx, None, xc),
            ToyScf::DfRefinedGrid => DfGridRefined::run_with(inputs, ctx, xc),
            ToyScf::GridRefined => GridRefined::run_with(inputs, ctx, xc),
        }
    }
}

/// A functional of this name with the share `exchange` of exact exchange. (What it is made of does not matter here.)
fn functional(exchange: f64) -> &'static Functional {
    let mut f = Functional::new(&Mix::Shorthand("pbe".into())).unwrap();
    f.exact_exchange = exchange;
    Box::leak(Box::new(f))
}

const WATER: &str = "O 0 0.02 0.1173\nH 0 0.7572 -0.4692\nH 0.1 -0.7572 -0.4692\n";
const CASES: [(&str, &str); 4] = [("rhf", "0 1"), ("uhf", "0 1"), ("uhf", "1 2"), ("rohf", "1 2")];

fn request(method: &str, state: &str, solvent: bool, atoms: &str) -> Request {
    let text = crate::input::text_of(&format!("{method}/{BASIS}"), state, atoms);
    crate::input::parse(&if solvent { format!("environment.solvent = \"water\"\n{text}") } else { text }).unwrap()
}

/// `targets` with the functional, by the edges `force`; `None` if there is no such plan.
fn solve(
    request: &Request,
    f: &'static Functional,
    accuracy: Accuracy,
    force: &[&str],
    target: Kind,
) -> Option<Result<Value, String>> {
    solve_in_field(request, f, accuracy, force, target, [0.0; 3])
}

/// [`solve`] with a uniform field.
fn solve_in_field(
    request: &Request,
    f: &'static Functional,
    accuracy: Accuracy,
    force: &[&str],
    target: Kind,
    field: [f64; 3],
) -> Option<Result<Value, String>> {
    let mut edges = crate::edges(crate::input::Theory::HartreeFock);
    edges.extend(SCFS.map(|e| Box::new(e) as Box<dyn Edge>));
    if force.contains(&"test.products") {
        edges.push(Box::new(super::solvent_tests::Products));
    }
    let basis = Basis::new(&request.molecule, BASIS).unwrap();
    let moments = crate::integrals::moments::dipole(&basis, crate::prop::charge_centre(&request.molecule));
    let hcore = crate::integrals::hcore(&request.molecule, &basis);
    let hcore = moments.iter().zip(field).fold(hcore, |h, (m, f)| h + m * Scale(f));
    let given = || {
        let mut given = request.given().unwrap();
        given.push((Kind::Hcore, Value::Mat(hcore.clone())));
        given.retain(|(k, _)| *k != Kind::AuxBasis);
        given.push((Kind::AuxBasis, Value::Basis(Basis::new(&request.molecule, crate::integrals::JKFIT).unwrap())));
        given.push((Kind::Functional, Value::Functional(f)));
        given
    };
    let shapes: Vec<_> = given().iter().map(|(k, v)| (*k, v.shape())).collect();
    let steering = Steering { force: force.iter().map(|f| f.to_string()).collect(), ..Default::default() };
    let planner = Planner::new(&edges, accuracy, 4 << 30, &steering).unwrap();
    let plan = planner.solve(&shapes, &[target]).ok()?;
    Some(planner.execute(&plan, given()).map(|mut out| out.remove(0).1))
}

fn scf(request: &Request, f: &'static Functional, accuracy: Accuracy, force: &[&str]) -> Option<ScfResult> {
    let Value::Scf(r) = solve(request, f, accuracy, force, Kind::Scf)?.unwrap() else { unreachable!() };
    Some(*r)
}

/// Energy of the densities of `r` and the largest element of its gradient with respect to rotations, from four-index
/// integrals and the functional at these densities alone.
fn anew(request: &Request, r: &ScfResult, f: &'static Functional) -> (f64, f64) {
    let basis = Basis::new(&request.molecule, BASIS).unwrap();
    let toy = Toy::of(&request.molecule, f);
    let field = Toy::new(&request.molecule, f);
    let build = |_: &mut RunCtx, e: Electrons| Ok(toy.evaluate(e));
    let h = crate::integrals::hcore(&request.molecule, &basis);
    let xc = Some(KohnSham { field: &field, build: &build, coarse: None });
    let around = Surroundings::new(&h, r.solvent.as_ref().map(|s| &s.field), xc);
    let nocc: Vec<usize> = r.channels().iter().map(|c| c.1).collect();
    let det = Determinant::new(&request.molecule, &around, &nocc);
    let d = r.densities();
    let whole = |(j, k)| (j, (f.exact_exchange != 0.0).then_some(k));
    let jk = det.build(&d, |d| Ok(d.iter().map(|d| whole(exact_jk(&basis, d))).collect())).unwrap();
    let known = Known { xc: Some(toy.evaluate(Electrons::Matrices(&d))), d, jk, exact: None };
    let focks = det.focks(&known);
    let sets = [&r.mo_coeff].into_iter().chain(r.beta.as_ref().map(|b| &b.1)).collect();
    (det.total(&known, &focks), largest(&Orbitals::new(sets, &nocc, &focks).gradient()))
}

/// Every way to make J, K and the solution gives the energy of its densities, with the functional's, and ends where
/// that is stationary: the potentials are those of the last density, not a sum over changes, and there is only as much
/// exact exchange as asked for.
fn check_every_scf(jks: &[&'static str], calculations: &[(f64, bool, (&str, &str))]) {
    let scfs = SCFS.map(|e| e.id());
    let mut used = std::collections::BTreeSet::new();
    let mut failures = Vec::new();
    for &(exchange, solvent, (method, state)) in calculations {
        let f = functional(exchange);
        let request = request(method, state, solvent, WATER);
        for (accuracy, allowed) in [(Accuracy::Spectroscopic, 1e-9), (Accuracy::Chemical, 2e-8)] {
            let first = scf(&request, f, accuracy, &["toy.scf", "hf.jk.direct"]).unwrap();
            for force in jks.iter().map(|jk| ["toy.scf", jk]).chain(scfs[1..].iter().map(|s| [s, "hf.jk.direct"])) {
                let Some(r) = scf(&request, f, accuracy, &force) else { continue };
                used.extend(force);
                let exact = r.model.repulsion == crate::planner::Repulsion::Exact;
                let off = r.energy - first.energy;
                let parts = r.e_one
                    + r.e_two
                    + r.enuc
                    + r.xc.as_ref().unwrap().energy
                    + r.solvent.as_ref().map_or(0.0, |s| s.electrostatic + s.field.cds);
                let (energy, gradient) = anew(&request, &r, f);
                let line = format!(
                    "{force:?} {exchange} {method} {state} {accuracy:?}: {off:+.1e} from the first, {:+.1e} anew, \
                         gradient {gradient:.1e}",
                    r.energy - energy
                );
                println!("RESULT {line}");
                // (Fitting and grids change the energy.)
                let allowed = if exact { allowed } else { 3e-4 };
                let stationary = !exact || gradient < 10.0 * accuracy.scf_gradient();
                let same = !exact || (r.energy - energy).abs() < allowed;
                if off.abs() > allowed || !stationary || !same || (parts - r.energy).abs() > 1e-10 {
                    failures.push(line);
                }
                assert_eq!(r.model.functional, Some(f));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
    let never: Vec<_> = jks.iter().chain(&scfs).filter(|id| !used.contains(**id)).collect();
    assert!(never.is_empty(), "never used: {never:?}");
}

#[test]
fn every_scf_solves_for_the_energy_with_the_functional() {
    check_every_scf(&["hf.jk.direct", "hf.jk.df"], &[(0.0, false, CASES[2]), (0.3, true, CASES[0])]);
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn every_scf_solves_for_the_energy_with_the_functional_on_every_route() {
    let all = |(exchange, solvent)| CASES.map(|case| (exchange, solvent, case));
    check_every_scf(&super::routes::routes_to(&[Kind::Jk]), &[(0.0, false), (0.3, true)].map(all).concat());
}

/// A closed shell has the same energy with one channel and with two, and unlike Hartree-Fock's.
#[test]
fn closed_shells_have_the_same_energy_as_open_ones() {
    let f = functional(0.0);
    let of = |method| scf(&request(method, "0 1", false, WATER), f, Accuracy::Spectroscopic, &["toy.scf"]).unwrap();
    let (one, two) = (of("rhf"), of("uhf"));
    assert!((one.energy - two.energy).abs() < 1e-9, "{} {}", one.energy, two.energy);
    assert!(one.xc.unwrap().energy > 0.1);
}

/// Second-order steps from an early iteration end at the solution of DIIS: energy differences, gradients and responses
/// belong together. On grids the steps are by changes of the density.
#[test]
fn second_order_steps_reach_the_solution_of_diis() {
    use super::second_order::tests::{steps_made, with_stall};
    // (Distorted as in no other test, see `STALLS`.)
    let water = "O 0 0.013 0.1173\nH 0 0.7572 -0.4692\nH 0.119 -0.7572 -0.4692\n";
    for (exchange, jk, accuracy, allowed) in [
        (0.0, "hf.jk.direct", Accuracy::Spectroscopic, 1e-9),
        (0.3, "hf.jk.df", Accuracy::Chemical, 1e-9),
        (0.3, "hf.jk.snk", Accuracy::Chemical, 5e-5),
    ] {
        let f = functional(exchange);
        for (method, state) in CASES {
            let request = request(method, state, false, water);
            let enuc = request.molecule.nuclear_repulsion();
            let of = || scf(&request, f, accuracy, &["toy.scf", jk]).unwrap().energy;
            let diis = of();
            steps_made(enuc);
            let (newton, unconverged) = with_stall(enuc, 3, of);
            let (steps, products) = steps_made(enuc);
            println!("RESULT {jk} {method} {state}: {:+.1e}, {steps} steps, {products} products", newton - diis);
            assert!((newton - diis).abs() < allowed, "{jk} {method} {state}: {newton} {diis}");
            assert!(unconverged == 0 && (1..24).contains(&steps), "{jk} {method} {state}: {steps} steps");
        }
    }
}

/// Products with the orbital Hessian are differences of the gradient, by every way to make them.
#[test]
fn products_of_the_orbital_hessian_contain_the_functional() {
    for (exchange, solvent) in [(0.0, false), (0.3, false), (0.3, true)] {
        let f = functional(exchange);
        for (method, state) in CASES {
            let request = request(method, state, solvent, WATER);
            for (jk, accuracy) in [("hf.jk.df", Accuracy::Chemical), ("hf.jk.s8", Accuracy::Spectroscopic)] {
                solve(&request, f, accuracy, &["test.products", "toy.scf", jk], Kind::Dipole).unwrap().unwrap();
            }
        }
    }
}

/// Energy changes of steps of any size: of large ones they are the differences of the energies, and of small ones they
/// still have the digits these have lost.
#[test]
fn changes_of_the_energy_keep_their_digits() {
    let f = functional(0.3);
    for (method, state) in CASES {
        let request = request(method, state, false, WATER);
        let r = scf(&request, f, Accuracy::Spectroscopic, &["toy.scf"]).unwrap();
        let basis = Basis::new(&request.molecule, BASIS).unwrap();
        let toy = Toy::of(&request.molecule, f);
        let field = Toy::new(&request.molecule, f);
        let build = |_: &mut RunCtx, e: Electrons| Ok(toy.evaluate(e));
        let h = crate::integrals::hcore(&request.molecule, &basis);
        let around = Surroundings::new(&h, None, Some(KohnSham { field: &field, build: &build, coarse: None }));
        let nocc: Vec<usize> = r.channels().iter().map(|c| c.1).collect();
        let det = Determinant::new(&request.molecule, &around, &nocc);
        let cs: Vec<Mat<f64>> = [&r.mo_coeff].into_iter().chain(r.beta.as_ref().map(|b| &b.1)).cloned().collect();
        let known = |cs: &[Mat<f64>]| {
            let d = det.densities(cs);
            let jk = det
                .build(&d, |d| Ok(d.iter().map(|d| exact_jk(&basis, d)).map(|(j, k)| (j, Some(k))).collect()))
                .unwrap();
            let known = Known { xc: Some(toy.evaluate(Electrons::Matrices(&d))), d, jk, exact: None };
            let f = det.focks(&known);
            (known, f)
        };
        let (from, f_from) = known(&cs);
        let o = Orbitals::new(cs.iter().collect(), &nocc, &f_from);
        let kappa = o.rotation(|s, p, q| ((s * 5 + p * 7 + q * 13) as f64 * 0.37).sin());
        let o = det.respond(o).unwrap();
        // E(κ) = E + 2 g·κ + κ·Aκ at the solution.
        let v = {
            let basis = &basis;
            let u = o.rotation_columns(&kappa);
            let jk = o.densities(&u).into_iter().map(|d| d.map(|d| exact_jk(basis, &d)).map(|(j, k)| (j, Some(k))));
            let mut v = vec![o.response(jk.collect())];
            o.add_response(&[u], &mut v);
            v.remove(0)
        };
        let curvature = super::orbitals::dot(&kappa, &o.hessian(&kappa, &v));
        let slope = 2.0 * super::orbitals::dot(&kappa, &o.gradient());
        for step in [1e-1, 1e-2, 1e-4, 1e-6] {
            let (c, change) = det.step(&cs, &super::orbitals::scaled(&kappa, step));
            let (to, f_to) = known(&c);
            let made = det.change(&change, (&from, &f_from), (&to, &f_to));
            let difference = det.total(&to, &f_to) - det.total(&from, &f_from);
            let model = slope * step + curvature * step * step;
            println!("RESULT {method} {state} {step:.0e}: {made:.6e}, difference {difference:.6e}, model {model:.6e}");
            assert!((made - difference).abs() < 1e-11, "{method} {state} {step}");
            if step <= 1e-4 {
                assert!((made - model).abs() < 1e-2 * model.abs(), "{method} {state} {step}: {made:e} {model:e}");
            }
        }
    }
}

/// Polarizabilities are the slopes of dipoles in a field on every route.
#[test]
fn polarizabilities_contain_the_functional() {
    use super::solvent_tests::{along, furthest, slope};
    for (exchange, solvent, (method, state)) in
        [(0.0, false, CASES[0]), (0.3, true, CASES[0]), (0.3, false, CASES[2]), (0.0, true, CASES[3])]
    {
        let (f, request) = (functional(exchange), request(method, state, solvent, WATER));
        for (route, jk, accuracy) in [
            ("hf.resp.field.jk", "hf.jk.direct", Accuracy::Spectroscopic),
            ("hf.resp.field.direct", "hf.jk.direct", Accuracy::Spectroscopic),
            ("hf.resp.field.df", "hf.jk.df", Accuracy::Chemical),
        ] {
            let of = |target, field| {
                let force: &[&str] = if target == Kind::Dipole { &["toy.scf", jk] } else { &["toy.scf", jk, route] };
                let value = solve_in_field(&request, f, accuracy, force, target, field).unwrap().unwrap();
                match value {
                    Value::Property(Property::Dipole { value, .. }, _) => value.to_vec(),
                    Value::Property(Property::Polarizability(a), _) => a.concat(),
                    _ => unreachable!(),
                }
            };
            let off = furthest(&along(&of(Kind::Polarizability, [0.0; 3])), &slope(|field| of(Kind::Dipole, field)));
            println!("RESULT {route} {exchange} {solvent} {method} {state}: {off:.1e}");
            assert!(off < if accuracy == Accuracy::Spectroscopic { 2e-5 } else { 2e-3 }, "{route} {method} {state}");
        }
    }
}

/// Derivatives are differences along a direction in which all atoms move, by every route: gradients of energies, Hessians
/// of gradients. (`cases` of the share of exact exchange, a solvent and a method.)
fn check_derivatives(cases: &[(f64, bool, (&str, &str))], routes: &[&'static str]) -> Vec<&'static str> {
    let mut used = Vec::new();
    let mut wrong = Vec::new();
    for &(exchange, solvent, (method, state)) in cases {
        let (f, request) = (functional(exchange), request(method, state, solvent, WATER));
        let along: Vec<f64> = (0..9).map(|i| (1.3 * i as f64 + 0.4).sin()).collect();
        let moved = |h: f64| {
            let mut r = request.clone();
            // (The grids on the cavity stand as they did.)
            r.molecule.keep_frame();
            let place = r.molecule.coords_bohr.iter_mut().flatten();
            place.zip(&along).for_each(|(x, v)| *x += h * v);
            r
        };
        let slope = |h: f64, of: &dyn Fn(&Request) -> Vec<f64>| -> Vec<f64> {
            let [a, b, c, d] = [h, -h, 2.0 * h, -2.0 * h].map(|h| of(&moved(h)));
            (0..a.len()).map(|i| (8.0 * (a[i] - b[i]) - (c[i] - d[i])) / (12.0 * h)).collect()
        };
        for &route in routes {
            let hessian = route.starts_with("hf.hess");
            let (jk, gradient, accuracy) = match route {
                r if r.contains("snk") => ("hf.jk.snk", "hf.grad.snk", Accuracy::Chemical),
                r if r.contains("df") => ("hf.jk.df", "hf.grad.df", Accuracy::Chemical),
                _ => ("hf.jk.direct", "hf.grad.exact", Accuracy::Spectroscopic),
            };
            let energy = |r: &Request| vec![scf(r, f, accuracy, &["toy.scf", jk]).unwrap().energy];
            let derivative = |r: &Request, id: &str| {
                let kind = if id.starts_with("hf.hess") { Kind::Hessian } else { Kind::Gradient };
                Some(match solve(r, f, accuracy, &["toy.scf", jk, id], kind)?.unwrap() {
                    Value::Gradient { gradient, model, .. } => {
                        assert_eq!(model.functional, Some(f));
                        Mat::from_fn(1, 9, |_, i| gradient[i / 3][i % 3])
                    }
                    Value::Hessian { hessian, model, .. } => {
                        assert_eq!(model.functional, Some(f));
                        hessian
                    }
                    _ => unreachable!(),
                })
            };
            let Some(found) = derivative(&request, route) else { continue };
            used.push(route);
            let found: Vec<f64> = found.row_iter().map(|r| r.iter().zip(&along).map(|(a, v)| a * v).sum()).collect();
            let of_gradient = |r: &Request| {
                let g = derivative(r, gradient).unwrap();
                (0..9).map(|i| g[(0, i)]).collect()
            };
            // (Cavities change fast: exact gradients have the digits for small steps.)
            let step = if hessian && accuracy == Accuracy::Spectroscopic { 1e-3 } else { 5e-3 };
            let expected = if hessian { slope(step, &of_gradient) } else { slope(step, &energy) };
            let off = super::solvent_tests::furthest(&found, &expected);
            let allowed = match (accuracy, jk) {
                (Accuracy::Spectroscopic, _) => 1e-6,
                (_, "hf.jk.df") => 2e-5,
                _ => 1e-4,
            };
            let line = format!("{route} {exchange} {solvent} {method} {state}: {off:.1e}");
            println!("RESULT {line}");
            if off > allowed {
                wrong.push(line);
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    used
}

#[test]
fn derivatives_contain_the_functional() {
    check_derivatives(&[(0.3, false, CASES[2])], &["hf.grad.exact", "hf.grad.df", "hf.hess.df.cphf"]);
    check_derivatives(&[(0.0, true, CASES[0])], &["hf.grad.df", "hf.grad.snk.fused", "hf.hess.exact"]);
}
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn derivatives_contain_the_functional_on_every_route() {
    let routes = super::routes::routes_to(&[Kind::Gradient, Kind::Hessian]);
    let [closed, _, open, rohf] = CASES;
    let cases = [(0.0, false, closed), (0.0, false, open), (0.3, true, closed), (0.3, true, rohf)];
    let used = check_derivatives(&cases, &routes);
    let never: Vec<_> = routes.iter().filter(|r| !used.contains(r)).collect();
    assert!(never.is_empty(), "never used: {never:?}");
}

/// Edges for solutions that know functionals (tested above), or need no more than the density.
const KNOW_FUNCTIONALS: [&str; 23] = [
    "hf.grad.exact",
    "hf.grad.df",
    "hf.grad.snk",
    "hf.grad.snk.fused",
    "hf.hess.exact",
    "hf.hess.exact.cphf",
    "hf.hess.exact.block",
    "hf.hess.df",
    "hf.hess.df.cphf",
    "hf.hess.df.block",
    "hf.hess.snk",
    "hf.hess.snk.fused",
    "hf.hess.snk.block",
    "hf.resp.field.jk",
    "hf.resp.field.direct",
    "hf.resp.field.df",
    "prop.dipole",
    "prop.quadrupole",
    "prop.field_gradients",
    "prop.charges.mulliken",
    "prop.charges.hirshfeld",
    "prop.bonds.mayer",
    "prop.bonds.wiberg",
];

/// Everything that is made from a solution knows functionals or refuses them: by having no plan or by an error.
#[test]
fn what_does_not_know_functionals_refuses_them() {
    let f = functional(0.0);
    let mut wrong = Vec::new();
    for edge in crate::edges(crate::input::Theory::HartreeFock) {
        if !edge.inputs().contains(&Kind::Scf) || KNOW_FUNCTIONALS.contains(&edge.id()) {
            continue;
        }
        let request = request("rhf", "0 1", false, WATER);
        let result = solve(&request, f, Accuracy::Chemical, &[edge.id(), "toy.scf"], edge.output());
        println!("RESULT {} {:?}", edge.id(), result.as_ref().map(|r| r.as_ref().map(|_| ())));
        if let Some(Ok(_)) = result {
            wrong.push(edge.id());
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
    let request = request("rhf", "0 1", false, WATER);
    let beta = solve(&request, f, Accuracy::Chemical, &["toy.scf"], Kind::Hyperpolarizability);
    assert!(beta.is_none_or(|r| r.is_err()));
}

/// Below the gap of the exact exchange there is in the functional.
#[test]
fn gaps_for_the_stability_analysis_depend_on_the_exchange() {
    use super::second_order::{CLOSED_GAP, closed_gap};
    assert_eq!(closed_gap(1.0), CLOSED_GAP);
    assert!(closed_gap(0.0) < closed_gap(0.25) && closed_gap(0.25) < 0.4 * CLOSED_GAP);
}
