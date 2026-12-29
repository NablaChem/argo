//! Memory: what a route takes at its peak must be no more than the planner was told, on one core
//! and on many. This binary counts every allocation, so its tests run one at a time ([`ALONE`]):
//! others running at the same time would be counted too. The routes are taken from the list of edges: a new one is
//! tested without being named here.

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use argo::input::Request;
use argo::integrals::{Basis, JKFIT, one_deriv};
use argo::planner::{Accuracy, Edge, Estimate, Kind, Plan, PlanCtx, Planner, RunCtx, Shape, Steering, Value};

/// The system's allocator, counting the bytes in use and their peak.
struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

/// Bytes counted for an allocation. The matrix multiplication (`private_gemm_x86`) reserves 64 MB of
/// scratch on each new thread that multiplies, whatever the sizes, and touches only what they need:
/// which step meets a new thread is chance. Its buffers are the only ones aligned to pages.
fn counted(l: &Layout) -> usize {
    if l.align() >= 4096 { 0 } else { l.size() }
}

fn grow(bytes: usize) {
    PEAK.fetch_max(LIVE.fetch_add(bytes, Relaxed) + bytes, Relaxed);
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        grow(counted(&l));
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        grow(counted(&l));
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(counted(&l), Relaxed);
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        grow(if counted(&l) == 0 { 0 } else { new });
        LIVE.fetch_sub(counted(&l), Relaxed);
        unsafe { System.realloc(p, l, new) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The result of `f` and the most memory in use while it ran, beyond what was in use before.
fn peak_of<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let before = LIVE.load(Relaxed);
    PEAK.store(before, Relaxed);
    let out = f();
    (out, PEAK.load(Relaxed).saturating_sub(before))
}

/// Peaks of the measured edges in the last plan run, by edge.
static MEASURED: Mutex<Option<HashMap<&'static str, usize>>> = Mutex::new(None);

/// An edge that notes the peak of its `run`.
struct Measured(Box<dyn Edge>);

impl Edge for Measured {
    fn id(&self) -> &'static str {
        self.0.id()
    }
    fn inputs(&self) -> &'static [Kind] {
        self.0.inputs()
    }
    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        self.0.inputs_in_solvent()
    }
    fn output(&self) -> Kind {
        self.0.output()
    }
    fn takes(&self, f: &argo::xc::Functional) -> bool {
        self.0.takes(f)
    }
    fn inner(&self) -> &'static [Kind] {
        self.0.inner()
    }
    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        self.0.estimate(inputs, ctx)
    }
    fn variants(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Vec<(Estimate, Shape)> {
        self.0.variants(inputs, ctx)
    }
    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let (out, peak) = peak_of(|| self.0.run(inputs, ctx));
        MEASURED.lock().unwrap().get_or_insert_default().insert(self.0.id(), peak);
        out
    }
}

/// Edges whose memory is tested: those with these outputs.
const TESTED: [Kind; 14] = [
    Kind::ExcitedStates,
    Kind::Gradient,
    Kind::Hessian,
    Kind::Scf,
    Kind::FieldResponse,
    Kind::PolarizabilityDerivatives,
    Kind::RelaxedState,
    Kind::StateGradient,
    Kind::MagneticField,
    Kind::DynamicResponse,
    Kind::OpticalRotation,
    Kind::MagneticResponse,
    Kind::NmrShieldings,
    Kind::ReactionField,
];

/// Held by the test that runs.
static ALONE: Mutex<()> = Mutex::new(());

const CORES: usize = 8;

/// Allowed beyond the estimate: small things no estimate counts.
const SLACK: usize = 4 << 20;

/// Staggered chain C_k H_(2k+2); `radical` leaves out the last hydrogen.
fn alkane(k: usize, basis: &str, method: &str, radical: bool) -> Request {
    let (mut atoms, dx, dz) = (Vec::new(), 1.2606, 0.4457);
    let sign = |i: usize| if i % 2 == 0 { 1.0 } else { -1.0 };
    for i in 0..k {
        let (x, z) = (i as f64 * dx, sign(i) * dz);
        atoms.push(("C", x, 0.0, z));
        atoms.push(("H", x, 0.89, z + sign(i) * 0.63));
        atoms.push(("H", x, -0.89, z + sign(i) * 0.63));
    }
    atoms.push(("H", -0.89, 0.0, dz - 0.63));
    if !radical {
        atoms.push(("H", (k - 1) as f64 * dx + 0.89, 0.0, sign(k - 1) * (dz - 0.63)));
    }
    let geometry: String = atoms.iter().map(|(s, x, y, z)| format!("{s} {x} {y} {z}\n")).collect();
    let state = if radical { "0 2" } else { "0 1" };
    argo::input::request_of(&format!("{method}/{basis}"), state, &geometry)
}

/// All cores write into one set of ∂S and ∂h: no core has a copy.
fn one_electron_derivatives(failures: &mut Vec<String>) {
    let r = alkane(4, "cc-pvdz", "rhf", false);
    let basis = Basis::new(&r.molecule, &r.basis).unwrap();
    let on = |cores: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(cores).build().unwrap();
        pool.install(|| peak_of(|| one_deriv::first(&r.molecule, &basis)))
    };
    let ((s, h), one) = on(1);
    let ((s8, h8), many) = on(CORES);
    let result = 6 * r.molecule.natm() * basis.nbf * basis.nbf * 8;
    let line = format!("one_deriv::first: result {result}, peak {one} on 1 core, {many} on {CORES}");
    println!("RESULT {line}");
    if one.max(many) > result + result / 10 + SLACK {
        failures.push(line);
    }
    for (a, b) in s.iter().zip(&s8).chain(h.iter().zip(&h8)) {
        assert!((a - b).norm_max() < 1e-12, "one_deriv::first depends on the number of cores");
    }
}

/// Naphthalene: its gap is small enough for a stability analysis.
fn naphthalene(basis: &str) -> Request {
    let text = include_str!("perf/acenes/naphthalene-cc-pvtz-energy/argo.toml");
    argo::input::parse(&text.replace("cc-pvtz", basis)).unwrap()
}

/// Plan and run `target` by the forced route in `memory`; the planned and the measured peak of the
/// step that makes `measured`.
fn run(
    r: &Request,
    force: &[&str],
    [target, measured]: [Kind; 2],
    cores: usize,
    memory: Memory,
) -> Option<(usize, usize)> {
    let edges: Vec<Box<dyn Edge>> = argo::edges(r.theory())
        .into_iter()
        .map(|e| if TESTED.contains(&e.output()) { Box::new(Measured(e)) as Box<dyn Edge> } else { e })
        .collect();
    let mut given = r.given().unwrap();
    if !given.iter().any(|(k, _)| *k == Kind::AuxBasis) {
        given.push((Kind::AuxBasis, Value::Basis(Basis::new(&r.molecule, JKFIT).unwrap())));
    }
    if r.excited.is_some() {
        given.push((Kind::Followed, Value::Followed(argo::hf::excited::follow::Followed::Number(1))));
    }
    let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
    let steering = Steering { force: force.iter().map(|s| s.to_string()).collect(), ..Steering::default() };
    let planner = |bytes: u64| Planner::new(&edges, Accuracy::Screening, bytes, &steering).unwrap().with_cores(cores);
    let solve = |bytes: u64| -> Option<Plan> { planner(bytes).solve(&shapes, &[target]).ok() };
    let ample = 8u64 << 30;
    solve(ample)?;
    let bytes = match memory {
        Memory::Ample => ample,
        Memory::Least => {
            let (mut no, mut yes) = (0, ample);
            while yes - no > yes / 50 {
                let mid = (no + yes) / 2;
                if solve(mid).is_some() { yes = mid } else { no = mid }
            }
            yes
        }
    };
    let plan = solve(bytes)?;
    let step = plan.steps.iter().find(|s| s.kind == measured)?;
    let planned = step.estimate.memory_bytes as usize;
    planner(bytes).execute(&plan, given).unwrap_or_else(|e| panic!("{force:?}: {e}"));
    let measured = MEASURED.lock().unwrap().take()?.remove(step.id)?;
    Some((planned, measured))
}

/// Memory offered to a plan.
#[derive(Clone, Copy, Debug)]
enum Memory {
    Ample,
    /// The least with which the route can be planned: work is split into batches.
    Least,
}

/// Runs the route `force` to the first of `kinds` on every case, on one core and on many, with ample and with little
/// memory, and measures the step that makes the second. Notes a failure where that takes more than planned, or where
/// the route applies to no case.
fn check(force: &[&str], kinds: [Kind; 2], cases: &[(&str, Request)], failures: &mut Vec<String>) {
    let mut applies = false;
    for (name, r) in cases {
        for (cores, memory) in [(1, Memory::Ample), (CORES, Memory::Ample), (CORES, Memory::Least)] {
            let t = std::time::Instant::now();
            let Some((planned, measured)) = run(r, force, kinds, cores, memory) else { continue };
            applies = true;
            let line = format!(
                "{} {name}, {cores} cores, {memory:?} memory: planned {:.1} MB, measured {:.1} MB",
                force.join(" "),
                planned as f64 / 1e6,
                measured as f64 / 1e6
            );
            println!("RESULT {line} ({:.1} s)", t.elapsed().as_secs_f64());
            if measured > planned + planned / 10 + SLACK {
                failures.push(line);
            }
        }
    }
    if !applies {
        failures.push(format!("{}: applies to no case", force.join(" ")));
    }
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn no_derivative_route_takes_more_memory_than_planned() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let mut failures = Vec::new();
    one_electron_derivatives(&mut failures);
    let cases =
        [("closed shell", alkane(4, "cc-pvdz", "rhf", false)), ("open shell", alkane(3, "cc-pvdz", "uhf", true))];
    for edge in argo::edges(argo::input::Theory::HartreeFock)
        .iter()
        .filter(|e| [Kind::Gradient, Kind::Hessian].contains(&e.output()))
    {
        check(&[edge.id()], [edge.output(); 2], &cases, &mut failures);
    }
    // The response to a field up to second order.
    let target = Kind::PolarizabilityDerivatives;
    for edge in argo::edges(argo::input::Theory::HartreeFock)
        .iter()
        .filter(|e| [Kind::FieldResponse, target].contains(&e.output()))
    {
        check(&[edge.id()], [target, edge.output()], &cases, &mut failures);
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// A functional, and a closed and an open shell to try it on.
fn with_functional(name: &str) -> (&'static argo::xc::Functional, [(&'static str, Request); 2]) {
    let f = argo::xc::Functional::new(&argo::xc::Mix::Shorthand(name.into())).unwrap();
    let f = &*Box::leak(Box::new(f));
    let of = |r| Request { functional: Some(f), ..r };
    (
        f,
        [
            ("closed shell", of(alkane(4, "cc-pvdz", "rhf", false))),
            ("open shell", of(alkane(3, "cc-pvdz", "uhf", true))),
        ],
    )
}

/// The SCFs of functionals with exact exchange, with every way to J and K.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn no_scf_of_a_hybrid_takes_more_memory_than_planned() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let mut failures = Vec::new();
    let (functional, cases) = with_functional("pbe0");
    let exact = ["ks.hybrid.jk.s8", "ks.hybrid.jk.direct"];
    let every = [exact[0], exact[1], "ks.hybrid.jk.df", "ks.hybrid.jk.df.direct"];
    let edges = argo::edges(argo::input::Theory::KohnSham);
    for scf in edges.iter().filter(|e| e.output() == Kind::Scf && e.takes(functional)) {
        let parts: &[&str] = match scf.id() {
            "ks.hybrid.scf" => &every,
            "ks.hybrid.scf.snk" => &["ks.j.exact", "ks.j.df", "ks.j.df.direct"],
            _ => &exact,
        };
        for part in parts {
            check(&[scf.id(), part], [Kind::Scf; 2], &cases, &mut failures);
        }
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// An SCF with a coarse grid for the functional next to the fine one.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn no_scf_with_two_grids_takes_more_memory_than_planned() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let mut failures = Vec::new();
    let (_, cases) = with_functional("pbe");
    check(&["ks.scf", "ks.grid.coarse", "ks.j.df"], [Kind::Scf; 2], &cases, &mut failures);
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// The gradients of functionals, with either way to the density at the points.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn no_gradient_of_a_functional_takes_more_memory_than_planned() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let mut failures = Vec::new();
    let ids = |kind| argo::edges(argo::input::Theory::KohnSham).into_iter().filter(move |e| e.output() == kind);
    for name in ["pbe", "pbe0"] {
        let (functional, cases) = with_functional(name);
        for edge in ids(Kind::Gradient).filter(|e| e.takes(functional)) {
            for points in ids(Kind::XcGradient) {
                check(&[edge.id(), points.id()], [Kind::Gradient; 2], &cases, &mut failures);
            }
        }
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// The Hessians of functionals, with either way to the answers of the functional.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn no_hessian_of_a_functional_takes_more_memory_than_planned() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let mut failures = Vec::new();
    let pbe = argo::xc::Functional::new(&argo::xc::Mix::Shorthand("pbe".into())).unwrap();
    let functional = Some(&*Box::leak(Box::new(pbe)));
    let cases = [
        ("closed shell", Request { functional, ..alkane(4, "cc-pvdz", "rhf", false) }),
        ("open shell", Request { functional, ..alkane(3, "cc-pvdz", "uhf", true) }),
    ];
    let ids = |kind| argo::edges(argo::input::Theory::KohnSham).into_iter().filter(move |e| e.output() == kind);
    let pbe0 = argo::xc::Functional::new(&argo::xc::Mix::Shorthand("pbe0".into())).unwrap();
    let hybrid = Some(&*Box::leak(Box::new(pbe0)));
    let hybrids = cases.clone().map(|(name, r)| (name, Request { functional: hybrid, ..r }));
    for edge in ids(Kind::Hessian) {
        let cases = if edge.takes(hybrid.unwrap()) { &hybrids } else { &cases };
        for answers in ids(Kind::XcResponse) {
            check(&[edge.id(), answers.id()], [Kind::Hessian; 2], cases, &mut failures);
        }
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// The gradient of an excited state: its densities, by every edge and J/K route, and their contraction.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn no_state_gradient_route_takes_more_memory_than_planned() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let mut failures = Vec::new();
    let states = |mut r: Request| {
        let (method, spins) = (argo::hf::excited::Method::Cis, argo::hf::excited::Spins::Singlet);
        let spins = if r.molecule.reference == argo::input::Reference::Restricted {
            spins
        } else {
            argo::hf::excited::Spins::Mixed
        };
        r.excited = Some(argo::hf::excited::Wanted { method, count: 1, spins, speed: argo::solvent::Speed::Optical });
        r
    };
    let cases = [
        ("closed shell", states(alkane(4, "cc-pvdz", "rhf", false))),
        ("open shell", states(alkane(3, "cc-pvdz", "uhf", true))),
    ];
    let target = Kind::StateGradient;
    for edge in argo::edges(argo::input::Theory::HartreeFock)
        .iter()
        .filter(|e| [Kind::RelaxedState, target].contains(&e.output()))
    {
        check(&[edge.id()], [target, edge.output()], &cases, &mut failures);
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// The magnetic field, the response to light over the visible, and what is made of them.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn no_optical_rotation_route_takes_more_memory_than_planned() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let mut failures = Vec::new();
    let with_light = |atoms: usize, method: &str, radical: bool| {
        let mut r = alkane(atoms, "cc-pvdz", method, radical);
        r.properties.extend(argo::input::PROPERTIES.iter().filter(|p| p.name == "optical_rotation"));
        r
    };
    let cases = [("closed shell", with_light(4, "rhf", false)), ("open shell", with_light(3, "uhf", true))];
    let target = Kind::OpticalRotation;
    let kinds = [Kind::MagneticField, Kind::DynamicResponse, target];
    for edge in argo::edges(argo::input::Theory::HartreeFock).iter().filter(|e| kinds.contains(&e.output())) {
        check(&[edge.id()], [target, edge.output()], &cases, &mut failures);
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// The magnetic field and the response to light in a solvent, by every route, and with every reaction field where that takes
/// most of the memory.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn no_optical_rotation_in_a_solvent_takes_more_memory_than_planned() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let mut failures = Vec::new();
    let with_light = |atoms: usize, basis: &str, method: &str| {
        let mut r = alkane(atoms, basis, method, method == "uhf");
        r.properties.extend(argo::input::PROPERTIES.iter().filter(|p| p.name == "optical_rotation"));
        r.solvent = argo::solvent::named("water");
        r
    };
    let cases = [("closed shell", with_light(3, "cc-pvdz", "rhf")), ("open shell", with_light(2, "cc-pvdz", "uhf"))];
    let points = [("many points", with_light(6, "sto-3g", "rhf"))];
    // The solvent's part of the first-order equations alone, next to which the slack is not small.
    for (atoms, basis) in [(12, "sto-3g"), (4, "cc-pvtz")] {
        let r = with_light(atoms, basis, "rhf");
        let basis = Basis::new(&r.molecule, &r.basis).unwrap();
        for (cores, dense, kept) in [(1, true, true), (CORES, true, true), (CORES, false, false)] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(cores).build().unwrap();
            let residual = (!dense).then_some(1e-7);
            let how = argo::solvent::field::How { per_sphere: 110, residual, kept, threshold: 1e-7 };
            let (planned, measured) = pool.install(|| {
                let field = argo::solvent::field::ReactionField::new(&r.molecule, &basis, r.solvent.unwrap(), how);
                let d = faer::Mat::<f64>::identity(basis.nbf, basis.nbf);
                let measured = peak_of(|| field.in_magnetic_field(&basis, &d, [0.0; 3])).1;
                (field.shape().magnetic_bytes() as usize, measured)
            });
            let line = format!("{atoms} carbons, {cores} cores, dense {dense}: planned {planned}, measured {measured}");
            println!("RESULT {line}");
            if measured > planned + planned / 10 {
                failures.push(line);
            }
        }
    }
    let (edges, target) = (argo::edges(argo::input::Theory::HartreeFock), Kind::OpticalRotation);
    for edge in edges.iter().filter(|e| [Kind::MagneticField, Kind::DynamicResponse].contains(&e.output())) {
        check(&[edge.id()], [target, edge.output()], &cases, &mut failures);
        for field in edges.iter().filter(|e| e.output() == Kind::ReactionField) {
            check(&[edge.id(), field.id()], [target, edge.output()], &points, &mut failures);
        }
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// The response to a magnetic field and the shieldings made of it.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn no_nmr_route_takes_more_memory_than_planned() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let mut failures = Vec::new();
    let with_nmr = |atoms: usize, method: &str, radical: bool| {
        let mut r = alkane(atoms, "cc-pvdz", method, radical);
        r.properties.extend(argo::input::PROPERTIES.iter().filter(|p| p.flavour == Some("shieldings")));
        r
    };
    let cases = [("closed shell", with_nmr(4, "rhf", false)), ("open shell", with_nmr(3, "uhf", true))];
    let target = Kind::NmrShieldings;
    for edge in argo::edges(argo::input::Theory::HartreeFock)
        .iter()
        .filter(|e| [Kind::MagneticResponse, target].contains(&e.output()))
    {
        check(&[edge.id()], [target, edge.output()], &cases, &mut failures);
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// The same in a solvent, which these steps only know from the solution.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn no_nmr_route_in_a_solvent_takes_more_memory_than_planned() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let mut failures = Vec::new();
    let wet = |atoms: usize, method: &str| {
        let mut r = alkane(atoms, "cc-pvdz", method, method == "uhf");
        r.properties.extend(argo::input::PROPERTIES.iter().filter(|p| p.flavour == Some("shieldings")));
        r.solvent = argo::solvent::named("water");
        r
    };
    let cases = [("closed shell", wet(3, "rhf")), ("open shell", wet(2, "uhf"))];
    let target = Kind::NmrShieldings;
    for edge in argo::edges(argo::input::Theory::HartreeFock)
        .iter()
        .filter(|e| [Kind::MagneticResponse, target].contains(&e.output()))
    {
        check(&[edge.id()], [target, edge.output()], &cases, &mut failures);
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// What a solvent needs before the first density.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn no_reaction_field_takes_more_memory_than_planned() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let mut failures = Vec::new();
    let wet = |atoms: usize, basis: &str| {
        let mut r = alkane(atoms, basis, "rhf", false);
        r.solvent = argo::solvent::named("water");
        r
    };
    let cases = [("many points", wet(12, "sto-3g")), ("many functions", wet(4, "cc-pvtz"))];
    for edge in argo::edges(argo::input::Theory::HartreeFock).iter().filter(|e| e.output() == Kind::ReactionField) {
        check(&[edge.id()], [edge.output(); 2], &cases, &mut failures);
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// The SCF in a solvent, with every reaction field and by every route, every gradient and Hessian of it and every response
/// to a field.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn no_route_in_a_solvent_takes_more_memory_than_planned() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let mut failures = Vec::new();
    let wet = |mut r: Request| {
        r.solvent = argo::solvent::named("water");
        r
    };
    let cases = [
        ("closed shell", wet(alkane(4, "cc-pvdz", "rhf", false))),
        ("open shell", wet(alkane(3, "cc-pvdz", "uhf", true))),
    ];
    // Many points and few functions: the solvent takes most of the memory.
    let small = [("many points", wet(alkane(8, "sto-3g", "rhf", false)))];
    // The parts of the derivatives and of a response, next to which the slack above is not small.
    for (atoms, basis) in [(12, "sto-3g"), (4, "cc-pvtz")] {
        let r = wet(alkane(atoms, basis, "rhf", false));
        let basis = Basis::new(&r.molecule, &r.basis).unwrap();
        for (cores, dense, kept) in [(1, true, true), (CORES, true, true), (CORES, false, false)] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(cores).build().unwrap();
            let residual = (!dense).then_some(1e-7);
            let how = argo::solvent::field::How { per_sphere: 110, residual, kept, threshold: 1e-7 };
            let parts = pool.install(|| {
                let field = argo::solvent::field::ReactionField::new(&r.molecule, &basis, r.solvent.unwrap(), how);
                let d = faer::Mat::<f64>::identity(basis.nbf, basis.nbf);
                let response = || field.response(&[&d; 3], argo::solvent::Speed::Static);
                let hessian = || {
                    let at = field.second_derivatives(&d);
                    field.fock_derivatives(&at, |_, _| ());
                    at
                };
                let some = faer::Mat::<f64>::from_fn(basis.nbf, 5, |i, j| f64::from(u8::from(i == j)));
                let interactions = || {
                    let x = field.products(&some, &d);
                    let q = field.charges_of(&x, argo::solvent::Speed::Static);
                    (x, q)
                };
                let planned = field.shape().hessian_bytes(r.molecule.natm(), cores) as usize;
                [
                    ("Hessian", planned, peak_of(hessian).1),
                    ("interactions", field.shape().interactions_bytes(5, basis.nbf) as usize, peak_of(interactions).1),
                    ("gradient", field.shape().gradient_bytes() as usize, peak_of(|| field.gradient(&d)).1),
                    ("response", field.shape().response_bytes(3) as usize, peak_of(response).1),
                ]
            });
            for (what, planned, measured) in parts {
                let line = format!(
                    "{what} of {atoms} carbons, {cores} cores, dense {dense}: planned {planned}, measured {measured}"
                );
                println!("RESULT {line}");
                if measured > planned + planned / 10 {
                    failures.push(line);
                }
            }
        }
    }
    let edges = argo::edges(argo::input::Theory::HartreeFock);
    let of = |kind: Kind| edges.iter().filter(move |e| e.output() == kind).map(|e| e.id());
    for field in of(Kind::ReactionField) {
        check(&["hf.scf", field], [Kind::Scf; 2], &small, &mut failures);
        check(&["hf.grad.exact", field], [Kind::Gradient; 2], &small, &mut failures);
        check(&["hf.hess.exact.block", field], [Kind::Hessian; 2], &small, &mut failures);
        for id in of(Kind::FieldResponse) {
            check(&[id, field], [Kind::Polarizability, Kind::FieldResponse], &small, &mut failures);
        }
    }
    for id in of(Kind::Scf).filter(|id| *id != "hf.scf") {
        check(&[id], [Kind::Scf; 2], &cases, &mut failures);
    }
    for id in of(Kind::Jk) {
        check(&["hf.scf", id], [Kind::Scf; 2], &cases, &mut failures);
    }
    for id in of(Kind::Gradient) {
        check(&[id], [Kind::Gradient; 2], &cases, &mut failures);
    }
    for id in of(Kind::Hessian) {
        check(&[id], [Kind::Hessian; 2], &cases, &mut failures);
    }
    for id in of(Kind::FieldResponse) {
        for target in [Kind::Polarizability, Kind::Hyperpolarizability] {
            check(&[id], [target, Kind::FieldResponse], &cases, &mut failures);
        }
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// The responses of second order to a field in a solvent, and the derivatives of polarizabilities they are for, with every
/// reaction field and by every route.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn no_polarizability_derivative_in_a_solvent_takes_more_memory_than_planned() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let mut failures = Vec::new();
    let wet = |mut r: Request| {
        r.solvent = argo::solvent::named("water");
        r
    };
    // The solvent's part, next to which the slack is not small.
    for (atoms, basis) in [(12, "sto-3g"), (4, "cc-pvtz")] {
        use argo::solvent::gradient::Source;
        let r = wet(alkane(atoms, basis, "rhf", false));
        let basis = Basis::new(&r.molecule, &r.basis).unwrap();
        for (cores, dense, kept) in [(1, true, true), (CORES, true, true), (CORES, false, false)] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(cores).build().unwrap();
            let how = argo::solvent::field::How {
                per_sphere: 110,
                residual: (!dense).then_some(1e-7),
                kept,
                threshold: 1e-7,
            };
            let (planned, measured) = pool.install(|| {
                let field = argo::solvent::field::ReactionField::new(&r.molecule, &basis, r.solvent.unwrap(), how);
                let d = faer::Mat::<f64>::identity(basis.nbf, basis.nbf);
                let sources = [Source { nuclei: 1.0, density: Some(&d) }; 10];
                let forms: Vec<_> = (0..6)
                    .map(
                        |p| if p < 3 { [(0, 4 + p, 1.0), (1 + p, 1 + p, 1.0)] } else { [(0, 4 + p, 1.0), (1, 2, 1.0)] },
                    )
                    .collect();
                let forms: Vec<&[_]> = forms.iter().map(|f| &f[..]).collect();
                let speed = argo::solvent::Speed::Static;
                let peak = peak_of(|| field.derivatives(&sources, &forms, speed)).1;
                (field.shape().derivative_bytes(10, 21) as usize, peak)
            });
            let line = format!(
                "forms of {atoms} carbons, {cores} cores, dense {dense}: planned {planned}, measured {measured}"
            );
            println!("RESULT {line}");
            if measured > planned + planned / 10 {
                failures.push(line);
            }
        }
    }
    let small = [("many points", wet(alkane(8, "sto-3g", "rhf", false)))];
    let cases = [
        ("closed shell", wet(alkane(4, "cc-pvdz", "rhf", false))),
        ("open shell", wet(alkane(3, "cc-pvdz", "uhf", true))),
    ];
    let edges = argo::edges(argo::input::Theory::HartreeFock);
    let of = |kind: Kind| edges.iter().filter(move |e| e.output() == kind).map(|e| e.id());
    let target = Kind::PolarizabilityDerivatives;
    for field in of(Kind::ReactionField) {
        check(&["hf.dpol.exact", field], [target; 2], &small, &mut failures);
        for id in of(Kind::FieldResponse) {
            check(&[id, field], [target, Kind::FieldResponse], &small, &mut failures);
        }
    }
    for id in of(target) {
        check(&[id], [target; 2], &cases, &mut failures);
    }
    for id in of(Kind::FieldResponse) {
        check(&[id], [target, Kind::FieldResponse], &cases, &mut failures);
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// Issue #7: the stability analysis, which all of these SCFs run, took several times the memory
/// planned for the SCF.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn no_scf_route_takes_more_memory_than_planned() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let mut failures = Vec::new();
    let cases = [
        ("closed shell", naphthalene("cc-pvdz")),
        ("UHF", alkane(3, "cc-pvdz", "uhf", true)),
        ("ROHF", alkane(3, "cc-pvdz", "rohf", true)),
    ];
    for edge in argo::edges(argo::input::Theory::HartreeFock).iter() {
        match edge.output() {
            Kind::Scf if edge.id() != "hf.scf" => check(&[edge.id()], [Kind::Scf; 2], &cases, &mut failures),
            // The J/K routes in the plain SCF.
            Kind::Jk => check(&["hf.scf", edge.id()], [Kind::Scf; 2], &cases, &mut failures),
            _ => {}
        }
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// The two lowest singlets of an alkane, or states of its radical, in this solvent if any.
fn with_states(atoms: usize, basis: &str, method: &str, solvent: &str) -> Request {
    use argo::hf::excited::{Method, Spins, Wanted};
    let mut r = alkane(atoms, basis, method, method == "uhf");
    let spins = if method == "rhf" { Spins::Singlet } else { Spins::Mixed };
    r.excited = Some(Wanted { method: Method::Tdhf, count: 2, spins, speed: argo::solvent::Speed::Optical });
    r.solvent = argo::solvent::named(solvent);
    r
}

/// The gradient of an excited state in a solvent in equilibrium with it: its densities and their contraction, by every edge,
/// and with every reaction field where that takes most of the memory.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn no_state_gradient_in_a_solvent_takes_more_memory_than_planned() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let mut failures = Vec::new();
    let at_rest = |mut r: Request| {
        r.excited = r.excited.map(|w| argo::hf::excited::Wanted { count: 1, speed: argo::solvent::Speed::Static, ..w });
        r
    };
    let cases = [
        ("closed shell", at_rest(with_states(3, "cc-pvdz", "rhf", "water"))),
        ("open shell", at_rest(with_states(2, "cc-pvdz", "uhf", "water"))),
    ];
    let points = [("many points", at_rest(with_states(6, "sto-3g", "rhf", "water")))];
    let (edges, target) = (argo::edges(argo::input::Theory::HartreeFock), Kind::StateGradient);
    for edge in edges.iter().filter(|e| [Kind::RelaxedState, target].contains(&e.output())) {
        check(&[edge.id()], [target, edge.output()], &cases, &mut failures);
        for field in edges.iter().filter(|e| e.output() == Kind::ReactionField) {
            check(&[edge.id(), field.id()], [target, edge.output()], &points, &mut failures);
        }
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// Excited states by every route, without and with a solvent.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn no_excited_state_takes_more_memory_than_planned() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let mut failures = Vec::new();
    let edges = argo::edges(argo::input::Theory::HartreeFock);
    for solvent in ["", "water"] {
        let cases = [
            ("closed shell", with_states(3, "cc-pvdz", "rhf", solvent)),
            ("open shell", with_states(2, "cc-pvdz", "uhf", solvent)),
        ];
        for edge in edges.iter().filter(|e| e.output() == Kind::ExcitedStates) {
            check(&[edge.id()], [Kind::ExcitedStates; 2], &cases, &mut failures);
        }
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// The same with every reaction field where that takes most of the memory: many points and few functions.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn no_excited_state_with_many_points_takes_more_memory_than_planned() {
    let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    let mut failures = Vec::new();
    let cases = [("many points", with_states(6, "sto-3g", "rhf", "water"))];
    let edges = argo::edges(argo::input::Theory::HartreeFock);
    let of = |kind: Kind| edges.iter().filter(move |e| e.output() == kind).map(|e| e.id());
    for id in of(Kind::ExcitedStates) {
        for field in of(Kind::ReactionField) {
            check(&[id, field], [Kind::ExcitedStates; 2], &cases, &mut failures);
        }
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}
