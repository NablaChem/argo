//! Energy derivatives pinned by tests: analytic gradients and Hessians of both models against
//! finite differences of the model's own energy and gradient, and the planner's pairing of models,
//! for every reference: water (RHF) and its cation (UHF, ROHF).

use super::routes::{routes_to, unused};
use crate::planner::{Accuracy, Kind, Planner, Steering, Value};

/// Water without symmetry (one hydrogen moved off the plane), Ångström.
const ATOMS: [(&str, [f64; 3]); 3] =
    [("O", [0.0, 0.0, 0.1173]), ("H", [0.0, 0.7572, -0.4692]), ("H", [0.1, -0.7572, -0.4692])];

const BOHR: f64 = 0.529_177_210_903;

/// Method, basis, charge and multiplicity of the closed shell and of the open shells.
const RHF: Head = ("hf/cc-pvdz", "0 1");
const OPEN: [Head; 2] = [("uhf/cc-pvdz", "1 2"), ("rohf/cc-pvdz", "1 2")];
/// Method and basis, charge and multiplicity.
type Head = (&'static str, &'static str);

/// The target of the plan for water (as `head` says: method, basis, charge, multiplicity) with
/// one coordinate displaced by `dx` Å.
fn compute(head: Head, target: Kind, accuracy: Accuracy, force: &[&str], shift: Option<(usize, usize, f64)>) -> Value {
    compute_within(head, target, accuracy, force, shift, u64::MAX, 0)
}

/// The same within `memory` bytes and `disk` bytes of scratch files.
fn compute_within(
    head: Head,
    target: Kind,
    accuracy: Accuracy,
    force: &[&str],
    shift: Option<(usize, usize, f64)>,
    memory: u64,
    disk: u64,
) -> Value {
    let mut atoms = String::new();
    for (i, (sym, r)) in ATOMS.iter().enumerate() {
        let mut r = *r;
        if let Some((a, k, dx)) = shift
            && a == i
        {
            r[k] += dx;
        }
        atoms += &format!("{sym} {:.12} {:.12} {:.12}\n", r[0], r[1], r[2]);
    }
    let request = crate::input::request_of(head.0, head.1, &atoms);
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    let steering = Steering { force: force.iter().map(|s| s.to_string()).collect(), ..Steering::default() };
    let planner = Planner::new(&edges, accuracy, memory, &steering).unwrap().with_disk(disk);
    let given = request.given().unwrap();
    let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
    let plan = planner.solve(&shapes, &[target]).unwrap();
    planner.execute(&plan, given).unwrap().pop().unwrap().1
}

fn energy(v: &Value) -> f64 {
    match v {
        Value::Scf(r) => r.energy,
        _ => panic!("not an energy"),
    }
}

fn gradient(v: &Value) -> Vec<f64> {
    match v {
        Value::Gradient { gradient, .. } => gradient.iter().flatten().copied().collect(),
        _ => panic!("not a gradient"),
    }
}

/// Five-point central difference of f at steps ±h, ±2h.
fn five_point(f: impl Fn(f64) -> Vec<f64>, h: f64) -> Vec<f64> {
    let (p1, m1, p2, m2) = (f(h), f(-h), f(2.0 * h), f(-2.0 * h));
    (0..p1.len()).map(|i| (8.0 * (p1[i] - m1[i]) - (p2[i] - m2[i])) / (12.0 * h) * BOHR).collect()
}

/// The routes to `output` that apply to `head` with these J and K: taken from the planner's edges, so a new
/// one is tested without being named.
fn routes(head: Head, accuracy: Accuracy, jk: &[&str], output: Kind) -> Vec<&'static str> {
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    let xyz: String = ATOMS.iter().map(|(s, r)| format!("{s} {} {} {}\n", r[0], r[1], r[2])).collect();
    let given = crate::input::request_of(head.0, head.1, &xyz).given().unwrap();
    let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
    let applies = |id: &str| {
        let force = jk.iter().chain([&id]).map(|s| s.to_string()).collect();
        let steering = Steering { force, ..Steering::default() };
        Planner::new(&edges, accuracy, u64::MAX, &steering).unwrap().solve(&shapes, &[output]).is_ok()
    };
    let ids: Vec<_> = edges.iter().filter(|e| e.output() == output).map(|e| e.id()).filter(|id| applies(id)).collect();
    assert!(!ids.is_empty(), "{head:?}, {jk:?}: no route to {output:?}");
    ids
}

/// The J and K of each energy model whose derivatives are compared with finite differences.
const EXACT: (Accuracy, &[&str]) = (Accuracy::Spectroscopic, &[]);
const FITTED: (Accuracy, &[&str]) = (Accuracy::Chemical, &["hf.jk.df"]);
const SEMINUMERICAL: (Accuracy, &[&str]) = (Accuracy::Chemical, &["hf.jk.snk"]);

/// Every derivative route of the planner is in one of the comparisons with finite differences.
#[test]
fn every_derivative_route_is_compared_with_finite_differences() {
    for output in [Kind::Gradient, Kind::Hessian] {
        let mut compared = Vec::new();
        for head in [RHF].into_iter().chain(OPEN) {
            for (accuracy, jk) in [EXACT, FITTED, SEMINUMERICAL] {
                compared.extend(routes(head, accuracy, jk, output));
            }
        }
        let never = unused(&routes_to(&[output]), &compared.into_iter().collect(), &[]);
        assert!(never.is_empty(), "{never:?}");
    }
}

/// Analytic gradients and Hessians by every route against five-point differences (step 2·10⁻³ Å) of the
/// energy and the analytic gradient (by all its routes in turn) of the same model.
fn check(head: Head, (accuracy, jk): (Accuracy, &[&str]), gtol: f64, htol: f64) {
    let h = 2e-3;
    let forced = |route| [jk, &[route]].concat();
    let gradients = routes(head, accuracy, jk, Kind::Gradient);
    let hessians = routes(head, accuracy, jk, Kind::Hessian);
    println!("ROUTES {head:?} {accuracy:?}: {gradients:?} {hessians:?}");
    let gs: Vec<_> =
        gradients.iter().map(|r| gradient(&compute(head, Kind::Gradient, accuracy, &forced(r), None))).collect();
    let hs: Vec<_> = hessians
        .iter()
        .map(|r| match compute(head, Kind::Hessian, accuracy, &forced(r), None) {
            Value::Hessian { hessian, .. } => hessian,
            _ => unreachable!(),
        })
        .collect();
    for x in 0..9 {
        let at = |dx: f64| Some((x / 3, x % 3, dx));
        let fd = five_point(|dx| vec![energy(&compute(head, Kind::Scf, accuracy, jk, at(dx)))], h)[0];
        for (route, g) in gradients.iter().zip(&gs) {
            let g = g[x];
            assert!((fd - g).abs() < gtol, "{head:?}, {route}: gradient {x}: analytic {g} finite differences {fd}");
        }
        let force = forced(gradients[x % gradients.len()]);
        let row = five_point(|dx| gradient(&compute(head, Kind::Gradient, accuracy, &force, at(dx))), h);
        for (route, h) in hessians.iter().zip(&hs) {
            for y in 0..9 {
                let (a, b) = (h[(x, y)], row[y]);
                let what = format!("{head:?}, {route}: Hessian ({x}, {y})");
                assert!((a - b).abs() < htol, "{what}: analytic {a} finite differences {b}");
            }
        }
    }
}

/// The iterative route to the exact Hessian (integrals the SCF kept, Fock derivatives a batch of
/// atoms at a time, J/K a batch of densities at a time) gives the Hessian of the direct route, with
/// ample memory and with so little that the batches are small. Open shells have only the
/// iterative route: in little memory (at most twice the closed shell's) it gives what it gives in
/// ample memory.
#[test]
fn exact_hessian_in_little_memory_equals_the_direct_one() {
    let hessian = |head, force: &[&str], memory| match compute_within(
        head,
        Kind::Hessian,
        Accuracy::Spectroscopic,
        force,
        None,
        memory,
        0,
    ) {
        Value::Hessian { hessian, .. } => hessian,
        _ => unreachable!(),
    };
    let iterative = ["ints.eri.direct", "hf.hess.exact.cphf"];
    // The integrals' work space is needed whatever the batches (d functions, one core), and a
    // tenth of the memory stays free.
    let work = super::grad::work_bytes(2, 2, 1) * 10 / 9;
    for (head, reference, little) in [(RHF, hessian(RHF, &["hf.hess.exact"], u64::MAX), work + 240_000)]
        .into_iter()
        .chain(OPEN.map(|head| (head, hessian(head, &iterative, u64::MAX), work + 480_000)))
    {
        for memory in [u64::MAX, little] {
            let h = hessian(head, &iterative, memory);
            let err = (&h - &reference).norm_max();
            assert!(err < 1e-7, "{head:?}: memory {memory}: largest difference {err}");
        }
    }
}

/// The same for the fitted Hessian: all atoms in one batch, and smaller batches (set directly:
/// water's are too small to need them) with the ŵ of earlier batches made again (no disk) or
/// read from a scratch file.
#[test]
fn fitted_hessian_in_little_memory_equals_the_direct_one() {
    let hessian = |head, force: &[&str], memory, disk| match compute_within(
        head,
        Kind::Hessian,
        Accuracy::Chemical,
        force,
        None,
        memory,
        disk,
    ) {
        Value::Hessian { hessian, .. } => hessian,
        _ => unreachable!(),
    };
    let fitted = ["hf.jk.df", "hf.hess.df.cphf"];
    for (head, reference) in [(RHF, hessian(RHF, &["hf.jk.df", "hf.hess.df"], u64::MAX, 0))]
        .into_iter()
        .chain(OPEN.map(|head| (head, hessian(head, &fitted, u64::MAX, 0))))
    {
        for (atoms, disk) in [(None, 0), (Some(1), 0), (Some(1), 1 << 30), (Some(2), 1 << 30)] {
            let set = |a: usize| super::hess_cphf::TEST_ATOMS_PER_PASS.store(a, std::sync::atomic::Ordering::Relaxed);
            set(atoms.unwrap_or(0));
            let h = hessian(head, &fitted, u64::MAX, disk);
            set(0);
            let err = (&h - &reference).norm_max();
            assert!(err < 1e-6, "{head:?}: {atoms:?} atoms per pass, disk {disk}: largest difference {err}");
        }
    }
}

/// Open shells store per channel what closed shells store: every iterative Hessian is estimated to
/// take more memory than for the closed shell of the same orbitals, but at most twice as much.
#[test]
fn open_shell_hessians_take_at_most_twice_the_memory() {
    use crate::input::Reference;
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    let waters: String = (0..6)
        .map(|i| 6.0 * i as f64)
        .map(|z| format!("O 0 0 {}\nH 0 0.7572 {}\nH 0 -0.7572 {}\n", z + 0.1173, z - 0.4692, z - 0.4692))
        .collect();
    let request = crate::input::request_of(RHF.0, RHF.1, &waters);
    let memory = |id: &str, reference: Reference| {
        let mut given = request.given().unwrap();
        for (_, v) in given.iter_mut() {
            if let Value::Molecule(m) = v {
                m.reference = reference;
            }
        }
        let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
        let steering = Steering { force: vec![id.to_string()], ..Steering::default() };
        let plan = Planner::new(&edges, Accuracy::Chemical, u64::MAX, &steering)
            .unwrap()
            .with_cores(1)
            .solve(&shapes, &[Kind::Hessian])
            .ok()?;
        Some(plan.steps.iter().find(|s| s.id == id).unwrap().estimate.memory_bytes as f64)
    };
    let mut checked = 0;
    for edge in edges.iter().filter(|e| e.output() == Kind::Hessian) {
        let Some(closed) = memory(edge.id(), Reference::Restricted) else { continue };
        for reference in [Reference::Unrestricted, Reference::RestrictedOpen] {
            let Some(open) = memory(edge.id(), reference) else { continue };
            let ratio = open / closed;
            assert!(ratio > 1.0 && ratio <= 2.0, "{}: {reference:?}: {ratio:.2} times the closed shell", edge.id());
            checked += 1;
        }
    }
    assert!(checked >= 4, "only {checked} open-shell estimates");
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn exact_derivatives_match_finite_differences() {
    for head in [RHF].into_iter().chain(OPEN) {
        check(head, EXACT, 1e-7, 1e-6);
    }
}

/// At chemical accuracy the SCF is converged less tightly: the energy is still exact to second
/// order, analytic derivatives only to first (about 10⁻⁷ here).
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn fitted_derivatives_match_finite_differences() {
    for head in [RHF].into_iter().chain(OPEN) {
        check(head, FITTED, 1e-6, 1e-5);
    }
}

/// Seminumerical J and K on a single grid (with two, small changes of the density stay on the coarse
/// one, and the energy differs by as much as the level's error budget): the gradient of every reference
/// by every route is the derivative of the energy.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn seminumerical_gradients_match_finite_differences() {
    for head in [RHF].into_iter().chain(OPEN) {
        // (An SCF for its energy alone has a smaller grid.)
        let at = |route, shift| match compute(head, Kind::Gradient, Accuracy::Chemical, &["hf.jk.snk", route], shift) {
            Value::Gradient { energy, gradient, .. } => (energy, gradient.concat()),
            _ => unreachable!(),
        };
        let routes = routes(head, SEMINUMERICAL.0, SEMINUMERICAL.1, Kind::Gradient);
        crate::integrals::eri_grid::SINGLE_GRID.set(true);
        let gs: Vec<_> = routes.iter().map(|r| at(r, None).1).collect();
        for x in [1, 5, 6] {
            let fd = five_point(|h| vec![at(routes[0], Some((x / 3, x % 3, h))).0], 2e-2)[0];
            for (route, g) in routes.iter().zip(&gs) {
                let g = g[x];
                assert!((fd - g).abs() < 2e-6, "{head:?}, {route}: gradient {x}: analytic {g} finite differences {fd}");
            }
        }
        crate::integrals::eri_grid::SINGLE_GRID.set(false);
        // Within the grid's error of the exact gradient.
        let exact = gradient(&compute(head, Kind::Gradient, Accuracy::Spectroscopic, &["hf.grad.exact"], None));
        for (route, g) in routes.iter().zip(&gs) {
            let worst = g.iter().zip(&exact).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            assert!(worst < 1e-4, "{head:?}, {route}: {worst:e} from the exact gradient");
        }
    }
}

/// The seminumerical Hessian of every reference by every route is the derivative of the gradient (by every
/// route that of the energy, see above), on a single grid (as above); with two grids, where the iterations of
/// the response are on the coarse one, and with its work in small passes, it is the same within the level's
/// accuracy.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn seminumerical_hessians_match_finite_differences() {
    let hessian = |head, route| match compute(head, Kind::Hessian, Accuracy::Chemical, &["hf.jk.snk", route], None) {
        Value::Hessian { hessian, .. } => hessian,
        _ => unreachable!(),
    };
    for head in [RHF].into_iter().chain(OPEN) {
        let of = |output| routes(head, SEMINUMERICAL.0, SEMINUMERICAL.1, output);
        let (gradients, routes) = (of(Kind::Gradient), of(Kind::Hessian));
        crate::integrals::eri_grid::SINGLE_GRID.set(true);
        let hs: Vec<_> = routes.iter().map(|r| hessian(head, r)).collect();
        for (i, x) in [1, 5, 6].into_iter().enumerate() {
            let force = ["hf.jk.snk", gradients[i % gradients.len()]];
            let at = |d| gradient(&compute(head, Kind::Gradient, Accuracy::Chemical, &force, Some((x / 3, x % 3, d))));
            let fd = super::jk_snk::tightly(|| five_point(at, 1e-2));
            for (route, h) in routes.iter().zip(&hs) {
                for y in 0..9 {
                    let (a, b) = (h[(x, y)], fd[y]);
                    let what = format!("{head:?}, {route}: Hessian ({x}, {y})");
                    assert!((a - b).abs() < 1e-5, "{what}: analytic {a} finite differences {b}");
                }
            }
        }
        crate::integrals::eri_grid::SINGLE_GRID.set(false);
        let set = |a: usize| super::hess_cphf::TEST_ATOMS_PER_PASS.store(a, std::sync::atomic::Ordering::Relaxed);
        for (route, h) in routes.iter().zip(&hs) {
            let two = hessian(head, route);
            set(1);
            let passes = hessian(head, route);
            set(0);
            let differences = [(&two - h).norm_max(), (&passes - &two).norm_max()];
            assert!(
                differences[0] < 2e-5 && differences[1] < 1e-6,
                "{head:?}, {route}: two grids, passes: {differences:?}"
            );
        }
    }
}

/// The fitted energy only gives fitted derivatives and the exact energy exact ones: an SCF on
/// fitted J/K with an exact Hessian has no plan, and forcing either Hessian brings an energy of
/// its model (the exact one may still use fitted J/K on the way, refined to the exact energy).
/// Open shells the same, with their (iterative) Hessians.
#[test]
fn derivatives_use_the_model_of_their_energy() {
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    let has = |p: &[String], id: &str| p.iter().any(|x| x == id);
    for (head, exact_id, fitted_id) in [
        (RHF, "hf.hess.exact", "hf.hess.df"),
        (OPEN[0], "hf.hess.exact.cphf", "hf.hess.df.cphf"),
        (OPEN[1], "hf.hess.exact.cphf", "hf.hess.df.cphf"),
    ] {
        let request = crate::input::request_of(head.0, head.1, "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692");
        let given = request.given().unwrap();
        let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
        let plan = |force: &[&str]| {
            let steering = Steering { force: force.iter().map(|s| s.to_string()).collect(), ..Steering::default() };
            Planner::new(&edges, Accuracy::Chemical, u64::MAX, &steering)
                .unwrap()
                .solve(&shapes, &[Kind::Hessian])
                .map(|p| p.ids().iter().map(|s| s.to_string()).collect::<Vec<_>>())
        };
        assert!(plan(&["hf.scf", "hf.jk.df", exact_id]).is_err(), "{head:?}");
        let fitted = plan(&[fitted_id]).unwrap();
        assert!(has(&fitted, "hf.scf") && has(&fitted, "hf.jk.df"), "{head:?}: {fitted:?}");
        let exact = plan(&[exact_id]).unwrap();
        assert!(!(has(&exact, "hf.scf") && has(&exact, "hf.jk.df")), "{head:?}: {exact:?}");
    }
}

/// Measurements, not a test: gradients (ARGO_DERIV_HESS: Hessians) by every edge of an input file
/// (ARGO_DERIV_CASES: comma list of basis:file[:force+force]) against the first one, with times and
/// memory against the estimates. ARGO_DERIV_CORES, ARGO_DERIV_ACCURACY.
#[test]
#[ignore]
fn derivative_routes() {
    let var = |name: &str, default: &str| std::env::var(name).unwrap_or(default.into());
    let hess = std::env::var("ARGO_DERIV_HESS").is_ok();
    let target = if hess { Kind::Hessian } else { Kind::Gradient };
    let routes = var(
        "ARGO_DERIV_ROUTES",
        if hess {
            "hf.hess.df.cphf,hf.hess.df.block,hf.hess.snk,hf.hess.snk.fused,hf.hess.snk.block"
        } else {
            "hf.grad.exact,hf.grad.df,hf.grad.snk,hf.grad.snk.fused"
        },
    );
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    for case in var("ARGO_DERIV_CASES", "").split(',') {
        let (basis, file) = case.split_once(':').unwrap();
        let text = std::fs::read_to_string(file).unwrap();
        let xyz: Vec<&str> = text.lines().filter(|l| l.split_whitespace().count() == 4).collect();
        let request = crate::input::request_of(&format!("hf/{basis}"), "0 1", &xyz.join("\n"));
        let mut first: Option<Vec<f64>> = None;
        for route in routes.split(',') {
            let accuracy = match var("ARGO_DERIV_ACCURACY", "chemical").as_str() {
                "screening" => Accuracy::Screening,
                _ if route.contains("exact") => Accuracy::Spectroscopic,
                _ => Accuracy::Chemical,
            };
            let steering = Steering { force: vec![route.into()], ..Steering::default() };
            let cores = var("ARGO_DERIV_CORES", "6").parse().unwrap();
            let planner = Planner::new(&edges, accuracy, 40_000_000_000, &steering).unwrap().with_cores(cores);
            let given = request.given().unwrap();
            let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
            let plan = planner.solve(&shapes, &[target]).unwrap();
            let step = plan.steps.iter().find(|s| s.id == route).unwrap().clone();
            let value = planner.execute(&plan, given).unwrap().remove(0).1;
            let values = match value {
                Value::Hessian { hessian: h, .. } => (0..h.ncols()).flat_map(|j| h.col_as_slice(j).to_vec()).collect(),
                v => gradient(&v),
            };
            let time = planner.timings().iter().find(|t| t.0 == [route]).unwrap().1;
            let e = first.get_or_insert_with(|| values.clone()).iter().zip(&values).map(|(a, b)| (a - b).abs());
            let (max, rms) = e.fold((0.0f64, 0.0), |(m, s), e| (m.max(e), s + e * e));
            println!(
                "ROUTE {basis} {} {route} {cores} cores: {time:.2} s (expected {:.2}), {:.2} GB expected; from the first: max {max:.1e} rms {:.1e}",
                file.split('/').rev().nth(1).unwrap(),
                step.estimate.time_s,
                step.estimate.memory_bytes as f64 * 1e-9,
                (rms / values.len() as f64).sqrt(),
            );
        }
    }
}

/// Whatever is forced, no plan mixes energy models: every derivative edge with every edge that makes
/// integrals, J and K or an SCF solution has either no plan or one of a single model, for every
/// reference; and every derivative edge has a plan of its own model.
#[test]
fn no_plan_mixes_energy_models() {
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    for head in [RHF].into_iter().chain(OPEN) {
        let xyz = "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n";
        let given = crate::input::request_of(head.0, head.1, xyz).given().unwrap();
        let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
        let plan = |force: &[&str], target| {
            let steering = Steering { force: force.iter().map(|s| s.to_string()).collect(), ..Steering::default() };
            Planner::new(&edges, Accuracy::Chemical, 64 << 30, &steering).unwrap().solve(&shapes, &[target]).ok()
        };
        for d in edges.iter().filter(|e| [Kind::Gradient, Kind::Hessian].contains(&e.output())) {
            let alone = plan(&[d.id()], d.output());
            assert!(alone.is_some() || head != RHF, "{head:?}: no plan with {}", d.id());
            let with = edges.iter().filter(|e| [Kind::Eri, Kind::Jk, Kind::Scf].contains(&e.output()));
            let pairs = with.filter_map(|e| plan(&[d.id(), e.id()], d.output()).map(|p| (e.id(), p)));
            for (other, p) in pairs.chain(alone.map(|p| ("nothing", p))) {
                let models: Vec<_> = p.steps.iter().filter_map(|s| s.shape.model()).collect();
                assert!(models.windows(2).all(|m| m[0] == m[1]), "{head:?}: {} with {other}: {:?}", d.id(), p.ids());
            }
        }
    }
}
