//! Energy derivatives pinned by tests: analytic gradients and Hessians of both models against
//! finite differences of the model's own energy and gradient, and the planner's pairing of models.

use faer::Mat;

use crate::planner::{Accuracy, Kind, Planner, Steering, Value};

/// Water without symmetry (one hydrogen moved off the plane), Ångström.
const ATOMS: [(&str, [f64; 3]); 3] =
    [("O", [0.0, 0.0, 0.1173]), ("H", [0.0, 0.7572, -0.4692]), ("H", [0.1, -0.7572, -0.4692])];

const BOHR: f64 = 0.529_177_210_903;

/// The target of the plan for water with one coordinate displaced by `dx` Å.
fn compute(target: Kind, accuracy: Accuracy, force: &[&str], shift: Option<(usize, usize, f64)>) -> Value {
    compute_within(target, accuracy, force, shift, u64::MAX, 0)
}

/// The same within `memory` bytes and `disk` bytes of scratch files.
fn compute_within(
    target: Kind,
    accuracy: Accuracy,
    force: &[&str],
    shift: Option<(usize, usize, f64)>,
    memory: u64,
    disk: u64,
) -> Value {
    let mut text = String::from("hf/cc-pvdz\n0 1\n");
    for (i, (sym, r)) in ATOMS.iter().enumerate() {
        let mut r = *r;
        if let Some((a, k, dx)) = shift
            && a == i
        {
            r[k] += dx;
        }
        text += &format!("{sym} {:.12} {:.12} {:.12}\n", r[0], r[1], r[2]);
    }
    let request = crate::input::parse(&text).unwrap();
    let edges = crate::edges();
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

/// Analytic gradient and Hessian against five-point differences (step 2·10⁻³ Å) of the energy
/// and the analytic gradient of the same model.
fn check(accuracy: Accuracy, energy_force: &[&str], grad_force: &[&str], hess_force: &[&str], gtol: f64, htol: f64) {
    let h = 2e-3;
    let g = gradient(&compute(Kind::Gradient, accuracy, grad_force, None));
    let Value::Hessian { hessian, .. } = compute(Kind::Hessian, accuracy, hess_force, None) else { panic!() };
    let mut fd_h = Mat::<f64>::zeros(9, 9);
    for x in 0..9 {
        let at = |dx: f64| Some((x / 3, x % 3, dx));
        let fd = five_point(|dx| vec![energy(&compute(Kind::Scf, accuracy, energy_force, at(dx)))], h)[0];
        assert!((fd - g[x]).abs() < gtol, "gradient {x}: analytic {} finite differences {fd}", g[x]);
        let row = five_point(|dx| gradient(&compute(Kind::Gradient, accuracy, grad_force, at(dx))), h);
        for y in 0..9 {
            fd_h[(x, y)] = row[y];
        }
    }
    for x in 0..9 {
        for y in 0..9 {
            let (a, b) = (hessian[(x, y)], fd_h[(x, y)]);
            assert!((a - b).abs() < htol, "Hessian ({x}, {y}): analytic {a} finite differences {b}");
        }
    }
}

/// The iterative route to the exact Hessian (integrals the SCF kept, Fock derivatives a batch of
/// atoms at a time, J/K a batch of densities at a time) gives the Hessian of the direct route, with
/// ample memory and with so little that the batches are small.
#[test]
fn exact_hessian_in_little_memory_equals_the_direct_one() {
    let hessian = |force: &[&str], memory| match compute_within(Kind::Hessian, Accuracy::Spectroscopic, force, None, memory, 0) {
        Value::Hessian { hessian, .. } => hessian,
        _ => unreachable!(),
    };
    let reference = hessian(&["hf.hess.exact"], u64::MAX);
    for memory in [u64::MAX, 240_000] {
        let h = hessian(&["ints.eri.direct", "hf.hess.exact.cphf"], memory);
        let err = (&h - &reference).norm_max();
        assert!(err < 1e-7, "memory {memory}: largest difference {err}");
    }
}

/// The same for the fitted Hessian: all atoms in one batch, and smaller batches (set directly:
/// water's are too small to need them) with the ŵ of earlier batches made again (no disk) or
/// read from a scratch file.
#[test]
fn fitted_hessian_in_little_memory_equals_the_direct_one() {
    let hessian = |force: &[&str], memory, disk| match compute_within(Kind::Hessian, Accuracy::Chemical, force, None, memory, disk) {
        Value::Hessian { hessian, .. } => hessian,
        _ => unreachable!(),
    };
    let fitted = ["hf.jk.df", "hf.hess.df.cphf"];
    let reference = hessian(&["hf.jk.df", "hf.hess.df"], u64::MAX, 0);
    for (atoms, disk) in [(None, 0), (Some(1), 0), (Some(1), 1 << 30), (Some(2), 1 << 30)] {
        let set = |a: usize| super::hess_cphf::TEST_ATOMS_PER_PASS.store(a, std::sync::atomic::Ordering::Relaxed);
        set(atoms.unwrap_or(0));
        let h = hessian(&fitted, u64::MAX, disk);
        set(0);
        let err = (&h - &reference).norm_max();
        assert!(err < 1e-6, "{atoms:?} atoms per pass, disk {disk}: largest difference {err}");
    }
}

#[test]
fn exact_derivatives_match_finite_differences() {
    check(Accuracy::Spectroscopic, &[], &[], &[], 1e-7, 1e-6);
}

/// At chemical accuracy the SCF is converged less tightly: the energy is still exact to second
/// order, analytic derivatives only to first (about 10⁻⁷ here).
#[test]
fn fitted_derivatives_match_finite_differences() {
    check(Accuracy::Chemical, &["hf.jk.df"], &["hf.grad.df"], &["hf.hess.df"], 1e-6, 1e-5);
}

/// The fitted energy only gives fitted derivatives and the exact energy exact ones: an SCF on
/// fitted J/K with an exact Hessian has no plan, and forcing either Hessian brings an energy of
/// its model (the exact one may still use fitted J/K on the way, refined to the exact energy).
#[test]
fn derivatives_use_the_model_of_their_energy() {
    let request =
        crate::input::parse("hf/cc-pvdz\n0 1\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n").unwrap();
    let edges = crate::edges();
    let given = request.given().unwrap();
    let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
    let plan = |force: &[&str]| {
        let steering = Steering { force: force.iter().map(|s| s.to_string()).collect(), ..Steering::default() };
        Planner::new(&edges, Accuracy::Chemical, u64::MAX, &steering)
            .unwrap()
            .solve(&shapes, &[Kind::Hessian])
            .map(|p| p.ids().iter().map(|s| s.to_string()).collect::<Vec<_>>())
    };
    let has = |p: &[String], id: &str| p.iter().any(|x| x == id);
    assert!(plan(&["hf.scf", "hf.jk.df", "hf.hess.exact"]).is_err());
    let fitted = plan(&["hf.hess.df"]).unwrap();
    assert!(has(&fitted, "hf.scf") && has(&fitted, "hf.jk.df"), "{fitted:?}");
    let exact = plan(&["hf.hess.exact"]).unwrap();
    assert!(!(has(&exact, "hf.scf") && has(&exact, "hf.jk.df")), "{exact:?}");
}
