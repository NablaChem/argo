//! The optimizer on cheap surfaces (`potential.rs`), from the start geometries in `tests/geometry/`.
//! Every feature has at least one test; the names state it.

use super::potential::{ForceField, Noisy, WithHessian, hessian};
use super::*;

/// Where the start geometries are: ARGO_OPT_DIR for others than those of the tests.
fn directory() -> String {
    std::env::var("ARGO_OPT_DIR").unwrap_or(format!("{}/tests/geometry", env!("CARGO_MANIFEST_DIR")))
}

/// Symbols and coordinates of a start geometry.
pub fn molecule(name: &str) -> (Vec<String>, Vec<f64>) {
    let path = format!("{}/{name}.toml", directory());
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    // The atoms are the lines of four words; everything here is independent of argo's parser.
    let (mut symbols, mut x) = (Vec::new(), Vec::new());
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let words: Vec<&str> = line.split_whitespace().collect();
        if words.len() == 4 {
            symbols.push(words[0].to_string());
            x.extend(words[1..].iter().map(|w| w.parse::<f64>().unwrap() / 0.529177210903));
        }
    }
    (symbols, x)
}

/// The start geometries of a set, a directory in that of all (""  for those directly in it).
pub fn cases(set: &str) -> Vec<String> {
    let prefix = if set.is_empty() { String::new() } else { format!("{set}/") };
    let mut names: Vec<String> = std::fs::read_dir(format!("{}/{set}", directory()))
        .unwrap()
        .filter_map(|e| Some(format!("{prefix}{}", e.unwrap().file_name().to_str()?.strip_suffix(".toml")?)))
        .collect();
    names.sort();
    names
}

pub fn charges(symbols: &[String]) -> Vec<u32> {
    symbols.iter().map(|s| crate::input::atomic_number(s).unwrap()).collect()
}

fn options(coordinates: Coordinates) -> Options {
    Options { coordinates, ..Options::default() }
}

fn run(name: &str, constraints: &[Constraint], o: &Options) -> (ForceField, Outcome) {
    let (symbols, x) = molecule(name);
    let mut ff = ForceField::new(&symbols, &x);
    let out = minimize(&mut ff, &charges(&symbols), &x, constraints, o).unwrap_or_else(|e| panic!("{name}: {e}"));
    (ff, out)
}

fn v(x: &[f64], i: usize) -> [f64; 3] {
    [x[3 * i], x[3 * i + 1], x[3 * i + 2]]
}
fn minus(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
pub fn distance(x: &[f64], i: usize, j: usize) -> f64 {
    let r = minus(v(x, i), v(x, j));
    dot(r, r).sqrt()
}
pub fn angle(x: &[f64], i: usize, j: usize, k: usize) -> f64 {
    let (a, b) = (minus(v(x, i), v(x, j)), minus(v(x, k), v(x, j)));
    let c = cross(a, b);
    dot(c, c).sqrt().atan2(dot(a, b)).to_degrees()
}
pub fn dihedral(x: &[f64], i: usize, j: usize, k: usize, l: usize) -> f64 {
    let (b1, b2, b3) = (minus(v(x, j), v(x, i)), minus(v(x, k), v(x, j)), minus(v(x, l), v(x, k)));
    let (n1, n2) = (cross(b1, b2), cross(b2, b3));
    (dot(b1, n2) * dot(b2, b2).sqrt()).atan2(dot(n1, n2)).to_degrees()
}
pub fn largest(g: &[f64]) -> f64 {
    g.iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// Lowest eigenvalue of the Hessian by differences, the six smallest in magnitude (rigid motions)
/// left out: independent of the optimizer's own check.
fn lowest_curvature(ff: &mut ForceField, x: &[f64]) -> f64 {
    let h = hessian(ff, x);
    let e = h.self_adjoint_eigen(faer::Side::Lower).unwrap();
    let mut e: Vec<f64> = (0..x.len()).map(|i| e.S().column_vector()[i]).collect();
    e.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
    e[6.min(e.len() - 1)..].iter().fold(f64::INFINITY, |m, &x| m.min(x))
}

/// Largest gradient element, lowest curvature: a minimum.
fn assert_minimum(name: &str, ff: &mut ForceField, out: &Outcome) {
    assert!(out.failure.is_none(), "{name}: {:?} after {} evaluations", out.failure, out.evaluations);
    let g = largest(&ff.point(&out.x).gradient);
    assert!(g < Convergence::Tight.thresholds().max_gradient, "{name}: gradient {g:.1e}");
    if out.x.len() > 6 {
        let lowest = lowest_curvature(ff, &out.x);
        assert!(lowest > -1e-4, "{name}: curvature {lowest:.1e}");
    }
}

// --- every start geometry -----------------------------------------------------------------------

/// All start geometries end in minima in internal coordinates, without falling back to Cartesian
/// ones, in few evaluations.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn every_case_converges_to_a_minimum_in_internal_coordinates() {
    let mut wrong = Vec::new();
    let mut total = 0;
    for name in cases("") {
        let (symbols, x) = molecule(&name);
        let mut ff = ForceField::new(&symbols, &x);
        let out = minimize(&mut ff, &charges(&symbols), &x, &[], &Options::default());
        let Ok(out) = out else {
            wrong.push(format!("{name}: {}", out.unwrap_err()));
            continue;
        };
        println!(
            "{name:<28} {:>3} atoms {:>4} evaluations {:>3} of the check, {} rebuilds, {} saddles left, {:?}, E {:.8} {:?} {:?}",
            symbols.len(),
            out.evaluations,
            out.check_evaluations,
            out.rebuilds,
            out.saddles_left,
            out.coordinates,
            out.energy,
            out.failure,
            out.minimum
        );
        total += out.evaluations;
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| assert_minimum(&name, &mut ff, &out))).is_err()
            || out.coordinates != Coordinates::Internal
        {
            wrong.push(format!("{name}: {:?} {:?}", out.failure, out.coordinates));
        }
    }
    println!("{total} evaluations");
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// So they do in Cartesian coordinates alone.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn every_case_converges_to_a_minimum_in_cartesian_coordinates() {
    // (Clusters are slow.)
    let o = Options { max_evaluations: Some(1000), ..options(Coordinates::Cartesian) };
    let mut wrong = Vec::new();
    for name in cases("") {
        let (symbols, x) = molecule(&name);
        let mut ff = ForceField::new(&symbols, &x);
        let out = minimize(&mut ff, &charges(&symbols), &x, &[], &o).unwrap();
        println!("{name:<28} {:>4} evaluations, E {:.8} {:?}", out.evaluations, out.energy, out.failure);
        if out.failure.is_some() || largest(&ff.point(&out.x).gradient) > 1e-4 {
            wrong.push(format!("{name}: {:?}", out.failure));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Redundant internal coordinates are there because they need fewer evaluations.
#[test]
fn internal_coordinates_need_fewer_evaluations_than_cartesian_ones() {
    let count = |c: Coordinates| -> usize {
        ["menthone", "baker/achtar10", "benzene-puckered", "methimazole", "butyne"]
            .iter()
            .map(|n| run(n, &[], &options(c)).1.evaluations)
            .sum()
    };
    let (internal, cartesian) = (count(Coordinates::Internal), count(Coordinates::Cartesian));
    assert!(internal < cartesian, "{internal} {cartesian}");
}

/// The result does not depend on where the molecule is and how it is turned.
#[test]
fn position_and_orientation_do_not_matter() {
    for name in ["baker/achtar10", "hcn-bent", "water-dimer"] {
        let (symbols, x) = molecule(name);
        let (s, c) = 0.7f64.sin_cos();
        let turned: Vec<f64> = x
            .chunks(3)
            .flat_map(|r| {
                let r = [c * r[0] - s * r[1], s * r[0] + c * r[1], r[2]];
                [r[0] + 3.0, c * r[1] - s * r[2] - 5.0, s * r[1] + c * r[2] + 20.0]
            })
            .collect();
        let solve = |x: &[f64]| {
            let mut ff = ForceField::new(&symbols, x);
            minimize(&mut ff, &charges(&symbols), x, &[], &Options::default()).unwrap()
        };
        let (a, b) = (solve(&x), solve(&turned));
        assert!((a.energy - b.energy).abs() < 1e-6, "{name}: {} {}", a.energy, b.energy);
        assert!(a.evaluations.abs_diff(b.evaluations) <= 3, "{name}: {} {}", a.evaluations, b.evaluations);
    }
}

// --- collinear atoms ----------------------------------------------------------------------------

/// Angles that become 180° on the way change the coordinates, and the optimization goes on in
/// internal ones.
#[test]
fn angles_becoming_linear_change_the_coordinates() {
    for (name, angles) in [
        ("hcn-bent", vec![[0, 1, 2]]),
        ("co2-bent", vec![[0, 1, 2]]),
        ("allene-bent", vec![[2, 3, 4]]),
        ("acetylene-cis", vec![[0, 1, 2], [1, 2, 3]]),
        ("butadiyne-zigzag", vec![[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5]]),
    ] {
        let start = molecule(name).1;
        let (_, out) = run(name, &[], &Options::default());
        let bent = angles.iter().any(|&[i, j, k]| angle(&start, i, j, k) < 170.0);
        assert!(out.rebuilds >= 1 || !bent, "{name}: no rebuild");
        assert_eq!(out.coordinates, Coordinates::Internal, "{name}");
        for [i, j, k] in angles {
            let a = angle(&out.x, i, j, k);
            assert!(a > 179.5, "{name}: {a}");
        }
    }
}

/// And exactly collinear atoms that have to bend.
#[test]
fn linear_angles_can_bend() {
    let (_, out) = run("water-linear", &[], &Options::default());
    let a = angle(&out.x, 1, 0, 2);
    assert!((a - 104.5).abs() < 1.0, "{a}");
    // SF₄ starts with one linear angle; its potential here bends it further.
    let (mut ff, out) = run("sf4", &[], &Options::default());
    assert_minimum("sf4", &mut ff, &out);
}

/// An angle driven through 180°: the coordinates have no dihedral or angle there.
#[test]
fn constraints_can_drive_an_angle_to_linear_and_away_from_it() {
    let fix = |degrees: f64| Constraint { what: Internal::Angle(1, 0, 2), target: Some(degrees.to_radians()) };
    let (_, out) = run("water-distorted", &[fix(180.0)], &Options::default());
    assert!(out.failure.is_none(), "{:?}", out.failure);
    assert!((angle(&out.x, 1, 0, 2) - 180.0).abs() < 1e-3, "{}", angle(&out.x, 1, 0, 2));
    let (_, out) = run("water-linear", &[fix(120.0)], &Options::default());
    assert!(out.failure.is_none(), "{:?}", out.failure);
    assert!((angle(&out.x, 1, 0, 2) - 120.0).abs() < 1e-3, "{}", angle(&out.x, 1, 0, 2));
}

/// The torsion of two groups at the ends of a linear chain is a coordinate.
#[test]
fn torsions_across_linear_chains_are_coordinates() {
    let (symbols, _) = molecule("butyne");
    let (_, out) = run("butyne", &[], &Options::default());
    let c = coords::Coords::build(&charges(&symbols), &out.x, &[], None);
    let across = |p: &coords::Primitive| {
        matches!(p, coords::Primitive::Dihedral(_, 0, 3, _) | coords::Primitive::Dihedral(_, 3, 0, _))
    };
    assert_eq!(c.primitives.iter().filter(|p| across(p)).count(), 9);
    assert_eq!(c.primitives.iter().filter(|p| matches!(p, coords::Primitive::LinearBend(..))).count(), 4);
}

// --- coordinates --------------------------------------------------------------------------------

/// B is the derivative of every coordinate, at linear and flat arrangements too.
#[test]
fn rows_of_b_are_derivatives_of_the_coordinates() {
    for name in cases("") {
        let (symbols, x) = molecule(&name);
        let c = coords::Coords::build(&charges(&symbols), &x, &[], None);
        for p in &c.primitives {
            let row = p.row(&x);
            for (k, &atom) in row.atoms.iter().enumerate() {
                for d in 0..3 {
                    let at = |h: f64| {
                        let mut y = x.clone();
                        y[3 * atom + d] += h;
                        p.value(&y)
                    };
                    // An angle has a kink at 180°, where it is no coordinate.
                    let slope = p.difference(at(1e-5), at(-1e-5)) / 2e-5;
                    assert!((slope - row.d[k][d]).abs() < 1e-5, "{name} {p:?}: {slope} {}", row.d[k][d]);
                }
            }
        }
    }
}

/// Every geometry gets coordinates for all its internal motions.
#[test]
fn coordinates_describe_every_internal_motion() {
    for name in cases("").iter().filter(|n| *n != "helium") {
        let (symbols, x) = molecule(name);
        let c = coords::Coords::build(&charges(&symbols), &x, &[], None);
        assert!(c.complete(&x), "{name}");
    }
}

/// Atoms that are not bonded are connected: a cluster has bonds and contacts from every atom to
/// every other, and contacts only between fragments.
#[test]
fn clusters_are_connected() {
    for (name, fragments) in [
        ("water-dimer", 2),
        ("water-hexamer", 6),
        ("benzene-water", 2),
        ("argon13", 13),
        ("methylthiophene-tyrosine", 2),
    ] {
        let (symbols, x) = molecule(name);
        let c = coords::Coords::build(&charges(&symbols), &x, &[], None);
        assert_eq!(coords::fragments(symbols.len(), &c.bonds).1, fragments, "{name}");
        let all: Vec<_> = c.bonds.iter().chain(&c.contacts).copied().collect();
        assert_eq!(coords::fragments(symbols.len(), &all).1, 1, "{name}");
    }
}

/// Third derivatives as large as those of real bonds do not look like negative curvature, nor does
/// the check then take more than its usual number of gradients.
#[test]
fn anharmonic_minima_are_recognized() {
    /// The force field and −c/6 Σ (x − x₀)³, which changes neither the gradient nor the Hessian at x₀.
    struct Cubic(ForceField, Vec<f64>, f64);
    impl Surface for Cubic {
        fn evaluate(&mut self, x: &[f64]) -> Result<Point, String> {
            let mut p = self.0.evaluate(x)?;
            for ((g, x), x0) in p.gradient.iter_mut().zip(x).zip(&self.1) {
                p.energy -= self.2 / 6.0 * (x - x0).powi(3);
                *g -= self.2 / 2.0 * (x - x0).powi(2);
            }
            Ok(p)
        }
        fn noise(&self) -> Noise {
            Noise { energy: 1e-8, gradient: 1e-6 }
        }
    }
    for name in ["hooh", "porphin", "menthone"] {
        let (_, out) = run(name, &[], &options(Coordinates::Internal));
        let (symbols, start) = molecule(name);
        for c in [2.0, -2.0] {
            let mut s = Cubic(ForceField::new(&symbols, &start), out.x.clone(), c);
            let o = minimize(&mut s, &charges(&symbols), &out.x, &[], &Options::default()).unwrap();
            println!("{name} {c}: {:?}, {} for the check", o.minimum, o.check_evaluations);
            assert_eq!(o.minimum.unwrap().nature, Nature::Minimum, "{name}");
            assert!(o.check_evaluations <= 14, "{name}: {}", o.check_evaluations);
        }
    }
}

/// An optimization that ends in another molecule says so: here a hydrogen atom pulled off a peroxide.
#[test]
fn changed_bonds_are_reported() {
    let far = |i, j| Constraint { what: Internal::Distance(i, j), target: Some(6.0) };
    let (_, out) = run("hooh", &[far(0, 1)], &options(Coordinates::Internal));
    assert_eq!((out.broken, out.formed), (vec![(0, 1)], vec![]));
    let (_, out) = run("hooh", &[], &options(Coordinates::Internal));
    assert_eq!((out.broken, out.formed), (vec![], vec![]));
}

// --- constraints --------------------------------------------------------------------------------

/// A target the molecule cannot reach (a torsion across a six-membered ring) is reported as a failure, with
/// a geometry in which the atoms are still apart.
#[test]
fn unreachable_targets_fail() {
    let what = Internal::Dihedral(2, 3, 4, 1);
    for coordinates in [Coordinates::Internal, Coordinates::Cartesian] {
        let fix = Constraint { what, target: Some(150f64.to_radians()) };
        let (_, out) = run("menthone", &[fix], &options(coordinates));
        assert!(out.failure.is_some(), "{coordinates:?}");
        assert!(out.energy.is_finite());
        let n = out.x.len() / 3;
        assert!((0..n).all(|j| (0..j).all(|i| distance(&out.x, i, j) > 1.0)), "{coordinates:?}");
    }
}

/// A torsion through a hydrogen bond, which wants to be linear, stops existing on the way: the failure says so.
#[test]
fn torsions_that_become_undefined_are_named() {
    let (symbols, x) = molecule("water-dimer");
    let c = coords::Coords::build(&charges(&symbols), &x, &[], None);
    let bonded = |i: usize, j: usize| c.bonds.contains(&(i.min(j), i.max(j)));
    let through = c.primitives.iter().find_map(|p| match *p {
        coords::Primitive::Dihedral(i, j, k, l) if bonded(j, k) && bonded(i, j) != bonded(k, l) => {
            Some(Internal::Dihedral(i, j, k, l))
        }
        _ => None,
    });
    let (_, out) = run("water-dimer", &[Constraint { what: through.unwrap(), target: None }], &Options::default());
    let why = out.failure.expect("no such minimum");
    assert!(why.contains("is undefined where three of its atoms are in line"), "{why}");
}

/// Holding: the value stays what it was, for each kind of constraint, in both coordinate systems.
/// Driving: it becomes the target. The rest of the gradient vanishes, and what remains is the
/// constraint's force.
#[test]
fn constraints_hold_and_drive_every_kind_of_coordinate() {
    let deg = f64::to_radians;
    let cases: Vec<(&str, Internal, f64)> = vec![
        ("hooh", Internal::Distance(1, 2), 3.2),
        ("hooh", Internal::Angle(0, 1, 2), deg(95.0)),
        ("hooh", Internal::Dihedral(0, 1, 2, 3), deg(-60.0)),
        ("hooh", Internal::Dihedral(0, 1, 2, 3), deg(180.0)),
        ("hooh", Internal::Component(0, 2), 2.5),
        ("menthone", Internal::Dihedral(3, 4, 8, 9), deg(150.0)),
        ("water-dimer", Internal::Distance(0, 3), 7.0),
        ("water-hexamer", Internal::Distance(0, 9), 11.0),
        ("butyne", Internal::Dihedral(4, 0, 3, 7), deg(10.0)),
        ("menthone", Internal::Distance(0, 20), 9.0),
    ];
    let value = |x: &[f64], w: &Internal| match *w {
        Internal::Distance(i, j) => distance(x, i, j),
        Internal::Angle(i, j, k) => deg(angle(x, i, j, k)),
        Internal::Dihedral(i, j, k, l) => deg(dihedral(x, i, j, k, l)),
        Internal::Component(i, d) => x[3 * i + d],
    };
    for (name, what, target) in cases {
        for coordinates in [Coordinates::Internal, Coordinates::Cartesian] {
            let start = value(&molecule(name).1, &what);
            for goal in [None, Some(target)] {
                let tag = format!("{name} {what:?} {goal:?} {coordinates:?}");
                let (ff, out) = run(name, &[Constraint { what, target: goal }], &options(coordinates));
                assert!(out.failure.is_none(), "{tag}: {:?}", out.failure);
                let wrap = |d: f64| if matches!(what, Internal::Dihedral(..)) { d.sin().atan2(d.cos()) } else { d };
                let miss = wrap(value(&out.x, &what) - goal.unwrap_or(start));
                assert!(miss.abs() < 1e-5, "{tag}: off by {miss:.1e}");
                // The gradient is that of the constraint times its force.
                let mut g = ff.point(&out.x).gradient;
                for k in 0..g.len() {
                    let at = |h: f64| {
                        let mut y = out.x.clone();
                        y[k] += h;
                        value(&y, &what)
                    };
                    g[k] -= out.constraints[0].1 * wrap(at(1e-5) - at(-1e-5)) / 2e-5;
                }
                assert!(largest(&g) < 1.1e-4, "{tag}: {:.1e} of the gradient is not the constraint's", largest(&g));
            }
        }
    }
}

/// Fixed components do not move at all, however many: an atom, a plane, all but one atom.
#[test]
fn fixed_components_stay_exactly_where_they_are() {
    let fix = |atoms: &[usize], directions: &[usize]| -> Vec<Constraint> {
        let pairs = atoms.iter().flat_map(|&a| directions.iter().map(move |&d| (a, d)));
        pairs.map(|(a, d)| Constraint { what: Internal::Component(a, d), target: None }).collect()
    };
    for (name, constraints) in [
        ("hooh", fix(&[0, 3], &[0, 1, 2])),
        ("hooh", fix(&[1, 2], &[0, 1, 2])),
        ("menthone", fix(&[1, 2, 3, 4, 5, 6], &[2])),
        ("water-distorted", fix(&[0, 1], &[0, 1, 2])),
        ("water-distorted", fix(&[0, 1, 2], &[0, 1, 2])),
        ("water-hexamer", fix(&[0, 3, 6, 9, 12, 15], &[0, 1, 2])),
    ] {
        let start = molecule(name).1;
        for coordinates in [Coordinates::Internal, Coordinates::Cartesian] {
            let (_, out) = run(name, &constraints, &options(coordinates));
            assert!(out.failure.is_none(), "{name}: {:?}", out.failure);
            for c in &constraints {
                let Internal::Component(a, d) = c.what else { unreachable!() };
                assert!((out.x[3 * a + d] - start[3 * a + d]).abs() < 1e-10, "{name} {a} {d}");
            }
        }
    }
}

/// Several constraints at once, some held, some driven, of different kinds.
#[test]
fn constraints_combine() {
    let c = [
        Constraint { what: Internal::Distance(1, 2), target: Some(2.9) },
        Constraint { what: Internal::Dihedral(0, 1, 2, 3), target: Some(0.5) },
        Constraint { what: Internal::Angle(0, 1, 2), target: None },
        Constraint { what: Internal::Component(1, 0), target: None },
    ];
    let start = molecule("hooh").1;
    let (_, out) = run("hooh", &c, &Options::default());
    assert!(out.failure.is_none(), "{:?}", out.failure);
    assert!((distance(&out.x, 1, 2) - 2.9).abs() < 1e-5);
    assert!((dihedral(&out.x, 0, 1, 2, 3).to_radians() - 0.5).abs() < 1e-5);
    assert!((angle(&out.x, 0, 1, 2) - angle(&start, 0, 1, 2)).abs() < 1e-3);
    assert!((out.x[3] - start[3]).abs() < 1e-8);
}

/// Constraints that say the same twice are one; those that contradict each other are refused before
/// anything is computed.
#[test]
fn redundant_constraints_are_accepted_and_contradictions_refused() {
    let d = |i, j, r| Constraint { what: Internal::Distance(i, j), target: Some(r) };
    let (_, out) = run("water-distorted", &[d(0, 1, 2.0), d(1, 0, 2.0)], &Options::default());
    assert!(out.failure.is_none() && (distance(&out.x, 0, 1) - 2.0).abs() < 1e-5);
    let (symbols, x) = molecule("water-distorted");
    for wrong in [vec![d(0, 1, 2.0), d(1, 0, 2.1)], vec![d(0, 1, 1.0), d(0, 2, 1.0), d(1, 2, 5.0)]] {
        let mut ff = ForceField::new(&symbols, &x);
        let e = minimize(&mut ff, &charges(&symbols), &x, &wrong, &Options::default()).unwrap_err();
        assert!(e.contains("constraints"), "{e}");
        assert_eq!(ff.evaluations, 0);
    }
}

/// Atoms that do not exist or appear twice are refused.
#[test]
fn impossible_constraints_are_refused() {
    let (symbols, x) = molecule("water-distorted");
    for what in
        [Internal::Distance(0, 3), Internal::Distance(1, 1), Internal::Angle(0, 1, 0), Internal::Component(5, 0)]
    {
        let mut ff = ForceField::new(&symbols, &x);
        let c = [Constraint { what, target: None }];
        assert!(minimize(&mut ff, &charges(&symbols), &x, &c, &Options::default()).is_err(), "{what:?}");
    }
}

// --- minimum or saddle point --------------------------------------------------------------------

/// Symmetric starts, whose gradient never breaks the symmetry, end in saddle points without the
/// check, and in minima with it.
#[test]
fn saddle_points_are_recognized_and_left() {
    for name in ["ammonia-planar", "water-linear", "ethane-eclipsed"] {
        let (mut ff, out) = run(name, &[], &Options { check_minimum: false, ..Options::default() });
        assert!(out.failure.is_none() && out.minimum.is_none(), "{name}");
        let saddle = lowest_curvature(&mut ff, &out.x);
        assert!(saddle < -1e-4, "{name} is no test: {saddle}");
        let (mut ff, below) = run(name, &[], &Options::default());
        assert_minimum(name, &mut ff, &below);
        assert!(below.saddles_left >= 1 && below.energy < out.energy - 1e-4, "{name}");
        assert_eq!(below.minimum.unwrap().nature, Nature::Minimum, "{name}");
    }
}

/// The check needs far fewer evaluations than a Hessian by differences (6N).
#[test]
fn the_sign_of_the_lowest_curvature_costs_less_than_a_hessian() {
    for name in ["menthone", "tetradecane", "water-hexamer"] {
        let (symbols, _) = molecule(name);
        let (_, out) = run(name, &[], &Options::default());
        let m = out.minimum.unwrap();
        println!("{name}: {} evaluations of {}, {m:?}", out.check_evaluations, 6 * symbols.len());
        assert!(out.check_evaluations * 3 < 6 * symbols.len() * (1 + out.saddles_left), "{name}");
    }
}

/// A surface that offers its Hessian is checked with it, to the same answer.
#[test]
fn an_exact_hessian_is_used_where_the_surface_offers_one() {
    for name in ["ammonia-planar", "hooh"] {
        let (symbols, x) = molecule(name);
        let mut s = WithHessian { surface: ForceField::new(&symbols, &x), hessians: 0 };
        let out = minimize(&mut s, &charges(&symbols), &x, &[], &Options::default()).unwrap();
        assert!(out.failure.is_none() && s.hessians >= 1 && out.check_evaluations == 0, "{name}");
        assert_eq!(out.minimum.unwrap().nature, Nature::Minimum);
        assert!((out.energy - run(name, &[], &Options::default()).1.energy).abs() < 1e-6, "{name}");
    }
}

/// Only motions the constraints allow count: planar ammonia held planar is a minimum.
#[test]
fn the_check_respects_constraints() {
    let flat: Vec<_> = (0..4).map(|a| Constraint { what: Internal::Component(a, 2), target: None }).collect();
    let (_, out) = run("ammonia-planar", &flat, &Options::default());
    assert!(out.failure.is_none() && out.saddles_left == 0);
    assert_eq!(out.minimum.unwrap().nature, Nature::Minimum);
    // A rotation barrier held at its top is a minimum in everything else; the curvature of the
    // constraint itself is accounted for.
    let top = [Constraint { what: Internal::Dihedral(2, 0, 1, 5), target: Some(0.0) }];
    let (_, out) = run("ethane-eclipsed", &top, &Options::default());
    assert_eq!((out.saddles_left, out.minimum.unwrap().nature), (0, Nature::Minimum));
}

// --- trouble ------------------------------------------------------------------------------------

/// Counts coordinates' failures: a surface whose energy has steps, so that the model is wrong at
/// every scale of the internal coordinates until the optimizer stalls.
struct Stalling {
    ff: ForceField,
    until: usize,
}

impl Surface for Stalling {
    fn evaluate(&mut self, x: &[f64]) -> Result<Point, String> {
        let mut p = self.ff.evaluate(x)?;
        // Every step looks uphill for a while.
        if self.ff.evaluations > 3 && self.ff.evaluations < self.until {
            p.energy += 1e-2 * self.ff.evaluations as f64;
        }
        Ok(p)
    }
}

/// An optimization that stalls in internal coordinates goes on in Cartesian ones and converges.
#[test]
fn stalled_optimizations_switch_to_cartesian_coordinates_and_converge() {
    for name in ["baker/achtar10", "butadiyne-zigzag"] {
        let (symbols, x) = molecule(name);
        let mut s = Stalling { ff: ForceField::new(&symbols, &x), until: 16 };
        let out = minimize(&mut s, &charges(&symbols), &x, &[], &Options::default()).unwrap();
        assert!(out.failure.is_none(), "{name}: {:?}", out.failure);
        assert_eq!(out.coordinates, Coordinates::Cartesian, "{name}");
        assert!(largest(&s.ff.point(&out.x).gradient) < 1e-4, "{name}");
    }
}

/// So does a constrained one, with the constraint kept.
#[test]
fn constraints_survive_the_switch_to_cartesian_coordinates() {
    let (symbols, x) = molecule("hooh");
    let mut s = Stalling { ff: ForceField::new(&symbols, &x), until: 16 };
    let c = [Constraint { what: Internal::Dihedral(0, 1, 2, 3), target: Some(1.0) }];
    let out = minimize(&mut s, &charges(&symbols), &x, &c, &Options::default()).unwrap();
    assert!(out.failure.is_none(), "{:?}", out.failure);
    assert_eq!(out.coordinates, Coordinates::Cartesian);
    assert!((dihedral(&out.x, 0, 1, 2, 3).to_radians() - 1.0).abs() < 1e-5);
}

/// Errors of the size of a chemical-accuracy SCF do not keep an optimization from converging.
#[test]
fn noise_below_the_thresholds_does_not_matter() {
    for name in ["menthone", "water-hexamer", "hcn-bent"] {
        let (symbols, x) = molecule(name);
        let noise = Noise { energy: 1e-7, gradient: 3e-6 };
        let mut s = Noisy { surface: ForceField::new(&symbols, &x), noise };
        let out = minimize(&mut s, &charges(&symbols), &x, &[], &Options::default()).unwrap();
        assert!(out.failure.is_none(), "{name}: {:?}", out.failure);
        assert_eq!(out.minimum.unwrap().nature, Nature::Minimum, "{name}");
    }
}

/// Where the errors are larger than the thresholds, it stops and says so, with the best geometry.
#[test]
fn noise_above_the_thresholds_is_named_as_the_reason() {
    let (symbols, x) = molecule("baker/achtar10");
    let noise = Noise { energy: 1e-5, gradient: 4e-4 };
    let mut s = Noisy { surface: ForceField::new(&symbols, &x), noise };
    let o = Options { convergence: Convergence::VeryTight, ..Options::default() };
    let out = minimize(&mut s, &charges(&symbols), &x, &[], &o).unwrap();
    assert!(out.failure.as_ref().is_some_and(|f| f.contains("errors of the gradient")), "{:?}", out.failure);
    let left = largest(&s.surface.point(&out.x).gradient);
    assert!(out.evaluations < 150 && left < 3e-3, "{} evaluations, {left:e}", out.evaluations);
}

/// A run cut short returns the best geometry seen.
#[test]
fn the_best_geometry_is_returned_when_the_evaluations_run_out() {
    let (ff, out) = run("menthone", &[], &Options { max_evaluations: Some(4), ..Options::default() });
    assert!(out.failure.is_some() && out.evaluations == 4);
    let start = ff.point(&molecule("menthone").1).energy;
    assert!(out.energy < start && (ff.point(&out.x).energy - out.energy).abs() < 1e-12);
}

/// Points of another surface do not enter the model, whatever is found there: a shorter step is tried from the same
/// geometry, and the surface is told which that is.
#[test]
fn points_of_another_surface_are_left_out() {
    struct Crossing {
        ff: ForceField,
        from: Option<Vec<f64>>,
        far: bool,
        seen: usize,
        visited: Vec<Vec<f64>>,
    }
    impl Surface for Crossing {
        fn evaluate(&mut self, x: &[f64]) -> Result<Point, String> {
            let step = |from: &Vec<f64>| from.iter().zip(x).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt();
            self.far = self.from.as_ref().is_some_and(|from| step(from) > 0.2);
            self.seen += usize::from(self.far);
            let mut p = self.ff.evaluate(x)?;
            if self.far {
                p.energy -= 1.0;
                p.gradient.iter_mut().for_each(|g| *g = -10.0 * *g);
            }
            Ok(p)
        }
        fn doubtful(&mut self) -> bool {
            self.far
        }
        fn stands_at(&mut self, x: &[f64]) {
            assert!(self.visited.iter().any(|v| v == x));
            self.from = Some(x.to_vec());
        }
        fn visited(&mut self, x: &[f64], _: &Point) {
            assert!(!self.far);
            self.visited.push(x.to_vec());
        }
    }
    let (_, out) = run("menthone", &[], &options(Coordinates::Internal));
    let (symbols, x) = molecule("menthone");
    let mut s = Crossing { ff: ForceField::new(&symbols, &x), from: None, far: false, seen: 0, visited: vec![] };
    let found = minimize(&mut s, &charges(&symbols), &x, &[], &options(Coordinates::Internal)).unwrap();
    assert!(found.failure.is_none() && s.seen > 0, "{:?} {}", found.failure, s.seen);
    assert!((found.energy - out.energy).abs() < 1e-6, "{} {}", found.energy, out.energy);
}

/// Failures of the surface are passed on.
#[test]
fn errors_of_the_surface_end_the_optimization() {
    struct Broken;
    impl Surface for Broken {
        fn evaluate(&mut self, _: &[f64]) -> Result<Point, String> {
            Err("SCF did not converge".into())
        }
    }
    let (symbols, x) = molecule("hooh");
    let e = minimize(&mut Broken, &charges(&symbols), &x, &[], &Options::default()).unwrap_err();
    assert_eq!(e, "SCF did not converge");
}

/// Tighter levels end closer to the minimum.
#[test]
fn convergence_levels_are_ordered() {
    let g = |convergence| {
        let (ff, out) = run("menthone", &[], &Options { convergence, check_minimum: false, ..Options::default() });
        let g = largest(&ff.point(&out.x).gradient);
        assert!(out.failure.is_none() && g <= convergence.thresholds().max_gradient);
        out.evaluations
    };
    let counts = [Convergence::Loose, Convergence::Tight, Convergence::VeryTight].map(g);
    assert!(counts[0] < counts[1] && counts[1] <= counts[2], "{counts:?}");
}

/// A converged geometry is recognized at the first evaluation.
#[test]
fn a_minimum_is_recognized_at_once() {
    let (symbols, x) = molecule("baker/achtar10");
    let mut ff = ForceField::new(&symbols, &x);
    let o = Options { convergence: Convergence::VeryTight, ..Options::default() };
    let first = minimize(&mut ff, &charges(&symbols), &x, &[], &o).unwrap();
    let again = minimize(&mut ff, &charges(&symbols), &first.x, &[], &Options::default()).unwrap();
    assert_eq!(again.evaluations, 1);
}

/// Measurement, not a test: the report of one case. ARGO_OPT_CASE=water5
#[test]
#[ignore]
fn report() {
    struct Loud(ForceField);
    impl Surface for Loud {
        fn evaluate(&mut self, x: &[f64]) -> Result<Point, String> {
            self.0.evaluate(x)
        }
        fn progress(&mut self, line: &str) {
            println!("{line}");
        }
    }
    for name in std::env::var("ARGO_OPT_CASE").unwrap().split(',') {
        let (symbols, x) = molecule(name);
        let mut s = Loud(ForceField::new(&symbols, &x));
        // ARGO_OPT_FIX="cartesian 2 3 4 5 150": a torsion (degrees), in Cartesian coordinates;
        // "internal 0 3 7": a distance (bohr), in internal ones.
        let fix = std::env::var("ARGO_OPT_FIX").unwrap_or_default();
        let w: Vec<f64> = fix.split_whitespace().filter_map(|w| w.parse().ok()).collect();
        let atom = |k: usize| w[k] as usize;
        let c: Vec<Constraint> = match w.len() {
            3 => vec![Constraint { what: Internal::Distance(atom(0), atom(1)), target: Some(w[2]) }],
            5 => vec![Constraint {
                what: Internal::Dihedral(atom(0), atom(1), atom(2), atom(3)),
                target: Some(w[4].to_radians()),
            }],
            _ => vec![],
        };
        let o = options(if fix.starts_with("cart") { Coordinates::Cartesian } else { Coordinates::Internal });
        let out = minimize(&mut s, &charges(&symbols), &x, &c, &o).unwrap();
        println!("{name}: {:?}", out.failure);
    }
}

/// Not a test: evaluations for every geometry in ARGO_OPT_DIR (or those of ARGO_OPT_CASE), without the
/// check of the minimum.
#[test]
#[ignore]
fn bench() {
    let chosen = std::env::var("ARGO_OPT_CASE").map(|c| c.split(',').map(String::from).collect());
    let mut total = 0;
    for name in chosen.unwrap_or_else(|_| cases("")) {
        let start = std::time::Instant::now();
        let (_, out) = run(&name, &[], &Options { check_minimum: false, ..Options::default() });
        total += out.evaluations;
        println!(
            "{name:<28} {:>4} E {:.8} {} rebuilds {:.1} s {:?} {}",
            out.evaluations,
            out.energy,
            out.rebuilds,
            start.elapsed().as_secs_f64(),
            out.coordinates,
            out.failure.unwrap_or("ok".into())
        );
    }
    println!("total {total}");
}

/// Not a test: the potential of ARGO_OPT_CASE for another optimizer. Reads a geometry per line (bohr)
/// and writes energy and gradient on the next.
#[test]
#[ignore]
fn serve() {
    let (symbols, x) = molecule(&std::env::var("ARGO_OPT_CASE").unwrap());
    let ff = ForceField::new(&symbols, &x);
    for line in std::io::stdin().lines() {
        let x: Vec<f64> = line.unwrap().split_whitespace().map(|w| w.parse().unwrap()).collect();
        let p = ff.point(&x);
        let g: Vec<String> = p.gradient.iter().map(|g| format!("{g:.12e}")).collect();
        println!("POINT {:.12} {}", p.energy, g.join(" "));
    }
}
