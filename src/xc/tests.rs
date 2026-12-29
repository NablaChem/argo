//! Against libxc itself (`tests/xc/pyscf.out`, by `run_pyscf.py` there), against differences, and of each other.

use super::kernels_gen::COMPONENTS;
use super::names_gen::{MIXTURES, NAMES, POTENTIALS};
use super::*;

const REFERENCE: &str = include_str!("../../tests/xc/pyscf.out");

fn weights(parts: &[(&str, f64)]) -> Mix {
    Mix::Weights(parts.iter().map(|p| (p.0.to_string(), p.1)).collect())
}

fn single(name: &str) -> Functional {
    Functional::new(&weights(&[(name, 1.0)])).unwrap()
}

/// Results of one point.
fn closed_at(f: &Functional, order: Order, rho: f64, sigma: f64) -> Vec<f64> {
    let mut out = vec![0.0; order.closed()];
    f.closed(order, &[rho], &[sigma], &mut out);
    out
}

fn open_at(f: &Functional, order: Order, x: [f64; 5]) -> Vec<f64> {
    let mut out = vec![0.0; order.open()];
    f.open(order, [&x[..1], &x[1..2]], [&x[2..3], &x[3..4], &x[4..5]], &mut out);
    out
}

/// Points of molecules: spin densities and gradients.
fn ordinary() -> Vec<[f64; 5]> {
    let mut points = Vec::new();
    for (i, n) in [1e-6, 1e-4, 3e-3, 0.02, 0.1, 0.4, 2.0, 30.0].into_iter().enumerate() {
        for (j, share) in [0.5, 0.4, 0.2, 0.93].into_iter().enumerate() {
            let x = 0.3 + 0.7 * ((3 * i + 5 * j) % 7) as f64;
            let (a, b): (f64, f64) = (n * share, n * (1.0 - share));
            let (aa, bb) = ((x * a.powf(4.0 / 3.0)).powi(2), (1.3 * x * b.powf(4.0 / 3.0)).powi(2));
            points.push([a, b, aa, 0.4 * (aa * bb).sqrt(), bb]);
        }
    }
    points
}

/// libxc's results in the order of argo, with the energy per volume. The density is what libxc's derivatives refer to:
/// each spin at least at the threshold.
fn expected(form: &str, gradient: bool, inputs: &[f64], values: &[f64]) -> Vec<f64> {
    let spins = if form == "closed" { 1 } else { 2 };
    let density: f64 = inputs[..spins].iter().map(|r| r.max(DENSITY)).sum();
    let places: Vec<usize> = match (form, gradient) {
        ("closed", false) => vec![0, 1, 3],
        ("open", false) => vec![0, 1, 2, 6, 7, 8],
        _ => (0..values.len()).collect(),
    };
    let mut out = vec![0.0; if form == "closed" { 6 } else { 21 }];
    for (k, v) in places.into_iter().zip(values) {
        out[k] = if k == 0 { v * density } else { *v };
    }
    out
}

/// All functionals, forms and orders at all points at once, so that groups mix all sorts of points.
#[test]
fn values_are_those_of_libxc() {
    let mut cases: Vec<(&str, &str, Vec<Vec<f64>>)> = Vec::new();
    for line in REFERENCE.lines().filter(|l| !l.starts_with('#')) {
        let mut words = line.split(' ');
        let (name, form) = (words.next().unwrap(), words.next().unwrap());
        let numbers = words.map(|w| w.parse().unwrap()).collect();
        match cases.last_mut() {
            Some(c) if c.0 == name && c.1 == form => c.2.push(numbers),
            _ => cases.push((name, form, vec![numbers])),
        }
    }
    assert_eq!(cases.len(), 2 * (COMPONENTS.len() + MIXTURES.len()));
    let mut wrong = Vec::new();
    for (name, form, points) in cases {
        let f = single(name);
        let n = points.len();
        let column = |k: usize| points.iter().map(|p| p[k]).collect::<Vec<f64>>();
        let spins = if form == "closed" { 1 } else { 2 };
        let inputs = match (spins, f.gradient()) {
            (1, false) => 1,
            (_, false) => 2,
            (1, true) => 2,
            _ => 5,
        };
        for order in [Order::Energy, Order::First, Order::Second] {
            let results = if spins == 1 { order.closed() } else { order.open() };
            let mut out = vec![f64::NAN; results * n];
            let columns: Vec<_> = (0..inputs).map(column).chain((inputs..5).map(|_| Vec::new())).collect();
            if spins == 1 {
                f.closed(order, &columns[0], &columns[1], &mut out);
            } else {
                f.open(order, [&columns[0], &columns[1]], [&columns[2], &columns[3], &columns[4]], &mut out);
            }
            for (p, numbers) in points.iter().enumerate() {
                let faint = spins == 2 && numbers[0].min(numbers[1]).max(DENSITY) < 1e-10 * numbers[0].max(numbers[1]);
                let e = expected(form, f.gradient(), &numbers[..inputs], &numbers[inputs..]);
                for k in 0..results {
                    let v = out[k * n + p];
                    let error = (v - e[k]).abs() / e[k].abs().max(1e-250);
                    if !(error < if k > 5 && faint { FAINT } else { TOLERANCE[order as usize] }) {
                        wrong.push(format!(
                            "{name} {form} {order:?} {k}: {v:e}, not {:e} ({error:.0e}) at {:?}",
                            e[k],
                            &numbers[..inputs]
                        ));
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// Largest relative differences from libxc, by the order of derivatives.
const TOLERANCE: [f64; 3] = [1e-12, 1e-12, 1e-11];

/// The same for second derivatives where one spin is all but absent: they are differences of large numbers there. (With
/// 50 digits, argo's are the more accurate ones.)
const FAINT: f64 = 2e-8;

#[test]
fn derivatives_are_those_of_differences() {
    // Fourth-order differences by each variable, relative to what a change of it by its own size does.
    let step = 2e-3;
    let slope = |f: &dyn Fn(f64) -> Vec<f64>, h: f64| -> Vec<f64> {
        let v = [f(-2.0 * h), f(-h), f(h), f(2.0 * h)];
        (0..v[0].len()).map(|k| (v[0][k] - 8.0 * v[1][k] + 8.0 * v[2][k] - v[3][k]) / (12.0 * h)).collect()
    };
    // Place of the second derivative by variables i ≤ j.
    let place = |i: usize, j: usize| match (i, j) {
        (0, _) if j < 2 => 6 + j,
        (1, 1) => 8,
        (0 | 1, _) => 9 + 3 * i + j - 2,
        (2, _) => 15 + j - 2,
        (3, _) => 18 + j - 3,
        _ => 20,
    };
    for c in COMPONENTS {
        let f = single(c.name);
        for x in ordinary() {
            let exact = open_at(&f, Order::Second, x);
            for i in 0..if f.gradient() { 5 } else { 2 } {
                let h = step * if i == 3 { (x[2] * x[4]).sqrt() } else { x[i] };
                let d = slope(
                    &|t| {
                        let mut y = x;
                        y[i] += t;
                        open_at(&f, Order::First, y)
                    },
                    h,
                );
                assert!((d[0] - exact[1 + i]).abs() * h < 1e-8 * step * exact[0].abs(), "{} {i} {x:?}", c.name);
                for j in i..if f.gradient() { 5 } else { 2 } {
                    let (a, b) = (d[1 + j], exact[place(i, j)]);
                    let scale = exact[1 + j].abs() / h * step + b.abs();
                    assert!((a - b).abs() < 1e-7 * scale.max(1e-300), "{} {i} {j} {x:?}: {a:e} {b:e}", c.name);
                }
            }
            let (rho, sigma) = (x[0] + x[1], x[2] + 2.0 * x[3] + x[4]);
            let exact = closed_at(&f, Order::Second, rho, sigma);
            let by_rho = slope(&|t| closed_at(&f, Order::First, rho + t, sigma), step * rho);
            let by_sigma = slope(&|t| closed_at(&f, Order::First, rho, sigma + t), step * sigma);
            let mut pairs = vec![(by_rho[0], exact[1]), (by_rho[1], exact[3])];
            if f.gradient() {
                pairs.extend([
                    (by_sigma[0], exact[2]),
                    (by_rho[2], exact[4]),
                    (by_sigma[1], exact[4]),
                    (by_sigma[2], exact[5]),
                ]);
            }
            for (a, b) in pairs {
                assert!((a - b).abs() < 1e-6 * b.abs(), "{} {rho} {sigma}: {a:e} {b:e}", c.name);
            }
        }
    }
}

#[test]
fn closed_shells_are_open_ones_with_equal_spins() {
    for c in COMPONENTS {
        let f = single(c.name);
        for x in ordinary() {
            let (rho, sigma) = (x[0] + x[1], x[2] + 2.0 * x[3] + x[4]);
            let o = open_at(&f, Order::Second, [0.5 * rho, 0.5 * rho, 0.25 * sigma, 0.25 * sigma, 0.25 * sigma]);
            let sum =
                |places: std::ops::Range<usize>, counts: &[f64]| places.zip(counts).map(|(k, c)| c * o[k]).sum::<f64>();
            let want = [
                o[0],
                sum(1..3, &[0.5, 0.5]),
                sum(3..6, &[0.25; 3]),
                sum(6..9, &[0.25, 0.5, 0.25]),
                sum(9..15, &[0.125; 6]),
                sum(15..21, &[1.0, 2.0, 2.0, 1.0, 2.0, 1.0]) / 16.0,
            ];
            for order in [Order::Energy, Order::First, Order::Second] {
                for (k, v) in closed_at(&f, order, rho, sigma).into_iter().enumerate() {
                    assert!((v - want[k]).abs() <= 1e-11 * want[k].abs(), "{} {k} {x:?}: {v:e} {:e}", c.name, want[k]);
                }
            }
        }
    }
}

/// The second-order energy of a change m of the spin density with a gradient of its own, and of the density likewise,
/// against differences of the open-shell energy.
#[test]
fn kernels_of_closed_shells_are_those_of_differences() {
    for c in COMPONENTS {
        let f = single(c.name);
        for x in ordinary() {
            let rho = x[0] + x[1];
            let gradient = [0.7 * rho.powf(4.0 / 3.0), -1.1 * rho.powf(4.0 / 3.0), 0.0];
            let (change, slope) =
                (0.8 * rho, [0.3 * rho.powf(4.0 / 3.0), 0.5 * gradient[1], 0.4 * rho.powf(4.0 / 3.0)]);
            let dot = |a: [f64; 3], b: [f64; 3]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
            let sigma = dot(gradient, gradient);
            for triplet in [false, true] {
                let mut k = vec![0.0; 6];
                if triplet {
                    f.triplet(&[rho], &[sigma], &mut k);
                    assert_eq!(k[..2], [0.0; 2]);
                } else {
                    f.closed(Order::Second, &[rho], &[sigma], &mut k);
                }
                let g = 2.0 * dot(gradient, slope);
                let exact =
                    k[3] * change * change + 2.0 * k[4] * change * g + k[5] * g * g + 2.0 * k[2] * dot(slope, slope);
                let energy = |t: f64| {
                    let sign = if triplet { -1.0 } else { 1.0 };
                    let spin = |s: f64| {
                        (0.5 * (rho + s * t * change), [0, 1, 2].map(|i| 0.5 * (gradient[i] + s * t * slope[i])))
                    };
                    let ((a, ga), (b, gb)) = (spin(1.0), spin(sign));
                    open_at(&f, Order::Energy, [a, b, dot(ga, ga), dot(ga, gb), dot(gb, gb)])[0]
                };
                let h = 0.01;
                let e = [-2.0, -1.0, 0.0, 1.0, 2.0].map(|i: f64| energy(i * h));
                let d = (-e[0] + 16.0 * e[1] - 30.0 * e[2] + 16.0 * e[3] - e[4]) / (12.0 * h * h);
                assert!(
                    (d - exact).abs() < 1e-6 * exact.abs() + 1e-10 * e[2].abs(),
                    "{} {triplet} {rho}: {d:e} {exact:e}",
                    c.name
                );
            }
        }
    }
}

#[test]
fn points_do_not_depend_on_their_company_and_orders_agree() {
    let points = ordinary();
    let columns: Vec<Vec<f64>> = (0..5).map(|k| points.iter().map(|p| p[k]).collect()).collect();
    for name in ["lda_c_vwn", "hyb_gga_xc_pbeh"] {
        let f = single(name);
        for n in [0, 1, 7, 8, 9, 21] {
            let some: Vec<&[f64]> = columns.iter().map(|c| &c[..n]).collect();
            let mut all = vec![f64::NAN; 21 * n];
            f.open(Order::Second, [some[0], some[1]], [some[2], some[3], some[4]], &mut all);
            for order in [Order::Energy, Order::First] {
                let mut out = vec![f64::NAN; order.open() * n];
                f.open(order, [some[0], some[1]], [some[2], some[3], some[4]], &mut out);
                assert!(out.iter().zip(&all).all(|(a, b)| (a - b).abs() <= 1e-13 * b.abs()));
            }
            for p in 0..n {
                let one = open_at(&f, Order::Second, points[p]);
                assert!((0..21).all(|k| one[k] == all[k * n + p]));
            }
        }
    }
}

#[test]
fn shorthands_and_dictionaries_give_components_and_exact_exchange() {
    let f = |mix: &Mix| Functional::new(mix).unwrap();
    let short = |s: &str| f(&Mix::Shorthand(s.into()));
    assert_eq!(short("svwn"), f(&weights(&[("lda_c_vwn", 1.0), ("lda_x", 1.0)])));
    assert_eq!(short("PBE"), f(&weights(&[("gga_x_pbe", 1.0), ("GGA_C_PBE", 1.0)])));
    assert_eq!(short("pbe0"), f(&weights(&[("gga_x_pbe", 0.75), ("gga_c_pbe", 1.0), ("hf", 0.25)])));
    assert_ne!(short("pbe0"), short("pbe"));
    assert_eq!(short("pbe0").exact_exchange, 0.25);
    assert_eq!(short("pbe0").to_string(), "{ gga_x_pbe = 0.75, gga_c_pbe = 1, hf = 0.25 }");
    // Weights add up over mixtures, and shares of exact exchange with them.
    let half = f(&weights(&[("hyb_gga_xc_pbeh", 0.5), ("gga_x_pbe", 0.1), ("hf", 0.05)]));
    assert_eq!(half, f(&weights(&[("gga_x_pbe", 0.475), ("gga_c_pbe", 0.5), ("hf", 0.175)])));
    assert_eq!(f(&weights(&[("lda_x", 1.0), ("gga_x_pbe", 0.0)])), single("lda_x"));

    assert!(!short("svwn").gradient() && short("pbe").gradient());
    assert_eq!(short("svwn").missing(), None);
    assert_eq!(single("gga_x_pbe").missing(), Some("correlation"));
    assert_eq!(single("lda_c_vwn").missing(), Some("exchange"));
    assert_eq!(f(&weights(&[("gga_c_pbe", 1.0), ("hf", 1.0)])).missing(), None);

    // Exact exchange alone is a functional, of no components; shares that cancel leave none.
    let hf = f(&weights(&[("hf", 1.0)]));
    assert!(hf.components.is_empty() && hf.exact_exchange == 1.0 && !hf.gradient());
    assert_eq!((hf.missing(), hf.to_string().as_str()), (Some("correlation"), "{ hf = 1 }"));
    let none = f(&weights(&[("hyb_gga_xc_pbeh", 0.3), ("hf", -0.3 * 0.25)]));
    assert_eq!(none.exact_exchange, 0.0);
    assert!(Functional::new(&weights(&[("hf", 0.0)])).is_err());
}

#[test]
fn wrong_names_and_weights_are_told_apart() {
    let short = |s: &str| Functional::new(&Mix::Shorthand(s.into())).unwrap_err();
    let one = |s: &str| Functional::new(&weights(&[(s, 1.0)])).unwrap_err();
    for (message, part) in [
        (short("pbee"), "unknown functional 'pbee'; did you mean 'pbe'?"),
        (short("zzzzzzz"), "known: svwn, pbe, pbe0"),
        (short("pbe,pbe"), "is not a shorthand; give names of libxc"),
        (short("gga_x_pbe"), "is not a shorthand; give names of libxc"),
        (short("gga_x_b88"), "gga_x_b88 is known to libxc, but not available yet"),
        (one("gga_x_b88"), "gga_x_b88 is known to libxc, but not available yet"),
        (one("hyb_gga_xc_b3lyp"), "hyb_gga_xc_b3lyp is known to libxc, but not available yet"),
        (one("gga_x_pbee"), "unknown functional 'gga_x_pbee'; did you mean 'gga_x_pbe'?"),
        (one("lda_k_tf"), "kinetic energy"),
        (one("gga_x_lb"), "gives a potential, but no energy"),
        (one("pbe"), "is a shorthand and stands alone; among weights write gga_x_pbe = 1, gga_c_pbe = 1"),
        (Functional::new(&weights(&[])).unwrap_err(), "needs a component"),
        (Functional::new(&weights(&[("lda_x", 0.0)])).unwrap_err(), "needs a component"),
        (Functional::new(&weights(&[("lda_x", f64::NAN)])).unwrap_err(), "not a number"),
        (Functional::new(&weights(&[("lda_x", 1.0), ("LDA_X", 1.0)])).unwrap_err(), "given twice"),
    ] {
        assert!(message.contains(part), "{message}");
    }
}

#[test]
fn every_name_of_libxc_has_its_place() {
    // (711 functionals, 16 of them by an older name too.)
    assert!(NAMES.is_sorted() && NAMES.len() == 727);
    assert!(COMPONENTS.iter().all(|c| NAMES.contains(&c.name)));
    for m in MIXTURES {
        assert!(NAMES.contains(&m.name) && m.components.iter().all(|p| COMPONENTS.iter().any(|c| c.name == p.0)));
    }
    assert_eq!(POTENTIALS.len(), 7);
    // Every other one has a message that says why it is refused.
    for name in NAMES {
        let result = Functional::new(&weights(&[(name, 1.0)]));
        let known = COMPONENTS.iter().any(|c| c.name == *name) || MIXTURES.iter().any(|m| m.name == *name);
        assert!(result.is_ok() == known && !matches!(result, Err(e) if e.contains("unknown")), "{name}");
    }
}
