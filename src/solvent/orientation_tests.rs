//! How the grids on the cavity turn: with the molecule at its own reference, and smoothly from a kept one.

use faer::Mat;

use super::orientation::{Frame, Orientation};

type Molecule = (&'static str, Vec<u32>, Vec<[f64; 3]>);

/// Molecules of every kind of symmetry (bohr).
fn cases() -> Vec<Molecule> {
    let s = 0.63;
    let ring = |n: usize, r: f64, h: f64, from: f64| -> Vec<[f64; 3]> {
        let at = |i: usize| from + 2.0 * std::f64::consts::PI * i as f64 / n as f64;
        (0..n).map(|i| [r * at(i).cos(), r * at(i).sin(), h]).collect()
    };
    let mut ammonia = vec![[0.0, 0.0, 0.3]];
    ammonia.extend(ring(3, 0.94, 0.0, 0.2));
    let mut benzene = ring(6, 1.39, 0.0, 0.0);
    benzene.extend(ring(6, 2.47, 0.0, 0.0));
    // The six fluorine atoms are where a cube has its faces.
    let mut octahedron = vec![[0.0; 3]];
    octahedron.extend((0..6).map(|i| std::array::from_fn(|k| if k == i / 2 { [1.5, -1.5][i % 2] } else { 0.0 })));
    vec![
        ("water", vec![8, 1, 1], vec![[0.0, 0.0, 0.12], [0.0, 0.76, -0.47], [0.0, -0.76, -0.47]]),
        ("peroxide", vec![8, 8, 1, 1], vec![[0.0, 0.7, 0.0], [0.0, -0.7, 0.0], [0.8, 0.9, 0.5], [-0.8, -0.9, 0.5]]),
        ("ammonia", vec![7, 1, 1, 1], ammonia),
        ("benzene", [[6; 6], [1; 6]].concat(), benzene),
        ("methane", vec![6, 1, 1, 1, 1], vec![[0.0; 3], [s, s, s], [-s, -s, s], [-s, s, -s], [s, -s, -s]]),
        ("hexafluoride", vec![16, 9, 9, 9, 9, 9, 9], octahedron),
        ("hydrogen cyanide", vec![1, 6, 7], vec![[0.0, 0.0, -1.07], [0.0; 3], [0.0, 0.0, 1.15]]),
        ("nitrogen", vec![7, 7], vec![[0.0; 3], [0.0, 0.0, 1.1]]),
        ("neon", vec![10], vec![[0.3, 0.2, 0.1]]),
    ]
    .into_iter()
    .map(|(name, z, at)| (name, z, at.iter().map(|x| x.map(|x| 1.9 * x)).collect()))
    .collect()
}

/// Some rotation.
pub(crate) fn rotation(seed: usize) -> [[f64; 3]; 3] {
    let x = |k: usize| ((seed * 5 + k) as f64 * 1.7 + 0.3).sin();
    let q = [x(0), x(1), x(2), x(3)];
    let n = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    let [w, a, b, c] = q.map(|x| x / n);
    [
        [1.0 - 2.0 * (b * b + c * c), 2.0 * (a * b - w * c), 2.0 * (a * c + w * b)],
        [2.0 * (a * b + w * c), 1.0 - 2.0 * (a * a + c * c), 2.0 * (b * c - w * a)],
        [2.0 * (a * c - w * b), 2.0 * (b * c + w * a), 1.0 - 2.0 * (a * a + b * b)],
    ]
}

pub(crate) fn turned(r: &[[f64; 3]; 3], at: &[[f64; 3]]) -> Vec<[f64; 3]> {
    at.iter().map(|x| r.map(|row| (0..3).map(|k| row[k] * x[k]).sum())).collect()
}

/// A function of nuclei and grids that changes when either turns alone: a cubic field of every atom's points at the others.
/// (Different for atoms that symmetry does not make equal.)
fn field(z: &[u32], at: &[[f64; 3]], o: &Orientation) -> f64 {
    let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].map(|e| o.direction(&e));
    let mut sum = 0.0;
    for (a, ra) in at.iter().enumerate() {
        for (b, rb) in at.iter().enumerate().filter(|(b, _)| *b != a) {
            let d: [f64; 3] = std::array::from_fn(|k| ra[k] - rb[k]);
            let r2: f64 = d.iter().map(|x| x * x).sum();
            let quartic: f64 = axes.iter().map(|e| (0..3).map(|k| e[k] * d[k]).sum::<f64>().powi(4)).sum();
            sum += f64::from(z[a] * z[b]).sqrt() * quartic / (1.0 + r2 * r2);
        }
    }
    sum
}

fn at_rest(z: &[u32], at: &[[f64; 3]], o: &Orientation) -> (Vec<[f64; 3]>, Mat<f64>) {
    let n = 3 * at.len();
    let e = |x: usize, y: usize, hx: f64, hy: f64| {
        let mut at = at.to_vec();
        at[x / 3][x % 3] += hx;
        at[y / 3][y % 3] += hy;
        field(z, &at, o)
    };
    let h = 1e-3;
    let first = (0..n).map(|x| {
        (8.0 * (e(x, x, h, 0.0) - e(x, x, -h, 0.0)) - e(x, x, 2.0 * h, 0.0) + e(x, x, -2.0 * h, 0.0)) / (12.0 * h)
    });
    let first: Vec<f64> = first.collect();
    let second = |h: f64| {
        Mat::from_fn(n, n, |x, y| (e(x, y, h, h) - e(x, y, h, -h) - e(x, y, -h, h) + e(x, y, -h, -h)) / (4.0 * h * h))
    };
    let second = (second(1e-3) * faer::Scale(4.0) - second(2e-3)) * faer::Scale(1.0 / 3.0);
    (first.chunks(3).map(|g| [g[0], g[1], g[2]]).collect(), second)
}

/// Turned molecules have turned grids, up to symmetries of the molecule and the grids, also with coordinates that are rounded
/// or slightly off, with atoms in another order, and in the mirror.
#[test]
fn grids_turn_with_the_molecule() {
    for (name, z, at) in cases() {
        let of = |z: &[u32], at: &[[f64; 3]]| field(z, at, &Orientation::of(z, at, &Frame::Own));
        let before = of(&z, &at);
        for seed in 0..12 {
            let r = rotation(seed);
            let exact = turned(&r, &at);
            assert!((of(&z, &exact) - before).abs() < 1e-11 * before.abs().max(1.0), "{name} {seed}");
            let rounded: Vec<[f64; 3]> = exact.iter().map(|x| x.map(|x| (x * 1e6).round() * 1e-6)).collect();
            let off = of(&z, &rounded) - before;
            assert!(off.abs() < 3e-5 * before.abs().max(1.0), "{name} {seed} rounded: {off:e}");
            let mirror: Vec<[f64; 3]> = exact.iter().map(|x| [-x[0], x[1], x[2]]).collect();
            assert!((of(&z, &mirror) - before).abs() < 1e-11 * before.abs().max(1.0), "{name} {seed} mirror");
            let (mut z, mut other) = (z.clone(), exact);
            (0..seed % z.len()).for_each(|_| (z.rotate_left(1), other.rotate_left(1)).1);
            assert!((of(&z, &other) - before).abs() < 1e-11 * before.abs().max(1.0), "{name} {seed} in another order");
        }
    }
}

/// From a kept reference: turning the molecule turns the grids; first and second derivatives are differences, at the
/// reference and elsewhere.
#[test]
fn derivatives_of_the_orientation_are_differences() {
    for (name, z, at) in cases().into_iter().filter(|c| c.1.len() > 1) {
        let n = 3 * z.len();
        let frame = Frame::At(at.clone().into());
        for (what, size) in [("at the reference", 0.0), ("near it", 0.05), ("off it", 0.3)] {
            let here: Vec<[f64; 3]> = turned(&rotation(3), &at)
                .iter()
                .enumerate()
                .map(|(a, x)| std::array::from_fn(|k| x[k] + size * ((3 * a + k) as f64 * 1.9 + 0.4).sin()))
                .collect();
            let here = if size == 0.0 { at.clone() } else { here };
            let of = |at: &[[f64; 3]]| field(&z, at, &Orientation::of(&z, at, &frame));
            let first = |at: &[[f64; 3]]| {
                let o = Orientation::of(&z, at, &frame);
                let mut g = at_rest(&z, at, &o).0;
                o.turn(&mut g);
                g.concat()
            };
            let o = Orientation::of(&z, &here, &frame);
            let line = ["hydrogen cyanide", "nitrogen"].contains(&name);
            // (An axis that turned by more than a right angle, or bent, is far from the reference, but as smooth.)
            assert!(line || !o.worn, "{name} {what}");
            let (g, mut second) = at_rest(&z, &here, &o);
            o.turn_second(&g, &mut second);
            let found = first(&here);
            for x in 0..n {
                let moved = |h: f64| {
                    let mut at = here.clone();
                    at[x / 3][x % 3] += h;
                    at
                };
                let h = 1e-3;
                let [p, m, pp, mm] = [h, -h, 2.0 * h, -2.0 * h].map(|h| of(&moved(h)));
                let expected = (8.0 * (p - m) - pp + mm) / (12.0 * h);
                assert!((found[x] - expected).abs() < 1e-7, "{name} {what} {x}: {} {expected}", found[x]);
                let [p, m, pp, mm] = [h, -h, 2.0 * h, -2.0 * h].map(|h| first(&moved(h)));
                for y in 0..n {
                    let expected = (8.0 * (p[y] - m[y]) - pp[y] + mm[y]) / (12.0 * h);
                    let off = second[(y, x)] - expected;
                    assert!(off.abs() < 1e-5, "{name} {what} {y} {x}: {} {expected}", second[(y, x)]);
                }
            }
            // At their own reference and from another one nuclei out of line have no torque.
            let torque: f64 = (0..3)
                .map(|j| {
                    let (k, l) = ((j + 1) % 3, (j + 2) % 3);
                    (0..z.len())
                        .map(|a| here[a][k] * found[3 * a + l] - here[a][l] * found[3 * a + k])
                        .sum::<f64>()
                        .abs()
                })
                .fold(0.0, f64::max);
            assert!(line && size > 0.0 || torque < 1e-7, "{name} {what}: torque {torque:e}");
        }
    }
}

/// References too far away are told from others.
#[test]
fn references_wear_out() {
    let bent = |angle: f64| {
        let (s, c) = angle.to_radians().sin_cos();
        vec![[2.0 * s, 0.0, 2.0 * c], [0.0; 3], [0.0, 0.0, -2.2]]
    };
    let z = [1, 6, 7];
    let worn = |from: f64, to: f64| Orientation::of(&z, &bent(to), &Frame::At(bent(from).into())).worn;
    for (from, to, expected) in [
        (0.0, 0.0, false),
        (0.0, 5.0, false),
        (0.0, 40.0, true),
        (40.0, 0.0, true),
        (40.0, 5.0, true),
        (70.0, 80.0, false),
    ] {
        assert_eq!(worn(from, to), expected, "{from} to {to}");
    }
    for (name, z, at) in cases() {
        assert!(!Orientation::of(&z, &at, &Frame::Own).worn, "{name}");
        let (own, kept) =
            (Orientation::of(&z, &at, &Frame::Own), Orientation::of(&z, &at, &Frame::At(at.clone().into())));
        assert!(own.same(&kept, 1e-12), "{name}");
    }
}
