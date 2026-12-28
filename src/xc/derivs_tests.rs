//! Derivatives by the nuclei against finite differences on the same grid, which they match to rounding however coarse
//! it is, and against each other.

use faer::Mat;

use super::matrices::{Electrons, Points};
use super::matrices_tests::{COARSE, Case, differ, functional, on_cores, small};
use super::plan::cutoff;
use crate::grid::{Batch, GROUP, Spec};
use crate::hf::linalg::max_abs;
use crate::input::Molecule;
use crate::integrals::Basis;
use crate::planner::Accuracy;

/// Closed and open shells, light and heavy, with cells of the same and of different size: names in the reference data.
const CASES: [&str; 5] = ["water", "hydroxyl", "lithium hydride", "bromine", "hydrogen"];

/// Fewer points, for loops over many displacements.
const COARSER: Spec = Spec { radial: 12, angular: [14, 14, 26, 26, 14] };

/// The case with its atoms moved out of any symmetry, and coordinate `x` by `h` more; functions move along.
fn displaced(c: &Case, spec: Spec, cut: f64, x: usize, h: f64) -> Points {
    let mut mol = c.mol.clone();
    for (i, r) in mol.coords_bohr.iter_mut().flatten().enumerate() {
        *r += 0.05 * (2.3 * i as f64 + 0.4).sin() + if i == x { h } else { 0.0 };
    }
    let basis = c.basis.moved(&mol.coords_bohr);
    Points::on(&mol, &basis, spec, cut)
}

/// f′ from values at −2h, −h, h, 2h, element by element.
fn slope(at: &[Mat<f64>; 4], h: f64) -> Mat<f64> {
    let [a, b, c, d] = at;
    Mat::from_fn(a.nrows(), a.ncols(), |i, j| (a[(i, j)] - d[(i, j)] + 8.0 * (c[(i, j)] - b[(i, j)])) / (12.0 * h))
}

const STEPS: [f64; 4] = [-2.0, -1.0, 1.0, 2.0];

fn column(x: Vec<f64>) -> Mat<f64> {
    Mat::from_fn(x.len(), 1, |i, _| x[i])
}

#[test]
fn gradients_are_those_of_the_energy() {
    on_cores(3, || {
        for name in CASES {
            let c = small(name);
            let (d, h) = (c.densities(), 1e-3);
            let nx = 3 * c.mol.natm();
            let here = displaced(&c, COARSE, 1e-30, nx, 0.0);
            let there: Vec<[Points; 4]> =
                (0..nx).map(|x| STEPS.map(|s| displaced(&c, COARSE, 1e-30, x, s * h))).collect();
            for f in ["svwn", "pbe"].map(functional) {
                let all = [Electrons::Matrices(&d), Electrons::Orbitals(&c.c)].map(|e| here.gradient(&f, e));
                for (x, points) in there.iter().enumerate() {
                    let e = points.each_ref().map(|p| column(vec![p.energy(&f, Electrons::Matrices(&d)).energy]));
                    let want = slope(&e, h)[(0, 0)];
                    for g in &all {
                        assert_eq!(g.len(), nx);
                        assert!((g[x] - want).abs() < 2e-8, "{name} {f:?} {x}: {} {want}", g[x]);
                    }
                }
            }
        }
    });
}

/// The second derivatives, and all of the potentials' derivatives that a pass delivers.
fn second(points: &Points, f: &str, e: Electrons, memory: u64) -> (Mat<f64>, Vec<Vec<Mat<f64>>>) {
    let mut all = Vec::new();
    let h = points.second_derivatives(&functional(f), e, memory, &mut |x, v| {
        assert_eq!(x, all.len());
        all.push(v);
    });
    (h, all)
}

#[test]
fn second_derivatives_are_those_of_gradients_and_potentials() {
    on_cores(3, || {
        for name in CASES {
            let c = small(name);
            let (d, h) = (c.densities(), 1e-3);
            let nx = 3 * c.mol.natm();
            let here = displaced(&c, COARSER, 1e-30, nx, 0.0);
            let there: Vec<[Points; 4]> =
                (0..nx).map(|x| STEPS.map(|s| displaced(&c, COARSER, 1e-30, x, s * h))).collect();
            for f in ["svwn", "pbe"] {
                let (hessian, potentials) = second(&here, f, Electrons::Matrices(&d), u64::MAX);
                assert_eq!((hessian.nrows(), potentials.len()), (nx, nx));
                let f = functional(f);
                for (x, points) in there.iter().enumerate() {
                    let g = points.each_ref().map(|p| column(p.gradient(&f, Electrons::Matrices(&d))));
                    let want = slope(&g, h);
                    for y in 0..nx {
                        let (a, b) = (hessian[(x, y)], want[(y, 0)]);
                        assert!((a - b).abs() < 1e-6 * b.abs().max(1.0), "{name} {f:?} {x} {y}: {a} {b}");
                    }
                    let v = points.each_ref().map(|p| p.energy(&f, Electrons::Matrices(&d)).potentials);
                    assert_eq!(potentials[x].len(), d.len());
                    for (s, got) in potentials[x].iter().enumerate() {
                        let want = slope(&v.each_ref().map(|v| v[s].clone()), h);
                        let off = max_abs(&(got - &want));
                        assert!(off < 1e-6 * max_abs(&want).max(1.0), "{name} {f:?} {x} channel {s}: {off:e}");
                    }
                }
            }
        }
    });
}

/// Moving all atoms alike changes nothing.
#[test]
fn derivatives_add_up_to_zero_over_the_atoms() {
    on_cores(2, || {
        for name in CASES {
            let c = small(name);
            let points = displaced(&c, COARSER, 1e-30, usize::MAX, 0.0);
            let (n, natoms) = (c.basis.nbf, c.mol.natm());
            for f in ["svwn", "pbe"] {
                let g = points.gradient(&functional(f), Electrons::Orbitals(&c.c));
                let (h, v) = second(&points, f, Electrons::Orbitals(&c.c), u64::MAX);
                for x in 0..3 {
                    let total: f64 = (0..natoms).map(|a| g[3 * a + x]).sum();
                    assert!(total.abs() < 1e-10, "{name} {f}: {total:e}");
                    for y in 0..3 * natoms {
                        let total: f64 = (0..natoms).map(|a| h[(3 * a + x, y)]).sum();
                        assert!(total.abs() < 1e-9 * max_abs(&h).max(1.0), "{name} {f}: {total:e}");
                    }
                    for s in 0..c.c.len() {
                        let mut sum = Mat::<f64>::zeros(n, n);
                        (0..natoms).for_each(|a| sum += &v[3 * a + x][s]);
                        assert!(max_abs(&sum) < 1e-9, "{name} {f}: {:e}", max_abs(&sum));
                    }
                }
            }
        }
    });
}

/// With s functions only the density turns with the atoms: no torque, on a grid with directions enough.
#[test]
fn no_torque_on_a_density_of_s_functions() {
    let xyz = vec![[0.0, 0.0, 0.0], [0.3, 1.6, 0.2], [1.5, -0.4, 0.9]];
    let mol = Molecule::new(vec!["H".into(); 3], xyz, 1, 1, "sto-3g".into()).unwrap();
    let basis = Basis::new(&mol, "sto-3g").unwrap();
    let points = Points::on(&mol, &basis, Spec { radial: 60, angular: [50, 194, 590, 770, 590] }, 1e-12);
    let c = [Mat::from_fn(3, 1, |i, _| [0.45, 0.4, 0.3][i])];
    on_cores(2, || {
        for f in ["svwn", "pbe"] {
            let g = points.gradient(&functional(f), Electrons::Orbitals(&c));
            for (x, y) in [(0, 1), (1, 2), (2, 0)] {
                let of = |a: usize| mol.coords_bohr[a][x] * g[3 * a + y] - mol.coords_bohr[a][y] * g[3 * a + x];
                let torque: f64 = (0..3).map(of).sum();
                assert!(torque.abs() < 1e-5, "{f}: {torque:e}");
            }
        }
    });
}

/// A closed shell is an open one with equal spins, also for its potentials.
#[test]
fn derivatives_of_closed_shells_are_those_of_open_ones() {
    on_cores(2, || {
        for name in ["water", "lithium hydride"] {
            let c = small(name);
            let points = displaced(&c, COARSER, 1e-12, usize::MAX, 0.0);
            let two = [c.c[0].clone(), c.c[0].clone()];
            for f in ["svwn", "pbe"] {
                let [a, b] = [&c.c[..], &two].map(|c| points.gradient(&functional(f), Electrons::Orbitals(c)));
                assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-9), "{name} {f}");
                let (h, v) = second(&points, f, Electrons::Orbitals(&c.c), u64::MAX);
                let (h2, v2) = second(&points, f, Electrons::Orbitals(&two), u64::MAX);
                assert!(max_abs(&(&h - &h2)) < 1e-8 * max_abs(&h), "{name} {f}");
                for (one, two) in v.iter().zip(&v2) {
                    let off = two.iter().map(|v| max_abs(&(v - &one[0]))).fold(0.0, f64::max);
                    assert!(off < 1e-8 * max_abs(&one[0]).max(1.0), "{name} {f}: {off:e}");
                }
            }
        }
    });
}

/// How points are put into batches, how many cores there are and how many matrices fit into memory does not matter.
#[test]
fn batches_cores_and_memory_do_not_change_derivatives() {
    for name in ["water", "hydroxyl"] {
        let c = small(name);
        let whole = displaced(&c, COARSE, 1e-30, usize::MAX, 0.0);
        let mut halves = displaced(&c, COARSE, 1e-30, usize::MAX, 0.0);
        halves.grid.batches = (whole.grid.batches.iter())
            .flat_map(|b| {
                let half = (b.len() / 2).next_multiple_of(GROUP);
                [0..half, half..b.len()].into_iter().filter(|r| !r.is_empty()).map(|r| Batch {
                    x: std::array::from_fn(|k| b.x[k][r.clone()].to_vec()),
                    w: b.w[r.clone()].to_vec(),
                    atom: b.atom[r].to_vec(),
                    ..*b
                })
            })
            .collect();
        let d = c.densities();
        let all = |points: &Points, cores: usize, memory: u64, f: &str| {
            on_cores(cores, || {
                let g = points.gradient(&functional(f), Electrons::Matrices(&d));
                (g, second(points, f, Electrons::Matrices(&d), memory))
            })
        };
        for f in ["svwn", "pbe"] {
            let (g, (h, v)) = all(&whole, 1, u64::MAX, f);
            let one = (3 * 8 * c.basis.nbf * c.basis.nbf * d.len()) as u64;
            for (points, cores, memory) in [(&whole, 3, 0), (&whole, 2, 2 * one), (&halves, 2, u64::MAX)] {
                let (g2, (h2, v2)) = all(points, cores, memory, f);
                assert!(g.iter().zip(&g2).all(|(a, b)| (a - b).abs() < 1e-11 * a.abs().max(1.0)), "{name} {f}");
                assert!(max_abs(&(&h - &h2)) < 1e-11 * max_abs(&h), "{name} {f}");
                assert_eq!(v.len(), v2.len());
                let off = v.iter().zip(&v2).map(|(a, b)| differ(a, b)).fold(0.0, f64::max);
                assert!(off < 1e-10, "{name} {f}: {off:e}");
            }
        }
    }
}

/// What the cutoffs of the accuracy levels leave out: errors stay far below those of the grids.
#[test]
fn cutoffs_change_derivatives_little() {
    on_cores(3, || {
        for (name, f) in [("hydroxide", "pbe"), ("water", "svwn"), ("bromine", "pbe")] {
            let c = small(name);
            let d = c.densities();
            let at = |cut: f64| {
                let points = displaced(&c, COARSE, cut, usize::MAX, 0.0);
                let gradients = [Electrons::Matrices(&d), Electrons::Orbitals(&c.c)]
                    .map(|e| column(points.gradient(&functional(f), e)));
                (gradients, second(&points, f, Electrons::Matrices(&d), u64::MAX))
            };
            let ([exact, _], (h, v)) = at(1e-30);
            for (accuracy, within) in
                [(Accuracy::Screening, [1e-6, 1e-5, 1e-3]), (Accuracy::Chemical, [1e-7, 1e-6, 1e-4])]
            {
                let (gradients, (h2, v2)) = at(cutoff(accuracy));
                let g = gradients.iter().map(|g| max_abs(&(g - &exact))).fold(0.0, f64::max);
                let v = v.iter().zip(&v2).map(|(a, b)| differ(a, b)).fold(0.0, f64::max);
                let off = [g, max_abs(&(&h - &h2)), v];
                assert!(off.iter().zip(within).all(|(a, b)| *a < b), "{name} {f} {accuracy:?}: {off:?}");
            }
        }
    });
}

/// Atoms far apart: batches that miss functions, and atoms that miss batches, in one pass and in one for each atom.
#[test]
fn distant_atoms_are_left_out_without_loss() {
    let symbols = ["O", "H", "He", "H", "H"].map(String::from).to_vec();
    let xyz = vec![[0.0, 0.0, 0.0], [0.2, 1.7, 0.1], [9.0, 0.5, -0.3], [0.4, 14.0, 2.0], [-11.0, 3.0, 12.0]];
    let mol = Molecule::new(symbols, xyz, 0, 2, "def2-svp".into()).unwrap();
    let basis = Basis::new(&mol, "def2-svp").unwrap();
    let c = [7, 6].map(|n| Mat::from_fn(basis.nbf, n, |i, j| ((5 * i + 3 * j * i + 7 * j + n) as f64).sin() * 0.1));
    on_cores(3, || {
        for f in ["svwn", "pbe"] {
            let [exact, near] = [1e-30, 1e-8].map(|cut| Points::on(&mol, &basis, COARSE, cut));
            let share = near.work().near / exact.work().near;
            assert!(share < 0.8, "{share}");
            let gradient = |p: &Points| column(p.gradient(&functional(f), Electrons::Orbitals(&c)));
            assert!(max_abs(&(gradient(&exact) - gradient(&near))) < 1e-8, "{f}");
            let (h, v) = second(&exact, f, Electrons::Orbitals(&c), u64::MAX);
            for memory in [0, u64::MAX] {
                let (h2, v2) = second(&near, f, Electrons::Orbitals(&c), memory);
                assert!(max_abs(&(&h - &h2)) < 1e-7, "{f}: {:e}", max_abs(&(&h - &h2)));
                let off = v.iter().zip(&v2).map(|(a, b)| differ(a, b)).fold(0.0, f64::max);
                assert!(off < 1e-6, "{f}: {off:e}");
            }
        }
    });
}
