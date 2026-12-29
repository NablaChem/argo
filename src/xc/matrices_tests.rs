//! Energies, potentials and responses on grids: against PySCF (tests/xc/run_matrices.py) and against each other.

use faer::Mat;

use super::matrices::{Change, Electrons, Points, Response, Xc};
use super::names::Mix;
use super::plan::{Work, atoms_together, cutoff, spec};
use super::{Functional, matrices::kernel_bytes};
use crate::grid::Spec;
use crate::hf::linalg::{dot, max_abs};
use crate::input::Molecule;
use crate::integrals::Basis;
use crate::planner::Accuracy;

const REFERENCE: &str = include_str!("../../tests/xc/matrices.out");

/// What PySCF gives for a functional: E, electrons and V of every channel.
struct Expected {
    functional: String,
    energy: f64,
    electrons: Vec<f64>,
    potentials: Vec<Vec<f64>>,
}

pub(super) struct Case {
    pub name: String,
    pub mol: Molecule,
    pub basis: Basis,
    /// Occupied orbitals of every channel.
    pub c: Vec<Mat<f64>>,
    expected: Vec<Expected>,
}

impl Case {
    pub fn densities(&self) -> Vec<Mat<f64>> {
        let w = if self.c.len() == 1 { 2.0 } else { 1.0 };
        self.c.iter().map(|c| c * c.transpose() * faer::Scale(w)).collect()
    }
}

fn numbers(words: &str) -> Vec<f64> {
    words.split_whitespace().map(|w| w.parse().unwrap()).collect()
}

fn cases() -> Vec<Case> {
    REFERENCE.split("molecule ").skip(1).map(case).collect()
}

fn case(text: &str) -> Case {
    let mut lines = text.lines();
    let name = lines.next().unwrap().to_string();
    let head: Vec<&str> = lines.next().unwrap().split(' ').collect();
    let (mut symbols, mut atoms, mut c, mut expected) = (Vec::new(), Vec::new(), Vec::new(), Vec::<Expected>::new());
    let n: usize = head[4].parse().unwrap();
    for line in lines {
        let (key, rest) = line.split_once(' ').unwrap();
        match key {
            "atom" => {
                let (symbol, x) = rest.split_once(' ').unwrap();
                symbols.push(symbol.to_string());
                atoms.push(numbers(x).try_into().unwrap());
            }
            "orbitals" => {
                let (count, x) = rest.split_once(' ').unwrap();
                let x = numbers(x);
                c.push(Mat::from_fn(n, count.parse().unwrap(), |i, j| x[j * n + i]));
            }
            "functional" => {
                let (functional, x) = rest.split_once(' ').unwrap();
                let x = numbers(x);
                expected.push(Expected {
                    functional: functional.into(),
                    energy: x[0],
                    electrons: x[1..].to_vec(),
                    potentials: Vec::new(),
                });
            }
            "potential" => expected.last_mut().unwrap().potentials.push(numbers(rest)),
            _ => panic!("{line}"),
        }
    }
    let mol =
        Molecule::new(symbols, atoms, head[2].parse().unwrap(), head[3].parse().unwrap(), head[1].into()).unwrap();
    let basis = Basis::new(&mol, head[1]).unwrap();
    assert_eq!(basis.nbf, n);
    // The functions are those of PySCF, in its order: the orbitals are orthonormal.
    let s = crate::integrals::overlap(&basis);
    for c in &c {
        let one = c.transpose() * &s * c;
        assert!(max_abs(&(one - Mat::<f64>::identity(c.ncols(), c.ncols()))) < 1e-8, "{name}");
    }
    Case { name, mol, basis, c, expected }
}

pub(super) fn functional(name: &str) -> Functional {
    Functional::new(&Mix::Shorthand(name.into())).unwrap()
}

pub(super) fn small(name: &str) -> Case {
    REFERENCE.split("molecule ").find(|t| t.starts_with(&format!("{name}\n"))).map(case).unwrap()
}

/// Loops run inside a pool, as those of a plan do.
pub(super) fn on_cores<T: Send>(cores: usize, f: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new().num_threads(cores).build().unwrap().install(f)
}

/// A coarse grid, on which everything has to agree with itself.
pub(super) const COARSE: Spec = Spec { radial: 25, angular: [14, 26, 50, 50, 26] };

/// Matrices of no special form, the same ones every time.
fn some(rows: usize, cols: usize, seed: usize) -> Mat<f64> {
    Mat::from_fn(rows, cols, |i, j| ((3 * i + 7 * j + 11 * seed) as f64).sin() * 0.1)
}

fn symmetric(n: usize, seed: usize) -> Mat<f64> {
    let a = some(n, n, seed);
    &a + a.transpose()
}

pub(super) fn differ(a: &[Mat<f64>], b: &[Mat<f64>]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| max_abs(&(a - b))).fold(0.0, f64::max)
}

/// (Elements of V are off by up to 3e-7 in PySCF, too, with argo's largest rule, 770 directions, in place of 1454.)
#[test]
fn energies_and_potentials_are_those_of_pyscf() {
    on_cores(2, || {
        for c in cases() {
            let points = Points::on(&c.mol, &c.basis, Spec { radial: 200, angular: [50, 194, 590, 770, 770] }, 1e-10);
            let d = c.densities();
            for e in &c.expected {
                let f = functional(&e.functional);
                let label = format!("{} {}", c.name, e.functional);
                let xc = points.energy(&f, Electrons::Matrices(&d));
                assert!((xc.energy - e.energy).abs() < 3e-8, "{label}: {} {}", xc.energy, e.energy);
                for (n, m) in xc.electrons.iter().zip(&e.electrons) {
                    assert!((n - m).abs() < 3e-8, "{label}: {n} {m}");
                }
                for (v, want) in xc.potentials.iter().zip(&e.potentials) {
                    let (rows, cols) = (c.basis.nbf.div_ceil(3), c.basis.nbf.div_ceil(4));
                    assert_eq!(want.len(), rows * cols);
                    for i in 0..rows {
                        for j in 0..cols {
                            let (a, b) = (v[(3 * i, 4 * j)], want[i * cols + j]);
                            assert!((a - b).abs() < 3e-7, "{label} {i} {j}: {a} {b}");
                        }
                    }
                }
            }
        }
    });
}

fn close(a: &Xc, b: &Xc, within: f64, label: &str) {
    assert!((a.energy - b.energy).abs() < within, "{label}: {} {}", a.energy, b.energy);
    assert!(a.electrons.iter().zip(&b.electrons).all(|(a, b)| (a - b).abs() < within), "{label}");
    let v = differ(&a.potentials, &b.potentials);
    assert!(v < within, "{label}: {v:e}");
}

/// Without cutoffs to rounding, else to what the cutoffs of the accuracy level leave out.
#[test]
fn density_matrices_and_orbitals_agree() {
    on_cores(2, || {
        for c in cases() {
            let d = c.densities();
            for name in ["svwn", "pbe"] {
                let f = functional(name);
                for (cut, within) in [(1e-30, 1e-11), (1e-9, 1e-7), (1e-7, 1e-6)] {
                    let points = Points::on(&c.mol, &c.basis, COARSE, cut);
                    let [a, b] = [Electrons::Matrices(&d), Electrons::Orbitals(&c.c)].map(|e| points.energy(&f, e));
                    close(&a, &b, within, &format!("{} {name} {cut}", c.name));
                }
            }
        }
    });
}

#[test]
fn closed_shells_are_open_ones_with_equal_spins() {
    on_cores(2, || {
        for name in ["water", "lithium hydride"] {
            let c = small(name);
            let points = Points::on(&c.mol, &c.basis, COARSE, 1e-9);
            let half = [&c.c[0] * c.c[0].transpose(), &c.c[0] * c.c[0].transpose()];
            for name in ["svwn", "pbe"] {
                let f = functional(name);
                let one = points.energy(&f, Electrons::Matrices(&c.densities()));
                let two = points.energy(&f, Electrons::Matrices(&half));
                assert!(
                    (one.energy - two.energy).abs() < 1e-11
                        && (one.electrons[0] - 2.0 * two.electrons[0]).abs() < 1e-11
                );
                for v in &two.potentials {
                    assert!(max_abs(&(v - &one.potentials[0])) < 1e-11, "{name}");
                }
            }
        }
    });
}

/// V as the derivative of E by the density matrix, and the response as that of V: along changes of all channels, one
/// after the other.
#[test]
fn potentials_and_responses_are_derivatives() {
    on_cores(2, || {
        for name in ["water", "hydroxyl", "lithium hydride", "bromine"] {
            let c = small(name);
            let points = Points::on(&c.mol, &c.basis, COARSE, 1e-10);
            let (d, n) = (c.densities(), c.basis.nbf);
            for name in ["svwn", "pbe"] {
                let f = functional(name);
                let label = format!("{} {name}", c.name);
                let response = Response::new(&points, &f, Electrons::Matrices(&d), Change::Density, true);
                let v = points.energy(&f, Electrons::Matrices(&d)).potentials;
                for channel in 0..d.len() {
                    // Occupied orbitals mixed, so that the density keeps clear of zero.
                    let co = &c.c[channel];
                    let change = co * symmetric(co.ncols(), channel) * co.transpose();
                    let h = 1e-3;
                    let at = |t: f64| {
                        let mut d = d.clone();
                        d[channel] += &change * faer::Scale(t);
                        points.energy(&f, Electrons::Matrices(&d))
                    };
                    let [a, b, c, e] = [-2.0 * h, -h, h, 2.0 * h].map(at);
                    let slope = (a.energy - 8.0 * b.energy + 8.0 * c.energy - e.energy) / (12.0 * h);
                    let exact = dot(&v[channel], &change);
                    assert!((slope - exact).abs() < 1e-8 * exact.abs().max(1.0), "{label}: {slope} {exact}");
                    let mut changes = vec![Mat::zeros(n, n); d.len()];
                    changes[channel] = change.clone();
                    let out = response.of_matrices(&[changes], 0).remove(0);
                    for (s, out) in out.iter().enumerate() {
                        let p = |x: &Xc| x.potentials[s].clone();
                        let slope =
                            (p(&a) - p(&e) + (p(&c) - p(&b)) * faer::Scale(8.0)) * faer::Scale(1.0 / (12.0 * h));
                        let off = max_abs(&(&slope - out));
                        assert!(off < 1e-6 * max_abs(out).max(0.1), "{label} {channel} {s}: {off:e}");
                    }
                }
            }
        }
    });
}

/// Singlets and triplets of a closed shell are what an open shell with equal spins does under equal and opposite
/// changes of its spins.
#[test]
fn responses_of_closed_shells_are_those_of_open_ones() {
    on_cores(2, || {
        for name in ["water", "lithium hydride"] {
            let c = small(name);
            let points = Points::on(&c.mol, &c.basis, COARSE, 1e-9);
            let (one, two) = (c.densities(), [c.c[0].clone(), c.c[0].clone()]);
            let change = symmetric(c.basis.nbf, 1);
            for name in ["svwn", "pbe"] {
                let f = functional(name);
                let open = Response::new(&points, &f, Electrons::Orbitals(&two), Change::Density, true);
                for (kind, sign) in [(Change::Density, 1.0), (Change::Spin, -1.0)] {
                    let half = &change * faer::Scale(0.5);
                    let want = open.of_matrices(&[vec![half.clone(), &half * faer::Scale(sign)]], 0).remove(0);
                    let closed = Response::new(&points, &f, Electrons::Matrices(&one), kind, false);
                    let got = closed.of_matrices(&[vec![change.clone()]], 0).remove(0).remove(0);
                    let scale = max_abs(&got);
                    assert!(max_abs(&(&got - &want[0])) < 1e-8 * scale, "{name} {kind:?}");
                    assert!(max_abs(&(&got * faer::Scale(sign) - &want[1])) < 1e-8 * scale, "{name} {kind:?}");
                }
            }
        }
    });
}

/// The columns for changes of orbitals are those of the full matrices, and so are the products of all changes; kernels kept or evaluated again, and as many
/// passes as the memory asks for, give the same.
#[test]
fn responses_of_orbitals_are_columns_of_those_of_matrices() {
    on_cores(2, || {
        for name in ["water", "hydroxyl", "hydrogen", "scandium hydride"] {
            let c = small(name);
            let points = Points::on(&c.mol, &c.basis, COARSE, 1e-9);
            let (d, n) = (c.densities(), c.basis.nbf);
            let xs: Vec<Vec<Mat<f64>>> =
                (0..3).map(|k| c.c.iter().enumerate().map(|(s, c)| some(n, c.ncols(), 5 * k + s)).collect()).collect();
            let ds: Vec<Vec<Mat<f64>>> = xs
                .iter()
                .map(|x| {
                    x.iter()
                        .zip(&c.c)
                        .map(|(x, c)| {
                            let a = x * c.transpose();
                            &a + a.transpose()
                        })
                        .collect()
                })
                .collect();
            for name in ["svwn", "pbe"] {
                let f = functional(name);
                for change in [Change::Density, Change::Spin] {
                    if change == Change::Spin && d.len() == 2 {
                        continue;
                    }
                    let kept = Response::new(&points, &f, Electrons::Matrices(&d), change, true);
                    let again = Response::new(&points, &f, Electrons::Orbitals(&c.c), change, false);
                    let full = kept.of_matrices(&ds, u64::MAX);
                    assert!(full.iter().zip(again.of_matrices(&ds, 0)).all(|(a, b)| differ(a, &b) < 1e-7));
                    let form = |i: usize, j: usize| -> f64 {
                        ds[i].iter().zip(&full[j]).map(|(d, v)| crate::hf::linalg::dot(d, v)).sum()
                    };
                    let forms = Mat::from_fn(ds.len(), ds.len(), form);
                    for (r, memory) in [(&kept, 0), (&again, u64::MAX)] {
                        let off = (r.forms(&c.c, &xs) - &forms).norm_max() / forms.norm_max();
                        assert!(off < 1e-9, "{} {name} {change:?}: forms {off:e}", c.name);
                        let columns = r.of_orbitals(&c.c, &xs, memory);
                        assert_eq!(columns.len(), xs.len());
                        for (full, columns) in full.iter().zip(&columns) {
                            let want: Vec<Mat<f64>> = full.iter().zip(&c.c).map(|(v, c)| v * c).collect();
                            let off = differ(&want, columns);
                            assert!(off < 1e-7, "{} {name} {change:?}: {off:e}", c.name);
                        }
                    }
                }
            }
        }
        assert_eq!(kernel_bytes(10.0, 1, &functional("svwn")), 80);
    });
}

/// Energies do not depend on how many cores compute them, to the last bit; potentials to rounding.
#[test]
fn cores_do_not_change_the_energy() {
    let c = small("water");
    let points = on_cores(1, || Points::on(&c.mol, &c.basis, COARSE, 1e-7));
    let f = functional("pbe");
    let on = |cores: usize| on_cores(cores, || points.energy(&f, Electrons::Orbitals(&c.c)));
    let (one, two) = (on(1), on(2));
    assert_eq!(one.energy, two.energy);
    assert_eq!(one.electrons, two.electrons);
    close(&one, &two, 1e-12, "cores");
}

/// Molecules with elements from H to Kr, charged ones and ones with diffuse functions: name, model, charge and
/// multiplicity, atoms.
const VARIOUS: &[(&str, &str, &str, &str)] = &[
    ("H2O", "def2-svp", "0 1", "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692"),
    ("H2O", "def2-tzvp", "0 1", "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692"),
    ("H2O", "aug-cc-pvdz", "0 1", "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692"),
    ("OH-", "aug-cc-pvdz", "-1 1", "O 0 0 0\nH 0 0.3 0.92"),
    ("F-", "aug-cc-pvdz", "-1 1", "F 0 0 0"),
    ("HF", "def2-svp", "0 1", "H 0 0 0\nF 0 0 0.917"),
    ("LiH", "def2-svp", "0 1", "Li 0 0 0\nH 0 0 1.595"),
    ("H2O+", "def2-svp", "1 2", "O 0 0 0\nH 0 0.819 -0.574\nH 0 -0.819 -0.574"),
    ("O2", "def2-svp", "0 3", "O 0 0 0\nO 0 0 1.208"),
    ("O2", "def2-tzvp", "0 3", "O 0 0 0\nO 0 0 1.208"),
    (
        "H2O2",
        "def2-svp",
        "0 1",
        "O 0 0.7375 -0.0528\nO 0 -0.7375 -0.0528\nH 0.8439 0.8953 0.4224\nH -0.8439 -0.8953 0.4224",
    ),
    ("HCl", "def2-svp", "0 1", "H 0 0 0\nCl 0 0 1.275"),
    ("NaCl", "def2-tzvp", "0 1", "Na 0 0 0\nCl 0 1.1 2.09"),
    ("SO2", "def2-svp", "0 1", "S 0 0 0\nO 0 1.237 0.72\nO 0 -1.237 0.72"),
    ("ScH", "def2-svp", "0 1", "Sc 0 0 0\nH 0 0 1.78"),
    ("HBr", "def2-svp", "0 1", "H 0 0 0\nBr 0 0 1.414"),
    ("HBr", "def2-tzvp", "0 1", "H 0 0 0\nBr 0 0 1.414"),
    ("ZnCl2", "def2-svp", "0 1", "Zn 0 0 0\nCl 0 0 2.07\nCl 0 0 -2.07"),
    ("Cu+", "def2-tzvp", "1 1", "Cu 0 0 0"),
    ("Kr", "def2-tzvp", "0 1", "Kr 0 0 0"),
    ("NH4+", "cc-pvtz", "1 1", "N 0 0 0\nH 0.59 0.59 0.59\nH -0.59 -0.59 0.59\nH -0.59 0.59 -0.59\nH 0.59 -0.59 -0.59"),
    ("CO2", "6-31++g**", "0 1", "C 0 0 0\nO 0.8 0.8 0.236\nO -0.8 -0.8 -0.236"),
    (
        "C6H6",
        "def2-svp",
        "0 1",
        "C 1.3623 0.2762 0\nH 2.4306 0.4927 0\nC 0.4420 1.3179 0\nH 0.7886 2.3513 0\nC -0.9203 1.0417 0\nH -1.6420 1.8586 0\nC -1.3623 -0.2762 0\nH -2.4306 -0.4927 0\nC -0.4420 -1.3179 0\nH -0.7886 -2.3513 0\nC 0.9203 -1.0417 0\nH 1.6420 -1.8586 0",
    ),
    ("CH3Br", "def2-svp", "0 1", "C 0 0 0\nBr 0 0 1.94\nH 1.03 0 -0.34\nH -0.515 0.892 -0.34\nH -0.515 -0.892 -0.34"),
    ("CuCl", "def2-tzvp", "0 1", "Cu 0 0 0\nCl 0.7 1 1.65"),
];

/// Those of them for which errors of PySCF's grids set the tolerances.
const TOLERANCES: [&str; 9] = ["H2O", "HF", "LiH", "H2O+", "O2", "HCl", "H2O2", "ScH", "HBr"];

/// Basis, molecule and Hartree-Fock densities of one of [`VARIOUS`].
fn hartree_fock((_, basis, state, atoms): (&str, &str, &str, &str)) -> (Molecule, Basis, Vec<Mat<f64>>) {
    use crate::hf::routes::Route;
    use crate::planner::{Kind, Value};
    let request = crate::input::request_of(&format!("hf/{basis}"), state, atoms);
    let solution = Route::at(Accuracy::Chemical).solve(&request, Kind::Scf).unwrap().unwrap();
    let Value::Scf(r) = solution.value else { panic!() };
    let basis = Basis::new(&request.molecule, basis).unwrap();
    let channels = r.channels();
    let w = if channels.len() == 1 { 2.0 } else { 1.0 };
    let d = channels
        .iter()
        .map(|(c, n)| {
            let c = c.subcols(0, *n);
            c * c.transpose() * faer::Scale(w)
        })
        .collect();
    (request.molecule, basis, d)
}

/// Measurements, not a test: errors per atom of the energies of SVWN and PBE on some grids
/// against a much finer one, and of the number of electrons in all. ARGO_XC_GRIDS: radial:directions in five regions, separated by blanks;
/// ARGO_XC_ONLY: molecules; ARGO_XC_PYSCF: those of PySCF, against its energies. `cargo test --release xc_grids -- --ignored --nocapture`.
#[test]
#[ignore]
fn xc_grids() {
    let grids: Vec<Spec> = std::env::var("ARGO_XC_GRIDS")
        .unwrap()
        .split_whitespace()
        .map(|g| {
            let (radial, angular) = g.split_once(':').unwrap();
            let mut n: Vec<usize> = angular.split(',').map(|n| n.parse().unwrap()).collect();
            n.resize(5, n[0]);
            Spec { radial: radial.parse().unwrap(), angular: n.try_into().unwrap() }
        })
        .collect();
    if std::env::var("ARGO_XC_PYSCF").is_ok() {
        for c in cases() {
            let d = c.densities();
            for spec in &grids {
                on_cores(2, || {
                    let points = Points::on(&c.mol, &c.basis, *spec, 1e-11);
                    let (mut e, mut n) = (Vec::new(), 0.0);
                    for want in &c.expected {
                        let xc = points.energy(&functional(&want.functional), Electrons::Matrices(&d));
                        e.push((xc.energy - want.energy) / c.mol.natm() as f64);
                        n = xc.electrons.iter().sum::<f64>() - want.electrons.iter().sum::<f64>().round();
                    }
                    let (radial, angular) = (spec.radial, spec.angular);
                    println!("{:17} {radial:3} {angular:?} {:+.1e} {:+.1e} {n:+.1e}", c.name, e[0], e[1]);
                });
            }
        }
        return;
    }
    let only = std::env::var("ARGO_XC_ONLY").unwrap_or_default();
    let mut worst = vec![[[0.0f64; 3]; 2]; grids.len()];
    for &m in VARIOUS.iter().filter(|m| only.is_empty() || only.split(',').any(|o| o == m.0)) {
        let (mol, basis, d) = hartree_fock(m);
        let na = mol.natm() as f64;
        on_cores(2, || {
            let at = |spec: Spec| {
                let points = Points::on(&mol, &basis, spec, 1e-11);
                let [a, b] = ["svwn", "pbe"].map(|f| points.energy(&functional(f), Electrons::Matrices(&d)));
                (points.grid.points, [a.energy, b.energy, a.electrons.iter().sum::<f64>()])
            };
            let (_, exact) = at(Spec { radial: 200, angular: [770; 5] });
            for (spec, worst) in grids.iter().zip(&mut worst) {
                let (points, e) = at(*spec);
                let electrons = mol.charges().iter().sum::<u32>() as f64 - mol.charge as f64;
                let off = [(e[0] - exact[0]) / na, (e[1] - exact[1]) / na, e[2] - electrons];
                let worst = &mut worst[!TOLERANCES.contains(&m.0) as usize];
                (0..3).for_each(|k| worst[k] = worst[k].max(off[k].abs()));
                println!(
                    "{:6} {:11} {:3} {:?} {:6.0} {:+.1e} {:+.1e} {:+.1e}",
                    m.0,
                    m.1,
                    spec.radial,
                    spec.angular,
                    points as f64 / na,
                    off[0],
                    off[1],
                    off[2]
                );
            }
        });
    }
    for (spec, worst) in grids.iter().zip(&worst) {
        let [a, b] = worst.map(|w| w.map(|e| format!("{e:.1e}")).join(" "));
        println!("worst {:3} {:?} {a}, others {b}", spec.radial, spec.angular);
    }
}

/// Measurements, not a test: what the cutoff of function values changes on the grid of each level, per atom, and how
/// the expected work compares with that of the grid built. As [`xc_grids`].
#[test]
#[ignore]
fn xc_cutoffs() {
    let only = std::env::var("ARGO_XC_ONLY").unwrap_or_default();
    for &m in VARIOUS.iter().filter(|m| only.is_empty() || only.split(',').any(|o| o == m.0)) {
        let (mol, basis, d) = hartree_fock(m);
        let na = mol.natm() as f64;
        on_cores(2, || {
            for accuracy in [Accuracy::Screening, Accuracy::Chemical] {
                let at = |cut: f64| {
                    let points = Points::on(&mol, &basis, spec(accuracy), cut);
                    let xc = ["svwn", "pbe"].map(|f| points.energy(&functional(f), Electrons::Matrices(&d)));
                    (points.work(), xc)
                };
                let (_, exact) = at(1e-13);
                for cut in [1e-4, 1e-5, 1e-6, 1e-7, 1e-8] {
                    let (work, xc) = at(cut);
                    let off = |k: usize| (xc[k].energy - exact[k].energy) / na;
                    let v = |k: usize| differ(&xc[k].potentials, &exact[k].potentials);
                    let expected = Work::expected(&basis, &mol.charges(), spec(accuracy), cut);
                    println!(
                        "{:6} {:11} {accuracy:?} {cut:.0e}: {:+.1e} {:+.1e}, V {:.1e} {:.1e}, {:.2} {:.2} {:.2} near {:.0}",
                        m.0,
                        m.1,
                        off(0),
                        off(1),
                        v(0),
                        v(1),
                        expected.points / work.points,
                        expected.near / work.near,
                        expected.near2 / work.near2,
                        work.near / work.points
                    );
                }
            }
        });
    }
}

/// Measurements, not a test: seconds of every algorithm against the estimates, for the input files of
/// ARGO_XC_CASES (a list with commas) on ARGO_XC_CORES cores. The orbitals are of no meaning.
#[test]
#[ignore]
fn xc_times() {
    let cores: usize = std::env::var("ARGO_XC_CORES").map_or(1, |c| c.parse().unwrap());
    for path in std::env::var("ARGO_XC_CASES").unwrap().split(',') {
        let mol = crate::input::parse(&std::fs::read_to_string(path).unwrap()).unwrap().molecule;
        let basis = Basis::new(&mol, &mol.basis).unwrap();
        let no = mol.charges().iter().sum::<u32>() as usize / 2;
        let c = [some(basis.nbf, no, 1)];
        let d = [&c[0] * c[0].transpose() * faer::Scale(2.0)];
        on_cores(cores, || {
            let start = std::time::Instant::now();
            let points = Points::new(&mol, &basis, Accuracy::Chemical);
            let grid = start.elapsed().as_secs_f64();
            let work = Work::expected(&basis, &mol.charges(), spec(Accuracy::Chemical), cutoff(Accuracy::Chemical));
            println!(
                "{path}: grid {grid:.3} s, estimate {:.3} s, ratio {:.2}",
                work.setup(cores),
                work.setup(cores) / grid
            );
            println!(
                "{path}: {} functions, {no} orbitals, {:.0} points, {:.0} near",
                basis.nbf,
                work.points,
                work.near / work.points
            );
            for name in ["svwn", "pbe"] {
                let f = functional(name);
                let g = f.gradient();
                let time = |what: &str, expected: f64, run: &dyn Fn()| {
                    let start = std::time::Instant::now();
                    run();
                    let took = start.elapsed().as_secs_f64();
                    println!(
                        "  {name} {what:22} {took:8.3} s, estimate on one core {expected:8.3} s, ratio {:.2}",
                        expected / took
                    );
                };
                time("matrices", work.from_matrices(1, g), &|| {
                    points.energy(&f, Electrons::Matrices(&d));
                });
                time("orbitals", work.from_orbitals(&[no], g), &|| {
                    points.energy(&f, Electrons::Orbitals(&c));
                });
                time("gradient of matrices", work.gradient_from_matrices(1, g), &|| {
                    points.gradient(&f, Electrons::Matrices(&d));
                });
                time("gradient of orbitals", work.gradient_from_orbitals(&[no], g), &|| {
                    points.gradient(&f, Electrons::Orbitals(&c));
                });
                let (natoms, memory) = (mol.natm(), 8 << 30);
                let passes = natoms.div_ceil(atoms_together(basis.nbf, natoms, 1, memory));
                time("second derivatives", work.second_derivatives(1, g, (natoms, basis.nbf), passes), &|| {
                    points.second_derivatives(&f, Electrons::Matrices(&d), memory, &mut |_, _| ());
                });
                let r = Response::new(&points, &f, Electrons::Matrices(&d), Change::Density, true);
                time("response of matrices", work.response_of_matrices(1, g, 4), &|| {
                    r.of_matrices(&vec![d.to_vec(); 4], u64::MAX);
                });
                time("response of orbitals", work.response_of_orbitals(&[no], g, 4), &|| {
                    r.of_orbitals(&c, &vec![c.to_vec(); 4], u64::MAX);
                });
                time("products of responses", work.forms(&[no], g, 40), &|| {
                    r.forms(&c, &vec![c.to_vec(); 40]);
                });
            }
        });
    }
}

/// The work that estimates are made of is that of the grid built, for small and large molecules.
#[test]
fn expected_work_is_that_of_the_grid() {
    let of = |path: &str| {
        let text = std::fs::read_to_string(format!("tests/perf/{path}/argo.toml")).unwrap();
        let mol = crate::input::parse(&text).unwrap().molecule;
        let basis = Basis::new(&mol, &mol.basis).unwrap();
        (path.to_string(), mol, basis)
    };
    let mut all = vec![of("alkanes/icosane-cc-pvdz-energy"), of("acenes/naphthalene-cc-pvtz-energy")];
    all.extend(cases().into_iter().map(|c| (c.name, c.mol, c.basis)));
    on_cores(2, || {
        for (name, mol, basis) in &all {
            for accuracy in [Accuracy::Screening, Accuracy::Chemical] {
                let built = Points::new(mol, basis, accuracy).work();
                let expected = Work::expected(basis, &mol.charges(), spec(accuracy), cutoff(accuracy));
                let ratios = [expected.points / built.points, expected.near / built.near, expected.near2 / built.near2];
                let divided = [expected.steps / built.steps, expected.pairs / built.pairs];
                assert!(divided.iter().all(|r| (0.75..1.3).contains(r)), "{name} {accuracy:?}: {divided:?}");
                let cubes = expected.near3 / built.near3;
                assert!((0.7..1.4).contains(&cubes), "{name} {accuracy:?}: {cubes}");
                assert!(ratios.iter().all(|r| (0.75..1.3).contains(r)), "{name} {accuracy:?}: {ratios:?}");
            }
        }
    });
}

/// Errors of the grids and cutoffs of all levels: energies per atom and electrons in all, the worst of PySCF's grids
/// (issue #61).
#[test]
fn levels_keep_their_errors() {
    on_cores(2, || {
        for c in cases() {
            let na = c.mol.natm() as f64;
            for (accuracy, within, electrons) in [
                (Accuracy::Screening, 5.1e-5, 1.5e-5),
                (Accuracy::Chemical, 7.6e-7, 2.6e-6),
                (Accuracy::Spectroscopic, 9.1e-8, 2.8e-8),
            ] {
                let points = Points::new(&c.mol, &c.basis, accuracy);
                for e in &c.expected {
                    let xc = points.energy(&functional(&e.functional), Electrons::Orbitals(&c.c));
                    let off = (xc.energy - e.energy) / na;
                    assert!(off.abs() < within, "{} {} {accuracy:?}: {off:e}", c.name, e.functional);
                    let n: f64 = xc.electrons.iter().zip(&e.electrons).map(|(a, b)| a - b).sum::<f64>();
                    assert!(n.abs() < electrons, "{} {} {accuracy:?}: {n:e} electrons", c.name, e.functional);
                }
            }
        }
    })
}
