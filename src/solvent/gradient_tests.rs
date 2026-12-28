//! Derivatives of the solvent's energy and of forms in potentials against differences, at fixed densities.

use faer::Mat;

use super::field::{How, ReactionField};
use super::gradient::Source;
use super::orientation::Frame;
use super::{Speed, named};
use crate::hf::routes::Route;
use crate::input::{Request, request_of};
use crate::integrals::Basis;
use crate::planner::{Accuracy, Kind, Value};

const EXACT: How = How { per_sphere: 110, residual: None, kept: true, threshold: 1e-14 };

const ATOMS: &str = "O 0 0 0.1\nH 0 0.76 -0.47\nCl 0.1 -1.4 -0.8\n";

fn wet(solvent: &str) -> Request {
    // (6-31G* with Cartesian d functions: every kind of transformation, contraction and three atoms.)
    let mut request = Request { solvent: named(solvent), ..request_of("hf/6-31g*:cart", "0 1", ATOMS) };
    request.molecule.keep_frame();
    request
}

fn moved(request: &Request, x: usize, h: f64) -> Request {
    let mut r = request.clone();
    r.molecule.coords_bohr[x / 3][x % 3] += h;
    r
}

fn field(request: &Request, how: How) -> ReactionField {
    let basis = Basis::new(&request.molecule, &request.basis).unwrap();
    ReactionField::new(&request.molecule, &basis, request.solvent.unwrap(), how)
}

/// Matrices like densities, the second not symmetric.
fn densities(n: usize) -> [Mat<f64>; 2] {
    let x = |i: usize, j: usize| ((i * 7 + j * 13) as f64 * 0.37).sin();
    [
        Mat::from_fn(n, n, |i, j| if i == j { 1.0 } else { 0.05 * (x(i, j) + x(j, i)) }),
        Mat::from_fn(n, n, |i, j| 0.1 * x(i, j)),
    ]
}

/// (Small steps: the third derivatives of the switching function have jumps.)
fn five_point(f: impl Fn(f64) -> Vec<f64>, h: f64) -> Vec<f64> {
    let [p, m, pp, mm] = [h, -h, 2.0 * h, -2.0 * h].map(f);
    (0..p.len()).map(|i| (8.0 * (p[i] - m[i]) - pp[i] + mm[i]) / (12.0 * h)).collect()
}

/// V_iᵀ Q V_j of every two sources.
fn products(f: &ReactionField, sources: &[Source], speed: Speed) -> Vec<f64> {
    let v: Vec<Mat<f64>> = (sources.iter())
        .map(|s| {
            let v = &f.nuclear * faer::Scale(s.nuclei);
            s.density.map_or(v.clone(), |d| &v - f.potentials(&[d]))
        })
        .collect();
    let q: Vec<Mat<f64>> = v.iter().map(|v| f.solve(v, speed).charges()).collect();
    let of = |i: usize, j: usize| (v[i].transpose() * &q[j])[(0, 0)];
    (0..v.len()).flat_map(|i| (0..v.len()).map(move |j| (i, j))).map(|(i, j)| of(i, j)).collect()
}

/// Forms in the potentials of nuclei, of a density and of one that is not symmetric, of all alone and of two of them, at
/// both dielectric constants.
#[test]
fn forms_in_potentials_have_the_derivatives_of_differences() {
    for solvent in ["water", "toluene"] {
        let request = wet(solvent);
        let at_rest = field(&request, EXACT);
        let d = densities(at_rest.shape().nbf);
        let sources = [
            Source { nuclei: 1.0, density: Some(&d[0]) },
            Source { nuclei: 0.0, density: Some(&d[1]) },
            Source { nuclei: 1.0, density: None },
        ];
        // The second is made of all products, in no order.
        let forms: Vec<Vec<(usize, usize, f64)>> = vec![
            vec![(0, 0, 0.5)],
            vec![(0, 1, 0.7), (1, 0, -0.2), (2, 2, 0.3), (1, 1, 1.1), (2, 0, 0.4)],
            vec![(1, 1, 1.0)],
        ];
        for speed in [Speed::Static, Speed::Optical] {
            let forms_: Vec<&[_]> = forms.iter().map(|f| &f[..]).collect();
            let found = at_rest.derivatives(&sources, &forms_, speed);
            for x in 0..9 {
                let at = |h: f64| {
                    let p = products(&field(&moved(&request, x, h), EXACT), &sources, speed);
                    forms.iter().map(|f| f.iter().map(|&(i, j, c)| c * p[3 * i + j]).sum()).collect()
                };
                for (k, expected) in five_point(at, 5e-4).into_iter().enumerate() {
                    let found = found[k][x / 3][x % 3];
                    println!("{solvent} {speed:?} form {k} {x}: {found:.9} {expected:.9}");
                    assert!((found - expected).abs() < 2e-8 * expected.abs().max(1.0), "{found} {expected}");
                }
            }
        }
    }
}

/// By every route of the planner's list, at every accuracy: the gradient is that of the exact route, and that of the
/// energy, CDS included; the forces add up to zero.
#[test]
fn every_route_has_the_same_gradient() {
    let ids: Vec<_> = crate::edges(crate::input::Theory::HartreeFock)
        .iter()
        .filter(|e| e.output() == Kind::ReactionField)
        .map(|e| e.id())
        .collect();
    for solvent in ["water", "n-hexane"] {
        let request = wet(solvent);
        let d = densities(Basis::new(&request.molecule, &request.basis).unwrap().nbf).into_iter().next().unwrap();
        for (accuracy, allowed) in
            [(Accuracy::Spectroscopic, 1e-9), (Accuracy::Chemical, 1e-7), (Accuracy::Screening, 1e-5)]
        {
            let per_sphere = super::field::points(accuracy);
            let energy = |f: &ReactionField| {
                0.5 * products(f, &[Source { nuclei: 1.0, density: Some(&d) }], Speed::Static)[0] + f.cds
            };
            let exact = field(&request, How { per_sphere, ..EXACT }).gradient(&d);
            for x in [1, 5, 6] {
                let at = |h: f64| vec![energy(&field(&moved(&request, x, h), How { per_sphere, ..EXACT }))];
                let expected = five_point(at, 2e-3)[0];
                assert!((exact[x / 3][x % 3] - expected).abs() < 1e-7, "{x}: {:?} {expected}", exact[x / 3]);
            }
            for id in &ids {
                let route = Route { force: &[id], ..Route::at(accuracy) };
                let Value::ReactionField(f) = route.solve(&request, Kind::ReactionField).unwrap().unwrap().value else {
                    unreachable!()
                };
                let g = f.gradient(&d);
                let off =
                    g.as_flattened().iter().zip(exact.as_flattened()).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
                println!("{id} {accuracy:?}: {off:.1e}");
                assert!(off < allowed, "{id} {accuracy:?}: {off:e}");
                for k in 0..3 {
                    let sum: f64 = g.iter().map(|g| g[k]).sum();
                    assert!(sum.abs() < allowed, "{id} {accuracy:?}: the forces add up to {sum:e}");
                }
            }
        }
    }
}

/// Points appear and vanish as two atoms part: the energy has no jumps there, and its gradient neither; all along, the
/// changes of the energy are what the gradient says. So it is with grids at rest and with grids that turn as the atoms part,
/// where there is more to integrate.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn the_energy_is_smooth_where_points_come_and_go() {
    smooth(wet("water").molecule.frame, 5e-9);
    smooth(Frame::Fixed, 2e-9);
}

fn smooth(frame: Frame, tolerance: f64) {
    let at = |r: f64| {
        let mut request = wet("water");
        request.molecule.frame = frame.clone();
        request.molecule.coords_bohr[2] = [0.2, -r, -0.3 * r];
        let f = field(&request, EXACT);
        let d = densities(f.shape().nbf).into_iter().next().unwrap();
        let e = 0.5 * products(&f, &[Source { nuclei: 1.0, density: Some(&d) }], Speed::Static)[0] + f.cds;
        let g = f.gradient(&d)[2];
        (f.cavity.len(), e, -g[1] - 0.3 * g[2])
    };
    // Largest deviation from Simpson's rule: an energy or a gradient with jumps would not get closer with smaller steps.
    // (The second derivatives of the switching function are continuous, the third ones not: third order.)
    let mut worst = Vec::new();
    let mut along = Vec::new();
    for (step, steps) in [(6e-3, 200), (3e-3, 400), (1.5e-3, 800)] {
        along = (0..steps).map(|i| at(2.7 + step * i as f64)).collect::<Vec<_>>();
        let off = |w: &[(usize, f64, f64)]| (w[2].1 - w[0].1 - (w[0].2 + 4.0 * w[1].2 + w[2].2) * step / 3.0).abs();
        worst.push(along.windows(3).map(off).fold(0.0, f64::max));
    }
    let changes = along.windows(2).filter(|w| w[0].0 != w[1].0).count();
    println!("{} to {} points, {changes} changes: {worst:?}", along[0].0, along.last().unwrap().0);
    assert!(changes > 10);
    assert!(worst[0] < tolerance && worst[1] < 0.3 * worst[0] && worst[2] < 0.3 * worst[1], "{worst:?}");
    // Where a point appears the gradient's steps change as little as elsewhere.
    let bend = |w: &[(usize, f64, f64)]| (w[0].2 - 3.0 * w[1].2 + 3.0 * w[2].2 - w[3].2).abs();
    let of = |same: bool| along.windows(4).filter(|w| (w[0].0 == w[3].0) == same).map(bend).fold(0.0, f64::max);
    println!("third differences of the gradient {:.1e} with new points, {:.1e} without", of(false), of(true));
    assert!(of(false) < 5.0 * of(true) + 1e-9);
}
