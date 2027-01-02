//! In a solvent nothing depends on how the molecule stands in space: energies, frequencies, intensities and all other numbers
//! stay, vectors and tensors turn along. Every route is compared with itself for a turned molecule. Routes with grids for
//! K, which do not turn, may change by as much as they do in the gas phase.

use faer::Mat;

use super::tests::state_gradient;
use super::{Method, Spins, Wanted};
use crate::hf::magnetic_solvent_tests::{CATION, PEROXIDE, RADICAL, RADICAL_CATION, ids, make, mapped};
use crate::input::{PROPERTIES, Request, request_of};
use crate::planner::{Accuracy, Kind, Value};
use crate::prop::{Light, Property};
use crate::solvent::orientation_tests::rotation;
use crate::solvent::{Speed, named};

/// Method and basis, charge and multiplicity, atoms, solvent.
type Case = (&'static str, &'static str, &'static str, &'static str);

const AMMONIA: &str = "N 0 0 0.05\nH 0.94 0 -0.33\nH -0.47 0.814063 -0.33\nH -0.47 -0.814063 -0.33\n";
const AMMONIUM: &str = "N 0 0 0\nH 0.59 0.59 0.59\nH -0.59 -0.59 0.59\nH -0.59 0.59 -0.59\nH 0.59 -0.59 -0.59\n";
const CYANIDE: &str = "H 0.02 0.01 -1.06\nC 0.02 0.01 0.0\nN 0.02 0.01 1.14\n";
const HYDROXIDE: &str = "O 0 0 0.1\nH 0 0 1.07\n";

/// No symmetry, equal and nearly equal axes, all in line, one atom.
const SHAPES: [Case; 9] = [
    ("rhf/6-31g", "0 1", PEROXIDE, "water"),
    ("rhf/6-31g", "1 1", CATION, "n-hexane"),
    ("rhf/6-31g", "0 1", AMMONIA, "water"),
    ("rhf/6-31g", "1 1", AMMONIUM, "water"),
    ("rhf/6-31g", "0 1", CYANIDE, "water"),
    ("rhf/6-31g", "-1 1", HYDROXIDE, "n-hexane"),
    ("rhf/6-31g", "0 1", "Ne 0.1 0.2 0.3\n", "n-hexane"),
    ("rhf/6-31g", "1 1", "Na 0.1 0.2 0.3\n", "water"),
    ("uhf/6-31g", "0 2", RADICAL, "water"),
];

fn request(&(model, state, atoms, solvent): &Case) -> Request {
    let mut request = request_of(model, state, atoms);
    request.solvent = named(solvent);
    request.light = Light { wavelengths: vec![355.0, 589.3], broadening: 0.1 };
    let wanted = |p: &&crate::input::Property| p.name == "optical_rotation" || p.flavour == Some("shieldings");
    request.properties.extend(PROPERTIES.iter().filter(wanted));
    let spins =
        if request.molecule.multiplicity == 1 && !model.starts_with("uhf") { Spins::Both } else { Spins::Mixed };
    request.excited = Some(Wanted { method: Method::Tdhf, count: 3, spins, speed: Speed::Optical });
    request
}

/// Numbers that stay (with 0 directions), and tensors over some of them.
struct Part {
    name: &'static str,
    rank: usize,
    values: Vec<f64>,
}

fn part(name: &'static str, rank: usize, values: Vec<f64>) -> Part {
    Part { name, rank, values }
}

/// A matrix over coordinates, or coordinates and directions, block by block.
fn blocks(m: &Mat<f64>) -> Vec<f64> {
    let mut out = Vec::new();
    for (a, b) in (0..m.nrows() / 3).flat_map(|a| (0..m.ncols() / 3).map(move |b| (a, b))) {
        out.extend((0..9).map(|i| m[(3 * a + i / 3, 3 * b + i % 3)]));
    }
    out
}

fn parts(value: &Value) -> Vec<Part> {
    match value {
        Value::Scf(r) => vec![part("energy", 0, vec![r.energy])],
        Value::Gradient { gradient, .. } => vec![part("gradient", 1, gradient.concat())],
        Value::Hessian { hessian, dipole, .. } => {
            vec![part("hessian", 2, blocks(hessian)), part("dipole derivatives", 2, blocks(dipole))]
        }
        Value::Property(p, _) => match p {
            Property::Dipole { value, .. } => vec![part("dipole", 1, value.to_vec())],
            Property::Vibrations(v) => vec![part("frequencies", 0, v.wavenumbers.clone())],
            Property::Infrared(i) => vec![part("infrared", 0, i.intensities.clone())],
            Property::Raman(r) => vec![part("raman", 0, r.activities.clone())],
            Property::Polarizability(a) => vec![part("polarizability", 2, a.concat())],
            Property::Hyperpolarizability(b) => vec![part("hyperpolarizability", 3, b.concat().concat())],
            Property::OpticalRotation(o) => {
                vec![part("rotation", 2, o.tensors.iter().flat_map(|g| g.concat().concat()).collect())]
            }
            Property::Shieldings(s) => vec![part("shieldings", 2, s.tensors.concat().concat())],
            Property::Solvation(s) => vec![part("solvation", 0, vec![s.free_energy])],
            Property::Excited(e) => {
                let states: Vec<f64> = e.states.iter().map(|s| s.energy).collect();
                // (Of degenerate states only the sum of the strengths has a meaning.)
                let dot = |a: [f64; 3], b: [f64; 3]| (0..3).map(|k| a[k] * b[k]).sum::<f64>();
                let sum = |of: &dyn Fn(&super::State) -> f64| e.states.iter().map(of).sum::<f64>();
                let light = vec![
                    sum(&|s| s.energy * dot(s.transition.length, s.transition.length)),
                    sum(&|s| dot(s.transition.length, s.transition.rotation)),
                ];
                vec![part("excitation energies", 0, states), part("strengths", 0, light)]
            }
            other => panic!("{other:?}"),
        },
        _ => panic!("not a result"),
    }
}

/// The largest change of what `r` should make of the first molecule's numbers.
fn change(a: &Part, b: &Part, r: &[[f64; 3]; 3]) -> f64 {
    assert_eq!(a.values.len(), b.values.len(), "{}", a.name);
    let size = 3usize.pow(a.rank as u32);
    let mut worst = 0.0f64;
    for (a, b) in a.values.chunks(size).zip(b.values.chunks(size)) {
        let mut turned = a.to_vec();
        // One index after the other.
        for step in (0..size.ilog(3)).map(|k| 3usize.pow(k)) {
            let of = |i: usize| -> f64 {
                let k = i / step % 3;
                (0..3).map(|m| r[k][m] * turned[i + m * step - k * step]).sum()
            };
            turned = (0..size).map(of).collect();
        }
        worst = turned.iter().zip(b).fold(worst, |w, (t, b)| w.max((t - b).abs()));
    }
    worst
}

fn turned(case: &Case, r: &[[f64; 3]; 3]) -> Request {
    let atoms = mapped(case.2, |x| r.map(|row| (0..3).map(|k| row[k] * x[k]).sum()));
    Request { molecule: request_of(case.0, case.1, &atoms).molecule, ..request(case) }
}

/// What the edge `id` makes, or helps to make; nothing if it does not apply.
fn results(request: &Request, accuracy: Accuracy, id: &str, target: Kind) -> Option<Vec<Part>> {
    if [Kind::RelaxedState, Kind::StateGradient].contains(&target) {
        let mut request = request.clone();
        let spins = if request.molecule.multiplicity == 1 { Spins::Singlet } else { Spins::Mixed };
        request.excited = Some(Wanted { method: Method::Tdhf, count: 1, spins, speed: Speed::Static });
        let g = state_gradient(&request, 1, accuracy, &[id])?;
        return Some(vec![part("state energy", 0, vec![g.energy]), part("gradient", 1, g.gradient)]);
    }
    Some(parts(&make(request, accuracy, &[id], Vec::new(), target)?))
}

/// What to make to have a use for every edge to a kind.
const USES: [(Kind, Kind); 17] = [
    (Kind::Jk, Kind::Scf),
    (Kind::Scf, Kind::Scf),
    (Kind::ReactionField, Kind::Gradient),
    (Kind::ReactionField, Kind::InfraredSpectrum),
    (Kind::Gradient, Kind::Gradient),
    (Kind::Hessian, Kind::Hessian),
    (Kind::Hessian, Kind::Frequencies),
    (Kind::Hessian, Kind::InfraredSpectrum),
    (Kind::FieldResponse, Kind::Hyperpolarizability),
    (Kind::PolarizabilityDerivatives, Kind::RamanSpectrum),
    (Kind::RamanSpectrum, Kind::RamanSpectrum),
    (Kind::ExcitedStates, Kind::ExcitedStates),
    (Kind::StateGradient, Kind::StateGradient),
    (Kind::MagneticField, Kind::OpticalRotation),
    (Kind::DynamicResponse, Kind::OpticalRotation),
    (Kind::MagneticResponse, Kind::NmrShieldings),
    (Kind::SolvationFreeEnergy, Kind::SolvationFreeEnergy),
];

/// How much numbers may change on routes without grids, in atomic units, cm⁻¹, km/mol, Å⁴/dalton and ppm: what solvers leave.
fn allowed(name: &str, accuracy: Accuracy) -> f64 {
    let level = match accuracy {
        Accuracy::Spectroscopic => 0,
        Accuracy::Chemical => 1,
        Accuracy::Screening => 2,
    };
    let of: [f64; 3] = match name {
        "energy" | "solvation" => [1e-9, 1e-8, 1e-6],
        "gradient" => [1e-8, 1e-6, 1e-4],
        "hessian" => [1e-7, 1e-5, 1e-3],
        "dipole" => [1e-6, 1e-4, 1e-2],
        // (At chemical accuracy the iterative responses of Hessians stop with errors of up to 3e-4 in these, as their
        // comparison with differences shows for hydroxide; what changes with a turn is up to 2.3e-4, for the radical on
        // grids, 2.1e-4 without, and 1e-8 where the response is solved with a matrix.)
        "dipole derivatives" => [1e-5, 3e-4, 1e-2],
        "frequencies" => [1e-3, 0.1, 0.1],
        "infrared" => [1e-3, 0.1, 0.5],
        "raman" => [1e-3, 0.1, 0.1],
        "polarizability" => [1e-6, 1e-4, 1e-2],
        "hyperpolarizability" => [1e-5, 1e-3, 1e-2],
        "excitation energies" | "state energy" => [1e-7, 1e-6, 1e-5],
        "strengths" => [1e-6, 1e-5, 1e-4],
        "rotation" => [1e-6, 1e-3, 1e-2],
        "shieldings" => [1e-5, 1e-3, 5e-2],
        other => panic!("{other}"),
    };
    of[level]
}

/// Every edge to a kind that is `wanted`, for `cases`, at the levels `accuracies`: what changes as the molecule turns.
fn check(cases: &[Case], accuracies: &[Accuracy], wanted: impl Fn(Kind, Kind, &str) -> bool) {
    let mut wrong = Vec::new();
    let mut used = std::collections::BTreeSet::new();
    let mut every = std::collections::BTreeSet::new();
    for (n, case) in cases.iter().enumerate() {
        let atoms = case.2.lines().count();
        for (kind, target) in USES {
            let vibrates = [Kind::Hessian, Kind::RamanSpectrum, Kind::PolarizabilityDerivatives].contains(&kind)
                || target == Kind::InfraredSpectrum;
            if atoms == 1 && (vibrates || kind == Kind::StateGradient) {
                continue;
            }
            for id in ids(kind).into_iter().filter(|id| wanted(kind, target, id)) {
                every.insert(id);
                for &accuracy in accuracies {
                    let r = rotation(n + 1);
                    let Some(first) = results(&request(case), accuracy, id, target) else { continue };
                    let second = results(&turned(case, &r), accuracy, id, target).expect("the same plan");
                    used.insert(id);
                    let gas = std::cell::OnceCell::new();
                    for (a, b) in first.iter().zip(&second) {
                        let off = change(a, b, &r);
                        let mut limit = allowed(a.name, accuracy);
                        if a.name == "gradient" && id.starts_with("hf.exc.grad.snk") {
                            // 2.3e-6 for hydroxide in a solvent with any grid: what the residual of the excitation vector
                            // leaves. Far below the error of K on the grid in the same gradient, 7e-5 (issue #76).
                            limit = limit.max(3e-6);
                        }
                        if off > limit && a.name != "solvation" {
                            // Grids for K: as much as they do without a solvent.
                            let gas: &Vec<f64> = gas.get_or_init(|| {
                                let of = |request: Request| {
                                    results(&Request { solvent: None, ..request }, accuracy, id, target)
                                };
                                match (of(request(case)), of(turned(case, &r))) {
                                    (Some(a), Some(b)) => a.iter().zip(&b).map(|(a, b)| change(a, b, &r)).collect(),
                                    _ => vec![0.0; first.len()],
                                }
                            });
                            let at = first.iter().position(|p| p.name == a.name).unwrap();
                            limit = limit.max(3.0 * gas[at]);
                        }
                        let line = format!(
                            "{} {} {} {id} {accuracy:?} {}: {off:.1e} of {limit:.1e}",
                            case.0,
                            case.1,
                            case.2.replace('\n', " ").chars().take(12).collect::<String>(),
                            a.name
                        );
                        println!("RESULT {line}");
                        if off > limit {
                            wrong.push(line);
                        }
                    }
                }
            }
        }
    }
    let unused: Vec<_> = every.difference(&used).collect();
    assert!(unused.is_empty(), "no use for {unused:?}");
    assert!(wrong.is_empty(), "{} do not turn: {wrong:#?}", wrong.len());
}

/// Molecules of every shape, on one route each, at the level with the fewest points, whose grids are the coarsest.
#[test]
fn turned_molecules_have_the_same_energies_frequencies_and_responses() {
    let ids = [
        "solvent.dense.kept",
        "hf.hess.exact",
        "hf.resp.magnetic.dense",
        "hf.dynamic.dense",
        "hf.dpol.exact",
        "hf.exc.dense",
    ];
    check(&SHAPES, &[Accuracy::Screening], |kind, target, id| {
        ids.contains(&id) && target != Kind::Hessian || kind == Kind::Scf && id == "hf.scf"
    });
}

/// What the lists of tests below leave to each other.
const EXCITED: [Kind; 2] = [Kind::ExcitedStates, Kind::StateGradient];
const MAGNETIC: [Kind; 3] = [Kind::MagneticField, Kind::DynamicResponse, Kind::MagneticResponse];

/// Closed and open shells, neutral and charged, in water and in a solvent without a dipole.
const EVERY: [Case; 4] = [SHAPES[0], SHAPES[2], SHAPES[5], ("uhf/6-31g", "1 2", RADICAL_CATION, "water")];

/// Every route to solutions, gradients, Hessians and responses to fields.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn turned_molecules_have_the_same_ground_state_on_every_route() {
    let vibrations = [Kind::Hessian, Kind::PolarizabilityDerivatives, Kind::RamanSpectrum];
    check(&EVERY, &[Accuracy::Chemical], |kind, _, _| {
        ![&EXCITED[..], &MAGNETIC, &vibrations].iter().any(|k| k.contains(&kind))
    });
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn turned_molecules_have_the_same_vibrations_on_every_route() {
    let kinds = [Kind::Hessian, Kind::PolarizabilityDerivatives, Kind::RamanSpectrum];
    check(&EVERY, &[Accuracy::Chemical], |kind, _, _| kinds.contains(&kind));
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn turned_molecules_have_the_same_excited_states_on_every_route() {
    check(&EVERY, &[Accuracy::Chemical], |kind, _, _| EXCITED.contains(&kind));
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn turned_molecules_turn_light_and_shield_nuclei_the_same_on_every_route() {
    check(&EVERY, &[Accuracy::Chemical], |kind, _, _| MAGNETIC.contains(&kind));
}

/// The same of all, for the cheapest molecule at the other levels.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn turned_molecules_have_the_same_results_at_every_accuracy_on_every_route() {
    check(&EVERY[2..3], &[Accuracy::Spectroscopic, Accuracy::Screening], |_, _, _| true);
}

/// The torque of a gradient on the molecule, and how far its second derivatives are from those of an energy that does not
/// change as the molecule turns: Σ_y ∂²E/∂x∂y (e × r)_y = (e × ∂E)_x.
fn torques(request: &Request, gradient: &[f64], hessian: Option<&Mat<f64>>) -> [f64; 2] {
    let x = &request.molecule.coords_bohr;
    let n = gradient.len();
    let mean: [f64; 3] = std::array::from_fn(|k| x.iter().map(|r| r[k]).sum::<f64>() / x.len() as f64);
    let (mut torque, mut bend) = (0.0f64, 0.0f64);
    for (k, l) in [(1, 2), (2, 0), (0, 1)] {
        // e × r has −r_l along k and r_k along l.
        let across = |of: &dyn Fn(usize, usize) -> f64| -> Vec<f64> {
            let one = |y: usize| match y % 3 {
                m if m == k => -of(y / 3, l),
                m if m == l => of(y / 3, k),
                _ => 0.0,
            };
            (0..n).map(one).collect()
        };
        let motion = across(&|a, m| x[a][m] - mean[m]);
        torque = torque.max((0..n).map(|y| motion[y] * gradient[y]).sum::<f64>().abs());
        if let Some(h) = hessian {
            let force = across(&|a, m| gradient[3 * a + m]);
            let of = |x: usize| ((0..n).map(|y| h[(x, y)] * motion[y]).sum::<f64>() - force[x]).abs();
            bend = bend.max((0..n).map(of).fold(0.0, f64::max));
        }
    }
    [torque, bend]
}

/// Without a projection rotations cost nothing: no torques, and no curvature but that of a force that turns along. (By
/// the routes without grids.)
#[test]
fn rotations_cost_nothing() {
    for case in &SHAPES[..6] {
        for (accuracy, allowed) in [(Accuracy::Spectroscopic, [1e-8, 1e-6]), (Accuracy::Screening, [1e-5, 1e-3])] {
            let request = request(case);
            let of = |id: &str, kind| make(&request, accuracy, &[id], Vec::new(), kind).expect("a plan");
            let Value::Gradient { gradient, .. } = of("hf.grad.exact", Kind::Gradient) else { unreachable!() };
            let Value::Hessian { hessian, .. } = of("hf.hess.exact", Kind::Hessian) else { unreachable!() };
            let [torque, bend] = torques(&request, &gradient.concat(), Some(&hessian));
            println!("RESULT {} {accuracy:?}: torque {torque:.1e}, curvature {bend:.1e}", case.2.replace('\n', " "));
            assert!(torque < allowed[0] && bend < allowed[1], "{} {accuracy:?}: {torque:e} {bend:e}", case.2);
        }
    }
}

fn frequencies(request: &Request, accuracy: Accuracy) -> Vec<f64> {
    let found = make(request, accuracy, &["hf.hess.exact"], Vec::new(), Kind::Frequencies).expect("a plan");
    parts(&found).remove(0).values
}

/// Molecules slightly off a symmetric shape, where the axes of the molecule are ill defined, have the frequencies of the
/// symmetric one but for the distortion, which the gas phase shows, and no torques.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn nearly_symmetric_shapes_are_no_worse_than_others() {
    // A nearly linear molecule, a nearly symmetric top and a nearly regular tetrahedron.
    let ways: [(Case, [f64; 3]); 3] =
        [(SHAPES[4], [1.0, 0.0, 0.0]), (SHAPES[2], [0.3, 0.8, 0.2]), (SHAPES[3], [0.3, 0.8, 0.2])];
    let mut wrong = Vec::new();
    for (case, way) in ways {
        for accuracy in [Accuracy::Screening, Accuracy::Chemical, Accuracy::Spectroscopic] {
            let at = |off: f64, solvent: bool| {
                let mut request = request(&case);
                (0..3).for_each(|k| request.molecule.coords_bohr[1][k] += off * way[k]);
                request.solvent = request.solvent.filter(|_| solvent);
                request
            };
            let (wet, dry) = (frequencies(&at(0.0, true), accuracy), frequencies(&at(0.0, false), accuracy));
            for off in [1e-6, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2] {
                let request = at(off, true);
                let found = (frequencies(&request, accuracy), frequencies(&at(off, false), accuracy));
                let shift = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a - b).collect::<Vec<f64>>();
                let n = wet.len().min(found.0.len());
                let (here, gas) = (
                    shift(&found.0[found.0.len() - n..], &wet[wet.len() - n..]),
                    shift(&found.1[found.1.len() - n..], &dry[dry.len() - n..]),
                );
                let worst = here.iter().zip(&gas).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                let torque = |request: &Request| {
                    let made = make(request, accuracy, &["hf.grad.exact"], Vec::new(), Kind::Gradient);
                    let Some(Value::Gradient { gradient, .. }) = made else { unreachable!() };
                    torques(request, &gradient.concat(), None)[0]
                };
                let [torque, without] = [torque(&request), torque(&at(off, false))];
                let line = format!(
                    "{} off by {off:e} {accuracy:?}: {worst:.2} cm-1, torque {torque:.1e} (gas phase {without:.1e})",
                    case.2.replace('\n', " ")
                );
                println!("RESULT {line} {here:.2?}");
                if worst > 4.0 || torque > 1e-6 {
                    wrong.push(line);
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
