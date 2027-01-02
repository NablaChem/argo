//! Energies and derivatives with K on grids are those of one function of the density and the atoms: the energy on the fine
//! grid (issue #71). What only leads to its solution, the coarse grid, and what is left out for speed must not be seen.

use faer::Mat;

use super::routes::{Route, routes_of, unused};
use crate::input::{Request, Theory, parse, text_of};
use crate::integrals::eri_grid::SINGLE_GRID;
use crate::planner::{Accuracy, Kind, Repulsion, Value};

const WATER: &str = "O 0 0.02 0.1173\nH 0 0.7572 -0.4692\nH 0.1 -0.7572 -0.4692\n";
const PEROXIDE: &str = "O 0 0.73 -0.05\nO 0 -0.73 -0.05\nH 0.8 0.9 0.4\nH -0.8 -0.9 0.4\n";
const HYDROXYL: &str = "O 0 0.02 0.1173\nH 0.3 0.7572 -0.4692\n";
const BROMIDE: &str = "Br 0 0 0\nH 0.3 0.4 1.3\n";

/// Every way to a gradient or a Hessian with K on a grid, by the edges to force.
fn ways(theory: Theory) -> Vec<(Kind, Vec<&'static str>)> {
    let on_grid = |kind| routes_of(theory, &[kind]).into_iter().filter(|r| r.contains(".snk"));
    let (gradients, solution): (_, &[&str]) = match theory {
        Theory::HartreeFock => (Kind::Gradient, &["hf.jk.snk"]),
        Theory::KohnSham => (Kind::ExchangeGradient, &["ks.hybrid.scf.snk", "ks.j.df"]),
    };
    let to = |kind, route| (kind, [solution, &[route]].concat());
    on_grid(gradients)
        .map(|r| to(Kind::Gradient, r))
        .chain(on_grid(Kind::Hessian).map(|r| to(Kind::Hessian, r)))
        .collect()
}

/// Energy and derivatives by a way; the edges that made them.
fn derivatives(
    request: &Request,
    accuracy: Accuracy,
    (kind, force): &(Kind, Vec<&'static str>),
    tighten: f64,
) -> (f64, Mat<f64>, Vec<&'static str>) {
    let route = Route { force, memory: 8 << 30, fitting: true, tighten, ..Route::at(accuracy) };
    let solved = route.solve(request, *kind).unwrap_or_else(|| panic!("{force:?}: no plan")).unwrap();
    let (e, d) = match solved.value {
        Value::Gradient { energy, gradient, .. } => (energy, Mat::from_fn(3, gradient.len(), |k, a| gradient[a][k])),
        Value::Hessian { energy, hessian, .. } => (energy, hessian),
        _ => unreachable!(),
    };
    (e, d, solved.ids)
}

fn of(functional: &str, method: &str, state: &str, atoms: &str) -> Request {
    let text = text_of(&format!("{method}/6-31g"), state, atoms);
    parse(&format!("{functional}\n{text}")).unwrap()
}

#[test]
fn derivatives_with_exchange_on_grids_are_those_of_the_fine_one() {
    check(&[
        (of("", "hf", "-1 1", HYDROXYL), Accuracy::Chemical),
        (of("functional = { hf = 1.0 }", "rks", "-1 1", HYDROXYL), Accuracy::Chemical),
    ]);
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn derivatives_of_more_molecules_with_exchange_on_grids_are_those_of_the_fine_one() {
    check(&[
        (of("", "hf", "0 1", PEROXIDE), Accuracy::Chemical),
        (of("", "uhf", "1 2", WATER), Accuracy::Chemical),
        (of("", "rohf", "1 3", HYDROXYL), Accuracy::Screening),
        (of("", "hf", "0 1", BROMIDE), Accuracy::Chemical),
        (of("functional = { hf = 1.0 }", "rks", "0 1", WATER), Accuracy::Chemical),
        (of("functional = \"pbe0\"", "uks", "1 2", WATER), Accuracy::Screening),
    ]);
}

/// Every route gives what it does with the fine grid alone, next to nothing left out and a converged density. (That these
/// are the slopes of each other is for `deriv_tests.rs` and `ks/hess_tests.rs`.)
fn check(cases: &[(Request, Accuracy)]) {
    let (mut wrong, mut used) = (Vec::new(), std::collections::BTreeSet::new());
    for (request, accuracy) in cases {
        // Of energies, to second order in what the SCF leaves, and of derivatives, to first order.
        let limits = if *accuracy == Accuracy::Chemical { [1e-7, 2e-6] } else { [1e-6, 4e-6] };
        let ways = ways(request.theory());
        // By one route: what they all are to give.
        let exact = [Kind::Gradient, Kind::Hessian].map(|kind| {
            let way = ways.iter().find(|w| w.0 == kind).unwrap();
            SINGLE_GRID.set(true);
            let (e, d, _) = super::jk_snk::tightly(|| derivatives(request, *accuracy, way, 1e-2));
            SINGLE_GRID.set(false);
            (e, d)
        });
        for way in ways {
            let (e, d, ids) = derivatives(request, *accuracy, &way, 1.0);
            used.extend(ids);
            let of = usize::from(way.0 == Kind::Hessian);
            let (whole, expected) = &exact[of];
            let off = [(e - whole).abs(), (&d - expected).norm_max()];
            let line = format!(
                "{:?} {} {accuracy:?} {:?}: energy {:.1e}, derivatives {:.1e}",
                request.molecule.symbols,
                request.molecule.reference.name(request.theory()),
                way.1,
                off[0],
                off[1]
            );
            println!("RESULT {line}");
            if off[0] > limits[0] || off[1] > limits[1] {
                wrong.push(line);
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    for theory in [Theory::HartreeFock, Theory::KohnSham] {
        let routes: Vec<_> = ways(theory).into_iter().flat_map(|w| w.1).collect();
        assert_eq!(unused(&routes, &used, &[]), Vec::<String>::new());
    }
}

/// A Hessian that was wrong before issue #71 and is not now: the grid of derivatives had too few directions where the bond
/// of ClF is. Against exact integrals it was off by 5.2e-4 a.u. on every route, and is by 1.7e-4.
#[test]
fn hessian_of_chlorine_fluoride_is_that_of_exact_integrals() {
    let request = of("", "hf", "0 1", "Cl 0 0 0\nF -1.304 0 0.978\n");
    let hessian = |force: Vec<&'static str>| derivatives(&request, Accuracy::Chemical, &(Kind::Hessian, force), 1.0).1;
    let exact = hessian(vec!["hf.jk.s8", "hf.hess.exact"]);
    let mut wrong = Vec::new();
    for (_, force) in ways(Theory::HartreeFock).into_iter().filter(|w| w.0 == Kind::Hessian) {
        let off = (hessian(force.clone()) - &exact).norm_max();
        let line = format!("{force:?}: {off:.1e}");
        println!("RESULT {line}");
        if off > 3e-4 {
            wrong.push(line);
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Issue #77: the coarse grid only leads to the solution. What it adds to the energy is of second order in the last
/// changes, also after large ones on the fine grid and after second-order steps. By every route: those to the exact
/// energy against four-index integrals, others against the fine grid alone (with next to nothing left out: that differs with
/// the way to the solution), which allow larger last changes.
fn coarse_grids_leave_no_trace(cases: &[Request], levels: &[Accuracy], with: impl Fn(&str) -> bool) {
    let (mut wrong, mut used) = (Vec::new(), std::collections::BTreeSet::new());
    for request in cases {
        let four_index = match request.theory() {
            Theory::HartreeFock => ["hf.scf", "hf.jk.s8"],
            Theory::KohnSham => ["ks.hybrid.scf", "ks.hybrid.jk.s8"],
        };
        for &accuracy in levels {
            let (exact, seminumerical) = match accuracy {
                Accuracy::Spectroscopic => (1e-10, 1e-8),
                Accuracy::Chemical => (1e-9, 2e-8),
                Accuracy::Screening => (1e-8, 1e-6),
            };
            let of = |force: &[&str]| {
                let route = Route { force, fitting: true, memory: 8 << 30, ..Route::at(accuracy) };
                match super::jk_snk::tightly(|| route.solve(request, Kind::Scf))?.unwrap().value {
                    Value::Scf(r) => Some(r),
                    _ => unreachable!(),
                }
            };
            let reference = of(&four_index).unwrap().energy;
            for route in routes_of(request.theory(), &[Kind::Scf, Kind::Jk]).into_iter().filter(|r| with(r)) {
                let Some(r) = of(&[route]) else { continue };
                used.insert(route);
                let (expected, limit) = if r.model.repulsion == Repulsion::Exact {
                    (reference, exact)
                } else {
                    SINGLE_GRID.set(true);
                    let fine = of(&[route]).unwrap().energy;
                    SINGLE_GRID.set(false);
                    (fine, seminumerical)
                };
                let line = format!(
                    "{:?} {} {route} {accuracy:?}: {:+.1e}, {} iterations",
                    request.molecule.symbols,
                    request.molecule.reference.name(request.theory()),
                    r.energy - expected,
                    r.iterations
                );
                println!("RESULT {line}");
                if (r.energy - expected).abs() > limit {
                    wrong.push(line);
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    assert!(used.iter().any(|r| r.ends_with(".grid_refined")), "{used:?}");
}

const OXYGEN: &str = "O 0 0 0\nO 0 0 1.21\n";
const CARBON: &str = "C 0 0 0\nC 0 0 1.24\n";

#[test]
fn energies_bear_no_trace_of_the_coarse_grid() {
    let refined = |route: &str| route.ends_with(".grid_refined");
    coarse_grids_leave_no_trace(&[of("", "rohf", "0 3", OXYGEN)], &[Accuracy::Chemical], refined);
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn energies_bear_no_trace_of_the_coarse_grid_on_every_route() {
    let cases = [
        of("", "rohf", "0 3", OXYGEN),
        of("", "uhf", "0 2", "S 0 0 0\nH 0 0 1.34\n"),
        of("", "hf", "0 1", CARBON),
        of("", "hf", "0 1", PEROXIDE),
        of("functional = \"pbe0\"", "rks", "0 1", CARBON),
        of("functional = { hf = 1.0 }", "rks", "0 1", CARBON),
        of("functional = { hf = 1.0 }", "uks", "0 3", OXYGEN),
        of("functional = \"pbe0\"", "uks", "1 2", WATER),
    ];
    coarse_grids_leave_no_trace(&cases, &[Accuracy::Spectroscopic, Accuracy::Chemical, Accuracy::Screening], |_| true);
}

/// Issue #81: drafts that end far from the solution, at a saddle point, leave no error of the fine grid in the energy, which
/// is of second order in the change from the four-index build.
#[test]
fn energies_bear_no_trace_of_a_draft_at_a_saddle_point() {
    let refined = |route: &str| route.ends_with("hf.scf.grid_refined");
    coarse_grids_leave_no_trace(&[of("", "rohf", "0 3", "N 0 0 0\nN 0 0 2.0\n")], &[Accuracy::Chemical], refined);
}

#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn energies_bear_no_trace_of_drafts_at_more_saddle_points() {
    let refined = |route: &str| route.contains("_refined");
    let levels = [Accuracy::Chemical, Accuracy::Screening];
    let cases = [
        of("", "rohf", "0 3", "N 0 0 0\nN 0 0 2.0\n"),
        of("", "rohf", "0 3", "B 0 0 0\nB 0 0 1.6\n"),
        of("", "rohf", "0 3", "C 0 0 0\nO 0 0 1.8\n"),
        of("", "uhf", "0 3", "N 0 0 0\nN 0 0.4 1.7\n"),
        of("", "hf", "0 1", "O 0 0 0\nO 0 1.08 0.68\nO 0 -1.08 0.68\n"),
        of("", "hf", "0 1", "F 0 0 0\nF 0 0 1.9\n"),
    ];
    coarse_grids_leave_no_trace(&cases, &levels, refined);
}

/// Issue #67: a restricted open shell goes on from the four-index build of its solution as an unrestricted one does, and
/// does not look for it again.
#[test]
fn restricted_open_shells_go_on_from_the_four_index_build() {
    let (mut wrong, mut used) = (Vec::new(), std::collections::BTreeSet::new());
    for (state, atoms) in [("1 2", WATER), ("0 2", "S 0 0 0\nH 0 0 1.34\n")] {
        let requests = ["uhf", "rohf"].map(|method| of("", method, state, atoms));
        for route in routes_of(requests[0].theory(), &[Kind::Scf]).into_iter().filter(|r| r.contains("_refined")) {
            let iterations = requests.each_ref().map(|request| {
                let way = Route { force: &[route], memory: 8 << 30, ..Route::at(Accuracy::Chemical) };
                match way.solve(request, Kind::Scf)?.unwrap().value {
                    Value::Scf(r) => Some(r.iterations),
                    _ => unreachable!(),
                }
            });
            let [Some(unrestricted), Some(restricted)] = iterations else { continue };
            used.insert(route);
            let line = format!("{:?} {route}: {restricted} iterations, {unrestricted}", requests[0].molecule.symbols);
            println!("RESULT {line} unrestricted");
            if restricted > unrestricted + 3 {
                wrong.push(line);
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    assert!(used.iter().any(|r| r.ends_with(".grid_refined")), "{used:?}");
}
