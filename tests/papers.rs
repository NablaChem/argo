//! Which papers the routes of the planner mark as used. The marks belong to the process, so this is a program of its
//! own with a single test at a time. Every edge must be listed here: a new one fails until its papers are.

use std::collections::BTreeSet;
use std::sync::{Mutex, MutexGuard};

use argo::papers::{self, Paper, Paper::*};
use argo::planner::{Accuracy, Kind, Planner, Steering, Value};

/// Edges, and what a calculation that uses them cites at least.
const EXPECTED: &[(&str, &[Paper])] = &[
    ("ints.overlap.os", &[ObaraSaika1986]),
    ("ints.hcore.os", &[ObaraSaika1986, Boys1950]),
    ("ints.eri.s8.hgp", &[ObaraSaika1986, HeadGordonPople1988]),
    ("ints.eri.direct", &[ObaraSaika1986, HeadGordonPople1988]),
    ("ints.eri.df", FIT),
    ("ints.eri.df.direct", FIT),
    ("ints.eri.df.grid", &[Neese2009, Laqua2020, IzsakNeese2011, TreutlerAhlrichs1995, Lebedev1976, Becke1988Cells]),
    ("hf.orth.canonical", &[Lowdin1970]),
    ("hf.guess.core", &[]),
    ("hf.guess.sad", &[VanLenthe2006, Almlof1982]),
    ("hf.jk.s8", &[]),
    ("hf.jk.direct", &[Almlof1982, HaserAhlrichs1989]),
    ("hf.jk.df", &[Weigend2002, Aquilante2006, Vahtras1993]),
    ("hf.jk.df.direct", &[Weigend2002, Aquilante2006, Vahtras1993]),
    ("hf.jk.snk", &[Neese2009, Laqua2020, Laqua2021, Vahtras1993]),
    ("hf.scf", &[Pulay1980, Pulay1982, Roothaan1951, Hall1951]),
    ("hf.scf.df_refined", &[Pulay1980, Vahtras1993, Weigend2002]),
    ("hf.scf.df_refined.grid", &[Neese2009, WhiteHeadGordon1996, McMurchieDavidson1978, Vahtras1993]),
    ("hf.scf.grid_refined", &[Neese2009, WhiteHeadGordon1996, McMurchieDavidson1978]),
    ("hf.exc.dense", &[Casida1995]),
    ("hf.exc.dense.df", &[Casida1995]),
    ("hf.exc.direct", &[Davidson1975, Olsen1988, Stratmann1998, ZhouParker2024]),
    ("hf.exc.df", &[Davidson1975, Olsen1988, Stratmann1998, ZhouParker2024, Weigend2002]),
    ("hf.exc.jk", &[Davidson1975, Olsen1988, Stratmann1998, ZhouParker2024]),
    ("hf.exc.relaxed.direct", &[FurcheAhlrichs2002, PaigeSaunders1975, ZhouParker2024]),
    ("hf.exc.relaxed.df", &[FurcheAhlrichs2002, PaigeSaunders1975, ZhouParker2024, Weigend2002]),
    ("hf.exc.relaxed.jk", &[FurcheAhlrichs2002, PaigeSaunders1975, ZhouParker2024]),
    ("hf.exc.grad.exact", &[FurcheAhlrichs2002, DupuisRysKing1976]),
    ("hf.exc.grad.df", &[FurcheAhlrichs2002, DupuisRysKing1976, Vahtras1993]),
    ("hf.exc.grad.snk", &[FurcheAhlrichs2002, Neese2009, Johnson1993]),
    ("hf.exc.grad.snk.fused", &[FurcheAhlrichs2002, Neese2009, Johnson1993, Manzer2015]),
    ("hf.grad.exact", &[Pulay1969, DupuisRysKing1976, GolubWelsch1969]),
    ("hf.grad.df", &[Pulay1969, DupuisRysKing1976, Vahtras1993]),
    ("hf.grad.snk", &[Pulay1969, Neese2009, Johnson1993]),
    ("hf.grad.snk.fused", &[Pulay1969, Neese2009, Johnson1993, Manzer2015, Aquilante2006, AhmadiAlmlof1995]),
    ("hf.hess.exact", &[GerrattMills1968, Pople1979]),
    ("hf.hess.df", &[GerrattMills1968, Pople1979, Vahtras1993]),
    ("hf.hess.exact.cphf", &[GerrattMills1968, Pople1979, HestenesStiefel1952]),
    ("hf.hess.df.cphf", &[GerrattMills1968, Pople1979, HestenesStiefel1952, Vahtras1993]),
    ("hf.hess.snk", &[GerrattMills1968, Pople1979, HestenesStiefel1952, Neese2009, Johnson1993]),
    ("hf.hess.snk.fused", &[GerrattMills1968, HestenesStiefel1952, Neese2009, Johnson1993, Manzer2015]),
    ("hf.hess.exact.block", &[GerrattMills1968, Pople1979, OLeary1980, Stiefel1955]),
    ("hf.hess.df.block", &[GerrattMills1968, Pople1979, OLeary1980, Stiefel1955, Vahtras1993]),
    ("prop.frequencies", &[]),
    ("prop.thermochemistry", &[]),
    ("prop.ir.harmonic", &[]),
    ("hf.resp.field.jk", &[GerrattMills1968, Pople1979, HestenesStiefel1952]),
    ("hf.resp.field.direct", &[GerrattMills1968, Pople1979, HestenesStiefel1952]),
    ("hf.resp.field.df", &[GerrattMills1968, Pople1979, HestenesStiefel1952]),
    ("prop.raman.geometries", &[]),
    ("prop.raman.geometries.df", &[]),
    ("prop.raman.field", &[KomornickiMcIver1979]),
    ("prop.raman.field.df", &[KomornickiMcIver1979]),
    ("prop.raman.analytic", &[Frisch1986]),
    ("hf.dpol.exact", &[Frisch1986, GerrattMills1968, DupuisRysKing1976]),
    ("hf.dpol.df", &[Frisch1986, GerrattMills1968, DupuisRysKing1976, Vahtras1993]),
    ("hf.dpol.snk", &[Frisch1986, GerrattMills1968, Neese2009, Johnson1993]),
    ("hf.dpol.snk.potential", &[Frisch1986, GerrattMills1968, Neese2009, IzsakNeese2011, Manzer2015]),
    ("hf.magnetic.exact", &[London1937, Ditchfield1974, ObaraSaika1986]),
    ("hf.magnetic.df", &[London1937, Ditchfield1974, Vahtras1993, Weigend2002]),
    ("hf.magnetic.snk", &[London1937, Ditchfield1974, Neese2009, Vahtras1993]),
    ("hf.dynamic.dense", &[Norman2001, Casida1995]),
    ("hf.dynamic.dense.df", &[Norman2001, Casida1995, Vahtras1993]),
    ("hf.dynamic.direct", &[Norman2001, Olsen1988, ZhouParker2024]),
    ("hf.dynamic.df", &[Norman2001, Olsen1988, ZhouParker2024, Weigend2002]),
    ("hf.dynamic.jk", &[Norman2001, Olsen1988, ZhouParker2024]),
    ("hf.resp.magnetic.dense", &[Ditchfield1974]),
    ("hf.resp.magnetic.dense.df", &[Ditchfield1974, Vahtras1993]),
    ("hf.resp.magnetic.direct", &[Ditchfield1974, Pople1979, ZhouParker2024]),
    ("hf.resp.magnetic.df", &[Ditchfield1974, Pople1979, ZhouParker2024, Weigend2002]),
    ("hf.resp.magnetic.jk", &[Ditchfield1974, Pople1979, ZhouParker2024]),
    ("prop.nmr.shieldings", &[Ditchfield1974, London1937, McMurchieDavidson1978]),
    ("prop.optical_rotation", &[Rosenfeld1929, Cheeseman2000]),
    ("prop.charges.hirshfeld", &[Hirshfeld1977]),
    ("prop.potential", &[McMurchieDavidson1978]),
    ("prop.field_gradients", &[McMurchieDavidson1978]),
    ("prop.polarizability", &[]),
    ("prop.hyperpolarizability", &[KarnaDupuis1991]),
    ("prop.dipole", &[ObaraSaika1986]),
    ("prop.quadrupole", &[ObaraSaika1986]),
    ("prop.charges.mulliken", &[Mulliken1955]),
    ("prop.bonds.mayer", &[Mayer1983]),
    ("prop.bonds.wiberg", &[Wiberg1968, Lowdin1950]),
    ("hf.hess.snk.block", &[GerrattMills1968, OLeary1980, Stiefel1955, Neese2009, Manzer2015]),
    ("solvent.dense.kept", SOLVENT),
    ("solvent.dense.direct", SOLVENT),
    ("solvent.iterative.kept", &[Marenich2009, Cances1997, LangeHerbert2010, HestenesStiefel1952, SaadSchultz1986]),
    ("solvent.iterative.direct", &[Marenich2009, Cances1997, LangeHerbert2010, HestenesStiefel1952, SaadSchultz1986]),
    ("solvent.free_energy", SOLVENT),
    ("solvent.free_energy.df", SOLVENT),
    ("ks.orth.canonical", &[Lowdin1970]),
    ("ks.guess.core", &[]),
    ("ks.guess.sad", &[VanLenthe2006, Almlof1982]),
    ("ks.ints.hermite", &[McMurchieDavidson1978, AhmadiAlmlof1995]),
    ("ks.ints.df", FIT),
    ("ks.j.exact", &[McMurchieDavidson1978, AhmadiAlmlof1995, WhiteHeadGordon1996]),
    ("ks.j.df", &[Whitten1973, Dunlap1979, Vahtras1993, Eichkorn1995]),
    ("ks.j.df.direct", &[Whitten1973, Dunlap1979, Vahtras1993, Eichkorn1995]),
    ("ks.grid", XC_GRID),
    ("ks.grid.coarse", XC_GRID),
    ("ks.xc.density", XC),
    ("ks.xc.orbitals", XC),
    ("ks.scf", &[Pulay1980, Pulay1982, Roothaan1951, Hall1951, KohnSham1965]),
    ("ks.scf.df_refined", &[Pulay1980, Roothaan1951, KohnSham1965, Vahtras1993, Eichkorn1995, AhmadiAlmlof1995]),
    ("ks.xc.grad.density", XC),
    ("ks.xc.grad.orbitals", XC),
    ("ks.grad.exact", &[Pulay1969, DupuisRysKing1976, GolubWelsch1969, KohnSham1965]),
    ("ks.grad.exact.hermite", &[Pulay1969, McMurchieDavidson1978, AhmadiAlmlof1995, WhiteHeadGordon1996, KohnSham1965]),
    ("ks.grad.df", &[Pulay1969, DupuisRysKing1976, KohnSham1965, Vahtras1993]),
    ("ks.xc.response.density", XC),
    ("ks.xc.response.orbitals", XC),
    ("ks.xc.response.density.coarse", XC),
    ("ks.xc.response.orbitals.coarse", XC),
    ("ks.hess.exact", &[GerrattMills1968, Pople1979, OLeary1980, Stiefel1955, KohnSham1965, AhmadiAlmlof1995]),
    ("ks.hess.df", &[GerrattMills1968, Pople1979, OLeary1980, Stiefel1955, KohnSham1965, Vahtras1993, Dunlap1979]),
    ("ks.hybrid.jk.s8", &[]),
    ("ks.hybrid.jk.direct", &[Almlof1982, HaserAhlrichs1989]),
    ("ks.hybrid.jk.df", &[Weigend2002, Aquilante2006, Vahtras1993]),
    ("ks.hybrid.jk.df.direct", &[Weigend2002, Aquilante2006, Vahtras1993]),
    ("ks.hybrid.grid", &[TreutlerAhlrichs1995, Lebedev1976]),
    ("ks.hybrid.k.snk", &[Neese2009, Laqua2020, Laqua2021]),
    ("ks.hybrid.scf", &[Pulay1980, Pulay1982, Roothaan1951, Hall1951, KohnSham1965]),
    ("ks.hybrid.scf.snk", &[Pulay1980, KohnSham1965, Neese2009]),
    ("ks.hybrid.scf.df_refined", &[Pulay1980, KohnSham1965, Vahtras1993, Weigend2002]),
    (
        "ks.hybrid.scf.df_refined.grid",
        &[KohnSham1965, Neese2009, WhiteHeadGordon1996, McMurchieDavidson1978, Vahtras1993],
    ),
    ("ks.hybrid.scf.grid_refined", &[KohnSham1965, Neese2009, WhiteHeadGordon1996, McMurchieDavidson1978]),
    ("ks.hybrid.grad.exact", &[Pulay1969, DupuisRysKing1976, GolubWelsch1969, KohnSham1965]),
    ("ks.hybrid.grad.df", &[Pulay1969, DupuisRysKing1976, KohnSham1965, Vahtras1993]),
    ("ks.hybrid.grad.snk", &[Pulay1969, DupuisRysKing1976, KohnSham1965, Neese2009, Johnson1993]),
    ("ks.hybrid.grad.snk.hermite", &[Pulay1969, WhiteHeadGordon1996, KohnSham1965, Neese2009, Johnson1993]),
    ("ks.hybrid.grad.snk.df", &[Pulay1969, KohnSham1965, Vahtras1993, Neese2009, Johnson1993]),
    ("ks.hybrid.k.grad.snk", &[Neese2009, Johnson1993]),
    ("ks.hybrid.k.grad.snk.fused", &[Neese2009, Johnson1993, Manzer2015]),
    ("ks.hybrid.free_energy", SOLVENT),
    ("ks.hybrid.hess.exact", &[GerrattMills1968, Pople1979, OLeary1980, Stiefel1955, KohnSham1965]),
    ("ks.hybrid.hess.df", &[GerrattMills1968, Pople1979, OLeary1980, Stiefel1955, KohnSham1965, Vahtras1993]),
    (
        "ks.hybrid.hess.snk",
        &[GerrattMills1968, Pople1979, OLeary1980, Stiefel1955, KohnSham1965, Vahtras1993, Neese2009, Laqua2020],
    ),
    ("ks.free_energy", SOLVENT),
    ("ks.free_energy.df", SOLVENT),
];
const XC: &[Paper] = &[KohnSham1965, Pople1992, PerdewBurke1996];
const XC_GRID: &[Paper] = &[TreutlerAhlrichs1995, Lebedev1976, Becke1988Cells];
const SOLVENT: &[Paper] = &[Marenich2009, Cances1997, LangeHerbert2010, YorkKarplus1999, Lebedev1976];
const FIT: &[Paper] = &[Whitten1973, Dunlap1979, Vahtras1993, Weigend2008];
const GRID: &[Paper] =
    &[Neese2009, Laqua2020, Laqua2021, IzsakNeese2011, TreutlerAhlrichs1995, Lebedev1976, Johnson1993];

static ONE: Mutex<()> = Mutex::new(());

fn alone() -> MutexGuard<'static, ()> {
    ONE.lock().unwrap_or_else(|e| e.into_inner())
}

const WATER: &str = "O 0 0.05 0.10\nH 0 0.85 -0.45\nH 0.05 -0.70 -0.50";

/// The papers of `target` for `atoms` with the edges `force`, and the edges used; `None` if there is no such plan. Edges of
/// solvents are used in water.
fn cited(
    method: &str,
    basis: &str,
    state: (i32, u32),
    atoms: &str,
    accuracy: Accuracy,
    force: &[&str],
    target: Kind,
) -> Option<(BTreeSet<Paper>, Vec<&'static str>)> {
    let states = [Kind::ExcitedStates, Kind::RelaxedState, Kind::StateGradient].contains(&target);
    let states = if states { "[excited_states]\nmethod = \"cis\"\ncount = 1\n" } else { "" };
    let solvated = force.iter().any(|id| id.starts_with("solvent.") || id.contains("free_energy"));
    let hybrid = force.iter().any(|id| id.starts_with("ks.hybrid."));
    let functional = match method.contains("ks") {
        true if hybrid => "functional = \"pbe0\"\n",
        true => "functional = \"pbe\"\n",
        false => "",
    };
    let environment = if solvated { "[environment]\nsolvent = \"water\"\n" } else { "" };
    let text = format!(
        "method = \"{method}\"\n{functional}basis = \"{basis}\"\n{environment}{states}[molecule]\ncharge = {}\nmultiplicity = {}\n\
         xyz = \"\"\"\n{atoms}\n\"\"\"\n",
        state.0, state.1
    );
    let request = argo::input::parse(&text).unwrap_or_else(|_| panic!("invalid:\n{text}"));
    papers::clear();
    let edges = argo::edges(request.theory());
    let steering = Steering { force: force.iter().map(|s| s.to_string()).collect(), forbid: Vec::new() };
    let planner = Planner::new(&edges, accuracy, 8 << 30, &steering).unwrap().with_cores(2).with_quiet();
    let mut given = request.given().unwrap();
    if target == Kind::Thermochemistry {
        given.push((Kind::Conditions, Value::Conditions(request.conditions)));
    }
    if matches!(target, Kind::RelaxedState | Kind::StateGradient) {
        given.push((Kind::Followed, Value::Followed(argo::hf::excited::follow::Followed::Number(1))));
    }
    if target == Kind::ElectrostaticPotential {
        given.push((Kind::Points, Value::Points(vec![[0.0, 0.0, 5.0]])));
    }
    if target == Kind::OpticalRotation {
        given.push((Kind::Light, Value::Light(argo::prop::Light::default())));
    }
    if target == Kind::NmrShieldings {
        given.push((Kind::NmrStandards, Value::NmrStandards(argo::prop::Standards::default())));
    }
    let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
    let plan = planner.solve(&shapes, &[target]);
    assert_eq!(papers::all_used(), [], "planning runs nothing, so it uses no paper");
    let plan = plan.ok()?;
    let ids = plan.ids();
    planner.execute(&plan, given).unwrap_or_else(|e| panic!("{force:?}: {e}"));
    Some((papers::all_used().into_iter().collect(), ids))
}

#[test]
fn every_route_cites_its_papers() {
    let _alone = alone();
    let mut failures = Vec::new();
    let all = |method, theory| argo::edges(theory).into_iter().map(move |e| (method, e));
    let hf = all("hf", argo::input::Theory::HartreeFock);
    // (Of Kohn-Sham those that Hartree-Fock has not.)
    let ks = all("ks", argo::input::Theory::KohnSham).filter(|(_, e)| e.id().starts_with("ks."));
    for (method, edge) in hf.chain(ks) {
        let id = edge.id();
        let Some((_, expected)) = EXPECTED.iter().find(|e| e.0 == id) else {
            failures.push(format!("{id}: list its papers here (none, if it needs none)"));
            continue;
        };
        let target = match edge.output() {
            k @ (Kind::Gradient | Kind::Hessian) => k,
            k @ (Kind::ExcitedStates | Kind::RelaxedState | Kind::StateGradient) => k,
            Kind::FieldResponse => Kind::Polarizability,
            Kind::MagneticField | Kind::DynamicResponse => Kind::OpticalRotation,
            Kind::MagneticResponse => Kind::NmrShieldings,
            Kind::PolarizabilityDerivatives => Kind::RamanSpectrum,
            k @ Kind::SolvationFreeEnergy => k,
            Kind::XcGradient | Kind::ExchangeGradient => Kind::Gradient,
            Kind::XcResponse => Kind::Hessian,
            k if id.starts_with("prop.") => k,
            _ => Kind::Scf,
        };
        let levels = [Accuracy::Chemical, Accuracy::Spectroscopic, Accuracy::Screening];
        let found = levels.iter().find_map(|&a| cited(method, "sto-3g", (0, 1), WATER, a, &[id], target));
        let Some((found, ids)) = found else {
            failures.push(format!("{id}: no plan"));
            continue;
        };
        let missing: Vec<_> = expected.iter().filter(|p| !found.contains(p)).collect();
        if !missing.is_empty() {
            failures.push(format!("{id}: not cited: {missing:?}"));
        }
        // The basis set, for the elements there are; and no route's papers without the route.
        if !found.contains(&Hehre1969) || found.contains(&Pietro1980) || found.contains(&Dunning1989) {
            failures.push(format!("{id}: papers of the basis set: {found:?}"));
        }
        let uses = |part: &str| ids.iter().any(|i| i.contains(part));
        for (papers, used, what) in [
            // (Searches and responses start from a fitted model of the matrix, `excited/model.rs`.)
            (
                FIT,
                uses(".df")
                    || uses(".snk")
                    || uses("exc.relaxed")
                    || ids.contains(&"hf.exc.direct")
                    || ids.contains(&"hf.exc.jk")
                    || ids.contains(&"hf.dynamic.direct")
                    || ids.contains(&"hf.dynamic.jk")
                    || ids.contains(&"hf.resp.magnetic.direct")
                    || ids.contains(&"hf.resp.magnetic.jk"),
                "density fitting",
            ),
            (GRID, uses("snk") || uses("grid") || uses("hirshfeld"), "grids"),
            (&SOLVENT[..3], uses("solvent."), "solvents"),
        ] {
            // (Surfaces of solvents have the points of a grid's spheres.)
            let of_surface = |p: &Paper| *p == Lebedev1976 && uses("solvent.");
            let wrong: Vec<_> = papers.iter().filter(|p| !used && !of_surface(p) && found.contains(p)).collect();
            if !wrong.is_empty() {
                failures.push(format!("{id}: no {what} in {ids:?}, but cited: {wrong:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

#[test]
fn the_reference_and_the_shells_decide_what_is_cited() {
    let _alone = alone();
    let scf = |method: &str, basis: &str, state| {
        cited(method, basis, state, WATER, Accuracy::Chemical, &["ints.eri.s8.hgp"], Kind::Scf).unwrap().0
    };
    let closed = scf("rhf", "sto-3g", (0, 1));
    assert!(closed.contains(&Roothaan1951) && !closed.contains(&PopleNesbet1954) && !closed.contains(&Roothaan1960));
    assert!(!closed.contains(&DupuisRysKing1976), "no f shells");
    let unrestricted = scf("uhf", "sto-3g", (1, 2));
    assert!(unrestricted.contains(&PopleNesbet1954) && !unrestricted.contains(&Roothaan1960));
    let restricted_open = scf("rohf", "sto-3g", (1, 2));
    assert!(restricted_open.contains(&Roothaan1960) && !restricted_open.contains(&PopleNesbet1954));
    assert!(!restricted_open.contains(&HuYang2010), "ROHF has no ADIIS");
    let large = scf("rhf", "cc-pvtz", (0, 1));
    assert!(large.contains(&DupuisRysKing1976) && large.contains(&Dunning1989) && !large.contains(&Hehre1969));
}

/// Excited states and the response to light cite the linear response of a solvent where there is one.
#[test]
fn excited_states_in_a_solvent_cite_its_response() {
    let _alone = alone();
    let (states, light) = (Kind::ExcitedStates, Kind::OpticalRotation);
    for (route, target) in
        [("hf.exc.dense", states), ("hf.exc.direct", states), ("hf.dynamic.dense", light), ("hf.dynamic.direct", light)]
    {
        let of =
            |force: &[&str]| cited("hf", "sto-3g", (0, 1), WATER, Accuracy::Chemical, force, target).expect("a plan").0;
        assert!(of(&[route, "solvent.dense.kept"]).contains(&CammiMennucci1999), "{route}");
        assert!(!of(&[route]).contains(&CammiMennucci1999), "{route}");
    }
}
