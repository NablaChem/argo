//! Hartree-Fock behaviour pinned by tests.

use faer::Mat;

use super::jk_s8::jk_s8;
use super::linalg::{pair, sym_from_accumulator};
use super::routes::Route;
use crate::input::{Molecule, Reference};
use crate::planner::{Accuracy, Eri, Kind, Planner, Steering, Value};

/// J/K kernel against the definition J_ij = Σ (ij|kl) D_kl, K_ij = Σ (ik|jl) D_kl.
#[test]
fn jk_s8_matches_definition() {
    for n in [1, 2, 3, 7, 13] {
        let np = n * (n + 1) / 2;
        let eri: Vec<f64> = (0..np * (np + 1) / 2).map(|x| (0.37 * x as f64).sin()).collect();
        let g = |i: usize, j: usize, k: usize, l: usize| {
            let (a, b) = (pair(i.max(j), i.min(j)), pair(k.max(l), k.min(l)));
            eri[pair(a.max(b), a.min(b))]
        };
        let d = Mat::from_fn(n, n, |i, j| ((i + j) as f64 * 0.7).cos() + (i * j) as f64 * 0.01);
        let (mut jt, mut kt) = (vec![0.0; n * n], vec![0.0; n * n]);
        jk_s8(n, &eri, &d, &mut jt, &mut kt);
        let (j, k) = (sym_from_accumulator(&jt, n), sym_from_accumulator(&kt, n));
        for a in 0..n {
            for b in 0..n {
                let (mut jr, mut kr) = (0.0, 0.0);
                for c in 0..n {
                    for e in 0..n {
                        jr += g(a, b, c, e) * d[(c, e)];
                        kr += g(a, c, b, e) * d[(c, e)];
                    }
                }
                assert!((j[(a, b)] - jr).abs() < 1e-11 * (1.0 + (n * n) as f64), "J n={n}");
                assert!((k[(a, b)] - kr).abs() < 1e-11 * (1.0 + (n * n) as f64), "K n={n}");
            }
        }
    }
}

/// H2/STO-3G at R = 1.4 bohr, integrals from Szabo & Ostlund (1989), §3.5.2: E = -1.1167 Eh.
#[test]
fn h2_sto3g_through_the_planner() {
    let mol =
        Molecule::new(vec!["H".into(), "H".into()], vec![[0.0; 3], [0.0, 0.0, 1.4]], 0, 1, "sto-3g".into()).unwrap();
    let s = Mat::from_fn(2, 2, |i, j| if i == j { 1.0 } else { 0.6593 });
    let h = Mat::from_fn(2, 2, |i, j| if i == j { -1.1204 } else { -0.9584 });
    // Packed order (00|00) (10|00) (10|10) (11|00) (11|10) (11|11).
    let eri = vec![0.7746, 0.4441, 0.2970, 0.5697, 0.4441, 0.7746];
    let basis = crate::integrals::Basis::new(&mol, "sto-3g").unwrap();
    let given = vec![
        (Kind::Molecule, Value::Molecule(mol)),
        (Kind::Basis, Value::Basis(basis)),
        (Kind::Overlap, Value::Mat(s)),
        (Kind::Hcore, Value::Mat(h)),
        (Kind::Eri, Value::Eri(Eri::S8Packed(eri))),
    ];
    let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();

    let edges = super::edges();
    let steering = Steering { forbid: vec!["hf.guess.sad".into()], ..Steering::default() };
    let planner = Planner::new(&edges, Accuracy::Chemical, u64::MAX, &steering).unwrap();
    let plan = planner.solve(&shapes, &[Kind::Scf]).unwrap();
    assert_eq!(plan.ids(), ["hf.orth.canonical", "hf.guess.core", "hf.scf", "hf.jk.s8"]);

    let out = planner.execute(&plan, given).unwrap();
    let Value::Scf(r) = &out[0].1 else { panic!("not an SCF result") };
    assert!((r.energy - -1.1167).abs() < 2e-4, "E = {}", r.energy);
}

/// A triplet is solved by unrestricted HF unless restricted open-shell HF is asked for. In a
/// minimal basis the triplet of H₂ has a single determinant (σg and σu, both α), so both give its
/// energy, h_gg + h_uu + J_gu − K_gu + 1/R = −0.5317 Eh (Szabo & Ostlund, §3.5.2: R = 1.4 bohr).
#[test]
fn triplet_h2_in_a_minimal_basis_has_one_determinant() {
    for (method, reference) in [("hf", Reference::Unrestricted), ("rohf", Reference::RestrictedOpen)] {
        let mol = Molecule::new(vec!["H".into(), "H".into()], vec![[0.0; 3], [0.0, 0.0, 1.4]], 0, 3, "sto-3g".into())
            .unwrap()
            .with_method(method)
            .unwrap();
        let s = Mat::from_fn(2, 2, |i, j| if i == j { 1.0 } else { 0.6593 });
        let h = Mat::from_fn(2, 2, |i, j| if i == j { -1.1204 } else { -0.9584 });
        let eri = vec![0.7746, 0.4441, 0.2970, 0.5697, 0.4441, 0.7746];
        // (The basis only for the guess of atomic densities: open shells take no other.)
        let basis = crate::integrals::Basis::new(&mol, "sto-3g").unwrap();
        let given = vec![
            (Kind::Molecule, Value::Molecule(mol)),
            (Kind::Basis, Value::Basis(basis)),
            (Kind::Overlap, Value::Mat(s)),
            (Kind::Hcore, Value::Mat(h)),
            (Kind::Eri, Value::Eri(Eri::S8Packed(eri))),
        ];
        let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
        let edges = super::edges();
        let planner = Planner::new(&edges, Accuracy::Chemical, u64::MAX, &Steering::default()).unwrap();
        let plan = planner.solve(&shapes, &[Kind::Scf]).unwrap();
        let out = planner.execute(&plan, given).unwrap();
        let Value::Scf(r) = &out[0].1 else { panic!("not an SCF result") };
        assert_eq!((r.reference, r.nalpha, r.nbeta), (reference, 2, 0));
        let expected = -1.2528 - 0.4756 + 0.6636 - 0.1813 + 1.0 / 1.4;
        assert!((r.energy - expected).abs() < 3e-4, "{method}: E = {}, expected {expected}", r.energy);
        assert!((r.s2 - 2.0).abs() < 1e-10, "{method}: <S²> = {}", r.s2);
    }
}

const WATER_ATOMS: &str = "O 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n";

/// The input of water in cc-pVTZ.
fn water() -> String {
    crate::input::text_of("hf/cc-pvtz", "0 1", WATER_ATOMS)
}

/// Water and its cation as UHF and as ROHF.
fn every_reference(water: &str) -> [String; 3] {
    let cation = |method: &str| {
        water.replacen("\"hf\"", &format!("\"{method}\""), 1).replacen(
            "charge = 0\nmultiplicity = 1",
            "charge = 1\nmultiplicity = 2",
            1,
        )
    };
    [water.to_string(), cation("uhf"), cation("rohf")]
}

/// J/K from integrals computed on demand (no screening) equal J/K from stored integrals.
#[test]
fn direct_jk_matches_stored_integrals() {
    let request = crate::input::parse(&water()).unwrap();
    let basis = crate::integrals::Basis::new(&request.molecule, &request.basis).unwrap();
    let n = basis.nbf;
    let d = Mat::from_fn(n, n, |i, j| ((i + j) as f64 * 0.7).cos() * 0.3 + (i * j % 5) as f64 * 0.01);
    let (jd, kd) = super::jk_direct::jk_direct(&crate::integrals::Direct::new(&basis), &d, 0.0);
    let eri = crate::integrals::eri_s8(&basis);
    let (mut jt, mut kt) = (vec![0.0; n * n], vec![0.0; n * n]);
    jk_s8(n, &eri, &d, &mut jt, &mut kt);
    let (js, ks) = (sym_from_accumulator(&jt, n), sym_from_accumulator(&kt, n));
    for a in 0..n {
        for b in 0..n {
            assert!((jd[(a, b)] - js[(a, b)]).abs() < 1e-11, "J[{a},{b}]: {} vs {}", jd[(a, b)], js[(a, b)]);
            assert!((kd[(a, b)] - ks[(a, b)]).abs() < 1e-11, "K[{a},{b}]: {} vs {}", kd[(a, b)], ks[(a, b)]);
        }
    }
}

/// With ample memory the planner stores the integrals; when they do not fit it computes them on
/// demand. Both give the same energy. (Density fitting is forbidden: exact integrals are tested.)
#[test]
fn integrals_are_computed_on_demand_when_storing_them_does_not_fit() {
    let request = crate::input::parse(&water()).unwrap();
    let mut energies = Vec::new();
    for (memory, eri_edge, jk_edge) in
        [(u64::MAX, "ints.eri.s8.hgp", "hf.jk.s8"), (4_000_000, "ints.eri.direct", "hf.jk.direct")]
    {
        let forbid = &["ints.eri.df", "ints.eri.df.direct"];
        let (r, ids) = Route { forbid, memory, ..Route::at(Accuracy::Chemical) }.scf(&request);
        assert!(ids.contains(&eri_edge) && ids.contains(&jk_edge), "memory {memory}: {ids:?}");
        energies.push(r.energy);
    }
    let reference = crate::reference::load("hf").into_iter().find(|c| c.name == "water-cc-pvtz").unwrap();
    assert!((energies[0] - reference.value("energy", "pyscf")).abs() < 1e-8, "{energies:?}");
    assert!((energies[1] - energies[0]).abs() < 1e-9, "{energies:?}");
}

/// Kept (semi-direct) integral blocks give the same J/K as blocks computed on demand, whether all
/// or only part of them fit the memory budget.
#[test]
fn kept_integrals_give_the_same_jk_as_recomputed_ones() {
    let request = crate::input::parse(&water()).unwrap();
    let basis = crate::integrals::Basis::new(&request.molecule, &request.basis).unwrap();
    let n = basis.nbf;
    let d = Mat::from_fn(n, n, |i, j| ((i * 3 + j) as f64 * 0.3).sin() * 0.2);
    let direct = crate::integrals::Direct::new(&basis);
    let (j0, k0) = super::jk_direct::jk_direct(&direct, &d, 1e-12);
    for budget in [usize::MAX / 2, 2_000_000] {
        let kept = crate::integrals::Direct::with_cache(&basis, 1e-13, budget);
        assert!(kept.cached_values() > 0);
        assert!((budget == 2_000_000) == (kept.cached_fraction() < 1.0), "budget {budget}: {}", kept.cached_fraction());
        let (j1, k1) = super::jk_direct::jk_direct(&kept, &d, 1e-12);
        for a in 0..n {
            for b in 0..n {
                assert!((j1[(a, b)] - j0[(a, b)]).abs() < 1e-13 && (k1[(a, b)] - k0[(a, b)]).abs() < 1e-13);
            }
        }
    }
}

/// The planner starts from superposed atomic densities, which converge in fewer iterations than
/// the core guess, to the same energy (with exact integrals). Open shells start only from atomic
/// densities.
#[test]
fn atomic_density_guess_is_chosen_and_converges_faster_than_the_core_guess() {
    let [water, uhf, rohf] = every_reference(&water());
    atomic_density_guess_converges_faster(&water);
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    for cation in [uhf, rohf] {
        let request = crate::input::parse(&cation).unwrap();
        let shapes: Vec<_> = request.given().unwrap().iter().map(|(k, v)| (*k, v.shape())).collect();
        let plan = |force: &[&str]| {
            let steering = Steering { force: force.iter().map(|s| s.to_string()).collect(), ..Steering::default() };
            Planner::new(&edges, Accuracy::Chemical, u64::MAX, &steering).unwrap().solve(&shapes, &[Kind::Scf])
        };
        assert!(plan(&[]).unwrap().ids().contains(&"hf.guess.sad"), "{cation}");
        assert!(plan(&["hf.guess.core"]).is_err(), "{cation}");
    }
}

fn atomic_density_guess_converges_faster(water: &str) {
    let request = crate::input::parse(water).unwrap();
    let mut runs = Vec::new();
    for force in [&[][..], &["hf.guess.core"]] {
        let (r, ids) = Route { force, forbid: &["ints.eri.df"], ..Route::at(Accuracy::Chemical) }.scf(&request);
        let sad = ids.contains(&"hf.guess.sad");
        runs.push((sad, r.iterations, r.energy));
    }
    assert!(runs[0].0 && !runs[1].0, "{water}: {runs:?}");
    assert!(runs[0].1 < runs[1].1, "{water}: {runs:?}");
    assert!((runs[0].2 - runs[1].2).abs() < 1e-9, "{water}: {runs:?}");
}

/// Inner J/K estimates are traced back to the integral source that feeds the SCF.
#[test]
fn inner_estimates_name_the_outer_producer_of_their_inputs() {
    let request = crate::input::parse(&water()).unwrap();
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    let planner = Planner::new(&edges, Accuracy::Chemical, u64::MAX, &Steering::default()).unwrap();
    let given = request.given().unwrap();
    let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
    let (dot, plan) = crate::planner::graph::estimated(&planner, &shapes, &[Kind::Scf]);
    assert!(plan.is_ok());
    let line = |id: &str| dot.lines().find(|l| l.trim_start().starts_with(&format!("\"{id}\" ["))).unwrap();
    let s8 = line("hf.scf/hf.jk.s8");
    assert!(s8.contains("via ints.eri.direct: not applicable"), "{s8}");
    let direct = line("hf.scf/hf.jk.direct");
    assert!(direct.contains("via ints.eri.s8.hgp") && direct.contains("via ints.eri.direct"), "{direct}");
    assert!(!direct.contains("via ints.eri.direct: not applicable"), "{direct}");
    // Exactly one hf.scf variant is the chosen one.
    assert_eq!(line("hf.scf").matches("(chosen)").count(), 1);
}

/// The plan graph states how often the SCF repeats its inner J/K build, the count its estimate uses.
#[test]
fn plan_graph_shows_how_often_the_scf_repeats_its_inner_step() {
    let request = crate::input::parse(&water()).unwrap();
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    let planner = Planner::new(&edges, Accuracy::Chemical, u64::MAX, &Steering::default()).unwrap();
    let given = request.given().unwrap();
    let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
    let (dot, plan) = crate::planner::graph::estimated(&planner, &shapes, &[Kind::Scf]);
    let plan = plan.unwrap();
    let scf = plan.steps.iter().find(|s| s.id == "hf.scf").unwrap();
    let (_, _, n) = scf.sub[0];
    assert!(n > 1);
    assert!(dot.contains(&format!("inner sub-problem of hf.scf (cost per repetition, repeated {n}×)")), "{dot}");
}

/// Restricted HF matches PySCF and Psi4 in every case of tests/hf/: total, nuclear repulsion and
/// one-electron energies, HOMO and LUMO. Run at spectroscopic accuracy, so that the comparison
/// tests the method and not the convergence threshold.
#[test]
fn rhf_matches_the_reference_codes() {
    let cases = crate::reference::load("hf");
    let mut report = crate::reference::Report::new("hf", &cases);
    for case in &cases {
        let (r, _) = Route::at(Accuracy::Spectroscopic).scf(&case.request());
        report.compare(case, "energy", r.energy);
        report.compare(case, "nuclear_repulsion", r.enuc);
        report.compare(case, "one_electron_energy", r.e_one);
        report.compare(case, "homo", r.mo_energy[r.nocc - 1]);
        report.compare(case, "lumo", r.mo_energy[r.nocc]);
    }
    report.finish();
}

/// Density fitting is used for chemical accuracy where it is cheaper (water in cc-pVQZ) and gives
/// the energy to well within chemical accuracy; for spectroscopic accuracy fitted J/K are never
/// used. For every reference: the error is against the exact energy of the spectroscopic plan.
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
fn fitted_integrals_are_used_for_chemical_but_not_for_spectroscopic_accuracy() {
    for water in every_reference(&water().replace("cc-pvtz", "cc-pvqz")) {
        let request = crate::input::parse(&water).unwrap();
        let energy = |accuracy| {
            let (r, ids) = Route::at(accuracy).scf(&request);
            (ids.contains(&"hf.jk.df"), r.energy)
        };
        let (fitted, exact) = energy(Accuracy::Spectroscopic);
        assert!(!fitted, "{water}");
        let (fitted, e) = energy(Accuracy::Chemical);
        assert!(fitted, "{water}");
        assert!((e - exact).abs() < 1e-4, "{water}: fitting error {}", e - exact);
    }
}

/// Seminumerical exchange, forced, gives the exact energy to 2e-5 hartree per atom for every
/// reference; it is never used for spectroscopic accuracy nor for derivatives.
#[test]
fn seminumerical_exchange_gives_energies_of_chemical_accuracy_only() {
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    let steering = Steering { force: vec!["hf.jk.snk".into()], ..Steering::default() };
    for water in every_reference(&water().replace("cc-pvtz", "cc-pvdz")) {
        let request = crate::input::parse(&water).unwrap();
        let shapes: Vec<_> = request.given().unwrap().iter().map(|(k, v)| (*k, v.shape())).collect();
        let energy = |accuracy, steering: &Steering| {
            let planner = Planner::new(&edges, accuracy, u64::MAX, steering).unwrap();
            let plan = planner.solve(&shapes, &[Kind::Scf]).unwrap();
            let out = planner.execute(&plan, request.given().unwrap()).unwrap();
            let Value::Scf(r) = &out[0].1 else { panic!() };
            (r.energy, r.model)
        };
        let (exact, _) = energy(Accuracy::Spectroscopic, &Steering::default());
        let (e, model) = energy(Accuracy::Chemical, &steering);
        assert_eq!(model, crate::planner::Model::HF_SEMINUMERICAL);
        assert!((e - exact).abs() < 6e-5, "{water}: {}", e - exact);
        assert!(
            Planner::new(&edges, Accuracy::Spectroscopic, u64::MAX, &steering)
                .unwrap()
                .solve(&shapes, &[Kind::Scf])
                .is_err()
        );
        // Derivatives from these integrals are those of this energy, and refused where it is.
        for (derivative, id) in [(Kind::Gradient, "hf.grad.snk"), (Kind::Hessian, "hf.hess.snk")] {
            let plan =
                |accuracy| Planner::new(&edges, accuracy, u64::MAX, &steering).unwrap().solve(&shapes, &[derivative]);
            assert!(
                plan(Accuracy::Chemical).unwrap().ids().iter().any(|i| i.starts_with(id)),
                "{water}: {derivative:?}"
            );
            assert!(plan(Accuracy::Spectroscopic).is_err(), "{water}: {derivative:?}");
        }
    }
}

/// The pivoted Cholesky factor reproduces a positive semidefinite matrix of lower rank.
#[test]
fn pivoted_cholesky_reproduces_a_low_rank_density() {
    let (n, r) = (9, 4);
    let c = Mat::from_fn(n, r, |i, k| ((i * i * 5 + k * 3 + i * k) as f64 * 0.41).sin());
    let d = &c * c.transpose() * faer::Scale(2.0);
    let l = super::linalg::pivoted_cholesky(&d);
    assert_eq!(l.ncols(), r);
    let back = &l * l.transpose();
    for i in 0..n {
        for j in 0..n {
            assert!((back[(i, j)] - d[(i, j)]).abs() < 1e-12);
        }
    }
}

/// Refining a density-fitted SCF with exact J/K builds reaches the exact solution (spectroscopic
/// accuracy, PySCF reference) in a few exact builds.
#[test]
fn refined_fitted_scf_reaches_the_exact_energy_in_few_exact_builds() {
    let request = crate::input::parse(&water().replace("cc-pvtz", "cc-pvqz")).unwrap();
    for route in ["hf.scf.df_refined", "hf.scf.df_refined.grid"] {
        let (r, _) = Route { force: &[route], ..Route::at(Accuracy::Spectroscopic) }.scf(&request);
        let reference = crate::reference::load("hf").into_iter().find(|c| c.name == "water-cc-pvqz").unwrap();
        assert!((r.energy - reference.value("energy", "pyscf")).abs() < 1e-9, "{}", r.energy);
        assert!(r.iterations <= 4, "{} exact builds", r.iterations);
    }
}

/// Single-precision K (used only far from convergence) is within its stated tolerance of the
/// double-precision one; J is always double precision (equal up to the order of summation, which
/// varies with how the work is shared between cores).
#[test]
fn single_precision_exchange_is_within_its_tolerance() {
    let request = crate::input::parse(&water()).unwrap();
    let basis = crate::integrals::Basis::new(&request.molecule, &request.basis).unwrap();
    let aux = crate::integrals::Basis::new(&request.molecule, crate::integrals::JKFIT).unwrap();
    let t = crate::integrals::eri_df::build(&basis, &aux, 1e-12, 1.0, 0).unwrap();
    let d = super::guess_sad::sad(&request.molecule, &basis).unwrap();
    let (j64, k64) = super::jk_df::jk_df(&t, &d, false).unwrap();
    let (j32, k32) = super::jk_df::jk_df(&t, &d, true).unwrap();
    let n = basis.nbf;
    let (mut dj, mut dk) = (0.0f64, 0.0f64);
    for a in 0..n {
        for b in 0..n {
            dj = dj.max((j64[(a, b)] - j32[(a, b)]).abs());
            dk = dk.max((k64[(a, b)] - k32[(a, b)]).abs());
        }
    }
    assert!(dj < 1e-12, "J error {dj}");
    assert!(dk > 0.0 && dk < 0.1 * super::jk_df::SINGLE_TOLERANCE, "K error {dk}");
}

/// Fitted integrals partly or wholly on disk (written in several stages) give the J and K of
/// those held in memory, on one core and on several.
#[test]
fn fitted_jk_from_rows_on_disk_equals_jk_from_memory() {
    let request = crate::input::parse(&water()).unwrap();
    let basis = crate::integrals::Basis::new(&request.molecule, &request.basis).unwrap();
    let aux = crate::integrals::Basis::new(&request.molecule, crate::integrals::JKFIT).unwrap();
    let d = super::guess_sad::sad(&request.molecule, &basis).unwrap();
    let build = |share, stage| crate::integrals::eri_df::build(&basis, &aux, 1e-12, share, stage).unwrap();
    let t = build(1.0, 0);
    assert!(t.disk.is_none());
    let (j0, k0) = super::jk_df::jk_df(&t, &d, false).unwrap();
    for cores in [1, 3] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(cores).build().unwrap();
        for share in [0.5, 0.0] {
            let (t, (j, k)) = pool.install(|| {
                let t = build(share, 4096);
                let jk = super::jk_df::jk_df(&t, &d, false).unwrap();
                (t, jk)
            });
            assert_eq!(t.mem_rows, (share * t.naux as f64).round() as usize);
            assert_eq!(t.disk.as_ref().unwrap().len(), (t.naux - t.mem_rows) * t.pairs.len());
            let diff = |a: &faer::Mat<f64>, b: &faer::Mat<f64>| (a - b).norm_max();
            assert!(diff(&j, &j0) < 1e-11 && diff(&k, &k0) < 1e-11, "share {share}, {cores} cores");
        }
    }
}

/// Fitted responses from kept occupied blocks (as the stability analysis and the second-order
/// steps use them) equal those made in the pass, also with rows on disk and on several cores: of
/// the two channels of an open shell, of different orbitals and occupied counts, and of the one of
/// a closed shell.
#[test]
fn fitted_responses_from_kept_blocks_equal_those_made_in_the_pass() {
    let request = crate::input::parse(&water()).unwrap();
    let basis = crate::integrals::Basis::new(&request.molecule, &request.basis).unwrap();
    let aux = crate::integrals::Basis::new(&request.molecule, crate::integrals::JKFIT).unwrap();
    let n = basis.nbf;
    let ca = faer::Mat::from_fn(n, n, |i, j| ((i * 7 + j * 3) % 11) as f64 / 11.0 - 0.5);
    let cb = faer::Mat::from_fn(n, n, |i, j| ((i * 5 + j * 2) % 13) as f64 / 13.0 - 0.5);
    let cs = [(&ca, 5), (&cb, 4)];
    let us: Vec<Vec<faer::Mat<f64>>> = (0..3)
        .map(|k| {
            cs.iter().map(|c| faer::Mat::from_fn(n, c.1, |p, i| ((p + 3 * i + k) % 7) as f64 / 7.0 - 0.4)).collect()
        })
        .collect();
    let empty_rows = |us: &[Vec<faer::Mat<f64>>]| -> Vec<Vec<faer::Mat<f64>>> {
        let clear =
            |u: &faer::Mat<f64>| faer::Mat::from_fn(n, u.ncols(), |p, i| if p < u.ncols() { 0.0 } else { u[(p, i)] });
        us.iter().map(|u| u.iter().map(clear).collect()).collect()
    };
    let close = |a: &[Vec<faer::Mat<f64>>], b: &[Vec<faer::Mat<f64>>], tolerance: f64| {
        a.iter().zip(b).all(|(a, b)| {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).norm_max() < tolerance * b.norm_max())
        })
    };
    use super::jk_df::{mo_tensor, occupied_blocks, response_df, response_mo};
    let whole = crate::integrals::eri_df::build(&basis, &aux, 1e-12, 1.0, 0).unwrap();
    for channels in [2, 1] {
        let cs = &cs[..channels];
        let us: Vec<_> = us.iter().map(|u| u[..channels].to_vec()).collect();
        let reference = response_df(&whole, cs, None, &us, 1.0, false).unwrap();
        for (cores, share) in [(1, 1.0), (3, 1.0), (3, 0.5)] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(cores).build().unwrap();
            let kept = pool.install(|| {
                let t = crate::integrals::eri_df::build(&basis, &aux, 1e-12, share, 4096).unwrap();
                let blocks = occupied_blocks(&t, cs).unwrap();
                response_df(&t, cs, Some(&blocks), &us, 1.0, false).unwrap()
            });
            assert!(close(&kept, &reference, 1e-10), "{channels} channels, {cores} cores, share {share}");
        }
        // In single precision, to its rounding.
        let blocks = occupied_blocks(&whole, cs).unwrap();
        for blocks in [None, Some(&blocks[..])] {
            let single = response_df(&whole, cs, blocks, &us, 1.0, true).unwrap();
            assert!(close(&single, &reference, 1e-5), "{channels} channels, single precision");
        }
        // From the integrals in the orbitals' basis, for U on the empty rows only (rotations of one
        // channel per set), on the empty rows (the others are not made), also on several cores.
        let us = empty_rows(&us);
        let reference = empty_rows(&response_df(&whole, cs, None, &us, 1.0, false).unwrap());
        for cores in [1, 3] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(cores).build().unwrap();
            let mo = pool.install(|| response_mo(&mo_tensor(&whole, cs).unwrap(), &us, 1.0));
            assert!(close(&empty_rows(&mo), &reference, 1e-5), "{channels} channels, {cores} cores: orbitals' basis");
        }
    }
}

/// Fitted J and K with the three-index integrals computed again (all columns of the density's
/// factor in one pass, and one per pass) equal those from the stored tensor.
#[test]
fn fitted_jk_computed_again_equals_jk_from_the_tensor() {
    let request = crate::input::parse(&water()).unwrap();
    let basis = crate::integrals::Basis::new(&request.molecule, &request.basis).unwrap();
    let aux = crate::integrals::Basis::new(&request.molecule, crate::integrals::JKFIT).unwrap();
    let d = super::guess_sad::sad(&request.molecule, &basis).unwrap();
    let t = crate::integrals::eri_df::build(&basis, &aux, 1e-12, 1.0, 0).unwrap();
    let (j0, k0) = super::jk_df::jk_df(&t, &d, false).unwrap();
    let direct = crate::integrals::DfDirect::new(&basis, &aux, 1e-12);
    let one_column = (aux.nbf * basis.nbf * 8 * 2) as u64;
    for (memory, cores) in [(u64::MAX, 1), (one_column, 1), (one_column, 3)] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(cores).build().unwrap();
        let (j, k) = pool.install(|| super::jk_df_direct::jk_df_direct(&direct, &d, memory));
        let diff = |a: &faer::Mat<f64>, b: &faer::Mat<f64>| (a - b).norm_max();
        assert!(
            diff(&j, &j0) < 1e-11 && diff(&k, &k0) < 1e-11,
            "memory {memory}, {cores} cores: {} {}",
            diff(&j, &j0),
            diff(&k, &k0)
        );
    }
}

/// The first density of an SCF has the rank its guess tells the planner, which sizes the fitted builds'
/// memory (issue #27).
#[test]
fn guess_densities_have_the_planned_rank() {
    use crate::planner::{Accuracy, Kind, Planner, Shape, Steering};
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    let cases = [
        ("water", "def2-svp", "0 1", "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692"),
        ("HCl", "cc-pvdz", "0 1", "Cl 0 0 0\nH 0 0 1.275"),
        ("KH", "def2-svp", "0 1", "K 0 0 0\nH 0 0 2.24"),
        ("ScH", "def2-svp", "0 1", "Sc 0 0 0\nH 0 0 1.78"),
        ("ZnBr2", "def2-svp", "0 1", "Zn 0 0 0\nBr 0 0 2.2\nBr 0 0 -2.2"),
        ("CH3", "cc-pvdz", "0 2", "C 0 0 0\nH 1.079 0 0\nH -0.5395 0.9344 0\nH -0.5395 -0.9344 0"),
    ];
    for (name, basis, state, atoms) in cases {
        let method = if state == "0 1" { "rhf" } else { "uhf" };
        let request = crate::input::request_of(&format!("{method}/{basis}"), state, atoms);
        for edge in edges.iter().filter(|e| e.output() == Kind::Density) {
            let steering = Steering { force: vec![edge.id().into()], ..Steering::default() };
            let planner = Planner::new(&edges, Accuracy::Chemical, 8 << 30, &steering).unwrap().with_cores(1);
            let given = request.given().unwrap();
            let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
            let Ok(plan) = planner.solve(&shapes, &[Kind::Density]) else {
                assert!(edge.id() == "hf.guess.core" && method == "uhf", "{name} {}: no plan", edge.id());
                continue;
            };
            let step = plan.steps.iter().find(|s| s.kind == Kind::Density).unwrap();
            let Shape::Density { rank: planned, .. } = step.shape else { panic!() };
            let d = &planner.execute(&plan, given).unwrap()[0].1;
            let rank = super::linalg::pivoted_cholesky(d.mat()).ncols();
            assert_eq!(planned, rank, "{name} {}", edge.id());
        }
    }
}

/// For an extended molecule (a chain of 24 hydrogen molecules, cc-pVDZ) fitted K multiplies only
/// a band of each auxiliary function's matrix, with the same K as over the whole matrix.
#[test]
fn fitted_exchange_over_a_band_equals_the_full_product() {
    let mut atoms = String::new();
    for i in 0..48 {
        atoms += &format!("H {:.2} 0.0 0.0\n", i as f64 * 1.1 + (i % 2) as f64 * 0.3);
    }
    let request = crate::input::request_of("hf/cc-pvdz", "0 1", &atoms);
    let basis = crate::integrals::Basis::new(&request.molecule, &request.basis).unwrap();
    let aux = crate::integrals::Basis::new(&request.molecule, crate::integrals::JKFIT).unwrap();
    let mut t = crate::integrals::eri_df::build(&basis, &aux, 1e-11, 1.0, 0).unwrap();
    assert!(t.blocks.len() > 1, "no band");
    let d = super::guess_sad::sad(&request.molecule, &basis).unwrap();
    let (_, k_band) = super::jk_df::jk_df(&t, &d, false).unwrap();
    let n = basis.nbf;
    t.order = (0..n as u32).collect();
    t.slots = t.pairs.iter().map(|&(mu, nu)| (mu + n as u32 * nu, nu + n as u32 * mu)).collect();
    t.blocks = vec![(0, n, 0, n)];
    let (_, k_full) = super::jk_df::jk_df(&t, &d, false).unwrap();
    assert!(super::linalg::max_abs(&(&k_band - &k_full)) < 1e-12);
}

/// The atomic SCF of the SAD guess over s and p shells only gives the density of the SCF over
/// all shells (oxygen, cc-pVTZ: polarization functions stay empty in a spherical atom).
#[test]
fn atomic_density_needs_only_the_occupied_angular_momenta() {
    let sp = super::guess_sad::atomic_density_up_to("O", "cc-pvtz", 1, true).unwrap();
    let all = super::guess_sad::atomic_density_up_to("O", "cc-pvtz", 3, true).unwrap();
    assert!(super::linalg::max_abs(&(&sp - &all)) < 1e-6);
}

/// K of an antisymmetric matrix, K_μν = Σ (μλ|νσ) D_λσ, by every J/K build but that from kept fitted integrals:
/// exactly from exact integrals, else within the error of the approximation.
#[test]
fn every_jk_build_takes_antisymmetric_matrices() {
    use crate::integrals::{Basis, Direct, eri_s8};
    use crate::planner::Antisymmetric;
    let request = crate::input::request_of("hf/cc-pvdz", "0 1", "O 0 0 0.12\nH 0 0.76 -0.47\nH 0.1 -0.75 -0.46\n");
    let (mol, basis) = (&request.molecule, Basis::new(&request.molecule, "cc-pvdz").unwrap());
    let n = basis.nbf;
    let eri = eri_s8(&basis);
    let g = |i: usize, j: usize, k: usize, l: usize| {
        let (a, b) = (pair(i.max(j), i.min(j)), pair(k.max(l), k.min(l)));
        eri[pair(a.max(b), a.min(b))]
    };
    let factor = |seed: usize| Mat::from_fn(n, 3, |i, k| ((i * (k + seed) + seed) as f64).sin() * 0.3);
    let given = || Value::Antisymmetric(Antisymmetric { u: factor(2), w: factor(5) });
    let Value::Antisymmetric(a) = given() else { unreachable!() };
    let d = a.matrix();
    let want = Mat::from_fn(n, n, |m, v| (0..n * n).map(|x| g(m, x / n, v, x % n) * d[(x / n, x % n)]).sum::<f64>());
    let edges = crate::edges(crate::input::Theory::HartreeFock);
    let mut seen = 0;
    for edge in edges.iter().filter(|e| e.output() == Kind::Jk && e.id() != "hf.jk.df") {
        // The integrals this build takes.
        let steering = Steering { force: vec![edge.id().to_string()], forbid: vec![] };
        let planner = Planner::new(&edges, Accuracy::Chemical, u64::MAX, &steering).unwrap();
        let mut values = vec![
            (Kind::Molecule, Value::Molecule(mol.clone())),
            (Kind::Basis, Value::Basis(basis.clone())),
            (Kind::AuxBasis, Value::Basis(Basis::new(mol, crate::integrals::JKFIT).unwrap())),
        ];
        values.push((Kind::Density, given()));
        let shapes: Vec<_> = values.iter().map(|(k, v)| (*k, v.shape())).collect();
        let plan = planner.solve(&shapes, &[Kind::Jk]).unwrap_or_else(|e| panic!("{}: {e}", edge.id()));
        let Value::Jk { j, k } = planner.execute(&plan, values).unwrap().remove(0).1 else { panic!("no J and K") };
        let exact = ["hf.jk.s8", "hf.jk.direct"].contains(&edge.id());
        let error = (&k - &want).norm_max();
        assert!(error < if exact { 1e-8 } else { 2e-3 }, "{}: {error:e} of {}", edge.id(), want.norm_max());
        assert_eq!(j.norm_max(), 0.0, "{}", edge.id());
        seen += 1;
    }
    assert!(seen >= 4);
    // Several at once, of both symmetries.
    let s = &factor(2) * factor(2).transpose();
    use super::jk_direct::{Symmetry, jk_direct_mixed};
    let direct = Direct::new(&basis);
    let got = jk_direct_mixed(&direct, &[(&d, Symmetry::Odd), (&s, Symmetry::Even), (&d, Symmetry::Odd)], 1e-14);
    let (j, k) = super::exact_jk(&basis, &s);
    assert!((&got[0].1 - &want).norm_max() < 1e-10 && (&got[2].1 - &want).norm_max() < 1e-10);
    assert!((&got[1].0 - &j).norm_max() < 1e-10 && (&got[1].1 - &k).norm_max() < 1e-10);
}
