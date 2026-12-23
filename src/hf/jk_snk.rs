//! `hf.jk.snk`: J from density fitting, K with one electron integrated on a grid (seminumerical
//! exchange: Neese, Wennmohs, Hansen, Becker, Chem. Phys. 356, 98 (2009); Laqua, Thompson,
//! Kussmann, Ochsenfeld, JCTC 16, 1456 (2020)):
//!
//! K_μν = Σ_g w_g φ_μ(r_g) Σ_λ A_νλ(r_g) F_λg, F_λg = Σ_σ D_λσ φ_σ(r_g),
//!
//! with the potential integrals A (`integrals/potential.rs`) and φ corrected for the grid's
//! overlap error (`integrals/eri_grid.rs`). Both parts are linear in the density and take any
//! symmetric matrix, so the SCF builds them from density changes.
//!
//! The grid's error is a few 10⁻⁶ hartree per atom at chemical accuracy, and J carries the error of
//! the fit: not for spectroscopic.

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatMut, MatRef, Par, Scale};

use crate::integrals::eri_grid::{DfGrid, ExchangeGrid, Fitted, Values, near, weighted};
use crate::integrals::potential::{Lanes, NOWHERE, Work, from_primitives, lanes, primitives, to_primitives};
use crate::integrals::{EriWork, SECONDS_PER_FLOP, SECONDS_PER_WORK3};
use crate::planner::{Accuracy, Edge, Eri, EriLayout, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

/// Tolerance from which on the coarse grid is used.
pub const COARSE_TOLERANCE: f64 = 0.5;

/// Contributions of a shell pair to K on a batch bounded by this are left out. Measured (penicillin
/// V, def2-SVP): 1e-5 costs 5e-6 hartree per atom, 1e-6 2e-7.
pub fn threshold(accuracy: Accuracy) -> f64 {
    if accuracy == Accuracy::Screening { 1e-5 } else { 1e-6 }
}

/// Seconds of the potential integrals, per unit of the molecule's pair work, atom within reach and
/// (points per atom)^[`POINTS_POWER`]. This and the constants below: single builds with converged
/// densities on 1 and 6 threads (`snk_builds`; benzene to icosane, double and triple zeta; Ryzen 5
/// 3600), nearly all within 25%.
const SECONDS_PER_POINT_WORK: f64 = 4.4e-9;

/// More points per atom make smaller batches, for which more pairs are left out.
const POINTS_POWER: f64 = 0.82;

/// Seconds per three-index integral kept in memory and build of J.
const SECONDS_PER_KEPT: f64 = 2.4e-9;

/// A pass over the three-index integrals relative to `SECONDS_PER_WORK3`.
const PASS: f64 = 0.76;

/// Share of every further core a build puts to use, and where kept integrals are read from memory.
const EFFICIENCY: f64 = 0.88;
const EFFICIENCY_KEPT: f64 = 0.6;

pub struct JkSnk;

impl Edge for JkSnk {
    fn id(&self) -> &'static str {
        "hf.jk.snk"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Eri, Kind::Density]
    }

    fn output(&self) -> Kind {
        Kind::Jk
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [Shape::Eri(eri), Shape::Density { nbf, scf_iterations, .. }] = inputs else { return None };
        if eri.layout != EriLayout::DfGrid || ctx.accuracy() == Accuracy::Spectroscopic {
            return None;
        }
        let (n, na) = (*nbf as f64, eri.aux as f64);
        // A few builds of an SCF are on the fine grid, the others on the coarse one.
        let [coarse, fine] = eri.points.map(|p| exchange_time(p as f64, n, eri.natm as f64, eri.screened_pair_work));
        let k = coarse + (fine - coarse) * (eri.fine_builds as f64 / *scf_iterations as f64).min(1.0);
        let kept = (eri.values as f64 - na * na - 2.0 * n * n).max(0.0);
        let j = 2.0 * PASS * SECONDS_PER_WORK3 * eri.screened_pair_work * eri.aux_work * (1.0 - eri.cached_fraction)
            + SECONDS_PER_FLOP * 2.0 * na * na;
        let cores = ctx.cores();
        let cost = Estimate {
            time_s: crate::par::wall_time(j + k, cores, EFFICIENCY)
                + crate::par::wall_time(SECONDS_PER_KEPT * kept, cores, EFFICIENCY_KEPT),
            memory_bytes: ((cores as f64 + 4.0) * n * n * 8.0) as u64,
            disk_bytes: 0,
        };
        Some((cost, Shape::Jk { nbf: *nbf }))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [Value::Eri(Eri::DfGrid(t)), d] = inputs else { unreachable!() };
        Ok(Value::Jk { j: coulomb(t, d.mat()), k: build(&t.k, d.mat(), ctx, threshold(ctx.accuracy())) })
    }
}

/// Seconds on one core of K on `points` grid points, for `n` functions on `natm` atoms with shell pairs
/// of `pair_work`, and of its correction.
pub fn exchange_time(points: f64, n: f64, natm: f64, pair_work: f64) -> f64 {
    let local = n * near(natm) / natm;
    SECONDS_PER_POINT_WORK * pair_work * near(natm) * (points / natm).powf(POINTS_POWER)
        + SECONDS_PER_FLOP * 4.0 * (points * local * local + n * n * n)
}

/// K of a density or of a change of it, on the grid and with the threshold of the SCF's step; `full` is
/// that of a whole density.
pub fn build(t: &ExchangeGrid, d: &Mat<f64>, ctx: &RunCtx, full: f64) -> Mat<f64> {
    let grid = t.grid(ctx.tolerance() >= COARSE_TOLERANCE);
    exchange(t, grid, d, full * share(d))
}

/// The part of the screening threshold of a whole density that builds for `d`, a change of it, use:
/// its size, without a lower limit. What is left out then vanishes with the change. With a limit (a
/// hundredth of the SCF's threshold) the Fock matrix depended on the way to the density, by an error
/// that nearly dependent functions enlarge in the commutator, and DIIS stalled there (issue #22).
fn share(d: &Mat<f64>) -> f64 {
    super::linalg::max_abs(d).min(1.0)
}

/// J of a symmetric density: d_P = Σ (P|μν) D_μν, J_μν = Σ_P (μν|P) (V⁻¹ d)_P, over the
/// significant shell pairs.
pub fn coulomb(t: &DfGrid, d: &Mat<f64>) -> Mat<f64> {
    let df = &t.df;
    let infos = df.orbital.pairs();
    // Every pair's functions one after the other, D doubled for pairs of different shells.
    let mut start = vec![0; infos.len() + 1];
    let mut dp = Vec::new();
    for (ib, p) in infos.iter().enumerate() {
        let f = if p.a == p.b { 1.0 } else { 2.0 };
        for i in 0..p.nfa {
            dp.extend((0..p.nfb).map(|j| f * d[(p.start_a + i, p.start_b + j)]));
        }
        start[ib + 1] = dp.len();
    }
    let nshell = df.ap.len();
    let parts = crate::par::map(nshell, |p| {
        let (mut w, mut block, mut out) = (EriWork::default(), Vec::new(), Vec::new());
        let ints = t.three_index(p, &mut w, &mut block, &mut out);
        let fp = df.nf(p);
        let mut dv = vec![0.0; fp];
        let mut at = 0;
        for ib in df.kept(p) {
            for &x in &dp[start[ib]..start[ib + 1]] {
                for (s, v) in dv.iter_mut().zip(&ints[at..at + fp]) {
                    *s = x.mul_add(*v, *s);
                }
                at += fp;
            }
        }
        dv
    });
    let dv = parts.concat();
    let mut c = Mat::from_fn(df.naux, 1, |p, _| dv[p]);
    df.solve_metric(c.as_mut());
    let (jp, ..) = crate::par::accumulate(
        nshell,
        || (vec![0.0; dp.len()], EriWork::default(), Vec::new(), Vec::new()),
        |(jp, w, block, out), p| {
            let ints = t.three_index(p, w, block, out);
            let c = &c.col_as_slice(0)[df.astart[p]..][..df.nf(p)];
            let mut at = 0;
            for ib in df.kept(p) {
                for j in &mut jp[start[ib]..start[ib + 1]] {
                    *j += c.iter().zip(&ints[at..]).map(|(c, v)| c * v).sum::<f64>();
                    at += c.len();
                }
            }
        },
        |a, b| crate::par::add_into(&mut a.0, &b.0),
    );
    let mut j = Mat::zeros(d.nrows(), d.nrows());
    for (ib, p) in infos.iter().enumerate() {
        for i in 0..p.nfa {
            for k in 0..p.nfb {
                let v = jp[start[ib] + i * p.nfb + k];
                j[(p.start_a + i, p.start_b + k)] = v;
                j[(p.start_b + k, p.start_a + i)] = v;
            }
        }
    }
    j
}

/// Per core: scratch space of a batch.
#[derive(Default)]
struct Local {
    v: Values,
    xw: Vec<f64>,
    /// F and G of the shells that take part, each shell's functions together, point by point
    /// within a function.
    f: Vec<f64>,
    g: Vec<f64>,
    d: Vec<f64>,
    /// The same over the shells' Cartesian primitives.
    fp: Vec<Lanes>,
    gp: Vec<Lanes>,
    pot: Work,
    k: Vec<f64>,
}

/// K of a symmetric density on `grid`; shell pairs bounded by `threshold` on a batch are left out.
pub fn exchange(t: &ExchangeGrid, grid: &Fitted, d: &Mat<f64>, threshold: f64) -> Mat<f64> {
    let basis = &t.basis;
    let (n, ns) = (basis.nbf, basis.shells.len());
    let par = faer::get_global_parallelism();
    let mut dq = Mat::<f64>::zeros(n, n);
    matmul(dq.as_mut(), Accum::Replace, d, &grid.q, 1.0, par);
    // Largest element per shell pair of D Q.
    let dmax = Mat::from_fn(ns, ns, |a, b| {
        let (a, b) = (&basis.shells[a], &basis.shells[b]);
        let mut m = 0.0f64;
        for j in b.start..b.start + b.nfunc() {
            for i in a.start..a.start + a.nfunc() {
                m = m.max(dq[(i, j)].abs());
            }
        }
        m
    });
    let (k, _) = crate::par::accumulate(
        grid.grid.batches.len(),
        || (Mat::<f64>::zeros(n, n), Local::default()),
        |(k, w), i| batch(t, &grid.grid.batches[i], &dq, &dmax, threshold, w, k),
        |a, b| a.0 += &b.0,
    );
    let mut out = Mat::<f64>::zeros(n, n);
    matmul(out.as_mut(), Accum::Replace, &grid.q, &k, 1.0, par);
    (&out + out.transpose()) * Scale(0.5)
}

/// Adds the batch's share of K before the correction and symmetrization.
fn batch(
    t: &ExchangeGrid,
    b: &crate::grid::Batch,
    dq: &Mat<f64>,
    dmax: &Mat<f64>,
    threshold: f64,
    w: &mut Local,
    k: &mut Mat<f64>,
) {
    let basis = &t.basis;
    let (m, ns) = (b.len(), basis.shells.len());
    w.v.fill(basis, &t.extents, b);
    let nmu = w.v.functions.len();
    if nmu == 0 {
        return;
    }
    weighted(&w.v.x, &b.w, &mut w.xw);
    // Any error e of G at every point changes K by at most e · reach.
    let reach = w.xw.chunks_exact(m).map(|x| x.iter().map(|v| v.abs()).sum::<f64>()).fold(0.0, f64::max);
    // Largest value of each shell on the batch, for the bound of F.
    let mut at = 0;
    let xmax: Vec<f64> =
        w.v.shells
            .iter()
            .map(|&s| {
                let len = basis.shells[s].nfunc() * m;
                let x = w.v.x[at..at + len].iter().fold(0.0f64, |a, v| a.max(v.abs()));
                at += len;
                x
            })
            .collect();
    // Shells λ whose F may matter with their strongest partner.
    let mut place = vec![NOWHERE; ns];
    let (mut lambdas, mut nl) = (Vec::new(), 0);
    for l in 0..ns {
        let Some(&(top, ..)) = t.partners[l].first() else { continue };
        let f: f64 = w.v.shells.iter().zip(&xmax).map(|(&s, x)| dmax[(l, s)] * x).sum();
        if f * top * reach > threshold {
            place[l] = nl;
            lambdas.push(l);
            nl += basis.shells[l].nfunc();
        }
    }
    if nl == 0 {
        return;
    }
    // F = X (D Q)ᵀ over those λ.
    w.d.clear();
    for &l in &lambdas {
        let s = &basis.shells[l];
        for i in s.start..s.start + s.nfunc() {
            w.d.extend(w.v.functions.iter().map(|&j| dq[(i, j)]));
        }
    }
    w.f.resize(m * nl, 0.0);
    matmul(
        MatMut::from_column_major_slice_mut(&mut w.f[..m * nl], m, nl),
        Accum::Replace,
        MatRef::from_column_major_slice(&w.v.x, m, nmu),
        MatRef::from_column_major_slice(&w.d, nmu, nl),
        1.0,
        Par::Seq,
    );
    let mut fmax = vec![0.0; ns];
    for &l in &lambdas {
        let len = basis.shells[l].nfunc() * m;
        fmax[l] = w.f[place[l] * m..][..len].iter().fold(0.0f64, |a, v| a.max(v.abs()));
    }
    // Over primitives, in groups of points.
    let groups = m / crate::grid::GROUP;
    let mut fplace = vec![NOWHERE; ns];
    w.fp.clear();
    for &l in &lambdas {
        let shell = &basis.shells[l];
        fplace[l] = w.fp.len();
        w.fp.resize(w.fp.len() + primitives(shell) * groups, [0.0; crate::grid::GROUP]);
        to_primitives(shell, lanes(&w.f[place[l] * m..][..shell.nfunc() * m]), groups, &mut w.fp[fplace[l]..]);
    }
    let x = [lanes(&b.x[0]), lanes(&b.x[1]), lanes(&b.x[2])];
    // G_ν = Σ_λ A_νλ F_λ. A pair is met from both its shells; it is worked on, in both
    // directions, when met from the first shell (by index) for which it matters.
    let mut slot = vec![NOWHERE; ns];
    let mut touched: Vec<usize> = Vec::new();
    w.gp.clear();
    for &l in &lambdas {
        let need = threshold / (reach * fmax[l]);
        for &(bound, o, pair) in &t.partners[l] {
            if bound <= need {
                break;
            }
            let (o, pair) = (o as usize, &t.pairs[pair as usize]);
            let at = pair.bound_at(b);
            if at <= need || (o < l && at * fmax[o] * reach > threshold) {
                continue;
            }
            for s in [l, o] {
                if slot[s] == NOWHERE {
                    slot[s] = w.gp.len();
                    touched.push(s);
                    w.gp.resize(w.gp.len() + primitives(&basis.shells[s]) * groups, [0.0; crate::grid::GROUP]);
                }
            }
            let cutoff = 0.1 * threshold / (reach * fmax[l].max(fmax[o]));
            let (from, to) = ([fplace[pair.a], fplace[pair.b]], [slot[pair.a], slot[pair.b]]);
            pair.apply(x, &w.fp, from, &mut w.gp, to, cutoff, &mut w.pot);
        }
    }
    let ng: usize = touched.iter().map(|&s| basis.shells[s].nfunc()).sum();
    if ng == 0 {
        return;
    }
    w.g.clear();
    w.g.resize(ng * m, 0.0);
    let (g, _) = w.g.as_chunks_mut();
    let mut at = 0;
    for &s in &touched {
        let shell = &basis.shells[s];
        from_primitives(shell, &w.gp[slot[s]..], groups, &mut g[at..]);
        at += shell.nfunc() * groups;
    }
    // K_μν += Σ_g w φ_μ G_ν.
    w.k.resize(nmu * ng, 0.0);
    matmul(
        MatMut::from_column_major_slice_mut(&mut w.k[..nmu * ng], nmu, ng),
        Accum::Replace,
        MatRef::from_column_major_slice(&w.xw, m, nmu).transpose(),
        MatRef::from_column_major_slice(&w.g, m, ng),
        1.0,
        Par::Seq,
    );
    let mut column = 0;
    for &s in &touched {
        let s = &basis.shells[s];
        for nu in s.start..s.start + s.nfunc() {
            let out = k.col_as_slice_mut(nu);
            for (&mu, v) in w.v.functions.iter().zip(&w.k[column * nmu..][..nmu]) {
                out[mu] += v;
            }
            column += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::Spec;
    use crate::integrals::eri_grid::{specs, value_cutoff};
    use crate::integrals::{Basis, DfDirect, JKFIT};

    const WATER: &str = "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n";

    /// Molecule, basis, atomic guess density and exact K of it.
    fn case(xyz: &str, basis: &str) -> (crate::input::Molecule, Basis, Mat<f64>, Mat<f64>) {
        let mol = crate::input::parse(&format!("hf/{basis}\n- energy\n0 1\n{xyz}")).unwrap().molecule;
        let basis = Basis::new(&mol, basis).unwrap();
        // The atoms' superposition is no determinant; made symmetric and dense by S.
        let d = super::super::guess_sad::sad(&mol, &basis).unwrap();
        let s = crate::integrals::overlap(&basis);
        let d = (&d * &s * &d) * Scale(0.5);
        let direct = crate::integrals::Direct::new(&basis);
        let (_, k) = super::super::jk_direct::jk_direct(&direct, &d, 1e-13);
        (mol, basis, d, k)
    }

    fn on_grids(mol: &crate::input::Molecule, basis: &Basis, specs: &[Spec], cutoff: f64) -> ExchangeGrid {
        ExchangeGrid::on(mol, basis, specs, cutoff).unwrap()
    }

    /// Error of the exchange energy ¼ tr(D K).
    fn error(k: &Mat<f64>, exact: &Mat<f64>, d: &Mat<f64>) -> f64 {
        0.25 * super::super::linalg::dot(&(k - exact), d)
    }

    /// A grid too coarse for the functions is an error, not a wrong energy.
    #[test]
    fn grid_that_misses_the_overlap_is_refused() {
        // Parallel loops run inside a pool, as those of a plan do.
        let e = rayon::ThreadPoolBuilder::new().build().unwrap().install(|| {
            let (mol, basis, ..) = case(WATER, "sto-3g");
            let spec = Spec { radial: 1, angular: [14; 5] };
            ExchangeGrid::on(&mol, &basis, &[spec], 1e-10).err().expect("refused")
        });
        assert!(e.contains("does not fit this basis set"), "{e}");
    }

    /// Nearly dependent functions enlarge the coarse grid's overlap error: it gets more directions
    /// until it fits, and stays coarser than the fine one (issue #19).
    #[test]
    fn coarse_grid_is_refined_until_it_fits_the_basis() {
        for (name, basis) in [
            ("benzene", "def2-tzvpp"),
            ("naphthalene", "def2-tzvpp"),
            ("naphthalene", "def2-tzvp"),
            ("benzene", "aug-cc-pvdz"),
        ] {
            let text = std::fs::read_to_string(format!("tests/perf/acenes/{name}-cc-pvtz-energy/argo.inp")).unwrap();
            let mol = crate::input::parse(&text.replacen("cc-pvtz", basis, 1)).unwrap().molecule;
            let basis = Basis::new(&mol, basis).unwrap();
            for accuracy in [Accuracy::Chemical, Accuracy::Screening] {
                let [coarse, fine] = rayon::ThreadPoolBuilder::new()
                    .build()
                    .unwrap()
                    .install(|| ExchangeGrid::new(&mol, &basis, accuracy, true).unwrap().points());
                assert!(coarse < fine, "{name} {accuracy:?}: {coarse} {fine}");
            }
        }
    }

    /// The planner expects about the points the grids have, with heavy atoms (more radial points) and where
    /// the coarse grid is refined, and more builds on the fine grid with heavy atoms (issue #21).
    #[test]
    fn planned_grids_are_those_built() {
        use crate::planner::{Planner, Steering};
        let acene = |name: &str| {
            let text = std::fs::read_to_string(format!("tests/perf/acenes/{name}-cc-pvtz-energy/argo.inp")).unwrap();
            text.lines().filter(|l| l.split_whitespace().count() == 4).collect::<Vec<_>>().join("\n")
        };
        let turned: Vec<String> = acene("benzene")
            .lines()
            .map(|l| {
                let t: Vec<&str> = l.split_whitespace().collect();
                let r: Vec<f64> = t[1..].iter().map(|x| x.parse().unwrap()).collect();
                // By an angle of tangent 3/4 about x and then about z.
                let (y, z) = (0.8 * r[1] - 0.6 * r[2], 0.6 * r[1] + 0.8 * r[2]);
                format!("{} {} {} {z}", t[0], 0.8 * r[0] - 0.6 * y, 0.6 * r[0] + 0.8 * y)
            })
            .collect();
        let edges = crate::edges();
        for (name, xyz, basis, fine_builds) in [
            ("water", WATER.to_string(), "cc-pvdz", 1),
            ("benzene", acene("benzene"), "def2-tzvpp", 1),
            ("turned benzene", turned.join("\n"), "def2-tzvpp", 1),
            ("benzene", acene("benzene"), "cc-pvtz", 1),
            ("naphthalene", acene("naphthalene"), "def2-tzvpp", 1),
            ("HBr", "Br 0 0 0\nH 0 0 1.414".into(), "def2-svp", 2),
            ("Br2", "Br 0 0 0\nBr 0 0 2.28".into(), "def2-tzvp", 2),
            ("ZnCl2", "Zn 0 0 0\nCl 0 0 2.07\nCl 0 0 -2.07".into(), "def2-svp", 2),
        ] {
            let request = crate::input::parse(&format!("hf/{basis}\n- energy\n0 1\n{xyz}\n")).unwrap();
            for accuracy in [Accuracy::Chemical, Accuracy::Screening] {
                let steering = Steering { force: vec!["hf.jk.snk".into(), "hf.scf".into()], ..Steering::default() };
                let planner = Planner::new(&edges, accuracy, 8 << 30, &steering).unwrap().with_cores(2);
                let shapes: Vec<_> = request.given().unwrap().iter().map(|(k, v)| (*k, v.shape())).collect();
                let plan = planner.solve(&shapes, &[Kind::Scf]).unwrap();
                let step = plan.steps.iter().find(|s| s.kind == Kind::Eri).unwrap();
                let Shape::Eri(eri) = &step.shape else { panic!() };
                assert_eq!(eri.fine_builds, fine_builds, "{name}");
                let two_grids = eri.points[0] != eri.points[1];
                let b = Basis::new(&request.molecule, basis).unwrap();
                let pool = rayon::ThreadPoolBuilder::new().build().unwrap();
                let built =
                    pool.install(|| ExchangeGrid::new(&request.molecule, &b, accuracy, two_grids).unwrap().points());
                for (planned, built) in eri.points.iter().zip(built) {
                    let ratio = *planned as f64 / built as f64;
                    assert!((0.85..1.15).contains(&ratio), "{name} {accuracy:?}: planned {planned}, built {built}");
                }
            }
        }
    }

    /// K approaches the exact one with the grid, for f functions too, and any symmetric matrix.
    #[test]
    fn exchange_on_a_large_grid_is_the_exact_one() {
        let (mol, basis, d, exact) = case(WATER, "cc-pvtz");
        let spec = Spec { radial: 80, angular: [110, 194, 434, 590, 434] };
        let t = on_grids(&mol, &basis, &[spec], 1e-10);
        let k = exchange(&t, &t.grids[0], &d, 1e-12);
        let worst = super::super::linalg::max_abs(&(&k - &exact));
        assert!(worst < 1e-5, "{worst:e}");
        assert!(error(&k, &exact, &d).abs() < 1e-7);
        let minus = exchange(&t, &t.grids[0], &(&d * Scale(-0.5)), 1e-12);
        assert!(super::super::linalg::max_abs(&(minus + &k * Scale(0.5))) < 1e-10);
    }

    /// K of a change of the density is as many times smaller as the change, however small it is.
    #[test]
    fn exchange_of_a_change_is_linear_in_it() {
        let (mol, basis, d, _) = case(WATER, "cc-pvdz");
        for accuracy in [Accuracy::Chemical, Accuracy::Screening] {
            let t = on_grids(&mol, &basis, &specs(accuracy), value_cutoff(accuracy));
            let d = &d * Scale(1.0 / super::super::linalg::max_abs(&d));
            let k = |d: &Mat<f64>| exchange(&t, &t.grids[0], d, threshold(accuracy) * share(d));
            let whole = k(&d);
            // Powers of two: no rounding, on which it could depend whether a pair is left out.
            for size in [7, 14, 20].map(|n| 0.5f64.powi(n)) {
                let worst = super::super::linalg::max_abs(&(k(&(&d * Scale(size))) * Scale(1.0 / size) - &whole));
                assert!(worst < 1e-10, "{accuracy:?} {size:e}: {worst:e}");
            }
        }
    }

    /// The fine grids keep their level's error budget per atom, the coarse ones, used
    /// for changes of the density only, stay within a millihartree.
    #[test]
    fn grids_keep_the_error_budget_of_their_level() {
        for name in ["cc-pvdz", "cc-pvtz"] {
            let (mol, basis, d, exact) = case(WATER, name);
            for (accuracy, budget) in [(Accuracy::Chemical, 1e-5), (Accuracy::Screening, 1e-4)] {
                let t = on_grids(&mol, &basis, &specs(accuracy), value_cutoff(accuracy));
                let e = [0, 1].map(|g| error(&exchange(&t, &t.grids[g], &d, threshold(accuracy)), &exact, &d) / 3.0);
                assert!(e[1].abs() < budget, "{name} {accuracy:?}: {e:?}");
                assert!(e[0].abs() < 1e-3, "{name} {accuracy:?}: {e:?}");
            }
        }
    }

    /// J equals that of the fitted route, with the integrals kept or computed again.
    #[test]
    fn coulomb_equals_the_fitted_route() {
        let (mol, basis, d, _) = case(WATER, "cc-pvdz");
        let aux = Basis::new(&mol, JKFIT).unwrap();
        let (exact, _) = super::super::jk_df_direct::jk_df_direct(&DfDirect::new(&basis, &aux, 1e-11), &d, 1 << 30);
        for store in [0, 20_000, usize::MAX] {
            let t = DfGrid::new(&mol, &basis, &aux, Accuracy::Chemical, store, false).unwrap();
            assert!(super::super::linalg::max_abs(&(coulomb(&t, &d) - &exact)) < 1e-8, "{store}");
        }
    }

    /// Measurements, not a test: times of single builds, against which the estimates are
    /// calibrated. ARGO_SNK_CASES: comma list of basis:input file; ARGO_SNK_K: only K, with its
    /// exchange energy.
    #[test]
    #[ignore]
    fn snk_builds() {
        for case in std::env::var("ARGO_SNK_CASES").unwrap().split(',') {
            let (name, file) = case.split_once(':').unwrap();
            let text = std::fs::read_to_string(file).unwrap();
            let mol =
                crate::input::parse(&format!("hf/{name}\n{}", text.split_once('\n').unwrap().1)).unwrap().molecule;
            let basis = Basis::new(&mol, name).unwrap();
            let aux = Basis::new(&mol, JKFIT).unwrap();
            // The density of a fitted SCF.
            let d = {
                use crate::planner::{Planner, Steering};
                let edges = crate::edges();
                let steering = Steering { force: vec!["hf.jk.df".into()], ..Steering::default() };
                let planner =
                    Planner::new(&edges, Accuracy::Screening, 40_000_000_000, &steering).unwrap().with_cores(6);
                let request = crate::input::parse(&format!("hf/{name}\n{}", text.split_once('\n').unwrap().1)).unwrap();
                let given = request.given().unwrap();
                let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
                let plan = planner.solve(&shapes, &[Kind::Scf]).unwrap();
                let Value::Scf(r) = planner.execute(&plan, given).unwrap().remove(0).1 else { panic!() };
                r.densities().remove(0)
            };
            let timed = |f: &mut dyn FnMut()| {
                let start = std::time::Instant::now();
                f();
                start.elapsed().as_secs_f64()
            };
            let mut t = None;
            let setup = timed(&mut || t = Some(DfGrid::new(&mol, &basis, &aux, Accuracy::Chemical, 0, true).unwrap()));
            let t = t.unwrap();
            let mut e = [0.0; 2];
            let k = [0, 1].map(|g| {
                timed(&mut || {
                    let k = exchange(&t.k, &t.k.grids[g], &d, threshold(Accuracy::Chemical));
                    e[g] = 0.25 * super::super::linalg::dot(&k, &d);
                })
            });
            if std::env::var("ARGO_SNK_K").is_ok() {
                println!(
                    "K {name} {} atoms {} n {} work {:.4e} points {} {} | setup {setup:.3} K {:.3} {:.3} energies {:.9} {:.9}",
                    file.split('/').rev().nth(1).unwrap(),
                    mol.natm(),
                    basis.nbf,
                    basis.screened_pair_work(),
                    t.k.points()[0],
                    t.k.points()[1],
                    k[0],
                    k[1],
                    e[0],
                    e[1]
                );
                continue;
            }
            let j = timed(&mut || drop(coulomb(&t, &d)));
            drop(t);
            let mut t = None;
            let kept = timed(&mut || {
                t = Some(DfGrid::new(&mol, &basis, &aux, Accuracy::Chemical, 2_500_000_000, true).unwrap())
            }) - setup;
            let t = t.unwrap();
            let j2 = timed(&mut || drop(coulomb(&t, &d)));
            println!(
                "BUILD {name} {} atoms {} n {} naux {} work {:.3e} auxwork {:.3e} pairs {:.3e} points {} {} | setup {setup:.3} K {:.3} {:.3} J direct {j:.3} | keep {:.3e} in {kept:.3} J {j2:.3}",
                file.split('/').rev().nth(1).unwrap(),
                mol.natm(),
                basis.nbf,
                aux.nbf,
                basis.screened_pair_work(),
                aux.work(),
                basis.screened_pair_functions(),
                t.k.grids[0].grid.points,
                t.k.grids[1].grid.points,
                k[0],
                k[1],
                t.stored_values() as f64
            );
        }
    }

    /// Measurements, not a test: whole SCFs of an input file with each J/K route forced
    /// (ARGO_SNK_ROUTES, default all), estimated against measured time; ARGO_SNK_ACCURACY.
    #[test]
    #[ignore]
    fn snk_scf() {
        use crate::planner::{Planner, Steering};
        let var = |name: &str, default: &str| std::env::var(name).unwrap_or(default.into());
        let text = std::fs::read_to_string(var("ARGO_SNK_CASE", "")).unwrap();
        let basis = var("ARGO_SNK_BASIS", "cc-pvdz");
        let text = format!("hf/{basis}\n{}", text.split_once('\n').unwrap().1);
        let accuracy = match var("ARGO_SNK_ACCURACY", "chemical").as_str() {
            "screening" => Accuracy::Screening,
            "spectroscopic" => Accuracy::Spectroscopic,
            _ => Accuracy::Chemical,
        };
        let request = crate::input::parse(&text).unwrap();
        let edges = crate::edges();
        for route in var("ARGO_SNK_ROUTES", "hf.jk.snk,hf.jk.df,hf.jk.df.direct,hf.jk.direct").split(',') {
            // The other SCFs, which could run the route inside.
            let forbid = edges.iter().filter(|e| e.output() == Kind::Scf && e.id() != "hf.scf");
            let forbid = forbid.filter(|e| e.id() != route).map(|e| e.id().into()).collect();
            let steering = Steering { force: vec![route.into()], forbid };
            let cores = var("ARGO_SNK_CORES", "6").parse().unwrap();
            let planner = Planner::new(&edges, accuracy, 40_000_000_000, &steering).unwrap().with_cores(cores);
            let given = request.given().unwrap();
            let shapes: Vec<_> = given.iter().map(|(k, v)| (*k, v.shape())).collect();
            let Ok(plan) = planner.solve(&shapes, &[Kind::Scf]) else {
                println!("RESULT {route}: no plan");
                continue;
            };
            let expected = plan.cost().time_s;
            let steps: Vec<String> = plan.steps.iter().map(|s| format!("{} {:.2}", s.id, s.estimate.time_s)).collect();
            let start = std::time::Instant::now();
            let out = planner.execute(&plan, given).unwrap();
            let Value::Scf(r) = &out[0].1 else { panic!() };
            println!(
                "RESULT {route} {basis}: E {:.8}, {} iterations, {:.2} s, expected {expected:.2} s ({})",
                r.energy,
                r.iterations,
                start.elapsed().as_secs_f64(),
                steps.join(", ")
            );
        }
    }

    /// Measurements, not a test: errors and times over grids and thresholds. ARGO_SNK_CASE is an
    /// input file; `cargo test --release snk_measure -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn snk_measure() {
        let text = std::fs::read_to_string(std::env::var("ARGO_SNK_CASE").unwrap()).unwrap();
        let xyz = text.lines().filter(|l| l.split_whitespace().count() == 4).collect::<Vec<_>>().join("\n");
        for name in std::env::var("ARGO_SNK_BASIS").unwrap().split(',') {
            let (mol, basis, d, exact) = case(&xyz, name);
            let na = mol.natm() as f64;
            println!("{name}: {} functions, {na} atoms", basis.nbf);
            let g = |radial, angular| Spec { radial, angular };
            let grids = [
                g(20, [14, 26, 50, 50, 26]),
                g(25, [14, 26, 50, 50, 26]),
                g(25, [14, 26, 50, 110, 50]),
                g(30, [14, 26, 50, 110, 50]),
                g(30, [26, 50, 110, 194, 110]),
                g(35, [26, 50, 110, 194, 110]),
                g(45, [26, 50, 110, 194, 110]),
                g(45, [26, 110, 194, 302, 194]),
            ];
            for pair in grids.chunks_exact(2) {
                let t = on_grids(&mol, &basis, pair, 1e-10);
                for (g, spec) in t.grids.iter().zip(pair) {
                    let k = exchange(&t, g, &d, 1e-11);
                    println!(
                        "  {:>3} {:?}: {:>6.0} points/atom, {:+.2e} per atom, max {:.1e}",
                        spec.radial,
                        spec.angular,
                        g.grid.points as f64 / na,
                        error(&k, &exact, &d) / na,
                        super::super::linalg::max_abs(&(&k - &exact))
                    );
                }
                if pair[0].radial != 25 {
                    continue;
                }
                let g = &t.grids[1];
                let tight = exchange(&t, g, &d, 1e-11);
                for cutoff in [1e-5, 1e-6, 1e-7, 1e-8] {
                    let c = on_grids(&mol, &basis, pair, cutoff);
                    for thr in [1e-4, 1e-5, 1e-6, 1e-7] {
                        let start = std::time::Instant::now();
                        let k = exchange(&c, &c.grids[1], &d, thr);
                        println!(
                            "    cutoff {cutoff:.0e} threshold {thr:.0e}: {:+.1e} per atom, max {:.1e}, {:.3} s",
                            error(&k, &tight, &d) / na,
                            super::super::linalg::max_abs(&(&k - &tight)),
                            start.elapsed().as_secs_f64()
                        );
                    }
                }
            }
        }
    }
}
