//! `prop.charges.hirshfeld`: every atom gets, of the electron density at each point, the share that its free atom
//! has in the sum of the free atoms' densities there.
//!
//! The free atoms are spherical and neutral, in the molecule's basis set (`src/hf/guess_sad.rs`); the integrals are sums over the points of atomic grids.

use faer::Mat;

use super::{Property, shape};
use crate::grid::{Grid, Spec};
use crate::input::Molecule;
use crate::integrals::Basis;
use crate::integrals::ao_values::{Extents, Work, values};
use crate::papers::{Paper, used};
use crate::planner::{Accuracy, Edge, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

/// Function values below this do not count.
const VALUE_CUTOFF: f64 = 1e-9;

/// Seconds per point and square of functions near it, and per point and function.
const SECONDS_PER_VALUE2: f64 = 6.0e-11;
const SECONDS_PER_VALUE: f64 = 1.2e-8;

/// Grids whose charges are within 1e-6 e, 1e-5 e and 1e-4 e of the limit (water, ammonia, ethanol, HCl).
fn spec(accuracy: Accuracy) -> Spec {
    match accuracy {
        Accuracy::Spectroscopic => Spec { radial: 90, angular: [110, 302, 590, 590, 590] },
        Accuracy::Chemical => Spec { radial: 60, angular: [50, 110, 302, 434, 302] },
        Accuracy::Screening => Spec { radial: 45, angular: [26, 50, 194, 302, 194] },
    }
}

/// The charges of the atoms for the density `d` of all electrons, and of the free atoms (`atoms`, a block for each).
fn charges(m: &Molecule, basis: &Basis, d: &Mat<f64>, atoms: &Mat<f64>, spec: Spec) -> Vec<f64> {
    let natm = m.natm();
    let grid = Grid::new(m, spec);
    let extents = Extents::new(basis, VALUE_CUTOFF);
    let (populations, _, _) = crate::par::accumulate(
        grid.batches.len(),
        || (vec![0.0; natm], Work::default(), Vec::new()),
        |(q, work, v), i| {
            let batch = &grid.batches[i];
            let shells = extents.shells(basis, batch);
            v.clear();
            values(basis, &shells, batch, work, v);
            let points = batch.len();
            let functions: Vec<usize> = shells
                .iter()
                .flat_map(|&s| basis.shells[s].start..basis.shells[s].start + basis.shells[s].nfunc())
                .collect();
            let n = functions.len();
            if n == 0 {
                return;
            }
            let phi = faer::MatRef::from_column_major_slice(v, points, n);
            // Σ_μν φ_μ D_μν φ_ν at every point, over a range of the functions at hand.
            let density = |d: &Mat<f64>, range: std::ops::Range<usize>, out: &mut [f64]| {
                let phi = phi.subcols(range.start, range.len());
                let local = Mat::from_fn(range.len(), range.len(), |a, b| {
                    d[(functions[range.start + a], functions[range.start + b])]
                });
                let mut t = Mat::<f64>::zeros(points, range.len());
                faer::linalg::matmul::matmul(t.as_mut(), faer::Accum::Replace, phi, &local, 1.0, faer::Par::Seq);
                for a in 0..range.len() {
                    for ((o, x), y) in out.iter_mut().zip(t.col_as_slice(a)).zip(&v[(range.start + a) * points..]) {
                        *o += x * y;
                    }
                }
            };
            let mut all = vec![0.0; points];
            density(d, 0..n, &mut all);
            // The free atoms with functions here: those of an atom are next to each other.
            let mut free: Vec<(usize, Vec<f64>)> = Vec::new();
            let mut from = 0;
            let mut i = 0;
            while i < shells.len() {
                let atom = basis.shells[shells[i]].atom;
                let mut to = from;
                while i < shells.len() && basis.shells[shells[i]].atom == atom {
                    to += basis.shells[shells[i]].nfunc();
                    i += 1;
                }
                let mut rho = vec![0.0; points];
                density(atoms, from..to, &mut rho);
                free.push((atom, rho));
                from = to;
            }
            for p in 0..points {
                let sum: f64 = free.iter().map(|f| f.1[p]).sum();
                if sum > 1e-30 {
                    free.iter().for_each(|(a, f)| q[*a] += batch.w[p] * all[p] * f[p] / sum);
                }
            }
        },
        |a, b| crate::par::add_into(&mut a.0, &b.0),
    );
    // What the grid gets wrong in the number of electrons is shared by the atoms as their electrons are.
    let z = m.charges();
    let scale = m.nelec() as f64 / populations.iter().sum::<f64>();
    z.iter().zip(&populations).map(|(&z, q)| f64::from(z) - scale * q).collect()
}

pub struct Hirshfeld;

impl Edge for Hirshfeld {
    fn id(&self) -> &'static str {
        "prop.charges.hirshfeld"
    }

    fn inputs(&self) -> &'static [Kind] {
        &[Kind::Molecule, Kind::Basis, Kind::Scf]
    }

    fn output(&self) -> Kind {
        Kind::HirshfeldCharges
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let [Shape::Molecule { natm, charges, .. }, _, Shape::Scf { nbf, model, .. }] = inputs else { return None };
        let spec = spec(ctx.accuracy());
        let points: usize = charges.iter().map(|&z| spec.atom_points(z as usize, 0.0)).sum();
        // Functions near a point: those of some 25 atoms at most.
        let near = *nbf as f64 * (25.0 / *natm as f64).min(1.0);
        let serial = points as f64 * near * (SECONDS_PER_VALUE + SECONDS_PER_VALUE2 * near);
        let cost = Estimate {
            time_s: 3e-3 + crate::par::wall_time(serial, ctx.cores(), 0.9),
            memory_bytes: (2 * nbf * nbf * 8 + points * 48) as u64 + ctx.cores() as u64 * 2_000_000,
            disk_bytes: 0,
        };
        Some((cost, shape(*natm, *model)))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [mol, basis, Value::Scf(r)] = inputs else { unreachable!() };
        used(&[Paper::Hirshfeld1977]);
        let (mol, basis) = (mol.molecule(), basis.basis());
        let atoms = crate::hf::free_atoms(mol, basis)?;
        let q = charges(mol, basis, &r.density(), &atoms, spec(ctx.accuracy()));
        Ok(Value::Property(Property::Charges(q), r.model))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The superposed atoms themselves have no charges, and the grids of all accuracy levels agree as they say.
    #[test]
    fn free_atoms_are_neutral_and_grids_converge() {
        let atoms = "C 0 0 0\nO 0 0 1.13\nCl 1.6 0 -0.6\nH -0.9 0.1 -0.6\n";
        let r = crate::input::request_of("hf/6-31g", "0 1", atoms);
        let basis = Basis::new(&r.molecule, &r.basis).unwrap();
        let free = crate::hf::sad_density(&r.molecule, &basis);
        let of = |d: &Mat<f64>, accuracy| charges(&r.molecule, &basis, d, &free, spec(accuracy));
        let (d, _) = crate::hf::Route::at(Accuracy::Chemical).scf(&r);
        let exact = of(&d.density(), Accuracy::Spectroscopic);
        assert!(exact.iter().sum::<f64>().abs() < 1e-9 && exact[1] < -0.05, "{exact:?}");
        for (accuracy, tolerance) in
            [(Accuracy::Spectroscopic, 1e-6), (Accuracy::Chemical, 1e-5), (Accuracy::Screening, 1e-3)]
        {
            let neutral = of(&free, accuracy);
            assert!(neutral.iter().all(|q| q.abs() < tolerance), "{accuracy:?}: {neutral:?}");
            let worst = of(&d.density(), accuracy).iter().zip(&exact).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            assert!(worst < tolerance, "{accuracy:?}: {worst:.1e}");
        }
    }
}
