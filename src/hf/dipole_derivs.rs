//! Derivatives of the dipole moment with respect to the nuclear positions, which come with every Hessian:
//!
//!   dμ/dx = Z_A e_k − tr(D μ^x) − 2 w Σ_c Σ_pi U^x_pi (μ_c)_pi,
//!
//! the last term from the orbitals' response the Hessian is made with. The Hessian's error is quadratic in the
//! residual of that response, this one's linear: the solvers take one more step of the preconditioner for it, which
//! needs no integrals, and are left with an error of about the residual (at most 1e-4 e at chemical accuracy, 3e-4 e in
//! water).

use faer::Mat;

use super::orbitals::Orbitals;
use crate::input::Molecule;
use crate::integrals::{Basis, moments};
use crate::prop::charge_centre;

/// The response part of a Hessian, that of the electrons' first moments (one row per coordinate), and how many
/// responses were made, in units of all coordinates.
pub struct Response {
    pub hessian: Mat<f64>,
    pub dipole: Mat<f64>,
    pub builds: f64,
}

/// The moments x, y, z on the occupied columns of every channel, nmo × n_c.
pub fn occupied(mol: &Molecule, basis: &Basis, o: &Orbitals) -> [Vec<Mat<f64>>; 3] {
    let channels = o.channels().len();
    moments::dipole(basis, charge_centre(mol)).map(|m| (0..channels).map(|c| o.occupied_columns(c, &m)).collect())
}

/// 2 w Σ_c U_c · μ_c for the occupied columns `u` of one coordinate.
pub fn contract(o: &Orbitals, u: &[Mat<f64>], moments: &[Vec<Mat<f64>>; 3]) -> [f64; 3] {
    std::array::from_fn(|k| {
        2.0 * o.weight * u.iter().zip(&moments[k]).map(|(u, m)| super::linalg::dot(u, m)).sum::<f64>()
    })
}

/// The derivatives (3N × 3) from the response of the electrons to the first coordinates. Those of the last atom may
/// be missing: a molecule moved as a whole takes its charge along.
pub fn total(mol: &Molecule, basis: &Basis, d: &Mat<f64>, response: &Mat<f64>) -> Mat<f64> {
    let nx = 3 * mol.natm();
    let z = mol.charges();
    let skeleton = moments::dipole_derivatives(basis, mol.natm(), d, charge_centre(mol));
    let known = response.nrows();
    let mut out = Mat::from_fn(nx, 3, |x, k| {
        let nucleus = if x % 3 == k { f64::from(z[x / 3]) } else { 0.0 };
        if x < known { nucleus - skeleton[x][k] - response[(x, k)] } else { 0.0 }
    });
    for x in known..nx {
        for k in 0..3 {
            let others: f64 = (x % 3..known).step_by(3).map(|y| out[(y, k)]).sum();
            out[(x, k)] = if x % 3 == k { f64::from(mol.charge) } else { 0.0 } - others;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use crate::hf::routes::Route;
    use crate::input::Request;
    use crate::planner::{Accuracy, Kind, Model, Value};
    use crate::prop::Property;

    /// Every route to a Hessian, for every reference, without and with a solvent: the derivatives of the dipole are its
    /// differences.
    #[test]
    #[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]
    fn every_hessian_has_the_derivatives_of_the_dipole() {
        const STEP: f64 = 5e-3;
        let mut failures = Vec::new();
        for edge in crate::edges(crate::input::Theory::HartreeFock).iter().filter(|e| e.output() == Kind::Hessian) {
            let mut applies = false;
            // (A charge: the moment depends on its centre.)
            for (method, state, solvent) in [
                ("rhf", "-1 1", ""),
                ("uhf", "0 2", ""),
                ("rohf", "0 2", ""),
                ("rhf", "-1 1", "water"),
                ("uhf", "0 2", "water"),
                ("rohf", "0 2", "n-hexane"),
            ] {
                // (Not a linear radical, whose hole can turn: https://github.com/NablaChem/argo/issues/54.)
                let atoms = match state {
                    "0 2" => "N 0 0 0.1\nH 0.2 0.9 -0.2\nH -0.8 -0.2 -0.4\n",
                    _ => "O 0 0 0.1\nH 0.2 0.9 -0.2\n",
                };
                let request = crate::input::request_of(&format!("{method}/6-31g"), state, atoms);
                let request = Request { solvent: crate::solvent::named(solvent), ..request };
                let accuracy = if edge.id().contains("exact") { Accuracy::Spectroscopic } else { Accuracy::Chemical };
                let force = [edge.id()];
                let route = Route { force: &force, memory: 4 << 30, fitting: true, ..Route::at(accuracy) };
                let Some(solution) = route.solve(&request, Kind::Hessian) else { continue };
                applies = true;
                let Value::Hessian { dipole, model, .. } = solution.unwrap().value else { panic!() };
                let jk: &[&str] = match model {
                    Model::HF_EXACT => &[],
                    Model::HF_FITTED => &["hf.jk.df"],
                    Model::HF_SEMINUMERICAL => &["hf.jk.snk"],
                    _ => unreachable!("Hartree-Fock"),
                };
                let moment = |x: usize, step: f64| {
                    let mut request = request.clone();
                    request.molecule.keep_frame();
                    request.molecule.coords_bohr[x / 3][x % 3] += step;
                    let route = Route { force: jk, ..Route::at(accuracy) };
                    match route.solve(&request, Kind::Dipole).unwrap().unwrap().value {
                        // About the centre of charge → about a fixed point.
                        Value::Property(Property::Dipole { value, origin }, _) => {
                            let q = f64::from(request.molecule.charge);
                            [0, 1, 2].map(|k| value[k] + q * origin[k])
                        }
                        _ => panic!(),
                    }
                };
                let mut worst: f64 = 0.0;
                for x in [1, 2, 3, 5] {
                    let slope = |h: f64| {
                        let (a, b) = (moment(x, h), moment(x, -h));
                        [0, 1, 2].map(|k| (a[k] - b[k]) / (2.0 * h))
                    };
                    let slope = match solvent {
                        "" => slope(STEP),
                        // (Wide steps, to higher order: the SCF is converged to 1e-6 only.)
                        _ => {
                            let (near, far) = (slope(4.0 * STEP), slope(8.0 * STEP));
                            [0, 1, 2].map(|k| (4.0 * near[k] - far[k]) / 3.0)
                        }
                    };
                    for k in 0..3 {
                        worst = worst.max((slope[k] - dipole[(x, k)]).abs());
                    }
                }
                // The error is linear in the residual of the response. (A grid's points move with the atoms, which
                // the response does not know of.)
                let residual = 0.1 * accuracy.scf_gradient().sqrt();
                let loose = model == Model::HF_SEMINUMERICAL || !solvent.is_empty();
                let tolerance = if loose { 3.0 * residual } else { residual };
                let line = format!("{} {method} {solvent}: {worst:.1e} (tolerance {tolerance:.0e})", edge.id());
                println!("RESULT {line}");
                if worst > tolerance {
                    failures.push(line);
                }
            }
            if !applies {
                failures.push(format!("{}: applies to no case", edge.id()));
            }
        }
        assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
    }
}
