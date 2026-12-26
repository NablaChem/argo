//! `prop.dipole`, `prop.quadrupole`: the electric moments of the nuclei and the electron density.

use super::{Property, charge_centre, dense, shape};
use crate::integrals::moments::{Moments, SECONDS_PER_PAIR_WORK, moments};
use crate::planner::{Edge, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};

pub struct Dipole;
pub struct Quadrupole;

const INPUTS: &[Kind] = &[Kind::Molecule, Kind::Basis, Kind::Scf];

fn estimate(inputs: &[&Shape], numbers: usize, ctx: &PlanCtx) -> Option<(Estimate, Shape)> {
    let [_, Shape::Basis { nbf, pair_work, .. }, Shape::Scf { model, .. }] = inputs else { return None };
    let integrals = crate::par::wall_time(SECONDS_PER_PAIR_WORK * pair_work, ctx.cores(), 0.9);
    let e = dense(*nbf, 3, ctx.cores());
    Some((Estimate { time_s: e.time_s + integrals, ..e }, shape(numbers, *model)))
}

/// The moments of the electrons about the centre of the nuclear charge.
fn electrons(inputs: &[&Value]) -> (Moments, [f64; 3]) {
    let [mol, basis, Value::Scf(r)] = inputs else { unreachable!() };
    let c = charge_centre(mol.molecule());
    (moments(basis.basis(), &r.density(), c), c)
}

impl Edge for Dipole {
    fn id(&self) -> &'static str {
        "prop.dipole"
    }

    fn inputs(&self) -> &'static [Kind] {
        INPUTS
    }

    fn output(&self) -> Kind {
        Kind::Dipole
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        estimate(inputs, 3, ctx)
    }

    fn run(&self, inputs: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
        // (The nuclei have no dipole about their own centre.)
        let (m, origin) = electrons(inputs);
        let dipole = Property::Dipole { value: m.first.map(|x| -x), origin };
        Ok(Value::Property(dipole, inputs[2].model().expect("an SCF has a model")))
    }
}

impl Edge for Quadrupole {
    fn id(&self) -> &'static str {
        "prop.quadrupole"
    }

    fn inputs(&self) -> &'static [Kind] {
        INPUTS
    }

    fn output(&self) -> Kind {
        Kind::Quadrupole
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        estimate(inputs, 9, ctx)
    }

    fn run(&self, inputs: &[&Value], _: &mut RunCtx) -> Result<Value, String> {
        let (m, c) = electrons(inputs);
        let mol = inputs[0].molecule();
        let q = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                let of_atom = |(&z, r): (&u32, &[f64; 3])| f64::from(z) * (r[i] - c[i]) * (r[j] - c[j]);
                let nuclei: f64 = mol.charges().iter().zip(&mol.coords_bohr).map(of_atom).sum();
                nuclei - m.second[[[0, 1, 2], [1, 3, 4], [2, 4, 5]][i][j]]
            })
        });
        Ok(Value::Property(
            Property::Quadrupole { value: q, origin: c },
            inputs[2].model().expect("an SCF has a model"),
        ))
    }
}
