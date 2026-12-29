//! `solvent.free_energy`, `ks.free_energy`, `ks.hybrid.free_energy`: what it takes to bring the molecule from the gas phase into the solvent, its energy in the
//! solvent less that of a second SCF without one, at the same geometry and of the same energy model.
//!
//! SMD is made for this number: from a gas to a solution of the same concentration (1 mol/L), CDS holding all that is not
//! electrostatics, the change of the geometry included if it is small.

use super::field::ReactionField;
use crate::hf::{RESTARTED_ITERATIONS, Restart};
use crate::input::Theory;
use crate::planner::{Edge, Estimate, Kind, PlanCtx, RunCtx, Shape, Value};
use crate::prop::Property;

/// The parts of a solvation free energy (hartree).
#[derive(Clone, Debug)]
pub struct Solvation {
    pub free_energy: f64,
    /// Total energy of the molecule in the gas phase.
    pub gas: f64,
    /// CDS; the rest is the polarization, of the solvent and of the molecule.
    pub cds: f64,
}

/// The second SCF takes over the integrals of the first and starts from its density. `fitting`: it may use a fitting
/// basis (exact SCFs that are refined from fitted ones). `exchange_grid`: it has K on the grids of the first.
pub struct FreeEnergy {
    pub theory: Theory,
    pub fitting: bool,
    pub exchange_grid: bool,
}

const INPUTS: &[Kind] = &[
    Kind::Solvent,
    Kind::Scf,
    Kind::Molecule,
    Kind::Basis,
    Kind::Overlap,
    Kind::Hcore,
    Kind::Orthogonalizer,
    Kind::Eri,
    Kind::AuxBasis,
];
const INPUTS_KS: &[Kind] = &[
    Kind::Solvent,
    Kind::Scf,
    Kind::Molecule,
    Kind::Basis,
    Kind::Overlap,
    Kind::Hcore,
    Kind::Orthogonalizer,
    Kind::Eri,
    Kind::Functional,
    Kind::XcGrid,
    Kind::AuxBasis,
];
const INPUTS_HYBRID: &[Kind] = &[
    Kind::Solvent,
    Kind::Scf,
    Kind::Molecule,
    Kind::Basis,
    Kind::Overlap,
    Kind::Hcore,
    Kind::Orthogonalizer,
    Kind::Eri,
    Kind::Functional,
    Kind::XcGrid,
    Kind::ExchangeGrid,
];
/// Of these, those of no use without a solvent.
const OWN: usize = 2;

impl Edge for FreeEnergy {
    fn id(&self) -> &'static str {
        match (self.theory, self.fitting) {
            _ if self.exchange_grid => "ks.hybrid.free_energy",
            (Theory::HartreeFock, false) => "solvent.free_energy",
            (Theory::HartreeFock, true) => "solvent.free_energy.df",
            (Theory::KohnSham, false) => "ks.free_energy",
            (Theory::KohnSham, true) => "ks.free_energy.df",
        }
    }

    fn inputs(&self) -> &'static [Kind] {
        if self.exchange_grid {
            return INPUTS_HYBRID;
        }
        let all = match self.theory {
            Theory::HartreeFock => INPUTS,
            Theory::KohnSham => INPUTS_KS,
        };
        if self.fitting { all } else { &all[..all.len() - 1] }
    }

    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        Some(self.inputs())
    }

    fn output(&self) -> Kind {
        Kind::SolvationFreeEnergy
    }

    fn takes(&self, f: &crate::xc::Functional) -> bool {
        !self.exchange_grid || f.exact_exchange != 0.0
    }

    fn inner(&self) -> &'static [Kind] {
        &[Kind::Scf]
    }

    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)> {
        let Shape::Scf { nbf, nocc, model, .. } = *inputs[1] else { return None };
        let density = Shape::Density { nbf, nocc, rank: nocc, scf_iterations: RESTARTED_ITERATIONS };
        let mut given: Vec<(Kind, Shape)> =
            self.inputs().iter().zip(inputs).skip(OWN).map(|(k, s)| (*k, (*s).clone())).collect();
        given.push((Kind::Density, density));
        let scf = ctx.subplan_in_gas_phase(model, Kind::Scf, &given)?;
        Some((scf, Shape::Property { numbers: 3, model }))
    }

    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String> {
        let [_, Value::Scf(wet), mol, basis, ..] = inputs else { unreachable!() };
        let field: &ReactionField = &wet.solvent.as_ref().expect("a solution in a solvent").field;
        let mut restart = Restart::default();
        restart.learn(mol.molecule(), basis.basis(), wet);
        // Another surrounding may make another solution the stable one: that is checked again.
        let guess = restart.guess(mol.molecule(), basis.basis(), false).expect("a solution to start from");
        let guess = Value::Guess(guess);
        let mut given: Vec<(Kind, &Value)> =
            self.inputs().iter().copied().zip(inputs.iter().copied()).skip(OWN).collect();
        given.push((Kind::Density, &guess));
        ctx.progress("  the same in the gas phase");
        let Value::Scf(gas) = ctx.run_sub(Kind::Scf, &given)? else { unreachable!() };
        let value = Solvation { free_energy: wet.energy - gas.energy, gas: gas.energy, cds: field.cds };
        Ok(Value::Property(Property::Solvation(value), wet.model))
    }
}
