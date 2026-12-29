//! Planner: nodes are information, edges are algorithms. See `intent.md`.
//!
//! - this file: the vocabulary (kinds, shapes, values, estimates) and the `Edge` trait
//! - `solve.rs`: plans, and what is asked of the planner
//! - `search.rs`: finds the cheapest plan from shapes alone
//! - `execute.rs`: runs a plan
//! - `graph.rs`: the network and the estimated graph of a request, as Graphviz text

mod execute;
pub mod graph;
mod search;
mod solve;
#[cfg(test)]
mod tests;

use faer::Mat;
use serde_json::{Value as Json, json};

use crate::hf::ScfResult;
use crate::input::{Molecule, Reference, Theory};
use crate::integrals::Basis;
use crate::prop::{Conditions, Property};
use crate::solvent::Solvent;
use crate::xc::Functional;

pub use execute::RunCtx;
pub use solve::{NoPlan, Outcome, Plan, PlanCtx, Planner, Step, Trace};

/// Kinds of information. A closed set: a new kind is rare and deliberate.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Kind {
    Molecule,
    Basis,
    /// Auxiliary basis for density fitting (given when it covers every element).
    AuxBasis,
    Overlap,
    Hcore,
    Eri,
    Orthogonalizer,
    Density,
    Jk,
    Scf,
    /// Energy gradient with respect to the nuclear coordinates.
    Gradient,
    /// Second derivatives of the energy with respect to the nuclear coordinates.
    Hessian,
    /// Which exchange-correlation functional the energy has (given, for Kohn-Sham).
    Functional,
    /// J alone: where there is no exact exchange, or where K is made by itself.
    Coulomb,
    /// The grids of seminumerical K, where J is made by itself.
    ExchangeGrid,
    /// K alone.
    Exchange,
    /// The grid a functional is integrated on.
    XcGrid,
    /// The electrons a functional is evaluated for: density matrices or occupied orbitals of every channel.
    Electrons,
    /// Energy and potentials of the functional for these electrons.
    Xc,
    /// The derivatives of a functional's energy at a fixed density by the positions of the nuclei.
    XcGradient,
    /// The derivatives of the energy of K alone, all of it whatever the share.
    ExchangeGradient,
    /// How the potentials of the functional answer to changes of these electrons.
    XcResponse,
    // What is made of these: see `src/prop/mod.rs`.
    Dipole,
    Quadrupole,
    MullikenCharges,
    MayerBondOrders,
    WibergBondOrders,
    Frequencies,
    /// What surrounds the molecule, if anything does (given).
    Solvent,
    /// What a solvent does to densities and nuclei in it.
    ReactionField,
    /// Energy in the solvent less that in the gas phase.
    SolvationFreeEnergy,
    /// Temperature and pressure (given).
    Conditions,
    Thermochemistry,
    InfraredSpectrum,
    /// First-order orbitals in a uniform electric field.
    FieldResponse,
    Polarizability,
    /// Derivatives of the polarizability with respect to the nuclear coordinates.
    PolarizabilityDerivatives,
    Hyperpolarizability,
    RamanSpectrum,
    HirshfeldCharges,
    /// Which excited states are asked for (given).
    StatesWanted,
    ExcitedStates,
    /// Which excited state a gradient is of (given).
    Followed,
    /// The densities of that state, its orbitals' response included.
    RelaxedState,
    /// The gradient of its energy: a kind of its own, never taken for that of the ground state.
    StateGradient,
    /// Where the electrostatic potential is asked for (given).
    Points,
    ElectrostaticPotential,
    FieldGradients,
    /// The first-order equations of the orbitals in a uniform magnetic field, over London orbitals.
    MagneticField,
    /// The response of the orbitals to it.
    MagneticResponse,
    /// Shieldings of the nuclei in reference compounds (given).
    NmrStandards,
    NmrShieldings,
    /// Wavelengths of light, and the broadening of excitations (given).
    Light,
    /// The response of the orbitals to light's electric field.
    DynamicResponse,
    OpticalRotation,
}

impl Kind {
    /// Whether it is an energy, a response or a derivative of one: a solvent changes how it is made. Everything else is
    /// either made of the molecule and its basis alone, or of these kinds, as in the gas phase.
    pub fn feels_solvent(self) -> bool {
        match self {
            Kind::Scf
            | Kind::Gradient
            | Kind::Hessian
            | Kind::FieldResponse
            | Kind::PolarizabilityDerivatives
            | Kind::ExcitedStates
            | Kind::RelaxedState
            | Kind::StateGradient
            | Kind::MagneticField
            | Kind::MagneticResponse
            | Kind::DynamicResponse => true,
            Kind::Molecule
            | Kind::Basis
            | Kind::AuxBasis
            | Kind::Overlap
            | Kind::Hcore
            | Kind::Eri
            | Kind::Orthogonalizer
            | Kind::Density
            | Kind::Jk
            | Kind::Functional
            | Kind::Coulomb
            | Kind::ExchangeGrid
            | Kind::Exchange
            | Kind::XcGrid
            | Kind::Electrons
            | Kind::Xc
            | Kind::XcGradient
            | Kind::ExchangeGradient
            | Kind::XcResponse
            | Kind::Dipole
            | Kind::Quadrupole
            | Kind::MullikenCharges
            | Kind::MayerBondOrders
            | Kind::WibergBondOrders
            | Kind::Frequencies
            | Kind::Solvent
            | Kind::ReactionField
            | Kind::SolvationFreeEnergy
            | Kind::Conditions
            | Kind::Thermochemistry
            | Kind::InfraredSpectrum
            | Kind::Polarizability
            | Kind::Hyperpolarizability
            | Kind::RamanSpectrum
            | Kind::HirshfeldCharges
            | Kind::StatesWanted
            | Kind::Followed
            | Kind::Points
            | Kind::ElectrostaticPotential
            | Kind::FieldGradients
            | Kind::NmrStandards
            | Kind::NmrShieldings
            | Kind::Light
            | Kind::OpticalRotation => false,
        }
    }
}

/// Which energy an SCF solution, and every derivative of it, belongs to: of which method, and with which repulsion of
/// the electrons. Derivatives must differentiate the energy they are reported with (geometry optimizations and
/// frequencies need one consistent surface), so an edge may only produce the model of its inputs: a fitted SCF
/// only has fitted derivatives, an exact one only exact derivatives, those of a functional only derivatives of the same
/// functional. The planner enforces this.
#[derive(Clone, Copy, PartialEq)]
pub struct Model {
    /// Of Kohn-Sham; none: Hartree-Fock.
    pub functional: Option<&'static Functional>,
    pub repulsion: Repulsion,
}

impl Model {
    pub const HF_EXACT: Model = Model { functional: None, repulsion: Repulsion::Exact };
    pub const HF_FITTED: Model = Model { functional: None, repulsion: Repulsion::Fitted };
    pub const HF_SEMINUMERICAL: Model = Model { functional: None, repulsion: Repulsion::Seminumerical };

    pub fn theory(&self) -> Theory {
        if self.functional.is_some() { Theory::KohnSham } else { Theory::HartreeFock }
    }

    /// The share of exact exchange: all of it in Hartree-Fock. At 0 nothing needs K.
    pub fn exact_exchange(&self) -> f64 {
        self.functional.map_or(1.0, |f| f.exact_exchange)
    }
}

impl std::fmt::Debug for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{:?}", self.repulsion)?;
        self.functional.map_or(Ok(()), |x| write!(f, " {x}"))
    }
}

/// How the repulsion of the electrons, J and K, is computed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Repulsion {
    /// Exact two-electron integrals (up to screening at the accuracy level's threshold).
    Exact,
    /// Density-fitted J and K with the Coulomb metric (auxiliary basis `JKFIT`).
    Fitted,
    /// Density-fitted J, K with one electron on a grid.
    Seminumerical,
    /// Exact J, K with one electron on a grid.
    ExactSeminumerical,
}

impl Repulsion {
    /// In results.
    pub fn name(self) -> &'static str {
        match self {
            Repulsion::Exact => "exact",
            Repulsion::Fitted => "fitted",
            Repulsion::Seminumerical => "seminumerical",
            Repulsion::ExactSeminumerical => "exact_seminumerical",
        }
    }

    /// With K on a grid next to this J.
    pub fn with_exchange_on_grid(self) -> Repulsion {
        match self {
            Repulsion::Exact | Repulsion::ExactSeminumerical => Repulsion::ExactSeminumerical,
            Repulsion::Fitted | Repulsion::Seminumerical => Repulsion::Seminumerical,
        }
    }
}

/// How two-electron integrals are held.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EriLayout {
    /// All unique (ij|kl) with i≥j, k≥l, ij≥kl, packed in that order.
    S8Packed,
    /// Computed on demand by the J/K builders.
    Direct,
    /// Density-fitted three-index integrals.
    Df,
    /// Density fitting with the three-index integrals computed again by every J/K build: only
    /// the auxiliary metric is stored.
    DfDirect,
    /// Density fitting for J (`cached_fraction` of the three-index integrals kept) and grids for
    /// seminumerical K.
    DfGrid,
    /// Hermite expansions of the shell pairs, for exact J without four-index integrals.
    Hermite,
    /// Density fitting for J alone: the metric, and `cached_fraction` of the three-index integrals as they are.
    DfCoulomb,
}

impl EriLayout {
    /// What J and K from such integrals are.
    pub fn repulsion(self) -> Repulsion {
        match self {
            EriLayout::S8Packed | EriLayout::Direct | EriLayout::Hermite => Repulsion::Exact,
            EriLayout::Df | EriLayout::DfDirect | EriLayout::DfCoulomb => Repulsion::Fitted,
            EriLayout::DfGrid => Repulsion::Seminumerical,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct EriShape {
    pub nbf: usize,
    pub layout: EriLayout,
    /// Number of stored values.
    pub values: usize,
    /// Auxiliary functions (fitted layout), else 0.
    pub aux: usize,
    /// Pair work of the significant shell pairs; the work of one pass over all significant
    /// integrals grows with its square.
    pub screened_pair_work: f64,
    /// Share of the significant integrals held in memory (layout Direct); the rest is computed
    /// on demand.
    pub cached_fraction: f64,
    /// Values held in scratch files on disk, not counted in `values`.
    pub disk_values: usize,
    /// Work of the auxiliary basis (fitted layouts): a pass over all three-index integrals takes
    /// about `SECONDS_PER_WORK3 · screened_pair_work · aux_work`.
    pub aux_work: f64,
    /// Points of the coarse and the fine grid, the same for a single one (layout DfGrid), else 0.
    pub points: [usize; 2],
    /// Builds of an SCF on the fine grid (layout DfGrid), else 0.
    pub fine_builds: usize,
    /// The fine grid is good enough for derivatives of the energy (layout DfGrid), else false.
    pub derivatives: bool,
    /// Atoms of the molecule (layout DfGrid), else 0.
    pub natm: usize,
    /// Work of exact J (layout Hermite, `PairSums::hermite`), else 0.
    pub hermite_work: f64,
}

/// The grids of seminumerical K by itself (`integrals::eri_grid::ExchangeGrid`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExchangeGridShape {
    pub nbf: usize,
    pub natm: usize,
    pub screened_pair_work: f64,
    /// Points of the coarse and the fine grid, the same for a single one.
    pub points: [usize; 2],
    /// Builds of an SCF on the fine grid.
    pub fine_builds: usize,
    /// The fine grid is good enough for derivatives of the energy.
    pub derivatives: bool,
}

/// What an SCF keeps, besides kept fitted integrals, for the many products of the orbital Hessian
/// in its stability analysis: less time for more memory.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kept {
    /// The integrals in the orbitals' basis (`hf::jk_df::MoTensor`).
    Whole,
    /// Their blocks with an occupied orbital (`hf::jk_df::occupied_blocks`).
    Blocks,
    /// Nothing: every pass over the integrals makes the blocks again.
    Nothing,
}

/// How much a response to a uniform field holds, each with all before it.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub enum FieldExtent {
    Polarizability,
    /// J − K of the first-order response between all functions.
    Potentials,
    /// The second-order response.
    SecondOrder,
}

/// What is known about a piece of information before it is computed.
#[derive(Clone, Debug, PartialEq)]
pub enum Shape {
    Molecule {
        natm: usize,
        nelec: usize,
        multiplicity: u32,
        reference: Reference,
        /// Nuclear charge of every atom.
        charges: Vec<u32>,
        /// Position of every atom (bohr).
        atoms: Vec<[f64; 3]>,
    },
    /// Basis functions on the atoms; `pair_work` measures the cost of all two-electron
    /// integrals, `screened_pair_work` that of the significant ones.
    /// `screened_pair_functions` counts the function pairs of significant shell pairs.
    Basis {
        nbf: usize,
        nshell: usize,
        lmax: usize,
        /// Σ over shells of primitives × Cartesian functions (the work of a shell on its own).
        work: f64,
        pair_work: f64,
        screened_pair_work: f64,
        screened_pair_functions: f64,
        /// Work measure of exact J without four-index integrals (`PairSums::hermite`).
        hermite_work: f64,
        /// Per atom: how far its integration grid must extend (bohr, `Basis::reach`).
        reach: Vec<f64>,
        /// Per atom: its smallest exponent.
        widest: Vec<f64>,
        /// For what these sums do not tell.
        functions: crate::integrals::Functions,
    },
    Mat {
        n: usize,
    },
    Eri(EriShape),
    Orthogonalizer {
        nbf: usize,
        nmo: usize,
    },
    /// A density together with the SCF iterations expected when starting from it. `rank` is its own,
    /// `nocc` that of the densities of these iterations.
    Density {
        nbf: usize,
        nocc: usize,
        rank: usize,
        scf_iterations: usize,
    },
    Jk {
        nbf: usize,
    },
    /// `nocc`: occupied orbitals, those of the α electrons in an open shell.
    Scf {
        nbf: usize,
        nmo: usize,
        nocc: usize,
        model: Model,
        reference: Reference,
        kept: Kept,
        /// The reaction field it carries, in a solvent.
        field: Option<crate::solvent::field::FieldShape>,
    },
    Gradient {
        natm: usize,
        model: Model,
    },
    Hessian {
        natm: usize,
        model: Model,
    },
    Conditions,
    Functional(&'static Functional),
    ExchangeGrid(ExchangeGridShape),
    /// The work on the grid, and on the coarse one that comes with it if there is one.
    XcGrid(crate::xc::plan::Work, Option<crate::xc::plan::Work>),
    /// `occupied`: orbitals of every channel; `builds`: evaluations to expect in an SCF, the first of them from a
    /// density matrix, or answers to changes of the density in a response, `together` of them at once.
    Electrons {
        nbf: usize,
        occupied: Vec<usize>,
        builds: usize,
        together: usize,
    },
    Xc {
        nbf: usize,
        channels: usize,
    },
    XcGradient,
    /// The derivatives of the energy of K alone, all of it whatever the share.
    ExchangeGradient,
    XcResponse,
    Solvent(Solvent),
    ReactionField(crate::solvent::field::FieldShape),
    /// So many.
    Points(usize),
    StatesWanted(crate::hf::excited::Wanted),
    Followed,
    RelaxedState {
        nbf: usize,
        nocc: usize,
        channels: usize,
        model: Model,
    },
    MagneticField {
        nbf: usize,
        excitations: usize,
        model: Model,
    },
    MagneticResponse {
        excitations: usize,
        model: Model,
    },
    NmrStandards,
    /// Wavelengths.
    Light(usize),
    /// Numbers kept.
    DynamicResponse {
        numbers: usize,
        model: Model,
    },
    FieldResponse {
        nbf: usize,
        nmo: usize,
        nocc: usize,
        channels: usize,
        model: Model,
        extent: FieldExtent,
    },
    /// A property of `numbers` values.
    Property {
        numbers: usize,
        model: Model,
    },
}

impl Shape {
    /// Memory a value of this shape occupies while it is kept for later steps.
    pub fn bytes(&self) -> u64 {
        let mat = |r: usize, c: usize| (r * c * 8) as u64;
        match self {
            Shape::Molecule { natm, .. } => (*natm * 64) as u64,
            Shape::Basis { nshell, .. } => (*nshell * 256) as u64,
            Shape::Mat { n } => mat(*n, *n),
            Shape::Eri(e) => (e.values * 8) as u64,
            Shape::Orthogonalizer { nbf, nmo } => mat(*nbf, *nmo),
            Shape::Density { nbf, .. } => mat(*nbf, *nbf),
            Shape::Jk { nbf } => 2 * mat(*nbf, *nbf),
            Shape::Scf { nbf, nmo, field, .. } => mat(*nbf, *nmo) + (*nmo * 8) as u64 + field.map_or(0, |f| f.bytes()),
            Shape::Gradient { natm, .. } => (*natm * 24) as u64,
            Shape::Hessian { natm, .. } => mat(3 * natm, 3 * natm),
            Shape::Property { numbers, .. } => (*numbers * 8) as u64,
            Shape::Conditions => 16,
            Shape::XcGradient | Shape::ExchangeGradient | Shape::XcResponse => 0,
            Shape::Functional(_) | Shape::Solvent(_) => 0,
            Shape::XcGrid(work, coarse) => mat(4, (work.points + coarse.map_or(0.0, |c| c.points)) as usize),
            // Points with their weights, and the correction of each grid.
            Shape::ExchangeGrid(g) => mat(4, g.points.iter().sum()) + 2 * mat(g.nbf, g.nbf),
            Shape::Electrons { nbf, occupied, .. } => mat(*nbf, occupied.iter().sum()),
            Shape::Xc { nbf, channels } => mat(channels * nbf, *nbf),
            Shape::ReactionField(f) => f.bytes(),
            Shape::StatesWanted(_) | Shape::Followed => 0,
            // Its matrices over functions, and factors of them; the orbitals over orthogonalized functions.
            Shape::RelaxedState { nbf, nocc, channels, .. } => {
                mat((5 * channels + 2) * nbf, *nbf) + mat(5 * channels * nbf, *nocc)
            }
            Shape::Points(points) => mat(3, *points),
            Shape::Light(wavelengths) => mat(1, *wavelengths),
            Shape::MagneticField { nbf, excitations, .. } => 3 * (mat(*nbf, *nbf) + mat(1, *excitations)),
            Shape::MagneticResponse { excitations, .. } => mat(3, *excitations),
            Shape::NmrStandards => 0,
            Shape::DynamicResponse { numbers, .. } => (*numbers * 8) as u64,
            Shape::FieldResponse { nbf, nmo, nocc, channels, extent, .. } => {
                let first = mat(3 * channels * nmo, *nocc);
                let potentials = mat(3 * channels * nbf, *nbf);
                let second = mat(9 * channels * nbf, *nocc) + mat(6 * nbf, *nbf);
                match extent {
                    FieldExtent::Polarizability => first,
                    FieldExtent::Potentials => first + potentials,
                    FieldExtent::SecondOrder => first + potentials + second,
                }
            }
        }
    }

    /// Disk space a value of this shape occupies in scratch files while it is kept.
    pub fn disk_bytes(&self) -> u64 {
        match self {
            Shape::Eri(e) => e.disk_values as u64 * 8,
            _ => 0,
        }
    }

    /// The energy model of information that belongs to one (SCF solutions and what is made of them).
    pub fn model(&self) -> Option<Model> {
        match self {
            Shape::Scf { model, .. }
            | Shape::Gradient { model, .. }
            | Shape::Hessian { model, .. }
            | Shape::FieldResponse { model, .. }
            | Shape::RelaxedState { model, .. }
            | Shape::MagneticField { model, .. }
            | Shape::MagneticResponse { model, .. }
            | Shape::DynamicResponse { model, .. }
            | Shape::Property { model, .. } => Some(*model),
            _ => None,
        }
    }

    /// The repulsion of its energy model, or that two-electron integrals give: these serve every method.
    pub fn repulsion(&self) -> Option<Repulsion> {
        match self {
            Shape::Eri(e) => Some(e.layout.repulsion()),
            _ => self.model().map(|m| m.repulsion),
        }
    }
}

pub enum Eri {
    S8Packed(Vec<f64>),
    Direct(crate::integrals::Direct),
    Df(crate::integrals::DfTensor),
    DfDirect(crate::integrals::DfDirect),
    DfGrid(Box<crate::integrals::eri_grid::DfGrid>),
    Hermite(Box<crate::integrals::coulomb::Coulomb>),
    DfCoulomb(crate::integrals::DfDirect),
}

/// The antisymmetric matrix U Wᵀ − W Uᵀ, in place of a density: it has no J, and an antisymmetric K.
pub struct Antisymmetric {
    pub u: Mat<f64>,
    pub w: Mat<f64>,
}

impl Antisymmetric {
    pub fn matrix(&self) -> Mat<f64> {
        let uw = &self.u * self.w.transpose();
        &uw - uw.transpose()
    }
}

/// A piece of information.
pub enum Value {
    Molecule(Molecule),
    Basis(Basis),
    Mat(Mat<f64>),
    Eri(Eri),
    /// Taken by the J/K builds as a density, and by nothing else.
    Antisymmetric(Antisymmetric),
    /// First densities of an SCF, from solutions at other geometries.
    Guess(crate::hf::Guess),
    Jk {
        j: Mat<f64>,
        k: Mat<f64>,
    },
    Scf(Box<ScfResult>),
    /// Energy and its gradient (hartree/bohr), one row per atom.
    Gradient {
        energy: f64,
        gradient: Vec<[f64; 3]>,
        model: Model,
    },
    /// Energy and the Hessian (hartree/bohr², coordinates 3·atom + direction), and what its response also gives.
    Hessian {
        energy: f64,
        hessian: Mat<f64>,
        /// Derivatives of the dipole moment, 3N × 3.
        dipole: Mat<f64>,
        model: Model,
    },
    Property(Property, Model),
    Conditions(Conditions),
    Functional(&'static Functional),
    ExchangeGrid(Box<crate::integrals::eri_grid::ExchangeGrid>),
    XcGrid(std::sync::Arc<crate::xc::matrices::Points>),
    Electrons(crate::xc::matrices::Held),
    Xc(crate::xc::matrices::Xc),
    /// By every coordinate of the nuclei, 3·atom + direction.
    XcGradient(Vec<f64>),
    ExchangeGradient(crate::hf::snk_derivs::Gradient),
    XcResponse(std::sync::Arc<dyn crate::ks::XcKernel>),
    Solvent(Solvent),
    ReactionField(std::sync::Arc<crate::solvent::field::ReactionField>),
    /// In bohr.
    Points(Vec<[f64; 3]>),
    FieldResponse(Box<crate::hf::field::FieldResponse>),
    StatesWanted(crate::hf::excited::Wanted),
    Followed(crate::hf::excited::follow::Followed),
    RelaxedState(Box<crate::hf::excited::gradient::RelaxedState>),
    Light(crate::prop::Light),
    MagneticField(Box<crate::hf::magnetic::MagneticField>),
    MagneticResponse(Box<crate::hf::excited::magnetic_response::MagneticResponse>),
    NmrStandards(crate::prop::Standards),
    DynamicResponse(Box<crate::hf::excited::dynamic::DynamicResponse>),
}

impl Value {
    pub fn molecule(&self) -> &Molecule {
        match self {
            Value::Molecule(m) => m,
            _ => panic!("planner bug: expected a molecule"),
        }
    }

    pub fn basis(&self) -> &Basis {
        match self {
            Value::Basis(b) => b,
            _ => panic!("planner bug: expected a basis"),
        }
    }

    pub fn mat(&self) -> &Mat<f64> {
        match self {
            Value::Mat(m) => m,
            _ => panic!("planner bug: expected a matrix"),
        }
    }

    pub fn jk(&self) -> (&Mat<f64>, &Mat<f64>) {
        match self {
            Value::Jk { j, k } => (j, k),
            _ => panic!("planner bug: expected J and K"),
        }
    }

    /// The energy model of a computed value that belongs to one (see [`Shape::model`]).
    pub fn model(&self) -> Option<Model> {
        match self {
            Value::Scf(r) => Some(r.model),
            Value::Gradient { model, .. } | Value::Hessian { model, .. } | Value::Property(_, model) => Some(*model),
            Value::FieldResponse(r) => Some(r.model),
            Value::RelaxedState(r) => Some(r.model),
            Value::MagneticField(r) => Some(r.model),
            Value::MagneticResponse(r) => Some(r.model),
            Value::DynamicResponse(r) => Some(r.model),
            _ => None,
        }
    }

    /// See [`Shape::repulsion`].
    pub fn repulsion(&self) -> Option<Repulsion> {
        match self {
            Value::Eri(Eri::S8Packed(_) | Eri::Direct(_) | Eri::Hermite(_)) => Some(Repulsion::Exact),
            Value::Eri(Eri::Df(_) | Eri::DfDirect(_) | Eri::DfCoulomb(_)) => Some(Repulsion::Fitted),
            Value::Eri(Eri::DfGrid(_)) => Some(Repulsion::Seminumerical),
            _ => self.model().map(|m| m.repulsion),
        }
    }

    /// Shape of a value that is given rather than planned.
    pub fn shape(&self) -> Shape {
        match self {
            Value::Molecule(m) => Shape::Molecule {
                natm: m.natm(),
                nelec: m.nelec(),
                multiplicity: m.multiplicity,
                reference: m.reference,
                charges: m.charges(),
                atoms: m.coords_bohr.clone(),
            },
            Value::Basis(b) => {
                let pairs = b.pair_sums();
                Shape::Basis {
                    widest: b.widest(),
                    reach: b.reach(),
                    nbf: b.nbf,
                    nshell: b.shells.len(),
                    lmax: b.lmax(),
                    work: b.work(),
                    pair_work: b.pair_work(),
                    screened_pair_work: pairs.work,
                    screened_pair_functions: pairs.functions,
                    hermite_work: pairs.hermite,
                    functions: b.clone().into(),
                }
            }
            Value::Mat(m) => Shape::Mat { n: m.nrows() },
            Value::Eri(Eri::S8Packed(v)) => {
                let npair = ((8 * v.len() + 1) as f64).sqrt() as usize / 2;
                let nbf = ((8 * npair + 1) as f64).sqrt() as usize / 2;
                Shape::Eri(EriShape {
                    nbf,
                    layout: EriLayout::S8Packed,
                    values: v.len(),
                    aux: 0,
                    screened_pair_work: 0.0,
                    cached_fraction: 1.0,
                    disk_values: 0,
                    aux_work: 0.0,
                    points: [0; 2],
                    fine_builds: 0,
                    derivatives: false,
                    natm: 0,
                    hermite_work: 0.0,
                })
            }
            Value::Eri(Eri::Direct(d)) => Shape::Eri(EriShape {
                nbf: d.nbf(),
                layout: EriLayout::Direct,
                values: d.cached_values(),
                aux: 0,
                screened_pair_work: 0.0,
                cached_fraction: d.cached_fraction(),
                disk_values: 0,
                aux_work: 0.0,
                points: [0; 2],
                fine_builds: 0,
                derivatives: false,
                natm: 0,
                hermite_work: 0.0,
            }),
            Value::Eri(Eri::DfGrid(t)) => Shape::Eri(EriShape {
                layout: EriLayout::DfGrid,
                values: t.df.stored_values() + t.df.naux * t.df.naux + 2 * t.df.basis.nbf * t.df.basis.nbf,
                points: t.k.points(),
                fine_builds: t.k.fine_builds,
                derivatives: t.k.derivatives,
                ..crate::integrals::eri_df_direct_shape(t.df.basis.nbf, t.df.naux, 0.0, 0.0)
            }),
            Value::Eri(Eri::Hermite(t)) => Shape::Eri(crate::ks::integrals::hermite_shape(t.functions(), 0.0, 0.0)),
            Value::Eri(Eri::DfCoulomb(t)) => {
                Shape::Eri(crate::ks::integrals::fitted_shape(t.basis.nbf, t.naux, [0.0; 2], t.stored_values(), 1.0))
            }
            Value::Eri(Eri::DfDirect(t)) => {
                Shape::Eri(crate::integrals::eri_df_direct_shape(t.basis.nbf, t.naux, 0.0, 0.0))
            }
            Value::Eri(Eri::Df(t)) => Shape::Eri(EriShape {
                values: t.b.len(),
                disk_values: t.disk.as_ref().map_or(0, |d| d.len()),
                ..crate::integrals::eri_df_shape(t.nbf, t.naux, t.pairs.len(), 0.0, 0.0)
            }),
            Value::Antisymmetric(a) => {
                let (nbf, rank) = (a.u.nrows(), 2 * a.u.ncols());
                Shape::Density { nbf, nocc: rank, rank, scf_iterations: 1 }
            }
            Value::Guess(g) => Shape::Density {
                nbf: g.densities[0].nrows(),
                nocc: g.nocc,
                rank: g.nocc,
                scf_iterations: crate::hf::RESTARTED_ITERATIONS,
            },
            Value::Jk { j, .. } => Shape::Jk { nbf: j.nrows() },
            Value::Scf(r) => Shape::Scf {
                nbf: r.mo_coeff.nrows(),
                nmo: r.mo_coeff.ncols(),
                nocc: r.nocc,
                model: r.model,
                reference: r.reference,
                kept: Kept::Nothing,
                field: r.solvent.as_ref().map(|s| s.field.shape()),
            },
            Value::Gradient { gradient, model, .. } => Shape::Gradient { natm: gradient.len(), model: *model },
            Value::Hessian { hessian, model, .. } => Shape::Hessian { natm: hessian.nrows() / 3, model: *model },
            Value::Conditions(_) => Shape::Conditions,
            Value::Functional(f) => Shape::Functional(f),
            Value::XcGrid(p) => Shape::XcGrid(p.work(), p.coarse.as_ref().map(|c| c.work())),
            Value::Electrons(e) => Shape::Electrons {
                nbf: e.functions(),
                occupied: e.occupied(),
                builds: crate::hf::RESTARTED_ITERATIONS,
                together: 1,
            },
            Value::ExchangeGrid(g) => Shape::ExchangeGrid(g.shape()),
            Value::XcGradient(_) => Shape::XcGradient,
            Value::ExchangeGradient(_) => Shape::ExchangeGradient,
            Value::XcResponse(_) => Shape::XcResponse,
            Value::Xc(xc) => Shape::Xc { nbf: xc.potentials[0].nrows(), channels: xc.potentials.len() },
            Value::Solvent(s) => Shape::Solvent(*s),
            Value::ReactionField(f) => Shape::ReactionField(f.shape()),
            Value::StatesWanted(w) => Shape::StatesWanted(*w),
            Value::Points(p) => Shape::Points(p.len()),
            Value::Light(l) => Shape::Light(l.wavelengths.len()),
            Value::NmrStandards(_) => Shape::NmrStandards,
            Value::Followed(_) => Shape::Followed,
            Value::MagneticField(f) => f.shape(),
            Value::Property(..)
            | Value::FieldResponse(_)
            | Value::RelaxedState(_)
            | Value::MagneticResponse(_)
            | Value::DynamicResponse(_) => {
                unreachable!("no plan starts from a property")
            }
        }
    }

    /// Machine-readable result.
    pub fn to_json(&self) -> Json {
        match self {
            Value::Scf(r) => {
                let mut j = json!({
                    "kind": "scf",
                    "reference": r.reference.name(r.model.theory()),
                    "energy": r.energy,
                    "one_electron_energy": r.e_one,
                    "two_electron_energy": r.e_two,
                    "nuclear_repulsion_energy": r.enuc,
                    "iterations": r.iterations,
                    "nocc": r.nocc,
                    "mo_energies": r.mo_energy,
                    "model": r.model.repulsion.name(),
                });
                if let Some(f) = r.model.functional {
                    j["functional"] = f.to_string().into();
                }
                if let Some(s) = &r.solvent {
                    j["solvent_electrostatic_energy"] = s.electrostatic.into();
                    j["solvent_cds_energy"] = s.field.cds.into();
                }
                if r.reference != Reference::Restricted {
                    j["nalpha"] = r.nalpha.into();
                    j["nbeta"] = r.nbeta.into();
                    j["s2"] = r.s2.into();
                }
                if let Some((eb, _)) = &r.beta {
                    j["mo_energies_beta"] = json!(eb);
                }
                j
            }
            Value::Gradient { energy, gradient, model } => json!({
                "kind": "forces",
                "energy": energy,
                "model": model.repulsion.name(),
                "gradient": gradient,
                "forces": gradient.iter().map(|g| g.map(|x| -x)).collect::<Vec<_>>(),
            }),
            Value::Hessian { energy, hessian, dipole, model } => json!({
                "kind": "hessian",
                "energy": energy,
                "model": model.repulsion.name(),
                "hessian": (0..hessian.nrows()).map(|i| (0..hessian.ncols()).map(|j| hessian[(i, j)]).collect::<Vec<_>>()).collect::<Vec<_>>(),
                "dipole_derivatives": (0..dipole.nrows()).map(|i| [0, 1, 2].map(|k| dipole[(i, k)])).collect::<Vec<_>>(),
            }),
            other => json!({ "kind": format!("{:?}", other.kind()) }),
        }
    }

    fn kind(&self) -> &'static str {
        match self {
            Value::Molecule(_) => "Molecule",
            Value::Basis(_) => "Basis",
            Value::Mat(_) => "Mat",
            Value::Eri(_) => "Eri",
            Value::Antisymmetric(_) | Value::Guess(_) => "Density",
            Value::Jk { .. } => "Jk",
            Value::Scf(_) => "Scf",
            Value::Gradient { .. } => "Gradient",
            Value::Hessian { .. } => "Hessian",
            Value::Property(..) => "Property",
            Value::Conditions(_) => "Conditions",
            Value::Functional(_) => "Functional",
            Value::XcGrid(_) => "XcGrid",
            Value::ExchangeGrid(_) => "ExchangeGrid",
            Value::Electrons(_) => "Electrons",
            Value::Xc(_) => "Xc",
            Value::XcGradient(_) => "XcGradient",
            Value::ExchangeGradient(_) => "ExchangeGradient",
            Value::XcResponse(_) => "XcResponse",
            Value::Solvent(_) => "Solvent",
            Value::ReactionField(_) => "ReactionField",
            Value::StatesWanted(_) => "StatesWanted",
            Value::Followed(_) => "Followed",
            Value::RelaxedState(_) => "RelaxedState",
            Value::Points(_) => "Points",
            Value::Light(_) => "Light",
            Value::MagneticField(_) => "MagneticField",
            Value::MagneticResponse(_) => "MagneticResponse",
            Value::NmrStandards(_) => "NmrStandards",
            Value::DynamicResponse(_) => "DynamicResponse",
            Value::FieldResponse(_) => "FieldResponse",
        }
    }
}

/// Predicted cost of an edge or plan. The memory of an edge is its peak while it runs, its output
/// included; the memory of a plan adds the values that are kept for later steps (see
/// [`Plan::cost`]). Disk space (scratch files in the current directory) is counted the same way.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Estimate {
    pub time_s: f64,
    pub memory_bytes: u64,
    pub disk_bytes: u64,
}

impl Estimate {
    /// Sequential composition: times add, peak memory and disk are the larger ones.
    pub fn then(self, o: Estimate) -> Estimate {
        Estimate {
            time_s: self.time_s + o.time_s,
            memory_bytes: self.memory_bytes.max(o.memory_bytes),
            disk_bytes: self.disk_bytes.max(o.disk_bytes),
        }
    }

    /// The same work repeated `n` times.
    pub fn times(self, n: usize) -> Estimate {
        Estimate { time_s: self.time_s * n as f64, ..self }
    }
}

/// The global accuracy level, named by intent. Every threshold is derived from it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Accuracy {
    /// Spectroscopic accuracy: tight thresholds, e.g. for frequencies and spectra.
    Spectroscopic,
    /// Chemical accuracy: reaction and conformer energies.
    Chemical,
    /// Screening: ranking many candidates quickly.
    Screening,
}

impl Accuracy {
    /// Largest allowed element of the orthogonalized SCF commutator. The energy error is roughly
    /// its square.
    pub fn scf_gradient(&self) -> f64 {
        match self {
            Accuracy::Spectroscopic => 1e-8,
            Accuracy::Chemical => 1e-6,
            Accuracy::Screening => 1e-5,
        }
    }

    /// Integral screening: contributions (bound × density) below this are skipped.
    pub fn integral_threshold(&self) -> f64 {
        match self {
            Accuracy::Spectroscopic => 1e-13,
            Accuracy::Chemical => 1e-11,
            Accuracy::Screening => 1e-9,
        }
    }
}

/// Which edges the user forces or forbids. A forced edge must be used, and no other edge connecting
/// the same nodes may be used. Replaying a plan forces all of its edges.
#[derive(Clone, Debug, Default)]
pub struct Steering {
    pub force: Vec<String>,
    pub forbid: Vec<String>,
}

/// An algorithm: consumes input nodes, produces one output node. Edges are shared with the cores
/// a plan runs on.
pub trait Edge: Sync {
    fn id(&self) -> &'static str;
    fn inputs(&self) -> &'static [Kind];
    fn output(&self) -> Kind;
    /// The inputs with a solvent around the molecule; `None` if the edge cannot be used then. An edge whose output a
    /// solvent changes ([`Kind::feels_solvent`]), or that computes such things inside, has to say itself that it takes
    /// the solvent into account, and what it needs for that: a result of the gas phase must never pass for one in
    /// solvent. In [`Edge::estimate`] and [`Edge::run`] the inputs are these.
    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> {
        let feels = self.output().feels_solvent() || !self.inner().is_empty();
        if feels { None } else { Some(self.inputs()) }
    }
    /// Whether the edge makes something of, or for, energies with this functional: by default whatever it is given. Those
    /// that only serve functionals with or without exact exchange say so here, and take no part in plans for others.
    fn takes(&self, _functional: &Functional) -> bool {
        true
    }
    /// Kinds a composite edge produces in inner sub-problems (e.g. J/K once per SCF iteration),
    /// planned with [`PlanCtx::subplan`]. Declared so the network can be drawn without running
    /// cost models; the planner refuses undeclared sub-problems.
    fn inner(&self) -> &'static [Kind] {
        &[]
    }
    /// Predicted cost and output shape for the given input shapes; `None` if not applicable.
    /// Composite edges plan their inner steps with [`PlanCtx::subplan`].
    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)>;
    /// Alternative ways to run, each with its cost and output shape (e.g. how much of a large
    /// output stays in memory and how much goes to disk). The planner picks one; `run` finds the
    /// choice in [`RunCtx::shape`]. They share the edge's inner plans. By default the one way of [`Edge::estimate`].
    fn variants(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Vec<(Estimate, Shape)> {
        self.estimate(inputs, ctx).into_iter().collect()
    }
    /// Do the work. Composite edges run their inner steps with [`RunCtx::run_sub`].
    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String>;
}
