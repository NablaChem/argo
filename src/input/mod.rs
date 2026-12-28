//! Input: reads the input file into a [`Request`], or says everything that is wrong with it. What it is
//! meant to be is described in `intent.md`; the syntax is declared in `syntax.rs`.

mod field;
mod isotopes;
mod molecule;
mod syntax;
#[cfg(test)]
mod tests;
mod toml;
#[cfg(test)]
mod toml_tests;
mod values;

use std::path::Path;

pub use field::{About, Problem, Problems};
use field::{Checked, Field, Reading, name_of};
pub(crate) use field::{NOT_YET, unknown};
pub use molecule::{Molecule, Reference, Theory, atomic_number};
pub use syntax::{EXAMPLE, PARAMETERS, PLANNED, PROPERTIES, Property};
use values::{Nothing, Requested, System};

use crate::hf::excited::{Spins, Wanted};
use crate::opt::{Constraint, Convergence, Internal};
use crate::planner::{Accuracy, Kind, Steering, Value};
use crate::prop::{Conditions, pressure_of_one_molar};

/// Ångström per bohr (CODATA 2018).
pub const ANGSTROM_PER_BOHR: f64 = 0.529177210903;

/// A requested optimization of the geometry.
#[derive(Clone, Debug, PartialEq)]
pub struct Geometry {
    pub convergence: Convergence,
    pub constraints: Vec<Constraint>,
    /// The excited state to optimize, by its number at the start (from 1); none: the ground state.
    pub state: Option<usize>,
}

impl Geometry {
    pub fn convergence_name(&self) -> &'static str {
        name_of(self.convergence)
    }
}

/// Everything the planner needs from the user.
#[derive(Clone, Debug)]
pub struct Request {
    pub method: String,
    /// Of Kohn-Sham, as given.
    pub functional_given: Option<crate::xc::Mix>,
    /// What it means. (None: Hartree-Fock.)
    pub functional: Option<&'static crate::xc::Functional>,
    pub basis: String,
    pub accuracy: Accuracy,
    /// The energy first.
    pub properties: Vec<&'static Property>,
    /// Of the thermochemistry.
    pub conditions: Conditions,
    /// Of the electrostatic potential (bohr).
    pub points: Vec<[f64; 3]>,
    /// Of the optical rotation.
    pub light: crate::prop::Light,
    /// Of the NMR shifts.
    pub standards: crate::prop::Standards,
    pub excited: Option<Wanted>,
    /// Around the molecule, if anything is.
    pub solvent: Option<&'static crate::solvent::Solvent>,
    /// Optimize the geometry first.
    pub geometry: Option<Geometry>,
    pub molecule: Molecule,
    pub steering: Steering,
    /// Fields whose defaults are a guess about the molecule, and were taken.
    pub assumed: Vec<&'static str>,
}

impl Request {
    /// The network of the planner that serves it.
    pub fn theory(&self) -> Theory {
        if self.functional.is_some() { Theory::KohnSham } else { Theory::HartreeFock }
    }

    /// The given nodes of the plan: the molecule, its basis functions and, where the fitting set
    /// covers every element, the auxiliary basis for density fitting.
    pub fn given(&self) -> Result<Vec<(Kind, Value)>, String> {
        use crate::integrals::{Basis, aux_name};
        let basis = Basis::new(&self.molecule, &self.basis)?;
        let mut given =
            vec![(Kind::Molecule, Value::Molecule(self.molecule.clone())), (Kind::Basis, Value::Basis(basis))];
        if let Ok(aux) = Basis::new(&self.molecule, &aux_name(&self.basis)) {
            given.push((Kind::AuxBasis, Value::Basis(aux)));
        }
        if self.targets().contains(&Kind::Thermochemistry) {
            given.push((Kind::Conditions, Value::Conditions(self.conditions)));
        }
        if self.targets().contains(&Kind::ElectrostaticPotential) {
            given.push((Kind::Points, Value::Points(self.points.clone())));
        }
        if self.targets().contains(&Kind::OpticalRotation) {
            given.push((Kind::Light, Value::Light(self.light.clone())));
        }
        if self.targets().contains(&Kind::NmrShieldings) {
            // (The table is from Hartree-Fock.)
            let standards = match self.theory() {
                Theory::HartreeFock => self.standards.with_table(&self.basis, self.solvent.is_some()),
                Theory::KohnSham => self.standards.clone(),
            };
            given.push((Kind::NmrStandards, Value::NmrStandards(standards)));
        }
        given.extend(self.functional.map(|f| (Kind::Functional, Value::Functional(f))));
        given.extend(self.solvent.map(|s| (Kind::Solvent, Value::Solvent(*s))));
        given.extend(self.excited.map(|w| (Kind::StatesWanted, Value::StatesWanted(w))));
        Ok(given)
    }

    /// Planner targets, each once.
    pub fn targets(&self) -> Vec<Kind> {
        let mut targets = Vec::new();
        for kind in self.properties.iter().map(|p| p.target.expect("only available properties are requested")) {
            if !targets.contains(&kind) {
                targets.push(kind);
            }
        }
        targets.extend(self.excited.map(|_| Kind::ExcitedStates));
        targets
    }

    /// What was understood, for people to check: with what was assumed, and constraints with elements and
    /// present values.
    pub fn summary(&self) -> String {
        let m = &self.molecule;
        let given = |field: &str| if self.assumed.contains(&field) { " (assumed)" } else { "" };
        let mut out = format!(
            "  {} with basis {}, accuracy {}\n  {} atoms, {} electrons, charge {}{}, multiplicity {}{}",
            m.reference.name(self.theory()),
            self.basis,
            self.accuracy_name(),
            m.natm(),
            m.nelec(),
            m.charge,
            given("molecule.charge"),
            m.multiplicity,
            given("molecule.multiplicity"),
        );
        if let Some(f) = self.functional {
            out += &format!("\n  functional {f}");
            if let Some(part) = f.missing() {
                out += &format!(", without {part}");
            }
        }
        if let Some(s) = self.solvent {
            out += &format!("\n  in {}", s.name);
        }
        if let Some(g) = &self.geometry {
            let of = g.state.map_or(String::new(), |n| format!(" of excited state {n}"));
            out += &format!("\n  optimization to a minimum{of}, convergence {}", g.convergence_name());
            let x = m.coords_bohr.concat();
            for c in &g.constraints {
                let atoms: Vec<String> = c.what.atoms().iter().map(|&a| format!("{}{a}", m.symbols[a])).collect();
                let (scale, unit) = c.what.unit();
                out += &format!("\n    {} {}: {:.4}", c.what.name(), atoms.join("-"), scale * c.what.value(&x));
                out += &c.target.map_or(String::new(), |t| format!(" -> {:.4}", scale * t));
                out += &format!(" {unit}{}", if c.target.is_none() { ", held" } else { "" });
            }
        }
        let names: Vec<&str> = self.properties.iter().map(|p| p.name).collect();
        out + &format!("\n  properties: {}", names.join(", "))
    }

    pub fn accuracy_name(&self) -> &'static str {
        name_of(self.accuracy)
    }
}

/// The excited states asked for by the section `node`, if the reference has them.
fn wanted_states(
    states: &syntax::ExcitedStates,
    node: &toml::Node,
    reference: Reference,
    r: &mut Reading,
) -> Option<Wanted> {
    let spins = match (reference, states.spin) {
        (Reference::Restricted, spin) => spin.unwrap_or(Spins::Singlet),
        (Reference::Unrestricted, None) => Spins::Mixed,
        (Reference::Unrestricted, Some(_)) => {
            let toml::Value::Table(t) = &node.value else { unreachable!("a section is a table") };
            let message = "states of unrestricted orbitals are no pure singlets or triplets: leave it out, or use \
                           method \"rhf\" for a closed shell";
            return r.fail(t.get("spin").unwrap_or(node), "excited_states.spin", message);
        }
        (Reference::RestrictedOpen, _) => {
            let message = "not defined for restricted open shells (ROHF): use method \"uhf\"";
            return r.fail(node, "excited_states", message);
        }
    };
    Some(Wanted { method: states.method, count: states.count.0, spins, speed: crate::solvent::Speed::Optical })
}

/// Everything about the fields of an input.
pub fn fields() -> Vec<About> {
    <syntax::Input as Field<Nothing>>::fields()
}

/// Reads and checks an input file. Files named in it are found from its directory.
pub fn read(path: &Path) -> Result<Request, Problems> {
    let whole = |message: String| {
        let mut p = Problems::default();
        p.add(toml::At::default(), "", message);
        p
    };
    let bytes = std::fs::read(path).map_err(|e| whole(format!("cannot read the file: {e}")))?;
    let text = String::from_utf8(bytes).map_err(|_| whole("not a text file (UTF-8)".into()))?;
    parse_from(&text, path.parent().unwrap_or(Path::new("")))
}

/// Reads and checks the text of an input. Files named in it are found from the working directory.
pub fn parse(text: &str) -> Result<Request, Problems> {
    parse_from(text, Path::new(""))
}

fn parse_from(text: &str, directory: &Path) -> Result<Request, Problems> {
    let (root, errors) = toml::parse(text);
    let mut r = Reading { problems: Problems::default(), directory, broken: !errors.is_empty() };
    for (at, message) in errors {
        r.problems.add(at, "", message);
    }
    let node = toml::Node { value: toml::Value::Table(root), at: toml::At { line: 1, column: 1 } };
    let request = syntax::Input::read(&node, "", &Nothing, &mut r).and_then(|input| request(&node, input, &mut r));
    r.problems.0.sort_by_key(|p| p.at);
    match request {
        Some(request) if r.problems.0.is_empty() => Ok(request),
        _ => Err(r.problems),
    }
}

/// The checks that need more than one field, and the request if all is well.
fn request(root: &toml::Node, input: syntax::Input, r: &mut Reading) -> Option<Request> {
    let molecule = input.molecule.0;
    let xyz = molecule.as_ref().and_then(|m| m.xyz.0.clone());
    let system = System { atoms: xyz.as_ref().map(|x| x.symbols.len()) };
    let geometry = input.optimize.map(|o| {
        let read = o.read_with(&system, r)?;
        let constraints = constraints(&read, o.node(), &system, r)?;
        Some(Geometry { convergence: read.convergence, constraints, state: read.state.map(|s| s.0) })
    });

    let mut assumed = Vec::new();
    // Where to report what is wrong with the molecule: the field if there is one.
    let place = |fields: &[&str]| {
        let toml::Value::Table(t) = &root.value else { unreachable!("the root is a table") };
        let section = t.get("molecule")?;
        let toml::Value::Table(m) = &section.value else { return None };
        fields.iter().find_map(|f| Some((m.get(f)?.clone(), format!("molecule.{f}"))))
    };
    let (basis, molecule, xyz) = (input.basis.0, molecule?, xyz?);
    let charge = molecule.charge.0?;
    let electrons = xyz.symbols.iter().filter_map(|s| atomic_number(s)).map(i64::from).sum::<i64>() - i64::from(charge);
    let multiplicity = match molecule.multiplicity {
        Some(Checked(m)) => m?.0,
        None => {
            assumed.push("molecule.multiplicity");
            1 + electrons.rem_euclid(2) as u32
        }
    };
    if place(&["charge"]).is_none() {
        assumed.insert(0, "molecule.charge");
    }
    // (The basis does not matter for these checks.)
    let name = basis.as_ref().map_or(String::new(), |b| b.0.clone());
    let made = Molecule::new(xyz.symbols, xyz.coords_bohr, charge, multiplicity, name.clone());
    let molecule = match made {
        Ok(m) => m.with_isotopes(xyz.isotopes),
        Err(e) => {
            let fields: &[&str] = if electrons < 0 { &["charge"] } else { &["multiplicity", "charge", "xyz"] };
            let (node, key) = place(fields)?;
            return r.fail(&node, &key, e);
        }
    };
    if basis.is_some()
        && let Err(e) = crate::integrals::Basis::new(&molecule, &name)
        && let toml::Value::Table(t) = &root.value
        && let Some(node) = t.get("basis")
    {
        return r.fail(node, "basis", e);
    }

    let solvent = input.environment.0?.solvent.map(|s| s.0);
    let Requested { mut properties, conditions, points, light, standards } = input.properties.0?;
    let conditions = {
        let usual = Conditions::default();
        let temperature = conditions.0.unwrap_or(usual.temperature);
        // (The standard state of solutions is 1 mol/L.)
        let standard = if solvent.is_some() { pressure_of_one_molar(temperature) } else { usual.pressure };
        Conditions { temperature, pressure: conditions.1.unwrap_or(standard) }
    };
    properties.retain(|p| p.name != PROPERTIES[0].name);
    properties.insert(0, &PROPERTIES[0]);
    let functional = match (Theory::of(input.method.0?.0), input.functional) {
        (Theory::KohnSham, None) => {
            let toml::Value::Table(t) = &root.value else { unreachable!("the root is a table") };
            let message = "missing: the Kohn-Sham methods need a functional, such as functional = \"pbe\"";
            return r.fail(t.get("method").expect("it was read"), "functional", message);
        }
        (Theory::HartreeFock, Some(_)) => {
            let toml::Value::Table(t) = &root.value else { unreachable!("the root is a table") };
            let message = "Hartree-Fock has none: leave it out, or use method \"ks\"";
            return r.fail(t.get("functional").expect("it was read"), "functional", message);
        }
        (_, functional) => functional,
    };
    let (method, geometry) = (input.method.0?.0, geometry.map_or(Some(None), |g| g.map(Some))?);
    let molecule = molecule.with_method(method).expect("the method is known");
    let asked = |kind| properties.iter().find(|p| p.target == Some(kind)).map(|p| p.name);
    let impossible = match molecule.reference {
        Reference::RestrictedOpen => asked(Kind::OpticalRotation)
            .map(|name| (name, "not defined for restricted open shells (ROHF): use method \"uhf\"")),
        _ => None,
    };
    let without = if solvent.is_none() { asked(Kind::SolvationFreeEnergy) } else { None };
    let message = "say in environment.solvent what the molecule is solvated in";
    if let Some((name, message)) = impossible.or(without.map(|name| (name, message))) {
        let toml::Value::Table(t) = &root.value else { unreachable!("the root is a table") };
        let node = t.get("properties").expect("it was read");
        let node = if let toml::Value::Table(p) = &node.value { p.get(name) } else { None }.unwrap_or(node);
        return r.fail(node, &format!("properties.{name}"), message);
    }
    let excited = match input.excited_states {
        Some(states) => {
            let toml::Value::Table(t) = &root.value else { unreachable!("the root is a table") };
            let node = t.get("excited_states").expect("it was read");
            Some(wanted_states(&states.0?, node, molecule.reference, r)?)
        }
        None => None,
    };
    if let Some(state) = geometry.as_ref().and_then(|g| g.state)
        && state > excited.map_or(0, |e| e.count)
    {
        let field = |t: &toml::Node, name: &str| match &t.value {
            toml::Value::Table(t) => t.get(name).cloned(),
            _ => None,
        };
        let node = field(root, "optimize").and_then(|o| field(&o, "state")).expect("it was read");
        let message = match excited {
            None => "say in [excited_states] how the state is computed".to_string(),
            Some(e) => format!(
                "only the {} lowest states are asked for: raise excited_states.count to at least {state}",
                e.count
            ),
        };
        return r.fail(&node, "optimize.state", message);
    }
    Some(Request {
        method: method.into(),
        functional_given: functional.as_ref().map(|f| f.given.clone()),
        functional: functional.map(|f| f.is),
        basis: basis?.0,
        accuracy: input.accuracy.0?,
        properties,
        conditions,
        points,
        light,
        standards,
        excited,
        solvent,
        geometry,
        molecule,
        steering: Steering::default(),
        assumed,
    })
}

fn constraints(o: &syntax::Optimize, node: &toml::Node, system: &System, r: &mut Reading) -> Option<Vec<Constraint>> {
    let syntax::Target::Minimum = o.target;
    let mut all = Vec::new();
    let mut add = |what, target| all.push(Constraint { what, target });
    for a in &o.fixed_atoms {
        (0..3).for_each(|axis| add(Internal::Component(a.0, axis), None));
    }
    for p in &o.positions {
        add(Internal::Component(p.atom.0, p.axis as usize), p.value.map(|v| v.0 / ANGSTROM_PER_BOHR));
    }
    for d in &o.distances {
        let [i, j] = d.atoms.0;
        add(Internal::Distance(i, j), d.value.map(|v| v.0 / ANGSTROM_PER_BOHR));
    }
    for a in &o.angles {
        let [i, j, k] = a.atoms.0;
        add(Internal::Angle(i, j, k), a.value.map(|v| v.0.to_radians()));
    }
    for d in &o.dihedrals {
        let [i, j, k, l] = d.atoms.0;
        add(Internal::Dihedral(i, j, k, l), d.value.map(|v| v.0.to_radians()));
    }
    let atoms = |c: &Constraint| {
        // i-j-k and k-j-i are the same coordinate.
        let mut a = c.what.atoms();
        if a.first() > a.last() {
            a.reverse();
        }
        (if let Internal::Component(_, axis) = c.what { axis } else { 0 }, a)
    };
    let before = r.problems.0.len();
    for (i, c) in all.iter().enumerate() {
        if all[..i].iter().any(|b| atoms(b) == atoms(c)) {
            let (name, a) = (c.what.name(), c.what.atoms());
            r.problems.add(node.at, "optimize", format!("{name} of {a:?} constrained twice"));
        }
    }
    let held = |atom: usize| (0..3).all(|x| all.iter().any(|c| c.what == Internal::Component(atom, x)));
    if system.atoms.is_some_and(|n| (0..n).all(held)) {
        r.problems.add(node.at, "optimize", "all atoms are held in place: nothing is left to optimize");
    }
    (r.problems.0.len() == before).then_some(all)
}

/// The request for `model` (`hf/cc-pvdz`), charge and multiplicity (`0 1`) and lines of atoms, for tests and
/// programs. It goes through the text of an input, and panics if that is wrong.
pub fn request_of(model: &str, state: &str, atoms: &str) -> Request {
    let text = text_of(model, state, atoms);
    parse(&text).unwrap_or_else(|p| panic!("{p}\nin\n{text}"))
}

/// The request in the text of an input, with another basis set; for tests and measurements.
pub fn with_basis(text: &str, basis: &str) -> Request {
    let line = |l: &str| if l.starts_with("basis =") { format!("basis = \"{basis}\"\n") } else { format!("{l}\n") };
    parse(&text.lines().map(line).collect::<String>()).unwrap_or_else(|p| panic!("{p}"))
}

/// The text of an input (see [`request_of`]).
pub fn text_of(model: &str, state: &str, atoms: &str) -> String {
    let (method, basis) = model.split_once('/').expect("method/basis");
    let (charge, multiplicity) = state.split_once(' ').expect("charge multiplicity");
    format!(
        "method = \"{method}\"\nbasis = \"{basis}\"\n\n[molecule]\ncharge = {charge}\nmultiplicity = {multiplicity}\n\
         xyz = \"\"\"\n{}\n\"\"\"\n",
        atoms.trim_end()
    )
}
