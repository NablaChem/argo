//! The kinds of values in an input. A value that exists is valid.

use super::field::{About, Field, NOT_YET, Reading, join, unknown};
use super::syntax::{Conditions, PROPERTIES, Potential, Property, Rotation, Shieldings, SolventParameters};
use super::toml::{At, Node, Value};
use super::{ANGSTROM_PER_BOHR, atomic_number, isotopes};
use crate::planner::Kind;
use crate::xc::Mix;

/// What a section can know that is read first: nothing.
#[derive(Clone, Debug)]
pub struct Nothing;

/// What is known once the molecule is read.
#[derive(Clone, Debug)]
pub struct System {
    /// None if the geometry could not be read: atoms are not checked then.
    pub atoms: Option<usize>,
}

/// Implements [`Field`] for a value read from one number or text by `$read`.
macro_rules! value {
    ($type:ty, $expects:expr, $read:expr) => {
        impl<C> Field<C> for $type {
            fn read(node: &Node, key: &str, _: &C, r: &mut Reading) -> Option<Self> {
                let read: fn(&Node, &mut Reading) -> Option<Result<Self, String>> = $read;
                match read(node, r) {
                    Some(Ok(value)) => Some(value),
                    Some(Err(message)) => r.fail(node, key, message),
                    None => r.wrong_type(node, key, $expects),
                }
            }

            fn expects() -> String {
                $expects.to_string()
            }
        }
    };
}

fn finite(node: &Node) -> Option<Result<f64, String>> {
    let x = match node.value {
        Value::Integer(i) => i as f64,
        Value::Float(x) => x,
        _ => return None,
    };
    Some(if x.is_finite() { Ok(x) } else { Err("must be finite".into()) })
}

value!(i32, "an integer", |node, _| match node.value {
    Value::Integer(i) => Some(i32::try_from(i).map_err(|_| format!("{i} is too large"))),
    _ => None,
});

/// 2S + 1.
#[derive(Clone, Copy, Debug)]
pub struct Multiplicity(pub u32);

value!(Multiplicity, "an integer from 1", |node, _| match node.value {
    Value::Integer(i) => Some(match u32::try_from(i) {
        Ok(m) if m > 0 => Ok(Multiplicity(m)),
        _ => Err(format!("{i} is no multiplicity: 1 is a singlet, 2 a doublet, …")),
    }),
    _ => None,
});

/// A position along an axis (Å).
#[derive(Clone, Copy, Debug)]
pub struct Position(pub f64);

value!(Position, "a number (Å)", |node, _| finite(node).map(|x| x.map(Position)));

/// A positive number.
#[derive(Clone, Copy, Debug)]
pub struct Positive(pub f64);

value!(Positive, "a positive number", |node, _| {
    let positive = |x| if x > 0.0 { Ok(Positive(x)) } else { Err(format!("must be positive, not {x}")) };
    finite(node).map(|x| x.and_then(positive))
});

/// A number that is `N` or more.
#[derive(Clone, Copy, Debug)]
pub struct AtLeast<const N: u32>(pub f64);

fn at_least(node: &Node, least: u32) -> Option<Result<f64, String>> {
    let checked = |x| if x >= f64::from(least) { Ok(x) } else { Err(format!("must be at least {least}, not {x}")) };
    finite(node).map(|x| x.and_then(checked))
}

value!(AtLeast<0>, "a number from 0", |node, _| at_least(node, 0).map(|x| x.map(AtLeast)));
value!(AtLeast<1>, "a number from 1", |node, _| at_least(node, 1).map(|x| x.map(AtLeast)));

/// A part of a whole.
#[derive(Clone, Copy, Debug)]
pub struct Share(pub f64);

value!(Share, "a number from 0 to 1", |node, _| {
    let share = |x| if (0.0..=1.0).contains(&x) { Ok(Share(x)) } else { Err(format!("must be from 0 to 1, not {x}")) };
    finite(node).map(|x| x.and_then(share))
});

/// Wavelengths from one to another in equal steps.
#[derive(Clone, Copy, Debug)]
pub struct Range(pub [f64; 3]);

/// Wavelengths of a range at most.
const MOST: f64 = 10_000.0;

value!(Range, "[from, to, step], positive numbers (nm)", |node, _| {
    let Value::Array(items) = &node.value else { return None };
    let numbers: Vec<f64> = items.iter().filter_map(finite).filter_map(Result::ok).collect();
    let Ok([from, to, step]) = <[f64; 3]>::try_from(numbers) else {
        return Some(Err("expected three numbers [from, to, step]".into()));
    };
    Some(if from <= 0.0 || step <= 0.0 {
        Err("the wavelengths and the step must be positive".into())
    } else if to < from {
        Err(format!("the last wavelength, {to}, is below the first, {from}"))
    } else if (to - from) / step >= MOST {
        Err(format!("more than {MOST} wavelengths"))
    } else {
        Ok(Range([from, to, step]))
    })
});

/// Shieldings (ppm) by element.
#[derive(Clone, Debug, Default)]
pub struct ReferenceShieldings(pub Vec<(String, f64)>);

impl<C> Field<C> for ReferenceShieldings {
    fn read(node: &Node, key: &str, _: &C, r: &mut Reading) -> Option<Self> {
        let Value::Table(table) = &node.value else {
            return r.wrong_type(node, key, &<Self as Field<C>>::expects());
        };
        let mut out: Vec<(String, f64)> = Vec::new();
        let before = r.problems.0.len();
        for e in &table.entries {
            let key = join(key, &e.key);
            match (atomic_number(&e.key), finite(&e.node)) {
                (None, _) => r.problems.add(e.at, &key, format!("unknown element '{}'", e.key)),
                (_, None) => r.problems.add(e.node.at, &key, format!("expected a number, not {}", e.node.value.name())),
                (_, Some(Err(message))) => r.problems.add(e.node.at, &key, message),
                _ if out.iter().any(|x| x.0.eq_ignore_ascii_case(&e.key)) => r.problems.add(e.at, &key, "given twice"),
                (_, Some(Ok(x))) => out.push((e.key.clone(), x)),
            }
        }
        (r.problems.0.len() == before).then_some(ReferenceShieldings(out))
    }

    fn expects() -> String {
        "a table of numbers (ppm) by element, { H = 32.1 }".into()
    }
}

/// How many, at least one.
#[derive(Clone, Copy, Debug)]
pub struct Count(pub usize);

value!(Count, "an integer from 1", |node, _| match node.value {
    Value::Integer(i) => Some(match usize::try_from(i) {
        Ok(n) if n > 0 => Ok(Count(n)),
        _ => Err(format!("must be at least 1, not {i}")),
    }),
    _ => None,
});

/// Points in space, kept in bohr.
#[derive(Clone, Debug)]
pub struct Points(pub Vec<[f64; 3]>);

value!(Points, "a list of [x, y, z] (Å), or a file with a line 'x y z' (Å) for each", |node, r| {
    let bohr = |p: [f64; 3]| p.map(|x| x / super::ANGSTROM_PER_BOHR);
    let some = |p: Vec<[f64; 3]>| if p.is_empty() { Err("no points".to_string()) } else { Ok(Points(p)) };
    let point = |numbers: Vec<f64>| <[f64; 3]>::try_from(numbers).ok().filter(|p| p.iter().all(|x| x.is_finite()));
    match &node.value {
        Value::Array(list) => {
            let mut points = Vec::with_capacity(list.len());
            for (i, p) in list.iter().enumerate() {
                let Value::Array(xyz) = &p.value else {
                    return Some(Err(format!("point {}: expected [x, y, z]", i + 1)));
                };
                let numbers: Vec<f64> = xyz.iter().filter_map(finite).filter_map(Result::ok).collect();
                match point(numbers) {
                    Some(p) if xyz.len() == 3 => points.push(bohr(p)),
                    _ => return Some(Err(format!("point {}: expected three numbers [x, y, z]", i + 1))),
                }
            }
            Some(some(points))
        }
        Value::Text(name, _) => {
            let path = r.directory.join(name.trim());
            let text = match std::fs::read_to_string(&path) {
                Ok(text) => text,
                Err(e) => return Some(Err(format!("cannot read {}: {e}", path.display()))),
            };
            let mut points = Vec::new();
            for (no, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
                let words: Vec<&str> = line.split_whitespace().collect();
                match point(words.iter().filter_map(|w| w.parse().ok()).collect()) {
                    Some(p) if words.len() == 3 => points.push(bohr(p)),
                    _ => {
                        let what = format!("{}, line {}: expected 'x y z' (Å)", path.display(), no + 1);
                        return Some(Err(what));
                    }
                }
            }
            Some(some(points))
        }
        _ => None,
    }
});

/// A distance (Å).
#[derive(Clone, Copy, Debug)]
pub struct Distance(pub f64);

value!(Distance, "a positive number (Å)", |node, _| {
    let positive = |x| if x > 0.0 { Ok(Distance(x)) } else { Err(format!("a distance is positive, not {x}")) };
    finite(node).map(|x| x.and_then(positive))
});

/// A bond angle (degrees).
#[derive(Clone, Copy, Debug)]
pub struct Angle(pub f64);

value!(Angle, "0 to 180 (degrees)", |node, _| {
    let within = |x| match (0.0..=180.0).contains(&x) {
        true => Ok(Angle(x)),
        false => Err(format!("an angle is between 0 and 180 degrees, not {x}")),
    };
    finite(node).map(|x| x.and_then(within))
});

/// A torsion angle (degrees).
#[derive(Clone, Copy, Debug)]
pub struct Torsion(pub f64);

value!(Torsion, "a number (degrees)", |node, _| finite(node).map(|x| x.map(Torsion)));

/// The name of a basis set, or the path of a file with one; `:cart` at the end for Cartesian functions.
#[derive(Clone, Debug)]
pub struct Basis(pub String);

value!(Basis, "the name of a basis set or a file ending in .nw", |node, r| {
    use crate::integrals::{CARTESIAN, check_name, is_file};
    let Value::Text(text, _) = &node.value else { return None };
    let (name, cartesian) = match text.to_ascii_lowercase().strip_suffix(CARTESIAN) {
        Some(name) => (&text[..name.len()], CARTESIAN),
        None => (text.as_str(), ""),
    };
    // (Names of files keep their case.)
    let name = if is_file(name) { r.directory.join(name).display().to_string() } else { name.to_ascii_lowercase() };
    let name = format!("{name}{cartesian}");
    Some(check_name(&name).map(|_| Basis(name)))
});

/// An exchange-correlation functional, as given and what it means.
#[derive(Clone, Debug)]
pub struct Functional {
    pub given: Mix,
    pub is: &'static crate::xc::Functional,
}

/// By a shorthand, or a table of libxc's names with weights.
impl<C> Field<C> for Functional {
    fn read(node: &Node, key: &str, _: &C, r: &mut Reading) -> Option<Self> {
        let given = match &node.value {
            Value::Text(text, _) => Mix::Shorthand(text.trim().to_string()),
            Value::Table(t) => {
                let mut weights = Vec::new();
                for e in &t.entries {
                    let weight = match finite(&e.node) {
                        Some(Ok(weight)) => weight,
                        Some(Err(message)) => return r.fail(&e.node, &join(key, &e.key), message),
                        None => return r.wrong_type(&e.node, &join(key, &e.key), "a number, its weight"),
                    };
                    weights.push((e.key.clone(), weight));
                }
                Mix::Weights(weights)
            }
            _ => return r.wrong_type(node, key, &<Self as Field<C>>::expects()),
        };
        match crate::xc::Functional::new(&given) {
            // (One for each input, kept to the end: every energy names the one it is of.)
            Ok(is) => Some(Functional { given, is: Box::leak(Box::new(is)) }),
            Err(message) => r.fail(node, key, message),
        }
    }

    fn expects() -> String {
        "the name of a functional such as \"pbe\" or a table of libxc's names with weights".into()
    }
}

/// A solvent.
#[derive(Clone, Copy, Debug)]
pub struct Solvent(pub &'static crate::solvent::Solvent);

/// By its name, or a table of its parameters.
impl Field<Nothing> for Solvent {
    fn read(node: &Node, key: &str, known: &Nothing, r: &mut Reading) -> Option<Self> {
        match &node.value {
            Value::Text(text, _) => crate::solvent::named(text).map(Solvent).or_else(|| {
                let names: Vec<&str> = crate::solvent::names().map(|n| n.0).collect();
                let message = unknown("solvent", text.trim(), &names);
                // (Too many to list.)
                let short = message.split_once("; known:").map(|m| format!("{}; `argo docs` lists those known", m.0));
                r.fail(node, key, short.unwrap_or(message))
            }),
            Value::Table(_) => {
                let p = SolventParameters::read(node, key, known, r)?;
                if p.aromaticity.0 + p.halogenicity.0 > 1.0 {
                    return r.fail(
                        node,
                        key,
                        "aromaticity and halogenicity are shares of the same atoms: at most 1 together",
                    );
                }
                // (One for each input, kept as long as those of the database.)
                Some(Solvent(Box::leak(Box::new(crate::solvent::Solvent {
                    name: p.name.0.leak(),
                    n: p.refractive_index.0,
                    alpha: p.acidity.0,
                    beta: p.basicity.0,
                    gamma: p.surface_tension.0,
                    epsilon: p.epsilon.0,
                    phi: p.aromaticity.0,
                    psi: p.halogenicity.0,
                }))))
            }
            _ => r.wrong_type(node, key, &Self::expects()),
        }
    }

    fn expects() -> String {
        "the name of a solvent such as \"water\" or a table with its parameters".into()
    }

    fn fields() -> Vec<About> {
        SolventParameters::fields()
    }
}

/// What to call a solvent that argo does not know.
#[derive(Clone, Debug)]
pub struct SolventName(pub String);

value!(SolventName, "a text", |node, _| {
    let Value::Text(text, _) = &node.value else { return None };
    Some(match text.trim() {
        "" => Err("must not be empty".into()),
        name if crate::solvent::named(name).is_some() => {
            Err(format!("argo knows a solvent of this name: solvent = \"{name}\", or another name for this one"))
        }
        name => Ok(SolventName(name.to_string())),
    })
});

/// The atoms of a molecule: elements, isotopes where one is given, and positions (bohr).
#[derive(Clone, Debug)]
pub struct Xyz {
    pub symbols: Vec<String>,
    pub isotopes: Vec<Option<u32>>,
    pub coords_bohr: Vec<[f64; 3]>,
}

/// Atoms closer than this (Å) are the same one given twice.
const SAME: f64 = 1e-3;

impl<C> Field<C> for Xyz {
    fn read(node: &Node, key: &str, _: &C, r: &mut Reading) -> Option<Self> {
        let Value::Text(text, first) = &node.value else {
            return r.wrong_type(node, key, &<Self as Field<C>>::expects());
        };
        let name = text.trim();
        if !name.contains('\n') && name.to_ascii_lowercase().ends_with(".xyz") {
            let path = r.directory.join(name);
            return match std::fs::read_to_string(&path) {
                // Its lines are not those of the input: the messages name them.
                Ok(text) => atoms(&text, |line, message| {
                    r.problems.add(node.at, key, format!("{}, line {}: {message}", path.display(), line + 1))
                }),
                Err(e) => r.fail(node, key, format!("cannot read {}: {e}", path.display())),
            };
        }
        atoms(text, |line, message| r.problems.add(At { line: first + line, column: 1 }, key, message))
    }

    fn expects() -> String {
        "lines 'symbol x y z' (Å), or a file ending in .xyz".into()
    }
}

/// Reads the lines of an XYZ file, with or without its first two (number of atoms, comment). Problems go to
/// `report` with the number of the line, from 0.
fn atoms(text: &str, mut report: impl FnMut(usize, String)) -> Option<Xyz> {
    let mut lines = text.lines().enumerate().skip_while(|(_, l)| l.trim().is_empty()).peekable();
    let count = lines.peek().and_then(|(_, l)| l.trim().parse::<usize>().ok());
    if count.is_some() {
        lines.nth(1);
    }
    let mut fine = true;
    let mut xyz = Xyz { symbols: Vec::new(), isotopes: Vec::new(), coords_bohr: Vec::new() };
    for (no, line) in lines.filter(|(_, l)| !l.trim().is_empty()) {
        let words: Vec<&str> = line.split_whitespace().collect();
        let numbers: Vec<f64> =
            words[1..].iter().filter_map(|w| w.parse().ok()).filter(|x: &f64| x.is_finite()).collect();
        if words.len() != 4 || numbers.len() != 3 {
            report(no, format!("expected 'symbol x y z' (Å), not '{}'", line.trim()));
            fine = false;
            continue;
        }
        let (isotope, symbol) = isotopes::split(words[0]);
        if atomic_number(symbol).is_none() {
            report(no, format!("unknown element '{}' (H to Xe are known)", words[0]));
            fine = false;
        } else if isotopes::mass(symbol, isotope).is_none() {
            report(no, format!("unknown isotope '{}'", words[0]));
            fine = false;
        }
        let at = [numbers[0], numbers[1], numbers[2]].map(|x| x / ANGSTROM_PER_BOHR);
        let near = |r: &[f64; 3]| (0..3).all(|k| (r[k] - at[k]).abs() < SAME / ANGSTROM_PER_BOHR);
        if let Some(i) = xyz.coords_bohr.iter().position(near) {
            report(no, format!("this atom ({}) is where atom {i} is", xyz.symbols.len()));
            fine = false;
        }
        xyz.symbols.push(symbol.to_string());
        xyz.isotopes.push(isotope);
        xyz.coords_bohr.push(at);
    }
    let found = xyz.symbols.len();
    if fine && found == 0 {
        report(0, "no atoms".into());
        return None;
    }
    if let Some(n) = count.filter(|n| fine && *n != found) {
        report(0, format!("{n} atoms announced, {found} found"));
        return None;
    }
    fine.then_some(xyz)
}

/// The index of an atom that exists.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Atom(pub usize);

impl Field<System> for Atom {
    fn read(node: &Node, key: &str, known: &System, r: &mut Reading) -> Option<Self> {
        let Value::Integer(i) = node.value else {
            return r.wrong_type(node, key, &Self::expects());
        };
        match (usize::try_from(i), known.atoms) {
            (Ok(i), Some(n)) if i >= n => {
                r.fail(node, key, format!("there is no atom {i}: the molecule has atoms 0 to {}", n - 1))
            }
            (Ok(i), _) => Some(Atom(i)),
            (Err(_), _) => r.fail(node, key, format!("there is no atom {i}: atoms count from 0")),
        }
    }

    fn expects() -> String {
        "the index of an atom, from 0".into()
    }
}

/// `N` different atoms.
#[derive(Clone, Copy, Debug)]
pub struct Atoms<const N: usize>(pub [usize; N]);

impl<const N: usize> Field<System> for Atoms<N> {
    fn read(node: &Node, key: &str, known: &System, r: &mut Reading) -> Option<Self> {
        let atoms = Vec::<Atom>::read(node, key, known, r)?;
        if let Some((_, a)) = atoms.iter().enumerate().find(|(k, a)| atoms[..*k].contains(a)) {
            return r.fail(node, key, format!("atom {} given twice", a.0));
        }
        let found = atoms.len();
        let atoms: Result<[Atom; N], _> = atoms.try_into();
        match atoms {
            Ok(atoms) => Some(Atoms(atoms.map(|a| a.0))),
            Err(_) => r.fail(node, key, format!("expected {N} atoms, not {found}")),
        }
    }

    fn expects() -> String {
        format!("a list of {N} atoms, from 0")
    }
}

/// The table of requested properties, in the order given, and their parameters.
#[derive(Clone, Debug, Default)]
pub struct Requested {
    pub properties: Vec<&'static Property>,
    /// Temperature (K) and pressure (atm) of the thermochemistry, if given.
    pub conditions: (Option<f64>, Option<f64>),
    /// Of the electrostatic potential (bohr).
    pub points: Vec<[f64; 3]>,
    /// Of the optical rotation.
    pub light: crate::prop::Light,
    /// Of the NMR shifts.
    pub standards: crate::prop::Standards,
}

/// The light of the section `s`, or that of an optical rotation that says nothing.
fn light(s: Rotation, node: &Node, key: &str, r: &mut Reading) -> Option<crate::prop::Light> {
    use crate::prop::Light;
    let broadening = s.broadening_ev.0;
    let wavelengths = match (s.wavelengths_nm, s.range_nm) {
        (Some(_), Some(_)) => return r.fail(node, key, "give wavelengths_nm or range_nm, not both"),
        (Some(list), None) if list.is_empty() => {
            return r.fail(node, &join(key, "wavelengths_nm"), "no wavelengths");
        }
        (Some(list), None) => list.iter().map(|l| l.0).collect(),
        (None, Some(range)) => Light::range(range.0),
        (None, None) => Light::default().wavelengths,
    };
    Some(Light { wavelengths, broadening })
}

impl<C> Field<C> for Requested {
    fn read(node: &Node, key: &str, _: &C, r: &mut Reading) -> Option<Self> {
        let Value::Table(table) = &node.value else {
            return r.wrong_type(node, key, &<Self as Field<C>>::expects());
        };
        let (mut found, mut conditions, mut points) = (Vec::new(), Default::default(), Vec::new());
        let mut asked = crate::prop::Light::default();
        let mut standards = crate::prop::Standards::default();
        for e in &table.entries {
            let key = join(key, &e.key);
            let flavours: Vec<&'static Property> = PROPERTIES.iter().filter(|p| p.name == e.key).collect();
            match &e.node.value {
                _ if flavours.is_empty() => {
                    let mut names: Vec<&str> = PROPERTIES.iter().map(|p| p.name).collect();
                    names.dedup();
                    r.problems.add(e.at, &key, unknown("property", &e.key, &names));
                }
                Value::Table(_) if e.key == "thermochemistry" => {
                    if let Some(c) = <Conditions as Field<Nothing>>::read(&e.node, &key, &Nothing, r) {
                        conditions = (Some(c.temperature.0), c.pressure.map(|p| p.0));
                        found.push(flavours[0]);
                    }
                }
                Value::Table(_) if e.key == "optical_rotation" => {
                    let read = <Rotation as Field<Nothing>>::read(&e.node, &key, &Nothing, r);
                    if let Some(l) = read.and_then(|s| light(s, &e.node, &key, r)) {
                        asked = l;
                        found.push(flavours[0]);
                    }
                }
                Value::Table(_) | Value::Boolean(true) if e.key == "electrostatic_potential" => {
                    if let Value::Boolean(_) = e.node.value {
                        r.problems.add(
                            e.node.at,
                            &key,
                            "say where: { points = [[x, y, z], …] } (Å), or a file with them",
                        );
                    } else if let Some(p) = <Potential as Field<Nothing>>::read(&e.node, &key, &Nothing, r) {
                        points = p.points.0;
                        found.push(flavours[0]);
                    }
                }
                // The first flavour is the default.
                Value::Boolean(true) => found.extend(available(flavours[0], &e.node, &key, r)),
                Value::Table(t) if flavours[0].flavour.is_some() && !t.entries.is_empty() => {
                    for f in &t.entries {
                        let key = join(&key, &f.key);
                        match (flavours.iter().find(|p| p.flavour == Some(&f.key)), &f.node.value) {
                            (Some(p), Value::Boolean(true)) => found.extend(available(p, &f.node, &key, r)),
                            (Some(p), Value::Table(_)) if p.target == Some(Kind::NmrShieldings) => {
                                if let Some(s) = <Shieldings as Field<Nothing>>::read(&f.node, &key, &Nothing, r) {
                                    standards.given = s.reference_ppm.0;
                                    standards.temperature = s.temperature.0;
                                    found.push(p);
                                }
                            }
                            // (Its parameters are not known yet.)
                            (Some(p), Value::Table(_)) if p.target.is_none() => {
                                r.problems.add(f.at, &key, NOT_YET);
                            }
                            (Some(_), _) => r.problems.add(f.node.at, &key, TRUE),
                            (None, _) => {
                                let known: Vec<&str> = flavours.iter().filter_map(|p| p.flavour).collect();
                                r.problems.add(f.at, &key, unknown("flavour", &f.key, &known));
                            }
                        }
                    }
                }
                Value::Table(t) if flavours[0].target.is_none() && !t.entries.is_empty() => {
                    r.problems.add(e.at, &key, NOT_YET)
                }
                _ => r.problems.add(e.node.at, &key, TRUE),
            }
        }
        Some(Requested { properties: found, conditions, points, light: asked, standards })
    }

    fn expects() -> String {
        "a table 'name = true'".into()
    }
}

const TRUE: &str = "expected true (leave out what is not wanted)";

fn available(p: &'static Property, node: &Node, key: &str, r: &mut Reading) -> Option<&'static Property> {
    if p.target.is_none() {
        return r.fail(node, key, NOT_YET);
    }
    Some(p)
}
