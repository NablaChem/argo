//! Parser for the line-based input format (see `intent.md`).

use super::{CONVERGENCE, DEFAULT_PROPERTY, GEOMETRY, Geometry, METHODS, PROPERTIES, Property, Request};
use crate::input::Molecule;
use crate::opt::{Constraint, Convergence, Internal};
use crate::planner::{Accuracy, Steering};

/// Ångström per bohr (CODATA 2018).
pub const ANGSTROM_PER_BOHR: f64 = 0.529177210903;

pub fn parse(text: &str) -> Result<Request, String> {
    let mut header: Option<(String, String, Accuracy)> = None;
    let mut properties: Vec<Property> = Vec::new();
    let mut convergence: Option<Convergence> = None;
    // With the number of the line.
    let mut fixed: Vec<(usize, Vec<Constraint>)> = Vec::new();
    let mut charge_mult: Option<(i32, u32)> = None;
    let mut symbols = Vec::new();
    let mut coords = Vec::new();

    for (no, raw) in text.lines().enumerate() {
        let line = raw.split('#').next().unwrap().trim();
        if line.is_empty() {
            continue;
        }
        let at = |msg: String| format!("line {}: {msg}", no + 1);

        if header.is_none() {
            header = Some(parse_header(line).map_err(at)?);
        } else if let Some(prop) = line.strip_prefix("- ") {
            if charge_mult.is_some() {
                return Err(at("properties must come before the geometry".into()));
            }
            let prop = prop.trim();
            if prop.split_whitespace().next().is_some_and(|w| w.eq_ignore_ascii_case("fix")) {
                fixed.push((no + 1, parse_fix(prop).map_err(at)?));
                continue;
            }
            if let Some(c) = parse_geometry(prop).map_err(at)? {
                if convergence.replace(c).is_some() {
                    return Err(at(format!("property '{prop}' given twice")));
                }
                continue;
            }
            let p = parse_property(prop).map_err(at)?;
            if properties.contains(&p) {
                return Err(at(format!("property '{prop}' given twice")));
            }
            properties.push(p);
        } else if line.starts_with('-') && line[1..].starts_with(|c: char| c.is_ascii_alphabetic()) {
            return Err(at(format!("property lines start with '- ' (dash, space): '{line}'")));
        } else if charge_mult.is_none() {
            charge_mult = Some(parse_charge_multiplicity(line).map_err(at)?);
        } else {
            let (s, r) = parse_atom(line).map_err(at)?;
            symbols.push(s);
            coords.push(r);
        }
    }

    let (method, basis, accuracy) = header.ok_or("empty input")?;
    if !properties.iter().any(|p| p.name == DEFAULT_PROPERTY) {
        properties.insert(0, Property { name: DEFAULT_PROPERTY.into(), flavor: None });
    }
    let (charge, multiplicity) = charge_mult.ok_or("no geometry: expected a line 'charge multiplicity'")?;
    if symbols.is_empty() {
        return Err("no atoms after the line 'charge multiplicity'".into());
    }
    for (no, constraints) in &fixed {
        if convergence.is_none() {
            return Err(format!("line {no}: 'fix' needs '- geometry': only an optimization moves the atoms"));
        }
        if let Some(a) = constraints.iter().flat_map(|c| c.what.atoms()).find(|&a| a >= symbols.len()) {
            return Err(format!("line {no}: there is no atom {} (the molecule has {})", a + 1, symbols.len()));
        }
    }
    let constraints = fixed.into_iter().flat_map(|f| f.1).collect();
    let geometry = convergence.map(|convergence| Geometry { convergence, constraints });
    let molecule = Molecule::new(symbols, coords, charge, multiplicity, basis.clone())?.with_method(&method)?;
    Ok(Request { method, basis, accuracy, properties, geometry, molecule, steering: Steering::default() })
}

/// `method/basis [accuracy]`
fn parse_header(line: &str) -> Result<(String, String, Accuracy), String> {
    let words: Vec<&str> = line.split_whitespace().collect();
    if words.len() > 2 {
        return Err(format!("expected 'method/basis [accuracy]', got '{line}'"));
    }
    let (method, basis) =
        words[0].split_once('/').ok_or_else(|| format!("expected 'method/basis', got '{}'", words[0]))?;
    // A basis set file keeps its case (file systems may not ignore it).
    let file = crate::integrals::is_file(basis.trim_end_matches(crate::integrals::CARTESIAN));
    let basis = if file { basis.to_string() } else { basis.to_ascii_lowercase() };
    let method = method.to_ascii_lowercase();
    if !METHODS.contains(&method.as_str()) {
        return Err(format!("unknown method '{method}'; known: {}", METHODS.join(", ")));
    }
    if basis.is_empty() {
        return Err("missing basis set after '/'".into());
    }
    let accuracy = match words.get(1).map(|w| w.to_ascii_lowercase()).as_deref() {
        None | Some("chemical") => Accuracy::Chemical,
        Some("spectroscopic") => Accuracy::Spectroscopic,
        Some("screening") => Accuracy::Screening,
        Some(other) => {
            return Err(format!("unknown accuracy '{other}'; known: spectroscopic, chemical, screening"));
        }
    };
    Ok((method, basis, accuracy))
}

/// `geometry` or `geometry.flavor`; `None` for other properties.
fn parse_geometry(text: &str) -> Result<Option<Convergence>, String> {
    let text = text.to_ascii_lowercase();
    let (name, flavor) = text.split_once('.').map_or((text.as_str(), None), |(n, f)| (n, Some(f)));
    let Some(flavor) = flavor.filter(|_| name == GEOMETRY) else {
        return Ok((name == GEOMETRY).then_some(Convergence::Tight));
    };
    match CONVERGENCE.iter().find(|(n, _)| *n == flavor) {
        Some((_, c)) => Ok(Some(*c)),
        None => {
            let known: Vec<&str> = CONVERGENCE.iter().map(|(n, _)| *n).collect();
            Err(format!("unknown flavor '{flavor}' of '{GEOMETRY}'; known: {}", known.join(", ")))
        }
    }
}

/// `fix coordinate atoms… [= value]`: atoms count from 1, the value is in Ångström or degrees.
fn parse_fix(text: &str) -> Result<Vec<Constraint>, String> {
    const KINDS: [(&str, usize, &str); 7] = [
        ("distance", 2, "i j [= Å]"),
        ("angle", 3, "i j k [= degrees]"),
        ("dihedral", 4, "i j k l [= degrees]"),
        ("x", 1, "i [= Å]"),
        ("y", 1, "i [= Å]"),
        ("z", 1, "i [= Å]"),
        ("xyz", 1, "i"),
    ];
    let text = text.to_ascii_lowercase();
    let (left, value) = text.split_once('=').map_or((text.as_str(), None), |(l, v)| (l, Some(v.trim())));
    let words: Vec<&str> = left.split_whitespace().skip(1).collect();
    let name = words.first().copied().unwrap_or("");
    let Some((kind, count, usage)) = KINDS.iter().find(|k| k.0 == name) else {
        return Err(format!("unknown coordinate '{name}'; known: {}", KINDS.map(|k| k.0).join(", ")));
    };
    let expected = || format!("expected 'fix {kind} {usage}', got '{text}'");
    let atoms: Vec<usize> = words[1..].iter().map(|w| w.parse()).collect::<Result<_, _>>().map_err(|_| expected())?;
    if atoms.len() != *count {
        return Err(expected());
    }
    if atoms.contains(&0) {
        return Err("atoms count from 1".into());
    }
    if let Some(a) = atoms.iter().enumerate().find_map(|(k, a)| atoms[..k].contains(a).then_some(a)) {
        return Err(format!("atom {a} twice in one coordinate"));
    }
    let value = value
        .map(|v| v.parse::<f64>().ok().filter(|v| v.is_finite()).ok_or_else(|| format!("'{v}' is not a number")))
        .transpose()?;
    let a: Vec<usize> = atoms.iter().map(|a| a - 1).collect();
    let length = value.map(|v| v / ANGSTROM_PER_BOHR);
    let one = |what, target| Ok(vec![Constraint { what, target }]);
    match *kind {
        "distance" if value.is_some_and(|v| v <= 0.0) => Err("a distance is positive".into()),
        "distance" => one(Internal::Distance(a[0], a[1]), length),
        "angle" if value.is_some_and(|v| !(0.0..=180.0).contains(&v)) => {
            Err("an angle is between 0 and 180 degrees".into())
        }
        "angle" => one(Internal::Angle(a[0], a[1], a[2]), value.map(f64::to_radians)),
        "dihedral" => one(Internal::Dihedral(a[0], a[1], a[2], a[3]), value.map(f64::to_radians)),
        "xyz" if value.is_some() => Err("'fix xyz' takes no value: fix x, y and z".into()),
        "xyz" => Ok((0..3).map(|d| Constraint { what: Internal::Component(a[0], d), target: None }).collect()),
        axis => one(Internal::Component(a[0], ["x", "y", "z"].iter().position(|d| *d == axis).unwrap()), length),
    }
}

/// `name` or `name.flavor`
fn parse_property(text: &str) -> Result<Property, String> {
    let text = text.to_ascii_lowercase();
    let (name, flavor) = match text.split_once('.') {
        Some((n, f)) => (n.to_string(), Some(f.to_string())),
        None => (text.clone(), None),
    };
    let Some((_, flavors)) = PROPERTIES.iter().find(|(n, _)| *n == name) else {
        let known: Vec<&str> = PROPERTIES.iter().map(|(n, _)| *n).chain([GEOMETRY]).collect();
        return Err(format!("unknown property '{name}'; known: {}", known.join(", ")));
    };
    if let Some(f) = &flavor
        && !flavors.contains(&f.as_str())
    {
        return Err(if flavors.is_empty() {
            format!("property '{name}' has no flavors")
        } else {
            format!("unknown flavor '{f}' of '{name}'; known: {}", flavors.join(", "))
        });
    }
    Ok(Property { name, flavor })
}

/// `charge multiplicity`.
fn parse_charge_multiplicity(line: &str) -> Result<(i32, u32), String> {
    let words: Vec<&str> = line.split_whitespace().collect();
    let err = || format!("expected 'charge multiplicity' (e.g. '0 1'), got '{line}'");
    if words.len() != 2 {
        return Err(err());
    }
    let charge = words[0].parse().map_err(|_| err())?;
    let mult = words[1].parse().map_err(|_| err())?;
    Ok((charge, mult))
}

/// `Symbol x y z` in Ångström; returns bohr.
fn parse_atom(line: &str) -> Result<(String, [f64; 3]), String> {
    let words: Vec<&str> = line.split_whitespace().collect();
    let err = || format!("expected 'symbol x y z' (Ångström), got '{line}'");
    if words.len() != 4 {
        return Err(err());
    }
    let mut r = [0.0; 3];
    for (k, w) in words[1..].iter().enumerate() {
        let x: f64 = w.parse().map_err(|_| err())?;
        r[k] = x / ANGSTROM_PER_BOHR;
    }
    Ok((words[0].to_string(), r))
}
