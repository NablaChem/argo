//! Parser for the line-based input format (see `intent.md`).

use super::{DEFAULT_PROPERTY, METHODS, PROPERTIES, Property, Request};
use crate::input::Molecule;
use crate::planner::{Accuracy, Steering};

/// Ångström per bohr (CODATA 2018).
pub const ANGSTROM_PER_BOHR: f64 = 0.529177210903;

pub fn parse(text: &str) -> Result<Request, String> {
    let mut header: Option<(String, String, Accuracy)> = None;
    let mut properties: Vec<Property> = Vec::new();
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
            let p = parse_property(prop.trim()).map_err(at)?;
            if properties.contains(&p) {
                return Err(at(format!("property '{}' given twice", prop.trim())));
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
    let molecule = Molecule::new(symbols, coords, charge, multiplicity, basis.clone())?.with_method(&method)?;
    Ok(Request { method, basis, accuracy, properties, molecule, steering: Steering::default() })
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

/// `name` or `name.flavor`
fn parse_property(text: &str) -> Result<Property, String> {
    let text = text.to_ascii_lowercase();
    let (name, flavor) = match text.split_once('.') {
        Some((n, f)) => (n.to_string(), Some(f.to_string())),
        None => (text.clone(), None),
    };
    let Some((_, flavors)) = PROPERTIES.iter().find(|(n, _)| *n == name) else {
        let known: Vec<&str> = PROPERTIES.iter().map(|(n, _)| *n).collect();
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
