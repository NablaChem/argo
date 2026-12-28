//! Which functional the input means: a shorthand, or a dictionary of libxc's names with weights.

use super::kernels_gen::COMPONENTS;
use super::names_gen::{MIXTURES, NAMES, POTENTIALS};
use super::{Component, Mixture};
use crate::input::{NOT_YET, unknown};
use crate::papers::Paper;

/// Whether functionals with a share of exact exchange are accepted, by the key [`EXACT`] or in a mixture. The routes
/// for them are missing so far.
pub const EXACT_EXCHANGE: bool = false;

/// The key of a dictionary for exact exchange, the only one that is not a name of libxc.
pub const EXACT: &str = "hf";

/// The shorthands, with the meaning PySCF gives them.
pub const SHORTHANDS: &[(&str, &[(&str, f64)])] = &[
    ("svwn", &[("lda_x", 1.0), ("lda_c_vwn", 1.0)]),
    ("pbe", &[("gga_x_pbe", 1.0), ("gga_c_pbe", 1.0)]),
    ("pbe0", &[("hyb_gga_xc_pbeh", 1.0)]),
];

/// A functional as the input gives it.
#[derive(Clone, Debug, PartialEq)]
pub enum Mix {
    Shorthand(String),
    Weights(Vec<(String, f64)>),
}

/// A functional: a weighted sum of components that there is code for, and a share of exact exchange.
#[derive(Clone, Debug)]
pub struct Functional {
    /// Each at most once, none with weight 0.
    pub components: Vec<(&'static Component, f64)>,
    pub exact_exchange: f64,
    pub(super) papers: Vec<Paper>,
}

/// Functionals are equal if they give equal energies, however the input put them.
impl PartialEq for Functional {
    fn eq(&self, other: &Functional) -> bool {
        self.exact_exchange == other.exact_exchange
            && self.components.len() == other.components.len()
            && self.components.iter().all(|c| other.components.contains(c))
    }
}

/// The resolved components, as a dictionary of the input: `{ gga_x_pbe = 0.75, gga_c_pbe = 1, hf = 0.25 }`.
impl std::fmt::Display for Functional {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let mut parts: Vec<String> = self.components.iter().map(|(c, w)| format!("{} = {w}", c.name)).collect();
        if self.exact_exchange != 0.0 {
            parts.push(format!("{EXACT} = {}", self.exact_exchange));
        }
        write!(f, "{{ {} }}", parts.join(", "))
    }
}

/// What a functional describes, by its name in libxc: `x`, `c`, `xc`, or `k` for kinetic energy.
fn kind(name: &str) -> &str {
    name.split('_').find(|p| matches!(*p, "x" | "c" | "xc" | "k")).unwrap_or("")
}

fn papers(name: &str) -> &'static [Paper] {
    match name {
        "lda_x" => &[Paper::Dirac1930, Paper::Bloch1929],
        "lda_c_vwn" => &[Paper::Vosko1980],
        "gga_x_pbe" | "gga_c_pbe" => &[Paper::PerdewBurke1996, Paper::PerdewBurke1997],
        "hyb_gga_xc_pbeh" => &[Paper::AdamoBarone1999, Paper::ErnzerhofScuseria1999],
        _ => &[],
    }
}

impl Functional {
    /// The functional the input means, or what is wrong with it.
    pub fn new(input: &Mix) -> Result<Functional, String> {
        Functional::resolve(input, EXACT_EXCHANGE)
    }

    pub(super) fn resolve(input: &Mix, exact_exchange: bool) -> Result<Functional, String> {
        let mut out = Functional { components: Vec::new(), exact_exchange: 0.0, papers: Vec::new() };
        match input {
            Mix::Shorthand(text) => {
                let name = text.to_ascii_lowercase();
                let Some((_, parts)) = SHORTHANDS.iter().find(|s| s.0 == name) else {
                    return Err(not_a_shorthand(text, &name));
                };
                for &(name, weight) in *parts {
                    out.add(name, weight)?;
                }
            }
            Mix::Weights(parts) => {
                for (i, (name, weight)) in parts.iter().enumerate() {
                    if !weight.is_finite() {
                        return Err(format!("the weight of {name} is not a number"));
                    }
                    if parts[..i].iter().any(|p| p.0.eq_ignore_ascii_case(name)) {
                        return Err(format!("{name} is given twice"));
                    }
                    if name.eq_ignore_ascii_case(EXACT) {
                        if !exact_exchange {
                            return Err(format!("{EXACT} (exact exchange) is {NOT_YET}"));
                        }
                        out.exact_exchange += weight;
                    } else {
                        out.add(name, *weight)?;
                    }
                }
            }
        }
        out.components.retain(|c| c.1 != 0.0);
        if out.components.is_empty() {
            return Err("a functional needs a component with a weight other than 0".into());
        }
        if out.exact_exchange != 0.0 && !exact_exchange {
            return Err(format!("a functional with exact exchange is {NOT_YET}"));
        }
        Ok(out)
    }

    /// Adds a functional by libxc's name.
    fn add(&mut self, text: &str, weight: f64) -> Result<(), String> {
        let name = text.to_ascii_lowercase();
        if let Some(c) = COMPONENTS.iter().find(|c| c.name == name) {
            match self.components.iter_mut().find(|p| p.0 == *c) {
                Some(p) => p.1 += weight,
                None => self.components.push((*c, weight)),
            }
        } else if let Some(m) = MIXTURES.iter().find(|m| m.name == name) {
            for &(part, share) in m.components {
                self.add(part, weight * share)?;
            }
            self.exact_exchange += weight * m.exact_exchange;
        } else {
            return Err(not_a_component(text, &name));
        }
        if weight != 0.0 {
            for &p in papers(&name) {
                if !self.papers.contains(&p) {
                    self.papers.push(p);
                }
            }
        }
        Ok(())
    }

    /// Whether the gradient of the density is needed.
    pub fn gradient(&self) -> bool {
        self.components.iter().any(|c| c.0.gradient)
    }

    /// `exchange` or `correlation` if no part describes it (with the gradient or without, or exactly). That is allowed.
    pub fn missing(&self) -> Option<&'static str> {
        let has = |k: &str| self.components.iter().any(|c| matches!(kind(c.0.name), x if x == k || x == "xc"));
        match (has("x") || self.exact_exchange != 0.0, has("c")) {
            (false, _) => Some("exchange"),
            (_, false) => Some("correlation"),
            _ => None,
        }
    }
}

/// Names a dictionary may have.
fn known() -> Vec<&'static str> {
    COMPONENTS.iter().map(|c| c.name).chain(MIXTURES.iter().map(|m: &Mixture| m.name)).collect()
}

fn not_a_shorthand(text: &str, name: &str) -> String {
    if known().contains(&name) || (name.contains([',', '*', '+']) && !name.contains('=')) {
        let example = "{ gga_x_pbe = 1.0, gga_c_pbe = 1.0 }";
        return format!("'{text}' is not a shorthand; give names of libxc with their weights, as in {example}");
    }
    if NAMES.binary_search(&name).is_ok() {
        return not_a_component(text, name);
    }
    unknown("functional", text, &SHORTHANDS.iter().map(|s| s.0).collect::<Vec<_>>())
}

fn not_a_component(text: &str, name: &str) -> String {
    if let Some((_, parts)) = SHORTHANDS.iter().find(|s| s.0 == name) {
        let parts: Vec<_> = parts.iter().map(|p| format!("{} = {}", p.0, p.1)).collect();
        return format!("'{text}' is a shorthand and stands alone; among weights write {}", parts.join(", "));
    }
    if NAMES.binary_search(&name).is_err() {
        return unknown("functional", text, &known());
    }
    if kind(name) == "k" {
        return format!("{name} is a functional of the kinetic energy, not of exchange and correlation");
    }
    if POTENTIALS.contains(&name) {
        return format!("{name} gives a potential, but no energy");
    }
    format!("{name} is known to libxc, but {NOT_YET}")
}
