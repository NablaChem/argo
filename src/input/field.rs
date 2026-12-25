//! Fields and sections: values that know how to be read, what they expect, and how to say so.

use std::path::Path;

use super::toml::{At, Node, Table, Value};

/// Something wrong with the input.
#[derive(Clone, Debug, PartialEq)]
pub struct Problem {
    pub at: At,
    /// The key it is about, `optimize.distances[0].value`; empty for errors of the TOML.
    pub key: String,
    pub message: String,
}

/// Everything wrong with an input, in the order of the text.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Problems(pub Vec<Problem>);

impl Problems {
    pub fn add(&mut self, at: At, key: &str, message: impl Into<String>) {
        self.0.push(Problem { at, key: key.into(), message: message.into() });
    }

    /// One line per problem: `file:line:column: key: message`.
    pub fn lines(&self, file: &str) -> Vec<String> {
        let line = |p: &Problem| {
            let key = if p.key.is_empty() { String::new() } else { format!("{}: ", p.key) };
            // (Line 0: the input as a whole.)
            let at = if p.at.line == 0 { String::new() } else { format!(":{}:{}", p.at.line, p.at.column) };
            format!("{file}{at}: {key}{}", p.message)
        };
        self.0.iter().map(line).collect()
    }
}

impl std::fmt::Display for Problems {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.lines("input").join("\n"))
    }
}

/// An input while it is read.
pub struct Reading<'a> {
    pub problems: Problems,
    /// Files named in the input are found from here.
    pub directory: &'a Path,
    /// The text is no valid TOML: what is missing may be in the part that could not be read.
    pub broken: bool,
}

impl Reading<'_> {
    /// Notes a problem; the value is none.
    pub fn fail<T>(&mut self, node: &Node, key: &str, message: impl Into<String>) -> Option<T> {
        self.problems.add(node.at, key, message);
        None
    }

    pub fn wrong_type<T>(&mut self, node: &Node, key: &str, expected: &str) -> Option<T> {
        self.fail(node, key, format!("expected {expected}, not {}", node.value.name()))
    }

    /// The table of a section, whose keys are all among `fields`.
    pub fn table<'n>(&mut self, node: &'n Node, key: &str, fields: &[&str]) -> Option<&'n Table> {
        let Value::Table(table) = &node.value else {
            return self.wrong_type(node, key, &format!("a table with {}", fields.join(", ")));
        };
        for e in table.entries.iter().filter(|e| !fields.contains(&e.key.as_str())) {
            let key = join(key, &e.key);
            let message = match super::syntax::PLANNED.iter().any(|p| p.0 == key) {
                true => NOT_YET.to_string(),
                false => unknown("key", &e.key, fields),
            };
            self.problems.add(e.at, &key, message);
        }
        Some(table)
    }

    /// The field `name` of a table; `default` if it is not there.
    pub fn field<C, T: Field<C>>(
        &mut self,
        section: (&Node, &Table),
        key: &str,
        name: &str,
        known: &C,
        default: Option<fn() -> T>,
    ) -> Option<T> {
        let key = join(key, name);
        match (section.1.get(name), default) {
            (Some(node), _) => T::read(node, &key, known, self),
            (None, Some(default)) => Some(default()),
            (None, None) => {
                if !self.broken {
                    self.problems.add(section.0.at, &key, format!("missing: expected {}", T::expects()));
                }
                T::unread()
            }
        }
    }
}

/// Agreed on, but not implemented.
pub const NOT_YET: &str = "not available yet in this version of argo";

/// The key of `name` in the section `key`.
pub fn join(key: &str, name: &str) -> String {
    if key.is_empty() { name.to_string() } else { format!("{key}.{name}") }
}

/// The message on a name that is not among `known`.
pub fn unknown(what: &str, name: &str, known: &[&str]) -> String {
    let lower = name.to_ascii_lowercase();
    let near = known.iter().map(|k| (distance(&lower, &k.to_ascii_lowercase()), k)).min();
    match near.filter(|(d, k)| *d <= 1 + k.len().min(name.len()) / 4) {
        Some((_, k)) => format!("unknown {what} '{name}'; did you mean '{k}'?"),
        None => format!("unknown {what} '{name}'; known: {}", known.join(", ")),
    }
}

/// Characters to insert, delete, replace or swap with their neighbour to get from `a` to `b`.
fn distance(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut d = vec![vec![0; b.len() + 1]; a.len() + 1];
    for i in 0..=a.len() {
        for j in 0..=b.len() {
            d[i][j] = if i == 0 || j == 0 {
                i + j
            } else {
                let mut best = (d[i - 1][j] + 1).min(d[i][j - 1] + 1);
                best = best.min(d[i - 1][j - 1] + usize::from(a[i - 1] != b[j - 1]));
                if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                    best = best.min(d[i - 2][j - 2] + 1);
                }
                best
            };
        }
    }
    d[a.len()][b.len()]
}

/// A value of the input. `C` is what must be known to read it, e.g. the molecule for the index of an atom.
pub trait Field<C>: Sized {
    /// Reads and checks it; notes everything wrong with it.
    fn read(node: &Node, key: &str, known: &C, r: &mut Reading) -> Option<Self>;

    /// What it expects, for people: "an integer".
    fn expects() -> String;

    /// Whether it is a list.
    const LIST: bool = false;

    /// The values to choose from, with their meanings.
    fn choices() -> Vec<Choice> {
        Vec::new()
    }

    /// Fields, if it is a section.
    fn fields() -> Vec<About> {
        Vec::new()
    }

    /// What stands for a missing or wrong value, for those that let the reading go on.
    fn unread() -> Option<Self> {
        None
    }
}

/// One of the values a field can have.
pub struct Choice {
    pub name: &'static str,
    pub available: bool,
    pub about: &'static str,
}

/// All there is to say about a field of a section.
pub struct About {
    pub name: &'static str,
    /// The default as written in an input; none for a required field.
    pub default: Option<&'static str>,
    pub about: String,
    pub expects: String,
    pub list: bool,
    pub choices: Vec<Choice>,
    pub fields: Vec<About>,
}

/// Declares a section: the struct and everything about it. After the default comes its text for the
/// documentation. Fields without a default are required.
macro_rules! section {
    ($(#[doc = $doc:literal])* $name:ident in $context:ty {
        $($(#[doc = $about:literal])* $field:ident: $type:ty $(= $default:expr, $shown:literal)?;)*
    }) => {
        $(#[doc = $doc])*
        #[derive(Clone, Debug)]
        pub struct $name {
            $($(#[doc = $about])* pub $field: $type,)*
        }

        impl $crate::input::field::Field<$context> for $name {
            fn read(
                node: &$crate::input::toml::Node,
                key: &str,
                known: &$context,
                r: &mut $crate::input::field::Reading,
            ) -> Option<Self> {
                let section = (node, r.table(node, key, &[$(stringify!($field)),*])?);
                $(let $field: Option<$type> =
                    r.field(section, key, stringify!($field), known, section!(@default $($default)?));)*
                // All are read by now: every problem is noted.
                Some(Self { $($field: $field?,)* })
            }

            fn expects() -> String {
                let fields = [$(stringify!($field)),*].join(", ");
                format!("a table with {fields}")
            }

            fn fields() -> Vec<$crate::input::field::About> {
                vec![$($crate::input::field::About {
                    name: stringify!($field),
                    default: section!(@shown $($shown)?),
                    about: [$($about),*].concat().trim().to_string(),
                    expects: <$type as $crate::input::field::Field<$context>>::expects(),
                    list: <$type as $crate::input::field::Field<$context>>::LIST,
                    choices: <$type as $crate::input::field::Field<$context>>::choices(),
                    fields: <$type as $crate::input::field::Field<$context>>::fields(),
                }),*]
            }
        }
    };
    (@default) => { None };
    (@default $default:expr) => { Some(|| $default) };
    (@shown) => { None };
    (@shown $shown:literal) => { Some($shown) };
}
pub(super) use section;

/// A list; every item is checked.
impl<C, T: Field<C>> Field<C> for Vec<T> {
    const LIST: bool = true;

    fn read(node: &Node, key: &str, known: &C, r: &mut Reading) -> Option<Self> {
        let Value::Array(items) = &node.value else {
            return r.wrong_type(node, key, &Self::expects());
        };
        let read: Vec<Option<T>> =
            items.iter().enumerate().map(|(i, n)| T::read(n, &format!("{key}[{i}]"), known, r)).collect();
        read.into_iter().collect()
    }

    fn expects() -> String {
        format!("a list, each {}", T::expects())
    }

    fn fields() -> Vec<About> {
        T::fields()
    }
}

/// A field that can be left out without anything taking its place.
impl<C, T: Field<C>> Field<C> for Option<T> {
    const LIST: bool = T::LIST;

    fn read(node: &Node, key: &str, known: &C, r: &mut Reading) -> Option<Self> {
        T::read(node, key, known, r).map(Some)
    }

    fn expects() -> String {
        T::expects()
    }

    fn choices() -> Vec<Choice> {
        T::choices()
    }

    fn fields() -> Vec<About> {
        T::fields()
    }
}

/// A field that does not end the reading of its section when it is missing or wrong (then it is none).
#[derive(Clone, Debug)]
pub struct Checked<T>(pub Option<T>);

impl<C, T: Field<C>> Field<C> for Checked<T> {
    const LIST: bool = T::LIST;

    fn read(node: &Node, key: &str, known: &C, r: &mut Reading) -> Option<Self> {
        Some(Checked(T::read(node, key, known, r)))
    }

    fn expects() -> String {
        T::expects()
    }

    fn choices() -> Vec<Choice> {
        T::choices()
    }

    fn fields() -> Vec<About> {
        T::fields()
    }

    fn unread() -> Option<Self> {
        Some(Checked(None))
    }
}

/// A section that needs to know what others say (`L`): read once they are.
#[derive(Clone, Debug)]
pub struct Later<L, T>(Node, String, std::marker::PhantomData<(L, T)>);

impl<L, T: Field<L>> Later<L, T> {
    pub fn read_with(&self, known: &L, r: &mut Reading) -> Option<T> {
        T::read(&self.0, &self.1, known, r)
    }

    pub fn node(&self) -> &Node {
        &self.0
    }
}

impl<C, L, T: Field<L>> Field<C> for Later<L, T> {
    fn read(node: &Node, key: &str, _: &C, _: &mut Reading) -> Option<Self> {
        Some(Later(node.clone(), key.to_string(), std::marker::PhantomData))
    }

    fn expects() -> String {
        T::expects()
    }

    fn fields() -> Vec<About> {
        T::fields()
    }
}

/// Types whose values are a few names: (name, value or none if planned, meaning).
pub trait Named: Copy + 'static {
    const NAMES: &'static [(&'static str, Option<Self>, &'static str)];
}

impl<C, T: Named> Field<C> for T {
    fn read(node: &Node, key: &str, _: &C, r: &mut Reading) -> Option<Self> {
        let Value::Text(text, _) = &node.value else {
            return r.wrong_type(node, key, &<T as Field<C>>::expects());
        };
        match T::NAMES.iter().find(|n| n.0.eq_ignore_ascii_case(text)) {
            Some((_, Some(value), _)) => Some(*value),
            Some((name, None, _)) => r.fail(node, key, format!("'{name}' is {NOT_YET}")),
            None => {
                let available: Vec<&str> = T::NAMES.iter().filter(|n| n.1.is_some()).map(|n| n.0).collect();
                r.fail(node, key, unknown("value", text, &available))
            }
        }
    }

    fn expects() -> String {
        let names: Vec<String> = T::NAMES.iter().filter(|n| n.1.is_some()).map(|n| format!("\"{}\"", n.0)).collect();
        names.join(" or ")
    }

    fn choices() -> Vec<Choice> {
        T::NAMES.iter().map(|&(name, value, about)| Choice { name, available: value.is_some(), about }).collect()
    }
}

/// The name of a value.
pub fn name_of<T: Named + PartialEq>(value: T) -> &'static str {
    T::NAMES.iter().find(|n| n.1 == Some(value)).expect("every value has a name").0
}
