//! The manual of this very binary: made from the declarations its reader and its output work with
//! (`input::fields`, `input::PROPERTIES`, `output::FIELDS`, `output::ARRAYS`), so that it cannot be out of date.

use crate::input::{self, About, EXAMPLE, PROPERTIES};
use crate::output::{ARRAYS, FIELDS};

pub const USAGE: &str = "\
usage: argo run <input.toml> <result.json> [limits]    compute
       argo check <input.toml> [limits]                everything that is wrong with the input; computes nothing
       argo estimate <input.toml> [limits]             the expected time, memory and disk of the plan
       argo plan [input.toml] [limits]                 the plan as Graphviz text (without input: every algorithm)
       argo docs                                       the manual of this version as Markdown
limits: --max-memory <size>  (default 75% of physical memory; sizes such as 2GB, 512MB)
        --max-disk <size>    scratch space in the current directory (default: free space less 1 GB; 0: none)
        --max-cores <n>      (default: every core)";

/// The manual as one page of Markdown.
pub fn markdown() -> String {
    let mut out = format!(
        "<!-- made by `argo docs` (`make docs`): do not edit -->\n\n# argo {}\n\n\
         An input says which model, which molecule and which properties; argo decides how to compute them.\n\n\
         ## Commands\n\n```\n{USAGE}\n```\n\n\
         `argo check` prints one line per problem, `file:line:column: field: message`, and exits with status 1 if \
         there is one. `argo run` checks in the same way first.\n\n\
         ## Input\n\n\
         A [TOML](https://toml.io) file. The order of the sections does not matter. Atoms count from 0. Lengths are \
         in Å, angles in degrees. Fields that argo does not know are errors.\n\n```toml\n{EXAMPLE}```\n",
        env!("CARGO_PKG_VERSION")
    );
    section(&mut out, "", &input::fields());
    out += "\n### `[properties]`\n\n\
            Each is requested with `name = true`. Where there are several flavours, `name = true` takes the default \
            one, and `name.flavour = true` a certain one.\n\n| Property | Meaning | |\n|---|---|---|\n";
    for (i, p) in PROPERTIES.iter().enumerate() {
        let name = p.flavour.map_or(p.name.to_string(), |f| format!("{}.{f}", p.name));
        let default = p.flavour.is_some() && PROPERTIES[..i].iter().all(|q| q.name != p.name);
        let notes = [default.then_some("default"), p.target.is_none().then_some("not available yet")];
        let notes = notes.into_iter().flatten().collect::<Vec<_>>().join(", ");
        out += &format!("| `{name}` | {} | {notes} |\n", p.about);
    }
    for (name, needed, fields) in input::PARAMETERS {
        let takes = if *needed { "needs" } else { "can take" };
        out += &format!("\n`{name}` {takes} a table in place of `true`:\n");
        section(&mut out, &format!("[properties.{name}]"), &fields());
    }
    out += "\n### Not available yet\n\n| Field | Meaning |\n|---|---|\n";
    for (name, about) in input::PLANNED {
        out += &format!("| `{name}` | {about} |\n");
    }
    let names: Vec<String> = crate::integrals::basis_names().iter().map(|n| format!("`{n}`")).collect();
    out += &format!(
        "\n### Basis sets\n\n{}.\n\nA file (`.nw`) has a line `Element L` per shell, such as `O S`, each followed by \
         lines `exponent coefficient`.\n",
        names.join(", ")
    );
    let mut solvents: Vec<String> = crate::solvent::all().iter().map(|s| s.name.to_string()).collect();
    for (name, solvent) in crate::solvent::names().filter(|(name, s)| *name != s.name) {
        let at = crate::solvent::all().iter().position(|s| s == solvent).expect("a solvent");
        let first = !solvents[at].contains('`');
        solvents[at] += &format!("{}`{name}`", if first { " (or " } else { ", " });
    }
    let solvents: Vec<String> = (solvents.iter())
        .map(|s| match s.split_once(" (or ") {
            Some((name, others)) => format!("`{name}` (or {others})"),
            None => format!("`{s}`"),
        })
        .collect();
    out += &format!(
        "\n### Solvents\n\nThose of the Minnesota Solvent Descriptor Database. Case, spaces and hyphens do not \
         matter. Others are given by their parameters, `[environment.solvent]`.\n\n{}.\n",
        solvents.join(", ")
    );
    out += "\n## Result\n\n\
            `argo run water.toml water.json` writes\n\n\
            - `water.json`: the summary, whose fields are below;\n\
            - `water.npz`: the arrays, for `numpy.load`, and `events.jsonl`, the log of what argo decided on the way, \
            one JSON object per line with `time_s`, `event` and `message`;\n\
            - `water.xyz`: with `[optimize]`, every geometry on the way.\n\n\
            All are written at the start, after every step of an optimization, and at the end.\n\n\
            ```sh\njq .status water.json\njq .properties.energy.value water.json\n\
            python -c 'import numpy; print(numpy.load(\"water.npz\")[\"forces\"])'\n\
            unzip -p water.npz events.jsonl | jq .message\n```\n\n\
            ### Summary\n\n`[]` is any item of a list, `*` the name of an array. Fields that do not apply are \
            missing.\n\n| Field | Unit | Meaning |\n|---|---|---|\n";
    for (path, unit, about) in FIELDS {
        out += &format!("| `{path}` | {unit} | {about} |\n");
    }
    out += "\n### Arrays\n\n| Array | Dimensions | Unit | Meaning |\n|---|---|---|---|\n";
    for (name, shape, unit, about) in ARRAYS {
        out += &format!("| `{name}` | {shape} | {unit} | {about} |\n");
    }
    out
}

/// A table of the fields of the section `name`, then its sections.
fn section(out: &mut String, name: &str, fields: &[About]) {
    if !name.is_empty() {
        *out += &format!("\n### `{name}`\n");
    }
    *out += "\n| Field | Value | Default | Meaning |\n|---|---|---|---|\n";
    for f in fields {
        let (value, default) = match f.default {
            _ if f.expects.starts_with("a table with ") && !f.fields.is_empty() && !f.list => {
                ("a section".into(), required(f))
            }
            Some(d) if d.starts_with(['"', '[']) || d.parse::<f64>().is_ok() => (f.expects.clone(), format!("`{d}`")),
            _ => (f.expects.clone(), required(f)),
        };
        *out += &format!("| `{}` | {} | {default} | {} |\n", f.name, code(&value), f.about);
    }
    for f in fields.iter().filter(|f| f.choices.iter().any(|c| !c.about.is_empty())) {
        *out += &format!("\n`{}`:\n\n", f.name);
        for c in &f.choices {
            let planned = if c.available { "" } else { " (not available yet)" };
            *out += &format!("- `\"{}\"`: {}{planned}\n", c.name, c.about);
        }
    }
    for f in fields.iter().filter(|f| !f.fields.is_empty()) {
        let path =
            if name.is_empty() { f.name.to_string() } else { format!("{}.{}", name.trim_matches(['[', ']']), f.name) };
        section(out, &if f.list { format!("[[{path}]]") } else { format!("[{path}]") }, &f.fields);
    }
}

fn required(f: &About) -> String {
    f.default.map_or("required".into(), |d| if d.is_empty() { "none".into() } else { d.to_string() })
}

/// The quoted words of a text as code.
fn code(text: &str) -> String {
    text.split(' ')
        .map(|w| if w.starts_with('"') { format!("`{w}`") } else { w.to_string() })
        .collect::<Vec<_>>()
        .join(" ")
}
