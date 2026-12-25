//! The TOML reader (it agreed with tomli 2.5, TOML 1.1, on 300000 random texts; dates aside).

use super::toml::*;

/// The tree as compact text.
fn shown(v: &Value) -> String {
    match v {
        Value::Text(s, _) => format!("{s:?}"),
        Value::Integer(i) => i.to_string(),
        Value::Float(x) => format!("{x:?}"),
        Value::Boolean(b) => b.to_string(),
        Value::Array(a) => format!("[{}]", a.iter().map(|n| shown(&n.value)).collect::<Vec<_>>().join(" ")),
        Value::Table(t) => table(t),
    }
}

fn table(t: &Table) -> String {
    let entries: Vec<String> = t.entries.iter().map(|e| format!("{}={}", e.key, shown(&e.node.value))).collect();
    format!("{{{}}}", entries.join(" "))
}

#[test]
fn valid_texts() {
    for (text, tree) in [
        ("", "{}"),
        ("# only a comment\n\n", "{}"),
        ("a = 1 # one\r\nb=-2\n", "{a=1 b=-2}"),
        ("a = 1_000\nb = 0x1F\nc = 0o17\nd = 0b101\ne = +0", "{a=1000 b=31 c=15 d=5 e=0}"),
        ("a = 1.5\nb = -2e3\nc = 1_0.2_5E-1\nd = -inf", "{a=1.5 b=-2000.0 c=1.025 d=-inf}"),
        ("a = true\nb = false", "{a=true b=false}"),
        (r#"a = "x\t\"\u00e9\\""#, r#"{a="x\t\"é\\"}"#),
        (r"a = 'C:\n'", r#"{a="C:\\n"}"#),
        ("a = \"\"\nb = ''", r#"{a="" b=""}"#),
        ("a = \"\"\"\nx\ny\"\"\"", r#"{a="x\ny"}"#),
        ("a = \"\"\"x \\\n   y\"\"\"", r#"{a="x y"}"#),
        ("a = '''\n'x' ''y'''''", r#"{a="'x' ''y''"}"#),
        ("a = \"\"\"\"\"\"", r#"{a=""}"#),
        ("a = [1, 'b', [2.0],]\nb = [ # list\n  1,\n\n  2 # two\n]", "{a=[1 \"b\" [2.0]] b=[1 2]}"),
        ("a.b.c = 1\na.b.d = 2\n\"x y\" . 'z' = 3", "{a={b={c=1 d=2}} x y={z=3}}"),
        ("[a]\nx = 1\n[a.b]\ny = 2\n[c.d]\n[c]\nz = 3", "{a={x=1 b={y=2}} c={d={} z=3}}"),
        ("[[a]]\nx = 1\n[a.b]\ny = 2\n[[a]]\nx = 3", "{a=[{x=1 b={y=2}} {x=3}]}"),
        ("a = { b = 1, c.d = 2 }\nb = {}\nc = {\n x = 1,\n}", "{a={b=1 c={d=2}} b={} c={x=1}}"),
    ] {
        let (t, errors) = parse(text);
        assert_eq!((table(&t).as_str(), &errors[..]), (tree, &[][..]), "{text}");
    }
}

#[test]
fn errors_say_where_and_what_to_do() {
    for (text, line, column, message) in [
        ("a = 1 # \u{0}", 1, 9, "after the end"),
        ("a = def2-svp", 1, 5, "'def2-svp' needs quotes: \"def2-svp\""),
        ("a = True", 1, 5, "write true or false"),
        ("a = null", 1, 5, "leave the key out instead"),
        ("a = 1979-05-27", 1, 5, "dates and times are not used"),
        ("a = 01", 1, 5, "'01' is not a number"),
        ("a = 1.", 1, 5, "is not a number"),
        ("a = 1__0", 1, 5, "is not a number"),
        ("a = 99999999999999999999", 1, 5, "is not a number"),
        ("a =", 1, 4, "expected a value"),
        ("a = 1 b = 2", 1, 5, "is not a number"),
        ("a = 'x' y", 1, 9, "one key or section per line"),
        ("hf/cc-pvdz\n", 1, 3, "expected 'hf = value' or a [section]"),
        ("- forces\n", 1, 3, "expected '- = value'"),
        ("a = 1\na = 2", 2, 1, "'a' given twice"),
        ("[a]\n[a]", 2, 2, "section 'a' given twice"),
        ("a = 1\n[a]", 2, 2, "section 'a' given twice"),
        ("a = 1\na.b = 2", 2, 1, "'a' has a value already"),
        ("a = {}\n[a.b]", 2, 2, "'a' is complete"),
        ("[a.b]\n[a]\nb.c = 1", 3, 1, "'b' has a section of its own"),
        ("a = [1, 2", 1, 5, "the list has no ']'"),
        ("a = [1 2]", 1, 6, "is not a number"),
        ("a = { b = 1", 1, 5, "the table has no '}'"),
        ("a = \"x\nb = 1", 1, 5, "the string has no closing \""),
        ("a = '''x\nb = 1", 1, 5, "the string has no closing '''"),
        (r#"a = "\q""#, 1, 6, "unknown escape"),
        ("[a\nb = 1", 1, 3, "expected ']' after the name of the section"),
        ("= 1", 1, 1, "expected a key, not '='"),
    ] {
        let (_, errors) = parse(text);
        assert_eq!(errors.len(), 1, "{text}: {errors:?}");
        assert_eq!((errors[0].0.line, errors[0].0.column), (line, column), "{text}: {}", errors[0].1);
        assert!(errors[0].1.contains(message), "{text}: {}", errors[0].1);
    }
}

/// One mistake is one error, and what follows is still read.
#[test]
fn reading_goes_on_after_an_error() {
    let (t, errors) = parse("a = x\nb = [\n 1,\n y,\n 2,\n]\nc = 3\n[d\ne = 1\n[f]\ng = yes\nh = 4\n");
    let lines: Vec<usize> = errors.iter().map(|e| e.0.line).collect();
    assert_eq!(lines, [1, 4, 8, 11], "{errors:?}");
    // (The keys after a wrong header belong nowhere.)
    assert_eq!(table(&t), "{c=3 f={h=4}}");
}

#[test]
fn nothing_makes_it_panic() {
    // An error at the start of a line that looks like a key.
    assert_eq!(parse("\"\"\" = 1\na = 1").1.len(), 1);
    let text = super::EXAMPLE;
    let chars: Vec<char> = text.chars().collect();
    for i in 0..chars.len() {
        for c in ['"', '\'', '[', ']', '{', '=', '\\', '\n', '.', 'é', '\0'] {
            let mut changed = chars.clone();
            changed[i] = c;
            parse(&changed.iter().collect::<String>());
        }
        parse(&chars[..i].iter().collect::<String>());
    }
    parse(&"a = ".chars().chain(std::iter::repeat_n('[', 100_000)).collect::<String>());
}
