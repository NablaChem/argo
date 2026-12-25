//! TOML 1.1 without dates: text into a tree that knows where everything stands. It goes on after an error, so
//! that all of them are found. What the keys mean is no concern of this file.

/// A place in the text, from 1.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct At {
    pub line: usize,
    pub column: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    /// The text and the line its first character is in.
    Text(String, usize),
    Integer(i64),
    Float(f64),
    Boolean(bool),
    Array(Vec<Node>),
    Table(Table),
}

impl Value {
    /// What it is, for messages.
    pub fn name(&self) -> &'static str {
        match self {
            Value::Text(..) => "a string",
            Value::Integer(_) => "an integer",
            Value::Float(_) => "a number",
            Value::Boolean(_) => "a boolean",
            Value::Array(_) => "a list",
            Value::Table(_) => "a table",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub value: Value,
    pub at: At,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub key: String,
    /// The place of the key.
    pub at: At,
    pub node: Node,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Table {
    pub entries: Vec<Entry>,
    origin: Origin,
}

/// How a table came about, which decides who may add to it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum Origin {
    /// On the way to another one: `a` of `[a.b]`.
    #[default]
    Implied,
    Header,
    /// By a dotted key: `a` of `a.b = 1`.
    Dotted,
    /// `{ … }`: complete.
    Inline,
    /// One of `[[a]]`.
    Listed,
}

impl Table {
    pub fn get(&self, key: &str) -> Option<&Node> {
        self.entries.iter().find(|e| e.key == key).map(|e| &e.node)
    }
}

/// A syntax error and its place.
pub type Error = (At, String);
type Outcome<T> = Result<T, Error>;
type Key = (String, At);

/// Lists and tables inside each other at most.
const DEPTH: usize = 50;

/// The tree of all that could be read, and all errors.
pub fn parse(text: &str) -> (Table, Vec<Error>) {
    let chars = text.strip_prefix('\u{feff}').unwrap_or(text).chars().collect();
    let mut p = Parser { chars, i: 0, at: At { line: 1, column: 1 }, depth: 0 };
    let (mut root, mut errors) = (Table::default(), Vec::new());
    // The table the keys go to; none after a wrong header.
    let mut header: Option<Vec<Key>> = Some(Vec::new());
    loop {
        p.blank();
        if p.peek().is_none() {
            return (root, errors);
        }
        let start = p.i;
        let is_header = p.peek() == Some('[');
        let result = if is_header {
            header = None;
            p.header(&mut root).map(|h| header = Some(h))
        } else {
            p.assignment().and_then(|(key, node)| match &header {
                Some(h) => insert(walk(&mut root, h, None)?, key, node),
                None => Ok(()),
            })
        };
        if let Err(e) = result.and_then(|_| p.end_of_line()) {
            errors.push(e);
            p.recover(start);
        }
    }
}

/// The table at `path` from `table`, made on the way with `origin` where there is none (`None`: all exist).
fn walk<'t>(mut table: &'t mut Table, path: &[Key], origin: Option<Origin>) -> Outcome<&'t mut Table> {
    for (key, at) in path {
        let i = match table.entries.iter().position(|e| e.key == *key) {
            Some(i) => i,
            None => {
                let value = Value::Table(Table { entries: Vec::new(), origin: origin.unwrap_or_default() });
                table.entries.push(Entry { key: key.clone(), at: *at, node: Node { value, at: *at } });
                table.entries.len() - 1
            }
        };
        let next = match &mut table.entries[i].node.value {
            Value::Table(t) => Some(t),
            // The keys after [[a]] belong to the last one.
            Value::Array(list) => match list.last_mut() {
                Some(Node { value: Value::Table(t), .. }) if t.origin == Origin::Listed => Some(t),
                _ => None,
            },
            _ => None,
        };
        table = match next {
            Some(t) if t.origin == Origin::Inline => return Err((*at, format!("'{key}' is complete: {{ … }}"))),
            Some(t) if origin == Some(Origin::Dotted) && t.origin != Origin::Dotted => {
                return Err((*at, format!("'{key}' has a section of its own: put it there")));
            }
            Some(t) => t,
            None => return Err((*at, format!("'{key}' has a value already"))),
        };
    }
    Ok(table)
}

/// Gives the (dotted) key a value.
fn insert(table: &mut Table, mut path: Vec<Key>, node: Node) -> Outcome<()> {
    let (key, at) = path.pop().expect("a key has a part");
    let table = walk(table, &path, Some(Origin::Dotted))?;
    if table.get(&key).is_some() {
        return Err((at, format!("'{key}' given twice")));
    }
    table.entries.push(Entry { key, at, node });
    Ok(())
}

struct Parser {
    chars: Vec<char>,
    i: usize,
    at: At,
    depth: usize,
}

fn is_bare(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == '-'
}

impl Parser {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.i).copied()
    }

    fn starts_with(&self, s: &str) -> bool {
        s.chars().enumerate().all(|(k, c)| self.chars.get(self.i + k) == Some(&c))
    }

    fn next(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.i += 1;
        self.at = if c == '\n' {
            At { line: self.at.line + 1, column: 1 }
        } else {
            At { column: self.at.column + 1, ..self.at }
        };
        Some(c)
    }

    fn take(&mut self, s: &str) -> bool {
        let found = self.starts_with(s);
        if found {
            for _ in s.chars() {
                self.next();
            }
        }
        found
    }

    fn error<T>(&self, message: impl Into<String>) -> Outcome<T> {
        Err((self.at, message.into()))
    }

    fn spaces(&mut self) {
        while matches!(self.peek(), Some(' ' | '\t')) {
            self.next();
        }
    }

    fn comment(&mut self) {
        if self.peek() == Some('#') {
            // TOML has no control characters in comments.
            while self.peek().is_some_and(|c| c == '\t' || !c.is_ascii_control()) {
                self.next();
            }
        }
    }

    /// Spaces, line ends and comments.
    fn blank(&mut self) {
        loop {
            self.spaces();
            self.comment();
            if !(self.take("\n") || self.take("\r\n")) {
                return;
            }
        }
    }

    fn end_of_line(&mut self) -> Outcome<()> {
        self.spaces();
        self.comment();
        match self.peek() {
            None => Ok(()),
            _ if self.take("\n") || self.take("\r\n") => Ok(()),
            Some(c) => self.error(format!("'{c}' after the end: one key or section per line")),
        }
    }

    /// Goes to the next line that looks like a key or a section, after the one that began at `start`.
    fn recover(&mut self, start: usize) {
        while (self.at.column > 1 || self.i == start) && self.peek().is_some() {
            self.next();
        }
        while self.peek().is_some() {
            let line: String = self.chars[self.i..].iter().take_while(|c| **c != '\n').collect();
            let line = line.trim();
            let key = |s: &str| {
                let s = s.trim();
                !s.is_empty() && s.chars().all(|c| is_bare(c) || matches!(c, '.' | ' ' | '"' | '\''))
            };
            let section = line.strip_prefix('[').and_then(|l| l.split_once(']')).is_some_and(|(name, _)| {
                let name = name.trim_start_matches('[');
                key(name) && name.contains(|c: char| c.is_ascii_alphabetic())
            });
            if section || line.split_once('=').is_some_and(|(k, _)| key(k)) {
                return;
            }
            while !matches!(self.next(), None | Some('\n')) {}
        }
    }

    /// `[a.b]` or `[[a.b]]`: makes the table and returns its path.
    fn header(&mut self, root: &mut Table) -> Outcome<Vec<Key>> {
        let list = self.take("[[");
        if !list {
            self.next();
        }
        let path = self.key()?;
        if !self.take(if list { "]]" } else { "]" }) {
            return self.error(format!("expected '{}' after the name of the section", if list { "]]" } else { "]" }));
        }
        let (last, before) = path.split_last().expect("a key has a part");
        let table = walk(root, before, Some(Origin::Implied))?;
        let (key, at) = last.clone();
        let new = |origin| Node { value: Value::Table(Table { entries: Vec::new(), origin }), at };
        let origin = if list { Origin::Listed } else { Origin::Header };
        match table.entries.iter_mut().find(|e| e.key == key).map(|e| &mut e.node.value) {
            None if list => {
                table.entries.push(Entry { key, at, node: Node { value: Value::Array(vec![new(origin)]), at } })
            }
            None => table.entries.push(Entry { key, at, node: new(origin) }),
            Some(Value::Table(t)) if t.origin == Origin::Implied && !list => t.origin = Origin::Header,
            Some(Value::Array(all))
                if list
                    && matches!(all.last(), Some(Node { value: Value::Table(t), .. }) if t.origin == Origin::Listed) =>
            {
                all.push(new(origin))
            }
            Some(_) => return Err((at, format!("section '{key}' given twice"))),
        }
        Ok(path)
    }

    fn assignment(&mut self) -> Outcome<(Vec<Key>, Node)> {
        let key = self.key()?;
        if !self.take("=") {
            let name = key.iter().map(|k| k.0.as_str()).collect::<Vec<_>>().join(".");
            return self.error(format!("expected '{name} = value' or a [section]"));
        }
        self.spaces();
        Ok((key, self.value()?))
    }

    /// `a.b."c d"` with the spaces around it.
    fn key(&mut self) -> Outcome<Vec<Key>> {
        let mut parts = Vec::new();
        loop {
            self.spaces();
            let at = self.at;
            let part = match self.peek() {
                Some('"' | '\'') if !self.starts_with("\"\"\"") && !self.starts_with("'''") => self.string()?.0,
                _ => {
                    let mut part = String::new();
                    while let Some(c) = self.peek().filter(|c| is_bare(*c)) {
                        part.push(c);
                        self.next();
                    }
                    if part.is_empty() {
                        return match self.peek() {
                            Some(c) if !matches!(c, '\n' | '\r') => self.error(format!("expected a key, not '{c}'")),
                            _ => self.error("expected a key"),
                        };
                    }
                    part
                }
            };
            parts.push((part, at));
            self.spaces();
            if !self.take(".") {
                return Ok(parts);
            }
        }
    }

    fn value(&mut self) -> Outcome<Node> {
        let at = self.at;
        let value = match self.peek() {
            Some('"' | '\'') => {
                let (text, line) = self.string()?;
                Value::Text(text, line)
            }
            Some('[') => Value::Array(self.nested(Self::array)?),
            Some('{') => Value::Table(self.nested(Self::inline)?),
            None | Some('\n' | '\r' | '#') => return self.error("expected a value"),
            _ => self.word()?,
        };
        Ok(Node { value, at })
    }

    fn nested<T>(&mut self, read: impl Fn(&mut Self) -> Outcome<T>) -> Outcome<T> {
        if self.depth == DEPTH {
            return self.error(format!("more than {DEPTH} lists and tables inside each other"));
        }
        self.depth += 1;
        let out = read(self);
        self.depth -= 1;
        out
    }

    fn array(&mut self) -> Outcome<Vec<Node>> {
        let start = self.at;
        self.next();
        let mut items = Vec::new();
        loop {
            self.blank();
            if self.take("]") {
                return Ok(items);
            }
            if self.peek().is_none() {
                return Err((start, "the list has no ']'".into()));
            }
            items.push(self.value()?);
            self.blank();
            if !self.take(",") && !matches!(self.peek(), None | Some(']')) {
                return self.error("expected ',' or ']' in the list");
            }
        }
    }

    fn inline(&mut self) -> Outcome<Table> {
        let start = self.at;
        self.next();
        let mut table = Table::default();
        loop {
            self.blank();
            if self.take("}") {
                close(&mut table);
                return Ok(table);
            }
            if self.peek().is_none() {
                return Err((start, "the table has no '}'".into()));
            }
            let (key, node) = self.assignment()?;
            insert(&mut table, key, node)?;
            self.blank();
            if !self.take(",") && !matches!(self.peek(), None | Some('}')) {
                return self.error("expected ',' or '}' in the table");
            }
        }
    }

    /// A string of any of the four kinds, and the line of its first character.
    fn string(&mut self) -> Outcome<(String, usize)> {
        let start = self.at;
        let quote = self.next().expect("a quote");
        let many = quote.to_string().repeat(2);
        let long = self.take(&many);
        if long {
            let _ = self.take("\n") || self.take("\r\n");
        }
        let line = self.at.line;
        let mut out = String::new();
        loop {
            let at = self.at;
            if long && self.starts_with(&quote.to_string().repeat(3)) {
                // Up to two quotes may stand before the closing ones.
                while self.starts_with(&quote.to_string().repeat(4)) && !out.ends_with(&many) {
                    out.push(quote);
                    self.next();
                }
                self.take(&quote.to_string().repeat(3));
                return Ok((out, line));
            }
            match self.next() {
                Some(c) if c == quote && !long => return Ok((out, line)),
                Some('\\') if quote == '"' => self.escape(at, long, &mut out)?,
                Some('\n') if long => out.push('\n'),
                Some('\r') if long && self.peek() == Some('\n') => {}
                None | Some('\n' | '\r') => {
                    let quotes = quote.to_string().repeat(if long { 3 } else { 1 });
                    return Err((start, format!("the string has no closing {quotes}")));
                }
                Some(c) if c.is_ascii_control() && c != '\t' => {
                    return Err((at, format!("control character {:?} in a string", c)));
                }
                Some(c) => out.push(c),
            }
        }
    }

    /// After a backslash.
    fn escape(&mut self, at: At, long: bool, out: &mut String) -> Outcome<()> {
        let c = self.next();
        let digits = match c {
            Some('x') => 2,
            Some('u') => 4,
            Some('U') => 8,
            _ => 0,
        };
        if digits > 0 {
            let code: String = (0..digits).filter_map(|_| self.next()).collect();
            let valid = code.len() == digits && code.chars().all(|c| c.is_ascii_hexdigit());
            let c = u32::from_str_radix(&code, 16).ok().filter(|_| valid).and_then(char::from_u32);
            out.push(c.ok_or_else(|| (at, format!("'{code}' is no character")))?);
            return Ok(());
        }
        match c {
            Some('b') => out.push('\u{8}'),
            Some('t') => out.push('\t'),
            Some('n') => out.push('\n'),
            Some('f') => out.push('\u{c}'),
            Some('r') => out.push('\r'),
            Some('e') => out.push('\u{1b}'),
            Some(c @ ('"' | '\\')) => out.push(c),
            // A backslash at the end of the line joins the next one.
            Some(' ' | '\t' | '\r' | '\n') if long => {
                let mut ended = c == Some('\n');
                while let Some(c) = self.peek().filter(|c| c.is_ascii_whitespace()) {
                    ended |= c == '\n';
                    self.next();
                }
                if !ended {
                    return Err((at, "a backslash before a space (write \\\\ for a backslash)".into()));
                }
            }
            _ => return Err((at, "unknown escape after a backslash (write \\\\, or '…' instead of \"…\")".into())),
        }
        Ok(())
    }

    /// A boolean or a number.
    fn word(&mut self) -> Outcome<Value> {
        let at = self.at;
        let mut word = String::new();
        while let Some(c) = self.peek().filter(|c| !matches!(c, ',' | ']' | '}' | '#' | '\n' | '\r')) {
            word.push(c);
            self.next();
        }
        let word = word.trim_end();
        match word {
            "true" => return Ok(Value::Boolean(true)),
            "false" => return Ok(Value::Boolean(false)),
            _ => {}
        }
        if let Some(number) = number(word) {
            return Ok(number);
        }
        let lower = word.to_ascii_lowercase();
        let message = match lower.as_str() {
            "true" | "yes" | "on" | "false" | "no" | "off" => format!("'{word}': write true or false"),
            "null" | "none" | "nil" => format!("'{word}': leave the key out instead"),
            _ if word.starts_with(|c: char| c.is_ascii_digit())
                && (word.contains(':') || word.matches('-').count() == 2) =>
            {
                format!("'{word}': dates and times are not used")
            }
            _ if word.starts_with(|c: char| c.is_ascii_digit() || "+-.".contains(c)) => {
                format!("'{word}' is not a number")
            }
            _ => format!("'{word}' needs quotes: \"{word}\""),
        };
        Err((at, message))
    }
}

/// Nobody may add to an inline table and those in it.
fn close(table: &mut Table) {
    table.origin = Origin::Inline;
    for e in &mut table.entries {
        if let Value::Table(t) = &mut e.node.value {
            close(t);
        }
    }
}

fn number(word: &str) -> Option<Value> {
    let (sign, digits) = match word.strip_prefix(['+', '-']) {
        Some(rest) => (&word[..1], rest),
        None => ("", word),
    };
    let negative = sign == "-";
    match digits {
        "inf" => return Some(Value::Float(if negative { f64::NEG_INFINITY } else { f64::INFINITY })),
        "nan" => return Some(Value::Float(f64::NAN)),
        _ => {}
    }
    // Digits of a radix, single underscores between them.
    let run = |s: &str, radix: u32| {
        let part = |p: &str| !p.is_empty() && p.chars().all(|c| c.is_digit(radix));
        s.split('_').all(part).then(|| s.replace('_', ""))
    };
    for (prefix, radix) in [("0x", 16), ("0o", 8), ("0b", 2)] {
        if let Some(d) = digits.strip_prefix(prefix) {
            let value = i64::from_str_radix(&run(d, radix)?, radix).ok()?;
            return sign.is_empty().then_some(Value::Integer(value));
        }
    }
    let (mantissa, exponent) = match digits.split_once(['e', 'E']) {
        Some((m, e)) => (m, Some(e)),
        None => (digits, None),
    };
    let (whole, fraction) = match mantissa.split_once('.') {
        Some((w, f)) => (w, Some(f)),
        None => (mantissa, None),
    };
    let whole = run(whole, 10)?;
    if whole.len() > 1 && whole.starts_with('0') {
        return None;
    }
    if fraction.is_none() && exponent.is_none() {
        return format!("{sign}{whole}").parse().ok().map(Value::Integer);
    }
    let fraction = fraction.map_or(Some("0".into()), |f| run(f, 10))?;
    let exponent = match exponent {
        None => "0".to_string(),
        Some(e) => {
            let digits = e.strip_prefix(['+', '-']).unwrap_or(e);
            format!("{}{}", if e.starts_with('-') { "-" } else { "" }, run(digits, 10)?)
        }
    };
    format!("{sign}{whole}.{fraction}e{exponent}").parse().ok().map(Value::Float)
}
