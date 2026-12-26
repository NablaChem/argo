//! Masses of the isotopes, from `data/isotopes.txt`.

const TABLE: &str = include_str!("../../data/isotopes.txt");

/// The mass (dalton) of the isotope with mass number `isotope`, or of the most abundant one, of an element.
pub fn mass(symbol: &str, isotope: Option<u32>) -> Option<f64> {
    let lines = TABLE.lines().filter(|l| !l.starts_with('#'));
    lines.map(|l| l.split_whitespace().collect::<Vec<_>>()).find_map(|w| {
        let wanted = match isotope {
            Some(a) => w[1].parse() == Ok(a),
            None => w.len() == 4,
        };
        (w[0].eq_ignore_ascii_case(symbol) && wanted).then(|| w[2].parse().expect("a mass"))
    })
}

/// Isotope and element of a label: `2H` or `H`.
pub fn split(label: &str) -> (Option<u32>, &str) {
    let digits = label.len() - label.trim_start_matches(|c: char| c.is_ascii_digit()).len();
    let (number, symbol) = label.split_at(digits);
    (if number.is_empty() { None } else { Some(number.parse().unwrap_or(u32::MAX)) }, symbol)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masses_by_label_and_of_the_most_abundant_isotope() {
        let of = |label| {
            let (a, s) = split(label);
            mass(s, a)
        };
        assert_eq!(of("H"), Some(1.00782503223));
        assert_eq!(of("2h"), Some(2.01410177812));
        assert_eq!(of("Cl"), of("35Cl"));
        assert_eq!(of("Br"), of("79Br"));
        assert_eq!((of("99H"), of("99999999999H"), of("2"), of("")), (None, None, None, None));
        for z in 1..=54 {
            let symbol = super::super::molecule::symbol(z);
            let m = mass(symbol, None).unwrap_or_else(|| panic!("{symbol}"));
            assert!(m > z as f64 && m < 3.0 * z as f64 + 1.0, "{symbol} {m}");
        }
    }
}
