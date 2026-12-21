//! Lebedev–Laikov quadrature rules on the unit sphere (`data/grid/lebedev.txt`, exported by
//! `tools/export_lebedev.py`).

use std::collections::HashMap;
use std::sync::OnceLock;

const DATA: &str = include_str!("../../data/grid/lebedev.txt");

/// Points on the unit sphere with their weights, which add up to 1.
pub type Rule = Vec<([f64; 3], f64)>;

/// The rule with `points` points. Panics if there is none: grids name only rules in the data.
pub fn rule(points: usize) -> &'static Rule {
    static RULES: OnceLock<HashMap<usize, Rule>> = OnceLock::new();
    &RULES.get_or_init(read)[&points]
}

fn read() -> HashMap<usize, Rule> {
    let mut rules = HashMap::new();
    let mut points = 0;
    for line in DATA.lines().filter(|l| !l.starts_with('#')) {
        if let Some(head) = line.strip_prefix("rule ") {
            points = head.split(' ').next().and_then(|n| n.parse().ok()).expect("number of points");
            continue;
        }
        let v: Vec<f64> = line.split_whitespace().map(|x| x.parse().expect("number")).collect();
        rules.entry(points).or_insert_with(Rule::new).extend(orbit([v[0], v[1], v[2]]).into_iter().map(|p| (p, v[3])));
    }
    rules
}

/// Every distinct permutation and sign of `p`.
fn orbit(p: [f64; 3]) -> Vec<[f64; 3]> {
    let mut out: Vec<[f64; 3]> = Vec::with_capacity(48);
    for perm in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
        for signs in 0..8 {
            let q = std::array::from_fn(|k| if signs >> k & 1 == 1 { -p[perm[k]] } else { p[perm[k]] });
            // −0 = 0: signs of zeros give no new point.
            if !out.contains(&q) {
                out.push(q);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A rule of degree n integrates every polynomial up to degree n: checked with x^2k and with
    /// x²y²z² (1/105).
    #[test]
    fn rules_integrate_polynomials_up_to_their_degree() {
        let heads = DATA.lines().filter_map(|l| l.strip_prefix("rule "));
        for head in heads {
            let (n, degree) = head.split_once(' ').unwrap();
            let (n, degree): (usize, i32) = (n.parse().unwrap(), degree.parse().unwrap());
            let r = rule(n);
            assert_eq!(r.len(), n);
            let mean = |f: &dyn Fn(&[f64; 3]) -> f64| r.iter().map(|(p, w)| w * f(p)).sum::<f64>();
            for k in 0..=degree / 2 {
                let exact = 1.0 / (2 * k + 1) as f64;
                assert!((mean(&|p| p[0].powi(2 * k)) - exact).abs() < 1e-13, "{n} points, x^{}", 2 * k);
            }
            if degree >= 6 {
                assert!((mean(&|p| (p[0] * p[1] * p[2]).powi(2)) - 1.0 / 105.0).abs() < 1e-14, "{n} points");
            }
        }
    }
}
