//! Whether a stationary point is a minimum: the sign of the lowest curvature, without the Hessian (as
//! Deglmann, Furche, J. Chem. Phys. 117, 9535 (2002) and Sharada, Bell, Head-Gordon, J. Chem. Phys. 140,
//! 164115 (2014) do with Davidson's method).
//!
//! The Lanczos method finds it from products of the Hessian with single directions, each a difference
//! of the gradient there and the one at the stationary point. The number of products depends on the spread of the eigenvalues, which is large
//! (stretches against torsions). But congruence does not change signs (Sylvester's law of inertia): with
//! the optimizer's own model H₀ = LLᵀ, the matrix L⁻¹HL⁻ᵀ has as many negative eigenvalues as H, and
//! its others are around 1. A negative one stands out within a few products.
//!
//! The first direction is random, so that it has a part along every motion, also those that a symmetric
//! geometry has no gradient along. A direction of negative curvature is proof of a saddle point; that
//! there is none is known to the error estimate of the Lanczos method.
//!
//! One-sided differences have an error from third derivatives, linear in the displacement, and one from the
//! gradients' own errors, inverse to it: the displacement is the square root of these. A small
//! or negative curvature is taken again from both sides, and everything if the two contradict each other.
//!
//! The motions are those the constraints leave, on the surface that includes the constraints' forces.

use super::Surface;
use super::constraints::Active;
use super::linalg::{Factor, axpy, dot, eigen, max_abs, minus, norm, project_out, scaled};
use crate::papers::{Paper, used};
use faer::Mat;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Nature {
    Minimum,
    Saddle,
    /// Curvature zero within the errors of the gradients along some motion.
    Flat,
}

#[derive(Clone, Copy, Debug)]
pub struct Minimum {
    pub nature: Nature,
    /// Curvature along the softest direction found (hartree/bohr²).
    pub curvature: f64,
}

pub struct Check {
    pub minimum: Minimum,
    /// The direction of that curvature, of length 1.
    pub direction: Vec<f64>,
    pub evaluations: usize,
}

/// Largest displacement of an atom's coordinate for a difference of gradients from both sides (bohr).
const DISPLACEMENT: f64 = 0.05;
/// Products at least, for a mode the first direction has little of to grow, and at most.
const PRODUCTS: [usize; 2] = [10, 40];
/// Curvatures below this are confirmed by a difference from both sides.
const SMALL: f64 = 5e-3;
/// Curvatures closer to zero than this say nothing (hartree/bohr²).
const ZERO: f64 = 2e-5;

/// Evaluations a check is expected to need for `n` coordinates.
pub fn expected_evaluations(n: usize) -> usize {
    n.min(PRODUCTS[0] + 2) + 1
}

/// `whitening` is the factor of the model, `lambda` the forces of the constraints at `x`, where the gradient
/// is `gradient`.
#[allow(clippy::too_many_arguments)]
pub fn check(
    surface: &mut dyn Surface,
    x: &[f64],
    gradient: &[f64],
    whitening: &Factor,
    blocked: &[Vec<f64>],
    active: &Active,
    lambda: &[f64],
) -> Result<Check, String> {
    let free = x.len() - blocked.len();
    if free == 0 {
        let minimum = Minimum { nature: Nature::Minimum, curvature: f64::INFINITY };
        return Ok(Check { minimum, direction: vec![0.0; x.len()], evaluations: 0 });
    }
    // The curvature along a direction of the atoms, and that direction made of length 1.
    let unit = |w: &[f64], theta: f64| {
        let v = project_out(blocked, &whitening.backward(w));
        let n = norm(&v);
        (theta * dot(w, w) / (n * n), scaled(&v, 1.0 / n))
    };
    if let Some(h) = surface.hessian(x, expected_evaluations(free))? {
        let h = h - active.curvature(x, lambda);
        let (e, u) = eigen(&whitening.whitened(&super::linalg::deflated(&h, blocked)));
        let (curvature, direction) = unit(u.col_as_slice(0), e[0]);
        let minimum = Minimum { nature: nature(curvature, ZERO), curvature };
        return Ok(Check { minimum, direction, evaluations: 0 });
    }
    used(&[Paper::Lanczos1950, Paper::DeglmannFurche2002, Paper::Sharada2014]);
    // Errors of the gradients become errors of a curvature.
    let noise = surface.noise().gradient;
    let zero = ZERO.max(2.0 * noise / DISPLACEMENT);

    let mut evaluations = 0;
    let here = minus(gradient, &active.force(x, lambda));
    let mut displaced = |surface: &mut dyn Surface, v: &[f64], h: f64| -> Result<Vec<f64>, String> {
        let y = axpy(x, h, v);
        evaluations += 1;
        Ok(minus(&surface.evaluate(&y)?.gradient, &active.force(&y, lambda)))
    };
    let first = whitening.transposed_times(&project_out(blocked, &random(x.len())));
    // Differences from one side need half the gradients, but have an error of half the third derivative
    // times the displacement, next to that of the gradients divided by it. The third derivatives of bonds
    // are about one: the sum is least for
    let small = noise.sqrt().clamp(1e-3, DISPLACEMENT);
    let mut both_sides = false;
    let (mut basis, mut images): (Vec<Vec<f64>>, Vec<Vec<f64>>) = (Vec::new(), Vec::new());
    let mut next = first.clone();
    loop {
        next = scaled(&next, 1.0 / norm(&next));
        let v = project_out(blocked, &whitening.backward(&next));
        let hv = if both_sides {
            let h = DISPLACEMENT / max_abs(&v);
            let (p, m) = (displaced(surface, &v, h)?, displaced(surface, &v, -h)?);
            scaled(&minus(&p, &m), 0.5 / h)
        } else {
            let h = small / max_abs(&v);
            scaled(&minus(&displaced(surface, &v, h)?, &here), 1.0 / h)
        };
        images.push(whitening.forward(&project_out(blocked, &hv)));
        basis.push(next);

        let k = basis.len();
        let t = Mat::from_fn(k, k, |a, b| 0.5 * (dot(&basis[a], &images[b]) + dot(&basis[b], &images[a])));
        let (e, u) = eigen(&t);
        let combine = |of: &[Vec<f64>]| {
            of.iter().zip(u.col_as_slice(0)).fold(vec![0.0; x.len()], |sum, (b, &c)| axpy(&sum, c, b))
        };
        let ritz = combine(&basis);
        let (curvature, direction) = unit(&ritz, e[0]);
        let residual = axpy(&combine(&images), -e[0], &ritz);
        surface.progress(&format!("    direction {k:>2}: lowest curvature {curvature:+.1e}"));
        next = project_out(&basis, &images[k - 1]);
        let exhausted = k >= free || norm(&next) < 1e-6 || k >= PRODUCTS[1];
        let certain = k >= PRODUCTS[0] && e[0] > 1.5 * norm(&residual);
        // (A clearly negative curvature may still become a more negative one: a better way down.)
        let negative = curvature < -zero && (e[0] < -0.02 || norm(&residual) < -e[0]);
        if exhausted || certain || negative {
            let mut curvature = curvature;
            if curvature < SMALL {
                let h = DISPLACEMENT / max_abs(&direction);
                let (p, m) = (displaced(surface, &direction, h)?, displaced(surface, &direction, -h)?);
                curvature = dot(&direction, &minus(&p, &m)) * 0.5 / h;
                if negative && curvature > -zero && !exhausted {
                    // The differences are not good enough: again, with better ones.
                    if !both_sides {
                        surface.progress("    not confirmed: again with differences from both sides");
                        both_sides = true;
                        (next, basis, images) = (first.clone(), Vec::new(), Vec::new());
                    }
                    continue;
                }
            }
            let nature = nature(curvature, zero);
            return Ok(Check { minimum: Minimum { nature, curvature }, direction, evaluations });
        }
    }
}

fn nature(curvature: f64, zero: f64) -> Nature {
    match curvature {
        c if c < -zero => Nature::Saddle,
        c if c < 0.0 => Nature::Flat,
        _ => Nature::Minimum,
    }
}

/// The same numbers between −1 and 1 every time.
fn random(n: usize) -> Vec<f64> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        })
        .collect()
}
