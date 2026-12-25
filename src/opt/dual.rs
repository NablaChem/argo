//! Numbers that carry their derivatives with respect to the positions of up to four atoms, so that
//! an internal coordinate is written once, as its value.

use std::ops::{Add, Div, Mul, Sub};

#[derive(Clone, Copy)]
pub struct Dual {
    pub v: f64,
    pub d: [f64; 12],
}

impl Dual {
    fn map(self, v: f64, slope: f64) -> Dual {
        Dual { v, d: self.d.map(|d| d * slope) }
    }

    fn with(self, o: Dual, v: f64, a: f64, b: f64) -> Dual {
        Dual { v, d: std::array::from_fn(|i| a * self.d[i] + b * o.d[i]) }
    }

    pub fn sqrt(self) -> Dual {
        let r = self.v.sqrt();
        self.map(r, 0.5 / r)
    }

    pub fn atan2(self, x: Dual) -> Dual {
        let n = self.v * self.v + x.v * x.v;
        self.with(x, self.v.atan2(x.v), x.v / n, -self.v / n)
    }
}

impl Add for Dual {
    type Output = Dual;
    fn add(self, o: Dual) -> Dual {
        self.with(o, self.v + o.v, 1.0, 1.0)
    }
}
impl Sub for Dual {
    type Output = Dual;
    fn sub(self, o: Dual) -> Dual {
        self.with(o, self.v - o.v, 1.0, -1.0)
    }
}
impl Mul for Dual {
    type Output = Dual;
    fn mul(self, o: Dual) -> Dual {
        self.with(o, self.v * o.v, o.v, self.v)
    }
}
impl Div for Dual {
    type Output = Dual;
    fn div(self, o: Dual) -> Dual {
        self.with(o, self.v / o.v, 1.0 / o.v, -self.v / (o.v * o.v))
    }
}

pub type Vec3 = [Dual; 3];

/// Position `r` of the atom `slot` (0 to 3) of a coordinate.
pub fn position(r: [f64; 3], slot: usize) -> Vec3 {
    std::array::from_fn(|k| {
        let mut d = [0.0; 12];
        d[3 * slot + k] = 1.0;
        Dual { v: r[k], d }
    })
}

pub fn constant(r: [f64; 3]) -> Vec3 {
    r.map(|v| Dual { v, d: [0.0; 12] })
}

pub fn sub(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|k| a[k] - b[k])
}

pub fn dot(a: Vec3, b: Vec3) -> Dual {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

pub fn unit(a: Vec3) -> Vec3 {
    let n = dot(a, a).sqrt();
    a.map(|x| x / n)
}
