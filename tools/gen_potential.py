"""Generate src/integrals/potential_gen.rs: straight-line potential integrals per shell-pair class.

One type per class (la, lb). Its `eval` computes the [a + c] of one primitive
pair (a in level la, c up to level lb) by the Obara–Saika recurrence and contracts them with F in
both directions (see potential.rs). Only the intermediates the targets need are emitted, shared
subexpressions once. Which component of e the recurrence lowers is free: a random search with a
fixed seed picks the choice with the fewest operations.

Usage: python tools/gen_potential.py > src/integrals/potential_gen.rs
"""
import random
import sys

# Every class with la ≤ LMAX and la + lb ≤ LSUM: (f f) alone would be as large as all the others.
LMAX = 3
LSUM = 5

# Classes with more [a + c] than this contract them in loops, for smaller code.
LOOPS = 60

CLASSES = [(la, lb) for la in range(LMAX + 1) for lb in range(la + 1) if la + lb <= LSUM]


def cart(l):
    return [(lx, ly, l - lx - ly) for lx in range(l, -1, -1) for ly in range(l - lx, -1, -1)]


def upto(l):
    return [c for k in range(l + 1) for c in cart(k)]


def minus(e, i, n=1):
    return tuple(x - n * (k == i) for k, x in enumerate(e))


def add(a, c):
    return tuple(x + y for x, y in zip(a, c))


def recurrence(targets, axis):
    """Statements for [e]^(0) of the targets, the variable of each, and the operation count."""
    names, lines, cost = {}, [], 0

    def low(e, n):
        nonlocal cost
        key = ("w", e, n)
        if key not in names:
            a, b = var(e, n), var(e, n + 1)
            names[key] = f"w{len(names)}"
            lines.append(f"let {names[key]} = h * ({a} - {b});")
            cost += 2
        return names[key]

    def var(e, n):
        nonlocal cost
        if sum(e) == 0:
            return f"f[{n}]"
        key = (e, n)
        if key not in names:
            i = axis[e]
            m = minus(e, i)
            a, b = var(m, n), var(m, n + 1)
            x = f"cp[{i}].fma({b}, pa[{i}] * {a})"
            cost += 2
            if e[i] > 1:
                w = low(minus(e, i, 2), n)
                x = f"{x} + {w}" if e[i] == 2 else f"{w}.fma(V::splat(T::of({e[i] - 1}.0)), {x})"
                cost += 1
            names[key] = f"v{len(names)}"
            lines.append(f"let {names[key]} = {x};")
        return names[key]

    return {e: var(e, 0) for e in targets}, lines, cost


def search(targets, l):
    rng = random.Random(1)
    choices = {e: [i for i in range(3) if e[i]] for e in upto(l) if sum(e)}
    best = None
    for _ in range(4):
        axis = {e: min(c, key=lambda i: (e[i], rng.random())) for e, c in choices.items()}
        cost = recurrence(targets, axis)[2]
        for _ in range(3000 if l > 1 else 0):
            e = rng.choice(list(choices))
            old = axis[e]
            axis[e] = rng.choice(choices[e])
            new = recurrence(targets, axis)[2]
            if new <= cost:
                cost = new
            else:
                axis[e] = old
        if best is None or cost < best[0]:
            best = (cost, axis)
    return recurrence(targets, best[1])


def total(pairs):
    x = "{} * {}".format(*pairs[0])
    for v, f in pairs[1:]:
        x = f"{v}.fma({f}, {x})"
    return x


def gen(la, lb):
    bras, kets = cart(la), upto(lb)
    targets = list(dict.fromkeys(add(a, c) for a in bras for c in kets))
    v, lines, _ = search(targets, la + lb)
    if len(bras) * len(kets) > LOOPS:
        place = {t: k for k, t in enumerate(targets)}
        table = ", ".join("[" + ", ".join(str(place[add(a, c)]) for c in kets) + "]" for a in bras)
        lines += [
            f"let v = [{', '.join(v[t] for t in targets)}];",
            f"const AT: [[u8; {len(kets)}]; {len(bras)}] = [{table}];",
            "for ((at, fa), ga) in AT.iter().zip(fa).zip(ga) {",
            "    let (fa, mut s) = (*fa, *ga);",
            "    for ((&at, fc), gc) in at.iter().zip(fc).zip(gc.iter_mut()) {",
            "        let v = v[at as usize];",
            "        s = v.fma(*fc, s);",
            "        *gc = v.fma(fa, *gc);",
            "    }",
            "    *ga = s;",
            "}",
        ]
        bras, kets = [], []
    na, nc = len(cart(la)), len(upto(lb))
    for i, a in enumerate(bras):
        lines.append(f"ga[{i}] += {total([(v[add(a, c)], f'fc[{k}]') for k, c in enumerate(kets)])};")
    for k, c in enumerate(kets):
        lines.append(f"gc[{k}] += {total([(v[add(a, c)], f'fa[{i}]') for i, a in enumerate(bras)])};")
    body = "\n".join("        " + x for x in lines)
    unused = lambda n: n if f"{n}[" in body or f"{n} *" in body else "_" + n
    return f"""
pub struct P{la}{lb};
impl Class for P{la}{lb} {{
    #[inline(always)]
    fn new(_: usize, _: usize) -> Self {{
        P{la}{lb}
    }}
    #[inline(always)]
    fn levels(&self) -> [usize; 2] {{
        [{la}, {lb}]
    }}
    #[inline(always)]
    fn eval<T: Real>(&self, f: &[V<T>], {unused('pa')}: [V<T>; 3], {unused('cp')}: [V<T>; 3], {unused('h')}: V<T>, fa: &[V<T>], fc: &[V<T>], ga: &mut [V<T>], gc: &mut [V<T>], _: &mut Vec<V<T>>) {{
        let (f, fa, fc) = (&f[..{la + lb + 1}], &fa[..{na}], &fc[..{nc}]);
        let (ga, gc) = (&mut ga[..{na}], &mut gc[..{nc}]);
{body}
    }}
}}
"""


print("""//! Generated by tools/gen_potential.py; do not edit. Straight-line potential integrals of one
//! primitive pair per class of shell pairs, contracted with F; see potential.rs.

#![allow(clippy::all)]

use super::lanes::{Real, V};
use super::potential::Class;

/// Calls the macro with every generated class as (la, lb, type).
macro_rules! classes {
    ($m:ident) => {
        $m! { %s }
    };
}
pub(super) use classes;""" % (", ".join(f"({la}, {lb}, P{la}{lb})" for la, lb in CLASSES)))
for la, lb in CLASSES:
    sys.stdout.write(gen(la, lb))
