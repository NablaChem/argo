"""Generate src/xc/kernels_gen.rs and src/xc/names_gen.rs from the sources of libxc.

libxc defines its functionals symbolically (python/lda_exc, python/gga_exc), and derives graded C from them with
functions for the pieces of a functional and their derivatives. This script has libxc's own code generator do that, up
to second derivatives, and makes straight-line Rust for groups of points of the result:

- the pieces are inlined and the parameters filled in from libxc's C sources;
- branches that no density reaches are dropped (DOMAIN), and clamps that only keep a branch from raising floating-point
  exceptions where the other one is taken;
- expressions are put into a normal form, so that each root, logarithm and power is computed once, and a few identities
  replace logarithms by roots (see `powm1`, `log_ratio`, `share_exponentials`);
- what an order of derivatives does not need is left out of its function.

Every kernel is then evaluated with 40 digits at sample points, and compared with libxc's C code evaluated the same way.

Mixtures are put together in C: their components, weights and share of exact exchange become data.

Needs SymPy 1.14 or newer. The sources are those of libxc's release (the number below), unpacked, not built:

    python -I tools/gen_xc.py <directory of libxc> src/xc
"""

import contextlib
import importlib.util
import io
import math
import os
import random
import re
import sys
import tempfile
from fractions import Fraction

import mpmath

RELEASE = "7.2.2"
# Module, family, C file, name of the parameter values there.
COMPONENTS = [
    ("lda_x", "lda", "lda_x.c", None),
    ("lda_c_vwn", "lda", "lda_c_vwn.c", None),
    ("gga_x_pbe", "gga", "gga_x_pbe.c", "pbe_values"),
    ("gga_c_pbe", "gga", "gga_c_pbe.c", "pbe_values"),
]
# Name, C file, prefix of its functions and values there.
MIXTURES = [("hyb_gga_xc_pbeh", "hyb_gga_xc_pbeh.c", "pbeh")]
DENSITY = 1e-15  # below it libxc returns zeros: `dens_threshold`, the same for all of these
ZETA = Fraction(1, 2**52)  # `zeta_threshold`
SIGMA = 1e-40  # the square of `sigma_threshold`, DENSITY^(4/3)
# Densities (1/bohr³) and squared gradients up to which branches are considered. Beyond them libxc guards powers against
# overflow; the kernels take powers of reciprocals, which do not overflow either.
DOMAIN = {"n": (DENSITY, 1e12), "g": (SIGMA, 1e10)}

mpmath.mp.dps = 50
mp = mpmath.mpf

# ---------------------------------------------------------------------------------------------------------------------
# The C subset that libxc's generator writes.

TOKEN = re.compile(r"\s*(?:(\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)|([A-Za-z_]\w*)|(->|<=|>=|==|&&|\|\||.))")


def tokens(text):
    out = []
    for number, name, sign in TOKEN.findall(text.strip()):
        out.append(("n", number) if number else ("i", name) if name else ("s", sign))
    return out


class Parser:
    """Recursive descent into nested tuples."""

    def __init__(self, text):
        self.t, self.i, self.text = tokens(text), 0, text

    def peek(self):
        return self.t[self.i][1] if self.i < len(self.t) else None

    def take(self, want=None):
        kind, v = self.t[self.i]
        if want is not None and v != want:
            raise SyntaxError(f"expected {want}, found {v}: {self.text[:200]}")
        self.i += 1
        return kind, v

    def all(self):
        e = self.ternary()
        if self.i != len(self.t):
            raise SyntaxError(f"left over at {self.i}: {self.text[:200]}")
        return e

    def ternary(self):
        c = self.compare()
        if self.peek() == "?":
            self.take()
            a = self.ternary()
            self.take(":")
            return ("?", c, a, self.ternary())
        return c

    def compare(self):
        a = self.sum()
        if self.peek() in ("<", ">", "<=", ">="):
            op = self.take()[1]
            return ("cmp", op, a, self.sum())
        return a

    def sum(self):
        a = self.product()
        while self.peek() in ("+", "-"):
            op = self.take()[1]
            a = (op, a, self.product())
        return a

    def product(self):
        a = self.unary()
        while self.peek() in ("*", "/"):
            op = self.take()[1]
            a = (op, a, self.unary())
        return a

    def unary(self):
        if self.peek() == "-":
            self.take()
            return ("neg", self.unary())
        if self.peek() == "+":
            self.take()
            return self.unary()
        if self.peek() == "!":
            self.take()
            return ("not", self.unary())
        return self.postfix()

    def postfix(self):
        kind, v = self.take()
        if kind == "n":
            return ("num", Fraction(v))
        if v == "(":
            e = self.ternary()
            self.take(")")
            return e
        if kind != "i":
            raise SyntaxError(f"unexpected {v}: {self.text[:200]}")
        if self.peek() == "->":
            self.take()
            return ("name", f"{v}->{self.take()[1]}")
        if self.peek() == "(":
            self.take()
            args = []
            while self.peek() != ")":
                args.append(self.ternary())
                if self.peek() == ",":
                    self.take()
            self.take(")")
            return ("call", v, args)
        if self.peek() == "[":
            self.take()
            i = self.take()[1]
            self.take("]")
            return ("name", f"{v}[{i}]")
        return ("name", v)


CALL = re.compile(r"XC_CAT\((\w+), _KMAX\)\(ctx,?\s*(.*), (_hc\d+)\);$")
HEAD = re.compile(
    r"GPU_DEVICE_FUNCTION static inline void XC_CAT\((\w+), _KMAX\)\(const xc_kernel_ctx \*XC_RESTRICT ctx, (.*), double \*out\) \{"
)
# What the loop over the points does to the inputs, before the arithmetic; `clamp` in xc/mod.rs does the same.
CLAMPS = {
    "unpol": ["const double na = m_max(_dthr, rho[ip]);", "const double gaa = m_max(_sfloor, sigma[ip]);"],
    "pol": [
        "const double na = m_max(_dthr, rho[2*ip]);",
        "const double nb = m_max(_dthr, rho[2*ip + 1]);",
        "const double gaa = m_max(_sfloor, sigma[3*ip]);",
        "const double gbb = m_max(_sfloor, sigma[3*ip + 2]);",
        "const double _s_ave = 0.5*(gaa + gbb);",
        "const double _s_min = 16.0*XC_EPSILON*_s_ave;",
        "double gab = sigma[3*ip + 1];",
        "gab = (gab >= -_s_ave ? gab : -_s_ave);",
        "gab = (gab <= +_s_ave ? gab : +_s_ave);",
        "if(gaa + 2.0*gab + gbb < _s_min)",
        "gab = -_s_ave*(1.0 - 8.0*XC_EPSILON);",
        "if(gaa - 2.0*gab + gbb < _s_min)",
        "gab = +_s_ave*(1.0 - 8.0*XC_EPSILON);",
    ],
}


def read_c(text):
    """The helpers, {name: (arguments, statements)}, and the statements of the two loops, by spin."""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"\\\n", " ", text)
    bodies = text[text.index("_HELPER_BODIES)") :]
    helpers_text, loops = bodies.split("\n#else", 1)
    helpers, now = {}, None
    for line in helpers_text.splitlines():
        line = line.strip()
        head = HEAD.match(line)
        if head:
            now = head[1]
            helpers[now] = ([a.split()[-1] for a in head[2].split(",")], [])
        elif now and line and not line.startswith(("#", "(void)", "}", "elif")):
            helpers[now][1].extend(statement(line))
    kernels = {}
    start = {
        "unpol": loops.index("if(!(rho[ip] < _dthr)){"),
        "pol": loops.index("if(!(rho[2*ip] + rho[2*ip + 1] < _dthr)){"),
    }
    for spin in ("unpol", "pol"):
        out, clamps = [], set(CLAMPS[spin])
        for line in loops[start[spin] :].splitlines()[1:]:
            line = line.strip()
            if line in clamps:
                continue
            if line.startswith("#else") or line.startswith("#if defined"):
                break
            if not line or line.startswith(("#", "if(_want", "}", "o_")):
                continue
            out.extend(statement(line))
        kernels[spin] = out
    return helpers, kernels


def statement(line):
    """[] or one of ('let', name, expression), ('call', function, arguments, results), ('out', place, name)."""
    if line.startswith(("double _hc", "const gga_", "const lda_", "for(int")):
        return []
    m = re.match(r"if\(.*?\) (XC_CAT.*)$", line)
    if m:  # results of a call left out are not used
        line = m[1]
    m = CALL.match(line)
    if m:
        args = Parser(f"f({m[2]})").all()[2]
        return [("call", m[1], args, m[3])]
    m = re.match(r"out\[(\d+)\] = (\w+);$", line)
    if m:
        return [("out", int(m[1]), m[2])]
    m = re.match(r"const double (\w+) = (.*);$", line)
    if m:
        return [("let", m[1], Parser(m[2]).all())]
    raise SyntaxError(f"not understood: {line}")


class Interpreter:
    """Runs the C code over any algebra: numbers, or expressions."""

    def __init__(self, algebra, helpers, constants):
        self.a, self.helpers, self.constants = algebra, helpers, constants

    def run(self, body, names):
        names = dict(names)
        out = {}
        for s in body:
            if s[0] == "let":
                names[s[1]] = self.value(s[2], names)
            elif s[0] == "call":
                values = self.helper(s[1], [self.value(x, names) for x in s[2]])
                for i, v in values.items():
                    names[f"{s[3]}[{i}]"] = v
            else:
                out[s[1]] = names[s[2]]
        return names, out

    def helper(self, name, args):
        names, body = self.helpers[name]
        return self.run(body, dict(zip(names, args)))[1]

    def value(self, e, names):
        a, kind = self.a, e[0]
        if kind == "num":
            return a.number(e[1])
        if kind == "name":
            return names[e[1]] if e[1] in names else a.number(self.constants[e[1]])
        v = lambda x: self.value(x, names)
        if kind == "cmp":
            return a.compare(e[1], v(e[2]), v(e[3]))
        if kind == "?":
            return a.select(v(e[1]), v(e[2]), v(e[3]))
        if kind == "not":
            return a.negate(v(e[1]))
        if kind == "neg":
            return a.mul(a.number(Fraction(-1)), v(e[1]))
        if kind == "+":
            return a.add(v(e[1]), v(e[2]))
        if kind == "-":
            return a.add(v(e[1]), a.mul(a.number(Fraction(-1)), v(e[2])))
        if kind == "*":
            return a.mul(v(e[1]), v(e[2]))
        if kind == "/":
            return a.mul(v(e[1]), a.power(v(e[2]), Fraction(-1)))
        f, args = e[1], e[2]
        integer = lambda x: int(-x[1][1]) if x[0] == "neg" else int(x[1])
        if f == "my_piecewise3":
            return a.select(v(args[0]), v(args[1]), v(args[2]))
        if f in ("xc_powi", "xc_powinv", "xc_powr"):
            p = Fraction(integer(args[1]), integer(args[2]) if f == "xc_powr" else 1)
            return a.power(v(args[0]), -p if f == "xc_powinv" else p)
        if f == "sqrt":
            return a.power(v(args[0]), Fraction(1, 2))
        if f in ("m_max", "m_min"):
            x, y = v(args[0]), v(args[1])
            return a.select(a.compare("<", x, y), y, x) if f == "m_max" else a.select(a.compare("<", x, y), x, y)
        return a.function({"xc_log1p": "log1p", "xc_expm1": "expm1"}.get(f, f), v(args[0]))


class Numbers:
    """The algebra of numbers with 50 digits."""

    def number(self, x):
        return mp(x.numerator) / x.denominator

    def add(self, a, b):
        return a + b

    def mul(self, a, b):
        return a * b

    def power(self, a, p):
        if a == 0:
            return mp(0) if p > 0 else mp("inf")
        return a ** int(p) if p.denominator == 1 else a ** (mp(p.numerator) / p.denominator)

    def compare(self, op, a, b):
        return {"<": a < b, ">": a > b, "<=": a <= b, ">=": a >= b}[op]

    def negate(self, c):
        return not c

    def select(self, c, a, b):
        return a if c else b

    def function(self, f, x):
        return FUNCTIONS[f](x)


FUNCTIONS = {
    "log": mpmath.log,
    "log1p": mpmath.log1p,
    "exp": mpmath.exp,
    "expm1": mpmath.expm1,
    "atan": mpmath.atan,
}


def fraction(x):
    """A 50-digit number as a fraction."""
    sign, man, exp, _ = mp(x)._mpf_
    f = Fraction(int(man)) * (Fraction(2) ** exp)
    return -f if sign else f


# ---------------------------------------------------------------------------------------------------------------------
# Expressions: a node is the place of a tuple in `Graph.nodes`, one for each distinct expression.
#   ("in", name)            an input
#   ("add", c, terms)       c + Σ coefficient · node,       terms = ((node, coefficient), ...)
#   ("mul", c, factors)     c · Π node^exponent,            factors = ((node, exponent), ...); c alone is a constant
#   ("fn", name, node)
#   ("sel", (op, node, c), a, b)   a where node op c, op one of < and <=, else b


class Graph:
    def __init__(self, ranges):
        self.nodes, self.ids, self.ranges, self.alias = [], {}, ranges, {}
        self.found = {}

    def node(self, t):
        if t not in self.ids:
            self.ids[t] = len(self.nodes)
            self.nodes.append(t)
        return self.ids[t]

    def input(self, name):
        return self.node(("in", name))

    def number(self, x):
        return self.node(("mul", x, ()))

    def constant(self, n):
        t = self.nodes[n]
        return t[1] if t[0] == "mul" and not t[2] else None

    def split(self, n):
        """(coefficient, rest) of a node."""
        t = self.nodes[n]
        if t[0] == "mul" and t[2] and t[1] != 1:
            return t[1], (
                self.node(("mul", Fraction(1), t[2])) if not (len(t[2]) == 1 and t[2][0][1] == 1) else t[2][0][0]
            )
        return Fraction(1), n

    def add(self, *args):
        return self.sum([(a, Fraction(1)) for a in args])

    def sum(self, terms, c=Fraction(0)):
        found = {}
        for n, k in terms:
            value = self.constant(n)
            if value is not None:
                c += k * value
                continue
            k2, rest = self.split(n)
            t = self.nodes[rest]
            if t[0] == "add" and k * k2 == 1:
                c += t[1]
                for m, k3 in t[2]:
                    found[m] = found.get(m, 0) + k3
            else:
                found[rest] = found.get(rest, 0) + k * k2
        found = {n: k for n, k in found.items() if k != 0}
        if not found:
            return self.number(c)
        if len(found) == 1:
            ((n, k),) = found.items()
            if c == 0:
                return self.scale(k, n)
            # 1 + z and 1 − z are known without cancellation
            if n in self.alias and abs(k) == 1 and c == 1:
                return self.alias[n][0 if k == 1 else 1]
        return self.node(("add", c, tuple(sorted(found.items()))))

    def scale(self, k, n):
        return self.mul(self.number(k), n)

    def mul(self, *args):
        c, found = Fraction(1), {}
        for n in args:
            t = self.nodes[n]
            if t[0] == "mul":
                c *= t[1]
                for m, e in t[2]:
                    found[m] = found.get(m, 0) + e
            else:
                found[n] = found.get(n, 0) + 1
        return self.product(c, found)

    def product(self, c, found):
        again = []
        for n, e in list(found.items()):
            if e == 0:
                del found[n]
            elif self.nodes[n][0] == "mul" and e.denominator == 1:
                # a product kept whole for its root, now to a whole power
                del found[n]
                again.append(self.power(n, e))
        if c == 0:
            return self.number(Fraction(0))
        n = (
            self.node(("mul", c, tuple(sorted(found.items()))))
            if c != 1 or len(found) != 1 or list(found.values()) != [1]
            else list(found)[0]
        )
        return self.mul(n, *again) if again else n

    def power(self, n, p):
        c = self.constant(n)
        if c is not None:
            return self.number(c**p if p.denominator == 1 else fraction(Numbers().power(Numbers().number(c), p)))
        if p == 1:
            return n
        t = self.nodes[n]
        if t[0] == "mul":
            exponents = {m: e * p for m, e in t[2]}
            whole = p.denominator == 1
            if whole or (
                t[1] > 0
                and all(e.denominator in (1, 3) for e in exponents.values())
                and all(self.range(m)[0] > 0 for m, _ in t[2])
            ):
                k = t[1] ** p if whole else fraction(Numbers().power(Numbers().number(t[1]), p))
                return self.product(k, exponents)
            if len(t[2]) == 1 and t[1] == 1 and self.range(t[2][0][0])[0] > 0:
                return self.product(Fraction(1), exponents)
        return self.node(("mul", Fraction(1), ((n, p),)))

    def function(self, f, n):
        c = self.constant(n)
        if c is not None:
            return self.number(fraction(FUNCTIONS[f](Numbers().number(c))))
        if f in ("exp", "expm1"):
            # exp(p log y) = y^p
            p, rest = self.split(n)
            t = self.nodes[rest]
            if t[0] == "fn" and t[1] in ("log", "log1p"):
                y = t[2] if t[1] == "log" else self.add(t[2], self.number(Fraction(1)))
                if f == "exp":
                    return self.power(y, p)
                done = self.powm1(y, p)
                if done is not None:
                    return done
        return self.node(("fn", f, n))

    def powm1(self, y, p):
        """y^(4/3) − 1 for y = 1 + z, without cancellation for small z and without logarithms: with t = y^(1/3) and
        u = t − 1 = z/(1 + t + t²) it is z + u y."""
        for z, (plus, minus) in self.alias.items():
            if p == Fraction(4, 3) and y in (plus, minus):
                z = z if y == plus else self.scale(Fraction(-1), z)
                t = self.power(y, Fraction(1, 3))
                u = self.mul(
                    z, self.power(self.sum([(t, 1), (self.power(t, Fraction(2)), 1)], Fraction(1)), Fraction(-1))
                )
                return self.add(z, self.mul(u, y))
        return None

    def compare(self, op, a, b):
        """A condition: (yes, (op, node, c)), or True or False."""
        if op in (">", ">="):
            return self.negate(self.compare("<=" if op == ">" else "<", a, b))
        d = self.sum([(a, Fraction(1)), (b, Fraction(-1))])
        c = self.constant(d)
        if c is not None:
            return c < 0 if op == "<" else c <= 0
        t = self.nodes[d]
        c, k, n = Fraction(0), Fraction(1), d
        if t[0] == "add" and len(t[2]) == 1:
            c, (n, k) = t[1], t[2][0]
        else:
            k, n = self.split(d)
        return self.condition(op, n, -c / k, k < 0)

    def condition(self, op, n, c, flipped):
        """node op c, or c op node if flipped."""
        if n in self.alias:  # z < c as a limit of 1 + z, z > c as one of 1 − z
            plus, minus = self.alias[n]
            m, c, flipped = (minus, 1 - c, False) if flipped else (plus, 1 + c, False)
            k, n = self.split(m)
            c /= k
        if flipped:
            return (False, ("<=" if op == "<" else "<", n, c))
        return (True, (op, n, c))

    def negate(self, c):
        return not c if isinstance(c, bool) else (not c[0], c[1])

    def select(self, c, a, b):
        if isinstance(c, bool):
            return a if c else b
        if not c[0]:
            a, b = b, a
        if a == b:
            return a
        known = self.decide(c[1], {})
        if known is not None:
            return a if known else b
        return self.node(("sel", c[1], a, b))

    def range(self, n, facts=None):
        """Bounds of a node, from those of the inputs and further facts."""
        if not facts and n in self.found:
            return self.found[n]
        t, kind = self.nodes[n], self.nodes[n][0]
        if kind == "in":
            r = self.ranges[t[1]]
        elif kind == "mul":
            r = (float(t[1]),) * 2
            for m, e in t[2]:
                lo, hi = self.range(m, facts)
                even = e.denominator == 1 and e.numerator % 2 == 0
                if lo < 0 and even:
                    lo, hi = (0.0, max(-lo, hi)) if hi > 0 else (-hi, -lo)
                if lo < 0 and (e.denominator != 1 or e < 0):
                    lo, hi = -float("inf"), float("inf")
                elif e < 0:
                    lo, hi = bound(hi, e) if hi != float("inf") else 0.0, bound(lo, e) if lo > 0 else float("inf")
                else:
                    lo, hi = (bound(lo, e) if lo >= 0 else -bound(-lo, e)), (
                        bound(hi, e) if hi >= 0 else -bound(-hi, e)
                    )
                all = [0.0 if 0.0 in (x, y) else x * y for x in r for y in (lo, hi)]
                r = (min(all), max(all))
        elif kind == "add":
            lo = hi = float(t[1])
            for m, k in t[2]:
                a, b = self.range(m, facts)
                a, b = (float(k) * a, float(k) * b) if k > 0 else (float(k) * b, float(k) * a)
                lo, hi = lo + a, hi + b
            r = (lo, hi)
        elif kind == "sel":
            a, b = self.range(t[2], facts), self.range(t[3], facts)
            r = (min(a[0], b[0]), max(a[1], b[1]))
        else:
            r = {"exp": (0.0, float("inf")), "atan": (-1.6, 1.6), "expm1": (-1.0, float("inf"))}.get(
                t[1], (-float("inf"), float("inf"))
            )
        if n in self.ranges:
            r = (max(r[0], self.ranges[n][0]), min(r[1], self.ranges[n][1]))
        if facts and n in facts:
            r = (max(r[0], facts[n][0]), min(r[1], facts[n][1]))
        if not facts:
            self.found[n] = r
        return r

    def decide(self, condition, facts):
        op, n, c = condition
        lo, hi = self.range(n, facts)
        c = float(c)
        if hi < c or (op == "<=" and hi == c):
            return True
        if lo > c or (op == "<" and lo == c):
            return False
        return None

    def rebuild(self, n, leaf, seen):
        """The node with others in it replaced as `leaf` says (which may say None)."""
        if n in seen:
            return seen[n]
        new = leaf(n)
        if new is None:
            t, go = self.nodes[n], lambda m: self.rebuild(m, leaf, seen)
            if t[0] == "in" or (t[0] == "mul" and not t[2]):
                new = n
            elif t[0] == "mul":
                new = self.mul(self.number(t[1]), *[self.power(go(m), e) for m, e in t[2]])
            elif t[0] == "add":
                new = self.sum([(go(m), k) for m, k in t[2]], t[1])
            elif t[0] == "fn":
                new = self.function(t[1], go(t[2]))
            else:
                op, m, c = t[1]
                new = self.select(self.compare(op, go(m), self.number(c)), go(t[2]), go(t[3]))
        seen[n] = new
        return new

    def in_branches(self, n, facts=(), seen=None):
        """Simplifies what stands in a branch by the condition under which the branch is taken."""
        seen = {} if seen is None else seen
        key = (n, facts)
        if key in seen:
            return seen[key]
        known = dict(facts)

        def leaf(m):
            t = self.nodes[m]
            if t[0] != "sel":
                return None
            op, x, c = t[1]
            sure = self.decide(t[1], known)
            if sure is not None:
                return self.in_branches(t[2] if sure else t[3], facts, seen)
            x2 = self.in_branches(x, facts, seen)
            lo, hi = known.get(x, (-float("inf"), float("inf")))
            f = float(c)
            yes, no = dict(known), dict(known)
            yes[x] = (lo, min(hi, f if op == "<=" else down(f)))
            no[x] = (max(lo, f if op == "<" else up(f)), hi)
            pack = lambda d: tuple(sorted(d.items()))
            return self.select(
                self.compare(op, x2, self.number(c)),
                self.in_branches(t[2], pack(yes), seen),
                self.in_branches(t[3], pack(no), seen),
            )

        seen[key] = self.rebuild(n, leaf, {})
        return seen[key]

    def expanded(self, n):
        """Sums within sums multiplied out, for a node linear in them."""
        t = self.nodes[n]
        if t[0] == "add":
            return self.sum([x for m, k in t[2] for x in self.linear(m, k)], t[1])
        k, rest = self.split(n)
        return self.sum(self.linear(rest, k)) if self.nodes[rest][0] == "add" else n

    def linear(self, n, k):
        t = self.nodes[self.expanded(n)] if self.nodes[n][0] in ("add", "mul") else self.nodes[n]
        if t[0] == "add":
            return [(m, k * k2) for m, k2 in t[2]] + [(self.number(Fraction(1)), k * t[1])]
        return [(n, k)]

    def derivative(self, n, x):
        t = self.nodes[n]
        one = Fraction(1)
        if n == x:
            return self.number(one)
        if t[0] == "in" or (t[0] == "mul" and not t[2]):
            return self.number(Fraction(0))
        if t[0] == "add":
            return self.sum([(self.derivative(m, x), k) for m, k in t[2]])
        if t[0] == "mul":
            return self.sum([(self.mul(n, self.power(m, -one), self.derivative(m, x)), e) for m, e in t[2]])
        assert t[:2] == ("fn", "log1p"), t
        return self.mul(self.derivative(t[2], x), self.power(self.add(t[2], self.number(one)), -one))

    def log_ratio(self, n):
        """libxc writes log(p/q) of two functions that approach each other as log1p((p − q)/q) in one range, and as it
        stands in the other, where the argument of log1p would approach −1. With p < q everywhere it is
        −log1p((q − p)/p), accurate in both ranges. None if n is not such a pair."""
        t = self.nodes[n]
        if t[0] != "sel":
            return None
        a, b = self.nodes[t[2]], self.nodes[t[3]]
        if a[:2] == ("fn", "log"):
            a, b = b, a
        if a[:2] != ("fn", "log1p") or b[:2] != ("fn", "log"):
            return None
        x, y = a[2], b[2]
        t = self.nodes[x]
        if t[0] == "sel":  # held at -1/2, which the branch does not reach
            (x,) = [m for m in t[2:] if self.constant(m) != Fraction(-1, 2)]
        r = self.mul(x, self.power(y, Fraction(-1)))
        t = self.nodes[r]
        # (the sum that is p − q, with its sign turned, and multiplied out)
        sums = [m for m, e in t[2] if e == 1 and self.nodes[m][0] == "add"]
        assert len(sums) == 1
        rest = self.mul(r, self.power(sums[0], Fraction(-1)))
        r = self.mul(self.expanded(self.scale(Fraction(-1), sums[0])), rest)
        for i in range(8):
            v = Evaluation(self, {m: mp(10) ** (mp(i) - 3) for m in self.inputs(n)})
            assert abs(1 + v.of(x) - v.of(y)) < 1e-35 and v.of(r) > 0
        return self.scale(Fraction(-1), self.function("log1p", r))

    def inputs(self, n):
        found, seen, todo = set(), set(), [n]
        while todo:
            n = todo.pop()
            if n not in seen:
                seen.add(n)
                if self.nodes[n][0] == "in":
                    found.add(self.nodes[n][1])
                todo += self.children(n)
        return found

    def children(self, n):
        t = self.nodes[n]
        if t[0] in ("add", "mul"):
            return [m for m, _ in t[2]]
        return [t[2]] if t[0] == "fn" else [t[1][1], t[2], t[3]] if t[0] == "sel" else []

    def reachable(self, roots):
        """All nodes the roots need, each after what it needs."""
        seen, order = set(), []

        def visit(n):
            if n not in seen:
                seen.add(n)
                for m in self.children(n):
                    visit(m)
                order.append(n)

        for r in roots:
            visit(r)
        return order

    def share_exponentials(self, roots, samples):
        """exp and expm1 of one argument and its negative from one expm1, that of the positive one."""
        groups = {}
        for n in self.reachable(roots):
            t = self.nodes[n]
            if t[0] == "fn" and t[1] in ("exp", "expm1"):
                minus = self.scale(Fraction(-1), t[2])
                groups.setdefault(min(t[2], minus), {}).setdefault(t[2], minus)
        swap = {}
        for args in groups.values():
            a, minus = list(args.items())[0]
            if all(s.of(a) <= 0 for s in samples):
                a, minus = minus, a
            assert all(s.of(a) >= 0 for s in samples)
            e = self.node(("fn", "expm1", a))
            one = self.number(Fraction(1))
            inverse = self.power(self.add(e, one), Fraction(-1))
            swap[self.node(("fn", "exp", a))] = self.add(e, one)
            swap[self.node(("fn", "exp", minus))] = inverse
            swap[self.node(("fn", "expm1", minus))] = self.mul(self.number(Fraction(-1)), e, inverse)
        seen = {}
        return [self.rebuild(r, swap.get, seen) for r in roots]


def bound(x, e):
    try:
        return x ** float(e)
    except OverflowError:
        return float("inf")


def up(x):
    return math.nextafter(x, math.inf)


def down(x):
    return math.nextafter(x, -math.inf)


class Evaluation:
    """Values of the nodes of a graph for given inputs, with 50 digits."""

    def __init__(self, graph, values):
        self.g, self.values, self.seen, self.a = graph, values, {}, Numbers()

    def of(self, n):
        if n not in self.seen:
            t, a = self.g.nodes[n], self.a
            if t[0] == "in":
                v = self.values[t[1]]
            elif t[0] == "mul":
                v = a.number(t[1])
                for m, e in t[2]:
                    v *= a.power(self.of(m), e)
            elif t[0] == "add":
                v = a.number(t[1])
                for m, k in t[2]:
                    v += a.number(k) * self.of(m)
            elif t[0] == "fn":
                v = FUNCTIONS[t[1]](self.of(t[2]))
            else:
                op, m, c = t[1]
                v = self.of(t[2] if a.compare(op, self.of(m), a.number(c)) else t[3])
            self.seen[n] = v
        return self.seen[n]


class Expressions(Interpreter):
    """The C code over a graph, with the logarithms of ratios rewritten where they are defined."""

    def helper(self, name, args):
        g = self.a
        if not name.startswith(("vwn_log_rs", "vwn_log_x0")):
            return super().helper(name, args)
        names, _ = self.helpers[name]
        x = args[names.index("rs")]
        v = g.input("argument")
        g.ranges["argument"] = g.range(x)
        g.found.pop(v, None)
        args = [v if a == x else a for a in args]
        old = super().helper(name, args)
        new = {0: g.log_ratio(g.in_branches(old[0]))}
        d = g.derivative(new[0], v)
        first, second = self.places(name)
        new[first], new[second] = d, g.derivative(d, v)
        for i in range(6):
            e = Evaluation(g, {"argument": mp("0.013") * 7**i})
            for k in new:
                assert abs(e.of(new[k]) - e.of(old[k])) < mp("1e-30") * abs(e.of(old[k])), (name, k)
        seen = {}
        # (Derivatives by the parameters are not used in the end.)
        return {k: g.rebuild(n, {v: x}.get, seen) for k, n in (old | new).items()}

    def places(self, name):
        """Where d/drs and d²/drs² stand among the outputs."""
        order = {s[1]: s[2] for s in self.helpers[name][1] if s[0] == "out"}
        return next(k for k, v in order.items() if v == "df_drs"), next(k for k, v in order.items() if v == "d2f_drs2")


# ---------------------------------------------------------------------------------------------------------------------
# Rust.


class Writer:
    """Straight-line code for some nodes. Counts operations, so that alternatives can be compared."""

    def __init__(self, graph, roots, factored):
        self.g, self.factored = graph, factored
        self.lines, self.names, self.memo, self.constants, self.masks = [], {}, {}, {}, {}
        self.uses = {}
        for n in graph.reachable(roots):
            for m in graph.children(n):
                self.uses[m] = self.uses.get(m, 0) + 1
        for n in roots:
            self.uses[n] = self.uses.get(n, 0) + 2

    def let(self, text):
        if text not in self.memo:
            self.memo[text] = f"v{len(self.memo)}"
            self.lines.append(f"    let {self.memo[text]} = {text};")
        return self.memo[text]

    def number(self, c):
        x = float(c)
        return self.let(f"c({x!r})")

    def times(self, a, b):
        if a is None or b is None:
            return b if a is None else a
        return self.let(f"{min(a, b)} * {max(a, b)}")

    def whole(self, a, p):
        """a^p, p > 0, by squaring."""
        if p == 1:
            return a
        half = self.whole(a, p // 2)
        square = self.times(half, half)
        return self.times(square, a) if p % 2 else square

    def factor(self, n, e):
        """n^e."""
        g = self.g
        if e == 1:
            return self.of(n)
        if e.denominator == 3:
            root = self.let(f"inverse_cube_root({self.of(n)})")
            if e < 0:
                whole, rest = divmod(-e.numerator, 3)
                return self.times(self.whole(self.whole(root, 3), whole) if whole else None, self.whole(root, rest))
            whole, rest = divmod(e.numerator, 3)
            return self.times(self.whole(self.of(n), whole + 1), self.whole(root, 3 - rest))
        if e.denominator == 2:
            root = self.let(f"sqrt({self.of(n)})")
            k = (e - Fraction(1, 2)).numerator
            if k == 0:
                return root
            return self.times(self.of(g.power(n, Fraction(k))), root)
        assert e.denominator == 1, e
        if e > 0:
            return self.whole(self.of(n), int(e))
        if f"inverse_cube_root({self.names.get(n)})" in self.memo or n in self.rooted:
            return self.whole(self.whole(self.let(f"inverse_cube_root({self.of(n)})"), 3), int(-e))
        return self.whole(self.let(f"inverse({self.of(n)})"), int(-e))

    def write(self, roots):
        self.rooted = {
            m
            for n in self.g.reachable(roots)
            if self.g.nodes[n][0] == "mul"
            for m, e in self.g.nodes[n][2]
            if e.denominator == 3
        }
        return [self.of(r) for r in roots]

    def of(self, n):
        if n not in self.names:
            self.names[n] = self.make(n)
        return self.names[n]

    def product(self, factors):
        """(all but the last factor or None, the last)."""
        done = [self.factor(m, e) for m, e in factors]
        a = None
        for x in done[:-1]:
            a = self.times(a, x)
        return a, done[-1]

    def make(self, n):
        t = self.g.nodes[n]
        if t[0] == "in":
            return t[1]
        if t[0] == "fn":
            return self.let(f"{t[1]}({self.of(t[2])})")
        if t[0] == "mul":
            if not t[2]:
                return self.number(t[1])
            p = self.times(*self.product(t[2]))
            return p if t[1] == 1 else self.let(f"{self.number(t[1])} * {p}")
        if t[0] == "sel":
            op, x, c = t[1]
            mask = self.let(f"{'less' if op == '<' else 'at_most'}({self.of(x)}, {self.number(c)})")
            return self.let(f"select({mask}, {self.of(t[2])}, {self.of(t[3])})")
        return self.sum(t[1], t[2])

    def sum(self, c, terms):
        g = self.g
        open_terms, groups = [], []
        for m, k in terms:
            shared = self.uses.get(m, 0) > 1 or g.nodes[m][0] != "mul"
            open_terms.append((k, None if shared else g.nodes[m][2], m))
        # x·a + x·b = x·(a + b) for the factors found most often
        while self.factored:
            count = {}
            for _, factors, _ in open_terms:
                for m, e in factors or ():
                    key = (m, e > 0)
                    count.setdefault(key, []).append(abs(e))
            best = max(count.items(), key=lambda x: (len(x[1]), -x[0][0]), default=(None, []))
            if len(best[1]) < 2:
                break
            (m, positive), sizes = best
            e = min(sizes) if positive else -min(sizes)
            inside, outside = [], []
            for term in open_terms:
                k, factors, _ = term
                own = dict(factors or ())
                if m in own and (own[m] > 0) == positive:
                    own[m] -= e
                    if own[m] == 0:
                        del own[m]
                    inside.append((g.product(Fraction(1), own), k))
                else:
                    outside.append(term)
            groups.append(((m, e), g.sum(inside)))
            open_terms = outside
        acc = None
        plain = [x for x in open_terms if x[1] is None and abs(x[0]) == 1]
        if c != 0:
            acc = self.number(c)
        elif any(k == 1 for k, _, _ in plain):
            first = next(x for x in plain if x[0] == 1)
            open_terms.remove(first)
            acc = self.of(first[2])
        for k, factors, m in sorted(open_terms, key=lambda x: x[0] < 0) if acc is None else open_terms:
            if factors is None or (len(factors) == 1 and factors[0][1].denominator == 1 and abs(factors[0][1]) == 1):
                x = self.of(m) if factors is None else self.factor(*factors[0])
                if abs(k) == 1 and (acc is not None or k == 1):
                    acc = x if acc is None else self.let(f"{acc} {'+' if k == 1 else '-'} {x}")
                    continue
                a, b, k = None, x, k
            else:
                a, b = self.product(factors)
            # The sign goes into the constant, if there is one and nothing to subtract from.
            size = abs(k) if acc is not None else k
            if a is None:
                a = self.number(size)
            elif size != 1:
                a = self.let(f"{self.number(size)} * {a}")
            acc = self.accumulate(a, b, k > 0 or acc is None, acc)
        for (m, e), inside in groups:
            x, y = self.factor(m, e), self.of(inside)
            acc = self.accumulate(x, y, True, acc)
        return acc

    def accumulate(self, a, b, positive, acc):
        if acc is None:
            assert positive
            return self.let(f"{a} * {b}")
        return self.let(f"{a}.fma({b}, {acc})" if positive else f"less_product({acc}, {a}, {b})")

    def cost(self):
        """Operations, those that are slow counted by their time."""
        slow = {
            "inverse": 5,
            "sqrt": 5,
            "inverse_cube_root": 16,
            "log1p": 30,
            "log": 25,
            "expm1": 25,
            "atan": 30,
            "c": 0,
        }
        return sum(slow.get(x.split("(")[0], 1) for x in self.memo)


# The derivatives in the order of the output, by the names libxc gives them. e is the energy per volume.
CLOSED = ["e", "dF_dna", "dF_dgaa", "d2F_dna2", "d2F_dna_dgaa", "d2F_dgaa2"]
OPEN = (
    ["e", "dF_dna", "dF_dnb", "dF_dgaa", "dF_dgab", "dF_dgbb"]
    + ["d2F_dna2", "d2F_dna_dnb", "d2F_dnb2"]
    + [f"d2F_dn{s}_dg{t}" for s in "ab" for t in ("aa", "ab", "bb")]
    + ["d2F_dgaa2", "d2F_dgaa_dgab", "d2F_dgaa_dgbb", "d2F_dgab2", "d2F_dgab_dgbb", "d2F_dgbb2"]
)


def triplet(add, mul, names, zero):
    """From the derivatives at equal spin densities to those by the spin density m = ρα − ρβ and its gradient, in the
    form of the closed-shell ones (see xc/mod.rs)."""
    of = lambda k: names.get(k, zero)
    d = lambda a, b, f, k=-1: mul(f, add(of(a), mul(Fraction(k), of(b))))
    return {
        "dF_dgaa": add(mul(Fraction(1, 2), of("dF_dgaa")), mul(Fraction(-1, 4), of("dF_dgab"))),
        "d2F_dna2": d("d2F_dna2", "d2F_dna_dnb", Fraction(1, 2)),
        "d2F_dna_dgaa": d("d2F_dna_dgaa", "d2F_dna_dgbb", Fraction(1, 4)),
        "d2F_dgaa2": d("d2F_dgaa2", "d2F_dgaa_dgbb", Fraction(1, 8)),
    }


def kernel(component, form, helpers, kernels, constants):
    """[(order, code)] of one functional for closed or open shells or the triplet kernel."""
    spin = "unpol" if form == "closed" else "pol"
    body = kernels[spin]
    ranges = (
        {k: DOMAIN["n"] for k in ("na", "nb")}
        | {k: DOMAIN["g"] for k in ("gaa", "gbb")}
        | {"gab": (-DOMAIN["g"][1], DOMAIN["g"][1])}
    )
    g = Graph(ranges)
    if form == "open":
        inputs = {k: g.input(k) for k in ("na", "nb", "gaa", "gab", "gbb")}
        na, nb = inputs["na"], inputs["nb"]
        inverse = g.power(g.add(na, nb), Fraction(-1))
        z = g.mul(inverse, g.sum([(na, Fraction(1)), (nb, Fraction(-1))]))
        opz, omz = (g.mul(g.number(Fraction(2)), inverse, x) for x in (na, nb))
        g.alias[z] = (opz, omz)
        for x, lo, hi in ((z, -1.0, 1.0), (g.split(opz)[1], 0.0, 1.0), (g.split(omz)[1], 0.0, 1.0)):
            g.ranges[x] = (lo, hi)
    elif form == "closed":
        inputs = {k: g.input(k) for k in ("na", "gaa")}
    else:
        na, gaa = g.input("na"), g.input("gaa")
        inputs = {"na": na, "nb": na, "gaa": gaa, "gab": gaa, "gbb": gaa}
    names, _ = Expressions(g, helpers, constants).run(body, inputs)
    total = inputs["na"] if form == "closed" else g.add(inputs["na"], inputs["nb"])
    names["e"] = g.mul(names["zk"], total)
    want = OPEN if form == "open" else CLOSED
    zero = g.number(Fraction(0))
    if form == "triplet":
        number = lambda x: g.number(x) if isinstance(x, Fraction) else x
        names = triplet(g.add, lambda a, b: g.mul(number(a), number(b)), names, zero)
    roots = [g.in_branches(names.get(k, zero)) for k in want]

    # Samples, from the edges of the domain too.
    rnd = random.Random(1)
    samples = []
    for i in range(60):
        n = mp(10) ** rnd.uniform(-14, 4 if i % 3 else -10)
        share = [mp(rnd.random()), mp(10) ** rnd.uniform(-18, -1), mp(1) / 2, mp(rnd.uniform(0.499, 0.501))][i % 4]
        p = {"na": n * share, "nb": n * (1 - share)} if form == "open" else {"na": n}
        p = {k: max(v, mp(DENSITY)) for k, v in p.items()}
        x = mp(10) ** rnd.uniform(-6, 4)  # reduced gradients
        p["gaa"] = max(mp(SIGMA), x**2 * p["na"] ** (mp(8) / 3))
        if form == "open":
            p["gbb"] = max(mp(SIGMA), (x * rnd.uniform(0.1, 3)) ** 2 * p["nb"] ** (mp(8) / 3))
            p["gab"] = mpmath.sqrt(p["gaa"] * p["gbb"]) * rnd.uniform(-1, 1)
        samples.append(p)
    evaluations = [Evaluation(g, p) for p in samples]
    roots = g.share_exponentials(roots, evaluations)

    # The same from libxc's C code.
    for p, e in zip(samples, evaluations):
        q = (
            p
            if form != "triplet"
            else {"na": p["na"], "nb": p["na"], "gaa": p["gaa"], "gab": p["gaa"], "gbb": p["gaa"]}
        )
        c, _ = Interpreter(Numbers(), helpers, constants).run(body, q)
        c["e"] = c["zk"] * (q["na"] + q.get("nb", 0))
        if form == "triplet":
            num = lambda x: mp(x.numerator) / x.denominator if isinstance(x, Fraction) else x
            c = triplet(lambda a, b: a + b, lambda a, b: num(a) * num(b), c, mp(0))
        for k, r in zip(want, roots):
            a, b = e.of(r), c.get(k, mp(0))
            assert abs(a - b) <= mp("1e-28") * abs(b), f"{component} {form} {k}: {a} instead of {b} at {p}"

    done = []
    end = {"closed": [1, 3, 6], "open": [1, 6, 21], "triplet": [6]}[form]
    for order, count in zip([2] if form == "triplet" else range(3), end):
        some = [(i, r) for i, r in enumerate(roots[:count]) if g.constant(r) != 0]
        best = None
        for factored in (False, True):
            w = Writer(g, [r for _, r in some], factored)
            values = w.write([r for _, r in some])
            if best is None or w.cost() < best[0]:
                best = (w.cost(), w, values)
        cost, w, values = best
        f = f"{component}_{form}" + ("" if form == "triplet" else f"_{order}")
        code = [f"#[inline(never)]", f"fn {f}(x: &Inputs, w: Values, out: &mut [Values]) {{"]
        code += [
            f"    let {k} = x.{k};" for k in inputs if any(re.search(rf"\b{k}\b", l) for l in w.lines) or k in values
        ]
        code += w.lines
        code += [f"    out[{i}] = {v}.fma(w, out[{i}]);" for (i, _), v in zip(some, values)]
        code.append("}")
        done.append((f, code))
        print(f"{f}: {len(w.lines)} statements, cost {cost}", file=sys.stderr)
    return done


# ---------------------------------------------------------------------------------------------------------------------


def c_values(source, text, name):
    """An array of numbers in the C sources, with the macros of util.h."""
    m = re.search(rf"static const double\s+{name}\[\w+\]\s*=\s*\{{(.*?)\}};", text, re.S)
    header = open(f"{source}/src/util.h").read()
    out = []
    for x in m[1].split(","):
        x = x.strip()
        if not re.fullmatch(r"[\d.eE+-]+", x):
            x = re.search(rf"#define {x}\s+([\d.eE+-]+)", header)[1]
        out.append(Fraction(x))
    return out


def info(text, name):
    """The description of a functional: name for people, density threshold, keys of references."""
    m = re.search(rf"xc_func_info_{name} = \{{(.*?)\n\}};", text, re.S)[1]
    title = re.search(r'"([^"]*)"', m)[1]
    assert Fraction(re.search(r"\n  (1e-\d+),", m)[1]) == Fraction(str(DENSITY)), f"{name}: another density threshold"
    return title


def main():
    source, target = os.path.abspath(sys.argv[1]), sys.argv[2]
    assert f"[{RELEASE}]" in open(f"{source}/configure.ac").read(), f"not libxc {RELEASE}"
    header = open(f"{source}/src/util.h").read()
    assert re.search(r"define XC_EPSILON\s+DBL_EPSILON", header)
    set_up = open(f"{source}/src/functionals.c").read()
    assert "func->zeta_threshold  = XC_EPSILON;" in set_up
    assert "func->sigma_threshold = pow(func->info->dens_threshold, 4.0/3.0);" in set_up

    # libxc's own generator (after the standard library on the path: its directories hold many modules).
    sys.path += [f"{source}/python", f"{source}/scripts/sympy2c"] + sorted(
        f"{source}/python/{d}" for d in os.listdir(f"{source}/python") if os.path.isdir(f"{source}/python/{d}")
    )
    import libxc_codegen

    functions, titles = [], {}
    for name, family, file, values in COMPONENTS:
        path = f"{source}/python/{family}_exc/{name}.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            libxc_codegen.compile_module(module, f"{d}/{name}.c", max_order=2, spin_density=True)
            helpers, kernels = read_c(open(f"{d}/{name}.c").read())
        text = open(f"{source}/src/{file}").read()
        titles[name] = info(text, name)
        constants = {"ctx->dens_threshold": Fraction(1, 10**15), "ctx->zeta_threshold": ZETA}
        if values:
            # libxc copies the values over the leading fields of the struct
            assert "set_ext_params_cpy}" in re.search(rf"xc_func_info_{name} = .*?\n\}};", text, re.S)[0]
            struct = re.sub(r"/\*.*?\*/", "", re.search(r"typedef struct\s*\{(.*?)\}", text, re.S)[1], flags=re.S)
            keys = [k.strip() for line in re.findall(r"double (.*?);", struct) for k in line.split(",")]
            found = c_values(source, text, values)
            constants |= {f"params->{k}": v for k, v in zip(keys, found)}
        elif name == "lda_x":
            constants["params->alpha"] = Fraction(re.search(r"lda_x_init\(.*?alpha = ([\d.]+);", text, re.S)[1])
        for form in ("closed", "open", "triplet"):
            functions += kernel(name, form, helpers, kernels, constants)

    text = "\n".join(line for _, code in functions for line in code)
    used = {x for x in re.findall(r"= (\w+)\(", text)}
    with open(f"{target}/kernels_gen.rs", "w") as f:
        f.write(f"""// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// Copyright (C) 2006-2020 M.A.L. Marques
// Copyright (C) 2015-2026 Susi Lehtola

//! Generated by tools/gen_xc.py from the definitions of libxc {RELEASE}; do not edit.
//!
//! Each function adds a functional's energy per volume and derivatives, times `w`, to `out`, in the order of xc/mod.rs.

#![allow(clippy::all)]

use super::math::{{Values, {', '.join(sorted(used))}}};
use super::{{Component, Inputs}};

""")
        for name, family, _, _ in COMPONENTS:
            list_of = lambda form: ", ".join(n for n, _ in functions if n.startswith(f"{name}_{form}"))
            f.write(
                f"/// {titles[name]}.\npub static {name.upper()}: Component = Component {{\n    name: {name!r},\n".replace(
                    "'", '"'
                )
            )
            f.write(
                f"    gradient: {str(family == 'gga').lower()},\n    closed: [{list_of('closed')}],\n    open: [{list_of('open')}],\n    triplet: {list_of('triplet')},\n}};\n\n"
            )
        f.write(
            f"/// Every functional there is code for.\npub static COMPONENTS: [&Component; {len(COMPONENTS)}] = [{', '.join('&' + n[0].upper() for n in COMPONENTS)}];\n"
        )
        for _, code in functions:
            f.write("\n" + "\n".join(code) + "\n")

    mixtures = []
    for name, file, prefix in MIXTURES:
        text = open(f"{source}/src/{file}").read()
        title = info(text, name)
        init = re.search(rf"\n{name}_init\(.*?\n\}}", text, re.S)[0]
        ids = [x.strip()[3:].lower() for x in re.search(r"funcs_id\s*\[\d\] = \{(.*?)\};", init)[1].split(",")]
        weights = [Fraction(x.strip()) for x in re.search(r"funcs_coef\s*\[\d\] = \{(.*?)\};", init)[1].split(",")]
        (beta,) = c_values(source, text, f"{prefix}_values")
        rule = re.search(rf"\n{prefix}_set_ext_params\(.*?\n\}}", text, re.S)[0]
        assert "p->mix_coef[0] = 1.0 - beta;" in rule and "p->cam_alpha = beta;" in rule and rule.count("mix_coef") == 1
        weights[0] = 1 - beta
        mixtures.append((name, title, list(zip(ids, weights)), beta))
    keys = sorted(set(re.findall(r'\{"(\w+)", \d+\}', open(f"{source}/src/funcs_key.c").read())))
    potentials = set()
    for file in sorted(os.listdir(f"{source}/src")):
        if file.endswith(".c"):
            text = open(f"{source}/src/{file}").read()
            if re.search(r"maple2c/\w+_vxc/", text):
                assert not re.search(r"maple2c/\w+_exc/", text)
                potentials |= set(re.findall(r"xc_func_info_(\w+) =", text))
    assert potentials <= set(keys)
    with open(f"{target}/names_gen.rs", "w") as f:
        f.write(f"""// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// Copyright (C) 2006-2020 M.A.L. Marques

//! Generated by tools/gen_xc.py from libxc {RELEASE}; do not edit.

use super::Mixture;

/// The release of libxc whose definitions these are.
pub const RELEASE: &str = "{RELEASE}";

/// Functionals that libxc puts together from others.
pub const MIXTURES: &[Mixture] = &[
""")
        for name, title, parts, share in mixtures:
            f.write(
                f'    // {title}\n    Mixture {{\n        name: "{name}",\n        components: &['
                + ", ".join(f'("{k}", {float(w)!r})' for k, w in parts)
            )
            f.write(f"],\n        exact_exchange: {float(share)!r},\n    }},\n")
        f.write("];\n\n/// Those that give a potential, but no energy.\npub const POTENTIALS: &[&str] = &[\n")
        f.writelines(f'    "{k}",\n' for k in sorted(potentials))
        f.write("];\n\n/// Every name libxc knows, sorted.\npub const NAMES: &[&str] = &[\n")
        f.writelines(f'    "{k}",\n' for k in keys)
        f.write("];\n")


if __name__ == "__main__":
    main()
