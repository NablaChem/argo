"""Export Lebedev-Laikov quadrature rules on the unit sphere into data/grid/lebedev.txt.

A rule is invariant under the octahedral group, so only one point per orbit is written: a line
'rule <points> <degree>' starts a rule, each following line is 'x y z weight' with x <= y <= z. The
orbit is every distinct permutation and sign of (x, y, z); weights of a whole rule add up to 1.
Rules with negative weights are left out. '#' starts a comment.

Usage: python tools/export_lebedev.py    (needs scipy)
"""
import sys
from itertools import permutations, product
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import lebedev_rule

DEGREES = [5, 7, 9, 11, 15, 17, 19, 21, 23, 29, 35, 41, 47]

lines = [
    f"# Lebedev-Laikov rules (Doklady Mathematics 59, 477 (1999)) as in scipy {scipy.__version__},",
    "# exported by tools/export_lebedev.py.",
]
for degree in DEGREES:
    x, w = lebedev_rule(degree)
    w = w / w.sum()
    assert (w > 0).all(), degree
    orbits = {}
    for p, v in zip(np.sort(np.abs(x.T), axis=1), w):
        p[p < 1e-12] = 0.0
        for i in (0, 1):
            if abs(p[i + 1] - p[i]) < 1e-12:
                p[i + 1] = p[i]
        orbits.setdefault(tuple(np.round(p, 10)), (p, v))
    n = sum(len({tuple(a * b for a, b in zip(q, s)) for q in permutations(p) for s in product((1, -1), repeat=3)})
            for p, _ in orbits.values())
    assert n == len(w), (degree, n, len(w))
    lines.append(f"rule {n} {degree}")
    lines += ["  " + " ".join(repr(float(c)) for c in (*p, v)) for p, v in orbits.values()]
out = Path(__file__).resolve().parent.parent / "data" / "grid" / "lebedev.txt"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(lines) + "\n")
print(out, len(lines), file=sys.stderr)
