"""Values of libxc for the tests of src/xc, from the library that PySCF brings: python run_pyscf.py > pyscf.out

One line per point: functional, `closed` or `open`, the densities and squared gradients, and what libxc returns, in its
order (energy per particle, first and second derivatives of the energy per volume). See src/xc/tests.rs.
"""

import ctypes
import random

import numpy as np
import pyscf
from pyscf.dft import libxc

lib = libxc._itrf
lib.xc_func_alloc.restype = ctypes.c_void_p
lib.xc_version_string.restype = ctypes.c_char_p
print(f"# libxc {lib.xc_version_string().decode()} of PySCF {pyscf.__version__}")

SIZES = {"closed": {"lda": [1, 1, 1], "gga": [1, 1, 1, 1, 1, 1]}, "open": {"lda": [1, 2, 3], "gga": [1, 2, 3, 3, 6, 6]}}


def evaluate(name, form, rho, sigma):
    gga = "gga" in name
    f = ctypes.c_void_p(lib.xc_func_alloc())
    number = lib.xc_functional_get_number(name.encode())
    assert lib.xc_func_init(f, number, 1 if form == "closed" else 2) == 0
    rho, sigma = np.array(rho, dtype=float), np.array(sigma, dtype=float)
    out = [np.zeros(k) for k in SIZES[form]["gga" if gga else "lda"]]
    p = lambda x: x.ctypes.data_as(ctypes.c_void_p)
    inputs = [p(rho), p(sigma)] if gga else [p(rho)]
    call = lib.xc_gga_exc_vxc_fxc if gga else lib.xc_lda_exc_vxc_fxc
    call.restype = None
    call(f, ctypes.c_size_t(1), *inputs, *[p(x) for x in out])
    return np.concatenate(out)


def points(form):
    r = random.Random(7)
    # Densities over their whole range, with gradients as in molecules and beyond.
    for i in range(36):
        n = 10 ** (-14.5 + 0.5 * i)
        x = 10 ** r.uniform(-2, 1 if i % 4 else 3)  # |∇ρ|/ρ^(4/3)
        if form == "closed":
            yield [n], [(x * n ** (4 / 3)) ** 2]
            continue
        a = n * [0.5, r.random(), 0.5 + r.uniform(-0.01, 0.01), 10 ** r.uniform(-6, -1)][i % 4]
        b = n - a
        if i % 3 == 0:
            a, b = b, a
        aa, bb = (x * a ** (4 / 3)) ** 2, (r.uniform(0.2, 3) * x * b ** (4 / 3)) ** 2
        yield [a, b], [aa, r.uniform(-1, 1) * (aa * bb) ** 0.5, bb]
    # Edges: nothing, below and at the thresholds, no gradient, very large ones.
    if form == "closed":
        for n, s in [
            (0, 0),
            (9e-16, 1e-20),
            (1e-15, 1e-30),
            (1.5e-15, 1e-41),
            (2e-15, 1e-36),
            (2.1e-15, 1e-32),
            (3e-15, 0),
        ]:
            yield [n], [s]
        for n, s in [(0.3, 0), (0.3, 1e-45), (1e-5, 1e2), (1e-10, 1), (1e-3, 1e8), (1e-12, 1e-6), (50, 1e9)]:
            yield [n], [s]
        return
    for a, b in [(0, 0), (4e-16, 4e-16), (6e-16, 6e-16), (9e-16, 2e-15), (0, 2e-15), (1e-15, 1e-15), (3e-15, 1e-3)]:
        yield [a, b], [1e-30, 1e-31, 1e-30]
    # One kind of electrons only, or nearly so; near nuclei, 1 − ζ falls below its threshold.
    for a, b in [(1e-6, 0), (0.2, 0), (0, 0.2), (0.2, 1e-18), (3, 1e-14), (30, 0), (0, 1000), (30, 1e-13), (0.4, 1e-5)]:
        yield [a, b], [2.0 * a**2, 0.0, 2.0 * b**2]
    # Gradients: none, equal and opposite, more between the spins than there is, very large.
    for aa, ab, bb in [
        (0, 0, 0),
        (0.1, 0.1, 0.1),
        (0.1, -0.1, 0.1),
        (0.1, 0.2, 0.1),
        (0.1, -0.3, 0.2),
        (1e8, 1e6, 1e7),
    ]:
        yield [0.3, 0.3], [aa, ab, bb]
        yield [0.25, 0.02], [aa, ab, bb]


for name in ["lda_x", "lda_c_vwn", "gga_x_pbe", "gga_c_pbe", "hyb_gga_xc_pbeh"]:
    for form in ["closed", "open"]:
        for i, (rho, sigma) in enumerate(points(form)):
            if name.startswith("hyb") and i % 3:
                continue
            values = evaluate(name, form, rho, sigma)
            print(
                name, form, *[f"{float(v)!r}" for v in [*rho, *(sigma if "gga" in name else []), *values]], flush=True
            )
