"""Expected values for the performance cases: tests/perf/<topic>/<case>/expected.json from PySCF.

Usage: python tools/perf_reference.py [--force] [--cores N] [topic[/case] ...]    (default: all)

Computes the one property of a case's argo.toml (energy, forces, hessian) exactly: argo's own basis
set from data/basis (spherical), exact integrals, C1, the SCF reference argo solves for, converged
tightly (orbital gradient 1e-10) and followed off internal instabilities to a minimum, as argo does.
Hessians are PySCF's analytic ones (it has none for ROHF). Cases that already have expected.json
are skipped unless --force. Writes {"property", "value", "source"}; nothing about timing.
"""
import argparse
import json
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from references import read_argo, read_basis, reference  # noqa: E402

PERF = pathlib.Path(__file__).resolve().parent.parent / "tests" / "perf"


def nwchem_text(symbol, element):
    lines = []
    for letter, prims in element:
        lines.append(f"{symbol} {letter}")
        lines += ["  " + "  ".join([e] + cs) for e, cs in prims]
    return "\n".join(lines)


def solve(mol, method):
    from pyscf import scf

    mf = {"rhf": scf.RHF, "uhf": scf.UHF, "rohf": scf.ROHF}[method](mol)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-10, 500
    mf.verbose = 0
    dm = None
    for _ in range(6):
        mf.kernel(dm)
        if not mf.converged:
            mf = mf.newton()
            mf.kernel(mf.mo_coeff, mf.mo_occ)
        mo, _, stable, _ = mf.stability(return_status=True)
        if stable:
            assert mf.converged, "SCF did not converge"
            return mf
        dm = mf.make_rdm1(mo, mf.mo_occ)
    raise RuntimeError("still unstable after six rotations")


def compute(case):
    import pyscf
    from pyscf import gto

    method, basis, _, props, charge, mult, atoms = read_argo(case / "argo.toml")
    (prop,) = props
    symbols = sorted({s for s, _ in atoms})
    shells = read_basis(basis, symbols)
    mol = gto.M(atom=atoms, unit="Bohr", basis={s: gto.basis.parse(nwchem_text(s, shells[s])) for s in symbols},
                charge=charge, spin=mult - 1, cart=False, verbose=0)
    ref = reference(method, mult)
    mf = solve(mol, ref)
    if prop == "energy":
        value = float(mf.e_tot)
    elif prop == "forces":
        value = (-mf.nuc_grad_method().kernel()).tolist()
    elif prop == "hessian":
        if ref == "rohf":
            raise RuntimeError("PySCF has no ROHF Hessian")
        h = mf.Hessian().kernel()  # natm x natm x 3 x 3
        n = 3 * mol.natm
        value = h.transpose(0, 2, 1, 3).reshape(n, n).tolist()
    else:
        raise RuntimeError(f"no PySCF recipe for '{prop}'")
    source = f"PySCF {pyscf.__version__}, {ref.upper()}, exact integrals, argo's basis, orbital gradient 1e-10"
    return {"property": prop, "value": value, "source": source}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--cores", type=int, default=os.cpu_count())
    ap.add_argument("only", nargs="*")
    a = ap.parse_args()
    from pyscf import lib

    lib.num_threads(a.cores)
    cases = sorted(p.parent for p in PERF.glob("*/*/argo.toml"))
    if a.only:
        cases = [c for c in cases if any(str(c.relative_to(PERF)).startswith(o) for o in a.only)]
    for case in cases:
        out = case / "expected.json"
        if out.exists() and not a.force:
            continue
        try:
            expected = compute(case)
        except Exception as e:  # report and go on: one case must not stop the others
            print(f"{case.relative_to(PERF)}: {e}", file=sys.stderr)
            continue
        out.write_text(json.dumps(expected) + "\n")
        print(f"{case.relative_to(PERF)}: written", file=sys.stderr)


if __name__ == "__main__":
    main()
