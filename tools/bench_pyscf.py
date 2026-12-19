"""Time PySCF on an argo input under the same resources, for speed comparisons.

Usage: python tools/bench_pyscf.py [--memory 2GB] [--cores 1] [--df] input.inp

Computes what the argo input asks for (energy, `- forces`, `- hessian`) with argo's own basis
sets (data/basis), with argo's reference (RHF, UHF or ROHF; PySCF has no ROHF Hessian) in C1, PySCF's max_memory set to --memory and its scratch directory to the
current one. --df uses density fitting with argo's fitting basis (def2-universal-JKFIT), as argo
does at chemical and screening accuracy; without it the integrals are exact (in memory if they
fit, else direct SCF). Convergence: the orbital gradient threshold of argo's accuracy level.
Prints the wall time of each part and in total, and the energy.
"""
import argparse
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from references import read_argo, read_basis, pyscf_basis, reference  # noqa: E402

GRADIENT = {"spectroscopic": 1e-8, "chemical": 1e-6, "screening": 1e-5}


def megabytes(text):
    t = text.strip().upper().rstrip("B")
    scale = {"K": 1e-3, "M": 1, "G": 1e3, "T": 1e6}
    return float(t[:-1]) * scale[t[-1]] if t[-1] in scale else float(t) / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--memory", default="16GB")
    ap.add_argument("--cores", type=int, default=1)
    ap.add_argument("--df", action="store_true")
    ap.add_argument("input")
    a = ap.parse_args()
    os.environ["OMP_NUM_THREADS"] = str(a.cores)
    os.environ["PYSCF_TMPDIR"] = os.getcwd()
    from pyscf import gto, scf, lib

    lib.num_threads(a.cores)
    lib.param.TMPDIR = os.getcwd()
    path = pathlib.Path(a.input)
    method, basis, props, charge, mult, atoms = read_argo(path)
    first = path.read_text().splitlines()[0].split()
    accuracy = first[1].lower() if len(first) > 1 else "chemical"
    symbols = sorted({s for s, _ in atoms})
    shells = read_basis(basis, symbols)
    bas = {s: gto.basis.parse(t) for s, t in eval(pyscf_basis(shells)).items()}
    mol = gto.M(atom=[(s, xyz) for s, xyz in atoms], unit="Bohr", basis=bas, charge=charge, spin=mult - 1,
                cart=False, verbose=0, max_memory=megabytes(a.memory))
    t0 = time.time()
    mf = {"rhf": scf.RHF, "uhf": scf.UHF, "rohf": scf.ROHF}[reference(method, mult)](mol)
    if a.df:
        aux = read_basis("def2-universal-jkfit", symbols)
        mf = mf.density_fit(auxbasis={s: gto.basis.parse(t) for s, t in eval(pyscf_basis(aux)).items()})
    g = GRADIENT[accuracy]
    mf.conv_tol_grad = g
    # The energy criterion only below PySCF's noise; the orbital gradient decides.
    mf.conv_tol = max(g * g, 1e-12)
    mf.max_cycle = 100
    mf.max_memory = megabytes(a.memory)
    e = mf.kernel()
    assert mf.converged
    t1 = time.time()
    print(f"scf      {t1 - t0:9.2f} s  E={e:.10f}  nbf={mol.nao}")
    if "forces" in props:
        mf.nuc_grad_method().kernel()
        t2 = time.time()
        print(f"forces   {t2 - t1:9.2f} s")
        t1 = t2
    if "hessian" in props and reference(method, mult) == "rohf":
        print("hessian        n/a (PySCF has no ROHF Hessian)")
    elif "hessian" in props:
        h = mf.Hessian()
        h.max_memory = megabytes(a.memory)
        h.kernel()
        t2 = time.time()
        print(f"hessian  {t2 - t1:9.2f} s")
    print(f"total    {time.time() - t0:9.2f} s")


if __name__ == "__main__":
    main()
