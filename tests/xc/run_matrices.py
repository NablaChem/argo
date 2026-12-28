"""Energies and matrices of functionals from PySCF, for the tests of src/xc: python run_matrices.py > matrices.out

Per molecule its Hartree-Fock orbitals, which fix the densities, and for each functional the energy, the electrons and
some elements of V_xc, on a grid whose error is far below what the tests ask for. See src/xc/matrices_tests.rs.
"""

import re
from pathlib import Path

import numpy as np
import pyscf
from pyscf import dft, gto, scf

print(f"# PySCF {pyscf.__version__}, 200 radial points x 1454 directions")
CASES = [
    ("water", "O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", "def2-svp", 0, 0),
    ("hydroxide", "O 0 0 0.1; H 0.3 0.2 1.0", "aug-cc-pvdz", -1, 0),
    ("lithium hydride", "Li 0 0 0; H 0.4 0.5 1.4", "def2-tzvp", 0, 0),
    ("scandium hydride", "Sc 0 0 0; H 0.5 0.6 1.6", "def2-svp", 0, 0),
    ("hydroxyl", "O 0 0 0.1; H 0.3 0.2 1.0", "def2-svp", 0, 1),
    ("bromine", "Br 0 0 0", "def2-svp", 0, 1),
    ("hydrogen", "H 0 0 0", "def2-tzvp", 0, 1),
]


def functions_of(name, atoms):
    """argo's file of a basis set, contracted as it stands there."""
    text = (Path(__file__).resolve().parents[2] / "data" / "basis" / f"{name}.nw").read_text()
    shells = re.findall(r"^[A-Z][a-z]? +[SPDFG]+\n(?: .*\n)+", text, re.M)
    return {a: gto.basis.parse("".join(s for s in shells if s.split()[0] == a), optimize=False) for a in atoms}


def order(mol, basis):
    """The functions as argo has them, in the order of the files of basis sets: diffuse ones last on their atom."""
    shells = range(mol.nbas)
    key = lambda i: (mol.bas_atom(i), mol.bas_angular(i))
    diffuse = {k: min(mol.bas_exp(i).min() for i in shells if key(i) == k) for k in map(key, shells)}
    last = lambda i: "aug" in basis and mol.bas_exp(i).min() == diffuse[key(i)]
    start = mol.ao_loc_nr()
    return [f for i in sorted(shells, key=lambda i: (mol.bas_atom(i), last(i))) for f in range(start[i], start[i + 1])]


numbers = lambda x: " ".join(f"{v:.15g}" for v in np.ravel(x))
for name, atoms, basis, charge, spin in CASES:
    mol = gto.M(atom=atoms, basis=functions_of(basis, {a.split()[0] for a in atoms.split(";")}), charge=charge, spin=spin, verbose=0)
    mf = (scf.UHF if spin else scf.RHF)(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    print(f"molecule {name}")
    print(f"basis {basis} {charge} {spin + 1} {mol.nao}")
    for a in range(mol.natm):
        print("atom", mol.atom_pure_symbol(a), numbers(mol.atom_coord(a)))
    c = [mf.mo_coeff[s][:, : mol.nelec[s]] for s in (0, 1)] if spin else [mf.mo_coeff[:, : mol.nelec[0]]]
    functions = order(mol, basis)
    # Column after column.
    for x in c:
        print("orbitals", x.shape[1], numbers(x[functions].T))
    d = np.array([x @ x.T for x in c]) if spin else 2 * c[0] @ c[0].T
    grids = dft.gen_grid.Grids(mol)
    grids.atom_grid, grids.prune = (200, 1454), None
    grids.build()
    for functional in ("svwn", "pbe"):
        ni = dft.numint.NumInt()
        ni.cutoff = 1e-14
        n, e, v = (ni.nr_uks if spin else ni.nr_rks)(mol, grids, functional, d)
        print("functional", functional, numbers(e), numbers(n))
        for v in v if spin else [v]:
            # Every third function with every fourth.
            print("potential", numbers(v[np.ix_(functions, functions)][::3, ::4]))
