"""Shieldings of the reference compounds of NMR, in every basis set of argo: data/nmr-references.txt without a solvent, and
data/nmr-references-in-solvents.txt with each compound in one solvent (SMD), whatever solvent it is compared with.

Usage: python tools/nmr_references.py [--argo target/release/argo] [--cores 8] [--memory 40GB]

The geometries are optimized once with Hartree-Fock/def2-TZVP, without a solvent, and kept in data/nmr-references/: both
tables are for these. A line is appended as soon
as it is known, and what is there already is not calculated again: delete lines to renew them. Accuracy `spectroscopic`
where argo expects that to take less than --longest seconds, else `chemical` (errors of about 0.01 ppm).
"""
import argparse
import os
import re
import subprocess
import tempfile

import numpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GAS = """\
# NMR shieldings (ppm) of reference compounds from Hartree-Fock over London orbitals, averaged over equivalent nuclei,
# at the geometries in nmr-references/ (Hartree-Fock/def2-TZVP). Made by tools/nmr_references.py.
# basis set, element, compound, shielding
"""
IN_SOLVENTS = """\
# NMR shieldings (ppm) of reference compounds in solvents (SMD) from Hartree-Fock over London orbitals, averaged over
# equivalent nuclei, at the geometries in nmr-references/ (Hartree-Fock/def2-TZVP, without a solvent). Made by
# tools/nmr_references.py.
# basis set, element, compound, solvent, shielding
"""
# Files, what they start with, and whether the compounds are in solvents.
TABLES = [
    (f"{ROOT}/data/nmr-references.txt", GAS, False),
    (f"{ROOT}/data/nmr-references-in-solvents.txt", IN_SOLVENTS, True),
]
# (Trichlorofluoromethane is measured as a liquid, but no solvent of the database.)
SOLVENTS = {
    "water": "water",
    "nitromethane": "nitromethane",
    "trichlorofluoromethane": "chloroform",
    "phosphoric_acid": "water",
    "tetramethylsilane": "chloroform",
}
T = 0.577350269
# Compound: elements it is the reference of, and a geometry to start from.
COMPOUNDS = {
    "water": ("O", "O 0 0 0\nH 0 0.76 0.59\nH 0 -0.76 0.59\n"),
    "nitromethane": (
        "N",
        "C 0 0 -1.48\nN 0 0 0\nO 0 1.08 0.55\nO 0 -1.08 0.55\nH 1.03 0 -1.81\nH -0.5 0.9 -1.81\nH -0.5 -0.9 -1.81\n",
    ),
    "trichlorofluoromethane": (
        "F",
        "C 0 0 0\nF 0 0 1.33\nCl 1.68 0 -0.55\nCl -0.84 1.455 -0.55\nCl -0.84 -1.455 -0.55\n",
    ),
    "phosphoric_acid": (
        "P",
        "P 0 0 0\nO 0 0 1.46\nO 1.47 0 -0.55\nO -0.735 1.273 -0.55\nO -0.735 -1.273 -0.55\n"
        "H 1.95 0.75 -0.2\nH -1.625 1.314 -0.2\nH -0.325 -2.064 -0.2\n",
    ),
    "tetramethylsilane": ("H C Si", None),
}


def tetramethylsilane():
    out = "Si 0 0 0\n"
    for s in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
        c = [1.88 * T * x for x in s]
        out += "C {:.6f} {:.6f} {:.6f}\n".format(*c)
        # Staggered: along (−2, 1, 1) and its rotations, 0.36 Å further out.
        for k in range(3):
            v = [s[i] * (0.37 * T + 1.03 * (2 if i == k else -1) * -1 / 6**0.5) for i in range(3)]
            out += "H {:.6f} {:.6f} {:.6f}\n".format(*(a + b for a, b in zip(c, v)))
    return out


def text(basis, accuracy, atoms, rest):
    return (
        f'method = "rhf"\nbasis = "{basis}"\naccuracy = "{accuracy}"\n{rest}\n[molecule]\n'
        f'charge = 0\nmultiplicity = 1\nxyz = """\n{atoms}"""\n'
    )


def argo(args, command, toml):
    """The arrays of a run, or what `estimate` prints."""
    with tempfile.TemporaryDirectory() as tmp:
        with open(f"{tmp}/in.toml", "w") as f:
            f.write(toml)
        limits = ["--max-cores", str(args.cores), "--max-memory", args.memory]
        call = [os.path.abspath(args.argo), command, "in.toml"] + ["out.json"] * (command == "run") + limits
        done = subprocess.run(call, cwd=tmp, capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(done.stderr[-2000:] + done.stdout[-500:])
        return dict(numpy.load(f"{tmp}/out.npz")) if command == "run" else done.stdout


def seconds(estimate):
    value, unit = re.search(r"estimate: ([\d.]+) (\S+?),", estimate).groups()
    return float(value) * {"ms": 1e-3, "s": 1, "min": 60, "h": 3600, "d": 86400}[unit]


def fill(args, names, table, header, in_solvents):
    """Appends to `table` what it lacks."""
    if not os.path.exists(table) or not open(table).read():
        open(table, "w").write(header)
    done = {tuple(line.split()[:2]) for line in open(table) if not line.startswith("#")}
    for basis in names:
        for compound, (elements, _) in COMPOUNDS.items():
            missing = [e for e in elements.split() if (basis, e) not in done]
            if not missing:
                continue
            with open(f"{ROOT}/data/nmr-references/{compound}.xyz") as f:
                atoms = "".join(f.readlines()[2:])
            wanted = "[properties]\nnmr.shieldings = true"
            if in_solvents:
                wanted = f'[environment]\nsolvent = "{SOLVENTS[compound]}"\n' + wanted
            try:
                exact = text(basis, "spectroscopic", atoms, wanted)
                quick = seconds(argo(args, "estimate", exact)) < args.longest
                values = argo(args, "run", exact if quick else text(basis, "chemical", atoms, wanted))["nmr_shieldings"]
            except RuntimeError as e:
                print("FAILED", basis, compound, str(e)[:300], flush=True)
                continue
            symbols = [line.split()[0] for line in atoms.splitlines()]
            for e in missing:
                mean = numpy.mean([v for s, v in zip(symbols, values) if s == e])
                line = " ".join([basis, e, compound] + [SOLVENTS[compound]] * in_solvents + [f"{mean:.4f}"])
                with open(table, "a") as f:
                    f.write(line + "\n")
                print(line, "" if quick else "(chemical)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--argo", default=f"{ROOT}/target/release/argo")
    p.add_argument("--cores", type=int, default=8)
    p.add_argument("--memory", default="40GB")
    p.add_argument("--longest", type=float, default=600)
    args = p.parse_args()
    basis_names = re.findall(r'^    \("([^"]+)", include_str', open(f"{ROOT}/src/integrals/basis.rs").read(), re.M)
    names = [b for b in basis_names if not b.endswith("jkfit")]
    names += [f"{b}:cart" for b in names if b.startswith("6-31") and "*" in b]
    names.sort(key=lambda b: ("qz" in b, "tz" in b))
    for compound, (elements, start) in COMPOUNDS.items():
        path = f"{ROOT}/data/nmr-references/{compound}.xyz"
        if not os.path.exists(path):
            atoms = start or tetramethylsilane()
            positions = argo(args, "run", text("def2-tzvp", "chemical", atoms, "[optimize]"))["positions"]
            symbols = [line.split()[0] for line in atoms.splitlines()]
            lines = ["{} {:.6f} {:.6f} {:.6f}\n".format(e, *x) for e, x in zip(symbols, positions)]
            with open(path, "w") as f:
                f.write(f"{len(lines)}\n{compound}, Hartree-Fock/def2-TZVP\n" + "".join(lines))
            print("optimized", compound, flush=True)
    for table, header, in_solvents in TABLES:
        fill(args, names, table, header, in_solvents)


if __name__ == "__main__":
    main()
