"""Export basis sets from the Basis Set Exchange into argo's plain-text format (data/basis/<name>.nw).

Format: a header line '<Element> <L>' (L one of S P D F G H I) starts a shell; each following line
is 'exponent coef1 [coef2 ...]'. Several coefficient columns are a general contraction (one
contracted function per column). Coefficients refer to normalized primitives. '#' starts a comment.
Numbers are copied from the Basis Set Exchange as given. Combined SP shells (Pople) are split into
an S and a P shell over the same exponents. Whether functions are spherical or Cartesian is not
part of the file: argo uses spherical functions unless the basis name carries ':cart'.

Lines '# cite <DOI>: <elements>' name the papers of the functions; argo reports those of a run's
elements, and knows every DOI from src/papers.rs. Functions published only with a program have none.

Usage: python tools/export_basis.py    (needs the basis_set_exchange package)
"""
import sys
from pathlib import Path

import basis_set_exchange as bse
from basis_set_exchange import lut

NAMES = ["sto-3g", "3-21g", "6-31g", "6-31g*", "6-31g**", "6-31+g*", "6-31++g**", "dz", "cc-pvdz", "cc-pvdz-dk", "cc-pvtz", "cc-pvqz", "aug-cc-pvdz", "def2-svp", "def2-tzvp", "def2-tzvpp", "def2-universal-jkfit"]
# argo name -> Basis Set Exchange name, where they differ.
BSE_NAMES = {"dz": "DZ (Dunning-Hay)"}
MAX_Z = 36  # H to Kr
# Basis sets exported further, to Xe.
MAX_Z_OF = {"3-21g": 54}
LETTERS = "SPDFGHI"
# DOIs that are wrong in the Basis Set Exchange, or name a book instead of its chapter.
DOIS = {"10.1002/jcc.1058.abs": "10.1002/jcc.1058", "10.1007/978-1-4757-0887-5": "10.1007/978-1-4757-0887-5_1"}
papers = bse.get_reference_data()

out = Path(__file__).resolve().parent.parent / "data" / "basis"
out.mkdir(parents=True, exist_ok=True)
for name in NAMES:
    data = bse.get_basis(BSE_NAMES.get(name, name))
    lines = [
        f"# {data['name']} (version {data['version']}) from the Basis Set Exchange {bse.__version__},",
        "# exported by tools/export_basis.py. The papers of its functions, by element:",
    ]
    elements = sorted((z for z in data["elements"] if int(z) <= MAX_Z_OF.get(name, MAX_Z)), key=int)
    cited = {}
    for z in elements:
        keys = [k for r in data["elements"][z]["references"] for k in r["reference_keys"]]
        for doi in dict.fromkeys(papers[k]["doi"] for k in keys if "doi" in papers[k]):
            cited.setdefault(DOIS.get(doi, doi).lower(), []).append(lut.element_sym_from_Z(int(z), normalize=True))
    lines += [f"# cite {doi}: {' '.join(symbols)}" for doi, symbols in cited.items()]
    for z in elements:
        symbol = lut.element_sym_from_Z(int(z), normalize=True)
        element = data["elements"][z]
        if "ecp_potentials" in element:
            sys.exit(f"{name}: {symbol} has an effective core potential, which argo does not support")
        for shell in element["electron_shells"]:
            ams, coefs = shell["angular_momentum"], shell["coefficients"]
            # One angular momentum: all columns form one (general) contraction. Several (SP): one
            # column per angular momentum.
            groups = [(ams[0], coefs)] if len(ams) == 1 else [(l, [c]) for l, c in zip(ams, coefs, strict=True)]
            for l, columns in groups:
                lines.append(f"{symbol} {LETTERS[l]}")
                for i, e in enumerate(shell["exponents"]):
                    lines.append("  " + "  ".join([e] + [c[i] for c in columns]))
    fname = name.replace("*", "s") + ".nw"
    (out / fname).write_text("\n".join(lines) + "\n")
    print(fname, len(lines), file=sys.stderr)
