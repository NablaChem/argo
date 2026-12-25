"""Write the tests/perf/scf-uhf-anions cases from the QM9-M200 geometries (figshare 32227395).

Usage: python tools/qm9_m200.py [directory-of-xyz-files]
Without an argument the 200 files are read from the figshare archive by HTTP range requests (only
those files, not the 6 GB archive, are transferred). Each QM9 file (extended xyz: atom count,
properties, atoms with Mulliken charge, frequencies, SMILES, InChI) becomes one case
`<name>-energy/` with an argo input: the UHF/6-31++G** energy of the doublet anion, the setup of
the paper's default test set (the accuracy level is left to the runner).

Each case's expected.json is the lowest final energy of the paper's own runs of the molecule
(TeraChem "default" and PySCF) that converged (fewer iterations than its limit), as an upper bound
(`"check": "not_above"`): argo may find a lower minimum. Cases without one have no expected.json. Needs numpy. The pickles are read with an unpickler that
only builds numpy arrays: a pickle can run code.
"""
import csv
import io
import json
import pickle
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

URL = "https://ndownloader.figshare.com/files/67292573"  # Time-Series-SCF-Convergence-Data.zip
MEMBER = "Time-Series-SCF-Convergence-Data/molecule_sets/QM9-M200/"
SETS = "Time-Series-SCF-Convergence-Data/SCF_data_sets/"
# (pickle, code, row of the final energy in a molecule's array, iterations at which a run gave up)
RUNS = [("iQM9-default", "terachem", 1, 2000), ("iQM9-pyscf", "pyscf", 0, 2000)]
OUT = Path(__file__).resolve().parent.parent / "tests" / "perf" / "scf-uhf-anions"


class Ranged(io.RawIOBase):
    """A read-only file over HTTP range requests (figshare's signed download links expire: the link
    is resolved again when it is refused)."""

    def __init__(self, url):
        self.origin, self.pos = url, 0
        self.resolve()

    def resolve(self):
        request = urllib.request.Request(self.origin, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(request) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])
            self.url = r.geturl()

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (offset, self.pos + offset, self.size + offset)[whence]
        return self.pos

    def readinto(self, buffer):
        n = min(len(buffer), self.size - self.pos)
        if n <= 0:
            return 0
        for attempt in range(3):
            request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
            try:
                with urllib.request.urlopen(request) as r:
                    data = r.read()
                break
            except urllib.error.HTTPError as e:
                if e.code != 403 or attempt == 2:
                    raise
                self.resolve()
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


def sources(directory):
    if directory:
        for path in sorted(Path(directory).glob("*.xyz")):
            yield path.stem, path.read_text()
        return
    archive = zipfile.ZipFile(io.BufferedReader(Ranged(URL), 1 << 20))
    for info in sorted(archive.infolist(), key=lambda i: i.filename):
        if info.filename.startswith(MEMBER) and info.filename.endswith(".xyz"):
            yield Path(info.filename).stem, archive.read(info).decode()


def to_input(text):
    lines = text.splitlines()
    natoms = int(lines[0])
    atoms = []
    for line in lines[2 : 2 + natoms]:
        symbol, *xyz = line.split()[:4]
        atoms.append(f"{symbol} " + " ".join(v.replace("*^", "e") for v in xyz))  # QM9 writes 1.0*^-6
    atoms = "\n".join(atoms)
    return (
        'method = "uhf"\nbasis = "6-31++g**"\n\n[properties]\nenergy = true\n\n'
        f'[molecule]\ncharge = -1\nmultiplicity = 2\nxyz = """\n{atoms}\n"""\n'
    )


class ArraysOnly(pickle.Unpickler):
    ALLOWED = {("numpy", "ndarray"), ("numpy", "dtype"), ("builtins", "list")} | {
        (m, n) for m in ("numpy.core.multiarray", "numpy._core.multiarray") for n in ("_reconstruct", "scalar")
    }

    def find_class(self, module, name):
        if (module, name) in self.ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing {module}.{name}")


def reference(names):
    """Lines 'case code energy' for the converged runs of the molecules in `names`."""
    import numpy

    archive = zipfile.ZipFile(io.BufferedReader(Ranged(URL), 1 << 20))
    member = lambda base: archive.read(SETS + base)
    manifest = list(csv.DictReader(io.StringIO(member("iqm9-M200_manifest.csv").decode())))
    lines = []
    for pickle_name, code, row, limit in RUNS:
        runs = ArraysOnly(io.BytesIO(member(pickle_name + ".pkl"))).load()
        for r in manifest:
            if r["domain"] == pickle_name and r["molecule"] in names:
                a = numpy.asarray(runs[int(r["pickle_index"])])  # features x iterations
                if a.shape[1] < limit - 1:
                    lines.append((r["molecule"], code, a[row, -1]))
    return sorted(lines)


count = 0
for name, text in sources(sys.argv[1] if len(sys.argv) > 1 else None):
    case = OUT / f"{name}-energy"
    case.mkdir(parents=True, exist_ok=True)
    (case / "argo.toml").write_text(to_input(text))
    (case / "timings.jsonl").touch()
    count += 1
print(f"{count} cases in {OUT}", file=sys.stderr)
names = {p.name.removesuffix("-energy") for p in OUT.iterdir() if p.is_dir()}
lowest = {}
for c, code, e in reference(names):
    if c not in lowest or e < lowest[c][1]:
        lowest[c] = (code, float(e))
for c, (code, e) in lowest.items():
    expected = {"property": "energy", "value": e, "check": "not_above",
                "source": f"lowest converged energy of the paper's runs ({code}); argo may be lower"}
    (OUT / f"{c}-energy" / "expected.json").write_text(json.dumps(expected) + "\n")
print(f"{len(lowest)} reference energies", file=sys.stderr)
