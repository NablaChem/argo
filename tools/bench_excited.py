"""Time the excited states of argo inputs in argo, PySCF and Psi4 under the same resources.

Usage: python tools/bench_excited.py [--cores 8] [--memory 16GB] [--codes argo,pyscf,psi4] [--limit 1800]
                                     [--results target/bench_excited.jsonl] [--argo target/release/argo] input.toml ...

An input has [excited_states]; its accuracy says what is computed: `spectroscopic` exact integrals, else fitted ones
(def2-universal-jkfit). All codes get the same basis set, number of states, cores, memory, orbital gradient of the SCF
and residual of the states; PySCF and Psi4 keep their other defaults (Psi4: `scf_type pk`, or `df`). Every run is a
process of its own and is stopped after --limit seconds. Results are appended one by one; those already in the
file are not made again. Prints the time of the SCF, that of the states, and the lowest energies, which have to agree.
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import tomllib
import zipfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from references import AUX_BASIS, psi4_basis, pyscf_basis, read_argo, read_basis, reference  # noqa: E402

# Orbital gradient and residual of argo's levels.
THRESHOLDS = {"spectroscopic": (1e-8, 1e-6), "chemical": (1e-6, 1e-5), "screening": (1e-5, 1e-4)}


def case(path):
    method, basis, accuracy, _, charge, mult, atoms = read_argo(path)[:7]
    states = tomllib.loads(path.read_text())["excited_states"]
    shells = read_basis(basis, sorted({s for s, _ in atoms}))
    return reference(method, mult), accuracy, charge, mult, atoms, shells, states


def run_pyscf(path, cores, gigabytes):
    from pyscf import gto, lib, scf, tdscf  # noqa: F401

    lib.num_threads(cores)
    ref, accuracy, charge, mult, atoms, shells, states = case(path)
    parse = lambda b: {s: gto.basis.parse(t) for s, t in eval(pyscf_basis(b)).items()}  # noqa: E731
    mol = gto.M(atom=atoms, unit="Bohr", basis=parse(shells), charge=charge, spin=mult - 1, verbose=0,
                max_memory=1000 * gigabytes)
    start = time.time()
    mf = {"rhf": scf.RHF, "uhf": scf.UHF}[ref](mol)
    if accuracy != "spectroscopic":
        mf = mf.density_fit(auxbasis=parse(read_basis(AUX_BASIS, list(shells))))
    mf.conv_tol_grad, residual = THRESHOLDS[accuracy]
    mf.conv_tol = max(mf.conv_tol_grad**2, 1e-12)
    mf.kernel()
    middle = time.time()
    energies = []
    for singlet in {"triplet": [False], "both": [True, False]}.get(states.get("spin", "singlet"), [True]):
        td = mf.TDHF() if states["method"] == "tdhf" else mf.TDA()
        td.nstates, td.conv_tol, td.max_cycle = states["count"], residual, 200
        if ref == "rhf":
            td.singlet = singlet
        td.kernel()
        energies += list(td.e)
    return middle - start, time.time() - middle, energies


def run_psi4(path, cores, gigabytes):
    import psi4
    from psi4.driver.procrouting.response.scf_response import tdscf_excitations

    ref, accuracy, charge, mult, atoms, shells, states = case(path)
    psi4.core.set_output_file(os.devnull)
    psi4.set_num_threads(cores)
    psi4.set_memory(f"{gigabytes} GB")
    geometry = "\n".join(f"{s} {x!r} {y!r} {z!r}" for s, (x, y, z) in atoms)
    psi4.geometry(f"{charge} {mult}\n{geometry}\nunits bohr\nsymmetry c1\nno_reorient\nno_com\n")
    psi4.basis_helper(psi4_basis(shells, True), name="argo", set_option=True)
    gradient, residual = THRESHOLDS[accuracy]
    psi4.set_options({"reference": ref, "save_jk": True, "d_convergence": gradient, "e_convergence": 1e-9,
                      "scf_type": "pk" if accuracy == "spectroscopic" else "df", "df_basis_scf": AUX_BASIS})
    start = time.time()
    _, wfn = psi4.energy("scf", return_wfn=True)
    middle = time.time()
    triplets = {"triplet": "ONLY", "both": "ALSO"}.get(states.get("spin", "singlet"), "NONE")
    found = tdscf_excitations(wfn, states=states["count"], triplets=triplets, tda=states["method"] == "cis",
                              r_convergence=residual, maxiter=200)
    return middle - start, time.time() - middle, [s["EXCITATION ENERGY"] for s in found]


def run_argo(path, cores, gigabytes, argo):
    with tempfile.TemporaryDirectory() as tmp:
        out = pathlib.Path(tmp) / "r.json"
        limits = ["--max-cores", str(cores), "--max-memory", f"{gigabytes}GB"]
        subprocess.run([argo, "run", path, out, *limits], check=True, stdout=subprocess.DEVNULL)
        with zipfile.ZipFile(out.with_suffix(".npz")) as archive:
            events = [json.loads(line) for line in archive.read("events.jsonl").splitlines()]
        steps = next(e["plan"] for e in events if e["event"] == "plan")["steps"]
        step = next(s for s in steps if s["edge"].startswith("hf.exc."))
        result = json.loads(out.read_text())
        energies = [s["energy"] for s in result["excited_states"]["states"]]
        return result["wall_s"] - step["wall_s"], step["wall_s"], energies, step["edge"], step["estimated_time_s"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cores", type=int, default=8)
    ap.add_argument("--memory", default="16GB")
    ap.add_argument("--codes", default="argo,pyscf,psi4")
    ap.add_argument("--limit", type=float, default=1800)
    ap.add_argument("--results", default=str(HERE.parent / "target" / "bench_excited.jsonl"))
    ap.add_argument("--argo", default=str(HERE.parent / "target" / "release" / "argo"))
    ap.add_argument("--one", help=argparse.SUPPRESS)
    ap.add_argument("inputs", nargs="+", type=pathlib.Path)
    a = ap.parse_args()
    gigabytes = int(a.memory.upper().removesuffix("GB"))
    if a.one:
        run = {"pyscf": run_pyscf, "psi4": run_psi4}.get(a.one)
        args = (a.inputs[0], a.cores, gigabytes)
        print("\n" + json.dumps(run(*args) if run else run_argo(*args, a.argo)))
        return
    results = pathlib.Path(a.results)
    done = [json.loads(line) for line in results.read_text().splitlines()] if results.exists() else []
    for path in a.inputs:
        for code in a.codes.split(","):
            key = {"input": path.stem, "code": code, "cores": a.cores, "memory": a.memory}
            row = next((r for r in done if all(r[k] == v for k, v in key.items())), None)
            if row is None:
                # PySCF has threads of its own around BLAS: threads within BLAS make it more than twice as slow.
                blas = "1" if code == "pyscf" else str(a.cores)
                threads = {"OMP_NUM_THREADS": str(a.cores), "OPENBLAS_NUM_THREADS": blas, "MKL_NUM_THREADS": blas}
                command = [sys.executable, __file__, "--one", code, "--cores", str(a.cores), "--memory", a.memory,
                           "--argo", a.argo, str(path.resolve())]
                try:
                    with tempfile.TemporaryDirectory() as tmp:
                        p = subprocess.run(command, capture_output=True, text=True, timeout=a.limit, cwd=tmp,
                                           env=os.environ | threads | {"PYSCF_TMPDIR": tmp, "PSI_SCRATCH": tmp})
                    if p.returncode:
                        row = key | {"error": p.stderr.strip().splitlines()[-1]}
                    else:
                        scf, states, energies, *more = json.loads(p.stdout.splitlines()[-1])
                        row = key | {"scf_s": scf, "states_s": states, "energies": sorted(energies), "more": more}
                except subprocess.TimeoutExpired:
                    row = key | {"error": f"more than {a.limit:.0f} s"}
                results.parent.mkdir(exist_ok=True)
                with results.open("a") as f:
                    f.write(json.dumps(row) + "\n")
            head = f"{path.stem:<34} {a.cores:>2} cores  {code:<6}"
            if "error" in row:
                print(f"{head} {row['error']}", flush=True)
            else:
                lowest = " ".join(f"{e:.6f}" for e in row["energies"][:3])
                more = "" if not row["more"] else "  {} (estimate {:.2f} s)".format(*row["more"])
                print(f"{head} scf {row['scf_s']:8.2f} s  states {row['states_s']:8.2f} s  {lowest}{more}", flush=True)


if __name__ == "__main__":
    main()
