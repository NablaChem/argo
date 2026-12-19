# QM9-M200: 200 SCF convergence cases, easy and difficult

200 doublet anions of QM9 molecules, each an argo input `dsgdb9nsd_<QM9 index>.inp`:

```
uhf/6-31++g**
-1 2
C ...
```

`make scf` runs all of them (`tests/convergence.rs`) and **fails if any does not converge** to a
solution with the electron counts of the input, or ends above a reference energy (below).

## Where the data came from

The geometries are the 200 `.xyz` files of **QM9-M200** in

> Lechen Dong et al., data set for "Early Detection and Recovery of SCF Convergence Failures in
> Automated Quantum Chemistry Workflows via Time-Series Learning", figshare, 2026,
> <https://doi.org/10.6084/m9.figshare.32227395> (version 6; file `Time-Series-SCF-Convergence-Data.zip`,
> directory `molecule_sets/QM9-M200/`). Check the record for the terms of use before redistributing
> anything beyond these inputs.

QM9-M200 are 200 representative molecules, 100 "easy" and 100 "difficult" to converge, sampled from
the QM9 doublet anions and spread over chemical space by a PCA of Morgan fingerprints (QM9:
Ramakrishnan et al., Sci. Data 1, 140022 (2014), geometries optimized at B3LYP/6-31G(2df,p)). The
paper's own runs (TeraChem and PySCF UHF, core-Hamiltonian guess, DIIS, at most 2000 iterations) did
not converge for many of them.

The setup is the paper's default one (`out_of_domain_inputs/default_SCF.in`): UHF, 6-31++G**,
charge −1, spin multiplicity 2. What differs: argo starts from a superposition of atomic densities,
not the core guess, and uses spherical functions (the basis is `data/basis/6-31++gss.nw`, from the
Basis Set Exchange like the others).

What was changed in the files: the QM9 header lines, Mulliken charges, frequencies, SMILES and InChI
are dropped, the charge line `-1 2` is added, and the coordinates stay as given (Å, ten digits).
`tools/qm9_m200.py` regenerates all of it from the archive (it reads only the files it needs by HTTP
range requests, or a directory of `.xyz` files).

## Reference energies

`reference.txt` has the final energies of the paper's own runs (`case code energy`, Eh) where the run
converged (fewer iterations than its limit of 2000): TeraChem (`iQM9-default.pkl`) and PySCF
(`iQM9-pyscf.pkl`) in the archive's `SCF_data_sets/`. Nothing else from the iteration data is kept. The
QM9 energies in the `.xyz` files are B3LYP energies of the neutral molecules and no reference here.

The test requires argo's energy not to be more than 5·10⁻⁴ Eh above any of them. Argo's default
accuracy fits J and K, which is within 3·10⁻⁴ Eh of the exact energy. A converged run of another code
can be a higher minimum or a saddle point; argo's stability analysis (`src/hf/second_order.rs`) moves off
those, so argo being lower is expected and no failure.

## Running

```
make scf                        # if the SCF changed since BASE (default HEAD); FORCE=1 to run anyway
ARGO_SCF_ONLY=0001 make scf FORCE=1   # cases with that text in the name
```

Each case runs on one core, `ARGO_SCF_JOBS` (default: one per core) of them at a time. The
iterations, wall time, energy and ⟨S²⟩ of every case are written to `target/scf/qm9-m200.jsonl`.
