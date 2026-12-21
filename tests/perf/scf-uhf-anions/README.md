# scf-uhf-anions

The UHF energies of the 100 QM9-M200 doublet anions labelled Easy in the paper's default runs (the 100 Hard ones are the topic `scf-uhf-anions-hard`): the cost of getting a hard SCF to its lowest solution.

Each case `dsgdb9nsd_<QM9 index>-energy/` has an argo input:

```
uhf/6-31++g**
- energy
-1 2
C ...
```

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

A case's `expected.json` holds the lowest final energy of the paper's own runs (Eh) where the run
converged (fewer iterations than its limit of 2000): TeraChem (`iQM9-default.pkl`) and PySCF
(`iQM9-pyscf.pkl`) in the archive's `SCF_data_sets/`. Nothing else from the iteration data is kept. The
QM9 energies in the `.xyz` files are B3LYP energies of the neutral molecules and no reference here.

It is an upper bound (`"check": "not_above"`): argo's energy may not lie above it by more than the
tolerance of the accuracy level (1e-2, 1e-3 and 1e-6 Eh at screening, chemical and spectroscopic accuracy). A converged run of another code
can be a higher minimum or a saddle point; argo's stability analysis (`src/hf/second_order.rs`) moves off
those, so argo being lower is expected and no failure.
