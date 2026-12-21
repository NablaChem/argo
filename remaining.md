# Remaining external-case failures

Every external case now names `spectroscopic` (exact integrals), as its reference is an exact-integral number. At
that level all cases pass except the five below (argo − reference).

| case | deviation | tolerance |
|---|---|---|
| pyscf h4-chain-sto-3g-diffuse-s-rhf | +4.9e-4 | 5e-8 |
| psi4 soscf-ref-o2-triplet-rohf-cc-pvdz-pk | −3.0e-5 | 1e-6 |
| pyscf beh-cc-pvdz-uhf | −1.4e-5 | 5e-11 |
| pyscf benzene-cc-pvtz-rhf | +2.6e-7 | 1e-8 |
| pyscf cu3-cc-pvdz-rohf | no result after 1800 s | 1e-8 |

- **h4-chain**: the same deviation at `chemical`. A different treatment of the near-linear dependency (PySCF
  `remove_overlap_zero_eigenvalue`).
- **O₂ triplet ROHF, BeH UHF**: argo is lower than the reference. Possibly the test's number is a saddle point, as for
  the cases resolved in `missing.md` §3; not checked yet.
- **benzene cc-pVTZ**: exact integrals reduce the deviation from 1.3e-4 (`chemical`) to 2.6e-7, still above the
  tolerance. Cause unknown.
- **cu3**: `argo estimate` gives 493 s (86 SCF iterations, 15.5 GB, 10 cores); the run had not finished after
  1800 s. At `chemical` it finishes in 166 s, 5.4e-4 off. Iteration count not yet looked at.

Of the 40 cases also run at `chemical`, 27 pass there too; all stay at `spectroscopic`.
