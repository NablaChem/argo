# Remaining external-case failures

Every external case now names `spectroscopic` (exact integrals), as its reference is an exact-integral number. At
that level all cases pass except the one below (the other four of issue #3 are
resolved, see `missing.md` §2) (argo − reference).

| case | deviation | tolerance |
|---|---|---|
| pyscf cu3-cc-pvdz-rohf | no result after 1800 s | 1e-8 |

- **cu3**: `argo estimate` gives 493 s (86 SCF iterations, 15.5 GB, 10 cores); the run had not finished after
  1800 s. At `chemical` it finishes in 166 s, 5.4e-4 off. Iteration count not yet looked at.

Of the 40 cases also run at `chemical`, 27 pass there too; all stay at `spectroscopic`.
