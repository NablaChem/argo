# Geometries for the optimizer

Start geometries, as argo input files. The second line of each names its source.

| set | molecules | source | licence |
|---|---|---|---|
| `*.toml` | 39 small and special ones | constructed for argo (linear, planar and eclipsed starts, cages, clusters), or from the tests of [optking](https://github.com/psi-rking/optking) and the data of [geomeTRIC](https://github.com/leeping/geomeTRIC) 1.0.2 | `LICENSE.optking`, `LICENSE.geometric` (both BSD-3-Clause) |
| `baker/` | 30, up to 30 atoms | J. Baker, J. Comput. Chem. 14, 1085 (1993), 10.1002/jcc.540140910; files of [pysisyphus](https://github.com/eljost/pysisyphus) a4ce10dd | `LICENSE.pysisyphus` (GPL-3.0) |
| `birkholz/` | 20 drug-like ones, metal complexes and sugars | A. B. Birkholz, H. B. Schlegel, Theor. Chem. Acc. 135, 84 (2016), 10.1007/s00214-016-1847-3; files of pysisyphus a4ce10dd | `LICENSE.pysisyphus` (GPL-3.0) |
| `geometric/` | 15 large and hard ones | regression tests and challenges of geomeTRIC 1.0.2 | `LICENSE.geometric` (BSD-3-Clause) |

What to know about them:

- The files of `birkholz/` were not compared with the supporting information of the paper, and those of
  `baker/` may not be the original starts. Step counts of papers are a guide, not a like for like
  comparison.
- `birkholz/diisobutyl-phthalate` starts with two oxygen atoms 1.36 Å apart, closer than any that are not
  bonded. Hartree-Fock ends in another molecule, so `make test-geoopt` leaves it out. It leaves out
  `helium` and `argon13` too (Hartree-Fock does not bind noble gases), and `fenestradiene` (hours).

## Recorded numbers

- `limits.jsonl`: geometries needed on the force field of `src/opt/potential.rs`, by case and task (`free`, a
  coordinate of each kind held or driven to a target, all together). `src/opt/limit_tests.rs` compares:
  most of it in `make test`, large molecules in `make test-full`. It writes what it finds to
  `target/geometry/<test>.jsonl`; after an improvement, those files together are the new `limits.jsonl`.
- `hartree_fock.jsonl`: energy and geometries needed with Hartree-Fock (`small` and `baker` STO-3G, `birkholz`
  3-21G). `make test-geoopt` compares (hours; after changes of the optimizer, the SCF restarts or gradients).
  It writes to `target/geoopt/<set>.jsonl`, the same lines with more about the run (only `case`, `energy`,
  `model`, `geometries` and `other_molecule`, bonds that changed, are compared).
  With exact integrals (`spectroscopic`) argo ends at the energies of Baker's paper to all digits, or below
  where it leaves a saddle point; the recorded ones of larger molecules are about 1e-3 hartree lower
  because the planner takes fitted integrals at `chemical` accuracy.

`geometric/trp-cage` has no recorded number: it only has to converge (see `limit_tests.rs`).

The way of an optimization depends on the last digits, so on another processor a floppy molecule may
take some steps more. One case may take a quarter and three geometries more than recorded, a set in sum
a tenth more.
