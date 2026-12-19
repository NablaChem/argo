# Tests

- `cli.rs`: the command line (`argo run <input> <result.json>`, `argo plan [input]`, `argo estimate <input>`).
- `speed.rs`, `speed/`: speed against a baseline build; run with `make speed` (see below).
- `<module>/<case>/`: reference values from other codes for the tests of `src/<module>`.

## Reference cases

Each case directory holds text files only:

| file | what |
|---|---|
| `argo.inp` | the case: method, basis, properties and geometry, as an argo input file |
| `run_pyscf.py`, `run_psi4.py` | self-contained inputs computing the module's properties |
| `pyscf.out`, `psi4.out` | their output: `# <code> <version>`, then `<property> <value>` lines |

Modules `integrals` and `hf` (restricted energies) are compared with PySCF and Psi4; module `scf`
with PySCF only. An `scf` case names its method (`hf`, `rhf`, `uhf`, `rohf`; the case name ends in
the reference argo solves for, `-rhf`, `-uhf` or `-rohf`) and its properties (`- forces`,
`- hessian`); PySCF computes them with exact integrals and again with density fitting (suffix
`_df`), gradients as `gradient_<x>` and Hessians as `hessian_<x>_<y>` (x = 3·atom + direction).
Hessians are five-point differences of PySCF's analytic gradients (PySCF has no ROHF Hessian, its
UHF Hessian is off by 1e-6 for HO₂, and its RHF Hessian by 4e-4 for C₂; each `run_pyscf.py` says
so). C₂ has no Hessian case: a soft orbital mode (1.3e-3) couples to its stretch, which moves the
stretch force constant by 1e-5 between SCF residuals of 1e-8 and 1e-9, and the differences by as
much between steps. Every PySCF solution is checked for internal instabilities, which
are followed to a minimum as argo does: a saddle point (triplet O₂ ROHF from PySCF's default
guess, stretched N₂ RHF) is no reference.

`python tools/references.py [module[/case] ...]` writes the inputs from `argo.inp` and runs them
(needs PySCF and Psi4). The inputs embed argo's own basis sets from `data/basis/` (the fitting
basis too), so every code computes with identical functions. To add a case, create its directory
with an `argo.inp` and run the script.

At test time `src/reference.rs` reads all outputs of a module, the module's tests compare argo with
every code, and the comparison is written to `target/references/<module>.jsonl`: one line per case
and property, with the value from argo and from each code side by side. Tolerances per property
are in `reference::tolerance`. Tests also check that the reference codes agree with each other and
that case directories contain nothing but these small text files.

## Speed

`make speed` runs `speed.rs`, a separate category that `cargo test` (and `make test`) leaves out. It
builds a baseline argo from a git revision (`BASE`, default `HEAD`; kept in `target/speed/` per
commit) and times it against the working tree on each input in `speed/`, alternating the two on the
same machine. A case fails if the working tree is more than 5 % slower (`ARGO_SPEED_TOLERANCE`, a
fraction) plus 2 ms, or if the two disagree on the energy. Run it on a quiet machine. The cases
cover each regime the planner picks today, from stored exact integrals for water to fitted J/K for
benzene and decane; add a case by adding its input and a line in `speed.rs`.
