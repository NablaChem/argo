# Tests

- `make test`: the fast tests, in seconds, on a build that is quick to make (profile `quick`).
- `make test-full`: all tests, on the release build; about two hours, most of them for the memory of every route. Before a push that touches the numerics.
- `make test-perf`: whether argo got slower than another commit (see below).
- `make test-geoopt`: geometry optimizations of whole sets of molecules, in hours; goes on where it was stopped.

A test of more than about 5 s is marked `#[cfg_attr(not(feature = "slow-tests"), ignore = "slow")]`, which
leaves it to `make test-full`; a slow case of `external/` is named in `SLOW` in `external.rs`. Tests with a
plain `#[ignore]` are measurements, run by hand only.

- `cli.rs`: the command line, and the files `argo run` writes: everything the manual documents and nothing else. Its manual is `docs/index.md`; after a change of the input or output run `make docs`.
- `memory.rs`: the peak memory of every SCF, gradient and Hessian route, on 1 and 8 cores, against what the planner was told.
- `perf.rs`, `perf/`: end-to-end performance cases; run with `make perf` (see below).
- `geoopt.rs`: Hartree-Fock geometry optimizations: a few small ones against optking (`make test-full`), and whole sets of molecules (`make test-geoopt`, hours: run it after changes of the optimizer, the SCF restarts or the gradients).
- `geometry/`: the start geometries, their sources and the numbers recorded for them (see its `README.md`); also used by the tests of `src/opt`.
- `solvated.rs`: everything argo calculates, for a small molecule in water, from the input file to the result files: every property on its own, and with every reference at every accuracy; optimizations and excited states. The properties come from the program's own list, so a new one is tested here without further work, and fails if it does not know the solvent.
- `external.rs`, `external/<source>/<case>/`: Hartree-Fock (RHF, UHF, ROHF) numbers copied literally from the test suites of Psi4 and PySCF (`argo.toml`, `expected.json`; each source directory has its `LICENSE` and a `README.md` naming the origin). Run by `make test`, four slow ones by `make test-full`. Only converged, exact-integral references are kept (see `missing.md` for what was left out and why).
- `<module>/<case>/`: reference values from other codes for the tests of `src/<module>`.

## Reference cases

Each case directory holds text files only:

| file | what |
|---|---|
| `argo.toml` | the case: method, basis, properties and geometry, as an argo input file |
| `run_pyscf.py`, `run_psi4.py` | self-contained inputs computing the module's properties |
| `pyscf.out`, `psi4.out` | their output: `# <code> <version>`, then `<property> <value>` lines |

Module `prop` holds properties made of a solution, against both codes. PySCF's responses are finite differences in
electric fields and over displaced atoms, for every reference; Psi4 adds analytic ones where it has them.

Module `solvent` holds the parts of the solvent's energy for the density of the gas phase, from PySCF's SMD: each of its
terms on 302 points per atom for the static and the optical dielectric constant, and that of cavity, dispersion and
structure (CDS) on 590. Then the energy of the SCF in the solvent (590 points) with its gradient and properties.

Module `exc_solvent` holds excited states in solvents, from PySCF's SMD and its linear response: with the optical dielectric
constant, exact (590 points) and fitted (302 points, suffix `_df`), and with the static one (suffix `_static`).

Module `xc` has no cases: `xc/pyscf.out` holds the values of the functionals in PySCF's libxc at single points, by
`xc/run_pyscf.py`.

Module `ks` holds energies of functionals (`method` and `functional` of the case) and their gradients from PySCF on a grid
without an error of its own, some of them in a solvent (then the gradient is that in the solvent). Cases with
`hessian = true` have second derivatives of the energy and first derivatives of the dipole, too: five-point differences of
PySCF's gradients with the grid's own response, which PySCF's analytic Hessian leaves out. How close argo has to
come depends on its accuracy level (`reference::functional_tolerance`, `functional_gradient_tolerance`,
`functional_hessian_tolerances`). The
cases named `minimum` are ends of argo's optimizations, where PySCF's gradient has to vanish. The solution is a minimum, by second-order steps where DIIS finds none: the lowest
one of some open shells has an empty level below an occupied one, which DIIS cannot reach.

Modules `integrals` and `hf` (restricted energies) are compared with PySCF and Psi4; module `scf`
with PySCF only. An `scf` case names its method (`hf`, `rhf`, `uhf`, `rohf`; the case name ends in
the reference argo solves for, `-rhf`, `-uhf` or `-rohf`) and its properties (`forces`,
`hessian`); PySCF computes them with exact integrals and again with density fitting (suffix
`_df`), gradients as `gradient_<x>` and Hessians as `hessian_<x>_<y>` (x = 3·atom + direction).
Hessians are five-point differences of PySCF's analytic gradients (PySCF has no ROHF Hessian, its
UHF Hessian is off by 1e-6 for HO₂, and its RHF Hessian by 4e-4 for C₂; each `run_pyscf.py` says
so). C₂ has no Hessian case: a soft orbital mode (1.3e-3) couples to its stretch, which moves the
stretch force constant by 1e-5 between SCF residuals of 1e-8 and 1e-9, and the differences by as
much between steps. Every PySCF solution is checked for internal instabilities, which
are followed to a minimum as argo does: a saddle point (triplet O₂ ROHF from PySCF's default
guess, stretched N₂ RHF) is no reference.

`python tools/references.py [module[/case] ...]` writes the inputs from `argo.toml` and runs them
(needs PySCF and Psi4). The inputs embed argo's own basis sets from `data/basis/` (the fitting
basis too), so every code computes with identical functions. To add a case, create its directory
with an `argo.toml` and run the script.

At test time `src/reference.rs` reads all outputs of a module, the module's tests compare argo with
every code, and the comparison is written to `target/references/<module>.jsonl`: one line per case
and property, with the value from argo and from each code side by side. Tolerances per property
are in `reference::tolerance`. Tests also check that the reference codes agree with each other and
that case directories contain nothing but these small text files.

## Performance regressions

`make test-perf` builds another commit (`BASE=<commit>`; by default `HEAD` if there are uncommitted
changes, else the commit before) and runs it and this code in turn on this machine: a selection of cases
(`REGRESSION` in `perf.rs`), chemical accuracy, 1 and 8 cores. The fastest of three runs counts, of up to
ten if this code looks slower. It fails if a run takes 10 % plus 20 ms longer, or fails. It neither reads
nor writes `timings.jsonl`. The filters below select other cases.

## Performance

`make perf` runs `perf.rs`, a separate category that `cargo test` leaves out. It is no bug hunt but an
indicator: how fast argo computes each property for each kind of system, compared with other codes
and with itself as committed. Cases are grouped in topics, `perf/<topic>/` (a `README.md` says what
the topic measures), and each case belongs to one topic:

| file | what |
|---|---|
| `argo.toml` | the case: method, basis, exactly **one** property, geometry; **no accuracy level** |
| `expected.json` | `{"property", "value", "source"}`: the value (a Hessian as the full 3N×3N matrix), independent of any timing; optional `"check": "not_above"` (an upper bound) and `"tolerance": {level: value}` |
| `timings.jsonl` | one line per timed run: `{"code", "version", "accuracy", "cores", "wall_s"}`, other codes and argo alike |

Every case runs at each accuracy level (screening, chemical, spectroscopic) on 1, 8 and 64 cores (no
more than the machine has: the line records the cores used, `requested_cores` the asked-for ones),
with 4 GB of memory per core up to `MEMORY` (default 32GB, which may swap here). A run argo
estimates (`argo estimate`) to take longer than `MAX_MIN` minutes (default 15) is skipped; a run is timed once (best of three below 2 s). `python tools/perf_reference.py` writes missing
`expected.json` files from PySCF (exact integrals, argo's basis sets).

argo's line also holds its own estimate (`estimated_s`, and `worst_step`, the plan step furthest
off), the deviation from the expected value and whether it is within the level's tolerance
(`correct`). A run from a working tree whose `src/`, `data/` or Cargo files differ from git is
`temporary` and replaces the previous temporary line; commit the `timings.jsonl` files after a run
of committed code to make it the new baseline.

The report (`make perf-report` prints it from the files alone) shows every topic on its own:

- the **median speed-up** over each other code (its time / argo's, over the runs both did at the
  same accuracy and cores; a code's latest line counts), and how often argo is **rank 1**;
- the **worst case**: the run with the lowest speed-up against any code;
- **estimate / actual**: the median ratio over runs of 1 s or more, and the worst one;
- runs **slower than git** (10 % plus 20 ms over argo's last committed line), **wrong**, or **failed**:
  any of these makes `make perf` fail.

Filters (comma lists) narrow a run for a quick look: `TOPIC=acenes,peptides ACCURACY=chemical
CORES=1,8 ONLY=gly4`.
