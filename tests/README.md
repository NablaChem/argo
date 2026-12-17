# Tests

- `cli.rs`: the command line (`argo <input> <result.json>`, `argo --dry-run [input]`).
- `<module>/<case>/`: reference values from other codes for the tests of `src/<module>`.

## Reference cases

Each case directory holds text files only:

| file | what |
|---|---|
| `argo.inp` | the case: basis and geometry, as an argo input file |
| `run_pyscf.py`, `run_psi4.py` | self-contained inputs computing the module's properties |
| `pyscf.out`, `psi4.out` | their output: `# <code> <version>`, then `<property> <value>` lines |

`python tools/references.py [module[/case] ...]` writes the inputs from `argo.inp` and runs them
(needs PySCF and Psi4). The inputs embed argo's own basis set from `data/basis/`, so every code
computes with identical functions. To add a case, create its directory with an `argo.inp` and run
the script.

At test time `src/reference.rs` reads all outputs of a module, the module's tests compare argo with
every code, and the comparison is written to `target/references/<module>.jsonl`: one line per case
and property, with the value from argo, PySCF and Psi4 side by side. Tolerances per property are in
`reference::tolerance`. Tests also check that the reference codes agree with each other and that
case directories contain nothing but these small text files.
