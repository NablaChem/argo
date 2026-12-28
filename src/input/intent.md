# Input: intent

The user says **what** they want to know, about which molecule and with which model. argo decides **how**. The input
is one short TOML file that people and language models can write from memory, and `argo check` says everything that is
wrong with it at once.

This file explains the decisions. The syntax itself is not repeated here: the binary is its only source
(`argo docs`, whose output is `docs/index.md`).

```toml
method = "hf"
basis = "cc-pvdz"

[optimize]
distances = [{ atoms = [0, 1], value = 0.98 }]

[properties]
forces = true

[molecule]
xyz = """
O   0.000000   0.000000   0.117300
H   0.000000   0.757200  -0.469200
H   0.000000  -0.757200  -0.469200
"""
```

## Decisions

- **One format.** TOML in, JSON and NPZ out (see `src/output/intent.md`). TOML has comments and multi-line text, and is
  easy to write by hand. A second way in, such as JSON, would be a second thing to keep right.
- **Intent only.** No thresholds, grids, guesses, algorithms or iteration limits. Limits of the machine (memory, disk,
  cores) belong to the command line, as they are no part of the question.
- **An input answers four questions:** which model (`method`, `basis`, `accuracy`), which molecule (`[molecule]`), at
  which geometry (`[optimize]`, else the one given), and what to compute (`[properties]`). Order does not matter.
- **Kohn-Sham and Hartree-Fock are methods,** and the functional is a question of its own: `method = "ks"` with
  `functional = "pbe"`. A functional alone, or Kohn-Sham without one, is an error, so that nobody gets the energy of a
  method they did not ask for. A shorthand means what it does in PySCF. Any other functional is a table of the names of
  libxc with weights (`{ gga_x_pbe = 0.75, gga_c_pbe = 1.0, hf = 0.25 }`), and nothing is added to it: exchange alone is
  allowed, and argo says that there is no correlation.
- **Every property has a name** that the planner knows. There are no user-defined operators or perturbations.
- **Variants are flavours:** `atomic_charges.hirshfeld = true`. `atomic_charges = true` takes a default that is fixed
  and documented; it depends neither on the molecule nor on the accuracy. In TOML the dot is a nested table.
- **A parameter exists only where the question is incomplete without it,** such as the wavelengths of a dynamic
  polarizability. It is then given in place of `true`. The one exception: `thermochemistry` has customary values for
  temperature and pressure (298.15 K, 1 atm; in a solvent the pressure of 1 mol/L, the standard state of solutions),
  which a table in place of `true` can change; the result names both. The
  symmetry number is found from the geometry and reported, never asked for.
- **No workflows.** No scans, no "first this, then that": whoever writes the inputs can chain them. The one exception:
  with `[optimize]`, the properties are those of the final geometry.
- **Excited states** have a section of their own, which says how, which spins and how many. It does not say which one
  matters: that is for `[optimize]`, where `state = n` is the n-th from the bottom at the start geometry, whatever its
  spin. A state without `[excited_states]`, or beyond its `count`, is an error.
- **What surrounds the molecule** is part of the question, not of the model: `[environment]`. A solvent is named; its
  constants come from a published database, and argo chooses the continuum model.
- **Atoms count from 0,** as in the arrays argo writes. Psi4 and geomeTRIC count from 1, so a copied constraint can hit
  the wrong atom without being invalid; `argo check` therefore shows constraints with elements and present values.
- **Defaults are said aloud.** The charge defaults to 0 and the multiplicity to the lowest one possible, which is wrong
  for O2. `argo check` and the result name everything that was assumed.
- **Units are fixed:** Ångström and degrees.
- **Planned is not unknown.** Names agreed on but not implemented (`nmr.couplings`, `optimize.product`) are reported as not
  available yet, misspelt ones as unknown, with the closest known name.

## Checking

One list of problems, each with line, column and key. `argo run` and `argo estimate` go through the same code.

1. **TOML** (`toml.rs`). The reader is argo's own: small, no dependency, and it goes on after an error, so all of them
   are found.
2. **Fields** (`field.rs`, `values.rs`). Whether a value is valid is part of its type: an `Atom` can only be made from
   the index of an atom that exists. A field states the context it needs, so a section that knows no molecule cannot
   have a field of type `Atom`: that does not compile.
3. **Cross-checks,** where a rule is about several fields. Few: charge and multiplicity against the number of electrons,
   and that the constraints leave atoms to move.
4. **The planner:** is there a plan for this within the limits? Only when 1 to 3 found nothing.

What could not be read is not checked further, so that one mistake is reported once.

## One source of truth

`syntax.rs` declares every section, field, value and property once. The macro `section!` makes from it the struct, the
reader, the message on unknown keys and the documentation. To add a field or a property, add it there.

## Later

- `tddft` and `tddft-tda` in `[excited_states]`, with a functional only (as `tdhf` and `cis` with Hartree-Fock only).
- `target = "transition_state"` and `"reaction_path"` (with `product`) in `[optimize]`.
- Ghost atoms (`@O`) in the geometry; external field and point charges in `[environment]`.
