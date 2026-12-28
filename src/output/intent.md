# Output: intent

Two files that a program, a language model or a person can read without knowing argo: a short JSON file that says
whether all is well and what the key numbers are, and a NumPy archive with everything that is large.

```
argo run water.toml water.json
  water.json   summary: status, warnings, key numbers, list of the arrays
  water.npz    the arrays, and the log of events
  water.xyz    with [optimize]: the geometries on the way, for viewers
```

The names of all fields and arrays are in `argo docs`. The code cannot write a name that is not documented there.

## Decisions

- **The summary fits into a context window.** What grows with the molecule is an array and goes to the archive, whatever
  its size in the case at hand, so that a program finds it in the same place for every molecule: forces, Hessian,
  orbital energies, positions. Energies and small tensors stay in the summary.
- **Every property has the same shape:** `.properties.<name>` has a `unit` and either a `value` or the name of its
  `array`. `jq .properties.energy.value water.json` works for every calculation.
- **Only what was requested is written,** and the energy. No densities, no wave functions, no restart file. Orbital
  energies are a property like any other.
- **NPZ, not HDF5.** An uncompressed zip of `.npy` files can be written in a few lines without a library or a C
  compiler, and read by `numpy.load`, one array at a time.
- **The files are always whole.** Both are written under another name and then renamed, the archive first, so that the
  summary never names an array that is not there. They are written at the start (`status` is `running`), after every
  step of an optimization, and at the end. A killed run leaves its last step.
- **`status` is the first thing to look at:** `running`, `converged` or `failed`. A run that stops, even by a bug,
  writes `failed` and the `errors`.
- **What a functional means** is written out: its parts by the names of libxc with their weights, the share of exact
  exchange, and the release of libxc whose definitions these are. Names alone have meant different things in different
  codes and versions.
- **Events:** what argo decided on the way and why (plans, energy model, a changed solver, another starting point) and
  all warnings, with times. They are text of varying shape, so the archive holds them as `events.jsonl`, one JSON object
  per line: `unzip -p water.npz events.jsonl | jq`. The summary repeats only warnings and recommendations.
- **Papers:** the array `papers` holds the DOIs of the papers whose algorithms and basis sets the run used, also those
  of a step that was given up: its failure decided what came next. Code marks a paper where its idea runs
  (`src/papers.rs`), so the list is that of the run, not of the plan. Basis sets cite by element.
- **Units are atomic,** except positions, distances and angles, which are those of the input (Ångström, degrees). Every
  number that has a unit has it next to it or in the documentation. Atoms count from 0.
