# Input: intent

One plain text file, readable and writable by people and LLMs.

```
hf/cc-pvdz spectroscopic
- energy
- ir_spectrum.harmonic
0 1
O   0.000000   0.000000   0.117300
H   0.000000   0.757200  -0.469200
H   0.000000  -0.757200  -0.469200
```

## Rules

1. **First line: `method/basis accuracy`.** The overall physical model and the global accuracy
   level. Accuracy is `spectroscopic`, `chemical` or `screening`; it may be left out and then is
   `chemical`. Functions are spherical; a basis name ending in `:cart` (`6-31g*:cart`) asks for
   Cartesian ones (6d, 10f, …), in the fitting basis too, as other codes use them for some basis
   sets (Psi4: Pople sets, 3-21G).
   The basis may also be a file ending in `.nw` (`hf/basis.nw`), found relative to the input file
   and written like argo's own basis sets in `data/basis/` (lines `Element L`, each followed by
   lines `exponent coefficient…`); `:cart` applies to it too.
2. **Properties: one per line, starting with `- ` (dash, space).** A property is a name such as
   `energy` or `ir_spectrum`, optionally followed by `.flavor` to fix the treatment
   (`ir_spectrum.harmonic`, `ir_spectrum.anharmonic`). Without a flavor the code chooses. The
   energy is always computed, so `- energy` may be left out; no property may appear twice.
   **`- geometry`** optimizes the geometry first; the properties are those of the minimum. Its flavors
   `loose`, `tight` (default) and `verytight` say how well it converges, apart from the accuracy of the
   energies (`verytight` is recommended with `- hessian`).
   **`- fix <what> <atoms> [= value]`** lines constrain it: `distance i j`, `angle i j k`,
   `dihedral i j k l`, or the position `x i`, `y i`, `z i`, `xyz i`. Atoms count from 1 in the order of
   the input, values are in Ångström and degrees. Without a value the coordinate keeps the one it has
   (and `xyz` takes none), with one it is driven there: `- fix dihedral 1 2 3 4 = 60`.
3. **Geometry: every remaining line.** The first is `charge multiplicity`. Each further line is `symbol x y z` in Ångström.
4. **Order is fixed:** first line, properties, geometry.
5. **Free form:** blank lines are ignored, `#` starts a comment, keywords and element symbols are
   case-insensitive.
6. **Errors name the line** and say what was expected.

Because property lines need the space after the dash, a negative charge (`-1 1`) is never mistaken
for a property, and `-energy` is reported as a missing space.

## Open

- **Isotopes** (needed for IR spectra of deuterated molecules) and **ghost atoms** (counterpoise
  corrections) need a per-atom notation.
- **Steering** (force/forbid, replay a plan) has no syntax yet. Resources are not part of the
  input: they describe the machine, not the calculation, and are command-line limits
  (`--max-memory`, `--max-disk`, `--max-cores`; later also the allocation of a batch system such
  as Slurm).
- **Several geometries** (reaction energies, scans) are not covered.
