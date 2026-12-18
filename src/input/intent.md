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
   `chemical`.
2. **Properties: one per line, starting with `- ` (dash, space).** A property is a name such as
   `energy` or `ir_spectrum`, optionally followed by `.flavor` to fix the treatment
   (`ir_spectrum.harmonic`, `ir_spectrum.anharmonic`). Without a flavor the code chooses. The
   energy is always computed, so `- energy` may be left out; no property may appear twice.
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
- **Steering and resources** (force/forbid, replay a plan, memory and cores) have no syntax yet.
  For now a plan uses three quarters of physical memory and every core the operating system gives
  the process, or `ARGO_CORES` of them (later: the allocation of a batch system such as Slurm).
- **Several geometries** (reaction energies, scans) are not covered.
