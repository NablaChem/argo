# argo

> [!WARNING]
> This is alpha software and a proof of concept. Developers only write specs, code is all AI.

Argo is an opinionated quantum chemistry package which implements a variety of
algorithms and dynamically chooses the fastest one given the problem and the capabilities of the
machine at hand. This means that, based on the currently available disk, cores and memory,
different algorithms would be chosen for different systems and basis sets. This is facilitated not
only by implementing different algorithms along the Pareto front, but also by having a clear time
and resource estimate for each and every algorithm, such that the selection can be done
efficiently. This code is typically substantially faster than comparable open source
implementations.

## Water Hessian

```
$ make build        # binary lands in target/release/argo
$ cat water.toml
method = "hf"
basis = "cc-pvdz"

[properties]
forces = true
hessian = true

[molecule]
xyz = """
O   0.000000   0.000000   0.117300
H   0.000000   0.757200  -0.469200
H   0.000000  -0.757200  -0.469200
"""
```

Everything an input can say and every result is in [docs/index.md](docs/index.md), which your program prints
for its own version with `argo docs`. `argo check water.toml` lists everything
that is wrong with an input at once, with line and column.

Ask what it will cost, before anything runs:

```
$ target/release/argo estimate water.toml
estimate: 13 ms, memory 673 kB, on 10 cores
  Overlap        ints.overlap.os      5 µs      ×10
  Hcore          ints.hcore.os        8 µs      ×10
  Eri            ints.eri.s8.hgp      271 µs    ×10
  Orthogonalizer hf.orth.canonical    28 µs     ×10
  Density        hf.guess.core        41 µs     ×10
  Scf            hf.scf               458 µs    ×1
    Jk           hf.jk.s8             12 µs     ×4 18 times
  Gradient       hf.grad.exact        2 ms      ×10
  Hessian        hf.hess.exact        11 ms     ×10
```

Then run it:

```
$ time target/release/argo run water.toml water.json
plan (13 ms estimated on 10 cores)
  Overlap        ints.overlap.os      5 µs      ×10
  Hcore          ints.hcore.os        8 µs      ×10
  Eri            ints.eri.s8.hgp      271 µs    ×10
  Orthogonalizer hf.orth.canonical    28 µs     ×10
  Density        hf.guess.core        41 µs     ×10
  Scf            hf.scf               458 µs    ×1
    Jk           hf.jk.s8             12 µs     ×4 18 times
  Gradient       hf.grad.exact        2 ms      ×10
  Hessian        hf.hess.exact        11 ms     ×10
  ints.overlap.os          0.000 s
  ints.hcore.os            0.000 s
  ints.eri.s8.hgp          0.001 s
  hf.orth.canonical        0.000 s
  hf.guess.core            0.000 s
  it   1  E=-68.873846964940  dE=-6.89e1  err=1.63e0  0.00 s
  it   2  E=-69.949998664383  dE=-1.08e0  err=1.24e0  0.00 s
  it   3  E=-75.736739519291  dE=-5.79e0  err=5.02e-1  0.00 s
  it   4  E=-76.001650994369  dE=-2.65e-1  err=1.38e-1  0.00 s
  it   5  E=-76.026487000436  dE=-2.48e-2  err=1.23e-2  0.00 s
  it   6  E=-76.026730071188  dE=-2.43e-4  err=7.27e-3  0.00 s
  it   7  E=-76.026770364608  dE=-4.03e-5  err=8.65e-4  0.00 s
  it   8  E=-76.026771963817  dE=-1.60e-6  err=2.42e-4  0.00 s
  it   9  E=-76.026772052613  dE=-8.88e-8  err=1.69e-5  0.00 s
  it  10  E=-76.026772053347  dE=-7.34e-10  err=5.49e-6  0.00 s
  it  11  E=-76.026772053392  dE=-4.50e-11  err=3.81e-7  0.00 s
  hf.scf                   0.002 s
  hf.grad.exact            0.009 s
  one-electron derivatives 0.01 s
  derivative integrals 0.01 s
  MO integrals 0.00 s
  response 0.00 s
  hf.hess.exact            0.017 s
target/release/argo run water.toml water.json  0.16s user 0.03s system 61% cpu 0.311 total
```

`water.json` is the summary: status, energy, warnings. The larger things, here forces and Hessian, are arrays in
`water.npz`, together with a log of what argo decided on the way (`events.jsonl`):

```
$ jq .properties.energy.value water.json
$ python -c 'import numpy; print(numpy.load("water.npz")["hessian"])'
$ python -c 'import numpy; print(*numpy.load("water.npz")["papers"], sep="\n")'   # DOIs to cite
```

The energy, −76.026772053392 Eh, is PySCF's
(−76.026772053393) to 12 digits.

## Geometries

`[optimize]` first moves the atoms to the minimum nearest to the given geometry; the properties are those there.
Coordinates can be held, or driven to a value (atoms count from 0, Ångström and degrees):

```toml
method = "hf"
basis = "cc-pvdz"

[optimize]
dihedrals = [{ atoms = [0, 1, 2, 3], value = 60 }]
distances = [{ atoms = [1, 2] }]

[molecule]
xyz = """
H   0.900000   0.800000   0.500000
O   0.000000   0.700000   0.000000
O   0.000000  -0.700000   0.000000
H  -0.900000  -0.800000   0.500000
"""
```

`convergence = "loose"`, `"tight"` (the default) and `"verytight"` say how well the geometry converges; take the last one before
second derivatives. The result files are updated after every step. The minimum and all geometries on the way land in the `.npz`, the
latter also in an `.xyz` for viewers.
Argo checks that it is a minimum and leaves saddle points. The method and its sources:
[src/opt/intent.md](src/opt/intent.md).

With `[excited_states]`, `state = 2` optimizes the second excited state instead, counted from the lowest at the start geometry. Argo
follows its kind of excitation when states cross, and says which number it has at the end.

## Solvents

`environment.solvent = "water"` puts the molecule into a solvent, by the model SMD (Marenich, Cramer, Truhlar 2009). 179
solvents are known by their names (`argo docs`). The energy then has two more parts, which are reported apart: that of the
polarized continuum around the molecule (IEF-PCM), and one for the surface the molecule shows to the solvent (cavity,
dispersion and changes of the solvent's structure; CDS). Everything argo calculates is available in a solvent, on every route.

```toml
[environment]
solvent = "acetonitrile"

[properties]
solvation_free_energy = true   # a second calculation, in the gas phase
```

Other solvents, such as mixtures, are given by their parameters in SMD in place of the name:

```toml
[environment]
solvent = { name = "my mixture", epsilon = 35.7, refractive_index = 1.344, acidity = 0.07, basicity = 0.32, surface_tension = 41.3 }
```

`surface_tension` is in cal/(mol·Å²), as in the SMD papers. `aromaticity` and `halogenicity` are 0 unless given. Water has
coefficients of its own in SMD, which only `"water"` uses: the same numbers in a table give another energy.

The polarization answers with one of two dielectric constants: the static one where the solvent has the time to turn its
molecules, the square of its refractive index where only its electrons can follow.

| what | the solvent answers to | dielectric constant |
|---|---|---|
| energy, orbitals, density, and what is made of it: moments, charges, bond orders, potentials, field gradients | nuclei and electrons | static |
| forces, optimization, vibrations, infrared intensities | their changes with the moving nuclei | static |
| (hyper)polarizabilities, Raman activities | the changed density in a uniform field | static |
| excited states at a given geometry | the density of the transition | optical |
| optimization of an excited state | the same, and the relaxing orbitals | static |
| optical rotation, circular dichroism | the changed density in the field of light | optical |
| NMR shieldings | nothing more: a magnetic field does not change the charge density | |

**Free energies.** `solvation_free_energy` is the energy in the solvent less that in the gas phase, at the same geometry, from
1 mol/L of gas to 1 mol/L of solution. `thermochemistry` takes energy and frequencies in the solvent; its pressure is by
default that of 1 mol/L, the standard state of solutions (24.47 atm at 298.15 K). `pressure = 1` gives that of the gas.
What is made of the energy and its derivatives knows nothing else of the solvent.

**Fields.** Polarizabilities, hyperpolarizabilities and Raman activities are the derivatives of the energy in the solvent with
respect to a uniform field that acts on the molecule alone. The field that a cavity in the solvent would have instead of the
one outside is not corrected for, in infrared intensities neither.

Excited states in a solvent are vertical ones: its molecules have no time to move. The orbitals and their energies are those
of the ground state in equilibrium with the solvent, and only the solvent's own electrons follow the excitation: they answer
to the density of the transition with the square of the refractive index as dielectric constant (linear response). That
lowers strong transitions; triplets of closed shells get no such answer. What the change of the molecule's own charges in the
excited state does to the solvent, as state-specific models have it, is not in the energies. As the slow part of the solvent
stays as it is, a radical whose hole can turn among orbitals of the same energy gets a low state for that: OH in water at
0.19 eV.

Optimizing an excited state is another matter: the solvent has all the time it needs. Excitation energy, response of the
orbitals and gradient then all have the static dielectric constant, still by linear response, so they belong to one energy
surface, on which the solvent follows the state all the way. After the optimization the states at the final geometry are
vertical ones again, so the state optimized has two energies: the lower one in equilibrium, `optimization.excitation_energy`,
and the vertical one of the state `optimization.final_state` in `excited_states`. That one is found by its overlap, and two
more states than needed are computed to find it. What the solvent does with the changed charges of the state itself is not in
either of them: states that move much charge are described less well.

**Known limits.**

- A continuum has no hydrogen bonds and no solvent molecules of its own.
- The surface is made of points, 110, 302 or 590 per atom by accuracy. That leaves up to 0.2 kcal/mol in the energies of ions (0.8 of doubly charged ones) at
  `screening`, less for neutral molecules, and moves bends by a few cm⁻¹, up to 20 cm⁻¹ in the cation of water. So compare
  energies of the same accuracy only. The points turn with the molecule, and no result depends on how it stands in space. The
  grids for exchange, which some routes use for large molecules, do not turn, with or without a solvent: harmonic frequencies
  change by up to 0.7 cm⁻¹ with the orientation at `chemical` and by up to 5 cm⁻¹ at `screening` (five small molecules,
  def2-SVP).
- CDS takes the areas from such points, too, not from the exact formulas of the original program: a difference of about 0.02 kcal/mol.
- Energies, forces, vibrations, polarizabilities and excitation energies are compared with PySCF. For Raman
  activities, optical rotation, NMR shieldings and gradients of excited states in SMD there is no other program to compare
  with: they are only checked against differences of argo's own energies and responses, and among its routes.
- For radicals with a hole in one of two orbitals of the same energy, such as OH and CH, the SCF does not always converge in a
  solvent ([issue 54](https://github.com/NablaChem/argo/issues/54)). Argo then ends with an error, not with a wrong result.

## Optical rotation and circular dichroism

`optical_rotation = true` under `[properties]` gives both over the visible, for Hartree-Fock over London orbitals: they do not
depend on where the molecule is. Wavelengths and the width of the absorption lines can be chosen:

```toml
[properties]
optical_rotation = { range_nm = [200, 400, 2], broadening_ev = 0.15 }   # or wavelengths_nm = [589.3, 365]
```

All wavelengths come from one calculation; more of them cost little. Use a basis set with diffuse functions, such as
`aug-cc-pvdz`.

In a solvent (`environment.solvent`) the molecule is in equilibrium with it, and only the solvent's own electrons follow
the light, as for vertical excitations. Without one the values are those of the molecule alone. Neither contains a factor for
the field of light in a solution, such as Lorentz's (n² + 2)/3, which some tables of measured and calculated values do.

## NMR shifts

`nmr.shieldings = true` under `[properties]` gives the shielding tensors of all nuclei, for Hartree-Fock (RHF, UHF and
ROHF) over London orbitals: they do not depend on where the molecule is. Shifts are differences from a reference compound,
calculated in the same basis set. For its own basis sets argo has those of tetramethylsilane (H, C, Si), nitromethane (N),
water (O), trichlorofluoromethane (F) and phosphoric acid (P), each as a single molecule in vacuum, at its geometry from
HF/def2-TZVP (`data/nmr-references.txt`). For other elements and basis sets it reports the shielding alone, unless you give a reference:

```toml
[properties]
nmr.shieldings = { reference_ppm = { H = 32.0, C = 195.0 } }   # numbers of your own calculation
```

The summary lists the signals: which atoms they come from, their shielding and shift, and their intensity, which is the
number of nuclei. The three H of a methyl group count as one signal. Couplings, which split signals further, are not
available yet.

In a solvent (`environment.solvent`) the solvent acts through the orbitals: a magnetic field does not change the charge
density, so the solvent does not answer to it. Shifts are then counted from reference compounds in solvents of their own,
the same whatever solvent the molecule is in: tetramethylsilane and trichlorofluoromethane in chloroform, water and
phosphoric acid in water, nitromethane in itself, at the same geometries (`data/nmr-references-in-solvents.txt`). The
summary names compound and medium of every signal. Compare shifts in a solvent with those of the gas phase by their
shieldings, as the references differ. A continuum has no hydrogen bonds, which move the signals of O, N and acidic H
in water further.

Unpaired electrons shift signals by hundreds of ppm and more, depending on the `temperature` (298.15 K by default). That
part is included, and also written on its own. It needs the spin density at the nuclei, for which Hartree-Fock is rough:
UHF tends to exaggerate it, and ROHF lacks spin polarization, so the two differ for open shells. For closed shells RHF, UHF
and ROHF give the same shifts.

## The plan

`target/release/argo plan water.toml` prints every algorithm argo considered, with its estimated
time and memory, and the chosen path in bold (Graphviz text; `| dot -Tsvg`):

![argo plan for water](docs/plan-water.svg)

## Limits

Argo has very few adjustable settings. All the decisions live in the
code and react to the system at hand. What you can give is what argo cannot know: the resources it may use. `run`, `check`, `plan`
and `estimate` all take them:

| option | default |
|---|---|
| `--max-cores <n>` | every core |
| `--max-memory <size>` | 75 % of physical memory |
| `--max-disk <size>` | free space in the current directory less 1 GB; `0` for none |

There is no time limit: within the limits, argo always picks the fastest plan. Squeeze the memory
and it picks other algorithms (aspirin, HF/cc-pVDZ Hessian, 10 cores):

```
$ target/release/argo estimate aspirin.toml
estimate: 11.6 s, memory 2.8 GB, on 10 cores
  Eri            ints.eri.df          323 ms    ×10
  Hessian        hf.hess.df           10.9 s    ×10
$ target/release/argo estimate aspirin.toml --max-memory 1GB
estimate: 35.0 s, memory 859 MB, disk 641 MB, on 10 cores
  Eri            ints.eri.df          323 ms    ×10
  Hessian        hf.hess.df.cphf      34.2 s    ×10
$ target/release/argo estimate aspirin.toml --max-memory 300MB
estimate: 70.8 s, memory 253 MB, on 10 cores
  Eri            ints.eri.direct      0 µs      ×10
  Hessian        hf.hess.exact.cphf   61.9 s    ×10
```

(Lines trimmed: only the steps that change are shown.)

## Something bigger

HF Hessians of aspirin (21 atoms) and ibuprofen (33 atoms), wall time in seconds on an Apple M4
(10 cores, 24 GB):

|                | aspirin<br>cc-pVDZ, 1 core | aspirin<br>cc-pVDZ, 10 cores | ibuprofen<br>cc-pVDZ, 10 cores | aspirin<br>cc-pVTZ, 10 cores |
|----------------|------:|------:|------:|------:|
| argo estimate  |    57 |    12 |    33 |    58 |
| argo actual    |    46 |    11 |    31 |    56 |
| ORCA 6         |   370 |   114 |   180 |   367 |
| PySCF          |   616 |   164 |   628 | >1200 |
| Psi4           | >1200 | >1200 |     – |     – |

Runs that exceed 20 minutes are stopped, and a code that hits the cap does not get the bigger jobs.

The Hessians match PySCF's to within 1e-6 Eh/bohr² (aspirin) and 4e-8 Eh/bohr² (water, exact
integrals).

All codes compute the analytic HF Hessian in C1 with density fitting, converged to argo's default
(`chemical`) accuracy. argo, PySCF and Psi4 fit with the same auxiliary basis
(def2-universal-JKFIT). ORCA has no analytic Hessian with RI-JK, so it runs RIJCOSX, which is a
different and stronger approximation: exchange is evaluated on a numerical grid. For water/cc-pVDZ,
its energy is 1.0e-4 Eh away from the exact one, compared with 3e-5 Eh for RI-JK.

No fitting at all? Ask for `spectroscopic` and argo switches to exact integrals. Same aspirin,
cc-pVDZ, 10 cores, each code with its default algorithms and its own parallel mode:

| code                                  | seconds |
|---------------------------------------|--------:|
| argo estimate                         |      40 |
| argo actual                           |      29 |
| PySCF (OpenMP)                        |     244 |
| NWChem 7.3 (10 MPI ranks)             |     270 |
| Dalton (10 MPI ranks)                 |     417 |
| OpenMolcas (OpenMP)                   |     426 |
| CFOUR (OpenMP)                        |     731 |
| ORCA 6 (10 MPI ranks)                 |    1075 |
| Psi4 (OpenMP)                         |   >1200 |
| MRCC (OpenMP, numerical Hessian)      |   >1200 |

cc-pVTZ did not fit into 20 minutes for anyone, argo included.
