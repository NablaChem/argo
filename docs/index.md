<!-- made by `argo docs` (`make docs`): do not edit -->

# argo 0.1.0

An input says which model, which molecule and which properties; argo decides how to compute them.

## Commands

```
usage: argo run <input.toml> <result.json> [limits]    compute
       argo check <input.toml> [limits]                everything that is wrong with the input; computes nothing
       argo estimate <input.toml> [limits]             the expected time, memory and disk of the plan
       argo plan [input.toml] [limits]                 the plan as Graphviz text (without input: every algorithm)
       argo docs                                       the manual of this version as Markdown
limits: --max-memory <size>  (default 75% of physical memory; sizes such as 2GB, 512MB)
        --max-disk <size>    scratch space in the current directory (default: free space less 1 GB; 0: none)
        --max-cores <n>      (default: every core)
```

`argo check` prints one line per problem, `file:line:column: field: message`, and exits with status 1 if there is one. `argo run` checks in the same way first.

## Input

A [TOML](https://toml.io) file. The order of the sections does not matter. Atoms count from 0. Lengths are in Å, angles in degrees. Fields that argo does not know are errors.

```toml
method = "hf"
basis = "cc-pvdz"

[optimize]                       # leave out to keep the geometry as given
distances = [{ atoms = [0, 1], value = 0.98 }]

[properties]                     # the energy is always computed
forces = true
orbital_energies = true

[molecule]
xyz = """
O   0.000000   0.000000   0.117300
H   0.000000   0.757200  -0.469200
H   0.000000  -0.757200  -0.469200
"""
```

| Field | Value | Default | Meaning |
|---|---|---|---|
| `method` | `"hf"` or `"rhf"` or `"uhf"` or `"rohf"` or `"ks"` or `"dft"` or `"rks"` or `"uks"` or `"roks"` | required | The model of the electrons. |
| `functional` | the name of a functional such as `"pbe"` or a table of libxc's names with weights | none | The exchange-correlation functional: for the Kohn-Sham methods, which need one, and for no other. A shorthand, which means what it does in PySCF: `"svwn"` (exchange of the uniform electron gas, with the correlation VWN5), `"pbe"` or `"pbe0"`. Or a table of functionals by their names in libxc, each with its weight: `{ gga_x_pbe = 0.75, gga_c_pbe = 1.0, hf = 0.25 }`, where `hf` is exact exchange. So far there are energies, forces, Hessians, optimizations of the geometry, vibrational frequencies with infrared intensities and thermochemistry, in the gas phase and in solvents. |
| `basis` | the name of a basis set or a file ending in .nw | required | The basis set. Append `:cart` for Cartesian functions. Files are found from the input. |
| `accuracy` | `"screening"` or `"chemical"` or `"spectroscopic"` | `"chemical"` | How accurate the results have to be. Every threshold follows from it. |
| `molecule` | a section | required | The molecule. |
| `environment` | a section | none | What surrounds the molecule. |
| `optimize` | a section | none | Moves the atoms first. The properties are then those of the final geometry. |
| `excited_states` | a section | none | Electronically excited states, at the final geometry. In a solvent, whose molecules have no time to move: the orbitals are those of the ground state in the solvent, and to the excitation it answers with its electrons alone, by linear response with the square of its refractive index as dielectric constant. (Triplets of closed shells get no such answer.) |
| `properties` | a table 'name = true' | none | What to compute besides the energy. |

`method`:

- `"hf"`: Hartree-Fock: restricted for closed shells, unrestricted for open ones
- `"rhf"`: restricted Hartree-Fock, open-shell (ROHF) where the multiplicity asks for it
- `"uhf"`: unrestricted Hartree-Fock, also for closed shells
- `"rohf"`: the same as `rhf`
- `"ks"`: Kohn-Sham, with the `functional` given: restricted for closed shells, unrestricted for open ones
- `"dft"`: the same as `ks`
- `"rks"`: restricted Kohn-Sham, open-shell (ROKS) where the multiplicity asks for it
- `"uks"`: unrestricted Kohn-Sham, also for closed shells
- `"roks"`: the same as `rks`

`accuracy`:

- `"screening"`: to rank many candidates quickly by their energies; other properties may be rougher
- `"chemical"`: for reaction and conformer energies
- `"spectroscopic"`: tight, for frequencies and spectra

### `[molecule]`

| Field | Value | Default | Meaning |
|---|---|---|---|
| `xyz` | lines 'symbol x y z' (Å), or a file ending in .xyz | required | The atoms, one per line, or an XYZ file, found from the input. The first two lines of an XYZ file (number of atoms, comment) can be left out here. `2H` in place of `H` is an isotope; without a number it is the most abundant one. |
| `charge` | an integer | `0` | The total charge. |
| `multiplicity` | an integer from 1 | the lowest possible: 1 or 2 | 2S + 1: 1 is a singlet, 2 a doublet, 3 a triplet. |

### `[environment]`

| Field | Value | Default | Meaning |
|---|---|---|---|
| `solvent` | the name of a solvent such as `"water"` or a table with its parameters | none | The solvent, by one of the names below. It is a continuum around the molecule, as in the SMD model: the charge it is polarized to, and what it costs to make room in it, count in every energy and its derivatives. All properties are available. The solvent answers with its static dielectric constant to nuclei, electrons, moving atoms, uniform fields and states that are optimized, and with the square of its refractive index to light and vertical excitations. A solvent argo does not know, such as a mixture, is given by its parameters in place of the name. |

### `[environment.solvent]`

| Field | Value | Default | Meaning |
|---|---|---|---|
| `name` | a text | `"custom"` | What results call it. Not the name of a solvent argo knows. |
| `epsilon` | a number from 1 | required | The static dielectric constant. |
| `refractive_index` | a number from 1 | required | The refractive index. Its square is the dielectric constant for light and vertical excitations. |
| `acidity` | a number from 0 | required | Acidity in hydrogen bonds, Abraham's Σα₂: 0 for a solvent that donates none. |
| `basicity` | a number from 0 | required | Basicity in hydrogen bonds, Abraham's Σβ₂: 0 for a solvent that accepts none. |
| `surface_tension` | a number from 0 | required | The surface tension of the liquid in cal/(mol·Å²): 1.4393 times that in mN/m. |
| `aromaticity` | a number from 0 to 1 | `0` | The share of aromatic carbon among the atoms other than hydrogen. |
| `halogenicity` | a number from 0 to 1 | `0` | The share of F, Cl and Br among the atoms other than hydrogen. |

### `[optimize]`

| Field | Value | Default | Meaning |
|---|---|---|---|
| `target` | `"minimum"` | `"minimum"` | What to look for. |
| `state` | an integer from 1 | the ground state | The excited state to optimize: its number at the start geometry, from 1 for the lowest, singlets and triplets counted together. `[excited_states]` says how it is computed, with a `count` of at least this number. From there the optimization follows the kind of excitation, so the number may be another one at the end. `[properties]` are still those of the ground state, at the final geometry. In a solvent, that is in equilibrium with the state on the way (linear response with the static dielectric constant, in energies and gradients alike); the states listed at the end are vertical ones again. |
| `convergence` | `"loose"` or `"tight"` or `"verytight"` | `"tight"` | How well the geometry has to be converged. |
| `fixed_atoms` | a list, each the index of an atom, from 0 | `[]` | Atoms that stay where they are. |
| `positions` | a list, each a table with atom, axis, value | `[]` | Positions of atoms along an axis. |
| `distances` | a list, each a table with atoms, value | `[]` | Distances between two atoms. |
| `angles` | a list, each a table with atoms, value | `[]` | Angles i-j-k at atom j. |
| `dihedrals` | a list, each a table with atoms, value | `[]` | Torsion angles i-j-k-l about the bond j-k. |

`target`:

- `"minimum"`: the nearest minimum of the energy
- `"transition_state"`: the nearest saddle point of first order (not available yet)
- `"reaction_path"`: the path of least energy to a product (not available yet)

`convergence`:

- `"loose"`: for screening
- `"tight"`: the usual choice
- `"verytight"`: before a Hessian

### `[[optimize.positions]]`

| Field | Value | Default | Meaning |
|---|---|---|---|
| `atom` | the index of an atom, from 0 | required | The atom. |
| `axis` | `"x"` or `"y"` or `"z"` | required | The axis. |
| `value` | a number (Å) | the present one | Where to move it. |

### `[[optimize.distances]]`

| Field | Value | Default | Meaning |
|---|---|---|---|
| `atoms` | a list of 2 atoms, from 0 | required | The two atoms. |
| `value` | a positive number (Å) | the present one | The distance to go to. |

### `[[optimize.angles]]`

| Field | Value | Default | Meaning |
|---|---|---|---|
| `atoms` | a list of 3 atoms, from 0 | required | The three atoms. |
| `value` | 0 to 180 (degrees) | the present one | The angle to go to. |

### `[[optimize.dihedrals]]`

| Field | Value | Default | Meaning |
|---|---|---|---|
| `atoms` | a list of 4 atoms, from 0 | required | The four atoms. |
| `value` | a number (degrees) | the present one | The torsion angle to go to. |

### `[excited_states]`

| Field | Value | Default | Meaning |
|---|---|---|---|
| `method` | `"tdhf"` or `"cis"` | required | How they are computed. |
| `count` | an integer from 1 | required | How many: of each spin, where singlets and triplets are apart. States of the same energy as the last one come in addition. |
| `spin` | `"singlet"` or `"triplet"` or `"both"` | `"singlet"` | Which spins, for closed shells with restricted orbitals. (States of unrestricted ones have no definite spin.) |

`method`:

- `"tdhf"`: time-dependent Hartree-Fock (the random-phase approximation)
- `"cis"`: configuration interaction of single excitations: TD-HF in the Tamm-Dancoff approximation
- `"tddft"`: time-dependent density functional theory (not available yet)
- `"tddft-tda"`: the same in the Tamm-Dancoff approximation (not available yet)

`spin`:

- `"singlet"`: singlets
- `"triplet"`: triplets
- `"both"`: singlets and triplets

### `[properties]`

Each is requested with `name = true`. Where there are several flavours, `name = true` takes the default one, and `name.flavour = true` a certain one.

| Property | Meaning | |
|---|---|---|
| `energy` | Total energy and its parts. Always computed, asked for or not. |  |
| `forces` | Forces on the atoms. |  |
| `hessian` | Second derivatives of the energy with respect to the positions. |  |
| `orbital_energies` | Energies of all orbitals. |  |
| `solvation_free_energy` | Free energy of solvation, by a second calculation in the gas phase; needs `environment.solvent`. |  |
| `dipole` | Dipole moment about the centre of the nuclear charge (matters for ions). |  |
| `quadrupole` | Second moments of the charge about its nuclear centre, with their trace. |  |
| `polarizability.static` | Polarizability at frequency zero. In a solvent: of the dipole of the molecule in a field that acts on the molecule alone, with the solvent fully relaxed at its static dielectric constant and without a correction for the field in the cavity. | default |
| `polarizability.dynamic` | Polarizability at given wavelengths. | not available yet |
| `hyperpolarizability` | First hyperpolarizability at frequency zero, in a solvent as `polarizability.static`. |  |
| `ir_frequencies` | Harmonic vibrational frequencies and normal modes. |  |
| `ir_spectrum.harmonic` | Vibrational frequencies and infrared intensities. | default |
| `ir_spectrum.anharmonic` | The same with anharmonic corrections. | not available yet |
| `raman_spectrum` | Raman activities and depolarization ratios of the harmonic frequencies, in a solvent from polarizabilities as those of `polarizability.static`. |  |
| `thermochemistry` | Zero-point energy, enthalpy, entropy and free energy of the ideal gas. |  |
| `nmr.shieldings` | NMR shieldings of all nuclei, and the signals they give: shifts and intensities. | default |
| `nmr.couplings` | Spin-spin couplings of all nuclei. | not available yet |
| `atomic_charges.hirshfeld` | Hirshfeld charges. | default |
| `atomic_charges.mulliken` | Mulliken charges. |  |
| `bond_orders.mayer` | Mayer bond orders. | default |
| `bond_orders.wiberg` | Wiberg bond orders, over symmetrically orthogonalized functions. |  |
| `electrostatic_potential` | Electrostatic potential at given points (a table, see below). |  |
| `electric_field_gradients` | Electric field gradients at all nuclei, without their trace. |  |
| `optical_rotation` | Optical rotation and electronic circular dichroism of TD-HF over the visible, or at given wavelengths. In a solvent: of the molecule in equilibrium with it, while only the solvent's electrons follow the light (the square of its refractive index as dielectric constant). |  |
| `magnetizability` | Magnetizability. | not available yet |

`thermochemistry` can take a table in place of `true`:

### `[properties.thermochemistry]`

| Field | Value | Default | Meaning |
|---|---|---|---|
| `temperature` | a positive number | `298.15` | The temperature (K). |
| `pressure` | a positive number | 1; in a solvent that of 1 mol/L, c R T (24.47 at 298.15 K) | The pressure (atm). |

`electrostatic_potential` needs a table in place of `true`:

### `[properties.electrostatic_potential]`

| Field | Value | Default | Meaning |
|---|---|---|---|
| `points` | a list of [x, y, z] (Å), or a file with a line 'x y z' (Å) for each | required | The points. |

`optical_rotation` can take a table in place of `true`:

### `[properties.optical_rotation]`

| Field | Value | Default | Meaning |
|---|---|---|---|
| `wavelengths_nm` | a list, each a positive number | none | The wavelengths (nm), in place of a range. |
| `range_nm` | [from, to, step], positive numbers (nm) | the visible, [380, 780, 10], and the sodium D line, 589.3 | The first and last wavelength and the step between them (nm). |
| `broadening_ev` | a positive number | `0.1` | The width of the lines of the excitations (eV): half of that at half their height. It keeps the rotation finite where the molecule absorbs. |

`nmr.shieldings` can take a table in place of `true`:

### `[properties.nmr.shieldings]`

| Field | Value | Default | Meaning |
|---|---|---|---|
| `reference_ppm` | a table of numbers (ppm) by element, { H = 32.1 } | those argo has for the basis set | Shieldings (ppm) of the nuclei of reference compounds, such as H and C of tetramethylsilane, from a calculation with the same method and basis. Elements without one get no shifts, only shieldings. Those argo has are for geometries from HF/def2-TZVP in the gas phase: without a solvent for each compound in vacuum; with any solvent for tetramethylsilane (H, C, Si) and trichlorofluoromethane (F) in chloroform, water (O) and phosphoric acid (P) in water, and nitromethane (N) in itself. |
| `temperature` | a positive number | `298.15` | Temperature (K) of the unpaired electrons of open shells, whose spins the field aligns. |

### Not available yet

| Field | Meaning |
|---|---|
| `optimize.product` | the end of a reaction path |

### Basis sets

`sto-3g`, `3-21g`, `6-31g`, `6-31g*`, `6-31g**`, `6-31+g*`, `6-31++g**`, `dz`, `cc-pvdz`, `cc-pvdz-dk`, `cc-pvtz`, `cc-pvqz`, `aug-cc-pvdz`, `def2-svp`, `def2-tzvp`, `def2-tzvpp`, `def2-universal-jkfit`.

A file (`.nw`) has a line `Element L` per shell, such as `O S`, each followed by lines `exponent coefficient`.

### Solvents

Those of the Minnesota Solvent Descriptor Database. Case, spaces and hyphens do not matter. Others are given by their parameters, `[environment.solvent]`.

`water` (or `h2o`), `e-1,2-dichloroethene`, `z-1,2-dichloroethene`, `cis-1,2-dimethylcyclohexane`, `e-2-pentene`, `acetic acid`, `acetone`, `acetonitrile` (or `acn`, `mecn`), `acetophenone`, `alpha-chlorotoluene`, `aniline`, `anisole`, `benzaldehyde`, `benzene`, `benzonitrile`, `benzyl alcohol`, `1-bromo-2-methylpropane`, `bromobenzene`, `bromoethane`, `bromoform`, `1-bromooctane`, `1-bromopentane`, `1-bromopropane`, `2-bromopropane`, `butanal`, `butanoic acid`, `1-butanol`, `2-butanol`, `butanone`, `butanonitrile`, `butyl ethanoate` (or `butyl acetate`), `butylamine`, `n-butylbenzene`, `sec-butylbenzene`, `tert-butylbenzene`, `carbon disulfide`, `carbon tetrachloride` (or `ccl4`), `chlorobenzene`, `2-chlorobutane`, `chloroform` (or `chcl3`, `trichloromethane`), `1-chlorohexane`, `1-chloropentane`, `1-chloropropane`, `o-chlorotoluene`, `m-cresol`, `o-cresol`, `cyclohexane`, `cyclohexanone`, `cyclopentane`, `cyclopentanol`, `cyclopentanone`, `cis-decalin`, `decalin`, `trans-decalin`, `n-decane` (or `decane`), `1-decanol`, `1,2-dibromoethane`, `dibromomethane`, `dibutylether`, `o-dichlorobenzene`, `1,2-dichloroethane` (or `dce`), `dichloromethane` (or `dcm`, `methylene chloride`), `diethyl ether` (or `ether`, `et2o`), `diethyl sulfide`, `diethylamine`, `diiodomethane`, `diisopropyl ether`, `dimethyl disulfide`, `2,4-dimethylpentane`, `2,4-dimethylpyridine`, `2,6-dimethylpyridine`, `dimethylsulfoxide` (or `dmso`), `1,4-dioxane` (or `dioxane`), `diphenylether`, `dipropylamine`, `n-dodecane` (or `dodecane`), `1,2-ethanediol` (or `ethylene glycol`), `ethanethiol`, `ethanol` (or `etoh`), `ethyl ethanoate` (or `ethyl acetate`), `ethyl methanoate`, `ethyl phenyl ether`, `ethylbenzene`, `fluorobenzene`, `1-fluorooctane`, `formamide`, `formic acid`, `n-heptane` (or `heptane`), `1-heptanol`, `2-heptanone`, `4-heptanone`, `n-hexadecane` (or `hexadecane`), `n-hexane` (or `hexane`), `hexanoic acid`, `1-hexanol`, `2-hexanone`, `1-hexene`, `1-hexyne`, `iodobenzene`, `1-iodobutane`, `iodoethane`, `1-iodohexadecane`, `iodomethane`, `1-iodopentane`, `1-iodopropane`, `isopropylbenzene`, `p-isopropyltoluene`, `mesitylene`, `methanol` (or `meoh`), `2-methoxyethanol`, `methyl benzoate`, `methyl butanoate`, `methyl ethanoate` (or `methyl acetate`), `methyl methanoate`, `methyl propanoate`, `2-methyl-1-propanol`, `4-methyl-2-pentanone`, `2-methyl-2-propanol` (or `tert-butanol`), `n-methylaniline`, `methylcyclohexane`, `n-methylformamide`, `2-methylpentane`, `2-methylpyridine`, `3-methylpyridine`, `4-methylpyridine`, `n,n-dimethylacetamide` (or `dma`), `n,n-dimethylformamide` (or `dmf`), `nitrobenzene`, `nitroethane`, `nitromethane`, `1-nitropropane`, `2-nitropropane`, `o-nitrotoluene`, `n-nonane` (or `nonane`), `1-nonanol`, `5-nonanone`, `n-octane` (or `octane`), `1-octanol`, `2-octanone`, `n-pentadecane` (or `pentadecane`), `pentanal`, `n-pentane` (or `pentane`), `pentanoic acid`, `1-pentanol`, `2-pentanone`, `3-pentanone`, `1-pentene`, `pentyl ethanoate`, `pentylamine`, `perfluorobenzene` (or `hexafluorobenzene`), `propanal`, `propanoic acid`, `1-propanol`, `2-propanol` (or `isopropanol`), `propanonitrile`, `2-propen-1-ol`, `propyl ethanoate`, `propylamine`, `pyridine`, `sulfolane` (or `tetrahydrothiophene-s,s-dioxide`), `tetrachloroethene`, `tetrahydrofuran` (or `thf`), `tetralin`, `thiophene`, `thiophenol`, `toluene`, `tributylphosphate`, `1,1,1-trichloroethane`, `1,1,2-trichloroethane`, `trichloroethene`, `triethylamine`, `2,2,2-trifluoroethanol`, `1,2,4-trimethylbenzene`, `2,2,4-trimethylpentane` (or `isooctane`), `n-undecane` (or `undecane`), `m-xylene`, `o-xylene`, `p-xylene`, `xylene`.

## Result

`argo run water.toml water.json` writes

- `water.json`: the summary, whose fields are below;
- `water.npz`: the arrays, for `numpy.load`, and `events.jsonl`, the log of what argo decided on the way, one JSON object per line with `time_s`, `event` and `message`;
- `water.xyz`: with `[optimize]`, every geometry on the way.

All are written at the start, after every step of an optimization, and at the end.

```sh
jq .status water.json
jq .properties.energy.value water.json
python -c 'import numpy; print(numpy.load("water.npz")["forces"])'
unzip -p water.npz events.jsonl | jq .message
```

### Summary

`[]` is any item of a list, `*` the name of an array. Fields that do not apply are missing.

| Field | Unit | Meaning |
|---|---|---|
| `status` |  | `running`, `converged` or `failed`. Look here first. |
| `errors[]` |  | why it failed; empty if it did not |
| `warnings[]` |  | what may be wrong with the result |
| `recommendations[]` |  | what to do better next time |
| `version` |  | version of argo |
| `wall_s` | s | time taken so far |
| `input.method` |  | as asked for |
| `input.functional` |  | as asked for: a shorthand, or a table of weights; with Kohn-Sham methods |
| `input.functional_components.*` |  | what it means: the weight of each functional by its name in libxc |
| `input.exact_exchange` |  | share of exact exchange in it |
| `input.libxc` |  | release of libxc whose definitions these are |
| `input.basis` |  | as asked for |
| `input.accuracy` |  | as asked for, or the default |
| `input.solvent` |  | its name; missing without one |
| `input.solvent_parameters.epsilon` |  | its static dielectric constant |
| `input.solvent_parameters.refractive_index` |  | of the solvent |
| `input.solvent_parameters.acidity` |  | in hydrogen bonds, Abraham's Σα₂ |
| `input.solvent_parameters.basicity` |  | in hydrogen bonds, Abraham's Σβ₂ |
| `input.solvent_parameters.surface_tension` | cal/(mol·Å²) | of the liquid |
| `input.solvent_parameters.aromaticity` |  | share of aromatic carbon among its atoms other than hydrogen |
| `input.solvent_parameters.halogenicity` |  | share of F, Cl and Br among them |
| `input.charge` |  | total charge |
| `input.multiplicity` |  | 2S + 1 |
| `input.assumed[]` |  | fields that were not given and whose default is a guess |
| `limits.memory_bytes` | byte | memory argo plans with |
| `limits.disk_bytes` | byte | disk space argo plans with |
| `limits.cores` |  | threads |
| `system.atoms` |  | number of atoms |
| `system.electrons` |  | number of electrons |
| `system.basis_functions` |  | size of the basis set |
| `scf.reference` |  | `rhf`, `uhf` or `rohf`, or `rks`, `uks` or `roks`: what was solved |
| `scf.energy_model` |  | `exact` integrals, `fitted` or `seminumerical` ones (J fitted, K on a grid), or `exact_seminumerical` (J exact) |
| `scf.iterations` |  | iterations of the last SCF |
| `scf.alpha_electrons` |  | electrons of the majority spin |
| `scf.beta_electrons` |  | electrons of the other spin |
| `scf.s_squared` |  | expectation value of S²; for open shells |
| `properties.energy.value` | hartree | total energy |
| `properties.energy.unit` |  | unit of the numbers here |
| `properties.energy.one_electron` | hartree | kinetic energy and attraction to the nuclei |
| `properties.energy.two_electron` | hartree | Coulomb and exact exchange energy |
| `properties.energy.exchange_correlation` | hartree | energy of the functional, without exact exchange |
| `properties.energy.nuclear_repulsion` | hartree | repulsion of the nuclei |
| `properties.energy.solvent_electrostatic` | hartree | of the polarized solvent with nuclei and electrons, what its polarization costs included; in a solvent |
| `properties.energy.solvent_cds` | hartree | of the cavity, dispersion and changes of the solvent's structure; in a solvent. All these parts add up to the value |
| `properties.solvation_free_energy.value` | hartree | energy in the solvent less that in the gas phase, at the same geometry; from 1 mol/L of gas to 1 mol/L of solution |
| `properties.solvation_free_energy.unit` |  | unit of the numbers here |
| `properties.solvation_free_energy.electrostatic` | hartree | its part from the polarization of solvent and molecule |
| `properties.solvation_free_energy.cds` | hartree | its part from cavity, dispersion and structure of the solvent |
| `properties.solvation_free_energy.gas_phase_energy` | hartree | total energy in the gas phase |
| `properties.forces.array` |  | name of the array |
| `properties.forces.unit` |  | unit of the numbers here |
| `properties.forces.largest` | hartree/bohr | largest component of all forces |
| `properties.hessian.array` |  | name of the array |
| `properties.hessian.unit` |  | unit of the array |
| `properties.orbital_energies.array` |  | name of the array; with `_beta` added for the β orbitals of UHF |
| `properties.orbital_energies.unit` |  | unit of the numbers here |
| `properties.orbital_energies.highest_occupied` | hartree | of either spin |
| `properties.orbital_energies.lowest_unoccupied` | hartree | of either spin; `null` if all are occupied |
| `properties.dipole.value[]` | e·bohr | x, y, z; from negative to positive charge |
| `properties.dipole.unit` |  | unit of the value |
| `properties.dipole.origin[]` | Å | what it refers to: the centre of the nuclear charge |
| `properties.quadrupole.value[][]` | e·bohr² | Σ q r r of all charges, with its trace; rows and columns x, y, z |
| `properties.quadrupole.unit` |  | unit of the value |
| `properties.quadrupole.origin[]` | Å | what it refers to: the centre of the nuclear charge |
| `properties.atomic_charges.hirshfeld.array` |  | name of the array |
| `properties.atomic_charges.hirshfeld.unit` |  | unit of the array |
| `properties.electrostatic_potential.array` |  | name of the array |
| `properties.electrostatic_potential.unit` |  | unit of the array |
| `properties.electric_field_gradients.array` |  | name of the array |
| `properties.electric_field_gradients.unit` |  | unit of the array |
| `properties.atomic_charges.mulliken.array` |  | name of the array |
| `properties.atomic_charges.mulliken.unit` |  | unit of the array |
| `properties.bond_orders.mayer.array` |  | name of the array |
| `properties.bond_orders.wiberg.array` |  | name of the array |
| `properties.ir_spectrum.harmonic.array` |  | name of the array |
| `properties.ir_spectrum.harmonic.unit` |  | unit of the array |
| `properties.ir_frequencies.array` |  | name of the array |
| `properties.ir_frequencies.unit` |  | unit of the array |
| `properties.ir_frequencies.imaginary` |  | how many are imaginary: 0 at a minimum, 1 at a transition state |
| `properties.ir_frequencies.lowest` | cm⁻¹ | the lowest one, negative if imaginary; `null` for an atom |
| `properties.thermochemistry.temperature` | K | as asked for, or the default |
| `properties.thermochemistry.pressure` | atm | as asked for, or the default: 1, in a solvent that of 1 mol/L |
| `properties.thermochemistry.symmetry_number` |  | rotations that leave the molecule as it is (atoms within 0.02 bohr), from geometry and isotopes |
| `properties.thermochemistry.unit` |  | unit of the energies |
| `properties.thermochemistry.zero_point_energy` | hartree | of the vibrations |
| `properties.thermochemistry.internal_energy` | hartree | this and the next energies include that of the electrons |
| `properties.thermochemistry.enthalpy` | hartree | internal energy + k T |
| `properties.thermochemistry.free_energy` | hartree | Gibbs energy, enthalpy − T · entropy |
| `properties.thermochemistry.entropy` | hartree/K | of translation, rotation, vibrations and the spin |
| `properties.thermochemistry.heat_capacity` | hartree/K | at constant volume |
| `properties.polarizability.static.value[][]` |  | ∂μ/∂F, rows and columns x, y, z |
| `properties.polarizability.static.isotropic` |  | a third of its trace |
| `properties.polarizability.static.unit` |  | unit of these |
| `properties.hyperpolarizability.value[][][]` |  | ∂²μ/∂F∂F of a static field, each index x, y, z: the dipole's first |
| `properties.hyperpolarizability.unit` |  | unit of it |
| `properties.raman_spectrum.array` |  | name of the array |
| `properties.raman_spectrum.unit` |  | unit of the array |
| `properties.optical_rotation.array` |  | name of the array; circular dichroism and tensors are in others |
| `properties.optical_rotation.unit` |  | unit of the array |
| `properties.optical_rotation.sodium_d` | deg/(dm·g/mL) | that at the sodium D line, or `null` |
| `properties.optical_rotation.broadening_ev` | eV | half the width of the lines at half their height |
| `properties.optical_rotation.origin[]` | Å | centre of the nuclear charge, which the tensors depend on |
| `properties.nmr.shieldings.array` |  | name of the array; the tensors are in another |
| `properties.nmr.shieldings.unit` |  | unit of the shieldings and shifts |
| `properties.nmr.shieldings.signals[].element` |  | of the nuclei |
| `properties.nmr.shieldings.signals[].atoms[]` |  | atoms, from 0, whose signals coincide: of equal shieldings, or in a methyl group, which turns fast |
| `properties.nmr.shieldings.signals[].intensity` |  | how many nuclei they are: relative area of the signal among those of the element; couplings split it further |
| `properties.nmr.shieldings.signals[].shielding` | ppm | isotropic, their average |
| `properties.nmr.shieldings.signals[].shift` | ppm | from the reference of the element, or `null` without one |
| `properties.nmr.shieldings.signals[].reference` |  | compound the shift is counted from, calculated in the same basis set; `given` in the input; or `null` |
| `properties.nmr.shieldings.signals[].reference_medium` |  | what that compound is in, whatever solvent this calculation is in: `vacuum`, or for calculations in a solvent the name of the reference's own; `null` for a reference given |
| `properties.nmr.shieldings.temperature` | K | of the unpaired electrons; for open shells |
| `excited_states.method` |  | as asked for |
| `excited_states.energy_unit` |  | unit of the energies |
| `excited_states.rotatory_strength_unit` |  | unit of the rotatory strengths |
| `excited_states.triplets_without_energy` |  | TD-HF triplets left out: the restricted ground state is unstable towards unrestricted orbitals |
| `excited_states.states[].number` |  | from the bottom, singlets and triplets together; the lowest is 1 |
| `excited_states.states[].spin` |  | `singlet` or `triplet`; for closed shells of restricted orbitals |
| `excited_states.states[].s_squared` |  | expectation value of S²; for unrestricted orbitals |
| `excited_states.states[].energy` | hartree | excitation energy, from the ground state at the same geometry |
| `excited_states.states[].energy_ev` | eV | the same |
| `excited_states.states[].wavelength_nm` | nm | of light of this energy |
| `excited_states.states[].oscillator_strength_length` |  | in the length gauge; 0 for triplets |
| `excited_states.states[].oscillator_strength_velocity` |  | in the velocity gauge: close to it in a good basis |
| `excited_states.states[].rotatory_strength_length` | 10⁻⁴⁰ erg·esu·cm/G | for ECD, in the length gauge, about the centre of the nuclear charge, which it depends on |
| `excited_states.states[].rotatory_strength_velocity` | 10⁻⁴⁰ erg·esu·cm/G | the same in the velocity gauge, which depends on no centre |
| `excited_states.states[].excitations[].from` |  | occupied orbital, from 0; those of at least 5 % |
| `excited_states.states[].excitations[].to` |  | empty orbital, from 0 |
| `excited_states.states[].excitations[].electron` |  | `alpha` or `beta`; for unrestricted orbitals |
| `excited_states.states[].excitations[].weight` |  | share of the state; all shares add up to 1 |
| `optimization.target` |  | as asked for |
| `optimization.state` |  | the excited state optimized: its number at the start; `null` for the ground state |
| `optimization.final_state` |  | its number at the end, where states may have crossed; `null` if it is not clearly one of `excited_states` |
| `optimization.state_overlap` |  | overlap of that state with the one followed; 1 is the same |
| `optimization.excitation_energy` | hartree | of the state optimized above the ground state, at the final geometry. In a solvent it is that in equilibrium, which `optimization.energy` includes, and lower than the vertical one of the same state in `excited_states` |
| `optimization.convergence` |  | as asked for, or the default |
| `optimization.geometries` |  | geometries computed so far, without those of the check |
| `optimization.energy` | hartree | energy of the last geometry, of the state optimized; at the end that of the best one |
| `optimization.largest_gradient` | hartree/bohr | largest component there |
| `optimization.geometries_of_check` |  | geometries computed to tell a minimum from a saddle point |
| `optimization.stationary_point` |  | `minimum`, or what else it ended at; `null` if it was not checked |
| `optimization.lowest_curvature` | hartree/bohr² | lowest curvature found by the check, or `null` |
| `optimization.saddle_points_left` |  | saddle points it came to and left |
| `optimization.scf_iterations` |  | SCF iterations of all geometries |
| `optimization.coordinates` |  | the coordinates it ended in: `internal` or `cartesian` |
| `optimization.broken_bonds[][]` |  | pairs of atoms bonded only at the start |
| `optimization.formed_bonds[][]` |  | pairs of atoms bonded only at the end |
| `optimization.constraints[].coordinate` |  | `distance`, `angle`, `dihedral`, `x`, `y` or `z` |
| `optimization.constraints[].atoms[]` |  | its atoms, from 0 |
| `optimization.constraints[].value` | Å or degree | value at the end |
| `optimization.constraints[].force` | hartree per bohr or radian | slope of the energy along it |
| `array_file` |  | name of the file with the arrays |
| `arrays.*.shape[]` |  | its dimensions |
| `arrays.*.unit` |  | its unit |
| `arrays.*.about` |  | what it is |

### Arrays

| Array | Dimensions | Unit | Meaning |
|---|---|---|---|
| `papers` | papers |  | DOIs of the papers whose algorithms and basis sets the calculation used so far; to cite |
| `forces` | atoms, 3 | hartree/bohr | forces on the atoms |
| `hessian` | 3 atoms, 3 atoms | hartree/bohr² | second derivatives; x, y, z of atom 0, then of atom 1, … |
| `orbital_energies` | orbitals | hartree | energies of the orbitals, ascending; those of α electrons for UHF |
| `orbital_energies_beta` | orbitals | hartree | energies of the orbitals of β electrons; for UHF |
| `mulliken_charges` | atoms | e | Mulliken charges |
| `mayer_bond_orders` | atoms, atoms |  | Mayer bond orders; 0 on the diagonal |
| `wiberg_bond_orders` | atoms, atoms |  | Wiberg bond orders; 0 on the diagonal |
| `ir_frequencies` | modes | cm⁻¹ | harmonic frequencies, ascending; imaginary ones as negative numbers |
| `hirshfeld_charges` | atoms | e | Hirshfeld charges |
| `electrostatic_potential` | points | hartree/e | electrostatic potential at the points asked for, in their order |
| `electric_field_gradients` | atoms, 3, 3 | hartree/(e·bohr²) | second derivatives of the electrostatic potential at the nuclei, each without its own part and the trace |
| `ir_intensities` | modes | km/mol | integrated infrared absorption of each of `ir_frequencies` |
| `raman_activities` | modes | Å⁴/dalton | Raman activity of each of `ir_frequencies`, 45 a′² + 7 γ′² of the static polarizability |
| `depolarization_ratios` | modes |  | 3 γ′² / (45 a′² + 4 γ′²), for linearly polarized light |
| `normal_modes` | modes, atoms, 3 |  | displacements of the atoms in each mode, x, y, z; each normalized to 1 |
| `reduced_masses` | modes | dalton | of the normal modes |
| `transition_dipoles_length` | states, 3 | e·bohr | ⟨0|r|n⟩ of the excited states; their sign is arbitrary, but the same in the three arrays |
| `transition_dipoles_velocity` | states, 3 | 1/bohr | ⟨0|∇|n⟩ |
| `transition_dipoles_magnetic` | states, 3 |  | ⟨0|r × ∇|n⟩ about the centre of the nuclear charge |
| `wavelengths` | wavelengths | nm | of the light of the next four arrays |
| `optical_rotations` | wavelengths | deg/(dm·g/mL) | specific rotation of an isotropic sample: of the molecule in its solvent if there is one, else of the molecule alone; without a factor for the field of light in a medium, such as Lorentz's |
| `circular_dichroism` | wavelengths | L/(mol·cm) | electronic circular dichroism Δε = ε_L − ε_R |
| `optical_rotation_beta` | wavelengths, 2 | atomic units | β, a third of the trace of the tensor, real and imaginary part; both arrays above are proportional to it |
| `optical_rotation_tensors` | wavelengths, 2, 3, 3 | atomic units | G, real and imaginary part: rows electric, columns magnetic field; about the centre of the nuclear charge, which its elements depend on, unlike its trace |
| `nmr_shieldings` | atoms | ppm | isotropic NMR shieldings: a third of the trace of the tensors |
| `nmr_shielding_tensors` | atoms, 3, 3 | ppm | rows: direction of the field; columns: of the nuclear moment |
| `nmr_spin_shielding_tensors` | atoms, 3, 3 | ppm | the part of the unpaired electrons in them; for open shells |
| `atomic_numbers` | atoms |  | the elements, with [optimize] |
| `positions` | atoms, 3 | Å | the last geometry, with [optimize]; at the end the best one |
| `trajectory_positions` | geometries, atoms, 3 | Å | every geometry on the way, with [optimize] |
| `trajectory_energies` | geometries | hartree | their energies |
| `trajectory_forces` | geometries, atoms, 3 | hartree/bohr | their forces |
