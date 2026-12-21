# Psi4 Hartree-Fock reference cases

Origin: https://github.com/psi4/psi4, commit `cded02e0ad1357b3139dc0abd2902ce83dccc5d8` (abbreviated `cded02e` in
`expected.json`). The files taken are the `tests/<name>/input.dat` of the tests listed below (the reference numbers
are in the inputs themselves; `output.ref` was not used for any case). Psi4 is licensed under the LGPL-3.0, see `LICENSE`.

Scope: Psi4 tests whose reference numbers are total energies of RHF, UHF or ROHF calculations (and, where the test
checks them, the nuclear repulsion energy and the SCF iteration count). No post-HF, DFT, SAPT, CUHF, gradient, Hessian
or property references. One case per distinct (molecule, basis, reference, energy) of a test input.

**Values are copied literally** from the Psi4 test inputs (never recomputed). Molecule geometries are converted by script
(Psi4 itself used as a geometry parser) from Psi4's z-matrices, variables, bohr units and fragments to Cartesian
Angstrom; Psi4 reorients to the inertial frame, which does not change energies.

## Layout and conventions

`<case>/argo.inp` has the format of `src/input/intent.md`: first line `<rhf|uhf|rohf>/<basis lowercase>`, then
`charge multiplicity` and `Symbol x y z` (Angstrom). Ghost atoms (Psi4 `@Ne`) are written with an `@` prefix before the
symbol; this is not yet part of the input language. Dummy atoms of z-matrices are removed. Where the basis is not a
library basis the first line has `custom` (user-defined basis, given verbatim as Psi4 basis block in `basis.gbs`) or
`mixed` (different bases on different atoms, described in `notes`).

`<case>/expected.json` has one JSON object per line and per reference value:
`property` (`energy`, `nuclear_repulsion_energy`, `iterations`), `value`, `tolerance` (absolute, Eh = 10^-decimals of the
Psi4 `compare_values`; omitted for iterations, where `value` is the largest iteration count Psi4 accepts and argo must
not exceed it), `source`, `psi4_commit`, `options` (Psi4 options that influence the answer; only options the test set,
`scf_type` is `df` when Psi4's default applies and nothing else is set), `cartesian` (true if Psi4 used Cartesian
functions, from `puream` of the test or the header of the `.gbs` file; null for mixed bases) and `notes` (ghost atoms,
ECP, external charges, frozen/fractional occupations, mixed bases, level of approximation, ...).

Only exact-integral references are included: `scf_type` pk (or direct, out_of_core). Cases with `scf_type` df, cd,
dfdirj+cosx or dfdirj+link, or without `scf_type` (Psi4's default is df), are not: their numbers carry the fitting error
of Psi4's choice of auxiliary basis. Cartesian cases (6-31G*, 3-21G, ... in Psi4) name a basis ending in `:cart` in
`argo.inp`. A user-defined basis is in `basis.nw` (argo's format, converted from the test's `basis.gbs` with every
number kept). Cases needing features argo does not have yet (mixed bases) are kept and described in `notes`.

Cases: 35. Tests that compare an energy after a fixed number of iterations (partial
convergence, e.g. `sad-scf-type` with maxiter 2) are not included. Also not included (out of scope): density fitting and Cholesky (see above), ECP, ghost atoms, orbital occupation control
(docc/socc, fractional occupation, MOM), perturbations (external charges, fields) and relativistic Hamiltonians (X2C, ZORA).

## Cases

| case | source | reference | basis | scf_type | properties |
|---|---|---|---|---|---|
| aediis-1-cdimidazole-3-21g-rhf | tests/aediis-1 | rhf | 3-21g | pk | energy |
| castup1-h2o-cc-pvdz-rhf | tests/castup1 | rhf | cc-pvdz | pk | energy,nuclear_repulsion_energy |
| castup2-c-6-31gs-rhf-pk-cartesian | tests/castup2 | rhf | 6-31g* | pk | energy |
| castup2-c-6-31gs-rhf-pk-spherical | tests/castup2 | rhf | 6-31g* | pk | energy |
| density-screen-1-h2o-aug-cc-pvdz-rhf | tests/density-screen-1 | rhf | aug-cc-pvdz | direct | energy |
| explicit-am-basis-ne-pvdz-rhf | tests/explicit-am-basis | rhf | basis.nw | pk | energy |
| mints10-h2-custom-basis-rhf | tests/mints10 | rhf | sto-3g | pk | energy |
| mints2-benzene-mixed-basis-rhf | tests/mints2 | rhf | mixed | pk | energy,nuclear_repulsion_energy |
| mints2-bse-benzene-mixed-basis-rhf | tests/mints2-bse | rhf | mixed | pk | energy,nuclear_repulsion_energy |
| mom-h2o-cc-pvdz-rhf-ground | tests/mom | rhf | cc-pvdz | pk | energy,nuclear_repulsion_energy |
| nbo-h2o-6-31pgd-rhf | tests/nbo | rhf | 6-31+g(d) | pk | energy |
| nbo-h2o-cc-pvdz-rhf | tests/nbo | rhf | cc-pvdz | pk | energy |
| sad1-h2o-90deg-cc-pvdz-rhf | tests/sad1 | rhf | cc-pvdz | direct | energy,nuclear_repulsion_energy |
| scf-bz2-benzene-dimer-cc-pvdz-rhf | tests/scf-bz2 | rhf | cc-pvdz | out_of_core | energy,nuclear_repulsion_energy |
| scf-coverage-li-anion-cc-pvdz-rhf | tests/scf-coverage | rhf | cc-pvdz | out_of_core | energy |
| scf-dipder-c2h4-dz-rhf | tests/scf-dipder | rhf | dz | pk | energy |
| scf-hess1-h2o-sto-3g-rhf | tests/scf-hess1 | rhf | sto-3g | pk | energy |
| scf-hess2-h2o-sto-3g-uhf | tests/scf-hess2 | uhf | sto-3g | pk | energy |
| scf-soscf-start-cr-6-31g-uhf | tests/scf-soscf-start | uhf | 6-31g | pk | energy |
| scf1-bh-cc-pvqz-rhf | tests/scf1 | rhf | cc-pvqz | direct | energy,nuclear_repulsion_energy |
| scf4-h2o-r0p9-a102-cc-pvdz-rhf | tests/scf4 | rhf | cc-pvdz | pk | energy,nuclear_repulsion_energy |
| scf4-h2o-r0p9-a104-cc-pvdz-rhf | tests/scf4 | rhf | cc-pvdz | pk | energy,nuclear_repulsion_energy |
| scf4-h2o-r1p0-a102-cc-pvdz-rhf | tests/scf4 | rhf | cc-pvdz | pk | energy,nuclear_repulsion_energy |
| scf4-h2o-r1p0-a104-cc-pvdz-rhf | tests/scf4 | rhf | cc-pvdz | pk | energy,nuclear_repulsion_energy |
| scf4-h2o-r1p1-a102-cc-pvdz-rhf | tests/scf4 | rhf | cc-pvdz | pk | energy,nuclear_repulsion_energy |
| scf4-h2o-r1p1-a104-cc-pvdz-rhf | tests/scf4 | rhf | cc-pvdz | pk | energy,nuclear_repulsion_energy |
| scf5-o2-singlet-rhf-cc-pvtz-pk | tests/scf5 | rhf | cc-pvtz | pk | energy,nuclear_repulsion_energy |
| scf5-o2-singlet-uhf-cc-pvtz-pk | tests/scf5 | uhf | cc-pvtz | pk | energy |
| scf5-o2-triplet-rohf-cc-pvtz-pk | tests/scf5 | rohf | cc-pvtz | pk | energy |
| scf5-o2-triplet-uhf-cc-pvtz-pk | tests/scf5 | uhf | cc-pvtz | pk | energy |
| soscf-ref-o2-singlet-rhf-cc-pvdz-pk | tests/soscf-ref | rhf | cc-pvdz | pk | energy |
| soscf-ref-o2-triplet-rohf-cc-pvdz-pk | tests/soscf-ref | rohf | cc-pvdz | pk | energy |
| soscf-ref-o2-triplet-uhf-cc-pvdz-pk | tests/soscf-ref | uhf | cc-pvdz | pk | energy |
| x2c2-h2o-cc-pvdz-dk-rhf-nonrelativistic | tests/x2c2 | rhf | cc-pvdz-dk | pk | energy,nuclear_repulsion_energy |
| zora-ne2-3-21g-rhf-nonrelativistic | tests/zora | rhf | 3-21g | pk | energy |

## Psi4 HF tests not taken, with reason

No numeric total-energy reference (only self-consistency, properties or other quantities):
- extern5 (energies compared with each other only), extern4, extern6 (gradient / potential-matrix consistency), numint1, phi-ao (electron count), props3 (multipoles, ESP), scf-property (properties; its HF energy -38.91591819679808 duplicates scf3), cubeprop, cubeprop-esp, cubeprop-frontier (cube files), fcidump (FCIDUMP files), mints1, mints3, mints4 (nuclear repulsion of a dimer only), mints5, mints9, mints12, mints-helper, mints-benchmark, mints15 (energy computed, not compared), mbis-1 to mbis-7 (charges), molden1, scf-response1/2/3 (polarizabilities), tdscf-1,2,7,8 (excitation energies), mp2-h (HF vs MP2 consistency), pywrap-checkrun-rhf/uhf/rohf (only prints), pywrap-bfs, numpy-array-interface, matrix1/2, options1.
- extern7: only components (electron/nuclear interaction with Gaussian charges, gradients) of UHF H atom calculations.
- scf-coverage: the UHF water anion natural-orbital check has no energy (the Li anion and the three RHF water energies are taken).

Gradient, Hessian, frequency or thermochemistry tests (energy not the reference): scf6, scf7, scf-uhf-grad-nobeta, scf-ecp2, scf-ecp3, scf-hess3, scf-hess4, scf-hess5, scf-freq1, gibbs, freq-masses, fd-gradient, fd-freq-*, nbody-*gradient/hessian/freq, cbs-xtpl-gradient. (The HF energies checked in scf-hess1, scf-hess2 and scf-dipder were taken.)

Geometry optimisations (reference energy is at an optimised geometry that is not given in the test): opt1 to opt16, opt-*, tu3-h2o-opt, tu4-h2o-freq, freq-isotope1/2, pubchem1 (also gets its structure from PubChem; the optimised geometry would only be in output.ref, and its nuclear repulsion energy (204.5323) differs from the 3-decimal test value 204.5316, so the 6-decimal RHF value -230.72190557842444 cannot be tied to one geometry).

Out of scope reference or method:
- CUHF references: scf-level-shift-cuhf, and the CUHF parts of scf-guess, scf-guess-read2, scf5.
- Extrapolations and wrappers: cbs-xtpl-* (SCF/cbs extrapolated energies), pywrap-all, pywrap-cbs1, pywrap-alias, pywrap-basis, nbody-intermediates, nbody-multi-level, nbody-convergence (many-body expansions), psithon2 (needs PSIPATH plugin and external basis files; its built-in energy -76.0266327341067125 duplicates tu1-h2o-energy), fnocc5/fnocc6 (only correlation energies compared).
- Duplicates not repeated: castup3 (same values as castup2), scf-property (same as scf3), psithon2, the polar-coordinate repeat in scf4, basis_guess/guess variants that give the same reference (noted in the corresponding cases), the cc-pVDZ energy of scf-hess1/2 (only Hessian compared).
- frac-traverse and frac-ip-fitting (DFT), dft-*, tdscf-3..6,9,10, stability3 (DFT).
- Post-HF and other correlated tests (cc*, cisd*, fci*, casscf*, dfomp*, omp*, mp2*, mp3*, dct*, dlpno*, sapt*, fsapt*, ...) also compare the underlying SCF energy in many cases; those embedded SCF reference numbers were deliberately not harvested (scope: HF-only tests). x2c1 is CCSD.
- Tests whose HF energies are checked only through `energy()` of molecules built from `pubchem:` or external files could not be converted without network or external data.

## Geometry convention

Coordinates in `argo.inp` are Ångström, multiplied by 0.529177210903 / 0.52917721067 (the Å per bohr of argo, CODATA 2018, over that of Psi4, CODATA 2014) so that argo's bohr geometry is the bohr geometry Psi4 used. Without it, nuclear repulsion energies differ by about 4e-10 of their value, above the 1e-9 tolerance of the tests.
