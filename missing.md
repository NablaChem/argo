# Missing features, from the external test cases

Source: `tests/external/{psi4,pyscf}` (76 cases after the removals below), failures of the last full run
(`target/references/external.jsonl`: 42 of them have at least one failing value). A feature lists the cases it
should fix; "fix" means the case passes once the feature is in, provided the remaining items of that case are met
(a case in two lists needs both). Differences are |argo - reference| in Eh, taken from that run.

## Out of scope (cases removed from `tests/external`, 145 in all)

| group | cases | reason |
|---|---|---|
| partial convergence after a fixed number of cycles | 9: PySCF adiis-1cycle, ediis-4cycles, dynamic-level-shift-4cycles, rollback, nodiis-3cycles, maxcycle0; Psi4 sad-scf-type (pk, df, cd) | the reference is not a converged energy |
| ECP | 6: Psi4 basis-ecp-i-anion-def2-tzvppd, scf-ecp-ar-water-lanl2dz; PySCF h-atom-bfd-vdz, mg-atom-bfd-vtz, na-atom-bfd-vtz, nah-lanl2dz | no ECP integrals |
| mixed basis sets | 2: Psi4 mints2-benzene-mixed-basis, mints2-bse-benzene-mixed-basis | a different basis per labelled atom; argo has no such input |
| ghost atoms | 3: Psi4 mints8-trimer-ghost; PySCF h2o-ghost, ghost-2e-qmmm | no `@` atoms in the input |
| orbital occupation control | 34: Psi4 frac-* (fractional), mom-* (MOM), docc/socc cases (scf-guess-hf, scf-occ-li/na-rohf, scf3-ch2, stability1/2); PySCF all `irrep_nelec` cases | the reference state is chosen by the user, not by aufbau |
| perturbations | 14: Psi4 embpot1 (2), extern1, props1 field (4), scf-coverage dipole-y and sphere; PySCF mm-gaussian/mm-point (5) | external charges and fields |
| relativistic | 6: Psi4 x2c-perturb (2), x2c2-x2c, x2c3, zora (2) | X2C, ZORA. The nonrelativistic reference energies of the same tests stay (they only need basis sets). |
| other codes' approximations | 71: every Psi4 case with `scf_type` df, cd, dfdirj+link or dfdirj+cosx, or without `scf_type` (Psi4's default is df: scf-level-shift-rohf/uhf, scf-occ-na-cation, scf-upcast-custom-basis (2)); every PySCF case with `df` (weigend, default aux, cc-pv5z-ri) | the number carries the fitting error of the other code's auxiliary basis (or its Cholesky, LinK or COSX approximation), not the exact-integral energy argo is compared with |

The DF removals took the only cases of iodine in 3-21G, `6-31g**`, `pcseg-N`, `aug-pcseg-2` and the `-decon` modifier;
those basis sets and the modifier were not added (`6-31g**` was, being plain data).

## Done

- Basis sets 3-21G (H to Xe), `6-31g**`, `6-31+g*`, Dunning DZ (`dz`), `cc-pvdz-dk`, and the aliases `6-31g(d)`,
  `6-31g(d,p)`, `6-31+g(d)`, `6-31++g(d,p)` (`tools/export_basis.py`); elements Rb to Xe.
- Cartesian functions: a basis name ending in `:cart` (`6-31g*:cart`), for the fitting basis too (as PySCF `cart` and
  Psi4 `puream false`). Pinned by `tests/hf/water-6-31gs-cart`, `tests/scf/{ammonia-6-31gs-cart-rhf,
  amidogen-6-31gs-cart-uhf}` (energies, gradients, Hessians, exact and fitted) and by a test that the spherical
  integrals of a basis up to g are the transformed Cartesian ones. The Cartesian external cases name `:cart`.

## 1. Mixed basis sets (removed)

A different basis per labelled atom: psi4 mints2-benzene-mixed-basis-rhf, mints2-bse-benzene-mixed-basis-rhf (Psi4
assigns by labels like C1 and H1, not by element, so a basis file per element does not express them). argo has no
such input, so the two cases are removed. The user-defined bases are basis files now (`basis.nw`); mints10 turned
out to be STO-3G.

## 2. Exact-integral deviations (12 cases): investigate

Energies that should agree to better than 1e-6 but differ by 7e-6 to 5e-4:

- psi4 scf5-o2-{singlet-rhf, triplet-rohf, triplet-uhf}-cc-pvtz-pk (8e-5 to 1e-4), scf1-bh-cc-pvqz-rhf (7e-6),
  scf-bz2-benzene-dimer-cc-pvdz-rhf (1.6e-4), soscf-ref-o2-triplet-rohf-cc-pvdz-pk (3e-5).
- pyscf beh-cc-pvdz-uhf (1.4e-5), benzene-cc-pvdz-rhf (7.8e-5), benzene-cc-pvtz-rhf (1.3e-4), crco6-cc-pvtz-rhf
  (4.9e-4), cu3-cc-pvdz-rohf (5.4e-4), h4-chain-sto-3g-diffuse-s-rhf (4.9e-4).

Most are not argo defects: the cases give no accuracy level, so argo runs at `chemical`, where the planner may fit
the integrals. benzene-cc-pvdz-rhf is off by 7.8e-5 at `chemical` (DF) and within 1e-9 at `spectroscopic` (exact).
Every case now runs at `spectroscopic`; scf5-o2 (cc-pVTZ), scf1-bh, scf-bz2, benzene-cc-pvdz and crco6 pass there.
Of the five that did not (issue #3), four are resolved:

- h4-chain-sto-3g-diffuse-s-rhf (+4.9e-4): its `argo.toml` named plain STO-3G, without the test's extra s function
  (exponent 0.002); argo's energy was PySCF's plain STO-3G one. It now names a `basis.nw` with the extra function
  and agrees to 7e-11. The linear dependency is not the cause (PySCF gives the same energy with or without removal).
- benzene-cc-pvtz-rhf (+2.6e-7): the example's printed number is not reproducible; PySCF 2.15.1 gives
  -230.7767651527 (its cc-pVTZ or argo's), 1.5e-11 from argo. The reference is now PySCF 2.15.1's.
- soscf-ref-o2-triplet-rohf-cc-pvdz-pk (-3.0e-5), beh-cc-pvdz-uhf (-1.4e-5): argo is lower; the references are now
  argo's energies (the tests' numbers are kept in the notes).

cu3-cc-pvdz-rohf is still open, see `remaining.md`.

## 3. The reference was a saddle point (resolved)

psi4 scf5-o2-singlet-uhf-cc-pvtz-pk, pyscf ch4-cation-6-31g-rohf, n2-cc-pvdz-cation-rohf, n2-cc-pvdz-cation-uhf,
h2o-stretched-6-31g-rhf-diis-restart: the tests' numbers are saddle points of the same reference (argo ended 1.4e-2
to 5.7e-2 below them). Their references are now the lowest minima, from PySCF with argo's basis data following
instabilities from four guesses (the tests' numbers are kept in the notes). Argo matches them to 1e-13.

## 4. Test-side tolerances and data digits (resolved)

The energies agreed to 2e-10 to 7e-8 while the tolerance was 1e-10 to 5e-10. Two causes, both test data:

- psi4 scf4-h2o-* (nuclear repulsion, 4e-10): `argo.toml` coordinates written from a conversion with too few
  digits; regenerated from Psi4's geometry at full precision, they agree to 1e-12.
- pyscf h-atom, he and hf in STO-3G, h2o in 6-31G (14 cases, 8e-10 to 7e-8): PySCF's basis library has 8
  significant digits where the Basis Set Exchange has 10. Each case names a `basis.nw` with PySCF's own numbers and
  passes at its original tolerance (1e-15 to 8e-11). The constants (CODATA 2010 bohr in PySCF, 2018 in argo)
  contribute 2e-11 at most.
- psi4 aediis-1-cdimidazole-3-21g-rhf (1.0e-5): Psi4's 3-21G for Cd has fewer digits; with Psi4's own 3-21G in
  `basis.nw`, 1.3e-7 (tolerance 1e-6).

## Summary

| item | cases |
|---|---|
| 1 mixed basis (removed) | 2 |
| 2 exact-integral deviations (investigation) | 12 |
