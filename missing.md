# Missing features, from the external test cases

Source: `tests/external/{psi4,pyscf}` (78 cases after the removals below), failures of the last full run
(`target/references/external.jsonl`: 42 of them have at least one failing value). A feature lists the cases it
should fix; "fix" means the case passes once the feature is in, provided the remaining items of that case are met
(a case in two lists needs both). Differences are |argo - reference| in Eh, taken from that run.

## Out of scope (cases removed from `tests/external`, 143 in all)

| group | cases | reason |
|---|---|---|
| partial convergence after a fixed number of cycles | 9: PySCF adiis-1cycle, ediis-4cycles, dynamic-level-shift-4cycles, rollback, nodiis-3cycles, maxcycle0; Psi4 sad-scf-type (pk, df, cd) | the reference is not a converged energy |
| ECP | 6: Psi4 basis-ecp-i-anion-def2-tzvppd, scf-ecp-ar-water-lanl2dz; PySCF h-atom-bfd-vdz, mg-atom-bfd-vtz, na-atom-bfd-vtz, nah-lanl2dz | no ECP integrals |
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

## 1. User-defined and mixed basis sets (5 cases)

Input syntax for a basis given explicitly (as in `basis.gbs`) and for a different basis per atom or per element.

- Custom basis (3): psi4 explicit-am-basis-ne-pvdz-rhf, mints10-h2-custom-basis-rhf, pyscf lih-custom-basis-rhf.
- Mixed basis (2): psi4 mints2-benzene-mixed-basis-rhf, mints2-bse-benzene-mixed-basis-rhf.

## 2. Exact-integral deviations (12 cases): investigate

Energies that should agree to better than 1e-6 but differ by 7e-6 to 5e-4:

- psi4 scf5-o2-{singlet-rhf, triplet-rohf, triplet-uhf}-cc-pvtz-pk (8e-5 to 1e-4), scf1-bh-cc-pvqz-rhf (7e-6),
  scf-bz2-benzene-dimer-cc-pvdz-rhf (1.6e-4), soscf-ref-o2-triplet-rohf-cc-pvdz-pk (3e-5).
- pyscf beh-cc-pvdz-uhf (1.4e-5), benzene-cc-pvdz-rhf (7.8e-5), benzene-cc-pvtz-rhf (1.3e-4), crco6-cc-pvtz-rhf
  (4.9e-4), cu3-cc-pvdz-rohf (5.4e-4), h4-chain-sto-3g-diffuse-s-rhf (4.9e-4).

Most are not argo defects: the cases give no accuracy level, so argo runs at `chemical`, where the planner may fit
the integrals. benzene-cc-pvdz-rhf is off by 7.8e-5 at `chemical` (DF) and within 1e-9 at `spectroscopic` (exact).
h4-chain-sto-3g-diffuse-s-rhf is off by 4.9e-4 at both: a different treatment of the near-linear dependency
(PySCF `remove_overlap_zero_eigenvalue`). One run per case at `spectroscopic` separates the two.

## 3. SCF finds a different stationary point (5 cases)

Argo ends below the reference, so the reference is a higher, usually symmetry-constrained, solution.

- psi4 scf5-o2-singlet-uhf-cc-pvtz-pk (-5.7e-2: argo finds the broken-symmetry UHF, Psi4 the RHF-like one).
- pyscf ch4-cation-6-31g-rohf (-2.0e-2), n2-cc-pvdz-cation-rohf (-1.4e-2), n2-cc-pvdz-cation-uhf (-1.6e-2).
- pyscf h2o-stretched-6-31g-rhf-diis-restart (-1.7e-2 in this run, -2.8e-2 in the one before: argo lands on
  different lower solutions).

Fix: either the reference value is of a symmetry-restricted determinant (replace with the lowest state or remove the
case), or argo needs a way to ask for the symmetric solution. Since occupation control is out of scope, the likely
outcome is to replace the reference by the lowest energy and verify against PySCF/Psi4 runs.

## 4. Test-side tolerances and data digits, not argo features (20 cases)

The energies agree to 2e-10 to 7e-8 while the tolerance is 1e-10 to 5e-10: basis-set data digits, or Psi4/PySCF
constants. To pass, set the tolerance of these cases to about 1e-7 or fix the geometry conversion (Psi4 uses CODATA
2014 bohr, PySCF CODATA 2010).

- psi4 scf4-h2o-{r0p9-a102, r0p9-a104, r1p0-a104, r1p1-a102, r1p1-a104}-cc-pvdz-rhf (nuclear repulsion).
- pyscf h-atom-sto-3g-{rohf, uhf}, he-sto-3g-{rhf, uhf}, hf-sto-3g-rhf-{r1p1, r1p5}, h2o-6-31g-{rhf, uhf,
  rohf-closed-shell, rohf-closed-shell-oz0p1, cation-rohf, cation-uhf, triplet-rohf, triplet-uhf}.
- psi4 aediis-1-cdimidazole-3-21g-rhf (1.0e-5, tolerance 1e-6): Psi4's 3-21G for Cd has fewer digits than the Basis
  Set Exchange's. Psi4 with the Basis Set Exchange numbers gives -5663.1433811, 1.2e-7 from argo.

## Summary

| item | cases |
|---|---|
| 1 custom and mixed basis | 5 |
| 2 exact-integral deviations (investigation) | 12 |
| 3 other SCF stationary point | 5 |
| 4 test tolerances and data digits | 20 |
