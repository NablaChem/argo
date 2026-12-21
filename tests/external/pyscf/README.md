# PySCF Hartree-Fock reference cases

Reference total energies (and one cycle count) of plain RHF, UHF and ROHF calculations, taken from the
test suite, docstrings and examples of PySCF.

## Origin

- Repository: https://github.com/pyscf/pyscf, commit `026563ec706a4cbf13465a518309a5e1a5468695` (short `026563e`).
- License: Apache-2.0, see `LICENSE` in this directory (PySCF license followed by its NOTICE).
  The molecules, basis-set names and reference numbers in this directory are derived from PySCF.
- Files read: `pyscf/scf/test/test_{rhf,uhf,he,h2o,h2o_vdz,diis,addons,stability,bz,diffuse_orbital,jk,ghf,dhf,vhf,
  analyze,cphf,response_function,hirshfeld,dispersion,gcp}.py`, `pyscf/df/test/test_df_jk.py`, `test_df.py`,
  `pyscf/soscf/test/test_newton_ah.py`, `pyscf/gto/test/test_ecp.py`, `pyscf/agf2/test/test_*agf2*.py`,
  `pyscf/qmmm/test/test_itrf.py`, `test_grad_mm.py`, docstrings in `pyscf/scf/{hf,uhf,ghf,hf_symm,uhf_symm}.py`,
  `pyscf/df/df_jk.py`, `pyscf/soscf/newton_ah.py`, and `examples/{scf,ao2mo,nmr,qmmm,gto}/...`.
  (There is no `test_rohf.py`; ROHF numbers live in `test_rhf.py`, `test_h2o*.py`, `test_diis.py`, `test_newton_ah.py`.)

## What the values are

Every `value` in `expected.json` was copied literally from the PySCF source (not recomputed). Geometries were
converted by us to Cartesian Angstrom (all PySCF inputs used here are already in Angstrom; Cr(CO)6 and the
Cu3 complex coordinates were evaluated/parsed with numpy/python from the script text).

## Layout

`<case>/argo.inp` (argo input: `method/basis`, `charge multiplicity`, geometry in Angstrom) and
`<case>/expected.json` (JSON lines, one reference value per line). A few cases also carry `basis.txt`
(custom basis text). Case names: `<molecule>-<basis>-<method>[-suffix]`.

### expected.json fields (one JSON object per line)

| key | meaning |
|---|---|
| `property` | `energy` (total energy in Hartree, with nuclear repulsion and, for QM/MM, the MM interaction) or `iterations` (SCF cycle count) |
| `value` | literal number from the PySCF source |
| `tolerance` | absolute tolerance. For `assertAlmostEqual(a, b, places=p)` this is `0.5*10^-p` (unittest rounds the difference to p places, i.e. |diff| < 0.5e-p); for `abs(e-ref) < x` it is `x`. For `examples/` and docstring values (not asserted by PySCF) we chose `1e-8`. For iteration counts the tolerance is 0 (exact) |
| `source` | `pyscf <file>:<line> <test or script>` of the literal |
| `pyscf_commit` | `026563e` |
| `options` | settings that matter for the number: `conv_tol`, `max_cycle`, `init_guess`, `level_shift`, `diis`/`DIIS`, `newton`/`fast_newton`, `df` + `auxbasis`, `symmetry`, `irrep_nelec` (alpha/beta pairs as `[a,b]`), `cart`, `charge`, `spin` (PySCF spin = 2S = n_alpha - n_beta, may be negative), `ecp`, `mm_charge` (QM/MM external point charges, Angstrom), `basis_dict` (per-element basis) |
| `cartesian` | `true` if the reference uses Cartesian AOs (`mol.cart=True`); PySCF's default is spherical, also for Pople bases like 6-31g* |
| `notes` | anything else argo needs (mixed bases, ghost atoms, non-converged energies, ...) |

### Conventions

- Method: PySCF dispatches `scf.RHF` on an open-shell molecule to ROHF; those cases are labelled `rohf`.
  Closed-shell molecules run through the ROHF/UHF class are labelled by the class used (`rohf`/`uhf`).
- `symmetry`: PySCF symmetry-adapted runs give the same energy as the C1 run unless `irrep_nelec` fixes an
  occupation; in that case the energy belongs to the constrained (often excited) determinant and `irrep_nelec`
  is in `options`. Irrep names follow PySCF (C2v with the molecule in the yz plane, D2h/Dinfh/SO(3) labels).
- Multiplicity in `argo.inp` is `spin+1` of the final molecule. `spin=-2` (alpha/beta swapped) gives multiplicity 3.
- Density-fitted cases list `df` and `auxbasis`. `weigend` is PySCF's alias of def2-universal-jkfit. Cases marked
  `PySCF default` use PySCF's default auxiliary basis for the orbital basis (not weigend).
- Energies after N cycles (`adiis-1cycle`, `ediis-4cycles`, `dynamic-level-shift-4cycles`, `rollback`,
  `nodiis-3cycles`, `maxcycle0`) are not converged energies; they test the iteration scheme and guess.
- Several PySCF assertions state the same energy for the same molecule (different integral handling, symmetry,
  `max_memory`, ...). They are merged into one case; the other lines are listed in `notes`.
- Features argo may not support yet are only recorded (Cartesian AOs, ECPs, ghost atoms, mixed bases, custom
  basis, external point charges, level shift, DF, symmetry/irrep occupation, atoms and zero-electron systems).

## Cases (91 total: 41 rhf, 24 uhf, 26 rohf)

| case | method | basis | cart | value(s) / Eh | source file:line |
|---|---|---|---|---|---|
| h2o-cc-pvdz-rhf | rhf | cc-pvdz | no | -76.026765673119627 | pyscf/scf/test/test_rhf.py:376 test_scf |
| h2o-cc-pvdz-uhf | uhf | cc-pvdz | no | -76.026765673119627 | pyscf/scf/test/test_uhf.py:210 test_scf |
| h2o-cc-pvdz-rohf-complex-guess | rohf | cc-pvdz | no | -76.026765673119627 | pyscf/scf/test/test_rhf.py:738 test_complex_orbitals |
| h2o-cc-pvdz-rhf-cart | rhf | cc-pvdz | yes | -76.027107008870573 | pyscf/scf/test/test_rhf.py:426 test_nr_rhf_cart |
| h2o-cc-pvdz-uhf-cart | uhf | cc-pvdz | yes | -76.027107008870573 | pyscf/scf/test/test_uhf.py:260 test_nr_uhf_cart |
| h2o-cc-pvdz-uhf-cart-df-weigend | uhf | cc-pvdz | yes | -76.026760700636046 | pyscf/df/test/test_df_jk.py:70 test_uhf_cart |
| h2o-cc-pvdz-rhf-adiis-1cycle | rhf | cc-pvdz | no | -75.987815719969291 | pyscf/scf/test/test_rhf.py:313 test_input_diis |
| h2o-cc-pvdz-rhf-df-weigend | rhf | cc-pvdz | no | -76.025936299701982 | pyscf/scf/test/test_h2o_vdz.py:71 test_nr_df_rhf |
| h2o-cc-pvdz-uhf-df-weigend | uhf | cc-pvdz | no | -76.025936299702096 | pyscf/scf/test/test_h2o_vdz.py:92 test_nr_df_uhf |
| h2o-cc-pvdz-rhf-df-default-aux | rhf | cc-pvdz | no | -76.026744737355 | examples/scf/20-density_fitting.py:38 example |
| h2o-cc-pvdz-rhf-irrep-b2 | rhf | cc-pvdz | no | -75.074736446470723 | pyscf/scf/test/test_rhf.py:513 test_hf_symm_fixnocc |
| h2o-cc-pvdz-cation-rohf | rohf | cc-pvdz | no | -75.627354109594179 | pyscf/scf/test/test_rhf.py:434 test_nr_rohf |
| h2o-cc-pvdz-cation-rohf-df-weigend | rohf | cc-pvdz | no | -75.626515724371899 | pyscf/scf/test/test_h2o_vdz.py:87 test_nr_df_rohf |
| h2o-cc-pvdz-cation-rohf-irrep-b2 | rohf | cc-pvdz | no | -75.008317646307404 | pyscf/scf/test/test_rhf.py:536 test_hf_symm_rohf_fixnocc |
| h2o-cc-pvdz-cation-uhf-irrep-b2 | uhf | cc-pvdz | no | -75.010623169610966 | pyscf/scf/test/test_uhf.py:288 test_uhf_symm_fixnocc |
| h2o-cc-pvdz-uhf-maxcycle0 | uhf | cc-pvdz | no | -75.799022820714526; -75.983602246415373 | pyscf/scf/test/test_uhf.py:543 test_max_cycle0; pyscf/scf/test/test_uhf.py:546 test_max_cycle0 |
| h2o-6-31g-triplet-rohf | rohf | 6-31g | no | -75.723654936331599 | pyscf/scf/test/test_rhf.py:406 test_scf_negative_spin |
| h2o-6-31g-triplet-rohf-irrep-a1 | rohf | 6-31g | no | -75.561433366671935 | pyscf/scf/test/test_rhf.py:420 test_scf_negative_spin |
| h2o-6-31g-triplet-uhf | uhf | 6-31g | no | -75.726396909036637 | pyscf/scf/test/test_uhf.py:240 test_scf_negative_spin |
| h2o-6-31g-triplet-uhf-irrep | uhf | 6-31g | no | -75.224503772055755 | pyscf/scf/test/test_uhf.py:254 test_scf_negative_spin |
| h2o-6-31g-rhf | rhf | 6-31g | no | -75.98394849812 | pyscf/scf/test/test_h2o.py:55 test_nr_rhf |
| h2o-6-31g-uhf | uhf | 6-31g | no | -75.98394849812 | pyscf/scf/test/test_h2o.py:80 test_nr_uhf |
| h2o-6-31g-rhf-df-weigend | rhf | 6-31g | no | -75.983210886950 | pyscf/scf/test/test_h2o.py:85 test_nr_df_rhf |
| h2o-6-31g-uhf-df-weigend | uhf | 6-31g | no | -75.983210886950 | pyscf/scf/test/test_h2o.py:107 test_nr_df_uhf |
| h2o-6-31g-cation-rohf | rohf | 6-31g | no | -75.578396379589748 | pyscf/scf/test/test_h2o.py:72 test_nr_rohf |
| h2o-6-31g-cation-rohf-df-weigend | rohf | 6-31g | no | -75.5775921401438 | pyscf/scf/test/test_h2o.py:102 test_nr_df_rohf |
| h2o-6-31g-cation-uhf | uhf | 6-31g | no | -75.58051984397145 | pyscf/soscf/test/test_newton_ah.py:173 test_nr_uhf |
| h2o-6-31g-rohf-closed-shell | rohf | 6-31g | no | -75.983948498066198 | pyscf/scf/test/test_h2o.py:324 test_scanner |
| h2o-6-31g-rhf-df-default-aux-newton | rhf | 6-31g | no | -75.983944727996 | pyscf/soscf/test/test_newton_ah.py:384 test_with_df |
| h2o-6-31g-uhf-df-weigend-oz0p1 | uhf | 6-31g | no | -75.97901175977492 | pyscf/scf/test/test_h2o.py:321 test_scanner |
| h2o-6-31g-rohf-closed-shell-oz0p1 | rohf | 6-31g | no | -75.97974371226907 | pyscf/scf/test/test_h2o.py:325 test_scanner |
| h2o-6-31g-rhf-ediis-4cycles | rhf | 6-31g | no | -75.983875341696987 | pyscf/scf/test/test_diis.py:54 test_input_diis |
| h2o-stretched-6-31g-rhf-rollback | rhf | 6-31g | no | -75.44751684382042 | pyscf/scf/test/test_diis.py:72 test_roll_back |
| h2o-stretched-6-31g-rhf-diis-restart | rhf | 6-31g | no | -75.44606939063496 | pyscf/scf/test/test_diis.py:89 test_diis_restart |
| h2o-6-31g-rhf-dynamic-level-shift-4cycles | rhf | 6-31g | no | -75.91511679613092 | pyscf/scf/test/test_addons.py:335 test_dynamic_level_shift |
| h2o-ghost-cc-pvdz-rohf | rohf | cc-pvdz | no | -75.393287998638741 | pyscf/scf/test/test_rhf.py:588 test_ghost_atm_meta_lowdin |
| n2-cc-pvdz-rhf | rhf | cc-pvdz | no | -108.9298383856092 | pyscf/scf/test/test_rhf.py:542 test_n2_symm |
| n2-cc-pvdz-uhf | uhf | cc-pvdz | no | -108.9298383856092 | pyscf/scf/test/test_uhf.py:292 test_n2_symm |
| n2-cc-pvdz-cation-rohf | rohf | cc-pvdz | no | -108.33899076078299 | pyscf/scf/test/test_rhf.py:549 test_n2_symm_rohf |
| n2-cc-pvdz-cation-uhf | uhf | cc-pvdz | no | -108.34691774091894 | pyscf/scf/test/test_uhf.py:298 test_n2_symm |
| n2-cc-pvdz-rhf-irrep-a1u | rhf | cc-pvdz | no | -106.52905502298771 | pyscf/scf/test/test_rhf.py:554 test_n2_symm_fixnocc |
| n2-cc-pvdz-cation-rohf-irrep | rohf | cc-pvdz | no | -108.21954550790898 | pyscf/scf/test/test_rhf.py:562 test_n2_symm_rohf_fixnocc |
| n2-cc-pvdz-cation-uhf-irrep | uhf | cc-pvdz | no | -108.22558478425401 | pyscf/scf/test/test_uhf.py:306 test_n2_symm_uhf_fixnocc |
| n2-cc-pvdz-rhf-nodiis-3cycles | rhf | cc-pvdz | no | -108.9297980718255; 3 | pyscf/scf/test/test_rhf.py:830 test_check_convergence; pyscf/scf/test/test_rhf.py:831 test_check_convergence |
| he-sto-3g-rhf | rhf | sto-3g | no | -2.8077839575399737 | pyscf/scf/test/test_rhf.py:662 test_get_occ_extreme_case |
| he-sto-3g-uhf | uhf | sto-3g | no | -2.8077839575399737 | pyscf/scf/test/test_uhf.py:482 test_get_occ_extreme_case |
| he-2plus-sto-3g-rhf | rhf | sto-3g | no | 0 | pyscf/scf/test/test_rhf.py:666 test_get_occ_extreme_case |
| he-2plus-sto-3g-uhf | uhf | sto-3g | no | 0 | pyscf/scf/test/test_uhf.py:486 test_get_occ_extreme_case |
| he-cc-pvdz-rhf | rhf | cc-pvdz | no | -2.8551604772427379 | pyscf/scf/test/test_he.py:52 test_nr_rhf |
| he-cc-pvdz-uhf | uhf | cc-pvdz | no | -2.8551604772427379 | pyscf/scf/test/test_he.py:57 test_nr_uhf |
| h-atom-sto-3g-rohf | rohf | sto-3g | no | -0.46658184955727555 | pyscf/scf/test/test_rhf.py:284 test_1e |
| h-atom-sto-3g-uhf | uhf | sto-3g | no | -0.46658184955727555 | pyscf/scf/test/test_uhf.py:132 test_1e |
| o-atom-cc-pvdz-triplet-rohf-irrep | rohf | cc-pvdz | no | -74.7874921601008 | pyscf/scf/test/test_diis.py:106 test_diis_for_symmetry_adapted_scf |
| c-atom-cc-pvdz-quintet-rohf-irrep | rohf | cc-pvdz | no | -37.590682604205696 | pyscf/soscf/test/test_newton_ah.py:419 test_rohf_so3 |
| n-atom-cc-pvtz-quartet-rohf | rohf | cc-pvtz | no | -54.3973578450836 | pyscf/soscf/test/test_newton_ah.py:429 test_rohf_so3 |
| ch4-cation-6-31g-rohf | rohf | 6-31g | no | -39.365972147397649 | pyscf/soscf/test/test_newton_ah.py:362 test_nr_rohf_fast_newton |
| tio-mixed-basis-triplet-rohf-irrep | rohf | 6-31g* | no | -914.539361470649 | pyscf/soscf/test/test_newton_ah.py:404 test_rohf_dinfh |
| benzene-cc-pvdz-rhf | rhf | cc-pvdz | no | -230.720825199 | pyscf/scf/test/test_bz.py:56 test_nr_rhf_high_cost |
| benzene-cc-pvtz-rhf | rhf | cc-pvtz | no | -230.776765415 | examples/ao2mo/10-diff_orbs_for_ijkl.py:37 example |
| crco6-cc-pvtz-rhf | rhf | cc-pvtz | no | -1719.915851708 | examples/nmr/crco6-nr-msc.py:37 example |
| lih-custom-basis-rhf | rhf | custom | no | -7.670162135801041 | pyscf/scf/test/test_diffuse_orbital.py:72 test_rhf |
| h4-chain-sto-3g-diffuse-s-rhf | rhf | sto-3g | no | -1.6291001503057689 | pyscf/scf/test/test_addons.py:491 test_remove_lindep |
| h2-cc-pvdz-rhf-r0p9 | rhf | cc-pvdz | no | -1.1163913004438035 | pyscf/scf/test/test_rhf.py:784 test_as_scanner |
| h2-cc-pvdz-rhf-r1p1 | rhf | cc-pvdz | no | -1.0811707843775884 | pyscf/scf/hf.py:1760 docstring of scf() |
| nah-lanl2dz-ecp-rhf | rhf | lanl2dz | no | -0.45002315563472206 | pyscf/gto/test/test_ecp.py:97 test_nr_rhf |
| h-atom-bfd-vdz-ecp-rohf | rohf | bfd-vdz | no | -0.499045 | pyscf/gto/test/test_ecp.py:106 test_bfd |
| na-atom-bfd-vtz-ecp-rohf | rohf | bfd-vtz | no | -0.181799 | pyscf/gto/test/test_ecp.py:114 test_bfd |
| mg-atom-bfd-vtz-ecp-rhf | rhf | bfd-vtz | no | -0.784579 | pyscf/gto/test/test_ecp.py:122 test_bfd |
| h2o-ohh-cc-pvdz-rhf | rhf | cc-pvdz | no | -76.0167894720742 | pyscf/agf2/test/test_ragf2_h2o.py:45 test_ragf2_h2o_ground_state |
| h2o-ohh-cc-pvdz-rhf-df-cc-pv5z-ri | rhf | cc-pvdz | no | -76.0167894720742 | pyscf/agf2/test/test_dfragf2_h2o.py:43 test_dfragf2_h2o_ground_state |
| h2o-ohh-cc-pvdz-rhf-irrep-a2 | rhf | cc-pvdz | no | -72.768201804695622 | pyscf/scf/hf_symm.py:459 docstring SymAdaptedRHF |
| h2o-ohh-cation-cc-pvdz-uhf | uhf | cc-pvdz | no | -75.623975516256706 | pyscf/scf/uhf.py:533 docstring |
| h2o-ohh-cation-cc-pvdz-rohf | rohf | cc-pvdz | no | -75.619358861084052 | pyscf/scf/hf_symm.py:677 docstring SymAdaptedROHF |
| h2o-ohh-cation-cc-pvdz-rohf-irrep-b1 | rohf | cc-pvdz | no | -75.425669486776457 | pyscf/scf/hf_symm.py:682 docstring SymAdaptedROHF |
| h2o-ohh-cation-cc-pvdz-uhf-irrep-b1 | uhf | cc-pvdz | no | -75.429189192031131 | pyscf/scf/uhf_symm.py:310 docstring SymAdaptedUHF |
| beh-cc-pvdz-uhf | uhf | cc-pvdz | no | -15.0910903300424 | pyscf/agf2/test/test_uagf2_beh.py:44 test_uagf2_beh_ground_state |
| beh-cc-pvdz-uhf-df-cc-pv5z-ri | uhf | cc-pvdz | no | -15.0910903300424 | pyscf/agf2/test/test_dfuagf2_beh.py:43 test_dfuagf2_beh_ground_state |
| hf-sto-3g-rhf-r1p1 | rhf | sto-3g | no | -98.552190448277955 | pyscf/scf/hf.py:1629 docstring as_scanner |
| hf-sto-3g-rhf-r1p5 | rhf | sto-3g | no | -98.414750424294368 | pyscf/scf/hf.py:1631 docstring as_scanner |
| hf-cc-pvdz-rhf-df-default-aux | rhf | cc-pvdz | no | -100.005306000435510 | pyscf/df/df_jk.py:64 docstring density_fit |
| hf-cc-pvdz-uhf-df-default-aux | uhf | cc-pvdz | no | -100.005306000435510 | pyscf/df/df_jk.py:70 docstring density_fit |
| c2-cc-pvdz-rhf-irrep | rhf | cc-pvdz | no | -74.1112374269129 | examples/scf/13-symmetry.py:37 example |
| c2-cation-cc-pvdz-rohf-irrep-ag | rohf | cc-pvdz | no | -74.4026583773135 | examples/scf/13-symmetry.py:53 example |
| c2-cation-cc-pvdz-rohf-irrep-b1u | rohf | cc-pvdz | no | -74.8971476600812 | examples/scf/13-symmetry.py:62 example |
| cu3-cc-pvdz-rohf | rohf | cc-pvdz | no | -5668.38221757799 | examples/scf/12-fast_newton.py:67 example |
| h4-cc-pvdz-rhf-mm-point-charge | rhf | cc-pvdz | no | 2.0042702433049024 | pyscf/qmmm/test/test_itrf.py:46 test_energy |
| h4-cc-pvdz-rhf-mm-gaussian-r1 | rhf | cc-pvdz | no | -1.6382613373942227 | pyscf/qmmm/test/test_itrf.py:55 test_energy |
| ghost-2e-qmmm-rhf | rhf | custom | no | 1.15387333485901 | pyscf/qmmm/test/test_itrf.py:214 test_ghost_atoms |
| h2o-6-31g-rhf-mm-gaussian | rhf | 6-31g | no | -76.02861628942037 | pyscf/qmmm/test/test_grad_mm.py:49 test_grad_mm |
| h2o-6-31g-rhf-mm-point | rhf | 6-31g | no | -76.00057498193152 | pyscf/qmmm/test/test_grad_mm.py:109 test_grad_mm_point_charge |
| h2o-6-31g-rhf-mm-gaussian-r0p63 | rhf | 6-31g | no | -76.00028338468692 | examples/qmmm/31-gaussian_charge.py:22 example |

## PySCF HF numbers not taken, with reason

Density-matrix / integral fingerprints (not energies), skipped everywhere: all `lib.fp(...)`/`lib.finger(...)`
and `numpy.linalg.norm(...)` checks of initial guesses (minao, atom, huckel, sap, hcore, 1e, chkfile), `get_veff`,
`get_jk`, `get_j`, `get_k`, `dot_eri_dm`, `energy_elec` on random density matrices (`test_rhf.py:327`,
`test_uhf.py:190`), `level_shift` matrices, Mulliken/Lowdin/Hirshfeld populations, bond orders, dipole and
quadrupole moments, `mo_energy`, `entropy`, `spin_square`, `<S^2>`.

Not plain RHF/UHF/ROHF (other method):

- GHF: `test_ghf.py:153` (-76.02676567312, same as RHF), `test_ghf.py:270` (He), `test_stability.py:227`/`:247`
  (-149.6097443357186, O2 GHF after external instability), `test_h2o.py:112` (GHF-DF).
- Dirac-Hartree-Fock: `test_dhf.py:86,93,116,120,319,326,337,340,343`, `test_h2o.py:143,148`, `test_h2o_vdz.py:123,128`,
  `test_df_jk.py:85`, `examples/scf/05-breit_gaunt.py`.
- X2C (out of scope): `test_rhf.py:773,778`, `test_dhf.py:319` (X2C), `examples/scf/21-x2c.py`, `examples/scf/23-decorate_scf.py:49,58`
  and the x2c tests.
- Dispersion-corrected HF: `test_rhf.py:385` (D3BJ -76.03127458778653), `:394` (D4 -76.0277467547733),
  `test_dispersion.py:243,249`, `test_gcp.py`.
- Solvent models: `test_stability.py:326` (IEF-PCM H2), `:366` (C-PCM CN radical), `pyscf/solvent/test/*`
  (ddCOSMO, ddPCM, polarizable embedding energies).
- DFT/KS values (UKS/RKS) even where they sit in HF test files: `test_addons.py:275,343`, `test_h2o.py:329,332,342,346`
  (the last two use an RKS scanner), `test_diffuse_orbital.py:97,113,129,145`, `test_newton_ah.py:348-357`,
  `examples/scf/20-density_fitting.py:58`, `examples/scf/22-newton.py:40-62`.
- Fractional or special occupations (not a plain aufbau/irrep-constrained determinant): `test_addons.py` frac_occ
  (`:200-224`), dynamic_occ (`:240`), float_occ (`:262`), follow_state (`:249`, excited RHF determinant -75.178145727548511),
  MOM (`:289`, -75.723654936331542, equals the ROHF triplet already taken as `h2o-6-31g-triplet-rohf`),
  smearing (`:529-530`, `:542-557`, `:629`), `test_rhf.py:226-227` and `test_he.py:82` (spherically averaged atomic HF
  `get_atm_nrhf`, ECP and 6-31g N atom).
- One-electron or model Hamiltonians (not molecular HF): `HF1e` for water `test_rhf.py:281`,`:296`, `test_uhf.py:129`
  (-23.867818585778764); user-defined Hamiltonians `test_rhf.py:798` (0.2), `test_uhf.py:464` (1.0),
  Hubbard `test_addons.py:629`; `test_uhf.py:560` (custom h1e reference is computed, no literal).
- Energy of a fixed density, not an SCF energy: `test_df_jk.py:206` (DF `energy_tot` of an exact-HF density, -1.0661355663696201).
- Near-duplicate checks without a distinct literal: `test_addons.py:667` (relative to a reference run), `test_rhf.py:752,769` (compared to `mf.e_tot`).
- Examples/tests of other methods that only mention an HF reference: mp, cc, ci, fci, mcscf, gw, tdscf, agf2 (only
  the HF literal `mf.e_tot` is taken, see the agf2 cases), mrpt, `pyscf/grad/test/*`, `pyscf/hessian/test/*`, `tools`
  (e.g. qcschema result is UKS) and `pbc` (out of scope).
- Commented-out / skipped tests: `test_ecp.py:129` (Ne bfd, -34.709059), `test_dhf.py:275,279`, `test_addons.py:493-517`
  (Fe2 smearing, skipped test).
- Printed values without a clear stated reference: `examples/scf/*` that only print energies.

Not extracted for another reason:

- `examples/scf/12-fast_newton.py`: only the single energy is a stated literal; the dual-basis and chkfile variants have none.
- Many assertions compare against a value computed in the same test (`mf.e_tot`, `eref`): no literal, nothing to copy.
