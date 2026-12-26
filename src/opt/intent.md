# Geometry optimization: intent

From any start geometry to the minimum next to it, in few energies and gradients, for one atom to a few
hundred, for molecules and clusters, with coordinates held or driven to a value. The module knows
nothing of Hartree-Fock: it asks a `Surface` for energies and gradients (`src/geometry.rs` has the one
of the SCF).

Only methods that are published and well tested are used. Where the literature gives no clear answer,
the simplest choice stays.

## Method, and where it comes from

| what | how | source |
|---|---|---|
| coordinates | all bonds, angles and torsions, redundant | Pulay, Fogarasi 1992 [1]; Peng, Ayala, Schlegel, Frisch 1996 [2] |
| bonds | covalent radii; fragments connected by their shortest contacts | Cordero et al. 2008 [3]; [2] |
| linear angles | two bends perpendicular to the axis; torsions reach across the chain | [2]; Bakken, Helgaker 2002 [4]; optking [5]; geomeTRIC [6] |
| first curvature | force constants from bond lengths | Fischer, Almlöf 1992 [7] |
| later curvature | BFGS from all earlier points, damped to stay positive definite | Broyden 1970 [8] (and Fletcher, Goldfarb, Shanno); Powell 1978 [9] |
| step | the best one of the quadratic model within a trust radius, by eigenvalues | Moré, Sorensen 1983 [10] |
| atoms from internal coordinates | iterated, with the metric BᵀB | [1], [2] |
| constraints | met exactly by every step; the model is that of the Lagrangian | [2]; Wang, Song 2016 [6] |
| minimum or saddle point | sign of the lowest curvature, from products of the Hessian with single directions | Lanczos 1950 [11]; Deglmann, Furche 2002 [12]; Sharada, Bell, Head-Gordon 2014 [13] |
| convergence | the thresholds of ORCA's LooseOpt, TightOpt and VeryTightOpt | ORCA manual |

The SCF starts from densities extrapolated over earlier geometries: see `src/hf/restart.rs`.

1. P. Pulay, G. Fogarasi, J. Chem. Phys. 96, 2856 (1992), 10.1063/1.462844
2. C. Peng, P. Y. Ayala, H. B. Schlegel, M. J. Frisch, J. Comput. Chem. 17, 49 (1996),
   10.1002/(SICI)1096-987X(19960115)17:1<49::AID-JCC5>3.0.CO;2-0
3. B. Cordero et al., Dalton Trans. 2832 (2008), 10.1039/b801115j
4. V. Bakken, T. Helgaker, J. Chem. Phys. 117, 9160 (2002), 10.1063/1.1515483
5. optking, https://github.com/psi-rking/optking (ideas and test cases, no code)
6. geomeTRIC: L.-P. Wang, C. Song, J. Chem. Phys. 144, 214108 (2016), 10.1063/1.4952956 (ideas and test
   cases, no code)
7. T. H. Fischer, J. Almlöf, J. Phys. Chem. 96, 9768 (1992), 10.1021/j100203a036
8. C. G. Broyden, IMA J. Appl. Math. 6, 76 (1970), 10.1093/imamat/6.1.76
9. M. J. D. Powell, Lect. Notes Math. 630, 144 (1978), 10.1007/BFb0067703
10. J. J. Moré, D. C. Sorensen, SIAM J. Sci. Stat. Comput. 4, 553 (1983), 10.1137/0904038
11. C. Lanczos, J. Res. Natl. Bur. Stand. 45, 255 (1950), 10.6028/jres.045.026
12. P. Deglmann, F. Furche, J. Chem. Phys. 117, 9535 (2002), 10.1063/1.1523393
13. S. M. Sharada, A. T. Bell, M. Head-Gordon, J. Chem. Phys. 140, 164115 (2014), 10.1063/1.4871660

## Decisions

- **The state is Cartesian.** Points are kept as positions, energies and gradients, and the model is made
  anew from all of them in the coordinates of the moment. So coordinates can change (an angle becomes
  linear, a contact opens) and nothing learnt is lost.
- **Everything is solved in 3N dimensions.** H = BᵀH_qB with the metric BᵀB: the redundant space, several
  times larger, is never diagonalized, and no generalized inverse has to decide what is redundant.
- **Constraints are coordinates.** They are part of the set, a step meets them exactly, and what remains is
  minimized in the directions they leave. Their forces are taken out of the gradient before it is
  distributed over the coordinates: in a redundant set they would appear as forces on all coordinates
  that change with the held one, and bend the model (the driven water hexamer stalled on that). A target is
  approached as fast as the trust radius allows; the energy may rise on the way.
- **A held torsion whose atoms fall in line is a failure**, not a result: it has no value there.
- **Stalls have remedies, in this order:** choose the internal coordinates anew and forget the model;
  Cartesian coordinates; those with the model forgotten. The report names the one that was needed.
- **A minimum is checked by default.** The full Hessian costs too much for a yes or no. With the
  optimizer's model as preconditioner, Lanczos needs some ten gradients at any size. A saddle point is
  left downhill along the direction found. Symmetric start geometries end at saddle points often enough.
- **A surface can say that a point is not its own.** Following an excited state, a step can end where no state is
  clearly the old one. Such a point does not enter the model, and a shorter step is tried. How often is up to the
  surface: it knows when shorter steps do not help.
- **Convergence of the geometry is separate from that of the SCF.** `verytight` is recommended before second
  derivatives, not enforced.
- **Bonds that changed are reported.** A bad start can fall into another molecule, properly converged.

## Not done, and why

- Loosely converged SCF in the first steps: no support in the literature; ORCA and Gaussian converge the
  SCF more tightly in optimizations, not less.
- Integrals reused between geometries: no established method.

## Later: transition states

Eigenvector following (Baker 1986; Bofill's update instead of BFGS) needs a model that may be
indefinite, a step that goes up along one mode and down along the others, and a first Hessian. The
parts for it are here: `Free` holds the eigenvectors of the model in the free directions, `minimum.rs`
finds the lowest mode, and `Surface::hessian` is where an exact Hessian enters (the check
of the minimum takes it if it is offered; Hartree-Fock does not offer it yet).

## Tests

`tests.rs` pins every behaviour on analytic surfaces and a cheap force field (`potential.rs`).
`limit_tests.rs` fails when the optimizer needs more geometries than recorded, free and with every kind
of constraint held and driven. `tests/geoopt.rs` optimizes with Hartree-Fock. The geometries and
their origins: `tests/geometry/README.md`.
