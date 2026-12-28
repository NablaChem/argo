# Kohn-Sham: intent

The energy is that of a density with a functional for exchange and correlation, and a share of exact exchange (none for
the pure functionals, where K is never built). Which functional is the user's question; how it is integrated and how J
and K are made is argo's.

## Decisions

- **A network of its own.** Edges that depend on the functional are here (`ks.*`), those of Hartree-Fock in `hf`, and
  `crate::edges` gives the planner one of the two. So neither has to ask which method it serves, and Hartree-Fock does no
  work for functionals.
- **One code for what is the same.** The SCF iteration, stability analysis, second-order steps, response equations and
  derivatives of J and K are those of `hf`, with the functional next to the solvent. Two copies would drift apart.
- **The functional is part of the energy model** (`planner::Model`): no plan, restart or optimization mixes two.
- **The potential is made from the full density in every iteration**, never added up from its changes as J and K are: E_xc
  is no quadratic function of the density. For the same reason the change of the energy in a second-order step has a
  term of its own for the functional.
- **Orbitals belong to the density, not to the order of the energies.** The lowest determinant of a functional without
  full exact exchange may have an empty orbital below an occupied one. Such a solution is kept, with a warning, and its
  orbitals are those that the density occupies. Hartree-Fock fills from below, as its lowest determinant always does.
- **The gap below which stability is checked depends on the share of exact exchange**: gaps of pure functionals are those
  of excitations themselves, and almost every solution would be checked at the gap of Hartree-Fock.
- **What has no functional yet refuses one** (`ScfResult::without_functional`): properties and excited states would
  otherwise be those of a mixture of methods.
- **Derivatives are those of the energy on the grid of the SCF**, with the grid moving along, so a functional's gradient,
  second derivatives and kernel come from the one `XcField` that the solution carries. The routes of `hf` for J, K and the
  response take it from there; without exact exchange they make nothing for K.

## Pure functionals

- **J and the functional are planned apart.** Without K nothing ties them together: an SCF has two inner problems, J
  (`Kind::Coulomb`) and the potentials of the functional (`Kind::Xc`), and each gets the edge that is the fastest for it
  with the molecule, the cores and the memory at hand.
- **J is built once for all electrons**, whatever the reference, and from changes of the density, fitted or not: without K
  no density has to be factorized, so a fit takes changes of any sign. That is why `ks.ints.df` keeps the three-index
  integrals as they are: the factor of the metric that K needs takes most of the time of `ints.eri.df`, and J nothing of it.
- **The refined SCF goes on from exact J with fitted changes.** Of the exact J of a density near the solution on, the
  error of the energy is of second order in that of the fit (`Determinant::energy`), and so small that a second exact
  build confirms the solution. The functional is never approximated on the way: its cost is that of a few more iterations.
  Along a soft mode the energy can curve less than the fit is off by, and then fitted changes lead nowhere, however many
  exact builds follow. So every exact build also corrects the fit, for the change of the density it was made for
  (`Missed`, the secant condition): that takes no further build.
- **Fitted J alone refuses spectroscopic accuracy**; the refined SCF has no error of a fit, and takes part at every level.
- **The grid is one per accuracy level and calculation**, an input like the integrals (`Kind::XcGrid`), so that every
  build and the kernel are those of one function of the density.

## Gradients of pure functionals

- **A gradient is that of the energy it comes with**: exact J has `ks.grad.exact`, whether the SCF got there with exact J
  alone or by way of a fit (`ks.scf.df_refined`), and fitted J has `ks.grad.df`. The derivatives of the functional are
  those of the sum over the grid of the SCF, with its weights, so that forces add up to zero and optimizations converge
  on any grid.
- **J and the functional are planned apart here, too.** The derivatives of the functional are an inner problem
  (`Kind::XcGradient`), with the density at the points from its matrix or from the orbitals.
- **Only what J needs.** Quartets are screened by J alone, fitted J takes one vector over the fitting basis and nothing
  per pair of orbitals, and the one-electron part is contracted at once (`one_deriv::first_contracted`): no matrix for
  every coordinate, which would be the largest thing in memory here.
