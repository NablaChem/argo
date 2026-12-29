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
- **A coarse grid can serve on the way to the solution** (`ks.grid.coarse`, `coarse.rs`). It is a route to the grid, not to
  the SCF: every SCF with every J and K takes it, and nothing after the SCF knows of it. The fine grid is asked near the
  solution, and the coarse one from there for what has changed since: the potential is off by what the grids answer
  differently to that change, so the fine grid is asked a second time at the solution, which it confirms. Converging on
  the coarse grid first and then on the fine one would take the fine one for about half of the iterations. The result is
  the fine grid's, energy, potentials and all, and so are its derivatives.
- **The coarse grid is the same for every accuracy level.** Its errors are taken out, and only have to be small enough
  that nothing is iterated twice. Where they are not, along a soft mode, the fine grid takes over after three refusals.
  Where a soft mode is known, from the analysis of the solution or of the one the SCF starts from, it takes over at once:
  the grids differ by more than the energy curves there, and the coarse one led to another of several minima (triplet ScH:
  3e-8 hartree apart, and forces were no slopes of the energies by 3e-6), in up to ten times the time.
- **Earlier Fock matrices get the correction, too**, when the fine grid is asked: DIIS would mix those of two functionals.

## Gradients of pure functionals

- **A gradient is that of the energy it comes with**: exact J has `ks.grad.exact`, whether the SCF got there with exact J
  alone or by way of a fit (`ks.scf.df_refined`), and fitted J has `ks.grad.df`. The derivatives of the functional are
  those of the sum over the grid of the SCF, with its weights, so that forces add up to zero and optimizations converge
  on any grid.
- **Exact J has two ways to its derivatives.** `ks.grad.exact` goes by quartets, as Hartree-Fock has to for K.
  `ks.grad.exact.hermite` takes the density in Hermite functions, as J itself: one contraction of R per pair of primitive
  pairs, for potentials of one order more than those of J, and then the derivatives of pairs of functions in these
  potentials, which is linear work. It takes about 1.7 builds of J, less than fitted J with a basis that has to fit K, too,
  and a small part of what quartets do (water/cc-pVQZ: a twentieth). Both have the same threshold and the same result, so either follows any SCF
  with exact J, and `ks.hybrid.grad.snk.hermite` has it next to K on a grid.
- **J and the functional are planned apart here, too.** The derivatives of the functional are an inner problem
  (`Kind::XcGradient`), with the density at the points from its matrix or from the orbitals.
- **Only what J needs.** Quartets are screened by J alone, fitted J takes one vector over the fitting basis and nothing
  per pair of orbitals, and the one-electron part is contracted at once (`one_deriv::first_contracted`): no matrix for
  every coordinate, which would be the largest thing in memory here.

## Hessians of pure functionals

- **One solver, two ways to J.** `ks.hess.exact` and `ks.hess.df` solve the response of the orbitals to all displacements
  together (`hf/cphf_block.rs`), as J and the functional are made for many densities in a pass: the integrals, the
  functions at the points and the kernel are the same for all of them. Solving for each displacement alone would make
  every one of them again.
- **The Hessian is that of the energy on the grid**, with its weights and points moving along: it is symmetric, and its
  rows add up to zero over the atoms on any grid. (The Hessian of PySCF leaves these terms out, so references are
  differences of gradients.)
- **The answers of the functional are an inner problem** (`Kind::XcResponse`), by the matrix of the change or by its
  orbitals, whichever is the cheaper. The kernel at the points is evaluated once and kept when it takes a small share of
  the memory, and in every pass otherwise. Nobody has to choose.
- **Only what J needs.** Fitted J is differentiated with one vector over the fitting basis and three matrices per atom,
  without an integral over orbitals; the response takes one J for each displacement whatever the spin.
- **What only the grid gives a curvature stays out of the response.** A degenerate open shell can turn at no cost, but for
  the grid, which holds it with a curvature of 1e-6. Its share in the force of a displacement is noise of the grid of
  about the same size, and dividing the one by the other would add noise to the Hessian. That share is below the
  residual at which the solver stops, so such a mode is never entered; a mode that a displacement really drives is, however
  soft. So the Hessian differs from the slope of the gradient by up to 1e-4 there, less than the grid is off by.
- **The response is iterated with the kernel of the coarse grid** (`ks.xc.response.*.coarse`), where the SCF has one. The
  Hessian is stationary in the solution κ_c of A_c κ = b if it is made with A of the fine grid, so it is off by the square of what
  the grids differ by only: up to 1e-7 hartree/bohr² for water and OH⁺. That takes the products κ_c·(A − A_c) κ_c of all
  solutions with each other, for which the changes of the density at the points of the fine grid are enough: half a pass,
  whatever the number of iterations. Taking residuals with the fine kernel and iterating on would take one or two whole ones.
- **The derivatives of the dipole are linear in the solution**, and off by the difference of the grids itself (2e-4 for
  OH⁺). So the responses to three fields are solved for with the others, in the place of the last atom's: the same
  products with these have what is missing. All this is in the solver for all displacements (`hf/cphf_block.rs`), for every
  kernel that says that it is approximate, with or without exact exchange.

## Hybrids

- **Any share makes a hybrid**: the weights of all components times their own shares, added up. A sum of zero is a pure
  functional, with its routes, however it was written; exact exchange alone is Hartree-Fock on the network of `ks`, which
  is tested to give the same energies. An edge says which functionals it can serve (`Edge::takes`), so no plan has a pure
  SCF with K left out.
- **The SCFs are those of Hartree-Fock with the functional next to J and K** (`Scf` in `hybrid.rs`), refinements
  included: what they do about errors of fits and grids is the same for any share of K. The functional is never
  approximated on the way, and costs one evaluation per iteration.
- **J and K together where one pass over the integrals gives both**, exact or fitted (`ks.hybrid.jk.*`), **and apart where
  nothing ties them**: seminumerical K shares nothing with J, so `ks.hybrid.scf.snk` has an inner problem for each
  (`Kind::Coulomb`, `Kind::Exchange`), and J is exact or fitted, whichever is faster. Hartree-Fock's own seminumerical
  route always fits J. J is built once for all channels, K for each: builds are asked for the densities of all channels at
  once (`JkFn`), and only the sum of their J counts.
- **Exact J with K on a grid is an energy model of its own** (`Repulsion::ExactSeminumerical`), as derivatives and restarts
  have to match it.
- **Fitted and seminumerical routes without a refinement refuse spectroscopic accuracy**, as with Hartree-Fock.
- **The criterion of the stability analysis is interpolated in the share** (`second_order::closed_gap`), and so is the
  likelihood of an analysis that estimates count with.
- **The grid of the functional and those of K are separate**: the energy of the functional is only as good as its grid, while
  K needs far fewer points, as its error is of second order and a coarser grid serves for small changes of the density.
- **The grids of K have atom-sized cells**, as that of the functional, for Hartree-Fock and hybrids alike. Their 30 radial
  points are too few for a boundary half-way to hydrogen: HBr was off by up to 2.9e-4 hartree, with a sign that depends on
  the distance, whatever the directions, and is by 1.3e-5 at every distance (issue #69). It takes 3 to 8% more points.

## Gradients of hybrids

- **They are those of pure functionals with K added** (`ks.hybrid.grad.exact`, `ks.hybrid.grad.df`): the functional, the one-electron part and
  the solvent are the same code. J and K are differentiated in one pass over the integrals, as neither is cheaper alone once
  the other is made, and J comes from the density of all electrons, whatever the reference.
- **A refined SCF ends at exact J and K**, so its forces are those of the exact ones, at every level.
- **K on a grid is differentiated apart from J** (`Kind::ExchangeGradient`), with the pairs of functions one by one or
  fused, and J exact or fitted as in the energy. The derivatives of points and weights are those of the grid object that
  the SCF had, whatever its cells are.

## Hessians of hybrids

- **They are those of Hartree-Fock with the functional next to J and K** (`ks.hybrid.hess.*`): the derivatives of J and K
  and the solver take the share from the solution, and the functional's derivatives at a fixed density are the same code
  as in a solvent. What is new is planned here: the functional's answers are an inner problem, as for pure functionals,
  and J and K get the memory that is left next to them.
- **Only the solver for all displacements together.** Its rivals of Hartree-Fock save time or memory in J and K, but ask the
  functional for far more answers, which cost more than that: no plan would take them.
- **K on a grid goes with the Hessian of pure functionals**, not with Hartree-Fock's: J is all that one makes, and the
  derivatives of K and its response come on top, from the code of `hf.hess.snk.block`. The grid brings its cells along,
  so those of hybrids need nothing of their own.
- **Next to K on a grid J is fitted.** With exact J there is no case for it: it took 1.4 to 7 times as long as the best
  of the others by the estimates, from water to penicillin, in minimal to triple-zeta basis sets.
