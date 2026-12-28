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
