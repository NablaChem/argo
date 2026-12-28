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
