# Integral engine

The integral engine is a library, not a set of planner edges. Edges (ERI tensor, J/K builders,
density fitting, gradients, …) request integral batches from it and fold its cost estimates into
their own estimates.

## Rules

1. **Opaque.** Edges see what to compute (operator, shells, batch) and an estimated cost (time,
   memory). They never see or choose how the engine computes it.
2. **The engine selects the algorithm internally.** Per integral class, by a hard-coded,
   deterministic rule on structure and sizes (angular momenta, contraction degrees, batch size).
   Integral evaluation is standard; there is nothing problem-specific to plan. When some other
   code is found to be faster, the rule or the algorithm improves; that is all.
3. **Cost estimates are relative.** They only have to rank alternatives; they are calibrated on
   one reference machine. Memory estimates are absolute bytes.
4. **Shortcuts are edges.** Anything that pays off by reusing or sharing integrals across stages
   (e.g. one integral pass feeding J, K and a gradient) is a new edge in the planner graph, chosen
   where it pays off; the engine itself stays a pure function of its request.
5. **Small binary.** Generated straight-line code only where it is small (classes up to d);
   higher angular momentum uses compact generic algorithms.

## Current selection

| class | algorithm |
|---|---|
| all shells ≤ d | Head-Gordon–Pople: generated Obara–Saika recurrence (`vrr_gen.rs`), HRR on contracted integrals |
| any shell ≥ f | Head-Gordon–Pople with the generic, table-driven recurrence |

In quadruple-zeta bases the f-containing classes dominate, spread over many classes with ~1
primitive quartet each, and the vertical recurrence takes most of the time. For these
intermediate classes the matrix form of McMurchie–Davidson needs 10–20× the
floating-point operations of the recurrence (e.g. ~66k vs ~3k per (fd|dp) primitive quartet), so
it only pays off at high l with large batches. The next candidate is a compact one: the
recurrence compiled at run time into a per-class operation list (only needed intermediates,
reused slots) and executed across a batch of primitive quartets of one class.
