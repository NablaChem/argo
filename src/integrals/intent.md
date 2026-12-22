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
| any shell ≥ f | Rys quadrature (`rys.rs`) for [e0\|f0], HRR on contracted integrals |

Potential integrals at grid points (`potential.rs`): primitive pairs within 10⁶ of the cutoff in
single precision, by generated Obara–Saika code (`potential_gen.rs`) for la ≤ 3, la + lb ≤ 5;
everything else by one table-driven kernel. Generating the double-precision code as well would add
50 kB and no speed: too few primitive pairs need it.

Measured per class on benzene (cc-pVTZ, def2-TZVP, cc-pVQZ), single core: the generated
recurrence beats Rys on every class up to d by 10–50%; Rys beats the generic recurrence it
replaced on every class with f or higher by 2–7×. Generated code for f classes would be about 20%
faster than Rys there, but not small (rule 5).

Shared by both: contraction over the non-zero coefficients only (general contractions are
sparse), primitive quartets skipped below a Schwarz bound of 1e-15, horizontal recurrences and
spherical transforms once per shell quartet for all contraction pairs, and fused multiply-adds
(argo requires FMA; on x86-64 that is x86-64-v3).
