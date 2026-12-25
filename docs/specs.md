# Specs: the laws of this project

Each law is a short rule followed by its justification. These rules decide when details conflict.

## Purpose

**1. The goal is to be the fastest within the resources provided.**
Resources (cores, memory, disk, time) are constraints given by the user or the machine; wall time is
what we minimize. *Why:* "fast" is only meaningful relative to what the user can give us, and a
single objective keeps every design decision comparable.

**2. Be efficient across molecule sizes and kinds of systems.**
Small and large, closed- and open-shell, simple and difficult electronic structure. *Why:* no single
algorithm is fastest everywhere; covering the range is the reason for having several.

**3. One machine only.**
We parallelize within a single machine and never across machines. *Why:* this covers the
workstations and compute nodes we care about and avoids the complexity of distributed computing.

## What the user asks for

**4. The user states intent, not procedure.**
A request names the properties, the physical model and the accuracy. The energy is always
computed and need not be requested. *Why:* users care about the
answer, not about which algorithm produced it; intent is also what a person or an LLM can state
reliably.

**5. Property, physical model and treatment are separate choices.**
The property is what is wanted (e.g. an IR spectrum). The physical model is the one global level of
theory for the whole calculation (e.g. Hartree-Fock or a DFT functional, plus the basis set). The
treatment is how the property is obtained within that model (e.g. harmonic, or including
anharmonicity). *Why:* the same property can be obtained in different ways; keeping the axes apart
makes requests unambiguous and lets the solver combine them freely.

**6. One global accuracy level.**
The user may give a single overall accuracy level instead of individual thresholds. Levels are
named by intent: `spectroscopic`, `chemical`, `screening`. *Why:* a single
setting is easy to state and lets the code set every internal threshold consistently.

## How the work is done

**7. Opinionated by default.**
Without further input there is one answer and one way to get it, chosen by the code. *Why:* like a
code formatter, removing choices removes mistakes and makes results comparable.

**8. Keep alternative algorithms only while they have an edge somewhere.**
An algorithm stays if it is on the Pareto front for some size, kind of system or resource limit.
If it is never the best choice, delete it. *Why:* every alternative must earn its maintenance cost;
the code stays short and every path in it is worth running.

**9. Every algorithm estimates its cost before it runs.**
Each option reports a rough expected time and memory at the start of a calculation. *Why:* the
solver can only choose and combine algorithms if it can compare them beforehand.

**10. Plan first, then compute.**
Before any expensive work, a solver combines the available methods into a plan that fits the
resources and minimizes expected time. The plan is written to the output and executed right away.
`argo run` plans and computes; `argo plan` stops after planning and prints, as Graphviz text, every
algorithm that was estimated with its cost and the chosen plan (without an input, every algorithm
argo supports); `argo estimate` prints only the chosen plan's expected time, memory and disk. *Why:* every choice and its expected cost is visible and can be inspected later, and the
names used for steering can be looked up.

**11. Steering happens through the plan, and only there.**
Users who want control can force an algorithm, forbid an algorithm, or rerun exactly the plan of an
earlier calculation. A forced algorithm must be used, and no other algorithm connecting the same
nodes may be used. *Why:* one mechanism serves both the automatic default
and expert control, and a stored plan makes a calculation reproducible.

## Interface

**12. Simple, and accessible to LLMs.**
Inputs, outputs and messages are short, regular and self-explanatory. *Why:* much of the input will
be written or read by language models as well as people; simple interfaces serve both.

**13. Results are machine-readable; standard output is a progress report.**
The scalars and short lists of a calculation are written as JSON (the summary), everything larger as arrays
to a NumPy archive next to it, together with a log of what argo decided on the way. Only requested
properties are written. Both files are complete whenever they can be seen, and say from the start whether the
calculation is running, converged or failed. Standard output is human-readable and meant for following and
diagnosing how the calculation is going, not for delivering results. *Why:* programs and LLMs need one short,
structured place to read results from, which stays short for large molecules, while people watching a run need
a readable account of what is happening. Details: `src/output/intent.md`.

**14. Input is a TOML file that says what is wanted, never how.**
It names the model, the molecule and the properties. A field argo does not know is an error, and all errors are
reported at once with their places. *Why:* TOML is easy to write by hand, to diff and to generate, and programs
in every language can write it; a mistyped field that is ignored gives a wrong result without a word. Details:
`src/input/intent.md`.

**14a. The program documents itself.**
Fields, values, properties and results are declared once in the code; the reader, the messages and `argo docs`
are made from that. *Why:* a manual written separately describes another version sooner or later.

## Verification

**15. Every specified behaviour is pinned by a test.**
Each rule in this document and each behaviour decided for the code has a test that fails when the
behaviour changes. Test names state the behaviour they pin. *Why:* decisions survive refactoring and
new contributors, human or LLM, only if breaking them is noticed immediately.
