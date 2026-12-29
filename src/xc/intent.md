# Exchange-correlation functionals: intent

**libxc's definitions, as Rust.** A functional is what libxc says it is, parameters, thresholds and cutoffs included.
`tools/gen_xc.py` lets libxc's own code generator derive the pieces of a functional and their derivatives, and turns the
result into straight-line code (`kernels_gen.rs`, `names_gen.rs`; committed, under libxc's license, the MPL). argo needs no
libxc to build or run. `RELEASE` says which one it was.

**The code need not be libxc's, only its values.** The generator may rewrite as long as nothing cancels: it computes each
root and logarithm once, takes powers of reciprocals (which cannot overflow), and drops branches no density reaches. It
checks every kernel against libxc's code with 50 digits. libxc guards against large errors at the edges
(`log1p`, `expm1`, series); those stay, or are replaced by forms that are as good. New ideas for rewriting go into the
generator, not into its output.

**One energy density, no slots for exchange and correlation.** At each point there is one e, the weighted sum of all
components, and its derivatives; what a component describes is in its name and matters for messages only. Mixtures of
libxc (`hyb_gga_xc_pbeh`) are data: components, weights, share of exact exchange. Two functionals are equal if their
components are, whatever the input called them.

**Nobody pays for what they do not ask for.** Each order of derivatives has a function of its own, and so do closed
shells, open shells and triplets of closed shells. The last is the open-shell functional at equal spin densities,
worked out by the generator: about the cost of the closed-shell one, a third of the open-shell one. Closed-shell
results and triplet ones have the same places and enter the same formula (`mod.rs`), so that a response needs one code.

**e is an energy per volume**, unlike libxc's energy per particle, so it has no quotient at small densities and fits its
own derivatives. Points below libxc's density threshold are zero; a spin below it is raised to it, as in libxc.

**Groups of points, on any CPU.** Kernels work on `LANES` points at a time. `math.rs` has the elementary functions, from
additions, products and one division at most, written once; only the simplest operations are vector instructions, for
x86-64 and ARM, with plain loops for the rest. There is no parallel loop in here: callers have batches of points.

**To add a functional:** a line in `COMPONENTS` of the generator (or `MIXTURES`), its papers in `names.rs`, a line in
`tests/xc/run_pyscf.py`; the tests loop over all there are. A density threshold other than 10⁻¹⁵ has to become an argument
of the kernels first; the generator refuses it.

## On a grid (`matrices.rs`, `derivs.rs`, `plan.rs`)

**Two ways to the density, one way on from there.** From density matrices (points × near functions²) or from occupied
orbitals (points × near functions × occupied): which one is cheaper depends on the molecule and the basis set, so they
are separate edges (`ks.xc.*`), and `Work` tells what each will take. What follows is shared: every functional, its potential
as well as its kernel, ends in a field that acts on ρ and ∇ρ, and there is one routine for the matrix of a field. The
response has the same two ways; that from orbitals gives only the columns of V an orbital response needs, and forms
nothing that is quadratic in the near functions.

**E and V leave out the same.** Functions below a cutoff on a batch are left out of the density and of V alike, so V
stays the exact derivative of E, and the error of E is of second order in what is missing. The cutoffs of the accuracy
levels were measured, not tuned: far below the error of the grid for every molecule tried.

**Grids by measured errors** (`plan::spec`; the measurement is `xc_grids` in `matrices_tests.rs`). Near nuclei few
directions are enough; between atoms they decide the error. Cells are sized by the atoms (`Grid::sized`), without which
bonds of hydrogen to heavy atoms need several times the points.

**Smooth cells, so that grids can stay fixed in space.** Grids do not turn with the molecule, so results depend a little
on its orientation, mostly through the derivatives of the weights. `Grid::sized` therefore has Becke's boundaries,
squeezed to |ν| < 0.9 so that cells still end (`grid::Boundary`), not Stratmann's. The exchange grids are divided the same way.
Changes of the torsion's frequency over seven orientations (cm⁻¹; PBE, def2-SVP), at chemical accuracy and at
spectroscopic:

| boundary | H₂O₂ | CH₃OH | H₂O₂, spectroscopic | CH₃OH, spectroscopic |
|---|---|---|---|---|
| Stratmann, 0.64 | 1.8 | 2.0 | 0.18 | 0.56 |
| Stratmann, 0.8 | 3.3 | 4.0 | | |
| Becke, 0.7 | 1.0 | 6.8 | | |
| Becke, 0.8 | 0.4 | 2.3 | | |
| Becke, 0.85 | 0.2 | 1.2 | | |
| **Becke, 0.9** | 0.2 | 0.8 | 0.02 | 0.30 |
| Becke, 1 (never ends) | 0.5 | 0.9 | 0.20 | 0.31 |

So 0.9 was chosen by one frequency of two molecules. The errors of energies and electrons are an independent check. For
the nine molecules of the limits all are smaller than with Stratmann's boundaries, at the finest level ten times. For
the others energies are, too, but the electrons got worse: from 2.1e-5, 5.1e-6 and 3.1e-6 to 5.7e-5, 9.1e-6 and 6.8e-6
at the three levels. With Becke's own width of 1 energies of these are worse. The price: a tenth more points, and
many more boundaries at each. Nearly all cells that reach a point are hidden by the three atoms closest to it, which are
therefore looked at first; the time for dividing space (once per geometry) then grows with points times atoms in reach.
Gradients need the sum of the weights' derivatives only, each boundary once, and those far from their edge not at all:
what is left out is as small as what the cutoffs leave out of the energy. Second derivatives have none of the latter.

**E and the number of electrons do not depend on the cores to the last bit; V does to rounding**, as sums of matrices
of several cores do everywhere in argo.

**Kernels are evaluated once for many changes**, kept in memory or again in every pass, as the caller says.

**Derivatives by the nuclei are those of the sum over the grid, not of the integral** (`derivs.rs`). Points move with
their atoms and weights change, so gradients and second derivatives match finite differences to rounding on any grid, and
add up to zero over the atoms. Cutoffs are those of the energy.

**Moving functions first, moving points from them.** A point that moves is all functions moving the other way: what
functions change is worked out point by point, and the atom of the points gets the negative sum. Atoms without functions
or cells near a batch cost nothing.

**The potentials' derivatives are most of the work of second derivatives**: a matrix for every coordinate of every atom
near a batch. All else is made to cost no more than a few of them, which is why there is one way for matrices and
orbitals. They come coordinate by coordinate, as many in a pass as the memory allows; cores add to shared sums, so that
memory does not grow with the cores. Fields too weak to change an element by a hundredth of the cutoff are left out.
