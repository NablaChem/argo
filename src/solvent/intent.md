# Solvent: intent

**A solvent is a continuum, by the SMD model** (Marenich, Cramer, Truhlar 2009): the polarization of a dielectric around
the molecule (IEF-PCM), and an energy per area that the solvent can reach (CDS). Written from the papers; PySCF serves
only as reference (`tests/solvent`). The names and descriptors of the solvents are those of the Minnesota Solvent
Descriptor Database (`data/solvents.txt`).

**Everything is smooth in the positions of the atoms.** The points of the cavity are Gaussian charges, and fade out where
another sphere covers them, so that energies have derivatives of any order. The areas of CDS are sums over the same kind
of points. The authors' code has the exact areas instead; the sums change the energy by about 0.02 kcal/mol
(what is left between 590 and 770 points; those of two spheres are within 0.2 % of the exact area).

**One matrix for energy and response.** Q, from potentials to charges, is the symmetric part of the equations' solution.
Energy, Fock matrix and derivatives all follow from ½ Vᵀ Q V, so they fit together to the last digit whatever the
number of points. (Without that, charges and energies are off by different amounts on a finite surface.) The dielectric
constant is only in one factor of Q: static (ε) for what the solvent has time to follow, optical (n²) for electronic
excitations and light (`Speed`).

**The reaction field is one node, made once per geometry** (`ReactionField`). It holds the surface, what the nuclei do to
it and CDS, and offers products only: potentials of densities, charges of potentials, matrices of charges, potentials of
products of orbitals (for dense matrices over excitations, through the low rank of the surface). Its shape says what each
of these costs and how much memory they take, so that the edges that use it can say what they cost. `Solved` keeps the
parts of Q V that derivatives need, `Cavity::covering` the derivatives of the points' areas, `surface::radial` those of
their interactions, and `Coulomb::at_sites` those of the electrons' potential.

**The SCF sees a matrix and a response.** What the nuclei do to the solvent joins the core Hamiltonian, what the density
of all electrons does joins J, once per iteration, whatever makes J and K and whatever the reference; so every SCF route,
stability analysis and second-order step has it from the same few lines (`hf/determinant.rs`, `hf/orbitals.rs`). J and K
as they are built, kept and refined stay those of the electrons alone. The solution carries the reaction field, and its
shape the memory, so what is made of it needs no input of its own.

**Derivatives are those of forms.** Energies, relaxed states and derivatives of responses are all sums of V_iᵀ Q V_j, so
there is one routine for sums of them in any densities at fixed densities (`gradient.rs`), linear in every V. It takes one
pass over the pairs of points, for S and G together, and two over points and function pairs: with the density in Hermite
functions for the points' motion, and with the charges' potential in Hermite functions for that of the basis functions
(`integrals/coulomb/centers.rs`). It keeps vectors over points and function pairs only, so it fits next to any gradient.
What it needs of the integrals is made on the way even where they are kept. The derivative of a point's area is never
divided by the area: points that fade out give what they should, also with charges from iterations.

**Second derivatives are first derivatives once more** (`hessian.rs`). The equations of the first ones are differentiated
and solved for every coordinate, some at a time, with the same solver; nothing but vectors over the points is kept per
coordinate. The pairs of points take one pass (`surface::moved`). With the derivatives of the charges come those of the
Fock matrix, given out one coordinate at a time. A Hessian route makes all this first, then its own part, and has the
solvent in every build of its response, or, if it solves with a matrix over pairs of orbitals, Xᵀ Q X in it, of the rank
of the points (`hf/hess_solvent.rs`).

**The points turn with the molecule** (`orientation.rs`), as its results must not depend on how it stands in space, while a
grid of points about each atom is only as symmetric as a cube. With points that keep their directions in space the bend of
water would vary over 1796 to 1801 cm⁻¹, at every number of points up to 590, as the second derivatives of the switching
function are large, and a molecule would feel a torque. The grids of all spheres stand alike, and how they stand is a
function of the nuclei alone, in two steps that are kept apart since no single rule can be both unique and smooth:

- *How they stand at a reference geometry* has to be the same for every copy of the molecule, turned, moved or mirrored; it
  need not be smooth. The axes are those of the second moments of the positions, all atoms counting alike, if all three are
  clearly apart (3 % of the largest); else with nuclear charges as weights; else the one axis that is apart, and the atom
  furthest from it. If all three moments agree, they are the axes of a cube that has four equal atoms at every other corner
  (tetrahedra, which so keep their whole symmetry on the surface), or else the furthest atom and the next one. Ties are
  broken by element, height and the distances to all atoms, and what is left are equivalent atoms, or nearly so. Linear
  molecules have their axis, any azimuth about it being the same by symmetry; an atom has no direction, nor needs one. Order
  and signs of the axes do not matter: the grids have the symmetry of a cube, inversion included, so mirror images have the
  same energy to the last digit.
- *How they follow the atoms from there* has to be smooth, or there are no derivatives, and must turn exactly as the
  molecule does. It is the rotation that puts the reference on the atoms best (least squares, all atoms alike; Kabsch 1976,
  Horn 1987), which has derivatives of any order as long as it is unique. For a linear reference it is the shortest rotation
  of its axis. The axes of the moments themselves do not do for this: they swap, and spin at any rate, where two moments
  meet, so every symmetric top would have wrong frequencies.

**Every calculation is its own reference,** so geometries that are nearly symmetric are no worse than others: a small
displacement never moves the grids by a large angle, whatever the first rule had to decide. (Ammonia, ammonium and
water with atoms off by 1e-6 to 3e-2 bohr: frequencies within 4 cm⁻¹ of the symmetric ones.) Between
two geometries the first rule may jump, and the energy with it by the error of the points; so what compares geometries,
differences for derivatives and Raman spectra, has to keep the first one (`Molecule::keep_frame`), and an optimization does,
too (`geometry.rs`). Far from the reference, where the best rotation is hardly unique (an atom has crossed over, or a linear
molecule has bent by more than some 0.3 bohr), the geometry reached becomes the new one (`Orientation::worn`), and the
optimizer forgets its last energies. So it does where an optimization has converged: the grids stand anew as for a molecule given
with this geometry, and it goes on, a step or two, unless they stood so already. The end is thus a minimum of the energy that a
calculation on the final geometry gives, and its frequencies are at a stationary point.

**Derivatives include those of the rotation,** first and second, in the code all routes share. What depends on points and nuclei
only is the same whether the grids turn or the molecule turns the other way, so its derivatives with grids at rest are enough:
the torque they leave goes into the slopes of the rotation (`Orientation::turn`, `turn_second`). The electrons' potentials get
the torque at the points explicitly, three more columns next to the atoms', and the same for the Fock matrix. So gradients have
no torque, whatever the points: rotations have no curvature beyond what the forces give, to 1e-8 hartree with converged
solutions. The cost of no route changes.

What is left as a molecule turns is what the solvers leave (nine molecules and ions, 110 points):
energies 1e-11 hartree, frequencies 1e-2 cm⁻¹, shieldings 1e-2 ppm. With a grid for exchange it is the change
that grid makes without a solvent. The error of the points themselves is still there, the same for every orientation:
another number of points gives a bend that differs by a few cm⁻¹, by 20 for the cation of water (302 and 590 points). For checks: the third derivatives of the switching function have jumps, so
differences of gradients need steps of 1e-3 bohr or less.

**Responses to fields are those of the energy in the solvent** to a uniform field on the molecule alone, for which the
solvent has all the time it needs (static dielectric constant). The solvent stands beside J in every product and
potential, to first and second order, by the same lines on every route (`Orbitals::add_solvent`), for three densities at a
time; nothing in `prop` knows of it. There is no correction for the field in the cavity: that would be a factor for
comparisons with measured macroscopic values, not a part of the derivatives.

**Derivatives of polarizabilities are forms, too** (`hf/polarizability_derivs.rs`): V[D]ᵀ Q V[D^ij] + V[D^i]ᵀ Q V[D^j] with the
densities of all orders in the field, six forms in ten potentials in one call, on every route the same. The numerical
Raman routes hand the solvent on to their polarizabilities, and the reaction field to their SCFs in a field. Errors of the
former stay quadratic in the step, as polarizabilities bend with the surface's second derivatives, which are continuous;
only the factor is larger, so the steps are shorter (0.002 bohr at spectroscopic accuracy instead of 0.01).

**Excited states are vertical, and see the fast half of the solvent only** (`hf/excited/solvent.rs`). Orbitals and their
energies are those of the ground state, in equilibrium; the change of the density that goes with an excitation is answered
with n² (linear response): 2c Xᵀ Q X in A + B, nothing in A − B and in triplets of closed shells. Whole matrices get it as a
product of the rank of the points, products with trial vectors as one more matrix over the functions, for all routes from
the same lines. The speed is part of what is asked for (`Wanted::speed`), as states in equilibrium, for their gradients,
need ε. The factors for n² are given up at the end, so the reaction field takes no more memory afterwards than its shape
says. The points of the surface split degenerate states by up to 8e-5 hartree, so in a solvent states within 1e-4
belong together (`Excited::same`), as they do on grids.

**Light meets a molecule in equilibrium, and the fast half of the solvent** (`hf/excited/dynamic.rs`): the response has the
A + B of vertical excitations, by the same lines, so rotation and circular dichroism are the sum over all of these states, at
every wavelength. No factor for the field of light in the solvent (Lorentz's, say): the results are for the vacuum's field
at the molecule.

**A magnetic field changes the functions, not the charges** (`hf/magnetic.rs`). The density changes by an imaginary
antisymmetric matrix, which has no potential, so the solvent does not answer. But London orbitals change their products,
and these are in the potential of the charges that nuclei and electrons have induced at rest: one more one-electron integral,
made for all charges at once from the potentials at Hermite functions of one order more (`Coulomb::moments_of_charges`).
With it the rotation does not depend on the origin, though the ground state has ε and the response n², and neither do NMR
shieldings: their equations (`hf/excited/magnetic_response.rs`) have A − B alone, so nothing of the solvent but the orbitals
and this integral.

**NMR shifts in a solvent are counted from compounds in solvents of their own** (`data/nmr-references-in-solvents.txt`),
fixed for each compound: a shift is a difference of two samples, and the reference is the same sample whatever the other one
is in. The choice between this table and that of the gas phase is made with the input (`Request::given`), so what makes the
shifts knows no solvents. Equivalent nuclei have shieldings that differ where the molecule has a symmetry that the grids,
those of a cube, do not have: by up to 0.4 ppm for oxygen in nitrate with 110 points, by nothing in tetrahedra. That is
more than between different carbon atoms at times. So signals are not grouped by a wider limit for all nuclei, but by one for those
whose distances to all atoms agree.

**The surface an excited state is optimized on is that of a solvent in equilibrium** (`hf/excited/{relaxed,gradient}.rs`): the
orbitals respond to moving nuclei with ε, so the excitation has to have it too, or energy and gradient would be of two
surfaces. The solvent's part of the energy, ground state included, is one form in three potentials, those of the ground
state, of the difference of the densities and of the transition; it stands beside J in the response of the orbitals. A state
with n² has no gradient here and is refused. After an optimization the spectrum is vertical again, so the same state has two
energies, and is found in it by its overlap (`geometry.rs`).

**A rotation of the orbitals that costs nothing gets a small curvature from the surface,** of either sign: ω² up to 2e-7 for
a hole in one of two orbitals of the same energy (OH, CH, HF⁺ in water, 110 points). In a solvent |ω²| < 1e-6 is no state.
In the response of the orbitals the hole follows the nuclei where the curvature is positive, as the solution does; where it
is negative (the SCF cannot tell), it stays. The grids do not turn with the hole, which may start anywhere about the axis.

**The solvation free energy is a property on request,** since it takes a second SCF. That one is planned without the
solvent (`PlanCtx::subplan_in_gas_phase`), with the integrals of the first and from its density.

**Routes.** The equations are solved with factors of the matrices (memory of points², time of points³, once) or by
iterations that keep nothing; the integrals are kept or made as the density comes. The planner chooses among all four
by size and memory.

| step (one core) | dense | iterative | kept | direct |
|---|---|---|---|---|
| gly4, cc-pVDZ, 4102 points: make it | 1.9 s | 0 | 2.9 s | 0 |
| charges of one potential | 0.03 s | 4.5 s | | |
| one potential, or one matrix from charges | | | 0.07 s | 0.7 s |

The gradient takes some three potentials of the direct kind and the charges of one potential (naphthalene, cc-pVDZ, 2348
points: 0.7 s).

**Points.** RMS deviation of the polarization energy of the ten reference cases from the converged one over five
orientations of the grids about each molecule (kcal/mol):

| points per sphere | 50 | 110 | 194 | 302 | 434 | 590 | 770 |
|---|---|---|---|---|---|---|---|
| water in water (−9.4) | 0.21 | 0.079 | 0.038 | 0.020 | 0.010 | 0.004 | 0.0001 |
| ammonium in water (−84.8) | 0.50 | 0.23 | 0.13 | 0.071 | 0.034 | 0.016 | 0.002 |
| acetonitrile in itself (−6.7) | 0.029 | 0.010 | 0.010 | 0.005 | 0.002 | 0.001 | 0.001 |
| silyl phosphate, 2−, in water (−86.6) | 1.9 | 0.79 | 0.36 | 0.19 | 0.10 | 0.038 | 0.001 |

Hence 110 points for `screening`, 302 for `chemical` and 590 for `spectroscopic`: each step costs 7 or 4 times the
memory of the factors. CDS has 590 points at every level.

**Choices where sources differ.**

- Bromine (2.60 Å) and iodine (2.74 Å) have the radii of Engelage et al. (2018), as in PySCF, not the original 3.06 Å and
  none. Iodine has no surface tension of its own, only carbon next to it.
- Elements without SMD radii have those of van der Waals (Bondi, Mantina), and 2.0 Å without any. A warning names them.
- For the same points and descriptors CDS equals PySCF's to 1e-12 hartree. Three of PySCF's descriptors are not those of
  the database, whose values argo has: ψ of 1,2-ethanediol is 0, β of pentanal 0.45, n of dimethyl sulfoxide 1.4170.

**Known limits.**

- No other program has Raman activities, optical rotation, NMR shieldings or gradients of excited states in SMD. These are
  checked against differences of energies and responses, sums over states, other origins and among the routes.
- The vertical states have linear response only: nothing answers to the changed charges of the state itself.
- Where the hole of a radical can turn at no cost, the second-order SCF may not converge
  ([issue 54](https://github.com/NablaChem/argo/issues/54)); it says so.
- The grids for exchange do not turn with the molecule ([issue 55](https://github.com/NablaChem/argo/issues/55)). What seminumerical
  routes give changes as much with the orientation as in the gas phase.
- To plan many properties at once takes seconds, as every route is tried with every reaction field.
