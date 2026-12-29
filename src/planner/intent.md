# Planner: intent

The planner finds the cheapest way to compute what the user asked for, within the resources
provided, before any expensive work starts.

## Model

- **Nodes are information.** The molecule, the overlap matrix, the core Hamiltonian, the
  two-electron integrals, a density, converged orbitals, an energy, an IR spectrum.
- **Every node has a shape.** The shape is what is known about the information before it is
  computed: sizes, storage form, number of significant elements, sparsity, accuracy.
- **Edges are algorithms.** An edge consumes one or more input nodes and produces one output node.
- **Every edge has a cost model.** Given the shapes of its inputs, it predicts its time and memory
  and the shape of its output, or reports that it does not apply.
- **The given nodes** come from the input (molecule, basis). **The target node** is the requested
  property.
- **A plan** is a set of edges that produces the target from the given nodes. Its cost is the sum
  of its edge costs, with every node computed once even if several edges use it.
- **The planner** returns the cheapest plan whose memory fits the resources.

Output shapes are what make choices interact. A screening edge predicts how many integrals survive;
every edge downstream computes its cost from that number. Whether screening makes a different
algorithm faster follows from the cost models and is not coded by hand.

```
basis ──[ints.eri.s8.hgp]──→ ERI{stored, n⁴/8 values}                 ──[hf.jk.s8]─────→ J,K
basis ──[ints.eri.direct]──→ ERI{direct, significant pairs, kept share} ──[hf.jk.direct]─→ J,K
basis + aux basis ──[ints.eri.df]──→ ERI{fitted, pairs × naux values}  ──[hf.jk.df]─────→ J,K
molecule + basis + aux basis ──[ints.eri.df.grid]──→ ERI{fitted J, grids for K} ──[hf.jk.snk]────→ J,K
```

`argo plan` draws the whole network; `argo plan <input>` draws what the planner estimated for one
request (see *Inspecting the graph*); `argo estimate <input>` prints only the chosen plan's cost.

## Rules

**Multiple inputs.** Edges may need several inputs (a Fock build needs integrals and a density), so
the graph is a hypergraph. Shared nodes count once in the cost of a plan.

**One energy model per plan.** J/K builds define the energy: exact, fitted, seminumerical (fitted J, K
on a grid), or exact J with K on a grid (hybrids only). Integrals, J/K and the SCF result carry it (`Shape::model`), and a derivative edge takes only
the results of its own model, so no plan pairs the derivatives of one energy with the orbitals of another.
The executor checks that every value has the model that was planned. Derivatives of the seminumerical
energy also need the SCF on a finer grid (`EriShape::derivatives`): a variant of `ints.eri.df.grid`, which
their edges ask for, and which then costs the SCF of that plan more.
**Networks of a theory.** The edges of Kohn-Sham (`ks`) are others than those of Hartree-Fock (`hf`), and the input
decides which of the two networks there is (`crate::edges`); integrals, solvent and what follows from a density are in
both. The functional is an input (`Kind::Functional`) and part of the energy model, next to the repulsion. An edge
may serve some functionals only (`Edge::takes`: those with exact exchange, or those without). The planner
refuses every value of another functional than the one given, or of any where none is: no list of edges can answer a
request with the energy of another method.

Calculations at several geometries that make one surface fix the model (`Planner::with_model`); the
algorithms are still chosen anew at every geometry.

**No gas phase in solvent.** With a solvent among the given nodes, an edge that makes an energy, a response or a
derivative (`Kind::feels_solvent`), or that computes such things inside, is used only if it says what it needs to take
the solvent into account (`Edge::inputs_in_solvent`; by default it refuses). So a new edge cannot pass a result of the
gas phase for one in solvent by forgetting about it. Edges to properties are the same in both. An inner step that is meant
to be without the solvent is planned with `PlanCtx::subplan_in_gas_phase`.

**Densities as given nodes.** An SCF starts from a Density. A walk over geometries gives one made from
earlier solutions (`src/hf/restart.rs`), whose shape promises fewer iterations: the planner then weighs the
routes for a short SCF, where an expensive setup pays off less.

**Search over states.** The best plan is the cheapest set of edges that makes all targets, with shared nodes counted
once, so not a shortest path. The search goes through the kinds, inputs before outputs. Of all ways to
the same state, the shapes that later steps can still use, it keeps only the cheapest. The work grows with the number of
kinds times the number of states, and few values (integrals, SCF, reaction field) are used by many steps, so there are few
states: another property adds to the work instead of multiplying it. Energy models are parts of the shapes, so routes of
different models never merge. An edge is estimated once for the same input shapes. Peak memory does not add up, so it is
looked at in a second search, only if the fastest plan does not fit. See `search.rs`.

**No cycles.** Iterative procedures (SCF, CC amplitude equations) are composite edges. Their cost
is the cost of a sub-problem solved by the same planner (for SCF: J and K from the integrals and a
given density), multiplied by the expected number of iterations. The inner choice therefore depends
on the shapes produced outside the loop.

**Parameters are edge instances.** An edge with a parameter (a screening threshold, a block size)
registers one instance per allowed value. The global accuracy level (spectroscopic, chemical,
screening) determines which values are allowed.

**Cheap probes are allowed.** Planning may compute information that is cheap and much better than
an estimate, such as Schwarz-screened shell pairs (O(n²)), to obtain the number of significant
integrals. Probes become part of the shapes of the given nodes (`Shape::Basis` carries the screened
pair work), so every cost model sees the same numbers.

**Planning takes less than 0.1 s, for any input.** Estimates only have to rank the routes and give a rough
time. No probe may build or diagonalize a matrix of the basis size or evaluate a grid: what would need
that is guessed from the geometry and the exponents (as `eri_grid::refined` does). The one exception is the
disk: only if nothing fits in memory, its speed is measured once (`machine::disk_speed`, about 1 s on a hard
disk), since a shorter probe would time the caches. A slow disk is not refused, it only makes plans expensive.

**Only cost models are called.** The planner walks back from the target and calls `estimate` with
predicted shapes. It never runs an algorithm to find out its cost.

## Code

```rust
pub enum Kind  { Molecule, Overlap, Hcore, Eri, Density, Jk, Orbitals, Energy /* … */ }
pub enum Shape { Mat { n: usize }, Eri(EriShape), Orbitals { nmo: usize, nocc: usize } /* … */ }
pub enum Value { Mat(Mat), Eri(EriStore), Orbitals(Orbitals), Scalar(f64) /* … */ }

pub trait Edge {
    fn id(&self) -> &'static str;
    fn inputs(&self) -> &'static [Kind];
    fn output(&self) -> Kind;
    /// The inputs with a solvent around the molecule; None: the edge cannot be used then.
    fn inputs_in_solvent(&self) -> Option<&'static [Kind]> { /* None if a solvent matters */ }
    /// Kinds a composite edge plans in inner sub-problems (SCF: Jk). Default: none.
    fn inner(&self) -> &'static [Kind] { &[] }
    /// Predicted cost and output shape for the given input shapes; None if not applicable.
    /// Composite edges plan their inner steps with ctx.subplan(target, given, repetitions).
    fn estimate(&self, inputs: &[&Shape], ctx: &mut PlanCtx) -> Option<(Estimate, Shape)>;
    /// Composite edges run their inner steps with ctx.run_sub(target, given).
    fn run(&self, inputs: &[&Value], ctx: &mut RunCtx) -> Result<Value, String>;
}
```

- **Kinds are a closed enum.** A new kind of information is rare and deliberate.
- **Edges are trait objects in explicit lists.** A new algorithm is one file plus one line in a
  list. No reflection and no registration by linker tricks.
- **One module per method.** `hf/mod.rs` contains `pub fn edges() -> Vec<Box<dyn Edge>>` with
  every edge that can take part in Hartree-Fock, including the composite SCF edge. It shows in one
  place what HF can be made of; the planner decides which path is taken. `crate::edges()` joins the
  lists of all modules and is the single source of truth for what argo supports.
- **Inner kinds are declared.** A composite edge lists the kinds it plans in sub-problems, so the
  network can be drawn without calling cost models. Planning an undeclared kind is a bug and
  panics.

## Steering, replay and output

- **Plan output:** the chosen edges with their estimates are printed before execution and written
  to the result JSON.
- **Force:** a forced edge must be used, and no other edge connecting the same nodes may be used.
- **Forbid:** an edge id is removed from the graph before planning.
- **Replay:** a stored plan fixes every edge and parameter.
- **Pareto check:** estimated edge costs are compared with measured ones. An edge that is never on
  a winning path is deleted.

## Inspecting the graph

`argo plan [input]` prints Graphviz text to standard output and computes nothing. Rendering is
left to Graphviz (`argo plan in.toml | dot -Tpdf -o plan.pdf`); argo does not link it.

- **Without input: the network.** Every edge of `crate::edges()` and every kind it consumes,
  produces or plans inside. Kinds no edge produces are inputs, drawn darker. Node names are the
  edge ids and kind names used by steering.
- **With input: the estimated graph.** The planner solves the request while recording every cost
  estimate it makes. Each estimated edge is drawn once per place (top level, or inside the
  sub-problem of a composite, drawn as a cluster). Its label lists the outcomes: the cost
  (`time · memory`), *not applicable*, or *exceeds memory*. When the outcome depends on which
  algorithm produced an input, the line names those producers (`via ints.eri.direct: …`);
  producers that do not change the outcome are omitted, and identical lines merge. The chosen plan
  is bold and green, and among several lines the chosen one is marked. A request without a plan is
  still drawn, so it shows why, and the command fails.
- **Tracing never changes the plan.** Recording is off unless requested and does not alter search.
