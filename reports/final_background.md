# Background slides for the final presentation (draft text and appendix)

Figures, all in `reports/figures/final/`:
- `unit_cells.png`: five catalog lattices, each a 2 × 2 × 2 tiling of one unit cell, with that cell outlined. Each is
  labelled with its family, average connectivity Z and normalized Ex. Single-cell images are in `cells/`.
- `cost.png`: CPU time to compute the 17,087-cell catalog with the GNN and with solid FE (Appendix A).

Scripts: `scripts/render_unit_cells.py`, `scripts/time_gnn_inference.py`, `scripts/time_fe_voxel.py`,
`scripts/make_final_figures.py`.

---

## Slide A: Architected strut lattices

**Title:** Architected lattices: stiffness set by topology, not only by density

- A strut lattice is a periodic tiling of one unit cell: nodes joined by slender bars of a single base material
  (picture: `unit_cells.png`).
- Its homogenized elastic response is a 6 × 6 stiffness matrix in Voigt notation. For the orthotropic cells
  considered here it is fixed by nine constants:
  - three Young's moduli Ex, Ey, Ez;
  - three shear moduli Gyz, Gxz, Gxy;
  - three Poisson couplings.

  The surrogate predicts all nine.
- At equal relative density, topology alone changes the stiffness by orders of magnitude.
  - The simple cubic cell (Z = 6) is stretch-dominated along its struts: Ex = 3.3 × 10⁻³ Es at ρ̄ = 0.01.
  - The body-centred cell (Z = 8) carries the same load in bending: Ex = 9.2 × 10⁻⁶ Es, 360 times less.
  - In Lumpe and Stankovic's scaling law E/Es ∝ ρ̄ⁿ, n = 1 is stretch-dominated and n = 2 bending-dominated [1].
- The catalog of Lumpe and Stankovic [1] derives 17,087 unique unit cells from crystal networks. It reports each
  cell's homogenized properties, computed with periodic boundary conditions at ρ̄ = 0.01 and Es = 1 MPa,
  νs = 0.3.

*Speaker note:* the Z label is the average nodal connectivity. Maxwell's counting gives Z ≥ 6 as a necessary, but not
sufficient, condition for rigidity of a periodic beam structure [1]. That is why connectivity alone does not
predict stiffness, and why the learning problem is non-trivial.

## Slide B: Graph neural networks

**Title:** A lattice is a graph, so the surrogate is a graph neural network

- **Encoding.** Each lattice becomes a periodic graph.
  - Nodes are the joints. Copies of a joint on opposite cell faces are merged into one node, and each node
    carries its coordination number.
  - Edges are the struts. Each carries its length, its direction n, and the dyad n⊗n, the term through which a
    strut's axial stiffness enters the effective stiffness tensor.
  - Struts that cross the cell boundary connect to the neighbouring cell's copy of a node, so the graph
    describes the infinite lattice rather than one isolated cell.
- **Message passing.** Each layer updates every strut from its two end nodes, then every node from the sum
  of its struts. After k layers a node has seen its k-strut neighbourhood: local connectivity, strut angles and
  loops.
- **Readout.**
  - Mean and max pooling over the cell give one vector per lattice. Pooling by sum is avoided, so the result
    does not depend on how large a cell the catalog file happens to use.
  - Two global features are appended: Z and strut length per unit cell volume.
  - A small network maps the vector to the nine elastic constants, the moduli as log10.
  - An optional output layer (the "PD layer") guarantees a positive-definite stiffness matrix.
- **Why a graph, not an image or a fixed vector.**
  - Lattices have different numbers of nodes and struts.
  - Relabelling the nodes must not change the answer.
  - Message passing satisfies both by construction, while a voxel image or a hand-made descriptor does not.

## Slide C: Why a surrogate: cost at catalog scale

**Title:** A surrogate turns weeks of finite-element analysis into minutes

- One solid FE homogenization of the simplest cell (cubic, Z = 6) on this laptop took:
  - 61 CPU-seconds for one load case at ρ̄ = 0.01 (285k degrees of freedom);
  - 341 CPU-seconds at ρ̄ = 0.1 (295k degrees of freedom).
- A full stiffness matrix needs six load cases [1].
- Over 17,087 cells, one load case each, that is 12 days of CPU time at ρ̄ = 0.01 and 67 days at ρ̄ = 0.1.
- The trained GNN predicts all nine constants for the whole catalog in 1.3 CPU-minutes, or 5.9 minutes
  including reading and building the graphs (picture: `cost.png`).
- That is about 13,000 to 75,000 times faster per cell for prediction, and 3,000 to 17,000 times faster including
  graph building.
- **Caveat.** The surrogate still needs FE-labelled training data, and the catalog's own labels came from a beam
  model, which is far cheaper than a solid model. The surrogate pays off when the number of queries far exceeds
  the training set: screening new topologies, sweeps over density, and inverse design that evaluates many
  candidates per iteration.

## Appendix slide: How the cost figures were obtained

Give this slide the table in Appendix A, and one line: "Measured on one laptop (8 threads), not taken from
the literature: no study we found reports a per-cell FE time for this catalog."

---

## Appendix A: Calculations

### A.1 Solid finite-element model (measured)

`scripts/time_fe_voxel.py`; log: `runs/logs/fe-timing.log`.

**Geometry.**
- Simple cubic cell cub_Z06.0 with cell length L = 1. Struts of radius r lie on the 12 cell edges.
- Each edge is shared by four cells, so a cell contains the equivalent of 3 struts of length L.
- Relative density ρ̄ ≈ 3πr²/L³ (neglecting joint overlap), so r = √(ρ̄/(3π)).
  - r = 0.0326 L at ρ̄ = 0.01.
  - r = 0.103 L at ρ̄ = 0.1.

**Mesh.** Eight-node hexahedra (voxels) on an N³ grid. A voxel is solid if its centre lies within r of a cell edge.
Isotropic linear elasticity with Es = 1, νs = 0.3, and 2 × 2 × 2 Gauss quadrature.

**Load case.**
- Uniaxial strain ε = 10⁻³ in x, applied as ux = 0 on x = 0 and ux = εL on x = L.
- Symmetry conditions uy = 0 on y = 0 and uz = 0 on z = 0.
- Sparse direct solve with SuperLU (`scipy.sparse.linalg.spsolve`, single-threaded).

**Check against the catalog.** At ρ̄ = 0.01 the computed Ex is within 5% of the catalog's 3.34 × 10⁻³ (and of the
stretch-dominated estimate ρ̄/3 for loading along the struts). The model therefore resolves the right mechanics. The remaining difference comes from voxel discretization of the
round struts and from the free lateral faces.

| N | ρ̄ (target) | r / voxel | Elements | DOF | Solve, CPU-s | Ex (FE) |
|---|---|---|---|---|---|---|
| 128 | 0.01 | 4.2 | 19,200 | 97,152 | 2.1 | 3.22e-3 |
| 160 | 0.01 | 5.2 | 40,568 | 182,100 | 7.3 | 3.49e-3 |
| **192** | **0.01** | **6.3** | **66,440** | **285,060** | **61.1** | **3.30e-3** |
| **96** | **0.1** | **9.9** | **77,648** | **294,816** | **341.1** | **3.51e-2** |
| 128 | 0.1 | 13.2 | 181,848 | 651,984 | 1,404.1 | 3.45e-2 |

The bold rows are used below. They resolve each strut radius with at least six voxels; refining further (N = 128 at
ρ̄ = 0.1) changed Ex by 1.5% but quadrupled the time. Assembly took 0.9 to 2.4 s and is negligible.

**Per cell, all six load cases.** A direct solver factorizes the stiffness matrix once and reuses the factors for
every load case. The six cases therefore cost between 1× (factorization dominates) and 6× (no reuse) the figures
above. The catalog totals below use 1×, so they are lower bounds for this model.

**Catalog totals (one load case per cell, 17,087 cells [1]).**
- ρ̄ = 0.01: 17,087 × 61.1 CPU-s = 1.04 × 10⁶ CPU-s = 290 CPU-h ≈ **12 days**.
- ρ̄ = 0.1: 17,087 × 341.1 CPU-s = 5.83 × 10⁶ CPU-s = 1,619 CPU-h ≈ **67 days**.
- ρ̄ = 0.1 at N = 128: 17,087 × 1,404.1 CPU-s = 2.40 × 10⁷ CPU-s ≈ 278 days.
- Running eight cells at a time on the laptop's eight threads divides the wall time by at most 8, but not the
  CPU time.

**Why this is a lower bound for the catalog as a whole.** The cubic cell is the simplest geometry, with 3 struts per
cell. Cells with Z = 8 to 14 have more and thinner struts at the same ρ̄. They need a finer grid to resolve each
strut with the same number of voxels, and the solve cost grows superlinearly with DOF: here 182k to 285k DOF
(1.6×) raised the time 8×. Oblique cells and finite-size joints add meshing effort not counted here.

### A.2 GNN surrogate (measured)

`scripts/time_gnn_inference.py`, model `runs/main-full-pd`; 8 threads.

- **Prediction**, all 17,222 lattices of the parsed catalog, best of 3 runs after a warm-up: 11.87 s wall,
  78.23 CPU-s. That is **4.54 CPU-ms per lattice** (0.69 ms wall).
- **Graph building** from the catalog text, 2,000 lattices: 32.05 CPU-s, **16.0 CPU-ms per lattice**. This step
  dominates the end-to-end cost.
- **Catalog totals.**
  - Prediction: 17,087 × 4.54 ms = 78 CPU-s ≈ **1.3 min**.
  - Including graphs: 17,087 × 20.6 ms = 352 CPU-s ≈ **5.9 min**.
- **Training (one-off).** One 100-epoch run on the full catalog took about 1.5 to 1.8 h of wall time. This
  comes from the file times of `config.json` and `history.json` for `runs/main-full*`, which predate the per-run
  CPU-hour logging. With the CPU-to-wall ratio of about 6 measured for 8 threads (Lab Report 4, Section 1.3),
  that is roughly 9 to 11 CPU-hours.

The parsed catalog has 17,222 complete records, while [1] reports 17,087 unique cells. The totals use 17,087;
the difference changes them by under 1%.

### A.3 Ratios

| | ρ̄ = 0.01 | ρ̄ = 0.1 |
|---|---|---|
| FE ÷ GNN prediction (per cell) | 61.1 / 0.00454 ≈ 13,000 | 341.1 / 0.00454 ≈ 75,000 |
| FE ÷ GNN incl. graph building | 61.1 / 0.0206 ≈ 3,000 | 341.1 / 0.0206 ≈ 17,000 |
| Cells at which GNN training (≈ 10 CPU-h = 36,000 CPU-s) equals FE cost | 36,000 / 61.1 ≈ 590 | 36,000 / 341.1 ≈ 105 |

The break-even line counts training only. The labels the GNN trains on must themselves come from FE (or, for this
catalog, from the beam model of [1]). The surrogate therefore saves compute on queries beyond its training data,
not on the training data itself.

### A.4 Literature context

- Lumpe and Stankovic [1] state the catalog size (17,087), the reference density ρ̄ = 0.01, periodic boundary
  conditions and the six load cases needed for the stiffness matrix. The section of the article we could read
  gives **no computation time**.
- A 2026 review [2] reports machine-learning property prediction "speedups of nearly 100× compared to
  computational homogenization" (abstract). That figure covers different models and hardware and is far below
  our measured ratios, because it includes heavier surrogates and cheaper homogenization schemes.
- Our numbers are a measurement for one model on one machine, not a general benchmark.

### References

[1] T. S. Lumpe and T. Stankovic, "Exploring the property space of periodic cellular structures based on crystal
networks," *PNAS* 118(7), e2003504118 (2021). doi:10.1073/pnas.2003504118.

[2] D. A. Prisecaru, O. Ulerich, A. Calin and G. I. Paduraru, "Computational Design Strategies and Software for
Lattice Structures and Functionally Graded Materials," *J. Compos. Sci.* 10(1), 32 (2026).
doi:10.3390/jcs10010032.

**To check before presenting:**
- Confirm in the PDF of [1] that its homogenization used Euler–Bernoulli beam elements. The page we read was cut
  off before the Methods section, and a summary of the unread part names the element type.
- Slide B's encoding matches `lattice_gnn/graph.py` (`to_pyg`, `edge_features`) and `lattice_gnn/model.py` as of
  this commit.
