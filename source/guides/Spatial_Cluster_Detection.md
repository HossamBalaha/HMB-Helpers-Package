# Spatial Cluster Detection (`Spatial_Cluster_Detection.py`)

> **Companion example:** [`HMB/Examples/Spatial_Cluster_Detection.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/Spatial_Cluster_Detection.py)
> **Run it:** `python -m HMB.Examples.Spatial_Cluster_Detection`
> **Modules used:** `HMB.SpatialAnalysisHelper`

---

## 1. The Real-World Problem

Public-health surveillance over a tile grid (districts, WSI patches, city blocks) needs
two opposite answers at once. **Globally:** is risk *spatially structured* at all, or are
the hot tiles random noise? (Moran's I). **Locally:** *which contiguous patch* of tiles
constitutes an actual outbreak focus, as opposed to a few coincidentally high tiles?
(connected-component detection over the spatial graph). Get the global question wrong
and you investigate noise; get the local question wrong and you quarantine the wrong
neighborhood.

This example plants a 5-tile elevated cluster in a 400-tile field and proves both
answers: Moran's I = 0.32 flags genuine spatial structure, and the foci detector recovers
**exactly** the planted tiles.

## 2. Theory That Matters

**Moran's I** is the spatial analog of a correlation coefficient — it asks whether
nearby tiles have similar values more often than chance:

```
I = (n / S₀) · Σᵢ Σⱼ wᵢⱼ (xᵢ − x̄)(xⱼ − x̄) / Σᵢ (xᵢ − x̄)²
```

- `I → +1`: similar values cluster (hot next to hot).
- `I → 0` (minus a small-sample baseline ≈ −1/(n−1)): spatial independence.
- `I → −1`: checkerboard (neighbors deliberately dissimilar).

With 5 elevated tiles out of 400, the example's I = **0.3232** — a strong positive
signal from a small planted cluster, because the cluster's *neighbors* are its members
(the covariance concentrates in exactly the graph's edges).

**Foci detection** is a two-stage filter: flag tiles above `threshold`, then compute
connected components over the spatial graph *restricted to flagged tiles*. A single
high tile in the middle of a quiet grid is a component of size 1 (a blip); the planted
5-tile block is one component of size 5 (a focus).

## 3. Pipeline Diagram

```mermaid
flowchart LR
    A["400-tile grid<br/>baseline risk ~ N(0.10, 0.02)"] --> B["Plant 5-tile cluster<br/>at (6,7)-(7,8), risk ~ 0.45"]
    B --> C["BuildSpatialGraph(radius=1.5)<br/>1482 edges"]
    C --> D["CalculateMoransI = 0.3232<br/>(> 0.2 => clustered)"]
    C --> E["IdentifyHighRiskFoci(threshold=0.30)<br/>-> 1 component, 5 tiles"]
    E --> F{"flagged set ==<br/>planted set?"}
    D --> G{"I > 0.2?"}
    F -- yes --> H["SimulateTemporalEvolution(1 step)<br/>I: 0.32 -> 0.46 (diffusion spreads signal)"]
    G -- yes --> P["Audit PASS"]
```

## 4. API Table

| Function | Signature | Returns | Notes |
|---|---|---|---|
| `BuildSpatialGraph` | `(coordinates, radius=None, maxNeighbors=16)` | `{"Edges": [(i,j)…], "Neighbors": [[j…]…], "NumTiles"}` | **Capitalized keys.** Radius wins when given; otherwise k-nearest |
| `CalculateMoransI` | `(values, coordinates, radius=None, maxNeighbors=16)` | `float` | NaN on empty/degenerate graphs |
| `IdentifyHighRiskFoci` | `(coordinates, values, threshold, radius=None, maxNeighbors=16)` | list of `{"Indices": […], "Size": n, "Centroid": [x, y]}` | Components sorted; map `Indices` back through `coordinates` |
| `SimulateTemporalEvolution` | `(values, coordinates, growthRate, diffusionRate, numSteps, radius=None, maxNeighbors=16)` | **3-D ndarray** `[numSteps+1, tiles]` — trajectory | Read `[-1]` for the final field |

## 5. Reading the Example's Output

- `1482 edges` — each interior tile has 4 neighbors (radius 1.5 = von Neumann), minus
  the boundary tiles' missing edges: the graph is the epidemiological "contact
  structure" and the number is how you sanity-check it.
- `Moran's I = 0.3232` — the planted cluster is *detected globally*.
- `detected 5 supra-threshold tiles: [(5,7), (6,7), (6,8), (7,7), (7,8)]` — the
  detector recovers the planted set **exactly** (no false-positive edges, no missed
  tiles); the audit compares *sets*, not counts.
- After one diffusion step, I rises 0.32 → 0.46: neighbors of the cluster inherit
  risk, which *increases* spatial autocorrelation — a useful intuition for why
  post-outbreak maps look "more clustered" than the seeding event.

## 6. Pitfalls the Example Encodes

1. **Graph keys are capitalized** (`Edges`, `Neighbors`, `NumTiles`) while the foci
   record uses `Indices`/`Size`/`Centroid` — the example reads both correctly after
   its first draft missed the capitals (the fix is in the code).
2. **Set equality, not count equality.** 5 flagged tiles in the wrong place would pass
   a count check; the audit compares coordinate sets.
3. **Radius changes the graph, which changes I.** Radius 1.5 (4-neighborhood) vs 2.5
   (8-neighborhood) give different I for the same field — always report the
   neighborhood definition with the statistic.
4. **`SimulateTemporalEvolution` returns the whole trajectory**, including t=0. Index
   `[-1]` for the final state; taking `[0]` silently audits the input instead.
5. **The Moran baseline is not 0** but ≈ −1/(n−1) for random data (n = 400 ⇒ −0.0025).
   Values near 0 are *slightly positive* evidence; use permutation p-values for
   publication, not the raw statistic.

## 7. Adapting to Your Data

- **WSI patch grids:** coordinates are patch centers; radius = patch size × 1.5 gives
  the 4-neighborhood. IdentifyHighRiskFoci over tumor-probability patches returns the
  lesion cores directly.
- **Epidemiology:** report I with its permutation null (shuffle `values` 1000×, count
  how many |I| exceed the observed) — the example's fixed 0.2 cutoff is a smoke test,
  not a hypothesis test.
