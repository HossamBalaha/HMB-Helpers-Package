r'''
Example: spatial cluster detection over a tile grid (outbreak surveillance).

This example simulates a public-health surveillance grid: a 20x20 tile map
where most tiles carry baseline risk but a compact 5-tile neighborhood carries
elevated risk. It builds the spatial neighbor graph with a radius constraint,
computes Moran's I global autocorrelation, then runs the high-risk foci
detector to recover the planted cluster, and finally simulates a short
diffusion wave to show how the cluster signature evolves. It audits that
Moran's I flags positive autocorrelation and that the foci detector recovers
exactly the planted tiles. Run:
python -m HMB.Examples.Spatial_Cluster_Detection

'''

# Import the numpy library.
import numpy as np

# Import the spatial analysis helpers.
from HMB.SpatialAnalysisHelper import BuildSpatialGraph, CalculateMoransI, IdentifyHighRiskFoci, \
  SimulateTemporalEvolution


def Main():
  r'''Run the example end-to-end.'''
  # Resolve the grid geometry.
  gridSize = 20
  # Draw the tile coordinates (row-major) of the grid.
  rows, cols = np.mgrid[0:gridSize, 0:gridSize]
  # Flatten the coordinate list.
  coordinates = np.stack([rows.ravel(), cols.ravel()], axis=1).astype(float)
  # Resolve the tile count.
  numTiles = coordinates.shape[0]

  # Plant a compact high-risk cluster of 5 tiles near (6, 7).
  rng = np.random.default_rng(4)
  # Draw the baseline risk field (mildly positive noise).
  values = rng.normal(0.10, 0.02, size=numTiles)
  # Resolve the cluster tile coordinates.
  clusterTiles = np.array([[6, 7], [6, 8], [7, 7], [7, 8], [5, 7]])
  # Match the cluster tiles to grid indices.
  tileIndex = {(int(r), int(c)): i for i, (r, c) in enumerate(coordinates.astype(int))}
  # Elevate the planted tiles.
  for (r, c) in map(tuple, clusterTiles):
    # Raise the risk of the planted tile.
    values[tileIndex[(r, c)]] = 0.45 + 0.05 * rng.random()

  # Stage 1: build the spatial neighbor graph (radius = 1.5 tile steps).
  graph = BuildSpatialGraph(coordinates, radius=1.5, maxNeighbors=4)
  # Read the edge count.
  numEdges = len(graph["Edges"])
  # Print the graph summary.
  print(f"Stage 1 - spatial graph: {numTiles} tiles, {numEdges} edges (radius 1.5)")

  # Stage 2: global autocorrelation audit with Moran's I.
  moransI = CalculateMoransI(values, coordinates, radius=1.5, maxNeighbors=4)
  # Print the statistic.
  print(f"Stage 2 - Moran's I = {moransI:.4f} (positive: elevated risk clusters spatially)")
  # Resolve the autocorrelation flag.
  clustered = (moransI > 0.2)

  # Stage 3: recover the planted foci with the detector.
  foci = IdentifyHighRiskFoci(coordinates, values, threshold=0.30, radius=1.5, maxNeighbors=4)
  # Resolve the flagged tile indices across the foci components.
  detectedIndices = [idx for comp in foci for idx in comp["Indices"]]
  # Map the flagged indices back to grid coordinates.
  detected = sorted({tuple(coordinates[idx].astype(int)) for idx in detectedIndices})
  # Print the detected foci.
  print(f"Stage 3 - detected {len(detected)} supra-threshold tiles: {sorted(detected)}")
  # Audit the detection: the planted 5 tiles are exactly the flagged ones.
  planted = set(map(tuple, clusterTiles.tolist()))
  # Resolve the recovery flag.
  recovered = (set(detected) == planted)

  # Stage 4: simulate one diffusion step and re-audit the signature.
  trajectory = SimulateTemporalEvolution(values, coordinates, growthRate=0.1, diffusionRate=0.3, numSteps=1, radius=1.5,
                                         maxNeighbors=4)
  # Read the final field of the trajectory.
  evolved = np.asarray(trajectory)[-1]
  # Recompute Moran's I on the evolved field.
  moransAfter = CalculateMoransI(evolved, coordinates, radius=1.5, maxNeighbors=4)
  # Print the evolution comparison.
  print(f"Stage 4 - Moran's I after one diffusion step: {moransAfter:.4f}")

  # Aggregate the audit verdict.
  ok = clustered and recovered
  # Print the final verdict.
  print(f"Spatial cluster audit: {'PASS' if (ok) else 'FAIL'}")

  # Return the artifacts for inspection.
  return {"moransI": moransI, "detected": sorted(detected), "moransAfter": moransAfter}


if (__name__ == "__main__"):
  # Execute the example when run as a script.
  Main()
