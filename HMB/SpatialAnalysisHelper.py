r'''
Helper module of the HMB Helpers Package covering spatial analysis helper.

'''

import numpy as np


def BuildSpatialGraph(coordinates, radius=None, maxNeighbors=16):
  r'''
  Build a spatial neighbor graph over 2-D tile coordinates with a cKDTree.

  The graph connects every tile to its neighbors within ``radius`` (or its
  ``maxNeighbors`` nearest when no radius is given), returning both the edge
  list and the flat adjacency lists that the spatial analyses below consume.
  This is the data structure behind tile-grid analyses of whole-slide
  images, sensor lattices, and geospatial point sets.

  Parameters:
    coordinates (array-like): Tile coordinates of shape (n, 2).
    radius (float, optional): Connectivity radius; when None every tile keeps
      its maxNeighbors nearest. Default is None.
    maxNeighbors (int, optional): Nearest-neighbor budget when radius is
      None. Default is 16.

  Returns:
    dict: Graph record with keys "Edges" (list of (i, j) pairs, i < j),
    "Neighbors" (list of neighbor index lists per tile), and "NumTiles" (int).

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.SpatialAnalysisHelper import BuildSpatialGraph

    # A 3x3 grid of tiles with unit connectivity.
    coords = np.array([[x, y] for y in range(3) for x in range(3)])
    graph = BuildSpatialGraph(coords, radius=1.01)
    print(graph["NumTiles"], len(graph["Edges"]))  # 9 tiles, 12 grid edges.

  '''

  # Import the spatial index.
  from scipy.spatial import cKDTree
  # Coerce the coordinates to a float array.
  coords = np.asarray(coordinates, dtype=np.float64)
  # Guard against degenerate inputs.
  if (coords.ndim != 2 or coords.shape[0] < 2):
    # Return an empty graph.
    return {"Edges"   : [], "Neighbors": [[] for _ in range(max(int(coords.shape[0]), 0))],
            "NumTiles": int(max(coords.shape[0], 0))}
  # Build the KD-tree index over the coordinates.
  tree = cKDTree(coords)
  # Resolve the neighbor lists by connectivity mode.
  if (radius is not None):
    # Query every tile's neighbors inside the radius, then drop the self-match.
    neighborLists = [[int(j) for j in lst if (j != i)] for i, lst in
                     enumerate(tree.query_ball_point(coords, r=float(radius)))]
  else:
    # Query the nearest neighbors of every tile (excluding self).
    _, neighborIdx = tree.query(coords, k=min(int(maxNeighbors) + 1, coords.shape[0]))
    # Normalize the layout for a single neighbor.
    if (neighborIdx.ndim == 1):
      # Add the leading axis.
      neighborIdx = neighborIdx[:, None]
    # Strip the self-match from every neighbor list.
    neighborLists = [[int(j) for j in row if (j != i)] for i, row in enumerate(neighborIdx)]
  # Deduplicate the neighbor lists into unique undirected edges.
  edgeSet = set()
  # Iterate over the tiles.
  for i, neighbors in enumerate(neighborLists):
    # Iterate over the tile's neighbors.
    for j in neighbors:
      # Record the undirected pair in canonical order.
      edgeSet.add((min(int(i), int(j)), max(int(i), int(j))))
  # Sort the edge list for determinism.
  edges = sorted(edgeSet)
  # Sort every adjacency list for determinism.
  neighborsSorted = [sorted(set(int(j) for j in lst)) for lst in neighborLists]
  # Return the graph record.
  return {"Edges": edges, "Neighbors": neighborsSorted, "NumTiles": int(coords.shape[0])}


def CalculateMoransI(values, coordinates, radius=None, maxNeighbors=16):
  r'''
  Compute Moran's I spatial autocorrelation of a scalar field over tiles.

  Moran's I compares the covariance of neighbor value pairs against the
  total variance: I near +1 means similar values cluster spatially (high
  next to high, low next to low), I near -1 means a checkerboard, and I near
  0 (minus the small-sample baseline) means spatial independence. The edge
  weighting is the binary connectivity of :func:`BuildSpatialGraph`.

  Parameters:
    values (array-like): Scalar value per tile of shape (n,).
    coordinates (array-like): Tile coordinates of shape (n, 2).
    radius (float, optional): Connectivity radius. Default is None.
    maxNeighbors (int, optional): Nearest-neighbor budget.
      Default is 16.

  Returns:
    float: Moran's I of the field (NaN when the field is constant or the
    graph has no edges).

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.SpatialAnalysisHelper import CalculateMoransI

    # A spatially clustered field autocorrelates strongly.
    coords = np.array([[x, y] for y in range(6) for x in range(6)])
    values = np.array([float((x + y) > 5) for x, y in coords])
    print(round(CalculateMoransI(values, coords, radius=1.01), 3))  # Near +1.

  '''

  # Coerce the values to a float array.
  vals = np.asarray(values, dtype=np.float64).ravel()
  # Build the spatial graph.
  graph = BuildSpatialGraph(coordinates, radius=radius, maxNeighbors=maxNeighbors)
  # Read the edge list.
  edges = graph["Edges"]
  # Guard against degenerate graphs.
  if ((len(edges) == 0) or (vals.size < 2) or (float(np.std(vals)) < 1e-12)):
    # Report an undefined autocorrelation.
    return float("nan")
  # Compute the mean of the field.
  meanValue = float(np.mean(vals))
  # Compute the centered field.
  centered = vals - meanValue
  # Accumulate the cross-product of neighbor pairs.
  numerator = 0.0
  # Iterate over the undirected edges.
  for (i, j) in edges:
    # Accumulate the weighted cross-product.
    numerator += centered[i] * centered[j]
  # Double the cross-product (each edge contributes two ordered pairs).
  numerator *= 2.0
  # Accumulate the total sum of squared deviations.
  denominator = float(np.sum(centered ** 2))
  # Accumulate the total edge count (ordered pairs).
  totalPairs = 2.0 * len(edges)
  # Guard against a zero denominator.
  if ((denominator <= 1e-12) or (totalPairs <= 0)):
    # Report an undefined autocorrelation.
    return float("nan")
  # Scale by the tile and pair counts into Moran's I.
  moransI = (vals.size / totalPairs) * (numerator / denominator)
  # Return the autocorrelation.
  return float(moransI)


def IdentifyHighRiskFoci(coordinates, values, threshold, radius=None, maxNeighbors=16):
  r'''
  Identify connected clusters of tiles whose value exceeds a threshold.

  The routine flags the supra-threshold tiles, then grows connected
  components over the spatial graph restricted to flagged tiles - the foci
  where a risk signal concentrates spatially. Components are reported largest
  first with their member indices, sizes, and centroid coordinates.

  Parameters:
    coordinates (array-like): Tile coordinates of shape (n, 2).
    values (array-like): Scalar value per tile of shape (n,).
    threshold (float): The supra-threshold cut.
    radius (float, optional): Connectivity radius. Default is None.
    maxNeighbors (int, optional): Nearest-neighbor budget.
      Default is 16.

  Returns:
    list: Component records {"Indices" (list), "Size" (int), "Centroid"
    (list of 2 floats)} sorted by descending size.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.SpatialAnalysisHelper import IdentifyHighRiskFoci

    # A 4x4 grid where one corner block carries the risk signal.
    coords = np.array([[x, y] for y in range(4) for x in range(4)])
    values = np.zeros(16); values[[0, 1, 4, 5]] = 0.9
    foci = IdentifyHighRiskFoci(coords, values, threshold=0.5, radius=1.01)
    print(foci[0]["Size"], foci[0]["Centroid"])  # 4 tiles at (0.5, 0.5).

  '''

  # Coerce the values to a float array.
  vals = np.asarray(values, dtype=np.float64).ravel()
  # Coerce the coordinates to a float array.
  coords = np.asarray(coordinates, dtype=np.float64)
  # Build the spatial graph.
  graph = BuildSpatialGraph(coordinates, radius=radius, maxNeighbors=maxNeighbors)
  # Read the adjacency lists.
  neighbors = graph["Neighbors"]
  # Resolve the flagged tile indices.
  flagged = set(int(i) for i in np.flatnonzero(vals > threshold))
  # Initialise the component collector.
  components = []
  # Track the tiles already assigned to a component.
  visited = set()
  # Iterate over the flagged tiles.
  for start in sorted(flagged):
    # Skip tiles already assigned.
    if (start in visited):
      # Continue to the next seed.
      continue
    # Initialise the frontier of the new component.
    stack = [start]
    # Initialise the component membership.
    component = []
    # Mark the seed visited.
    visited.add(start)
    # Grow the component through the flagged tiles.
    while (len(stack) > 0):
      # Pop the frontier tile.
      current = stack.pop()
      # Add the tile to the component.
      component.append(current)
      # Iterate over the tile's neighbors.
      for neighbor in neighbors[current]:
        # Grow only through unvisited flagged tiles.
        if ((neighbor in flagged) and (neighbor not in visited)):
          # Mark the neighbor visited.
          visited.add(neighbor)
          # Push the neighbor onto the frontier.
          stack.append(neighbor)
    # Resolve the component centroid.
    centroid = coords[component].mean(axis=0).tolist()
    # Record the component.
    components.append({"Indices": sorted(component), "Size": len(component), "Centroid": centroid})
  # Sort the components largest first.
  components.sort(key=lambda record: (-record["Size"], record["Indices"][0]))
  # Return the foci record.
  return components


def SimulateTemporalEvolution(values, coordinates, growthRate=0.1, diffusionRate=0.1, numSteps=10, radius=None,
                              maxNeighbors=16):
  r'''
  Simulate reaction-diffusion growth of a scalar field over a spatial tile graph.

  Each step applies the discrete Laplacian diffusion through the spatial
  graph plus exponential logistic growth of the field: the classic
  reaction-diffusion model of spatial risk spreading. The result is the
  full trajectory of the field, for visualizing how a focus expands across
  neighboring tiles over time.

  Parameters:
    values (array-like): Initial scalar value per tile of shape (n,).
    coordinates (array-like): Tile coordinates of shape (n, 2).
    growthRate (float, optional): Logistic growth rate per step.
      Default is 0.1.
    diffusionRate (float, optional): Graph Laplacian diffusion coefficient.
      Default is 0.1.
    numSteps (int, optional): Number of simulated steps.
      Default is 10.
    radius (float, optional): Connectivity radius. Default is None.
    maxNeighbors (int, optional): Nearest-neighbor budget.
      Default is 16.

  Returns:
    numpy.ndarray: The trajectory of the field, shape (numSteps + 1, n);
    row 0 is the initial field.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.SpatialAnalysisHelper import SimulateTemporalEvolution

    # A single hot tile diffuses into its 3x3 grid neighborhood.
    coords = np.array([[x, y] for y in range(3) for x in range(3)])
    values = np.zeros(9); values[4] = 1.0
    trajectory = SimulateTemporalEvolution(values, coords, growthRate=0.0, diffusionRate=0.2, numSteps=5, radius=1.01)
    print(trajectory.shape)          # (6, 9).
    print(trajectory[0, 4] > trajectory[5, 4])  # The seed diffuses away.

  '''

  # Coerce the initial field to a float array.
  field = np.asarray(values, dtype=np.float64).ravel().copy()
  # Build the spatial graph.
  graph = BuildSpatialGraph(coordinates, radius=radius, maxNeighbors=maxNeighbors)
  # Read the adjacency lists.
  neighbors = graph["Neighbors"]
  # Initialise the trajectory with the initial field.
  trajectory = [field.copy()]
  # Iterate over the simulation steps.
  for _ in range(int(numSteps)):
    # Compute the graph Laplacian of the current field.
    laplacian = np.zeros_like(field)
    # Iterate over the tiles.
    for i in range(field.shape[0]):
      # Read the tile's neighbor list.
      nbrs = neighbors[i]
      # Skip isolated tiles.
      if (len(nbrs) == 0):
        # Continue to the next tile.
        continue
      # Accumulate the neighbor mean.
      neighborMean = float(np.mean(field[nbrs]))
      # Apply the discrete Laplacian term.
      laplacian[i] = neighborMean - field[i]
    # Apply the diffusion term of the step.
    field = field + diffusionRate * laplacian
    # Apply the logistic growth term of the step (bounded at 1.0).
    field = field + growthRate * field * (1.0 - field)
    # Clip the field to the valid range.
    field = np.clip(field, 0.0, 1.0)
    # Record the step's field.
    trajectory.append(field.copy())
  # Stack the trajectory rows.
  return np.stack(trajectory, axis=0)
