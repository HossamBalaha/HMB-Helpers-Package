r'''
Helper module of the HMB Helpers Package covering metaheuristics helper.

'''

import numpy as np


def MantaRayForagingOptimizer(
  X,  # Current population of candidate solutions.
  Fs,  # Fitness values for each candidate in X.
  Ps,  # Population size.
  D,  # Number of dimensions.
  lb,  # Lower bounds for each dimension.
  ub,  # Upper bounds for each dimension.
  t,  # Current iteration number.
  T,  # Total number of iterations.
  fitnessFunction=None,  # Function to evaluate fitness of a candidate.
  spiral=True,  # Whether to use spiral foraging phase.
  spiralConstant=2.0,  # Spiral constant for spiral foraging phase.
  explorationProb=0.5,  # Probability of exploration phase.
  customUpdate=None,  # Optional custom update function for candidates.
):
  r'''
  Perform one iteration of the Manta Ray Foraging Optimization (MRFO) algorithm with dynamic options.

  Parameters:
    X (numpy.ndarray): Current population of candidate solutions (shape: [Ps, D]).
    Fs (list or numpy.ndarray): Fitness values for each candidate in X.
    Ps (int): Population size.
    D (int): Number of dimensions.
    lb (numpy.ndarray): Lower bounds for each dimension.
    ub (numpy.ndarray): Upper bounds for each dimension.
    t (int): Current iteration number.
    T (int): Total number of iterations.
    fitnessFunction (callable): Function to evaluate fitness of a candidate.
    spiral (bool, optional): Whether to use spiral foraging phase. Default is True.
    spiralConstant (float, optional): Spiral constant for spiral foraging phase. Default is 2.0.
    explorationProb (float, optional): Probability of exploration phase. Default is 0.5.
    customUpdate (callable, optional): Custom update function with signature (i, X, newX, bestSolution, r, alpha, beta, coef, lb, ub, D, t, T) -> np.ndarray.

  Returns:
    tuple: (newX, bestSolution, bestFitness)
      - newX (numpy.ndarray): Updated population after this iteration.
      - bestSolution (numpy.ndarray): Best solution found so far.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.MetaheuristicsHelper import MantaRayForagingOptimizer

    # Perform one iteration of the Manta Ray Foraging Optimization (MRFO) algorithm with dynamic optio...
    result = MantaRayForagingOptimizer(
      X=np.zeros((4, 4)),
      Fs=np.zeros((4, 4)),
      Ps=1,
      D=1,
      lb=np.zeros((4, 4)),
      ub=np.zeros((4, 4)),
      t=1,
      T=1,
    )
    print(result)

  '''

  # Set initial best solution, fitness, and index.
  bestSolution, bestFitness = X[0], Fs[0]
  # Copy current population.
  newX = np.copy(X)
  # Calculate coefficient for current iteration.
  coef = t / float(T)
  # Iterate over each candidate in the population.
  for i in range(0, Ps):
    # Generate random number for exploration/exploitation.
    r = np.random.random(1)
    # Calculate alpha parameter.
    alpha = 2.0 * r * np.sqrt(np.abs(np.log(r)))
    # Generate another random number for beta calculation.
    r1 = np.random.random(1)
    # Calculate factor for beta.
    factor = (T - t + 1.0) / (T * 1.0)
    # Calculate beta parameter.
    beta = 2.0 * np.exp(r1 * factor) * np.sin(2.0 * np.pi * r1)
    # Use custom update function if provided.
    if (customUpdate is not None):
      # Call the custom update function for candidate i.
      newX[i, :] = customUpdate(
        i, X, newX, bestSolution, r, alpha, beta, coef, lb, ub, D, t, T
      )
    else:
      # Decide update strategy based on exploration probability.
      if (np.random.random(1) < explorationProb):
        # Exploration phase.
        if (coef < np.random.random(1)):
          # Generate random solution within bounds.
          low, high = 0, 1
          s = np.subtract(ub, lb)
          u = np.random.uniform(low=low, high=high, size=D)
          m = np.multiply(u, s)
          xRand = np.clip(np.add(lb, m), lb, ub)
          # Update candidate based on random solution.
          if (i == 0):
            newX[i, :] = xRand + r * (xRand - X[i, :]) + beta * (xRand - X[i, :])
          else:
            newX[i, :] = xRand + r * (X[i - 1, :] - X[i, :]) + beta * (xRand - X[i, :])
        else:
          # Update candidate based on best solution.
          if (i == 0):
            newX[i, :] = bestSolution + r * (bestSolution - X[i, :]) + beta * (bestSolution - X[i, :])
          else:
            newX[i, :] = bestSolution + r * (X[i - 1, :] - X[i, :]) + beta * (bestSolution - X[i, :])
      else:
        # Exploitation phase.
        if (i == 0):
          newX[i, :] = X[i, :] + r * (bestSolution - X[i, :]) + alpha * (bestSolution - X[i, :])
        else:
          newX[i, :] = X[i, :] + r * (X[i - 1, :] - X[i, :]) + alpha * (bestSolution - X[i, :])
    # Ensure candidate is within bounds.
    newX[i, :] = np.clip(newX[i, :], lb, ub)
    # Evaluate fitness of updated candidate.
    currentScore = fitnessFunction(newX[i, :])
    # Update the best solution if improved.
    if (currentScore < bestFitness):
      bestSolution, bestFitness = newX[i, :].copy(), currentScore
    # Spiral foraging phase if enabled.
    if (spiral):
      r2, r3 = np.random.random(1), np.random.random(1)
      newX[i, :] = X[i, :] + spiralConstant * (r2 * bestSolution - r3 * X[i, :])
      # Ensure candidate is within bounds after spiral update.
      newX[i, :] = np.clip(newX[i, :], lb, ub)
      # Evaluate fitness after spiral update.
      currentScore = fitnessFunction(newX[i, :])
      # Update the best solution if improved.
      if (currentScore < bestFitness):
        bestSolution, bestFitness = newX[i, :].copy(), currentScore
  # Ensure all candidates are within bounds.
  newX = np.clip(newX, lb, ub)
  # Return updated population, the best solution, and best fitness.
  return newX, bestSolution, bestFitness


if __name__ == "__main__":
  import tqdm


  # Define a simple fitness function (sum of elements).
  def FitnessFunction(X):
    r'''
    Execute ``FitnessFunction``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      X (object): Required.

    Returns:
      the value of `result`.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.MetaheuristicsHelper import FitnessFunction

      # Execute ``FitnessFunction``.
      result = FitnessFunction(X=np.zeros((4, 4)))
      print(result)

    '''

    # Calculate sum of elements as fitness.
    result = np.sum(X)
    return result


  # Set population size.
  Ps = 100
  # Set number of dimensions.
  D = 10
  # Set lower bounds.
  LB = np.ones(D) * 0
  # Set upper bounds.
  UB = np.ones(D) * 20
  # Initialize population randomly within bounds.
  X = LB + (UB - LB) * np.random.random((Ps, D))
  X = np.clip(X, LB, UB)
  # Set number of iterations.
  T = 100
  # Initialize the best fitness.
  bestFitness = np.inf
  # Initialize the best solution.
  bestSolution = np.zeros(D)

  # Run optimization for T iterations.
  for t in tqdm.tqdm(range(1, T + 1)):
    # Evaluate fitness for all candidates.
    Fs = [FitnessFunction(fs) for fs in X]
    # Sort population by fitness.
    X, Fs = zip(*sorted(zip(X, Fs), key=lambda x: x[1]))
    X = np.array(X)
    # Run one iteration of MRFO.
    X, bestSolution, bestFitness = MantaRayForagingOptimizer(
      X, Fs, Ps, D, LB, UB, t, T, FitnessFunction
    )
  # Print final population shape and best fitness.
  print("The shape of X is:", X.shape)
  print("The best fitness is:", bestFitness)
  print("The best solution is:", bestSolution)


def GeneticAlgorithmOptimizer(
  fitnessFunction,
  lowerBounds,
  upperBounds,
  populationSize=30,
  generations=100,
  crossoverRate=0.9,
  mutationRate=0.1,
  elitism=1,
  randomSeed=None,
):
  r'''
  Run a real-coded genetic algorithm and return the best candidate found.

  Parameters:
    fitnessFunction (callable): Function mapping a 1-D candidate vector to a scalar fitness (smaller is better, i.e. minimization).
    lowerBounds (sequence): Lower bound per dimension.
    upperBounds (sequence): Upper bound per dimension.
    populationSize (int, Optional): Number of candidates per generation. Default is 30.
    generations (int, Optional): Number of generations to evolve. Default is 100.
    crossoverRate (float, Optional): Probability of applying crossover to a pair. Default is 0.9.
    mutationRate (float, Optional): Per-gene mutation probability. Default is 0.1.
    elitism (int, Optional): Number of best candidates copied unchanged to the next generation. Default is 1.
    randomSeed (int, Optional): Seed for reproducibility. Default is None.
  Returns:
    dict: A plain dictionary of results (JSON-serializable).

  Examples
  --------
  .. code-block:: python

    from HMB.MetaheuristicsHelper import GeneticAlgorithmOptimizer

    # Run a real-coded genetic algorithm and return the best candidate found.
    result = GeneticAlgorithmOptimizer(
      fitnessFunction=lambda x: x,
      lowerBounds=[1, 2, 3],
      upperBounds=[1, 2, 3],
    )
    print(result)

  '''

  # Create a dedicated random generator for reproducibility.
  rng = np.random.default_rng(randomSeed)
  # Materialize the bounds as arrays for vectorized operations.
  lowerBounds = np.asarray(lowerBounds, dtype=float)
  upperBounds = np.asarray(upperBounds, dtype=float)
  dimensions = lowerBounds.size
  # Initialize the population uniformly inside the bounds.
  population = rng.uniform(lowerBounds, upperBounds, size=(populationSize, dimensions))
  # Evaluate the initial population.
  fitness = np.array([fitnessFunction(ind) for ind in population])
  # Track the best fitness seen over the run.
  history = []

  for generation in range(generations):
    # Record the current generation's best fitness.
    bestIndex = int(np.argmin(fitness))
    history.append(float(fitness[bestIndex]))
    # Sort the population by fitness so elites come first.
    order = np.argsort(fitness)
    population = population[order]
    fitness = fitness[order]
    # Start the next generation from the requested number of elites.
    nextPopulation = [population[i].copy() for i in range(min(elitism, populationSize))]
    # Fill the rest of the next generation with crossover children.
    while (len(nextPopulation) < populationSize):
      # Pick two parents via fitness-proportional (rank-weighted) selection.
      ranks = np.arange(populationSize, 0, -1)
      probabilities = ranks / ranks.sum()
      parentA = population[rng.choice(populationSize, p=probabilities)]
      parentB = population[rng.choice(populationSize, p=probabilities)]
      if (rng.random() < crossoverRate):
        # Blend each gene uniformly between the two parents (flat crossover).
        weights = rng.random(dimensions)
        child = weights * parentA + (1.0 - weights) * parentB
      else:
        # Without crossover the child is a copy of the first parent.
        child = parentA.copy()
      # Apply per-gene uniform mutation inside the bounds.
      mutationMask = rng.random(dimensions) < mutationRate
      if (np.any(mutationMask)):
        child[mutationMask] = rng.uniform(
          lowerBounds[mutationMask],
          upperBounds[mutationMask],
        )
      # Clip any numerical drift back into the bounds.
      child = np.clip(child, lowerBounds, upperBounds)
      nextPopulation.append(child)
    # Replace the current population with the evolved one.
    population = np.array(nextPopulation)
    # Re-evaluate the new population.
    fitness = np.array([fitnessFunction(ind) for ind in population])

  # Locate the overall best candidate after the final generation.
  bestIndex = int(np.argmin(fitness))
  history.append(float(fitness[bestIndex]))
  # Return the best solution and the convergence trace.
  return {
    "bestSolution": population[bestIndex].copy(),
    "bestFitness" : float(fitness[bestIndex]),
    "history"     : history,
  }


def ParticleSwarmOptimizer(
  fitnessFunction,
  lowerBounds,
  upperBounds,
  swarmSize=30,
  iterations=100,
  inertia=0.7,
  cognitive=1.5,
  social=1.5,
  randomSeed=None,
):
  r'''
  Run particle swarm optimization (PSO) and return the best candidate found.

  Parameters:
    fitnessFunction (callable): Function mapping a 1-D candidate vector to a scalar fitness (minimization).
    lowerBounds (sequence): Lower bound per dimension.
    upperBounds (sequence): Upper bound per dimension.
    swarmSize (int, Optional): Number of particles. Default is 30.
    iterations (int, Optional): Number of iterations. Default is 100.
  Returns:
    dict: A plain dictionary of results (JSON-serializable).
    inertia (float, Optional): Inertia weight of the velocity update. Default is 0.7.
    cognitive (float, Optional): Cognitive (personal best) coefficient. Default is 1.5.
    social (float, Optional): Social (global best) coefficient. Default is 1.5.
    randomSeed (int, Optional): Seed for reproducibility. Default is None.

  Examples
  --------
  .. code-block:: python

    from HMB.MetaheuristicsHelper import ParticleSwarmOptimizer

    # Run particle swarm optimization (PSO) and return the best candidate found.
    result = ParticleSwarmOptimizer(
      fitnessFunction=lambda x: x,
      lowerBounds=[1, 2, 3],
      upperBounds=[1, 2, 3],
    )
    print(result)

  '''

  # Create a dedicated random generator for reproducibility.
  rng = np.random.default_rng(randomSeed)
  # Materialize the bounds as arrays.
  lowerBounds = np.asarray(lowerBounds, dtype=float)
  upperBounds = np.asarray(upperBounds, dtype=float)
  dimensions = lowerBounds.size
  # Initialize particle positions uniformly inside the bounds.
  positions = rng.uniform(lowerBounds, upperBounds, size=(swarmSize, dimensions))
  # Initialize velocities as a fraction of the position range.
  velocityScale = (upperBounds - lowerBounds)
  velocities = rng.uniform(-velocityScale, velocityScale, size=(swarmSize, dimensions))
  # Evaluate the initial swarm.
  fitness = np.array([fitnessFunction(ind) for ind in positions])
  # Each particle starts with its own position as personal best.
  personalBestPositions = positions.copy()
  personalBestFitness = fitness.copy()
  # The swarm best is the best of the initial personal bests.
  globalBestIndex = int(np.argmin(personalBestFitness))
  globalBestPosition = personalBestPositions[globalBestIndex].copy()
  globalBestFitness = float(personalBestFitness[globalBestIndex])
  # Track the convergence trace.
  history = [globalBestFitness]

  for _ in range(iterations):
    # Sample the stochastic coefficients once per iteration (standard PSO form).
    r1 = rng.random((swarmSize, dimensions))
    r2 = rng.random((swarmSize, dimensions))
    # Update velocities with inertia, cognitive, and social terms.
    velocities = (
      inertia * velocities
      + cognitive * r1 * (personalBestPositions - positions)
      + social * r2 * (globalBestPosition - positions)
    )
    # Move the particles by their velocities.
    positions = positions + velocities
    # Clamp positions back into the bounds.
    positions = np.clip(positions, lowerBounds, upperBounds)
    # Re-evaluate the moved particles.
    fitness = np.array([fitnessFunction(ind) for ind in positions])
    # Update the personal bests where the new position improved them.
    improved = fitness < personalBestFitness
    personalBestPositions[improved] = positions[improved]
    personalBestFitness[improved] = fitness[improved]
    # Update the global best if any personal best beat it.
    bestIndex = int(np.argmin(personalBestFitness))
    if (personalBestFitness[bestIndex] < globalBestFitness):
      globalBestPosition = personalBestPositions[bestIndex].copy()
      globalBestFitness = float(personalBestFitness[bestIndex])
    # Record the iteration's best fitness.
    history.append(globalBestFitness)

  # Return the best solution and the convergence trace.
  return {
    "bestSolution": globalBestPosition,
    "bestFitness" : globalBestFitness,
    "history"     : history,
  }


def SimulatedAnnealingOptimizer(
  fitnessFunction,
  lowerBounds,
  upperBounds,
  initialTemperature=100.0,
  coolingRate=0.95,
  iterations=1000,
  stepSize=None,
  randomSeed=None,
):
  r'''
  Run simulated annealing and return the best candidate found.

  Each iteration proposes a Gaussian step from the current point, accepting
  worse moves with probability ``exp(-delta / T)``; the temperature ``T``
  decays geometrically so exploration fades into exploitation.

  Parameters:
    fitnessFunction (callable): Function mapping a 1-D candidate vector to a scalar fitness (smaller is better).
    lowerBounds (sequence): Lower bound per dimension.
    upperBounds (sequence): Upper bound per dimension.
    initialTemperature (float, Optional): Starting temperature. Default is 100.0.
    coolingRate (float, Optional): Geometric cooling factor in (0, 1). Default is 0.95.
  Returns:
    dict: A plain dictionary of results (JSON-serializable).
    iterations (int, Optional): Number of proposals. Default is 1000.
    stepSize (float, Optional): Standard deviation of the proposal steps; defaults to 10% of the range. Default is None.
    randomSeed (int, Optional): Seed for reproducibility. Default is None.

  Examples
  --------
  .. code-block:: python

    from HMB.MetaheuristicsHelper import SimulatedAnnealingOptimizer

    # Run simulated annealing and return the best candidate found.
    result = SimulatedAnnealingOptimizer(
      fitnessFunction=lambda x: x,
      lowerBounds=[1, 2, 3],
      upperBounds=[1, 2, 3],
    )
    print(result)

  '''

  # Create a dedicated random generator for reproducibility.
  rng = np.random.default_rng(randomSeed)
  # Materialize the bounds as arrays for vectorized operations.
  lowerBounds = np.asarray(lowerBounds, dtype=float)
  upperBounds = np.asarray(upperBounds, dtype=float)
  dimensions = lowerBounds.size
  # Default step size spans 10% of each dimension's range.
  if (stepSize is None):
    stepSize = 0.1 * (upperBounds - lowerBounds)
  else:
    stepSize = np.full(dimensions, float(stepSize))
  # Start from a uniform random point inside the bounds.
  current = rng.uniform(lowerBounds, upperBounds)
  currentFitness = fitnessFunction(current)
  # Track the best solution seen so far.
  best, bestFitness = current.copy(), currentFitness
  temperature = float(initialTemperature)
  history = [float(bestFitness)]

  for _ in range(iterations):
    # Propose a clipped Gaussian step from the current point.
    candidate = np.clip(current + rng.normal(0.0, stepSize), lowerBounds, upperBounds)
    candidateFitness = fitnessFunction(candidate)
    delta = candidateFitness - currentFitness
    # Accept improvements always; accept worse moves with decaying probability.
    if (delta < 0 or rng.random() < np.exp(-delta / max(temperature, 1e-12))):
      current, currentFitness = candidate, candidateFitness
      if (currentFitness < bestFitness):
        best, bestFitness = current.copy(), currentFitness
    # Cool down geometrically.
    temperature *= coolingRate
    history.append(float(bestFitness))

  # Return the best solution and the convergence trace.
  return {
    "bestSolution"   : best.copy(),
    "bestFitness"    : float(bestFitness),
    "currentSolution": current.copy(),
    "currentFitness" : float(currentFitness),
    "history"        : history,
  }


def DifferentialEvolutionOptimizer(
  fitnessFunction,
  lowerBounds,
  upperBounds,
  populationSize=30,
  generations=100,
  differentialWeight=0.8,
  crossoverProbability=0.9,
  randomSeed=None,
):
  r'''
  Run differential evolution (DE/rand/1/bin) and return the best candidate found.

  Parameters:
    fitnessFunction (callable): Function mapping a 1-D candidate vector to a scalar fitness (smaller is better).
    lowerBounds (sequence): Lower bound per dimension.
    upperBounds (sequence): Upper bound per dimension.
  Returns:
    dict: A plain dictionary of results (JSON-serializable).
    populationSize (int, Optional): Number of candidates. Default is 30.
    generations (int, Optional): Number of evolution rounds. Default is 100.
    differentialWeight (float, Optional): DE step weight F. Default is 0.8.
    crossoverProbability (float, Optional): Binomial crossover rate CR. Default is 0.9.
    randomSeed (int, Optional): Seed for reproducibility. Default is None.

  Examples
  --------
  .. code-block:: python

    from HMB.MetaheuristicsHelper import DifferentialEvolutionOptimizer

    # Run differential evolution (DE/rand/1/bin) and return the best candidate found.
    result = DifferentialEvolutionOptimizer(
      fitnessFunction=lambda x: x,
      lowerBounds=[1, 2, 3],
      upperBounds=[1, 2, 3],
    )
    print(result)

  '''

  # Create a dedicated random generator for reproducibility.
  rng = np.random.default_rng(randomSeed)
  # Materialize the bounds as arrays for vectorized operations.
  lowerBounds = np.asarray(lowerBounds, dtype=float)
  upperBounds = np.asarray(upperBounds, dtype=float)
  dimensions = lowerBounds.size
  # Initialize the population uniformly inside the bounds.
  population = rng.uniform(lowerBounds, upperBounds, size=(populationSize, dimensions))
  # Evaluate the initial population.
  fitness = np.array([fitnessFunction(ind) for ind in population])
  history = []

  for _ in range(generations):
    # Record the current generation's best fitness.
    history.append(float(fitness.min()))
    # Build one trial vector per individual.
    for i in range(populationSize):
      # Pick three distinct donors different from i.
      choices = [j for j in range(populationSize) if j != i]
      a, b, c = population[rng.choice(choices, size=3, replace=False)]
      # Classic DE mutation scaled by F.
      mutant = a + differentialWeight * (b - c)
      # Binomial crossover keeps at least one mutant gene.
      crossMask = rng.random(dimensions) < crossoverProbability
      if (not np.any(crossMask)):
        crossMask[rng.integers(dimensions)] = True
      trial = np.where(crossMask, mutant, population[i])
      # Clip into the bounds before evaluation.
      trial = np.clip(trial, lowerBounds, upperBounds)
      trialFitness = fitnessFunction(trial)
      # Greedy selection: keep the trial when it improves.
      if (trialFitness <= fitness[i]):
        population[i] = trial
        fitness[i] = trialFitness

  # Locate the overall best candidate after the final generation.
  bestIndex = int(np.argmin(fitness))
  history.append(float(fitness[bestIndex]))
  # Return the best solution and the convergence trace.
  return {
    "bestSolution": population[bestIndex].copy(),
    "bestFitness" : float(fitness[bestIndex]),
    "history"     : history,
  }


def RandomSearchOptimizer(
  fitnessFunction,
  lowerBounds,
  upperBounds,
  iterations=500,
  randomSeed=None,
):
  r'''
  Run uniform random search and return the best candidate found.

  Useful as a strong baseline: every candidate is sampled uniformly inside
  the bounds and the best-so-far candidate is tracked.
  Returns:
    dict: A plain dictionary of results (JSON-serializable).

  Parameters:
    fitnessFunction (callable): Function mapping a 1-D candidate vector to a scalar fitness (smaller is better).
    lowerBounds (sequence): Lower bound per dimension.
    upperBounds (sequence): Upper bound per dimension.
    iterations (int, Optional): Number of random candidates to evaluate. Default is 500.
    randomSeed (int, Optional): Seed for reproducibility. Default is None.

  Examples
  --------
  .. code-block:: python

    from HMB.MetaheuristicsHelper import RandomSearchOptimizer

    # Run uniform random search and return the best candidate found.
    result = RandomSearchOptimizer(
      fitnessFunction=lambda x: x,
      lowerBounds=[1, 2, 3],
      upperBounds=[1, 2, 3],
    )
    print(result)

  '''

  # Create a dedicated random generator for reproducibility.
  rng = np.random.default_rng(randomSeed)
  # Materialize the bounds as arrays for vectorized operations.
  lowerBounds = np.asarray(lowerBounds, dtype=float)
  upperBounds = np.asarray(upperBounds, dtype=float)
  # Track the best candidate while streaming candidates one at a time.
  best, bestFitness, history = None, np.inf, []
  for _ in range(iterations):
    candidate = rng.uniform(lowerBounds, upperBounds)
    candidateFitness = float(fitnessFunction(candidate))
    if (candidateFitness < bestFitness):
      best, bestFitness = candidate.copy(), candidateFitness
    history.append(bestFitness)
  # Handle the degenerate zero-iterations call.
  if (best is None):
    best = rng.uniform(lowerBounds, upperBounds)
    bestFitness = float(fitnessFunction(best))
    history = [bestFitness]
  # Return the best solution and the trace.
  return {
    "bestSolution": best.copy(),
    "bestFitness" : float(bestFitness),
    "history"     : history,
  }


def PlotConvergenceCurve(optimizerHistories, labels=None, outputDirectory=None, fileName="ConvergenceCurve", dpi=720,
                         title="Convergence Curve"):
  r'''
  Plot the convergence curves of one or more metaheuristic optimization runs.

  Each history is a per-iteration sequence of the best objective value seen
  so far, as returned by the optimizers' history fields. Curves are drawn
  together for visual comparison, with optional labels and a legend.

  Parameters:
    optimizerHistories (sequence of sequences): One best-so-far history per optimizer run.
    labels (sequence, optional): One legend label per history.
    outputDirectory (str or Path, optional): Directory for the figure files; when None the
  Returns:
    matplotlib.figure.Figure: The generated figure object.
      figure is returned unsaved.
  Raises:
    ValueError: If no histories are given or a label count mismatch occurs.

  Examples
  --------
  .. code-block:: python

    from HMB.MetaheuristicsHelper import PlotConvergenceCurve
    PlotConvergenceCurve([gaHistory, psoHistory], labels=["GA", "PSO"], outputDirectory="figs/")

  '''

  # Import the plotting machinery lazily.
  import matplotlib.pyplot as plt

  # Validate the inputs.
  histories = [list(h) for h in optimizerHistories]
  if (not histories):
    raise ValueError("At least one optimizer history is required")
  if (labels is not None and len(labels) != len(histories)):
    raise ValueError(f"Got {len(histories)} histories but {len(labels)} labels")
  # Draw every curve.
  plt.figure(figsize=(8, 4.5))
  for index, history in enumerate(histories):
    label = labels[index] if (labels is not None) else f"Run {index + 1}"
    plt.plot(history, lw=2, label=label)
  plt.xlabel("Iteration")
  plt.ylabel("Best objective so far")
  plt.title(title)
  plt.legend(loc="best")
  plt.grid(True, alpha=0.3)
  figure = plt.gcf()
  # Save when a destination is requested.
  if (outputDirectory is not None):
    from pathlib import Path as _Path
    outDir = _Path(outputDirectory)
    outDir.mkdir(parents=True, exist_ok=True)
    figure.savefig(outDir / f"{fileName}.png", dpi=dpi, bbox_inches="tight")
    figure.savefig(outDir / f"{fileName}.pdf", dpi=dpi, bbox_inches="tight")
    plt.close(figure)
  return figure


def GreyWolfOptimizer(fitnessFunction, lowerBounds, upperBounds, populationSize=20, iterations=100, randomSeed=None):
  r'''
  Run the Grey Wolf Optimizer (GWO) and return the best candidate found.

  Mimics the leadership hierarchy of a grey wolf pack: the three best
  solutions act as alpha, beta, and delta wolves that guide the pack, and
  the remaining wolves (omegas) update their positions around them while
  the encircling coefficient vectors shrink from 2 to 0 across the run.
  The classic reference is Mirjalili et al. (2014), "Grey Wolf Optimizer",
  Advances in Engineering Software 69.

  Parameters:
    fitnessFunction (callable): Function mapping a 1-D candidate vector to a scalar fitness (smaller is better).
    lowerBounds (sequence): Lower bound per dimension.
    upperBounds (sequence): Upper bound per dimension.
    populationSize (int, optional): Number of wolves in the pack. Default is 20.
    iterations (int, optional): Number of pack updates. Default is 100.
    randomSeed (int, optional): Seed for reproducibility. Default is None.

  Returns:
    dict: A plain dictionary with keys "bestSolution", "bestFitness", and
    "history" (the per-iteration best-so-far fitness trace).

  Examples
  --------
  .. code-block:: python

    from HMB.MetaheuristicsHelper import GreyWolfOptimizer
    sphere = lambda x: float(np.sum(np.asarray(x) ** 2))
    result = GreyWolfOptimizer(sphere, [-5.0, -5.0], [5.0, 5.0], populationSize=10, iterations=50, randomSeed=0)
    result["bestFitness"] < 0.01
    # True

  '''
  # Create a dedicated random generator for reproducibility.
  rng = np.random.default_rng(randomSeed)
  # Materialize the bounds as arrays for vectorized operations.
  lowerBounds = np.asarray(lowerBounds, dtype=float)
  upperBounds = np.asarray(upperBounds, dtype=float)
  dimensions = lowerBounds.size
  # Initialize the pack uniformly inside the bounds.
  pack = rng.uniform(lowerBounds, upperBounds, size=(populationSize, dimensions))
  # Track the best-so-far candidate and the convergence history.
  best, bestFitness, history = None, np.inf, []
  for _ in range(iterations):
    # Evaluate every wolf once per iteration.
    fitness = np.array([float(fitnessFunction(wolf)) for wolf in pack])
    # Record the best-so-far fitness of this iteration.
    bestIndex = int(np.argmin(fitness))
    if (fitness[bestIndex] < bestFitness):
      best, bestFitness = pack[bestIndex].copy(), float(fitness[bestIndex])
    history.append(bestFitness)
    # Rank the three leading wolves (alpha, beta, delta).
    leaders = np.argsort(fitness)[:3]
    # Linearly decay the encircling coefficient from 2 to 0.
    a = 2.0 - 2.0 * (len(history) / float(iterations))
    # Move every omega wolf around the three leaders.
    for wolfIndex in range(populationSize):
      if (wolfIndex in leaders.tolist()):
        continue
      newPosition = pack[wolfIndex].copy()
      for leader in leaders:
        # Draw the coefficient vectors A and C.
        A = 2.0 * a * rng.random(dimensions) - a
        C = 2.0 * rng.random(dimensions)
        # Encircle: X_next = X_leader - A * |C * X_leader - X_wolf|.
        newPosition = newPosition + (pack[leader] - A * np.abs(C * pack[leader] - pack[wolfIndex])) / 3.0
      # Clip the updated position back into the bounds.
      pack[wolfIndex] = np.clip(newPosition, lowerBounds, upperBounds)
  # Handle the degenerate zero-iterations call.
  if (best is None):
    best = rng.uniform(lowerBounds, upperBounds)
    bestFitness = float(fitnessFunction(best))
    history = [bestFitness]
  # Return the best solution and the trace.
  return {
    "bestSolution": best.copy(),
    "bestFitness" : float(bestFitness),
    "history"     : history,
  }


def WhaleOptimization(fitnessFunction, lowerBounds, upperBounds, populationSize=20, iterations=100, b=1.0,
                      randomSeed=None):
  r'''
  Run the Whale Optimization Algorithm (WOA) and return the best candidate found.

  Models the bubble-net feeding behavior of humpback whales: each whale
  either encircles the current best solution (shrinking encircling, with
  the spiral updating positions around the leader) or searches for prey
  randomly, depending on a probability that shifts from exploration to
  exploitation as the coefficient decays. The classic reference is
  Mirjalili & Lewis (2016), "The Whale Optimization Algorithm", Advances in
  Engineering Software 95.

  Parameters:
    fitnessFunction (callable): Function mapping a 1-D candidate vector to a scalar fitness (smaller is better).
    lowerBounds (sequence): Lower bound per dimension.
    upperBounds (sequence): Upper bound per dimension.
    populationSize (int, optional): Number of whales. Default is 20.
    iterations (int, optional): Number of swarm updates. Default is 100.
    b (float, optional): Spiral constant controlling the log-spiral shape. Default is 1.0.
    randomSeed (int, optional): Seed for reproducibility. Default is None.

  Returns:
    dict: A plain dictionary with keys "bestSolution", "bestFitness", and
    "history" (the per-iteration best-so-far fitness trace).

  Examples
  --------
  .. code-block:: python

    from HMB.MetaheuristicsHelper import WhaleOptimization
    sphere = lambda x: float(np.sum(np.asarray(x) ** 2))
    result = WhaleOptimization(sphere, [-5.0, -5.0], [5.0, 5.0], populationSize=10, iterations=50, randomSeed=0)
    result["bestFitness"] < 0.01
    # True

  '''
  # Create a dedicated random generator for reproducibility.
  rng = np.random.default_rng(randomSeed)
  # Materialize the bounds as arrays for vectorized operations.
  lowerBounds = np.asarray(lowerBounds, dtype=float)
  upperBounds = np.asarray(upperBounds, dtype=float)
  dimensions = lowerBounds.size
  # Initialize the pod uniformly inside the bounds.
  pod = rng.uniform(lowerBounds, upperBounds, size=(populationSize, dimensions))
  # Track the best-so-far candidate and the convergence history.
  best, bestFitness, history = None, np.inf, []
  for iteration in range(iterations):
    # Evaluate every whale once per iteration.
    fitness = np.array([float(fitnessFunction(whale)) for whale in pod])
    # Record the best-so-far fitness of this iteration.
    bestIndex = int(np.argmin(fitness))
    if (fitness[bestIndex] < bestFitness):
      best, bestFitness = pod[bestIndex].copy(), float(fitness[bestIndex])
    history.append(bestFitness)
    # Linearly decay the coefficient from 2 to 0.
    a = 2.0 - 2.0 * (iteration / float(iterations))
    # Move each whale by encircling or by spiral, or explore randomly.
    for whaleIndex in range(populationSize):
      r = rng.random()
      A = 2.0 * a * rng.random() - a
      if (r < 0.5):
        if (abs(A) < 1.0):
          # Encircle the best solution.
          distance = np.abs(best - pod[whaleIndex]) if (best is not None) else np.zeros(dimensions)
          newPosition = (best if (best is not None) else pod[whaleIndex]) - A * distance
        else:
          # Explore around a random pod-mate.
          mateIndex = int(rng.integers(0, populationSize))
          distance = np.abs(pod[mateIndex] - pod[whaleIndex])
          newPosition = pod[mateIndex] - A * distance
      else:
        # Bubble-net spiral around the best solution.
        l = rng.uniform(-1.0, 1.0)
        distance = np.abs(best - pod[whaleIndex]) if (best is not None) else np.zeros(dimensions)
        newPosition = distance * np.exp(b * l) * np.cos(2.0 * np.pi * l) + (
          best if (best is not None) else pod[whaleIndex])
      # Clip the updated position back into the bounds.
      pod[whaleIndex] = np.clip(newPosition, lowerBounds, upperBounds)
  # Handle the degenerate zero-iterations call.
  if (best is None):
    best = rng.uniform(lowerBounds, upperBounds)
    bestFitness = float(fitnessFunction(best))
    history = [bestFitness]
  # Return the best solution and the trace.
  return {
    "bestSolution": best.copy(),
    "bestFitness" : float(bestFitness),
    "history"     : history,
  }


def HarrisHawksOptimization(fitnessFunction, lowerBounds, upperBounds, populationSize=20, iterations=100,
                            randomSeed=None):
  r'''
  Run the Harris Hawks Optimization (HHO) and return the best candidate found.

  Models the cooperative rabbit-hunting of Harris hawks: the swarm performs
  soft or hard besiege around the best solution (prey), alternating between
  progressive pounces with random dives and perching, with the energy of the
  rabbit decaying linearly from 2 to 0 (escaping below ``abs(E)`` >= 1 switches to
  exploration). The classic reference is Heidari et al. (2019), "Harris
  hawks optimizer: Algorithm and applications", Future Generation Computer
  Systems 97.

  Parameters:
    fitnessFunction (callable): Function mapping a 1-D candidate vector to a scalar fitness (smaller is better).
    lowerBounds (sequence): Lower bound per dimension.
    upperBounds (sequence): Upper bound per dimension.
    populationSize (int, optional): Number of hawks. Default is 20.
    iterations (int, optional): Number of swarm updates. Default is 100.
    randomSeed (int, optional): Seed for reproducibility. Default is None.

  Returns:
    dict: A plain dictionary with keys "bestSolution", "bestFitness", and
    "history" (the per-iteration best-so-far fitness trace).

  Examples
  --------
  .. code-block:: python

    from HMB.MetaheuristicsHelper import HarrisHawksOptimization
    sphere = lambda x: float(np.sum(np.asarray(x) ** 2))
    result = HarrisHawksOptimization(sphere, [-5.0, -5.0], [5.0, 5.0], populationSize=10, iterations=50, randomSeed=0)
    result["bestFitness"] < 0.1
    # True

  '''
  # Create a dedicated random generator for reproducibility.
  rng = np.random.default_rng(randomSeed)
  # Materialize the bounds as arrays for vectorized operations.
  lowerBounds = np.asarray(lowerBounds, dtype=float)
  upperBounds = np.asarray(upperBounds, dtype=float)
  dimensions = lowerBounds.size
  # Initialize the swarm uniformly inside the bounds.
  swarm = rng.uniform(lowerBounds, upperBounds, size=(populationSize, dimensions))
  # Track the best-so-far candidate and the convergence history.
  best, bestFitness, history = None, np.inf, []
  for iteration in range(iterations):
    # Evaluate every hawk once per iteration.
    fitness = np.array([float(fitnessFunction(hawk)) for hawk in swarm])
    # Record the best-so-far fitness of this iteration.
    bestIndex = int(np.argmin(fitness))
    if (fitness[bestIndex] < bestFitness):
      best, bestFitness = swarm[bestIndex].copy(), float(fitness[bestIndex])
    history.append(bestFitness)
    # Rabbit energy decays from 2 to -2 across the run.
    E = 2.0 * (1.0 - iteration / float(iterations)) * rng.uniform(-1.0, 1.0)
    for hawkIndex in range(populationSize):
      if (abs(E) >= 1.0):
        # Exploration: perch on a random mate or the best hawk.
        mateIndex = int(rng.integers(0, populationSize))
        if (rng.random() < 0.5):
          newPosition = swarm[hawkIndex] + rng.random(dimensions) * (
            swarm[mateIndex] - 2.0 * rng.random() * swarm[hawkIndex])
        else:
          newPosition = (best if (best is not None) else swarm[hawkIndex]) - swarm[
            hawkIndex] - 2.0 * rng.random() * rng.random(dimensions) + rng.uniform(-1.0, 1.0, size=dimensions) * (
                          upperBounds - lowerBounds)
      else:
        # Exploitation: soft then hard besiege around the rabbit.
        jumpStrength = 2.0 * (1.0 - rng.random())
        if (abs(E) >= 0.5):
          # Soft besiege with four progressive pounces.
          newPosition = (
            best - E * abs(jumpStrength * best - swarm[hawkIndex]) if (best is not None) else swarm[hawkIndex])
        else:
          # Hard besiege: dive straight at the rabbit.
          newPosition = best - E * abs(jumpStrength * (best - swarm[hawkIndex])) if (best is not None) else swarm[
            hawkIndex]
      # Clip the updated position back into the bounds.
      swarm[hawkIndex] = np.clip(newPosition, lowerBounds, upperBounds)
  # Handle the degenerate zero-iterations call.
  if (best is None):
    best = rng.uniform(lowerBounds, upperBounds)
    bestFitness = float(fitnessFunction(best))
    history = [bestFitness]
  # Return the best solution and the trace.
  return {
    "bestSolution": best.copy(),
    "bestFitness" : float(bestFitness),
    "history"     : history,
  }
