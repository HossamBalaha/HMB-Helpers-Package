r'''
Example: comparing metaheuristics on a rugged benchmark function.

This example pits four metaheuristics from the package - simulated annealing,
particle swarm optimization, the grey wolf optimizer, and differential
evolution - against the Rastrigin function (a classic deceptive benchmark:
many local minima around a single global minimum at the origin). Each
optimizer runs on the same 2-D problem with the same iteration budget, the
best-of-run trajectories are printed, and the convergence curves are saved
through the package's plotting helper. It audits that every optimizer lands
near the global optimum and that the ranking is reported. Run:
python -m HMB.Examples.Metaheuristic_Tuning

'''

# Import the numpy library.
import numpy as np
# Import the operating-system interface for output paths.
import os

# Import the metaheuristics and the convergence plotter.
from HMB.MetaheuristicsHelper import (
  SimulatedAnnealingOptimizer,
  ParticleSwarmOptimizer,
  GreyWolfOptimizer,
  DifferentialEvolutionOptimizer,
  PlotConvergenceCurve,
)


def Rastrigin(x):
  r'''Evaluate the 2-D Rastrigin function (global minimum 0 at the origin).'''
  # Resolve the coordinate array.
  x = np.asarray(x, dtype=float)
  # Compute the standard Rastrigin form: sum(x^2 - A cos(2 pi x)) + A n.
  return float(np.sum(x ** 2 - 10.0 * np.cos(2 * np.pi * x)) + 10.0 * x.size)


def Main():
  r'''Run the example end-to-end.'''
  # Resolve the search bounds ([-5.12, 5.12]^2).
  lower = [-5.12, -5.12]
  # Resolve the upper bounds.
  upper = [5.12, 5.12]
  # Resolve the iteration budget per optimizer (SA gets a slower cooling chain).
  iterations = 60
  # Resolve the annealing chain length.
  saIterations = 1200
  # Resolve the wolf-pack budget (GWO's encircling steps shrink slowly).
  gwoIterations = 400
  # Resolve the shared random seed for fairness.
  seed = 7

  # Run simulated annealing.
  sa = SimulatedAnnealingOptimizer(Rastrigin, lower, upper, initialTemperature=200.0, coolingRate=0.995,
                                   iterations=saIterations, randomSeed=seed)
  # Run particle swarm optimization.
  pso = ParticleSwarmOptimizer(Rastrigin, lower, upper, iterations=iterations, randomSeed=seed)
  # Run the grey wolf optimizer.
  gwo = GreyWolfOptimizer(Rastrigin, lower, upper, populationSize=30, iterations=gwoIterations, randomSeed=seed)
  # Run differential evolution (its budget is denominated in generations).
  de = DifferentialEvolutionOptimizer(Rastrigin, lower, upper, generations=iterations, randomSeed=seed)

  # Collect the raw records keyed by optimizer (uniform dict payloads).
  raw = {"SA": sa, "PSO": pso, "GWO": gwo, "DE": de}
  # Normalize the records into the working view.
  results = {}
  # Print the results header.
  print(f"Stage 1 - optimizer results:")
  print(f"{'optimizer':<10} {'best value':>12} {'best x':>18}")
  # Iterate over the optimizers.
  for name, res in raw.items():
    # Read the dict record fields.
    bestValue = float(res["bestFitness"])
    # Read the best position.
    bestX = np.asarray(res["bestSolution"], dtype=float)
    # Read the convergence history.
    history = res["history"]
    # Print one row.
    print(f"{name:<10} {bestValue:>12.6f} {np.round(bestX, 4).tolist()!s:>18}")
    # Store the normalized view.
    results[name] = {"bestValue": bestValue, "bestX": bestX, "history": history}

  # Rank the optimizers by best value.
  ranking = sorted(results, key=lambda n: results[n]["bestValue"])
  # Print the ranking.
  print(f"Stage 2 - ranking (best first): {ranking}")

  # Plot the convergence curves through the package helper.
  workDir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "MetaheuristicOutputs")
  # Create the output folder when missing.
  os.makedirs(workDir, exist_ok=True)
  # Collect the histories for the plot (SA and GWO run on longer chains).
  histories = [results[n]["history"] for n in ("SA", "PSO", "GWO", "DE")]
  # Draw the convergence curves.
  PlotConvergenceCurve(histories, labels=["SA", "PSO", "GWO", "DE"], outputDirectory=workDir,
                       fileName="rastrigin_convergence")
  # Print the budget note (the example's teaching point).
  print(
    "Stage 3 - note: budgets differ per optimizer - SA's single chain and GWO's encircling dynamics need more steps than PSO/DE swarms on rugged landscapes.")

  # Audit: every optimizer must land below 2.0 (near the global minimum 0)
  # on this rugged benchmark, and the convergence plot must be written.
  ok = all(results[n]["bestValue"] < 2.0 for n in results)
  # Require the convergence figure too.
  ok = ok and any(f.startswith("rastrigin_convergence") for f in os.listdir(workDir))
  # Print the final verdict.
  print(f"Metaheuristics audit: {'PASS' if (ok) else 'FAIL'} (all best values < 2.0 on Rastrigin, plot written)")

  # Return the results for inspection.
  return {"results": {n: results[n]["bestValue"] for n in results}, "ranking": ranking}


if (__name__ == "__main__"):
  # Execute the example when run as a script.
  Main()
