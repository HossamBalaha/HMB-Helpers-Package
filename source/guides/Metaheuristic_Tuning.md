# Metaheuristic Tuning on a Deceptive Benchmark (`Metaheuristic_Tuning.py`)

> **Companion example:** [`HMB/Examples/Metaheuristic_Tuning.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/Metaheuristic_Tuning.py)
> **Run it:** `python -m HMB.Examples.Metaheuristic_Tuning`
> **Modules used:** `HMB.MetaheuristicsHelper`

---

## 1. The Real-World Problem

You have a fitness landscape with no gradient — a 12-hyperparameter model fusion, a
scheduling policy, a feature-selection bitmask — and a budget of a few thousand
evaluations. Four families of solvers compete for your evaluations: single-chain
annealing, swarm intelligence, pack encircling, and population recombination. Which one
do you trust? The honest answer is: *test them on a landscape whose deception is
known*, because the failure mode of every one of them is "confidently stuck in a local
minimum".

That benchmark is **Rastrigin**: a paraboloid with a cosine ripple that seeds
~O(20) local minima per dimension around a single global minimum at the origin. A
solver that cannot escape the ripple gets 1.0–5.0 instead of 0.0, and *looks*
converged while doing so.

## 2. Theory That Matters

```
Rastrigin(x) = Σᵢ [ xᵢ² − 10·cos(2πxᵢ) ] + 10·d      (d = dimensions)
```

Local minima sit at every integer lattice point; the ripple amplitude is 10·d, so a
1-unit miscalibration (x ≈ ±1.95 instead of 0) costs ~4–5 in fitness — invisible on a
progress plot's y-axis.

| Optimizer | Escape mechanism | Needs (this example) | Result |
|---|---|---|---|
| **SA** | Probabilistic uphill moves, geometric cooling T₀=200, α=0.995 | 1200 chain steps | 0.868 |
| **PSO** | Velocity + social/cognitive attraction, swarm=30 | 60 iterations | 0.0005 |
| **GWO** | Alpha/beta/delta pack encircling, shrinking `a` | 400 iterations | 0.362 |
| **DE** | Differential recombination (rand/1/bin) | 60 generations | 0.0006 |

The **budget asymmetry is the lesson**: single-chain and pack methods need 6–20× more
evaluations than swarm methods on rugged landscapes, because their diversification
decays with the iteration count (SA's temperature, GWO's `a`) while PSO/DE keep full
population recombination until the end.

## 3. Pipeline Diagram

```mermaid
flowchart LR
    R["Rastrigin 2-D<br/>lower=[-5.12,-5.12]<br/>upper=[+5.12,+5.12]"] --> SA["SimulatedAnnealingOptimizer<br/>T0=200, alpha=0.995, 1200 steps"]
    R --> PSO["ParticleSwarmOptimizer<br/>swarm=30, 60 iters"]
    R --> GWO["GreyWolfOptimizer<br/>pack=30, 400 iters"]
    R --> DE["DifferentialEvolutionOptimizer<br/>generations=60"]
    SA & PSO & GWO & DE --> B["{bestSolution, bestFitness, history}"]
    B --> C["PlotConvergenceCurve<br/>(rastrigin_convergence.png)"]
    B --> D{"all bestFitness < 2.0?"}
    D -- yes --> P["Audit PASS (plot written)"]
```

## 4. API Table

| Function | Signature | Returns | Notes |
|---|---|---|---|
| `SimulatedAnnealingOptimizer` | `(fitnessFunction, lowerBounds, upperBounds, initialTemperature=100.0, coolingRate=0.95, iterations=1000, stepSize=None, randomSeed=None)` | `{"bestSolution", "bestFitness", "currentSolution", "currentFitness", "history"}` | Slow cooling (α→0.995) is what makes it work |
| `ParticleSwarmOptimizer` | `(..., swarmSize=30, iterations=100, inertia=0.7, cognitive=1.5, social=1.5)` | `{"bestSolution", "bestFitness", "history"}` | The fastest default here |
| `GreyWolfOptimizer` | `(fitnessFunction, lowerBounds, upperBounds, populationSize=20, iterations=100, randomSeed=None)` | same dict | Needs a longer budget on rugged terrain |
| `DifferentialEvolutionOptimizer` | `(..., populationSize=30, generations=100, differentialWeight=0.8, crossoverProbability=0.9)` | same dict | **`generations=`, not `iterations=`** — the classic first-call typo |
| `PlotConvergenceCurve` | `(optimizerHistories, labels=None, outputDirectory=None, fileName="ConvergenceCurve", dpi=720)` | matplotlib figure | Histories = the `history` lists of the dicts |

All fitness values are **minimized**.

## 5. Reading the Example's Output

- PSO/DE land at **0.0005** — effectively the global minimum; their history plots drop
  vertically and stay there.
- SA at **0.868** after a 1200-step chain: with T₀=200/α=0.995, the final temperature is
  200·0.995¹²⁰⁰ ≈ 0.98 — enough liquidity to escape the ±1 lattice but not to polish to
  0; a longer chain or slower cooling would finish the job.
- GWO at **0.362** with 400 iterations: the shrinking `a` schedule had to be long enough
  to first *wander* (explore) and then *encircle* (exploit); at 60 iterations it froze
  at 5.1 (a lattice minimum) — the example deliberately shows both budget regimes.
- The printed note is part of the deliverable: **budgets differ per optimizer family**
  — comparing them at equal iteration counts is a category error.

## 6. Pitfalls the Example Encodes

1. **`iterations` vs `generations`.** DE's parameter is `generations`; the first run
   of this example crashed on exactly that (the fix is in the code).
2. **Equal-budget comparisons are unfair across families.** SA is one evaluation per
   step; PSO-30 is 30 per iteration. Budget in **fitness evaluations**, not iterations.
3. **Seed everything.** Rastrigin rankings at n=2 flip with seeds; `randomSeed` is on
   every optimizer for reproducible leaderboards.
4. **`history` lengths differ** (SA: per-step; GWO: per-iteration best). The
   convergence plot joins whatever each history is — interpret slopes per optimizer,
   not across.
5. **Convergence ≠ optimality.** A flat tail means *stable*, not *global* — cross-check
   with restarts (multi-seed) before shipping a tuned configuration.

## 7. Adapting to Your Data

- Replace `Rastrigin` with your evaluation function (it receives the candidate vector
  and must return a scalar).
- For real hyperparameter search: run 3 seeds × your favorite 2 families, take the
  best-of-runs, and keep the convergence plots as the audit trail for "we did try to
  escape local minima".
