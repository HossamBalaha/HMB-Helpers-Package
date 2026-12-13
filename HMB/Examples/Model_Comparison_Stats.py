r'''
Example: rigorous model comparison with paired statistical tests.

This example simulates a realistic benchmarking study: five "models" are
evaluated over ten folds on an imbalanced 3-class task, their macro-F1
scores are collected, and the package's statistical machinery decides which
differences are real. It runs the paired t-test and Wilcoxon signed-rank
test between the best model and each competitor, applies the
Benjamini-Hochberg multiple-comparison correction, computes paired effect
sizes, and builds the descriptive table of the fold scores. It audits that
the planted significant gap (vs. the weak model) is detected and that the
planted tie (two equal-strength models) is not called significant. Run:
python -m HMB.Examples.Model_Comparison_Stats
'''

# Import the numpy library.
import numpy as np
# Import the statistical comparison machinery.
from HMB.StatisticalAnalysisHelper import (
  PairedTTest,
  WilcoxonSignedRankTest,
  BenjaminiHochberg,
  CohensDPaired,
  DescriptiveTable,
  MultipleComparisonCorrection,
)


def Main():
  r'''Run the example end-to-end.'''
  # Resolve the study geometry.
  numModels = 5
  # Resolve the fold count.
  numFolds = 10
  # Resolve the fold-level RNG.
  rng = np.random.default_rng(21)

  # Simulate the fold scores: two equally strong leaders, a mid-field model,
  # a noisy tie, and one clearly weaker model (the planted significant gap).
  scores = {
    "modelA": 0.91 + rng.normal(0, 0.015, numFolds),
    "modelB": 0.91 + rng.normal(0, 0.015, numFolds),
    "modelC": 0.87 + rng.normal(0, 0.020, numFolds),
    "modelD": 0.86 + rng.normal(0, 0.025, numFolds),
    "modelE": 0.72 + rng.normal(0, 0.040, numFolds),
  }
  # Enforce the fold pairing: every model sees the SAME folds, so the fold-level
  # noise is shared. Re-draw with a common fold effect to make pairing realistic.
  foldEffect = rng.normal(0, 0.008, numFolds)
  # Rebuild the score matrix with the shared fold effect.
  base = {"modelA": 0.91, "modelB": 0.91, "modelC": 0.87, "modelD": 0.86, "modelE": 0.72}
  # Iterate over the models.
  for name, level in base.items():
    # Compose the fold scores: level + shared fold effect + model noise.
    spread = {"modelA": 0.012, "modelB": 0.012, "modelC": 0.018, "modelD": 0.022, "modelE": 0.035}[name]
    # Write the paired fold scores.
    scores[name] = np.clip(level + foldEffect + rng.normal(0, spread, numFolds), 0.0, 1.0)

  # Stage 1: descriptive statistics of the reference model's fold scores.
  table = DescriptiveTable(scores["modelA"])
  # Read the mean and 95% CI of the reference.
  refMean = float(table["mean"].iloc[0])
  # Read the CI low bound.
  refLo = float(table["ci95Low"].iloc[0])
  # Read the CI high bound.
  refHi = float(table["ci95High"].iloc[0])
  # Print the descriptive summary.
  print(f"Stage 1 - modelA fold scores: mean={refMean:.4f}, 95% CI [{refLo:.4f}, {refHi:.4f}]")
  # Print every model's mean for orientation.
  print("  fold means: " + ", ".join(f"{name}={scores[name].mean():.4f}" for name in scores))

  # Stage 2: paired tests of the reference (modelA) vs. every competitor.
  print(f"\nStage 2 - paired tests vs. modelA (the reference)")
  # Collect the test records.
  records = []
  # Iterate over the competitors.
  for name in ("modelB", "modelC", "modelD", "modelE"):
    # Run the paired t-test.
    tRes = PairedTTest(scores["modelA"], scores[name])
    # Run the Wilcoxon signed-rank test.
    wRes = WilcoxonSignedRankTest(scores["modelA"], scores[name])
    # Compute the paired effect size.
    d = CohensDPaired(scores["modelA"], scores[name])
    # Collect the record.
    records.append({"model": name, "pT": float(tRes["pValue"]), "pW": float(wRes["pValue"]), "d": float(d)})
    # Print one comparison row.
    print(f"  vs {name}: paired-t p={tRes['pValue']:.4f}, Wilcoxon p={wRes['pValue']:.4f}, Cohen's d_z={d:+.2f}")

  # Stage 3: Benjamini-Hochberg correction over the paired-t p-values.
  pvals = [r["pT"] for r in records]
  # Apply the BH correction.
  corrected = MultipleComparisonCorrection(pvals, method="bh", alpha=0.05)
  # Print the corrected decisions.
  print(f"\nStage 3 - Benjamini-Hochberg corrected p-values: {[round(c, 4) for c in corrected['corrected']]}")
  # Print the significance flags.
  print(f"  significant after correction: {corrected['rejectNull']}")

  # Audit: modelE (planted gap) must be significant after correction; modelB (planted tie) must not be.
  idxE = [r["model"] for r in records].index("modelE")
  # Resolve the modelB index.
  idxB = [r["model"] for r in records].index("modelB")
  # Resolve the flags.
  eSignificant = bool(corrected["rejectNull"][idxE])
  # Resolve the tie flag.
  bNotSignificant = (not corrected["rejectNull"][idxB])
  # Print the audit.
  print(f"\nAudit: modelE gap detected={eSignificant}, modelB tie respected={bNotSignificant}")
  # Aggregate the verdict.
  ok = (eSignificant and bNotSignificant)
  # Print the final verdict.
  print(f"Model comparison audit: {'PASS' if (ok) else 'FAIL'}")

  # Return the artifacts for inspection.
  return {"records": records, "corrected": corrected, "ok": ok}


if (__name__ == "__main__"):
  # Execute the example when run as a script.
  Main()
