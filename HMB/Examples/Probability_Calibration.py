r'''
Example: calibrating and auditing multi-class probability predictions.

This example trains nothing: it synthesizes an over-confident classifier's
logits for a 3-class problem (the classic modern-network pathology), then
walks the package's calibration stack: the fitted Platt and temperature
calibrators, the region-wise and equal-width ECE diagnostics, the
multiclass Brier score, and the reliability-diagram plot. It audits that
temperature scaling reduces ECE and Brier on held-out data while Platt
scaling stays in range, i.e. the calibrators measurably fix the planted
over-confidence. Run: python -m HMB.Examples.Probability_Calibration

'''

# Import the numpy library.
import numpy as np
# Import the operating-system interface for output paths.
import os

# Import the calibration stack.
from HMB.PerformanceMetrics import (
  PlattCalibrator,
  TemperatureScaler,
  SanitizeProbabilityMatrix,
  ComputeRegionWiseEce,
  ComputeEqualWidthEce,
  ComputeMulticlassBrierScore,
  ComputeECEPlotReliability,
)


def Main():
  r'''Run the example end-to-end.'''
  # Resolve the problem geometry.
  numClasses = 3
  # Resolve the sample count.
  n = 1200
  # Resolve the RNG.
  rng = np.random.default_rng(13)

  # Synthesize a 3-class corpus with a PLANTED over-confidence pathology:
  # the raw logits are scaled by 3.5, so the softmax is far too sharp.
  y = rng.choice([0, 1, 2], size=n, p=[0.5, 0.3, 0.2])
  # Draw the honest class-conditional logits.
  honest = rng.normal(0.0, 1.0, size=(n, numClasses))
  # Push the true class's logit up so the problem is learnable.
  honest[np.arange(n), y] += 2.0
  # Apply the over-confidence amplification (the pathology to fix).
  logitsRaw = honest * 3.5
  # Split into calibration (fit) and audit (held-out) halves.
  half = n // 2
  # Resolve the calibration split.
  calLogits, calY = logitsRaw[:half], y[:half]
  # Resolve the audit split.
  tstLogits, tstY = logitsRaw[half:], y[half:]

  # Stage 0: the uncalibrated baseline (plain softmax of the raw logits).
  def Softmax(z):
    r'''
    Stabilize by the row max.

    Parameters:
      z (Any): Value supplied by the caller.

    Examples
    --------
    .. code-block:: python

      # Stabilize by the row max (called inside its enclosing scope).
      result = Softmax(z=None)
      print(result)

    '''
    # Stabilize by the row max.
    z = z - z.max(axis=1, keepdims=True)
    # Exponentiate.
    e = np.exp(z)
    # Normalize.
    return e / e.sum(axis=1, keepdims=True)

  # Compute the baseline probabilities.
  baseProba = Softmax(tstLogits)

  # Compute the baseline region-wise ECE (headline = population-weighted mean of regions).
  def RegionEce(probas, labels):
    r'''
    Query the per-region report.

    Parameters:
      probas (Any): Value supplied by the caller.
      labels (Any): Value supplied by the caller.

    Examples
    --------
    .. code-block:: python

      # Query the per-region report (called inside its enclosing scope).
      result = RegionEce(probas=None, labels="value")
      print(result)

    '''
    # Query the per-region report.
    report = ComputeRegionWiseEce(probas, labels, numBins=10)
    # Weighted mean over the populated regions.
    total = sum(r["NumRows"] for r in report.values())
    # Aggregate the region ECEs.
    return sum(r["Ece"] * r["NumRows"] for r in report.values()) / max(total, 1)

  # Resolve the baseline ECE.
  baseEce = RegionEce(baseProba, tstY)
  # Compute the baseline Brier score.
  baseBrier = ComputeMulticlassBrierScore(tstY, baseProba, numClasses=numClasses)
  # Print the baseline.
  print(f"Baseline (uncalibrated): ECE={baseEce:.4f}, Brier={baseBrier:.4f}")

  # Stage 1: fit the temperature scaler on the calibration split.
  temp = TemperatureScaler()
  # Fit the temperature.
  temp.Fit(calLogits, calY)
  # Read the fitted temperature.
  print(f"Stage 1 - fitted temperature T = {temp.temperature:.4f} (>1 means the raw scores were over-confident)")

  # Stage 2: fit the Platt calibrator on the same split.
  platt = PlattCalibrator()
  # Fit the Platt logistic.
  platt.Fit(calLogits, calY)
  # Print the Platt state.
  print(f"Stage 2 - Platt fitted (identity fallback: {platt.identityFallback})")

  # Stage 3: apply both calibrators to the held-out split and audit.
  tempProba = temp.Transform(tstLogits)
  # Transform through Platt.
  plattProba = platt.Transform(tstLogits)
  # Sanitize both through the canonical probability helper.
  tempProba = SanitizeProbabilityMatrix(tempProba)
  # Sanitize Platt output.
  plattProba = SanitizeProbabilityMatrix(plattProba)
  # Compute the temperature ECE.
  tempEce = RegionEce(tempProba, tstY)
  # Compute the Platt ECE.
  plattEce = RegionEce(plattProba, tstY)
  # Compute the temperature Brier.
  tempBrier = ComputeMulticlassBrierScore(tstY, tempProba, numClasses=numClasses)
  # Compute the Platt Brier.
  plattBrier = ComputeMulticlassBrierScore(tstY, plattProba, numClasses=numClasses)
  # Print the calibrated comparison.
  print(f"Stage 3 - temperature-scaled: ECE={tempEce:.4f}, Brier={tempBrier:.4f}")
  # Print the Platt row.
  print(f"        - Platt-scaled:       ECE={plattEce:.4f}, Brier={plattBrier:.4f}")

  # Stage 4: equal-width ECE cross-check (the classic 10-bin estimator).
  confidences = tempProba.max(axis=1)
  # Resolve the correctness flags.
  correctness = (tempProba.argmax(axis=1) == tstY).astype(float)
  # Compute the equal-width ECE.
  ewEce = ComputeEqualWidthEce(confidences, correctness, numBins=10)
  # Print the cross-check.
  print(f"Stage 4 - equal-width ECE of the temperature-scaled output: {ewEce:.4f}")

  # Stage 5: reliability diagram through the plotting helper.
  workDir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "CalibrationOutputs")
  # Create the output folder when missing.
  os.makedirs(workDir, exist_ok=True)
  # Plot the reliability diagram of the calibrated probabilities (confidences vs correctness).
  ComputeECEPlotReliability(
    tempProba.max(axis=1),
    tempProba.argmax(axis=1),
    tstY,
    nBins=10,
    title="Reliability diagram of the temperature-scaled output",
    display=False,
    save=True,
    fileName=os.path.join(workDir, "reliability_temperature.pdf"),
  )

  # Audit: temperature scaling must reduce BOTH ECE and Brier on held-out data.
  ok = (tempEce < baseEce) and (tempBrier < baseBrier)
  # Print the final verdict.
  print(
    f"Calibration audit: {'PASS' if (ok) else 'FAIL'} (ECE {baseEce:.4f} -> {tempEce:.4f}, Brier {baseBrier:.4f} -> {tempBrier:.4f})")

  # Return the artifacts for inspection.
  return {"baseEce": baseEce, "tempEce": tempEce, "plattEce": plattEce, "baseBrier": baseBrier, "tempBrier": tempBrier,
          "T"      : temp.temperature}


if (__name__ == "__main__"):
  # Execute the example when run as a script.
  Main()
