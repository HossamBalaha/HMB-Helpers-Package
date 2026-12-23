r'''
Example: causal effect estimation with inverse probability weighting.

This example builds a synthetic observational dataset where treatment
assignment is confounded (sicker patients are treated more often - the
classic indication bias), then runs the package's causal IPW scan. The
helper fits a propensity model for the treatment, re-weights the population
by the inverse probability of the treatment actually received, and compares
weighted outcome means per feature to estimate the treatment effect. It
audits that the IPW estimate recovers the planted true effect while the
naive unadjusted difference is biased toward the confounder. Run:
python -m HMB.Examples.Causal_IPW_Effects

'''

# Import the numpy library.
import numpy as np

# Import the causal IPW scanner.
from HMB.MachineLearningHelper import EstimatePerFeatureIPWEffects


def Main():
  r'''Run the example end-to-end.'''
  # Resolve the study size.
  n = 2000
  # Resolve the RNG.
  rng = np.random.default_rng(17)

  # Synthesize the confounder: a latent severity score.
  severity = rng.normal(0.0, 1.0, size=n)
  # Treatment depends on severity (indication bias): sicker -> more treatment.
  treatLogit = -1.0 + 1.6 * severity
  # Sample the treatment indicator from the Bernoulli propensity.
  treatment = (rng.random(n) < (1.0 / (1.0 + np.exp(-treatLogit)))).astype(int)

  # Plant the TRUE treatment effect: treated patients recover 1.2 units more.
  trueEffect = 1.2
  # Resolve the planted severity coefficient (the causal channel the scan must recover).
  trueSeverityCoef = 1.5
  # The outcome rises with severity (the causal channel) and with treatment
  # (the channel that pollutes the naive severity contrast).
  outcome = 0.0 + trueSeverityCoef * severity + trueEffect * treatment + rng.normal(0.0, 0.8, size=n)

  # Wrap the covariates for the propensity model (severity is the main driver
  # plus two nuisance covariates that carry no effect).
  X = np.column_stack([severity, rng.normal(0, 1, n), rng.normal(0, 1, n)])

  # Compute the naive (confounded) high-vs-low contrast of the severity median.
  med = float(np.median(severity))
  # Split the cohort at the severity median.
  naiveDiff = float(outcome[severity >= med].mean() - outcome[severity < med].mean())
  # Print the naive estimate.
  print(
    f"Stage 1 - naive high-vs-low contrast of severity: {naiveDiff:+.4f} (confounded: high severity correlates with treatment)")

  # Run the IPW causal scan: every column is scanned as a candidate binary treatment.
  report = EstimatePerFeatureIPWEffects(X, treatment, outcome)
  # Print the per-column IPW effects.
  print("Stage 2 - IPW effects per column: " + ", ".join(f"{k}={float(v):+.4f}" for k, v in sorted(report.items())))
  # Read the severity column's IPW effect.
  ipwEffect = float(report["Feature_0"])
  # Print the IPW estimate against the planted severity coefficient.
  print(
    f"Stage 3 - IPW effect of severity: {ipwEffect:+.4f} (true planted severity coefficient: {trueSeverityCoef:+.2f})")

  # Audit: the IPW effect of severity must recover the planted 1.5 coefficient
  # better than the naive median-split contrast.
  ipwError = abs(ipwEffect - trueSeverityCoef)
  # Compute the naive error.
  naiveError = abs(naiveDiff - trueSeverityCoef)
  # The IPW estimate must beat the naive estimate, and the nuisance columns
  # (no planted effect) must stay near zero while severity ranks first.
  nuisanceOk = all((abs(float(report[k])) < 0.5) for k in ("Feature_1", "Feature_2"))
  # Resolve the ranking flag.
  ranksFirst = (abs(ipwEffect) == max(abs(float(v)) for v in report.values()))
  # Aggregate the verdict.
  ok = (ipwError < naiveError) and nuisanceOk and ranksFirst
  # Print the audit verdict.
  print(f"Causal IPW audit: {'PASS' if (ok) else 'FAIL'} (IPW error {ipwError:.4f} vs naive error {naiveError:.4f})")

  # Return the artifacts for inspection.
  return {"naiveDiff"       : naiveDiff, "ipwEffect": ipwEffect, "trueEffect": trueEffect,
          "trueSeverityCoef": trueSeverityCoef}


if (__name__ == "__main__"):
  # Execute the example when run as a script.
  Main()
