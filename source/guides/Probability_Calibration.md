# Probability Calibration (`Probability_Calibration.py`)

> **Companion example:** [`HMB/Examples/Probability_Calibration.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/Probability_Calibration.py)
> **Run it:** `python -m HMB.Examples.Probability_Calibration`
> **Modules used:** `HMB.PerformanceMetrics`

---

## 1. The Real-World Problem

A screening model says "72% malignant". The biopsy queue, the patient conversation, and
the triage protocol all depend on that number *meaning what it says*. Modern networks
famously do not: deep nets are systematically **over-confident** (Guo et al. 2017 — a
typical ResNet claiming 90%+ confidence is right ~70% of the time). Accuracy is
untouched; the *probability* is a lie. Calibration fixes the mapping from logits to
honest posterior confidence, using one scalar or two parameters — no retraining.

This example plants the exact pathology (logits scaled ×3.5), then measures the damage
and the repair with the package's full calibration stack.

## 2. Theory That Matters

**Temperature scaling** (single parameter T, fitted on held-out NLL):

```
softmax_T(z)ᵏ = exp(zᵏ/T) / Σⱼ exp(zʲ/T)
```

- `T > 1` **softens** probabilities (over-confidence repair); `T < 1` sharpens.
- T preserves the **argmax** — accuracy, top-1 decisions, and AUROC never change.
  Only the confidence values move. That is why the fitted T = 1.82 is *diagnostic*:
  it says the raw scores were ~82% too sharp.

**Platt scaling** fits a per-class logistic map on the logits; with multi-class data it
behaves like a learned temperature with a bias, and here it edges out pure temperature
(ECE 0.032 vs 0.062) because the planted distortion is monotone-per-class.

**Measuring miscalibration — ECE (Expected Calibration Error):** bin predictions by
confidence, then

```
ECE = Σ_b (n_b / N) · |acc(b) − conf(b)|
```

The package offers two binnings: **region-wise** (confidence-quantile bins — equal
sample counts, the robust choice) and **equal-width** (fixed 0.1 bins — the classic
paper convention, but top bins are sparsely populated). **Brier score** audits the full
distribution, not just the top class:

```
Brier = (1/n) Σᵢ Σₖ (pᵢₖ − yᵢₖ)²
```

## 3. Pipeline Diagram

```mermaid
flowchart LR
    A["3-class logits<br/>planted overconfidence: x3.5"] --> S["Split: 600 cal / 600 held-out"]
    S --> B["Baseline softmax<br/>ECE 0.0955, Brier 0.2350"]
    S --> T["TemperatureScaler.Fit<br/>(grid + LBFGS on NLL) -> T = 1.817"]
    S --> PL["PlattCalibrator.Fit<br/>(per-class logistic)"]
    T --> C["Transform -> SanitizeProbabilityMatrix<br/>ECE 0.0617, Brier 0.2178"]
    PL --> C2["ECE 0.0318, Brier 0.2135"]
    C --> EW["Equal-width ECE cross-check: 0.0155"]
    C --> RD["Reliability diagram (PDF)"]
    C & C2 --> D{"ECE and Brier both<br/>improved on held-out?"}
    D -- yes --> P["Audit PASS"]
```

## 4. API Table

| Function | Signature | Returns | Notes |
|---|---|---|---|
| `TemperatureScaler.Fit` | `(logits, labels)` | sets `.temperature` | Grid + LBFGS on validation NLL; prints its provenance line |
| `TemperatureScaler.Transform` | `(logits)` | calibrated probas | Preserves argmax |
| `PlattCalibrator.Fit` | `(logits, labels)` | fitted state | `.identityFallback` = True if the logistic degenerated |
| `PlattCalibrator.Transform` | `(logits)` | calibrated probas | Falls back to clamped identity if unfittable |
| `ComputeRegionWiseEce` | `(probas, labels, numBins=10)` | `{"Region_k": {"NumRows", "Ece", "MeanConfidence", "RegionAccuracy"}}` | **Per-region report** — headline ECE = NumRows-weighted mean (the example builds `RegionEce()` for exactly this) |
| `ComputeEqualWidthEce` | `(confidences, correctness, numBins=10)` | `float` | Confidence-accuracy pairing; the 10-bin paper convention |
| `ComputeMulticlassBrierScore` | `(yTrue, yProb, numClasses)` | `float` | Full-distribution audit; lower is better |
| `SanitizeProbabilityMatrix` | `(probas)` | sanitized float32 matrix | Clip → nan_to_num → row-renormalize; the canonical pre-audit step |
| `ComputeECEPlotReliability` | `(confidences, predictions, labels, nBins=15, …, save=…)` | reliability diagram | Takes 1-D confidences + predicted labels, not proba matrices |

## 5. Reading the Example's Output

- **T = 1.8173** — the fitted temperature quantifies the planted ×3.5 overconfidence
  (the mapping is monotone, so a single scalar captures most of it).
- **ECE 0.0955 → 0.0617 (T) / 0.0318 (Platt)** and **Brier 0.2350 → 0.2178 / 0.2135**:
  both calibrators improve *both* diagnostics on held-out data — the audit demands
  this because ECE alone can "improve" while the full distribution gets worse.
- **Region-wise vs equal-width (0.0617 vs 0.0155)**: the same probabilities score
  differently under the two binnings — report *which* ECE you use; reviewers ask.

## 6. Pitfalls the Example Encodes

1. **Fit on held-out, never on training data.** Calibration fitted where the model was
   trained learns *under*-confidence (the model already fits those labels). The
   example splits 600/600 first.
2. **ECE is binned — a discrete estimator.** 10 bins on 6 samples is noise; the example
   uses 600. Small validation sets: use fewer bins or report the reliability diagram.
3. **Region-wise returns a report, not a scalar.** Sum/weight it yourself (the
   `RegionEce` closure in the example is the reusable idiom).
4. **Sanitize before scoring.** A calibrator can emit NaN rows on degenerate input;
   `SanitizeProbabilityMatrix` is the pipeline's guard between calibration and any
   metric.
5. **Accuracy is unchanged** — if your top-1 accuracy moved after temperature scaling,
   you fitted T on the test set or leaked somewhere else.

## 7. Adapting to Your Data

- Swap the synthetic logits for your model's validation logits; the whole example is
  parameter-free from that point on.
- For decision thresholds (not just confidence): fit the calibrator first, then search
  the threshold on the *calibrated* probabilities — searching on miscalibrated scores
  anchors the operating point to a lie.
