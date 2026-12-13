# Rigorous Model Comparison (`Model_Comparison_Stats.py`)

> **Companion example:** [`HMB/Examples/Model_Comparison_Stats.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/Model_Comparison_Stats.py)
> **Run it:** `python -m HMB.Examples.Model_Comparison_Stats`
> **Modules used:** `HMB.StatisticalAnalysisHelper`

---

## 1. The Real-World Problem

Five models, ten cross-validation folds, a leaderboard. Model A beats Model B by 0.003
macro-F1. Is that a better model or a better roll of the RNG? Nearly every workshop
paper that answers this question wrong does it the same way: unpaired t-tests on
unpaired data, no correction for testing five models at once, and effect sizes never
reported. This example runs the *correct* protocol end-to-end on a simulated benchmark:
paired tests over shared folds, Benjamini-Hochberg correction, paired effect sizes, and
descriptive statistics — then audits that the planted ground truth (one real gap, one
true tie) is recovered.

## 2. Theory That Matters

**Why pairing matters:** every model sees the *same* ten folds, so fold difficulty is a
shared covariate. The paired test removes it by testing the *per-fold differences*:

```
t = mean(dᵢ) / (std(dᵢ) / √n)          df = n − 1        (paired t-test on fold deltas)
```

With 10 folds that is df = 9 — small, so Wilcoxon's signed-rank test (distribution-free,
median-of-deltas under H₀) is the standard companion when normality of the deltas is
doubtful.

**Why correction matters:** four comparisons at α=0.05 carry a ~18.5% chance of at
least one false "significant difference" (1 − 0.95⁴). **Benjamini-Hochberg** controls
the *false discovery rate*: sort p-values ascending, find the largest k with
`p₍k₎ ≤ (k/m)·α`, reject the first k.

**Effect size over p-value:** `Cohen's d_z = mean(dᵢ) / std(dᵢ)` — the gap in
standard-deviation units. p-values shrink with n; d_z does not. The example reports d_z
alongside every p (|d_z| ≥ 0.8 is conventionally "large").

**The planted ground truth:** modelB ≡ modelA (a true tie, d_z ≈ −0.14) and modelE =
modelA − 0.19 (a planted gap). The protocol must call the first "not different" and the
second "different, d_z ≈ +3.6" — *after* correction.

## 3. Pipeline Diagram

```mermaid
flowchart LR
    A["5 models x 10 folds<br/>planted: A==B tie, E = A - 0.19 gap<br/>shared fold effect"] --> D["DescriptiveTable(modelA folds)<br/>mean + 95% CI"]
    A --> T1["PairedTTest(A, X)"] & T2["WilcoxonSignedRankTest(A, X)"] & E["CohensDPaired(A, X)"]
    T1 --> BH["MultipleComparisonCorrection<br/>method='bh', alpha=0.05"]
    BH --> V{"E rejected AND<br/>B not rejected?"}
    V -- yes --> P["Audit PASS"]
```

## 4. API Table

| Function | Signature | Returns | Notes |
|---|---|---|---|
| `PairedTTest` | `(sampleA, sampleB)` | `{"t", "pValue", "df"}` | NaN-safe: identical samples short-circuit to t=0 |
| `WilcoxonSignedRankTest` | `(sampleA, sampleB)` | `{"statistic"/`**`"pValue"}` | Non-parametric companion; misalignment raises via the shared `_CheckPairedSamples` guard |
| `CohensDPaired` | `(a, b, ddof=1)` | `float` | d_z (paired standardized mean difference) |
| `BenjaminiHochberg` | `(pvals)` | corrected p-values | Direct BH step-up |
| `MultipleComparisonCorrection` | `(pValues, method="bh", alpha=0.05)` | `{"corrected", "rejectNull", "method", "alpha"}` | The one to call in real pipelines |
| `DescriptiveTable` | `(data: 1-D)` | pandas `DataFrame` (1 row × 12 cols) | `mean`, `sd`, `sem`, `median`, `skew`, `kurtosis`, `ci95Low`, `ci95High`, … |

## 5. Reading the Example's Output

- **vs modelB: p=0.66, d_z=−0.14** — the tie is respected: no test reaches for it and
  the tiny negative d_z is fold noise. This is the claim 90% of leaderboards miss.
- **vs modelC/D/E: p ≤ 0.0001, d_z ≥ +2.1** — real gaps, all surviving BH.
- **Corrected decisions `[False, True, True, True]`** — only the modelB comparison fails
  to reject. The gap detection and the tie respect are the audit's two conditions, and
  both must hold simultaneously.

## 6. Pitfalls the Example Encodes

1. **Never compare models on unpaired folds.** The shared-fold design (the example adds
   a common `foldEffect` to every model) is what makes the paired tests honest.
2. **`DescriptiveTable` takes a 1-D array**, not a dict of columns — feed one model's
   fold scores per call (the first draft passed the whole matrix; the fix is in the code).
3. **Report d_z with every p-value.** At n=10, a p=0.001 gap with d_z=0.3 is fragile;
   the same p with d_z=3.6 (as here) is a structural result.
4. **BH is per-question.** If you also test modelC vs modelD later, that is a *new*
   family — do not mix corrected and raw p-values in one table.
5. **Fold-level pairing is the weakest acceptable pairing.** Patient-level pairing
   (same patients in train/test across models) is stronger; fold-level is the floor.

## 7. Adapting to Your Data

- Swap the simulated score matrix for your real CV results (same shape: model →
  per-fold scores) and the audit prints become your paper's Table 2.
- For >2 models omnibus first: Friedman test across models, *then* paired comparisons
  of the winner vs. the rest — the example's A-vs-all layout is the post-hoc stage.
