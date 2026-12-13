# Radiomics Screening Workflow (`Radiomics_Screening_Workflow.py`)

> **Companion example:** [`HMB/Examples/Radiomics_Screening_Workflow.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/Radiomics_Screening_Workflow.py)
> **Run it:** `python -m HMB.Examples.Radiomics_Screening_Workflow`
> **Modules used:** `HMB.HandCraftedFeatures`, `HMB.StatisticalAnalysisHelper` (`MannWhitneyUTest`, `CalculateCorrelation`), `HMB.MachineLearningHelper` (`PerformClustering`)
> **Audience:** beginners who extracted features and now ask "which matter, which repeat each other, do they cluster patients?"

---

## 1. The Real-World Problem

Feature extraction is day one; the study lives or dies on what happens next:
**screening** (does each feature separate the groups?), **redundancy analysis**
(features that restate each other inflate every importance ranking), and
**structure discovery** (do the survivors cluster patients into the known
phenotypes?). Run in that order, on a two-phenotype phantom cohort, with the audit
checking all three answers at once.

## 2. What the Pipeline Does

```mermaid
flowchart LR
    A["20 phantoms:<br/>10 smooth / 10 textured<br/>(planted speckle)"] --> B["FirstOrderFeatures2D<br/>+ GLCM matrix -> features<br/>(Variance, StdDev, Entropy, Homogeneity)"]
    B --> C["per feature:<br/>MannWhitneyUTest<br/>(textured vs smooth)"]
    C --> D["redundancy:<br/>CalculateCorrelation<br/>(glcm_Entropy, glcm_Homogeneity)"]
    D --> E["PerformClustering(kmeans, k=2)<br/>on the non-redundant top features"]
    E --> F{"audit: best p < 0.01 AND<br/>|r| > 0.9 AND cluster ==<br/>phenotype partition?"}
```

## 3. API Table

| Function | Signature | Returns | Notes |
|---|---|---|---|
| `FirstOrderFeatures2D` | `(img, mask, isNorm=True, ignoreZeros=True)` | **tuple `(dict, hist2D)`** — unpack it | Scalar keys: `Min, Max, Count, Sum, Mean, Variance, Standard Deviation, Skewness, Kurtosis, Excess Kurtosis` (no Entropy/Energy — this example's first KeyError) |
| `CalculateGLCMCooccuranceMatrix` → `CalculateGLCMFeaturesOptimized` | `(image, d, theta, ...)` → `(coMatrix)` | ndarray → `{"Energy","Contrast","Homogeneity","Entropy","Dissimilarity",...}` | Quantize to ~32 levels first (radiomics convention) |
| `MannWhitneyUTest` | `(sample1, sample2, alternative)` | `{"statistic", "pValue"}` | The screening test |
| `CalculateCorrelation` | `(x, y, method="pearson")` | `{"coefficient", "pValue", "method", "n"}` | Read `["coefficient"]` — formatting the dict directly is the classic crash |
| `PerformClustering` | `(data, method="kmeans", numClusters, randomState)` | `{"labels", "model", ...}` | Read `["labels"]` |

## 4. Reading the Example's Output

- **The screen works exactly as designed:** GLCM Entropy and Homogeneity separate at
  p = 0.000183 while first-order Variance/StdDev sit at p = 1.0 — because the planted
  signal is *texture*, not intensity spread. The feature families tell you what kind
  of difference exists; that is why you extract more than one family.
- **The redundancy check finds r = −1.000:** Entropy and Homogeneity are perfectly
  anticorrelated on this cohort — they are the *same information* flipped. Keeping
  both would double-count texture in any downstream model; keep one.
- **KMeans on the non-redundant pair recovers the phenotype partition exactly** — the
  screening features are not just significant, they *carry the structure*.

## 5. Pitfalls the Example Encodes

1. **`FirstOrderFeatures2D` returns a (dict, histogram) tuple**, and its keys are the
   11 listed scalars — neither `Entropy` nor `Energy` exists there (GLCM owns those).
2. **`CalculateCorrelation` returns a record** — `f"{result:+.3f}"` crashes with a
   TypeError; read `result["coefficient"]`.
3. **Screen → deduplicate → cluster, in that order:** clustering on correlated
   duplicates weights one axis twice (the example clusters on exactly the
   non-redundant pair for this reason).
4. **Perfect correlation (|r| = 1.0) is a smell, not a triumph** — it usually means
   two features are monotone transforms of each other on *this* cohort; verify on a
   cohort where they can differ before declaring them identical forever.
