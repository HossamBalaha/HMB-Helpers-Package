# Radiomics Feature Study (`Radiomics_Feature_Study.py`)

> **Companion example:** [`HMB/Examples/Radiomics_Feature_Study.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/Radiomics_Feature_Study.py)
> **Run it:** `python -m HMB.Examples.Radiomics_Feature_Study`
> **Modules used:** `HMB.HandCraftedFeatures`

---

## 1. The Real-World Problem

Radiomics promises to turn a medical image into a *measurable biomarker*: quantify
lesion texture and shape with reproducible formulas, feed the numbers to statistics and
models, and get clinically interpretable evidence. Two tissue phenotypes that a
pathologist calls "smooth" vs. "gritty" must *separate in the numbers* — or the feature
code is wrong. This example builds phantom lesions with a **planted texture signal**
(speckled vs. smooth interiors), extracts the package's radiomic feature families, and
audits the separation: the top feature must be a GLCM texture feature and its
single-feature AUC must reach ≥ 0.9.

## 2. Theory That Matters

**The feature families:**

- **First-order statistics** — intensity histogram moments inside the mask: mean,
  variance, skewness, kurtosis, energy, entropy. *Location-independent*: they ignore
  spatial arrangement entirely.
- **GLCM texture** (Gray-Level Co-occurrence Matrix) — count how often grey level `i`
  sits at displacement `(d, θ)` from grey level `j`, then summarize the matrix:
  - **Entropy** of the co-occurrence distribution: high when adjacent pixels disagree
    often = *gritty*.
  - **Homogeneity** (inverse-difference moment): high when co-occurring levels are
    close = *smooth*.
  - **Contrast / dissimilarity**: weighted distance of co-occurring levels = the
    speckle amplitude.
- **Shape features** — mask-only descriptors: area, perimeter, centroid, bounding box.
  Constant by construction here (same disk for every phantom) — the *negative control*.

**Why quantize to 32 grey levels first?** GLCM counts co-occurrence *pairs*; at 256
levels on a 64×64 lesion the matrix is mostly zeros. Standard radiomics practice
(IBSI) discretizes intensity before texture so the statistics are population-stable.

**The audit metric — standardized contrast and AUC:** contrast `d = (μ₂−μ₁)/s_pooled`
ranks features; the rank-based AUC (Mann-Whitney statistic)

```
AUC = (R₁ − n₁(n₁+1)/2) / (n₁·n₂)
```

measures single-feature separability *without any classifier* — 1.0 means the feature
orders the two classes perfectly.

## 3. Pipeline Diagram

```mermaid
flowchart LR
    A["24 phantoms (64x64, disk mask)<br/>homogeneous: noise σ=4<br/>heterogeneous: speckle σ=26"] --> Q["Quantize to 32 grey levels"]
    Q --> F1["FirstOrderFeatures2D -> (dict, hist)"]
    Q --> G1["CalculateGLCMCooccuranceMatrix(d=1, θ=0)"]
    G1 --> G2["CalculateGLCMFeaturesOptimized<br/>-> Energy/Contrast/Homogeneity/Entropy..."]
    A --> S1["ShapeFeatures2D(mask)"]
    F1 & G2 & S1 --> V["48 features per phantom"]
    V --> C["Standardized contrast per feature<br/>(heterogeneous - homogeneous)/pooled SD"]
    C --> R["Top-5 ranked: glcm_Entropy +105 SD,<br/>glcm_Homogeneity -95 SD, ..."]
    R --> AU["AUC(glcm_Entropy) = 1.0000"]
    AU --> P["Audit PASS: texture carries the signal"]
```

## 4. API Table

| Function | Signature | Returns | Notes |
|---|---|---|---|
| `FirstOrderFeatures2D` | `(img, mask, isNorm=True, ignoreZeros=True)` | **tuple `(dict, hist2D)`** — unpack | Non-scalar dict entries are filtered in the example |
| `CalculateGLCMCooccuranceMatrix` | `(image, d, theta, isSymmetric=False, isNorm=True, ignoreZeros=True, epsilon=1e-6)` | `ndarray [levels, levels]` | Pass integer/quantized images |
| `CalculateGLCMFeaturesOptimized` | `(coMatrix)` | `dict` of ~14 texture features | `Energy, Contrast, Homogeneity, Entropy, Dissimilarity, StdDevX/Y, …` |
| `ShapeFeatures2D` | `(matrix: mask)` | `dict` (`Area, Perimeter, Centroid X/Y, Bounding Box X/Y, …`) | Mask-only descriptors |

## 5. Reading the Example's Output

- **48 features** per phantom — 12 first-order + GLCM texture + shape families merged
  per record.
- **Top-5 contrasts are all `glcm_*`:** `glcm_Entropy (+105 SD)` — heterogeneous
  interiors shuffle co-occurring levels, exploding the co-occurrence entropy;
  `glcm_Homogeneity (−95 SD)` — smooth interiors keep neighbor levels close. The
  contrast magnitudes (>100 SD) are huge because the within-class variance of these
  features is tiny — the phantoms differ *only* in texture.
- **AUC = 1.0000 for `glcm_Entropy`** — one texture feature orders the two cohorts
  perfectly. That is the biomarker promise demonstrated end-to-end.
- First-order features rank *below* texture: intensity was matched between cohorts by
  construction, so intensity statistics carry no signal — as they should.

## 6. Pitfalls the Example Encodes

1. **`FirstOrderFeatures2D` returns `(features, histogram)`** — a 2-tuple. Callers
   that assign a single name get a tuple and later crash in `float(v)`. The example
   unpacks: `first, _histogram = ...` (the fix is in the code).
2. **Quantize before GLCM.** Feeding raw 8-bit images on larger lesions makes sparse
   matrices and unstable texture statistics; the example's 32-level quantization is
   the standard convention.
3. **Skewness/kurtosis NaN on small uniform patches** — the runtime warnings seen in
   the example are `0/0` moments on deggenerate windows; `ignoreZeros` and the level
   quantization tame most, but filter NaN features per-record before statistics.
4. **Shape features are negative controls here** (identical masks): in a real study
   they are *confounders* — a texture "biomarker" that correlates with lesion size is
   measuring size. Regress out or stratify.
5. **Single-feature AUC before any model.** If no single feature separates, a forest
   trained on noise will still show a reassuring-looking ROC on 24 samples — validate
   features first, models second.

## 7. Adapting to Your Data

- Keep the quantization level fixed across your whole cohort (one study, one level).
- Report the top-k features' AUCs with confidence intervals (DeLong), not point values.
- Reproducibility checks (IBSI-calibration style): re-extract after JPEG round-trip
  and after ±1-pixel mask erosion — features that move more than the cohort gap are
  artifacts of acquisition, not biology.
