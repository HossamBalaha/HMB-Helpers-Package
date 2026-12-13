# Tabular Hardened Splits + Stacking (`Tabular_Hardened_Splits_Stacking.py`)

> **Companion example:** [`HMB/Examples/Tabular_Hardened_Splits_Stacking.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/Tabular_Hardened_Splits_Stacking.py)
> **Modules used:** `HMB.DatasetsHelper`, `HMB.MachineLearningHelper`, `HMB.PyTorchTabularModelsZoo`, `HMB.PyTorchTrainingPipeline`, `HMB.VotingHelper`, `HMB.PerformanceMetrics`
> **Run it:** `python -m HMB.Examples.Tabular_Hardened_Splits_Stacking` (no inputs — fully synthetic)
> **Audience:** tabular practitioners who must not leak, and want a heterogeneous ensemble done right.

---

## 1. The Real-World Problem

The three classic tabular leaks: fitting the scaler/imputer before splitting,
duplicate rows landing on both sides of the split, and stacking that trains the
meta-learner on base models' training-fold predictions. This example demonstrates the
correct discipline end-to-end on synthetic data: **split first, then fit every
transformer on train only**; audit duplicates first; and fuse two very different base
learners with a *trained* ridge-stacking meta-learner plus a fitted calibrator.

## 2. What the Pipeline Does

```mermaid
flowchart LR
    A["synthetic 900x11, 3 classes p=.7/.2/.1<br/>+ NaNs/infs + constant col + decoy cols"] --> B["CountDuplicateRows(X, y)<br/>(leakage pre-audit)"]
    B --> C["PrepareHardenedSplits(X, y,<br/>ratios=(.7,.15,.15), seed=42)"]
    C --> D["screen/imputer/normalizer<br/>fitted on TRAIN only"]
    D --> E["LightGBMClassBalancedLearner<br/>.Fit(train) -> PredictProba"]
    D --> F["GetModel('ResidualCNN1D')<br/>TrainClassBalancedLearner<br/>-> PredictLearnerProba"]
    E & G["stack the probability blocks"] --> H
    F --> G
    H["RidgeStackingMetaLearner<br/>.Fit(train stack)<br/>.FitCalibrator(val stack)"]
    H --> I["test: accuracy +<br/>ComputeMulticlassBrierScore +<br/>ComputeRegionWiseEce"]
```

## 3. API Table

| Function | Source | Returns |
|---|---|---|
| `CountDuplicateRows(X, y)` | `HMB.DatasetsHelper` | `{"numDuplicates", "numRows", ...}` |
| `PrepareHardenedSplits(X, y, ratios, seed)` | `HMB.DatasetsHelper` | `{"splits": {"train": (X, y), "val": ..., "test": ...}, "screen": {"droppedIndices": [...]}}` |
| `LightGBMClassBalancedLearner(numClasses).Fit/.PredictProba` | `HMB.MachineLearningHelper` | class-balanced boosting base learner |
| `GetModel("ResidualCNN1D", inputSize, numClasses)` | `HMB.PyTorchTabularModelsZoo` | residual 1-D CNN base learner |
| `TrainClassBalancedLearner` / `PredictLearnerProba` | `HMB.PyTorchTrainingPipeline` | balanced training loop; probability accessor |
| `RidgeStackingMetaLearner(numClasses)` | `HMB.VotingHelper` | `.Fit` (prints `optimalEta`), `.FitCalibrator`, `.Predict`, `.PredictProba` |
| `ComputeMulticlassBrierScore` / `ComputeRegionWiseEce` | `HMB.PerformanceMetrics` | Brier float; per-region dict with `NumRows`/`Ece`/`RegionAccuracy` |

## 4. Pitfalls

1. **LightGBM is required even though the data is synthetic** — the base learner is a
   real dependency, not optional.
2. **The dict contracts are exact** (`"splits"`, `"screen"`, region keys) — defensive
   `.get()` calls silently produce NaNs; read the documented keys.
3. **The calibration split matters:** `FitCalibrator` uses the *validation* stack, not
   the training stack — keep that separation when adapting.
4. **To use real data, replace only the synthetic block** at the top of `Main()`; the
   rest of the pipeline is data-agnostic.
5. The file uses 1-space indentation inside `Main` (repo style) — editors that
   auto-reindent on paste will break it; paste as text.
