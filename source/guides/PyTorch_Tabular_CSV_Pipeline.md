# PyTorch Tabular CSV Pipeline (`PyTorch_Tabular_CSV_Pipeline.py`)

> **Companion example:** [`HMB/Examples/PyTorch_Tabular_CSV_Pipeline.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/PyTorch_Tabular_CSV_Pipeline.py) · config: [`PyTorch_Tabular_CSV_Pipeline.json`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/PyTorch_Tabular_CSV_Pipeline.json)
> **Modules used:** `HMB.PyTorchTabularModelsZoo`, `HMB.DatasetsHelper`, `HMB.PyTorchTrainingPipeline`, `HMB.PyTorchClassificationLosses`, `HMB.ExplainabilityHelper`, `HMB.StatisticalAnalysisHelper`, `HMB.PerformanceMetrics`, `HMB.LoggingHelper`
> **Audience:** tabular-ML researchers benchmarking deep tabular models with statistics and SHAP.

---

## 1. The Real-World Problem

Bencharking deep tabular models is four projects glued together: multi-model training
with repeated trials, significance analysis across the grid, ensembling the survivors,
and explaining the winner. Doing it by hand invites the classics — leakage from a
reused scaler, trials that aren't actually independent, fused models scored on their own
training data. This pipeline runs all four as *phases* over a directory of CSVs with
strict artifact discipline, so each phase consumes only what the previous phase wrote.

## 2. What the Pipeline Does

```mermaid
flowchart TB
    A["--dataDir (CSVs) + JSON config"] --> P{"--phase"}
    P -- training --> B["per model x CSV x trial:<br/>stratified split -> TabularPreprocessor.Fit/Load<br/>-> GetModel -> Adam + FocalLossAlt/CE<br/>-> Train/Inference -> History.csv<br/>-> per-trial Results dir"]
    P -- statistical --> C["ExtractDataFromSummaryFile<br/>-> PlotMetrics -> StatisticalAnalysis<br/>(cross-experiment reports)"]
    P -- fused --> D["FuseModelsFromData:<br/>WeightedMajorityVote over<br/>per-trial prediction files"]
    P -- explain --> E["ComputeShapValues -> ShapSummaryPlot<br/>-> TrainSurrogateTree"]
    B --> C --> D --> E
```

Each phase expects the previous phase's artifacts on disk — the pipeline is a state
machine over `Results_<csv>_<model>_Trial_N` directories, not a single shot.

## 3. API Table

| Function | Source | Notes |
|---|---|---|
| `SafeReadCsv` / `TabularPreprocessor` | `HMB.DatasetsHelper` | Artifact-based fit/load; re-fits when columns/labels change |
| `GetModel` | `HMB.PyTorchTabularModelsZoo` | `"TabTransformerModel"`, `"VAEClassifier"`, `"ContrastiveClassifier"` |
| `PyTorchClassificationTrainingPipeline` | `HMB.PyTorchTrainingPipeline` | `.Train()` / `.Inference()` |
| `FocalLossAlt` | `HMB.PyTorchClassificationLosses` | Imbalance-robust loss (config `"Loss": "Focal"`) |
| `ComputeShapValues` / `ShapSummaryPlot` / `TrainSurrogateTree` | `HMB.ExplainabilityHelper` | Explain phase |
| `ExtractDataFromSummaryFile` / `PlotMetrics` / `StatisticalAnalysis` | `HMB.StatisticalAnalysisHelper` | Statistics phase |
| `CalculatePerformanceMetrics` / `PlotMultiTrialROCAUC` / `PlotMultiTrialPRCurve` | `HMB.PerformanceMetrics` | Metrics + curves |
| `FuseModelsFromData` / `WeightedMajorityVote` | pipeline + voting | Fused phase |

## 4. CLI vs JSON Config

`--dataDir --saveDir --configPath --labelColumn --dropFirstColumn --noOfTrials --phase{training,statistical,fused,explain} --addFusedModel --fusedModelOnly --crossExperimentStats --groupBy{model,dataset,both}`

The JSON config (BatchSize 16384, NumEpochs 500, Device `"cuda"`, EarlyStopPatience,
Explain*, UseAmp, `FusedModelName`) **overrides CLI flags** — when a run surprises you,
check the JSON first.

## 5. Pitfalls

1. **JSON wins over the CLI.** Both define epochs/batch/device; the JSON is authoritative.
2. **Default config is heavy:** BatchSize 16384 and 500 epochs with `Device: "cuda"` —
   it silently falls back to CPU when CUDA is absent. Shrink the JSON for smoke tests.
3. **Trials re-randomize splits** (per-trial seeds) — that is the point (independence),
   but it means early-stopped histories are not comparable across trials at fixed epochs.
4. **Later phases read earlier artifacts:** running `--phase explain` without a
   completed training phase fails on missing `*Raw.csv` files.
5. Preprocessor artifacts are reused across runs *unless* the column/label contract
   changes — stale artifacts from an old CSV schema will not be silently re-fit.
