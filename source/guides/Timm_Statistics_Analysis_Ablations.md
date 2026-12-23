# Timm Statistics, Analysis, and Ablations (`Timm_Statistics_Analysis_Ablations.py`)

> **Companion example:** [`HMB/Examples/Timm_Statistics_Analysis_Ablations.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/Timm_Statistics_Analysis_Ablations.py)
> **Modules used:** `HMB.PerformanceMetrics`, `HMB.StatisticalAnalysisHelper`, `HMB.ExplainabilityHelper`, `HMB.PyTorchHelper`, `HMB.PyTorchModelMemoryProfiler`, `HMB.LoggingHelper`
> **Audience:** researchers who have finished training (e.g. with `Timm_FineTune_Classification.py`) and must now prove their comparison is rigorous.

---

## 1. The Real-World Problem

After training N systems × T trials, the paper still needs: aggregated metric tables,
multi-trial ROC/PR curves, calibration + uncertainty analysis, a memory/efficiency
profile, CAM explanations, and a perturbation-robustness ablation — each usually a
weekend of glue code. This script walks a strict experiment tree and produces all of
it, plus the cross-system statistical comparison at the end.

## 2. What the Pipeline Does

```mermaid
flowchart TB
    A["--baseExpDir<br/>System/Trial N/<Subset>_Predictions_.csv"] --> V["VerifyExperimentStructure<br/>(exit 1 on any missing/dup)"]
    V --> B["merge trial CSVs"]
    B --> C["rebuild model from TrainingArgs.json<br/>(or 4-entry LUT fallback)"]
    C --> D["best checkpoint by '_Metric_' token"]
    D --> E["PyTorchModelMemoryProfiler.ProfileModelMemory<br/>-> SaveProfileToJSON"]
    D --> F["--maxPerturbImages>0?<br/>EvaluateModelOnPerturbations"]
    D --> G["--maxExplainImages>0?<br/>CAMExplainerPyTorch per method"]
    B --> H["CalculatePerformanceMetrics per trial<br/>PlotCalibrationCurve<br/>Monte-Carlo Dirichlet uncertainty<br/>PlotMultiTrialROCAUC/PRCurve"]
    H --> I["PlotMetrics + StatisticalAnalysis<br/>-> per-system reports"]
    I --> J["All_Systems_Metrics_Comparison.csv<br/>+ cross-system stats report"]
```

## 3. API Table

| Function | Source | Notes |
|---|---|---|
| `CalculatePerformanceMetrics` | `HMB.PerformanceMetrics` | From a confusion matrix |
| `PlotMultiTrialROCAUC` / `PlotMultiTrialPRCurve` / `PlotCalibrationCurve` / `ComputeECEPlotReliability` | `HMB.PerformanceMetrics` | Multi-trial curves + calibration |
| `SampleMonteCarloDirichletFromProbs` / `ComputeMonteCarloUncertaintyMeasures` | `HMB.PerformanceMetrics` | Dirichlet MC uncertainty |
| `ExtractDataFromSummaryFile` / `PlotMetrics` / `StatisticalAnalysis` | `HMB.StatisticalAnalysisHelper` | The statistics layer |
| `CAMExplainerPyTorch` | `HMB.ExplainabilityHelper` | CAM heatmaps per method |
| `EvaluateModelOnPerturbations` / `LoadPyTorchDict` | `HMB.PyTorchHelper` | Robustness ablation |
| `PyTorchModelMemoryProfiler` | `HMB.PyTorchModelMemoryProfiler` | `.ProfileModelMemory` → dict (strict keys), `.SaveProfileToJSON` |

## 4. Key CLI Flags

`--baseExpDir --predCSVFileFix "_Predictions_" --subsets Train Test --actualColName
trueClassName --actualColIDColName trueClassIndex --predictionColName
predictedClassName --probabilityColName probabilities --dpi 720 --explainMethods
--maxExplainImages 0 --explainDatasetDir --maxPerturbImages 0 --device cuda --verbose`

## 5. Pitfalls

1. **The folder contract is enforced, not inferred:** `System/Trial N/<Subset>_Predictions_.csv`
   — one missing or duplicate CSV exits the whole run (that is the guardrail, not a bug).
2. **The model LUT covers only four names** (ConvNeXtV2, EVA02, ViTBaseP16, MobileNetV3)
   when `TrainingArgs.json` is absent; other systems silently skip the
   explainability/memory stages.
3. **Checkpoints must contain the `_Metric_` token** in their filenames for best-run
   selection.
4. **Explainability reloads pretrained timm weights per trial** — network + GPU memory
   spike; keep `--maxExplainImages` small on first runs.
5. Default `--device cuda`; on CPU-only machines pass `--device cpu` explicitly.
