# Machine Learning Classification Pipeline (`Machine_Learning_Classification_Pipeline.py`)

> **Companion example:** [`HMB/Examples/Machine_Learning_Classification_Pipeline.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/Machine_Learning_Classification_Pipeline.py)
> **Modules used:** `HMB.MachineLearningHelper`, `HMB.ExplainabilityHelper`, `HMB.StatisticalAnalysisHelper`, `HMB.Initializations`, `HMB.LoggingHelper`
> **Audience:** classical-ML researchers running Optuna benchmark grids over many feature-set CSVs — the full tune → test → trials → statistics → report → explain loop.

---

## 1. The Real-World Problem

"Which of my 12 feature-engineering variants is best, and is the winner significantly
better?" With 8 model families × 8 scalers × 8 feature-selection techniques × 8 outlier
detectors, exhaustive search is hopeless. This harness drives **Optuna (TPE)** through
that space per CSV, keeps the top experiments, retrains them over 10 trials, runs the
significance statistics, and emits report/LaTeX tables plus SHAP for the winner — all
behind a phase constant.

## 2. What the Pipeline Does

```mermaid
flowchart TB
    A["BASE_DIR of CSVs<br/>TARGET_COLUMN='Class'<br/>MAPPING baseName -> display"] --> P{"CURRENT_PHASE"}
    P -- TRAINING --> B["OptunaTuningClassification(...).Tune()<br/>250 TPE trials over models x scalers<br/>x FS x OD"]
    P -- TESTING --> C["OptunaTuningClassificationTesting(...)<br/>top-5 experiments re-tested"]
    P -- TRIALS --> D["OptunaTuningClassificationTrials(...)<br/>10 trials of the winner"]
    P -- STATISTICS --> E["OptunaTuningClassificationTrialsStatistics(...)<br/>-> merged finalDf -> CSV+LaTeX<br/>-> PlotMetrics + StatisticalAnalysis"]
    P -- REPORTING --> F["groupby(['System','Model']).agg(['mean','std'])<br/>+ top-1 selection"]
    P -- EXPLAINABILITY --> G["OptunaMLPipelineSHAPExplainer:<br/>LoadModelAndData -> ComputeShapValues<br/>-> VisualizeExplanations"]
    B --> C --> D --> E --> F --> G
```

## 3. API Table

| Function | Source | Notes |
|---|---|---|
| `OptunaTuningClassification` | `HMB.MachineLearningHelper` | `.Tune()`, `.GetBestParams()`, `.GetBestValue()`; search space = `MODELS_LIST × SCALERS_LIST × FS_TECHS_LIST × FS_RATIOS_LIST × OD_TECHS_LIST` |
| `OptunaTuningClassificationTesting` | same | `numberOfTopExperiments`, `sortByMetric="Weighted Average"` |
| `OptunaTuningClassificationTrials` / `...TrialsStatistics` | same | Repeated trials + aggregation |
| `OptunaMLPipelineSHAPExplainer` | `HMB.ExplainabilityHelper` | `.LoadModelAndData`, `.ComputeShapValues`, `.MakePredictions`, `.VisualizeExplanations` |
| `ExtractDataFromSummaryFile` / `PlotMetrics` / `StatisticalAnalysis` | `HMB.StatisticalAnalysisHelper` | Stats layer |

## 4. Configuration (Edit in Script)

`CURRENT_PHASE="TRAINING"` · `NUM_OF_TUNING_TRIALS=250` · `TUNING_TECH="TPE"` ·
`MODELS_LIST=["RF","LR","XGB","SGD","SVC","KNN","AB","LGBM"]` · `SCALERS_LIST` (8 + None)
· `FS_TECHS_LIST=["PCA","RF","LDA","RFE","Chi2","ANOVA","MI",None]` · `FS_RATIOS_LIST`
· `OD_TECHS_LIST` (8 detectors + None) · `NUM_OF_TOP_EXPERIMENTS=5` · `NUM_OF_TRIALS=10`
· `TARGET_COLUMN="Class"` · `BASE_DIR`/`MAPPING` are **author-specific and must be edited**.

## 5. Pitfalls

1. **`BASE_DIR` is the author's Windows path and `MAPPING` is dataset-specific** — the
   two edits every reuser must make.
2. **STATISTICS KeyErrors on unmapped CSVs:** `allHistory[MAPPING[baseName]]` throws if
   a CSV in the directory has no `MAPPING` entry — keep them in sync or prune the dir.
3. **250 trials × 8 models × several CSVs is a long run**; smoke-test with
   `NUM_OF_TUNING_TRIALS=5` and one small CSV first.
4. **Phase selection is by constant** (TRAINING/TESTING/TRIALS/STATISTICS/REPORTING/
   EXPLAINABILITY) — plan an explicit run order; the phases consume each other's
   artifacts.
5. Heavy optional deps (shap, xgboost, lightgbm) are gated by
   `CheckInstalledModules`, so the failure is a clear message, not an import crash.
