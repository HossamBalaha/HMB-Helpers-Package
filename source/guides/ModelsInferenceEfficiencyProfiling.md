# Models Inference Efficiency Profiling (`ModelsInferenceEfficiencyProfiling.py`)

> **Companion example:** [`HMB/Examples/ModelsInferenceEfficiencyProfiling.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/ModelsInferenceEfficiencyProfiling.py)
> **Modules used:** `HMB.PlotsHelper` (`EfficiencyPlotter`), `HMB.PyTorchModelMemoryProfiler`, `HMB.PyTorchClassificationModelsZoo` (`BuildViTModel`)
> **Audience:** model selectors who must defend a deployment choice with numbers, not just accuracy.

---

## 1. The Real-World Problem

Two models tie on accuracy. One needs 4× the memory and half the throughput. Choosing
it anyway is how projects die in production. This script profiles models along the full
efficiency axis — parameters, latency, GFLOPs, inference vs. training memory, throughput,
and (with your measured accuracies) plots the accuracy-vs-efficiency Pareto front that
makes the deployment argument visual.

## 2. What the Pipeline Does

```mermaid
flowchart LR
    A["modelNames LUT:<br/>StandardViT / EVA02 / ConvNeXtV2"] --> B["BuildViTModel(name, numClasses,<br/>device, imageSize=224)"]
    B --> C["ProfileModelEfficiency(model, inputTensor,<br/>runMicroBenchmark=True)"]
    C --> D["PyTorchModelMemoryProfiler(model, inputShape,<br/>batchSize, precision).ProfileModelMemory()"]
    D --> E["read dict keys:<br/>PerformanceEstimates,<br/>MemoryBreakdownMB,<br/>FLOPsEstimate, ModelInfo"]
    E --> F["pandas.DataFrame of all models"]
    F --> G["EfficiencyPlotter(df, outputDirectory):<br/>Pareto front, params, latency,<br/>GFLOPs, throughput, memory stacked,<br/>correlation heatmap, dashboard"]
    F --> H["<Model>DetailedProfile.json<br/>(SaveProfileToJSON)"]
```

## 3. API Table

| Function | Source | Notes |
|---|---|---|
| `ProfileModelEfficiency` | in-script over profiler primitives | Latency/throughput estimates; `trainingMultiplier=3.0` for training-memory extrapolation |
| `PyTorchModelMemoryProfiler(...).ProfileModelMemory` | `HMB.PyTorchModelMemoryProfiler` | Returns a **dict with strict keys** — `PerformanceEstimates`, `MemoryBreakdownMB`, `FLOPsEstimate`, `ModelInfo` |
| `SaveProfileToJSON` | same | One JSON per model |
| `EfficiencyPlotter` | `HMB.PlotsHelper` | `PlotParetoFrontMultiMetric`, `PlotParameterCount`, `PlatencyComparison` *(spelled exactly so)*, `PlotMemoryBreakdownStacked`, `PlotGFLOPsComparison`, `PlotThroughputComparison`, `PlotMemoryEfficiency`, `PlotTrainingVsInferenceMemory`, `PlotMetricsCorrelationHeatmap`, `PlotTopLayersFlops`, `PlotEfficiencySummaryDashboard` |
| `BuildViTModel` | `HMB.PyTorchClassificationModelsZoo` | Builds the comparison candidates (pretrained download on first run) |

## 4. Configuration (Edit in Script)

`modelNames=["StandardViT","EVA02","ConvNeXtV2"]` · `modelAccuracies` (hardcoded —
replace with your measured values for an honest Pareto front) · `numClasses=8` ·
`imageSize=224` · `device` (cuda if available) ·
`outputDirectory="./Experiments/EfficiencyProfiling"`.

## 5. Pitfalls

1. **The model list and accuracies are hardcoded** — profiling *your* models means
   editing the script (build + measured accuracy per candidate).
2. **`ProfileModelMemory` has strict dict keys** — KeyError-prone; read exactly the
   four documented keys.
3. **The latency plotter is `PlatencyComparison`** (not `PlotLatencyComparison`) —
   quote it exactly when extending.
4. **`runMicroBenchmark=True` moves real tensors**, so timings vary run to run; treat
   them as estimates and compare within the same run.
5. `BuildViTModel` pulls pretrained weights on first use — network required.
