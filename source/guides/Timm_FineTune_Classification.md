# Timm Fine-Tune Classification (`Timm_FineTune_Classification.py`)

> **Companion example:** [`HMB/Examples/Timm_FineTune_Classification.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/Timm_FineTune_Classification.py)
> **Modules used:** `HMB.PyTorchHelper`, `HMB.PyTorchTrainingPipeline`, `HMB.DatasetsHelper`, `HMB.Initializations`, `HMB.LoggingHelper` + timm, splitfolders
> **Audience:** transfer-learning practitioners fine-tuning any timm backbone on an ImageFolder.

---

## 1. The Real-World Problem

The `timm` catalog has 700+ backbones, and every one brings its own preprocessing
(resolution, mean/std, interpolation) and head shape. Getting those right by hand is
where fine-tuning silently fails — the model trains, just 3% below where it should.
This script delegates all of that to `timm.resolve_model_data_config` +
`timm.create_transform` and wraps the run in a production-grade loop: mixup, EMA,
gradient accumulation/clipping, AMP, cosine schedule, early stopping, best/last
checkpoints, per-split prediction exports.

## 2. What the Pipeline Does

```mermaid
flowchart LR
    A["--dataDir ImageFolder"] --> B{"--doSplit?"}
    B -- yes --> C["splitfolders.ratio -><br/>'<dataDir> Split'/{train,val}"]
    B -- no --> D["use existing splits"]
    C & D --> E["CreateTimmDataLoaders:<br/>resolve_model_data_config +<br/>create_transform + PyTorchCustomDataset"]
    E --> F["timm.create_model(pretrained=True,<br/>num_classes=--numClasses)"]
    F --> G["CE + GetOptimizer + CosineAnnealingLR<br/>+ GradScaler (useAmp)"]
    G --> H["TrainEvaluateClassificationModel:<br/>judgeBy, earlyStoppingPatience,<br/>gradAccumSteps, maxGradNorm,<br/>useMixupFn, useEma, saveEvery"]
    H --> I["TrainingArgs.json, BestModel.pth,<br/>LastModel.pth, TrainingHistory.csv"]
    I --> J["MainTest: best ckpt by '_Metric_'<br/>filename token -> LoadPyTorchDict<br/>-> per-split predict + plots"]
```

## 3. API Table

| Function | Source | Notes |
|---|---|---|
| `CreateTimmDataLoaders` (in-script) | — | Delegates preprocessing to timm's model config — never hand-roll transforms for timm models |
| `PyTorchCustomDataset` | `HMB.DatasetsHelper` | DataFrame-backed dataset |
| `GetOptimizer` / `LoadPyTorchDict` | `HMB.PyTorchHelper` | Optimizer factory; checkpoint loader |
| `TrainEvaluateClassificationModel` | `HMB.PyTorchTrainingPipeline` | The full loop with every flag wired |
| `GenericImageryEvaluatePredictPlotSubset` | `HMB.PyTorchTrainingPipeline` | Per-split prediction CSVs + figure subsets |

## 4. Key CLI Flags

`--dataDir --numClasses` (required) · `--modelName` (default
`eva02_large_patch14_448.mim_m38m_ft_in22k_in1k`) · `--imageSize 448 --epochs 10
--batchSize 8 --learningRate 1e-5 --optimizer adamw --doSplit --forceSplit
--splitRatio 0.2 --judgeBy both --useAmp --useMixupFn --useEma --gradAccumSteps
--maxGradNorm --saveEvery --earlyStoppingPatience --numWorkers --device
--resumeFromCheckpoint --splitTrainFolder --splitValFolder --splitTestFolder`

## 5. Pitfalls

1. **Splits live at `"<dataDir> Split"`** (literal string concatenation) unless you
   pass the `--split*Folder` flags. Pointing `--dataDir` at an already-split tree
   without those flags finds nothing.
2. **`MainTest` parses metrics out of checkpoint filenames** — it needs the
   `_Metric_` token produced by the trainer's save convention; renamed checkpoints
   are invisible.
3. **The default model is huge** (EVA02-Large @ 448 px): on CPU it is a demonstration,
   not a training run. Swap `--modelName resnet18` + `--imageSize 224` for a smoke test.
4. **The script runs `MainTrain()` then `MainTest()` back-to-back unconditionally** —
   `MainTest` immediately re-evaluates what training just produced.
