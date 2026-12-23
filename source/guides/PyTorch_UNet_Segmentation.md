# PyTorch UNet Segmentation (`PyTorch_UNet_Segmentation.py`)

> **Companion example:** [`HMB/Examples/PyTorch_UNet_Segmentation.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/PyTorch_UNet_Segmentation.py)
> **Modules used:** `HMB.PyTorchHelper`, `HMB.DatasetsHelper`, `HMB.PyTorchUNetModelsZoo`, `HMB.Initializations`, `HMB.LoggingHelper`
> **Audience:** anyone training medical-image segmentation models without writing a training loop.

---

## 1. The Real-World Problem

Segmentation training has a hundred details that silently ruin results: mask/image
pairing, class-imbalance losses, checkpoint/resume logic, scheduler wiring, AMP,
reproducibility. This script collapses all of it behind one CLI: point it at an
images+masks dataset, pick a UNet variant from the zoo, and train or run inference —
the pipeline (data loaders, optimizer, `ReduceLROnPlateau`, loss selection,
checkpointing) is already correct.

## 2. What the Pipeline Does

```mermaid
flowchart LR
    A["ParseArgs: ModelName, DataDir,<br/>OutputDir, Phase{Train,Infer}"] --> B["CreateSegmentationDataLoaders<br/>(DataDir, imageSize, batchSize)"]
    B --> C["GetUNetModel(ModelName,<br/>inputChannels=3, numClasses)"]
    C --> D{"existing CheckpointBest.pth<br/>in OutputDir?"}
    D -- yes --> E["auto-resume weights"]
    D -- no --> F["fresh weights"]
    E & F --> G{"Phase"}
    G -- Train --> H["loss = BCEWithLogits (1 class)<br/>or CrossEntropy (>1 class)"]
    H --> I["PyTorchUNetSegmentationTrainingPipeline<br/>-> Train(NumEpochs)"]
    G -- Infer --> J["batch forced to 1<br/>-> Inference()"]
    I & J --> K["ExpConfig.json, checkpoints,<br/>eval figures in OutputDir"]
```

## 3. API Table

| Function | Source module | Signature / returns |
|---|---|---|
| `CreateSegmentationDataLoaders` | `HMB.DatasetsHelper` | `(DataDir, imageSize, batchSize, numWorkers, numClasses)` → train/val/test loaders |
| `GetUNetModel` | `HMB.PyTorchUNetModelsZoo` | `(ModelName, inputChannels, numClasses)` → nn.Module (ResidualAttentionUNet, TransUNet, BoundaryAwareUNet, CBAMUNet, …) |
| `GetOptimizer` | `HMB.PyTorchHelper` | `(name, params, learningRate, weightDecay)` → optimizer |
| `PyTorchUNetSegmentationTrainingPipeline` | `HMB.PyTorchHelper` | orchestrates epochs, scheduler, AMP, checkpoints; `.Train()` / `.Inference()` |
| `DoRandomSeeding` / `IgnoreWarnings` / `CheckInstalledModules` | `HMB.Initializations` | reproducibility + dependency gate |
| `SaveHparams` → `ExpConfig.json` | via pipeline | hyperparameters recorded in OutputDir |

## 4. Key CLI Flags

`--ModelName --DataDir --OutputDir --Phase{Train,Infer} --NumEpochs --BatchSize --ImageSize --LearningRate --WeightDecay --Device --NumWorkers --NumClasses --ResumeCheckpoint --UseAMP --DPI`
(`defaultHparams` also fixes Scheduler/Seed/UseWandB/MaxCheckpoints; edit the file to change those.)

## 5. Pitfalls

1. **Silent auto-resume:** if `CheckpointBest.pth` exists in `--OutputDir`, training
   resumes from it. Want a fresh run? Point at a *new* `--OutputDir`.
2. **Inference forces `batchSize=1`** — do not judge throughput from an `Infer` run.
3. **Loss switches with `--NumClasses`:** `NumClasses=1` → `BCEWithLogitsLoss`;
   `>=2` → `CrossEntropyLoss`. Feeding binary masks with `NumClasses=2` trains a
   valid but different (slower-converging) formulation.
4. **Device fallback is silent** — on a CPU-only machine the run continues on CPU.
   Small `--ImageSize` first, full size later.
