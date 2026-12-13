# TF UNet Evaluation and Prediction (`TF_UNet_EvalPredict.py`)

> **Companion example:** [`TF_UNet_EvalPredict.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/TF_UNet_EvalPredict.py) · its training counterpart: [`TF_UNet_Training.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/TF_UNet_Training.py) (guide: [`TF_UNet_Training.md`](TF_UNet_Training.md))
> **Modules used:** `HMB.TFUNetHelper`, `HMB.TFHelper`, `HMB.TFSegmentationLosses`, `HMB.ImageSegmentationMetrics`, `HMB.ImagesHelper`
> **Audience:** TensorFlow users training VNet/SegNet segmentation with random hyperparameter search.

---

## 1. The Real-World Problem

Training one VNet is easy; *choosing* among 50 loss/optimizer/dropout combinations is
the real work. `TF_UNet_Training.py` runs a random hyperparameter search: every trial
samples a configuration from declared ranges, trains briefly, and writes its artifacts
to a per-trial folder. Once a winner exists, `TF_UNet_EvalPredict.py` is the honest
judge: it rebuilds the model, loads the checkpoint, and scores it per-image across
eight segmentation metrics — the evaluation your paper actually reports.

## 2. What the Pipelines Do

```mermaid
flowchart TB
    subgraph TRAIN["TF_UNet_Training.py (edit constants)"]
        A["imagesPath / masksPath folders<br/>(pair by PH2 naming)"] --> B["per trial: sample batchSize,<br/>optimizer, loss + VNet/SegNet ranges"]
        B --> C["VNet(inputSize, ...) or<br/>SegNet(inputSize, numClasses, ...)"]
        C --> D["CompileTrainTFUNetModel(...)<br/>-> per-trial artifacts"]
        D --> E{"trial crashed?"}
        E -- yes --> F["swallowed; next trial"]
        E -- no --> G["next trial"]
    end
    subgraph EVAL["TF_UNet_EvalPredict.py (CLI)"]
        H["--ModelWeights --DataDir --MasksDir"] --> I["TFDataset(batchSize=1)<br/>rebuild model from JSON[0]<br/>load weights"]
        I --> J["model.predict -> binarize >0.5<br/>(binary only)"]
        J --> K["per image: Dice, IoU, F1, Accuracy,<br/>mAP, BoundaryF1, MCC, Kappa"]
        K --> L["EvaluationMetrics.csv +<br/>EvaluationSummary.json"]
    end
    G -. "winning checkpoint" .-> H
```

## 3. API Table

| Function | Source | Notes |
|---|---|---|
| `VNet` / `SegNet` | `HMB.TFUNetHelper` | Builders; hyperparams: kernelInitializer, dropoutRatio/Type, batchNorm, noOfLevels (VNet); level, encoder (SegNet) |
| `CompileTrainTFUNetModel` | `HMB.TFHelper` | Compile + fit + per-trial artifacts to `outputFolder` |
| `TFDataset` | `HMB.TFHelper` | Images+masks batched iterator for eval |
| `TverskyLoss` / `DiceLoss` / `JaccardLoss` / `FocalLoss` | `HMB.TFSegmentationLosses` | Losses sampled per trial |
| `ReadImage` / `ReadMask` | `HMB.ImagesHelper` | Called with `np.bytes_(path)` — a quirky contract kept for parity |
| `ComputeDice` … `ComputeCohensKappa` | `HMB.ImageSegmentationMetrics` | The eight per-image metrics in the eval CSV |

## 4. Surfaces

- **Training:** constants only — `inputSize=(256,256,3)`, `epochs=1`, `trials=3`,
  `metrics=["accuracy"]`, `numClasses=2`, `testSize=0.25`, `whichModel="VNet"`,
  `gpuIndex=0`, and a **hardcoded dataset path you must edit** (Windows-style in the
  original).
- **Eval CLI:** `--ModelName{VNet,SegNet} --ModelWeights --DataDir --MasksDir
  --MaskPostfix --OutputDir --InputSize H W C --NumClasses --SavePredictions
  --HyperparamsJson`.

## 5. Pitfalls

1. **PH2 mask-naming convention** (`name.ext` → `name_lesion.ext`) is hardcoded via
   `image.replace(".", "_lesion.")`; the HAM10000 variant is commented in the source.
   Match your dataset or use `--MaskPostfix`.
2. **Training swallows trial failures** (try/except continues) — an all-fail search
   "completes" with zero usable trials; check the per-trial artifacts.
3. **Eval requires a mask for every image** and aborts listing up to 10 missing ones.
4. **`--HyperparamsJson` must be a list; only element `[0]` is read.**
5. **Multiclass (`--NumClasses > 2`) predictions are NOT binarized** — metric calls
   receive raw logits; binarize yourself before trusting those rows.
6. No best-trial tracking in training: the "winner" is chosen by you, from the artifacts.
