# Multi-Channel Feature Extraction on a Dataset (`Apply_Multi_Channel_Feature_Extractor_On_Dataset.py`)

> **Companion example:** [`HMB/Examples/Apply_Multi_Channel_Feature_Extractor_On_Dataset.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/Apply_Multi_Channel_Feature_Extractor_On_Dataset.py)
> **Modules used:** `HMB.ImagesHelper` (`MultiChannelFeatureExtractor`), `HMB.Initializations`, `HMB.LoggingHelper`
> **Audience:** researchers converting an ImageFolder dataset into feature-channel images for downstream training.

---

## 1. The Real-World Problem

Training a classifier on raw RGB histology throws away decades of stain mathematics and
texture theory. The classic fix — preprocess every image into *informative channels*
(Hematoxylin/Eosin stain deconvolution, Gabor texture, DoG edges, LAB color) — is easy
for one image and miserable for a 40,000-tile dataset with splits, classes, and a dozen
feature combinations. This script is the batch version: walk a standard
`split/class/images` tree, apply a configurable feature list, and write a mirrored
dataset (plus per-channel grayscale layers) your trainer can consume unchanged.

## 2. What the Pipeline Does

```mermaid
flowchart LR
    A["Edit constants:<br/>inputDatasetDir, outputDatasetDir,<br/>referenceImage, datasetSplits,<br/>featureList"] --> B{"'Clustering' in<br/>featureList?"}
    B -- yes --> C["FitClusteringModel(referenceImage)"]
    B -- no --> D["Walk split/class folders"]
    C --> D
    D --> E["LoadImageFromPath -> force RGB<br/>-> resize to newSize"]
    E --> F["GenerateCustomFeatureImage(image, featureList)"]
    F --> G{"channels > 3?"}
    G -- yes --> H["Save as .tiff<br/>(SaveMultiChannelImage)"]
    G -- no --> I["Save via imageio"]
    H & I --> J["Sidecar tree: one PNG<br/>per feature channel"]
```

## 3. API Table

| Function | Signature | Returns | Notes |
|---|---|---|---|
| `MultiChannelFeatureExtractor` | class | — | Holds the feature registry + fitted clustering model |
| `.FitClusteringModel` | `(referenceImage)` | fitted state | Required only when `"Clustering"` is in the feature list |
| `.GenerateCustomFeatureImage` | `(image, featureList)` | multi-channel image | 21 features: Hog, Clustering, Edge, Texture, Stain, Hematoxylin, Gabor, Canny, Entropy, DoG, MultiGabor, Eosin, Laplacian, Frangi, Sato, LocalVariance, Hue, Saturation, Lightness, AChannel, BChannel |
| `LoadImageFromPath` | `(path)` | `PIL.Image` | Grayscale/RGBA inputs are converted to RGB first |

## 4. Configuration (Edit in Script)

| Constant | Type | Default | Meaning |
|---|---|---|---|
| `inputDatasetDir` | str | placeholder | Source dataset root (`train/val/test` → class folders) |
| `outputDatasetDir` | str | placeholder | Destination root for the feature-image dataset |
| `referenceImage` | str | placeholder | Fit target for the clustering feature |
| `datasetSplits` | list | `["train","test","val"]` | Which splits to process |
| `featureList` | list | `["DoG","AChannel","Lightness"]` | Channels to compute |
| `newSize` | tuple | `(512,512)` | Resize target |

## 5. Pitfalls

1. **All three paths are placeholders** — edit them before running, or you get an
   empty walk.
2. **Existing outputs are silently skipped** — re-running with a changed feature list
   does NOT refresh previously written files. Clean the output dir between experiments.
3. **`"Clustering"` needs a valid `referenceImage`**; the fit fails at walk time
   otherwise, not at startup.
4. **>3-channel results go to TIFF** — verify your downstream loader handles multi-page
   TIFF before choosing 4+ features.
5. Grayscale and RGBA inputs are force-converted to RGB, so color-channel features
   (AChannel/BChannel) only make sense on genuinely color inputs.
