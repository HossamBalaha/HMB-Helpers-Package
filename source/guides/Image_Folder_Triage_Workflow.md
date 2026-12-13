# Image Folder Triage Workflow (`Image_Folder_Triage_Workflow.py`)

> **Companion example:** [`HMB/Examples/Image_Folder_Triage_Workflow.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/Image_Folder_Triage_Workflow.py)
> **Run it:** `python -m HMB.Examples.Image_Folder_Triage_Workflow`
> **Modules used:** `HMB.Initializations` (`IMAGE_SUFFIXES`), `HMB.ImagesHelper` (`ComputeImageQualityMetrics`, degradation ops), `HMB.MachineLearningHelper` (`PerformClustering`)
> **Audience:** beginners with "a folder of images from mixed sources" — the most common first real task.

---

## 1. The Real-World Problem

Textbook examples hand you one image; reality hands you a folder — mixed sources,
unknown defects, no labels. The beginner's real first task is triage: *walk the folder,
score each image without a reference, flag the broken ones, and group the rest*. This
workflow does exactly that with a chain every beginner can extend: os-walk with the
package's canonical suffix list → no-reference quality metrics → rule-based verdicts →
KMeans style clustering on the quality fingerprints.

## 2. What the Pipeline Does

```mermaid
flowchart LR
    A["os.walk archive<br/>filter by IMAGE_SUFFIXES"] --> B["ComputeImageQualityMetrics(img)<br/>sharpness / brightness / contrast"]
    B --> C{"verdict rules:<br/>sharpness < 10 = blur<br/>brightness > 200 = over-exposed<br/>sharpness > 1000 = noise"}
    C -- defect --> D["REVIEW queue"]
    C -- clean --> E["ACCEPT"]
    E --> F["z-score fingerprints<br/>-> PerformClustering(kmeans, k=2)"]
    F --> G["style clusters per image"]
    D & G --> H{"audit: 6 planted defects<br/>in REVIEW AND styles<br/>cluster by parity?"}
```

## 3. API Table

| Function | Signature | Returns | Notes |
|---|---|---|---|
| `IMAGE_SUFFIXES` | constant (tuple) | — | The canonical extension whitelist; use instead of hand-typed lists |
| `ComputeImageQualityMetrics` | `(image: PIL.Image)` | `{"sharpness", "brightness", "contrast"}` | No-reference; sharpness is edge energy (Laplacian-class), so blur → ~0 and noise → huge |
| `ApplyGaussianBlur` (PIL `ImageFilter`) | — | — | Degradation used to plant the blur defects |
| `ChangeBrightness(img, factor)` / `AddGaussianNoise(img, sigma, seed)` | `HMB.ImagesHelper` | PIL.Image | Defect planters for exposure / noise |
| `PerformClustering` | `(data, method="kmeans", numClusters, randomState)` | `{"labels", "model", "method", "numClusters"}` | **Read `["labels"]`** — iterating the dict yields its keys |

## 4. Reading the Example's Output

- Stage 2's fingerprint range (`sharpness 0..41131`) is the first triage signal: a
  well archive's sharpness spans ~2 orders; 0 means blurred-away, tens-of-thousands
  means noise-flooded.
- Stage 3's verdict rules are *fingerprint signatures, not thresholds of taste*:
  blur = near-zero edge energy; over-exposure = brightness pegged near 255; noise =
  edge energy 100× above the structured style's own level. The example shows how to
  print the 18 fingerprints first and *then* choose the rules — the correct order.
- Stage 4's cluster-consistency check (cluster label constant per image parity) is a
  **beginner-safe alternative to silhouette scores**: if the two visual styles really
  are the dominant signal, KMeans must split exactly along them.

## 5. Pitfalls the Example Encodes

1. **Iterating the clustering dict** returns `labels`, `model`, … — the first run
   printed dict keys as cluster ids; always read `result["labels"]` (fix in code).
2. **A single "low sharpness" rule misfires on flat-but-valid images** — flat fields
   (logos, scans of paper, dark frames) are legitimately low-edge-energy. Triage rules
   must be *defect-specific*, not one global quality threshold (the example's rule
   table is the reusable idiom).
3. **Defects corrupt the clustering space** — the two noisy slots, before triage,
   warped the z-scored feature matrix and broke the style separation. Triage *first*,
   cluster *second*; the pipeline order is the lesson.
4. **`ComputeImageQualityMetrics` takes a PIL image** (not a path) — open first, and
   pass `Image.open(...)` directly; no manual array conversion needed.
