# Segmentation Evaluation Beyond Dice (`Segmentation_Evaluation.py`)

> **Companion example:** [`HMB/Examples/Segmentation_Evaluation.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/Segmentation_Evaluation.py)
> **Run it:** `python -m HMB.Examples.Segmentation_Evaluation`
> **Modules used:** `HMB.ImageSegmentationMetrics`

---

## 1. The Real-World Problem

You trained three segmentation models on histology masks. Model A systematically shrinks
every lesion (conservative oncologist). Model B draws wiggly boundaries on otherwise
correct masks. Model C fills the right region but punches holes through it. **All three
can report a near-identical Dice score** — and if your leaderboard ranks by Dice alone,
you will ship the wrong model. Clinical QA cares about *where* the errors are:
under-segmentation misses tissue to biopsy, holes fragment a lesion into fake
"satellites", and boundary jitter inflates the surgeon's uncertainty.

This example builds one ground-truth ellipse and three flawed predictions, then shows
which metric separates the failure modes Dice cannot.

## 2. Theory That Matters

**Dice / F1** measures *volume agreement*:

```
Dice = 2|P ∩ G| / (|P| + |G|)     ∈ [0, 1], insensitive to WHERE the disagreement sits
```

**Hausdorff distance (HD)** measures the *worst single boundary point*:

```
HD(P, G) = max( sup_{p∈∂P} min_{g∈∂G} d(p,g),  sup_{g∈∂G} min_{p∈∂P} d(g,p) )
```

One badly-placed spike or missing region dominates it. **Boundary F1 (BF1)** is its
forgiving cousin: it computes precision/recall over boundary pixels dilated by a
tolerance `dilationRatio` (~2% of the image diagonal), so boundary jitter within
tolerance costs little while a *systematic* offset (under-segmentation) collapses it.

| Failure mode | Dice | Hausdorff | Boundary F1 |
|---|---|---|---|
| Eroded 10 px | 0.787 | **10.2** | **0.000** |
| Boundary jitter | 0.944 | 7.0 | 0.572 |
| Speckle holes | **0.976** | 3.2 | 0.648 |

The teaching point from the example: *jittered and holed differ by < 0.04 Dice yet > 2×
Hausdorff* — and the *eroded* mask, mid-pack on Dice, is the clinical disaster.

## 3. Pipeline Diagram

```mermaid
flowchart LR
    GT["Ground-truth ellipse mask"] --> A["Prediction A: eroded<br/>(under-segmentation)"]
    GT --> B["Prediction B: boundary jitter"]
    GT --> C["Prediction C: speckle holes"]
    A --> T["ComputeSegmentationMetricsTable<br/>(dice, iou, precision, recall, accuracy)"]
    B --> T
    C --> T
    T --> HD["ComputeHausdorffDistance"]
    T --> BF1["ComputeBoundaryF1Score"]
    HD --> R["Reading: Dice ties them;<br/>HD/BF1 separate the failures"]
    BF1 --> R
```

## 4. API Table

| Function | Signature | Returns | Notes |
|---|---|---|---|
| `ComputeSegmentationMetricsTable` | `(prediction, groundTruth, metrics=("dice","iou","precision","recall","accuracy"))` | flat `dict` | One call per mask pair; names normalized (Dice = F1, IoU = Jaccard) |
| `ComputeDice` | `(preds, targets, smooth=1.0)` | `float` | `smooth` guards empty masks |
| `ComputeIoU` | `(preds, targets, smooth=1.0, iouType="binary", weight=None)` | `float` | Per-class IoU available via `iouType` |
| `ComputeHausdorffDistance` | `(preds, targets)` | `float` (pixels) | 0.0 for identical masks; use **95th-percentile HD** in reports to tame single-pixel spikes |
| `ComputeBoundaryF1Score` | `(preds, targets, dilationRatio=0.02)` | `float` | Tolerance scales with the image diagonal |

All functions take **binary masks** (nonzero = foreground), same shape, uint8 works.

## 5. Reading the Example's Output

- The Dice column looks "fine" for two of three predictions (0.94, 0.98) — exactly the
  trap.
- HD flags the eroded mask at **10.2 px**: every boundary point is systematically wrong,
  the worst case for biopsy planning.
- BF1 for the eroded mask is **0.000**: none of its boundary lies within the 2% tolerance
  of the true boundary. Boundary metrics see what volume metrics cannot.

## 6. Pitfalls the Example Encodes

1. **Never report Dice alone.** Ship a table: Dice + IoU + HD + BF1. Two of the four
   metrics failing together tells a story; Dice alone tells you the volume was similar.
2. **Hausdorff is spike-sensitive.** A single mispredicted pixel 40 px away drags HD to
   40 even if the other 99.99% of the boundary is perfect. Prefer HD95 in papers
   (compute distance transforms and take the 95th percentile) or report both.
3. **Empty predictions.** A model that outputs the empty mask scores Dice 0 but
   Hausdorff ∞-like behavior. The `smooth` constants in Dice/IoU exist for this;
   Hausdorff has no such guard — catch empty masks upstream.
4. **BF1 tolerance is image-size dependent.** `dilationRatio=0.02` of a 256-px tile is
   ~5 px; of a 4096-px WSI it is ~80 px. Keep the ratio, not a fixed pixel value.
