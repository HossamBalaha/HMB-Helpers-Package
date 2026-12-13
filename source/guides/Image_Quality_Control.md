# Image Quality Control (`Image_Quality_Control.py`)

> **Companion example:** [`HMB/Examples/Image_Quality_Control.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/Image_Quality_Control.py)
> **Run it:** `python -m HMB.Examples.Image_Quality_Control`
> **Modules used:** `HMB.ImagesHelper`, `HMB.ImagesComparisonMetrics`

---

## 1. The Real-World Problem

A tile archive arrives: 50,000 whole-slide-image tiles promised at 256×256, 8 labels deep.
Except 4% of the tiles are motion-blurred, 2% were re-saved with quality-10 JPEG, a few
tiles are half-black (scan borders), and some are upscaled thumbnails. Every one of these
defects silently degrades a downstream classifier — the model learns "black border →
benign" and the benchmark result is a lie. **QC before training** is the cheapest
accuracy you will ever buy.

Manual review of 50k tiles costs weeks. The automated pass in this example scores every
tile against a clean reference with SSIM and routes it to PASS / REVIEW / REJECT.

## 2. Theory That Matters

**SSIM (Structural Similarity Index)** compares two images through three perceptually
meaningful terms — luminance `l`, contrast `c`, and structure `s`:

```
SSIM(x,y) = [ (2μxμy + C1)(2σxy + C2) ] / [ (μx² + μy² + C1)(σx² + σy² + C2) ]
```

- **1.0** → identical structure; **~0.4** → visibly degraded; **~0** → unrelated pixels.
- SSIM is *local* (computed in 7×7 windows) so it survives global brightness shifts that
  destroy MSE-based comparison, and it punishes blur far more than pixel shifts.

The example's verdict bands: `SSIM ≥ 0.95 → PASS`, `≥ 0.60 → REVIEW`, else `REJECT`.
The 0.60 boundary is where a human can still *see* the damage — below that, the tile is
statistically a different image.

| Degradation | SSIM signature | Why |
|---|---|---|
| Gaussian blur | ~0.41 | Structure term collapses; luminance/contrast survive |
| JPEG q=12 | ~0.41 | 8×8 block artifacts destroy local structure |
| Over/under-exposure | ~0.44 | Contrast term collapses (μ ratio distortion) |
| Noise σ=28 | ~0.21 | Structure term drowns in per-window variance |
| 4× downscale | ~0.42 | High-frequency structure is gone by construction |

## 3. Pipeline Diagram

```mermaid
flowchart LR
    A["Synthesize clean tile<br/>(structured + textured)"] --> B["Archive of 8 tiles:<br/>3 clean + 5 degraded"]
    B --> C["StructuralSimilarity(tile, clean)"]
    C --> D{"SSIM ≥ 0.95?"}
    D -- yes --> E["PASS"]
    D -- "0.60..0.95" --> F["REVIEW (manual check)"]
    D -- "< 0.60" --> G["REJECT"]
    E --> H["Summary: PASS 3 / REJECT 5<br/>Audit: clean tiles PASS,<br/>harsh degradations REJECT"]
    F --> H
    G --> H
```

## 4. API Table

| Function | Signature | Returns | Notes |
|---|---|---|---|
| `AddGaussianNoise` | `(img: PIL.Image, sigma, seed)` | `PIL.Image` | Degradation operator, used to *build* the QC test set |
| `ApplyJPEGCompression` | `(img, quality)` | `PIL.Image` | Round-trips through JPEG in memory |
| `ChangeBrightness` | `(img, factor)` | `PIL.Image` | Factor `0.35` ≈ severe under-exposure |
| `DownscaleImage` | `(img, level)` | `PIL.Image` | Downscales then re-upscales — simulates low-NA scan |
| `StructuralSimilarity` | `(img1, img2, winSize=7)` | `float` in [−1, 1] | Accepts float arrays; keep both inputs in the same dtype |
| `SummaryTable` | `(img1, img2)` | `dict` of 19 metrics | Keys are tagged `(U)` = unbounded / `(D)` = distance-like; read `MSE (D)` for the raw squared error |

## 5. Reading the Example's Output

- The clean tiles score **1.0000** (they *are* the reference — sanity anchor).
- Every planted defect lands in REJECT with SSIM ≤ 0.44 — the 0.60 band works.
- The audit checks **both directions**: clean tiles must pass (no false rejects) *and*
  harsh defects must reject (no false accepts). A QC gate that fails either way is broken.

## 6. Pitfalls the Example Encodes

1. **A reference image is required.** SSIM is a *pairwise* metric. In a real archive
   you don't have "the clean twin" of every tile — the standard move is to use the
   archive's *sharpest* tile of the same class, or a no-reference score
   (`BRISQUE` in the same module) and threshold it. Pairwise works perfectly for
   *duplicate-detection QC* (same tile, two scan passes).
2. **Float vs uint8.** The comparison metrics expect `float64` arrays; pass
   `np.asarray(img.convert("L"), dtype=np.float64)` (as the example does) or your SSIM
   silently loses precision.
3. **Verdict bands are domain policy, not physics.** 0.95/0.60 fits histology; for
   natural-photo archives you may want 0.90/0.50. Calibrate on ~50 hand-labeled tiles.
4. **Don't average SSIM across a batch** and call it quality — a tile that is half
   perfect and half garbage averages into "REVIEW" and hides in the middle band.
   Inspect the REVIEW bucket; that is what it is for.

## 7. Scaling Up

- Feed the loop with `BatchCompareImages(referencePath, candidatePaths, metric="ssim")`
  (same module) when tiles live on disk.
- Log per-tile verdicts to a manifest (`tile, ssim, verdict, reason`) so a rejected
  batch can be traced back to the scanner session that produced it.
