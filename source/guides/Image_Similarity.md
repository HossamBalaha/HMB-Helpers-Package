# Perceptual Image Similarity (`Image_Similarity.py`)

> **Companion example:** [`HMB/Examples/Image_Similarity.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/Image_Similarity.py)
> **Run it:** `python -m HMB.Examples.Image_Similarity`
> **Modules used:** `HMB.ImagesComparisonMetrics`

---

## 1. The Real-World Problem

You maintain an asset archive of 2 million images. Duplicates leak in from re-uploads,
retouched exports, and format round-trips. Copyright checks need "is this the same
photo?"; product search needs "is this a near-duplicate listing?"; and QC wants "which
scan pass is this tile from?" — all are **near-duplicate retrieval** problems, and each
one needs a *different* notion of "similar":

- Pixel-identical re-upload → any metric works.
- Re-compressed / slightly retouched → perceptual hash (pHash) survives it.
- Rotated / brightened → SSIM punishes; mutual information survives brightness; ORB
  keypoint matching survives rotation.
- Semantically similar but different shots → none of the above; you need embeddings.

This example runs four metric families over one master image and five candidates, and
shows exactly where each family wins and loses.

## 2. Theory That Matters

| Metric | Invariant to | Sensitive to | Cost |
|---|---|---|---|
| **SSIM** (structural) | global brightness (partially) | blur, rotation, noise | O(N) |
| **NMI** (normalized mutual information) | monotone intensity maps (brightness/contrast) | structural rearrangement | O(N·bins) |
| **pHash** (perceptual hash, Hamming distance 0–64) | compression, mild blur | rotation, crops | O(N), indexable |
| **ORB match count** (keypoints + Lowe ratio test) | rotation, translation, scale | texture-less images | O(keypoints²) |

The example's measured table (master vs. candidate):

| Candidate | SSIM | NMI | pHash | ORB |
|---|---|---|---|---|
| exact copy | 1.000 | 1.000 | 0 | 25 |
| rotated 2° | 0.964 | 0.506 | 12 | 13 |
| JPEG q=8 | 0.905 | 0.516 | 4 | 18 |
| brightened 1.6× | 0.730 | 0.818 | 16 | 13 |
| noise | 0.010 | 0.267 | 32 | 0 |

Read the columns: SSIM ranks brightness damage as "worst real image"; NMI shrugs at
brightness (0.818) but collapses under rotation; pHash tolerates compression best;
ORB is the only rotation-robust *count*, and instantly zeroes out on noise.

## 3. Pipeline Diagram

```mermaid
flowchart LR
    M["Master image<br/>(structured pattern + disk)"] --> C1["copy"]
    M --> C2["rotate 2°"]
    M --> C3["JPEG q=8"]
    M --> C4["brighten 1.6×"]
    M --> C5["noise (distractor)"]
    C1 & C2 & C3 & C4 & C5 --> S["Score all 4 families:<br/>SSIM · NMI · pHash · ORB"]
    S --> R["Rank by SSIM:<br/>copy > rotated > jpeg > brightened > noise"]
    R --> A{"top-1 == copy AND<br/>last == noise?"}
    A -- yes --> P["Audit PASS"]
```

## 4. API Table

| Function | Signature | Returns | Notes |
|---|---|---|---|
| `StructuralSimilarity` | `(image1, image2, winSize=7)` | `float` | float64 arrays |
| `NormalizedMutualInformation` | `(image1, image2)` | `float` | uint8 arrays; brightness-invariant |
| `PerceptualHash` | `(image1, image2)` | Hamming distance `0..64` | **Requires both images the same size** — resize first |
| `ORBFeatureMatchCount` | `(image1, image2, maxKeypoints=500, ratioThreshold=0.75)` | `int` matches | Returns 0 for texture-less or identical-to-noise pairs; count, not similarity |
| `BatchCompareImages` | `(referencePath, candidatePaths, metric="ssim", **kw)` | per-candidate scores | Disk-based bulk scoring |

## 5. Reading the Example's Output

- The SSIM ranking recovers ground truth exactly — for *this* degradation mix.
- ORB's identical-image match count (25) is **not** the maximum possible: exact-duplicate
  descriptors have no "clearly better best" match under the Lowe ratio test, so several
  good matches are *rejected* by design. Match counts are for ranking, not identity.
- pHash distance 0 for the copy and 32 for noise: a pHash **L1 index over millions of
  images** at distance ≤ 8 is the standard dedup architecture; SSIM cannot be indexed.

## 6. Pitfalls the Example Encodes

1. **Size mismatch crashes pHash.** `rotate()` expands the canvas; the example resizes
   candidates back to the master's size before hashing. Any archive pipeline must
   canonicalize size first.
2. **ORB needs texture.** Flat or repetitive images yield few keypoints → count 0 even
   for visually identical pairs. Check `len(keypoints)` before trusting a zero.
3. **Identical images can score *worse* than distorted ones** under ratio tests (Lowe's
   0.75). Never use raw ORB counts to assert identity, only similarity ordering.
4. **Metric choice is a product decision:** dedup at scale → pHash index + SSIM verify;
   scan-pass alignment → NMI; rotation-tolerant matching → ORB. The example prints all
   four so you can see the disagreement.

## 7. Scaling Up

Build a pHash index (Hamming-space LSH) over the archive, verify the shortlist with
`BatchCompareImages(metric="nmi")`, and log the metric *pair* used for every merge
decision — audits of dedup pipelines fail when nobody can say which metric said "same".
