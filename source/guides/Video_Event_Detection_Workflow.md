# Video Event Detection Workflow (`Video_Event_Detection_Workflow.py`)

> **Companion example:** [`HMB/Examples/Video_Event_Detection_Workflow.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/Video_Event_Detection_Workflow.py)
> **Run it:** `python -m HMB.Examples.Video_Event_Detection_Workflow`
> **Modules used:** `HMB.VideosHelper` (`VideosHelper.WriteVideo`, `ExtractFrames`), `HMB.ImagesComparisonMetrics` (`StructuralSimilarity`), `HMB.StatisticalAnalysisHelper` (`DescriptiveTable`)
> **Audience:** beginners who must find *when something happens* in footage they cannot watch end-to-end.

---

## 1. The Real-World Problem

Hours of footage, one moving object, zero labels: the first question is always
temporal — *which frames contain the event?* The beginner's reflex (compare each frame
to frame 0) fails in real footage, and this workflow fails it **on purpose** so the
failure teaches the fix: build a proper background reference (the temporal median),
read the resulting SSIM series, and let its bimodal structure flag the event window.

## 2. What the Pipeline Does

```mermaid
flowchart LR
    A["144-frame clip; object<br/>on screen frames 48..95"] --> B["ExtractFrames(everyNFrames=4)<br/>['frames'] -> 36 samples"]
    B --> C["stack grayscale frames<br/>-> temporal median = background estimate"]
    C --> D["SSIM(sample, median)<br/>per sample"]
    D --> E{"bimodal read:<br/>on-screen samples agree with<br/>the median (>= .9); quiet<br/>frames deviate"}
    E --> F["event window<br/>48..92 + count"]
    D --> G["DescriptiveTable(ssims)<br/>mean / min"]
    F & G --> H{"audit: window overlaps<br/>48..95 AND >= 10 event<br/>samples AND quiet frames clean?"}
```

## 3. API Table

| Function | Signature | Returns | Notes |
|---|---|---|---|
| `VideosHelper.WriteVideo` | `(videoPath, frames, fps, frameSize=(w,h), fourccType="mp4v")` | writes clip | `frameSize` is width-first |
| `ExtractFrames` | `(videoPath, everyNFrames, maxFrames=None, indices=None)` | `{"frames": [...], "frameCount", "fps", "size"}` | **Read `["frames"]`** |
| `StructuralSimilarity` | `(img1, img2, winSize=7)` | float | float64 grayscale arrays |
| `DescriptiveTable` | `(data: 1-D)` | pandas DataFrame | Needs **≥ 4 observations** — with 36 samples, fine; with 3, it raises |

## 4. Reading the Example's Output

- **Why frame-0 comparison fails:** the mp4v round-trip smooths the background grain
  differently per frame, so even *quiet* frames drift from frame 0 — every frame looks
  "changed", the event signal drowns (this exact failure is staged in the example's
  history).
- **Why the median reference inverts the flag:** the object is on screen for 12 of 36
  samples, so the *median itself contains the object*. On-screen frames therefore
  AGREE with the median (SSIM ≥ 0.96) while quiet frames deviate (~0.68–0.87). The
  bimodal SSIM series — not a threshold direction — is the detection: **read which mode
  each sample falls into**.
- Result: 12 event samples, window 48..92 vs. ground truth 48..95 — the boundary
  samples blur into the median and drop out, which is why the audit checks *overlap*,
  not exact equality.

## 5. Pitfalls the Example Encodes

1. **A fixed first-frame reference is fragile under lossy codecs** — use a background
   estimate (temporal median for stationary cameras; running average for moving ones).
2. **When the event occupies a large fraction of samples, the median carries the
   event** — the similarity direction flips. Always *look at the SSIM series* (stage 4
   prints its descriptive stats) before choosing which side is "the event".
3. **`ExtractFrames` returns a record** — `len()` of it is 4, not the frame count
   (the trap this series of examples keeps encoding on purpose).
4. **Sample count limits the resolution:** a stride of 4 localizes events to ±4
   frames; if you need frame-exact boundaries, re-sample the detected window at
   stride 1.
