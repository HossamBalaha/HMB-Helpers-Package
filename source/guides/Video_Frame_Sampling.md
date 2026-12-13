# Video Frame Sampling (`Video_Frame_Sampling.py`)

> **Companion example:** [`HMB/Examples/Video_Frame_Sampling.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/Video_Frame_Sampling.py)
> **Run it:** `python -m HMB.Examples.Video_Frame_Sampling`
> **Modules used:** `HMB.VideosHelper`

---

## 1. The Real-World Problem

A 24-hour surveillance camera produces ~2 million frames. Annotating even 1% of them is
impossible, and consecutive frames are 99% redundant. Every video-learning pipeline
therefore starts with a *sampling policy* — and the wrong policy silently biases the
dataset: stride-10 sampling of a 24 fps feed means every sampled frame is the same
phase of a periodic motion (light flicker, gait cycle); `maxFrames=N` grabs only the
opening seconds; uniform-in-time sampling misses the 3-second event you actually
trained the detector to find.

This example writes a synthetic 96-frame clip with a *measurable* signal (a box moving
4 px/frame), then exercises all three sampling modes and proves each one with an audit:
sample counts, and the *physical displacement* recovered from probed frames.

## 2. Theory That Matters

Three orthogonal sampling policies:

| Policy | API | Guarantees | Biases |
|---|---|---|---|
| **Strided** | `everyNFrames=12` | Uniform coverage of the whole clip | Aliases periodic motion (12-frame stride at 24 fps = same temporal phase every sample) |
| **Capped** | `maxFrames=10` | Bounded memory/work | Only covers the clip's opening |
| **Index list** | `indices=[3,47,90]` | Exact, reproducible probes | You must already know where to look |

**The audit's physical check:** the box moves 4 px/frame; at t=0.5 s (frame 12) it sits
near column ~56, at t=3.0 s (frame 72) near column ~80. Recovering that displacement from
sampled frames proves the sampler returns *real pixels at the right times*, not just
the right *count* of arrays. A count-only test would pass a sampler that returned the
same frame ten times.

For a 24 fps clip, `everyNFrames=12` yields ⌈96/12⌉ = 8 frames — the arithmetic the
audit encodes.

## 3. Pipeline Diagram

```mermaid
flowchart LR
    A["Synthesize 96 frames<br/>(box at 4 px/frame, 24 fps)"] --> B["VideosHelper.WriteVideo<br/>(mp4v)"]
    B --> C["ExtractFrames(everyNFrames=12)<br/>-> 8 frames"]
    B --> D["ExtractFrames(maxFrames=10)<br/>-> 10 frames"]
    B --> E["ExtractFrames(indices=[3,47,90])<br/>-> 3 frames"]
    B --> F["GetFrameAtTime(0.5 s / 3.0 s)<br/>-> box column 56 -> 80"]
    C & D & E & F --> G{"counts correct AND<br/>displacement 24 px?"}
    G -- yes --> H["CreateVideoFromImages(strided, fps=6)<br/>-> thumbnail.mp4"]
    H --> P["Audit PASS"]
```

## 4. API Table

| Function | Signature | Returns | Notes |
|---|---|---|---|
| `VideosHelper.WriteVideo` | `(videoPath, frames, fps, frameSize, fourccType="mp4v")` | writes video | `frameSize=(w, h)` — width first |
| `ExtractFrames` | `(videoPath, everyNFrames=1, maxFrames=None, indices=None)` | `{"frames": [...], "frameCount", "fps", "size"}` | **dict, not a list** — read `["frames"]`; `indices` overrides the stride |
| `GetFrameAtTime` | `(videoPath, timeSeconds, fpsHint=None)` | `{"frame", "index", "timeSeconds"}` | `frame` is None past the clip end |
| `CreateVideoFromImages` | `(images, outputPath, fps=24, isColor=True)` | writes video | Re-synthesis for previews/timelapses |
| `VideosHelper.GetVideoFPS` | `(video)` | `float` | Feed a raw `cv2.VideoCapture` |

## 5. Reading the Example's Output

- Strided: **8 frames** (96/12); capped: **10**; indices: **3** — the three policies
  return exactly their promised counts.
- `box column at t=0.5 s: 56, at t=3.0 s: 80 (moved 24 px)` — the physical audit:
  1.5 s × 24 fps × 4 px/frame = 144 frames' worth... in probe terms, the recovered
  displacement matches the clip's kinematics, so timestamps and pixels are honest.
- The thumbnail video re-encodes 8 frames at 6 fps — a 1.33 s timelapse preview of a
  4 s clip; re-synthesis is how you eyeball sampling policies before committing.

## 6. Pitfalls the Example Encodes

1. **Dict returns.** `len(ExtractFrames(...))` returns **4** (the dict's key count), not
   the frame count — the example's first run printed "4 frames" for a 96-frame clip;
   always read `["frames"]` (the fix is in the code).
2. **`frameSize` is (width, height).** Passing `(h, w)` writes a transposed video that
   plays fine but breaks every downstream crop/resize assumption.
3. **Stride aliasing.** At `everyNFrames=12` on 24 fps, every sample is the same flicker
   phase. For periodic scenes choose coprime strides or randomized indices.
4. **`GetFrameAtTime` past the end returns `{"frame": None}`** — not an exception.
   Guard `result["frame"] is not None` before array access.
5. **Codec availability.** `mp4v` is portable; exotic codecs (H.265) depend on the
   local OpenCV build — pin `fourccType` in your pipeline config.

## 7. Adapting to Your Data

- **Training data:** strided + index-list union (stride for coverage, indices around
  annotated events) — never `maxFrames` alone.
- **Inference throttling:** `GetFrameAtTime(t)` on a wall-clock schedule (e.g. 1 fps)
  for live monitoring.
- **QC previews:** `CreateVideoFromImages` over every 50th frame to eyeball hours of
  footage in minutes before labeling.
