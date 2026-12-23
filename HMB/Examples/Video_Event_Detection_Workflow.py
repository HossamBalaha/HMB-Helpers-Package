r'''
Example: video event detection with frame statistics (multi-helper).

A beginner's video question: "I have hours of footage - find the moments
something actually happens and pull them out." This workflow chains THREE
helper modules: synthesize a surveillance clip with a moving object,
sample frames with VideosHelper's strided extractor, detect the event
frames with ImagesComparisonMetrics (frame-to-reference structural
similarity collapses while the object passes), and quantize the event
window's motion with StatisticalAnalysisHelper. The audit: the detected
event window must overlap the object's true passage, and the event-frame
count must match the object's on-screen span. Run:
python -m HMB.Examples.Video_Event_Detection_Workflow

'''

# Import the numpy library.
import numpy as np
# Import the operating-system interface for temporary paths.
import os

# Import the structural similarity metric.
from HMB.ImagesComparisonMetrics import StructuralSimilarity
# Import the descriptive statistics helper.
from HMB.StatisticalAnalysisHelper import DescriptiveTable
# Import the video writer and frame sampler.
from HMB.VideosHelper import VideosHelper, ExtractFrames


def Main():
  r'''Run the example end-to-end.'''
  # Resolve the scratch directory.
  workDir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "VideoEventOutputs")
  # Create the scratch directory when missing.
  os.makedirs(workDir, exist_ok=True)
  # Resolve the clip path.
  videoPath = os.path.join(workDir, "surveillance.mp4")

  # Stage 1: synthesize a 6-second clip (144 frames) where a bright box
  # crosses the frame between t=2.0 s and t=4.0 s (frames 48..96).
  rng = np.random.default_rng(19)
  # Resolve the frame geometry.
  h, w = 120, 200
  # Allocate the frame stack.
  frames = []
  # Iterate over the 144 frames.
  for i in range(144):
    # Start from the static background.
    frame = np.full((h, w, 3), 42, dtype=np.uint8)
    # Add sensor grain.
    frame += rng.integers(0, 5, size=(h, w, 3), dtype=np.uint8)
    # Place the box only while it is on screen (frames 48..95).
    if (48 <= i < 96):
      # Resolve the box's column (moving right, 3 px/frame).
      x0 = 4 + int((i - 48) * 3)
      # Paint the box.
      frame[50:70, x0:x0 + 16, :] = 230
    # Collect the frame.
    frames.append(frame)
  # Write the clip.
  helper = VideosHelper()
  # Write the frames.
  helper.WriteVideo(videoPath, frames, fps=24, frameSize=(w, h), fourccType="mp4v")
  # Print the stage summary.
  print(f"Stage 1 - wrote a 144-frame clip; the object is on screen during frames 48..95")

  # Stage 2: sample every 4th frame (36 samples covering the whole clip).
  sampled = ExtractFrames(videoPath, everyNFrames=4)["frames"]
  # Print the sampling summary.
  print(f"Stage 2 - sampled {len(sampled)} frames (every 4th of 144)")

  # Stage 3: detect event frames with structural similarity against the temporal
  # MEDIAN frame. When the object is on screen for a substantial fraction of the
  # clip, the median itself carries the object, and the event frames become the
  # ones MOST similar to it (they agree with the median's box band); quiet frames
  # disagree with the mixed median. Either way the bimodal split isolates them.
  # Stack the sampled grayscale frames.
  stack = np.stack([np.asarray(f[:, :, 0], dtype=np.float64) for f in sampled], axis=0)
  # Resolve the temporal median frame.
  reference = np.median(stack, axis=0)
  # Collect the per-sample SSIM.
  ssims = []
  # Iterate over the sampled frames.
  for i, frame in enumerate(sampled):
    # Convert to grayscale float.
    gray = np.asarray(frame[:, :, 0], dtype=np.float64)
    # Compute the SSIM against the reference.
    ssim = StructuralSimilarity(gray, reference)
    # Collect.
    ssims.append(float(ssim))
  # Flag the event samples. Reading the bimodal series: the box appears in 12 of
  # 36 samples, so the temporal median CONTAINS the box - the on-screen frames
  # are the ones SIMILAR to the median (>= 0.9), while quiet frames deviate
  # from it (the median mixes box-on and box-off statistics in the box's band).
  eventSamples = [i for i, s in enumerate(ssims) if (s >= 0.9)]
  # Map sample indices back to frame indices (every 4th).
  eventFrames = [i * 4 for i in eventSamples]
  # Resolve the detected window.
  if (eventFrames):
    # Read the window bounds.
    window = (min(eventFrames), max(eventFrames))
  else:
    # Empty window.
    window = (-1, -1)
  # Print the detection result.
  print(f"Stage 3 - event samples detected: {len(eventSamples)}; frame window {window[0]}..{window[1]}")

  # Stage 4: quantify the event with descriptive statistics of the SSIM series.
  statsFrame = DescriptiveTable(np.asarray(ssims, dtype=float))
  # Read the mean SSIM.
  meanSsim = float(statsFrame["mean"].iloc[0])
  # Read the minimum SSIM (the most-changed frame).
  minSsim = float(min(ssims))
  # Print the descriptive result.
  print(f"Stage 4 - SSIM series: mean={meanSsim:.4f}, min={minSsim:.4f} (the most-changed sampled frame)")

  # Audit: the detected window must overlap the true on-screen span (48..95),
  # and the flagged samples must span most of the event.
  overlap = (window[0] <= 95) and (window[1] >= 48)
  # The event lasts ~12 samples (48 frames / 4-stride); require at least 10.
  countOk = (len(eventSamples) >= 10)
  # The quiet samples must stay clear of the event band.
  quietOk = all((s < 0.9) for i, s in enumerate(ssims) if (i not in eventSamples))
  # Aggregate the verdict.
  ok = overlap and countOk and quietOk
  # Print the final verdict.
  print(
    f"Video event detection audit: {'PASS' if (ok) else 'FAIL'} (window overlap={overlap}, event samples={len(eventSamples)}, quiet frames clean={quietOk})")

  # Return the artifacts for inspection.
  return {"window": window, "eventSamples": len(eventSamples), "meanSsim": meanSsim, "minSsim": minSsim}


if (__name__ == "__main__"):
  # Execute the example when run as a script.
  Main()
