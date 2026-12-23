r'''
Example: sampling and auditing frames from a synthetic video archive.

This example synthesizes a short surveillance-style video (a moving box on a
static background, 4 seconds at 24 fps), writes it with the video writer,
then runs the package's frame-sampling and inspection helpers over it:
strided extraction, capped extraction, explicit-index extraction, single
frame-at-time probing, and a re-synthesis of the sampled frames into a
thumbnail video. It audits that every sampling mode returns the expected
frame counts and that the moving object's displacement is recovered from the
frames. Run: python -m HMB.Examples.Video_Frame_Sampling

'''

# Import the numpy library.
import numpy as np
# Import the operating-system interface for temporary paths.
import os

# Import the videos helper class and the sampling functions.
from HMB.VideosHelper import VideosHelper, ExtractFrames, GetFrameAtTime, CreateVideoFromImages


def Main():
  r'''Run the example end-to-end.'''
  # Resolve the scratch directory beside the module.
  workDir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "VideoSamplingOutputs")
  # Create the scratch directory when missing.
  os.makedirs(workDir, exist_ok=True)
  # Resolve the video paths.
  videoPath = os.path.join(workDir, "synthetic_traffic.mp4")
  thumbPath = os.path.join(workDir, "thumbnail_resampled.mp4")

  # Stage 1: synthesize a 96-frame video with a box moving left to right.
  rng = np.random.default_rng(9)
  # Resolve the frame geometry.
  h, w = 120, 160
  # Allocate the frame stack.
  frames = []
  # Iterate over the 96 frames (4 s at 24 fps).
  for i in range(96):
    # Start from the static background (dark grey + grain).
    frame = np.full((h, w, 3), 40, dtype=np.uint8)
    # Add faint sensor grain.
    frame += rng.integers(0, 6, size=(h, w, 3), dtype=np.uint8)
    # Resolve the box's column (moving 4 px/frame from 8 to 380).
    x0 = 8 + int(i * 4)
    # Resolve the box's fixed row band.
    y0, y1 = 48, 72
    # Paint the bright box (BGR white).
    frame[y0:y1, x0:x0 + 18, :] = 235
    # Collect the frame.
    frames.append(frame)

  # Write the frame stack with the package's video writer.
  helper = VideosHelper()
  # Write the frames (mp4v codec).
  helper.WriteVideo(videoPath, frames, fps=24, frameSize=(w, h), fourccType="mp4v")
  # Print the artifact path.
  print(f"Stage 1 - wrote {len(frames)} frames to {videoPath}")

  # Stage 2: strided extraction - every 12th frame.
  strided = ExtractFrames(videoPath, everyNFrames=12)["frames"]
  # Print the recovered count.
  print(f"Stage 2 - strided extraction (every 12th): {len(strided)} frames (expected 8)")

  # Stage 3: capped extraction - first 10 frames only.
  capped = ExtractFrames(videoPath, maxFrames=10)["frames"]
  # Print the recovered count.
  print(f"Stage 3 - capped extraction (max 10): {len(capped)} frames")

  # Stage 4: explicit indices - sample at three chosen points.
  explicit = ExtractFrames(videoPath, indices=[3, 47, 90])["frames"]
  # Print the recovered count.
  print(f"Stage 4 - explicit indices [3, 47, 90]: {len(explicit)} frames")

  # Stage 5: probe single frames at given times.
  probeA = GetFrameAtTime(videoPath, 0.5)["frame"]
  # Probe the 3-second mark.
  probeB = GetFrameAtTime(videoPath, 3.0)["frame"]
  # Resolve the box column in both probes (argmax of column brightness).
  colA = int(np.argmax(probeA[:, :, 0].sum(axis=0)))
  # Resolve the second column.
  colB = int(np.argmax(probeB[:, :, 0].sum(axis=0)))
  # Print the recovered displacement.
  print(f"Stage 5 - box column at t=0.5 s: {colA}, at t=3.0 s: {colB} (moved {colB - colA} px)")

  # Stage 6: re-synthesize a thumbnail video from the strided sample.
  CreateVideoFromImages(strided, thumbPath, fps=6, isColor=True)
  # Audit the thumbnail exists and is non-empty.
  thumbOk = (os.path.isfile(thumbPath)) and (os.path.getsize(thumbPath) > 0)
  # Print the thumbnail audit.
  print(f"Stage 6 - thumbnail video written: {thumbOk} ({os.path.getsize(thumbPath)} bytes)")

  # Aggregate the audit verdict.
  ok = (len(strided) == 8) and (len(capped) == 10) and (len(explicit) == 3) and (colB > colA) and thumbOk
  # Print the final verdict.
  print(f"Video sampling audit: {'PASS' if (ok) else 'FAIL'}")

  # Return the artifacts for inspection.
  return {"strided": len(strided), "capped": len(capped), "explicit": len(explicit), "displacement": colB - colA}


if (__name__ == "__main__"):
  # Execute the example when run as a script.
  Main()
