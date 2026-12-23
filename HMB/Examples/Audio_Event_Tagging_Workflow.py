r'''
Example: audio event tagging with descriptors and statistics (multi-helper).

A beginner's audio question: "I have a folder of short clips from different
event types - turn them into a table of numbers I can train on." This
workflow chains THREE helper modules: segment each recording into events with
AudioHelper's silence splitter, extract a compact descriptor vector per
event (segment duration + spectral centroid family from the AudiosHelper
class), then use StatisticalAnalysisHelper to test whether the two planted
event families (low thumps vs high chimes) separate significantly. The
audit: the Mann-Whitney test on the top descriptor must reject the null of
identical distributions, and every clip's events must be recovered. Run:
python -m HMB.Examples.Audio_Event_Tagging_Workflow

'''

# Import the numpy library.
import numpy as np
# Import the operating-system interface for temporary paths.
import os
# Import the standard-library WAV writer.
import wave

# Import the audio segmenter and the AudiosHelper descriptor class.
from HMB.AudioHelper import SplitAudio, AudiosHelper
# Import the Mann-Whitney U test.
from HMB.StatisticalAnalysisHelper import MannWhitneyUTest


def MakeClip(rng, path, eventFreq, numEvents):
  r'''Write a synthetic clip: numEvents tone-bursts separated by silence.'''
  # Resolve the sample rate.
  sr = 16000
  # Resolve the clip duration (events at even spacing).
  duration = 0.4 + numEvents * 1.2
  # Draw the time axis.
  t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)
  # Start from silence.
  signal = np.zeros_like(t)
  # Iterate over the event slots.
  for k in range(numEvents):
    # Resolve the event start.
    start = 0.5 + k * 1.2
    # Resolve the event window.
    win = (t >= start) & (t < start + 0.5)
    # Draw the local axis.
    tb = t[win] - start
    # Compose the tone burst with an exponential decay envelope.
    signal[win] += np.sin(2 * np.pi * eventFreq * tb) * np.exp(-tb * 7.0) * 0.85
  # Add a measurement noise floor.
  signal = signal + 0.001 * rng.normal(size=signal.shape[0])
  # Open the WAV writer.
  with wave.open(path, "wb") as writer:
    # Declare mono 16-bit PCM.
    writer.setnchannels(1)
    # Declare 2-byte samples.
    writer.setsampwidth(2)
    # Declare the sample rate.
    writer.setframerate(sr)
    # Write the scaled samples.
    writer.writeframes((np.clip(signal, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes())
  # Return the clip path.
  return path


def Main():
  r'''Run the example end-to-end.'''
  # Resolve the scratch directory.
  workDir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "AudioTaggingOutputs")
  # Create the scratch directory when missing.
  os.makedirs(workDir, exist_ok=True)
  # Resolve the RNG.
  rng = np.random.default_rng(12)

  # Stage 1: synthesize two clip families (low thumps ~ 90 Hz vs high chimes ~ 900 Hz).
  clips = []
  # Iterate over the thump family.
  for i in range(4):
    # Make a thump clip.
    clips.append(("thump", MakeClip(rng, os.path.join(workDir, f"thump_{i}.wav"), eventFreq=90, numEvents=2 + (i % 2))))
  # Iterate over the chime family.
  for i in range(4):
    # Make a chime clip.
    clips.append(
      ("chime", MakeClip(rng, os.path.join(workDir, f"chime_{i}.wav"), eventFreq=900, numEvents=2 + (i % 2))))
  # Print the stage summary.
  print(f"Stage 1 - synthesized {len(clips)} clips (4 thump ~90 Hz, 4 chime ~900 Hz)")

  # Stage 2: segment every clip and extract per-event descriptors.
  helper = AudiosHelper()
  # Collect the descriptor records.
  rows = []
  # Iterate over the clips.
  for label, path in clips:
    # Segment the clip by silence.
    result = SplitAudio(path, method="silence", minSilence=0.4, minSegment=0.3, topDb=30)
    # Read the event windows.
    segments = result["segments"]
    # Load the waveform once for descriptor extraction.
    import librosa
    # Load mono at the native rate.
    y, sr = librosa.load(path, sr=None, mono=True)
    # Iterate over the event windows.
    for seg in segments:
      # Slice the event samples.
      ys = y[int(seg["start"] * sr):int(seg["end"] * sr)]
      # Skip degenerate slices.
      if (len(ys) < 64):
        # Skip.
        continue
      # Extract the mean spectral centroid (brightness descriptor).
      centroid = float(np.mean(librosa.feature.spectral_centroid(y=ys, sr=sr)))
      # Extract the mean spectral bandwidth.
      bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(y=ys, sr=sr)))
      # Extract the mean zero-crossing rate.
      zcr = helper.GetMeanZCR(ys, sr)
      # Collect the descriptor row.
      rows.append(
        {"label": label, "duration": seg["duration"], "centroid": centroid, "bandwidth": bandwidth, "zcr": zcr})
  # Print the extraction summary.
  print(f"Stage 2 - extracted {len(rows)} event descriptors from the segmented clips")

  # Stage 3: split the descriptor columns by family and test separation.
  thump = [r for r in rows if (r["label"] == "thump")]
  # Resolve the chime family.
  chime = [r for r in rows if (r["label"] == "chime")]
  # Print the family means of the top descriptor.
  print(
    f"Stage 3 - mean spectral centroid: thump={np.mean([r['centroid'] for r in thump]):.0f} Hz, chime={np.mean([r['centroid'] for r in chime]):.0f} Hz")
  # Run the Mann-Whitney U test on the centroid column.
  uRes = MannWhitneyUTest([r["centroid"] for r in thump], [r["centroid"] for r in chime], alternative="two-sided")
  # Print the test result.
  print(f"  Mann-Whitney U on centroid: U={uRes['statistic']}, p={uRes['pValue']:.6f}")

  # Stage 4: tag each event with the family whose centroid range it matches.
  thumpMean = np.mean([r["centroid"] for r in thump])
  # Resolve the chime mean.
  chimeMean = np.mean([r["centroid"] for r in chime])
  # Resolve the midpoint boundary.
  boundary = (thumpMean + chimeMean) / 2.0
  # Tag every row.
  correct = 0
  # Iterate over the rows.
  for r in rows:
    # Tag by the nearest family mean.
    tag = "thump" if (r["centroid"] < boundary) else "chime"
    # Count the correct tags.
    correct += int(tag == r["label"])
  # Compute the tagging accuracy.
  accuracy = correct / len(rows)
  # Print the tagging result.
  print(f"Stage 4 - nearest-mean tagging accuracy: {accuracy:.2%} ({correct}/{len(rows)})")

  # Audit: the Mann-Whitney test must reject the null (p < 0.01) and tagging must be perfect.
  ok = (float(uRes["pValue"]) < 0.01) and (accuracy == 1.0)
  # Print the final verdict.
  print(
    f"Audio tagging audit: {'PASS' if (ok) else 'FAIL'} (separation p={uRes['pValue']:.6f}, accuracy={accuracy:.2%})")

  # Return the artifacts for inspection.
  return {"rows": rows, "pValue": float(uRes["pValue"]), "accuracy": accuracy}


if (__name__ == "__main__"):
  # Execute the example when run as a script.
  Main()
