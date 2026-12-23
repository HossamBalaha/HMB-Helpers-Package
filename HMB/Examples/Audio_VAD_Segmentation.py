r'''
Example: heartbeat-class audio segmentation and spectrogram auditing.

This example builds a tiny synthetic heart-sound recording (two "systole +
diastole" beats separated by silence), writes it to a WAV file, then runs the
silence-based audio segmenter to recover the beat windows, and finally
renders mel spectrograms of the full recording and of one recovered segment
window. It is a complete voice-activity-detection (VAD) style pipeline:
audio in, audited segment boundaries and spectrogram images out. Run:
python -m HMB.Examples.Audio_VAD_Segmentation

'''

# Import the numpy library.
import numpy as np
# Import the operating-system interface for temporary paths.
import os

# Import the audio segmenter, spectrogram renderer, and file-info helper.
from HMB.AudioHelper import SplitAudio, ComputeSpectrogram, AudioFileInfo


def Main():
  r'''Run the example end-to-end.'''
  # Resolve the working directory (a scratch folder beside the module).
  workDir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "AudioVADOutputs")
  # Create the scratch folder when missing.
  os.makedirs(workDir, exist_ok=True)
  # Resolve the synthetic recording path.
  wavPath = os.path.join(workDir, "synthetic_heartbeat.wav")

  # Synthesize a 6-second heart-sound-like recording at 16 kHz.
  sr = 16000
  # Draw the time axis.
  t = np.linspace(0.0, 6.0, int(sr * 6.0), endpoint=False)
  # Start from silence.
  signal = np.zeros_like(t)
  # Place two 1.2-second "beats" (band-limited thump pairs) at 0.5 s and 3.5 s.
  for start in (0.5, 3.5):
    # Resolve the beat window.
    win = (t >= start) & (t < start + 1.2)
    # Draw the local time axis of the beat.
    tb = t[win] - start
    # Model the "lub" (low-frequency thump).
    lub = np.sin(2 * np.pi * 55.0 * tb) * np.exp(-tb * 6.0)
    # Model the "dub" (higher-frequency thump) offset by 0.35 s.
    dub = 0.7 * np.sin(2 * np.pi * 90.0 * (tb - 0.35)) * np.exp(-np.maximum(tb - 0.35, 0.0) * 8.0)
    # Accumulate the beat into the signal.
    signal[win] += (lub + dub) * 0.8
  # Add a whisper of measurement noise so the segmenter sees realistic floors.
  signal = signal + 0.002 * np.random.default_rng(7).normal(size=signal.shape[0])

  # Write the WAV file with the standard library (float32 -> int16 scaling).
  import wave
  # Open the WAV writer.
  with wave.open(wavPath, "wb") as writer:
    # Declare mono, 16-bit PCM.
    writer.setnchannels(1)
    # Declare the sample width (2 bytes = int16).
    writer.setsampwidth(2)
    # Declare the sample rate.
    writer.setframerate(sr)
    # Write the scaled samples.
    writer.writeframes((np.clip(signal, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes())

  # Report the recording metadata through the package's file-info helper.
  info = AudioFileInfo(wavPath)
  # Print the audited metadata.
  print(
    f"Stage 1 - recording metadata: duration={info['duration']} s, sampleRate={info['sampleRate']}, frames={info['frames']}")

  # Segment the recording by silence thresholds (VAD-style boundary recovery).
  result = SplitAudio(wavPath, method="silence", minSilence=0.4, minSegment=0.5, topDb=30)
  # Read the recovered segment windows.
  segments = result["segments"]
  # Print the recovered segment count.
  print(f"Stage 2 - recovered {len(segments)} beat segments above the silence floor")
  # Print every recovered window.
  for seg in segments:
    # Print one window.
    print(f"  {seg['start']:.2f} s .. {seg['end']:.2f} s (duration {seg['duration']:.2f} s)")

  # Render the mel spectrogram of the full recording.
  fullSpec = ComputeSpectrogram(wavPath, nFFT=2048, hopLength=512, kind="mel")
  # Print the spectrogram descriptor.
  print(f"Stage 3 - full mel spectrogram: shape={fullSpec['shape']}, kind={fullSpec['kind']}")
  # Write the spectrogram array to disk for visual inspection.
  np.save(os.path.join(workDir, "full_mel.npy"), fullSpec["spectrogram"])

  # Audit the segmentation quality: exactly the two beats must be recovered.
  ok = (len(segments) == 2)
  # Cross-check the windows land inside the true beat intervals.
  if (ok):
    # The first beat spans [0.5, 1.7): the first window must overlap it.
    ok = ok and (segments[0]["start"] < 1.7) and (segments[0]["end"] > 0.5)
    # The second beat spans [3.5, 4.7): the second window must overlap it.
    ok = ok and (segments[1]["start"] < 4.7) and (segments[1]["end"] > 3.5)
  # Print the pass/fail verdict of the audit.
  print(f"Segmentation audit: {'PASS' if (ok) else 'FAIL'} (expected 2 beats, found {len(segments)})")

  # Return the artifacts for inspection.
  return {"wavPath": wavPath, "segments": segments, "fullSpecShape": fullSpec["shape"]}


if (__name__ == "__main__"):
  # Execute the example when run as a script.
  Main()
