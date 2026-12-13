# Audio VAD Segmentation (`Audio_VAD_Segmentation.py`)

> **Companion example:** [`HMB/Examples/Audio_VAD_Segmentation.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/Audio_VAD_Segmentation.py)
> **Run it:** `python -m HMB.Examples.Audio_VAD_Segmentation`
> **Modules used:** `HMB.AudioHelper`

---

## 1. The Real-World Problem

Heart-sound (PCG), respiratory, and meeting-room recordings share one property: the
*interesting* signal is sparse. A 6-minute holter recording may contain 40 seconds of
actual heart sounds; the rest is sensor noise, room tone, and motion artifacts. Training a
classifier on the raw stream wastes 90% of the compute on silence, dilutes the class
balance, and invites the model to learn artifacts of the silent majority.

**Voice-activity / event segmentation (VAD)** solves the upstream problem: split the
recording at silence boundaries so downstream stages (feature extraction, augmentation,
labeling) only ever see real events. Getting this wrong poisons everything downstream —
too aggressive a threshold clips the soft systolic tail of a heartbeat; too lax and noise
bursts become "events".

## 2. Theory That Matters

The segmenter is **energy-based silence detection**:

1. Compute the short-time energy envelope in dB: `E[t] = 10·log10(Σ s[n]²)` over a hop.
2. Mark a frame as *silent* when `E[t] < max(E) − topDb` (a relative threshold — the
   recording's own peak defines "loud", so the method adapts to gain differences).
3. Merge silence runs shorter than `minSilence` (they are pauses *inside* an event, like
   the systole/diastole gap).
4. Drop segments shorter than `minSegment` (they are clicks, not events).

| Parameter | Meaning | Too small → | Too large → |
|---|---|---|---|
| `topDb` | dB drop that counts as silence | Noise floors counted as events | Soft events merged with background |
| `minSilence` | Shortest gap that splits | One beat chopped in two | Two beats glued into one segment |
| `minSegment` | Shortest kept segment | Clicks kept as events | Short words/events dropped |

## 3. Pipeline Diagram

```mermaid
flowchart LR
    A["Synthesize WAV<br/>(2 beats + silence)"] --> B["AudioFileInfo()<br/>duration / sampleRate audit"]
    B --> C["SplitAudio(method='silence',<br/>minSilence=0.4, minSegment=0.5, topDb=30)"]
    C --> D{"len(segments)<br/>== 2 ?"}
    D -- windows overlap both planted beats --> E["ComputeSpectrogram(kind='mel')<br/>128 mel bins × 188 frames"]
    D -- wrong count/range --> F["FAIL: re-tune thresholds"]
    E --> G["Audit PASS"]
```

## 4. API Table

| Function | Signature | Returns | Notes |
|---|---|---|---|
| `AudioFileInfo` | `(audioPath)` | `{"duration", "channels", "sampleRate", "frames"}` | Cheap metadata probe before any heavy load |
| `SplitAudio` | `(audioPath, method="silence", minSilence=0.4, minSegment=0.5, topDb=30)` | `{"segments": [{"start","end","duration"}], "sampleRate", "duration"}` | **Segments are time ranges, not audio arrays** — slice the waveform yourself |
| `ComputeSpectrogram` | `(audioPath, nFFT=2048, hopLength=512, kind="mel")` | `{"spectrogram", "shape", "kind", "sampleRate"}` | `kind` ∈ `mel` / `stft`-family; array is bins × frames |

## 5. Reading the Example's Output

- `Recovered 2 beat segments` — the segmenter found exactly the two planted beats.
- `0.45 s .. 1.28 s` — boundaries are inclusive of the attack but shave the decay tail
  (the dB tail falls under the threshold slightly before the physical end). Expect a
  ~10% shrink versus ground truth; that is normal for energy methods.
- `Audit PASS` — the windows overlap both planted beats; a *count-only* audit would
  pass even if both windows landed on one beat, so the example checks overlap too.

## 6. Pitfalls the Example Encodes

1. **Dict returns.** `SplitAudio` returns a *record*, not a list. New users write
   `for seg in result:` and iterate the dict keys. Read `result["segments"]`.
2. **Relative vs absolute thresholds.** `topDb` is *relative to the recording's peak*.
   A whisper-quiet event in a loud recording is masked; pre-normalize if events differ
   by more than ~30 dB from the loudest event.
3. **Silence inside events.** The systole/diastole gap (~0.15 s here) is *below*
   `minSilence`, so it does not split the beat. If your event has long internal pauses,
   raise `minSilence` accordingly or you will fragment one event.
4. **Memory.** `ComputeSpectrogram` re-loads the file. For hour-long streams, slice
   first, then spectrogram the slices.

## 7. Adapting to Your Data

- **Speech/meetings:** `minSilence=0.3`, `minSegment=0.5`, `topDb=35`.
- **PCG (heart):** `minSilence=0.4`, `minSegment=0.4`, `topDb=30` (as in the example).
- **Wildlife/ultrasound:** high sample rates push hop sizes up; keep `hopLength ≈ sr/40`
  so the dB envelope tracks the envelope of the event.
