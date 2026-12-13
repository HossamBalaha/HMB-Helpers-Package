# Audio Event Tagging Workflow (`Audio_Event_Tagging_Workflow.py`)

> **Companion example:** [`HMB/Examples/Audio_Event_Tagging_Workflow.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/Audio_Event_Tagging_Workflow.py)
> **Run it:** `python -m HMB.Examples.Audio_Event_Tagging_Workflow`
> **Modules used:** `HMB.AudioHelper` (`SplitAudio`, `AudiosHelper`), `HMB.StatisticalAnalysisHelper` (`MannWhitneyUTest`) + librosa
> **Audience:** beginners turning a folder of sound clips into a trainable feature table.

---

## 1. The Real-World Problem

"I have clips of two different sounds — build features and show they're really
different." The beginner version usually skips two crucial steps: *cutting the silence*
before measuring (silence dilutes every average), and *testing* the separation rather
than eyeballing means. This workflow runs the full discipline: synthesize clips of
two families, segment out the silent background, extract a compact descriptor vector
per event, then prove separation with a nonparametric test and tag by nearest mean.

## 2. What the Pipeline Does

```mermaid
flowchart LR
    A["8 synthetic clips:<br/>thump 90 Hz / chime 900 Hz<br/>tone bursts + silence"] --> B["SplitAudio(minSilence=.4,<br/>minSegment=.3, topDb=30)"]
    B --> C["per event window:<br/>slice waveform"]
    C --> D["descriptors: spectral centroid,<br/>bandwidth, ZCR, duration"]
    D --> E["MannWhitneyUTest(thump vs chime<br/>on the centroid column)"]
    E --> F["nearest-mean tagging<br/>of every event"]
    F --> G{"audit: p < 0.01 AND<br/>100% tagging accuracy?"}
```

## 3. API Table

| Function | Signature | Returns | Notes |
|---|---|---|---|
| `SplitAudio` | `(audioPath, method="silence", minSilence, minSegment, topDb)` | `{"segments": [{"start","end","duration"}], "sampleRate", "duration"}` | Windows are **time ranges** — slice the waveform yourself |
| `AudiosHelper.GetMeanZCR` | `(y, sr)` | float | Zero-crossing rate descriptor from the descriptor class |
| `MannWhitneyUTest` | `(sample1, sample2, alternative="two-sided")` | `{"statistic", "pValue"}` | Distribution-free two-sample test — right for small event counts |
| `librosa.feature.spectral_centroid` / `-bandwidth` | external | arrays | The brightness/width descriptors (librosa is already a package dependency) |

## 4. Reading the Example's Output

- **Centroid is the workhorse descriptor:** thump ≈ 820 Hz vs chime ≈ 1450 Hz mean
  spectral centroid — a 1.8× separation even though both families use the *same*
  envelope shape. Spectral position, not loudness, is what tags events.
- **p = 0.000183** is the Mann-Whitney U on 8 vs 12 events: the separation is not a
  sampling accident. This is the step beginners skip — always attach a test to a
  claimed difference.
- **Nearest-mean tagging (100%)** shows the deployment form: new events get the label
  of the nearer family centroid; no model training required for a 2-family problem.

## 5. Pitfalls the Example Encodes

1. **Descriptor-before-segment is wrong:** averaging spectral features over a clip
  that is 70% silence blends the event with the noise floor. Segment first (the
  workflow's core order), then describe *events*.
2. **`SplitAudio` returns time ranges, not audio arrays** — the example slices
  `y[int(start*sr):int(end*sr)]` itself; expecting paths or arrays back is the
  standard first-day mistake.
3. **Small-n needs nonparametrics:** with 8–12 events per family, a t-test's normality
  assumption is shaky; Mann-Whitney answers the same question without it.
4. **Clip families must differ in *how* you planted them**, or the test "passes" for
  the wrong reason: here only the tone frequency differs — so centroid, not duration
  or energy, carries the separation. Check *which* descriptor separated, not just
  that one did.
