# Ensemble Voting Strategies (`Ensemble_Voting_Strategies.py`)

> **Companion example:** [`HMB/Examples/Ensemble_Voting_Strategies.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/Ensemble_Voting_Strategies.py)
> **Run it:** `python -m HMB.Examples.Ensemble_Voting_Strategies`
> **Modules used:** `HMB.VotingHelper`

---

## 1. The Real-World Problem

You have five models and one decision. The naive reflex — majority vote — treats a
chance-level voter's opinion as equal to your best model's. This example plants exactly
that committee: two strong members (90%, 72%), one moderate (68%), and **two voters that
are worse than coin flips** (40%, 33%). Majority voting lets the two noise voters cancel
one strong voter; confidence-aware strategies refuse to. The measured spread is the
entire lesson:

| Strategy | Accuracy |
|---|---|
| Soft voting (probability averaging) | **0.865** |
| Confidence-weighted voting | **0.865** |
| Majority voting | 0.860 |
| Average voting (on vote codes!) | 0.595 |
| Borda count | 0.370 |

## 2. Theory That Matters

- **Majority vote** — each member's argmax, unweighted. Assumes voters are
  interchangeable. Here they are not: the noise voters have no information, but they
  still cast ballots.
- **Soft voting** — average the *probability vectors*, then argmax. Preserves intensity:
  a 0.55-vs-0.45 uncertain voter is pulled toward 0.5, so wrong-but-unsure votes
  self-dampen. This is why it survives the noise voters.
- **Confidence-weighted voting** — weights `w_m ∝ mean confidence of member m`.
  Mechanically down-weights the noise voters ([0.955 … 0.699] here) without any
  validation set. Nearly ties soft voting on this committee.
- **Average voting on vote codes** — the *trap*: averaging the class *labels*
  (e.g. (0+1+2)/3 = 1.0 → "class 1") is mathematically meaningless, and the 0.595
  accuracy is the proof. (It is exposed here precisely so you never do it.)
- **Borda count** — members rank classes by their confidence; points by rank position.
  When four of five voters are wrong-but-confident enough to shuffle each other's
  rankings, Borda amplifies the mess (0.370 here — *below chance*).

**The Condorcet intuition:** voting helps when errors are *independent*. Strong models
trained on the same data make *correlated* errors — the committee's real gain over its
best member (0.865 vs 0.900 solo) is *negative* here. Ensembles repair variance, not
correlated bias.

## 3. Pipeline Diagram

```mermaid
flowchart LR
    A["5 members x 200 cases x 3 classes<br/>skills: 0.90 0.72 0.68 0.40 0.33"] --> V["Hard votes (argmax)"]
    A --> C["Confidence payloads per member"]
    V --> M["MajorityVoting -> 0.860"]
    V --> AV["AverageVoting on codes -> 0.595 (trap)"]
    C --> SV["SoftVoting (dict probas) -> 0.865"]
    V --> CW["WeightedMajorityVoting<br/>weights = mean confidence -> 0.865"]
    C --> BC["BordaCountVoting over rankings -> 0.370"]
    M & SV & CW & AV & BC --> R["Ranking: soft = confWeighted > majority > average > borda"]
```

## 4. API Table

| Method | Signature | Returns | Notes |
|---|---|---|---|
| `MajorityVoting` | `(predictions: list)` | label | Hard votes; ties resolved by first-seen |
| `AverageVoting` | `(predictions: list)` | mean value | **Only meaningful for continuous targets**, never class codes |
| `SoftVoting` | `(probabilityPredictions: list of dict)` | label | Each dict maps class → probability |
| `WeightedMajorityVoting` | `(predictions, weights)` | label | Weights from any reliability source |
| `BordaCountVoting` | `(rankedPredictions: list of rank-vectors)` | label | Rank vectors = per-class positions, not confidences |
| `ConfidenceWeightedVoting` | `(predictions, confidences)` | label | Per-voter scalar confidences |
| `EntropyWeightedVoting` | `(probabilityPredictions)` | label | Weight ∝ 1/entropy: self-uncertainty aware |
| `CalibrationAwareVoting` | `(predictions, calibrationScores)` | label | Weight by measured calibration |

All are methods of `VotingHelper()`.

## 5. Reading the Example's Output

- Soft/confidence-weighted (0.865) beat majority (0.860) by **using intensity
  information** the hard vote discards — with two noise voters, that is the margin.
- Weights printed as `[0.955, 0.874, 0.856, 0.730, 0.699]`: sharp voters are more
  confident — the heuristic works *when confidence correlates with skill*, which it
  did here by construction. Calibrated-but-weak voters are its known blind spot
  (use `CalibrationAwareVoting` then).
- Borda at 0.370 is the anti-advertisement: rank arithmetic multiplies voter noise
  instead of averaging it out.

## 6. Pitfalls the Example Encodes

1. **`SoftVoting` wants list-of-dicts** (`[{0: 0.7, 1: 0.2, 2: 0.1}, …]`), not
   list-of-lists — the first run of this example crashed on exactly that (the fix is
   in the code).
2. **Averaging class codes is not voting.** The 0.595 row exists to inoculate you:
   `AverageVoting` is for *regression ensembles*, never classification.
3. **Ties are strategy-dependent.** 5 members make ties rare; even-sized committees
   should check each strategy's tie-break before trusting a leaderboard.
4. **Committee ≠ better than best member.** The best solo voter (0.90) beats the whole
   committee (0.865). Ensembles pay off when members are *diverse* (different data,
   architectures, seeds) — measure the ensemble against the best member, not the mean.
5. **Confidence is not competence.** Confidence weighting assumes calibration; audit
   it (`PlattCalibrator`, Guide 12) before weighting by raw confidence on a new domain.

## 7. Adapting to Your Data

- Replace the simulated payloads with your members' `predict_proba` outputs
  (`[{cls: p for cls, p in zip(model.classes_, row)} for row in probas]`).
- Start with soft voting; promote to calibration-aware voting only after measuring
  each member's calibration. Keep majority as the reported baseline so reviewers see
  what the weighting bought.
