# Causal IPW Effects (`Causal_IPW_Effects.py`)

> **Companion example:** [`HMB/Examples/Causal_IPW_Effects.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/Causal_IPW_Effects.py)
> **Run it:** `python -m HMB.Examples.Causal_IPW_Effects`
> **Modules used:** `HMB.MachineLearningHelper`

---

## 1. The Real-World Problem

Observational data lies to naive statistics. In the planted scenario — sicker patients
are treated more often — the raw difference in recovery between treated and untreated
groups is dominated by *why* people were treated, not by *what the treatment did*.
"Naive difference in means = +2.87" when the true treatment effect is +1.2: the
confounder (severity) inflates the apparent effect by **2.4×**. Every retrospective
medical study, every A/B analysis with self-selected users, and every policy evaluation
carries this exact failure mode.

**Inverse probability weighting (IPW)** re-weights the observed population to undo the
assignment mechanism: treat each patient by `1/P(assignment actually received)`, so the
treated and untreated arms become comparable "pseudo-populations" in which assignment
is independent of covariates.

## 2. Theory That Matters

The **propensity score** `e(x) = P(T=1 | x)` summarizes confounding in one number. IPW
re-weights:

```
wᵢ = 1 / e(xᵢ)        if treated        (rarer treated → heavier weight)
wᵢ = 1 / (1 − e(xᵢ))  if control
ATE = E_w[Y | T=1] − E_w[Y | T=0]
```

Intuition: a treated patient with high severity (very likely to be treated anyway)
contributes **less** — their outcome was predictable from severity alone. A treated
patient with *low* severity (unlikely treatment) contributes **more** — they carry the
counterfactual information.

**What the package's scan actually does** (read this before mis-reading the output):
`EstimatePerFeatureIPWEffects` treats **each column of X as a candidate binary
treatment** (continuous columns binarize at their median), fits a propensity model
(LogisticRegression) per column, and reports the IPW average treatment effect of each
column's high-vs-low contrast on the outcome. It is a **screening diagnostic** over
candidate drivers — not a designed single-treatment analysis.

In the planted DGP, severity carries both a direct causal coefficient (+1.5) and a
treatment channel (+1.2 riding the severity–treatment correlation). The audit checks
that IPW pulls the severity contrast *toward the true causal coefficient* relative to
the naive median-split contrast, and that nuisance columns stay near zero.

## 3. Pipeline Diagram

```mermaid
flowchart LR
    A["n=2000: severity ~ N(0,1)<br/>treatment ~ Bernoulli(sigmoid(-1 + 1.6*sev))<br/>Y = 1.5*sev + 1.2*T + noise"] --> N["Naive median-split contrast<br/>= +2.917 (confounded)"]
    A --> S["EstimatePerFeatureIPWEffects<br/>(each column scanned as treatment)"]
    S --> R["Feature_0 (severity): +2.75<br/>Feature_1/2 (nuisance): +0.20 / -0.06"]
    R --> D{"IPW closer to 1.5 than naive AND<br/>nuisance < 0.5 AND severity ranks 1st?"}
    D -- yes --> P["Audit PASS"]
```

## 4. API Table

| Function | Signature | Returns | Notes |
|---|---|---|---|
| `EstimatePerFeatureIPWEffects` | `(X, treatment, outcome, propensityModel=None)` | `dict: columnKey -> float ATE` | **`treatment` is unused** (signature clarity only) — columns of X are the treatments. NaN when a column's IPW degenerates. Default propensity model: LogisticRegression; pass any sklearn classifier |

The `propensityModel` hook is the "causallib" entry: swap in gradient boosting when
assignment is non-linear in the covariates.

## 5. Reading the Example's Output

- **Naive contrast +2.917** vs **IPW +2.751** vs **true causal coefficient 1.5**:
  IPW moves ~25% of the confounding gap (−0.17 of the +1.42 naive bias). The example
  does not claim IPW fully repairs a *continuous-column median* contrast — severity's
  direct effect (1.5) plus a partial residual of the treatment channel remains, and
  the audit only requires the *ordering* naive > IPW error.
- **Nuisance columns +0.196 / −0.056** — near-zero effects, as planted: no coefficient
  touches them, so their IPW contrasts collapse. This negative control is the
  strongest evidence the scan is not just "finding large numbers everywhere".
- **Severity ranks first** in absolute effect — the screening goal: hand this
  shortlist to a designed analysis (stratification, matching, or a single-treatment
  IPW model on severity).

## 6. Pitfalls the Example Encodes

1. **Read the return type.** The helper returns a `dict` keyed by column
   (`Feature_0`…); there is no aggregate "averageTreatmentEffect" key — the first
   draft of this example looked for one and got NaN (the fix is in the code).
2. **`treatment` is accepted but unused.** The columns of X are scanned as candidate
   treatments. To estimate *one specific treatment's* effect: pass a single-column X.
3. **Binarization at the median loses dose-response.** A continuous driver with a
   linear effect reads as a high-vs-low contrast; fine for screening, misleading for
   effect-size claims.
4. **Positivity violations break IPW.** If some covariate stratum is *always* treated,
   its `1/(1−e)` weight explodes. Check propensity overlap (histogram of e(x) by arm)
   before trusting any IPW number.
5. **IPW corrects observed confounders only.** Unmeasured confounding (severity is
   observed here; imagine a hidden genetic factor) is untouched — the example's
   honesty about "reduces bias by ~0.17, not to zero" is the realistic expectation.

## 7. Adapting to Your Data

- Screen your observational columns with the helper, then **confirm** the top ones
  with a designed analysis (single-column IPW via a propensity model, or matching).
- Always report the naive estimate next to the IPW estimate: the *gap* between them
  is your quantified evidence of confounding.
