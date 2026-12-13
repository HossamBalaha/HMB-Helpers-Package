# Bilingual Corpus Report Workflow (`Bilingual_Corpus_Report_Workflow.py`)

> **Companion example:** [`HMB/Examples/Bilingual_Corpus_Report_Workflow.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/Bilingual_Corpus_Report_Workflow.py)
> **Run it:** `python -m HMB.Examples.Bilingual_Corpus_Report_Workflow`
> **Modules used:** `HMB.TextHelper` (`TextHelper`, `ExtractKeywords`), `HMB.ArabicTextHelper`, `HMB.StatisticalAnalysisHelper`
> **Audience:** beginners with a corpus that mixes English and Arabic — the routing problem nobody warns you about.

---

## 1. The Real-World Problem

Bilingual corpora fail silently: apply the English pipeline to Arabic (or vice versa)
and nothing crashes — the stop-words just don't match, the tokenization splits the
wrong characters, and every downstream number is noise. The correct first stage is
**routing**: measure each document's script and send it down the right branch. Only
then clean (Arabic gets its normalization chain), mine (each branch with its own
tools), and report per branch.

## 2. What the Pipeline Does

```mermaid
flowchart LR
    A["6 documents:<br/>3 English + 3 Arabic<br/>(planted topics)"] --> B["ArabicTextHelper.ArabicCharRatio<br/>per document -> route"]
    B -->|"ratio >= 0.5"| C["Arabic branch:<br/>CleanAndNormalize chain<br/>+ variant-collapse check"]
    B -->|"ratio < 0.5"| D["English branch:<br/>ExtractKeywords + pair<br/>CosineSimilarity matrix"]
    C --> E["branch statistics:<br/>word counts per branch"]
    D --> E
    E --> F{"audit: routing 6/6 correct AND<br/>variants collapse AND topical<br/>keywords outrank generic?"}
```

## 3. API Table

| Function | Signature | Returns | Notes |
|---|---|---|---|
| `ArabicTextHelper.ArabicCharRatio` | `(text)` | float in [0, 1] | The router: ≥ 0.5 confidently Arabic, ≤ 0.1 confidently Latin; the middle band is the code-switching zone worth manual review |
| `ArabicTextHelper.CleanAndNormalize` | `(text)` | normalized str | The full chain in one call |
| `ArabicTextHelper.NormalizeArabic(RemoveDiacritics(v))` | composition | canonical form | Diacritics strip **before** normalization — `NormalizeArabic` alone does not collapse diacritized variants |
| `ExtractKeywords` | `(text, k, method)` | `{"keywords": [...], "method"}` | Module-level; frequency method |
| `TextHelper.CosineSimilarity` | `(text1, text2)` | 2×2 ndarray | Pair score at `[0, 1]` — **not** `np.max` (that reads the diagonal 1.0) |
| `TextHelper.CountWords` | `(document)` | int | Real word count — `WordTokenize` here is sentence-level, so `len(WordTokenize(...))` massively under-counts (the bug this example caught) |

## 4. Reading the Example's Output

- **The router is decisive:** English documents measure 0.000 Arabic ratio, Arabic
  0.826–0.835 — no gray-zone documents in this corpus, but the check is declared-vs-
  measured for all six, which is what catches mislabeled files in real archives.
- **Variant collapse verified:** the planted costume-variants of "مترو" all normalize
  to one form — proof the Arabic branch can produce trustworthy token counts.
- **Keyword ranking carries the topics:** `terminal`/`cargo` outrank generic tokens
  even at this tiny scale, so the topical audit passes without over-claiming (the
  similarity-pair audit this example *dropped* — 0.41 vs 0.45 with cross-topic noise —
  is itself a lesson: at 3 documents, pair similarities are noise; audit on what your
  scale can support).

## 5. Pitfalls the Example Encodes

1. **Never mine before routing** — the whole workflow is ordered to make this
   impossible; skip the router and both branches silently degrade.
2. **`CosineSimilarity` returns a matrix**: the pair score is `[0,1]`; `np.max` gives
   you the always-1.0 diagonal (encoded in this series' guides after it bit the
   Text_Mining example).
3. **`len(WordTokenize(doc))` is not a word count** here — the helper returned the
   sentence as one token; `CountWords` is the right tool. Verify helper semantics on a
   9-word sentence before trusting branch statistics.
4. **DescriptiveTable needs ≥ 4 observations** — branch sizes of 3 force plain means;
   the example computes them directly instead of half-failing.
