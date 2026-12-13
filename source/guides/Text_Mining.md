# Text Mining a News Corpus (`Text_Mining.py`)

> **Companion example:** [`HMB/Examples/Text_Mining.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/Text_Mining.py)
> **Run it:** `python -m HMB.Examples.Text_Mining`
> **Modules used:** `HMB.TextHelper`

---

## 1. The Real-World Problem

A media-monitoring desk receives 2,000 articles a day. Before any fancy model can work,
the same questions always surface: *What is this article about* (keywords), *give me a
two-line brief* (summarization), *who is mentioned* (NER), and *is this the same story
as yesterday's* (similarity). This example threads six synthetic news paragraphs over
three planted topics through the entire chain, and audits that what comes out matches
what went in.

## 2. Theory That Matters

- **Frequency keyword extraction** ranks tokens by raw counts after stop-word removal.
  It is the baseline that keeps you honest: if your fancy embedding-based extractor
  does not beat frequency on 6 documents, it will not beat it on 6 million.
- **Extractive summarization** (the helper's `wordScore + positionScore` scheme) keeps
  the sentences whose words are frequent *in this document* and whose position is early
  — the classical lead-bias of news writing. It never invents text, which keeps the
  audit verifiable.
- **NER** runs spaCy's statistical tagger; entity-rich sentences like *"The Ohio
  governor visited the new Amazon warehouse"* yield `Ohio`, `Amazon`, `Columbus`, and
  even the money-like `1,200`.
- **Cosine similarity** on bag-of-words counts: the 2×2 matrix returned by the helper
  carries the pair score at `[0,1]`. Same-topic pairs (~0.51) roughly double cross-topic
  pairs (~0.25) *because the corpus was built with shared vocabulary* — vocabulary
  overlap is the signal the metric reads.

## 3. Pipeline Diagram

```mermaid
flowchart LR
    C["6 paragraphs<br/>3 topics (metro/solar/warehouse)<br/>planted entities"] --> S1["SentenceTokenize<br/>(168 sentences)"]
    S1 --> S2["ExtractKeywords(k=10, method='frequency')<br/>-> ranked {keyword, score}"]
    S2 --> S3["SummarizeText(ratio=0.4)<br/>-> {summary, keptSentences}"]
    S3 --> S4["NER()<br/>-> Ohio, Amazon, 1,200, Columbus"]
    S4 --> S5["CosineSimilarity[0,1]<br/>same-topic 0.51 vs cross-topic 0.25"]
    S5 --> A{"keywords planted &<br/>similarity separates?"}
    A -- yes --> P["Audit PASS"]
```

## 4. API Table

| Function | Where | Signature | Returns |
|---|---|---|---|
| `TextHelper.SentenceTokenize` | method | `(document)` | list of sentences |
| `TextHelper.NER` | method | `(document)` | list of entity tokens |
| `TextHelper.CosineSimilarity` | method | `(text1, text2)` | **2×2 ndarray** — read `[0,1]` |
| `ExtractKeywords` | module | `(text, k=10, method="frequency")` | `{"keywords": [{"keyword","score"}], "method"}` |
| `SummarizeText` | module | `(text, ratio=0.3)` | `{"summary", "keptSentences", "totalSentences"}` |

The **method vs module function split** matters: `ExtractKeywords`/`SummarizeText` are
module-level functions; calling them on the class instance is the classic first-day bug.

## 5. Reading the Example's Output

- Top keywords include `solar`, `cairo`, `metro`, `commuters` — the planted topical
  vocabulary — alongside stop-words `the`/`said` that frequency extraction cannot
  suppress on a 6-document corpus (scale, or add a stop-list, to remove them).
- The summary keeps the first sentence of the solar study: highest word-frequency ×
  earliest position — exactly the lead-bias the algorithm encodes.
- Same-topic similarity 0.5083 vs cross-topic 0.2545: a 2× separation is the *minimum*
  you want before clustering on the score.

## 6. Pitfalls the Example Encodes

1. **Dict returns.** `ExtractKeywords` returns a *record*, not a list of words; new code
   that iterates the dict gets keys `"keywords"`/`"method"` (the example did exactly
   this during development — the fix is in the code).
2. **The 2×2 matrix.** `np.max(matrix)` reads the *self-similarity* diagonal (always
   1.0). The pair score is element `[0,1]`. The example coerces with `float(...[0, 1])`.
3. **spaCy model download.** `NER` needs `en_core_web_sm`; the failure mode is a
   `OSError E050` on first call, not at import time. Install the model wheel explicitly.
4. **Frequency keywords include stop-words at tiny corpus scale.** This is correct
   behavior of the method (not a bug): stop-words are frequent *because* the corpus is
   small. Judge extractors at realistic scale.

## 7. Adapting to Your Data

- Swap `method="frequency"` for `method="yake"` (YAKE scoring) when documents are long
  and keyphrases matter more than tokens.
- For near-duplicate *story* detection, combine cosine similarity with entity-overlap
  (Jaccard over the NER sets) — cosine alone misses paraphrase; entities anchor it.
