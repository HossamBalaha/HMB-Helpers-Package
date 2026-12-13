# Arabic Corpus Normalization (`Arabic_Corpus.py`)

> **Companion example:** [`HMB/Examples/Arabic_Corpus.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/Arabic_Corpus.py)
> **Run it:** `python -m HMB.Examples.Arabic_Corpus`
> **Modules used:** `HMB.ArabicTextHelper`

---

## 1. The Real-World Problem

Arabic NLP has a preprocessing problem English does not: the same word walks in many
costumes. `مُدُن` (with diacritics), `مـدن` (with a tatweel/kashida elongation), and
`مدن` are the *same token* to a reader but three different tokens to a naive tokenizer.
Add Arabic-Indic digits (`١٢٣٤` vs `1234`), hamza variants (`أ إ آ` vs `ا`), and a rich
stop-word layer, and a text classifier loses more signal to orthography than to
modeling. The example runs the package's full Arabic chain over a synthetic Modern
Standard Arabic news corpus and audits each stage against planted variants.

## 2. Theory That Matters

**Why normalization is a *pre-model* decision:** every orthographic variant splits the
same semantic token's counts. In a 6-paragraph corpus this is invisible; in a
6-million-token corpus, diacritized and bare forms split counts so each variant looks
rarer than the word is — and both frequency keywords and embeddings degrade. The fix is
a deterministic, order-preserving pipeline:

1. **Diacritics strip** — remove harakat/tashkeel (they mark short vowels; MSA newswire
   rarely needs them).
2. **Elongation collapse** — `مــــــدن` → `مـدن`-class collapse via tatweel removal.
3. **Hamza normalization** — unify `أ إ آ` → `ا` (orthographic style, not meaning).
4. **Digit conversion** — Arabic-Indic `١٢٣٤` → ASCII `1234` so `CountVectorizer` and
   regex extraction work identically.
5. **Stop-word removal** — a *contentful* residual should remain but shrink.

The audit checks the invariants: normalization is *idempotent on equivalence classes*
(all four variants of "cities" → one form), the corpus stays ≥ 70% Arabic characters,
and stop-word removal strictly shrinks token counts while leaving content words.

## 3. Pipeline Diagram

```mermaid
flowchart LR
    C["6 MSA paragraphs<br/>(transport + health topics)"] --> S1["CleanAndNormalize()<br/>strip diacritics · collapse elongation<br/>normalize hamza"]
    S1 --> S2["ArabicCharRatio()<br/>(0.82-0.86, all > 0.7)"]
    S1 --> S3["RemoveDiacritics + NormalizeArabic<br/>on 4 planted variants"]
    S3 --> S4{"len(set(canon)) == 1?"}
    S1 --> S5["ArabicToEnglishNumbers()<br/>١٢٣٤ -> 1234"]
    S1 --> S6["ArabicStopwordsRemovalPreprocessing([doc])<br/>15 -> 13 tokens"]
    S4 -- yes --> P["Audit PASS"]
    S2 --> P
    S5 --> P
    S6 --> P
```

## 4. API Table

| Method | Signature | Returns | Notes |
|---|---|---|---|
| `CleanAndNormalize` | `(text)` | normalized `str` | The full chain in one call |
| `RemoveDiacritics` | `(text)` | `str` | Step 1 alone — needed before `NormalizeArabic` for full collapse |
| `NormalizeArabic` | `(text, removeElongation=True, normalizeHamza=True)` | `str` | **Does not strip diacritics itself** — compose with `RemoveDiacritics` |
| `ArabicToEnglishNumbers` | `(text)` | `str` | `١٢٣٤` → `1234` |
| `ArabicCharRatio` | `(text)` | `float` | Gate: ≥ 0.7 means the doc is really Arabic |
| `TokenizeArabic` | `(text)` | list of tokens | Whitespace/punctuation aware |
| `ArabicStopwordsRemovalPreprocessing` | `(data: list)` | **list** of docs | Takes a *list of documents*, returns a list — not a str |

## 5. Reading the Example's Output

- **Stage 3** is the heart: `['مدن', 'مدن', 'مدن', 'مدن']` — four planted costumes of
  "cities" collapse to one canonical form. This single invariant is what makes Arabic
  frequency counts trustworthy downstream.
- **Stage 5**: 15 → 13 tokens — stop-words (`في`, `التي`, `بشكل`…) removed, content
  words kept. The audit demands `0 < kept < original`, catching both failure modes
  (nothing removed = wrong stop list; everything removed = over-aggressive).

## 6. Pitfalls the Example Encodes

1. **`NormalizeArabic` alone is not the full chain.** Diacritized input survives it;
   compose `NormalizeArabic(RemoveDiacritics(v))` for equivalence-class collapse (the
   example's first draft got this wrong — the fix is in the code).
2. **Stop-word removal wants a list.** Pass `[doc]`, take `[0]` back. Passing a bare
   string iterates its *characters*, producing garbage counts.
3. **Dialectal Arabic breaks the chain.** The corpus is Modern Standard Arabic. Egyptian/
   Gulf/Levantine dialects carry different orthography and loan words; normalize per-dialect.
4. **Arabic-Indic digits have a *percent* variant too** (`٪`): the converter maps the
   digits, not the percent sign — post-process symbols separately if your regexes care.
5. **Right-to-left text in logs** renders backwards in some terminals; don't "fix" the
   data for the terminal's sake — check with `ArabicCharRatio` instead.

## 7. Adapting to Your Data

Chain `CleanAndNormalize` into any vectorizer pipeline, gate with `ArabicCharRatio >
0.7` (drop mixed-language noise documents before they reach the model), and use
`IsArabic` per document when the archive mixes Arabic with English code-switching.
