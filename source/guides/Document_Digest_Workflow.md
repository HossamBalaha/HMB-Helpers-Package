# Document Digest Workflow (`Document_Digest_Workflow.py`)

> **Companion example:** [`HMB/Examples/Document_Digest_Workflow.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/Document_Digest_Workflow.py)
> **Run it:** `python -m HMB.Examples.Document_Digest_Workflow`
> **Modules used:** `HMB.PDFHelper` (`CreatePDF`, `GetPDFPageCount`, `ExtractText`), `HMB.TextHelper` (`TextHelper.NER`, `ExtractKeywords`)
> **Audience:** beginners who must "read" an incoming PDF programmatically — intake, triage, and summary in one pass.

---

## 1. The Real-World Problem

Every intake desk — clinical, legal, procurement — has the same loop: a PDF arrives,
a person reads it, and facts get transcribed into a tracker. The automatable core:
extract the text layer, mine the *structured* facts (IDs, site names, dates, counts)
with patterns, mine the *semantic* layer (keywords, entities) with NLP, then re-emit
a digest PDF that a human can verify in seconds. This workflow is that loop, with an
audit that every planted fact survived the round trip into the digest.

## 2. What the Pipeline Does

```mermaid
flowchart LR
    A["CreatePDF(SOURCE_LINES)<br/>build the source report"] --> B["ExtractText(pdfPath)<br/>['text'] + pageCount"]
    B --> C["pattern mining:<br/>study ID regex, sites, dates,<br/>enrolled count"]
    B --> D["semantic mining:<br/>ExtractKeywords (frequency)<br/>TextHelper().NER(text)"]
    C & D --> E["CreatePDF(digestLines)<br/>-> digest.pdf"]
    E --> F["ExtractText(digest)<br/>verify facts re-emitted"]
    F --> G{"audit: study + both sites +<br/>dates + count recovered<br/>AND in the digest?"}
```

## 3. API Table

| Function | Signature | Returns | Notes |
|---|---|---|---|
| `CreatePDF` | `(textLines, outputPath, title=...)` | writes 1-page PDF | One call = one page; multi-page = create + merge |
| `GetPDFPageCount` | `(filePath)` | `int` | The cheap structural invariant |
| `ExtractText` | `(pdfPath, pages=None, separator="\n")` | `{"text", "pageCount", "pages"}` | **Read `["text"]`** — `len()` on the record is 3, not the character count (the trap that bit this example's first run) |
| `ExtractKeywords` | `(text, k, method="frequency")` | `{"keywords": [{"keyword","score"}], "method"}` | Module-level function, not a TextHelper method |
| `TextHelper().NER` | `(document)` | entity tokens | Needs the spaCy `en_core_web_sm` model installed |

## 4. Reading the Example's Output

- Stage 3 recovers every planted fact: `HMB-DIGEST-2026`, both hospital sites, two
  dates, and the 120-participant threshold — patterns first because they are
  *contracts* (IDs and dates have shapes; entities don't).
- Stage 4's keyword list mixes topical words (`terminal`, `site`, `interim`) with
  stop-words — at 10-line scale frequency extraction cannot suppress `the`; the
  guide's lesson is to treat keywords as a *signal*, not a summary.
- Stage 5 writes the digest and the audit re-extracts *its* text to confirm the facts
  round-tripped — generation without verification is where intake automation breaks.

## 5. Pitfalls the Example Encodes

1. **`ExtractText` returns a record** — the example's own first run computed
   `len(dict) == 3` "characters". Read `extracted["text"]`.
2. **Patterns before NLP, always:** regexes are exact for IDs/dates/counts; NER is for
   names and concepts. Reversing the order wastes the guarantee you get for free.
3. **`NER` fails late** (`OSError E050`) if the spaCy model is missing — the failure is
   at call time, not import time; install `en_core_web_sm` up front.
4. **A digest is a claim, not a deliverable, until re-read**: the audit parses the
   digest's own text layer — port that check whenever you generate documents
   automatically.
