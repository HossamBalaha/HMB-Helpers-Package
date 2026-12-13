# PDF Forensic Triage (`PDF_Forensics.py`)

> **Companion example:** [`HMB/Examples/PDF_Forensics.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/PDF_Forensics.py)
> **Run it:** `python -m HMB.Examples.PDF_Forensics`
> **Modules used:** `HMB.PDFHelper`

---

## 1. The Real-World Problem

A document-intake desk (clinical reports, regulatory filings, legal discovery) receives
PDFs from a hundred sources. Before anyone reads them, five automated questions must be
answered: *how many pages*, *what metadata does it carry*, *where is the study
identifier*, *can we stamp it CONFIDENTIAL without corrupting it*, and *can we split
per-recipient copies and merge them back*. Every one of those steps has a manual
failure mode (miscounted pages → lost pages; unsanitized metadata → leaked author
names; a broken split → a 400-page filing submitted with page 3 missing).

This example runs the complete loop on a synthetic two-page trial report and audits the
round trip.

## 2. Theory That Matters

- **PDF structure:** a PDF is a graph of page objects; splitting/merging copies object
  subtrees. A split-merge round trip is lossless for *content* but generally not for
  *incremental updates* or document-level metadata — hence the audit checks the page
  count survives the round trip.
- **Watermarking** stamps a diagonal text object on every page. The PDF text engine
  only supports axis rotations (0/90/180/270°) for text placement — the package snaps
  the requested angle to the nearest supported axis (its documented 45° default maps
  to 45°→ nearest axis 0°, i.e. horizontal, or 90° depending on the tie rule) so the
  call never raises on versions of PyMuPDF that reject free angles.
- **Regex extraction** over the text layer: PDFs store *positioned glyph runs*, so a
  visual line can be split into multiple text objects. The extractor normalizes before
  matching; complex layouts (two columns, tables) still produce run-order text, so
  keep patterns anchored (`HMB-SYN-\d+`) rather than layout-dependent.

## 3. Pipeline Diagram

```mermaid
flowchart LR
    A["CreatePDF(page1) + CreatePDF(page2)"] --> B["MergePDFs -> doc.pdf (2 pages)"]
    B --> C["GetPDFPageCount == 2"]
    B --> D["ExtractPDFMetadata<br/>(11 keys incl. producer, dates)"]
    B --> E["ExtractPDFTextByRegex('HMB-SYN-\\d+')<br/>-> ['HMB-SYN-001']"]
    E --> F["PDFContainsText('Randomization') == True"]
    B --> G["AddWatermark('CONFIDENTIAL REVIEW COPY')"]
    G --> H["SplitPDF pages [0,1) and [1,2)"]
    H --> I["MergePDFs([partA, partB])"]
    I --> J{"page count preserved<br/>at every step?"}
    J -- yes --> P["Audit PASS"]
```

## 4. API Table

| Function | Signature | Returns | Notes |
|---|---|---|---|
| `CreatePDF` | `(textLines, outputPath, title="Document", fontSize=11, margin=72)` | writes a 1-page PDF | One call = one page; build multi-page docs by creating single-pagers and merging |
| `MergePDFs` | `(pdfPaths, outputPath)` | writes merged PDF | Order of the list = page order |
| `GetPDFPageCount` | `(filePath)` | `int` | The invariant every audit hangs on |
| `ExtractPDFMetadata` | `(filePath)` | `dict` (11 keys) | `producer`, `creator`, `creationDate`, `encryption`, … |
| `ExtractPDFTextByRegex` | `(filePath, pattern)` | list of matches | Text-layer extraction |
| `PDFContainsText` | `(filePath, searchText, caseSensitive=False, useRegex=False, returnPositions=False)` | `bool` (or positions) | Set `useRegex=True` for pattern probes |
| `AddWatermark` | `(pdfPath, outputPath, watermarkText, fontSize=36, opacity=0.15, rotation=45, color=(.5,.5,.5))` | `{"path", "pageCount"}` | Angle snapped to the nearest engine-supported axis |
| `SplitPDF` | `(filePath, startPage, endPage, outputPath)` | writes the extract | **0-based, end exclusive** — `SplitPDF(doc, 0, 1, out)` = first page |

## 5. Reading the Example's Output

- `pages: 2` after the merge — the build invariant holds.
- `regex hits: ['HMB-SYN-001']` — the planted identifier is recoverable from the text
  layer; in a real intake desk this is the audit-trail key.
- `watermarked document pages: 2` — the stamp preserved pagination (watermarking is
  content-additive, never structural).
- `round-tripped pages: 2` — split into `partA`/`partB` and merged back with no loss.

## 6. Pitfalls the Example Encodes

1. **1-based thinking in 0-based APIs.** `SplitPDF(doc, 1, 1, …)` raises
   `IndexError: Invalid page range` (start ≥ end). The ranges are `[start, end)` over
   0-based indices — the example's first run tripped exactly this; the fix is in the code.
2. **No multi-page `CreatePDF`.** Each call emits a single page; "build then merge" is
   the intended pattern (and merging is order-stable).
3. **Watermark angle.** Free-angle text is not supported by the PDF engine; the helper
   snaps to the nearest axis rather than raising (fixed in this release).
4. **Metadata is identity.** `producer`/`creationDate`/`author` survive merges —
   sanitize before distributing external docs, or the "confidential" copy still names
   the workstation that built it.
5. **Splitting loses nothing visible but reorders incremental history.** Re-merge
   documents fresh; do not append to a PDF you plan to keep as an archival original.
