# LaTeX Results Report (`Latex_Results_Report.py`)

> **Companion example:** [`HMB/Examples/Latex_Results_Report.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/Latex_Results_Report.py)
> **Run it:** `python -m HMB.Examples.Latex_Results_Report`
> **Modules used:** `HMB.LaTeXHelper`

---

## 1. The Real-World Problem

Every experiment pipeline ends in the same chore: turning a results dictionary into a
paper. Copy-pasting numbers into a `.tex` file by hand is where reproducibility dies —
the table says 87.34 while the log says 87.31, reviewers find it, and nobody can
reconstruct which run produced which cell. The fix is mechanical: **the same script
that computes the numbers emits the LaTeX**, with number formatting, tables, and a
macros file generated as artifacts.

This example takes a synthetic 5-method × 3-dataset benchmark and produces two
artifacts a paper can `\input` directly — then audits both: every method present, the
table structure valid, and the macros encoding the exact winning value.

## 2. Theory That Matters

**Why macros instead of inline numbers?** In prose, numbers drift: "our method
achieves 87.34%" exists in the abstract, the intro, and the conclusion — three places
to update after the next run. A generated macros file defines each number once:

```latex
\newcommand{\ViTSOnISIC2020}{87.3400}
\newcommand{\ViTSOnISIC2020Std}{0.8600}
```

and the prose says `\ViTSOnISIC2020` forever after. Re-running the experiment
regenerates the macros; the paper is *automatically* current. This is the
"single source of truth" principle applied to publications.

**Number formatting discipline:** mixed precision in a table (72.4136 next to
87.3) signals manual assembly. A single formatter pins every cell to the same
convention (`FormatLatexNumber` → fixed 4 decimals; scientific notation for
magnitudes outside the fixed range). Reviewers *do* notice.

**The `mean ± std` idiom:** each benchmark cell is assembled as
`$87.3400 \pm 0.8600$` — mean and deviation formatted by the same helper, so the
whole table inherits one rounding policy.

## 3. Pipeline Diagram

```mermaid
flowchart LR
    B["Benchmark dict<br/>method -> dataset -> (mean, std)"] --> F["FormatLatexNumber<br/>(uniform 4-decimal policy)"]
    F --> T["SaveMultiMetricLatexTable<br/>caption + label + Method rows<br/>-> benchmark_table.tex (17 lines)"]
    F --> K["Derive macro names<br/>(ViTSOnISIC2020, ...Std)"]
    K --> M["WriteGeneratedMacros<br/>-> generated_macros.tex (30 macros)"]
    T --> A1{"all 5 methods in table AND<br/>tabular + tab:benchmark present?"}
    M --> A2{"\\ViTSOnISIC2020 == 87.34<br/>(tol 0.05)?"}
    A1 & A2 -- yes --> P["Audit PASS"]
```

## 4. API Table

| Function | Signature | Returns | Notes |
|---|---|---|---|
| `FormatLatexNumber` | `(value)` | `str` | Fixed 4 decimals for ordinary magnitudes; scientific form for extremes; `str` always (safe for direct `f"${a} \\pm {b}$"` assembly) |
| `SaveMultiMetricLatexTable` | `(dataRows, outputPath, caption="Results", label="tab:results", rowLabel="Method")` | writes `.tex` | `dataRows` = list of dicts; first key is the row label column, the rest become metric columns |
| `WriteGeneratedMacros` | `(macroValues, outputPath, headerComment=…)` | writes `.tex` | Emits `\newcommand{\name}{value}` lines with a do-not-edit banner; names must be LaTeX-safe (alphanumeric only — derive, don't trust raw labels) |

## 5. Reading the Example's Output

- **Stage 1** shows the formatter's policy on four magnitudes: `72.4135678 → 72.4136`,
  `0.0001234 → 0.0001`, `1234567.89 → 1234567.8900` — one convention across the table.
- **Stage 2**: `benchmark_table.tex` with a booktabs `tabular`, the caption, and
  `label{tab:benchmark}` — `\ref{tab:benchmark}` resolves in the paper.
- **Stage 3**: 30 macros — mean and std for each method × dataset pair, e.g.
  `\ViTSOnISIC2020{87.3400}` / `\ViTSOnISIC2020Std{0.8600}`.
- **Audit** verifies the *content*, not just the file: all five methods present in the
  table source; the table environment and label present; and the flagship macro parsing
  back to the benchmark's actual value (87.34 ± 0.05). Generated-but-wrong artifacts
  are the failure mode this defends against.

## 6. Pitfalls the Example Encodes

1. **Macro names must be derived, not copied.** Raw labels like
   `"MLP (ours)"` or `"ISIC-2020"` are illegal in macro names; the example strips to
   alphanumerics (`ViTSOnISIC2020`). The dataset's `-2020` survives as `2020` —
   scanners that assume a short key miss it (the example's first audit did; the fix
   is in the code).
2. **Escape the escapes.** Cell text mixing `$...$` math and backslashes must be
   built as raw strings (`f"${a} \\pm {b}$"`), or Python eats the backslash.
3. **Caption/label are arguments, not decorations.** A `label{}` you forget to pass
   means every `\ref` in the paper compiles to `??` — the audit checks for the label
   explicitly.
4. **Don't round-trip numbers through formatting before comparing.** Parse the
   *emitted* macro against the *source* value with a tolerance (0.05 here): exact
   string comparison breaks the day the formatter's policy changes.
5. **The macros file is generated — never edit it.** The header banner exists so
   colleagues don't hand-patch numbers the next experiment run will silently
   overwrite.

## 7. Adapting to Your Data

Point `BENCHMARK` at your real results structure (the loop bodies are
structure-agnostic), add `\input{generated_macros.tex}` to the paper preamble, and
delete every hand-typed number from your draft. For multi-seed studies, keep one
macro per seed *and* the aggregate, so a reviewer asking "which run is this?" gets a
one-line answer.
