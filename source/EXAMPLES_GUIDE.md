# The HMB Examples Guide — Complete Catalog and Study Paths

> **What this is.** The documentation home for every runnable example in
> [`HMB/Examples/`](https://github.com/HossamBalaha/HMB-Helpers-Package/tree/main/HMB/Examples): a per-example companion guide for all
> **36 scripts**, living in this `source/guides/` folder. Every guide covers the
> real-world problem the example solves, the theory it exercises, a pipeline diagram,
> an API table with exact signatures **and return shapes**, an annotated reading of
> the expected output, and the pitfalls the code deliberately encodes.
>
> **How to run an example:** `python -m HMB.Examples.<Name>` from the repository root.
> The 22 self-contained examples (16 deep-dive + 6 workflow) synthesize their inputs
> (seeded, CPU-only), print a stage-by-stage narrative, and end with a self-audit
> line (`PASS`/`FAIL`) asserting a planted ground truth was recovered — each doubles
> as a workflow regression smoke test. The 14 training/deployment scripts consume
> your data (edit their constants or CLI) and are documented with the same depth.
> The per-script run commands, CLI tables, and troubleshooting remain in the
> [examples README](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/README.md).

---

## 1. The Catalog

### A. Multi-helper workflow examples (6) — *common beginner tasks, end-to-end*

Each chains 3–5 helper modules on a task people actually have: clean a folder,
tag events, digest a document, screen features, find moments in video, handle mixed
languages.

| Example | One-line purpose | Guide | Difficulty |
|---|---|---|---|
| `Image_Folder_Triage_Workflow` | Walk an image folder, score quality, triage defects, cluster the survivors | [guide](guides/Image_Folder_Triage_Workflow.md) | ★★ |
| `Audio_Event_Tagging_Workflow` | Segment clips into events, describe them, test family separation, tag | [guide](guides/Audio_Event_Tagging_Workflow.md) | ★★ |
| `Document_Digest_Workflow` | PDF in → text mine facts → digest PDF out, with a round-trip audit | [guide](guides/Document_Digest_Workflow.md) | ★ |
| `Radiomics_Screening_Workflow` | Feature screening, redundancy detection, phenotype clustering | [guide](guides/Radiomics_Screening_Workflow.md) | ★★★ |
| `Video_Event_Detection_Workflow` | Background-reference change detection to find when things happen | [guide](guides/Video_Event_Detection_Workflow.md) | ★★ |
| `Bilingual_Corpus_Report_Workflow` | Script routing + branch-specific cleaning/mining for EN + AR corpora | [guide](guides/Bilingual_Corpus_Report_Workflow.md) | ★★ |

### B. Deep-dive examples with full guides (16) — *one helper family, one real problem*

| Example | One-line purpose | Guide | Difficulty |
|---|---|---|---|
| `Audio_VAD_Segmentation` | Silence-based event segmentation + mel-spectrogram audit | [guide](guides/Audio_VAD_Segmentation.md) | ★★ |
| `Image_Quality_Control` | SSIM-gated PASS/REVIEW/REJECT QC with planted defects | [guide](guides/Image_Quality_Control.md) | ★★ |
| `Segmentation_Evaluation` | Why one Dice score is not enough: Hausdorff + boundary-F1 | [guide](guides/Segmentation_Evaluation.md) | ★★ |
| `Image_Similarity` | When SSIM, MI, pHash, and ORB agree — and when they lie | [guide](guides/Image_Similarity.md) | ★★ |
| `Text_Mining` | Keywords → summary → NER → similarity over a planted corpus | [guide](guides/Text_Mining.md) | ★ |
| `Arabic_Corpus` | Full Arabic normalization chain, stage by stage | [guide](guides/Arabic_Corpus.md) | ★★ |
| `PDF_Forensics` | Build → inspect → watermark → split → merge with invariants | [guide](guides/PDF_Forensics.md) | ★ |
| `Video_Frame_Sampling` | Strided/capped/indexed sampling policies with a physical audit | [guide](guides/Video_Frame_Sampling.md) | ★★ |
| `Spatial_Cluster_Detection` | Moran's I + foci recovery over a planted outbreak | [guide](guides/Spatial_Cluster_Detection.md) | ★★★ |
| `Metaheuristic_Tuning` | SA/PSO/GWO/DE on Rastrigin with honest per-family budgets | [guide](guides/Metaheuristic_Tuning.md) | ★★★ |
| `Model_Comparison_Stats` | Paired tests + BH correction + Cohen's d_z: the correct leaderboard | [guide](guides/Model_Comparison_Stats.md) | ★★★ |
| `Probability_Calibration` | Diagnose and repair over-confidence (temperature + Platt) | [guide](guides/Probability_Calibration.md) | ★★★ |
| `Causal_IPW_Effects` | Confounding made visible: naive vs IPW against a planted effect | [guide](guides/Causal_IPW_Effects.md) | ★★★★ |
| `Ensemble_Voting_Strategies` | Five voting strategies on a rigged committee | [guide](guides/Ensemble_Voting_Strategies.md) | ★★ |
| `Radiomics_Feature_Study` | GLCM texture as a biomarker: planted heterogeneity → AUC 1.0 | [guide](guides/Radiomics_Feature_Study.md) | ★★★ |
| `Latex_Results_Report` | Results dict → publication-ready table + auto-generated macros | [guide](guides/Latex_Results_Report.md) | ★ |

### C. Training / deployment scripts (14) — *bring your data*

| Example | One-line purpose | Guide |
|---|---|---|
| `Apply_Multi_Channel_Feature_Extractor_On_Dataset` | Batch-convert an ImageFolder into feature-channel images (21 features) | [guide](guides/Apply_Multi_Channel_Feature_Extractor_On_Dataset.md) |
| `PyTorch_UNet_Segmentation` | CLI training/inference over the PyTorch UNet zoo | [guide](guides/PyTorch_UNet_Segmentation.md) |
| `PyTorch_Tabular_CSV_Pipeline` | Deep tabular benchmarking: train → statistics → fuse → explain | [guide](guides/PyTorch_Tabular_CSV_Pipeline.md) |
| `TF_UNet_Training` | TF VNet/SegNet random hyperparameter search | [guide](guides/TF_UNet_Training.md) |
| `TF_UNet_EvalPredict` | Honest per-image evaluation of a trained TF checkpoint (8 metrics) | [guide](guides/TF_UNet_EvalPredict.md) |
| `Timm_FineTune_Classification` | Fine-tune any timm backbone with a production-grade loop | [guide](guides/Timm_FineTune_Classification.md) |
| `Timm_Statistics_Analysis_Ablations` | Post-training rigor: metrics, calibration, memory, CAM, perturbations | [guide](guides/Timm_Statistics_Analysis_Ablations.md) |
| `Train_TF_Pretrained_Attention_Model_from_DataFrame` | Multi-trial backbone×attention experiments from one DataFrame | [guide](guides/Train_TF_Pretrained_Attention_Model_from_DataFrame.md) |
| `Explain_TF_Pretrained_Attention_Model_from_DataFrame` | t-SNE/UMAP feature maps + 20 CAM variants for that model | [guide](guides/Explain_TF_Pretrained_Attention_Model_from_DataFrame.md) |
| `Machine_Learning_Classification_Pipeline` | Optuna over 8 models × scalers × FS × OD, trials + stats + SHAP | [guide](guides/Machine_Learning_Classification_Pipeline.md) |
| `ModelsInferenceEfficiencyProfiling` | Params/latency/GFLOPs/memory/throughput + Pareto front | [guide](guides/ModelsInferenceEfficiencyProfiling.md) |
| `PhikonV2_Embeddings_Extraction` | Pathology foundation-model embeddings → pickle + wide CSV | [guide](guides/PhikonV2_Embeddings_Extraction.md) |
| `Tabular_Hardened_Splits_Stacking` | Leakage-safe splits + heterogeneous stacking + calibration (synthetic) | [guide](guides/Tabular_Hardened_Splits_Stacking.md) |
| `Inference_Server_Demo` | Wrap any PyTorch classifier in the FastAPI inference app factory | [guide](guides/Inference_Server_Demo.md) |

---

## Running the examples

Every script runs directly with Python from the repository root:

```bash
python "HMB/Examples/Machine_Learning_Classification_Pipeline.py"
# or, for the self-contained ones:
python -m HMB.Examples.Text_Mining
```

The scripts may require optional dependencies or input data; consult the header
comments of each script for usage details. For the long-running training
examples, per-platform wrappers exist under `HMB/Examples/BAT Files` (Windows)
and `HMB/Examples/SH Files` (Linux/macOS) so environments and device selection
can be scripted:

- `BAT Files/PyTorch_UNet_Segmentation.bat` · `BAT Files/TF_UNet_EvalPredict.bat` · `BAT Files/Timm_FineTune_Classification.bat` · `BAT Files/Timm_Statistics_Analysis_Ablations.bat` (Windows)
- `SH Files/PyTorch_UNet_Segmentation.sh` (Linux/macOS)

New examples live in `HMB/Examples`, import from the installed `HMB` package,
and keep every import at the top with a header comment describing the workflow,
required dependencies, and expected runtime.

---

## 2. How the examples fit together

```mermaid
flowchart TB
    subgraph WORKFLOWS["Multi-helper workflows (beginner tasks)"]
        W1[Folder triage]
        W2[Audio tagging]
        W3[Document digest]
        W4[Radiomics screening]
        W5[Video events]
        W6[Bilingual corpus]
    end
    subgraph INGEST["Data quality & understanding"]
        I1[Audio VAD]
        I2[Image QC]
        I3[PDF forensics]
        I4[Video sampling]
        I5[Text mining]
        I6[Arabic corpus]
        I7[Image similarity]
    end
    subgraph EVAL["Evaluation & decision practice"]
        E1[Segmentation metrics]
        E2[Model comparison]
        E3[Calibration]
        E4[Ensemble voting]
        E5[Metaheuristics]
    end
    subgraph SCIENCE["Science workflows"]
        S1[Spatial clusters]
        S2[Causal IPW]
        S3[Radiomics study]
    end
    subgraph TRAIN["Training & deployment (bring data)"]
        T1[UNet / timm / TF trainers]
        T2[Tabular pipelines]
        T3[Efficiency + serving]
    end
    subgraph PUBLISH["Publication"]
        P1[LaTeX report]
    end
    WORKFLOWS --> INGEST
    INGEST --> EVAL
    TRAIN --> EVAL
    EVAL --> SCIENCE
    SCIENCE --> PUBLISH
```

**Read it as a curriculum:** workflows are the tasks; ingest examples make data
trustworthy; evaluation practice makes claims defensible; science examples answer
domain questions on top; training scripts bring your own datasets into the same
discipline; and everything ends in the LaTeX report.

## 3. Suggested study paths

- **Day 1 (bring a folder):** `Image_Folder_Triage_Workflow` → `Image_Quality_Control`
  → `Image_Similarity` — one folder, three depths of QC and retrieval.
- **Audio/video track:** `Audio_VAD_Segmentation` → `Audio_Event_Tagging_Workflow`
  → `Video_Frame_Sampling` → `Video_Event_Detection_Workflow`.
- **Text/documents track:** `Text_Mining` → `Arabic_Corpus` →
  `Bilingual_Corpus_Report_Workflow` → `Document_Digest_Workflow` → `PDF_Forensics`.
- **Statistics badge (in order, each assumes the last):** `Model_Comparison_Stats` →
  `Probability_Calibration` → `Ensemble_Voting_Strategies` → `Causal_IPW_Effects` →
  `Spatial_Cluster_Detection`.
- **Medical-imaging track:** `Radiomics_Feature_Study` →
  `Radiomics_Screening_Workflow` → `Segmentation_Evaluation` → then the UNet/timm
  training scripts with your data.
- **I have 30 minutes:** run `Segmentation_Evaluation` (Dice blindness),
  `Probability_Calibration` (over-confidence repair), and `Causal_IPW_Effects`
  (confounding) — the highest insight-per-minute trio, all self-audited.

## 4. The self-audit convention

The 22 self-contained examples end with a line of the form:

```
<Audience> audit: PASS (measured claim 1, measured claim 2)
```

The audit asserts a **planted ground truth recovered by the pipeline** (the two beats,
the planted foci, the planted treatment effect, the true tie in the leaderboard…).
This makes each example a regression test for its own documentation: if a package
change breaks the demonstrated workflow, the audit line flips to FAIL. When adapting
an example, port the audit too — an adapted example without an audit is just a script.

## 5. Conventions used across the guides

- **Problem first, code second:** every guide opens with the real-world scenario the
  example solves, then the theory, then the API.
- **Exact return shapes:** the API tables list signatures *and* what comes back
  (`dict` keys, tuples, DataFrames) — because the pitfalls sections document the
  unpacking mistake someone actually made while writing the example.
- **Honest audits:** where an effect is partial (IPW reduces bias, not erases it),
  the audit asserts the honest claim and the guide explains the gap.
- **Two homes by design:** runnable code and per-script CLI tables live in
  [`HMB/Examples/`](https://github.com/HossamBalaha/HMB-Helpers-Package/tree/main/HMB/Examples); the teaching guides live here in
  `docs/guides/`. The links are bidirectional.
