<div align="center">

<img src="source/_static/Logo.png" alt="HMB Helpers Package logo" width="180"/>

# 🧰 HMB Helpers Package

**A comprehensive suite of 55 helper modules for image processing, deep learning, text/PDF utilities, and scientific computing — in PyTorch, TensorFlow, and beyond.**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyPI](https://img.shields.io/pypi/v/hmb-helpers?label=PyPI)](https://pypi.org/project/hmb-helpers/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/LICENSE)
[![Tests](https://img.shields.io/badge/tests-941%20passing-brightgreen.svg)](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/tests/)
[![CI](https://github.com/HossamBalaha/HMB-Helpers-Package/actions/workflows/ci.yml/badge.svg)](https://github.com/HossamBalaha/HMB-Helpers-Package/actions/workflows/ci.yml)
[![Docs](https://readthedocs.org/projects/hmb-helpers-package/badge/?version=latest)](https://hmb-helpers-package.readthedocs.io/en/latest/)
[![Pages](https://img.shields.io/badge/site-GitHub%20Pages-blue.svg)](https://hossambalaha.github.io/HMB-Helpers-Package/)
[![Modules](https://img.shields.io/badge/modules-55-orange.svg)](https://github.com/HossamBalaha/HMB-Helpers-Package/tree/main/HMB)
[![Examples](https://img.shields.io/badge/examples-ready-brightgreen.svg)](https://github.com/HossamBalaha/HMB-Helpers-Package/tree/main/HMB/Examples)
[![Contributions](https://img.shields.io/badge/contributions-welcome-brightgreen.svg)](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/CONTRIBUTING.md)
[![Release](https://img.shields.io/badge/release-v0.8.0-blue.svg)](https://github.com/HossamBalaha/HMB-Helpers-Package/releases)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19860289.svg)](https://doi.org/10.5281/zenodo.19860289)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.0%2B-FF6F00.svg?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Sponsor](https://img.shields.io/badge/sponsor-Buy%20Me%20A%20Coffee-FFDD00.svg?logo=buymeacoffee&logoColor=black)](https://www.buymeacoffee.com/hossammbalaha)

**📦 Install:** `pip install hmb-helpers` · **📖 Docs:** [Read the Docs](https://hmb-helpers-package.readthedocs.io/en/latest/) · **🌐 Site:** [GitHub Pages](https://hossambalaha.github.io/HMB-Helpers-Package/) · **☕ Sponsor:** [Buy Me A Coffee](https://www.buymeacoffee.com/hossammbalaha)

</div>

---

## 📑 Table of Contents

- [✨ Motivation](#-motivation)
- [⚙️ Installation](#️-installation)
- [🧩 Dependencies](#-dependencies)
- [🧪 Features & Modules](#-features--modules)
- [🛠 Utility Highlights](#-utility-highlights)
- [📚 Documentation](#-documentation)
- [🎬 Examples](#-examples)
- [🧪 Testing](#-testing)
- [🤝 Contributing](#-contributing)
- [⚖️ Citation & License](#%EF%B8%8F-citation--license)
- [📞 Support & Contact](#-support--contact)

---

## ✨ Motivation

HMB Helpers Package accelerates research and development in computer vision, deep learning, and text analytics by providing ready-to-use, well-tested utility modules that reduce boilerplate, enforce reproducibility, and let you focus on the science instead of the plumbing.

| | |
|---|---|
| 🧮 **55 modules** | Imaging, segmentation, deep learning, text/PDF, scientific computing |
| 🧪 **936 tests** | Main suite (924) + extracted heavy lane (12) |
| 📏 **110k+ lines** | Single-sourced versioning, fully typed core, lint ratchet |
| 🏷 **MIT licensed** | DOI-minted releases via Zenodo for citability |

---

## ⚙️ Installation

### Minimal install (recommended)

```bash
pip install hmb-helpers
```

Core dependencies only (`numpy`, `pillow`, `pyyaml`, `pandas`, `matplotlib`, `tqdm`, `scikit-learn`). Package on PyPI: <https://pypi.org/project/hmb-helpers/>

### Optional feature groups

```bash
pip install "hmb-helpers[cv,pytorch]"   # Computer vision & PyTorch
pip install "hmb-helpers[nlp]"          # NLP & text processing
pip install "hmb-helpers[pdf]"          # PDF handling
pip install "hmb-helpers[all]"          # Everything except the big frameworks
pip install "hmb-helpers[timm,transformers,ultralytics]"  # Vision models & weights
```

> ℹ️ The `[all]` extra intentionally **excludes** PyTorch/TensorFlow/Keras so you can install platform-specific (CPU/CUDA) wheels from the framework vendor.

### Development install

```bash
git clone https://github.com/HossamBalaha/HMB-Helpers-Package.git
cd HMB-Helpers-Package
pip install -e ".[dev]"
```

### GPU support (PyTorch CUDA)

The `pytorch` extra installs CPU wheels by default. For CUDA:

```bash
pip install "hmb-helpers[pytorch]"
pip uninstall torch torchvision torchaudio -y
pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 torchaudio==2.7.1+cu128 \
  --extra-index-url https://download.pytorch.org/whl/cu128
```

Or use the [official PyTorch installer](https://pytorch.org/get-started/locally/) for your platform.

---

## 🧩 Dependencies

### Core (always installed)

| Package | Used for |
|---|---|
| `numpy>=1.26.4,<2` | Numerical computing |
| `pillow>=12.2.0` | Image I/O |
| `pyyaml>=6.0.3` | YAML configuration |
| `pandas>=2.3.3` | Tabular data |
| `matplotlib>=3.9` | Plotting |
| `tqdm>=4.67.3` | Progress bars |
| `scikit-learn>=1.7.2` | Encoders, imputers, scalers |

### Optional groups

| Group | Install | Key packages |
|---|---|---|
| 🔬 Scientific | `[scientific]` | scipy, scikit-image |
| 👁 Computer Vision | `[cv]` | opencv-python, imagehash, pyvips, simpleitk, PyWavelets |
| 🔥 PyTorch | `[pytorch]` | torch, torchvision, torchaudio, lion_pytorch, prodigyopt |
| 📊 TensorFlow | `[tensorflow]` | tensorflow, keras, tf-keras, tensorboard |
| 💬 NLP | `[nlp]` | nltk, spacy, gensim, textblob, qalsadi |
| 📄 PDF | `[pdf]` | PyMuPDF, PyPDF2, tabula-py, jpype1 |
| 🔊 Audio | `[audio]` | librosa, spafe, praat-parselmouth |
| 🏥 Medical imaging | `[medical]` | pydicom, nibabel, openslide-python |
| 🌳 Classical ML | `[ml]` | xgboost, catboost, lightgbm, optuna, imbalanced-learn |
| 🚀 Model serving | `[server]` | fastapi, uvicorn, python-multipart |
| 🖥 App UIs | `[apps]` | streamlit, kaleido |
| 🔍 Causal inference | `[causal]` | causallib |
| 🎨 Visualization | `[plotting]` | seaborn, plotly, kaleido, ptitprince, squarify |
| 🧰 Utilities | `[utils]` | albumentations, shap, trimesh, sympy, shapely, py7zr |

See `requirements.txt` for the exact pins used in development.

### Environment variables

The package reads a small set of **optional** environment variables at call time (none required). To override defaults, copy [`.env.example`](.env.example) to `.env` — or export them in your shell:

```bash
cp .env.example .env      # then edit the values you want
```

| Variable | Purpose | Default when unset |
|---|---|---|
| `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `OMP_NUM_THREADS`, `NUMEXPR_NUM_THREADS` | Thread counts (set by `HMB.Initializations.SetEnvironmentVariables`) | Library defaults (all cores) |
| `CUDA_VISIBLE_DEVICES` | GPU selection for the YOLO/CUDA helpers | All visible devices |
| `CUDA_LAUNCH_BLOCKING`, `TORCH_USE_CUDA_DSA` | CUDA debugging switches | Off |
| `TF_CPP_MIN_LOG_LEVEL` | TensorFlow log filtering (0-3) | 0 |
| `MPLBACKEND` | Matplotlib backend (Agg forced in headless sessions) | Interactive default |

---

## 🧪 Features & Modules

All 55 modules, grouped by domain. Each name links to its API documentation page.

Not sure where to start? This decision map routes the most common tasks to the right module:

```mermaid
flowchart LR
    Q1{"Images or<br/>signals?"}
    Q1 -- Images --> Q2{"Classify, segment,<br/>or compare?"}
    Q2 -- "Read, resize, augment" --> M1["ImagesHelper ·<br/>ImagesNormalization"]
    Q2 -- "Compare two images" --> M2["ImagesComparisonMetrics"]
    Q2 -- "Score a segmentation" --> M3["ImageSegmentationMetrics"]
    Q2 -- "Radiomics features" --> M4["HandCraftedFeatures"]
    Q1 -- "Text / PDF / audio" --> Q3{"What kind of data?"}
    Q3 -- "Plain text cleaning & mining" --> M5["TextHelper ·<br/>StringsHelper"]
    Q3 -- "Arabic text" --> M6["ArabicTextHelper"]
    Q3 -- "PDF read / write / watermark" --> M7["PDFHelper"]
    Q3 -- "Audio or video" --> M8["AudioHelper ·<br/>VideosHelper"]
    Q1 -- "Train a model" --> Q4{"Deep learning or<br/>classical ML?"}
    Q4 -- PyTorch --> M9["PyTorchHelper ·<br/>PyTorchTrainingPipeline"]
    Q4 -- TensorFlow --> M10["TFHelper ·<br/>TFUNetHelper"]
    Q4 -- "Classical ML" --> M11["MachineLearningHelper"]
    Q1 -- "Statistics & plots" --> M12["StatisticalAnalysisHelper ·<br/>PerformanceMetrics · PlotsHelper"]
    Q1 -- "Explainability" --> M13["ExplainabilityHelper"]
```

<details open>
<summary><b>🖼 Imaging</b></summary>

| Module | Description | Docs |
|---|---|---|
| `ImagesHelper` | Image processing: reading, augmentation, SIFT/ORB matching, contour tests, class-balanced image selection, BRISQUE grouping | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/ImagesHelper.html) |
| `ImagesNormalization` | Normalization, standardization, color-space conversion | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/ImagesNormalization.html) |
| `DataAugmentationHelper` | Image/data augmentation pipelines | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/DataAugmentationHelper.html) |
| `ImagesComparisonMetrics` | SSIM, PSNR, MSE, ORB/FSIM/histogram similarity | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/ImagesComparisonMetrics.html) |
| `ImageSegmentationMetrics` | IoU, Dice, boundary & instance metrics | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/ImageSegmentationMetrics.html) |
| `HandCraftedFeatures` | Radiomics-style feature extraction | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/HandCraftedFeatures.html) |
| `WSIHelper` | Whole-slide image processing for digital pathology | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/WSIHelper.html) |

</details>

<details>
<summary><b>🔥 Deep learning — PyTorch</b></summary>

| Module | Description | Docs |
|---|---|---|
| `PyTorchHelper` | Devices, models, tensors, checkpointing | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/PyTorchHelper.html) |
| `PyTorchTrainingPipeline` | Data loaders, trainers, schedulers | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/PyTorchTrainingPipeline.html) |
| `PyTorchClassificationLosses` | Custom classification losses | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/PyTorchClassificationLosses.html) |
| `PyTorchSegmentationLosses` | Dice/BCE/Focal/Tversky losses | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/PyTorchSegmentationLosses.html) |
| `PyTorchClassificationModelsZoo` | Classification architectures | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/PyTorchClassificationModelsZoo.html) |
| `PyTorchTabularModelsZoo` | Tabular reference architectures | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/PyTorchTabularModelsZoo.html) |
| `PyTorchUNetModelsZoo` | UNet implementations | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/PyTorchUNetModelsZoo.html) |
| `PyTorchModelMemoryProfiler` | Model memory profiling | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/PyTorchModelMemoryProfiler.html) |

</details>

<details>
<summary><b>📊 Deep learning — TensorFlow</b></summary>

| Module | Description | Docs |
|---|---|---|
| `TFHelper` | Keras utilities, Grad-CAM | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/TFHelper.html) |
| `TFAttentionBlocks` | Keras attention implementations | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/TFAttentionBlocks.html) |
| `TFSegmentationLosses` | Keras segmentation losses | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/TFSegmentationLosses.html) |
| `TFUNetHelper` | Keras UNet helpers | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/TFUNetHelper.html) |
| `TFSequenceModelsZoo` | Recurrent (LSTM/GRU/BiLSTM/SimpleRNN) sequence classifiers | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/TFSequenceModelsZoo.html) |

</details>

<details>
<summary><b>💬 Text, PDF, audio & video</b></summary>

| Module | Description | Docs |
|---|---|---|
| `TextHelper` | Normalization, cleaning, tokenization, keywords/summaries | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/TextHelper.html) |
| `ArabicTextHelper` | Arabic text processing | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/ArabicTextHelper.html) |
| `TextGenerationMetrics` | ROUGE, BLEU, METEOR | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/TextGenerationMetrics.html) |
| `PDFHelper` | PDF reading/extraction/watermarking | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/PDFHelper.html) |
| `AudioHelper` | Audio features, spectrograms, splitting | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/AudioHelper.html) |
| `VideosHelper` | Video metadata, frame sampling | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/VideosHelper.html) |

</details>

<details>
<summary><b>📈 Analysis & workflow</b></summary>

| Module | Description | Docs |
|---|---|---|
| `StatisticalAnalysisHelper` | Statistics, tests, descriptive tables, summary-cell parsing, formatted-value deltas | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/StatisticalAnalysisHelper.html) |
| `SpatialAnalysisHelper` | Spatial graphs, Moran's I, risk foci, diffusion | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/SpatialAnalysisHelper.html) |
| `PerformanceMetrics` | Classification/regression/calibration metrics | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/PerformanceMetrics.html) |
| `MachineLearningHelper` | Splits, leakage checks, CV, selection, class-balanced weights, feature-matrix coercion | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/MachineLearningHelper.html) |
| `ExplainabilityHelper` | SHAP, permutation, PDP | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/ExplainabilityHelper.html) |
| `MetaheuristicsHelper` | GA, PSO, SA, DE optimizers | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/MetaheuristicsHelper.html) |
| `AgentsHelper` | RL training and replay buffers | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/AgentsHelper.html) |
| `VotingHelper` | Ensemble voting, trained ridge stacking | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/VotingHelper.html) |
| `EmbeddingsToTextHelper` | Embedding↔text conversion | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/EmbeddingsToTextHelper.html) |
| `ImagesToEmbeddings` | timm/transformers embeddings | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/ImagesToEmbeddings.html) |
| `AttentionMapsHelper` | Attention visualization | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/AttentionMapsHelper.html) |
| `ResourceMonitorHelper` | System/GPU monitoring | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/ResourceMonitorHelper.html) |
| `CompressionsHelper` | Archive utilities | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/CompressionsHelper.html) |
| `DatasetsHelper` | Dataset detection/preparation/validation | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/DatasetsHelper.html) |
| `VectorsHelper` | Vector operations | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/VectorsHelper.html) |
| `YOLOHelper` | YOLO training/inference | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/YOLOHelper.html) |

</details>

<details>
<summary><b>🧱 Foundation</b></summary>

| Module | Description | Docs |
|---|---|---|
| `LoggingHelper` | Console output, verbosity levels, safe calls, file-backed `Logger` | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/LoggingHelper.html) |
| `FileSystemHelper` | Directory creation, file listing, sizes, downloads, filename sanitization, duplicate discovery | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/FileSystemHelper.html) |
| `NumericHelper` | Safe division, clamping, rescaling, normalization, rounding, smoothing | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/NumericHelper.html) |
| `CollectionsHelper` | Chunking, deep flattening, deep dictionary merges | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/CollectionsHelper.html) |
| `TimingHelper` | Timestamps, timers, retries, duration formatting | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/TimingHelper.html) |
| `LaTeXHelper` | Publication-ready LaTeX tables and macro files | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/LaTeXHelper.html) |
| `InferenceServerHelper` | FastAPI inference apps, image validation, ONNX export | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/InferenceServerHelper.html) |
| `StreamlitHelper` | Streamlit figure export widgets | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/StreamlitHelper.html) |
| `StringsHelper` | String manipulation, distances, brackets | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/StringsHelper.html) |
| `Initializations` | Environment/seeding configuration: warnings, threads, seeds, environment variables, recursion limit, media suffix sets, git/host environment reports | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/Initializations.html) |
| `GPUHelper` | GPU discovery, CUDA checks, cross-process GPU lease | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/GPUHelper.html) |
| `SerializationHelper` | Safe I/O: atomic writers, CSV ledgers, JSON/YAML/pickle, file hashing, content cache, run-directory atoms | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/SerializationHelper.html) |

</details>

---

## 🛠 Utility Highlights

Beyond the module-specific helpers, the foundation modules ship general-purpose utilities used throughout the package — and available to your projects. Every symbol has exactly one canonical home in the table below.

| Group | Canonical home | Functions |
| --- | --- | --- |
| Console & logging | `HMB.LoggingHelper` | `fprint`, `SetVerbosity`, `GetVerbosity`, `SafeCall`, `Logger` |
| File system | `HMB.FileSystemHelper` | `EnsureDirectory`, `ListFiles`, `GetDirectorySize`, `GetUniquePath`, `SanitizeFileName`, `DownloadFile`, `FindDuplicates`, `FormatBytes`, `ParseSizeString` |
| Numeric | `HMB.NumericHelper` | `SafeDivide`, `IsClose`, `RoundToSignificantFigures`, `MovingAverage`, `Clamp`, `Rescale`, `NormalizeList`, `SafeTrapz` |
| Collections | `HMB.CollectionsHelper` | `IsIterable`, `ChunkIterable`, `Flatten`, `DeepMergeDicts` |
| Timing & retry | `HMB.TimingHelper` | `RetryCall`, `Retry`, `TimeIt`, `TimerContext`, `GetTimestamp`, `FormatTimeDelta` |
| Text | `HMB.StringsHelper` | `Slugify`, `TruncateText`, `ConvertToCamelCase`, `NormalizeUnicode` (+ string distances and bracket tools) |
| Identifiers & safe I/O | `HMB.SerializationHelper` | `GenerateRandomString`, `GetUUID`, `AtomicWriteJson`, `GetFileHash`, `BuildCacheKey` |
| Environment | `HMB.Initializations` | `GetEnvVariable`, `GetSystemInfo`, `GetGitInfo`, `GetEnvironmentReport`, `SeedEverything`, `IgnoreWarnings` |

## 🏗 Package Architecture

The package is layered by domain: the foundation utilities sit under every domain module, the framework stacks stay opt-in, and the governance surface (tests, docs, CI) wraps it all.

```mermaid
flowchart TB
    subgraph Foundation["Foundation layer — no heavy frameworks"]
        L["LoggingHelper<br/>console & logging"]
        F["FileSystemHelper<br/>paths & downloads"]
        N["NumericHelper<br/>safe numerics"]
        C["CollectionsHelper<br/>chunk & flatten"]
        T["TimingHelper<br/>timers & retries"]
        S["SerializationHelper<br/>safe I/O & identifiers"]
        I["Initializations<br/>seeds & environment"]
    end
    subgraph Domains["Domain modules"]
        IMG["Imaging & spatial<br/>10 modules"]
        TXT["Text, audio, video & documents<br/>9 modules"]
        AN["Analysis & classical ML<br/>7 modules"]
        UT["Utilities & serving<br/>9 modules"]
    end
    subgraph Frameworks["Framework stacks — opt-in extras"]
        PT["PyTorch<br/>8 modules"]
        TF["TensorFlow<br/>5 modules"]
    end
    Foundation --> Domains
    Domains --> Frameworks
```

![Modules by domain](https://hmb-helpers-package.readthedocs.io/en/latest/_static/ModulesByDomain.png)

The domain additions span statistical tests (chi-square, ANOVA with Welch fallback, normality battery, bootstrap CIs, Fisher exact, effect sizes), metric layers (Cohen's kappa, balanced accuracy, calibration trio, top-k, detection-at-IoU, ROC arrays), image quality (sharpness/blur, dominant colors, adaptive thresholding, letterbox padding, auto-crop), comparison (ORB keypoints, color histograms, FSIM), boundary/instance segmentation metrics, ML hygiene (stratified split, leakage detection, cross-validation, feature selection), text analytics (keywords, summarization, similarity, entity extraction), write paths for audio, video, and PDF (text/watermark), and explainability (SHAP summary, permutation importance); later completions added the classic metaheuristics (Grey Wolf, Whale Optimization, Harris Hawks), PyTorch deployment utilities (ONNX export, warmup scheduler, gradient accumulation, test-time augmentation), DICOM series reading, multiple-comparison corrections (Bonferroni/Holm/BH), temperature scaling, Youden's J, HaarPSI, panoptic quality, PDF redaction and page rasterization, and one-call archive extraction.

---

## 📚 Documentation

Everything lives on **Read the Docs**: <https://hmb-helpers-package.readthedocs.io/en/latest/>

| Part | Link |
|---|---|
| 🚀 Getting started | [GettingStarted](https://hmb-helpers-package.readthedocs.io/en/latest/GettingStarted.html) |
| 🔍 API index (per module) | [APIIndex](https://hmb-helpers-package.readthedocs.io/en/latest/APIIndex.html) |
| 🗂 Symbols glossary (1,019 names) | [SymbolsGlossary](https://hmb-helpers-package.readthedocs.io/en/latest/SymbolsGlossary.html) |
| ❓ FAQ | [FAQ](https://hmb-helpers-package.readthedocs.io/en/latest/FAQ.html) |
| 🏗 Architecture | [Architecture](https://hmb-helpers-package.readthedocs.io/en/latest/Architecture.html) |
| 📋 Changelog | [Changelog](https://hmb-helpers-package.readthedocs.io/en/latest/Changelog.html) |

Build locally with Sphinx:

```bash
cd source
sphinx-build -n -b html source ../build/html
```

---

## 🎬 Examples

All example scripts, per-script descriptions, CLI tables, and troubleshooting live in the examples README: **`HMB/Examples/README.md`** (the recommended starting point).

For the **thirty-six examples with full companion guides** — each with the real-world problem, theory, a pipeline diagram, an exact API table, annotated output, and pitfalls — start from **`source/EXAMPLES_GUIDE.md`** (the complete catalog with difficulty ratings and study paths; one guide per script lives in `source/guides/`, named after the example it documents — both ship in the Sphinx documentation and render at Read the Docs).

- Examples and helper scripts: `HMB/Examples/`
- Windows wrappers: `HMB/Examples/BAT Files/` (run with `call` from the repo root)
- POSIX wrappers: `HMB/Examples/SH Files/` (run with `bash`)

```bash
bash "HMB/Examples/SH Files/Timm_Statistics_Analysis_Ablations.sh"
python3 "HMB/Examples/Timm_Statistics_Analysis_Ablations.py"
```

---

## 🧪 Testing

The package ships a **two-tier** suite. The main suite under `tests/` covers every framework-independent module and finishes in seconds on CPU-only — no file under `tests/` imports torch or TensorFlow at collection time, so the suite always collects on a framework-free runner. The heavy suite under `HeavyTests/` holds the tests that load PyTorch/TensorFlow/timm/Ultralytics — it is shipped with the repository but **never collected by the main run** (`pytest.ini` pins `testpaths = tests`).

```bash
pytest -q                       # main suite (seconds, CPU-only)
pytest -q HeavyTests/Test_Framework_Improvements.py HeavyTests/Test_Migration_Heavy.py   # the extracted heavy lane
python tests/run_tests.py      # bundled runner writing TestResults.local.txt
```

| Lane | Location | Runs when | Frameworks needed |
|---|---|---|---|
| Main suite | `tests/` | Every push (seconds, CPU-only) | None |
| Heavy lane | `HeavyTests/` | Explicitly invoked or in full-stack CI | PyTorch, TensorFlow, timm, Ultralytics |
| Wheel regression | `tests/Test_Repo_Regression.py` | Main suite (builds a wheel in a temp dir) | None |

Coverage includes unit tests for all core modules, edge-case validation, integration workflows, and regression tests. Current inventory: **941 test cases** — 929 in the framework-free main suite (`tests/`) plus 12 in the extracted heavy lane (`HeavyTests/Test_PyTorchHeavy.py`, `Test_TensorFlowHeavy.py`, `Test_VisionStacksHeavy.py`) that runs when the full framework stack is installed.

---

## 🤝 Contributing

Contributions are welcome! See [CONTRIBUTING.md](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/CONTRIBUTING.md) for the full guidelines (development setup, testing, linting ratchet, PR checklist, the mypy typing checks).

Quick summary: fork → `git checkout -b feature/amazing-feature` → commit → push → open a PR. Install the local hooks with `pip install pre-commit && pre-commit install` to run the same gates as CI before every push.

---

## ⚖️ Citation & License

This project is licensed under the **MIT License** — see [LICENSE](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/LICENSE).

If you use this package in your research, please cite it. **Every release mints its own dynamic Zenodo DOI**, so the citation templates below are deliberately general: replace the `<MONTH>`, `<YEAR>`, `<VERSION>`, and `<RECORD>` placeholder fields with the values of **the release you actually used** (find them on the [Zenodo record](https://doi.org/10.5281/zenodo.19860289), the [GitHub Releases page](https://github.com/HossamBalaha/HMB-Helpers-Package/releases), or in `CITATION.cff`, which GitHub renders natively on the repo sidebar).

```bibtex
@software{balaha_hmb_helpers_<YEAR>,
    author = {Hossam Magdy Balaha},
    title = {{HMB-Helpers-Package}: HMB Helpers Package},
    month = <MONTH>,
    year = <YEAR>,
    publisher = {Zenodo},
    version = {v<VERSION>},
    doi = {10.5281/zenodo.<RECORD>},
    url = {https://doi.org/10.5281/zenodo.<RECORD>},
}
```

> **Note:** the DOI is dynamic — each release receives a fresh Zenodo DOI, so a hardcoded example goes stale the moment the next version ships. Filling in the month, year, version, and DOI of the release you used keeps your citation reproducible and correct. The documentation landing page also provides copy-ready templates in BibTeX, APA, IEEE, and MLA formats.

### Attribution requirement

If you use this package in your work, please (1) include a copy of the LICENSE with any distribution and (2) credit the author in documentation or publications.

The full legal and provenance surface of the project:

| Document | Purpose |
|---|---|
| [LICENSE](LICENSE) / [COPYRIGHT](COPYRIGHT) | The MIT grant and the copyright statement |
| [NOTICE](NOTICE) / [ATTRIBUTION.md](ATTRIBUTION.md) | Third-party dependency notices and author attribution |
| [IP_NOTICE.md](IP_NOTICE.md) | Ownership, license scope, trademark, and derivative-work terms |
| [DISCLAIMER.md](DISCLAIMER.md) | Liability limits, data-privacy and analytics disclosure |
| [KNOWN-ISSUES.md](KNOWN-ISSUES.md) | Deliberate design decisions and platform limits |
| [FEATURE-MATRIX.md](FEATURE-MATRIX.md) | The code-first inventory: every module mapped to files, tests, and docs |

---

## 📞 Support & Contact

For questions, bug reports, or contributions:

- **Hossam Magdy Balaha** — <h3ossam@gmail.com>
- Or open an issue on [GitHub](https://github.com/HossamBalaha/HMB-Helpers-Package/issues)

---

Happy coding! 🚀
