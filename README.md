<div align="center">

<img src="source/_static/Logo.png" alt="HMB Helpers Package logo" width="180"/>

# 🧰 HMB Helpers Package

**A comprehensive suite of 49 helper modules for image processing, deep learning, text/PDF utilities, and scientific computing — in PyTorch, TensorFlow, and beyond.**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyPI](https://img.shields.io/pypi/v/hmb-helpers?label=PyPI)](https://pypi.org/project/hmb-helpers/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/LICENSE)
[![Tests](https://img.shields.io/badge/tests-860%2B%20passing-brightgreen.svg)](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/tests/)
[![CI](https://github.com/HossamBalaha/HMB-Helpers-Package/actions/workflows/ci.yml/badge.svg)](https://github.com/HossamBalaha/HMB-Helpers-Package/actions/workflows/ci.yml)
[![Docs](https://readthedocs.org/projects/hmb-helpers-package/badge/?version=latest)](https://hmb-helpers-package.readthedocs.io/en/latest/)
[![Pages](https://img.shields.io/badge/site-GitHub%20Pages-blue.svg)](https://hossambalaha.github.io/HMB-Helpers-Package/)
[![Modules](https://img.shields.io/badge/modules-49-orange.svg)](https://github.com/HossamBalaha/HMB-Helpers-Package/tree/main/HMB)
[![Examples](https://img.shields.io/badge/examples-ready-brightgreen.svg)](https://github.com/HossamBalaha/HMB-Helpers-Package/tree/main/HMB/Examples)
[![Contributions](https://img.shields.io/badge/contributions-welcome-brightgreen.svg)](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/CONTRIBUTING.md)
[![Release](https://img.shields.io/badge/release-v0.7.0-blue.svg)](https://github.com/HossamBalaha/HMB-Helpers-Package/releases)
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
| 🧮 **49 modules** | Imaging, segmentation, deep learning, text/PDF, scientific computing |
| 🧪 **919 tests** | Main suite (889) + extracted heavy lane (30), all green |
| 📏 **96k+ lines** | Single-sourced versioning, typed `Utils` pilot, lint ratchet |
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

All 49 modules, grouped by domain. Each name links to its API documentation page.

<details open>
<summary><b>🖼 Imaging</b></summary>

| Module | Description | Docs |
|---|---|---|
| `ImagesHelper` | Loading, saving, resizing, cropping, quality metrics, manipulation | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/ImagesHelper.html) |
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
| `StatisticalAnalysisHelper` | Statistics, tests, descriptive tables | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/StatisticalAnalysisHelper.html) |
| `SpatialAnalysisHelper` | Spatial graphs, Moran's I, risk foci, diffusion | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/SpatialAnalysisHelper.html) |
| `PerformanceMetrics` | Classification/regression/calibration metrics | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/PerformanceMetrics.html) |
| `MachineLearningHelper` | Splits, leakage checks, CV, selection | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/MachineLearningHelper.html) |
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
| `Utils` | Safe I/O, hashing, retry, timing, YAML, verbosity, content cache | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/Utils.html) |
| `LaTeXHelper` | Publication-ready LaTeX tables and macro files | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/LaTeXHelper.html) |
| `InferenceServerHelper` | FastAPI inference apps, image validation, ONNX export | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/InferenceServerHelper.html) |
| `StreamlitHelper` | Streamlit figure export widgets | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/StreamlitHelper.html) |
| `StringsHelper` | String manipulation, distances, brackets | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/StringsHelper.html) |
| `Initializations` | Environment/seeding configuration | [📖](https://hmb-helpers-package.readthedocs.io/en/latest/Initializations.html) |

</details>

---

## 🛠 Utility Highlights

Beyond the module-specific helpers, `HMB.Utils` ships general-purpose utilities used throughout the package — and available to your projects:

| Group | Functions |
| --- | --- |
| Safe file I/O | `AtomicWriteText`, `AtomicWriteJson`, `AtomicWriteYaml`, `WriteYamlFile`, `SaveImageSafe`, `EnsureDirectory`, `ListFiles`, `ReadFileWithFallbackEncodings`, `FindDuplicates` |
| Hashing & identifiers | `GetFileHash`, `GetDirectorySize`, `GenerateRandomString`, `GetUUID`, `GetTimestamp`, `GetUniquePath`, `SanitizeFileName` |
| Numeric helpers | `SafeDivide`, `IsClose`, `RoundToSignificantFigures`, `MovingAverage`, `Clamp`, `Rescale`, `NormalizeList` |
| Text & data | `Slugify`, `TruncateText`, `FormatBytes`, `ParseSizeString`, `DeepMergeDicts`, `ConvertToCamelCase`, `Flatten` |
| Control flow | `RetryCall`, `Retry`, `TimeIt`, `SafeCall`, `IsIterable`, `ChunkIterable`, `TimerContext`, `fprint` |
| Verbosity | `SetVerbosity` (0 = silent, 1 = default, 2 = debug), `GetVerbosity` |

Domain additions in v0.6.0 include: statistical tests (chi-square, ANOVA with Welch fallback, normality battery, bootstrap CIs, Fisher exact, effect sizes), metric layers (Cohen's kappa, balanced accuracy, calibration trio, top-k, detection-at-IoU, ROC arrays), image quality (sharpness/blur, dominant colors, adaptive thresholding, letterbox padding, auto-crop), comparison (ORB keypoints, color histograms, FSIM), boundary/instance segmentation metrics, ML hygiene (stratified split, leakage detection, cross-validation, feature selection), text analytics (keywords, summarization, similarity, entity extraction), and write paths for audio, video, PDF (text/watermark), and explainability (SHAP summary, permutation importance). The v0.6.0 completion round closed the remaining gaps: classic metaheuristics (Grey Wolf, Whale Optimization, Harris Hawks), PyTorch deployment utilities (ONNX export, warmup scheduler, gradient accumulation, test-time augmentation), DICOM series reading, multiple-comparison corrections (Bonferroni/Holm/BH), temperature scaling, Youden's J, HaarPSI, panoptic quality, PDF redaction and page rasterization, and one-call archive extraction.

---

## 📚 Documentation

Everything lives on **Read the Docs**: <https://hmb-helpers-package.readthedocs.io/en/latest/>

| Part | Link |
|---|---|
| 🚀 Getting started | [GettingStarted](https://hmb-helpers-package.readthedocs.io/en/latest/GettingStarted.html) |
| 🔍 API index (per module) | [APIIndex](https://hmb-helpers-package.readthedocs.io/en/latest/APIIndex.html) |
| 🗂 Symbols glossary (848 names) | [SymbolsGlossary](https://hmb-helpers-package.readthedocs.io/en/latest/SymbolsGlossary.html) |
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

Coverage includes unit tests for all core modules, edge-case validation, integration workflows, and regression tests. Current status: **893 tests passing** in the main suite plus the 30-test extracted heavy lane (`Test_Framework_Improvements.py`, `Test_Migration_Heavy.py`) and 102 heavy tests across the framework-specific files when the frameworks are installed.

---

## 🤝 Contributing

Contributions are welcome! See [CONTRIBUTING.md](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/CONTRIBUTING.md) for the full guidelines (development setup, testing, linting ratchet, PR checklist, the `HMB/Utils.py` mypy typing pilot).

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

---

## 📞 Support & Contact

For questions, bug reports, or contributions:

- **Hossam Magdy Balaha** — <h3ossam@gmail.com>
- Or open an issue on [GitHub](https://github.com/HossamBalaha/HMB-Helpers-Package/issues)

---

Happy coding! 🚀
