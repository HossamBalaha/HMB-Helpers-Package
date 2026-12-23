<!--
ARCHITECTURE.md for HMB-Helpers-Package
This file documents the repository layout, the module map, the dependency philosophy, the versioning architecture, the
documentation pipeline, the testing layout, and the packaging flow of the HMB Helpers Package.
-->

# Architecture Overview — HMB Helpers Package

This document describes how the repository is organized, how the 55 modules are grouped, how dependencies are
managed, and how versioning, documentation, testing, and packaging fit together.

---

## Repository Layout

```
HMB-Helpers-Package/
├── HMB/                        The importable Python package (55 modules).
│   ├── Examples/               Runnable example scripts + platform wrappers (BAT Files, SH Files).
│   ├── __init__.py             Package initializer; imports the version from HMB/version.py.
│   ├── version.py              Single source of truth for the package version.
│   ├── py.typed                PEP 561 marker (the package ships inline type hints).
│   └── <Module>.py             Helper modules (AgentsHelper.py, ImagesHelper.py, ...).
├── source/                     Sphinx documentation sources (conf.py, index.rst, one .rst per module).
├── tests/                      Unit and smoke tests (runner: run_tests.py; headless plots via conftest.py).
├── setup.py                    Packaging metadata: core deps, extras, classifiers.
├── pyproject.toml              PEP 517/518 build-system declaration (metadata stays in setup.py).
├── MANIFEST.in                 Extra files included in source distributions.
├── requirements.txt            Pinned development environment (CPU-agnostic torch pins).
├── requirements-cuda.txt       Pinned development environment for CUDA 12.8 torch wheels.
├── docs-requirements.txt        Documentation build dependencies (Read the Docs).
├── pytest.ini                  Pytest configuration (test paths, markers, warning filters).
├── .flake8 / mypy.ini          Lint and type-check configurations tuned to the house style.
├── .coveragerc                 Coverage measurement configuration for pytest-cov.
├── Makefile / make.bat         Sphinx build entrypoints (run from the repository root).
├── .github/workflows/          Continuous integration (core tests, build, and twine checks).
├── .readthedocs.yaml           Read the Docs build configuration.
├── README.md / CHANGELOG.md / CONTRIBUTING.md / ARCHITECTURE.md / SECURITY.md / ATTRIBUTION.md / DISCLAIMER.md
├── KNOWN-ISSUES.md / IP_NOTICE.md / FEATURE-MATRIX.md   Known limits, IP notice, and the code-first feature inventory
├── LICENSE / COPYRIGHT / NOTICE / CITATION.cff
└── build/ dist/ *.egg-info/    Build outputs (generated, not versioned; excluded from releases).
```

## Module Map

The `HMB` package groups its 55 modules by domain:

| Domain                               | Modules                                                                                                                                                                                                                   |
|--------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Core utilities**                   | `LoggingHelper`, `FileSystemHelper`, `NumericHelper`, `CollectionsHelper`, `TimingHelper`, `Initializations`, `SerializationHelper`, `GPUHelper`, `CompressionsHelper`, `ResourceMonitorHelper`, `MetaheuristicsHelper`, `VotingHelper`                                                    |
| **Image processing**                 | `ImagesHelper`, `ImagesNormalization`, `ImagesComparisonMetrics`, `ImageSegmentationMetrics`, `ImagesToEmbeddings`, `DataAugmentationHelper`, `HandCraftedFeatures`, `AttentionMapsHelper`                                |
| **Medical imaging & spatial**        | `WSIHelper` (whole slide images, H&E stain processing), `SpatialAnalysisHelper` (tile graphs, Moran's I, risk foci)                                                                                                       |
| **Deep learning — PyTorch**          | `PyTorchHelper`, `PyTorchTrainingPipeline`, `PyTorchClassificationModelsZoo`, `PyTorchUNetModelsZoo`, `PyTorchTabularModelsZoo`, `PyTorchClassificationLosses`, `PyTorchSegmentationLosses`, `PyTorchModelMemoryProfiler` |
| **Deep learning — TensorFlow/Keras** | `TFHelper`, `TFUNetHelper`, `TFAttentionBlocks`, `TFSegmentationLosses`, `TFSequenceModelsZoo`                                                                                                                            |
| **Detection & export**               | `YOLOHelper` (training, inference, ONNX/OpenVINO/TensorRT export)                                                                                                                                                         |
| **Classical ML & statistics**        | `MachineLearningHelper`, `StatisticalAnalysisHelper`, `PerformanceMetrics`, `PlotsHelper`, `DatasetsHelper`, `LaTeXHelper`                                                                                                |
| **NLP, text & vectors**              | `TextHelper`, `ArabicTextHelper`, `StringsHelper`, `TextGenerationMetrics`, `EmbeddingsToTextHelper`, `VectorsHelper`                                                                                                     |
| **Audio, video, PDF & documents**    | `AudioHelper`, `VideosHelper`, `PDFHelper`                                                                                                                                                                                |
| **Agents, XAI & serving**            | `AgentsHelper`, `ExplainabilityHelper`, `InferenceServerHelper`, `StreamlitHelper`                                                                                                                                        |

The dependency philosophy in one picture:

```mermaid
flowchart TB
    U["Your scripts and notebooks"] --> H["HMB Helpers Package - 55 modules"]
    H --> C["Core utilities<br/>Logging - FileSystem - Numeric<br/>Collections - Timing - Serialization<br/>Initializations - GPU"]
    H --> I["Imaging and vision<br/>Images - metrics - WSI<br/>augmentation - hand-crafted features"]
    H --> D["Deep learning extras<br/>PyTorch and TensorFlow helpers<br/>model zoos - losses - pipelines"]
    H --> T["Text, PDF, audio, video<br/>TextHelper - Arabic - PDF<br/>Audio - Videos"]
    H --> S["Analysis and serving<br/>Statistics - metrics - ML<br/>XAI - LaTeX - FastAPI serving"]
    C -.-> R1["Core install only<br/>numpy - pillow - pandas<br/>matplotlib - scikit-learn"]
    D -.-> R2["Optional extras<br/>torch - tensorflow - timm<br/>transformers - lightgbm"]
```

Modules are deliberately independent: each one focuses on a cohesive set of responsibilities and imports its own
dependencies lazily where possible, so heavy optional frameworks (PyTorch, TensorFlow) are only required when the
corresponding helpers are used.

## Dependency Philosophy

- **Minimal core:** `setup.py` installs only seven core dependencies by default (`numpy`, `pillow`, `pyyaml`,
  `pandas`, `matplotlib`, `tqdm`, `scikit-learn`), keeping a bare `pip install hmb-helpers` lightweight.
- **Optional extras:** feature groups (`cv`, `pytorch`, `tensorflow`, `nlp`, `pdf`, `audio`, `medical`, `ml`,
  `plotting`, `utils`, `scientific`, `dev`, `docs`) let users install only what they need.
- **The `all` extra intentionally excludes PyTorch/TensorFlow/Keras** so users can pick the platform-specific (CPU/CUDA)
  wheels from the framework vendor. This avoids multi-gigabyte installs and incompatible wheel mixes.
- **Version bounds:** dependencies declare minimums in `setup.py`; the development environment is pinned exactly in
  `requirements.txt` (which also points at the CUDA 12.8 torch wheel index).

## Versioning Architecture

- `HMB/version.py` is the **single source of truth** for the package version string.
- `HMB/__init__.py` and `HMB/Examples/__init__.py` import `__version__` from it, so importing the package exposes one
  consistent version.
- `source/conf.py` (Sphinx) parses `HMB/version.py` at build time, keeping the documentation version in sync with
  the code (a hardcoded fallback only applies if the file is missing).
- `setup.py` declares the distribution version for PyPI; releases follow [Semantic Versioning](https://semver.org/).
- Every release records its changes in `CHANGELOG.md` (Keep a Changelog format).

## Documentation Pipeline

- Sphinx sources live in `source/` (one `.rst` per module plus `index.rst`, `Installation.rst`, `GettingStarted.rst`,
  `FAQ.rst`, `EXAMPLES_GUIDE.md`, and the per-workflow guides under `source/guides/`).
- Build locally from the repository root: `make docs` (POSIX) or `make.bat docs` (Windows); output lands in
  `build/html/`.
- Read the Docs builds the hosted documentation via `.readthedocs.yaml` (Python 3.10, installs the package plus
  `docs-requirements.txt`).

## Testing Layout

- `tests/` contains per-module unittest suites (`Test_<Module>.py`) plus smoke tests and a bundled portable runner:
  `python tests/run_tests.py` (writes `tests/TestResults.txt`). pytest is also supported (`pytest -q`).
- Tests are designed to run without GPU by default; heavy optional dependencies are exercised only when installed.

## Packaging Flow

1. `setup.py` + `MANIFEST.in` define the distribution: the `HMB` package (including examples as package data),
   README, LICENSE, CHANGELOG, CONTRIBUTING, and the root governance documents.
2. `HMB/py.typed` marks the package as typed (PEP 561) so downstream type checkers consume the inline hints.
3. `zip_safe = False`, and wheels/sdists are produced with the standard `python -m build` / `setup.py` tooling.
4. Clean source archives for review or distribution outside PyPI can be produced with `git archive` or the
   GitHub repository ZIP download, excluding `build/`, `dist/`, egg-info, caches, and IDE folders.

## Examples & Platform Wrappers

- `HMB/Examples/` holds runnable, self-contained example scripts demonstrating complete workflows (tabular CSV
  pipelines, UNet segmentation, timm fine-tuning, embeddings extraction, explainability, efficiency profiling).
- `BAT Files/` and `SH Files/` wrap the examples for Windows and POSIX execution respectively; `HMB/Examples/README.md`
  documents each script, its CLI flags, and run commands.

## Current Inventory

- Modules under `HMB/`: **55** (plus `Examples` demo subpackage).
- Public and private functions defined in package code: **1653**.
- Classes defined in package code: **246**.
- Fully documented public API: every public function and class carries a docstring
  (0 undocumented public symbols).
- Typing pilot: the core utility modules are fully annotated and mypy-clean.
- Test suite: 675+ tests in `tests/` (framework-gated tests skip cleanly when the
  deep-learning stack is absent).
- Lint ratchet: `.lint-warning-budget` at 133 non-undefined pyflakes findings and
  falling.