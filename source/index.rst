.. image:: _static/Logo.jpg
   :alt: HMB Logo
   :align: center
   :width: 200px

.. |build| image:: https://img.shields.io/github/last-commit/HossamBalaha/HMB-Helpers-Package.png
   :alt: Last Commit
   :target: https://github.com/HossamBalaha/HMB-Helpers-Package/commits/main
.. |license| image:: https://img.shields.io/badge/license-MIT-green.png
   :alt: MIT License
   :target: https://opensource.org/licenses/MIT
.. |python| image:: https://img.shields.io/pypi/pyversions/hmb-helpers.png
   :alt: Python versions
   :target: https://pypi.org/project/hmb-helpers/
.. |pypi| image:: https://img.shields.io/pypi/v/hmb-helpers.png
   :alt: PyPI
   :target: https://pypi.org/project/hmb-helpers/
.. |rtd| image:: https://readthedocs.org/projects/hmb-helpers-package/badge/?version=latest
   :alt: Read the Docs
   :target: https://hmb-helpers-package.readthedocs.io/en/latest/
.. |doi| image:: https://zenodo.org/badge/DOI/10.5281/zenodo.19860289.svg
   :alt: DOI
   :target: https://doi.org/10.5281/zenodo.19860289

|build| |license| |python| |pypi| |rtd| |doi|

HMB Helpers Package
===================

**44 helper modules — 96,000+ lines — one import away.**

Welcome to the documentation of the HMB Helpers Package, a comprehensive,
research-tested suite of helper modules for imaging, deep learning, and
text/PDF workflows. It bundles the day-to-day utilities a research or
production pipeline keeps rewriting — image preprocessing and comparison,
segmentation metrics, whole-slide-image tiling, PyTorch and TensorFlow
training scaffolding, hand-crafted feature extraction, statistical analysis,
PDF handling, and text normalization — behind one consistent, fully
documented API with **845 passing tests** (main suite + heavy lane).

.. note::
   The documentation covers all modules and utilities included in the HMB package.

.. warning::
   This package is under active development. APIs, example scripts and behaviors
   may change between releases. Example scripts included in the repository are
   provided for demonstration purposes and may require additional datasets,
   environment configuration, or optional dependencies to run successfully.
   Use them as reference; exercise caution before running any example in
   production environments.

Get started in seconds
-----------------------

.. tab-set::

   .. tab-item:: Install

      .. code-block:: bash

         pip install hmb-helpers

      The minimal install ships the core utilities (images, metrics, text,
      PDF, statistics). Deep-learning frameworks are opt-in extras so you
      control which framework build lands on your machine — see
      :doc:`Installation`.

   .. tab-item:: Your first five minutes

      .. code-block:: python

         from HMB.Initializations import SeedEverything

         SeedEverything(seed=42)  # reproducible across numpy/torch/tf/random.

      Then follow :doc:`GettingStarted` for a tour using only the core
      dependencies.

   .. tab-item:: Jump to an API

      Open the grouped :doc:`APIIndex` or search with the box in the
      sidebar — every public callable of all 44 modules is documented.

Why HMB
-------

One consistent API over 44 modules means one mental model: parameters are
keyword-first and validated, every module degrades gracefully when optional
dependencies are missing, and heavy frameworks never leak into the core
install.

.. grid:: 1 2 3 3
   :gutter: 2

   .. grid-item-card:: 🖼️ Imaging pipelines
      :link: ImagesHelper.html
      :class-title: hmb-card-title

      Preprocessing, normalization, augmentation, comparison metrics
      (SSIM, PSNR, MSE), segmentation metrics (IoU, Dice), tiling for
      whole-slide images, and hand-crafted feature extraction — over
      400 functions covering radiomics-style workflows.

      .. card-footer::

         :doc:`ImagesHelper <ImagesHelper>` ·
         :doc:`WSI <WSIHelper>` ·
         :doc:`Metrics <ImageSegmentationMetrics>`

   .. grid-item-card:: 🔥 Deep learning scaffolding
      :link: PyTorchHelper.html
      :class-title: hmb-card-title

      PyTorch and TensorFlow training scaffolds: schedulers with warmup,
      gradient accumulation, TTA, ONNX export, timm model creation,
      attention blocks, losses for classification and segmentation, and
      complete training pipelines.

      .. card-footer::

         :doc:`PyTorch <PyTorchHelper>` ·
         :doc:`TensorFlow <TFHelper>` ·
         :doc:`Losses <PyTorchSegmentationLosses>`

   .. grid-item-card:: 📊 Metrics & analysis
      :link: StatisticalAnalysisHelper.html
      :class-title: hmb-card-title

      Statistical tests, performance metrics (F1, MCC, AUC), learning-curve
      analysis, effect sizes, multiple-comparison corrections, metaheuristic
      optimizers, and explainability (SHAP-driven) helpers.

      .. card-footer::

         :doc:`Statistics <StatisticalAnalysisHelper>` ·
         :doc:`Performance <PerformanceMetrics>` ·
         :doc:`XAI <ExplainabilityHelper>`

   .. grid-item-card:: 📝 Text, PDF & audio
      :link: TextHelper.html
      :class-title: hmb-card-title

      Text cleaning and normalization (English and Arabic), PDF reading and
      creation, audio conversion and feature extraction, video utilities,
      compression helpers, and citation/text-generation metrics.

      .. card-footer::

         :doc:`Text <TextHelper>` ·
         :doc:`PDF <PDFHelper>` ·
         :doc:`Audio <AudioHelper>`

   .. grid-item-card:: 🧪 Research-grade quality
      :link: Changelog.html
      :class-title: hmb-card-title

      815 tests in the main suite plus a 30-test heavy lane, 96k+ lines,
      zero undefined names under pyflakes, branch-coverage ratchet, and a
      citable Zenodo DOI for every release.

      .. card-footer::

         :doc:`Changelog <Changelog>` ·
         `Releases <https://github.com/HossamBalaha/HMB-Helpers-Package/releases>`_

   .. grid-item-card:: 🧭 Workflow utilities
      :link: DatasetsHelper.html
      :class-title: hmb-card-title

      Dataset balancing and splitting, agents orchestration, resource
      monitoring, plotting helpers with publication-ready defaults, and
      reproducibility utilities used by every other module.

      .. card-footer::

         :doc:`Datasets <DatasetsHelper>` ·
         :doc:`Plots <PlotsHelper>` ·
         :doc:`Utils <Utils>`

Five-minute example
-------------------

Everything below runs on the minimal install — no deep-learning frameworks
required:

.. code-block:: python

   import numpy as np
   from PIL import Image

   from HMB.ImagesHelper import ComputeImageStatistics, ResizeKeepAspectRatio
   from HMB.ImageSegmentationMetrics import ComputeDice
   from HMB.Initializations import SeedEverything

   SeedEverything(seed=42)

   # Image statistics: min/max/mean/std/median plus per-channel summaries.
   img = np.asarray(Image.open("slide.png").convert("RGB"))
   stats = ComputeImageStatistics(img)
   print(f"mean={stats['mean']:.1f}, std={stats['std']:.1f}")

   # Fit inside 256x256 without distorting the aspect ratio.
   thumb = ResizeKeepAspectRatio(img, (256, 256))

   # Dice overlap of two binary masks.
   dice = ComputeDice(np.ones((256, 256)), np.ones((256, 256)))
   print(f"Dice={dice:.4f}")

For deep-learning examples (device auto-detection, timm models, training
loops with warmup schedules, ONNX export) see :doc:`GettingStarted` and the
:doc:`Examples` gallery.

Where to go next
-----------------

.. grid:: 1 2 2 2

   .. grid-item-card:: 📦 :doc:`Installation`

      Pip and extras for every stack: core, PyTorch, TensorFlow, NLP, audio,
      and the kitchen-sink ``all`` extra.

   .. grid-item-card:: 🚀 :doc:`GettingStarted`

      A five-minute tour on the minimal install: images, metrics, text, and
      reproducibility.

   .. grid-item-card:: 📚 :doc:`APIIndex`

      Every public callable of all 44 modules, grouped by domain, with one
      documentation page per module.

   .. grid-item-card:: 🧭 :doc:`Architecture`

      How the modules layer: core utilities, imaging, frameworks, and
      optional-dependency design.

.. toctree::
   :maxdepth: 1
   :caption: Getting Started

   Installation
   GettingStarted
   Tutorials
   HowTos
   Examples

.. toctree::
   :maxdepth: 1
   :caption: Reference

   APIIndex
   Architecture
   SymbolsGlossary
   Changelog
   FAQ

.. toctree::
   :maxdepth: 1
   :caption: API Reference

   AgentsHelper
   ArabicTextHelper
   AttentionMapsHelper
   AudioHelper
   CompressionsHelper
   DataAugmentationHelper
   DatasetsHelper
   EmbeddingsToTextHelper
   ExplainabilityHelper
   HandCraftedFeatures
   ImageSegmentationMetrics
   ImagesComparisonMetrics
   ImagesHelper
   ImagesNormalization
   ImagesToEmbeddings
   Initializations
   MachineLearningHelper
   MetaheuristicsHelper
   PDFHelper
   PerformanceMetrics
   PlotsHelper
   PyTorchClassificationLosses
   PyTorchClassificationModelsZoo
   PyTorchHelper
   PyTorchModelMemoryProfiler
   PyTorchSegmentationLosses
   PyTorchTabularModelsZoo
   PyTorchTrainingPipeline
   PyTorchUNetModelsZoo
   ResourceMonitorHelper
   StatisticalAnalysisHelper
   StringsHelper
   TFAttentionBlocks
   TFHelper
   TFSegmentationLosses
   TFUNetHelper
   TextGenerationMetrics
   TextHelper
   Utils
   VectorsHelper
   VideosHelper
   VotingHelper
   WSIHelper
   YOLOHelper

Getting Help
------------
- For questions, open an issue on `GitHub <https://github.com/HossamBalaha/HMB-Helpers-Package/issues>`_
- Email: h3ossam@gmail.com

Contributing
------------
We welcome contributions! See `CONTRIBUTING.md <https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/CONTRIBUTING.md>`_ for guidelines.

FAQ
---
See the :doc:`FAQ <FAQ>` page for common questions and troubleshooting tips.

Useful Links
------------
- `GitHub Repository <https://github.com/HossamBalaha/HMB-Helpers-Package.git>`_
- `API Reference <https://hmb-helpers-package.readthedocs.io/en/latest/modules.html>`_
- `Contact & Support <mailto:h3ossam@gmail.com>`_
- `Zenodo record <https://zenodo.org/records/22961799>`_

License
-------

This project is licensed under the MIT License. See the `LICENSE file <https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/LICENSE>`_ or the official MIT terms at `Open Source Initiative <https://opensource.org/licenses/MIT>`_.
