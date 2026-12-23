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

**55 helper modules — 110,000+ lines — one import away.**

Welcome to the documentation of the HMB Helpers Package, a comprehensive,
research-tested suite of helper modules for imaging, deep learning, and
text/PDF workflows. It bundles the day-to-day utilities a research or
production pipeline keeps rewriting — image preprocessing and comparison,
segmentation metrics, whole-slide-image tiling, PyTorch and TensorFlow
training scaffolding, hand-crafted feature extraction, statistical analysis,
PDF handling, and text normalization — behind one consistent, fully
documented API with **936 test cases** (main suite + heavy lane).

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
      sidebar — every public callable of all 55 modules is documented.

Why HMB
-------

One consistent API over 55 modules means one mental model: parameters are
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

      924 tests in the main suite plus a 12-test heavy lane, 110k+ lines,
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
         :doc:`Timing <TimingHelper>`

The package at a glance
-----------------------

.. list-table:: Key facts of the current release.
   :header-rows: 1
   :widths: 30 70
   :class: wrap

   * - Fact
     - Value
   * - Modules
     - 55 helper modules, grouped into 10 domains (see the map below)
   * - Code base
     - 135,000+ lines, fully documented with type hints (``py.typed``)
   * - Tests
     - 924 tests in the main suite plus a 12-test heavy lane
   * - Frameworks
     - PyTorch, TensorFlow/Keras, scikit-learn — all opt-in extras
   * - Core install
     - ``numpy``, ``pillow``, ``pyyaml``, ``pandas``, ``matplotlib``, ``tqdm``, ``scikit-learn``
   * - License
     - MIT (free for academic, commercial, and personal use)
   * - Citation
     - Versioned Zenodo DOI per release — see the :ref:`Citation` section

.. figure:: _static/ModulesByDomain.png
   :alt: Horizontal bar chart of the 55 HMB modules grouped by domain
   :align: center
   :width: 640px

   The 55 modules of the package grouped by domain.

.. list-table:: The domain map — what lives where, with one flagship callable per domain.
   :header-rows: 1
   :widths: 24 42 34
   :class: wrap

   * - Domain
     - Modules
     - Flagship entry points
   * - 🧱 Core utilities
     - Initializations, GPUHelper, CompressionsHelper, ResourceMonitorHelper, MetaheuristicsHelper, VotingHelper
     - :doc:`SeedEverything <Initializations>`, :doc:`BuildCacheKey <SerializationHelper>`, :doc:`GreyWolfOptimizer <MetaheuristicsHelper>`
   * - 🖼️ Image processing
     - ImagesHelper, ImagesNormalization, ImagesComparisonMetrics, ImageSegmentationMetrics, ImagesToEmbeddings, DataAugmentationHelper, HandCraftedFeatures, AttentionMapsHelper
     - ``ComputeImageStatistics``, :doc:`ComputeDice <ImageSegmentationMetrics>`, :doc:`CalculateGLCMFeaturesOptimized <HandCraftedFeatures>`
   * - 🏥 Medical imaging & spatial
     - WSIHelper, SpatialAnalysisHelper
     - :doc:`ExtractPatchesFromWSI <WSIHelper>`, :doc:`CalculateMoransI <SpatialAnalysisHelper>`
   * - 🔥 PyTorch stack
     - PyTorchHelper, PyTorchTrainingPipeline, PyTorchClassificationModelsZoo, PyTorchUNetModelsZoo, PyTorchTabularModelsZoo, PyTorchClassificationLosses, PyTorchSegmentationLosses, PyTorchModelMemoryProfiler
     - ``CreateTimmModel``, :doc:`TrainClassBalancedLearner <PyTorchTrainingPipeline>`, ``ExportModelToONNX``
   * - ⚡ TensorFlow stack
     - TFHelper, TFUNetHelper, TFAttentionBlocks, TFSegmentationLosses, TFSequenceModelsZoo
     - :doc:`CreateSequenceModel <TFSequenceModelsZoo>`, ``MCDropoutPredictions``
   * - 🎯 Detection & export
     - YOLOHelper
     - :doc:`TrainMultipleYoloClassifiers <YOLOHelper>`, :doc:`ExportYOLO2ONNX <YOLOHelper>`
   * - 📊 Classical ML & statistics
     - MachineLearningHelper, StatisticalAnalysisHelper, PerformanceMetrics, PlotsHelper, LaTeXHelper, DatasetsHelper
     - :doc:`PrepareHardenedSplits <DatasetsHelper>`, :doc:`PairedTTest <StatisticalAnalysisHelper>`, :doc:`SaveAsLatexTable <LaTeXHelper>`
   * - 📝 NLP, text & vectors
     - TextHelper, ArabicTextHelper, StringsHelper, TextGenerationMetrics, EmbeddingsToTextHelper, VectorsHelper
     - :doc:`CleanText <TextHelper>`, :doc:`TextMetrics.CalculateBLEU <TextGenerationMetrics>`
   * - 🔊 Audio, video, PDF & documents
     - AudioHelper, VideosHelper, PDFHelper
     - :doc:`ComputeSpectrogram <AudioHelper>`, :doc:`ReadFullPDF <PDFHelper>`
   * - 🤖 Agents, XAI & serving
     - AgentsHelper, ExplainabilityHelper, InferenceServerHelper, StreamlitHelper
     - :doc:`ComputeSHAPImportance <ExplainabilityHelper>`, :doc:`BuildInferenceApp <InferenceServerHelper>`

How the layers fit together:

.. mermaid::

   flowchart TB
     U["Your research pipeline"] --> H["HMB Helpers Package — 55 modules"]
     H --> C["Core utilities<br/>Initializations · GPU · Compressions<br/>Resources · Metaheuristics · Voting"]
     H --> I["Imaging and vision<br/>Images · metrics · WSI<br/>augmentation · features"]
     H --> D["Deep learning extras<br/>PyTorch and TensorFlow helpers<br/>model zoos · losses · pipelines"]
     H --> T["Text, PDF, audio, video<br/>TextHelper · Arabic · PDF<br/>Audio · Videos"]
     H --> S["Analysis and serving<br/>Statistics · metrics · ML<br/>XAI · LaTeX · FastAPI serving"]
     C -.-> R1["Core install only<br/>numpy · pillow · pandas<br/>matplotlib · scikit-learn"]
     D -.-> R2["Optional extras<br/>torch · tensorflow · timm<br/>transformers · lightgbm"]

Every arrow into the middle layer is a plain ``from HMB.<Module> import
<Function>`` import — no metaclasses, no registries, no framework lock-in.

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
:doc:`EXAMPLES_GUIDE <EXAMPLES_GUIDE>` gallery.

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

      Every public callable of all 55 modules, grouped by domain, with one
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
   EXAMPLES_GUIDE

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
   :caption: Example Guides

   guides/Apply_Multi_Channel_Feature_Extractor_On_Dataset
   guides/Arabic_Corpus
   guides/Audio_Event_Tagging_Workflow
   guides/Audio_VAD_Segmentation
   guides/Bilingual_Corpus_Report_Workflow
   guides/Causal_IPW_Effects
   guides/Document_Digest_Workflow
   guides/Ensemble_Voting_Strategies
   guides/Explain_TF_Pretrained_Attention_Model_from_DataFrame
   guides/Image_Folder_Triage_Workflow
   guides/Image_Quality_Control
   guides/Image_Similarity
   guides/Inference_Server_Demo
   guides/Latex_Results_Report
   guides/Machine_Learning_Classification_Pipeline
   guides/Metaheuristic_Tuning
   guides/Model_Comparison_Stats
   guides/ModelsInferenceEfficiencyProfiling
   guides/PDF_Forensics
   guides/PhikonV2_Embeddings_Extraction
   guides/Probability_Calibration
   guides/PyTorch_Tabular_CSV_Pipeline
   guides/PyTorch_UNet_Segmentation
   guides/Radiomics_Feature_Study
   guides/Radiomics_Screening_Workflow
   guides/Segmentation_Evaluation
   guides/Spatial_Cluster_Detection
   guides/TF_UNet_EvalPredict
   guides/TF_UNet_Training
   guides/Tabular_Hardened_Splits_Stacking
   guides/Text_Mining
   guides/Timm_FineTune_Classification
   guides/Timm_Statistics_Analysis_Ablations
   guides/Train_TF_Pretrained_Attention_Model_from_DataFrame
   guides/Video_Event_Detection_Workflow
   guides/Video_Frame_Sampling

.. toctree::
   :maxdepth: 1
   :caption: API Reference

   AgentsHelper
   ArabicTextHelper
   AttentionMapsHelper
   AudioHelper
   CollectionsHelper
   CompressionsHelper
   DataAugmentationHelper
   DatasetsHelper
   EmbeddingsToTextHelper
   ExplainabilityHelper
   FileSystemHelper
   HandCraftedFeatures
   ImageSegmentationMetrics
   ImagesComparisonMetrics
   ImagesHelper
   ImagesNormalization
   ImagesToEmbeddings
   Initializations
   InferenceServerHelper
   LaTeXHelper
   LoggingHelper
   MachineLearningHelper
   MetaheuristicsHelper
   NumericHelper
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
   SpatialAnalysisHelper
   StatisticalAnalysisHelper
   StreamlitHelper
   GPUHelper
   SerializationHelper
   StringsHelper
   TFAttentionBlocks
   TFHelper
   TFSequenceModelsZoo
   TFSegmentationLosses
   TFUNetHelper
   TextGenerationMetrics
   TextHelper
   TimingHelper
   VectorsHelper
   VideosHelper
   VotingHelper
   WSIHelper
   YOLOHelper

Citation
--------

.. _Citation:

Every release of the package is archived on Zenodo and mints its **own
dynamic DOI** — cite the release you actually used. The templates below are
deliberately general: replace the ``<MONTH>``, ``<YEAR>``, ``<VERSION>``, and
``<RECORD>`` fields with the values of the release you used. You find them on
the `Zenodo record <https://doi.org/10.5281/zenodo.19860289>`_, on the
`GitHub Releases page
<https://github.com/HossamBalaha/HMB-Helpers-Package/releases>`_, or in the
``CITATION.cff`` file of the repository.

.. button-link:: https://github.com/HossamBalaha/HMB-Helpers-Package/releases
   :color: primary
   :outline:

   Browse releases

.. button-link:: https://doi.org/10.5281/zenodo.19860289
   :color: secondary
   :outline:
   :new-tab:

   Zenodo record

.. button-link:: https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/CITATION.cff
   :color: info
   :outline:

   CITATION.cff

Every code block below carries a copy button (top-right corner).

.. tab-set::
   :class: hmb-cite-tab

   .. tab-item:: BibTeX

      .. code-block:: bibtex

         @software{balaha_hmb_helpers_<YEAR>,
           author    = {Hossam Magdy Balaha},
           title     = {{HMB-Helpers-Package}: HMB Helpers Package},
           publisher = {Zenodo},
           month     = <MONTH>,
           year      = <YEAR>,
           version   = {v<VERSION>},
           doi       = {10.5281/zenodo.<RECORD>},
           url       = {https://doi.org/10.5281/zenodo.<RECORD>},
         }

   .. tab-item:: APA

      .. code-block:: text

         Balaha, H. M. (<YEAR>). HMB-Helpers-Package: HMB Helpers Package
         (Version v<VERSION>) [Computer software]. Zenodo.
         https://doi.org/10.5281/zenodo.<RECORD>

   .. tab-item:: IEEE

      .. code-block:: text

         H. M. Balaha, "HMB-Helpers-Package: HMB Helpers Package, version
         v<VERSION>," Zenodo, <MONTH> <YEAR>. doi: 10.5281/zenodo.<RECORD>.

   .. tab-item:: MLA

      .. code-block:: text

         Balaha, Hossam Magdy. HMB-Helpers-Package: HMB Helpers Package.
         Version v<VERSION>, Zenodo, <MONTH> <YEAR>,
         doi.org/10.5281/zenodo.<RECORD>.

.. note::
   **Why the placeholders?** The DOI is dynamic: every release receives a
   fresh Zenodo DOI, so a hardcoded example goes stale the moment the next
   version ships. Filling in the month, year, version, and DOI of the release
   you used keeps your citation reproducible and correct.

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
- `Zenodo record <https://doi.org/10.5281/zenodo.19860289>`_

License
-------

This project is licensed under the MIT License. See the `LICENSE file <https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/LICENSE>`_ or the official MIT terms at `Open Source Initiative <https://opensource.org/licenses/MIT>`_.
