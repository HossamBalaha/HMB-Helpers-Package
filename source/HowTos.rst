How-Tos
=======

Short, focused answers to specific questions — the recipes you keep coming
back to. Each one is a complete snippet; none needs more than the core
install unless marked otherwise.

Recipe index
-------------

.. list-table::
   :header-rows: 1
   :widths: 34 26 40

   * - Recipe
     - Module(s)
     - Optional extra needed
   * - Reproducible pipeline (seeds + determinism)
     - ``HMB.Initializations``
     - none (frameworks seed themselves when present)
   * - SSIM / PSNR / mutual information
     - ``HMB.ImagesComparisonMetrics``
     - ``[cv]`` for the ORB/FSIM extras
   * - Segmentation evaluation (IoU, Dice)
     - ``HMB.ImageSegmentationMetrics``
     - none
   * - Confusion matrix to full metrics
     - ``HMB.PerformanceMetrics``
     - none
   * - Picking a statistical test
     - ``HMB.StatisticalAnalysisHelper``
     - ``[scientific]``
   * - Safe archive extraction
     - ``HMB.CompressionsHelper``
     - ``[utils]`` (7z support)
   * - Arabic text normalization
     - ``HMB.ArabicTextHelper``
     - ``[nlp]``
   * - PDF page to text
     - ``HMB.PDFHelper``
     - ``[pdf]``
   * - LR scheduler with warmup
     - ``HMB.PyTorchTrainingPipeline``
     - ``[pytorch]``

Which comparison helper fits your problem?
-------------------------------------------

.. mermaid::

   flowchart TD
     Q{"What are you<br/>comparing?"}
     Q -->|"Two images,<br/>perceptual quality"| A["ImagesComparisonMetrics<br/>SSIM / PSNR / FSIM"]
     Q -->|"Two masks or<br/>segmentations"| B["ImageSegmentationMetrics<br/>IoU / Dice / boundary"]
     Q -->|"Model outputs<br/>against ground truth"| C["PerformanceMetrics<br/>precision / recall / kappa"]
     Q -->|"Groups of numbers,<br/>distributions"| D["StatisticalAnalysisHelper<br/>parametric + nonparametric tests"]
     Q -->|"Feature importance"| E["ExplainabilityHelper<br/>SHAP / permutation"]

How do I make my whole pipeline reproducible?
---------------------------------------------

.. code-block:: python

   from HMB.Initializations import SeedEverything

   # Seeds numpy, random, torch, and tensorflow in one call (frameworks are
   # optional — the call seeds whatever is importable) and switches both
   # frameworks into deterministic mode.
   SeedEverything(seed=42, deterministic=True, benchmark=True)

How do I compute SSIM / PSNR between two images?
------------------------------------------------

.. code-block:: python

   import numpy as np

   from HMB.ImagesComparisonMetrics import (
     StructuralSimilarity,
     PeakSignalToNoiseRatio,
     MutualInformation,
   )

   a = np.asarray(...)  # your reference image
   b = np.asarray(...)  # your processed image

   print(StructuralSimilarity(a, b))
   print(PeakSignalToNoiseRatio(a, b))
   print(MutualInformation(a, b))  # no reference needed

How do I evaluate a segmentation model?
---------------------------------------

.. code-block:: python

   from HMB.ImageSegmentationMetrics import ComputeIoU, ComputeDice

   iou = ComputeIoU(predictions, groundTruths)   # lists of masks, batched
   dice = ComputeDice(predictions, groundTruths)

How do I turn a confusion matrix into full metrics?
----------------------------------------------------

.. code-block:: python

   import numpy as np

   from HMB.PerformanceMetrics import CalculatePerformanceMetrics

   cm = np.array([[50, 10], [5, 35]])
   metrics = CalculatePerformanceMetrics(cm)
   # TP/FP/FN/TN plus Macro/Micro/Weighted Precision, Recall, F1,
   # Accuracy, Specificity, BAC, MCC, Youden's J, and Yule's Q.
   print(metrics["Macro F1"])

How do I pick the right statistical test?
-----------------------------------------

Check normality first, then choose parametric or non-parametric:

.. code-block:: python

   from HMB.StatisticalAnalysisHelper import (
     NormalityTests,
     MannWhitneyUTest,
     KruskalWallisTest,
   )

   result = NormalityTests(sample)
   if (result["allNormal"]):
     # parametric path (t-test / ANOVA helpers) ...
     pass
   else:
     print(MannWhitneyUTest(groupA, groupB))       # two groups
     print(KruskalWallisTest(groupA, groupB, groupC))  # three or more

How do I extract an archive — safely?
-------------------------------------

The compression module refuses tar members that would escape the destination
(traversal, absolute paths, devices, and links pointing outside):

.. code-block:: python

   from HMB.CompressionsHelper import CompressionsHelper

   helper = CompressionsHelper()
   helper.ExtractFileUsingTarfile("data.tar.gz", "out/")
   # Or any format (zip/tar/7z/rar/gzip) with one call:
   result = helper.ExtractArchive("data.zip", "out/", removeTopLevel=True)
   print(result["format"], result["fileCount"])

How do I normalize Arabic text?
-------------------------------

Needs the NLP extra: ``pip install "hmb-helpers[nlp]"``.

.. code-block:: python

   from HMB.ArabicTextHelper import ArabicTextHelper

   helper = ArabicTextHelper()
   clean = helper.NormalizeArabic("اَلْعَرَبِيَّةُ مَرْحَبَا")
   noDots = helper.RemoveDiacritics("اَلْعَرَبِيَّةُ")

How do I read a PDF page as text?
---------------------------------

.. code-block:: python

   from HMB.PDFHelper import ReadPDFPage, ExtractPDFTextByRegex

   text = ReadPDFPage("report.pdf", pageNum=0)          # one page
   hits = ExtractPDFTextByRegex("report.pdf", r"\d+\.?\d*%")  # grep a PDF

How do I set up a learning-rate scheduler with warmup?
------------------------------------------------------

Needs the PyTorch extra. The deep-learning layer ships factory helpers for
every scheduler and loss family:

.. code-block:: python

   from HMB.PyTorchHelper import GetScheduler, WarmupScheduler
   from HMB.PyTorchClassificationLosses import GetLossByName

   optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
   scheduler = GetScheduler("cosineannealing", optimizer, T_max=25)
   criterion = GetLossByName("focal", gamma=2.0)
   # WarmupScheduler wraps any scheduler with a linear warmup phase —
   # see the PyTorchHelper API page for the full factory surface.

More recipes
------------

- :doc:`Tutorials` — five runnable, end-to-end walks.
- :doc:`EXAMPLES_GUIDE` — the repository's example scripts, catalogued with companion guides.
- :doc:`APIIndex` — every public callable, grouped by module.
