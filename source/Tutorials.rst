Tutorials
=========

Learning tracks
---------------

.. list-table::
   :header-rows: 1
   :widths: 26 40 34

   * - Track
     - Tutorials
     - Install extra
   * - Imaging foundations
     - 1 (preprocessing, statistics, similarity)
     - none
   * - Model evaluation
     - 2-3 (segmentation scoring, statistical analysis)
     - ``[scientific]`` for the advanced tests
   * - Deep-learning workflows
     - 4 (end-to-end PyTorch classifier)
     - ``[pytorch]``
   * - Text and documents
     - 5 (text mining and PDF utilities)
     - ``[nlp]`` / ``[pdf]``

.. mermaid::

   flowchart LR
     S["SeedEverything(42)"] --> T1["Tutorial 1<br/>image basics"]
     T1 --> T2["Tutorial 2<br/>segmentation scoring"]
     T2 --> T3["Tutorial 3<br/>statistical analysis"]
     T3 --> T4["Tutorial 4<br/>PyTorch classifier"]
     T4 --> T5["Tutorial 5<br/>text & PDF utilities"]

Learn the HMB Helpers Package by building something. Each tutorial is
self-contained, runnable as-is on the core install (only the training
tutorial needs an optional framework extra), and ends with a working
pipeline you can keep extending.

.. tip::
   Run the seed helper first in every project — every tutorial below starts
   with it, and it makes numpy/random/torch/tensorflow draws reproducible:

   .. code-block:: python

      from HMB.Initializations import SeedEverything

      SeedEverything(seed=42)

Tutorial 1: Image preprocessing, statistics, and similarity
-----------------------------------------------------------

*Goal:* take a raw scan, normalize it, compute pixel statistics, and score
how close two processing variants are.

Every imaging helper accepts plain numpy arrays or PIL images, so the
tutorial works on any input you already have:

.. code-block:: python

   import numpy as np
   from PIL import Image

   from HMB.ImagesHelper import ComputeImageStatistics, ResizeKeepAspectRatio
   from HMB.ImagesComparisonMetrics import StructuralSimilarity, PeakSignalToNoiseRatio

   # Load any image with PIL (or pass a numpy array directly).
   img = Image.open("slide.png").convert("RGB")
   arr = np.asarray(img)

   # Min/max/mean/std/median over all pixels, plus per-channel summaries.
   stats = ComputeImageStatistics(arr)
   print(f"mean={stats['mean']:.1f}  std={stats['std']:.1f}")

   # Fit inside 256x256 without distorting the aspect ratio.
   thumb = ResizeKeepAspectRatio(img, (256, 256))

   # Compare a processed variant against the original.
   variant = np.asarray(ResizeKeepAspectRatio(img, (256, 256)))
   original = np.asarray(ResizeKeepAspectRatio(img, (256, 256)))
   ssim = StructuralSimilarity(original, variant)
   psnr = PeakSignalToNoiseRatio(original, variant)
   print(f"SSIM: {float(ssim):.4f}   PSNR: {float(psnr):.2f} dB")

**What you learned:** the imaging modules speak numpy/PIL natively; statistics,
resizing, and full-reference quality metrics (SSIM, PSNR, mutual information,
UQI) are single calls.

Tutorial 2: Score a segmentation model
---------------------------------------

*Goal:* evaluate predicted masks against ground truth with the standard
overlap metrics, and turn a confusion matrix into full classification metrics.

.. code-block:: python

   import numpy as np

   from HMB.ImageSegmentationMetrics import ComputeIoU, ComputeDice
   from HMB.PerformanceMetrics import CalculatePerformanceMetrics

   # Two binary masks: ground truth and prediction (numpy arrays or torch tensors).
   gt = np.zeros((256, 256), dtype=np.uint8)
   gt[40:200, 40:200] = 1
   pred = np.zeros((256, 256), dtype=np.uint8)
   pred[60:220, 60:220] = 1

   # Overlap metrics — lists of masks are accepted for batch scoring.
   iou = ComputeIoU([pred], [gt])
   dice = ComputeDice([pred], [gt])
   print(f"IoU: {float(iou):.4f}   Dice: {float(dice):.4f}")

   # Classification metrics from a confusion matrix.
   cm = np.array([[50, 10], [5, 35]])  # [[TN, FP], [FN, TP]]
   perf = CalculatePerformanceMetrics(cm)
   print(f"F1: {perf['Macro F1']:.3f}   MCC: {perf['Macro MCC']:.3f}")

**What you learned:** segmentation quality (IoU, Dice) and classification
quality (precision/recall/F1/MCC, per-class and weighted) each live in one
call — no hand-rolled formulas.

Tutorial 3: Statistical analysis of an experiment
-------------------------------------------------

*Goal:* decide whether two model variants differ, the rigorous way —
normality first, then the right test, then the effect size.

.. code-block:: python

   import numpy as np

   from HMB.StatisticalAnalysisHelper import (
     NormalityTests,
     MannWhitneyUTest,
     KruskalWallisTest,
   )

   # Accuracy of two variants over 10 random seeds each.
   rng = np.random.default_rng(42)
   variantA = rng.normal(0.82, 0.02, 10)
   variantB = rng.normal(0.86, 0.02, 10)

   # 1. Check normality before choosing a test.
   normality = NormalityTests(variantA)
   print("All normal?", normality["allNormal"])

   # 2. Non-parametric pairwise comparison (no normality needed).
   mw = MannWhitneyUTest(variantA, variantB)
   print(f"U={mw['statistic']:.1f}   p={mw['pValue']:.4f}")

   # 3. Compare three or more variants at once.
   variantC = rng.normal(0.84, 0.02, 10)
   kw = KruskalWallisTest(variantA, variantB, variantC)
   print(f"H={kw['statistic']:.2f}   p={kw['pValue']:.2e}")

**What you learned:** the statistics module follows the same dict-returning
convention as the rest of the package — statistic, p-value, and parameters
come back as one result object.

Tutorial 4: Train a PyTorch classifier end to end
-------------------------------------------------

*Goal:* one call that trains, validates, checkpoints the best model, and
reports metrics — the scaffolding every project rewrites.

This tutorial needs the PyTorch extra:

.. code-block:: bash

   pip install "hmb-helpers[pytorch]"

.. code-block:: python

   import torch

   from HMB.Initializations import SeedEverything
   from HMB.PyTorchTrainingPipeline import TrainEvaluateClassificationModel

   SeedEverything(seed=42)

   # A model, a loss, a device, loaders, and an optimizer — the pipeline
   # handles epochs, checkpointing of the best model, and metric tracking.
   model = MyModel()            # any torch.nn.Module
   device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
   criterion = torch.nn.CrossEntropyLoss()
   optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)

   history = TrainEvaluateClassificationModel(
     model=model,
     criterion=criterion,
     device=device,
     bestModelStoragePath="best.pt",
     noOfClasses=2,
     numEpochs=25,
     optimizer=optimizer,
     trainLoader=trainLoader,
     valLoader=valLoader,
   )

**What you learned:** training pipelines, schedulers with warmup, gradient
accumulation, ONNX export, and test-time augmentation are all part of the
deep-learning scaffolding layer.

Tutorial 5: Text and PDF utilities
-----------------------------------

*Goal:* clean free text, then pull the same content back out of a PDF —
the ingest step of any document pipeline.

.. code-block:: python

   from HMB.TextHelper import CleanText
   from HMB.PDFHelper import ReadPDFPage

   # Normalize messy text: whitespace, casing, unicode quirks.
   clean = CleanText("  Report   2026:  Q1   summary ")
   print(clean)

   # Read one page of a PDF as text.
   page = ReadPDFPage("report.pdf", pageNum=0)
   print(page[:200])

**What you learned:** text, PDF, and (with the extra) Arabic-normalization
helpers follow the same one-call convention — the PDF module covers reading,
creation, compression, stamping, redaction, and rasterization.

Where to go next
----------------

- :doc:`GettingStarted` — the five-minute core tour.
- :doc:`HowTos` — short answers to specific questions.
- :doc:`APIIndex` — every public callable, grouped by module.
- :doc:`EXAMPLES_GUIDE` — runnable end-to-end scripts from the repository.
