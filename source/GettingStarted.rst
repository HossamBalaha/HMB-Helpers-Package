Getting Started
===============

A five-minute tour of the HMB Helpers Package using only the core dependencies
(``numpy``, ``pillow``, ``pandas``, ``scikit-learn``). Every snippet below is
runnable as-is; copy them into a script or an interactive session.

Install
-------

.. code-block:: bash

   pip install hmb-helpers

The minimal install is enough for this tour. The deep-learning modules
(PyTorch, TensorFlow, timm) are optional extras described in
:doc:`Installation`.

.. list-table:: What the tour uses — every stop runs on the core install.
   :header-rows: 1
   :widths: 22 30 48

   * - Tour stop
     - Modules
     - What you practice
   * - 1. Image statistics
     - ``ImagesHelper``
     - Loading, descriptive statistics, aspect-ratio-safe resizing
   * - 2. Classifier scoring
     - ``PerformanceMetrics``
     - Confusion-matrix reports, per-class metrics, MCC
   * - 3. Cross-validation
     - ``MachineLearningHelper``
     - Stratified CV, feature importances
   * - 4. Atomic saves
     - ``Utils``
     - Crash-safe writers, timers, directory helpers
   * - 5. Quiet logs
     - ``Utils``
     - Package-wide verbosity control via ``fprint``

.. mermaid::

   flowchart LR
     A["Install core package"] --> B["SeedEverything<br/>reproducibility"]
     B --> C["ImagesHelper<br/>statistics and resizing"]
     C --> D["PerformanceMetrics<br/>one-call reports"]
     D --> E["MachineLearningHelper<br/>CV and importances"]
     E --> F["Utils<br/>atomic saves and quiet logs"]
     F --> G["Deep-learning extras<br/>when you need them"]
     G -.-> H["opt-in: pytorch / tensorflow<br/>timm / nlp / pdf extras"]

1. Read an image and compute its statistics
-------------------------------------------

.. code-block:: python

   import numpy as np
   from PIL import Image

   from HMB.ImagesHelper import ComputeImageStatistics, ResizeKeepAspectRatio

   # Load any image with PIL (or pass a numpy array directly).
   img = Image.open("slide.png").convert("RGB")

   # Min/max/mean/std/median over all pixels, plus per-channel summaries.
   stats = ComputeImageStatistics(np.asarray(img))
   print(stats["mean"], stats["std"])

   # Fit the image inside 256x256 without distorting its aspect ratio.
   thumb = ResizeKeepAspectRatio(img, (256, 256))

2. Score a classifier with one call
-----------------------------------

.. code-block:: python

   from HMB.PerformanceMetrics import (
     CalculatePerformanceMetrics,
     F1Score,
     MatthewsCorrelationCoefficient,
   )

   # A 3-class confusion matrix: rows are ground truth, columns predictions.
   confMatrix = [
     [50, 2, 1],
     [3, 45, 2],
     [0, 4, 46],
   ]

   # The full report: accuracy, precision/recall/F1 per class, MCC, and more.
   report = CalculatePerformanceMetrics(confMatrix, addPerClass=True)

   # Or the scikit-learn wrappers when you have raw label vectors.
   yTrue = [0, 1, 2, 2, 1, 0]
   yPred = [0, 1, 1, 2, 1, 0]
   print(F1Score(yTrue, yPred, average="macro"))
   print(MatthewsCorrelationCoefficient(yTrue, yPred))

3. Train and cross-validate a model
-----------------------------------

.. code-block:: python

   import numpy as np

   from HMB.MachineLearningHelper import (
     CrossValidateClassifier,
     GetFeatureImportances,
   )

   # A toy dataset: 120 samples, 6 features, 3 classes.
   rng = np.random.default_rng(42)
   X = rng.normal(size=(120, 6))
   y = (X[:, 0] + X[:, 1] > 0).astype(int)

   # 5-fold stratified cross-validation of a random forest ("RF").
   cv = CrossValidateClassifier("RF", X, y, folds=5, scoring="f1_macro")
   print(cv["mean"], "+/-", cv["std"])

   # Feature importances after fitting the same model.
   from sklearn.ensemble import RandomForestClassifier
   model = RandomForestClassifier(random_state=42).fit(X, y)
   for entry in GetFeatureImportances(model, top=3):
     print(entry["feature"], round(entry["importance"], 3))

4. Save results atomically
--------------------------

Long experiments should never lose a results file to a crash mid-write. The
atomic writers stage the payload in a temporary file and swap it in with an
atomic rename:

.. code-block:: python

   from HMB.SerializationHelper import AtomicWriteJson
   from HMB.FileSystemHelper import EnsureDirectory
   from HMB.TimingHelper import TimerContext

   EnsureDirectory("outputs/run-001")

   with TimerContext("evaluation"):
     results = {"f1": 0.91, "mcc": 0.87}

   # Readers either see the previous file or the complete new one — never a
   # half-written JSON.
   AtomicWriteJson("outputs/run-001/metrics.json", results)

5. Silence package output when you need quiet logs
--------------------------------------------------

All package console output goes through :func:`~HMB.LoggingHelper.fprint`, which honors
a package-wide verbosity switch:

.. code-block:: python

   from HMB.LoggingHelper import SetVerbosity, GetVerbosity

   SetVerbosity(0)          # Silent: pipelines stop printing progress.
   SetVerbosity(1)          # Default: identical to the historical behavior.
   print(GetVerbosity())    # -> 1

Where to go next
----------------

- :doc:`EXAMPLES_GUIDE` — the runnable demo scripts shipped under ``HMB/Examples``.
- :doc:`TimingHelper` — the timing and retry utilities used above.
- :doc:`FAQ` — installation variants, optional frameworks, common pitfalls.
