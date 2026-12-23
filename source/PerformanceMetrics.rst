PerformanceMetrics Module
=========================

Performance metrics and evaluation plots for classification and regression models:
confusion-matrix reporting, ROC/PR curves and their multi-trial variants, calibration
diagnostics, cumulative gain/lift charts, error analysis, and robust probability parsing
for user-supplied inputs.

Key entry points
----------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Helper
     - What it does
   * - ``CalculatePerformanceMetrics``
     - Confusion-matrix report with per-class and weighted averages, epsilon-safe divisions.
   * - ``PlotConfusionMatrix``
     - Annotated confusion-matrix heatmaps with normalization, saving, and metric footers.
   * - ``PlotROCAUCCurve`` / ``PlotPRCCurve``
     - Single and multi-trial ROC/PR figures with confidence bands.
   * - ``PlotCalibrationCurve`` / ``TemperatureScaling``
     - Reliability curves and post-hoc temperature calibration with fit reports.
   * - ``ComputeYoudensJ``
     - Optimal-threshold selection from the ROC geometry.
   * - ``SafeParseProbabilities``
     - Robustly parse a probabilities object (scalar, list, array, JSON/literal string, NaN
       tokens) into a list of floats — the front door for CLI/config probability input.

Evaluation flow
---------------

.. mermaid::

   flowchart LR
     P["Predictions &amp; labels"] --> CM["CalculatePerformanceMetrics<br/>confusion matrix report"]
     P --> ROC["PlotROCAUCCurve / PlotPRCCurve<br/>threshold-free curves"]
     P --> CAL["PlotCalibrationCurve<br/>reliability + ECE"]
     CAL --> TS["TemperatureScaling<br/>post-hoc calibration"]
     U["User input<br/>strings / arrays"] --> SP["SafeParseProbabilities"]
     SP --> CM

.. automodule:: HMB.PerformanceMetrics
   :members:
   :undoc-members:
   :show-inheritance:
