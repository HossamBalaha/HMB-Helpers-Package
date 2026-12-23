PlotsHelper Module
==================

Helper functions for creating, styling, and saving publication-ready matplotlib and seaborn
figures: bar/line/pie/heatmap/violin plots, ROC and learning-curve comparisons, colormap
utilities, color conversion, and the package-wide rcParams stylists.

Color utilities
---------------

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Helper
     - What it does
   * - ``Hex2RGB``
     - Convert a hexadecimal color string (``"#RRGGBB"``, ``"RRGGBB"``, 3/4/6/8-digit forms) into
       an RGB or RGBA tuple for styling call sites.
   * - ``ShuffleColors``
     - Deterministically shuffle a colormap's colors so adjacent classes stay distinguishable.
   * - ``GetCmapColors``
     - Extract dark-only or all colors from any matplotlib colormap for categorical series.
   * - ``GetRandomCMAPalette``
     - Generate a reproducible random categorical palette.

Publication styling
-------------------

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Helper
     - What it does
   * - ``UpdateMatplotlibSettings``
     - The package-wide rcParams defaults (fonts, grid, dpi) used by every plotting helper.
   * - ``ApplyPublicationStyle``
     - Okubo-Ito colourblind-safe palette, 8 pt fonts, despined axes, fonttype 42, 600 dpi.
   * - ``AddPanelLabel`` / ``LabelPanels`` / ``AnnotateSignificanceBracket``
     - Journal panel letters, panel grids, and significance brackets with stars.
   * - ``DrawSchematicBox`` / ``DrawSchematicArrow``
     - Schematic diagram primitives for method figures.

Figure pipeline
---------------

.. mermaid::

   flowchart LR
     A["UpdateMatplotlibSettings<br/>package defaults"] --> B["ApplyPublicationStyle<br/>journal style"]
     B --> C["Plot helpers<br/>PlotBarChart, PlotHeatmap, PlotRocCurves, ..."]
     C --> D["SaveMatplotlibFigure<br/>or SaveFigureBundle"]
     E["Hex2RGB / GetCmapColors<br/>color inputs"] --> C

.. automodule:: HMB.PlotsHelper
   :members:
   :undoc-members:
   :show-inheritance:
