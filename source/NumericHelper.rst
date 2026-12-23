NumericHelper Module
=====================

Numeric helper functions for the HMB Helpers Package: safe division and integration,
clamping, rescaling, min-max normalization, significant-figure rounding, closeness
tests, and moving averages. This is the canonical home of the numeric family —
import them with ``from HMB.NumericHelper import SafeDivide`` (and every sibling
symbol listed below).

Symbol tour
------------

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Symbol
     - What it does
   * - ``SafeDivide``
     - Element-wise division that returns a default instead of raising (or producing inf) on zero denominators.
   * - ``SafeTrapz``
     - Version-proof trapezoidal integration across NumPy 1.x (``trapz``), NumPy 2.x (``trapezoid``), and a pure-Python fallback.
   * - ``Clamp``
     - Pin a numeric value into the inclusive ``[min, max]`` range with inverted-range validation.
   * - ``Rescale``
     - Linear range-to-range mapping with optional output clamping.
   * - ``NormalizeList``
     - Min-max normalization to ``[0, 1]`` with explicit or computed extremes.
   * - ``IsClose``
     - Absolute-tolerance closeness test for scalars and arrays.
   * - ``RoundToSignificantFigures``
     - Round to a fixed count of significant figures, element-wise.
   * - ``MovingAverage``
     - Convolution-based rolling mean with ``"same"`` (edge-padded) or ``"valid"`` alignment.

Range mapping
-------------

.. mermaid::

   flowchart LR
     V["value"] --> N["normalized position<br/>(value - inMin) / (inMax - inMin)"]
     N --> M["mapped onto output range<br/>outMin + normalized * (outMax - outMin)"]
     M --> C{"clamp?"}
     C -->|yes| K["Clamp into [outMin, outMax]"]
     C -->|no| R["return the raw mapping"]
     K --> R

.. automodule:: HMB.NumericHelper
   :members:
   :undoc-members:
   :show-inheritance:
