TimingHelper Module
====================

Timing, retry, and duration-formatting helpers for the HMB Helpers Package: the
formatted timestamp generator, the wall-clock timer context manager, the elapsed-time
decorator, the retry call and retry decorator with exponential backoff, and the
human-readable duration formatter. This is the canonical home of the timing family —
import them with ``from HMB.TimingHelper import TimerContext`` (and every sibling
symbol listed below).

Symbol tour
------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Symbol
     - What it does
   * - ``GetTimestamp``
     - Formatted current-time string (local or UTC) for run labels and output directories.
   * - ``TimerContext``
     - ``with``-block wall-clock timer exposing ``.elapsed`` seconds on exit.
   * - ``TimeIt``
     - Dual-mode helper: decorator and context manager that logs elapsed time through ``fprint``.
   * - ``RetryCall`` / ``Retry``
     - Function call and decorator with exponential backoff over configurable exception types.
   * - ``FormatTimeDelta``
     - Compact duration rendering (``"1d 01:00:00.00"``, ``"1m 30.00s"``, ``"45.12s"``).

Retry timeline
--------------

.. mermaid::

   sequenceDiagram
     participant C as Caller
     participant R as Retry(attempts=3, backoff=0.5)
     participant F as Target function
     C->>R: RetryCall(F)
     R->>F: attempt 1
     F-->>R: raises
     R->>R: sleep(0.5)
     R->>F: attempt 2
     F-->>R: raises
     R->>R: sleep(1.0)
     R->>F: attempt 3
     F-->>R: returns value
     R-->>C: value

.. automodule:: HMB.TimingHelper
   :members:
   :undoc-members:
   :show-inheritance:
