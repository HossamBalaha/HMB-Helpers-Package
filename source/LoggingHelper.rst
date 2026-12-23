LoggingHelper Module
====================

Console and logging helpers for the HMB Helpers Package: the flush-safe
``fprint`` printer with its package-wide verbosity switch, the safe console
call wrapper, and the file-and-console ``Logger``. This is the canonical home
of the console family — import them with
``from HMB.LoggingHelper import fprint``, ``SetVerbosity``, ``GetVerbosity``, ``SafeCall``, or ``Logger``.

Verbosity levels
----------------

.. list-table::
   :header-rows: 1
   :widths: 18 26 56

   * - Level
     - ``SetVerbosity(n)``
     - Behavior
   * - 0 — silent
     - ``SetVerbosity(0)``
     - Every ``fprint`` call is suppressed; long batch jobs stay quiet.
   * - 1 — normal (default)
     - ``SetVerbosity(1)``
     - ``fprint`` prints with ``flush=True`` so progress streams in notebooks and logs.
   * - 2 — debug
     - ``SetVerbosity(2)``
     - Identical to 1 today; reserved for extra diagnostics.

Output flow
------------

.. mermaid::

   flowchart LR
     C["Your code"] --> F["fprint(msg)"]
     F --> V{"verbosity level?"}
     V -->|"0"| X["suppressed"]
     V -->|"1 or 2"| P["print(flush=True)"]
     L["Logger(doPrint=True)"] --> F
     L --> H["logging.getLogger(name)"]
     H --> O["log file + handlers"]

Symbol tour
------------

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Symbol
     - What it does
   * - ``fprint``
     - Flush-safe console printing suppressed at verbosity 0 — the package's default output channel.
   * - ``SetVerbosity`` / ``GetVerbosity``
     - Set and read the package-wide 0/1/2 console verbosity.
   * - ``SafeCall``
     - Call any function, print its result or the caught exception, and return the value (or ``None`` on failure).
   * - ``Logger``
     - File-and-console logger with per-level icons (info, warning, error, critical, success, question), directory creation, and a default log format.

.. automodule:: HMB.LoggingHelper
   :members:
   :undoc-members:
   :show-inheritance:
