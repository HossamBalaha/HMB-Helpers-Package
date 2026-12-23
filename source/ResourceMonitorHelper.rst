ResourceMonitorHelper Module
=============================

Utilities for resource and energy monitoring: a background sampler that records wall time,
CPU/RAM usage, GPU power and energy, CO2 estimates, and phase timings, plus a one-call
carbon-emission estimator for arbitrary callables.

Components
----------

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Component
     - What it does
   * - ``ResourceMonitor``
     - Background sampler (psutil + NVML when available) writing a JSON profile with per-phase
       wall time, power, energy, and CO2 estimates; start/stop, phase begin/end, summary logging.
   * - ``PhaseTimer``
     - Context manager that brackets a code block as a named phase inside a running monitor.
   * - ``CodeCarbonCodeEstimation``
     - One-call carbon-emission estimation for any zero-argument callable via CodeCarbon, with
       a clear message when the tracker is not installed.

Monitoring flow
---------------

.. mermaid::

   flowchart LR
     M["ResourceMonitor.Start()<br/>background sampling"] --> PH["PhaseTimer / BeginPhase-EndPhase<br/>named stages"]
     PH --> S["ResourceMonitor.Stop()<br/>final sample"]
     S --> W["WriteProfile<br/>JSON profile"]
     S --> L["LogSummary<br/>console report"]
     F["CodeCarbonCodeEstimation<br/>one callable"] --> C["kg CO2eq estimate"]

.. automodule:: HMB.ResourceMonitorHelper
   :members:
   :undoc-members:
   :show-inheritance:
