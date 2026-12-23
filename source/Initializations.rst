Initializations Module
======================

Environment and reproducibility configuration: warning suppression, thread caps, seeding,
recursion limits, environment-variable reads, system snapshots, and the git/host
environment report. The GPU helpers live in
``HMB.GPUHelper``, the Matplotlib rcParams styling in ``HMB.PlotsHelper``, and the NLP resource
setup (NLTK corpora, spaCy models) in ``HMB.TextHelper``.

Typical bootstrap
-----------------

.. code-block:: python

   from HMB.Initializations import IgnoreWarnings, MaximizeThreads, SeedEverything

   # One-call reproducible bootstrap before any experiment.
   IgnoreWarnings()
   MaximizeThreads()
   SeedEverything(seed=42)

What lives where
----------------

.. list-table::
   :header-rows: 1
   :widths: 30 24 46

   * - Concern
     - Module
     - Representative symbols
   * - Environment, seeds, warnings, threads, env vars, git/host reports
     - ``HMB.Initializations`` (this module)
     - ``SeedEverything``, ``DoRandomSeeding``, ``IgnoreWarnings``, ``MaximizeThreads``,
       ``GetEnvVariable``, ``CheckInstalledModules``, ``GetSystemInfo``, ``GetGitInfo``,
       ``GetEnvironmentReport``, ``IMAGE_SUFFIXES``, ``VIDEO_SUFFIXES``
   * - NLTK corpora and spaCy model loading
     - ``HMB.TextHelper``
     - ``DownloadNLTKPackages``, ``NLTKFindDownload``, ``LoadEnglishModelSpacy``
   * - GPU discovery, CUDA checks, GPU lease
     - ``HMB.GPUHelper``
     - ``EnsureCUDAAvailable``, ``GetGPUInfo``, ``ClearTensorFlowSession``
   * - Matplotlib/seaborn styling
     - ``HMB.PlotsHelper``
     - ``UpdateMatplotlibSettings``, ``ApplyPublicationStyle``

Bootstrap order
---------------

.. mermaid::

   flowchart LR
     A["IgnoreWarnings<br/>quiet the console"] --> B["MaximizeThreads<br/>release CPU parallelism"]
     B --> C["SeedEverything(42)<br/>numpy/random seeds"]
     C --> D["Optional extras<br/>env-variable reads, recursion limit,<br/>NLTK resources via HMB.TextHelper"]
     D --> E["Your pipeline<br/>imports &amp; data loading"]

Function tour
-------------

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Helper
     - What it does
   * - ``SeedEverything`` / ``DoRandomSeeding``
     - Seed NumPy and Python's ``random`` (plus the caller-provided generators) so runs repeat exactly.
   * - ``IgnoreWarnings``
     - Suppress the noisy warning classes that drown long training logs.
   * - ``MaximizeThreads``
     - Lift the thread cap for CPU-bound stages (feature extraction, grid search).
   * - ``SetEnvironmentVariables`` / ``SetMaxTextChunkSize``
     - Environment knobs for tokenizers and chunked text processing.
   * - ``GetEnvVariable``
     - Read an environment variable with optional casting (``int``/``float``/``bool``/``str``),
       defaults, and required-variable errors — the conventions documented in ``.env.example``.
   * - ``CheckInstalledModules``
     - Presence report for optional heavy dependencies (torch, tensorflow, timm, ...) before a run starts.
   * - ``IncreaseSysRecursionLimit``
     - Raise the interpreter recursion ceiling for deep JSON/XML trees.
   * - ``GetSystemInfo``
     - One-call host snapshot (Python, platform, CPU, RAM, package version) for experiment records.
   * - ``GetGitInfo``
     - Branch, short commit, dirty flag, and latest tag of a working tree — attach the exact source state to every result.
   * - ``GetEnvironmentReport``
     - JSON-serializable interpreter/platform/library version report for reproducibility logs.

.. automodule:: HMB.Initializations
   :members:
   :undoc-members:
   :show-inheritance:
