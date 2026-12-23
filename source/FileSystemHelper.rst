FileSystemHelper Module
=======================

File-system helpers for the HMB Helpers Package: directory creation, extension-filtered
file listing, size accounting, collision-free output paths, cross-platform filename
sanitization, human-readable size formatting, streaming downloads with retries, and
content-hash duplicate discovery. This is the canonical home of the path family —
import them with ``from HMB.FileSystemHelper import EnsureDirectory`` (and every sibling symbol listed below).

Symbol tour
------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Symbol
     - What it does
   * - ``EnsureDirectory``
     - Race-tolerant ``os.makedirs`` wrapper that returns the path for call chaining.
   * - ``ListFiles``
     - Extension-filtered, optionally recursive directory listing with sorted, deterministic output.
   * - ``GetDirectorySize``
     - Total byte size of a directory tree, skipping unreadable files gracefully.
   * - ``GetUniquePath``
     - Collision-free output path by appending ``" (1)"``, ``" (2)"`` counters before the extension.
   * - ``SanitizeFileName``
     - Cross-platform-safe filename: replaces invalid characters, handles Windows device names, and preserves the extension when truncating.
   * - ``FormatBytes`` / ``ParseSizeString``
     - Human-readable byte sizes (``"1.50 MiB"``) and their inverse parsing (``"10MB"`` → bytes).
   * - ``DownloadFile``
     - Streaming http/https download with retries, exponential backoff, and partial-file cleanup.
   * - ``FindDuplicates``
     - Content-hash duplicate grouping across files and directories, delegated to ``SerializationHelper.GetFileHash``.

Download lifecycle
--------------------

.. mermaid::

   flowchart LR
     U["DownloadFile(url, path)"] --> V{"scheme is<br/>http/https?"}
     V -->|no| E1["ValueError"]
     V -->|yes| M["make parent dirs"]
     M --> T["stream chunks<br/>to disk"]
     T --> F{"attempt<br/>failed?"}
     F -->|yes| C["remove partial file"]
     C --> W["backoff sleep"]
     W --> T
     F -->|no| D["return outputPath"]
     T -->|"retries exhausted"| R["RuntimeError"]

.. automodule:: HMB.FileSystemHelper
   :members:
   :undoc-members:
   :show-inheritance:
