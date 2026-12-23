CollectionsHelper Module
=========================

Collections and iteration helpers for the HMB Helpers Package: the iterability
probe, fixed-size chunking, deep flattening with optional depth control, and
recursive dictionary merging. This is the canonical home of the container-shaping
family — import them with ``from HMB.CollectionsHelper import ChunkIterable``
(and every sibling symbol listed below).

Symbol tour
------------

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Symbol
     - What it does
   * - ``IsIterable``
     - Try-based iterability test (strings and bytes included).
   * - ``ChunkIterable``
     - Yield successive fixed-size chunks; the last chunk may be short. Works with generators without materializing them.
   * - ``Flatten``
     - Deep-flatten nested lists/tuples/sets/generators with an optional depth cap; strings and bytes stay atomic.
   * - ``DeepMergeDicts``
     - Recursive dict merge that returns a new dictionary — override values win, nested dicts merge, inputs are never mutated.

Chunking behavior
------------------

.. mermaid::

   flowchart LR
     I["iterable"] --> A["accumulate items"]
     A --> B{"chunk full?"}
     B -->|yes| Y["yield chunk<br/>reset accumulator"]
     B -->|no| A
     A --> E["end of input"]
     E --> R{"partial chunk<br/>remaining?"}
     R -->|yes| Y2["yield the short tail"]
     R -->|no| X["done"]

.. automodule:: HMB.CollectionsHelper
   :members:
   :undoc-members:
   :show-inheritance:
