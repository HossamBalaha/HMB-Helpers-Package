SerializationHelper Module
==========================

Safe file serialization: pickles, text, JSON, YAML, and Excel reads, the
atomic writer family, CSV ledgers, stage markers, latest pointers, and the
content-addressed array cache. Also holds the best-effort JSON converters
(``ConvertToJsonSerializable``, ``SimpleSerializeForJson``), file hashing
(``GetFileHash``/``ComputeSha256Hash``), array digests, and the experiment
run-directory atoms (``ResolvePath``, ``FindLatestDirWith``,
``GenerateExperimentTag``).

.. automodule:: HMB.SerializationHelper
   :members:
   :undoc-members:
   :show-inheritance:
