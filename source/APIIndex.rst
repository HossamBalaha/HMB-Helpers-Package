API Index
=========

**Every public callable, one page per module.** This index mirrors
``HMB/__init__.py``: the tables below list each module's public surface —
55 modules, 1,000+ documented callables and classes — so you can jump
straight from a module to its documentation page.

The tables are generated from the module files; when a new helper is added,
its entry appears here with the next documentation build.

.. tip::
   Looking for one specific function by name? Use the **search box** in the
   sidebar, or open the alphabetized :doc:`SymbolsGlossary`.

.. note::
   Private helpers (leading underscore) and dunder methods are intentionally
   not listed — they are implementation details and may change at any time.

Core utilities
---------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Module
     - Documentation page
   * - ``HMB.LoggingHelper``
     - :doc:`LoggingHelper <LoggingHelper>`
   * - ``HMB.FileSystemHelper``
     - :doc:`FileSystemHelper <FileSystemHelper>`
   * - ``HMB.NumericHelper``
     - :doc:`NumericHelper <NumericHelper>`
   * - ``HMB.CollectionsHelper``
     - :doc:`CollectionsHelper <CollectionsHelper>`
   * - ``HMB.TimingHelper``
     - :doc:`TimingHelper <TimingHelper>`
   * - ``HMB.StringsHelper``
     - :doc:`StringsHelper <StringsHelper>`
   * - ``HMB.Initializations``
     - :doc:`Initializations <Initializations>`
   * - ``HMB.GPUHelper``
     - :doc:`GPUHelper <GPUHelper>`
   * - ``HMB.PlotsHelper``
     - :doc:`PlotsHelper <PlotsHelper>`
   * - ``HMB.SerializationHelper``
     - :doc:`SerializationHelper <SerializationHelper>`

Imaging
--------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Module
     - Documentation page
   * - ``HMB.ImagesHelper``
     - :doc:`ImagesHelper <ImagesHelper>`
   * - ``HMB.ImagesNormalization``
     - :doc:`ImagesNormalization <ImagesNormalization>`
   * - ``HMB.DataAugmentationHelper``
     - :doc:`DataAugmentationHelper <DataAugmentationHelper>`
   * - ``HMB.ImagesComparisonMetrics``
     - :doc:`ImagesComparisonMetrics <ImagesComparisonMetrics>`
   * - ``HMB.ImageSegmentationMetrics``
     - :doc:`ImageSegmentationMetrics <ImageSegmentationMetrics>`
   * - ``HMB.HandCraftedFeatures``
     - :doc:`HandCraftedFeatures <HandCraftedFeatures>`
   * - ``HMB.WSIHelper``
     - :doc:`WSIHelper <WSIHelper>`

Deep learning — PyTorch
------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Module
     - Documentation page
   * - ``HMB.PyTorchHelper``
     - :doc:`PyTorchHelper <PyTorchHelper>`
   * - ``HMB.PyTorchTrainingPipeline``
     - :doc:`PyTorchTrainingPipeline <PyTorchTrainingPipeline>`
   * - ``HMB.PyTorchClassificationLosses``
     - :doc:`PyTorchClassificationLosses <PyTorchClassificationLosses>`
   * - ``HMB.PyTorchSegmentationLosses``
     - :doc:`PyTorchSegmentationLosses <PyTorchSegmentationLosses>`
   * - ``HMB.PyTorchClassificationModelsZoo``
     - :doc:`PyTorchClassificationModelsZoo <PyTorchClassificationModelsZoo>`
   * - ``HMB.PyTorchTabularModelsZoo``
     - :doc:`PyTorchTabularModelsZoo <PyTorchTabularModelsZoo>`
   * - ``HMB.PyTorchUNetModelsZoo``
     - :doc:`PyTorchUNetModelsZoo <PyTorchUNetModelsZoo>`
   * - ``HMB.PyTorchModelMemoryProfiler``
     - :doc:`PyTorchModelMemoryProfiler <PyTorchModelMemoryProfiler>`

Deep learning — TensorFlow
---------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Module
     - Documentation page
   * - ``HMB.TFHelper``
     - :doc:`TFHelper <TFHelper>`
   * - ``HMB.TFAttentionBlocks``
     - :doc:`TFAttentionBlocks <TFAttentionBlocks>`
   * - ``HMB.TFSegmentationLosses``
     - :doc:`TFSegmentationLosses <TFSegmentationLosses>`
   * - ``HMB.TFSequenceModelsZoo``
     - :doc:`TFSequenceModelsZoo <TFSequenceModelsZoo>`
   * - ``HMB.InferenceServerHelper``
     - :doc:`InferenceServerHelper <InferenceServerHelper>`
   * - ``HMB.LaTeXHelper``
     - :doc:`LaTeXHelper <LaTeXHelper>`
   * - ``HMB.SpatialAnalysisHelper``
     - :doc:`SpatialAnalysisHelper <SpatialAnalysisHelper>`
   * - ``HMB.StreamlitHelper``
     - :doc:`StreamlitHelper <StreamlitHelper>`
   * - ``HMB.TFUNetHelper``
     - :doc:`TFUNetHelper <TFUNetHelper>`

Text, PDF, and audio
---------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Module
     - Documentation page
   * - ``HMB.TextHelper``
     - :doc:`TextHelper <TextHelper>`
   * - ``HMB.ArabicTextHelper``
     - :doc:`ArabicTextHelper <ArabicTextHelper>`
   * - ``HMB.TextGenerationMetrics``
     - :doc:`TextGenerationMetrics <TextGenerationMetrics>`
   * - ``HMB.PDFHelper``
     - :doc:`PDFHelper <PDFHelper>`
   * - ``HMB.AudioHelper``
     - :doc:`AudioHelper <AudioHelper>`
   * - ``HMB.VideosHelper``
     - :doc:`VideosHelper <VideosHelper>`

Analysis and workflow
---------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Module
     - Documentation page
   * - ``HMB.StatisticalAnalysisHelper``
     - :doc:`StatisticalAnalysisHelper <StatisticalAnalysisHelper>`
   * - ``HMB.PerformanceMetrics``
     - :doc:`PerformanceMetrics <PerformanceMetrics>`
   * - ``HMB.MachineLearningHelper``
     - :doc:`MachineLearningHelper <MachineLearningHelper>`
   * - ``HMB.ExplainabilityHelper``
     - :doc:`ExplainabilityHelper <ExplainabilityHelper>`
   * - ``HMB.MetaheuristicsHelper``
     - :doc:`MetaheuristicsHelper <MetaheuristicsHelper>`
   * - ``HMB.AgentsHelper``
     - :doc:`AgentsHelper <AgentsHelper>`
   * - ``HMB.VotingHelper``
     - :doc:`VotingHelper <VotingHelper>`
   * - ``HMB.EmbeddingsToTextHelper``
     - :doc:`EmbeddingsToTextHelper <EmbeddingsToTextHelper>`
   * - ``HMB.ImagesToEmbeddings``
     - :doc:`ImagesToEmbeddings <ImagesToEmbeddings>`
   * - ``HMB.AttentionMapsHelper``
     - :doc:`AttentionMapsHelper <AttentionMapsHelper>`
   * - ``HMB.ResourceMonitorHelper``
     - :doc:`ResourceMonitorHelper <ResourceMonitorHelper>`
   * - ``HMB.CompressionsHelper``
     - :doc:`CompressionsHelper <CompressionsHelper>`
   * - ``HMB.DatasetsHelper``
     - :doc:`DatasetsHelper <DatasetsHelper>`
   * - ``HMB.VectorsHelper``
     - :doc:`VectorsHelper <VectorsHelper>`
   * - ``HMB.YOLOHelper``
     - :doc:`YOLOHelper <YOLOHelper>`

Looking for a symbol by name? See :doc:`SymbolsGlossary`.
