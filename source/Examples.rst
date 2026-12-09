Examples
========

This page lists the example scripts included with the HMB package. Each script
is self-contained and demonstrates one workflow end to end. They may require
additional dependencies or input data; consult the header comments of each
script for usage details.

Running the examples
--------------------

Every script runs directly with Python from the repository root:

.. code-block:: bash

   python "HMB/Examples/Machine_Learning_Classification_Pipeline.py"

For the three long-running training examples, per-platform wrappers exist
under ``HMB/Examples/BAT Files`` (Windows) and ``HMB/Examples/SH Files``
(Linux/macOS) so environments and device selection can be scripted.

Reference
---------

Apply_Multi_Channel_Feature_Extractor_On_Dataset.py
   Iterates an image dataset and extracts multi-channel features with
   ``HandCraftedFeatures``, writing per-image feature vectors to disk for
   downstream model training. Requires OpenCV; runtime scales with the
   dataset size (minutes for thousands of images).

Explain_TF_Pretrained_Attention_Model_from_DataFrame.py
   Loads a pretrained TensorFlow attention model trained from a DataFrame and
   produces attention/explainability maps for a set of samples. Requires the
   full TensorFlow stack; runtime is seconds per sample on GPU.

Machine_Learning_Classification_Pipeline.py
   End-to-end scikit-learn pipeline: tabular data in, cross-validated
   classifier training, metric report, and plots out. Core dependencies
   only (numpy/pandas/scikit-learn); runtime under a minute.

ModelsInferenceEfficiencyProfiling.py
   Profiles inference latency and throughput across model candidates using
   ``PyTorchModelMemoryProfiler``. Requires PyTorch; runtime minutes.

PhikonV2_Embeddings_Extraction.py
   Extracts PhikonV2 (Hugging Face) pathology foundation-model embeddings for
   an image folder. Requires ``transformers`` and a GPU is recommended;
   runtime minutes per thousand tiles.

PyTorch_Tabular_CSV_Pipeline.py (+ .json config)
   Config-driven PyTorch training pipeline for tabular CSV data — reads the
   bundled JSON configuration, trains, and reports metrics. Requires PyTorch;
   runtime minutes.

PyTorch_UNet_Segmentation.py
   Trains a U-Net segmentation model from the ``PyTorchUNetModelsZoo`` on a
   folder of image/mask pairs. Requires PyTorch; runtime hours on CPU,
   tens of minutes on GPU.

TF_UNet_Training.py
   TensorFlow counterpart of the U-Net training workflow with checkpointing
   and TensorBoard logging. Requires TensorFlow; runtime as above.

TF_UNet_EvalPredict.py
   Evaluates a trained TensorFlow U-Net checkpoint on a test split and writes
   masks plus segmentation metrics. Requires TensorFlow; runtime minutes.

Timm_FineTune_Classification.py
   Fine-tunes a timm vision transformer on a classification dataset.
   Requires ``timm`` and PyTorch; runtime hours.

Timm_Statistics_Analysis_Ablations.py
   Aggregates repeated timm fine-tuning runs into statistics tables and
   ablation plots. Requires PyTorch; runtime minutes.

Train_TF_Pretrained_Attention_Model_from_DataFrame.py
   Trains the TensorFlow attention model from scratch on a DataFrame dataset
   with validation monitoring. Requires TensorFlow; runtime hours.

Platform helper scripts
-----------------------

The repository provides per-example wrapper scripts. Each wrapper sets the
interpreter, working directory, and device environment variables before
launching its example:

- ``BAT Files/PyTorch_UNet_Segmentation.bat`` (Windows)
- ``BAT Files/TF_UNet_EvalPredict.bat`` (Windows)
- ``BAT Files/Timm_FineTune_Classification.bat`` (Windows)
- ``BAT Files/Timm_Statistics_Analysis_Ablations.bat`` (Windows)
- ``SH Files/PyTorch_UNet_Segmentation.sh`` (Linux/macOS)

Writing your own example
------------------------

New examples live in ``HMB/Examples``, import from the installed ``HMB``
package, and keep every import at the top with a header comment describing
the workflow, required dependencies, and expected runtime.
