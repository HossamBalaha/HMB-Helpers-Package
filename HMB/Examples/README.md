# Examples — HMB/Examples

<!-- Badges -->
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyPI](https://img.shields.io/pypi/v/hmb-helpers?label=PyPI)](https://pypi.org/project/hmb-helpers/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/LICENSE)
[![Documentation](https://img.shields.io/badge/docs-Sphinx-blue.svg)](https://hmb-helpers-package.readthedocs.io/en/latest/)
[![Docs Status](https://img.shields.io/badge/docs-built-green.svg)](https://hmb-helpers-package.readthedocs.io/en/latest/)
[![Examples](https://img.shields.io/badge/examples-ready-brightgreen.svg)](https://github.com/HossamBalaha/HMB-Helpers-Package/tree/main/HMB/Examples)

This folder contains runnable example scripts that demonstrate common workflows built with the HMB Helpers library. Each
example below includes:

- A short purpose statement.
- Expected inputs and outputs.
- A compact CLI table showing flags, types, defaults, and descriptions.
- One or more example run commands.

**Keeping the CLI tables up to date:** The tables mirror the scripts' `argparse` help or top-level constants. When you
change a script's flags or in-file defaults, please update the corresponding table in this README so the documentation
remains authoritative.

## Table of Contents

- [Getting Started (For Beginners)](#getting-started-for-beginners)
    - [Prerequisites](#prerequisites)
    - [Quick Setup](#quick-setup)
    - [Run an Example (Overview)](#run-an-example-overview)
    - [Hints for First Runs](#hints-for-first-runs)
- [Examples](#examples)
    - [Apply_Multi_Channel_Feature_Extractor_On_Dataset.py](#apply_multi_channel_feature_extractor_on_datasetpy)
    - [PyTorch_UNet_Segmentation.py](#pytorch_unet_segmentationpy)
    - [PyTorch_Tabular_CSV_Pipeline.py](#pytorch_tabular_csv_pipelinepy)
    - [TF_UNet_Training.py](#tf_unet_trainingpy)
    - [TF_UNet_EvalPredict.py](#tf_unet_evalpredictpy)
    - [Timm_FineTune_Classification.py](#timm_finetune_classificationpy)
    - [Timm_Statistics_Analysis_Ablations.py](#timm_statistics_analysis_ablationspy)
    - [Train_TF_Pretrained_Attention_Model_from_DataFrame.py](#train_tf_pretrained_attention_model_from_dataframepy)
    - [Explain_TF_Pretrained_Attention_Model_from_DataFrame.py](#explain_tf_pretrained_attention_model_from_dataframepy)
    - [Machine_Learning_Classification_Pipeline.py](#machine_learning_classification_pipelinepy)
- [Deep-Dive Examples with Full Guides](#deep-dive-examples-with-full-guides)
    - [Catalog and study paths](#catalog-and-study-paths)
    - [Audio_VAD_Segmentation.py](#audio_vad_segmentationpy)
    - [Image_Quality_Control.py](#image_quality_controlpy)
    - [Segmentation_Evaluation.py](#segmentation_evaluationpy)
    - [Image_Similarity.py](#image_similaritypy)
    - [Text_Mining.py](#text_miningpy)
    - [Arabic_Corpus.py](#arabic_corpuspy)
    - [PDF_Forensics.py](#pdf_forensicspy)
    - [Video_Frame_Sampling.py](#video_frame_samplingpy)
    - [Spatial_Cluster_Detection.py](#spatial_cluster_detectionpy)
    - [Metaheuristic_Tuning.py](#metaheuristic_tuningpy)
    - [Model_Comparison_Stats.py](#model_comparison_statspy)
    - [Probability_Calibration.py](#probability_calibrationpy)
    - [Causal_IPW_Effects.py](#causal_ipw_effectspy)
    - [Ensemble_Voting_Strategies.py](#ensemble_voting_strategiespy)
    - [Radiomics_Feature_Study.py](#radiomics_feature_studypy)
    - [Latex_Results_Report.py](#latex_results_reportpy)
    - [Image_Folder_Triage_Workflow.py](#image_folder_triage_workflowpy)
    - [Audio_Event_Tagging_Workflow.py](#audio_event_tagging_workflowpy)
    - [Document_Digest_Workflow.py](#document_digest_workflowpy)
    - [Radiomics_Screening_Workflow.py](#radiomics_screening_workflowpy)
    - [Video_Event_Detection_Workflow.py](#video_event_detection_workflowpy)
    - [Bilingual_Corpus_Report_Workflow.py](#bilingual_corpus_report_workflowpy)
- [Platform Wrappers](#platform-wrappers)
- [Tips and Best Practices](#tips-and-best-practices)
- [Troubleshooting (Common Issues)](#troubleshooting-common-issues)
- [Contributing and Help](#contributing-and-help)
- [License](#license)
- [Links](#links)

## Getting Started (For Beginners)

### Prerequisites

- Python 3.10 or later.
- `pip` (or your preferred package manager).
- Recommended: Create and use a virtual environment (`venv` or `conda`).
- For GPU work: Appropriate CUDA/cuDNN and drivers installed for your PyTorch/TensorFlow build.

### Quick Setup

1. From the repository root, create and activate a virtual environment (Windows example):
   ```bat
   python -m venv .venv
   .venv\Scripts\activate
   ```

2. Install project requirements:
   ```bat
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

If you prefer an editable install (so local changes to the package are immediately available):

```bat
python -m pip install -e .
```

*Note:* Starting with package version 0.2.0, the `HMB/Examples` folder is included in the published distribution (wheel
and sdist). If you installed `hmb-helpers` from PyPI at or after v0.2.1, these examples are available under the
installed `HMB/Examples` package; otherwise, install from this repository to access them.

### Run an Example (Overview)

- From Windows (`cmd.exe`), you can run the bundled BAT wrappers in `HMB\Examples\BAT Files\` using `call`.
- On POSIX (`bash`), use the shell scripts in `HMB/Examples/SH Files/`.
- Or run any example script directly with Python. Many examples accept `argparse` flags; run `--help` to show current
  options.

**Windows wrapper example (`cmd.exe`):**

```bat
call "HMB\Examples\BAT Files\TimmStatisticsAnalysisAblations.bat"
```

**POSIX wrapper example (`bash`):**

```bash
bash "HMB/Examples/SH Files/TimmStatisticsAnalysisAblations.sh"
```

**Run a single example directly (Windows):**

```bat
python "HMB\Examples\PyTorchTabularCsvPipeline.py" --dataDir data --labelColumn ColumnName
```

### Hints for First Runs

- Use a very small dataset or a few images to smoke-test the script before committing to large runs.
- Use `--help` on any script to verify flags and defaults (e.g., `python PATH/To/Script.py --help`).
- Keep experiment outputs out of source folders: create an `outputs/` directory or similar.

---

## Examples

The following sections describe each example script. Each section keeps the CLI/args as a compact table showing the
flag, the type, the default value, and a short description. These tables are intended as a quick reference — always use
`--help` on the script to view the authoritative, live argument list.

### Apply_Multi_Channel_Feature_Extractor_On_Dataset.py

- **Purpose:** Process an image dataset to extract specified multi-channel features (e.g., "Hematoxylin", "
  Clustering", "DoG") and save them in a structured format, handling multiple splits and formats.
- **Inputs:** Original dataset directory with splits (e.g., "train", "val", "test") and class subfolders, plus a
  reference image for clustering.
- **Outputs:** A new dataset directory with processed multi-channel images (saved as TIFF if >3 channels, or standard
  formats if 3 channels) and individual grayscale feature layers.
- **Example run:** Edit the top-level variables in the file then run with Python.

#### Configuration (Edit in Script)

| Variable           | Type  | Default / Example                      | Description                                                                                                                                                                                                                                                                        |
|--------------------|:-----:|----------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `inputDatasetDir`  |  str  | `r"/path/to/your/original/dataset"`    | Root directory of the original dataset.                                                                                                                                                                                                                                            |
| `outputDatasetDir` |  str  | `r"/path/to/save/modified/dataset"`    | Root directory where the modified dataset will be saved.                                                                                                                                                                                                                           |
| `referenceImage`   |  str  | `r"/path/to/your/reference/image.png"` | Path to the reference image for clustering model fitting.                                                                                                                                                                                                                          |
| `datasetSplits`    | list  | `["train", "test", "val"]`             | List of dataset splits to process.                                                                                                                                                                                                                                                 |
| `featureList`      | list  | `["DoG", "AChannel", "Lightness"]`     | List of features to extract. Options include: "Hog", "Clustering", "Edge", "Texture", "Stain", "Hematoxylin", "Gabor", "Canny", "Entropy", "DoG", "MultiGabor", "Eosin", "Laplacian", "Frangi", "Sato", "LocalVariance", "Hue", "Saturation", "Lightness", "AChannel", "BChannel". |
| `newSize`          | tuple | `(512, 512)`                           | Target image size (width, height) for resizing.                                                                                                                                                                                                                                    |
| `extensions`       | list  | `IMAGE_SUFFIXES`                       | List of image file extensions to consider (imported from `HMB.Initializations`).                                                                                                                                                                                                   |

*Notes:* The script automatically handles grayscale/RGBA to RGB conversion, fits a clustering model if "Clustering" is
in the `featureList`, and saves individual feature channels as separate grayscale PNGs in a parallel `_Layers`
directory.

---

### PyTorch_UNet_Segmentation.py

- **Purpose:** Train or run inference with UNet-style segmentation models using PyTorch helpers.
- **Inputs:** Training/validation image folders (or a dataset loader) and optional config file.
- **Outputs:** Checkpoints, logs, evaluation metrics, and predicted masks.
- **Example run (Windows):**
  ```bat
  python "HMB\Examples\PyTorch_UNet_Segmentation.py" --DataDir Data --OutputDir OutputV2
  ```

#### CLI / Key Parameters

| Flag                 | Type  | Default               | Description                                  |
|----------------------|:-----:|-----------------------|----------------------------------------------|
| `--ModelName`        |  str  | ResidualAttentionUNet | Model to instantiate.                        |
| `--DataDir`          |  str  | Data                  | Dataset directory (images and masks).        |
| `--OutputDir`        |  str  | OutputV2              | Output folder for checkpoints and artifacts. |
| `--Phase`            |  str  | Train                 | Phase to run: Train or Infer.                |
| `--NumEpochs`        |  int  | 50                    | Number of training epochs.                   |
| `--BatchSize`        |  int  | 16                    | Training batch size.                         |
| `--ImageSize`        |  int  | 128                   | Square image size (resize).                  |
| `--LearningRate`     | float | 1e-4                  | Learning rate.                               |
| `--WeightDecay`      | float | 1e-6                  | Weight decay.                                |
| `--Device`           |  str  | cuda                  | Device selection (cuda or cpu).              |
| `--NumWorkers`       |  int  | 1                     | DataLoader workers.                          |
| `--NumClasses`       |  int  | 1                     | Number of segmentation classes.              |
| `--ResumeCheckpoint` |  str  |                       | Resume checkpoint path.                      |
| `--UseAMP`           | flag  | False                 | Use automatic mixed precision (PyTorch).     |
| `--DPI`              |  int  | 720                   | DPI for saved figures.                       |

*Notes:* The script saves the hyperparameter JSON to the output folder and supports resuming from checkpoints.

---

### PyTorch_Tabular_CSV_Pipeline.py

- **Purpose:** End-to-end tabular workflow — preprocessing, training, evaluation, and reporting.
- **Inputs:** One or more CSV files (each treated as a dataset). The script reads `Models` from the project config.
- **Outputs:** Per-dataset outputs (checkpoints, CSV reports, plots, per-sample predictions).
- **Example run:**
  ```bat
  python "HMB\Examples\PyTorch_Tabular_CSV_Pipeline.py" --dataDir data/csvs --saveDir outputs
  ```

#### CLI / Key Parameters

| Flag                | Type | Default                           | Description                                                       |
|---------------------|:----:|-----------------------------------|-------------------------------------------------------------------|
| `--dataDir`         | str  | (required)                        | Directory containing CSV files (each file is a dataset).          |
| `--saveDir`         | str  | Experiments                       | Root folder for per-dataset outputs.                              |
| `--configPath`      | str  | PyTorch_Tabular_CSV_Pipeline.json | Path to JSON config (contains Models list and training settings). |
| `--labelColumn`     | str  | Label                             | Name of target column in CSV.                                     |
| `--dropFirstColumn` | flag | False                             | Drop the first column (ID/index).                                 |
| `--noOfTrials`      | int  | 1                                 | Number of independent trials per dataset.                         |
| `--phase`           | str  | "training"                        | Phase to run: "training", "statistical", "fused", or "explain".   |
| `--addFusedModel`   | flag | False                             | Add a fused model that combines predictions from multiple models. |
| `--fusedModelOnly`  | flag | False                             | Only run the fused model phase without individual training.       |

*Notes:* The pipeline uses `TabularPreprocessor` artifacts stored under each dataset output folder. It also saves the
transformed data CSVs for inspection.

#### Config File

This example ships with an optional JSON config file `PyTorch_Tabular_CSV_Pipeline.json` (located next to the example).
The pipeline will load this file when present and use the settings as defaults. The script still accepts command-line
flags which override values in the config file.

**Example config (full file included with the example):**

```json
{
  "BatchSize": 16384,
  "NumEpochs": 500,
  "TrainFraction": 0.80,
  "ValFraction": 0.1,
  "TestFraction": 0.1,
  "LearningRate": 0.001,
  "NumericScaler": "Standard",
  "Device": "cuda",
  "Models": [
    "TabTransformerModel",
    "VAEClassifier",
    "ContrastiveClassifier"
  ],
  "Loss": "Focal",
  "FocalGamma": 2.0,
  "EarlyStopPatience": 50,
  "MaxRows": null,
  "Explain": true,
  "ExplainBackground": 2000,
  "ExplainSamples": 5000,
  "PlotDPI": 720,
  "PlotFigSize": [
    10,
    5
  ],
  "Heavy": true,
  "ComputeECE": true,
  "ExportFailureCases": true,
  "Eps": 1e-10,
  "SaveArtifacts": true,
  "MaxSamplesToEval": null,
  "EvalBatchSize": 64,
  "IgnoreCategorical": true,
  "UseAmp": true,
  "PlotMetricsIndividual": true,
  "RemoveAverageFromStats": true,
  "FusedModelName": "FusedModel"
}
```

#### Recommended / Commonly-Used Fields

- **BatchSize:** Large-batch default for training. The script may override this per-model or per-experiment.
- **NumEpochs:** Number of training epochs.
- **TrainFraction / ValFraction / TestFraction:** Data split fractions (should sum to 1.0 when used together).
- **Device:** "cuda" or "cpu". Use "cpu" for debugging on non-GPU machines.
- **Models:** List of model factory names the pipeline will try (order is respected when running multiple models).
- **UseAmp:** Enable PyTorch automatic mixed precision when available (faster mixed-precision training on GPUs).
- **Explain:** When true, the pipeline will run the configured explainability methods (may be slow for large datasets).
- **PlotDPI / PlotFigSize:** Controls figure resolution and default size for saved plots.
- **EvalBatchSize:** Batch size used during evaluation/inference.
- **SaveArtifacts:** When true, intermediate artifacts (preprocessed datasets, encoders, model checkpoints) are
  persisted.

#### Other Advanced Options (Present in the example JSON)

- **Loss / FocalGamma:** Configure loss function (e.g., "Focal") and its gamma parameter.
- **EarlyStopPatience:** Number of epochs with no improvement after which training will be stopped.
- **IgnoreCategorical:** Whether to ignore categorical columns during preprocessing.
- **FusedModelName:** Name of the output folder/model when running the fused model phase.
- **Heavy:** Toggle to enable more expensive diagnostics/plots (set true for full-run experiments).
- **ComputeECE:** Compute expected calibration error plots during evaluation (may increase runtime).
- **ExportFailureCases:** Save per-sample misclassification records for post-hoc analysis.
- **MaxRows / MaxSamplesToEval:** Useful for smoke-tests or CI to limit dataset size.

*Edit the JSON to tune large-run defaults; prefer overriding on the command line for ad-hoc runs or CI smoke-tests.*

---

### TF_UNet_Training.py

- **Purpose:** TF/Keras UNet training example with randomized hyperparameter trials.
- **Inputs:** Dataset image and mask folders — configured in-file.
- **Outputs:** Checkpoints, training curves, and per-trial artifacts.
- **Example run:** Edit the top-level variables in the file then run with Python.

#### Configuration (Edit in Script)

| Variable                      | Type  | Example / Default | Description                        |
|-------------------------------|-------|-------------------|------------------------------------|
| `pretrainedWeights`           | str   | None              | Path to pretrained weights.        |
| `inputSize`                   | tuple | (256, 256, 3)     | Model input shape.                 |
| `epochs`                      | int   | 1                 | Number of epochs (in example).     |
| `trials`                      | int   | 3                 | Number of randomized trials.       |
| `metrics`                     | list  | ["accuracy"]      | Metrics to track.                  |
| `numClasses`                  | int   | 2                 | Number of segmentation classes.    |
| `testSize`                    | float | 0.25              | Ratio of the testing set.          |
| `whichModel`                  | str   | "VNet"            | Model choice ("VNet" or "SegNet"). |
| `datasetBase` / `datasetName` | str   | see file          | Base path to dataset files.        |
| `imagesPath` / `masksPath`    | str   | see file          | Paths to images and masks.         |

*Notes:* This script uses in-file constants and does not expose an `argparse` CLI; update variables directly.

---

### TF_UNet_EvalPredict.py

- **Purpose:** Run inference and per-image evaluation for TF UNet models.
- **Inputs:** Model weights and an images folder with matching mask files.
- **Outputs:** Per-image metrics CSV, evaluation summary JSON, and optional saved predicted masks/figures.
- **Example run:**
  ```bash
  python "HMB/Examples/TF_UNet_EvalPredict.py" --ModelWeights /path/to/weights --DataDir /path/to/images --MasksDir /path/to/masks
  ```

#### CLI / Key Parameters

| Flag                |    Type     | Default    | Description                                        |
|---------------------|:-----------:|------------|----------------------------------------------------|
| `--ModelName`       |     str     | VNet       | Model factory name.                                |
| `--ModelWeights`    |     str     | (required) | Path to model weights.                             |
| `--DataDir`         |     str     | (required) | Images folder.                                     |
| `--MasksDir`        |     str     | (required) | Masks folder (must match images).                  |
| `--MaskPostfix`     |     str     | ""         | Postfix to map image to mask filenames.            |
| `--OutputDir`       |     str     | Output     | Output folder for metrics and predictions.         |
| `--InputSize`       | int int int | 256 256 3  | Input H W C.                                       |
| `--NumClasses`      |     int     | 1          | Number of segmentation classes.                    |
| `--SavePredictions` |    flag     | False      | Save predicted mask PNGs.                          |
| `--HyperparamsJson` |     str     | ""         | Optional JSON of hyperparameters used at training. |

*Notes:* The script validates that masks exist for all listed images and raises a helpful error listing missing files.

---

### Timm_FineTune_Classification.py

- **Purpose:** Fine-tune image classification models using timm backbones and a flexible training configuration.
- **Inputs:** Image dataset (folder-per-class) or pre-split train/val folders.
- **Outputs:** Best/Last checkpoints, training history CSV, per-split evaluation artifacts and plots.
- **Example run:**
  ```bat
  python "HMB\Examples\Timm_FineTune_Classification.py" --dataDir C:\data\mydataset --numClasses 5 --outputDir ./out
  ```

#### CLI / Key Parameters

| Flag                                     | Type  | Default                    | Description                                                          |
|------------------------------------------|:-----:|----------------------------|----------------------------------------------------------------------|
| `--dataDir`                              |  str  | (required)                 | Dataset root (folder-per-class).                                     |
| `--numClasses`                           |  int  | (required)                 | Number of classes.                                                   |
| `--outputDir`                            |  str  | ./Output                   | Output folder.                                                       |
| `--modelName`                            |  str  | eva02_large_patch14_448... | timm model name.                                                     |
| `--imageSize`                            |  int  | 448                        | Resize size.                                                         |
| `--optimizer`                            |  str  | adamw                      | Optimizer.                                                           |
| `--epochs`                               |  int  | 10                         | Training epochs.                                                     |
| `--batchSize`                            |  int  | 8                          | Batch size.                                                          |
| `--learningRate`                         | float | 1e-5                       | Learning rate.                                                       |
| `--weightDecay`                          | float | 0.01                       | Weight decay.                                                        |
| `--warmupEpochs`                         |  int  | 1                          | Number of warmup epochs.                                             |
| `--doSplit` / `--forceSplit`             | flag  | False                      | Create or force dataset split into `dataDir + " Split"`.             |
| `--splitRatio`                           | float | 0.2                        | Validation split ratio when splitting.                               |
| `--splitTrainFolder`                     |  str  | None                       | Optional explicit path to a pre-split training folder.               |
| `--splitValFolder`                       |  str  | None                       | Optional explicit path to a pre-split validation folder.             |
| `--splitTestFolder`                      |  str  | None                       | Optional explicit path to a pre-split test folder.                   |
| `--numWorkers`                           |  int  | 1                          | DataLoader workers.                                                  |
| `--device`                               |  str  | cuda / cpu                 | Device selection.                                                    |
| `--resumeFromCheckpoint`                 |  str  |                            | Resume checkpoint.                                                   |
| `--judgeBy`                              |  str  | "both"                     | Criterion to judge the best model (val_loss, val_accuracy, or both). |
| `--earlyStoppingPatience`                |  int  | None                       | Patience (in epochs) for early stopping, or None to disable.         |
| `--gradAccumSteps`                       |  int  | 1                          | Number of gradient accumulation steps.                               |
| `--maxGradNorm`                          | float | None                       | Maximum gradient norm for clipping, or None to disable.              |
| `--useAmp` / `--useMixupFn` / `--useEma` | flag  | False                      | Optional training features.                                          |
| `--mixUpAlpha`                           | float | 0.5                        | Alpha value for MixUp data augmentation.                             |
| `--saveEvery`                            |  int  | None                       | Save model every N epochs, or None to only save best model.          |
| `--verbose`                              | flag  | False                      | Print detailed logs.                                                 |

*Notes:* The script saves `TrainingArgs.json` in the output folder for reproducibility.

---

### Timm_Statistics_Analysis_Ablations.py

- **Purpose:** Aggregate trial-level predictions across systems, generate ROC/PR/ECE plots and statistical reports.
- **Inputs:** Experiment folders containing per-trial prediction CSVs.
- **Outputs:** Combined predictions CSV, PR/ROC/AUC/ECE plots, and statistical analysis CSVs.

#### CLI / Key Parameters

| Flag                   | Type | Default              | Description                                                                    |
|------------------------|:----:|----------------------|--------------------------------------------------------------------------------|
| `--baseExpDir`         | str  | /path/to/Experiments | Base folder containing system subfolders.                                      |
| `--predCSVFileFix`     | str  | _Predictions_        | Substring used to locate per-trial prediction CSVs.                            |
| `--subsets`            | list | [Train, Test]        | Subset names to process.                                                       |
| `--actualColName`      | str  | trueClassName        | Column name for ground truth labels.                                           |
| `--actualColIDColName` | str  | trueClassIndex       | Column name for ground truth label indices.                                    |
| `--predictionColName`  | str  | predictedClassName   | Column name for predicted label names.                                         |
| `--probabilityColName` | str  | probabilities        | Column name for predicted probability vectors.                                 |
| `--explainMethods`     | list | []                   | Explainability methods to run (optional).                                      |
| `--maxExplainImages`   | int  | 0                    | Max images per trial to run explainability on.                                 |
| `--maxPerturbImages`   | int  | 0                    | Maximum number of images to evaluate for perturbation analysis (0 to disable). |
| `--explainDatasetDir`  | str  | None                 | Dataset to use for explainability processing.                                  |
| `--device`             | str  | cuda                 | Device for model loading/explainability.                                       |
| `--dpi`                | int  | 720                  | DPI for saved figures.                                                         |
| `--verbose`            | flag | False                | Enable verbose logging.                                                        |

*Notes:* This helper stitches per-trial CSVs across trials in a system, infers classes, and computes multi‑trial
confidence intervals.

---

### Train_TF_Pretrained_Attention_Model_from_DataFrame.py

- **Purpose:** Train/evaluate an attention-based TF model when inputs are provided as a DataFrame (paths + labels).
- **Inputs:** DataFrame or CSV with image paths and labels.
- **Outputs:** Checkpoints, evaluation curves, and statistics.
- **Example run:** Edit the top-level variables in the file then run with Python.

#### Configuration (Edit in Script)

| Variable                                | Type  | Default / Example    | Description                                                                                        |
|-----------------------------------------|-------|----------------------|----------------------------------------------------------------------------------------------------|
| `currentPhase`                          | str   | "STATISTICS"         | Which phase(s) to run ("TRAINING", "TESTING", "STATISTICS", "REPORTING", "EXPLAINABILITY", "ALL"). |
| `initialEpochs` / `fineTuneEpochs`      | int   | 25 / 25              | Training schedule.                                                                                 |
| `batchSize`                             | int   | 32                   | Batch size.                                                                                        |
| `imgSize`                               | tuple | (512, 512)           | Target image size.                                                                                 |
| `baseModelString` / `attentionBlockStr` | str   | "ResNet50V2" / "ECA" | Model components.                                                                                  |
| `noOfTrials`                            | int   | 10                   | Number of trials to run.                                                                           |
| `dpi`                                   | int   | 300                  | DPI for saving evaluation results.                                                                 |
| `ensureCuda`                            | bool  | True                 | Set to True to ensure CUDA is available.                                                           |
| `baseDir` / `baseStorageDir`            | str   | see file             | Dataset and experiment output locations.                                                           |

*Notes:* This example uses `RawImageFolder.ToDataFrame()` and orchestrates training/testing/statistics flows via file
constants.

---

### Explain_TF_Pretrained_Attention_Model_from_DataFrame.py

- **Purpose:** Produce TSNE/UMAP visualizations and Grad-CAM style explanations for TF attention models trained from a
  DataFrame.
- **Inputs:** Trained model (.keras/.h5) and dataset folder with Training/Validation/Test splits.
- **Outputs:** TSNE/UMAP plots and CAM visualizations saved to the experiment folder.

#### CLI / Key Parameters

| Flag                  | Type  | Default    | Description                                    |
|-----------------------|:-----:|------------|------------------------------------------------|
| `--model`             |  str  | (required) | Path to trained model.                         |
| `--baseModelString`   |  str  | (required) | Base architecture used in training.            |
| `--attentionBlockStr` |  str  | (required) | Attention block string used in training.       |
| `--dataRoot`          |  str  | Dataset    | Root folder with Training/Validation/Test.     |
| `--expDir`            |  str  | .          | Experiment folder where outputs will be saved. |
| `--imgSize`           |  int  | 512        | Image size.                                    |
| `--batchSize`         |  int  | 16         | Batch size for feature extraction.             |
| `--numUMAP`           |  int  | 1000       | Number of samples for TSNE/UMAP (0 = all).     |
| `--useCAM`            | flag  | False      | Enable CAM visualizations.                     |
| `--numCAM`            |  int  | 32         | Number of CAM images to render.                |
| `--camType`           |  str  | gradcam    | CAM method.                                    |
| `--useGPU`            | flag  | False      | Run CAM on GPU if available.                   |
| `--alpha`             | float | 0.45       | Overlay alpha for heatmaps.                    |
| `--dpi`               |  int  | 720        | DPI for saved figures.                         |

*Notes:* The script builds a DataFrame that matches the training label encoder, ensuring class index consistency.

---

### Machine_Learning_Classification_Pipeline.py

- **Purpose:** Demonstrates an Optuna-based ML pipeline: tuning, testing, trial runs, and SHAP explainability for
  tabular features.
- **Inputs:** CSV feature files.
- **Outputs:** Optuna results, trial metrics, statistical reports, and SHAP visualizations.

#### Configuration (Edit in Script)

| Variable                     | Type | Default / Example | Description                                                                                                |
|------------------------------|:----:|-------------------|------------------------------------------------------------------------------------------------------------|
| `currentPhase`               | str  | "TRAINING"        | Which phases to run ("TRAINING", "TESTING", "TRIALS", "STATISTICS", "REPORTING", "EXPLAINABILITY", "ALL"). |
| `baseDir`                    | str  | path/to/features  | Folder with CSV feature files and where Optuna results live.                                               |
| `targetColumn`               | str  | "Class"           | The target column name in the CSV files.                                                                   |
| `dpi`                        | int  | 300               | DPI for saved figures.                                                                                     |
| `numOfTuningTrials`          | int  | 250               | Number of Optuna trials.                                                                                   |
| `numOfTrials`                | int  | 10                | Number of stability trials.                                                                                |
| `tuningTech`                 | str  | "TPE"             | Sampler technique for Optuna tuning.                                                                       |
| `dropFirstColumn`            | bool | False             | Whether to drop the first column in the dataset.                                                           |
| `dropNaColumns`              | bool | True              | Whether to drop columns with missing values.                                                               |
| `encodeCategorical`          | bool | True              | Whether to encode categorical variables.                                                                   |
| `modelsList` / `scalersList` | list | see file          | Model and preprocessor candidates for tuning.                                                              |

*Notes:* Edit `baseDir` and constants at the top of the file before running.

---

## Deep-Dive Examples with Full Guides

Twenty-two additional self-contained examples demonstrate real-problem workflows (audio segmentation, image QC, spatial
surveillance, causal screening, calibration,
radiomics, document digestion, and more). Unlike the training scripts above, these:

- build synthetic inputs in memory (no downloads, CPU-only, fixed seeds),
- print a stage-by-stage narrative with a final self-audit line (`PASS`/`FAIL`),
- come with a **full companion guide** — real-world problem, theory, a mermaid
  pipeline diagram, an exact API table (signatures *and* return shapes), annotated
  expected output, and the pitfalls the code deliberately encodes.

The guides live in the documentation tree: **[
`source/guides/`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/)**,
one per script, named after it. The complete catalog of all 36 examples with
difficulty ratings, a curriculum map, and suggested study paths is **[
`source/EXAMPLES_GUIDE.md`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/EXAMPLES_GUIDE.md)**.

### Catalog and study paths

The catalog, the mermaid curriculum map, and per-audience study paths live in
[`source/EXAMPLES_GUIDE.md`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/EXAMPLES_GUIDE.md).
Quick orientation:

| Domain                              | Examples (guides in `source/guides/`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
|-------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Multi-helper workflows              | [Image Folder Triage](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Image_Folder_Triage_Workflow.md) · [Audio Event Tagging](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Audio_Event_Tagging_Workflow.md) · [Document Digest](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Document_Digest_Workflow.md) · [Radiomics Screening](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Radiomics_Screening_Workflow.md) · [Video Event Detection](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Video_Event_Detection_Workflow.md) · [Bilingual Corpus](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Bilingual_Corpus_Report_Workflow.md) |
| Audio / video                       | [Audio VAD](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Audio_VAD_Segmentation.md) · [Video Sampling](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Video_Frame_Sampling.md)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| Image QA / retrieval / segmentation | [Image QC](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Image_Quality_Control.md) · [Image Similarity](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Image_Similarity.md) · [Segmentation Evaluation](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Segmentation_Evaluation.md)                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| Text / documents                    | [Text Mining](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Text_Mining.md) · [Arabic Corpus](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Arabic_Corpus.md) · [PDF Forensics](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/PDF_Forensics.md)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| Statistics / evaluation practice    | [Model Comparison](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Model_Comparison_Stats.md) · [Calibration](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Probability_Calibration.md) · [Ensemble Voting](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Ensemble_Voting_Strategies.md)                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| Science workflows                   | [Spatial Clusters](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Spatial_Cluster_Detection.md) · [Metaheuristics](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Metaheuristic_Tuning.md) · [Causal IPW](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Causal_IPW_Effects.md) · [Radiomics](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Radiomics_Feature_Study.md)                                                                                                                                                                                                                                                                                                                             |
| Publication                         | [LaTeX Report](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Latex_Results_Report.md)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |

Every training/deployment script above also has a companion guide in
[`source/guides/`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/) named after it (e.g.
[
`PyTorch_UNet_Segmentation.md`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/PyTorch_UNet_Segmentation.md)).

### Audio_VAD_Segmentation.py

- **Purpose:** Silence-based audio event segmentation (VAD-style): synthesize a
  heart-sound recording, recover the beat windows with `SplitAudio`, render mel
  spectrograms with `ComputeSpectrogram`, and audit that exactly the planted beats are
  recovered.
- **Inputs:** None (synthesizes its own WAV). **Outputs:** console narrative + a
  spectrogram array artifact. **Self-audit:** both recovered windows must overlap the
  planted beats.
- **Example run:** `python -m HMB.Examples.Audio_VAD_Segmentation`
- **Full guide:** [
  `docs/guides/Audio_VAD_Segmentation.md`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Audio_VAD_Segmentation.md)

### Image_Quality_Control.py

- **Purpose:** Batch image QC before training: score a synthetic tile archive (clean +
  blurred / JPEG-crushed / exposure-failed / noisy / upscaled variants) against a clean
  reference with SSIM and route each tile to PASS / REVIEW / REJECT.
- **Inputs:** None (synthesizes the tiles). **Outputs:** QC table + verdict summary. **Self-audit:** clean tiles pass
  and harsh degradations reject.
- **Example run:** `python -m HMB.Examples.Image_Quality_Control`
- **Full guide:** [
  `docs/guides/Image_Quality_Control.md`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Image_Quality_Control.md)

### Segmentation_Evaluation.py

- **Purpose:** Evaluate three flawed segmentation predictions (eroded, boundary-jittered,
  hole-riddled) beyond a single Dice score using the metrics table, Hausdorff distance,
  and boundary F1 — showing how identical-looking Dice values hide different failures.
- **Inputs:** None (synthetic masks). **Outputs:** metric comparison table. **Self-audit:** high-Dice masks separate in
  Hausdorff; the eroded mask is worst.
- **Example run:** `python -m HMB.Examples.Segmentation_Evaluation`
- **Full guide:** [
  `docs/guides/Segmentation_Evaluation.md`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Segmentation_Evaluation.md)

### Image_Similarity.py

- **Purpose:** Perceptual near-duplicate search: rank five candidates (copy, rotated,
  JPEG-crushed, brightened, noise) against a master with SSIM, mutual information,
  perceptual hash, and ORB matching — and see where the metric families disagree.
- **Inputs:** None (synthetic images). **Outputs:** metric matrix + SSIM ranking. **Self-audit:** the exact copy ranks
  first and noise last.
- **Example run:** `python -m HMB.Examples.Image_Similarity`
- **Full guide:** [
  `docs/guides/Image_Similarity.md`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Image_Similarity.md)

### Text_Mining.py

- **Purpose:** The classic text-mining chain over a planted 3-topic news corpus:
  sentence/word tokenization, frequency keywords, extractive summarization, named
  entities, and same-topic vs cross-topic similarity.
- **Inputs:** None (corpus is embedded). **Outputs:** stage narrative + keyword/entity
  lists. **Self-audit:** planted topical keywords recovered; same-topic similarity
  beats cross-topic.
- **Example run:** `python -m HMB.Examples.Text_Mining`
- **Full guide:** [
  `docs/guides/Text_Mining.md`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Text_Mining.md)

### Arabic_Corpus.py

- **Purpose:** The Arabic normalization chain over a Modern Standard Arabic news
  corpus: cleaning, diacritics/elongation/hamza normalization, Arabic-Indic digit
  conversion, stop-word removal — each stage audited.
- **Inputs:** None (corpus is embedded). **Outputs:** canonical forms, ratios, token
  counts. **Self-audit:** four orthographic variants collapse to one form; digits
  convert; stop-words shrink the tokens.
- **Example run:** `python -m HMB.Examples.Arabic_Corpus`
- **Full guide:** [
  `docs/guides/Arabic_Corpus.md`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Arabic_Corpus.md)

### PDF_Forensics.py

- **Purpose:** Document triage loop: build a two-page PDF, count pages, extract
  metadata and a planted study ID by regex, watermark for review, split per page,
  and merge the fragments back.
- **Inputs:** None (builds its own PDFs). **Outputs:** PDF artifacts in a scratch
  folder. **Self-audit:** the page count survives every step of the round trip.
- **Example run:** `python -m HMB.Examples.PDF_Forensics`
- **Full guide:** [
  `docs/guides/PDF_Forensics.md`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/PDF_Forensics.md)

### Video_Frame_Sampling.py

- **Purpose:** Sampling-policy comparison over a synthetic clip: strided, capped, and
  explicit-index frame extraction plus time-based probes, with a physical audit that
  the moving object's displacement is recovered.
- **Inputs:** None (writes its own 96-frame clip). **Outputs:** sampled frame counts,
  displacement audit, a re-synthesized thumbnail video. **Self-audit:** all three
  sampling counts exact and the object moves between probes.
- **Example run:** `python -m HMB.Examples.Video_Frame_Sampling`
- **Full guide:** [
  `docs/guides/Video_Frame_Sampling.md`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Video_Frame_Sampling.md)

### Spatial_Cluster_Detection.py

- **Purpose:** Outbreak-surveillance workflow on a 400-tile grid with a planted
  5-tile cluster: build the spatial graph, compute Moran's I, recover the foci with
  the high-risk detector, and simulate a diffusion step.
- **Inputs:** None (synthetic field). **Outputs:** graph size, Moran's I, detected
  foci. **Self-audit:** Moran's I flags clustering and the detector recovers exactly
  the planted tiles.
- **Example run:** `python -m HMB.Examples.Spatial_Cluster_Detection`
- **Full guide:** [
  `docs/guides/Spatial_Cluster_Detection.md`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Spatial_Cluster_Detection.md)

### Metaheuristic_Tuning.py

- **Purpose:** Compare simulated annealing, particle swarm, grey wolf, and differential
  evolution on the Rastrigin benchmark with honest per-family budgets, then plot the
  convergence curves.
- **Inputs:** None (benchmark is analytic). **Outputs:** best-value table + ranking +
  a convergence-curve image. **Self-audit:** every optimizer lands near the global
  minimum and the plot is written.
- **Example run:** `python -m HMB.Examples.Metaheuristic_Tuning`
- **Full guide:** [
  `docs/guides/Metaheuristic_Tuning.md`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Metaheuristic_Tuning.md)

### Model_Comparison_Stats.py

- **Purpose:** The correct model-comparison protocol on paired folds: paired t-test
  and Wilcoxon vs a reference model, Benjamini-Hochberg correction, Cohen's d_z
  effect sizes, and a descriptive table.
- **Inputs:** None (simulated 5-model x 10-fold study). **Outputs:** comparison table
  with p-values, effect sizes, corrected decisions. **Self-audit:** the planted gap is
  detected and the planted tie is respected after correction.
- **Example run:** `python -m HMB.Examples.Model_Comparison_Stats`
- **Full guide:** [
  `docs/guides/Model_Comparison_Stats.md`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Model_Comparison_Stats.md)

### Probability_Calibration.py

- **Purpose:** Diagnose and repair classifier over-confidence: fit temperature and
  Platt calibrators on a calibration split, audit region-wise ECE and multiclass
  Brier on held-out data, cross-check with equal-width ECE, and plot the reliability
  diagram.
- **Inputs:** None (synthetic over-confident logits). **Outputs:** calibration table +
  reliability-diagram PDF. **Self-audit:** both ECE and Brier improve on held-out data.
- **Example run:** `python -m HMB.Examples.Probability_Calibration`
- **Full guide:** [
  `docs/guides/Probability_Calibration.md`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Probability_Calibration.md)

### Causal_IPW_Effects.py

- **Purpose:** Make confounding visible: a synthetic observational study where the
  naive contrast is biased by indication; run the per-feature IPW scan and compare
  with the naive estimate against a planted ground-truth coefficient.
- **Inputs:** None (simulated cohort). **Outputs:** naive vs IPW effects per column. **Self-audit:** IPW beats the naive
  estimate, nuisance columns stay near zero, and
  the causal column ranks first.
- **Example run:** `python -m HMB.Examples.Causal_IPW_Effects`
- **Full guide:** [
  `docs/guides/Causal_IPW_Effects.md`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Causal_IPW_Effects.md)

### Ensemble_Voting_Strategies.py

- **Purpose:** Five voting strategies (majority, average, soft, confidence-weighted,
  Borda) on a planted committee with two noise voters — measuring which strategies
  use confidence information and which drown in noise.
- **Inputs:** None (simulated committee). **Outputs:** per-strategy accuracy table +
  ranking. **Self-audit:** confidence-aware strategies beat majority and everything
  beats chance.
- **Example run:** `python -m HMB.Examples.Ensemble_Voting_Strategies`
- **Full guide:** [
  `docs/guides/Ensemble_Voting_Strategies.md`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Ensemble_Voting_Strategies.md)

### Radiomics_Feature_Study.py

- **Purpose:** Extract first-order, GLCM texture, and shape radiomic features over
  synthetic lesion phantoms with a planted heterogeneity signal, rank them by
  standardized contrast, and audit single-feature separability.
- **Inputs:** None (synthetic phantoms). **Outputs:** feature ranking + a single-feature
  AUC. **Self-audit:** the top feature is a GLCM texture feature with AUC >= 0.9.
- **Example run:** `python -m HMB.Examples.Radiomics_Feature_Study`
- **Full guide:** [
  `docs/guides/Radiomics_Feature_Study.md`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Radiomics_Feature_Study.md)

### Latex_Results_Report.py

- **Purpose:** Turn a benchmark results dictionary into publication-ready LaTeX:
  uniformly formatted numbers, a multi-metric results table, and an auto-generated
  macros file the paper can `\input`.
- **Inputs:** None (embedded benchmark). **Outputs:** `benchmark_table.tex` +
  `generated_macros.tex`. **Self-audit:** all methods present, table structure valid,
  and the flagship macro encodes the exact winning value.
- **Example run:** `python -m HMB.Examples.Latex_Results_Report`
- **Full guide:** [
  `docs/guides/Latex_Results_Report.md`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Latex_Results_Report.md)

---

### Image_Folder_Triage_Workflow.py

- **Purpose:** End-to-end image-folder triage: os-walk with the canonical suffix
  whitelist, no-reference quality scoring (`ComputeImageQualityMetrics`), rule-based
  PASS/REVIEW verdicts for blur / over-exposure / noise, and KMeans style clustering
  of the accepted images by quality fingerprint.
- **Inputs:** None (synthesizes an 18-image archive with two styles and six planted
  defects). **Outputs:** the triage table, review queue, and per-image style clusters. **Self-audit:** all six planted
  defects flagged for REVIEW and the two visual styles
  cluster exactly by parity.
- **Example run:** `python -m HMB.Examples.Image_Folder_Triage_Workflow`
- **Full guide:** [
  `docs/guides/Image_Folder_Triage_Workflow.md`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Image_Folder_Triage_Workflow.md)

### Audio_Event_Tagging_Workflow.py

- **Purpose:** Turn a folder of sound clips into a trainable descriptor table:
  silence-segment each clip, extract per-event spectral descriptors (centroid,
  bandwidth, ZCR), test family separation with the Mann-Whitney U test, and tag each
  event by nearest family mean.
- **Inputs:** None (synthesizes two clip families: low thumps vs high chimes). **Outputs:** the descriptor table, the
  separation test, and the tagging accuracy. **Self-audit:** separation p < 0.01 and 100% tagging accuracy.
- **Example run:** `python -m HMB.Examples.Audio_Event_Tagging_Workflow`
- **Full guide:** [
  `docs/guides/Audio_Event_Tagging_Workflow.md`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Audio_Event_Tagging_Workflow.md)

### Document_Digest_Workflow.py

- **Purpose:** Document intake loop: build/read a PDF's text layer, mine planted facts (study ID, sites, dates, counts)
  with patterns, mine the semantic layer (keywords, named entities), and re-emit a digest PDF whose text layer is
  re-read to
  verify the facts round-tripped.
- **Inputs:** None (builds its own source report). **Outputs:** the digest PDF plus
  the mined-facts narrative. **Self-audit:** every planted fact recovered AND present
  in the digest's text layer.
- **Example run:** `python -m HMB.Examples.Document_Digest_Workflow`
- **Full guide:** [
  `docs/guides/Document_Digest_Workflow.md`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Document_Digest_Workflow.md)

### Radiomics_Screening_Workflow.py

- **Purpose:** The post-extraction study: per-feature screening with Mann-Whitney U,
  redundancy detection with Pearson correlation, and phenotype recovery with KMeans —
  run in that order on a two-phenotype phantom cohort.
- **Inputs:** None (20 synthetic lesions: smooth vs textured). **Outputs:** the
  screening table, the redundancy finding, and the cluster-partition check. **Self-audit:** best feature p < 0.01,
  redundancy |r| > 0.9 detected, and KMeans
  recovers the phenotype partition.
- **Example run:** `python -m HMB.Examples.Radiomics_Screening_Workflow`
- **Full guide:** [
  `docs/guides/Radiomics_Screening_Workflow.md`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Radiomics_Screening_Workflow.md)

### Video_Event_Detection_Workflow.py

- **Purpose:** Find *when* something happens: sample a clip strided, build a temporal
  median background reference, detect the event window from the bimodal SSIM series,
  and quantify it with descriptive statistics.
- **Inputs:** None (writes a 144-frame clip with a passing object). **Outputs:** the
  detected event window, the event-sample count, and the SSIM descriptive stats. **Self-audit:** the detected window
  overlaps the object's true passage, with quiet
  frames clean.
- **Example run:** `python -m HMB.Examples.Video_Event_Detection_Workflow`
- **Full guide:** [
  `docs/guides/Video_Event_Detection_Workflow.md`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Video_Event_Detection_Workflow.md)

### Bilingual_Corpus_Report_Workflow.py

- **Purpose:** Handle a mixed English/Arabic corpus correctly: route every document
  by measured Arabic character ratio, clean the Arabic branch through the full
  normalization chain (with a variant-collapse check), mine the English branch (keywords + pair similarities), and
  report per-branch statistics.
- **Inputs:** None (6-document bilingual corpus). **Outputs:** routing decisions,
  variant canonicalization, keyword rankings, and branch statistics. **Self-audit:**
  routing 6/6 correct, Arabic variants collapse to one form, and topical keywords
  outrank generic tokens.
- **Example run:** `python -m HMB.Examples.Bilingual_Corpus_Report_Workflow`
- **Full guide:** [
  `docs/guides/Bilingual_Corpus_Report_Workflow.md`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/source/guides/Bilingual_Corpus_Report_Workflow.md)

---

## Platform Wrappers

- **Windows wrappers:** `HMB/Examples/BAT Files/` — run from repository root with `call`.
- **POSIX wrappers:** `HMB/Examples/SH Files/` — run on Linux/macOS.

## Tips and Best Practices

- Inspect each example's top-level docstring: many scripts provide `argparse` help and usage examples.
- Use small synthetic datasets for fast smoke tests before full runs — this saves time and GPU costs.
- Keep outputs in dedicated `outputs/` or experiment folders and avoid writing checkpoints into source directories.
- When in doubt, run the script with `--help` to confirm live flags and default values.

## Troubleshooting (Common Issues)

- **"File not found" or missing datasets:** Verify that file paths and dataset folder names match the flags you passed.
- **CUDA / device errors:** Ensure your PyTorch/TensorFlow installation matches your CUDA driver and toolkit. Use
  `--device cpu` to test CPU-only runs.
- **Permission errors when writing outputs:** Create the output folder manually or run with an account that has write
  permission for the target folder.

## Contributing and Help

- Please read `CONTRIBUTING.md` for how to propose changes and submit pull requests.
- If you find a bug in an example, update the example script and the CLI table in this README so users have the correct
  guidance.

## License

This repository is licensed under the MIT license. See the top-level `LICENSE` file for details.

## Links

Helpful links and references:

- **Documentation (built):** https://hmb-helpers-package.readthedocs.io/en/latest/
- **Project homepage / top-level README:** ../../README.md
- **Contributing guidelines:** ../../CONTRIBUTING.md
- **License:** ../../LICENSE
- **PyPI package page:** https://pypi.org/project/hmb-helpers/

If you need to report a bug or request a feature, please consult `CONTRIBUTING.md` and open an issue using the project's
issue tracker (see the top-level README for the repository URL).
