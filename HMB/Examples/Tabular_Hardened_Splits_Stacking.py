r'''
Example: leakage-safe tabular preparation + trained stacking.

This example walks through the split-then-fit protocol on a synthetic
imbalanced corpus: raw row indices are partitioned first (label-stratified
or group-aware), the column screen / median imputer / normalizer are fitted
on the TRAINING rows only, and two heterogeneous base learners (a
class-balanced LightGBM and the residual 1-D CNN) are fused by the trained
ridge-stacking meta-learner, then calibrated with the fitted temperature
scaler. Run: python -m HMB.Examples.Tabular_Hardened_Splits_Stacking

'''

# Import the numpy library.
import numpy as np

# Import the tabular data hygiene utilities.
from HMB.DatasetsHelper import PrepareHardenedSplits, CountDuplicateRows
# Import the class-balanced LightGBM learner.
from HMB.MachineLearningHelper import LightGBMClassBalancedLearner
# Import the calibration diagnostics.
from HMB.PerformanceMetrics import ComputeMulticlassBrierScore, ComputeRegionWiseEce
# Import the residual 1-D CNN and the zoo factory.
from HMB.PyTorchTabularModelsZoo import GetModel
# Import the class-balanced training loop and the unified accessor.
from HMB.PyTorchTrainingPipeline import TrainClassBalancedLearner, PredictLearnerProba
# Import the trained stacking meta-learner.
from HMB.VotingHelper import RidgeStackingMetaLearner


def Main():
  r'''Run the example end-to-end.'''
  # Build a synthetic imbalanced 3-class corpus with decoy features.
  rng = np.random.default_rng(42)
  # Resolve the corpus size.
  numSamples = 900
  # Draw the informative block: three well-separated Gaussian clusters.
  y = rng.choice([0, 1, 2], size=numSamples, p=[0.7, 0.2, 0.1])
  # Draw the class means in the first three coordinates.
  classMeans = np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]])
  # Draw the informative features around the class means.
  X = classMeans[y] + rng.normal(0, 0.6, size=(numSamples, 3))
  # Append seven noisy decoy features and one constant column.
  X = np.concatenate([X, rng.normal(0, 1, size=(numSamples, 7)), np.ones((numSamples, 1))], axis=1)
  # Inject some missing entries and infinities the screen/imputer must handle.
  X[rng.integers(0, numSamples, 40), 3] = np.nan
  X[rng.integers(0, numSamples, 10), 5] = np.inf

  # Audit duplicates before splitting (the classic silent leakage channel).
  duplicates = CountDuplicateRows(X, y)
  print(f"Duplicates: {duplicates['numDuplicates']} / {duplicates['numRows']} rows")

  # Prepare leakage-safe splits: screen, imputer, and normalizer fitted on train only.
  prepared = PrepareHardenedSplits(X, y, ratios=(0.7, 0.15, 0.15), seed=42)
  # Read the three partitions.
  (xTrain, yTrain), (xVal, yVal), (xTest, yTest) = prepared["splits"]["train"], prepared["splits"]["val"], \
    prepared["splits"]["test"]
  # Report the split sizes and the screen decisions.
  print(f"Splits: train={xTrain.shape}, val={xVal.shape}, test={xTest.shape}")
  print(f"Dropped constant/degenerate columns: {prepared['screen']['droppedIndices'].tolist()}")

  # Train the class-balanced LightGBM base learner.
  numClasses = 3
  lgbmLearner = LightGBMClassBalancedLearner(numClasses=numClasses).Fit(xTrain, yTrain)
  # Collect the LightGBM probabilities on every partition.
  lgbmProba = {"train": lgbmLearner.PredictProba(xTrain), "val": lgbmLearner.PredictProba(xVal),
               "test" : lgbmLearner.PredictProba(xTest)}

  # Train the residual 1-D CNN base learner with the class-balanced objective.
  cnnModel = GetModel("ResidualCNN1D", inputSize=xTrain.shape[1], numClasses=numClasses)
  # Train with the combined class-balanced CE + supervised-contrastive objective.
  TrainClassBalancedLearner(cnnModel, xTrain, yTrain, numEpochs=5, batchSize=128)
  # Collect the CNN probabilities through the unified accessor.
  cnnProba = {"train": PredictLearnerProba(cnnModel, xTrain), "val": PredictLearnerProba(cnnModel, xVal),
              "test" : PredictLearnerProba(cnnModel, xTest)}

  # Stack the base-learner probability blocks and fuse them with the trained meta-learner.
  stackedTrain = np.concatenate([lgbmProba["train"], cnnProba["train"]], axis=1)
  stackedVal = np.concatenate([lgbmProba["val"], cnnProba["val"]], axis=1)
  stackedTest = np.concatenate([lgbmProba["test"], cnnProba["test"]], axis=1)
  # Fit the ridge-stacking meta-learner on the training rows.
  metaLearner = RidgeStackingMetaLearner(numClasses=numClasses)
  # Run the deterministic eta search and the final fit.
  metaLearner.Fit(stackedTrain, yTrain)
  # Fit the post-fusion temperature calibrator on the validation rows.
  metaLearner.FitCalibrator(stackedVal, yVal)
  # Read the selected ridge strength.
  print(f"Selected ridge eta: {metaLearner.optimalEta:.4g}")

  # Evaluate the fused system on the held-out test partition.
  fusedProba = metaLearner.PredictProba(stackedTest)
  # Compute the test accuracy.
  testAcc = float(np.mean(np.argmax(fusedProba, axis=1) == yTest))
  # Compute the multiclass Brier score.
  testBrier = ComputeMulticlassBrierScore(yTest, fusedProba)
  # Compute the region-wise calibration decomposition.
  regionReport = ComputeRegionWiseEce(fusedProba, yTest)
  # Report the fused system quality.
  print(f"Fused test accuracy: {testAcc:.4f}")
  print(f"Fused test multiclass Brier: {testBrier:.4f}")
  # Report the per-region calibration summary.
  for regionName, region in regionReport.items():
    # Print the region row.
    print(f" {regionName}: rows={region['NumRows']}, ece={region['Ece']:.4f}, acc={region['RegionAccuracy']:.4f}")


if (__name__ == "__main__"):
  # Run the example.
  Main()
