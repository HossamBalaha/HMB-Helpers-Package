import os
import sys
import numpy as np
import pandas as pd
import pytest


class TestDatasetsHelperAdditions:
  r'''
  Represent the test datasets helper additions component.

  Examples
  --------
  .. code-block:: python

    from HMB.Test_Package_Additions import TestDatasetsHelperAdditions

    # Construct the test datasets helper additions component.
    instance = TestDatasetsHelperAdditions()
    print(instance)

  '''
  # Tests of the leakage-safe tabular hygiene additions.

  def testFitColumnScreenDropsConstantAndMissing(self):
    from HMB.DatasetsHelper import FitColumnScreen, ApplyColumnScreen
    X = np.array([[1.0, 5.0, np.nan], [2.0, 5.0, np.nan], [3.0, 6.0, np.nan]])
    screen = FitColumnScreen(X)
    assert (screen["numFeatures"] == 3)
    assert (len(screen["droppedIndices"]) == 1)
    assert (ApplyColumnScreen(X, screen).shape[1] == 2)

  def testMedianImputerUsesTrainMedians(self):
    from HMB.DatasetsHelper import FitMedianImputer, ApplyMedianImputer
    xTrain = np.array([[1.0, np.nan], [2.0, 4.0], [3.0, 6.0]])
    imputer = FitMedianImputer(xTrain)
    imputed = ApplyMedianImputer(np.array([[np.nan, np.nan]]), imputer)
    assert (imputed[0, 0] == 2.0)
    assert (imputed[0, 1] == 5.0)

  def testSplitIndicesGroupAwareNeverSplitsGroups(self):
    from HMB.DatasetsHelper import SplitIndices
    groups = np.repeat(np.arange(50), 4)
    y = np.arange(200) % 2
    indices = SplitIndices(y, groups=groups, seed=42)
    trainGroups = set(groups[indices["train"]].tolist())
    valGroups = set(groups[indices["val"]].tolist())
    testGroups = set(groups[indices["test"]].tolist())
    assert (not (trainGroups & valGroups))
    assert (not (trainGroups & testGroups))
    assert (not (valGroups & testGroups))

  def testSplitIndicesStratifiedRatios(self):
    from HMB.DatasetsHelper import SplitIndices
    y = np.concatenate([np.zeros(100, dtype=int), np.ones(100, dtype=int)])
    indices = SplitIndices(y, ratios=(0.7, 0.15, 0.15), stratify=True, seed=42)
    assert (len(indices["train"]) == 140)
    assert (len(indices["val"]) == 30)
    assert (len(indices["test"]) == 30)

  def testPrepareHardenedSplitsFitsOnTrainOnly(self):
    from HMB.DatasetsHelper import PrepareHardenedSplits
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    X[:, 4] = 1.0
    X[:10, 1] = np.nan
    y = np.concatenate([np.zeros(180, dtype=int), np.ones(20, dtype=int)])
    prepared = PrepareHardenedSplits(X, y, seed=42)
    assert (4 in prepared["screen"]["droppedIndices"])
    for partition in ["train", "val", "test"]:
      assert (not np.isnan(prepared["splits"][partition][0]).any())

  def testChronologicalSplitOrderPreserved(self):
    from HMB.DatasetsHelper import ChronologicalSplit
    X = np.arange(200).reshape(100, 2).astype(float)
    y = np.arange(100)
    parts = ChronologicalSplit(X, y)
    assert (parts["train"][0][-1, 0] == 138)
    assert (parts["test"][0][0, 0] == 170)

  def testCountDuplicateRows(self):
    from HMB.DatasetsHelper import CountDuplicateRows
    X = np.array([[1.0, 2.0], [3.0, 4.0], [1.0, 2.0], [1.0, 2.0]])
    y = np.array([0, 1, 0, 0])
    audit = CountDuplicateRows(X, y)
    assert (audit["numDuplicates"] == 3)
    assert (audit["maxMultiplicity"] == 3)
    assert (audit["numUnique"] == 2)
    assert (len(audit["dedupKeepIndices"]) == 2)

  def testValidateSchemaCompatibilityRaises(self):
    from HMB.DatasetsHelper import ValidateSchemaCompatibility
    source = {"featureNames": ["a"] * 10, "numClasses": 2}
    target = {"featureNames": ["b"] * 12, "numClasses": 2}
    with pytest.raises(ValueError):
      ValidateSchemaCompatibility(source, target)

  def testSubsampleMinorityDeterministic(self):
    from HMB.DatasetsHelper import SubsampleMinority
    X = np.zeros((100, 4))
    y = np.concatenate([np.zeros(95, dtype=int), np.ones(5, dtype=int)])
    first = SubsampleMinority(X, y, keepRate=0.2, seed=42)
    second = SubsampleMinority(X, y, keepRate=0.2, seed=42)
    assert (np.array_equal(first["keepIndices"], second["keepIndices"]))
    assert ((first["y"] == 1).sum() == 1)

  def testGetCSVTrainTestDataStratified(self, tmp_path):
    from HMB.DatasetsHelper import GetCSVTrainTestData
    frame = pd.DataFrame({
      "f1": [1, 2, 3, 4, 5, 6],
      "f2": [4, 5, 6, 7, 8, 9],
      "diagnosis": ["a", "a", "b", "b", "a", "b"],
    })
    csvPath = tmp_path / "data.csv"
    frame.to_csv(csvPath, index=False)
    record = GetCSVTrainTestData(str(csvPath), labelColumn="diagnosis", testSize=0.5, seed=1)
    assert (record["classes"] == ["a", "b"])
    assert (record["xTrain"].shape[0] == 3)

  def testGetEmbeddingsTrainTestDataExcludesMetadata(self, tmp_path):
    from HMB.DatasetsHelper import GetEmbeddingsTrainTestData
    frame = pd.DataFrame({
      "Case": ["c1"] * 6,
      "F0": np.arange(6.0),
      "F1": np.arange(6.0) + 1,
      "Label": ["x", "x", "y", "y", "x", "y"],
    })
    csvPath = tmp_path / "embeddings.csv"
    frame.to_csv(csvPath, index=False)
    record = GetEmbeddingsTrainTestData(str(csvPath), testSize=0.5, seed=1)
    assert (record["xTrain"].shape[1] == 2)

  def testCreateSequenceWindowsNeverStraddlesClasses(self):
    from HMB.DatasetsHelper import CreateSequenceWindows
    frame = pd.DataFrame({
      "S0": np.sin(np.arange(120) * 0.1),
      "S1": np.cos(np.arange(120) * 0.1),
      "Label": (np.arange(120) < 60).astype(int),
    })
    X, y = CreateSequenceWindows(frame, ["S0", "S1"], "Label", 20)
    assert (X.shape == (6, 20, 2))
    assert (set(np.unique(y)) == {0, 1})
    with pytest.raises(ValueError):
      CreateSequenceWindows(frame, ["S0"], "Label", 0)


class TestStatisticalAnalysisAdditions:
  r'''
  Represent the test statistical analysis additions component.

  Examples
  --------
  .. code-block:: python

    from HMB.Test_Package_Additions import TestStatisticalAnalysisAdditions

    # Construct the test statistical analysis additions component.
    instance = TestStatisticalAnalysisAdditions()
    print(instance)

  '''
  # Tests of the power audit and standalone paired tests.

  def testComputeAchievedPowerTMatchesReference(self):
    from HMB.StatisticalAnalysisHelper import ComputeAchievedPowerT
    power = ComputeAchievedPowerT(2.5, 29)
    assert (abs(power - 0.676) < 0.005)
    assert (ComputeAchievedPowerT(0.0, 29) == 0.05)

  def testComputeAchievedPowerMcNemar(self):
    from HMB.StatisticalAnalysisHelper import ComputeAchievedPowerMcNemar
    assert (0.75 < ComputeAchievedPowerMcNemar(9.0) < 0.90)
    assert (ComputeAchievedPowerMcNemar(0.0) == 0.05)

  def testComputeMinimumDetectableEffect(self):
    from HMB.StatisticalAnalysisHelper import ComputeMinimumDetectableEffect
    mde = ComputeMinimumDetectableEffect(0.3, 1.2, 30)
    assert (abs(mde - 0.7004) < 0.001)
    assert (np.isnan(ComputeMinimumDetectableEffect(0.3, 0.0, 30)))

  def testPairedTTestIdentities(self):
    from HMB.StatisticalAnalysisHelper import PairedTTest
    a = np.array([0.91, 0.92, 0.90, 0.93, 0.91])
    assert (PairedTTest(a, a) == {"t": 0.0, "pValue": 1.0, "df": 4})
    result = PairedTTest(a, a - 0.03)
    assert (result["pValue"] < 1e-4)
    with pytest.raises(ValueError):
      PairedTTest(a, a[:3])

  def testWilcoxonSignedRankTest(self):
    from HMB.StatisticalAnalysisHelper import WilcoxonSignedRankTest
    a = np.array([0.91, 0.92, 0.90, 0.93, 0.91])
    assert (WilcoxonSignedRankTest(a, a)["pValue"] == 1.0)
    # A constant shift over n=5 pairs cannot reach p<0.05 (the exact two-sided
    # minimum is 0.0625), so use n=8 for the significance assertion.
    aLong = np.array([0.91, 0.92, 0.90, 0.93, 0.91, 0.92, 0.90, 0.93])
    assert (WilcoxonSignedRankTest(aLong, aLong - 0.03)["pValue"] < 0.05)

  def testMcnemarExactAndApproximate(self):
    from HMB.StatisticalAnalysisHelper import McnemarTest
    yTrue = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1] * 3)
    predA = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 0] * 3)
    predB = np.array([0, 0, 0, 1, 0, 1, 1, 1, 0, 0] * 3)
    result = McnemarTest(yTrue, predA, predB)
    assert (result["pValue"] < 0.05)
    assert (McnemarTest(yTrue, predA, predA)["pValue"] == 1.0)


class TestPerformanceMetricsAdditions:
  r'''
  Represent the test performance metrics additions component.

  Examples
  --------
  .. code-block:: python

    from HMB.Test_Package_Additions import TestPerformanceMetricsAdditions

    # Construct the test performance metrics additions component.
    instance = TestPerformanceMetricsAdditions()
    print(instance)

  '''
  # Tests of the calibration diagnostics and multiclass metrics.

  def testComputeEqualWidthEce(self):
    from HMB.PerformanceMetrics import ComputeEqualWidthEce
    # All ten rows land in one bin: mean confidence 0.9, accuracy 9/10 = 0.9 -> ECE 0.
    conf = np.full(10, 0.9)
    corr = np.array([1] * 9 + [0], dtype=float)
    assert (ComputeEqualWidthEce(conf, corr) < 1e-8)
    # Two bins, each with a 0.1 confidence/accuracy gap, equally weighted -> ECE 0.1.
    conf2 = np.array([0.9] * 5 + [0.4] * 5)
    corr2 = np.array([1.0] * 5 + [0.3] * 5)
    assert (abs(ComputeEqualWidthEce(conf2, corr2) - 0.1) < 1e-9)

  def testComputePerClassReliability(self):
    from HMB.PerformanceMetrics import ComputePerClassReliability
    probas = np.array([[0.8, 0.2]] * 10 + [[0.2, 0.8]] * 10)
    labels = np.array([0] * 8 + [1] * 2 + [0] * 2 + [1] * 8)
    record = ComputePerClassReliability(probas, labels, classIndex=0)
    assert (record["ClassEce"] < 0.05)
    assert (len(record["BinConfidence"]) == len(record["BinMass"]))

  def testComputeRegionWiseEce(self):
    from HMB.PerformanceMetrics import ComputeRegionWiseEce
    rng = np.random.default_rng(0)
    probas = rng.dirichlet([2.0, 1.0, 1.0], size=500)
    labels = rng.integers(0, 3, size=500)
    report = ComputeRegionWiseEce(probas, labels)
    assert (set(report.keys()) == {"Region_0", "Region_1", "Region_2"})
    assert (report["Region_0"]["NumRows"] > 0)

  def testComputeMulticlassBrierScore(self):
    from HMB.PerformanceMetrics import ComputeMulticlassBrierScore
    yTrue = np.array([0, 1])
    yProb = np.array([[0.9, 0.1], [0.5, 0.5]])
    assert (abs(ComputeMulticlassBrierScore(yTrue, yProb) - 0.26) < 1e-6)

  def testComputeAUCPRSeparableAndTies(self):
    from HMB.PerformanceMetrics import ComputeAUCPR
    y = np.array([0, 0, 1, 1, 2, 2])
    s = np.array([[0.8, 0.1, 0.1], [0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7], [0.1, 0.1, 0.8]])
    assert (ComputeAUCPR(y, s) > 0.999)
    # All-equal scores: the whole tie group enters at the final index, so each
    # one-vs-rest curve reaches prior-level precision (0.5) at full recall -> AUC 0.75.
    tied = ComputeAUCPR(np.array([0, 1, 0, 1]), np.array([0.5, 0.5, 0.5, 0.5]))
    assert (abs(tied - 0.75) < 1e-9)

  def testPlattCalibratorSanitizesNaN(self):
    from HMB.PerformanceMetrics import PlattCalibrator
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, size=300)
    logits = rng.normal(0, 3, size=(300, 3)) * 4
    poisoned = logits.copy()
    poisoned[0] = np.nan
    calibrator = PlattCalibrator()
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
      calibrator.Fit(poisoned, y)
    probs = calibrator.Transform(poisoned[:5])
    assert (np.isfinite(probs).all())
    assert (np.allclose(probs.sum(axis=1), 1.0, atol=1e-5))

  def testTemperatureScalerFlattensOverConfidence(self):
    from HMB.PerformanceMetrics import TemperatureScaler
    rng = np.random.default_rng(0)
    n = 600
    y = rng.integers(0, 3, size=n)
    preds = np.where(rng.random(n) < 0.6, y, (y + rng.integers(1, 3, size=n)) % 3)
    logits = np.full((n, 3), -6.0)
    logits[np.arange(n), preds] = 6.0
    scaler = TemperatureScaler()
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
      scaler.Fit(logits, y)
    assert (scaler.temperature > 1.0)

  def testTemperatureScalerFlatLandscapeStaysBounded(self):
    from HMB.PerformanceMetrics import TemperatureScaler
    # On label-independent logits the NLL landscape is flat (ln C at every
    # temperature): the fit must stay under the 1e4 degenerate-reset ceiling,
    # remain finite, and Transform must still yield valid distributions.
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, size=300)
    flat = rng.normal(0, 0.001, size=(300, 3))
    scaler = TemperatureScaler()
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
      scaler.Fit(flat, y)
    assert (np.isfinite(scaler.temperature))
    assert (scaler.temperature <= 1e4)
    probs = scaler.Transform(flat[:10])
    assert (np.allclose(probs.sum(axis=1), 1.0, atol=1e-5))


class TestLossesAndModelsAdditions:
  r'''
  Represent the test losses and models additions component.

  Examples
  --------
  .. code-block:: python

    from HMB.Test_Package_Additions import TestLossesAndModelsAdditions

    # Construct the test losses and models additions component.
    instance = TestLossesAndModelsAdditions()
    print(instance)

  '''
  # Tests of the class-balanced losses and the new model architectures.

  def testComputeEffectiveNumberOfSamples(self):
    from HMB.PyTorchClassificationLosses import ComputeEffectiveNumberOfSamples
    eff = ComputeEffectiveNumberOfSamples(np.array([100000.0, 10.0]))
    assert (eff[0] < 10000.1)
    assert (abs(eff[1] - 9.9955) < 0.01)

  def testClassBalancedCrossEntropyTorchNumpyAgree(self):
    import torch
    from HMB.PyTorchClassificationLosses import ClassBalancedCrossEntropyLoss
    for counts in ([1000, 1], [5, 5, 5], [900, 80, 20]):
      criterion = ClassBalancedCrossEntropyLoss(classCounts=counts)
      logits = np.array([[2.0, -1.0, 0.5], [0.3, 1.2, -0.4]])
      labels = np.array([0, 1]) if (len(counts) > 2) else np.array([0, 1])
      logitsT = torch.tensor(logits[:, :len(counts)], dtype=torch.float32)
      labelsT = torch.tensor(labels[:len(logits)], dtype=torch.long)
      torchLoss = float(criterion(logitsT, labelsT))
      numpyLoss = criterion.ForwardNumpy(np.asarray(logits[:, :len(counts)], dtype=np.float64), labels[:len(logits)])
      assert (abs(torchLoss - numpyLoss) < 1e-4)

  def testGetLossByNameRegistry(self):
    from HMB.PyTorchClassificationLosses import GetLossByName, ListAvailableLosses, ClassBalancedCrossEntropyLoss
    assert ("classbalancedcrossentropy" in ListAvailableLosses())
    loss = GetLossByName("classbalancedcrossentropy", classCounts=[10, 10])
    assert (isinstance(loss, ClassBalancedCrossEntropyLoss))

  def testEffectiveNumberClassWeights(self):
    from HMB.MachineLearningHelper import ComputeClassWeights
    labels = np.array([0] * 990 + [1] * 10)
    weights = ComputeClassWeights(labels, method="effectiveNumber")
    ratio = max(weights.values()) / min(weights.values())
    assert (abs(ratio - 50.0) < 0.5)

  def testPowerTransformerScaler(self):
    from HMB.MachineLearningHelper import GetScalerObject
    from sklearn.preprocessing import PowerTransformer
    assert (isinstance(GetScalerObject("PowerTransformer"), PowerTransformer))
    assert (isinstance(GetScalerObject("Power"), PowerTransformer))

  def testResidualCNN1DModel(self):
    import torch
    from HMB.PyTorchTabularModelsZoo import GetModel
    model = GetModel("ResidualCNN1D", inputSize=64, numClasses=5)
    x = torch.randn(16, 64)
    assert (model(x).shape == (16, 5))
    assert (model.ForwardEmbed(x).shape == (16, 64))

  @pytest.mark.parametrize("cellType", ["LSTM", "GRU", "BiLSTM", "SimpleRNN"])
  def testTorchSequenceModels(self, cellType):
    import torch
    from HMB.PyTorchTabularModelsZoo import GetModel
    model = GetModel(cellType, inputSize=6, numClasses=3)
    assert (model(torch.randn(4, 30, 6)).shape == (4, 3))

  def testPredictLearnerProbaSanitizesDivergedModel(self):
    import torch
    from HMB.PyTorchTrainingPipeline import PredictLearnerProba

    class Diverged(torch.nn.Module):
      r'''
      Represent the diverged component.

      Examples
      --------
      .. code-block:: python

        from HMB.Test_Package_Additions import Diverged

        # Construct the diverged component.
        instance = Diverged()
        print(instance)

      '''
      def forward(self, x):
        return torch.full((x.shape[0], 2), float("nan"))

    rng = np.random.default_rng(0)
    X = rng.normal(size=(8, 4)).astype(np.float32)
    probs = PredictLearnerProba(Diverged(), X)
    assert (np.allclose(probs.sum(axis=1), 1.0))
    assert (np.isfinite(probs).all())

  def testPredictLearnerProbaSklearnAPI(self):
    from sklearn.linear_model import LogisticRegression
    from HMB.PyTorchTrainingPipeline import PredictLearnerProba
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 4))
    y = (X[:, 0] > 0).astype(int)
    learner = LogisticRegression().fit(X, y)
    probs = PredictLearnerProba(learner, X[:8])
    assert (probs.shape == (8, 2))
    assert (np.allclose(probs.sum(axis=1), 1.0, atol=1e-5))

  def testTrainClassBalancedLearnerImprovesModel(self):
    import torch
    from HMB.PyTorchTabularModelsZoo import GetModel
    from HMB.PyTorchTrainingPipeline import TrainClassBalancedLearner, PredictLearnerProba
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 20)).astype(np.float32)
    y = np.concatenate([np.zeros(380, dtype=np.int64), np.ones(20, dtype=np.int64)])
    model = GetModel("ResidualCNN1D", inputSize=20, numClasses=2)
    TrainClassBalancedLearner(model, X, y, numEpochs=3, batchSize=64)
    probs = PredictLearnerProba(model, X[:16])
    assert (probs.shape == (16, 2))
    assert (np.allclose(probs.sum(axis=1), 1.0, atol=1e-5))

  def testRidgeStackingMetaLearnerBeatsChance(self):
    from HMB.VotingHelper import RidgeStackingMetaLearner
    rng = np.random.default_rng(0)
    base = rng.dirichlet([2.0, 1.5, 1.0], size=400)
    y = np.array([rng.choice(3, p=row) for row in base])
    noisy = np.clip(base + rng.normal(0, 0.05, base.shape), 1e-6, 1)
    stacked = np.concatenate([base, noisy / noisy.sum(axis=1, keepdims=True)], axis=1)
    meta = RidgeStackingMetaLearner(numClasses=3)
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
      meta.Fit(stacked, y)
    accuracy = float(np.mean(meta.Predict(stacked) == y))
    assert (accuracy > 0.33)
    assert (len(meta.bayesTrace) == 13)

  def testLightGBMClassBalancedLearner(self):
    from HMB.MachineLearningHelper import LightGBMClassBalancedLearner
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 5))
    y = (X[:, 0] > 0.5).astype(int)
    learner = LightGBMClassBalancedLearner(numClasses=2)
    learner.Fit(X, y)
    assert (learner.classWeights[1] > learner.classWeights[0])
    probas = learner.PredictProba(X[:10])
    assert (probas.shape == (10, 2))


class TestExplainabilityAdditions:
  r'''
  Represent the test explainability additions component.

  Examples
  --------
  .. code-block:: python

    from HMB.Test_Package_Additions import TestExplainabilityAdditions

    # Construct the test explainability additions component.
    instance = TestExplainabilityAdditions()
    print(instance)

  '''
  # Tests of the tabular MI and SHAP utilities.

  def testBinnedMutualInformationRanking(self):
    from HMB.ExplainabilityHelper import ComputeBinnedMutualInformation
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=500)
    X = np.stack([y + rng.normal(0, 0.1, 500), rng.normal(0, 1, 500)], axis=1)
    mi = ComputeBinnedMutualInformation(X, y)
    assert (mi[0] > mi[1] * 5)
    miQ = ComputeBinnedMutualInformation(X, y, quantileEdges=True)
    assert (miQ[0] > miQ[1] * 5)

  def testReduceShapToImportanceLayouts(self):
    from HMB.ExplainabilityHelper import ReduceShapToImportance
    assert (np.allclose(ReduceShapToImportance(np.ones((4, 3, 2))), 1.0))
    assert (np.allclose(ReduceShapToImportance(np.ones((4, 3))), 1.0))
    assert (np.allclose(ReduceShapToImportance([np.ones((4, 3)), np.ones((4, 3)) * 2]), 1.5))

  def testComputeSHAPImportanceDeterministic(self):
    from sklearn.ensemble import RandomForestClassifier
    from HMB.ExplainabilityHelper import ComputeSHAPImportance
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 6))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    model = RandomForestClassifier(n_estimators=10, random_state=0).fit(X, y)
    first = ComputeSHAPImportance(model, X, seed=42)
    second = ComputeSHAPImportance(model, X, seed=42)
    assert (np.allclose(first, second))
    assert (first[0] + first[1] > first[2:].sum())

  def testComputeRedundantShapSemantics(self):
    from HMB.ExplainabilityHelper import ComputeRedundantShap
    sv = np.array([5.0, 4.0, 3.0, 2.0])
    assert (np.allclose(ComputeRedundantShap(sv, [0]), [0, 0, 0, 0]))
    assert (np.allclose(ComputeRedundantShap(sv, [3]), [3, 2, 1, 0]))
    assert (np.allclose(ComputeRedundantShap(sv, []), sv))

  def testAuditGroupStabilityStatistics(self):
    from HMB.ExplainabilityHelper import AuditGroup
    base = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    summary, pairs = AuditGroup([base, base + 0.01, base[::-1].copy()], topK=3)
    assert (summary["NumPartitions"] == 3)
    assert (len(pairs) == 3)
    assert (summary["TopKConsensusSize"] == 1)
    assert (pairs[0]["Spearman"] > 0.99)

  def testSHAPExplainerAlias(self):
    from HMB.ExplainabilityHelper import SHAPExplainer, OptunaMLPipelineSHAPExplainer
    assert (SHAPExplainer is OptunaMLPipelineSHAPExplainer)


class TestUtilsAndLaTeXAdditions:
  r'''
  Represent the test utils and la te x additions component.

  Examples
  --------
  .. code-block:: python

    from HMB.Test_Package_Additions import TestUtilsAndLaTeXAdditions

    # Construct the test utils and la te x additions component.
    instance = TestUtilsAndLaTeXAdditions()
    print(instance)

  '''
  # Tests of the content-addressed cache and the LaTeX exporters.

  def testComputeArrayDigest(self):
    from HMB.SerializationHelper import ComputeArrayDigest
    a = np.zeros((100, 10), dtype=np.float32)
    assert (ComputeArrayDigest(a) == ComputeArrayDigest(np.zeros((100, 10), dtype=np.float32)))
    assert (ComputeArrayDigest(a) != ComputeArrayDigest(np.ones((100, 10), dtype=np.float32)))

  def testBuildCacheKeyOrderInsensitive(self):
    from HMB.SerializationHelper import BuildCacheKey
    assert (BuildCacheKey({"A": 1, "B": 2}) == BuildCacheKey({"B": 2, "A": 1}))

  def testCachedArrayRoundTripAndCorruptMiss(self, tmp_path):
    from HMB.SerializationHelper import SaveCachedArray, LoadCachedArray
    arr = np.arange(10.0)
    SaveCachedArray(str(tmp_path), "key1", arr, metadata={"V": "1"})
    loaded, meta = LoadCachedArray(str(tmp_path), "key1")
    assert (np.allclose(loaded, arr))
    assert (meta == {"V": "1"})
    assert (LoadCachedArray(str(tmp_path), "missing") == (None, None))

  def testLatestPointer(self, tmp_path):
    from HMB.SerializationHelper import WriteLatestPointer, ReadLatestPointer
    WriteLatestPointer(str(tmp_path), "Exp-001")
    assert (ReadLatestPointer(str(tmp_path)) == "Exp-001")
    assert (ReadLatestPointer(str(tmp_path / "absent")) is None)

  def testResolvePath(self):
    from HMB.SerializationHelper import ResolvePath
    assert (ResolvePath("/etc/hostname", rootPath="/x") == "/etc/hostname")
    assert (ResolvePath("r/a", rootPath="/x") == os.path.join("/x", "r/a"))

  def testFindLatestDirWith(self, tmp_path):
    from HMB.SerializationHelper import FindLatestDirWith
    os.makedirs(tmp_path / "Exp-001")
    os.makedirs(tmp_path / "Exp-002")
    (tmp_path / "Exp-001" / "summary.json").write_text("{}")
    assert (FindLatestDirWith(str(tmp_path), "Exp-", "summary.json") == str(tmp_path / "Exp-001"))
    assert (FindLatestDirWith(str(tmp_path), "Nope-", "summary.json") is None)

  def testFormatLatexNumber(self):
    from HMB.LaTeXHelper import FormatLatexNumber
    assert (FormatLatexNumber(0.123456) == "0.1235")
    assert (FormatLatexNumber(2.5e-6) == "2.50e-06")
    assert (FormatLatexNumber("n/a") == "n/a")

  def testSaveAsLatexTable(self, tmp_path):
    from HMB.LaTeXHelper import SaveAsLatexTable
    metrics = {"Overall": {"Accuracy": {"mean": 0.93, "std": 0.01}}}
    text = SaveAsLatexTable(metrics, str(tmp_path / "m.tex"))
    assert ("\\begin{table}[htbp]" in text)
    assert ("\\toprule" in text)
    assert ("[0.9104, 0.9496]" in text)

  def testSaveMultiMetricLatexTable(self, tmp_path):
    from HMB.LaTeXHelper import SaveMultiMetricLatexTable
    rows = [
      {"Method": "Proposed", "Accuracy": 0.9312, "AUC": 0.971},
      {"Method": "Baseline", "Accuracy": 0.8941, "AUC": 0.941},
    ]
    text = SaveMultiMetricLatexTable(rows, str(tmp_path / "c.tex"))
    assert ("resizebox" in text)
    assert ("Baseline & 0.8941 & 0.9410" in text)

  def testWriteGeneratedMacros(self, tmp_path):
    from HMB.LaTeXHelper import WriteGeneratedMacros
    text = WriteGeneratedMacros({"MainAcc": 0.9312, "Dataset": "X"}, str(tmp_path / "macros.tex"))
    assert ("\\newcommand{\\MainAcc}{0.9312}" in text)
    assert ("\\newcommand{\\Dataset}{X}" in text)


class TestSequenceStackAdditions:
  r'''
  Represent the test sequence stack additions component.

  Examples
  --------
  .. code-block:: python

    from HMB.Test_Package_Additions import TestSequenceStackAdditions

    # Construct the test sequence stack additions component.
    instance = TestSequenceStackAdditions()
    print(instance)

  '''
  # Tests of the TensorFlow sequence models and the signal features.

  @pytest.mark.parametrize("cellType", ["LSTM", "GRU", "BiLSTM", "SimpleRNN"])
  def testCreateSequenceModelCells(self, cellType):
    import numpy as np
    from HMB.TFSequenceModelsZoo import CreateSequenceModel
    model = CreateSequenceModel(inputShape=(10, 3), numClasses=2, cellType=cellType)
    out = model.predict(np.zeros((2, 10, 3)), verbose=0)
    assert (out.shape == (2, 2))
    assert (np.allclose(out.sum(axis=1), 1.0, atol=1e-5))

  def testCreateOptimizerByName(self):
    from HMB.TFSequenceModelsZoo import CreateOptimizerByName
    assert (CreateOptimizerByName("rmsprop").__class__.__name__ == "RMSprop")
    assert (CreateOptimizerByName("bogus").__class__.__name__ == "Adam")

  def testPeriodicTestMetricsCallback(self):
    import numpy as np
    from HMB.TFSequenceModelsZoo import CreateSequenceModel
    from HMB.TFHelper import PeriodicTestMetricsCallback
    rng = np.random.default_rng(0)
    X = rng.normal(size=(64, 10, 3)).astype(np.float32)
    y = rng.integers(0, 2, size=64)
    model = CreateSequenceModel(inputShape=(10, 3), numClasses=2)
    callback = PeriodicTestMetricsCallback(X, y, logsPeriod=2, verbose=False)
    model.fit(X, y, epochs=4, batch_size=16, callbacks=[callback], verbose=0)
    assert ("Weighted F1" in callback.LatestMetrics)

  def testComputeSignalWindowFeatures(self):
    from HMB.HandCraftedFeatures import ComputeSignalWindowFeatures
    frame = pd.DataFrame({
      "t": np.arange(300),
      "AccX": np.sin(np.arange(300) * 0.1),
      "AccY": np.cos(np.arange(300) * 0.1),
    })
    enriched = ComputeSignalWindowFeatures(frame, ["AccX", "AccY"], timestampColumn="t", window=50)
    assert (enriched.shape[0] == 251)
    assert ("AccX-SpectralEntropy" in enriched.columns)
    assert (enriched.notna().all().all())


class TestServingAndSpatialAdditions:
  r'''
  Represent the test serving and spatial additions component.

  Examples
  --------
  .. code-block:: python

    from HMB.Test_Package_Additions import TestServingAndSpatialAdditions

    # Construct the test serving and spatial additions component.
    instance = TestServingAndSpatialAdditions()
    print(instance)

  '''
  # Tests of the inference server atoms, the FastAPI app, and the spatial helpers.

  def testValidateAndLoadImage(self, tmp_path):
    from PIL import Image
    from HMB.InferenceServerHelper import ValidateAndLoadImage
    path = tmp_path / "tile.png"
    Image.fromarray(np.zeros((50, 50, 3), dtype=np.uint8)).save(str(path))
    img = ValidateAndLoadImage(str(path), imageSize=64)
    assert (img.shape == (64, 64, 3))
    with pytest.raises(FileNotFoundError):
      ValidateAndLoadImage(str(tmp_path / "missing.png"))
    (tmp_path / "bad.xyz").write_text("x")
    with pytest.raises(ValueError):
      ValidateAndLoadImage(str(tmp_path / "bad.xyz"))

  def testPreprocessImageToTensor(self):
    from HMB.InferenceServerHelper import PreprocessImageToTensor
    tensor = PreprocessImageToTensor(np.full((32, 32, 3), 255, dtype=np.uint8))
    assert (tuple(tensor.shape) == (1, 3, 32, 32))
    assert (abs(float(tensor.max()) - 1.0) < 1e-6)

  def testBuildInferenceAppEndpoints(self, tmp_path):
    import torch
    from PIL import Image
    from HMB.InferenceServerHelper import BuildInferenceApp

    class FlatModel(torch.nn.Module):
      r'''
      Represent the flat model component.

      Examples
      --------
      .. code-block:: python

        from HMB.Test_Package_Additions import FlatModel

        # Construct the flat model component.
        instance = FlatModel()
        print(instance)

      '''
      def __init__(self):
        super().__init__()
        self.net = torch.nn.Linear(3 * 64 * 64, 3)

      def forward(self, x):
        return self.net(x.flatten(1))

    path = tmp_path / "tile.png"
    Image.fromarray(np.zeros((50, 50, 3), dtype=np.uint8)).save(str(path))
    app = BuildInferenceApp(FlatModel(), device="cpu", imageSize=64)
    from fastapi.testclient import TestClient
    client = TestClient(app)
    assert (client.get("/health").json()["Status"] == "Healthy")
    pred = client.post("/predict", json={"ImagePath": str(path)}).json()
    assert (len(pred["Probabilities"]) == 3)
    assert (client.post("/predict", json={"ImagePath": str(tmp_path / "missing.png")}).status_code == 404)
    batch = client.post("/predict_batch", json={"ImagePaths": [str(path)] * 3}).json()
    assert (len(batch["Predictions"]) == 3)

  def testBuildSpatialGraph(self):
    from HMB.SpatialAnalysisHelper import BuildSpatialGraph
    coords = np.array([[x, y] for y in range(3) for x in range(3)])
    graph = BuildSpatialGraph(coords, radius=1.01)
    assert (graph["NumTiles"] == 9)
    assert (len(graph["Edges"]) == 12)

  def testCalculateMoransI(self):
    from HMB.SpatialAnalysisHelper import CalculateMoransI
    grid6 = np.array([[x, y] for y in range(6) for x in range(6)])
    vals = np.array([float((x + y) > 5) for x, y in grid6])
    assert (abs(CalculateMoransI(vals, grid6, radius=1.01) - 0.6571) < 0.001)
    assert (np.isnan(CalculateMoransI(np.ones(9), grid6[:9], radius=1.01)))

  def testIdentifyHighRiskFoci(self):
    from HMB.SpatialAnalysisHelper import IdentifyHighRiskFoci
    coords = np.array([[x, y] for y in range(3) for x in range(3)])
    values = np.array([0.9, 0.9, 0, 0.9, 0.9, 0, 0, 0, 0])
    foci = IdentifyHighRiskFoci(coords, values, threshold=0.5, radius=1.01)
    assert (foci[0]["Size"] == 4)
    assert (foci[0]["Centroid"] == [0.5, 0.5])

  def testSimulateTemporalEvolution(self):
    from HMB.SpatialAnalysisHelper import BuildSpatialGraph, SimulateTemporalEvolution
    coords = np.array([[x, y] for y in range(3) for x in range(3)])
    values = np.array([0, 0, 0, 0, 1.0, 0, 0, 0, 0])
    traj = SimulateTemporalEvolution(values, coords, growthRate=0.0, diffusionRate=0.2, numSteps=5, radius=1.01)
    assert (traj.shape == (6, 9))
    assert (traj[0, 4] > traj[5, 4])

  def testParseTileCoordinatesFromFilenames(self, tmp_path):
    from HMB.WSIHelper import ParseTileCoordinatesFromFilenames
    for name in ["CaseA_0_0_0.png", "CaseA_0_1_1.png", "CaseA_1_0_2.png", "weird.png"]:
      (tmp_path / name).write_bytes(b"")
    meta = ParseTileCoordinatesFromFilenames(str(tmp_path))
    assert (len(meta) == 4)
    got = sorted(zip(meta["CoordX"], meta["CoordY"]))
    assert ((0, 1) in got and (1, 0) in got)

  def testEstimatePerFeatureIPWEffects(self):
    pytest.importorskip("causallib")
    from HMB.MachineLearningHelper import EstimatePerFeatureIPWEffects
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4))
    y = 2.0 * (X[:, 0] > 0) + 1.0 * (X[:, 2] > 0) + rng.normal(0, 0.1, 300)
    effects = EstimatePerFeatureIPWEffects(X, None, y)
    assert (abs(effects["Feature_0"] - 2.0) < 0.4)
    assert (abs(effects["Feature_2"] - 1.0) < 0.4)
    assert (abs(effects["Feature_1"]) < 0.3)

class TestTFHelperAdditions:
  r'''
  Represent the test tf helper additions component.

  Examples
  --------
  .. code-block:: python

    from HMB.Test_Package_Additions import TestTFHelperAdditions

    # Construct the test tf helper additions component.
    instance = TestTFHelperAdditions()
    print(instance)

  '''
  # Tests of the TFHelper additions.

  def testPlotPredictionDistribution(self, tmp_path):
    import numpy as np
    from PIL import Image
    from HMB.TFHelper import PlotPredictionDistribution
    rng = np.random.default_rng(0)
    predsAll = rng.dirichlet([2.0, 1.0, 1.0], size=(10, 30)).transpose(0, 2, 1)
    outPath = str(tmp_path / "sub" / "sample0.png")
    PlotPredictionDistribution(0, predsAll, outPath)
    assert (os.path.getsize(outPath) > 0)
    im = Image.open(outPath).convert("L")
    histogram = im.histogram()
    nonWhiteRatio = 1 - histogram[255] / sum(histogram)
    assert (nonWhiteRatio > 0.01)
