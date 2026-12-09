# Unit tests for the v0.6.0 module additions across CompressionsHelper,
# ImagesComparisonMetrics, ImagesHelper, PerformanceMetrics, and
# StatisticalAnalysisHelper, plus regression tests for the undefined-name
# bug fixes (GMSD via cv2.Sobel) and mutable-default fixes.
import os
import tempfile
import unittest
import zipfile

import numpy as np

from HMB.CompressionsHelper import CompressionsHelper
from HMB.ImagesComparisonMetrics import (
  GradientMagnitudeSimilarityDeviation,
  ORBFeatureMatchCount,
  HammingHashDistance,
  SummaryTable,
)
from HMB.ImagesHelper import (
  ComputeImageStatistics,
  PadToSquare,
  EnsureGrayscale,
)
from HMB.PerformanceMetrics import BalancedAccuracyScore, CohenKappaScore
from HMB.StatisticalAnalysisHelper import GeneralStatisticsHelper


class TestCompressionsAdditions(unittest.TestCase):
  """Tests for the v0.6.0 CompressionsHelper additions."""

  def setUp(self):
    # Fresh helper instance and a temporary directory per test.
    self.helper = CompressionsHelper()
    self.tempDir = tempfile.TemporaryDirectory()
    self.addCleanup(self.tempDir.cleanup)

  def testIs7zAvailableReturnsBool(self):
    # The probe returns a boolean either way.
    self.assertIsInstance(self.helper.Is7zAvailable(), bool)

  def testIsRarAvailableReturnsBool(self):
    # The probe returns a boolean either way.
    self.assertIsInstance(self.helper.IsRarAvailable(), bool)

  def testGetArchiveInfoZip(self):
    # ZIP entries report name and uncompressed size.
    archivePath = os.path.join(self.tempDir.name, "t.zip")
    with zipfile.ZipFile(archivePath, "w") as archive:
      archive.writestr("folder/a.txt", "hello")
      archive.writestr("folder/b.bin", "x" * 100)
    entries = self.helper.GetArchiveInfo(archivePath)
    self.assertEqual(len(entries), 2)
    byName = {e["name"]: e["size"] for e in entries}
    self.assertEqual(byName["folder/a.txt"], 5)
    self.assertEqual(byName["folder/b.bin"], 100)

  def testGetArchiveInfoTar(self):
    # TAR entries are reported through the tarfile backend.
    import tarfile
    archivePath = os.path.join(self.tempDir.name, "t.tar.gz")
    payloadPath = os.path.join(self.tempDir.name, "p.txt")
    with open(payloadPath, "w", encoding="utf-8") as f:
      f.write("payload")
    with tarfile.open(archivePath, "w:gz") as archive:
      archive.add(payloadPath, arcname="p.txt")
    entries = self.helper.GetArchiveInfo(archivePath)
    self.assertEqual(len(entries), 1)
    self.assertEqual(entries[0]["name"], "p.txt")
    self.assertEqual(entries[0]["size"], 7)

  def testGetArchiveInfoRejectsUnknown(self):
    # Unknown extensions raise ValueError instead of guessing.
    bogusPath = os.path.join(self.tempDir.name, "t.rarx")
    with open(bogusPath, "wb") as f:
      f.write(b"x")
    with self.assertRaises(ValueError):
      self.helper.GetArchiveInfo(bogusPath)


class TestImagesComparisonAdditions(unittest.TestCase):
  """Tests for the v0.6.0 image-comparison additions and the GMSD fix."""

  def testGMSDIdenticalImages(self):
    # Identical images score far below different ones (regression for the
    # sobel fix), and constant images — whose gradients are exactly zero —
    # produce a GMSD of exactly zero.
    image = np.random.randint(0, 256, (64, 64), dtype=np.uint8)
    other = np.random.randint(0, 256, (64, 64), dtype=np.uint8)
    identicalScore = GradientMagnitudeSimilarityDeviation(image, image)
    differentScore = GradientMagnitudeSimilarityDeviation(image, other)
    self.assertLess(identicalScore, differentScore)
    constant = np.full((64, 64), 128, dtype=np.uint8)
    self.assertEqual(GradientMagnitudeSimilarityDeviation(constant, constant), 0.0)

  def testGMSDColorImages(self):
    # Color inputs are converted to grayscale without error.
    image1 = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
    image2 = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
    value = GradientMagnitudeSimilarityDeviation(image1, image2)
    self.assertTrue(np.isfinite(value))

  def testGMSDShapeMismatch(self):
    # Mismatched shapes are rejected.
    image1 = np.zeros((32, 32), dtype=np.uint8)
    image2 = np.zeros((64, 64), dtype=np.uint8)
    with self.assertRaises(ValueError):
      GradientMagnitudeSimilarityDeviation(image1, image2)

  def testORBIdenticalImagesHaveManyMatches(self):
    # An image matched against itself yields many good matches.
    image = np.random.randint(0, 256, (128, 128), dtype=np.uint8)
    self.assertGreater(ORBFeatureMatchCount(image, image), 0)

  def testORBSelfMatchDominates(self):
    # Matching a textured image against itself yields good matches while an
    # unrelated noise image yields (almost) none.
    textured = ((np.indices((256, 256)).sum(axis=0) * 7) % 256).astype(np.uint8)
    noise = np.random.randint(0, 256, (256, 256), dtype=np.uint8)
    self.assertGreater(ORBFeatureMatchCount(textured, textured), 10)
    self.assertLess(ORBFeatureMatchCount(textured, noise), 10)

  def testHammingHashIdenticalImages(self):
    # Identical images hash to the same bits.
    image = np.random.randint(0, 256, (128, 128), dtype=np.uint8)
    self.assertEqual(HammingHashDistance(image, image), 0)

  def testHammingHashDifferentImages(self):
    # Very different images differ in at least one bit.
    black = np.zeros((128, 128), dtype=np.uint8)
    noise = np.random.randint(0, 256, (128, 128), dtype=np.uint8)
    self.assertGreater(HammingHashDistance(black, noise), 0)


class TestImagesHelperAdditions(unittest.TestCase):
  """Tests for the v0.6.0 ImagesHelper additions."""

  def testComputeImageStatistics(self):
    # The five descriptive statistics match NumPy on a known array.
    image = np.array([[0, 10], [20, 30]], dtype=np.uint8)
    stats = ComputeImageStatistics(image)
    self.assertEqual(stats["min"], 0.0)
    self.assertEqual(stats["max"], 30.0)
    self.assertEqual(stats["mean"], 15.0)
    self.assertAlmostEqual(stats["median"], 15.0)
    self.assertAlmostEqual(stats["std"], float(np.std([0, 10, 20, 30])))

  def testPadToSquare2D(self):
    # A wide 2-D image becomes square; the vertical padding carries the fill
    # value and the original content rows keep their zeros.
    image = np.zeros((10, 30), dtype=np.uint8)
    padded = PadToSquare(image, padValue=7)
    self.assertEqual(padded.shape, (30, 30))
    # Top and bottom padded rows carry the fill value.
    self.assertTrue((padded[0, :] == 7).all())
    self.assertTrue((padded[-1, :] == 7).all())
    # The middle content band (original rows 0..9 at offset 10..19) is zero.
    self.assertTrue((padded[10:20, :] == 0).all())

  def testPadToSquareOffsets(self):
    # The reported offsets match the applied padding split.
    image = np.zeros((10, 30), dtype=np.uint8)
    padded, (topPad, leftPad) = PadToSquare(image, returnOffsets=True)
    self.assertEqual(topPad, 10)
    self.assertEqual(leftPad, 0)
    self.assertEqual(padded.shape, (30, 30))

  def testPadToSquare3D(self):
    # Channel dimensions are preserved.
    image = np.zeros((10, 30, 3), dtype=np.uint8)
    padded = PadToSquare(image)
    self.assertEqual(padded.shape, (30, 30, 3))

  def testEnsureGrayscalePassthrough(self):
    # A grayscale input is returned as uint8 unchanged.
    image = np.array([[0, 128], [255, 64]], dtype=np.uint8)
    result = EnsureGrayscale(image)
    self.assertEqual(result.ndim, 2)
    self.assertTrue((result == image).all())

  def testEnsureGrayscaleFromColor(self):
    # A color input collapses to one channel.
    image = np.random.randint(0, 256, (16, 16, 3), dtype=np.uint8)
    result = EnsureGrayscale(image)
    self.assertEqual(result.shape, (16, 16))


class TestPerformanceMetricsAdditions(unittest.TestCase):
  """Tests for the v0.6.0 PerformanceMetrics additions."""

  def testBalancedAccuracyPerfect(self):
    # Perfect predictions score one.
    self.assertEqual(BalancedAccuracyScore([0, 1, 2], [0, 1, 2]), 1.0)

  def testBalancedAccuracyImbalanced(self):
    # Balanced accuracy averages per-class recall.
    yTrue = [0] * 8 + [1] * 2
    yPred = [0] * 10
    # Class 0 recall is 1.0, class 1 recall is 0.0 -> 0.5.
    self.assertAlmostEqual(BalancedAccuracyScore(yTrue, yPred), 0.5)

  def testCohenKappaPerfect(self):
    # Perfect agreement gives kappa = 1.
    self.assertEqual(CohenKappaScore([0, 1, 2], [0, 1, 2]), 1.0)

  def testCohenKappaChance(self):
    # Predicting the majority class matches chance -> kappa = 0.
    yTrue = [0, 0, 1, 1]
    yPred = [0, 0, 0, 0]
    self.assertAlmostEqual(CohenKappaScore(yTrue, yPred), 0.0)


class TestStatisticalAdditionsAndDefaults(unittest.TestCase):
  """Tests for the CoV addition and the mutable-default regression fixes."""

  def testCoefficientOfVariation(self):
    # CV = std/mean on a known dataset.
    helper = GeneralStatisticsHelper()
    cv = helper.CoefficientOfVariation([1, 2, 3, 4, 5])
    self.assertAlmostEqual(cv, np.std([1, 2, 3, 4, 5], ddof=1) / 3.0)

  def testCoefficientOfVariationPopulation(self):
    # The population switch uses ddof=0.
    helper = GeneralStatisticsHelper()
    cv = helper.CoefficientOfVariation([1, 2, 3, 4, 5], sample=False)
    self.assertAlmostEqual(cv, np.std([1, 2, 3, 4, 5], ddof=0) / 3.0)

  def testCoefficientOfVariationZeroMean(self):
    # A zero mean makes the CV undefined.
    helper = GeneralStatisticsHelper()
    with self.assertRaises(ValueError):
      helper.CoefficientOfVariation([-1, 0, 1])

  def testPercentilesDefaultUnchanged(self):
    # The None-sentinel default still computes the classic deciles.
    helper = GeneralStatisticsHelper()
    result = helper.Percentiles([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    self.assertEqual(len(result), 10)

  def testPercentilesCustomRangesNotRetained(self):
    # A custom range must not leak into the next default call.
    helper = GeneralStatisticsHelper()
    helper.Percentiles([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], ranges=[50])
    again = helper.Percentiles([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    self.assertEqual(len(again), 10)

  def testGetFilteredClassifiersDefaultUnchanged(self):
    # The classifier filter still returns a non-empty list by default.
    from HMB.MachineLearningHelper import GetFilteredClassifiers
    self.assertGreater(len(GetFilteredClassifiers()), 0)


if (__name__ == "__main__"):
  unittest.main()
