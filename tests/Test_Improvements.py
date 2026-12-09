# Consolidated improvement tests for the HMB Helpers Package.
#
# One suite for every post-0.6.0 helper addition: statistics, metrics, image
# quality, comparison, segmentation, ML hygiene, text, utils, plots, and the
# domain write paths. The previous per-batch split was an artifact of how the
# work was staged; the tests themselves are unchanged.
#
# Run with:  pytest -q tests/Test_Improvements.py

import os
import tempfile
import unittest
import numpy as np
from PIL import Image

from HMB.Utils import DownloadFile, ReadExcelFile, GetEnvVariable
from HMB.StringsHelper import StringsHelper
from HMB.TextHelper import ExtractDates, GetNGrams, CalculateReadability, DetectLanguageScript
from HMB.ImagesHelper import (
  RotateImage, FlipImage, CropToContent, BatchProcessImages, BlurImage, AdjustGamma,
)
from HMB.PlotsHelper import PlotScatterPlot, PlotBoxPlot, PlotAreaChart, PlotViolinPlot
from HMB.StatisticalAnalysisHelper import (
  CalculateCorrelation, CalculateCorrelationMatrix, MannWhitneyUTest,
  KruskalWallisTest, PerformPowerAnalysis,
)
from HMB.PerformanceMetrics import (
  ComputeRegressionMetrics, ComputeClassificationReport,
  ComputeAUROCMultiClass, PlotPrecisionRecallMultiClass,
)
from HMB.ImagesComparisonMetrics import MultiScaleSSIM, ComputeDifferenceMap, BatchCompareImages
from HMB.ImageSegmentationMetrics import ComputeSurfaceDice, ComputeSegmentationMetricsTable

from HMB.MachineLearningHelper import (
  PerformClustering, SaveMLModel, LoadMLModel, PlotLearningCurve, ComputeClassWeights,
)
from HMB.ExplainabilityHelper import (
  ComputePermutationImportance, PlotPartialDependence, ExplainPrediction,
)
from HMB.AudioHelper import AudiosHelper
from HMB.VideosHelper import VideosHelper
from HMB.PDFHelper import CreatePDF, CompressPDF, AddImageToPDF, ExtractPDFOutline
from HMB.YOLOHelper import ConvertBoundingBoxFormat, ValidateYoloLabels
from HMB.ImagesNormalization import SaveNormalizer, LoadNormalizer
from HMB.VotingHelper import VotingHelper
from HMB.MetaheuristicsHelper import PlotConvergenceCurve
from HMB.HandCraftedFeatures import NGTDMFeatures
from HMB.AttentionMapsHelper import AttentionMapsVisualizer
from HMB.CompressionsHelper import CompressionsHelper
from HMB.DataAugmentationHelper import ListSupportedAugmentations
from HMB.Initializations import GetSystemInfo, GetGPUInfo

from HMB.StatisticalAnalysisHelper import (
  ChiSquareTest, ANOVATest, NormalityTests, PostHocTests, EffectSize,
  BootstrapConfidenceInterval, FisherExactTest, OutlierDetection, DescriptiveTable,
)
from HMB.PerformanceMetrics import (
  CohensKappa, BalancedAccuracy, ComputeCalibrationMetrics, TopKAccuracy,
  ComputeDetectionMetrics, RocCurveData,
)
from HMB.ImagesHelper import (
  ComputeImageQualityMetrics, DetectBlur, ColorClustering, AdaptiveThreshold,
  ComputeHistogram, PadToSize, AutoCropBorders,
)
from HMB.ImagesComparisonMetrics import FeatureSimilarity, ColorHistogramSimilarity, FSIM, ComputeAllMetrics
from HMB.ImageSegmentationMetrics import BoundaryMetrics, InstanceMetrics, ComputeMultiClassMetrics
from HMB.MachineLearningHelper import (
  StratifiedSplit, DetectDataLeakage, CrossValidate, FeatureSelection, PlotConfusionMatrixGrid,
)
from HMB.TextHelper import ExtractKeywords, SummarizeText, SentenceSimilarity, ExtractEntities, TextStats
from HMB.Utils import FindDuplicates, Retry, TimeIt, WriteYamlFile, Flatten
from HMB.PlotsHelper import PlotRocCurves, PlotConfusionMatrix, PlotLearningCurvesComparison, SaveFigureBundle
from HMB.VideosHelper import ExtractFrames, GetFrameAtTime, CreateVideoFromImages
from HMB.AudioHelper import SplitAudio, ComputeSpectrogram, AudioFileInfo
from HMB.PDFHelper import ExtractText, AddWatermark
from HMB.ExplainabilityHelper import PlotSHAPSummary, GlobalFeatureImportance



class TestUtilsAdditions(unittest.TestCase):
  ''' Utils: DownloadFile / ReadExcelFile / GetEnvVariable. '''

  def test_download_file_rejects_bad_scheme(self):
    with self.assertRaises(ValueError):
      DownloadFile("ftp://example.com/file.bin", "/tmp/should-not-exist.bin")

  def test_download_file_writes_and_retries(self):
    # Spin a local HTTP server; serve a payload once, 404 the first attempt to prove retry.
    import http.server, threading, socketserver
    payload = b"HMB-DOWNLOAD-TEST"
    attempts = {"count": 0}

    class Handler(http.server.BaseHTTPRequestHandler):
      def do_GET(self):
        attempts["count"] += 1
        if (attempts["count"] == 1):
          self.send_response(404); self.end_headers(); return
        self.send_response(200)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)
      def log_message(self, *args): pass

    server = socketserver.TCPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
      with tempfile.TemporaryDirectory() as tmp:
        out = DownloadFile(f"http://127.0.0.1:{port}/file.bin", os.path.join(tmp, "f.bin"), retries=2)
        with open(out, "rb") as f:
          self.assertEqual(f.read(), payload)
        self.assertEqual(attempts["count"], 2)
    finally:
      server.shutdown(); server.server_close()

  def test_download_file_gives_up(self):
    with self.assertRaises(RuntimeError):
      DownloadFile("http://127.0.0.1:1/unreachable.bin", "/tmp/x.bin", timeout=1, retries=0)

  def test_read_excel_file(self):
    from openpyxl import Workbook
    with tempfile.TemporaryDirectory() as tmp:
      path = os.path.join(tmp, "book.xlsx")
      wb = Workbook(); ws = wb.active; ws.title = "Data"
      ws.append(["a", "b"]); ws.append([1, 2]); wb.save(path)
      frame = ReadExcelFile(path)
      self.assertEqual(frame.shape, (1, 2))
      self.assertEqual(ReadExcelFile(path, sheetName="Data").iloc[0, 1], 2)

  def test_read_excel_missing(self):
    with self.assertRaises(FileNotFoundError):
      ReadExcelFile("/nonexistent/x.xlsx")

  def test_get_env_variable(self):
    os.environ["HMB_TEST_INT"] = "7"; os.environ["HMB_TEST_BOOL"] = "true"
    self.assertEqual(GetEnvVariable("HMB_TEST_INT", cast=int), 7)
    self.assertEqual(GetEnvVariable("HMB_TEST_BOOL", cast=bool), True)
    self.assertEqual(GetEnvVariable("HMB_UNSET_X", default="fallback"), "fallback")
    with self.assertRaises(ValueError):
      GetEnvVariable("HMB_UNSET_Y", required=True)
    os.environ["HMB_TEST_BAD"] = "not-a-number"
    with self.assertRaises(ValueError):
      GetEnvVariable("HMB_TEST_BAD", cast=int)


class TestStringsHelperAdditions(unittest.TestCase):
  ''' StringsHelper: LCS / Levenshtein / balanced brackets. '''

  def test_lcs(self):
    self.assertEqual(StringsHelper("ABCBDAB").GetLongestCommonSubsequence("BDCABA"), "BCBA")
    self.assertEqual(StringsHelper("").GetLongestCommonSubsequence("abc"), "")

  def test_levenshtein(self):
    self.assertEqual(StringsHelper("kitten").GetLevenshteinDistance("sitting"), 3)
    self.assertEqual(StringsHelper("same").GetLevenshteinDistance("same"), 0)

  def test_balanced_brackets(self):
    self.assertTrue(StringsHelper("a(b[c]d)e").IsBalancedBrackets())
    self.assertFalse(StringsHelper("([)]").IsBalancedBrackets())
    self.assertFalse(StringsHelper("(unclosed").IsBalancedBrackets())
    self.assertTrue(StringsHelper("no brackets at all").IsBalancedBrackets())


class TestTextHelperAdditions(unittest.TestCase):
  ''' TextHelper: dates / n-grams / readability / script. '''

  def test_extract_dates_iso(self):
    self.assertEqual(ExtractDates("Meeting on 2024-03-15."), ["2024-03-15"])

  def test_extract_dates_written(self):
    self.assertIn("2024-03-15", ExtractDates("Due March 15, 2024 and also 15 Mar 2024."))
    self.assertEqual(ExtractDates("no dates here"), [])

  def test_extract_dates_day_first(self):
    # 05/03/2024: month-first -> March 5; day-first -> May 3.
    self.assertIn("2024-03-05", ExtractDates("on 05/03/2024", dayFirst=False))
    self.assertIn("2024-05-03", ExtractDates("on 05/03/2024", dayFirst=True))

  def test_ngrams(self):
    self.assertEqual(GetNGrams(["to", "be", "or", "not"], 2), ["to be", "be or", "or not"])
    self.assertEqual(GetNGrams("to be or not", 2)[:1], ["to be"])
    self.assertEqual(GetNGrams("short", 5), [])
    with self.assertRaises(ValueError):
      GetNGrams("x", 0)

  def test_readability(self):
    scores = CalculateReadability("The cat sat on the mat. It was happy.")
    self.assertIn("fleschReadingEase", scores)
    self.assertGreater(scores["fleschReadingEase"], 50)
    nanScores = CalculateReadability("")
    self.assertTrue(np.isnan(nanScores["fleschReadingEase"]))

  def test_detect_script(self):
    self.assertEqual(DetectLanguageScript("Hello world")["script"], "Latin")
    self.assertEqual(DetectLanguageScript("مرحبا بالعالم")["script"], "Arabic")
    self.assertEqual(DetectLanguageScript("123 !?")["script"], "unknown")


class TestImagesHelperAdditions(unittest.TestCase):
  ''' ImagesHelper: rotate/flip/crop/batch/blur/gamma. '''

  def setUp(self):
    rng = np.random.default_rng(0)
    self.img = (rng.random((40, 60, 3)) * 255).astype(np.uint8)

  def test_rotate(self):
    out = RotateImage(self.img, 90)
    self.assertEqual(out.shape[0], 60); self.assertEqual(out.shape[1], 40)
    with self.assertRaises(ValueError):
      RotateImage(self.img, float("nan"))
    pilOut = RotateImage(Image.fromarray(self.img), 45)
    self.assertIsInstance(pilOut, Image.Image)

  def test_flip(self):
    out = FlipImage(self.img, horizontal=True, vertical=True)
    np.testing.assert_array_equal(out, self.img[::-1, ::-1])
    with self.assertRaises(ValueError):
      FlipImage(self.img, horizontal=False, vertical=False)

  def test_crop_to_content(self):
    canvas = np.zeros((50, 50, 3), np.uint8); canvas[10:30, 5:25] = 200
    cropped = CropToContent(canvas)
    self.assertEqual(cropped.shape[0], 20); self.assertEqual(cropped.shape[1], 20)
    with self.assertRaises(ValueError):
      CropToContent(np.zeros((10, 10, 3), np.uint8))

  def test_batch_process(self):
    with tempfile.TemporaryDirectory() as tmp:
      src = os.path.join(tmp, "in"); dst = os.path.join(tmp, "out")
      os.makedirs(src)
      Image.fromarray(self.img).save(os.path.join(src, "a.png"))
      Image.fromarray(self.img).save(os.path.join(src, "b.png"))
      written = BatchProcessImages(src, BlurImage, outputDir=dst, method="gaussian", kernelSize=5)
      self.assertEqual(len(written), 2)
      self.assertTrue(os.path.isfile(os.path.join(dst, "a.png")))
      with self.assertRaises(ValueError):
        BatchProcessImages(src, "not-callable")
    with self.assertRaises(FileNotFoundError):
      BatchProcessImages("/nonexistent", RotateImage)

  def test_blur(self):
    for method in ("gaussian", "median", "bilateral"):
      out = BlurImage(self.img, method=method, kernelSize=5)
      self.assertEqual(out.shape, self.img.shape)
    with self.assertRaises(ValueError):
      BlurImage(self.img, method="dream")
    with self.assertRaises(ValueError):
      BlurImage(self.img, kernelSize=4)

  def test_gamma(self):
    out = AdjustGamma(self.img, gamma=0.5)
    self.assertGreater(float(out.mean()), float(self.img.mean()))
    self.assertEqual(AdjustGamma(self.img, 1.0).mean(), self.img.mean())
    with self.assertRaises(ValueError):
      AdjustGamma(self.img, gamma=0)


class TestPlotsHelperAdditions(unittest.TestCase):
  ''' PlotsHelper: scatter/box/area/violin. '''

  def _tmp(self):
    return tempfile.TemporaryDirectory()

  def test_all_four_plots_write_both_formats(self):
    with self._tmp() as tmp:
      PlotScatterPlot([1, 2, 3], [4, 5, 6], tmp)
      PlotBoxPlot([[1, 2], [3, 4]], tmp, labels=["a", "b"])
      PlotAreaChart([1, 2, 3], [1, 4, 9], tmp)
      PlotViolinPlot([[1, 2, 3], [4, 5, 6]], tmp, labels=["x", "y"])
      pngs = [f for f in os.listdir(tmp) if f.endswith(".png")]
    self.assertEqual(len(pngs), 4)

  def test_validations(self):
    with self._tmp() as tmp:
      with self.assertRaises(ValueError):
        PlotScatterPlot([1, 2], [1, 2, 3], tmp)
      with self.assertRaises(ValueError):
        PlotBoxPlot([], tmp)
      with self.assertRaises(ValueError):
        PlotBoxPlot([[1]], tmp, labels=["a", "b"])


class TestStatisticalAdditions(unittest.TestCase):
  ''' StatisticalAnalysisHelper: correlation/matrix/tests/power. '''

  def test_correlation(self):
    r = CalculateCorrelation([1, 2, 3, 4], [2, 4, 6, 8])
    self.assertAlmostEqual(r["coefficient"], 1.0)
    self.assertLess(CalculateCorrelation([1, 2, 3], [3, 2, 1], method="spearman")["coefficient"], 0)
    with self.assertRaises(ValueError):
      CalculateCorrelation([1], [1, 2])
    nanCase = CalculateCorrelation([1, 1, 1], [1, 2, 3])
    self.assertTrue(np.isnan(nanCase["coefficient"]))

  def test_correlation_matrix(self):
    import pandas as pd
    df = pd.DataFrame({"a": [1, 2, 3], "b": [2, 4, 6], "c": [6, 4, 2]})
    with tempfile.TemporaryDirectory() as tmp:
      m = CalculateCorrelationMatrix(df, outputDirectory=tmp)
      self.assertGreater(m.loc["a", "b"], 0.99)
      self.assertLess(m.loc["a", "c"], -0.99)
    with self.assertRaises(ValueError):
      CalculateCorrelationMatrix(df[["a"]])

  def test_mann_whitney(self):
    result = MannWhitneyUTest([1, 2, 3, 4, 5], [6, 7, 8, 9, 10])
    self.assertLess(result["pValue"], 0.05)
    with self.assertRaises(ValueError):
      MannWhitneyUTest([1], [2], alternative="upside")

  def test_kruskal(self):
    result = KruskalWallisTest([1, 2], [3, 4], [5, 6])
    self.assertEqual(result["k"], 3)
    with self.assertRaises(ValueError):
      KruskalWallisTest([1])

  def test_power_analysis(self):
    result = PerformPowerAnalysis(0.5)
    self.assertTrue(60 <= result["sampleSizePerGroup"] <= 70)
    with self.assertRaises(ValueError):
      PerformPowerAnalysis(0.0)


class TestMetricsAdditions(unittest.TestCase):
  ''' PerformanceMetrics / comparison / segmentation additions. '''

  def test_regression_metrics(self):
    r = ComputeRegressionMetrics([3.0, 5.0, 7.0], [2.5, 5.5, 6.5])
    self.assertAlmostEqual(r["mse"], 0.25)
    self.assertAlmostEqual(r["rmse"], 0.5)
    self.assertAlmostEqual(r["r2"], 0.90625)
    with self.assertRaises(ValueError):
      ComputeRegressionMetrics([1], [1, 2])

  def test_classification_report(self):
    rep = ComputeClassificationReport([0, 1, 1, 0], [0, 1, 0, 0])
    self.assertIn("accuracy", rep)
    asText = ComputeClassificationReport([0, 1], [0, 1], outputDict=False)
    self.assertIsInstance(asText, str)

  def test_auroc_multiclass(self):
    scores = np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.1, 0.9]])
    auc = ComputeAUROCMultiClass([0, 1, 0, 1], scores)
    self.assertGreater(auc["macro"], 0.5)
    with self.assertRaises(ValueError):
      ComputeAUROCMultiClass([0], [[0.5, 0.5]])

  def test_pr_curves_plot(self):
    with tempfile.TemporaryDirectory() as tmp:
      scores = np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.1, 0.9]])
      aps = PlotPrecisionRecallMultiClass([0, 1, 0, 1], scores, tmp)
      self.assertEqual(len(aps), 2)
      self.assertTrue(os.path.exists(os.path.join(tmp, "PrecisionRecallMultiClass.png")))

  def test_ms_ssim(self):
    a = (np.random.default_rng(0).random((256, 256)) * 255).astype(np.uint8)
    self.assertGreater(MultiScaleSSIM(a, a), 0.99)
    noisy = np.clip(a.astype(int) + 20, 0, 255).astype(np.uint8)
    self.assertGreater(MultiScaleSSIM(a, noisy), MultiScaleSSIM(a, 255 - a))
    with self.assertRaises(ValueError):
      MultiScaleSSIM(a, a[:100])

  def test_difference_map(self):
    a = np.zeros((16, 16), np.uint8); b = np.full((16, 16), 40, np.uint8)
    d = ComputeDifferenceMap(a, b)
    self.assertEqual(d.max(), 255); self.assertEqual(d.dtype, np.uint8)

  def test_batch_compare(self):
    import cv2
    with tempfile.TemporaryDirectory() as tmp:
      ref = (np.random.default_rng(1).random((64, 64)) * 255).astype(np.uint8)
      cv2.imwrite(os.path.join(tmp, "ref.png"), ref)
      cv2.imwrite(os.path.join(tmp, "same.png"), ref)
      cv2.imwrite(os.path.join(tmp, "diff.png"), 255 - ref)
      results = BatchCompareImages(
        os.path.join(tmp, "ref.png"),
        [os.path.join(tmp, "same.png"), os.path.join(tmp, "diff.png")],
        metric="mse",
      )
      self.assertEqual(results[0]["value"], 0.0)
      self.assertGreater(results[1]["value"], 10000)

  def test_surface_dice(self):
    gt = np.zeros((64, 64), bool); gt[10:30, 10:30] = True
    pred = np.zeros((64, 64), bool); pred[12:32, 12:32] = True
    # 2px shift: every boundary point is exactly 2px from the other surface.
    self.assertGreater(ComputeSurfaceDice(pred, gt, tolerance=2.0), 0.95)
    self.assertLess(ComputeSurfaceDice(pred, gt, tolerance=0.5), 0.6)
    with self.assertRaises(ValueError):
      ComputeSurfaceDice(gt, gt[:32])

  def test_segmentation_table(self):
    gt = np.zeros((64, 64), bool); gt[10:30, 10:30] = True
    pred = np.zeros((64, 64), bool); pred[12:32, 12:32] = True
    t = ComputeSegmentationMetricsTable(pred, gt)
    self.assertAlmostEqual(t["dice"], 2 * t["iou"] / (1 + t["iou"]))
    bothEmpty = ComputeSegmentationMetricsTable(np.zeros_like(gt), np.zeros_like(gt))
    self.assertEqual(bothEmpty["dice"], 1.0)
    oneEmpty = ComputeSegmentationMetricsTable(np.zeros_like(gt), gt)
    self.assertEqual(oneEmpty["dice"], 0.0)
    with self.assertRaises(ValueError):
      ComputeSegmentationMetricsTable(pred, gt, metrics=("voodoo",))


if __name__ == "__main__":
  unittest.main()




class TestMLHelperAdditions(unittest.TestCase):
  ''' MachineLearningHelper: clustering / model IO / curves / weights. '''

  def setUp(self):
    rng = np.random.default_rng(0)
    self.X = np.vstack([rng.normal(0, 1, (30, 2)), rng.normal(6, 1, (30, 2))])
    self.y = [0] * 30 + [1] * 30

  def test_kmeans_two_blobs(self):
    result = PerformClustering(self.X, method="kmeans", numClusters=2)
    self.assertEqual(len(np.unique(result["labels"])), 2)

  def test_dbscan_and_agglomerative(self):
    self.assertGreaterEqual(PerformClustering(self.X, method="dbscan", eps=1.5)["numClusters"], 1)
    self.assertEqual(PerformClustering(self.X, method="agglomerative", numClusters=3)["numClusters"], 3)
    with self.assertRaises(ValueError):
      PerformClustering(self.X, method="spectral")

  def test_model_roundtrip(self):
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression().fit(self.X, self.y)
    with tempfile.TemporaryDirectory() as tmp:
      path = SaveMLModel(clf, os.path.join(tmp, "m.pkl"), metadata={"features": ["x", "y"]})
      model, meta = LoadMLModel(path)
      self.assertEqual(meta["features"], ["x", "y"])
      self.assertGreater(model.score(self.X, self.y), 0.9)
    with self.assertRaises(FileNotFoundError):
      LoadMLModel("/nonexistent/m.pkl")

  def test_learning_curve(self):
    with tempfile.TemporaryDirectory() as tmp:
      PlotLearningCurve([10, 20, 30], [0.9, 0.85, 0.8], [0.7, 0.75, 0.78], tmp)
      self.assertEqual(len([f for f in os.listdir(tmp) if f.endswith(".png")]), 1)
    with self.assertRaises(ValueError):
      PlotLearningCurve([10], [1, 2], [3], tempfile.mkdtemp())

  def test_class_weights(self):
    weights = ComputeClassWeights(["a"] * 90 + ["b"] * 10)
    self.assertGreater(weights["b"], weights["a"] * 5)
    self.assertAlmostEqual(ComputeClassWeights(["a"] * 50 + ["b"] * 50)["a"], 1.0)
    with self.assertRaises(ValueError):
      ComputeClassWeights(["only-one-class"] * 5)


class TestExplainabilityAdditions(unittest.TestCase):
  ''' ExplainabilityHelper: permutation / PDP / unified dispatch. '''

  def setUp(self):
    rng = np.random.default_rng(0)
    self.X = rng.normal(0, 1, (100, 3))
    self.y = (self.X[:, 0] * 3 + rng.normal(0, 0.1, 100) > 0).astype(int)
    from sklearn.linear_model import LogisticRegression
    self.clf = LogisticRegression().fit(self.X, self.y)

  def test_permutation_importance(self):
    ranking = ComputePermutationImportance(self.clf, self.X, self.y, numRepeats=3)
    self.assertEqual(len(ranking), 3)
    self.assertGreaterEqual(ranking[0]["meanImportance"], ranking[-1]["meanImportance"])
    # Feature 0 carries the signal, so it must not be the least important.
    byName = {r["feature"]: r["meanImportance"] for r in ranking}
    self.assertGreater(byName["Feature 0"], min(byName.values()))

  def test_partial_dependence(self):
    with tempfile.TemporaryDirectory() as tmp:
      curves = PlotPartialDependence(self.clf, self.X, [0, 1], tmp)
      self.assertIn("Feature 0", curves)
      self.assertTrue(os.path.exists(os.path.join(tmp, "PartialDependence.png")))

  def test_explain_prediction_dispatch(self):
    explanation = ExplainPrediction(self.clf, self.X[0])
    self.assertEqual(explanation["method"], "coef")
    self.assertIsNotNone(explanation["prediction"])
    topWeights = explanation["attributions"]
    self.assertLessEqual(len(topWeights), 10)
    self.assertTrue(all(set(a) == {"feature", "weight"} for a in topWeights))


class TestAudioVideoPDFAdditions(unittest.TestCase):
  ''' AudioHelper / VideosHelper / PDFHelper write paths. '''

  def test_audio_save_resample_snr(self):
    import soundfile as sf
    helper = AudiosHelper()
    wave = (np.sin(np.linspace(0, 100, 8000)) * 0.5).astype(np.float32)
    with tempfile.TemporaryDirectory() as tmp:
      path = helper.SaveAudio(wave, 16000, os.path.join(tmp, "a.wav"))
      data, sr = sf.read(path)
      self.assertEqual(sr, 16000)
      self.assertEqual(len(data), 8000)
    self.assertEqual(len(helper.ResampleAudio(wave, 16000, 8000)), 4000)
    self.assertGreater(helper.CalculateAudioSNR(wave, wave * 0.01), 30)
    self.assertEqual(helper.CalculateAudioSNR(wave, np.zeros_like(wave)), float("inf"))

  def test_audio_plot_waveform(self):
    import matplotlib
    matplotlib.use("Agg")
    helper = AudiosHelper()
    wave = np.zeros(1600, dtype=np.float32)
    with tempfile.TemporaryDirectory() as tmp:
      helper.PlotWaveform(wave, outputPath=os.path.join(tmp, "w"))
      self.assertTrue(os.path.exists(os.path.join(tmp, "w.png")))
      self.assertTrue(os.path.exists(os.path.join(tmp, "w.pdf")))

  def test_video_metadata_resize_concat(self):
    import cv2
    helper = VideosHelper()
    with tempfile.TemporaryDirectory() as tmp:
      p1, p2 = os.path.join(tmp, "a.mp4"), os.path.join(tmp, "b.mp4")
      w1 = cv2.VideoWriter(p1, cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
      w2 = cv2.VideoWriter(p2, cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
      for _ in range(10):
        w1.write(np.zeros((48, 64, 3), np.uint8))
        w2.write(np.full((48, 64, 3), 200, np.uint8))
      w1.release(); w2.release()
      meta = helper.GetVideoMetadata(p1)
      self.assertEqual((meta["width"], meta["height"], meta["frameCount"]), (64, 48, 10))
      helper.ResizeVideo(p1, os.path.join(tmp, "small.mp4"), (32, 24))
      self.assertEqual(helper.GetVideoMetadata(os.path.join(tmp, "small.mp4"))["width"], 32)
      helper.ConcatenateVideos([p1, p2], os.path.join(tmp, "cat.mp4"))
      self.assertEqual(helper.GetVideoMetadata(os.path.join(tmp, "cat.mp4"))["frameCount"], 20)
    self.assertIn("error", helper.GetVideoMetadata("/nonexistent/v.mp4"))

  def test_pdf_create_compress_stamp_outline(self):
    import fitz
    with tempfile.TemporaryDirectory() as tmp:
      doc = os.path.join(tmp, "doc.pdf")
      CreatePDF(["First paragraph.", "Second paragraph."], doc, title="Report")
      self.assertGreater(os.path.getsize(doc), 500)
      report = CompressPDF(doc, os.path.join(tmp, "c.pdf"))
      self.assertLessEqual(report["ratio"], 1.0)
      Image.new("RGB", (40, 30), "red").save(os.path.join(tmp, "img.png"))
      stamped = AddImageToPDF(doc, os.path.join(tmp, "img.png"), os.path.join(tmp, "stamped.pdf"))
      self.assertTrue(os.path.isfile(stamped))
      self.assertEqual(ExtractPDFOutline(doc), [])
      handle = fitz.open(stamped)
      handle.set_toc([[1, "Chapter", 1]])
      handle.save(os.path.join(tmp, "toc.pdf"))
      handle.close()
      self.assertEqual(ExtractPDFOutline(os.path.join(tmp, "toc.pdf")), [{"title": "Chapter", "page": 0, "level": 1}])


class TestFactoryHelpers(unittest.TestCase):
  ''' Loss / model / scheduler / device factories (batch 6). '''

  def test_loss_factories(self):
    import torch
    from HMB.PyTorchClassificationLosses import GetLossByName as GetClassLoss
    from HMB.PyTorchSegmentationLosses import GetLossByName as GetSegLoss
    from HMB.TFSegmentationLosses import GetLossByName as GetTFSegLoss
    self.assertIsInstance(GetClassLoss("focal", gamma=2.0), torch.nn.Module)
    self.assertIsInstance(GetClassLoss("FocalLoss"), torch.nn.Module)  # class name accepted
    self.assertIsInstance(GetSegLoss("dicebce"), torch.nn.Module)
    self.assertIsNotNone(GetTFSegLoss("tversky"))
    for getter in (GetClassLoss, GetSegLoss):
      with self.assertRaises(ValueError):
        getter("definitely-not-a-loss")

  def test_model_lists(self):
    from HMB.PyTorchTabularModelsZoo import ListAvailableModels
    from HMB.PyTorchUNetModelsZoo import ListAvailableUNetModels
    from HMB.TFUNetHelper import ListAvailableUNetModels as ListTF
    from HMB.PyTorchClassificationModelsZoo import ListAvailableModels as ListCls
    self.assertIn("GANDALF", ListAvailableModels())
    self.assertIn("TransUNet", ListAvailableUNetModels())
    self.assertIn("EfficientUNet", ListTF())
    self.assertIn("CLIP", ListCls())

  def test_scheduler_factory(self):
    import torch
    from HMB.PyTorchHelper import GetScheduler, ListAvailableSchedulers
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.1)
    scheduler = GetScheduler("steplr", optimizer, step_size=5)
    self.assertIsInstance(scheduler, torch.optim.lr_scheduler.StepLR)
    self.assertIn("steplr", ListAvailableSchedulers())
    with self.assertRaises(ValueError):
      GetScheduler("warp-drive", optimizer)

  def test_tf_device(self):
    from HMB.TFHelper import GetTFDeviceName
    info = GetTFDeviceName()
    self.assertIn("deviceName", info)
    self.assertIn("isGPU", info)
    self.assertIn("gpuCount", info)


class TestDomainHelperAdditions(unittest.TestCase):
  ''' YOLO / normalization / voting / metaheuristics / texture / misc (batch 6). '''

  def test_bbox_conversion(self):
    self.assertEqual(ConvertBoundingBoxFormat([10, 20, 50, 80], "xyxy", "xywh"), [10.0, 20.0, 40.0, 60.0])
    self.assertEqual(ConvertBoundingBoxFormat([10, 20, 40, 60], "xywh", "cxcywh"), [30.0, 50.0, 40.0, 60.0])
    with self.assertRaises(ValueError):
      ConvertBoundingBoxFormat([0, 0, 1, 1], "xyxy", "polar")

  def test_validate_yolo_labels(self):
    with tempfile.TemporaryDirectory() as tmp:
      open(os.path.join(tmp, "good.txt"), "w").write("0 0.5 0.5 0.2 0.2\n")
      open(os.path.join(tmp, "badfields.txt"), "w").write("0 0.5 0.5\n")
      open(os.path.join(tmp, "badcoord.txt"), "w").write("0 1.5 0.5 0.2 0.2\n")
      open(os.path.join(tmp, "badcls.txt"), "w").write("9 0.5 0.5 0.2 0.2\n")
      report = ValidateYoloLabels(tmp, classCount=5)
      self.assertEqual(report["totalFiles"], 4)
      self.assertEqual(report["validFiles"], 1)
      self.assertGreaterEqual(len(report["issues"]), 3)

  def test_normalizer_roundtrip(self):
    with tempfile.TemporaryDirectory() as tmp:
      SaveNormalizer({"matrix": np.eye(3)}, os.path.join(tmp, "n.pkl"))
      loaded = LoadNormalizer(os.path.join(tmp, "n.pkl"))
      np.testing.assert_array_equal(loaded["matrix"], np.eye(3))
    with self.assertRaises(FileNotFoundError):
      LoadNormalizer("/nonexistent/n.pkl")

  def test_voting_additions(self):
    helper = VotingHelper()
    preds = [["cat", "dog", "cat"], ["cat", "cat", "dog"], ["cat", "dog", "cat"]]
    stacked = helper.StackingVoting(preds, weights=[0.9, 0.1, 0.5])
    self.assertEqual(stacked, ["cat", "dog", "cat"])
    scores = helper.EvaluateVotingMethods(preds, ["cat", "dog", "cat"])
    self.assertEqual(scores["MajorityVoting"], 1.0)
    harder = helper.EvaluateVotingMethods(preds, ["cat", "CAT", "cat"])
    self.assertEqual(harder["MajorityVoting"], 2 / 3)

  def test_convergence_curve(self):
    with tempfile.TemporaryDirectory() as tmp:
      PlotConvergenceCurve([[5, 4, 3], [5, 3, 2]], labels=["GA", "PSO"], outputDirectory=tmp)
      self.assertTrue(any("Convergence" in f for f in os.listdir(tmp)))

  def test_ngtdm(self):
    image = (np.random.default_rng(0).random((64, 64)) * 255).astype(np.uint8)
    features = NGTDMFeatures(image)
    self.assertEqual(set(features), {"Coarseness", "Contrast", "Busyness", "Complexity", "Strength"})
    self.assertTrue(all(np.isfinite(v) for v in features.values()))

  def test_save_attention_maps(self):
    visualizer = AttentionMapsVisualizer.__new__(AttentionMapsVisualizer)
    with tempfile.TemporaryDirectory() as tmp:
      paths = visualizer.SaveAttentionMaps([np.random.default_rng(0).random((8, 8))], tmp)
      self.assertEqual(len(paths), 1)
      self.assertTrue(os.path.isfile(paths[0]))

  def test_archive_integrity(self):
    import zipfile
    helper = CompressionsHelper()
    with tempfile.TemporaryDirectory() as tmp:
      good = os.path.join(tmp, "good.zip")
      with zipfile.ZipFile(good, "w") as archive:
        archive.writestr("x.txt", "hello")
      report = helper.TestArchiveIntegrity(good)
      self.assertTrue(report["isValid"])
      self.assertEqual(report["backend"], "zipfile")
      bad = os.path.join(tmp, "bad.zip")
      with open(bad, "wb") as f:
        f.write(b"PK\x03\x04 garbage garbage")
      self.assertFalse(helper.TestArchiveIntegrity(bad)["isValid"])

  def test_augmentation_listing(self):
    listing = ListSupportedAugmentations()
    for expected in ("flip", "rotate", "cutmix", "mosaic", "clahe"):
      self.assertIn(expected, listing)
    withParams = ListSupportedAugmentations(withParameters=True)
    self.assertIn("flip", withParams)
    self.assertIsInstance(withParams["flip"], list)

  def test_system_and_gpu_info(self):
    system = GetSystemInfo(asString=False)
    self.assertIn("pythonVersion", system)
    self.assertIn("cpuCount", system)
    gpu = GetGPUInfo(asString=False)
    self.assertIn("gpus", gpu)
    self.assertIsInstance(GetGPUInfo(), str)


if __name__ == "__main__":
  unittest.main()


if (__name__ == "__main__"):
  unittest.main()


# ---------------------------------------------------------------------------
# v0.6.0 helper additions: statistics.
# ---------------------------------------------------------------------------
class TestStatisticalAdditions(unittest.TestCase):
  """StatisticalAnalysisHelper: chi-square, ANOVA, normality, effect sizes."""

  def testChiSquareTest(self):
    result = ChiSquareTest([[8, 2], [1, 9]])
    self.assertTrue(result["significant"])
    self.assertEqual(result["dof"], 1)
    self.assertGreater(result["cramersV"], 0.5)
    with self.assertRaises(ValueError):
      ChiSquareTest([[1, 2]])

  def testANOVATest(self):
    import numpy as np
    rng = np.random.default_rng(11)
    a = rng.normal(5.0, 1.0, 50)
    b = rng.normal(5.05, 1.0, 50)
    c = rng.normal(4.98, 1.0, 50)
    result = ANOVATest(a, b, c)
    self.assertIn(result["method"], ("classic", "welch"))
    self.assertFalse(result["significant"])
    self.assertEqual(result["method"], "classic")
    with self.assertRaises(ValueError):
      ANOVATest([1, 2, 3])

  def testNormalityTests(self):
    import numpy as np
    rng = np.random.default_rng(0)
    result = NormalityTests(rng.normal(size=200))
    self.assertIn("shapiro", result)
    self.assertIn("dagostino", result)
    self.assertIn("anderson", result)
    self.assertTrue(result["allNormal"])
    with self.assertRaises(ValueError):
      NormalityTests([1.0, 2.0])

  def testEffectSize(self):
    tableResult = EffectSize(table=[[8, 2], [1, 9]])
    self.assertEqual(tableResult["metric"], "cramersV")
    groupsResult = EffectSize(groups=[[1, 2, 3], [10, 11, 12]])
    self.assertEqual(groupsResult["metric"], "etaSquared")
    self.assertGreater(groupsResult["value"], 0.9)
    with self.assertRaises(ValueError):
      EffectSize()

  def testBootstrapCI(self):
    result = BootstrapConfidenceInterval([1, 2, 3, 4, 5], nBoot=500)
    self.assertLessEqual(result["low"], result["estimate"])
    self.assertGreaterEqual(result["high"], result["estimate"])
    self.assertEqual(result["nBoot"], 500)
    with self.assertRaises(ValueError):
      BootstrapConfidenceInterval([1], nBoot=50)

  def testFisherExactTest(self):
    result = FisherExactTest([[8, 2], [1, 9]])
    self.assertTrue(result["significant"])
    self.assertGreater(result["oddsRatio"], 1)
    self.assertLess(result["ciLow"], result["ciHigh"])
    with self.assertRaises(ValueError):
      FisherExactTest([[1, 2, 3], [4, 5, 6]])

  def testOutlierDetection(self):
    result = OutlierDetection([1, 2, 3, 100])
    self.assertIn(3, result["indices"])
    self.assertEqual(len(result["cleaned"]), 3)
    self.assertEqual(OutlierDetection([1, 2], method="mad")["indices"], [])
    with self.assertRaises(ValueError):
      OutlierDetection([1, 2, 3], method="nope")

  def testDescriptiveTable(self):
    import pandas as pd
    table = DescriptiveTable([2, 4, 4, 4, 5, 5, 7, 9])
    self.assertIsInstance(table, pd.DataFrame)
    self.assertEqual(float(table["N"].iloc[0]), 8)
    self.assertAlmostEqual(float(table["mean"].iloc[0]), 5.0)
    with self.assertRaises(ValueError):
      DescriptiveTable([1, 2])


# ---------------------------------------------------------------------------
# v0.6.0 helper additions: performance metrics.
# ---------------------------------------------------------------------------
class TestMetricsAdditions(unittest.TestCase):
  """PerformanceMetrics: kappa, calibration, top-k, detection, ROC data."""

  def testCohensKappa(self):
    self.assertEqual(CohensKappa([0, 1, 1, 0], [0, 1, 1, 1])["kappa"], 0.5)
    self.assertIsNotNone(CohensKappa([0, 1], [1, 0], weights="quadratic"))
    with self.assertRaises(ValueError):
      CohensKappa([0, 1], [0])

  def testBalancedAccuracy(self):
    result = BalancedAccuracy([0, 0, 0, 1], [0, 0, 1, 1])
    self.assertAlmostEqual(result["balancedAccuracy"], 0.833333, places=4)
    self.assertAlmostEqual(result["balancedErrorRate"], 1 - 0.833333, places=4)

  def testCalibrationMetrics(self):
    result = ComputeCalibrationMetrics([0, 1], [0.2, 0.8])
    self.assertIsInstance(result["ece"], float)
    self.assertLess(result["brier"], 0.1)
    with self.assertRaises(ValueError):
      ComputeCalibrationMetrics([0, 1], [0.5])

  def testTopKAccuracy(self):
    scores = [[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]]
    self.assertEqual(TopKAccuracy([0, 1], scores, k=2)["topK"], 1.0)
    self.assertEqual(TopKAccuracy([2, 2], scores, k=2)["topK"], 0.5)
    with self.assertRaises(ValueError):
      TopKAccuracy([0], [[0.1, 0.2]], k=0)

  def testDetectionMetrics(self):
    result = ComputeDetectionMetrics([(0, 0, 2, 2)], [(0, 0, 2, 2)])
    self.assertEqual(result["0.5"]["f1"], 1.0)
    miss = ComputeDetectionMetrics([(0, 0, 1, 1)], [(5, 5, 6, 6)])
    self.assertEqual(miss["0.5"]["fn"], 1)
    with self.assertRaises(ValueError):
      ComputeDetectionMetrics([], [])

  def testRocCurveData(self):
    result = RocCurveData([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
    self.assertAlmostEqual(result["auc"], 0.75, places=3)
    self.assertEqual(len(result["fpr"]), len(result["tpr"]))
    with self.assertRaises(ValueError):
      RocCurveData([0, 0], [0.1, 0.2])


# ---------------------------------------------------------------------------
# v0.6.0 helper additions: image quality and processing.
# ---------------------------------------------------------------------------
class TestImageQualityAdditions(unittest.TestCase):
  """ImagesHelper: quality metrics, thresholding, padding, cropping."""

  def testComputeImageQualityMetrics(self):
    from PIL import Image
    result = ComputeImageQualityMetrics(Image.new("RGB", (16, 16), (120, 60, 30)))
    self.assertIsInstance(result["brightness"], float)
    self.assertGreaterEqual(result["brightness"], 0)

  def testDetectBlur(self):
    from PIL import Image
    flat = Image.new("L", (32, 32), 128)
    self.assertTrue(DetectBlur(flat, threshold=10.0)["isBlurred"])

  def testColorClustering(self):
    from PIL import Image
    result = ColorClustering(Image.new("RGB", (64, 64), (200, 30, 30)), k=2)
    self.assertEqual(result["palette"][0], [200, 30, 30])
    self.assertAlmostEqual(sum(result["proportions"]), 1.0, places=5)

  def testAdaptiveThreshold(self):
    import numpy as np
    from PIL import Image
    mask = AdaptiveThreshold(Image.new("L", (64, 64), 128))
    self.assertIn(int(mask.mean()), (0, 255))
    if (_HasOpenCVFlag()):
      self.assertIsNotNone(AdaptiveThreshold(Image.new("L", (64, 64), 128), method="adaptiveMean"))

  def testComputeHistogram(self):
    from PIL import Image
    result = ComputeHistogram(Image.new("L", (16, 16), 77))
    self.assertEqual(result["counts"][77], 256)
    self.assertEqual(len(result["binEdges"]), 257)

  def testPadToSize(self):
    from PIL import Image
    out = PadToSize(Image.new("L", (8, 8), 5), (12, 12))
    self.assertEqual(out.shape, (12, 12))
    with self.assertRaises(ValueError):
      PadToSize(Image.new("L", (20, 20), 5), (12, 12))

  def testAutoCropBorders(self):
    import numpy as np
    img = np.zeros((32, 32), dtype="uint8")
    img[8:24, 8:24] = 200
    result = AutoCropBorders(img)
    self.assertEqual(result["image"].shape, (20, 20))
    self.assertEqual(result["removed"]["left"], 6)


def _HasOpenCVFlag():
  try:
    import cv2  # noqa: F401
    return True
  except Exception:
    return False


# ---------------------------------------------------------------------------
# v0.6.0 helper additions: comparison and segmentation metrics.
# ---------------------------------------------------------------------------
class TestComparisonAdditions(unittest.TestCase):
  """ImagesComparisonMetrics: keypoints, histograms, FSIM, all-metrics."""

  def testColorHistogramSimilarityColorAware(self):
    import numpy as np
    a = np.full((8, 8, 3), 100, np.uint8); a[:, :, 1] = 50
    b = np.full((8, 8, 3), 100, np.uint8); b[:, :, 1] = 250
    self.assertLess(ColorHistogramSimilarity(a, b)["value"], 1.0)
    self.assertEqual(ColorHistogramSimilarity(a, a)["value"], 1.0)

  def testFSIMIdentical(self):
    import numpy as np
    img = np.zeros((32, 32), np.uint8)
    self.assertEqual(FSIM(img, img)["fsim"], 1.0)

  def testComputeAllMetrics(self):
    import numpy as np
    img = np.zeros((32, 32), np.uint8)
    table = ComputeAllMetrics(img, img)
    self.assertEqual(table["fsim"], 1.0)
    self.assertIn("psnr", table)

  def testFeatureSimilarityWhenOpenCVAbsent(self):
    import numpy as np
    img = np.zeros((32, 32), np.uint8)
    if (not _HasOpenCVFlag()):
      with self.assertRaises(ValueError):
        FeatureSimilarity(img, img)


class TestSegmentationAdditions(unittest.TestCase):
  """ImageSegmentationMetrics: boundary distances, instances, multi-class."""

  def testBoundaryMetrics(self):
    import numpy as np
    a = np.zeros((32, 32), dtype=bool); a[8:20, 8:20] = True
    b = np.zeros((32, 32), dtype=bool); b[9:21, 9:21] = True
    result = BoundaryMetrics(a, b)
    self.assertGreater(result["hausdorff"], 0)
    self.assertGreaterEqual(result["hausdorff95"], 0)
    with self.assertRaises(ValueError):
      BoundaryMetrics(np.zeros((4, 4), bool), b)

  def testInstanceMetrics(self):
    import numpy as np
    a = np.zeros((64, 64), dtype=bool); a[4:16, 4:16] = True; a[40:52, 40:52] = True
    result = InstanceMetrics(a, a)
    self.assertEqual(result["ap"]["0.5"], 1.0)
    self.assertEqual(result["matched"]["0.5"], 2)

  def testComputeMultiClassMetrics(self):
    import numpy as np
    gt = np.zeros((8, 8), dtype=int); gt[4:, :] = 1
    result = ComputeMultiClassMetrics(gt, gt)
    self.assertEqual(result["macro"]["dice"], 1.0)
    self.assertEqual(result["overallPixelAccuracy"], 1.0)


# ---------------------------------------------------------------------------
# v0.6.0 helper additions: ML hygiene.
# ---------------------------------------------------------------------------
class TestMLAdditions(unittest.TestCase):
  """MachineLearningHelper: stratified split, leakage, CV, selection."""

  def testStratifiedSplit(self):
    result = StratifiedSplit([[i] for i in range(8)], [0, 0, 0, 0, 1, 1, 1, 1], testSize=0.25)
    self.assertEqual(sorted(result["trainIndices"] + result["testIndices"]), list(range(8)))
    labels = [0 if (i < 6) else 1 for i in result["testIndices"]]
    self.assertIn(0, labels)
    self.assertIn(1, labels)

  def testDetectDataLeakage(self):
    result = DetectDataLeakage([[1, 2], [3, 4]], [[1, 2]])
    self.assertEqual(result["duplicateRows"], 1)
    self.assertEqual(result["overlapRatio"], 1.0)
    with self.assertRaises(ValueError):
      DetectDataLeakage([[1, 2]], [[1, 2, 3]])

  def testCrossValidate(self):
    import numpy as np
    X = np.arange(40, dtype=float).reshape(20, 2)
    y = [0, 1] * 10
    result = CrossValidate(X, y, k=4)
    self.assertEqual(len(result["foldScores"]), 4)
    with self.assertRaises(ValueError):
      CrossValidate(X, y, k=1)

  def testFeatureSelection(self):
    import numpy as np
    X = np.arange(40, dtype=float).reshape(20, 2)
    y = [0, 1] * 10
    self.assertEqual(len(FeatureSelection(X, y, k=2)["indices"]), 2)
    with self.assertRaises(ValueError):
      FeatureSelection(X, y, method="nope")


# ---------------------------------------------------------------------------
# v0.6.0 helper additions: text and utils.
# ---------------------------------------------------------------------------
class TestTextAdditions(unittest.TestCase):
  """TextHelper: keywords, summarization, similarity, entities, stats."""

  def testExtractKeywords(self):
    result = ExtractKeywords("apple apple banana cherry apple", k=2)
    self.assertEqual(result["keywords"][0]["keyword"], "apple")

  def testSummarizeText(self):
    result = SummarizeText("One. Two. Three.", ratio=0.34)
    self.assertEqual(result["totalSentences"], 3)
    self.assertEqual(result["keptSentences"], 1)

  def testSentenceSimilarity(self):
    result = SentenceSimilarity("the cat sat", "the cat sat")
    self.assertEqual(result["cosine"], 1.0)
    with self.assertRaises(ValueError):
      SentenceSimilarity("", "x")

  def testExtractEntities(self):
    result = ExtractEntities("Contact a@b.com or visit https://x.y.")
    self.assertEqual(result["emails"][0]["value"], "a@b.com")
    self.assertTrue(any(u["value"].startswith("http") for u in result["urls"]))

  def testTextStats(self):
    self.assertEqual(TextStats("Hello there. General Kenobi!")["sentences"], 2)


class TestUtilsAdditionsV060(unittest.TestCase):
  """Utils: duplicates, retry, timing, YAML write, flatten."""

  def testFindDuplicates(self):
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
      Path(d, "a.txt").write_text("same")
      Path(d, "b.txt").write_text("same")
      Path(d, "c.txt").write_text("other")
      result = FindDuplicates([d])
      self.assertEqual(len(result["groups"]), 1)
      self.assertEqual(len(result["groups"][0]), 2)

  def testRetry(self):
    state = {"n": 0}

    @Retry(attempts=3, backoff=0.01)
    def flaky():
      state["n"] += 1
      if (state["n"] < 3):
        raise IOError("boom")
      return "ok"

    self.assertEqual(flaky(), "ok")
    self.assertEqual(state["n"], 3)

    @Retry(attempts=2, backoff=0.01, exceptions=(KeyError,))
    def wrongException():
      raise ValueError("not retried")

    with self.assertRaises(ValueError):
      wrongException()

  def testTimeIt(self):
    import time
    with TimeIt("demo") as t:
      time.sleep(0.01)
    self.assertGreater(t.elapsed, 0)

    @TimeIt("double")
    def twice(x):
      return x * 2

    self.assertEqual(twice(21), 42)

  def testWriteYamlFile(self):
    import tempfile, os
    from HMB.Utils import LoadYaml
    with tempfile.TemporaryDirectory() as d:
      p = os.path.join(d, "x.yaml")
      WriteYamlFile(p, {"a": 1, "b": [True, None]})
      self.assertEqual(LoadYaml(p), {"a": 1, "b": [True, None]})

  def testFlatten(self):
    self.assertEqual(Flatten([1, [2, [3, [4]]]]), [1, 2, 3, 4])
    self.assertEqual(Flatten([1, [2, [3]]], depth=1), [1, 2, [3]])
    self.assertEqual(Flatten("notiterable"), ["notiterable"])


# ---------------------------------------------------------------------------
# v0.6.0 helper additions: plots and domain modules.
# ---------------------------------------------------------------------------
class TestPlotAdditions(unittest.TestCase):
  """PlotsHelper: ROC curves, CM, learning curves, bundle saves."""

  def testPlotRocCurves(self):
    fig = PlotRocCurves([("A", [0, 0.5, 1], [0, 0.5, 1], 0.9)], returnFig=True)
    self.assertIsNotNone(fig)

  def testPlotConfusionMatrix(self):
    fig = PlotConfusionMatrix([[5, 1], [2, 7]], classNames=["cat", "dog"], returnFig=True)
    self.assertIsNotNone(fig)

  def testPlotLearningCurvesComparison(self):
    fig = PlotLearningCurvesComparison([("a", [0.5, 0.6], [0.45, 0.55])], returnFig=True)
    self.assertIsNotNone(fig)

  def testSaveFigureBundle(self):
    import tempfile, os
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.plot([1, 2], [3, 4])
    with tempfile.TemporaryDirectory() as d:
      out = SaveFigureBundle(fig, os.path.join(d, "plot"))
      self.assertEqual(len(out["files"]), 3)
      for path, size in zip(out["files"], out["bytes"]):
        self.assertGreater(size, 0)
        self.assertTrue(os.path.exists(path))


class TestDomainAdditions(unittest.TestCase):
  """Videos/audio/PDF/explainability additions degrade gracefully."""

  def testVideoHelpersRaiseCleanly(self):
    if (not _HasOpenCVFlag()):
      with self.assertRaises(ValueError):
        ExtractFrames("missing.mp4")
      with self.assertRaises(ValueError):
        GetFrameAtTime("missing.mp4", 1.0)
      with self.assertRaises(ValueError):
        CreateVideoFromImages([], "x.mp4")

  def testAudioHelpersRaiseCleanly(self):
    try:
      import librosa  # noqa: F401
      hasLibrosa = True
    except ImportError:
      hasLibrosa = False
    if (not hasLibrosa):
      with self.assertRaises(ValueError):
        SplitAudio("missing.wav")
      with self.assertRaises(ValueError):
        ComputeSpectrogram("missing.wav")
    with self.assertRaises(ValueError):
      ComputeSpectrogram("missing.wav", kind="bogus") if (hasLibrosa) else None

  def testAudioFileInfoWav(self):
    import tempfile, wave, os
    import numpy as np
    with tempfile.TemporaryDirectory() as d:
      p = os.path.join(d, "a.wav")
      with wave.open(p, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes(np.zeros(16000, dtype="int16").tobytes())
      info = AudioFileInfo(p)
      self.assertEqual(info["duration"], 1.0)
      self.assertEqual(info["sampleRate"], 16000)

  def testPDFHelpersRaiseCleanly(self):
    try:
      import fitz  # noqa: F401
      hasFitz = True
    except ImportError:
      hasFitz = False
    if (not hasFitz):
      with self.assertRaises(ValueError):
        ExtractText("missing.pdf")
      with self.assertRaises(ValueError):
        AddWatermark("missing.pdf", "out.pdf", "DRAFT")

  def testExplainabilityAdditions(self):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    X = np.arange(40, dtype=float).reshape(20, 2)
    y = [0, 1] * 10
    model = LogisticRegression().fit(X, y)
    result = GlobalFeatureImportance(model, X, y)
    self.assertEqual(len(result["features"]), 2)
    figOut = PlotSHAPSummary(model, X[:5], returnFig=True)
    self.assertIn(figOut["method"], ("shap", "approx"))
    self.assertIsNotNone(figOut["figure"])


class TestV060CompletionAdditions(unittest.TestCase):
  """The final v0.6.0 completion additions: utils, optimizers, stats, metrics, and write paths."""

  # ---------- Utils additions ----------

  def testNormalizeUnicode(self):
    from HMB.Utils import NormalizeUnicode
    # Full-width ASCII collapses to ASCII under NFKC.
    self.assertEqual(NormalizeUnicode("ａｂｃ"), "abc")
    # NFD decomposes the composed accent.
    self.assertEqual(NormalizeUnicode("caf\u00e9", form="NFD"), "cafe\u0301")
    with self.assertRaises(ValueError):
      NormalizeUnicode("x", form="Nonsense")

  def testFormatTimeDelta(self):
    from HMB.Utils import FormatTimeDelta
    self.assertEqual(FormatTimeDelta(45.123), "45.12s")
    self.assertEqual(FormatTimeDelta(90), "1m 30.00s")
    self.assertEqual(FormatTimeDelta(3725.5), "0d 01:02:05.50")
    self.assertEqual(FormatTimeDelta(90000), "1d 01:00:00.00")
    self.assertEqual(FormatTimeDelta(-5), "0.00s")

  def testGetGitInfoAndEnvironmentReport(self):
    from HMB.Utils import GetGitInfo, GetEnvironmentReport
    info = GetGitInfo(".")
    self.assertEqual(sorted(info.keys()), ["branch", "commit", "dirty", "gitVersion", "tag"])
    report = GetEnvironmentReport()
    self.assertIn("pythonVersion", report)
    self.assertIn("libraries", report)
    self.assertEqual(report["hmbVersion"], "0.6.0")

  # ---------- Metaheuristics additions ----------

  def testGreyWolfOptimizerConverges(self):
    import numpy as np
    from HMB.MetaheuristicsHelper import GreyWolfOptimizer
    sphere = lambda x: float(np.sum(np.asarray(x) ** 2))
    result = GreyWolfOptimizer(sphere, [-5.0, -5.0], [5.0, 5.0], populationSize=12, iterations=60, randomSeed=0)
    self.assertLess(result["bestFitness"], 0.05)
    self.assertEqual(len(result["history"]), 60)
    # The best-so-far trace must be monotone non-increasing.
    self.assertTrue(all(result["history"][i] <= result["history"][i - 1] + 1e-12 for i in range(1, 60)))

  def testWhaleOptimizationConverges(self):
    import numpy as np
    from HMB.MetaheuristicsHelper import WhaleOptimization
    sphere = lambda x: float(np.sum(np.asarray(x) ** 2))
    result = WhaleOptimization(sphere, [-5.0, -5.0], [5.0, 5.0], populationSize=12, iterations=60, randomSeed=0)
    self.assertLess(result["bestFitness"], 0.05)
    self.assertEqual(len(result["history"]), 60)

  def testHarrisHawksOptimizationConverges(self):
    import numpy as np
    from HMB.MetaheuristicsHelper import HarrisHawksOptimization
    sphere = lambda x: float(np.sum(np.asarray(x) ** 2))
    result = HarrisHawksOptimization(sphere, [-5.0, -5.0], [5.0, 5.0], populationSize=12, iterations=60, randomSeed=0)
    self.assertLess(result["bestFitness"], 0.05)
    self.assertEqual(len(result["history"]), 60)

  # ---------- Statistical additions ----------

  def testMultipleComparisonCorrection(self):
    from HMB.StatisticalAnalysisHelper import MultipleComparisonCorrection
    p = [0.01, 0.04, 0.03, 0.005]
    bonf = MultipleComparisonCorrection(p, method="bonferroni")
    self.assertEqual(bonf["corrected"], [0.04, 0.16, 0.12, 0.02])
    holm = MultipleComparisonCorrection(p, method="holm")
    self.assertEqual(holm["corrected"], [0.03, 0.06, 0.06, 0.02])
    bh = MultipleComparisonCorrection(p, method="bh")
    self.assertEqual(bh["corrected"], [0.02, 0.04, 0.04, 0.02])
    self.assertEqual(bh["rejectNull"], [True, True, True, True])
    with self.assertRaises(ValueError):
      MultipleComparisonCorrection(p, method="bogus")
    with self.assertRaises(ValueError):
      MultipleComparisonCorrection([1.5])
    self.assertEqual(MultipleComparisonCorrection([])["corrected"], [])

  # ---------- Metrics additions ----------

  def testTemperatureScaling(self):
    import numpy as np
    from HMB.PerformanceMetrics import TemperatureScaling
    logits = np.array([[4.0, 0.0], [0.0, 4.0], [3.0, 1.0], [1.0, 3.0]])
    labels = np.array([0, 1, 0, 1])
    result = TemperatureScaling(logits, labels, maxIter=200)
    self.assertGreater(result["temperature"], 0.0)
    # Fitting must not be worse than the uncalibrated T=1 baseline.
    self.assertLess(result["nll"], 0.0726)
    with self.assertRaises(ValueError):
      TemperatureScaling(logits, np.array([0, 0, 0, 0]))

  def testComputeYoudensJ(self):
    import numpy as np
    from HMB.PerformanceMetrics import ComputeYoudensJ
    labels = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.4, 0.35, 0.6, 0.9])
    result = ComputeYoudensJ(labels, scores)
    self.assertGreater(result["j"], 0.5)
    self.assertEqual(result["sensitivity"], 1.0)
    with self.assertRaises(ValueError):
      ComputeYoudensJ([0, 0, 0], [0.1, 0.2, 0.3])

  def testComputeHaarPSI(self):
    import numpy as np
    from HMB.ImagesComparisonMetrics import ComputeHaarPSI
    img = np.full((64, 64), 128, dtype=np.uint8)
    self.assertEqual(ComputeHaarPSI(img, img)["haarPsi"], 1.0)
    rng = np.random.default_rng(0)
    noisy = np.clip(img.astype(int) + rng.integers(-40, 40, img.shape), 0, 255).astype(np.uint8)
    self.assertLess(ComputeHaarPSI(img, noisy)["haarPsi"], 1.0)
    with self.assertRaises(ValueError):
      ComputeHaarPSI(img, np.zeros((32, 32)))

  def testComputePanopticQuality(self):
    import numpy as np
    from HMB.ImageSegmentationMetrics import ComputePanopticQuality
    gt = np.zeros((8, 8), dtype=int)
    gt[2:5, 2:5] = 1
    self.assertEqual(ComputePanopticQuality(gt, gt.copy())["pq"], 1.0)
    pred = gt.copy()
    pred[4, 4] = 0
    self.assertAlmostEqual(ComputePanopticQuality(gt, pred)["pq"], 8 / 9, places=5)
    empty = np.zeros((8, 8), dtype=int)
    self.assertEqual(ComputePanopticQuality(gt, empty)["pq"], 0.0)
    with self.assertRaises(ValueError):
      ComputePanopticQuality(gt, np.zeros((4, 4)))

  # ---------- PDF write paths ----------

  def testRedactPDFAndConvertPDFToImages(self):
    import os
    import tempfile
    from HMB.PDFHelper import CreatePDF, RedactPDF, ConvertPDFToImages
    with tempfile.TemporaryDirectory() as d:
      src = os.path.join(d, "src.pdf")
      CreatePDF(["Top Secret content here"], src)
      out = RedactPDF(src, os.path.join(d, "out.pdf"), [{"page": 1, "x0": 0, "y0": 700, "x1": 300, "y1": 800}])
      self.assertTrue(os.path.exists(out) and os.path.getsize(out) > 0)
      outDir = os.path.join(d, "pages")
      paths = ConvertPDFToImages(src, outDir, dpi=72)
      self.assertGreaterEqual(len(paths), 1)
      self.assertTrue(all(os.path.exists(p) for p in paths))
      with self.assertRaises(ValueError):
        ConvertPDFToImages(src, outDir, format="bmp")
      with self.assertRaises(ValueError):
        RedactPDF(src, os.path.join(d, "x.pdf"), [{"page": 99, "x0": 0, "y0": 0, "x1": 1, "y1": 1}])

  # ---------- Compressions dispatcher ----------

  def testExtractArchiveDispatch(self):
    import io
    import os
    import tarfile
    import tempfile
    import zipfile
    from HMB.CompressionsHelper import CompressionsHelper
    helper = CompressionsHelper()
    with tempfile.TemporaryDirectory() as d:
      archive = os.path.join(d, "demo.zip")
      with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("a.txt", "hello")
        zf.writestr("b.txt", "world")
      result = helper.ExtractArchive(archive, os.path.join(d, "out-zip"))
      self.assertEqual(result["format"], "zip")
      self.assertEqual(result["fileCount"], 2)
      archive2 = os.path.join(d, "demo.tar.gz")
      with tarfile.open(archive2, "w:gz") as tf:
        info = tarfile.TarInfo("wrapper/inner.txt")
        info.size = 5
        tf.addfile(info, io.BytesIO(b"hello"))
      result2 = helper.ExtractArchive(archive2, os.path.join(d, "out-tar"), removeTopLevel=True)
      self.assertEqual(result2["format"], "tar")
      self.assertEqual(os.listdir(os.path.join(d, "out-tar")), ["inner.txt"])
      with self.assertRaises(ValueError):
        helper.ExtractArchive(os.path.join(d, "nope.xyz"), os.path.join(d, "out-x"))

  # ---------- DICOM series (guarded by pydicom availability) ----------

  def testReadDicomSeries(self):
    try:
      import pydicom
    except ImportError:
      self.skipTest("pydicom not installed")
    import os
    import tempfile
    import numpy as np
    from pydicom.dataset import FileMetaDataset, Dataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    from HMB.WSIHelper import ReadDicomSeries
    with tempfile.TemporaryDirectory() as d:
      for i in range(3):
        ds = Dataset()
        meta = FileMetaDataset()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
        meta.MediaStorageSOPInstanceUID = generate_uid()
        ds.file_meta = meta
        ds.SOPClassUID = meta.MediaStorageSOPClassUID
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.PatientID = "TEST-PID"
        ds.SeriesDescription = "Test Series"
        ds.InstanceNumber = 3 - i
        ds.SliceLocation = float(3 - i)
        ds.Rows = ds.Columns = 4
        ds.PixelSpacing = [0.5, 0.5]
        ds.SamplesPerPixel = 1
        ds.BitsAllocated = 8
        ds.BitsStored = 8
        ds.HighBit = 7
        ds.PixelRepresentation = 0
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.PixelData = np.full((4, 4), i, dtype=np.uint8).tobytes()
        pydicom.dcmwrite(os.path.join(d, f"slice-{i}.dcm"), ds, enforce_file_format=True)
      result = ReadDicomSeries(d)
      self.assertEqual(result["volume"].shape, (3, 4, 4))
      self.assertEqual(result["volume"][:, 0, 0].tolist(), [2, 1, 0])
      self.assertEqual(result["patientID"], "TEST-PID")
      self.assertEqual(ReadDicomSeries(d, pixelValueOnly=True).shape, (3, 4, 4))
      with self.assertRaises(ValueError):
        ReadDicomSeries(d, sortSlicesBy="Bogus")
      with self.assertRaises(ValueError):
        ReadDicomSeries("/nonexistent-dicom-path")

  # ---------- PyTorch additions (guarded by torch availability) ----------

  def testPyTorchAdditions(self):
    try:
      import torch
    except ImportError:
      self.skipTest("torch not installed")
    import tempfile
    import os
    import numpy as np
    from HMB.PyTorchHelper import WarmupScheduler, GradientAccumulationSupport, TestTimeAugmentation, ExportModelToONNX
    # WarmupScheduler: LR ramps linearly then the wrapped scheduler takes over.
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    wrapped = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    scheduler = WarmupScheduler(optimizer, warmupSteps=10, warmupFactor=0.1, wrappedScheduler=wrapped)
    lrs = []
    for _ in range(16):
      scheduler.step()
      lrs.append(optimizer.param_groups[0]["lr"])
    self.assertLess(lrs[0], 0.1)
    self.assertAlmostEqual(lrs[9], 0.1, places=6)
    # After warmup the wrapped StepLR (step_size=5) takes over: its 5th
    # internal step lands on wrapper call 15 and halves the LR.
    self.assertLess(lrs[14], lrs[13])
    self.assertAlmostEqual(lrs[14], 0.05, places=6)
    with self.assertRaises(ValueError):
      WarmupScheduler(optimizer, warmupSteps=1, warmupFactor=0.0)
    # GradientAccumulationSupport: steps only every N micro-batches.
    acc = GradientAccumulationSupport(accumulateSteps=4)
    stepFlags = [acc.shouldStep() for _ in range(8)]
    self.assertEqual(stepFlags, [False, False, False, True, False, False, False, True])
    self.assertEqual(acc.lossScale(), 0.25)
    with self.assertRaises(ValueError):
      GradientAccumulationSupport(accumulateSteps=0)
    # TestTimeAugmentation over the 8 dihedral variants of a trivial model.
    class Identity(torch.nn.Module):
      def forward(self, x):
        return x
    image = torch.randn(3, 8, 8)
    out = TestTimeAugmentation(image, Identity(), augmentations=8, aggregation="mean")
    self.assertEqual(out.shape, (1, 3, 8, 8))
    with self.assertRaises(ValueError):
      TestTimeAugmentation(image, Identity(), aggregation="bogus")
    with self.assertRaises(ValueError):
      TestTimeAugmentation(image, Identity(), augmentations=99)
    # ExportModelToONNX writes a loadable ONNX file; the ONNX exporter stack
    # (onnxscript + onnx) is optional, so skip the round-trip when it is absent.
    try:
      import onnx  # noqa: F401
      hasOnnxStack = True
    except ImportError:
      hasOnnxStack = False
    with tempfile.TemporaryDirectory() as d:
      onnxPath = os.path.join(d, "model.onnx")
      if (hasOnnxStack):
        ExportModelToONNX(Identity(), onnxPath, inputSize=(3, 4), simplify=False)
        self.assertTrue(os.path.exists(onnxPath) and os.path.getsize(onnxPath) > 0)
        try:
          import onnx
          onnx.load(onnxPath)
        except ImportError:
          pass
      else:
        with self.assertRaises(ModuleNotFoundError):
          ExportModelToONNX(Identity(), onnxPath, inputSize=(3, 4), simplify=False)
      with self.assertRaises(ValueError):
        ExportModelToONNX(Identity(), os.path.join(d, "x.onnx"))
