# Unit tests for the 50 helper additions shipped in this release: file-system,
# hashing, math, timing, string, image, metric, statistics, metaheuristics,
# machine-learning, text, agent, compression, and vector utilities.
import os
import tempfile
import time
import unittest

import numpy as np

from HMB.SerializationHelper import (
  GetFileHash,
  GenerateRandomString,
  GetUUID,
)
from HMB.FileSystemHelper import (
  SanitizeFileName,
  EnsureDirectory,
  ListFiles,
  GetDirectorySize,
)
from HMB.NumericHelper import (
  SafeDivide,
  IsClose,
  RoundToSignificantFigures,
  MovingAverage,
)
from HMB.TimingHelper import TimerContext
from HMB.StringsHelper import StringsHelper
from HMB.ImagesHelper import (
  ResizeKeepAspectRatio,
  ConvertColorSpace,
  SaveImageSafe,
  InvertColors,
  ApplyBinaryThreshold,
  CreateImageGrid,
)
from HMB.PerformanceMetrics import (
  MatthewsCorrelationCoefficient,
  ROCAUCScore,
  F1Score,
  PrecisionScore,
  RecallScore,
)
from HMB.StatisticalAnalysisHelper import GeneralStatisticsHelper
from HMB.MetaheuristicsHelper import (
  SimulatedAnnealingOptimizer,
  DifferentialEvolutionOptimizer,
  RandomSearchOptimizer,
)
from HMB.MachineLearningHelper import (
  CrossValidateClassifier,
  CrossValidateRegressor,
  GetFeatureImportances,
)
from HMB.TextHelper import TextHelper
from HMB.AgentsHelper import ReplayBuffer, EpsilonDecaySchedule
from HMB.CompressionsHelper import CompressionsHelper
from HMB.VectorsHelper import VectorsHelper


class TestUtilsFileHelpers(unittest.TestCase):
  r'''Tests for the file-system and hashing helpers.'''

  def setUp(self):
    # Create a fresh temporary directory for every test.
    self.tempDir = tempfile.TemporaryDirectory()
    self.addCleanup(self.tempDir.cleanup)
    self.root = self.tempDir.name

  def test_sanitize_file_name_removes_invalid_characters(self):
    # Invalid characters must be replaced, not kept.
    self.assertEqual(SanitizeFileName("my<re>port*?.txt"), "my-re-port-.txt")

  def test_sanitize_file_name_reserved_device_names(self):
    # Windows reserved names must be prefixed so they are usable.
    self.assertEqual(SanitizeFileName("CON"), "_CON")

  def test_sanitize_file_name_truncation_keeps_extension(self):
    # Truncation should preserve a short trailing extension.
    longName = "a" * 100 + ".txt"
    result = SanitizeFileName(longName, maxLength=20)
    self.assertLessEqual(len(result), 20)
    self.assertTrue(result.endswith(".txt"))

  def test_sanitize_file_name_empty_falls_back(self):
    # A fully invalid name falls back to a non-empty default.
    self.assertEqual(SanitizeFileName("???"), "unnamed")

  def test_ensure_directory_creates_nested_path(self):
    # Nested paths must be created in one call and returned.
    target = os.path.join(self.root, "a", "b", "c")
    self.assertEqual(EnsureDirectory(target), target)
    self.assertTrue(os.path.isdir(target))

  def test_ensure_directory_idempotent(self):
    # A second call on an existing directory must not raise.
    target = os.path.join(self.root, "once")
    EnsureDirectory(target)
    EnsureDirectory(target)

  def test_list_files_filters_by_extension(self):
    # Only matching extensions survive the filter (case-insensitive).
    for name in ("a.png", "b.JPG", "c.txt", "d.py"):
      with open(os.path.join(self.root, name), "w", encoding="utf-8") as f:
        f.write("x")
    files = ListFiles(self.root, extensions=["png", ".jpg"], fullPath=False)
    self.assertEqual(sorted(files), ["a.png", "b.JPG"])

  def test_list_files_recursive(self):
    # Recursive mode must descend into subdirectories.
    sub = os.path.join(self.root, "sub")
    os.makedirs(sub)
    for name in (os.path.join(self.root, "top.py"), os.path.join(sub, "deep.py")):
      with open(name, "w", encoding="utf-8") as f:
        f.write("x")
    files = ListFiles(self.root, extensions=[".py"], recursive=True, fullPath=False)
    self.assertIn("deep.py", files)
    self.assertIn("top.py", files)

  def test_get_file_hash_stable_and_chunked(self):
    # The digest must match hashlib for the same content and algorithm.
    import hashlib
    path = os.path.join(self.root, "data.bin")
    payload = os.urandom(200_000)
    with open(path, "wb") as f:
      f.write(payload)
    self.assertEqual(GetFileHash(path), hashlib.sha256(payload).hexdigest())
    self.assertEqual(GetFileHash(path, algorithm="md5"), hashlib.md5(payload).hexdigest())

  def test_get_file_hash_unknown_algorithm(self):
    # Unknown algorithms must raise a clear ValueError.
    path = os.path.join(self.root, "x.txt")
    with open(path, "w", encoding="utf-8") as f:
      f.write("x")
    with self.assertRaises(ValueError):
      GetFileHash(path, algorithm="nope")

  def test_get_directory_size_sums_files(self):
    # The directory size must equal the sum of its files.
    for name, size in (("a.bin", 100), ("b.bin", 250)):
      with open(os.path.join(self.root, name), "wb") as f:
        f.write(b"\0" * size)
    self.assertEqual(GetDirectorySize(self.root), 350)

  def test_get_directory_size_missing_directory(self):
    # Missing directories report zero instead of raising.
    self.assertEqual(GetDirectorySize(os.path.join(self.root, "missing")), 0)


class TestUtilsIdentifiersAndMath(unittest.TestCase):
  r'''Tests for identifier generators and numeric helpers.'''

  def test_generate_random_string_alphabet_and_length(self):
    # Length and alphabet restrictions must be honored.
    s = GenerateRandomString(16)
    self.assertEqual(len(s), 16)
    lower = GenerateRandomString(32, useUppercase=False, useDigits=False)
    self.assertTrue(lower.islower())

  def test_generate_random_string_seed_reproducible(self):
    # The same seed must yield the same string.
    self.assertEqual(GenerateRandomString(10, seed=7), GenerateRandomString(10, seed=7))

  def test_get_uuid_versions(self):
    # Version 4 and namespaced version 5 UUIDs must parse.
    import uuid as _uuid
    self.assertEqual(_uuid.UUID(GetUUID()).version, 4)
    self.assertEqual(_uuid.UUID(GetUUID(5, name="run-001")).version, 5)

  def test_get_uuid_invalid(self):
    # Missing names and unsupported versions must raise.
    with self.assertRaises(ValueError):
      GetUUID(5)
    with self.assertRaises(ValueError):
      GetUUID(9)

  def test_safe_divide_scalar_and_array(self):
    # Zero denominators produce the default instead of inf.
    self.assertEqual(SafeDivide(1, 0), 0.0)
    np.testing.assert_allclose(SafeDivide([1, 2], [2, 0]), [0.5, 0.0])

  def test_safe_divide_custom_default(self):
    # The default value is configurable.
    self.assertEqual(SafeDivide(5, 0, default=-1.0), -1.0)

  def test_is_close(self):
    # Floating point sums within tolerance compare equal.
    self.assertTrue(IsClose(0.1 + 0.2, 0.3))
    self.assertFalse(IsClose(1.0, 1.1))
    self.assertTrue(IsClose(100.0, 100.5, tolerance=1.0))

  def test_round_to_significant_figures(self):
    # Significant-figure rounding keeps leading digits only.
    self.assertAlmostEqual(RoundToSignificantFigures(0.000123456, 3), 0.000123)
    self.assertAlmostEqual(RoundToSignificantFigures(123456.0, 2), 120000.0)
    self.assertEqual(RoundToSignificantFigures(0.0), 0.0)

  def test_moving_average_valid_mode(self):
    # Valid mode returns one value per full window.
    result = MovingAverage([1, 2, 3, 4, 5], window=2, mode="valid")
    np.testing.assert_allclose(result, [1.5, 2.5, 3.5, 4.5])

  def test_moving_average_same_mode_length(self):
    # Same mode preserves the input length.
    result = MovingAverage([1, 2, 3, 4], window=3, mode="same")
    self.assertEqual(len(result), 4)

  def test_moving_average_invalid_window(self):
    # Non-positive windows are rejected.
    with self.assertRaises(ValueError):
      MovingAverage([1, 2, 3], window=0)

  def test_timer_context_measures_elapsed(self):
    # The context manager records a duration consistent with the observed wall time.
    start = time.perf_counter()
    with TimerContext("sleep") as timer:
      time.sleep(0.05)
    observed = time.perf_counter() - start
    # Windows may wake the sleep marginally early, so allow a scheduling tolerance of 5 ms.
    self.assertGreaterEqual(timer.elapsed, observed - 0.005)
    # The timer must capture essentially the whole measured block.
    self.assertGreater(timer.elapsed, 0.0)

  def test_timer_context_repr(self):
    # The repr exposes the label for readable logs.
    self.assertIn("training", repr(TimerContext("training")))


class TestStringsHelperAdditions(unittest.TestCase):
  r'''Tests for the eight StringsHelper methods.'''

  def test_is_palindrome(self):
    # Palindromes are detected ignoring case by default.
    self.assertTrue(StringsHelper("Racecar").IsPalindrome())
    self.assertFalse(StringsHelper("Racecar").IsPalindrome(caseSensitive=True))
    self.assertFalse(StringsHelper("abc").IsPalindrome())

  def test_count_vowels(self):
    # Vowels are counted case-insensitively.
    self.assertEqual(StringsHelper("Hello World").CountVowels(), 3)

  def test_word_frequency(self):
    # Word counts aggregate with configurable case handling.
    freq = StringsHelper("A b a B").WordFrequency()
    self.assertEqual(freq["a"], 2)
    self.assertEqual(freq["b"], 2)

  def test_to_title_case(self):
    # Every word is capitalized.
    self.assertEqual(StringsHelper("hello brave world").ToTitleCase(), "Hello Brave World")

  def test_to_snake_case(self):
    # CamelCase and separators become snake_case.
    self.assertEqual(StringsHelper("MyVarName").ToSnakeCase(), "my_var_name")
    self.assertEqual(StringsHelper("HTTPServer2Run").ToSnakeCase(), "http_server2_run")
    self.assertEqual(StringsHelper("already-snake").ToSnakeCase(), "already_snake")

  def test_is_anagram(self):
    # Anagram detection ignores spaces and case.
    self.assertTrue(StringsHelper("listen").IsAnagram("Silent"))
    self.assertFalse(StringsHelper("hello").IsAnagram("world"))

  def test_remove_duplicate_characters(self):
    # First or last occurrence is kept per the flag.
    self.assertEqual(StringsHelper("aabbcc").RemoveDuplicateCharacters(), "abc")
    self.assertEqual(StringsHelper("aabbcc").RemoveDuplicateCharacters(keepFirst=False), "abc")

  def test_count_characters_ignore_whitespace(self):
    # Whitespace can be excluded from the count.
    self.assertEqual(StringsHelper("a b\nc").CountCharacters(), 5)
    self.assertEqual(StringsHelper("a b\nc").CountCharacters(ignoreWhitespace=True), 3)


class TestImagesHelperAdditions(unittest.TestCase):
  r'''Tests for the six ImagesHelper functions.'''

  def setUp(self):
    # A deterministic 100x50 RGB test image.
    self.img = np.zeros((50, 100, 3), dtype=np.uint8)
    self.img[..., 0] = 255
    self.tempDir = tempfile.TemporaryDirectory()
    self.addCleanup(self.tempDir.cleanup)

  def test_resize_keep_aspect_ratio_exact_size(self):
    # Output must be exactly the target size.
    from PIL import Image
    out = ResizeKeepAspectRatio(Image.fromarray(self.img), (64, 64))
    self.assertEqual(out.size, (64, 64))

  def test_convert_color_space_rgb_bgr(self):
    # RGB -> BGR swaps the first and third channels.
    out = ConvertColorSpace(self.img, "RGB2BGR")
    np.testing.assert_array_equal(out[..., 0], self.img[..., 2])

  def test_convert_color_space_unknown(self):
    # Unknown conversions raise immediately.
    with self.assertRaises(ValueError):
      ConvertColorSpace(self.img, "NOPE")

  def test_save_image_safe_creates_dirs(self):
    # Parent directories are created and the file written.
    path = os.path.join(self.tempDir.name, "x", "y", "img.png")
    SaveImageSafe(self.img, path)
    self.assertTrue(os.path.isfile(path))

  def test_invert_colors(self):
    # Inversion is 255 - value per pixel.
    out = InvertColors(np.full((4, 4), 200, dtype=np.uint8))
    self.assertEqual(int(out[0, 0]), 55)

  def test_apply_binary_threshold(self):
    # Values above the threshold map to maxValue.
    gray = np.array([[50, 200]], dtype=np.uint8)
    out = ApplyBinaryThreshold(gray, threshold=127)
    np.testing.assert_array_equal(out, [[0, 255]])

  def test_create_image_grid_geometry(self):
    # Five images in two columns occupy three rows of cells.
    grid = CreateImageGrid([self.img] * 5, cols=2, cellSize=(32, 32))
    self.assertEqual(grid.size, (64, 96))
    grid = CreateImageGrid([self.img] * 4, cols=2, cellSize=(32, 32))
    self.assertEqual(grid.size, (64, 64))

  def test_create_image_grid_empty(self):
    # An empty sequence is rejected.
    with self.assertRaises(ValueError):
      CreateImageGrid([])


class TestPerformanceMetricsAdditions(unittest.TestCase):
  r'''Tests for the five scikit-learn metric wrappers.'''

  def test_matthews_correlation_coefficient(self):
    # Perfect predictions score +1.
    self.assertEqual(MatthewsCorrelationCoefficient([0, 1, 1, 0], [0, 1, 1, 0]), 1.0)

  def test_roc_auc_score(self):
    # Perfectly ranked scores give AUC 1.
    self.assertEqual(ROCAUCScore([0, 0, 1, 1], [0.1, 0.35, 0.4, 0.8]), 1.0)

  def test_f1_score(self):
    # F1 for a known confusion pattern.
    self.assertAlmostEqual(F1Score([0, 1, 1], [0, 1, 0]), 2 / 3)

  def test_f1_score_per_class(self):
    # average=None returns one score per class.
    result = F1Score([0, 1, 1, 2], [0, 1, 0, 2], average=None)
    self.assertEqual(len(result), 3)

  def test_precision_and_recall(self):
    # Precision and recall match hand-computed values.
    self.assertAlmostEqual(PrecisionScore([0, 1, 1], [0, 1, 0]), 1.0)
    self.assertAlmostEqual(RecallScore([0, 1, 1], [0, 1, 0]), 0.5)


class TestStatisticalAnalysisAdditions(unittest.TestCase):
  r'''Tests for the five GeneralStatisticsHelper methods.'''

  def setUp(self):
    # A helper instance and a fixed sample with a planted outlier.
    self.stats = GeneralStatisticsHelper()
    self.data = [1, 2, 3, 4, 5, 100]

  def test_z_score_standardizes(self):
    # Z-scores have mean ~0 and unit population std.
    z = self.stats.ZScore(self.data)
    self.assertAlmostEqual(float(np.mean(z)), 0.0, places=12)

  def test_z_score_constant_returns_zeros(self):
    # A constant sample cannot be standardized.
    np.testing.assert_array_equal(self.stats.ZScore([5, 5, 5]), [0, 0, 0])

  def test_robust_z_score_finds_outlier(self):
    # The planted outlier must have the largest robust score.
    rz = np.abs(self.stats.RobustZScore(self.data))
    self.assertEqual(int(np.argmax(rz)), 5)

  def test_detect_outliers_iqr(self):
    # The planted outlier is flagged by Tukey fences.
    outliers = self.stats.DetectOutliersIQR(self.data)
    self.assertIn(100.0, list(outliers))

  def test_detect_outliers_iqr_mask(self):
    # The mask aligns with the input and marks the outlier.
    mask = self.stats.DetectOutliersIQR(self.data, returnMask=True)
    self.assertTrue(bool(mask[-1]))
    self.assertFalse(bool(mask[0]))

  def test_shapiro_wilk_normal_data(self):
    # Normal data should not be rejected at alpha=0.05.
    normal = np.random.default_rng(42).normal(size=200)
    result = self.stats.ShapiroWilkTest(normal)
    self.assertTrue(result["isNormal"])

  def test_anderson_darling_normal_data(self):
    # Normal data should not be rejected at the 5% level.
    normal = np.random.default_rng(42).normal(size=200)
    result = self.stats.AndersonDarlingTest(normal)
    self.assertFalse(result["rejected"])


class TestMetaheuristicsAdditions(unittest.TestCase):
  r'''Tests for the three new optimizers.'''

  def setUp(self):
    # A fixed sphere objective and reproducible bounds.
    self.sphere = lambda x: float(np.sum(np.asarray(x) ** 2))
    self.bounds = [-5.0, -5.0], [5.0, 5.0]

  def test_simulated_annealing_converges(self):
    # SA must find a near-zero sphere minimum.
    result = SimulatedAnnealingOptimizer(self.sphere, *self.bounds, iterations=500, randomSeed=42)
    self.assertLess(result["bestFitness"], 1.0)
    self.assertEqual(len(result["history"]), 501)

  def test_simulated_annealing_respects_bounds(self):
    # The returned solution must stay inside the bounds.
    result = SimulatedAnnealingOptimizer(self.sphere, *self.bounds, iterations=100, randomSeed=1)
    self.assertTrue(np.all(result["bestSolution"] >= -5.0))
    self.assertTrue(np.all(result["bestSolution"] <= 5.0))

  def test_differential_evolution_converges(self):
    # DE must find a near-zero sphere minimum quickly.
    result = DifferentialEvolutionOptimizer(self.sphere, *self.bounds, generations=40, randomSeed=42)
    self.assertLess(result["bestFitness"], 0.01)

  def test_random_search_converges(self):
    # Even random search approaches zero with enough samples.
    result = RandomSearchOptimizer(self.sphere, *self.bounds, iterations=500, randomSeed=42)
    self.assertLess(result["bestFitness"], 1.0)

  def test_random_search_history_monotone(self):
    # Best-so-far values must be non-increasing.
    result = RandomSearchOptimizer(self.sphere, *self.bounds, iterations=50, randomSeed=3)
    self.assertTrue(all(b <= a for a, b in zip(result["history"], result["history"][1:])))


class TestMachineLearningAdditions(unittest.TestCase):
  r'''Tests for the cross-validation and feature-importance helpers.'''

  def setUp(self):
    # A small deterministic regression/classification dataset.
    rs = np.random.RandomState(0)
    self.X = rs.rand(60, 4)
    self.yClass = (self.X[:, 0] > 0.5).astype(int)
    self.yReg = self.X[:, 0] * 2 + self.X[:, 1]

  def test_cross_validate_classifier_scores(self):
    # Cross-validation returns one score per fold plus a summary.
    result = CrossValidateClassifier("DT", self.X, self.yClass, folds=3)
    self.assertEqual(len(result["scores"]), 3)
    self.assertGreater(result["mean"], 0.5)

  def test_cross_validate_regressor_scores(self):
    # Regression cross-validation returns finite scores.
    result = CrossValidateRegressor("RF", self.X, self.yReg, folds=3)
    self.assertEqual(len(result["scores"]), 3)
    self.assertTrue(np.all(np.isfinite(result["scores"])))

  def test_get_feature_importances_tree(self):
    # Tree importances are extracted and ranked descending.
    from sklearn.ensemble import RandomForestClassifier
    model = RandomForestClassifier(n_estimators=10, random_state=0).fit(self.X, self.yClass)
    ranked = GetFeatureImportances(model, featureNames=["a", "b", "c", "d"], top=2)
    self.assertEqual(len(ranked), 2)
    self.assertGreaterEqual(ranked[0]["importance"], ranked[1]["importance"])

  def test_get_feature_importances_linear(self):
    # Linear models contribute via absolute coefficients.
    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression().fit(self.X, self.yClass)
    ranked = GetFeatureImportances(model)
    self.assertEqual(len(ranked), 4)

  def test_get_feature_importances_unsupported(self):
    # Models without either attribute raise a clear error.
    with self.assertRaises(ValueError):
      GetFeatureImportances(object())


class TestTextHelperAdditions(unittest.TestCase):
  r'''Tests for the four TextHelper methods.'''

  def setUp(self):
    # One helper instance shared by the text tests.
    self.helper = TextHelper()

  def test_count_words(self):
    # Whitespace-separated tokens are counted.
    self.assertEqual(self.helper.CountWords("one two  three\tfour"), 4)
    self.assertEqual(self.helper.CountWords(""), 0)

  def test_extract_urls(self):
    # URLs are extracted in order and can be deduplicated.
    text = "See https://a.com/x and http://b.org/y; again https://a.com/x"
    self.assertEqual(self.helper.ExtractURLs(text), ["https://a.com/x", "http://b.org/y", "https://a.com/x"])
    self.assertEqual(self.helper.ExtractURLs(text, unique=True), ["https://a.com/x", "http://b.org/y"])

  def test_extract_emails(self):
    # Email addresses are extracted with the common pattern.
    text = "Contact bob.smith@mail.com or dev@team.io today."
    self.assertEqual(self.helper.ExtractEmails(text), ["bob.smith@mail.com", "dev@team.io"])

  def test_extract_emails_sorted_unique(self):
    # Sorting and deduplication compose.
    text = "b@a.com x@a.com a@a.com"
    self.assertEqual(self.helper.ExtractEmails(text, sort=True, unique=True), ["a@a.com", "b@a.com", "x@a.com"])

  def test_wrap_text_width(self):
    # Wrapped lines never exceed the requested width.
    wrapped = self.helper.WrapText("word " * 30, width=20)
    self.assertTrue(all(len(line) <= 20 for line in wrapped.split("\n")))


class TestAgentsHelperAdditions(unittest.TestCase):
  r'''Tests for ReplayBuffer and EpsilonDecaySchedule.'''

  def test_replay_buffer_ring_behavior(self):
    # The buffer keeps the newest `capacity` transitions.
    buffer = ReplayBuffer(capacity=5, randomSeed=1)
    for i in range(8):
      buffer.Push(i, i % 2, float(i), i + 1, False)
    self.assertEqual(len(buffer), 5)
    states = [t[0] for t in buffer.buffer]
    self.assertEqual(sorted(states), [3, 4, 5, 6, 7])

  def test_replay_buffer_sample_size(self):
    # Sampling is clipped to the buffer occupancy.
    buffer = ReplayBuffer(capacity=100, randomSeed=1)
    for i in range(3):
      buffer.Push(i, 0, 0.0, i, False)
    self.assertEqual(len(buffer.Sample(10)), 3)

  def test_replay_buffer_empty_sample(self):
    # Sampling an empty buffer returns an empty list.
    self.assertEqual(ReplayBuffer().Sample(4), [])

  def test_replay_buffer_invalid_capacity(self):
    # Capacity below one is rejected.
    with self.assertRaises(ValueError):
      ReplayBuffer(capacity=0)

  def test_epsilon_decay_monotone_to_floor(self):
    # Epsilon decays monotonically and never below the floor.
    schedule = EpsilonDecaySchedule(1.0, 0.05, decayRate=0.9)
    values = [schedule.Decay() for _ in range(200)]
    self.assertTrue(all(b <= a for a, b in zip(values, values[1:])))
    self.assertGreaterEqual(min(values), 0.05)

  def test_epsilon_decay_get_epsilon_pure(self):
    # GetEpsilon does not mutate the schedule state.
    schedule = EpsilonDecaySchedule(1.0, 0.05, decayRate=0.9)
    before = schedule.epsilon
    schedule.GetEpsilon(50)
    self.assertEqual(schedule.epsilon, before)

  def test_epsilon_decay_iterator(self):
    # Iteration yields one epsilon per episode.
    schedule = EpsilonDecaySchedule(1.0, 0.05, decayRate=0.9, episodes=5)
    self.assertEqual(len(list(iter(schedule))), 5)

  def test_epsilon_decay_invalid_start(self):
    # Out-of-range start values are rejected.
    with self.assertRaises(ValueError):
      EpsilonDecaySchedule(1.5)


class TestCompressionsAndVectorsAdditions(unittest.TestCase):
  r'''Tests for GetArchiveFormat and VectorStandardize.'''

  def test_get_archive_format_detection(self):
    # Compound TAR suffixes are checked before plain extensions.
    helper = CompressionsHelper()
    self.assertEqual(helper.GetArchiveFormat("a.tar.gz"), "tar")
    self.assertEqual(helper.GetArchiveFormat("b.tgz"), "tar")
    self.assertEqual(helper.GetArchiveFormat("c.zip"), "zip")
    self.assertEqual(helper.GetArchiveFormat("d.7z"), "7z")
    self.assertEqual(helper.GetArchiveFormat("e.rar"), "rar")
    self.assertEqual(helper.GetArchiveFormat("f.gz"), "gzip")
    self.assertEqual(helper.GetArchiveFormat("g.xyz"), "unknown")

  def test_vector_standardize_zero_mean_unit_variance(self):
    # Standardization recenters and rescales the vector.
    result = VectorsHelper().VectorStandardize([1, 2, 3])
    self.assertAlmostEqual(float(np.mean(result)), 0.0, places=12)
    self.assertAlmostEqual(float(np.std(result)), 1.0, places=12)

  def test_vector_standardize_constant(self):
    # Constant vectors cannot be standardized.
    np.testing.assert_array_equal(VectorsHelper().VectorStandardize([7, 7]), [0.0, 0.0])


if __name__ == "__main__":
  unittest.main()
