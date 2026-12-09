import os
import pickle
import shutil
import tempfile
import unittest
import numpy as np
import cv2
from PIL import Image
from HMB.ImagesHelper import (
  CorrectIllumination,
  CorrectIlluminationFolder,
  RescaleToMpp,
  RescaleToMppFolder,
  GetTissueMask,
  IsTissueTile,
  CalculateFractalDimension,
  CalculatePairwiseDistances,
  ConvertColorSpace,
)
from HMB.DatasetsHelper import (
  MergeDatasetClasses,
  LoadEmbeddingsLUT,
  CombineEmbeddingsLUTs,
  GetBalancedSubsetIndices,
)


class TestCorrectIllumination(unittest.TestCase):
  '''
  Unit tests for the flat-field illumination correction helpers.
  '''

  def setUp(self):
    # Build a grayscale ramp with a strong multiplicative shading field.
    base = np.tile(np.linspace(40, 200, 64, dtype=np.uint8), (64, 1))
    shading = np.linspace(1.0, 0.3, 64, dtype=np.float32)[:, None]
    self.shadedGray = (base.astype(np.float32) * shading).clip(0, 255).astype(np.uint8)
    # Color version repeats the same shading over three channels.
    self.shadedColor = np.stack([self.shadedGray] * 3, axis=-1)

  def test_output_shape_and_dtype(self):
    corrected = CorrectIllumination(self.shadedColor, kernelSize=31)
    self.assertEqual(corrected.shape, self.shadedColor.shape)
    self.assertEqual(corrected.dtype, np.uint8)

  def test_grayscale_supported(self):
    corrected = CorrectIllumination(self.shadedGray, kernelSize=31)
    self.assertEqual(corrected.ndim, 2)

  def test_pil_input_supported(self):
    corrected = CorrectIllumination(Image.fromarray(self.shadedColor), kernelSize=31)
    self.assertIsInstance(corrected, np.ndarray)

  def test_flattens_shading(self):
    # After correction the column means should vary far less than before.
    before = self.shadedGray.astype(np.float32).mean(axis=0)
    corrected = CorrectIllumination(self.shadedGray, kernelSize=31)
    after = corrected.astype(np.float32).mean(axis=0)
    self.assertLess(after.std(), before.std())

  def test_invalid_kernel_rejected(self):
    with self.assertRaises(ValueError):
      CorrectIllumination(self.shadedGray, kernelSize=64)
    with self.assertRaises(ValueError):
      CorrectIllumination(self.shadedGray, kernelSize=1)

  def test_folder_variant(self):
    with tempfile.TemporaryDirectory() as tmp:
      src = os.path.join(tmp, "in")
      dst = os.path.join(tmp, "out")
      os.makedirs(os.path.join(src, "sub"))
      cv2.imwrite(os.path.join(src, "a.png"), self.shadedColor)
      cv2.imwrite(os.path.join(src, "sub", "b.png"), self.shadedColor)
      open(os.path.join(src, "ignored.txt"), "w").close()
      written = CorrectIlluminationFolder(src, dst, kernelSize=31)
      self.assertEqual(len(written), 2)
      self.assertTrue(os.path.isfile(os.path.join(dst, "sub", "b.png")))
      self.assertFalse(os.path.exists(os.path.join(dst, "ignored.txt")))

  def test_folder_missing_dir_raises(self):
    with self.assertRaises(FileNotFoundError):
      CorrectIlluminationFolder("/nonexistent/dir", "/nonexistent/out")


class TestRescaleToMpp(unittest.TestCase):
  '''
  Unit tests for the microns-per-pixel rescaling helpers.
  '''

  def setUp(self):
    self.img = Image.new("RGB", (100, 50), (128, 128, 128))

  def test_downscale_when_coarser_target(self):
    out = RescaleToMpp(self.img, originalMpp=0.25, targetMpp=0.5)
    self.assertEqual(out.size, (50, 25))

  def test_upscale_when_finer_target(self):
    out = RescaleToMpp(self.img, originalMpp=0.5, targetMpp=0.25)
    self.assertEqual(out.size, (200, 100))

  def test_numpy_roundtrip(self):
    arr = np.zeros((32, 32, 3), dtype=np.uint8)
    out = RescaleToMpp(arr, originalMpp=1.0, targetMpp=2.0)
    self.assertIsInstance(out, np.ndarray)
    self.assertEqual(out.shape[0], 16)

  def test_invalid_mpp_rejected(self):
    with self.assertRaises(ValueError):
      RescaleToMpp(self.img, originalMpp=0.0, targetMpp=0.5)
    with self.assertRaises(ValueError):
      RescaleToMpp(self.img, originalMpp=0.5, targetMpp=-1.0)

  def test_folder_variant(self):
    with tempfile.TemporaryDirectory() as tmp:
      src = os.path.join(tmp, "in")
      dst = os.path.join(tmp, "out")
      os.makedirs(src)
      self.img.save(os.path.join(src, "a.png"))
      written = RescaleToMppFolder(src, dst, originalMpp=0.25, targetMpp=0.5)
      self.assertEqual(len(written), 1)
      with Image.open(written[0]) as reloaded:
        self.assertEqual(reloaded.size, (50, 25))

  def test_folder_missing_dir_raises(self):
    with self.assertRaises(FileNotFoundError):
      RescaleToMppFolder("/nonexistent/dir", "/nonexistent/out", originalMpp=0.25, targetMpp=0.5)


class TestTissueMask(unittest.TestCase):
  '''
  Unit tests for the tissue mask and tile filtering helpers.
  '''

  def setUp(self):
    # A tile that is half bright background, half dark tissue.
    tile = np.full((64, 64, 3), 250, dtype=np.uint8)
    tile[:, :32] = 60
    self.halfTissue = tile
    self.allBackground = np.full((64, 64, 3), 250, dtype=np.uint8)

  def test_mask_is_boolean_and_correct(self):
    mask = GetTissueMask(self.halfTissue)
    self.assertEqual(mask.dtype, bool)
    self.assertAlmostEqual(mask.mean(), 0.5, places=1)

  def test_grayscale_and_pil_supported(self):
    gray = self.halfTissue[:, :, 0]
    self.assertAlmostEqual(GetTissueMask(gray).mean(), 0.5, places=1)
    pilMask = GetTissueMask(Image.fromarray(self.halfTissue))
    self.assertAlmostEqual(pilMask.mean(), 0.5, places=1)

  def test_normalized_float_input_supported(self):
    floated = self.halfTissue.astype(np.float32) / 255.0
    self.assertAlmostEqual(GetTissueMask(floated).mean(), 0.5, places=1)

  def test_invalid_threshold_rejected(self):
    with self.assertRaises(ValueError):
      GetTissueMask(self.halfTissue, threshold=300)

  def test_tile_decision(self):
    self.assertTrue(IsTissueTile(self.halfTissue, minTissueRatio=0.2))
    self.assertFalse(IsTissueTile(self.allBackground, minTissueRatio=0.2))
    # A 60%% tissue tile must fail a 70%% requirement.
    self.assertFalse(IsTissueTile(self.halfTissue, minTissueRatio=0.7))

  def test_invalid_ratio_rejected(self):
    with self.assertRaises(ValueError):
      IsTissueTile(self.halfTissue, minTissueRatio=1.5)


class TestFractalDimension(unittest.TestCase):
  '''
  Unit tests for the box-counting fractal dimension helper.
  '''

  def test_filled_square_is_near_two(self):
    filled = np.ones((256, 256), dtype=np.uint8)
    dimension = CalculateFractalDimension(filled)
    self.assertGreater(dimension, 1.7)
    self.assertLess(dimension, 2.3)

  def test_thin_line_is_near_one(self):
    line = np.zeros((256, 256), dtype=np.uint8)
    line[:, 128] = 1
    dimension = CalculateFractalDimension(line)
    self.assertGreater(dimension, 0.6)
    self.assertLess(dimension, 1.3)

  def test_sierpinski_like_pattern_between_one_and_two(self):
    # A sparse cross pattern should sit between a line and a filled area.
    pattern = np.zeros((256, 256), dtype=np.uint8)
    pattern[::4, :] = 1
    dimension = CalculateFractalDimension(pattern)
    self.assertGreater(dimension, 1.0)
    self.assertLess(dimension, 2.0)

  def test_empty_mask_rejected(self):
    with self.assertRaises(ValueError):
      CalculateFractalDimension(np.zeros((64, 64), dtype=np.uint8))

  def test_tiny_mask_rejected(self):
    with self.assertRaises(ValueError):
      CalculateFractalDimension(np.ones((4, 4), dtype=np.uint8))


class TestPairwiseDistances(unittest.TestCase):
  '''
  Unit tests for the pairwise distance matrix helper.
  '''

  def test_known_distances(self):
    points = np.array([[0.0, 0.0], [3.0, 4.0], [0.0, 4.0]])
    distances = CalculatePairwiseDistances(points)
    self.assertEqual(distances.shape, (3, 3))
    self.assertAlmostEqual(distances[0, 1], 5.0, places=6)
    self.assertAlmostEqual(distances[0, 2], 4.0, places=6)
    self.assertAlmostEqual(distances[1, 2], 3.0, places=6)

  def test_symmetric_zero_diagonal(self):
    points = np.random.default_rng(0).normal(size=(6, 3))
    distances = CalculatePairwiseDistances(points)
    self.assertTrue(np.allclose(distances, distances.T))
    self.assertTrue(np.allclose(np.diag(distances), 0.0))

  def test_list_input_and_3d_points(self):
    distances = CalculatePairwiseDistances([[0, 0, 0], [2, 0, 0]])
    self.assertAlmostEqual(distances[0, 1], 2.0, places=6)

  def test_empty_rejected(self):
    with self.assertRaises(ValueError):
      CalculatePairwiseDistances([])


class TestConvertColorSpaceNewCodes(unittest.TestCase):
  '''
  Unit tests for the newly added XYZ/LUV/YCrCb color-space codes.
  '''

  def setUp(self):
    self.rgb = np.random.default_rng(1).integers(0, 255, size=(16, 16, 3), dtype=np.uint8)

  def test_new_codes_roundtrip(self):
    # YCrCb is integer-exact in 8-bit; XYZ/LUV roundtrip within uint8 quantization error.
    converted = ConvertColorSpace(self.rgb, "BGR2YCrCb")
    restored = ConvertColorSpace(converted, "YCrCb2BGR")
    self.assertLess(np.abs(restored.astype(int) - self.rgb.astype(int)).max(), 3)
    for forward, inverse in [("BGR2XYZ", "XYZ2BGR"), ("BGR2LUV", "LUV2BGR")]:
      converted = ConvertColorSpace(self.rgb, forward)
      restored = ConvertColorSpace(converted, inverse)
      self.assertLess(np.abs(restored.astype(int) - self.rgb.astype(int)).max(), 24, forward)

  def test_outputs_differ(self):
    xyz = ConvertColorSpace(self.rgb, "BGR2XYZ")
    luv = ConvertColorSpace(self.rgb, "BGR2LUV")
    ycrcb = ConvertColorSpace(self.rgb, "BGR2YCrCb")
    self.assertFalse(np.array_equal(xyz, luv))
    self.assertFalse(np.array_equal(xyz, ycrcb))

  def test_unknown_conversion_still_raises(self):
    with self.assertRaises(ValueError):
      ConvertColorSpace(self.rgb, "RGB2Pantone")


class TestMergeDatasetClasses(unittest.TestCase):
  '''
  Unit tests for the class-folder merging helper.
  '''

  def setUp(self):
    self.tmp = tempfile.mkdtemp()
    self.source = os.path.join(self.tmp, "src")
    self.target = os.path.join(self.tmp, "dst")
    for split in ("train", "val"):
      for cls in ("Low", "High", "Normal"):
        clsDir = os.path.join(self.source, split, cls)
        os.makedirs(clsDir)
        for i in range(2):
          open(os.path.join(clsDir, f"{cls}_{i}.txt"), "w").close()

  def tearDown(self):
    shutil.rmtree(self.tmp, ignore_errors=True)

  def test_merge_groups(self):
    counts = MergeDatasetClasses(
      self.source, self.target,
      mergeGroups={"Tumor": ["Low", "High"], "Normal": ["Normal"]},
    )
    self.assertEqual(counts["train"], 6)
    self.assertEqual(counts["val"], 6)
    self.assertTrue(os.path.isfile(os.path.join(self.target, "train", "Tumor", "Low_0.txt")))
    self.assertTrue(os.path.isfile(os.path.join(self.target, "train", "Tumor", "High_1.txt")))
    self.assertEqual(len(os.listdir(os.path.join(self.target, "train", "Tumor"))), 4)

  def test_unlisted_classes_ignored(self):
    MergeDatasetClasses(self.source, self.target, mergeGroups={"Tumor": ["Low"]})
    self.assertFalse(os.path.exists(os.path.join(self.target, "train", "High")))
    self.assertFalse(os.path.exists(os.path.join(self.target, "train", "Normal")))

  def test_source_untouched_when_copying(self):
    MergeDatasetClasses(self.source, self.target, mergeGroups={"Tumor": ["Low", "High"]})
    self.assertTrue(os.path.isfile(os.path.join(self.source, "train", "Low", "Low_0.txt")))

  def test_move_mode_removes_source_files(self):
    MergeDatasetClasses(self.source, self.target, mergeGroups={"Tumor": ["Low"]}, copyFiles=False)
    self.assertFalse(os.path.exists(os.path.join(self.source, "train", "Low", "Low_0.txt")))

  def test_missing_split_skipped(self):
    counts = MergeDatasetClasses(self.source, self.target, mergeGroups={"Tumor": ["Low"]}, splits=("train", "test"))
    self.assertIn("train", counts)
    self.assertNotIn("test", counts)

  def test_conflicting_mapping_rejected(self):
    with self.assertRaises(ValueError):
      MergeDatasetClasses(self.source, self.target, mergeGroups={"A": ["Low"], "B": ["Low"]})

  def test_missing_source_raises(self):
    with self.assertRaises(FileNotFoundError):
      MergeDatasetClasses(os.path.join(self.tmp, "nope"), self.target, mergeGroups={"A": ["Low"]})


class TestEmbeddingsLUT(unittest.TestCase):
  '''
  Unit tests for the embeddings lookup-table helpers.
  '''

  def setUp(self):
    self.tmp = tempfile.mkdtemp()
    # Two encoders over the same three cases; class is the first key token.
    self.lutA = {
      "Cat_img01": np.array([1.0, 2.0]),
      "Cat_img02": np.array([3.0, 4.0]),
      "Dog_img03": np.array([5.0, 6.0]),
    }
    self.lutB = {
      "Cat_img01": np.array([10.0]),
      "Cat_img02": np.array([20.0]),
      "Dog_img03": np.array([30.0]),
      "Dog_img04": np.array([40.0]),
    }
    self.pathA = os.path.join(self.tmp, "a.p")
    self.pathB = os.path.join(self.tmp, "b.p")
    with open(self.pathA, "wb") as f:
      pickle.dump(self.lutA, f)
    with open(self.pathB, "wb") as f:
      pickle.dump(self.lutB, f)

  def tearDown(self):
    shutil.rmtree(self.tmp, ignore_errors=True)

  def test_load_embeddings_lut(self):
    embeddings, cases, labels = LoadEmbeddingsLUT(self.pathA)
    self.assertEqual(cases, ["Cat_img01", "Cat_img02", "Dog_img03"])
    self.assertEqual(labels, ["Cat", "Cat", "Dog"])
    self.assertEqual(len(embeddings), 3)
    np.testing.assert_array_equal(embeddings[0], [1.0, 2.0])

  def test_load_missing_file_raises(self):
    with self.assertRaises(FileNotFoundError):
      LoadEmbeddingsLUT(os.path.join(self.tmp, "missing.p"))

  def test_load_non_dict_raises(self):
    badPath = os.path.join(self.tmp, "bad.p")
    with open(badPath, "wb") as f:
      pickle.dump([1, 2, 3], f)
    with self.assertRaises(ValueError):
      LoadEmbeddingsLUT(badPath)

  def test_combine_concat(self):
    combined, cases = CombineEmbeddingsLUTs([self.pathA, self.pathB], mode="concat")
    self.assertEqual(cases, ["Cat_img01", "Cat_img02", "Dog_img03"])
    np.testing.assert_array_equal(combined["Cat_img01"], [1.0, 2.0, 10.0])
    # The extra case in B is correctly skipped.
    self.assertNotIn("Dog_img04", combined)

  def test_combine_average_requires_equal_lengths(self):
    with self.assertRaises(ValueError):
      CombineEmbeddingsLUTs([self.pathA, self.pathB], mode="average")

  def test_combine_average(self):
    lutC = {key: vector * 2 for key, vector in self.lutA.items()}
    pathC = os.path.join(self.tmp, "c.p")
    with open(pathC, "wb") as f:
      pickle.dump(lutC, f)
    combined, _ = CombineEmbeddingsLUTs([self.pathA, pathC], mode="average")
    np.testing.assert_array_equal(combined["Cat_img01"], [1.5, 3.0])

  def test_combine_saves_output(self):
    outPath = os.path.join(self.tmp, "combined.p")
    CombineEmbeddingsLUTs([self.pathA, self.pathB], mode="concat", outputPath=outPath)
    with open(outPath, "rb") as f:
      reloaded = pickle.load(f)
    np.testing.assert_array_equal(reloaded["Dog_img03"], [5.0, 6.0, 30.0])

  def test_combine_validations(self):
    with self.assertRaises(ValueError):
      CombineEmbeddingsLUTs([self.pathA], mode="concat")
    with self.assertRaises(ValueError):
      CombineEmbeddingsLUTs([self.pathA, self.pathB], mode="median")
    with self.assertRaises(FileNotFoundError):
      CombineEmbeddingsLUTs([self.pathA, os.path.join(self.tmp, "missing.p")])


class TestGetBalancedSubsetIndices(unittest.TestCase):
  '''
  Unit tests for the class-balanced subset index helper.
  '''

  def test_balances_imbalanced_labels(self):
    labels = ["A"] * 50 + ["B"] * 10
    indices = GetBalancedSubsetIndices(labels, maxPerClass=10, seed=0)
    selected = [labels[i] for i in indices]
    self.assertEqual(selected.count("A"), 10)
    self.assertEqual(selected.count("B"), 10)
    # Indices remain sorted and unique.
    self.assertEqual(indices, sorted(set(indices)))

  def test_small_classes_kept_entirely(self):
    labels = ["A"] * 3 + ["B"] * 30
    indices = GetBalancedSubsetIndices(labels, maxPerClass=10, seed=0)
    selected = [labels[i] for i in indices]
    self.assertEqual(selected.count("A"), 3)
    self.assertEqual(selected.count("B"), 10)

  def test_numpy_labels_supported(self):
    labels = np.array([0, 0, 0, 0, 1, 1, 2, 2, 2])
    indices = GetBalancedSubsetIndices(labels, maxPerClass=2, seed=1)
    selected = labels[indices]
    self.assertEqual(int((selected == 0).sum()), 2)
    self.assertEqual(int((selected == 1).sum()), 2)
    self.assertEqual(int((selected == 2).sum()), 2)

  def test_reproducible_with_seed(self):
    labels = ["A"] * 40 + ["B"] * 40
    first = GetBalancedSubsetIndices(labels, maxPerClass=5, seed=7)
    second = GetBalancedSubsetIndices(labels, maxPerClass=5, seed=7)
    self.assertEqual(first, second)

  def test_invalid_inputs_rejected(self):
    with self.assertRaises(ValueError):
      GetBalancedSubsetIndices(["A", "B"], maxPerClass=0)
    with self.assertRaises(ValueError):
      GetBalancedSubsetIndices(["A", "A", "A"], maxPerClass=2)


if __name__ == "__main__":
  unittest.main()
