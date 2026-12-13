# Unit tests for previously untested modules: PlotsHelper (color palette
# helpers and figure builders), Initializations (environment and seeding
# helpers with side-effect safety), WSIHelper and PyTorchHelper (framework
# tests gated on their optional heavy dependencies being importable).
import json
import os
import random
import sys
import tempfile
import unittest

import numpy as np

from HMB.PlotsHelper import GetRandomCMAPalette, GetCmapColors
from HMB.Initializations import (
  CheckInstalledModules,
  SetEnvironmentVariables,
  IncreaseSysRecursionLimit,
  SetMaxTextChunkSize,
)


class TestPlotsHelper(unittest.TestCase):
  r'''Tests for the PlotsHelper color palette helpers.'''

  def test_get_random_cmap_palette_curated_subset(self):
    # The curated subset must only return known colormap names.
    curated = {
      "tab10", "Set1", "Set2", "Set3", "Pastel1", "Pastel2",
      "Dark2", "Accent", "Paired", "viridis", "plasma", "inferno",
      "magma", "cividis", "tab20", "tab20b", "tab20c",
    }
    for _ in range(20):
      self.assertIn(GetRandomCMAPalette(fromAll=False), curated)

  def test_get_random_cmap_palette_from_all(self):
    # All registered colormaps are valid candidates.
    import matplotlib.pyplot as plt
    for _ in range(5):
      self.assertIn(GetRandomCMAPalette(fromAll=True), plt.colormaps())

  def test_get_cmap_colors_count(self):
    # The helper returns exactly the requested number of colors.
    colors = GetCmapColors("viridis", 7)
    self.assertEqual(len(colors), 7)

  def test_get_cmap_colors_rgb_values(self):
    # Colors decode to RGBA tuples with channels in [0, 1].
    for color in GetCmapColors("plasma", 4):
      self.assertEqual(len(color), 4)
      for channel in color:
        self.assertGreaterEqual(channel, 0.0)
        self.assertLessEqual(channel, 1.0)

  def test_get_cmap_colors_dark_only_respects_threshold(self):
    # Dark-only mode returns colors whose brightness stays under the threshold.
    colors = GetCmapColors("viridis", 10, darkColorsOnly=True, darknessThreshold=0.7)
    self.assertGreaterEqual(len(colors), 1)
    for rgba in colors:
      self.assertLessEqual(float(sum(rgba[:3]) / 3.0), 0.7 + 1e-6)


class TestInitializations(unittest.TestCase):
  r'''Tests for Initializations helpers (with environment restoration).'''

  def setUp(self):
    # Snapshot the environment variables the helpers touch.
    self.saved = {
      key: os.environ.get(key)
      for key in (
        "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
        "CUDA_DEVICE_ORDER", "PYTORCH_MAX_NUM_THREADS", "NUMEXPR_NUM_THREADS",
      )
    }
    self.recursionLimit = sys.getrecursionlimit()

  def tearDown(self):
    # Restore the original environment and recursion limit.
    for key, value in self.saved.items():
      if (value is None):
        os.environ.pop(key, None)
      else:
        os.environ[key] = value
    sys.setrecursionlimit(self.recursionLimit)

  def test_check_installed_modules_success(self):
    # Stdlib modules must be reported as installed without raising.
    CheckInstalledModules(["json", "math"])

  def test_check_installed_modules_failure(self):
    # A missing module raises ImportError with an install hint.
    with self.assertRaises(ImportError):
      CheckInstalledModules(["definitely_not_a_module_xyz"])

  def test_set_environment_variables(self):
    # The thread variables are all set to the requested value.
    SetEnvironmentVariables(defaultThreads=3)
    self.assertEqual(os.environ["OPENBLAS_NUM_THREADS"], "3")
    self.assertEqual(os.environ["MKL_NUM_THREADS"], "3")
    self.assertEqual(os.environ["OMP_NUM_THREADS"], "3")
    self.assertEqual(os.environ["NUMEXPR_NUM_THREADS"], "3")
    self.assertEqual(os.environ["PYTORCH_MAX_NUM_THREADS"], "3")
    self.assertEqual(os.environ["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")

  def test_increase_sys_recursion_limit(self):
    # The recursion limit is raised to the requested value.
    IncreaseSysRecursionLimit(limit=20000)
    self.assertGreaterEqual(sys.getrecursionlimit(), 20000)

  def test_set_max_text_chunk_size(self):
    # The text chunk size helper runs without raising.
    SetMaxTextChunkSize(maxChunkSize=1024)


# The heavy modules import torch at module level, so their tests are skipped
# automatically wherever the deep-learning stack is not installed.
try:
  import torch  # noqa: F401
  TORCH_AVAILABLE = True
except ImportError:
  TORCH_AVAILABLE = False

try:
  import openslide  # noqa: F401
  OPENSLIDE_AVAILABLE = True
except ImportError:
  OPENSLIDE_AVAILABLE = False


@unittest.skipUnless(TORCH_AVAILABLE, "torch is not installed")
class TestPyTorchHelper(unittest.TestCase):
  r'''Tests for PyTorchHelper utilities (run where torch is installed).'''

  def test_module_imports(self):
    # The module must import cleanly with the explicit imports.
    from HMB import PyTorchHelper
    self.assertTrue(hasattr(PyTorchHelper, "CreateTimmModel"))

  def test_stain_jitter_transforms_available(self):
    # Regression: StainJitter.forward must find torchvision transforms.
    from HMB.WSIHelper import StainJitter
    from torchvision import transforms as tvtransforms
    import PIL.Image
    jitter = StainJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05)
    img = PIL.Image.new("RGB", (16, 16), (120, 60, 60))
    out = jitter(img)
    self.assertEqual(out.size, (16, 16))


@unittest.skipUnless(TORCH_AVAILABLE, "torch is not installed")
class TestWSIHelper(unittest.TestCase):
  r'''Tests for WSIHelper's framework-free geometry and annotation readers.'''

  def setUp(self):
    # A fresh temporary directory for annotation files.
    self.tempDir = tempfile.TemporaryDirectory()
    self.addCleanup(self.tempDir.cleanup)
    self.root = self.tempDir.name

  def test_read_geojson_annotations_feature_collection(self):
    # A FeatureCollection with two features yields two annotations.
    from HMB.WSIHelper import ReadGeoJSONAnnotations
    geo = {
      "type": "FeatureCollection",
      "features": [
        {"type": "Feature", "id": 1, "properties": {"class": "tumor"},
         "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [10, 0], [10, 10], [0, 0]]]}},
        {"type": "Feature", "id": 2, "properties": {"class": "normal"},
         "geometry": {"type": "Polygon", "coordinates": [[[20, 20], [30, 20], [30, 30], [20, 20]]]}},
      ],
    }
    path = os.path.join(self.root, "ann.geojson")
    with open(path, "w", encoding="utf-8") as f:
      json.dump(geo, f)
    annotations = ReadGeoJSONAnnotations(path)
    self.assertEqual(len(annotations), 2)
    self.assertEqual(annotations[0]["properties"]["class"], "tumor")

  def test_read_geojson_annotations_missing_file(self):
    # Missing files return an empty list instead of raising.
    from HMB.WSIHelper import ReadGeoJSONAnnotations
    self.assertEqual(ReadGeoJSONAnnotations(os.path.join(self.root, "nope.geojson")), [])

  def test_draw_polygon_on_image_outline(self):
    # The polygon outline draws red pixels on a white canvas.
    from HMB.WSIHelper import DrawPolygonOnImage
    canvas = np.full((50, 50, 3), 255, dtype=np.uint8)
    out = DrawPolygonOnImage(canvas, [(10, 10), (40, 10), (40, 40), (10, 40)], outlineColor=(255, 0, 0), width=2)
    self.assertEqual(out.shape, (50, 50, 3))
    reds = np.sum((out[..., 0] > 200) & (out[..., 1] < 100) & (out[..., 2] < 100))
    self.assertGreater(int(reds), 10)


if __name__ == "__main__":
  unittest.main()
