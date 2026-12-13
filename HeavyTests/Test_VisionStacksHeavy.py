# Heavy tests for the timm / transformers / Ultralytics surfaces.
# Skipped (not failed) when the target library is absent; run explicitly
# with `pytest -q HeavyTests/`.

import os
import sys
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if (REPO_ROOT not in sys.path):
  sys.path.insert(0, REPO_ROOT)

try:
  import timm  # noqa: F401
  TIMM_AVAILABLE = True
except ImportError:
  TIMM_AVAILABLE = False

try:
  import transformers  # noqa: F401
  TRANSFORMERS_AVAILABLE = True
except ImportError:
  TRANSFORMERS_AVAILABLE = False

try:
  import ultralytics  # noqa: F401
  ULTRALYTICS_AVAILABLE = True
except ImportError:
  ULTRALYTICS_AVAILABLE = False


@unittest.skipUnless(TIMM_AVAILABLE, "timm is not installed")
class TestTimmHeavy(unittest.TestCase):
  r'''timm-loading tests (embedding backbones).'''

  def testImagesToEmbeddingsModule(self):
    # The embedding helper exposes its model registry lazily; assert the module loads.
    import HMB.ImagesToEmbeddings as I2E
    self.assertTrue(hasattr(I2E, "TransformersEmbeddingModel") or hasattr(I2E, "ExtractEmbeddings"))


@unittest.skipUnless(TRANSFORMERS_AVAILABLE, "transformers is not installed")
class TestTransformersHeavy(unittest.TestCase):
  r'''transformers-loading tests.'''

  def testAttentionMapsModule(self):
    import HMB.AttentionMapsHelper as AMH
    self.assertTrue(hasattr(AMH, "SaveAttentionMaps") or hasattr(AMH, "AttentionMapsVisualizer"))


@unittest.skipUnless(ULTRALYTICS_AVAILABLE, "ultralytics is not installed")
class TestUltralyticsHeavy(unittest.TestCase):
  r'''Ultralytics (YOLO) loading tests.'''

  def testYOLOHelpers(self):
    import HMB.YOLOHelper as YH
    self.assertTrue(hasattr(YH, "ConvertBoundingBoxFormat") or hasattr(YH, "ValidateYoloLabels"))


if (__name__ == "__main__"):
  unittest.main()
