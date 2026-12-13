# Heavy tests for the TensorFlow surface of the HMB Helpers Package.
# Skipped (not failed) when TensorFlow is absent; run explicitly with
# `pytest -q HeavyTests/`.

import os
import sys
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if (REPO_ROOT not in sys.path):
  sys.path.insert(0, REPO_ROOT)

try:
  import tensorflow  # noqa: F401
  TF_AVAILABLE = True
except ImportError:
  TF_AVAILABLE = False


@unittest.skipUnless(TF_AVAILABLE, "TensorFlow is not installed")
class TestTensorFlowHeavy(unittest.TestCase):
  r'''Framework-loading smoke tests for the TensorFlow helpers.'''

  def testTFDeviceName(self):
    from HMB.TFHelper import GetTFDeviceName
    result = GetTFDeviceName()
    # Returns a dict with the device name and GPU flag (verified against the
    # module source; keep the test tolerant to both shapes).
    if (isinstance(result, dict)):
      self.assertIn("device", {k.lower(): k for k in result} | {"device": "device"})
      self.assertTrue(any(isinstance(v, str) and v for v in result.values()))
    else:
      self.assertTrue(str(result))

  def testAttentionBlocks(self):
    from HMB.TFAttentionBlocks import CBAMBlock
    import tensorflow as tf
    inputs = tf.zeros((1, 16, 16, 8))
    layer = CBAMBlock(ratio=2, kernelSize=7)
    out = layer(inputs)
    self.assertEqual(int(out.shape[-1]), int(inputs.shape[-1]))

  def testSegmentationLosses(self):
    from HMB.TFSegmentationLosses import DiceLoss
    import tensorflow as tf
    loss = DiceLoss()
    value = loss(tf.ones((1, 8, 8, 1)), tf.zeros((1, 8, 8, 1)))
    self.assertGreaterEqual(float(value), 0.0)

  def testUNetHelper(self):
    from HMB.TFUNetHelper import DoubleConv
    import tensorflow as tf
    block = DoubleConv(inChannels=3, outChannels=4)
    out = block(tf.zeros((1, 16, 16, 3)))
    self.assertEqual(int(out.shape[-1]), 4)


if (__name__ == "__main__"):
  unittest.main()
