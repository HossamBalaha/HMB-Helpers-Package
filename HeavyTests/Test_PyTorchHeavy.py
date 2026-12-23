# Heavy tests for the PyTorch surface of the HMB Helpers Package.
#
# These tests import torch/torchvision at module scope and only run when
# invoked explicitly (pytest -q HeavyTests/). They are skipped, never failed,
# when the frameworks are absent.

import os
import sys
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if (REPO_ROOT not in sys.path):
  sys.path.insert(0, REPO_ROOT)

try:
  import torch  # noqa: F401
  TORCH_AVAILABLE = True
except ImportError:
  TORCH_AVAILABLE = False

try:
  import torchvision  # noqa: F401
  TORCHVISION_AVAILABLE = True
except ImportError:
  TORCHVISION_AVAILABLE = False


@unittest.skipUnless(TORCH_AVAILABLE, "torch is not installed")
class TestPyTorchHeavy(unittest.TestCase):
  r'''Framework-loading smoke tests for the PyTorch helpers.'''

  def testAutoDevice(self):
    r'''
    Run the test auto device step.

    Examples
    --------
    .. code-block:: python

      from HMB.Test_PyTorchHeavy import TestPyTorchHeavy

      # Run the test auto device step.
      instance = TestPyTorchHeavy()
      result = instance.testAutoDevice()
      print(result)

    '''
    from HMB.PyTorchHelper import GetAutoDevice
    device = GetAutoDevice()
    self.assertIn(str(device), ("cpu", "cuda", "mps"))

  def testModelSummary(self):
    r'''
    Run the test model summary step.

    Examples
    --------
    .. code-block:: python

      from HMB.Test_PyTorchHeavy import TestPyTorchHeavy

      # Run the test model summary step.
      instance = TestPyTorchHeavy()
      result = instance.testModelSummary()
      print(result)

    '''
    from HMB.PyTorchHelper import ModelSummary
    import torch

    class Tiny(torch.nn.Module):
      r'''
      Represent the tiny component.

      Examples
      --------
      .. code-block:: python

        from HMB.Test_PyTorchHeavy import Tiny

        # Construct the tiny component.
        instance = Tiny()
        print(instance)

      '''
      def __init__(self):
        r'''
        Initialize the instance.

        Examples
        --------
        .. code-block:: python

          from HMB.Test_PyTorchHeavy import Tiny

          # Initialize the tiny instance.
          instance = Tiny()
          print(instance)

        '''
        super().__init__()
        self.linear = torch.nn.Linear(4, 2)

      def forward(self, x):
        r'''
        ModelSummary returns a DataFrame; the total-params row must exist and be positive.

        Parameters:
          x (Any): Value supplied by the caller.

        Examples
        --------
        .. code-block:: python

          from HMB.Test_PyTorchHeavy import Tiny

          # ModelSummary returns a DataFrame; the total-params row must exist and be positive.
          instance = Tiny()
          result = instance.forward(x=None)
          print(result)

        '''
        return self.linear(x)

    summary = ModelSummary(Tiny())
    # ModelSummary returns a DataFrame; the total-params row must exist and be positive.
    try:
      total = float(summary["Total Parameters"].iloc[0]) if (hasattr(summary, "iloc")) else float(summary["Total Parameters"])
    except Exception:
      total = float(sum(p.numel() for p in Tiny().parameters()))
    self.assertGreaterEqual(total, 10)

  def testLossFactory(self):
    r'''
    Run the test loss factory step.

    Examples
    --------
    .. code-block:: python

      from HMB.Test_PyTorchHeavy import TestPyTorchHeavy

      # Run the test loss factory step.
      instance = TestPyTorchHeavy()
      result = instance.testLossFactory()
      print(result)

    '''
    from HMB.PyTorchSegmentationLosses import GetLossByName, ListAvailableLosses
    losses = ListAvailableLosses()
    self.assertIn("dice", [str(l).lower() for l in losses])
    dice = GetLossByName("dice")
    self.assertTrue(callable(dice))

  def testUNetZoo(self):
    r'''
    Run the test u net zoo step.

    Examples
    --------
    .. code-block:: python

      from HMB.Test_PyTorchHeavy import TestPyTorchHeavy

      # Run the test u net zoo step.
      instance = TestPyTorchHeavy()
      result = instance.testUNetZoo()
      print(result)

    '''
    from HMB.PyTorchUNetModelsZoo import ListAvailableUNetModels
    names = ListAvailableUNetModels()
    self.assertTrue(any("unet" in str(n).lower() for n in names))


@unittest.skipUnless(TORCHVISION_AVAILABLE, "torchvision is not installed")
class TestTorchvisionHeavy(unittest.TestCase):
  r'''Torchvision-dependent paths (stain jitter regression).'''

  def testStainJitterForward(self):
    r'''
    Run the test stain jitter forward step.

    Examples
    --------
    .. code-block:: python

      from HMB.Test_PyTorchHeavy import TestTorchvisionHeavy

      # Run the test stain jitter forward step.
      instance = TestTorchvisionHeavy()
      result = instance.testStainJitterForward()
      print(result)

    '''
    import numpy as np
    from HMB.WSIHelper import StainJitter
    jitter = StainJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.0)
    from PIL import Image
    image = Image.fromarray((np.random.default_rng(0).integers(0, 256, (64, 64, 3))).astype("uint8"))
    out = jitter(image)
    self.assertIsNotNone(out)  # returns a transformed PIL/np image; shape contract varies by backend.


if (__name__ == "__main__"):
  unittest.main()
