r'''
Helper module of the HMB Helpers Package covering tfu net helper.

'''

import numpy as np
import tensorflow as tf
from typing import Tuple

AVAILABLE_UNETS = [
  "Original", "Legacy",  # Original UNet architecture with standard convolutional blocks and skip connections.
  "Dynamic",  # Dynamic convolutional blocks that adapt their weights based on the input features.
  "MultiResUNet",  # MultiResUNet architecture with multi-resolution blocks for improved feature extraction.
  "R2UNet",  # Recurrent residual convolutional blocks for improved feature representation.
  "TransUNet",  # Transformer-based encoder with a UNet-style decoder for capturing long-range dependencies.
  "CBAMUNet",  # CBAM integrated into the UNet architecture for enhanced feature representation.
  "EfficientUNet",  # EfficientNet-based encoder with a lightweight decoder for efficient segmentation.
  "Residual",  # Residual connections within the encoder and decoder blocks for improved gradient flow.
  "Attention",  # Attention gates for skip connections to focus on relevant features.
  "Mobile",  # Depthwise separable convolutions for lightweight segmentation.
  "SE",  # Squeeze-and-Excitation blocks for channel-wise feature recalibration.
  "ResidualAttention",  # Combines residual connections with attention gates for enhanced feature learning.
  "BoundaryAware",  # Two parallel branches for segmentation and boundary detection.
  "ASPPUNet",  # Incorporates Atrous Spatial Pyramid Pooling (ASPP) in the bottleneck to capture multi-scale context.
  "DenseUNet",  # Dense connectivity pattern where each layer receives inputs from all previous layers.
  # V-Net style residual encoder-decoder commonly used for volumetric/medical segmentation (adapted here to 2D),
  "VNet",
  "SegNet",  # SegNet architecture with encoder-decoder and max-pooling indices for upsampling.
]


def PreparePredTensorToNumpy(predTensor: tf.Tensor, doScale2Image: bool = False) -> np.ndarray:
  r'''
  Utility to convert model output tensor after the sigmoid/softmax activation to a numpy array of class indices.
  It can be used also with the original mask tensor if it is already in the correct format,
  as it handles squeezing and type conversion.

  Short summary:
    Takes the raw output tensor from a TensorFlow model (after activation) and processes it to produce
    a 2D or 3D numpy array of class indices or binary masks. This involves squeezing unnecessary dimensions,
    converting boolean masks to integers if needed, and ensuring the final output is in the
    correct format for evaluation or visualization.

  Parameters:
    predTensor (tensorflow.Tensor): The raw output tensor from the model after activation, expected to be of
      shape [B, H, W, C] or [B, H, W, 1].
    doScale2Image (bool): If True, applies a threshold to convert probabilities to binary mask and scales to
      0..255. Default False.

  Returns:
    numpy.ndarray: The converted prediction array.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.TFUNetHelper import PreparePredTensorToNumpy

    # Utility to convert model output tensor after the sigmoid/softmax activation to a numpy array of ...
    result = PreparePredTensorToNumpy(predTensor=torch.zeros(2, 4))
    print(result)

  '''

  # Ensure tensor is converted to a numpy array.
  if (isinstance(predTensor, tf.Tensor)):
    predNp = predTensor.numpy()
  else:
    predNp = np.array(predTensor)

  # Handle common channel singleton shapes and squeeze them.
  if (predNp.ndim == 4 and predNp.shape[-1] == 1):
    # Squeeze the trailing singleton channel dimension.
    predNp = np.squeeze(predNp, axis=-1)
  elif (predNp.ndim == 4 and predNp.shape[1] == 1):
    # Squeeze the second dimension when channels are leading.
    predNp = np.squeeze(predNp, axis=1)

  # Convert boolean arrays to uint8, otherwise to integer labels.
  if (predNp.dtype == np.bool_):
    predMask = predNp.astype(np.uint8)
  else:
    predMask = predNp.astype(np.int64)

  # Optionally scale probability maps to 0..255 images using a threshold.
  if (doScale2Image):
    predMask = (predMask >= 0.5).astype(np.uint8)
    predMask *= 255
    predMask = predMask.astype(np.uint8)

  # Return the prepared numpy mask.
  return predMask


class DoubleConv(tf.keras.layers.Layer):
  r'''
  Double convolution block used throughout the U-Net encoder and decoder.
  Two consecutive 3x3 Conv2D layers each followed by normalization
  and ReLU activation used as a basic encoder/decoder building block.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.TFUNetHelper import DoubleConv

    # Double convolution block used throughout the U-Net encoder and decoder.
    instance = DoubleConv(
      inChannels=3,
      outChannels=3,
    )

    result = instance.call(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(self, inChannels: int, outChannels: int):
    r'''
    Initializes a double convolution block with two Conv2D layers, each followed by BatchNormalization and ReLU activation.

    Parameters:
      inChannels (int): Number of input channels.
      outChannels (int): Number of output channels.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import DoubleConv

      # Initializes a double convolution block with two Conv2D layers, each followed by BatchNormalizati...
      instance = DoubleConv(
      inChannels=3,
      outChannels=3,
      )

    '''

    super(DoubleConv, self).__init__()
    # Create the first convolution, normalization and activation.
    self.conv1 = tf.keras.layers.Conv2D(outChannels, kernel_size=3, padding="same")
    self.bn1 = tf.keras.layers.BatchNormalization()
    self.act1 = tf.keras.layers.ReLU()
    # Create the second convolution, normalization and activation.
    self.conv2 = tf.keras.layers.Conv2D(outChannels, kernel_size=3, padding="same")
    self.bn2 = tf.keras.layers.BatchNormalization()
    self.act2 = tf.keras.layers.ReLU()

  def call(self, x, training=False):
    r'''
    Forward pass through the double convolution block.

    Parameters:
      x (tensorflow.Tensor): Input tensor of shape [B, H, W, inChannels].
      training (bool): Whether the model is in training mode (affects BatchNormalization).

    Returns:
      tensorflow.Tensor: Output feature map of shape [B, H, W, outChannels].

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.TFUNetHelper import DoubleConv

      # Forward pass through the double convolution block.
      instance = DoubleConv(
      inChannels=3,
      outChannels=3,
      )

      result = instance.call(x=torch.zeros(2, 4))
      print(result)

    '''

    # Apply first conv branch.
    x = self.conv1(x)
    x = self.bn1(x, training=training)
    x = self.act1(x)
    # Apply second conv branch.
    x = self.conv2(x)
    x = self.bn2(x, training=training)
    x = self.act2(x)
    # Return processed tensor.
    return x


class ConfigConv(tf.keras.layers.Layer):
  r'''
  Configurable double-convolution block with selectable normalization, dropout and residual option.
  A DoubleConv-like block with optional normalization type, dropout, and an optional residual connection when input and output channels match.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.TFUNetHelper import ConfigConv

    # Configurable double-convolution block with selectable normalization, dropout and residual option...
    instance = ConfigConv(
      inChannels=3,
      outChannels=3,
    )

    result = instance.call(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(
    self, inChannels: int, outChannels: int, norm: str = "batch", dropout: float = 0.0,
    residual: bool = False
  ):
    r'''
    Initializes a configurable convolutional block with two Conv2D layers, optional normalization, dropout, and residual connection.

    Parameters:
      inChannels (int): Number of input channels.
      outChannels (int): Number of output channels.
      norm (str): Normalization type: "batch" | "instance" | "none".
      dropout (float): Dropout probability applied after the block.
      residual (bool): Whether to add a residual skip when shapes permit.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import ConfigConv

      # Initializes a configurable convolutional block with two Conv2D layers, optional normalization, d...
      instance = ConfigConv(
      inChannels=3,
      outChannels=3,
      )

    '''

    super(ConfigConv, self).__init__()
    # Store residual and dropout configuration.
    self.residual = (residual and (inChannels == outChannels))
    self.dropoutRate = (dropout if (dropout and dropout > 0.0) else 0.0)

    # Helper to create the requested normalization layer.
    def make_norm():
      r'''
      Execute ``make_norm``.

      This helper performs one focused task used by the package's pipelines.

      Returns:
        one of: None; the result of `BatchNormalization(...)`; the result of `LayerNormalization(...)`.

      Examples
      --------
      .. code-block:: python

        from HMB.TFUNetHelper import make_norm

        # Execute ``make_norm``.
        result = make_norm()
        print(result)

      '''

      if (norm == "batch"):
        return tf.keras.layers.BatchNormalization()
      elif (norm == "instance"):
        # InstanceNorm substitute: LayerNormalization over channels.
        return tf.keras.layers.LayerNormalization(axis=[1, 2, 3])
      else:
        return None

    # Create convolutional and activation sub-layers.
    self.conv1 = tf.keras.layers.Conv2D(outChannels, kernel_size=3, padding="same")
    self.norm1 = make_norm()
    self.act1 = tf.keras.layers.ReLU()
    self.conv2 = tf.keras.layers.Conv2D(outChannels, kernel_size=3, padding="same")
    self.norm2 = make_norm()
    self.act2 = tf.keras.layers.ReLU()
    # Create optional dropout layer when configured.
    self.dropout = (tf.keras.layers.Dropout(self.dropoutRate) if (self.dropoutRate) else None)

  def call(self, x, training=False):
    r'''
    Forward pass through the configurable convolutional block.

    Parameters:
      x (tensorflow.Tensor): Input tensor of shape [B, H, W, inChannels].
      training (bool): Whether the model is in training mode (affects normalization and dropout).

    Returns:
      tensorflow.Tensor: Output tensor of shape [B, H, W, outChannels], optionally with residual addition.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.TFUNetHelper import ConfigConv

      # Forward pass through the configurable convolutional block.
      instance = ConfigConv(
      inChannels=3,
      outChannels=3,
      )

      result = instance.call(x=torch.zeros(2, 4))
      print(result)

    '''

    # Apply first conv and optional normalization.
    out = self.conv1(x)
    if (self.norm1 is not None):
      out = self.norm1(out)
    out = self.act1(out)
    # Apply second conv and optional normalization.
    out = self.conv2(out)
    if (self.norm2 is not None):
      out = self.norm2(out)
    out = self.act2(out)
    # Apply dropout when configured.
    if (self.dropout is not None):
      out = self.dropout(out, training=training)
    # Return with residual connection when configured.
    if (self.residual):
      return tf.nn.relu(out + x)
    return out


class ResidualBlock(tf.keras.layers.Layer):
  r'''
  Residual convolutional block. Two conv->BatchNorm->ReLU layers with an identity skip connection. A 1x1
  projection is applied to the identity when the number of channels differs.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.TFUNetHelper import ResidualBlock

    # Residual convolutional block.
    instance = ResidualBlock(
      inChannels=3,
      outChannels=3,
    )

    result = instance.call(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(self, inChannels: int, outChannels: int):
    r'''
    Initializes a residual convolutional block with two Conv2D layers, each followed by BatchNormalization and ReLU activation.

    Parameters:
      inChannels (int): Number of input channels.
      outChannels (int): Number of output channels.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import ResidualBlock

      # Initializes a residual convolutional block with two Conv2D layers, each followed by BatchNormali...
      instance = ResidualBlock(
      inChannels=3,
      outChannels=3,
      )

    '''

    super(ResidualBlock, self).__init__()
    # Create convolutional and normalization layers.
    self.conv1 = tf.keras.layers.Conv2D(outChannels, kernel_size=3, padding="same")
    self.bn1 = tf.keras.layers.BatchNormalization()
    self.conv2 = tf.keras.layers.Conv2D(outChannels, kernel_size=3, padding="same")
    self.bn2 = tf.keras.layers.BatchNormalization()
    # Determine whether a 1x1 projection is needed for identity.
    self.needProj = (inChannels != outChannels)
    if (self.needProj):
      self.proj = tf.keras.layers.Conv2D(outChannels, kernel_size=1)

  def call(self, x, training=False):
    r'''
    Forward pass through the residual convolutional block.

    Parameters:
      x (tensorflow.Tensor): Input tensor of shape [B, H, W, inChannels].
      training (bool): Whether the model is in training mode (affects BatchNormalization).

    Returns:
      tensorflow.Tensor: Output tensor of shape [B, H, W, outChannels] after residual addition and activation.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.TFUNetHelper import ResidualBlock

      # Forward pass through the residual convolutional block.
      instance = ResidualBlock(
      inChannels=3,
      outChannels=3,
      )

      result = instance.call(x=torch.zeros(2, 4))
      print(result)

    '''

    # Preserve identity for skip connection.
    identity = x
    # First conv->bn->relu.
    out = self.conv1(x)
    out = self.bn1(out, training=training)
    out = tf.nn.relu(out)
    # Second conv->bn.
    out = self.conv2(out)
    out = self.bn2(out, training=training)
    # Project identity when necessary.
    if (self.needProj):
      identity = self.proj(identity)
    # Add skip connection and activate.
    out = out + identity
    return tf.nn.relu(out)


class AttentionGate(tf.keras.layers.Layer):
  r'''
  Attention gating module for skip connections.
  Lightweight gating unit that computes attention coefficients for encoder skip
  features using a gating signal from the decoder, improving focus on
  relevant spatial locations.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.TFUNetHelper import AttentionGate

    # Attention gating module for skip connections.
    instance = AttentionGate(
      F_g=1,
      F_l=1,
      F_int=1,
    )

    result = instance.call(
      g=torch.zeros(2, 4),
      x=torch.zeros(2, 4),
    )
    print(result)

  '''

  def __init__(self, F_g: int, F_l: int, F_int: int):
    r'''
    Initializes an attention gate with convolutional layers to compute attention coefficients.

    Parameters:
      F_g (int): Number of channels in the gating signal from the decoder.
      F_l (int): Number of channels in the skip connection from the encoder.
      F_int (int): Number of intermediate channels used for attention computation.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import AttentionGate

      # Initializes an attention gate with convolutional layers to compute attention coefficients.
      instance = AttentionGate(
      F_g=1,
      F_l=1,
      F_int=1,
      )

    '''
    super(AttentionGate, self).__init__()
    # Create gating and skip mapping branches.
    self.W_g = tf.keras.Sequential([
      tf.keras.layers.Conv2D(F_int, kernel_size=1, padding="same"),
      tf.keras.layers.BatchNormalization(),
    ])
    self.W_x = tf.keras.Sequential([
      tf.keras.layers.Conv2D(F_int, kernel_size=1, padding="same"),
      tf.keras.layers.BatchNormalization(),
    ])
    # Psi branch computes attention coefficients and applies sigmoid.
    self.psi = tf.keras.Sequential([
      tf.keras.layers.Conv2D(1, kernel_size=1, padding="same"),
      tf.keras.layers.BatchNormalization(),
      tf.keras.layers.Activation("sigmoid"),
    ])
    # ReLU activation used before psi.
    self.relu = tf.keras.layers.ReLU()

  def call(self, g, x, training=False):
    r'''
    Forward pass through the attention gate.

    Parameters:
      g (tensorflow.Tensor): Gating signal from the decoder of shape [B, H, W, F_g].
      x (tensorflow.Tensor): Skip connection from the encoder of shape [B, H, W, F_l].
      training (bool): Whether the model is in training mode (affects BatchNormalization).

    Returns:
      tensorflow.Tensor: Reweighted skip features of shape [B, H, W, F_l] after applying attention coefficients.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.TFUNetHelper import AttentionGate

      # Forward pass through the attention gate.
      instance = AttentionGate(
      F_g=1,
      F_l=1,
      F_int=1,
      )

      result = instance.call(
      g=torch.zeros(2, 4),
      x=torch.zeros(2, 4),
      )
      print(result)

    '''

    # Map the gating signal.
    g1 = self.W_g(g, training=training)
    # Map the encoder skip features.
    x1 = self.W_x(x, training=training)
    # Combine and activate.
    psi = self.relu(g1 + x1)
    # Compute attention map and weight encoder features.
    psi = self.psi(psi, training=training)
    return x * psi


class DepthwiseSeparableConv(tf.keras.layers.Layer):
  r'''
  Depthwise separable convolution block.
  Implements a depthwise convolution followed by a pointwise convolution,
  used to reduce parameter counts and computation in lightweight models.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.TFUNetHelper import DepthwiseSeparableConv

    # Depthwise separable convolution block.
    instance = DepthwiseSeparableConv(
      inChannels=3,
      outChannels=3,
    )

    result = instance.call(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(self, inChannels: int, outChannels: int):
    r'''
    Initializes a depthwise separable convolution block with a SeparableConv2D layer, BatchNormalization, and ReLU activation.

    Parameters:
      inChannels (int): Number of input channels.
      outChannels (int): Number of output channels.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import DepthwiseSeparableConv

      # Initializes a depthwise separable convolution block with a SeparableConv2D layer, BatchNormaliza...
      instance = DepthwiseSeparableConv(
      inChannels=3,
      outChannels=3,
      )

    '''

    super(DepthwiseSeparableConv, self).__init__()
    self.sep = tf.keras.layers.SeparableConv2D(outChannels, kernel_size=3, padding="same")
    self.bn = tf.keras.layers.BatchNormalization()
    self.act = tf.keras.layers.ReLU()

  def call(self, x, training=False):
    r'''
    Forward pass through the depthwise separable convolution block.

    Parameters:
      x (tensorflow.Tensor): Input tensor of shape [B, H, W, inChannels].
      training (bool): Whether the model is in training mode (affects BatchNormalization).
    Returns:
      See the description above for the returned value(s).

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.TFUNetHelper import DepthwiseSeparableConv

      # Forward pass through the depthwise separable convolution block.
      instance = DepthwiseSeparableConv(
      inChannels=3,
      outChannels=3,
      )

      result = instance.call(x=torch.zeros(2, 4))
      print(result)

    '''

    # Apply separable convolution.
    x = self.sep(x)
    # Apply batch normalization.
    x = self.bn(x, training=training)
    # Apply activation and return.
    return self.act(x)


class SEBlock(tf.keras.layers.Layer):
  r'''
  Squeeze-and-Excitation (SE) block.
  Performs global channel-wise pooling followed by a small bottleneck
  MLP that produces per-channel scaling weights applied to the input.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.TFUNetHelper import SEBlock

    # Squeeze-and-Excitation (SE) block.
    instance = SEBlock(channels=3)

    result = instance.call(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(self, channels: int, reduction: int = 16):
    r'''
    Initializes a Squeeze-and-Excitation block with global average pooling and two dense layers for channel recalibration.

    Parameters:
      channels (int): Number of input/output channels.
      reduction (int): Reduction ratio for the bottleneck MLP. Default 16.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import SEBlock

      # Initializes a Squeeze-and-Excitation block with global average pooling and two dense layers for ...
      instance = SEBlock(channels=3)

    '''

    super(SEBlock, self).__init__()
    reduced = max(1, channels // reduction)
    self.pool = tf.keras.layers.GlobalAveragePooling2D()
    self.fc1 = tf.keras.layers.Dense(reduced, activation="relu")
    self.fc2 = tf.keras.layers.Dense(channels, activation="sigmoid")

  def call(self, x):
    r'''
    Forward pass through the Squeeze-and-Excitation block.

    Parameters:
      x (tensorflow.Tensor): Input tensor of shape [B, H, W, channels].

    Returns:
      tensorflow.Tensor: Output tensor of shape [B, H, W, channels] after channel-wise recalibration.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.TFUNetHelper import SEBlock

      # Forward pass through the Squeeze-and-Excitation block.
      instance = SEBlock(channels=3)

      result = instance.call(x=torch.zeros(2, 4))
      print(result)

    '''

    # Squeeze global context and excite channels.
    s = self.pool(x)
    s = self.fc1(s)
    s = self.fc2(s)
    s = tf.reshape(s, (-1, 1, 1, tf.shape(s)[-1]))
    return x * s


class MultiResBlock(tf.keras.layers.Layer):
  r'''
  Multi-resolution convolution block capturing features at multiple receptive fields.
  Parallel convolutions with different receptive fields followed by channel weighting
  to capture multi-scale context within a single block while controlling parameter growth.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.TFUNetHelper import MultiResBlock

    # Multi-resolution convolution block capturing features at multiple receptive fields.
    instance = MultiResBlock(
      inChans=1,
      outChans=1,
    )

    result = instance.call(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(self, inChans: int, outChans: int, alpha: float = 1.67):
    r'''
    Initializes a MultiRes block with three parallel convolutional paths (3x3, 5x5, 7x7) and a shortcut connection.

    Parameters:
      inChans (int): Number of input channels.
      outChans (int): Total number of output channels across all paths.
      alpha (float): Scaling factor to determine channel allocation for each path. Default 1.67.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import MultiResBlock

      # Initializes a MultiRes block with three parallel convolutional paths (3x3, 5x5, 7x7) and a short...
      instance = MultiResBlock(
      inChans=1,
      outChans=1,
      )

    '''

    super(MultiResBlock, self).__init__()
    # Compute allocation for multi-resolution paths.
    u = int(outChans / alpha)
    c1 = u
    c2 = int(u / 2)
    c3 = outChans - (c1 + c2)
    # Build parallel convolutional paths.
    self.conv3x3 = tf.keras.Sequential([
      tf.keras.layers.Conv2D(c1, 3, padding="same"),
      tf.keras.layers.BatchNormalization(),
      tf.keras.layers.ReLU(),
    ])
    self.conv5x5 = tf.keras.Sequential([
      tf.keras.layers.Conv2D(c2, 3, padding="same"),
      tf.keras.layers.BatchNormalization(),
      tf.keras.layers.ReLU(),
      tf.keras.layers.Conv2D(c2, 3, padding="same"),
      tf.keras.layers.BatchNormalization(),
      tf.keras.layers.ReLU(),
    ])
    self.conv7x7 = tf.keras.Sequential([
      tf.keras.layers.Conv2D(c3, 3, padding="same"),
      tf.keras.layers.BatchNormalization(),
      tf.keras.layers.ReLU(),
      tf.keras.layers.Conv2D(c3, 3, padding="same"),
      tf.keras.layers.BatchNormalization(),
      tf.keras.layers.ReLU(),
      tf.keras.layers.Conv2D(c3, 3, padding="same"),
      tf.keras.layers.BatchNormalization(),
      tf.keras.layers.ReLU(),
    ])
    if (inChans != outChans):
      self.convShortcut = tf.keras.layers.Conv2D(outChans, 1)
    else:
      self.convShortcut = (lambda x: x)
    self.batchNorm = tf.keras.layers.BatchNormalization()

  def call(self, x, training=False):
    r'''
    Forward pass through the MultiRes block.

    Parameters:
      x (tensorflow.Tensor): Input tensor of shape [B, H, W, inChans].
      training (bool): Whether the model is in training mode (affects BatchNormalization).

    Returns:
      tensorflow.Tensor: Output tensor of shape [B, H, W, outChans].

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.TFUNetHelper import MultiResBlock

      # Forward pass through the MultiRes block.
      instance = MultiResBlock(
      inChans=1,
      outChans=1,
      )

      result = instance.call(x=torch.zeros(2, 4))
      print(result)

    '''

    # Execute each parallel path.
    path1 = (self.conv3x3(x, training=training) if hasattr(self.conv3x3, "call") else self.conv3x3(x))
    path2 = (self.conv5x5(x, training=training) if hasattr(self.conv5x5, "call") else self.conv5x5(x))
    path3 = (self.conv7x7(x, training=training) if hasattr(self.conv7x7, "call") else self.conv7x7(x))
    # Concatenate multi-resolution features.
    multiRes = tf.concat([path1, path2, path3], axis=-1)
    # Apply shortcut mapping when needed.
    shortcut = (self.convShortcut(x) if not callable(self.convShortcut) else self.convShortcut(x))
    out = self.batchNorm(multiRes + shortcut)
    return tf.nn.relu(out)


class DenseBlock(tf.keras.layers.Layer):
  r'''
  Dense connectivity block with bottleneck layers for parameter efficiency.
  Stacks multiple bottleneck layers where each layer receives feature maps from
  all preceding layers as input, promoting feature reuse and gradient flow.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.TFUNetHelper import DenseBlock

    # Dense connectivity block with bottleneck layers for parameter efficiency.
    instance = DenseBlock(inChans=1)

    result = instance.call(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(self, inChans: int, numLayers: int = 4, growthRate: int = 32, bnSize: int = 4):
    r'''
    Initializes a Dense block with a specified number of bottleneck layers, growth rate, and bottleneck size.

    Parameters:
      inChans (int): Number of input channels.
      numLayers (int): Number of bottleneck layers in the block. Default 4.
      growthRate (int): Number of channels added per layer. Default 32.
      bnSize (int): Bottleneck expansion factor for intermediate channels. Default 4.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import DenseBlock

      # Initializes a Dense block with a specified number of bottleneck layers, growth rate, and bottlen...
      instance = DenseBlock(inChans=1)

    '''

    super(DenseBlock, self).__init__()
    self.layers_list = []
    current = inChans
    for i in range(numLayers):
      seq = tf.keras.Sequential([
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.ReLU(),
        tf.keras.layers.Conv2D(bnSize * growthRate, 1),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.ReLU(),
        tf.keras.layers.Conv2D(growthRate, 3, padding="same"),
      ])
      self.layers_list.append(seq)
      current += growthRate

  # Forward pass for Dense block.
  def call(self, x, training=False):
    r'''
    Forward pass through the Dense block, progressively concatenating features from all previous layers.

    Parameters:
      x (tensorflow.Tensor): Input tensor of shape [B, H, W, inChans].
      training (bool): Whether the model is in training mode (affects BatchNormalization).

    Returns:
      tensorflow.Tensor: Output tensor of shape [B, H, W, inChans + numLayers * growthRate].

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.TFUNetHelper import DenseBlock

      # Forward pass through the Dense block, progressively concatenating features from all previous lay...
      instance = DenseBlock(inChans=1)

      result = instance.call(x=torch.zeros(2, 4))
      print(result)

    '''

    # Accumulate dense features progressively.
    features = [x]
    for layer in self.layers_list:
      concated = tf.concat(features, axis=-1)
      out = (layer(concated, training=training) if (hasattr(layer, "call")) else layer(concated))
      features.append(out)
    return tf.concat(features, axis=-1)


class RecurrentConvLayer(tf.keras.layers.Layer):
  r'''
  Recurrent convolutional layer with internal state feedback.
  Applies convolution repeatedly for T timesteps where each step receives feedback
  from its previous output, enabling iterative refinement of spatial features.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.TFUNetHelper import RecurrentConvLayer

    # Recurrent convolutional layer with internal state feedback.
    instance = RecurrentConvLayer(channels=3)

    result = instance.call(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(self, channels: int, t: int = 2):
    r'''
    Initializes a recurrent convolutional layer with shared convolutional weights and batch normalization.

    Parameters:
      channels (int): Number of input/output channels.
      t (int): Number of recurrent iterations. Default 2.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import RecurrentConvLayer

      # Initializes a recurrent convolutional layer with shared convolutional weights and batch normaliz...
      instance = RecurrentConvLayer(channels=3)

    '''

    super(RecurrentConvLayer, self).__init__()
    self.t = t
    self.conv = tf.keras.layers.Conv2D(channels, 3, padding="same")
    self.bn = tf.keras.layers.BatchNormalization()

  # Forward pass applying recurrence.
  def call(self, x, training=False):
    r'''
    Forward pass through the recurrent convolutional layer, iteratively refining features over T timesteps.

    Parameters:
      x (tensorflow.Tensor): Input tensor of shape [B, H, W, channels].
      training (bool): Whether the model is in training mode (affects BatchNormalization).

    Returns:
      tensorflow.Tensor: Output tensor of shape [B, H, W, channels] after T recurrent iterations.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.TFUNetHelper import RecurrentConvLayer

      # Forward pass through the recurrent convolutional layer, iteratively refining features over T tim...
      instance = RecurrentConvLayer(channels=3)

      result = instance.call(x=torch.zeros(2, 4))
      print(result)

    '''

    # Initialize hidden state with the input.
    hidden = x
    for _ in range(self.t):
      # Apply shared convolution on the sum of input and hidden state.
      hidden = self.conv(x + hidden)
      hidden = self.bn(hidden, training=training)
      hidden = tf.nn.relu(hidden)
    return hidden


class ASPP(tf.keras.layers.Layer):
  r'''
  Atrous Spatial Pyramid Pooling for multi-scale context aggregation.
  Parallel dilated convolutions at multiple rates plus image pooling to capture
  objects at different scales within a single feature map.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.TFUNetHelper import ASPP

    # Atrous Spatial Pyramid Pooling for multi-scale context aggregation.
    instance = ASPP(
      inChans=1,
      outChans=1,
    )

    result = instance.call(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(self, inChans: int, outChans: int, dilations: Tuple[int] = (1, 6, 12, 18)):
    r'''
    Initializes the ASPP module with parallel convolutional branches and image pooling.

    Parameters:
      inChans (int): Number of input channels.
      outChans (int): Number of output channels after concatenation and projection.
      dilations (Tuple[int]): Dilation rates for the 3x3 convolution branches. Default (1, 6, 12, 18).

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import ASPP

      # Initializes the ASPP module with parallel convolutional branches and image pooling.
      instance = ASPP(
      inChans=1,
      outChans=1,
      )

    '''

    super(ASPP, self).__init__()
    # Create ASPP branches.
    self.conv1x1 = tf.keras.Sequential([
      tf.keras.layers.Conv2D(outChans, 1, use_bias=False),
      tf.keras.layers.BatchNormalization(),
      tf.keras.layers.ReLU(),
    ])
    self.conv3x3_1 = tf.keras.Sequential([
      tf.keras.layers.Conv2D(outChans, 3, padding="same", dilation_rate=dilations[1], use_bias=False),
      tf.keras.layers.BatchNormalization(),
      tf.keras.layers.ReLU(),
    ])
    self.conv3x3_2 = tf.keras.Sequential([
      tf.keras.layers.Conv2D(outChans, 3, padding="same", dilation_rate=dilations[2], use_bias=False),
      tf.keras.layers.BatchNormalization(),
      tf.keras.layers.ReLU(),
    ])
    self.conv3x3_3 = tf.keras.Sequential([
      tf.keras.layers.Conv2D(outChans, 3, padding="same", dilation_rate=dilations[3], use_bias=False),
      tf.keras.layers.BatchNormalization(),
      tf.keras.layers.ReLU(),
    ])
    self.imagePoolConv = tf.keras.layers.Conv2D(outChans, 1, use_bias=False)
    self.project = tf.keras.Sequential([
      tf.keras.layers.Conv2D(outChans, 1, use_bias=False),
      tf.keras.layers.BatchNormalization(),
      tf.keras.layers.ReLU(),
      tf.keras.layers.Dropout(0.5),
    ])

  # Forward pass for ASPP.
  def call(self, x, training=False):
    r'''
    Forward pass through the ASPP module, aggregating multi-scale features and projecting to output channels.

    Parameters:
      x (tensorflow.Tensor): Input tensor of shape [B, H, W, inChans].
      training (bool): Whether the model is in training mode (affects BatchNormalization and Dropout).

    Returns:
      tensorflow.Tensor: Output tensor of shape [B, H, W, outChans] after multi-scale feature aggregation.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.TFUNetHelper import ASPP

      # Forward pass through the ASPP module, aggregating multi-scale features and projecting to output ...
      instance = ASPP(
      inChans=1,
      outChans=1,
      )

      result = instance.call(x=torch.zeros(2, 4))
      print(result)

    '''

    # Record spatial dimensions for upsampling pooled features later.
    h = tf.shape(x)[1]
    w = tf.shape(x)[2]
    # Apply parallel atrous and 1x1 branches.
    feat1 = self.conv1x1(x, training=training)
    feat2 = self.conv3x3_1(x, training=training)
    feat3 = self.conv3x3_2(x, training=training)
    feat4 = self.conv3x3_3(x, training=training)
    # Global image pooling branch.
    feat5 = tf.reduce_mean(x, axis=[1, 2], keepdims=True)
    feat5 = self.imagePoolConv(feat5)
    feat5 = tf.image.resize(feat5, (h, w), method="bilinear")
    concat = tf.concat([feat1, feat2, feat3, feat4, feat5], axis=-1)
    return self.project(concat, training=training)


class PatchEmbedding(tf.keras.layers.Layer):
  r'''
  2D image to patch embedding with optional positional encoding.
  Converts input image into non-overlapping patches via convolutional projection
  and flattens them into a sequence for transformer processing.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.TFUNetHelper import PatchEmbedding

    # 2D image to patch embedding with optional positional encoding.
    instance = PatchEmbedding(inChans=1)

    result = instance.call(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(self, inChans: int, embedDim: int = 256, patchSize: int = 4):
    r'''
    Initializes a patch embedding layer that projects an input image into a sequence of patch embeddings using a Conv2D layer.

    Parameters:
      inChans (int): Number of input channels.
      embedDim (int): Dimension of the embedding for each patch. Default 256.
      patchSize (int): Size of each patch (height and width). Default 4.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import PatchEmbedding

      # Initializes a patch embedding layer that projects an input image into a sequence of patch embedd...
      instance = PatchEmbedding(inChans=1)

    '''

    super(PatchEmbedding, self).__init__()
    self.patchSize = patchSize
    self.proj = tf.keras.layers.Conv2D(embedDim, kernel_size=patchSize, strides=patchSize)

  def call(self, x):
    r'''
    Forward pass through the patch embedding layer, projecting the input image into a sequence of flattened patch embeddings.

    Parameters:
      x (tensorflow.Tensor): Input tensor of shape [B, H, W, inChans].

    Returns:
      Tuple[tensorflow.Tensor, Tuple[int,int]]: Patch sequence of shape [B, N, embedDim] and tuple (patchH, patchW) representing the grid size of patches.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.TFUNetHelper import PatchEmbedding

      # Forward pass through the patch embedding layer, projecting the input image into a sequence of fl...
      instance = PatchEmbedding(inChans=1)

      result = instance.call(x=torch.zeros(2, 4))
      print(result)

    '''

    # Project image into patch embeddings.
    x = self.proj(x)
    patchH = tf.shape(x)[1]
    patchW = tf.shape(x)[2]
    x = tf.reshape(x, (tf.shape(x)[0], patchH * patchW, tf.shape(x)[-1]))
    return x, (patchH, patchW)


class TransformerBlock(tf.keras.layers.Layer):
  r'''
  Standard transformer encoder block with pre-normalization.
  Multi-head self-attention followed by position-wise feed-forward network
  with layer normalization and residual connections before each sub-layer.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.TFUNetHelper import TransformerBlock

    # Standard transformer encoder block with pre-normalization.
    instance = TransformerBlock(embedDim=3)

    result = instance.call(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(self, embedDim: int, numHeads: int = 8, mlpRatio: float = 4.0, dropout: float = 0.1):
    r'''
    Initializes a transformer encoder block with multi-head self-attention and feed-forward MLP.

    Parameters:
      embedDim (int): Dimension of the input embeddings.
      numHeads (int): Number of attention heads. Default 8.
      mlpRatio (float): Ratio to determine the hidden dimension of the MLP relative to embedDim. Default 4.0.
      dropout (float): Dropout rate applied after attention and MLP layers. Default 0.1.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import TransformerBlock

      # Initializes a transformer encoder block with multi-head self-attention and feed-forward MLP.
      instance = TransformerBlock(embedDim=3)

    '''

    super(TransformerBlock, self).__init__()
    # Layer normalization and multi-head attention.
    self.norm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
    self.attn = tf.keras.layers.MultiHeadAttention(num_heads=numHeads, key_dim=embedDim // numHeads)
    self.norm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
    hiddenDim = int(embedDim * mlpRatio)
    self.mlp = tf.keras.Sequential([
      tf.keras.layers.Dense(hiddenDim, activation=tf.nn.gelu),
      tf.keras.layers.Dropout(dropout),
      tf.keras.layers.Dense(embedDim),
      tf.keras.layers.Dropout(dropout),
    ])

  def call(self, x, training=False):
    r'''
    Forward pass through the transformer encoder block, applying pre-normalization, multi-head self-attention, and feed-forward MLP with residual connections.

    Parameters:
      x (tensorflow.Tensor): Input tensor of shape [B, N, embedDim].
      training (bool): Whether the model is in training mode (affects Dropout).

    Returns:
      tensorflow.Tensor: Output tensor of shape [B, N, embedDim] after attention and MLP processing.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.TFUNetHelper import TransformerBlock

      # Forward pass through the transformer encoder block, applying pre-normalization, multi-head self-...
      instance = TransformerBlock(embedDim=3)

      result = instance.call(x=torch.zeros(2, 4))
      print(result)

    '''

    # Pre-normalize and apply multi-head self-attention.
    xNorm = self.norm1(x)
    attnOut = self.attn(xNorm, xNorm)
    x = x + attnOut
    # Feed-forward MLP with residual connection.
    xNorm = self.norm2(x)
    x = x + self.mlp(xNorm, training=training)
    return x


class ChannelAttn(tf.keras.layers.Layer):
  r'''
  Channel attention branch of CBAM using squeeze-and-excitation.
  Global average and max pooling followed by shared MLP to compute
  channel-wise attention weights that rescale feature channels.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.TFUNetHelper import ChannelAttn

    # Channel attention branch of CBAM using squeeze-and-excitation.
    instance = ChannelAttn(channels=3)

    result = instance.call(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(self, channels: int, reduction: int = 16):
    r'''
    Initializes a channel attention block with global pooling and a two-layer MLP for channel recalibration.

    Parameters:
      channels (int): Number of input/output channels.
      reduction (int): Reduction ratio for the bottleneck MLP. Default 16.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import ChannelAttn

      # Initializes a channel attention block with global pooling and a two-layer MLP for channel recali...
      instance = ChannelAttn(channels=3)

    '''

    super(ChannelAttn, self).__init__()
    reduced = max(1, channels // reduction)
    self.fc1 = tf.keras.layers.Dense(reduced, activation="relu")
    self.fc2 = tf.keras.layers.Dense(channels)

  def call(self, x):
    r'''
    Forward pass through the channel attention block, computing channel-wise attention weights and applying them to the input feature map.

    Parameters:
      x (tensorflow.Tensor): Input tensor of shape [B, H, W, channels].
    Returns:
      See the description above for the returned value(s).

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.TFUNetHelper import ChannelAttn

      # Forward pass through the channel attention block, computing channel-wise attention weights and a...
      instance = ChannelAttn(channels=3)

      result = instance.call(x=torch.zeros(2, 4))
      print(result)

    '''

    # Extract batch and channel dimensions and apply pooled streams.
    avgPooled = tf.reduce_mean(x, axis=[1, 2])
    maxPooled = tf.reduce_max(x, axis=[1, 2])
    avgOut = self.fc2(self.fc1(avgPooled))
    maxOut = self.fc2(self.fc1(maxPooled))
    attn = tf.nn.sigmoid(avgOut + maxOut)
    attn = tf.reshape(attn, (-1, 1, 1, tf.shape(attn)[-1]))
    return x * attn


class SpatialAttn(tf.keras.layers.Layer):
  r'''
  Spatial attention branch of CBAM using channel aggregation.
  Channel-wise average and max pooling followed by convolution to compute
  spatial attention map that highlights important regions in feature maps.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.TFUNetHelper import SpatialAttn

    # Spatial attention branch of CBAM using channel aggregation.
    instance = SpatialAttn(kernelSize=7)

    result = instance.call(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(self, kernelSize: int = 7):
    r'''
    Initializes a spatial attention block with a convolutional layer to compute spatial attention weights.

    Parameters:
      kernelSize (int): Size of the convolution kernel for spatial attention. Default 7.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import SpatialAttn

      # Initializes a spatial attention block with a convolutional layer to compute spatial attention we...
      instance = SpatialAttn(kernelSize=7)

    '''

    super(SpatialAttn, self).__init__()
    self.conv = tf.keras.layers.Conv2D(1, kernel_size=kernelSize, padding="same", use_bias=False)

  def call(self, x):
    r'''
    Forward pass through the spatial attention block, computing a spatial attention map and applying it to the input feature map.

    Parameters:
      x (tensorflow.Tensor): Input tensor of shape [B, H, W, channels].
    Returns:
      See the description above for the returned value(s).

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.TFUNetHelper import SpatialAttn

      # Forward pass through the spatial attention block, computing a spatial attention map and applying...
      instance = SpatialAttn(kernelSize=7)

      result = instance.call(x=torch.zeros(2, 4))
      print(result)

    '''

    # Aggregate along channel axis using average and max pooling.
    avgPooled = tf.reduce_mean(x, axis=-1, keepdims=True)
    maxPooled = tf.reduce_max(x, axis=-1, keepdims=True)
    concat = tf.concat([avgPooled, maxPooled], axis=-1)
    attn = self.conv(concat)
    attn = tf.nn.sigmoid(attn)
    return x * attn


class CBAM(tf.keras.layers.Layer):
  r'''
  Convolutional Block Attention Module (channel + spatial attention).
  Sequential channel attention followed by spatial attention to adaptively
  refine feature maps along both channel and spatial dimensions.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.TFUNetHelper import CBAM

    # Convolutional Block Attention Module (channel + spatial attention).
    instance = CBAM(channels=3)

    result = instance.call(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(self, channels: int, reduction: int = 16):
    r'''
    Initializes a CBAM module with channel and spatial attention branches.

    Parameters:
      channels (int): Number of input/output channels.
      reduction (int): Reduction ratio for the channel attention MLP. Default 16.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import CBAM

      # Initializes a CBAM module with channel and spatial attention branches.
      instance = CBAM(channels=3)

    '''

    super(CBAM, self).__init__()
    self.channelAttn = ChannelAttn(channels, reduction)
    self.spatialAttn = SpatialAttn()

  def call(self, x):
    r'''
    Forward pass through the CBAM module, applying channel attention followed by spatial attention.

    Parameters:
      x (tensorflow.Tensor): Input tensor of shape [B, H, W, channels].

    Returns:
      tensorflow.Tensor: Output tensor of shape [B, H, W, channels] after attention refinement.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.TFUNetHelper import CBAM

      # Forward pass through the CBAM module, applying channel attention followed by spatial attention.
      instance = CBAM(channels=3)

      result = instance.call(x=torch.zeros(2, 4))
      print(result)

    '''

    x = self.channelAttn(x)
    x = self.spatialAttn(x)
    return x


class UNet(tf.keras.Model):
  r'''
  Standard 2D U-Net implemented with tf.keras.
  A typical encoder-decoder U-Net with four downsampling stages, a bottleneck,
  and four symmetric upsampling stages. Supports learned transpose convolution
  upsampling or bilinear upsampling followed by 1x1 projection.

  Parameters:
    inputChannels (int): Number of input image channels. Default 3.
    numClasses (int): Number of output classes. Default 2.
    baseChannels (int): Filters in the first stage. Default 64.
    useConvTranspose2d (bool): Use Conv2DTranspose when True; otherwise use bilinear upsample.

  Attributes:
    enc1..enc4, center (tf.keras.Model/Layer): Encoder and bottleneck blocks.
    up1..up4, dec1..dec4 (tf.keras.Layer): Upsampling and decoder blocks.
    finalConv (tf.keras.layers.Layer): 1x1 conv to map to logits.

  Returns:
    tensorflow.Tensor: Logits tensor of shape [B, H, W, numClasses].

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.TFUNetHelper import UNet

    # Standard 2D U-Net implemented with tf.keras.
    instance = UNet(inputChannels=3)

    result = instance.call(x=np.zeros((4, 4)))
    print(result)

  '''

  # Initialize UNet architecture.
  def __init__(
    self, inputChannels: int = 3, numClasses: int = 2, baseChannels: int = 64,
    useConvTranspose2d: bool = True
  ):
    r'''
    Initialize the instance.

    Parameters:
      inputChannels (int, Optional): Value supplied by the caller. Default is 3.
      numClasses (int, Optional): Value supplied by the caller. Default is 2.
      baseChannels (int, Optional): Value supplied by the caller. Default is 64.
      useConvTranspose2d (bool, Optional): Value supplied by the caller. Default is True.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import UNet

      # Initialize the u net instance.
      instance = UNet()
      print(instance)

    '''
    super(UNet, self).__init__()
    # Encoder blocks and pooling layers.
    self.enc1 = DoubleConv(inputChannels, baseChannels)
    self.pool1 = tf.keras.layers.MaxPool2D(2)
    self.enc2 = DoubleConv(baseChannels, baseChannels * 2)
    self.pool2 = tf.keras.layers.MaxPool2D(2)
    self.enc3 = DoubleConv(baseChannels * 2, baseChannels * 4)
    self.pool3 = tf.keras.layers.MaxPool2D(2)
    self.enc4 = DoubleConv(baseChannels * 4, baseChannels * 8)
    self.pool4 = tf.keras.layers.MaxPool2D(2)
    self.center = DoubleConv(baseChannels * 8, baseChannels * 16)

    # Choose learned transpose upsampling or bilinear upsampling.
    if (useConvTranspose2d):
      self.up4 = tf.keras.layers.Conv2DTranspose(baseChannels * 8, 2, strides=2)
      self.dec4 = DoubleConv(baseChannels * 16, baseChannels * 8)
      self.up3 = tf.keras.layers.Conv2DTranspose(baseChannels * 4, 2, strides=2)
      self.dec3 = DoubleConv(baseChannels * 8, baseChannels * 4)
      self.up2 = tf.keras.layers.Conv2DTranspose(baseChannels * 2, 2, strides=2)
      self.dec2 = DoubleConv(baseChannels * 4, baseChannels * 2)
      self.up1 = tf.keras.layers.Conv2DTranspose(baseChannels, 2, strides=2)
      self.dec1 = DoubleConv(baseChannels * 2, baseChannels)
    else:
      self.up4 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 8, 1)])
      self.dec4 = DoubleConv(baseChannels * 16, baseChannels * 8)
      self.up3 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 4, 1)])
      self.dec3 = DoubleConv(baseChannels * 8, baseChannels * 4)
      self.up2 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 2, 1)])
      self.dec2 = DoubleConv(baseChannels * 4, baseChannels * 2)
      self.up1 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels, 1)])
      self.dec1 = DoubleConv(baseChannels * 2, baseChannels)

    # Final projection to logits.
    self.finalConv = tf.keras.layers.Conv2D(numClasses, 1)

  # Forward pass through UNet.
  def call(self, x, training=False):
    r'''
    Execute ``call``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.
      training (object): Required.

    Returns:
      the value of `logits`.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.TFUNetHelper import UNet

      # Execute ``call``.
      instance = UNet(inputChannels=3)

      result = instance.call(x=np.zeros((4, 4)))
      print(result)

    '''

    # Encoder forward.
    e1 = self.enc1(x, training=training)
    p1 = self.pool1(e1)
    e2 = self.enc2(p1, training=training)
    p2 = self.pool2(e2)
    e3 = self.enc3(p2, training=training)
    p3 = self.pool3(e3)
    e4 = self.enc4(p3, training=training)
    p4 = self.pool4(e4)
    c = self.center(p4, training=training)

    # Decoder forward with upsampling and skip connections.
    u4 = self.up4(c)
    if (u4.shape[1] != e4.shape[1] or u4.shape[2] != e4.shape[2]):
      u4 = tf.image.resize(u4, (tf.shape(e4)[1], tf.shape(e4)[2]))
    u4 = tf.concat([u4, e4], axis=-1)
    d4 = self.dec4(u4, training=training)

    u3 = self.up3(d4)
    if (u3.shape[1] != e3.shape[1] or u3.shape[2] != e3.shape[2]):
      u3 = tf.image.resize(u3, (tf.shape(e3)[1], tf.shape(e3)[2]))
    u3 = tf.concat([u3, e3], axis=-1)
    d3 = self.dec3(u3, training=training)

    u2 = self.up2(d3)
    if (u2.shape[1] != e2.shape[1] or u2.shape[2] != e2.shape[2]):
      u2 = tf.image.resize(u2, (tf.shape(e2)[1], tf.shape(e2)[2]))
    u2 = tf.concat([u2, e2], axis=-1)
    d2 = self.dec2(u2, training=training)

    u1 = self.up1(d2)
    if (u1.shape[1] != e1.shape[1] or u1.shape[2] != e1.shape[2]):
      u1 = tf.image.resize(u1, (tf.shape(e1)[1], tf.shape(e1)[2]))
    u1 = tf.concat([u1, e1], axis=-1)
    d1 = self.dec1(u1, training=training)

    # Project to logits and return.
    logits = self.finalConv(d1)
    return logits


class DynamicUNet(tf.keras.Model):
  r'''
  Configurable U-Net implementation with variable depth.

  Short summary:
    Generalized U-Net that allows customizing depth, normalization type,
    dropout, residual usage and upsampling mode. Useful for experimenting
    with architectures without duplicating code.

  Parameters:
    inputChannels (int): Number of input channels. Default 3.
    numClasses (int): Number of output classes. Default 2.
    baseChannels (int): Base filter count. Default 64.
    depth (int): Number of downsampling stages. Default 4.
    upMode (str): "transpose" or "bilinear" upsampling. Default "transpose".
    norm (str): Normalization type: "batch"|"instance"|"none". Default "batch".
    dropout (float): Dropout probability applied inside config blocks. Default 0.0.
    residual (bool): Whether to use residual connections inside blocks. Default False.

  Attributes:
    encs (list): Encoder blocks.
    pools (list): Pooling layers.
    ups (list): Upsampling layers.
    decs (list): Decoder blocks.
    finalConv (tf.keras.layers.Layer): 1x1 conv to logits.

  Returns:
    tensorflow.Tensor: Logits tensor of shape [B, H, W, numClasses].

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.TFUNetHelper import DynamicUNet

    # Configurable U-Net implementation with variable depth.
    instance = DynamicUNet(inputChannels=3)

    result = instance.call(x=np.zeros((4, 4)))
    print(result)

  '''

  # Initialize dynamic UNet components.
  def __init__(
    self, inputChannels: int = 3, numClasses: int = 2, baseChannels: int = 64, depth: int = 4,
    upMode: str = "transpose", norm: str = "batch", dropout: float = 0.0, residual: bool = False
  ):
    r'''
    Initialize the instance.

    Parameters:
      inputChannels (int, Optional): Value supplied by the caller. Default is 3.
      numClasses (int, Optional): Value supplied by the caller. Default is 2.
      baseChannels (int, Optional): Value supplied by the caller. Default is 64.
      depth (int, Optional): Value supplied by the caller. Default is 4.
      upMode (str, Optional): Value supplied by the caller. Default is 'transpose'.
      norm (str, Optional): Value supplied by the caller. Default is 'batch'.
      dropout (float, Optional): Value supplied by the caller. Default is 0.0.
      residual (bool, Optional): Value supplied by the caller. Default is False.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import DynamicUNet

      # Initialize the dynamic u net instance.
      instance = DynamicUNet()
      print(instance)

    '''
    super(DynamicUNet, self).__init__()
    # Validate arguments.
    assert (depth >= 1)
    assert (upMode in ("transpose", "bilinear"))
    # Build encoder lists and pooling.
    self.encs = []
    self.pools = []
    inCh = inputChannels
    channels = baseChannels
    for i in range(depth):
      self.encs.append(ConfigConv(inCh, channels, norm=norm, dropout=dropout, residual=residual))
      self.pools.append(tf.keras.layers.MaxPool2D(2))
      inCh = channels
      channels = (channels * 2)

    # Create center block.
    self.center = ConfigConv(inCh, channels, norm=norm, dropout=dropout, residual=residual)
    self.ups = []
    self.decs = []
    for i in range(depth):
      if (upMode == "transpose"):
        self.ups.append(tf.keras.layers.Conv2DTranspose(channels // 2, 2, strides=2))
      else:
        self.ups.append(tf.keras.Sequential(
          [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(channels // 2, 1)]))
      self.decs.append(ConfigConv(channels, channels // 2, norm=norm, dropout=dropout, residual=residual))
      channels = (channels // 2)

    # Final layer mapping to classes.
    self.finalConv = tf.keras.layers.Conv2D(numClasses, 1)

  # Forward pass for DynamicUNet.
  def call(self, x, training=False):
    r'''
    Execute ``call``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.
      training (object): Required.

    Returns:
      the value of `logits`.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.TFUNetHelper import DynamicUNet

      # Execute ``call``.
      instance = DynamicUNet(inputChannels=3)

      result = instance.call(x=np.zeros((4, 4)))
      print(result)

    '''

    # Collect encoder features for skip connections.
    features = []
    for enc, pool in zip(self.encs, self.pools):
      x = enc(x, training=training)
      features.append(x)
      x = pool(x)

    # Process center block.
    x = self.center(x, training=training)

    # Decoder: iterate reversed features with upsample and concat.
    for up, dec, feat in zip(self.ups, self.decs, reversed(features)):
      x = up(x)
      if (tf.shape(x)[1] != tf.shape(feat)[1] or tf.shape(x)[2] != tf.shape(feat)[2]):
        x = tf.image.resize(x, (tf.shape(feat)[1], tf.shape(feat)[2]))
      x = tf.concat([x, feat], axis=-1)
      x = dec(x, training=training)

    logits = self.finalConv(x)
    return logits


class AttentionUNet(tf.keras.Model):
  r'''
  Attention U-Net variant with gating on skip connections.

  Short summary:
    Applies attention gating to encoder skip features before merging them into the decoder,
    improving localization and suppressing irrelevant responses in the skip maps.

  Parameters:
    inputChannels (int): Number of input channels. Default 3.
    numClasses (int): Number of output classes. Default 2.
    baseChannels (int): Base filter count. Default 64.
    useConvTranspose2d (bool): Use Conv2DTranspose for upsampling when True.

  Attributes:
    enc1..enc4, center: Encoder/bottleneck blocks.
    att1..att4 (AttentionGate): Attention gating modules for skips.
    up1..up4, dec1..dec4: Decoder modules.
    finalConv (tf.keras.layers.Layer): 1x1 conv mapping to logits.

  Returns:
    tensorflow.Tensor: Logits tensor of shape [B, H, W, numClasses].

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.TFUNetHelper import AttentionUNet

    # Attention U-Net variant with gating on skip connections.
    instance = AttentionUNet(inputChannels=3)

    result = instance.call(x=np.zeros((4, 4)))
    print(result)

  '''

  # Initialize Attention U-Net.
  def __init__(self, inputChannels=3, numClasses=2, baseChannels=64, useConvTranspose2d=True):
    r'''
    Initialize the instance.

    Parameters:
      inputChannels (Any, Optional): Value supplied by the caller. Default is 3.
      numClasses (Any, Optional): Value supplied by the caller. Default is 2.
      baseChannels (Any, Optional): Value supplied by the caller. Default is 64.
      useConvTranspose2d (Any, Optional): Value supplied by the caller. Default is True.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import AttentionUNet

      # Initialize the attention u net instance.
      instance = AttentionUNet()
      print(instance)

    '''
    super(AttentionUNet, self).__init__()
    # Encoder blocks.
    self.enc1 = DoubleConv(inputChannels, baseChannels)
    self.pool1 = tf.keras.layers.MaxPool2D(2)
    self.enc2 = DoubleConv(baseChannels, baseChannels * 2)
    self.pool2 = tf.keras.layers.MaxPool2D(2)
    self.enc3 = DoubleConv(baseChannels * 2, baseChannels * 4)
    self.pool3 = tf.keras.layers.MaxPool2D(2)
    self.enc4 = DoubleConv(baseChannels * 4, baseChannels * 8)
    self.pool4 = tf.keras.layers.MaxPool2D(2)
    self.center = DoubleConv(baseChannels * 8, baseChannels * 16)

    # Choose upsampling method.
    if (useConvTranspose2d):
      self.up4 = tf.keras.layers.Conv2DTranspose(baseChannels * 8, 2, strides=2)
      self.up3 = tf.keras.layers.Conv2DTranspose(baseChannels * 4, 2, strides=2)
      self.up2 = tf.keras.layers.Conv2DTranspose(baseChannels * 2, 2, strides=2)
      self.up1 = tf.keras.layers.Conv2DTranspose(baseChannels, 2, strides=2)
    else:
      self.up4 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 8, 1)])
      self.up3 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 4, 1)])
      self.up2 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 2, 1)])
      self.up1 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels, 1)])

    # Attention gates for skip connections.
    self.att4 = AttentionGate(baseChannels * 8, baseChannels * 8, baseChannels * 4)
    self.att3 = AttentionGate(baseChannels * 4, baseChannels * 4, baseChannels * 2)
    self.att2 = AttentionGate(baseChannels * 2, baseChannels * 2, baseChannels)
    self.att1 = AttentionGate(baseChannels, baseChannels, max(baseChannels // 2, 1))

    # Decoder convs and final projection.
    self.dec4 = DoubleConv(baseChannels * 16, baseChannels * 8)
    self.dec3 = DoubleConv(baseChannels * 8, baseChannels * 4)
    self.dec2 = DoubleConv(baseChannels * 4, baseChannels * 2)
    self.dec1 = DoubleConv(baseChannels * 2, baseChannels)
    self.finalConv = tf.keras.layers.Conv2D(numClasses, 1)

  # Forward pass for AttentionUNet.
  def call(self, x, training=False):
    r'''
    Execute ``call``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.
      training (object): Required.

    Returns:
      the value of `logits`.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.TFUNetHelper import AttentionUNet

      # Execute ``call``.
      instance = AttentionUNet(inputChannels=3)

      result = instance.call(x=np.zeros((4, 4)))
      print(result)

    '''

    # Encoder forward and pooling.
    e1 = self.enc1(x, training=training)
    p1 = self.pool1(e1)
    e2 = self.enc2(p1, training=training)
    p2 = self.pool2(e2)
    e3 = self.enc3(p2, training=training)
    p3 = self.pool3(e3)
    e4 = self.enc4(p3, training=training)
    p4 = self.pool4(e4)
    c = self.center(p4, training=training)

    # Decoder with attention gating for each skip.
    u4 = self.up4(c)
    e4_att = self.att4(u4, e4, training=training)
    d4 = self.dec4(tf.concat([u4, e4_att], axis=-1), training=training)

    u3 = self.up3(d4)
    e3_att = self.att3(u3, e3, training=training)
    d3 = self.dec3(tf.concat([u3, e3_att], axis=-1), training=training)

    u2 = self.up2(d3)
    e2_att = self.att2(u2, e2, training=training)
    d2 = self.dec2(tf.concat([u2, e2_att], axis=-1), training=training)

    u1 = self.up1(d2)
    e1_att = self.att1(u1, e1, training=training)
    d1 = self.dec1(tf.concat([u1, e1_att], axis=-1), training=training)

    # Final logits.
    logits = self.finalConv(d1)
    return logits


class MobileUNet(tf.keras.Model):
  r'''
  Lightweight U-Net using depthwise separable convolutions.

  Short summary:
    Efficient U-Net variant that replaces standard convolutions with
    depthwise separable convolutions to reduce parameters and compute.

  Parameters:
    inputChannels (int): Number of input channels. Default 3.
    numClasses (int): Number of output classes. Default 2.
    baseChannels (int): Base filter count. Default 32.
    useConvTranspose2d (bool): Use Conv2DTranspose for upsampling when True.

  Attributes:
    enc1..enc4, center: Encoder and bottleneck sequences.
    up1..up4, dec1..dec4: Decoder modules.
    finalConv (tensorflow.keras.layers.Layer): 1x1 conv for logits.

  Returns:
    tensorflow.Tensor: Logits tensor of shape [B, H, W, numClasses].

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.TFUNetHelper import MobileUNet

    # Lightweight U-Net using depthwise separable convolutions.
    instance = MobileUNet(inputChannels=3)

    result = instance.call(x=np.zeros((4, 4)))
    print(result)

  '''

  # Initialize MobileUNet using depthwise separable conv blocks.
  def __init__(self, inputChannels=3, numClasses=2, baseChannels=32, useConvTranspose2d=True):
    r'''
    Initialize the instance.

    Parameters:
      inputChannels (Any, Optional): Value supplied by the caller. Default is 3.
      numClasses (Any, Optional): Value supplied by the caller. Default is 2.
      baseChannels (Any, Optional): Value supplied by the caller. Default is 32.
      useConvTranspose2d (Any, Optional): Value supplied by the caller. Default is True.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import MobileUNet

      # Initialize the mobile u net instance.
      instance = MobileUNet()
      print(instance)

    '''
    super(MobileUNet, self).__init__()
    self.enc1 = tf.keras.Sequential(
      [DepthwiseSeparableConv(inputChannels, baseChannels), DepthwiseSeparableConv(baseChannels, baseChannels)])
    self.pool1 = tf.keras.layers.MaxPool2D(2)
    self.enc2 = tf.keras.Sequential([DepthwiseSeparableConv(baseChannels, baseChannels * 2),
                                     DepthwiseSeparableConv(baseChannels * 2, baseChannels * 2)])
    self.pool2 = tf.keras.layers.MaxPool2D(2)
    self.enc3 = tf.keras.Sequential([DepthwiseSeparableConv(baseChannels * 2, baseChannels * 4),
                                     DepthwiseSeparableConv(baseChannels * 4, baseChannels * 4)])
    self.pool3 = tf.keras.layers.MaxPool2D(2)
    self.enc4 = tf.keras.Sequential([DepthwiseSeparableConv(baseChannels * 4, baseChannels * 8),
                                     DepthwiseSeparableConv(baseChannels * 8, baseChannels * 8)])
    self.pool4 = tf.keras.layers.MaxPool2D(2)
    self.center = tf.keras.Sequential([DepthwiseSeparableConv(baseChannels * 8, baseChannels * 16),
                                       DepthwiseSeparableConv(baseChannels * 16, baseChannels * 16)])

    # Choose upsampling method.
    if (useConvTranspose2d):
      self.up4 = tf.keras.layers.Conv2DTranspose(baseChannels * 8, 2, strides=2)
      self.up3 = tf.keras.layers.Conv2DTranspose(baseChannels * 4, 2, strides=2)
      self.up2 = tf.keras.layers.Conv2DTranspose(baseChannels * 2, 2, strides=2)
      self.up1 = tf.keras.layers.Conv2DTranspose(baseChannels, 2, strides=2)
    else:
      self.up4 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 8, 1)])
      self.up3 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 4, 1)])
      self.up2 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 2, 1)])
      self.up1 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels, 1)])

    # Decoder sequences using separable convs.
    self.dec4 = tf.keras.Sequential([DepthwiseSeparableConv(baseChannels * 16, baseChannels * 8),
                                     DepthwiseSeparableConv(baseChannels * 8, baseChannels * 8)])
    self.dec3 = tf.keras.Sequential([DepthwiseSeparableConv(baseChannels * 8, baseChannels * 4),
                                     DepthwiseSeparableConv(baseChannels * 4, baseChannels * 4)])
    self.dec2 = tf.keras.Sequential([DepthwiseSeparableConv(baseChannels * 4, baseChannels * 2),
                                     DepthwiseSeparableConv(baseChannels * 2, baseChannels * 2)])
    self.dec1 = tf.keras.Sequential(
      [DepthwiseSeparableConv(baseChannels * 2, baseChannels), DepthwiseSeparableConv(baseChannels, baseChannels)])
    self.finalConv = tf.keras.layers.Conv2D(numClasses, 1)

  # Forward pass for MobileUNet.
  def call(self, x, training=False):
    r'''
    Execute ``call``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.
      training (object): Required.

    Returns:
      the value of `logits`.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.TFUNetHelper import MobileUNet

      # Execute ``call``.
      instance = MobileUNet(inputChannels=3)

      result = instance.call(x=np.zeros((4, 4)))
      print(result)

    '''

    e1 = self.enc1(x, training=training)
    p1 = self.pool1(e1)
    e2 = self.enc2(p1, training=training)
    p2 = self.pool2(e2)
    e3 = self.enc3(p2, training=training)
    p3 = self.pool3(e3)
    e4 = self.enc4(p3, training=training)
    p4 = self.pool4(e4)
    c = self.center(p4, training=training)

    u4 = self.up4(c)
    if (tf.shape(u4)[1] != tf.shape(e4)[1] or tf.shape(u4)[2] != tf.shape(e4)[2]):
      u4 = tf.image.resize(u4, (tf.shape(e4)[1], tf.shape(e4)[2]))
    d4 = self.dec4(tf.concat([u4, e4], axis=-1), training=training)

    u3 = self.up3(d4)
    if (tf.shape(u3)[1] != tf.shape(e3)[1] or tf.shape(u3)[2] != tf.shape(e3)[2]):
      u3 = tf.image.resize(u3, (tf.shape(e3)[1], tf.shape(e3)[2]))
    d3 = self.dec3(tf.concat([u3, e3], axis=-1), training=training)

    u2 = self.up2(d3)
    if (tf.shape(u2)[1] != tf.shape(e2)[1] or tf.shape(u2)[2] != tf.shape(e2)[2]):
      u2 = tf.image.resize(u2, (tf.shape(e2)[1], tf.shape(e2)[2]))
    d2 = self.dec2(tf.concat([u2, e2], axis=-1), training=training)

    u1 = self.up1(d2)
    if (tf.shape(u1)[1] != tf.shape(e1)[1] or tf.shape(u1)[2] != tf.shape(e1)[2]):
      u1 = tf.image.resize(u1, (tf.shape(e1)[1], tf.shape(e1)[2]))
    d1 = self.dec1(tf.concat([u1, e1], axis=-1), training=training)
    logits = self.finalConv(d1)
    return logits


class ResidualUNet(tf.keras.Model):
  r'''
  Residual U-Net variant built from ResidualBlock components.

  Short summary:
    A U-Net where encoder and decoder stages use residual blocks to
    ease optimization and improve gradient flow for deeper models.

  Parameters:
    inputChannels (int): Number of input channels.
    numClasses (int): Number of output classes.
    baseChannels (int): Base number of filters.
    useConvTranspose2d (bool): Use Conv2DTranspose when True.

  Returns:
    tensorflow.Tensor: Logits tensor of shape [B, H, W, numClasses].

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.TFUNetHelper import ResidualUNet

    # Residual U-Net variant built from ResidualBlock components.
    instance = ResidualUNet(inputChannels=3)

    result = instance.call(x=np.zeros((4, 4)))
    print(result)

  '''

  # Initialize ResidualUNet architecture.
  def __init__(self, inputChannels=3, numClasses=2, baseChannels=64, useConvTranspose2d=True):
    r'''
    Initialize the instance.

    Parameters:
      inputChannels (Any, Optional): Value supplied by the caller. Default is 3.
      numClasses (Any, Optional): Value supplied by the caller. Default is 2.
      baseChannels (Any, Optional): Value supplied by the caller. Default is 64.
      useConvTranspose2d (Any, Optional): Value supplied by the caller. Default is True.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import ResidualUNet

      # Initialize the residual u net instance.
      instance = ResidualUNet()
      print(instance)

    '''
    super(ResidualUNet, self).__init__()
    self.enc1 = ResidualBlock(inputChannels, baseChannels)
    self.pool1 = tf.keras.layers.MaxPool2D(2)
    self.enc2 = ResidualBlock(baseChannels, baseChannels * 2)
    self.pool2 = tf.keras.layers.MaxPool2D(2)
    self.enc3 = ResidualBlock(baseChannels * 2, baseChannels * 4)
    self.pool3 = tf.keras.layers.MaxPool2D(2)
    self.enc4 = ResidualBlock(baseChannels * 4, baseChannels * 8)
    self.pool4 = tf.keras.layers.MaxPool2D(2)
    self.center = ResidualBlock(baseChannels * 8, baseChannels * 16)

    if (useConvTranspose2d):
      self.up4 = tf.keras.layers.Conv2DTranspose(baseChannels * 8, 2, strides=2)
      self.up3 = tf.keras.layers.Conv2DTranspose(baseChannels * 4, 2, strides=2)
      self.up2 = tf.keras.layers.Conv2DTranspose(baseChannels * 2, 2, strides=2)
      self.up1 = tf.keras.layers.Conv2DTranspose(baseChannels, 2, strides=2)
    else:
      self.up4 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 8, 1)])
      self.up3 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 4, 1)])
      self.up2 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 2, 1)])
      self.up1 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels, 1)])

    self.dec4 = ResidualBlock(baseChannels * 16, baseChannels * 8)
    self.dec3 = ResidualBlock(baseChannels * 8, baseChannels * 4)
    self.dec2 = ResidualBlock(baseChannels * 4, baseChannels * 2)
    self.dec1 = ResidualBlock(baseChannels * 2, baseChannels)
    self.finalConv = tf.keras.layers.Conv2D(numClasses, 1)

  # Forward pass for ResidualUNet.
  def call(self, x, training=False):
    r'''
    Execute ``call``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.
      training (object): Required.

    Returns:
      the result of `finalConv(...)`.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.TFUNetHelper import ResidualUNet

      # Execute ``call``.
      instance = ResidualUNet(inputChannels=3)

      result = instance.call(x=np.zeros((4, 4)))
      print(result)

    '''

    e1 = self.enc1(x, training=training)
    p1 = self.pool1(e1)
    e2 = self.enc2(p1, training=training)
    p2 = self.pool2(e2)
    e3 = self.enc3(p2, training=training)
    p3 = self.pool3(e3)
    e4 = self.enc4(p3, training=training)
    p4 = self.pool4(e4)
    c = self.center(p4, training=training)

    u4 = self.up4(c)
    if (tf.shape(u4)[1] != tf.shape(e4)[1] or tf.shape(u4)[2] != tf.shape(e4)[2]):
      u4 = tf.image.resize(u4, (tf.shape(e4)[1], tf.shape(e4)[2]))
    d4 = self.dec4(tf.concat([u4, e4], axis=-1), training=training)

    u3 = self.up3(d4)
    if (tf.shape(u3)[1] != tf.shape(e3)[1] or tf.shape(u3)[2] != tf.shape(e3)[2]):
      u3 = tf.image.resize(u3, (tf.shape(e3)[1], tf.shape(e3)[2]))
    d3 = self.dec3(tf.concat([u3, e3], axis=-1), training=training)

    u2 = self.up2(d3)
    if (tf.shape(u2)[1] != tf.shape(e2)[1] or tf.shape(u2)[2] != tf.shape(e2)[2]):
      u2 = tf.image.resize(u2, (tf.shape(e2)[1], tf.shape(e2)[2]))
    d2 = self.dec2(tf.concat([u2, e2], axis=-1), training=training)

    u1 = self.up1(d2)
    if (tf.shape(u1)[1] != tf.shape(e1)[1] or tf.shape(u1)[2] != tf.shape(e1)[2]):
      u1 = tf.image.resize(u1, (tf.shape(e1)[1], tf.shape(e1)[2]))
    d1 = self.dec1(tf.concat([u1, e1], axis=-1), training=training)

    return self.finalConv(d1)


class SEUNet(tf.keras.Model):
  r'''
  U-Net with Squeeze-and-Excitation modules applied to encoder and center.

  Short summary:
    Inserts SE blocks after encoder and center blocks to recalibrate channel-wise
    responses, improving representational expressiveness.

  Parameters:
    inputChannels (int): Number of input channels. Default 3.
    numClasses (int): Number of output classes. Default 2.
    baseChannels (int): Base number of filters. Default 64.
    useConvTranspose2d (bool): If True use learned transpose upsampling.
    seReduction (int): Reduction ratio for SE bottleneck. Default 16.

  Returns:
    tensorflow.Tensor: Logits tensor of shape [B, H, W, numClasses].

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.TFUNetHelper import SEUNet

    # U-Net with Squeeze-and-Excitation modules applied to encoder and center.
    instance = SEUNet(inputChannels=3)

    result = instance.call(x=np.zeros((4, 4)))
    print(result)

  '''

  # Initialize SE-UNet architecture.
  def __init__(self, inputChannels=3, numClasses=2, baseChannels=64, useConvTranspose2d=True, seReduction=16):
    r'''
    Initialize the instance.

    Parameters:
      inputChannels (Any, Optional): Value supplied by the caller. Default is 3.
      numClasses (Any, Optional): Value supplied by the caller. Default is 2.
      baseChannels (Any, Optional): Value supplied by the caller. Default is 64.
      useConvTranspose2d (Any, Optional): Value supplied by the caller. Default is True.
      seReduction (Any, Optional): Value supplied by the caller. Default is 16.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import SEUNet

      # Initialize the seu net instance.
      instance = SEUNet()
      print(instance)

    '''
    super(SEUNet, self).__init__()
    self.enc1 = DoubleConv(inputChannels, baseChannels)
    self.se1 = SEBlock(baseChannels, reduction=seReduction)
    self.pool1 = tf.keras.layers.MaxPool2D(2)

    self.enc2 = DoubleConv(baseChannels, baseChannels * 2)
    self.se2 = SEBlock(baseChannels * 2, reduction=seReduction)
    self.pool2 = tf.keras.layers.MaxPool2D(2)

    self.enc3 = DoubleConv(baseChannels * 2, baseChannels * 4)
    self.se3 = SEBlock(baseChannels * 4, reduction=seReduction)
    self.pool3 = tf.keras.layers.MaxPool2D(2)

    self.enc4 = DoubleConv(baseChannels * 4, baseChannels * 8)
    self.se4 = SEBlock(baseChannels * 8, reduction=seReduction)
    self.pool4 = tf.keras.layers.MaxPool2D(2)

    self.center = DoubleConv(baseChannels * 8, baseChannels * 16)
    self.seCenter = SEBlock(baseChannels * 16, reduction=seReduction)

    if (useConvTranspose2d):
      self.up4 = tf.keras.layers.Conv2DTranspose(baseChannels * 8, 2, strides=2)
      self.up3 = tf.keras.layers.Conv2DTranspose(baseChannels * 4, 2, strides=2)
      self.up2 = tf.keras.layers.Conv2DTranspose(baseChannels * 2, 2, strides=2)
      self.up1 = tf.keras.layers.Conv2DTranspose(baseChannels, 2, strides=2)
    else:
      self.up4 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 8, 1)]
      )
      self.up3 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 4, 1)]
      )
      self.up2 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 2, 1)]
      )
      self.up1 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels, 1)]
      )

    self.dec4 = DoubleConv(baseChannels * 16, baseChannels * 8)
    self.dec3 = DoubleConv(baseChannels * 8, baseChannels * 4)
    self.dec2 = DoubleConv(baseChannels * 4, baseChannels * 2)
    self.dec1 = DoubleConv(baseChannels * 2, baseChannels)
    self.finalConv = tf.keras.layers.Conv2D(numClasses, 1)

  # Forward pass for SEUNet.
  def call(self, x, training=False):
    r'''
    Execute ``call``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.
      training (object): Required.

    Returns:
      the result of `finalConv(...)`.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.TFUNetHelper import SEUNet

      # Execute ``call``.
      instance = SEUNet(inputChannels=3)

      result = instance.call(x=np.zeros((4, 4)))
      print(result)

    '''

    e1 = self.enc1(x, training=training)
    e1 = self.se1(e1)
    p1 = self.pool1(e1)

    e2 = self.enc2(p1, training=training)
    e2 = self.se2(e2)
    p2 = self.pool2(e2)

    e3 = self.enc3(p2, training=training)
    e3 = self.se3(e3)
    p3 = self.pool3(e3)

    e4 = self.enc4(p3, training=training)
    e4 = self.se4(e4)
    p4 = self.pool4(e4)

    c = self.center(p4, training=training)
    c = self.seCenter(c)

    u4 = self.up4(c)
    if (tf.shape(u4)[1] != tf.shape(e4)[1] or tf.shape(u4)[2] != tf.shape(e4)[2]):
      u4 = tf.image.resize(u4, (tf.shape(e4)[1], tf.shape(e4)[2]))
    d4 = self.dec4(tf.concat([u4, e4], axis=-1), training=training)

    u3 = self.up3(d4)
    if (tf.shape(u3)[1] != tf.shape(e3)[1] or tf.shape(u3)[2] != tf.shape(e3)[2]):
      u3 = tf.image.resize(u3, (tf.shape(e3)[1], tf.shape(e3)[2]))
    d3 = self.dec3(tf.concat([u3, e3], axis=-1), training=training)

    u2 = self.up2(d3)
    if (tf.shape(u2)[1] != tf.shape(e2)[1] or tf.shape(u2)[2] != tf.shape(e2)[2]):
      u2 = tf.image.resize(u2, (tf.shape(e2)[1], tf.shape(e2)[2]))
    d2 = self.dec2(tf.concat([u2, e2], axis=-1), training=training)

    u1 = self.up1(d2)
    if (tf.shape(u1)[1] != tf.shape(e1)[1] or tf.shape(u1)[2] != tf.shape(e1)[2]):
      u1 = tf.image.resize(u1, (tf.shape(e1)[1], tf.shape(e1)[2]))
    d1 = self.dec1(tf.concat([u1, e1], axis=-1), training=training)

    return self.finalConv(d1)


class ResidualAttentionUNet(tf.keras.Model):
  r'''
  Residual U-Net combined with Attention Gates.

  Short summary:
    A U-Net variant that composes residual blocks in the encoder/decoder and
    applies attention gating on the skip connections to focus decoder features.

  Parameters:
    inputChannels (int): Number of input channels. Default 3.
    numClasses (int): Number of output classes. Default 2.
    baseChannels (int): Base number of filters. Default 64.
    useConvTranspose2d (bool): Use Conv2DTranspose for learned upsampling when True.

  Returns:
    tensorflow.Tensor: Logits tensor of shape [B, H, W, numClasses].

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.TFUNetHelper import ResidualAttentionUNet

    # Residual U-Net combined with Attention Gates.
    instance = ResidualAttentionUNet(inputChannels=3)

    result = instance.call(x=np.zeros((4, 4)))
    print(result)

  '''

  def __init__(self, inputChannels=3, numClasses=2, baseChannels=64, useConvTranspose2d=True):
    r'''
    Initialize the instance.

    Parameters:
      inputChannels (Any, Optional): Value supplied by the caller. Default is 3.
      numClasses (Any, Optional): Value supplied by the caller. Default is 2.
      baseChannels (Any, Optional): Value supplied by the caller. Default is 64.
      useConvTranspose2d (Any, Optional): Value supplied by the caller. Default is True.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import ResidualAttentionUNet

      # Initialize the residual attention u net instance.
      instance = ResidualAttentionUNet()
      print(instance)

    '''
    super(ResidualAttentionUNet, self).__init__()
    # Encoder residual blocks and pooling.
    self.enc1 = ResidualBlock(inputChannels, baseChannels)
    self.pool1 = tf.keras.layers.MaxPool2D(2)
    self.enc2 = ResidualBlock(baseChannels, baseChannels * 2)
    self.pool2 = tf.keras.layers.MaxPool2D(2)
    self.enc3 = ResidualBlock(baseChannels * 2, baseChannels * 4)
    self.pool3 = tf.keras.layers.MaxPool2D(2)
    self.enc4 = ResidualBlock(baseChannels * 4, baseChannels * 8)
    self.pool4 = tf.keras.layers.MaxPool2D(2)

    # Center block.
    self.center = ResidualBlock(baseChannels * 8, baseChannels * 16)

    # Upsamplers.
    if (useConvTranspose2d):
      self.up4 = tf.keras.layers.Conv2DTranspose(baseChannels * 8, 2, strides=2)
      self.up3 = tf.keras.layers.Conv2DTranspose(baseChannels * 4, 2, strides=2)
      self.up2 = tf.keras.layers.Conv2DTranspose(baseChannels * 2, 2, strides=2)
      self.up1 = tf.keras.layers.Conv2DTranspose(baseChannels, 2, strides=2)
    else:
      self.up4 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 8, 1)])
      self.up3 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 4, 1)])
      self.up2 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 2, 1)])
      self.up1 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels, 1)])

    # Attention gates.
    self.att4 = AttentionGate(baseChannels * 8, baseChannels * 8, baseChannels * 4)
    self.att3 = AttentionGate(baseChannels * 4, baseChannels * 4, baseChannels * 2)
    self.att2 = AttentionGate(baseChannels * 2, baseChannels * 2, baseChannels)
    self.att1 = AttentionGate(baseChannels, baseChannels, max(baseChannels // 2, 1))

    # Decoder residual blocks.
    self.dec4 = ResidualBlock(baseChannels * 16, baseChannels * 8)
    self.dec3 = ResidualBlock(baseChannels * 8, baseChannels * 4)
    self.dec2 = ResidualBlock(baseChannels * 4, baseChannels * 2)
    self.dec1 = ResidualBlock(baseChannels * 2, baseChannels)
    self.finalConv = tf.keras.layers.Conv2D(numClasses, 1)

  def call(self, x, training=False):
    r'''
    Execute ``call``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.
      training (object): Required.

    Returns:
      the result of `finalConv(...)`.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.TFUNetHelper import ResidualAttentionUNet

      # Execute ``call``.
      instance = ResidualAttentionUNet(inputChannels=3)

      result = instance.call(x=np.zeros((4, 4)))
      print(result)

    '''

    # Encoder.
    e1 = self.enc1(x, training=training)
    p1 = self.pool1(e1)
    e2 = self.enc2(p1, training=training)
    p2 = self.pool2(e2)
    e3 = self.enc3(p2, training=training)
    p3 = self.pool3(e3)
    e4 = self.enc4(p3, training=training)
    p4 = self.pool4(e4)
    c = self.center(p4, training=training)

    # Decoder with attention gating.
    u4 = self.up4(c)
    if (tf.shape(u4)[1] != tf.shape(e4)[1] or tf.shape(u4)[2] != tf.shape(e4)[2]):
      u4 = tf.image.resize(u4, (tf.shape(e4)[1], tf.shape(e4)[2]))
    e4_att = self.att4(u4, e4, training=training)
    d4 = self.dec4(tf.concat([u4, e4_att], axis=-1), training=training)

    u3 = self.up3(d4)
    if (tf.shape(u3)[1] != tf.shape(e3)[1] or tf.shape(u3)[2] != tf.shape(e3)[2]):
      u3 = tf.image.resize(u3, (tf.shape(e3)[1], tf.shape(e3)[2]))
    e3_att = self.att3(u3, e3, training=training)
    d3 = self.dec3(tf.concat([u3, e3_att], axis=-1), training=training)

    u2 = self.up2(d3)
    if (tf.shape(u2)[1] != tf.shape(e2)[1] or tf.shape(u2)[2] != tf.shape(e2)[2]):
      u2 = tf.image.resize(u2, (tf.shape(e2)[1], tf.shape(e2)[2]))
    e2_att = self.att2(u2, e2, training=training)
    d2 = self.dec2(tf.concat([u2, e2_att], axis=-1), training=training)

    u1 = self.up1(d2)
    if (tf.shape(u1)[1] != tf.shape(e1)[1] or tf.shape(u1)[2] != tf.shape(e1)[2]):
      u1 = tf.image.resize(u1, (tf.shape(e1)[1], tf.shape(e1)[2]))
    e1_att = self.att1(u1, e1, training=training)
    d1 = self.dec1(tf.concat([u1, e1_att], axis=-1), training=training)

    return self.finalConv(d1)


class MultiResUNet(tf.keras.Model):
  r'''
  MultiResUNet using MultiResBlock at each stage.

  Short summary:
    Uses MultiResBlock modules to capture multi-scale features within each encoder/decoder
    stage while keeping parameter growth under control.

  Parameters:
    inputChannels (int): Number of input channels. Default 3.
    numClasses (int): Number of output classes. Default 2.
    baseChannels (int): Base number of filters. Default 64.
    useConvTranspose2d (bool): Use Conv2DTranspose when True.

  Returns:
    tensorflow.Tensor: Logits tensor of shape [B, H, W, numClasses].

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.TFUNetHelper import MultiResUNet

    # MultiResUNet using MultiResBlock at each stage.
    instance = MultiResUNet(inputChannels=3)

    result = instance.call(x=np.zeros((4, 4)))
    print(result)

  '''

  def __init__(self, inputChannels=3, numClasses=2, baseChannels=64, useConvTranspose2d=True):
    r'''
    Initialize the instance.

    Parameters:
      inputChannels (Any, Optional): Value supplied by the caller. Default is 3.
      numClasses (Any, Optional): Value supplied by the caller. Default is 2.
      baseChannels (Any, Optional): Value supplied by the caller. Default is 64.
      useConvTranspose2d (Any, Optional): Value supplied by the caller. Default is True.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import MultiResUNet

      # Initialize the multi res u net instance.
      instance = MultiResUNet()
      print(instance)

    '''
    super(MultiResUNet, self).__init__()
    # Encoder MultiRes blocks.
    self.enc1 = MultiResBlock(inputChannels, baseChannels)
    self.pool1 = tf.keras.layers.MaxPool2D(2)
    self.enc2 = MultiResBlock(baseChannels, baseChannels * 2)
    self.pool2 = tf.keras.layers.MaxPool2D(2)
    self.enc3 = MultiResBlock(baseChannels * 2, baseChannels * 4)
    self.pool3 = tf.keras.layers.MaxPool2D(2)
    self.enc4 = MultiResBlock(baseChannels * 4, baseChannels * 8)
    self.pool4 = tf.keras.layers.MaxPool2D(2)
    self.center = MultiResBlock(baseChannels * 8, baseChannels * 16)

    # Upsamplers and decoder.
    if (useConvTranspose2d):
      self.up4 = tf.keras.layers.Conv2DTranspose(baseChannels * 8, 2, strides=2)
      self.up3 = tf.keras.layers.Conv2DTranspose(baseChannels * 4, 2, strides=2)
      self.up2 = tf.keras.layers.Conv2DTranspose(baseChannels * 2, 2, strides=2)
      self.up1 = tf.keras.layers.Conv2DTranspose(baseChannels, 2, strides=2)
    else:
      self.up4 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 8, 1)])
      self.up3 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 4, 1)])
      self.up2 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 2, 1)])
      self.up1 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels, 1)])

    self.dec4 = MultiResBlock(baseChannels * 16, baseChannels * 8)
    self.dec3 = MultiResBlock(baseChannels * 8, baseChannels * 4)
    self.dec2 = MultiResBlock(baseChannels * 4, baseChannels * 2)
    self.dec1 = MultiResBlock(baseChannels * 2, baseChannels)
    self.finalConv = tf.keras.layers.Conv2D(numClasses, 1)

  def call(self, x, training=False):
    r'''
    Execute ``call``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.
      training (object): Required.

    Returns:
      the result of `finalConv(...)`.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.TFUNetHelper import MultiResUNet

      # Execute ``call``.
      instance = MultiResUNet(inputChannels=3)

      result = instance.call(x=np.zeros((4, 4)))
      print(result)

    '''

    e1 = self.enc1(x, training=training)
    p1 = self.pool1(e1)
    e2 = self.enc2(p1, training=training)
    p2 = self.pool2(e2)
    e3 = self.enc3(p2, training=training)
    p3 = self.pool3(e3)
    e4 = self.enc4(p3, training=training)
    p4 = self.pool4(e4)
    c = self.center(p4, training=training)

    u4 = self.up4(c)
    if (tf.shape(u4)[1] != tf.shape(e4)[1] or tf.shape(u4)[2] != tf.shape(e4)[2]):
      u4 = tf.image.resize(u4, (tf.shape(e4)[1], tf.shape(e4)[2]))
    d4 = self.dec4(tf.concat([u4, e4], axis=-1), training=training)

    u3 = self.up3(d4)
    if (tf.shape(u3)[1] != tf.shape(e3)[1] or tf.shape(u3)[2] != tf.shape(e3)[2]):
      u3 = tf.image.resize(u3, (tf.shape(e3)[1], tf.shape(e3)[2]))
    d3 = self.dec3(tf.concat([u3, e3], axis=-1), training=training)

    u2 = self.up2(d3)
    if (tf.shape(u2)[1] != tf.shape(e2)[1] or tf.shape(u2)[2] != tf.shape(e2)[2]):
      u2 = tf.image.resize(u2, (tf.shape(e2)[1], tf.shape(e2)[2]))
    d2 = self.dec2(tf.concat([u2, e2], axis=-1), training=training)

    u1 = self.up1(d2)
    if (tf.shape(u1)[1] != tf.shape(e1)[1] or tf.shape(u1)[2] != tf.shape(e1)[2]):
      u1 = tf.image.resize(u1, (tf.shape(e1)[1], tf.shape(e1)[2]))
    d1 = self.dec1(tf.concat([u1, e1], axis=-1), training=training)

    return self.finalConv(d1)


class DenseUNet(tf.keras.Model):
  r'''
  DenseUNet integrating DenseBlocks and transition convolutions.

  Short summary:
    Encoder built from DenseBlocks with 1x1 transition convolutions to control
    channel dimensionality, producing feature reuse and improved gradient flow.

  Parameters:
    inputChannels (int): Number of input channels. Default 3.
    numClasses (int): Number of output classes. Default 2.
    baseChannels (int): Base filter count. Default 32.
    useConvTranspose2d (bool): Use Conv2DTranspose when True.

  Returns:
    tensorflow.Tensor: Logits tensor of shape [B, H, W, numClasses].

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.TFUNetHelper import DenseUNet

    # DenseUNet integrating DenseBlocks and transition convolutions.
    instance = DenseUNet(inputChannels=3)

    result = instance.call(x=np.zeros((4, 4)))
    print(result)

  '''

  def __init__(self, inputChannels=3, numClasses=2, baseChannels=32, useConvTranspose2d=True):
    r'''
    Initialize the instance.

    Parameters:
      inputChannels (Any, Optional): Value supplied by the caller. Default is 3.
      numClasses (Any, Optional): Value supplied by the caller. Default is 2.
      baseChannels (Any, Optional): Value supplied by the caller. Default is 32.
      useConvTranspose2d (Any, Optional): Value supplied by the caller. Default is True.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import DenseUNet

      # Initialize the dense u net instance.
      instance = DenseUNet()
      print(instance)

    '''
    super(DenseUNet, self).__init__()
    # Growth controls for Dense blocks.
    growth = max(4, baseChannels // 2)
    # Encoder dense blocks and transition convs.
    self.enc1 = DenseBlock(inputChannels, numLayers=3, growthRate=growth)
    self.trans1 = tf.keras.layers.Conv2D(baseChannels, 1)
    self.pool1 = tf.keras.layers.MaxPool2D(2)

    self.enc2 = DenseBlock(baseChannels, numLayers=3, growthRate=growth)
    self.trans2 = tf.keras.layers.Conv2D(baseChannels * 2, 1)
    self.pool2 = tf.keras.layers.MaxPool2D(2)

    self.enc3 = DenseBlock(baseChannels * 2, numLayers=3, growthRate=growth)
    self.trans3 = tf.keras.layers.Conv2D(baseChannels * 4, 1)
    self.pool3 = tf.keras.layers.MaxPool2D(2)

    self.enc4 = DenseBlock(baseChannels * 4, numLayers=3, growthRate=growth)
    self.trans4 = tf.keras.layers.Conv2D(baseChannels * 8, 1)
    self.pool4 = tf.keras.layers.MaxPool2D(2)

    # Center dense block.
    centerIn = baseChannels * 8
    self.center = DenseBlock(centerIn, numLayers=3, growthRate=growth)

    # Upsampling modules.
    if (useConvTranspose2d):
      self.up4 = tf.keras.layers.Conv2DTranspose(baseChannels * 8, 2, strides=2)
      self.up3 = tf.keras.layers.Conv2DTranspose(baseChannels * 4, 2, strides=2)
      self.up2 = tf.keras.layers.Conv2DTranspose(baseChannels * 2, 2, strides=2)
      self.up1 = tf.keras.layers.Conv2DTranspose(baseChannels, 2, strides=2)
    else:
      self.up4 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 8, 1)])
      self.up3 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 4, 1)])
      self.up2 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 2, 1)])
      self.up1 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels, 1)])

    # Decoder convs.
    self.dec4 = DoubleConv(baseChannels * 16, baseChannels * 8)
    self.dec3 = DoubleConv(baseChannels * 8, baseChannels * 4)
    self.dec2 = DoubleConv(baseChannels * 4, baseChannels * 2)
    self.dec1 = DoubleConv(baseChannels * 2, baseChannels)
    self.finalConv = tf.keras.layers.Conv2D(numClasses, 1)

  def call(self, x, training=False):
    r'''
    Execute ``call``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.
      training (object): Required.

    Returns:
      the result of `finalConv(...)`.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.TFUNetHelper import DenseUNet

      # Execute ``call``.
      instance = DenseUNet(inputChannels=3)

      result = instance.call(x=np.zeros((4, 4)))
      print(result)

    '''

    # Encoder 1.
    e1 = self.enc1(x, training=training)
    t1 = self.trans1(e1)
    p1 = self.pool1(t1)
    # Encoder 2.
    e2 = self.enc2(p1, training=training)
    t2 = self.trans2(e2)
    p2 = self.pool2(t2)
    # Encoder 3.
    e3 = self.enc3(p2, training=training)
    t3 = self.trans3(e3)
    p3 = self.pool3(t3)
    # Encoder 4.
    e4 = self.enc4(p3, training=training)
    t4 = self.trans4(e4)
    p4 = self.pool4(t4)
    # Center.
    c = self.center(p4, training=training)

    # Decoder.
    u4 = self.up4(c)
    if (tf.shape(u4)[1] != tf.shape(t4)[1]) or (tf.shape(u4)[2] != tf.shape(t4)[2]):
      u4 = tf.image.resize(u4, (tf.shape(t4)[1], tf.shape(t4)[2]))
    d4 = self.dec4(tf.concat([u4, t4], axis=-1), training=training)

    u3 = self.up3(d4)
    if (tf.shape(u3)[1] != tf.shape(t3)[1]) or (tf.shape(u3)[2] != tf.shape(t3)[2]):
      u3 = tf.image.resize(u3, (tf.shape(t3)[1], tf.shape(t3)[2]))
    d3 = self.dec3(tf.concat([u3, t3], axis=-1), training=training)

    u2 = self.up2(d3)
    if (tf.shape(u2)[1] != tf.shape(t2)[1]) or (tf.shape(u2)[2] != tf.shape(t2)[2]):
      u2 = tf.image.resize(u2, (tf.shape(t2)[1], tf.shape(t2)[2]))
    d2 = self.dec2(tf.concat([u2, t2], axis=-1), training=training)

    u1 = self.up1(d2)
    if (tf.shape(u1)[1] != tf.shape(t1)[1]) or (tf.shape(u1)[2] != tf.shape(t1)[2]):
      u1 = tf.image.resize(u1, (tf.shape(t1)[1], tf.shape(t1)[2]))
    d1 = self.dec1(tf.concat([u1, t1], axis=-1), training=training)

    return self.finalConv(d1)


class R2UNet(tf.keras.Model):
  r'''
  Recurrent Residual U-Net using recurrent convolution layers.

  Short summary:
    Introduces recurrent convolutional layers (RCL) that iteratively refine
    features inside each encoder stage, useful for capturing contextual
    information while keeping model size modest.

  Parameters:
    inputChannels (int): Number of input channels. Default 3.
    numClasses (int): Number of output classes. Default 2.
    baseChannels (int): Base number of filters. Default 64.
    useConvTranspose2d (bool): Use Conv2DTranspose when True.
    t (int): Number of recurrent iterations inside RCL. Default 2.

  Returns:
    tensorflow.Tensor: Logits tensor of shape [B, H, W, numClasses].

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.TFUNetHelper import R2UNet

    # Recurrent Residual U-Net using recurrent convolution layers.
    instance = R2UNet(inputChannels=3)

    result = instance.call(x=np.zeros((4, 4)))
    print(result)

  '''

  def __init__(self, inputChannels=3, numClasses=2, baseChannels=64, useConvTranspose2d=True, t=2):
    r'''
    Initialize the instance.

    Parameters:
      inputChannels (Any, Optional): Value supplied by the caller. Default is 3.
      numClasses (Any, Optional): Value supplied by the caller. Default is 2.
      baseChannels (Any, Optional): Value supplied by the caller. Default is 64.
      useConvTranspose2d (Any, Optional): Value supplied by the caller. Default is True.
      t (Any, Optional): Value supplied by the caller. Default is 2.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import R2UNet

      # Initialize the r 2 u net instance.
      instance = R2UNet()
      print(instance)

    '''
    super(R2UNet, self).__init__()
    # Initial conv projections and recurrent conv layers.
    self.in1 = tf.keras.layers.Conv2D(baseChannels, 3, padding="same")
    self.enc1 = RecurrentConvLayer(baseChannels, t=t)
    self.pool1 = tf.keras.layers.MaxPool2D(2)
    self.in2 = tf.keras.layers.Conv2D(baseChannels * 2, 3, padding="same")
    self.enc2 = RecurrentConvLayer(baseChannels * 2, t=t)
    self.pool2 = tf.keras.layers.MaxPool2D(2)
    self.in3 = tf.keras.layers.Conv2D(baseChannels * 4, 3, padding="same")
    self.enc3 = RecurrentConvLayer(baseChannels * 4, t=t)
    self.pool3 = tf.keras.layers.MaxPool2D(2)
    self.in4 = tf.keras.layers.Conv2D(baseChannels * 8, 3, padding="same")
    self.enc4 = RecurrentConvLayer(baseChannels * 8, t=t)
    self.pool4 = tf.keras.layers.MaxPool2D(2)

    # Center projection and recurrent block.
    self.centerProj = tf.keras.layers.Conv2D(baseChannels * 16, 1)
    self.center = RecurrentConvLayer(baseChannels * 16, t=t)

    # Upsamplers.
    if (useConvTranspose2d):
      self.up4 = tf.keras.layers.Conv2DTranspose(baseChannels * 8, 2, strides=2)
      self.up3 = tf.keras.layers.Conv2DTranspose(baseChannels * 4, 2, strides=2)
      self.up2 = tf.keras.layers.Conv2DTranspose(baseChannels * 2, 2, strides=2)
      self.up1 = tf.keras.layers.Conv2DTranspose(baseChannels, 2, strides=2)
    else:
      self.up4 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 8, 1)])
      self.up3 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 4, 1)])
      self.up2 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 2, 1)])
      self.up1 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels, 1)])

    # Decoder convs.
    self.dec4 = tf.keras.layers.Conv2D(baseChannels * 8, 3, padding="same")
    self.dec3 = tf.keras.layers.Conv2D(baseChannels * 4, 3, padding="same")
    self.dec2 = tf.keras.layers.Conv2D(baseChannels * 2, 3, padding="same")
    self.dec1 = tf.keras.layers.Conv2D(baseChannels, 3, padding="same")
    self.finalConv = tf.keras.layers.Conv2D(numClasses, 1)

  def call(self, x, training=False):
    r'''
    Execute ``call``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.
      training (object): Required.

    Returns:
      the result of `finalConv(...)`.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.TFUNetHelper import R2UNet

      # Execute ``call``.
      instance = R2UNet(inputChannels=3)

      result = instance.call(x=np.zeros((4, 4)))
      print(result)

    '''

    i1 = self.in1(x)
    e1 = self.enc1(i1, training=training)
    p1 = self.pool1(e1)
    i2 = self.in2(p1)
    e2 = self.enc2(i2, training=training)
    p2 = self.pool2(e2)
    i3 = self.in3(p2)
    e3 = self.enc3(i3, training=training)
    p3 = self.pool3(e3)
    i4 = self.in4(p3)
    e4 = self.enc4(i4, training=training)
    p4 = self.pool4(e4)

    cProj = self.centerProj(p4)
    c = self.center(cProj, training=training)

    u4 = self.up4(c)
    if (tf.shape(u4)[1] != tf.shape(e4)[1] or tf.shape(u4)[2] != tf.shape(e4)[2]):
      u4 = tf.image.resize(u4, (tf.shape(e4)[1], tf.shape(e4)[2]))
    d4 = tf.nn.relu(self.dec4(tf.concat([u4, e4], axis=-1)))

    u3 = self.up3(d4)
    if (tf.shape(u3)[1] != tf.shape(e3)[1] or tf.shape(u3)[2] != tf.shape(e3)[2]):
      u3 = tf.image.resize(u3, (tf.shape(e3)[1], tf.shape(e3)[2]))
    d3 = tf.nn.relu(self.dec3(tf.concat([u3, e3], axis=-1)))

    u2 = self.up2(d3)
    if (tf.shape(u2)[1] != tf.shape(e2)[1] or tf.shape(u2)[2] != tf.shape(e2)[2]):
      u2 = tf.image.resize(u2, (tf.shape(e2)[1], tf.shape(e2)[2]))
    d2 = tf.nn.relu(self.dec2(tf.concat([u2, e2], axis=-1)))

    u1 = self.up1(d2)
    if (tf.shape(u1)[1] != tf.shape(e1)[1] or tf.shape(u1)[2] != tf.shape(e1)[2]):
      u1 = tf.image.resize(u1, (tf.shape(e1)[1], tf.shape(e1)[2]))
    d1 = tf.nn.relu(self.dec1(tf.concat([u1, e1], axis=-1)))

    return self.finalConv(d1)


class ASPPUNet(tf.keras.Model):
  r'''
  U-Net with ASPP at the bottleneck.

  Short summary:
    Incorporates Atrous Spatial Pyramid Pooling (ASPP) at the bottleneck to capture
    multi-scale context before upsampling in the decoder.

  Parameters:
    inputChannels (int): Number of input channels. Default 3.
    numClasses (int): Number of output classes. Default 2.
    baseChannels (int): Base number of filters. Default 64.
    useConvTranspose2d (bool): Use Conv2DTranspose when True.

  Returns:
    tensorflow.Tensor: Logits tensor of shape [B, H, W, numClasses].

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.TFUNetHelper import ASPPUNet

    # U-Net with ASPP at the bottleneck.
    instance = ASPPUNet(inputChannels=3)

    result = instance.call(x=np.zeros((4, 4)))
    print(result)

  '''

  def __init__(self, inputChannels=3, numClasses=2, baseChannels=64, useConvTranspose2d=True):
    r'''
    Initialize the instance.

    Parameters:
      inputChannels (Any, Optional): Value supplied by the caller. Default is 3.
      numClasses (Any, Optional): Value supplied by the caller. Default is 2.
      baseChannels (Any, Optional): Value supplied by the caller. Default is 64.
      useConvTranspose2d (Any, Optional): Value supplied by the caller. Default is True.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import ASPPUNet

      # Initialize the asppu net instance.
      instance = ASPPUNet()
      print(instance)

    '''
    super(ASPPUNet, self).__init__()
    # Encoder path.
    self.enc1 = DoubleConv(inputChannels, baseChannels)
    self.pool1 = tf.keras.layers.MaxPool2D(2)
    self.enc2 = DoubleConv(baseChannels, baseChannels * 2)
    self.pool2 = tf.keras.layers.MaxPool2D(2)
    self.enc3 = DoubleConv(baseChannels * 2, baseChannels * 4)
    self.pool3 = tf.keras.layers.MaxPool2D(2)
    self.enc4 = DoubleConv(baseChannels * 4, baseChannels * 8)
    self.pool4 = tf.keras.layers.MaxPool2D(2)
    # ASPP center.
    self.centerAspp = ASPP(baseChannels * 8, baseChannels * 16)

    # Upsamplers.
    if (useConvTranspose2d):
      self.up4 = tf.keras.layers.Conv2DTranspose(baseChannels * 8, 2, strides=2)
      self.up3 = tf.keras.layers.Conv2DTranspose(baseChannels * 4, 2, strides=2)
      self.up2 = tf.keras.layers.Conv2DTranspose(baseChannels * 2, 2, strides=2)
      self.up1 = tf.keras.layers.Conv2DTranspose(baseChannels, 2, strides=2)
    else:
      self.up4 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 8, 1)])
      self.up3 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 4, 1)])
      self.up2 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 2, 1)])
      self.up1 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels, 1)])

    # Decoder convs.
    self.dec4 = DoubleConv(baseChannels * 16, baseChannels * 8)
    self.dec3 = DoubleConv(baseChannels * 8, baseChannels * 4)
    self.dec2 = DoubleConv(baseChannels * 4, baseChannels * 2)
    self.dec1 = DoubleConv(baseChannels * 2, baseChannels)
    self.finalConv = tf.keras.layers.Conv2D(numClasses, 1)

  def call(self, x, training=False):
    r'''
    Execute ``call``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.
      training (object): Required.

    Returns:
      the result of `finalConv(...)`.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.TFUNetHelper import ASPPUNet

      # Execute ``call``.
      instance = ASPPUNet(inputChannels=3)

      result = instance.call(x=np.zeros((4, 4)))
      print(result)

    '''

    e1 = self.enc1(x, training=training)
    p1 = self.pool1(e1)
    e2 = self.enc2(p1, training=training)
    p2 = self.pool2(e2)
    e3 = self.enc3(p2, training=training)
    p3 = self.pool3(e3)
    e4 = self.enc4(p3, training=training)
    p4 = self.pool4(e4)
    c = self.centerAspp(p4, training=training)

    u4 = self.up4(c)
    if (tf.shape(u4)[1] != tf.shape(e4)[1] or tf.shape(u4)[2] != tf.shape(e4)[2]):
      u4 = tf.image.resize(u4, (tf.shape(e4)[1], tf.shape(e4)[2]))
    d4 = self.dec4(tf.concat([u4, e4], axis=-1), training=training)

    u3 = self.up3(d4)
    if (tf.shape(u3)[1] != tf.shape(e3)[1] or tf.shape(u3)[2] != tf.shape(e3)[2]):
      u3 = tf.image.resize(u3, (tf.shape(e3)[1], tf.shape(e3)[2]))
    d3 = self.dec3(tf.concat([u3, e3], axis=-1), training=training)

    u2 = self.up2(d3)
    if (tf.shape(u2)[1] != tf.shape(e2)[1] or tf.shape(u2)[2] != tf.shape(e2)[2]):
      u2 = tf.image.resize(u2, (tf.shape(e2)[1], tf.shape(e2)[2]))
    d2 = self.dec2(tf.concat([u2, e2], axis=-1), training=training)

    u1 = self.up1(d2)
    if (tf.shape(u1)[1] != tf.shape(e1)[1] or tf.shape(u1)[2] != tf.shape(e1)[2]):
      u1 = tf.image.resize(u1, (tf.shape(e1)[1], tf.shape(e1)[2]))
    d1 = self.dec1(tf.concat([u1, e1], axis=-1), training=training)

    return self.finalConv(d1)


class TransUNet(tf.keras.Model):
  r'''
  Transformer-enhanced U-Net with a small transformer stack at the bottleneck.

  Short summary:
    Applies a patch embedding on the bottleneck features and processes them with
    a small transformer encoder stack, then projects back to spatial features
    for decoding. Useful to capture long-range dependencies.

  Parameters:
    inputChannels (int): Number of input channels. Default 3.
    numClasses (int): Number of output classes. Default 2.
    baseChannels (int): Base number of filters. Default 64.
    embedDim (int): Embedding dimension for transformer. Default 256.
    numHeads (int): Number of attention heads. Default 8.
    numEncoders (int): Number of transformer encoder blocks. Default 2.
    useConvTranspose2d (bool): Use Conv2DTranspose when True.

  Returns:
    tensorflow.Tensor: Logits tensor of shape [B, H, W, numClasses].

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.TFUNetHelper import TransUNet

    # Transformer-enhanced U-Net with a small transformer stack at the bottleneck.
    instance = TransUNet(inputChannels=3)

    result = instance.call(x=np.zeros((4, 4)))
    print(result)

  '''

  def __init__(self, inputChannels=3, numClasses=2, baseChannels=64, embedDim=256, numHeads=8, numEncoders=2,
               useConvTranspose2d=True):
    r'''
    Initialize the instance.

    Parameters:
      inputChannels (Any, Optional): Value supplied by the caller. Default is 3.
      numClasses (Any, Optional): Value supplied by the caller. Default is 2.
      baseChannels (Any, Optional): Value supplied by the caller. Default is 64.
      embedDim (Any, Optional): Value supplied by the caller. Default is 256.
      numHeads (Any, Optional): Value supplied by the caller. Default is 8.
      numEncoders (Any, Optional): Value supplied by the caller. Default is 2.
      useConvTranspose2d (Any, Optional): Value supplied by the caller. Default is True.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import TransUNet

      # Initialize the trans u net instance.
      instance = TransUNet()
      print(instance)

    '''
    super(TransUNet, self).__init__()
    # Encoder.
    self.enc1 = DoubleConv(inputChannels, baseChannels)
    self.pool1 = tf.keras.layers.MaxPool2D(2)
    self.enc2 = DoubleConv(baseChannels, baseChannels * 2)
    self.pool2 = tf.keras.layers.MaxPool2D(2)
    self.enc3 = DoubleConv(baseChannels * 2, baseChannels * 4)
    self.pool3 = tf.keras.layers.MaxPool2D(2)
    self.enc4 = DoubleConv(baseChannels * 4, baseChannels * 8)
    self.pool4 = tf.keras.layers.MaxPool2D(2)

    # Patch embedding and transformer stack.
    self.patchEmbed = PatchEmbedding(baseChannels * 8, embedDim=embedDim, patchSize=2)
    self.transformer = tf.keras.Sequential(
      [TransformerBlock(embedDim=embedDim, numHeads=numHeads) for _ in range(numEncoders)])
    self.transformProj = tf.keras.layers.Conv2D(baseChannels * 16, 1)

    # Upsamplers and decoder convs.
    if (useConvTranspose2d):
      self.up4 = tf.keras.layers.Conv2DTranspose(baseChannels * 8, 2, strides=2)
      self.up3 = tf.keras.layers.Conv2DTranspose(baseChannels * 4, 2, strides=2)
      self.up2 = tf.keras.layers.Conv2DTranspose(baseChannels * 2, 2, strides=2)
      self.up1 = tf.keras.layers.Conv2DTranspose(baseChannels, 2, strides=2)
    else:
      self.up4 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 8, 1)])
      self.up3 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 4, 1)])
      self.up2 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 2, 1)])
      self.up1 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels, 1)])

    self.dec4 = DoubleConv(baseChannels * 16, baseChannels * 8)
    self.dec3 = DoubleConv(baseChannels * 8, baseChannels * 4)
    self.dec2 = DoubleConv(baseChannels * 4, baseChannels * 2)
    self.dec1 = DoubleConv(baseChannels * 2, baseChannels)
    self.finalConv = tf.keras.layers.Conv2D(numClasses, 1)

  def call(self, x, training=False):
    r'''
    Execute ``call``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.
      training (object): Required.

    Returns:
      the result of `finalConv(...)`.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.TFUNetHelper import TransUNet

      # Execute ``call``.
      instance = TransUNet(inputChannels=3)

      result = instance.call(x=np.zeros((4, 4)))
      print(result)

    '''

    e1 = self.enc1(x, training=training)
    p1 = self.pool1(e1)
    e2 = self.enc2(p1, training=training)
    p2 = self.pool2(e2)
    e3 = self.enc3(p2, training=training)
    p3 = self.pool3(e3)
    e4 = self.enc4(p3, training=training)
    p4 = self.pool4(e4)

    patches, (ph, pw) = self.patchEmbed(p4)
    t = self.transformer(patches, training=training)
    b = tf.shape(t)[0]
    d = tf.shape(t)[2]
    # Reshape transformer output back to spatial grid and project.
    t = tf.reshape(tf.transpose(t, perm=[0, 2, 1]), (b, d, ph, pw))
    # Convert to NHWC for conv projection.
    t = tf.transpose(t, perm=[0, 2, 3, 1])
    c = self.transformProj(t)

    u4 = self.up4(c)
    if (tf.shape(u4)[1] != tf.shape(e4)[1] or tf.shape(u4)[2] != tf.shape(e4)[2]):
      u4 = tf.image.resize(u4, (tf.shape(e4)[1], tf.shape(e4)[2]))
    d4 = self.dec4(tf.concat([u4, e4], axis=-1), training=training)

    u3 = self.up3(d4)
    if (tf.shape(u3)[1] != tf.shape(e3)[1] or tf.shape(u3)[2] != tf.shape(e3)[2]):
      u3 = tf.image.resize(u3, (tf.shape(e3)[1], tf.shape(e3)[2]))
    d3 = self.dec3(tf.concat([u3, e3], axis=-1), training=training)

    u2 = self.up2(d3)
    if (tf.shape(u2)[1] != tf.shape(e2)[1] or tf.shape(u2)[2] != tf.shape(e2)[2]):
      u2 = tf.image.resize(u2, (tf.shape(e2)[1], tf.shape(e2)[2]))
    d2 = self.dec2(tf.concat([u2, e2], axis=-1), training=training)

    u1 = self.up1(d2)
    if (tf.shape(u1)[1] != tf.shape(e1)[1] or tf.shape(u1)[2] != tf.shape(e1)[2]):
      u1 = tf.image.resize(u1, (tf.shape(e1)[1], tf.shape(e1)[2]))
    d1 = self.dec1(tf.concat([u1, e1], axis=-1), training=training)

    return self.finalConv(d1)


class CBAMUNet(tf.keras.Model):
  r'''
  U-Net variant applying CBAM attention to encoder skip features.

  Short summary:
    Uses the Convolutional Block Attention Module (CBAM) to refine encoder skip
    features via channel and spatial attention before merging them into the decoder.

  Parameters:
    inputChannels (int): Number of input channels. Default 3.
    numClasses (int): Number of output classes. Default 2.
    baseChannels (int): Base number of filters. Default 64.
    useConvTranspose2d (bool): Use Conv2DTranspose when True.

  Returns:
    tensorflow.Tensor: Logits tensor of shape [B, H, W, numClasses].

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.TFUNetHelper import CBAMUNet

    # U-Net variant applying CBAM attention to encoder skip features.
    instance = CBAMUNet(inputChannels=3)

    result = instance.call(x=np.zeros((4, 4)))
    print(result)

  '''

  def __init__(self, inputChannels=3, numClasses=2, baseChannels=64, useConvTranspose2d=True):
    r'''
    Initialize the instance.

    Parameters:
      inputChannels (Any, Optional): Value supplied by the caller. Default is 3.
      numClasses (Any, Optional): Value supplied by the caller. Default is 2.
      baseChannels (Any, Optional): Value supplied by the caller. Default is 64.
      useConvTranspose2d (Any, Optional): Value supplied by the caller. Default is True.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import CBAMUNet

      # Initialize the cbamu net instance.
      instance = CBAMUNet()
      print(instance)

    '''
    super(CBAMUNet, self).__init__()
    # Encoder.
    self.enc1 = DoubleConv(inputChannels, baseChannels)
    self.pool1 = tf.keras.layers.MaxPool2D(2)
    self.enc2 = DoubleConv(baseChannels, baseChannels * 2)
    self.pool2 = tf.keras.layers.MaxPool2D(2)
    self.enc3 = DoubleConv(baseChannels * 2, baseChannels * 4)
    self.pool3 = tf.keras.layers.MaxPool2D(2)
    self.enc4 = DoubleConv(baseChannels * 4, baseChannels * 8)
    self.pool4 = tf.keras.layers.MaxPool2D(2)
    self.center = DoubleConv(baseChannels * 8, baseChannels * 16)

    # Upsamplers.
    if (useConvTranspose2d):
      self.up4 = tf.keras.layers.Conv2DTranspose(baseChannels * 8, 2, strides=2)
      self.up3 = tf.keras.layers.Conv2DTranspose(baseChannels * 4, 2, strides=2)
      self.up2 = tf.keras.layers.Conv2DTranspose(baseChannels * 2, 2, strides=2)
      self.up1 = tf.keras.layers.Conv2DTranspose(baseChannels, 2, strides=2)
    else:
      self.up4 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 8, 1)])
      self.up3 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 4, 1)])
      self.up2 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 2, 1)])
      self.up1 = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels, 1)])

    # Decoder convs and CBAM modules per skip.
    self.dec4 = DoubleConv(baseChannels * 16, baseChannels * 8)
    self.dec3 = DoubleConv(baseChannels * 8, baseChannels * 4)
    self.dec2 = DoubleConv(baseChannels * 4, baseChannels * 2)
    self.dec1 = DoubleConv(baseChannels * 2, baseChannels)
    self.cbam4 = CBAM(baseChannels * 8)
    self.cbam3 = CBAM(baseChannels * 4)
    self.cbam2 = CBAM(baseChannels * 2)
    self.cbam1 = CBAM(baseChannels)
    self.finalConv = tf.keras.layers.Conv2D(numClasses, 1)

  def call(self, x, training=False):
    r'''
    Execute ``call``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.
      training (object): Required.

    Returns:
      the result of `finalConv(...)`.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.TFUNetHelper import CBAMUNet

      # Execute ``call``.
      instance = CBAMUNet(inputChannels=3)

      result = instance.call(x=np.zeros((4, 4)))
      print(result)

    '''

    e1 = self.enc1(x, training=training)
    p1 = self.pool1(e1)
    e2 = self.enc2(p1, training=training)
    p2 = self.pool2(e2)
    e3 = self.enc3(p2, training=training)
    p3 = self.pool3(e3)
    e4 = self.enc4(p3, training=training)
    p4 = self.pool4(e4)
    c = self.center(p4, training=training)

    u4 = self.up4(c)
    if (tf.shape(u4)[1] != tf.shape(e4)[1] or tf.shape(u4)[2] != tf.shape(e4)[2]):
      u4 = tf.image.resize(u4, (tf.shape(e4)[1], tf.shape(e4)[2]))
    e4_att = self.cbam4(e4)
    d4 = self.dec4(tf.concat([u4, e4_att], axis=-1), training=training)

    u3 = self.up3(d4)
    if (tf.shape(u3)[1] != tf.shape(e3)[1] or tf.shape(u3)[2] != tf.shape(e3)[2]):
      u3 = tf.image.resize(u3, (tf.shape(e3)[1], tf.shape(e3)[2]))
    e3_att = self.cbam3(e3)
    d3 = self.dec3(tf.concat([u3, e3_att], axis=-1), training=training)

    u2 = self.up2(d3)
    if (tf.shape(u2)[1] != tf.shape(e2)[1] or tf.shape(u2)[2] != tf.shape(e2)[2]):
      u2 = tf.image.resize(u2, (tf.shape(e2)[1], tf.shape(e2)[2]))
    e2_att = self.cbam2(e2)
    d2 = self.dec2(tf.concat([u2, e2_att], axis=-1), training=training)

    u1 = self.up1(d2)
    if (tf.shape(u1)[1] != tf.shape(e1)[1] or tf.shape(u1)[2] != tf.shape(e1)[2]):
      u1 = tf.image.resize(u1, (tf.shape(e1)[1], tf.shape(e1)[2]))
    e1_att = self.cbam1(e1)
    d1 = self.dec1(tf.concat([u1, e1_att], axis=-1), training=training)

    return self.finalConv(d1)


class EfficientUNet(tf.keras.Model):
  r'''
  Efficient wrapper around MobileUNet.

  Short summary:
    A thin wrapper that exposes the MobileUNet as an "efficient" option in the
    factory while keeping the same API.

  Returns:
    tensorflow.Tensor: Logits tensor of shape [B, H, W, numClasses].

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.TFUNetHelper import EfficientUNet

    # Efficient wrapper around MobileUNet.
    instance = EfficientUNet(inputChannels=3)

    result = instance.call(x=np.zeros((4, 4)))
    print(result)

  '''

  def __init__(self, inputChannels=3, numClasses=2, baseChannels=32, useConvTranspose2d=True):
    r'''
    Initialize the instance.

    Parameters:
      inputChannels (Any, Optional): Value supplied by the caller. Default is 3.
      numClasses (Any, Optional): Value supplied by the caller. Default is 2.
      baseChannels (Any, Optional): Value supplied by the caller. Default is 32.
      useConvTranspose2d (Any, Optional): Value supplied by the caller. Default is True.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import EfficientUNet

      # Initialize the efficient u net instance.
      instance = EfficientUNet()
      print(instance)

    '''
    super(EfficientUNet, self).__init__()
    self.model = MobileUNet(inputChannels=inputChannels, numClasses=numClasses, baseChannels=baseChannels,
                            useConvTranspose2d=useConvTranspose2d)

  def call(self, x, training=False):
    r'''
    Execute ``call``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.
      training (object): Required.

    Returns:
      the result of `model(...)`.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.TFUNetHelper import EfficientUNet

      # Execute ``call``.
      instance = EfficientUNet(inputChannels=3)

      result = instance.call(x=np.zeros((4, 4)))
      print(result)

    '''

    return self.model(x, training=training)


class BoundaryAwareUNet(tf.keras.Model):
  r'''
  Boundary-aware U-Net with explicit boundary detection branch.

  Short summary:
    A dual-branch architecture with a main segmentation decoder and a lighter
    boundary decoder producing an auxiliary boundary map. Useful for losses that
    combine segmentation and boundary supervision.

  Parameters:
    inputChannels (int): Number of input channels. Default 3.
    numClasses (int): Number of segmentation classes. Default 2.
    baseChannels (int): Base number of filters. Default 64.
    useConvTranspose2d (bool): Use Conv2DTranspose when True.
    boundaryWeight (float): Weighting factor for combining boundary predictions. Default 0.5.

  Returns:
    Tuple[tensorflow.Tensor, tensorflow.Tensor]: (segmentation_logits, boundary_map)

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.TFUNetHelper import BoundaryAwareUNet

    # Boundary-aware U-Net with explicit boundary detection branch.
    instance = BoundaryAwareUNet(inputChannels=3)

    result = instance.call(x=np.zeros((4, 4)))
    print(result)

  '''

  def __init__(self, inputChannels=3, numClasses=2, baseChannels=64, useConvTranspose2d=True, boundaryWeight=0.5):
    r'''
    Initialize the instance.

    Parameters:
      inputChannels (Any, Optional): Value supplied by the caller. Default is 3.
      numClasses (Any, Optional): Value supplied by the caller. Default is 2.
      baseChannels (Any, Optional): Value supplied by the caller. Default is 64.
      useConvTranspose2d (Any, Optional): Value supplied by the caller. Default is True.
      boundaryWeight (Any, Optional): Value supplied by the caller. Default is 0.5.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import BoundaryAwareUNet

      # Initialize the boundary aware u net instance.
      instance = BoundaryAwareUNet()
      print(instance)

    '''
    super(BoundaryAwareUNet, self).__init__()
    self.boundaryWeight = boundaryWeight
    # Build encoder and boundary encoder pathways.
    self.encoder = [DoubleConv(inputChannels if i == 0 else baseChannels * (2 ** i), baseChannels * (2 ** i)) for i in
                    range(4)]
    self.encoder = [tf.keras.models.clone_model(layer) if hasattr(layer, "call") else layer for layer in self.encoder]
    # Use explicit layers instead of ModuleList: create as attributes.
    self.enc1 = DoubleConv(inputChannels, baseChannels)
    self.enc2 = DoubleConv(baseChannels, baseChannels * 2)
    self.enc3 = DoubleConv(baseChannels * 2, baseChannels * 4)
    self.enc4 = DoubleConv(baseChannels * 4, baseChannels * 8)
    self.pool1 = tf.keras.layers.MaxPool2D(2)
    self.pool2 = tf.keras.layers.MaxPool2D(2)
    self.pool3 = tf.keras.layers.MaxPool2D(2)
    self.pool4 = tf.keras.layers.MaxPool2D(2)

    # Boundary encoder with reduced capacity.
    boundaryBase = max(16, baseChannels // 4)
    self.benc1 = DoubleConv(inputChannels, boundaryBase)
    self.benc2 = DoubleConv(boundaryBase, boundaryBase * 2)
    self.benc3 = DoubleConv(boundaryBase * 2, boundaryBase * 4)
    self.benc4 = DoubleConv(boundaryBase * 4, boundaryBase * 8)

    # Bottlenecks.
    self.center = DoubleConv(baseChannels * 8, baseChannels * 16)
    self.boundaryCenter = DoubleConv(boundaryBase * 8, boundaryBase * 8)

    # Upsamplers and decoder blocks for main and boundary paths.
    if (useConvTranspose2d):
      self.up1_main = tf.keras.layers.Conv2DTranspose(baseChannels * 16, baseChannels * 8, 2, strides=2)
    else:
      self.up1_main = tf.keras.Sequential(
        [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 8, 1)])
    self.dec1_main = DoubleConv(baseChannels * 16, baseChannels * 8)
    # For brevity create symmetric decoder levels using the same pattern.
    self.up2_main = tf.keras.layers.Conv2DTranspose(baseChannels * 8, baseChannels * 4, 2,
                                                    strides=2) if useConvTranspose2d else tf.keras.Sequential(
      [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 4, 1)])
    self.dec2_main = DoubleConv(baseChannels * 8, baseChannels * 4)
    self.up3_main = tf.keras.layers.Conv2DTranspose(baseChannels * 4, baseChannels * 2, 2,
                                                    strides=2) if useConvTranspose2d else tf.keras.Sequential(
      [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels * 2, 1)])
    self.dec3_main = DoubleConv(baseChannels * 4, baseChannels * 2)
    self.up4_main = tf.keras.layers.Conv2DTranspose(baseChannels * 2, baseChannels, 2,
                                                    strides=2) if useConvTranspose2d else tf.keras.Sequential(
      [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(baseChannels, 1)])
    self.dec4_main = DoubleConv(baseChannels * 2, baseChannels)

    # Boundary decoder path (simpler).
    self.bup1 = tf.keras.layers.Conv2DTranspose(boundaryBase * 8, boundaryBase * 4, 2,
                                                strides=2) if useConvTranspose2d else tf.keras.Sequential(
      [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(boundaryBase * 4, 1)])
    self.bdec1 = DoubleConv(boundaryBase * 8, boundaryBase * 4)
    self.bup2 = tf.keras.layers.Conv2DTranspose(boundaryBase * 4, boundaryBase * 2, 2,
                                                strides=2) if useConvTranspose2d else tf.keras.Sequential(
      [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(boundaryBase * 2, 1)])
    self.bdec2 = DoubleConv(boundaryBase * 4, boundaryBase * 2)
    self.bup3 = tf.keras.layers.Conv2DTranspose(boundaryBase * 2, boundaryBase, 2,
                                                strides=2) if useConvTranspose2d else tf.keras.Sequential(
      [tf.keras.layers.UpSampling2D(2, interpolation="bilinear"), tf.keras.layers.Conv2D(boundaryBase, 1)])
    self.bdec3 = DoubleConv(boundaryBase * 2, boundaryBase)

    self.boundaryHead = tf.keras.layers.Conv2D(1, 1)
    self.segmentationHead = tf.keras.layers.Conv2D(numClasses, 1)

  def call(self, x, training=False):
    r'''
    Execute ``call``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.
      training (object): Required.

    Returns:
      a sequence.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.TFUNetHelper import BoundaryAwareUNet

      # Execute ``call``.
      instance = BoundaryAwareUNet(inputChannels=3)

      result = instance.call(x=np.zeros((4, 4)))
      print(result)

    '''

    # Encode main path.
    e1 = self.enc1(x, training=training)
    b1 = self.benc1(x, training=training)
    p1 = self.pool1(e1)
    pb1 = self.pool1(b1)

    e2 = self.enc2(p1, training=training)
    b2 = self.benc2(pb1, training=training)
    p2 = self.pool2(e2)
    pb2 = self.pool2(b2)

    e3 = self.enc3(p2, training=training)
    b3 = self.benc3(pb2, training=training)
    p3 = self.pool3(e3)
    pb3 = self.pool3(b3)

    e4 = self.enc4(p3, training=training)
    b4 = self.benc4(pb3, training=training)
    p4 = self.pool4(e4)
    pb4 = self.pool4(b4)

    # Bottleneck.
    c = self.center(p4, training=training)
    bc = self.boundaryCenter(pb4, training=training)

    # Main decoder.
    u4 = self.up1_main(c)
    if (tf.shape(u4)[1] != tf.shape(e4)[1] or tf.shape(u4)[2] != tf.shape(e4)[2]):
      u4 = tf.image.resize(u4, (tf.shape(e4)[1], tf.shape(e4)[2]))
    xEnc = self.dec1_main(tf.concat([u4, e4], axis=-1), training=training)

    u3 = self.up2_main(xEnc)
    if (tf.shape(u3)[1] != tf.shape(e3)[1] or tf.shape(u3)[2] != tf.shape(e3)[2]):
      u3 = tf.image.resize(u3, (tf.shape(e3)[1], tf.shape(e3)[2]))
    xEnc = self.dec2_main(tf.concat([u3, e3], axis=-1), training=training)

    u2 = self.up3_main(xEnc)
    if (tf.shape(u2)[1] != tf.shape(e2)[1] or tf.shape(u2)[2] != tf.shape(e2)[2]):
      u2 = tf.image.resize(u2, (tf.shape(e2)[1], tf.shape(e2)[2]))
    xEnc = self.dec3_main(tf.concat([u2, e2], axis=-1), training=training)

    u1 = self.up4_main(xEnc)
    if (tf.shape(u1)[1] != tf.shape(e1)[1] or tf.shape(u1)[2] != tf.shape(e1)[2]):
      u1 = tf.image.resize(u1, (tf.shape(e1)[1], tf.shape(e1)[2]))
    xEnc = self.dec4_main(tf.concat([u1, e1], axis=-1), training=training)

    # Boundary decoder.
    bu = self.bup1(bc)
    if (tf.shape(bu)[1] != tf.shape(b4)[1] or tf.shape(bu)[2] != tf.shape(b4)[2]):
      bu = tf.image.resize(bu, (tf.shape(b4)[1], tf.shape(b4)[2]))
    bDec = self.bdec1(tf.concat([bu, b4], axis=-1), training=training)

    bu = self.bup2(bDec)
    if (tf.shape(bu)[1] != tf.shape(b3)[1] or tf.shape(bu)[2] != tf.shape(b3)[2]):
      bu = tf.image.resize(bu, (tf.shape(b3)[1], tf.shape(b3)[2]))
    bDec = self.bdec2(tf.concat([bu, b3], axis=-1), training=training)

    bu = self.bup3(bDec)
    if (tf.shape(bu)[1] != tf.shape(b2)[1] or tf.shape(bu)[2] != tf.shape(b2)[2]):
      bu = tf.image.resize(bu, (tf.shape(b2)[1], tf.shape(b2)[2]))
    bDec = self.bdec3(tf.concat([bu, b2], axis=-1), training=training)

    # Heads.
    boundaryMap = self.boundaryHead(bDec)
    segLogits = self.segmentationHead(xEnc)

    # Resize outputs to input spatial size if required.
    h = tf.shape(x)[1]
    w = tf.shape(x)[2]
    if (tf.shape(segLogits)[1] != h or tf.shape(segLogits)[2] != w):
      segLogits = tf.image.resize(segLogits, (h, w))
    if (tf.shape(boundaryMap)[1] != h or tf.shape(boundaryMap)[2] != w):
      boundaryMap = tf.image.resize(boundaryMap, (h, w))

    return segLogits, boundaryMap


class VNet(tf.keras.Model):
  r'''
  V-Net style residual encoder-decoder implemented as a lazily-built Model subclass.

  This class preserves the original functional builder behaviour but exposes it
  as a tf.keras.Model subclass so it matches the other model classes in this
  module. The internal functional model is constructed on first call using the
  same building logic as the previous functional `VNet` builder.

  Parameters:
    inputSize (tuple): Input size (H, W, C). Supports None for dynamic spatial dimensions. Default (256, 256, 1).
    kernelInitializer (str): Kernel initializer for convolutional layers. Default "he_normal".
    dropoutRatio (float): Dropout ratio for residual blocks. Default 0.0 (no dropout).
    dropoutType (str): Type of dropout to apply ("spatial" or "standard"). Default "spatial".
    activation (str): Activation function to use. Default "relu".
    applyBatchNorm (bool): Whether to apply batch normalization after convolutions. Default False.
    concatenateType (str): Method to merge skip connections ("concatenate" or "add"). Default "concatenate".
    noOfLevels (int): Number of encoder/decoder levels. Default 5.
    numClasses (int): Number of output classes for the final segmentation head. Default 1.

  Returns:
    tensorflow.Tensor: Logits tensor of shape [B, H, W, numClasses].

  Examples
  --------
  .. code-block:: python

    from HMB.TFUNetHelper import VNet

    # V-Net style residual encoder-decoder implemented as a lazily-built Model subclass.
    instance = VNet(inputSize=(256, 256, 1))

    instance.build(input_shape=None)

  '''

  def __init__(
    self,
    inputSize=(256, 256, 1),  # Input size (H,W,C) - supports None for dynamic spatial dims.
    kernelInitializer="he_normal",
    dropoutRatio=0.0,
    dropoutType="spatial",
    activation="relu",
    applyBatchNorm=False,
    concatenateType="concatenate",
    noOfLevels=5,
    numClasses: int = 1,
  ):
    r'''
    Initialize the instance.

    Parameters:
      inputSize (Any, Optional): Value supplied by the caller. Default is (256, 256, 1).
      kernelInitializer (Any, Optional): Value supplied by the caller. Default is 'he_normal'.
      dropoutRatio (Any, Optional): Value supplied by the caller. Default is 0.0.
      dropoutType (Any, Optional): Value supplied by the caller. Default is 'spatial'.
      activation (Any, Optional): Value supplied by the caller. Default is 'relu'.
      applyBatchNorm (Any, Optional): Value supplied by the caller. Default is False.
      concatenateType (Any, Optional): Value supplied by the caller. Default is 'concatenate'.
      noOfLevels (Any, Optional): Value supplied by the caller. Default is 5.
      numClasses (int, Optional): Value supplied by the caller. Default is 1.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import VNet

      # Initialize the v net instance.
      instance = VNet()
      print(instance)

    '''
    super(VNet, self).__init__()
    # Store configuration; the internal functional model will be created lazily.
    # on the first call so that construction does not require input tensors.
    self.inputSize = inputSize
    self.kernelInitializer = kernelInitializer
    self.dropoutRatio = dropoutRatio
    self.dropoutType = dropoutType
    self.activation = activation
    self.applyBatchNorm = applyBatchNorm
    self.concatenateType = concatenateType
    self.noOfLevels = noOfLevels
    self.numClasses = numClasses
    self._model = None

  def _build_internal_model(self):
    r'''
    Reuse the original functional builder's code to construct an inner Model.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import VNet

      # Reuse the original functional builder's code to construct an inner Model.
      instance = VNet()
      result = instance._build_internal_model()
      print(result)

    '''
    # Reuse the original functional builder's code to construct an inner Model.
    inputs = tf.keras.Input(shape=self.inputSize)

    # Small convolutional helper block used by the builder.
    def ConvBlock(x, filters, kernelSize=3):
      r'''
      Execute ``ConvBlock``.

      This helper performs one focused task used by the package's pipelines.

      Parameters:
        x (object): Required.
        filters (object): Required.
        kernelSize (object): Default is 3.

      Returns:
        the value of `x`.

      Examples
      --------
      .. code-block:: python

        import numpy as np
        from HMB.TFUNetHelper import ConvBlock

        # Execute ``ConvBlock``.
        result = ConvBlock(
        x=np.zeros((4, 4)),
        filters=None,
        )
        print(result)

      '''

      # Apply a Conv2D layer with specified filters and kernel size.
      x = tf.keras.layers.Conv2D(filters, kernelSize, padding="same", kernel_initializer=self.kernelInitializer)(x)
      # Optionally apply batch normalization.
      if (self.applyBatchNorm):
        x = tf.keras.layers.BatchNormalization()(x)
      # Optionally apply activation.
      if (self.activation):
        x = tf.keras.layers.Activation(self.activation)(x)
      # Return the processed tensor.
      return x

    # Residual block composed of two ConvBlock calls plus a projected shortcut.
    def ResidualBlock(x, filters, kernelSize=3, dropout=0.0):
      r'''
      Execute ``ResidualBlock``.

      This helper performs one focused task used by the package's pipelines.

      Parameters:
        x (object): Required.
        filters (object): Required.
        kernelSize (object): Default is 3.
        dropout (object): Default is 0.0.

      Returns:
        the value of `out`.

      Examples
      --------
      .. code-block:: python

        import numpy as np
        from HMB.TFUNetHelper import ResidualBlock

        # Execute ``ResidualBlock``.
        result = ResidualBlock(
        x=np.zeros((4, 4)),
        filters=None,
        )
        print(result)

      '''

      # Preserve the shortcut for residual addition.
      shortcut = x
      # First conv sub-block.
      out = ConvBlock(x, filters, kernelSize=kernelSize)
      # Second conv sub-block.
      out = ConvBlock(out, filters, kernelSize=kernelSize)
      # Project shortcut to requested width using 1x1 conv.
      shortcut = tf.keras.layers.Conv2D(filters, 1, padding="same")(shortcut)
      # Add the residual connection.
      out = tf.keras.layers.Add()([out, shortcut])
      # Optionally apply dropout.
      if (dropout and dropout > 0.0):
        out = tf.keras.layers.Dropout(dropout)(out)
      # Apply activation after the residual addition.
      out = tf.keras.layers.Activation(self.activation)(out)
      # Return the residual output.
      return out

    # Small helper layer that resizes a tensor to match the spatial size of a.
    # reference tensor. Wrapping tf.image.resize in a Keras Layer ensures the.
    # op can accept KerasTensors when building the functional model.
    class ResizeToMatch(tf.keras.layers.Layer):
      r'''
      ResizeToMatch: building block of the HMB Helpers Package. Subclass of tf.keras.layers.Layer.

      This class implements one self-contained component. Public methods: call.

      Examples
      --------
      .. code-block:: python

        import numpy as np
        from HMB.TFUNetHelper import ResizeToMatch

        # ResizeToMatch: building block of the HMB Helpers Package.
        instance = ResizeToMatch()

        result = instance.call(inputs=np.zeros((4, 4)))
        print(result)

      '''

      def __init__(self, **kwargs):
        r'''
        Initialize the instance.

        Parameters:
          **kwargs (Any): Additional values forwarded by the caller.

        Examples
        --------
        .. code-block:: python

          from HMB.TFUNetHelper import ResizeToMatch

          # Initialize the resize to match instance.
          instance = ResizeToMatch(**kwargs=None)
          print(instance)

        '''
        super(ResizeToMatch, self).__init__(**kwargs)

      def call(self, inputs):
        r'''
        Execute ``call``.

        This helper performs one focused task used by the package's pipelines.

        Parameters:
          inputs (object): Required.

        Returns:
          the result of `resize(...)`.

        Examples
        --------
        .. code-block:: python

          import numpy as np
          from HMB.TFUNetHelper import ResizeToMatch

          # Execute ``call``.
          instance = ResizeToMatch()

          result = instance.call(inputs=np.zeros((4, 4)))
          print(result)

        '''

        # inputs is a list or tuple (x, ref) where `x` is resized to match `ref`.
        x, ref = inputs
        return tf.image.resize(x, (tf.shape(ref)[1], tf.shape(ref)[2]))

    # Initial convolutional projection.
    x = ConvBlock(inputs, 16, kernelSize=5)
    stages = []
    channels = []
    filters = 16
    # Build encoder stages with residual blocks and pooling.
    for _ in range(self.noOfLevels):
      r = ResidualBlock(x, filters, kernelSize=5, dropout=self.dropoutRatio)
      stages.append(r)
      channels.append(filters)
      x = tf.keras.layers.MaxPool2D(pool_size=2)(r)
      filters = filters * 2

    # Center residual block.
    x = ResidualBlock(x, filters, kernelSize=3, dropout=self.dropoutRatio)

    # First upsample.
    filters = filters // 2
    x = tf.keras.layers.Conv2DTranspose(filters, 2, strides=2, padding="same")(x)
    if (self.applyBatchNorm):
      x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation(self.activation)(x)

    # Decoder.
    for skip, skipCh in zip(list(reversed(stages[:-1])), list(reversed(channels[:-1]))):
      # Resize decoder feature-map to match the current skip connection.
      x = ResizeToMatch()([x, skip])
      if (self.concatenateType == "concatenate"):
        x = tf.keras.layers.Concatenate(axis=-1)([x, skip])
      else:
        # Project decoder features to match skip channels for elementwise addition.
        x = tf.keras.layers.Conv2D(int(skipCh), 1, padding="same")(x)
        x = tf.keras.layers.Add()([x, skip])
      # Process merged features with a residual block.
      x = ResidualBlock(x, int(skipCh), kernelSize=3, dropout=self.dropoutRatio)
      upFilters = max(1, int(skipCh) // 2)
      x = tf.keras.layers.Conv2DTranspose(upFilters, 2, strides=2, padding="same")(x)
      if (self.applyBatchNorm):
        x = tf.keras.layers.BatchNormalization()(x)
      x = tf.keras.layers.Activation(self.activation)(x)

    # Last skip concat with the earliest encoder stage.
    lastSkip = stages[0]
    # Resize final decoder map to match the first encoder stage before merging.
    x = ResizeToMatch()([x, lastSkip])
    if (self.concatenateType == "concatenate"):
      x = tf.keras.layers.Concatenate(axis=-1)([x, lastSkip])
    else:
      # Project decoder features to match the earliest skip channels for elementwise addition.
      x = tf.keras.layers.Conv2D(int(channels[0]), 1, padding="same")(x)
      x = tf.keras.layers.Add()([x, lastSkip])
    # Final residual processing after the last merge.
    x = ResidualBlock(x, int(channels[0]), kernelSize=3, dropout=self.dropoutRatio)

    outputs = tf.keras.layers.Conv2D(self.numClasses, (1, 1), use_bias=True)(x)
    outputs = tf.keras.layers.Activation("sigmoid")(outputs)

    return tf.keras.Model(inputs=inputs, outputs=outputs)

  def build(self, input_shape):
    r'''
    Execute ``build``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      input_shape (object): Required.

    Returns:
      None. The procedure only produces side effects.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import VNet

      # Execute ``build``.
      instance = VNet(inputSize=(256, 256, 1))

      instance.build(input_shape=None)

    '''

    # Construct the internal functional model during the Keras build phase.
    # Creating sub-layers here ensures no new state is added after the layer.
    # is marked as built which would raise an error.
    if (self._model is None):
      self._model = self._build_internal_model()
    # Call parent build to mark this layer/model as built.
    super(VNet, self).build(input_shape)

  def call(self, x, training=False):
    r'''
    Execute ``call``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.
      training (object): Required.

    Returns:
      the result of `_model(...)`.

    Examples
    --------
    .. code-block:: python

      import numpy as np
      from HMB.TFUNetHelper import VNet

      # Execute ``call``.
      instance = VNet(inputSize=(256, 256, 1))

      result = instance.call(x=np.zeros((4, 4)))
      print(result)

    '''

    # Forward the input through the internal functional model.
    return self._model(x, training=training)


class SegNet(tf.keras.Model):
  r'''
  SegNet architecture for multi-class semantic segmentation (Class-based Implementation).
  Memory-efficient encoder-decoder network supporting VGG16, ResNet50,
  MobileNetV2, or Vanilla backbones. Uses Functional API internally for
  optimal graph construction and memory usage.

  Examples
  --------
  .. code-block:: python

    from HMB.TFUNetHelper import SegNet

    # SegNet architecture for multi-class semantic segmentation (Class-based Implementation).
    instance = SegNet(inputChannels=3)

    instance.BuildEncoderLayers()

  '''

  def __init__(
    self,
    inputChannels=3,
    numClasses=2,
    level=3,
    encoder="VGG16",
    inputSize=None,
    useBias=False
  ):
    r'''
    Initialize SegNet with specified configuration.

    Parameters:
      inputChannels (int): Number of input image channels. Default 3.
      numClasses (int): Number of output classes. Default 2.
      level (int): Decoder starting stage (1-4). Higher levels use deeper features.
      encoder (str): Backbone type: "VGG16", "ResNet50", "MobileNet", or "Vanilla".
      inputSize (tuple, Optional): Fixed input shape (H, W, C). None = dynamic.
      useBias (bool): Whether Conv layers use bias. Default False (BN compatible).

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import SegNet

      # Initialize SegNet with specified configuration.
      instance = SegNet(inputChannels=3)

    '''

    # Call parent constructor with a descriptive name.
    super(SegNet, self).__init__(name=f"SegNet_{encoder}_L{level}")

    # Validate the decoder starting level is within acceptable range.
    if (level not in [1, 2, 3, 4]):
      # Raise when level is out of allowed range.
      raise ValueError(f"level must be 1-4, got {level}")

    # Validate the requested encoder type is supported.
    if (encoder not in ["VGG16", "ResNet50", "MobileNet", "Vanilla"]):
      # Raise when encoder type is not recognized.
      raise ValueError(f"Unsupported encoder: {encoder}")

    # Validate the number of classes is at least two.
    if (numClasses < 2):
      # Raise when insufficient output classes are requested.
      raise ValueError(f"numClasses must be >= 2, got {numClasses}")

    # Store the decoder start level configuration.
    self.level = level

    # Store the encoder type string.
    self.encoderType = encoder

    # Store the number of output classes.
    self.numClasses = numClasses

    # Store the number of input channels.
    self.inputChannels = inputChannels

    # Store whether convolution layers should include a bias term.
    self.useBias = useBias

    # Handle input size specification to decide dynamic vs fixed shapes.
    if (inputSize is None):
      # Default to dynamic spatial dimensions while preserving channel count.
      self.inputSize = (None, None, inputChannels)
      # Mark that dynamic shapes are being used.
      self._is_fixed_shape = False
    else:
      # If only H,W provided, append channels to form (H,W,C).
      if (len(inputSize) == 2):
        # Convert 2-tuple inputSize to full 3-tuple including channels.
        self.inputSize = tuple(inputSize) + (inputChannels,)
      # If full shape provided use it directly.
      elif (len(inputSize) == 3):
        # Use provided full input size tuple as-is.
        self.inputSize = tuple(inputSize)
      else:
        # Reject invalid inputSize shapes.
        raise ValueError(f"inputSize must be (H, W) or (H, W, C), got {inputSize}")
      # Mark that a fixed shape functional model should be built.
      self._is_fixed_shape = True

    # === Build Model Components: encoder, decoder and head. ===
    # Initialize encoder layers based on selected backbone.
    self.BuildEncoderLayers()

    # Initialize decoder layers for the upsampling pathway.
    self.BuildDecoderLayers()

    # Initialize the final classification head.
    self.BuildOutputHead()

    # Prepare a functional model instance when a fixed input size is requested.
    self.functionalModel = None
    # If a fixed shape is requested, build a static functional model for efficiency.
    if (self._is_fixed_shape):
      self.BuildFunctionalModel()

  def BuildEncoderLayers(self):
    r'''
    Initialize encoder backbone layers based on selected type.

    Raises:
      ValueError: If an unsupported encoder type is specified.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import SegNet

      # Initialize encoder backbone layers based on selected type.
      instance = SegNet(inputChannels=3)

      instance.BuildEncoderLayers()

    '''

    # Route to the encoder initializer for the selected backbone.
    if (self.encoderType == "VGG16"):
      # Initialize VGG encoder layers.
      self.InitVggEncoder()
    elif (self.encoderType == "ResNet50"):
      # Initialize ResNet50 encoder placeholder for lazy building.
      self.InitResnet50Encoder()
    elif (self.encoderType == "MobileNet"):
      # Initialize MobileNetV2 encoder placeholder for lazy building.
      self.InitMobilenetEncoder()
    elif (self.encoderType == "Vanilla"):
      # Initialize lightweight vanilla encoder.
      self.InitVanillaEncoder()
    else:
      # Raise an error for unsupported encoder types.
      raise ValueError(f"Unsupported encoder type: {self.encoderType}")

  def InitVggEncoder(self):
    r'''
    VGG16-style encoder: 4 blocks returning feature levels at strides 2,4,8,16.
    Returns:
      See the description above for the returned value(s).

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import SegNet

      # VGG16-style encoder: 4 blocks returning feature levels at strides 2,4,8,16.
      instance = SegNet(inputChannels=3)

      result = instance.InitVggEncoder()
      print(result)

    '''

    # Local helper to create a VGG block returning convolutional layers and a pooling layer.
    def vggBlock(filters, blockNum):
      r'''
      Execute ``vggBlock``.

      This helper performs one focused task used by the package's pipelines.

      Parameters:
        filters (object): Required.
        blockNum (object): Required.

      Returns:
        the value of `layersList`.

      Examples
      --------
      .. code-block:: python

        from HMB.TFUNetHelper import vggBlock

        # Execute ``vggBlock``.
        result = vggBlock(
        filters=None,
        blockNum=None,
        )
        print(result)

      '''

      # Container for layers in this block.
      layersList = []
      # Decide number of convolutional repetitions in this block.
      reps = 2 if (blockNum <= 2) else 3
      # Append convolutional layers for the block.
      for i in range(reps):
        layersList.append(
          tf.keras.layers.Conv2D(
            filters, (3, 3), activation="relu", padding="same",
            use_bias=self.useBias, name=f"vgg_b{blockNum}_c{i + 1}"
          )
        )
      # Append pooling layer for the block.
      layersList.append(
        tf.keras.layers.MaxPooling2D((2, 2), strides=(2, 2), name=f"vgg_b{blockNum}_pool")
      )
      # Return the constructed block layers.
      return layersList

    # Initialize the container for VGG layers.
    self.vggLayers = []
    # Populate VGG block layers for each block configuration.
    for blockNum, filters in [(1, 64), (2, 128), (3, 256), (4, 512), (5, 512)]:
      # Extend the VGG layer list with the block's layers.
      self.vggLayers.extend(vggBlock(filters, blockNum))

  def InitResnet50Encoder(self):
    r'''
    ResNet50 encoder using keras.applications for memory efficiency.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import SegNet

      # ResNet50 encoder using keras.applications for memory efficiency.
      instance = SegNet(inputChannels=3)

      instance.InitResnet50Encoder()

    '''

    # We'll build this dynamically in RunResnetEncoder to avoid graph duplication.
    self.resnetBase = None

  def InitMobilenetEncoder(self):
    r'''
    MobileNetV2 encoder using keras.applications for memory efficiency.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import SegNet

      # MobileNetV2 encoder using keras.applications for memory efficiency.
      instance = SegNet(inputChannels=3)

      instance.InitMobilenetEncoder()

    '''

    # Placeholder for the lazily constructed MobileNet base model.
    self.mobilenetBase = None

  def InitVanillaEncoder(self):
    r'''
    Vanilla encoder with correct channel progression: in→64→128→256→512.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import SegNet

      # Vanilla encoder with correct channel progression: in→64→128→256→512.
      instance = SegNet(inputChannels=3)

      instance.InitVanillaEncoder()

    '''

    # Kernel, padding and pooling configuration for vanilla blocks.
    kernel, pad, pool = 3, 1, 2
    # Container for the vanilla encoder layers.
    self.vanillaLayers = []

    # Block 1: in_ch -> 64. Add ZeroPadding, Conv, BN, ReLU and Pool.
    self.vanillaLayers.extend([
      tf.keras.layers.ZeroPadding2D((pad, pad), name="van_pad1"),
      tf.keras.layers.Conv2D(64, (kernel, kernel), padding="valid", use_bias=self.useBias, name="van_conv1"),
      tf.keras.layers.BatchNormalization(name="van_bn1"),
      tf.keras.layers.Activation("relu", name="van_relu1"),
      tf.keras.layers.MaxPooling2D((pool, pool), name="van_pool1"),
    ])

    # Block 2: 64 -> 128. Add the corresponding layers.
    self.vanillaLayers.extend([
      tf.keras.layers.ZeroPadding2D((pad, pad), name="van_pad2"),
      tf.keras.layers.Conv2D(128, (kernel, kernel), padding="valid", use_bias=self.useBias, name="van_conv2"),
      tf.keras.layers.BatchNormalization(name="van_bn2"),
      tf.keras.layers.Activation("relu", name="van_relu2"),
      tf.keras.layers.MaxPooling2D((pool, pool), name="van_pool2"),
    ])

    # Block 3: 128 -> 256. Add the corresponding layers.
    self.vanillaLayers.extend([
      tf.keras.layers.ZeroPadding2D((pad, pad), name="van_pad3"),
      tf.keras.layers.Conv2D(256, (kernel, kernel), padding="valid", use_bias=self.useBias, name="van_conv3"),
      tf.keras.layers.BatchNormalization(name="van_bn3"),
      tf.keras.layers.Activation("relu", name="van_relu3"),
      tf.keras.layers.MaxPooling2D((pool, pool), name="van_pool3"),
    ])

    # Block 4: 256 -> 512. Add the corresponding layers.
    self.vanillaLayers.extend([
      tf.keras.layers.ZeroPadding2D((pad, pad), name="van_pad4"),
      tf.keras.layers.Conv2D(512, (kernel, kernel), padding="valid", use_bias=self.useBias, name="van_conv4"),
      tf.keras.layers.BatchNormalization(name="van_bn4"),
      tf.keras.layers.Activation("relu", name="van_relu4"),
      tf.keras.layers.MaxPooling2D((pool, pool), name="van_pool4"),
    ])

  def BuildDecoderLayers(self):
    r'''
    Build decoder layers with unique names to prevent duplication errors.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import SegNet

      # Build decoder layers with unique names to prevent duplication errors.
      instance = SegNet(inputChannels=3)

      instance.BuildDecoderLayers()

    '''

    # Decoder configuration tuples: (filters, do_upsample) for 5 stages.
    decoderStages = [(512, True), (512, True), (256, True), (128, True), (64, False)]

    # Container mapping for decoder layer components.
    self.decLayers = {}
    # Iterate over decoder stage configurations and create layers with unique names.
    for i, (filters, doUpsample) in enumerate(decoderStages):
      # Compose a suffix for unique layer naming.
      suffix = f"_d{i}"
      # Zero padding before the conv for this stage.
      self.decLayers[f"pad{suffix}"] = tf.keras.layers.ZeroPadding2D((1, 1), name=f"dec_pad{suffix}")
      # Convolution for this decoder stage.
      self.decLayers[f"conv{suffix}"] = tf.keras.layers.Conv2D(
        filters, (3, 3), padding="valid", use_bias=self.useBias, name=f"dec_conv{suffix}"
      )
      # Batch normalization for this decoder stage.
      self.decLayers[f"bn{suffix}"] = tf.keras.layers.BatchNormalization(name=f"dec_bn{suffix}")
      # ReLU activation for this decoder stage.
      self.decLayers[f"relu{suffix}"] = tf.keras.layers.Activation("relu", name=f"dec_relu{suffix}")
      # Optional upsampling operator when this stage is configured to upsample.
      if (doUpsample):
        # Add UpSampling layer when configured to upsample at this stage.
        self.decLayers[f"up{suffix}"] = tf.keras.layers.UpSampling2D(
          size=(2, 2), interpolation="bilinear", name=f"dec_up{suffix}"
        )

  def BuildOutputHead(self):
    r'''
    Build final classification head.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import SegNet

      # Build final classification head.
      instance = SegNet(inputChannels=3)

      instance.BuildOutputHead()

    '''

    # Configure output convolution and activation based on number of classes.
    if (self.numClasses > 2):
      # Multi-class classification head with softmax activation.
      self.outConv = tf.keras.layers.Conv2D(
        self.numClasses, (3, 3), padding="same", use_bias=self.useBias, name="outConv"
      )
      # Softmax activation for multi-class outputs.
      self.outAct = tf.keras.layers.Activation("softmax", name="outSoftmax")
    else:
      # Binary segmentation head with sigmoid activation.
      self.outConv = tf.keras.layers.Conv2D(
        1, (3, 3), padding="same", use_bias=self.useBias, name="outConv"
      )
      # Sigmoid activation for binary outputs.
      self.outAct = tf.keras.layers.Activation("sigmoid", name="outSigmoid")

  def RunVggEncoder(self, x, training=False):
    r'''
    Execute VGG encoder and return 4 feature levels.

    Parameters:
      x (tensorflow.Tensor): Input tensor of shape [B, H, W, C].
      training (bool): Whether the model is in training mode (affects BatchNorm). Default False.

    Returns:
      list of tensorflow.Tensor: List of encoder feature levels for decoder input.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.TFUNetHelper import SegNet

      # Execute VGG encoder and return 4 feature levels.
      instance = SegNet(inputChannels=3)

      result = instance.RunVggEncoder(x=torch.zeros(2, 4))
      print(result)

    '''

    # Container for collected feature maps at pooling milestones.
    levels = []
    # Counter to track encountered pooling layers.
    poolCount = 0
    # Execute each layer in the VGG sequence and collect the first four pooled outputs.
    for layer in self.vggLayers:
      # Apply layer and pass training flag to `BatchNormalization` layers.
      x = layer(x, training=training) if (isinstance(layer, tf.keras.layers.BatchNormalization)) else layer(x)
      # Check for pooling layer by name to capture feature milestones.
      if ("pool" in layer.name):
        # Increment pooling counter when a pooling layer is encountered.
        poolCount += 1
        # Collect the first four pooling outputs as encoder feature levels.
        if (poolCount <= 4):
          levels.append(x)
    # Return the collected encoder levels.
    return levels

  def RunVanillaEncoder(self, x, training=False):
    r'''
    Execute Vanilla encoder and return 4 feature levels.

    Parameters:
      x (tensorflow.Tensor): Input tensor of shape [B, H, W, C].
      training (bool): Whether the model is in training mode (affects BatchNorm). Default False.

    Returns:
      list of tensorflow.Tensor: List of encoder feature levels for decoder input.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.TFUNetHelper import SegNet

      # Execute Vanilla encoder and return 4 feature levels.
      instance = SegNet(inputChannels=3)

      result = instance.RunVanillaEncoder(x=torch.zeros(2, 4))
      print(result)

    '''

    # Container for vanilla encoder feature levels.
    levels = []
    # Execute each vanilla layer and collect outputs at pooling layers.
    for i, layer in enumerate(self.vanillaLayers):
      # Apply layer and handle `BatchNormalization` training flag.
      x = layer(x, training=training) if (isinstance(layer, tf.keras.layers.BatchNormalization)) else layer(x)
      # Capture outputs at pooling layers.
      if ("pool" in layer.name):
        levels.append(x)
    # Return the collected four levels.
    return levels

  def RunResnetEncoder(self, x, training=False):
    r'''
    Execute ResNet50 encoder and return 4 feature levels.

    Parameters:
      x (tensorflow.Tensor): Input tensor of shape [B, H, W, C].
      training (bool): Whether the model is in training mode (affects BatchNorm). Default False.

    Returns:
      list of tensorflow.Tensor: List of encoder feature levels for decoder input.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.TFUNetHelper import SegNet

      # Execute ResNet50 encoder and return 4 feature levels.
      instance = SegNet(inputChannels=3)

      result = instance.RunResnetEncoder(x=torch.zeros(2, 4))
      print(result)

    '''

    # Lazily build a ResNet50 base model on first call to avoid duplicated graphs.
    if (self.resnetBase is None):
      # Create a Keras Input that reuses the tensor `x` for the base model.
      baseInput = tf.keras.layers.Input(tensor=x)
      # Instantiate ResNet50 without weights to use as encoder backbone.
      baseModel = tf.keras.applications.ResNet50(
        include_top=False, weights=None, input_tensor=baseInput
      )
      try:
        # Preferred intermediate layer names for feature extraction.
        levelOutputs = [
          baseModel.get_layer("conv1_relu").output,
          baseModel.get_layer("conv2_block3_out").output,
          baseModel.get_layer("conv3_block4_out").output,
          baseModel.get_layer("conv4_block6_out").output,
        ]
      except ValueError:
        # Fallback for different Keras versions where layer names vary.
        levelOutputs = [
          baseModel.get_layer("pool1").output,
          baseModel.get_layer("conv2_block3_out").output,
          baseModel.get_layer("conv3_block4_out").output,
          baseModel.get_layer("conv4_block6_out").output,
        ]
      # Construct a model that outputs the selected intermediate feature maps.
      self.resnetBase = tf.keras.models.Model(inputs=baseInput, outputs=levelOutputs)

    # Execute the ResNet base to obtain encoder levels.
    return self.resnetBase(x, training=training)

  def RunMobilenetEncoder(self, x, training=False):
    r'''
    Execute MobileNetV2 encoder and return 4 feature levels.

    Parameters:
      x (tensorflow.Tensor): Input tensor of shape [B, H, W, C].
      training (bool): Whether the model is in training mode (affects BatchNorm). Default False.

    Returns:
      list of tensorflow.Tensor: List of encoder feature levels for decoder input.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.TFUNetHelper import SegNet

      # Execute MobileNetV2 encoder and return 4 feature levels.
      instance = SegNet(inputChannels=3)

      result = instance.RunMobilenetEncoder(x=torch.zeros(2, 4))
      print(result)

    '''

    # Lazily build MobileNetV2 base the first time this path is executed.
    if (self.mobilenetBase is None):
      # Create an Input that reuses the tensor `x` for the base model.
      baseInput = tf.keras.layers.Input(tensor=x)
      # Instantiate MobileNetV2 without weights as encoder backbone.
      baseModel = tf.keras.applications.MobileNetV2(
        include_top=False, weights=None, input_tensor=baseInput, alpha=1.0
      )
      # Candidate intermediate layer names for feature extraction.
      layerNames = [
        "block_1_expand_relu", "block_3_expand_relu",
        "block_6_expand_relu", "block_13_expand_relu"
      ]
      try:
        # Collect outputs from named layers when available.
        levelOutputs = [baseModel.get_layer(name).output for name in layerNames]
      except ValueError:
        # Fallback for alternative layer naming conventions.
        levelOutputs = []
        for layer in baseModel.layers:
          # Accumulate the first four layers containing 'expand_relu' in their name.
          if ("expand_relu" in layer.name and len(levelOutputs) < 4):
            levelOutputs.append(layer.output)
      # Construct a model that returns the chosen intermediate layers.
      self.mobilenetBase = tf.keras.models.Model(inputs=baseInput, outputs=levelOutputs)

    # Execute MobileNet base to obtain encoder levels.
    return self.mobilenetBase(x, training=training)

  def RunEncoder(self, x, training=False):
    r'''
    Route to appropriate encoder implementation.

    Parameters:
      x (tensorflow.Tensor): Input tensor of shape [B, H, W, C].
      training (bool): Whether the model is in training mode (affects BatchNorm). Default False.

    Returns:
      list of tensorflow.Tensor: List of encoder feature levels for decoder input.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.TFUNetHelper import SegNet

      # Route to appropriate encoder implementation.
      instance = SegNet(inputChannels=3)

      result = instance.RunEncoder(x=torch.zeros(2, 4))
      print(result)

    '''

    # Route to the appropriate encoder runtime method based on selected encoder.
    if (self.encoderType == "VGG16"):
      return self.RunVggEncoder(x, training)
    elif (self.encoderType == "Vanilla"):
      return self.RunVanillaEncoder(x, training)
    elif (self.encoderType == "ResNet50"):
      return self.RunResnetEncoder(x, training)
    elif (self.encoderType == "MobileNet"):
      return self.RunMobilenetEncoder(x, training)
    # Return empty list if encoder type is not recognized (should not happen).
    return []

  def RunDecoder(self, x, training=False):
    r'''
    Execute decoder pathway from selected level.

    Parameters:
      x (tensorflow.Tensor): Input tensor from encoder level.
      training (bool): Whether the model is in training mode (affects BatchNorm). Default False.

    Returns:
      tensorflow.Tensor: Output tensor after decoder processing.
    r

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.TFUNetHelper import SegNet

      # Execute decoder pathway from selected level.
      instance = SegNet(inputChannels=3)

      result = instance.RunDecoder(x=torch.zeros(2, 4))
      print(result)

    '''

    # Execute the decoder stages sequentially.
    for i in range(5):
      # Compose the stage suffix used in layer naming.
      suffix = f"_d{i}"
      # Apply padding for this decoder stage.
      x = self.decLayers[f"pad{suffix}"](x)
      # Apply convolution for this decoder stage.
      x = self.decLayers[f"conv{suffix}"](x)
      # Apply batch normalization and pass training flag.
      x = self.decLayers[f"bn{suffix}"](x, training=training)
      # Apply activation for this decoder stage.
      x = self.decLayers[f"relu{suffix}"](x)

      # Only upsample for the configured initial `level` stages.
      if (i < self.level and f"up{suffix}" in self.decLayers):
        # Perform upsampling when configured for this stage.
        x = self.decLayers[f"up{suffix}"](x)
    # Return the decoded feature map.
    return x

  def BuildFunctionalModel(self):
    r'''
    Build static functional model for fixed input shapes (optimization).

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import SegNet

      # Build static functional model for fixed input shapes (optimization).
      instance = SegNet(inputChannels=3)

      instance.BuildFunctionalModel()

    '''

    # Create a Keras Input for the configured fixed input size.
    inputs = tf.keras.layers.Input(shape=self.inputSize, name="segnet_input")
    # Run the encoder to obtain feature levels.
    levels = self.RunEncoder(inputs, training=False)
    # Select the level where the decoder starts (1-indexed -> 0-indexed conversion).
    x = levels[self.level - 1]
    # Run the decoder from the selected level.
    x = self.RunDecoder(x, training=False)
    # Apply output convolution to get logits.
    x = self.outConv(x)
    # Apply activation to produce probabilities or logits as configured.
    outputs = self.outAct(x)
    # Construct and store the internal functional Keras model for fixed-shape execution.
    self.functionalModel = tf.keras.models.Model(inputs=inputs, outputs=outputs, name=self.name)

  def call(self, x, training=False):
    r'''
    Forward pass: route to functional model if fixed shape, else dynamic.

    Parameters:
      x (tensorflow.Tensor): Input tensor of shape [B, H, W, C].
      training (bool): Whether the model is in training mode (affects BatchNorm and Dropout). Default False.

    Returns:
      tensorflow.Tensor: Output tensor of shape [B, H, W, numClasses] with probabilities or logits depending on configuration.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.TFUNetHelper import SegNet

      # Forward pass: route to functional model if fixed shape, else dynamic.
      instance = SegNet(inputChannels=3)

      result = instance.call(x=torch.zeros(2, 4))
      print(result)

    '''

    # If a fixed-shape functional model exists, route inputs there for execution.
    if (self._is_fixed_shape and self.functionalModel is not None):
      # Execute the prebuilt functional model for fixed shapes.
      return self.functionalModel(x, training=training)

    # Dynamic shape execution path: run encoder, decoder and output head directly.
    levels = self.RunEncoder(x, training=training)
    # Select decoder input level based on configuration.
    x = levels[self.level - 1]
    # Run the decoder on the selected encoder level.
    x = self.RunDecoder(x, training=training)
    # Apply the output convolution.
    x = self.outConv(x)
    # Return the activated output tensor.
    return self.outAct(x)

  def build(self, input_shape=None):
    r'''
    Explicitly build model weights (useful for dynamic shapes).

    Parameters:
      input_shape (tuple, Optional): Input shape to build the model. If None, a dynamic shape with known channels is used.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import SegNet

      # Explicitly build model weights (useful for dynamic shapes).
      instance = SegNet(inputChannels=3)

      instance.build(input_shape=(1, 2))

    '''

    # If no input shape was provided use a dynamic 4D shape with known channels.
    if (input_shape is None):
      input_shape = (None, None, None, self.inputChannels)
    # Call the base class build implementation.
    super().build(input_shape)
    # Trigger one forward pass with zeros to ensure weights are created.
    _ = self.call(tf.zeros((1,) + input_shape[1:]), training=False)

  def get_config(self):
    r'''
    Enable model serialization.

    Returns:
      dict: Configuration dictionary containing model parameters for reproduction.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import SegNet

      # Enable model serialization.
      instance = SegNet(inputChannels=3)

      result = instance.get_config()
      print(result)

    '''

    # Serialize configuration for model reproduction.
    config = {
      "inputChannels": self.inputChannels,
      "numClasses"   : self.numClasses,
      "level"        : self.level,
      "encoder"      : self.encoderType,
      "inputSize"    : self.inputSize if (self._is_fixed_shape) else None,
      "useBias"      : self.useBias,
    }
    # Retrieve base class configuration and merge with local config.
    baseConfig = super().get_config()
    return {**baseConfig, **config}

  @classmethod
  def from_config(cls, config):
    r'''
    Enable model deserialization.

    Parameters:
      cls: The class to instantiate (SegNet).
      config (dict): Configuration dictionary containing model parameters.

    Returns:
      SegNet: An instance of SegNet reconstructed from the provided configuration.

    Examples
    --------
    .. code-block:: python

      from HMB.TFUNetHelper import SegNet

      # Enable model deserialization.
      instance = SegNet(inputChannels=3)

      result = instance.from_config(config={"key": "value"})
      print(result)

    '''

    # Reconstruct an instance from the serialized configuration.
    return cls(**config)


def CreateUNet(
  inputChannels: int = 3, numClasses: int = 2, baseChannels: int = 64, depth: int = 4,
  upMode: str = "transpose", norm: str = "batch", dropout: float = 0.0, residual: bool = False,
  modelType: str = "dynamic"
):
  r'''
  Extended factory that supports the UNet family and related variants.

  Short summary:
    Returns an instantiated tf.keras.Model implementing the requested UNet variant
    selected by the case-insensitive `modelType` string. This factory exposes the
    common constructor arguments used by the various implementations and forwards
    them to the selected model. Models in this file follow TensorFlow's NHWC
    convention (batch, height, width, channels).

  Parameters:
    inputChannels (int): Number of input image channels. Default 3.
    numClasses (int): Number of output classes. Default 2.
    baseChannels (int): Base filter count used by most architectures. Default 64.
    depth (int): Depth / number of downsampling stages for dynamic variants. Default 4.
    upMode (str): "transpose" or "bilinear" upsampling selection. Default "transpose".
    norm (str): Normalization mode for configurable blocks: "batch" | "instance" | "none". Default "batch".
    dropout (float): Dropout probability passed to configurable blocks. Default 0.0.
    residual (bool): Whether to enable residual connections where supported. Default False.
    modelType (str): Case-insensitive model selection string (e.g. "dynamic", "UNet", "ASPPUNet").

  Returns:
    tensorflow.keras.Model: Instantiated model ready for training or inference. The returned model accepts NHWC inputs and produces logits in NHWC format (shape [B, H, W, C]).
  Notes:
    - If an unrecognized `modelType` is provided the function falls back to the dynamic U-Net.

  Examples
  --------
  .. code-block:: python

    from HMB.TFUNetHelper import CreateUNet

    # Extended factory that supports the UNet family and related variants.
    result = CreateUNet(inputChannels=3)
    print(result)

  '''

  mt = (modelType or "dynamic")
  mtLower = mt.lower()

  if (mtLower in ("original", "legacy")):
    return UNet(
      inputChannels=inputChannels, numClasses=numClasses, baseChannels=baseChannels,
      useConvTranspose2d=(upMode == "transpose")
    )

  if (mtLower == "multiresunet"):
    return MultiResUNet(
      inputChannels=inputChannels, numClasses=numClasses, baseChannels=baseChannels,
      useConvTranspose2d=(upMode == "transpose")
    )

  if (mtLower == "denseunet"):
    return DenseUNet(
      inputChannels=inputChannels, numClasses=numClasses, baseChannels=max(16, baseChannels // 2),
      useConvTranspose2d=(upMode == "transpose")
    )

  if (mtLower == "r2unet"):
    return R2UNet(
      inputChannels=inputChannels, numClasses=numClasses, baseChannels=baseChannels,
      useConvTranspose2d=(upMode == "transpose")
    )

  if (mtLower == "asppunet"):
    return ASPPUNet(
      inputChannels=inputChannels, numClasses=numClasses, baseChannels=baseChannels,
      useConvTranspose2d=(upMode == "transpose")
    )

  if (mtLower == "transunet"):
    return TransUNet(
      inputChannels=inputChannels, numClasses=numClasses, baseChannels=baseChannels,
      useConvTranspose2d=(upMode == "transpose")
    )

  if (mtLower == "cbamunet"):
    return CBAMUNet(
      inputChannels=inputChannels, numClasses=numClasses, baseChannels=baseChannels,
      useConvTranspose2d=(upMode == "transpose")
    )

  if (mtLower == "efficientunet"):
    return EfficientUNet(
      inputChannels=inputChannels, numClasses=numClasses, baseChannels=max(16, baseChannels // 2),
      useConvTranspose2d=(upMode == "transpose")
    )

  if (mtLower == "dynamic"):
    return DynamicUNet(
      inputChannels=inputChannels, numClasses=numClasses, baseChannels=baseChannels, depth=depth,
      upMode=upMode, norm=norm, dropout=dropout, residual=residual
    )

  if (mtLower == "residual"):
    return ResidualUNet(
      inputChannels=inputChannels, numClasses=numClasses, baseChannels=baseChannels,
      useConvTranspose2d=(upMode == "transpose")
    )

  if (mtLower == "attention"):
    return AttentionUNet(
      inputChannels=inputChannels, numClasses=numClasses, baseChannels=baseChannels,
      useConvTranspose2d=(upMode == "transpose")
    )

  if (mtLower == "mobile"):
    return MobileUNet(
      inputChannels=inputChannels, numClasses=numClasses,
      baseChannels=(baseChannels if baseChannels >= 32 else 32),
      useConvTranspose2d=(upMode == "transpose")
    )

  if (mtLower == "se"):
    return SEUNet(
      inputChannels=inputChannels, numClasses=numClasses, baseChannels=baseChannels,
      useConvTranspose2d=(upMode == "transpose")
    )

  if (mtLower == "residual_attention"):
    return ResidualAttentionUNet(
      inputChannels=inputChannels, numClasses=numClasses, baseChannels=baseChannels,
      useConvTranspose2d=(upMode == "transpose")
    )

  if (mtLower == "boundary_aware"):
    return BoundaryAwareUNet(
      inputChannels=inputChannels, numClasses=numClasses, baseChannels=baseChannels,
      useConvTranspose2d=(upMode == "transpose")
    )

  if (mtLower == "vnet"):
    # VNet is implemented as a functional builder that returns a tf.keras.Model using NHWC input ordering.
    return VNet(
      inputSize=(None, None, inputChannels),
      numClasses=numClasses,
      kernelInitializer="he_normal",
      dropoutRatio=dropout,
      dropoutType="spatial",
      activation="relu",
      applyBatchNorm=(norm == "batch"),
      concatenateType="concatenate",
      noOfLevels=(depth if depth >= 2 else 5),
    )

  if (mtLower == "segnet"):
    segLevel = max(1, min(depth, 4))
    return SegNet(
      inputChannels=inputChannels,
      numClasses=numClasses,
      level=segLevel,
      encoder="VGG16",
      inputSize=(None, None, inputChannels)
    )

  # Default fallback.
  return DynamicUNet(
    inputChannels=inputChannels, numClasses=numClasses, baseChannels=baseChannels, depth=depth,
    upMode=upMode, norm=norm, dropout=dropout, residual=residual
  )


def GetUNetModel(modelName: str, inputChannels: int, numClasses: int, baseChannels: int = 64):
  r'''
  Factory helper to instantiate a specific UNet variant by its CamelCase class name.

  Short summary:
    Convenience function that maps a model class name (exact CamelCase string)
    to the corresponding tf.keras.Model constructor in this module and returns
    an instantiated model. This is useful when model names are provided from
    configuration files or command-line arguments.

  Parameters:
    modelName (str): Exact CamelCase name of the desired model class (e.g. "UNet", "TransUNet").
    inputChannels (int): Number of input channels to construct the model with.
    numClasses (int): Number of output classes for the model.
    baseChannels (int): Base channel count used by many model constructors. Default `64`.
  Returns:
    Any: The computed result (type depends on the inputs).

  Raises:
    ValueError: If `modelName` is not recognized among the known UNet class names in this module.

  Examples
  --------
  .. code-block:: python

    from HMB.TFUNetHelper import GetUNetModel

    # Factory helper to instantiate a specific UNet variant by its CamelCase class name.
    result = GetUNetModel(
      modelName="resnet18",
      inputChannels=3,
      numClasses=2,
    )
    print(result)

  '''

  if (modelName == "ResidualAttentionUNet"):
    return ResidualAttentionUNet(inputChannels, numClasses, baseChannels)
  elif (modelName == "TransUNet"):
    return TransUNet(inputChannels, numClasses)
  elif (modelName == "UNet"):
    return UNet(inputChannels, numClasses, baseChannels)
  elif (modelName == "CBAMUNet"):
    return CBAMUNet(inputChannels, numClasses, baseChannels)
  elif (modelName == "EfficientUNet"):
    return EfficientUNet(inputChannels, numClasses, baseChannels)
  elif (modelName == "BoundaryAwareUNet"):
    return BoundaryAwareUNet(inputChannels, numClasses, baseChannels)
  elif (modelName == "DynamicUNet"):
    return DynamicUNet(inputChannels, numClasses, baseChannels)
  elif (modelName == "MultiResUNet"):
    return MultiResUNet(inputChannels, numClasses, baseChannels)
  elif (modelName == "DenseUNet"):
    return DenseUNet(inputChannels, numClasses, baseChannels)
  elif (modelName == "R2UNet"):
    return R2UNet(inputChannels, numClasses, baseChannels)
  elif (modelName == "ASPPUNet"):
    return ASPPUNet(inputChannels, numClasses, baseChannels)
  elif (modelName == "MobileUNet"):
    return MobileUNet(inputChannels, numClasses, baseChannels)
  elif (modelName == "SEUNet"):
    return SEUNet(inputChannels, numClasses, baseChannels)
  elif (modelName == "ResidualUNet"):
    return ResidualUNet(inputChannels, numClasses, baseChannels)
  elif (modelName == "AttentionUNet"):
    return AttentionUNet(inputChannels, numClasses, baseChannels)
  elif (modelName == "VNet"):
    # Build a VNet with dynamic spatial dimensions using inputChannels.
    return VNet(inputSize=(None, None, inputChannels), numClasses=numClasses)
  elif (modelName == "SegNet"):
    return SegNet(
      inputChannels=inputChannels,
      numClasses=numClasses,
      level=3,
      encoder="VGG16",
      inputSize=(None, None, inputChannels)
    )

  raise ValueError(f"Unknown model name: {modelName}")


if __name__ == "__main__":
  # Example to test all UNet variants.
  for unetType in AVAILABLE_UNETS[::-1]:
    for imgSize in [128]:  # , 224, 256, 512.
      print(f"Testing UNet variant: {unetType} with input size {imgSize}x{imgSize}")
      # Create model instance.
      model = CreateUNet(
        inputChannels=3,
        numClasses=5,
        baseChannels=64,
        depth=4,
        upMode="transpose",
        norm="batch",
        dropout=0.25,
        residual=True,
        modelType=unetType
      )
      # Create dummy input and test forward pass.
      dummyInput = tf.random.normal((2, imgSize, imgSize, 3))
      if (unetType == "BoundaryAwareUNet"):
        segLogits, boundaryMap = model(dummyInput, training=False)
        print(f"Output shapes for {unetType}: segmentation logits {segLogits.shape}, boundary map {boundaryMap.shape}")
      else:
        output = model(dummyInput, training=False)
        print(f"Output shape for {unetType}: {output.shape}")


def ListAvailableUNetModels():
  r'''
  Returns:
    Any: The computed result (type depends on the inputs).
  List the UNet variant names accepted by :func:`GetUNetModel`.
  Examples
  --------
  .. code-block:: python

    from HMB.PyTorchUNetModelsZoo import ListAvailableUNetModels
    ListAvailableUNetModels

  '''

  # Keep in sync with GetUNetModel's name dispatch.
  return sorted([
    "UNet", "TransUNet", "ResidualAttentionUNet", "CBAMUNet", "EfficientUNet",
  ])
