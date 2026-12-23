r'''
Helper module of the HMB Helpers Package covering py torch tabular models zoo.

'''

import torch
import torch.nn as nn
import torch.nn.functional as F

# PyTorchTabularModelsZoo: Models for Tabular Data Classification.
#
# This module provides a collection of neural network architectures specifically designed.
# for tabular data classification tasks, such as phishing detection, fraud analysis,
# and structured data prediction. All models accept 2D feature tensors and produce.
# classification logits with a consistent interface.
#
# TABULAR DATA COMPATIBILITY.
#
# All models in this zoo are designed for tabular data with the following contract:
#
# Input: torch.Tensor of shape (batch_size, inputSize).
# - Each row represents one sample (e.g., one URL, one transaction).
# - Each column represents one numeric feature (e.g., URL length, domain age).
# - Features should be preprocessed: normalized, encoded, and missing values handled.
#
# Output: torch.Tensor of shape (batch_size, numClasses).
# - Raw logits (unnormalized scores) for each class.
# - Apply torch.softmax(logits, dim=1) to obtain class probabilities.
# - Apply torch.argmax(logits, dim=1) to obtain predicted class indices.
#
# MODEL CATEGORIES.
#
# 1. NATIVE TABULAR MODELS (Recommended for most tasks).
# These architectures were explicitly designed for feature-vector inputs:
#
# - MLPModel: Baseline multi-layer perceptron with BatchNorm and Dropout.
# - TabTransformerModel: Embeds each feature as a token; applies Transformer attention.
# - FTTransformer: Prepends CLS token; classifies from CLS embedding after attention.
# - GANDALFModel: Per-feature gating networks for adaptive feature selection.
# - AutoIntModel: Multi-head self-attention for explicit feature crossing.
# - SAINTModel: Combines intra-sample and inter-sample attention for few-shot learning.
# - NeuralAdditiveModel: Interpretable architecture with independent feature subnetworks.
# - DeepCrossNetwork: Polynomial feature crossing via cross layers + deep MLP.
# - ResNetTabularModel: Residual blocks enable deeper tabular networks without vanishing gradients.
#
# 2. ADAPTED MODELS (Tabular via sequence/graph interpretation).
# These models were originally designed for other domains but work with tabular data:
#
# - TCNModel: Treats feature vector as 1D sequence; uses causal convolutions.
# Note: Feature ordering may affect performance; consider domain-informed ordering.
#
# - HybridCNNTransformerModel: CNN extracts local feature patterns; Transformer adds global context.
# Note: Assumes features have local spatial relationships (e.g., grouped by category).
#
# - GNNModel: Message passing over graph-structured tabular data.
# Note: Requires adjacency matrix (adj) or edge index (edgeIndex) to define relationships.
# For pure tabular data without inherent graph structure:
# - Option A: Pass adj=None to degrade to MLP behavior.
# - Option B: Construct feature-graph using correlation matrix: corr = np.corrcoef(X.T).
# - Option C: Construct sample-graph using k-NN in feature space.
#
# 3. UTILITY MODELS (Specialized tabular workflows).
# These support advanced tabular learning paradigms:
#
# - VAEAnomalyDetector: Unsupervised anomaly detection via reconstruction error.
# Output: (reconstruction, mu, logvar) tuple; use reconstruction_error for scoring.
#
# - VAEClassifier: Hybrid VAE + classifier; learns robust features then classifies.
# Output: (batch_size, numClasses) logits for supervised training.
#
# - ContrastiveEncoder: Self-supervised pretraining via SimCLR-style contrastive loss.
# Output: (normalized_embedding, normalized_projection) tuple for contrastive objectives.
#
# - ContrastiveClassifier: Two-stage workflow: pretrain encoder, then attach classification head.
# Output: (batch_size, numClasses) logits for fine-tuning.
#
# USAGE EXAMPLES FOR PHISHING DETECTION.
#
# # Basic classification workflow:
# import torch.
# import torch.nn.functional as F.
#
# # Load your tabular features (e.g., from CIC-Trap4Phish-2025 dataset).
# # X: numpy array or pandas DataFrame of shape (num_samples, 100).
# # y: numpy array of shape (num_samples,) with class labels {0, 1}
#
# # Convert to PyTorch tensors.
# x = torch.tensor(X, dtype=torch.float32) # Shape: (num_samples, 100).
# y = torch.tensor(y, dtype=torch.long) # Shape: (num_samples,).
#
# # Instantiate a model via factory.
# model = GetModel("TabTransformerModel", inputSize=100, numClasses=2).
#
# # Forward pass: get logits.
# logits = model(x) # Shape: (num_samples, 2).
#
# # Convert to probabilities and predictions.
# probs = F.softmax(logits, dim=1).
# predictions = torch.argmax(probs, dim=1).
#
# # Compute loss for training.
# loss = F.cross_entropy(logits, y).
#
# # For GNN models, provide adjacency matrix (optional for tabular fallback).
# # Example: correlation-based feature graph.
# import numpy as np.
# corr = np.corrcoef(X.T) # Feature correlation matrix.
# adj = torch.tensor(np.abs(corr) > 0.3, dtype=torch.float32) # Thresholded adjacency.
# logits = model(x, adj=adj) # GNN forward pass with graph structure.
#
# TRAINING RECOMMENDATIONS.
#
# 1. Data Preprocessing:
# - Normalize numeric features to zero mean, unit variance.
# - Encode categorical features via one-hot or learned embeddings.
# - Handle missing values via imputation or masking.
#
# 2. Optimization:
# - Use AdamW optimizer with weight decay (1e-4 to 1e-2).
# - Apply learning rate scheduling (e.g., cosine annealing).
# - Enable mixed precision training via enableMixedPrecision for GPU acceleration.
#
# 3. Regularization:
# - Apply dropout (0.1 to 0.3) in all models except lightweight baselines.
# - Use early stopping on validation loss to prevent overfitting.
# - Consider label smoothing for noisy phishing datasets.
#
# 4. Evaluation:
# - Report accuracy, precision, recall, F1, and AUC-ROC for binary classification.
# - Use stratified k-fold cross-validation for robust performance estimation.
# - Monitor calibration error if probability thresholds matter for deployment.
#
# EXTENDING THE MODEL ZOO.
#
# To add a new tabular model:
#
# 1. Create a class inheriting from nn.Module.
# 2. Implement __init__ with inputSize, numClasses parameters and validation.
# 3. Implement forward(self, x: torch.Tensor) -> torch.Tensor with shape documentation.
# 4. Add a route to GetModel factory: if (name == "NewModel"): return NewModel(...).
# 5. Add test configuration to __main__ validation suite.
#
# class NewTabularModel(nn.Module):
# r'''
# Brief description of the new architecture.
#
# Parameters:
# inputSize (int): Number of input features.
# numClasses (int): Number of output classes.
# customParam (type): Description of custom hyperparameter.
# '''
#
# def __init__(self, inputSize: int, numClasses: int, customParam: float = 0.1):
# if (inputSize <= 0):
# raise ValueError(f"inputSize must be positive, got {inputSize}").
# super(NewTabularModel, self).__init__
# # ... model definition ...
#
# def forward(self, x: torch.Tensor) -> torch.Tensor:
# # Expects x: Tensor of shape (batch_size, inputSize).
# # Returns logits: Tensor of shape (batch_size, numClasses).
# # ... forward implementation ...
# return logits.
#
# # Then add to GetModel:
# if (name == "NewTabular"):
# return NewTabularModel(inputSize, numClasses).

AVAILABLE_MODELS = [
  "MLPModel",  # Baseline multi-layer perceptron with BatchNorm and Dropout.
  "TCNModel",  # Treats feature vector as 1D sequence; uses causal convolutions.
  "TabTransformerModel",  # Embeds each feature as a token; applies Transformer attention.
  "FTTransformerModel",  # Prepends CLS token; classifies from CLS embedding after attention.
  "GANDALFModel",  # Per-feature gating networks for adaptive feature selection.
  "HybridCNNTransformerModel",  # CNN extracts local feature patterns; Transformer adds global context.
  "VAEAnomalyDetector",  # Unsupervised anomaly detection via reconstruction error.
  "VAEClassifier",  # Hybrid VAE + classifier; learns robust features then classifies.
  "ContrastiveEncoder",  # Self-supervised pretraining via SimCLR-style contrastive loss.
  "ContrastiveClassifier",  # Two-stage workflow: pretrain encoder, then attach classification head.
  "GNNModel",  # Graph Neural Network for tabular data with graph structure.
]


class MLPModel(nn.Module):
  r'''
  Multi-layer perceptron for tabular classification.

  Builds a stack of Linear -> BatchNorm -> ReLU -> Dropout blocks followed by
  a final linear classification layer.

  Parameters:
    inputSize (int): Number of input features.
    numClasses (int): Number of output classes.
    hiddenSizes (list[int] or None): Hidden layer sizes. If None defaults are used.
    dropout (float): Dropout probability applied after activations.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.PyTorchTabularModelsZoo import MLPModel

    # Multi-layer perceptron for tabular classification.
    instance = MLPModel(
      inputSize=256,
      numClasses=2,
    )

    result = instance(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(self, inputSize: int, numClasses: int, hiddenSizes=None, dropout: float = 0.2):
    r'''
    Initialize the instance.

    Parameters:
      inputSize (int): Value supplied by the caller.
      numClasses (int): Value supplied by the caller.
      hiddenSizes (Any, Optional): Value supplied by the caller. Default is None.
      dropout (float, Optional): Value supplied by the caller. Default is 0.2.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import MLPModel

      # Initialize the mlp model instance.
      instance = MLPModel(inputSize=1, numClasses=1)
      print(instance)

    '''
    # Validate input parameters to prevent silent failures.
    if (inputSize <= 0):
      raise ValueError(f"inputSize must be positive, got {inputSize}")
    if (numClasses < 1):
      raise ValueError(f"numClasses must be at least 1, got {numClasses}")
    if (not (0.0 <= dropout < 1.0)):
      raise ValueError(f"dropout must be in [0, 1), got {dropout}")
    # Call the superclass constructor.
    super(MLPModel, self).__init__()
    # Set default hidden sizes when None.
    if (hiddenSizes is None):
      # Default hidden sizes list.
      hiddenSizes = [256, 128]
    # Build a list of layers for the sequential model.
    layers = []
    # Track the current size starting from input size.
    currSize = inputSize
    # Iterate over hidden sizes to create Linear -> ReLU -> Dropout blocks.
    for h in hiddenSizes:
      # Add a linear layer.
      layers.append(nn.Linear(currSize, h))
      # Add batch normalization.
      layers.append(nn.BatchNorm1d(h))
      # Add activation.
      layers.append(nn.ReLU())
      # Add dropout.
      layers.append(nn.Dropout(dropout))
      # Update current size.
      currSize = h
    # Add final classification layer mapping to number of classes.
    layers.append(nn.Linear(currSize, numClasses))
    # Create the sequential model from the layers.
    self.net = nn.Sequential(*layers)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    r'''
    Execute ``forward``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.

    Returns:
      the result of `net(...)`.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchTabularModelsZoo import MLPModel

      # Execute ``forward``.
      instance = MLPModel(
      inputSize=256,
      numClasses=2,
      )

      result = instance(x=torch.zeros(2, 4))
      print(result)

    '''

    # Ensure input is float tensor.
    x = x.float()
    # Pass input through the sequential network and return logits.
    return self.net(x)


class TCNModel(nn.Module):
  r'''
  Temporal convolutional network style model for tabular data treated as a
  1D sequence of features.

  Parameters:
    inputSize (int): Number of input features.
    numClasses (int): Number of output classes.
    channels (list[int] or None): Channel sizes for convolutional blocks.
    kernelSize (int): Kernel size for Conv1d layers.
    dropout (float): Dropout probability.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.PyTorchTabularModelsZoo import TCNModel

    # Temporal convolutional network style model for tabular data treated as a 1D sequence of features...
    instance = TCNModel(
      inputSize=256,
      numClasses=2,
    )

    result = instance(x=torch.zeros(2, 4))
    print(result)

  '''

  # Initialize the TCN with input size and number of classes.
  def __init__(self, inputSize: int, numClasses: int, channels=None, kernelSize: int = 3, dropout: float = 0.2):
    r'''
    Initialize the instance.

    Parameters:
      inputSize (int): Value supplied by the caller.
      numClasses (int): Value supplied by the caller.
      channels (Any, Optional): Value supplied by the caller. Default is None.
      kernelSize (int, Optional): Value supplied by the caller. Default is 3.
      dropout (float, Optional): Value supplied by the caller. Default is 0.2.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import TCNModel

      # Initialize the tcn model instance.
      instance = TCNModel(inputSize=1, numClasses=1)
      print(instance)

    '''
    # Call superclass constructor.
    super(TCNModel, self).__init__()
    # Set default channels when None.
    if (channels is None):
      # Default channels for convolutional blocks.
      channels = [64, 128]
    # Define a list to hold convolutional blocks.
    layers = []
    # Start with a projection from input features to channels[0].
    layers.append(nn.Conv1d(in_channels=1, out_channels=channels[0], kernel_size=1))
    # Add activation.
    layers.append(nn.ReLU())
    # Add subsequent conv blocks.
    inCh = channels[0]
    for ch in channels[1:]:
      # Add a convolutional layer with padding to preserve length.
      layers.append(
        nn.Conv1d(in_channels=inCh, out_channels=ch, kernel_size=kernelSize, padding=kernelSize // 2)
      )
      # Add batch normalization.
      layers.append(nn.BatchNorm1d(ch))
      # Add activation.
      layers.append(nn.ReLU())
      # Add dropout.
      layers.append(nn.Dropout(dropout))
      # Update input channels for next block.
      inCh = ch
    # Global pooling and final linear layer.
    self.conv = nn.Sequential(*layers)
    # Compute final linear after pooling.
    self.fc = nn.Linear(inCh, numClasses)

  # Define the forward pass for TCNModel.
  def forward(self, x: torch.Tensor) -> torch.Tensor:
    r'''
    Execute ``forward``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.

    Returns:
      the result of `fc(...)`.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchTabularModelsZoo import TCNModel

      # Execute ``forward``.
      instance = TCNModel(
      inputSize=256,
      numClasses=2,
      )

      result = instance(x=torch.zeros(2, 4))
      print(result)

    '''

    # Expects x: Tensor of shape (batch_size, inputSize).
    # Returns logits: Tensor of shape (batch_size, numClasses).
    # Convert to (batch, 1, features) for Conv1d input.
    x = x.float().unsqueeze(1)
    # Pass through conv blocks.
    h = self.conv(x)
    # Global average pool over the sequence dimension.
    h = h.mean(dim=2)
    # Linear projection to num classes.
    return self.fc(h)


class TabTransformerModel(nn.Module):
  r'''
  Transformer-based model that embeds each numeric feature as a token and
  applies a Transformer encoder across features for classification.

  Parameters:
    inputSize (int): Number of input features.
    numClasses (int): Number of output classes.
    embedDim (int): Embedding dimension for each feature token.
    numHeads (int): Number of attention heads.
    numLayers (int): Number of Transformer encoder layers.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.PyTorchTabularModelsZoo import TabTransformerModel

    # Transformer-based model that embeds each numeric feature as a token and applies a Transformer en...
    instance = TabTransformerModel(
      inputSize=256,
      numClasses=2,
    )

    result = instance(x=torch.zeros(2, 4))
    print(result)

  '''

  # Initialize the TabTransformer with input size and number of classes.
  # Each input feature is embedded separately and treated as a token.
  def __init__(self, inputSize: int, numClasses: int, embedDim: int = 64, numHeads: int = 4, numLayers: int = 2):
    r'''
    Initialize the instance.

    Parameters:
      inputSize (int): Value supplied by the caller.
      numClasses (int): Value supplied by the caller.
      embedDim (int, Optional): Value supplied by the caller. Default is 64.
      numHeads (int, Optional): Value supplied by the caller. Default is 4.
      numLayers (int, Optional): Value supplied by the caller. Default is 2.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import TabTransformerModel

      # Initialize the tab transformer model instance.
      instance = TabTransformerModel(inputSize=1, numClasses=1)
      print(instance)

    '''
    # Call superclass constructor.
    super(TabTransformerModel, self).__init__()
    # Embed each feature dimension independently into embedDim space.
    self.featureEmbed = nn.Linear(1, embedDim)
    # Learnable positional encoding per feature position.
    self.posEmbed = nn.Parameter(torch.randn(1, inputSize, embedDim) * 0.02)
    # Transformer encoder layers with batch_first for convenience.
    encoderLayer = nn.TransformerEncoderLayer(d_model=embedDim, nhead=numHeads, batch_first=True, dropout=0.1)
    # Create transformer encoder stack.
    self.transformer = nn.TransformerEncoder(encoderLayer, num_layers=numLayers)
    # Classification head with layer normalization for stability.
    self.classifier = nn.Sequential(nn.LayerNorm(embedDim), nn.Linear(embedDim, numClasses))

  # Define the forward pass for the TabTransformerModel.
  # Expects x: Tensor of shape (batch_size, inputSize).
  # Returns logits: Tensor of shape (batch_size, numClasses).
  def forward(self, x: torch.Tensor) -> torch.Tensor:
    r'''
    Execute ``forward``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.

    Returns:
      the result of `classifier(...)`.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchTabularModelsZoo import TabTransformerModel

      # Execute ``forward``.
      instance = TabTransformerModel(
      inputSize=256,
      numClasses=2,
      )

      result = instance(x=torch.zeros(2, 4))
      print(result)

    '''

    # Ensure input is float tensor.
    x = x.float()
    # Reshape to (batch, inputSize, 1) to embed each feature separately.
    x = x.unsqueeze(-1)
    # Embed each feature: Linear(1, embedDim) outputs (batch, inputSize, embedDim) directly.
    h = self.featureEmbed(x)
    # Add learnable positional encoding per feature position.
    h = h + self.posEmbed
    # Apply transformer encoder over feature sequence.
    h = self.transformer(h)
    # Global average pool over feature positions.
    h = h.mean(dim=1)
    # Return classification logits.
    return self.classifier(h)


class FTTransformerModel(nn.Module):
  r'''
  Lightweight FT-Transformer style model embedding each feature as a token.

  A CLS token is prepended and the classification is performed from the CLS
  token embedding after Transformer encoding.

  Parameters:
    inputSize (int): Number of input features.
    numClasses (int): Number of output classes.
    embedDim (int): Token embedding dimensionality.
    numHeads (int): Number of attention heads.
    numLayers (int): Number of Transformer layers.
    dropout (float): Dropout probability inside Transformer layers.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.PyTorchTabularModelsZoo import FTTransformerModel

    # Lightweight FT-Transformer style model embedding each feature as a token.
    instance = FTTransformerModel(
      inputSize=256,
      numClasses=2,
    )

    result = instance(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(
    self, inputSize: int, numClasses: int, embedDim: int = 64,
    numHeads: int = 4, numLayers: int = 2, dropout: float = 0.1
  ):
    r'''
    Initialize the instance.

    Parameters:
      inputSize (int): Value supplied by the caller.
      numClasses (int): Value supplied by the caller.
      embedDim (int, Optional): Value supplied by the caller. Default is 64.
      numHeads (int, Optional): Value supplied by the caller. Default is 4.
      numLayers (int, Optional): Value supplied by the caller. Default is 2.
      dropout (float, Optional): Value supplied by the caller. Default is 0.1.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import FTTransformerModel

      # Initialize the ft transformer model instance.
      instance = FTTransformerModel(inputSize=1, numClasses=1)
      print(instance)

    '''
    super(FTTransformerModel, self).__init__()
    # Per-feature projection to token embeddings (treat each scalar as a token).
    self.feature_embed = nn.Linear(1, embedDim)
    # Learnable CLS token for pooling.
    self.cls_token = nn.Parameter(torch.zeros(1, 1, embedDim))
    # Positional embedding for tokens (CLS + features).
    self.pos = nn.Parameter(torch.randn(1, inputSize + 1, embedDim) * 0.02)
    # Small Transformer encoder.
    encoderLayer = nn.TransformerEncoderLayer(
      d_model=embedDim, nhead=numHeads, batch_first=True, dropout=dropout
    )
    self.transformer = nn.TransformerEncoder(encoderLayer, num_layers=numLayers)
    # Classification head from CLS token.
    self.classifier = nn.Sequential(nn.LayerNorm(embedDim), nn.Linear(embedDim, numClasses))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    r'''
    Execute ``forward``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.

    Returns:
      the result of `classifier(...)`.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchTabularModelsZoo import FTTransformerModel

      # Execute ``forward``.
      instance = FTTransformerModel(
      inputSize=256,
      numClasses=2,
      )

      result = instance(x=torch.zeros(2, 4))
      print(result)

    '''

    # X: (batch, features).
    x = x.float()
    # Embed each feature independently: (batch, features, 1) -> (batch, features, embedDim).
    x = x.unsqueeze(-1)
    h = self.feature_embed(x)
    # Prepend cls token.
    cls = self.cls_token.expand(h.size(0), -1, -1)
    h = torch.cat([cls, h], dim=1)
    # Add positional embedding with shape validation.
    if (h.shape[1] != self.pos.shape[1]):
      raise ValueError(f"Token count {h.shape[1]} must match positional embedding size {self.pos.shape[1]}")
    h = h + self.pos
    h = self.transformer(h)
    clsH = h[:, 0, :]
    return self.classifier(clsH)


class GANDALFModel(nn.Module):
  r'''
  GANDALF-inspired gated feature learning model.

  The model applies a per-feature gating network followed by a shared encoder
  and a classification head.

  Parameters:
    inputSize (int): Number of input features.
    numClasses (int): Number of output classes.
    hidden (int): Hidden size of the shared encoder.
    gate_hidden (int): Hidden size of the gate network.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.PyTorchTabularModelsZoo import GANDALFModel

    # GANDALF-inspired gated feature learning model.
    instance = GANDALFModel(
      inputSize=256,
      numClasses=2,
    )

    result = instance(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(self, inputSize: int, numClasses: int, hidden: int = 128, gate_hidden: int = 64):
    r'''
    Initialize the instance.

    Parameters:
      inputSize (int): Value supplied by the caller.
      numClasses (int): Value supplied by the caller.
      hidden (int, Optional): Value supplied by the caller. Default is 128.
      gate_hidden (int, Optional): Value supplied by the caller. Default is 64.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import GANDALFModel

      # Initialize the gandalf model instance.
      instance = GANDALFModel(inputSize=1, numClasses=1)
      print(instance)

    '''
    super(GANDALFModel, self).__init__()
    # Per-feature gating network (applied to each scalar feature).
    self.gate = nn.Sequential(nn.Linear(1, gate_hidden), nn.ReLU(), nn.Linear(gate_hidden, 1), nn.Sigmoid())
    # Shared feature encoder after gating.
    self.encoder = nn.Sequential(nn.Linear(inputSize, hidden), nn.ReLU(), nn.Dropout(0.1))
    # Classifier head.
    self.classifier = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, numClasses))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    r'''
    Execute ``forward``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.

    Returns:
      the result of `classifier(...)`.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchTabularModelsZoo import GANDALFModel

      # Execute ``forward``.
      instance = GANDALFModel(
      inputSize=256,
      numClasses=2,
      )

      result = instance(x=torch.zeros(2, 4))
      print(result)

    '''

    # X: (batch, features).
    x = x.float()
    # Compute gates per feature using vectorized operation.
    # Reshape to (batch * features, 1) for batched gate computation.
    batchSize, numFeatures = x.shape
    xFlat = x.reshape(-1, 1)
    gatesFlat = self.gate(xFlat)
    gates = gatesFlat.reshape(batchSize, numFeatures)
    # Apply gating and encode.
    xg = x * gates
    h = self.encoder(xg)
    return self.classifier(h)


class HybridCNNTransformerModel(nn.Module):
  r'''
  Hybrid CNN + Transformer model for tabular inputs treated as feature
  sequences.

  The convolutional front-end extracts local feature patterns and the
  Transformer provides global context before classification.

  Parameters:
    inputSize (int): Number of input features.
    numClasses (int): Number of output classes.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.PyTorchTabularModelsZoo import HybridCNNTransformerModel

    # Hybrid CNN + Transformer model for tabular inputs treated as feature sequences.
    instance = HybridCNNTransformerModel(
      inputSize=256,
      numClasses=2,
    )

    result = instance(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(
    self, inputSize: int, numClasses: int, cnnChannels=None,
    kernelSize=3, embedDim=128, numHeads=4,
    numLayers=2, dropout=0.2
  ):
    r'''
    Initialize the instance.

    Parameters:
      inputSize (int): Value supplied by the caller.
      numClasses (int): Value supplied by the caller.
      cnnChannels (Any, Optional): Value supplied by the caller. Default is None.
      kernelSize (Any, Optional): Value supplied by the caller. Default is 3.
      embedDim (Any, Optional): Value supplied by the caller. Default is 128.
      numHeads (Any, Optional): Value supplied by the caller. Default is 4.
      numLayers (Any, Optional): Value supplied by the caller. Default is 2.
      dropout (Any, Optional): Value supplied by the caller. Default is 0.2.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import HybridCNNTransformerModel

      # Initialize the hybrid cnn transformer model instance.
      instance = HybridCNNTransformerModel(inputSize=1, numClasses=1)
      print(instance)

    '''
    super(HybridCNNTransformerModel, self).__init__()
    # Convolutional front-end.
    if (cnnChannels is None):
      cnnChannels = [64, 128]
    layers = []
    layers.append(nn.Conv1d(1, cnnChannels[0], kernel_size=1))
    layers.append(nn.ReLU())
    inCh = cnnChannels[0]
    for ch in cnnChannels[1:]:
      layers.append(nn.Conv1d(inCh, ch, kernel_size=kernelSize, padding=kernelSize // 2))
      layers.append(nn.BatchNorm1d(ch))
      layers.append(nn.ReLU())
      layers.append(nn.Dropout(dropout))
      inCh = ch
    self.cnn = nn.Sequential(*layers)
    # Project CNN outputs to embedding dim for transformer.
    self.proj = nn.Linear(inCh, embedDim)
    # Positional embedding per feature position (must match inputSize).
    self.posEmbed = nn.Parameter(torch.randn(1, inputSize, embedDim) * 0.02)
    # Transformer encoder with dropout for regularization.
    encoderLayer = nn.TransformerEncoderLayer(d_model=embedDim, nhead=numHeads, batch_first=True, dropout=dropout)
    self.transformer = nn.TransformerEncoder(encoderLayer, num_layers=numLayers)
    # Classifier.
    self.classifier = nn.Sequential(nn.LayerNorm(embedDim), nn.Linear(embedDim, numClasses))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    r'''
    Execute ``forward``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.

    Returns:
      the result of `classifier(...)`.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchTabularModelsZoo import HybridCNNTransformerModel

      # Execute ``forward``.
      instance = HybridCNNTransformerModel(
      inputSize=256,
      numClasses=2,
      )

      result = instance(x=torch.zeros(2, 4))
      print(result)

    '''

    # Expects x: Tensor of shape (batch_size, inputSize).
    # Convert to (batch, 1, features) for Conv1d input.
    x = x.float().unsqueeze(1)
    # Apply convolutional front-end: (batch, channels, features).
    h = self.cnn(x)
    # Rearrange to (batch, features, channels) for transformer input.
    h = h.permute(0, 2, 1)
    # Project channel dimension to embedding dimension.
    h = self.proj(h)
    # Add positional embedding; assert shape compatibility for debugging.
    if (h.shape[1] != self.posEmbed.shape[1]):
      raise ValueError(f"Feature dimension {h.shape[1]} must match positional embedding size {self.posEmbed.shape[1]}")
    h = h + self.posEmbed
    # Apply transformer encoder over feature sequence.
    h = self.transformer(h)
    # Global average pool over feature positions.
    h = h.mean(dim=1)
    # Return classification logits.
    return self.classifier(h)


class VAEAnomalyDetector(nn.Module):
  r'''
  Variational autoencoder for anomaly detection on tabular features.

  Trains as an autoencoder and uses reconstruction error as an anomaly score.

  Parameters:
    inputSize (int): Number of input features.
    latentDim (int): Dimensionality of latent representation.
    hiddenSizes (list[int] or None): Hidden sizes for encoder/decoder.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.PyTorchTabularModelsZoo import VAEAnomalyDetector

    # Variational autoencoder for anomaly detection on tabular features.
    instance = VAEAnomalyDetector(inputSize=256)

    result = instance(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(self, inputSize: int, latentDim: int = 32, hiddenSizes=None):
    r'''
    Initialize the instance.

    Parameters:
      inputSize (int): Value supplied by the caller.
      latentDim (int, Optional): Value supplied by the caller. Default is 32.
      hiddenSizes (Any, Optional): Value supplied by the caller. Default is None.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import VAEAnomalyDetector

      # Initialize the vae anomaly detector instance.
      instance = VAEAnomalyDetector(inputSize=1)
      print(instance)

    '''
    super(VAEAnomalyDetector, self).__init__()
    # Set default hidden sizes when not provided.
    if (hiddenSizes is None):
      hiddenSizes = [128, 64]
    # Build the encoder layers as a sequential list.
    encLayers = []
    # Track the current size from input size.
    curr = inputSize
    for h in hiddenSizes:
      # Append a linear layer to the encoder stack.
      encLayers.append(nn.Linear(curr, h))
      # Append a ReLU activation to the encoder stack.
      encLayers.append(nn.ReLU())
      # Update the current size for the next layer.
      curr = h
    # Create the encoder sequential module from the built layers.
    self.encoder = nn.Sequential(*encLayers)
    self.mu = nn.Linear(curr, latentDim)
    self.logvar = nn.Linear(curr, latentDim)
    # Build the decoder layers as a sequential list.
    decLayers = []
    # Track the current size starting from latent dimension.
    curr = latentDim
    for h in reversed(hiddenSizes):
      # Append a linear layer to the decoder stack.
      decLayers.append(nn.Linear(curr, h))
      # Append a ReLU activation to the decoder stack.
      decLayers.append(nn.ReLU())
      # Update the current size for the next decoder layer.
      curr = h
    # Append final linear layer to reconstruct the input features.
    decLayers.append(nn.Linear(curr, inputSize))
    # Create the decoder sequential module from the built layers.
    self.decoder = nn.Sequential(*decLayers)

  # Reparameterization trick to sample from latent distribution.
  def reparameterize(self, mu, logvar):
    r'''
    Reparameterization trick to sample z ~ N(mu, sigma^2) from parameters.

    Parameters:
      mu (torch.Tensor): Latent mean tensor.
      logvar (torch.Tensor): Latent log-variance tensor.

    Returns:
      torch.Tensor: Sampled latent tensor.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchTabularModelsZoo import VAEAnomalyDetector

      # Reparameterization trick to sample z ~ N(mu, sigma^2) from parameters.
      instance = VAEAnomalyDetector(inputSize=256)

      result = instance.reparameterize(
      mu=torch.zeros(2, 4),
      logvar=torch.zeros(2, 4),
      )
      print(result)

    '''
    # Compute standard deviation from log-variance.
    std = (0.5 * logvar).exp()
    # Sample noise with same shape as std.
    eps = torch.randn_like(std)
    # Return reparameterized latent vector.
    return mu + eps * std

  # Forward pass producing reconstruction, mean, and log-variance.
  def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r'''
    Execute ``forward``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.

    Returns:
      a sequence.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchTabularModelsZoo import VAEAnomalyDetector

      # Execute ``forward``.
      instance = VAEAnomalyDetector(inputSize=256)

      result = instance(x=torch.zeros(2, 4))
      print(result)

    '''

    # Ensure input is float tensor.
    x = x.float()
    # Encode input into hidden representation.
    h = self.encoder(x)
    # Project hidden representation to latent mean.
    mu = self.mu(h)
    # Project hidden representation to latent log-variance.
    logvar = self.logvar(h)
    # Sample latent vector using reparameterization trick.
    z = self.reparameterize(mu, logvar)
    # Decode latent vector into reconstruction.
    recon = self.decoder(z)
    # Return reconstruction and latent statistics.
    return recon, mu, logvar

  # Compute per-sample reconstruction error for anomaly scoring.
  def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
    r'''
    Compute per-sample reconstruction error used for anomaly scoring.

    Parameters:
      x (torch.Tensor): Input batch of shape (batch, inputSize).

    Returns:
      torch.Tensor: Per-sample MSE reconstruction error of shape (batch,).

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchTabularModelsZoo import VAEAnomalyDetector

      # Compute per-sample reconstruction error used for anomaly scoring.
      instance = VAEAnomalyDetector(inputSize=256)

      result = instance.reconstruction_error(x=torch.zeros(2, 4))
      print(result)

    '''
    # Execute forward pass to obtain reconstruction.
    recon, mu, logvar = self.forward(x)
    # Compute mean squared error per sample and return.
    return F.mse_loss(recon, x, reduction="none").mean(dim=1)


class VAEClassifier(nn.Module):
  r'''
  Hybrid model combining a VAE for feature learning with a classifier head.
  The VAE learns a latent representation of the input features, and the classifier operates on
  the VAE's reconstruction to perform classification.

  Parameters:
    inputSize (int): Number of input features.
    numClasses (int): Number of output classes.
    latentDim (int): Dimensionality of the VAE latent space.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.PyTorchTabularModelsZoo import VAEClassifier

    # Hybrid model combining a VAE for feature learning with a classifier head.
    instance = VAEClassifier(
      inputSize=256,
      numClasses=2,
    )

    result = instance(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(self, inputSize: int, numClasses: int, latentDim: int = 32):
    r'''
    Initialize the instance.

    Parameters:
      inputSize (int): Value supplied by the caller.
      numClasses (int): Value supplied by the caller.
      latentDim (int, Optional): Value supplied by the caller. Default is 32.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import VAEClassifier

      # Initialize the vae classifier instance.
      instance = VAEClassifier(inputSize=1, numClasses=1)
      print(instance)

    '''
    super(VAEClassifier, self).__init__()
    self.vae = VAEAnomalyDetector(inputSize, latentDim)
    self.classifier = nn.Linear(inputSize, numClasses)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    r'''
    Execute ``forward``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.

    Returns:
      the result of `classifier(...)`.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchTabularModelsZoo import VAEClassifier

      # Execute ``forward``.
      instance = VAEClassifier(
      inputSize=256,
      numClasses=2,
      )

      result = instance(x=torch.zeros(2, 4))
      print(result)

    '''

    recon, mu, logvar = self.vae(x)
    return self.classifier(recon)


class ContrastiveEncoder(nn.Module):
  r'''
  Lightweight encoder + projection head for contrastive pretraining (SimCLR style).
  Outputs normalized embeddings and a projection vector suitable for contrastive loss.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.PyTorchTabularModelsZoo import ContrastiveEncoder

    # Lightweight encoder + projection head for contrastive pretraining (SimCLR style).
    instance = ContrastiveEncoder(inputSize=256)

    result = instance(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(self, inputSize: int, embDim: int = 128, projDim: int = 64, hiddenSizes=None):
    r'''
    Initialize the instance.

    Parameters:
      inputSize (int): Value supplied by the caller.
      embDim (int, Optional): Value supplied by the caller. Default is 128.
      projDim (int, Optional): Value supplied by the caller. Default is 64.
      hiddenSizes (Any, Optional): Value supplied by the caller. Default is None.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import ContrastiveEncoder

      # Initialize the contrastive encoder instance.
      instance = ContrastiveEncoder(inputSize=1)
      print(instance)

    '''
    super(ContrastiveEncoder, self).__init__()
    # Set default hidden sizes when not provided.
    if (hiddenSizes is None):
      hiddenSizes = [256, 128]
    # Build encoder layers sequentially.
    layers = []
    # Track current feature size starting from input size.
    curr = inputSize
    for h in hiddenSizes:
      # Append a linear layer to the encoder stack.
      layers.append(nn.Linear(curr, h))
      # Append a ReLU activation to the encoder stack.
      layers.append(nn.ReLU())
      # Update current size for next layer.
      curr = h
    # Append final linear projection to embedding dimension.
    layers.append(nn.Linear(curr, embDim))
    # Create encoder sequential module from built layers.
    self.encoder = nn.Sequential(*layers)
    # Projection head.
    # Build projection head for contrastive loss.
    self.projector = nn.Sequential(nn.Linear(embDim, projDim), nn.ReLU(), nn.Linear(projDim, projDim))

  # Forward pass that returns normalized encoder embedding and projection.
  def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    r'''
    Execute ``forward``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.

    Returns:
      a sequence.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchTabularModelsZoo import ContrastiveEncoder

      # Execute ``forward``.
      instance = ContrastiveEncoder(inputSize=256)

      result = instance(x=torch.zeros(2, 4))
      print(result)

    '''

    # Ensure input is float tensor.
    x = x.float()
    # Encode input to embedding space.
    h = self.encoder(x)
    # Project encoder embeddings to projection space.
    z = self.projector(h)
    # Normalize projection vector for contrastive loss stability.
    z = F.normalize(z, dim=1)
    # Normalize encoder embedding for optional usage.
    h = F.normalize(h, dim=1)
    # Return encoder embedding and projection.
    return h, z


class ContrastiveClassifier(nn.Module):
  r'''
  Simple classifier that uses the ContrastiveEncoder for feature extraction.
  The encoder can be pretrained with a contrastive loss and then fine-tuned for classification.

  Parameters:
    inputSize (int): Number of input features.
    numClasses (int): Number of output classes.
    embDim (int): Embedding dimension from the ContrastiveEncoder.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.PyTorchTabularModelsZoo import ContrastiveClassifier

    # Simple classifier that uses the ContrastiveEncoder for feature extraction.
    instance = ContrastiveClassifier(
      inputSize=256,
      numClasses=2,
    )

    result = instance(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(self, inputSize: int, numClasses: int, embDim: int = 128):
    r'''
    Initialize the instance.

    Parameters:
      inputSize (int): Value supplied by the caller.
      numClasses (int): Value supplied by the caller.
      embDim (int, Optional): Value supplied by the caller. Default is 128.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import ContrastiveClassifier

      # Initialize the contrastive classifier instance.
      instance = ContrastiveClassifier(inputSize=1, numClasses=1)
      print(instance)

    '''
    # Validate dimensions to prevent silent mismatches.
    if (inputSize <= 0):
      raise ValueError(f"inputSize must be positive, got {inputSize}")
    if (numClasses < 1):
      raise ValueError(f"numClasses must be at least 1, got {numClasses}")
    # Call superclass constructor.
    super(ContrastiveClassifier, self).__init__()
    # Reuse the pre-trained contrastive encoder.
    self.encoder = ContrastiveEncoder(inputSize, embDim=embDim)
    # Linear classification head attached to embedding dimension.
    self.classifier = nn.Linear(embDim, numClasses)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    r'''
    Execute ``forward``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.

    Returns:
      the value of `logits`.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchTabularModelsZoo import ContrastiveClassifier

      # Execute ``forward``.
      instance = ContrastiveClassifier(
      inputSize=256,
      numClasses=2,
      )

      result = instance(x=torch.zeros(2, 4))
      print(result)

    '''

    # Ensure input is float tensor.
    x = x.float()
    # Validate that input is 2D to prevent batch dimension loss.
    if (x.dim() != 2):
      raise ValueError(f"Expected 2D input (batchSize, inputSize), got {x.shape}")
    # Extract encoder outputs as a tuple.
    encoderOutputs = self.encoder(x)
    # Unpack the normalized embedding explicitly.
    embedding = encoderOutputs[0]
    # Apply classification head to the embedding.
    logits = self.classifier(embedding)
    # Return single logits tensor for supervised training.
    return logits


class GNNModel(nn.Module):
  r'''
  Graph Neural Network for tabular data with graph structure.
  Supports both adjacency matrix and edge index formats.
  Implements basic message passing with optional residual connections.
  For production use with complex graphs, consider PyTorch Geometric or DGL.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.PyTorchTabularModelsZoo import GNNModel

    # Graph Neural Network for tabular data with graph structure.
    instance = GNNModel(
      inputSize=256,
      numClasses=2,
    )

    result = instance(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(
    self, inputSize: int, numClasses: int, hiddenDim: int = 128, numLayers: int = 2,
    dropout: float = 0.2, useResidual: bool = True
  ):
    r'''
    Initialize the instance.

    Parameters:
      inputSize (int): Value supplied by the caller.
      numClasses (int): Value supplied by the caller.
      hiddenDim (int, Optional): Value supplied by the caller. Default is 128.
      numLayers (int, Optional): Value supplied by the caller. Default is 2.
      dropout (float, Optional): Value supplied by the caller. Default is 0.2.
      useResidual (bool, Optional): Value supplied by the caller. Default is True.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import GNNModel

      # Initialize the gnn model instance.
      instance = GNNModel(inputSize=1, numClasses=1)
      print(instance)

    '''
    # Validate input parameters to prevent silent failures.
    if (inputSize <= 0):
      raise ValueError(f"inputSize must be positive, got {inputSize}")
    if (numClasses < 1):
      raise ValueError(f"numClasses must be at least 1, got {numClasses}")
    if (hiddenDim <= 0):
      raise ValueError(f"hiddenDim must be positive, got {hiddenDim}")
    if (numLayers < 1):
      raise ValueError(f"numLayers must be at least 1, got {numLayers}")
    # Call superclass constructor.
    super(GNNModel, self).__init__()
    # Store configuration for graph format detection.
    self.inputSize = inputSize
    self.hiddenDim = hiddenDim
    self.useResidual = useResidual
    # Initial feature projection layer.
    self.inputProj = nn.Linear(inputSize, hiddenDim)
    # Build graph convolution layers.
    # Build the graph convolutional layers as a ModuleList.
    self.gnnLayers = nn.ModuleList()
    for _ in range(numLayers):
      # Append a graph convolution layer to the list.
      self.gnnLayers.append(GraphConvLayer(hiddenDim, hiddenDim, dropout=dropout))
    # Classification head with layer normalization.
    self.classifier = nn.Sequential(
      nn.LayerNorm(hiddenDim),
      nn.Linear(hiddenDim, numClasses)
    )

  # Forward pass for the GNN accepting multiple graph formats.
  def forward(
    self, x: torch.Tensor, adj: torch.Tensor = None, edgeIndex: torch.Tensor = None,
    edgeWeight: torch.Tensor = None, batch: torch.Tensor = None
  ) -> torch.Tensor:
    r'''
    Execute ``forward``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.
      adj (object): Required.
      edgeIndex (object): Default is None.
      edgeWeight (object): Default is None.
      batch (object): Default is None.

    Returns:
      the result of `classifier(...)`.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchTabularModelsZoo import GNNModel

      # Execute ``forward``.
      instance = GNNModel(
      inputSize=256,
      numClasses=2,
      )

      result = instance(x=torch.zeros(2, 4))
      print(result)

    '''

    # Ensure input is float tensor.
    x = x.float()
    # Handle 3D input by reshaping to 2D for GNN layers.
    # Preserve original input shape for later pooling logic.
    originalShape = x.shape
    # If input is batched and adjacency provided, construct block-diagonal adjacency.
    if (x.dim() == 3 and adj is not None):
      # Unpack batch size and node count from input shape.
      batchSize, numNodes, _ = x.shape
      # Reshape batched node features to a flat node list.
      x = x.reshape(-1, x.size(-1))
      # Build a list of identical adjacency matrices for each graph in batch.
      adjBlocks = [adj for _ in range(batchSize)]
      # Create a block-diagonal adjacency matrix from list of adjacencies.
      adj = torch.block_diag(*adjBlocks)
    elif (x.dim() == 3):
      # Reshape batched input into flat node list when adjacency not provided.
      x = x.reshape(-1, x.size(-1))
    # Project input features to hidden dimension.
    h = self.inputProj(x)
    # Determine graph format and normalize adjacency if needed.
    # Normalize adjacency matrix when provided for stable message passing.
    if (adj is not None):
      adj = self._normalizeAdjacency(adj)
    # Apply graph convolution layers with optional residual connections.
    for layer in self.gnnLayers:
      hPrev = h
      if (adj is not None):
        h = layer(h, adj=adj, edgeWeight=edgeWeight)
      elif (edgeIndex is not None):
        h = layer(h, edgeIndex=edgeIndex, edgeWeight=edgeWeight)
      else:
        h = layer(h, adj=None)
      if (self.useResidual and hPrev.shape == h.shape):
        h = h + hPrev
    # Pool node embeddings to graph-level if batch information provided.
    # Pool node embeddings to graph-level when batch vector provided.
    if (batch is not None):
      h = self._globalMeanPool(h, batch)
    elif (len(originalShape) == 3):
      # Reshape back to (batch, nodes, features) and average over nodes.
      h = h.reshape(originalShape[0], originalShape[1], -1).mean(dim=1)
    # Apply classification head to pooled graph embedding and return logits.
    return self.classifier(h)

  # Symmetric normalization of adjacency matrix with self-loops.
  def _normalizeAdjacency(self, adj: torch.Tensor) -> torch.Tensor:
    r'''
    Symmetric normalization of an adjacency matrix with added self-loops.

    This computes D^{-1/2} A D^{-1/2} after adding self-loops to A for
    numerical stability during graph convolution operations.

    Parameters:
      adj (torch.Tensor): Dense adjacency matrix of shape (N, N).

    Returns:
      torch.Tensor: Symmetrically normalized adjacency matrix.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchTabularModelsZoo import GNNModel

      # Symmetric normalization of an adjacency matrix with added self-loops.
      instance = GNNModel(
      inputSize=256,
      numClasses=2,
      )

      result = instance._normalizeAdjacency(adj=torch.zeros(2, 4))
      print(result)

    '''

    # Add self-loops to adjacency matrix for stability.
    adj = adj + torch.eye(adj.size(0), device=adj.device)
    # Compute degree vector for normalization.
    degree = adj.sum(dim=1, keepdim=True)
    # Compute D^{-1/2} while avoiding infinities.
    degreeInvSqrt = degree.pow(-0.5)
    degreeInvSqrt = torch.where(torch.isinf(degreeInvSqrt), torch.zeros_like(degreeInvSqrt), degreeInvSqrt)
    # Perform symmetric normalization: D^{-1/2} A D^{-1/2}.
    normAdj = degreeInvSqrt * adj * degreeInvSqrt.transpose(0, 1)
    # Return normalized adjacency matrix.
    return normAdj

  # Global mean pooling of node embeddings to produce graph-level vectors.
  def _globalMeanPool(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    r'''
    Global mean pooling of node embeddings into graph-level vectors.

    Parameters:
      x (torch.Tensor): Node embeddings of shape (numNodes, hiddenDim).
      batch (torch.Tensor): Vector of length numNodes indicating graph id per node.

    Returns:
      torch.Tensor: Pooled graph embeddings of shape (batchSize, hiddenDim).

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchTabularModelsZoo import GNNModel

      # Global mean pooling of node embeddings into graph-level vectors.
      instance = GNNModel(
      inputSize=256,
      numClasses=2,
      )

      result = instance._globalMeanPool(
      x=torch.zeros(2, 4),
      batch=torch.zeros(2, 4),
      )
      print(result)

    '''

    # Determine number of graphs in batch from batch vector.
    batchSize = batch.max().item() + 1
    # Initialize output tensor for aggregated embeddings.
    out = torch.zeros(batchSize, x.size(1), device=x.device)
    # Initialize count tensor for nodes per graph.
    count = torch.zeros(batchSize, device=x.device)
    # Aggregate node embeddings into their destination graph index.
    out.index_add_(0, batch, x)
    # Aggregate counts per graph with float32 dtype.
    count.index_add_(0, batch, torch.ones_like(batch, dtype=torch.float32))
    # Ensure count has at least 1 to avoid division by zero.
    count = count.clamp(min=1.0)
    # Divide aggregated sum by counts to compute mean per graph.
    return out / count.unsqueeze(1)


class GraphConvLayer(nn.Module):
  r'''
  Single graph convolution layer with optional edge weights.

  Implements: h_i' = W_1 * h_i + W_2 * sum_{j in N(i)} (edge_weight_ij * h_j).

  Parameters:
    inChannels (int): Input feature dimensionality per node.
    outChannels (int): Output feature dimensionality per node.
    dropout (float): Dropout probability applied after normalization.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.PyTorchTabularModelsZoo import GraphConvLayer

    # Single graph convolution layer with optional edge weights.
    instance = GraphConvLayer(
      inChannels=3,
      outChannels=3,
    )

    result = instance(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(self, inChannels: int, outChannels: int, dropout: float = 0.2):
    r'''
    Initialize the instance.

    Parameters:
      inChannels (int): Value supplied by the caller.
      outChannels (int): Value supplied by the caller.
      dropout (float, Optional): Value supplied by the caller. Default is 0.2.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import GraphConvLayer

      # Initialize the graph conv layer instance.
      instance = GraphConvLayer(inChannels=1, outChannels=1)
      print(instance)

    '''
    # Validate channel dimensions.
    if (inChannels <= 0 or outChannels <= 0):
      raise ValueError(f"Channel dimensions must be positive, got in={inChannels}, out={outChannels}")
    # Call superclass constructor.
    super(GraphConvLayer, self).__init__()
    # Linear transformations for self and neighbor messages.
    self.linSelf = nn.Linear(inChannels, outChannels)
    self.linNeighbor = nn.Linear(inChannels, outChannels)
    # Activation and normalization.
    self.activation = nn.ReLU()
    self.norm = nn.LayerNorm(outChannels)
    self.dropout = nn.Dropout(dropout)

  # Forward pass performing message passing with optional edge formats.
  def forward(
    self, x: torch.Tensor, adj: torch.Tensor = None, edgeIndex: torch.Tensor = None,
    edgeWeight: torch.Tensor = None
  ) -> torch.Tensor:
    r'''
    Forward pass performing message passing with optional adjacency formats.

    Parameters:
      x (torch.Tensor): Node feature matrix of shape (numNodes, inChannels).
      adj (torch.Tensor or None): Dense adjacency matrix of shape (numNodes, numNodes).
      edgeIndex (torch.Tensor or None): Edge index tensor of shape (2, numEdges).
      edgeWeight (torch.Tensor or None): Optional edge weights of shape (numEdges,) or compatible.

    Returns:
      torch.Tensor: Updated node embeddings of shape (numNodes, outChannels).

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchTabularModelsZoo import GraphConvLayer

      # Forward pass performing message passing with optional adjacency formats.
      instance = GraphConvLayer(
      inChannels=3,
      outChannels=3,
      )

      result = instance(x=torch.zeros(2, 4))
      print(result)

    '''

    # Compute transformed self features.
    hSelf = self.linSelf(x)
    # Aggregate neighbor messages depending on adjacency representation.
    if (adj is not None):
      # Matrix multiplication aggregates neighbor features for dense adjacency.
      hNeighbor = torch.matmul(adj, x)
      # Transform aggregated neighbor features.
      hNeighbor = self.linNeighbor(hNeighbor)
    elif (edgeIndex is not None):
      # Use scatter-based aggregation when edge list format provided.
      hNeighbor = self._scatterAggregate(x, edgeIndex, edgeWeight)
      # Transform aggregated neighbor features.
      hNeighbor = self.linNeighbor(hNeighbor)
    else:
      # Use zero neighbor contribution when no graph structure provided.
      hNeighbor = torch.zeros_like(hSelf)
    # Combine self and neighbor contributions.
    # Combine self and neighbor contributions.
    h = hSelf + hNeighbor
    # Apply activation function.
    h = self.activation(h)
    # Apply layer normalization for stability.
    h = self.norm(h)
    # Apply dropout for regularization.
    h = self.dropout(h)
    # Return updated node embeddings.
    return h

  # Aggregate messages from source to target nodes using scatter-add.
  def _scatterAggregate(
    self, x: torch.Tensor, edgeIndex: torch.Tensor,
    edgeWeight: torch.Tensor = None
  ) -> torch.Tensor:
    r'''
    Aggregate messages from sources to target nodes using scatter-add.

    Parameters:
      x (torch.Tensor): Node features of shape (numNodes, inChannels).
      edgeIndex (torch.Tensor): Edge index tensor with shape (2, numEdges) in [src, dst] format.
      edgeWeight (torch.Tensor or None): Optional edge weights of shape (numEdges,).

    Returns:
      torch.Tensor: Aggregated neighbor features per node of shape (numNodes, inChannels).

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchTabularModelsZoo import GraphConvLayer

      # Aggregate messages from sources to target nodes using scatter-add.
      instance = GraphConvLayer(
      inChannels=3,
      outChannels=3,
      )

      result = instance._scatterAggregate(
      x=torch.zeros(2, 4),
      edgeIndex=torch.zeros(2, 4),
      )
      print(result)

    '''

    # Unpack source and destination index arrays from edgeIndex.
    src, dst = edgeIndex[0], edgeIndex[1]
    # Multiply source features by edge weights when provided.
    if (edgeWeight is not None):
      messages = x[src] * edgeWeight.unsqueeze(-1)
    else:
      # Use raw source features as messages when no edge weights.
      messages = x[src]
    # Initialize output tensor for aggregated messages.
    out = torch.zeros(x.size(0), x.size(1), device=x.device)
    # Scatter-add messages into destination node positions.
    out.index_add_(0, dst, messages)
    # Return aggregated neighbor messages per node.
    return out


class ResidualBlock(nn.Module):
  r'''
  Residual block for tabular data with skip connection.

  Implements: output = activation(norm(linear(activation(norm(linear(input)))))) + input

  Parameters:
    inFeatures (int): Number of input features.
    outFeatures (int): Number of output features.
    dropout (float): Dropout probability applied after activation.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.PyTorchTabularModelsZoo import ResidualBlock

    # Residual block for tabular data with skip connection.
    instance = ResidualBlock(
      inFeatures=1,
      outFeatures=1,
    )

    result = instance(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(self, inFeatures: int, outFeatures: int, dropout: float = 0.2):
    r'''
    Initialize the instance.

    Parameters:
      inFeatures (int): Value supplied by the caller.
      outFeatures (int): Value supplied by the caller.
      dropout (float, Optional): Value supplied by the caller. Default is 0.2.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import ResidualBlock

      # Initialize the residual block instance.
      instance = ResidualBlock(inFeatures=1, outFeatures=1)
      print(instance)

    '''
    # Validate feature dimensions.
    if (inFeatures <= 0 or outFeatures <= 0):
      raise ValueError(f"Feature dimensions must be positive, got in={inFeatures}, out={outFeatures}")
    # Call superclass constructor.
    super(ResidualBlock, self).__init__()
    # Build the main transformation path.
    self.mainPath = nn.Sequential(
      nn.Linear(inFeatures, outFeatures),
      nn.BatchNorm1d(outFeatures),
      nn.ReLU(),
      nn.Dropout(dropout),
      nn.Linear(outFeatures, outFeatures),
      nn.BatchNorm1d(outFeatures),
    )
    # Build skip connection projection if dimensions differ.
    if (inFeatures != outFeatures):
      self.skipProjection = nn.Linear(inFeatures, outFeatures)
    else:
      self.skipProjection = nn.Identity()
    # Activation after residual addition.
    self.activation = nn.ReLU()

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    r'''
    Execute ``forward``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.

    Returns:
      the value of `out`.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchTabularModelsZoo import ResidualBlock

      # Execute ``forward``.
      instance = ResidualBlock(
      inFeatures=1,
      outFeatures=1,
      )

      result = instance(x=torch.zeros(2, 4))
      print(result)

    '''

    # Expects x: Tensor of shape (batch_size, inFeatures).
    # Returns: Tensor of shape (batch_size, outFeatures).
    # Compute main transformation path.
    main = self.mainPath(x)
    # Compute skip connection with projection if needed.
    skip = self.skipProjection(x)
    # Add residual connection and apply activation.
    out = self.activation(main + skip)
    # Return residual block output.
    return out


class ResNetTabularModel(nn.Module):
  r'''
  Residual network for tabular data with skip connections.

  Implements residual blocks: y = F(x) + x to enable deeper networks
  without vanishing gradients. Suitable for high-dimensional tabular data.

  Parameters:
    inputSize (int): Number of input features.
    numClasses (int): Number of output classes.
    blockChannels (list[int]): Channel sizes for residual blocks.
    dropout (float): Dropout probability applied in residual blocks.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.PyTorchTabularModelsZoo import ResNetTabularModel

    # Residual network for tabular data with skip connections.
    instance = ResNetTabularModel(
      inputSize=256,
      numClasses=2,
    )

    result = instance(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(self, inputSize: int, numClasses: int, blockChannels=None, dropout: float = 0.2):
    r'''
    Initialize the instance.

    Parameters:
      inputSize (int): Value supplied by the caller.
      numClasses (int): Value supplied by the caller.
      blockChannels (Any, Optional): Value supplied by the caller. Default is None.
      dropout (float, Optional): Value supplied by the caller. Default is 0.2.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import ResNetTabularModel

      # Initialize the res net tabular model instance.
      instance = ResNetTabularModel(inputSize=1, numClasses=1)
      print(instance)

    '''
    # Validate input parameters.
    if (inputSize <= 0):
      raise ValueError(f"inputSize must be positive, got {inputSize}")
    if (numClasses < 1):
      raise ValueError(f"numClasses must be at least 1, got {numClasses}")
    # Call superclass constructor.
    super(ResNetTabularModel, self).__init__()
    # Set default block channels when not provided.
    if (blockChannels is None):
      blockChannels = [128, 128, 128]
    # Build initial feature projection layer.
    self.inputProj = nn.Linear(inputSize, blockChannels[0])
    # Build residual block stack.
    self.resBlocks = nn.ModuleList()
    currChannels = blockChannels[0]
    for outCh in blockChannels:
      # Append residual block with current and output channels.
      self.resBlocks.append(ResidualBlock(currChannels, outCh, dropout=dropout))
      currChannels = outCh
    # Classification head with layer normalization.
    self.classifier = nn.Sequential(
      nn.LayerNorm(currChannels),
      nn.Linear(currChannels, numClasses)
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    r'''
    Execute ``forward``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.

    Returns:
      the result of `classifier(...)`.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchTabularModelsZoo import ResNetTabularModel

      # Execute ``forward``.
      instance = ResNetTabularModel(
      inputSize=256,
      numClasses=2,
      )

      result = instance(x=torch.zeros(2, 4))
      print(result)

    '''

    # Expects x: Tensor of shape (batch_size, inputSize).
    # Returns logits: Tensor of shape (batch_size, numClasses).
    # Ensure input is float tensor.
    x = x.float()
    # Project input features to first block channel dimension.
    h = self.inputProj(x)
    # Apply residual blocks sequentially.
    for block in self.resBlocks:
      h = block(h)
    # Apply classification head and return logits.
    return self.classifier(h)


class AutoIntAttentionLayer(nn.Module):
  r'''
  Multi-head self-attention layer for feature interaction modeling.

  Implements attention over feature tokens to capture explicit
  high-order feature interactions at different subspaces.

  Parameters:
    embedDim (int): Embedding dimension per feature token.
    numHeads (int): Number of attention heads.
    dropout (float): Dropout probability applied after attention.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.PyTorchTabularModelsZoo import AutoIntAttentionLayer

    # Multi-head self-attention layer for feature interaction modeling.
    instance = AutoIntAttentionLayer(
      embedDim=3,
      numHeads=2,
    )

    result = instance(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(self, embedDim: int, numHeads: int, dropout: float = 0.1):
    r'''
    Initialize the instance.

    Parameters:
      embedDim (int): Value supplied by the caller.
      numHeads (int): Value supplied by the caller.
      dropout (float, Optional): Value supplied by the caller. Default is 0.1.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import AutoIntAttentionLayer

      # Initialize the auto int attention layer instance.
      instance = AutoIntAttentionLayer(embedDim=1, numHeads=1)
      print(instance)

    '''
    # Validate attention parameters.
    if (embedDim % numHeads != 0):
      raise ValueError(f"embedDim {embedDim} must be divisible by numHeads {numHeads}")
    # Call superclass constructor.
    super(AutoIntAttentionLayer, self).__init__()
    # Store configuration for head dimension computation.
    self.embedDim = embedDim
    self.numHeads = numHeads
    self.headDim = embedDim // numHeads
    # Linear projections for query, key, value.
    self.qProj = nn.Linear(embedDim, embedDim)
    self.kProj = nn.Linear(embedDim, embedDim)
    self.vProj = nn.Linear(embedDim, embedDim)
    # Output projection after multi-head attention.
    self.outProj = nn.Linear(embedDim, embedDim)
    # Layer normalization and dropout.
    self.norm = nn.LayerNorm(embedDim)
    self.dropout = nn.Dropout(dropout)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    r'''
    Execute ``forward``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.

    Returns:
      the value of `out`.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchTabularModelsZoo import AutoIntAttentionLayer

      # Execute ``forward``.
      instance = AutoIntAttentionLayer(
      embedDim=3,
      numHeads=2,
      )

      result = instance(x=torch.zeros(2, 4))
      print(result)

    '''

    # Expects x: Tensor of shape (batch_size, numFeatures, embedDim).
    # Returns: Tensor of shape (batch_size, numFeatures, embedDim).
    batchSize, numFeatures, _ = x.shape
    # Compute query, key, value projections.
    q = self.qProj(x)
    k = self.kProj(x)
    v = self.vProj(x)
    # Reshape for multi-head attention: (batch, heads, features, headDim).
    q = q.view(batchSize, numFeatures, self.numHeads, self.headDim).transpose(1, 2)
    k = k.view(batchSize, numFeatures, self.numHeads, self.headDim).transpose(1, 2)
    v = v.view(batchSize, numFeatures, self.numHeads, self.headDim).transpose(1, 2)
    # Compute scaled dot-product attention.
    scores = torch.matmul(q, k.transpose(-2, -1)) / (self.headDim ** 0.5)
    attnWeights = F.softmax(scores, dim=-1)
    attnWeights = self.dropout(attnWeights)
    # Apply attention weights to values.
    context = torch.matmul(attnWeights, v)
    # Concatenate heads and project back to embedDim.
    context = context.transpose(1, 2).contiguous().view(batchSize, numFeatures, self.embedDim)
    out = self.outProj(context)
    # Apply residual connection and layer normalization.
    out = self.norm(x + out)
    # Return attention-enhanced feature representations.
    return out


class AutoIntModel(nn.Module):
  r'''
  Attentional Interaction Network for explicit feature crossing.

  Uses multi-head self-attention to model feature interactions
  at different representation subspaces, followed by classification.

  Parameters:
    inputSize (int): Number of input features.
    numClasses (int): Number of output classes.
    embedDim (int): Embedding dimension per feature token.
    numAttentionLayers (int): Number of attention interaction layers.
    numHeads (int): Number of attention heads per layer.
    dropout (float): Dropout probability in attention layers.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.PyTorchTabularModelsZoo import AutoIntModel

    # Attentional Interaction Network for explicit feature crossing.
    instance = AutoIntModel(
      inputSize=256,
      numClasses=2,
    )

    result = instance(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(
    self, inputSize: int, numClasses: int, embedDim: int = 32,
    numAttentionLayers: int = 3, numHeads: int = 2, dropout: float = 0.1
  ):
    r'''
    Initialize the instance.

    Parameters:
      inputSize (int): Value supplied by the caller.
      numClasses (int): Value supplied by the caller.
      embedDim (int, Optional): Value supplied by the caller. Default is 32.
      numAttentionLayers (int, Optional): Value supplied by the caller. Default is 3.
      numHeads (int, Optional): Value supplied by the caller. Default is 2.
      dropout (float, Optional): Value supplied by the caller. Default is 0.1.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import AutoIntModel

      # Initialize the auto int model instance.
      instance = AutoIntModel(inputSize=1, numClasses=1)
      print(instance)

    '''
    # Validate input parameters.
    if (inputSize <= 0):
      raise ValueError(f"inputSize must be positive, got {inputSize}")
    if (numClasses < 1):
      raise ValueError(f"numClasses must be at least 1, got {numClasses}")
    # Call superclass constructor.
    super(AutoIntModel, self).__init__()
    # Embed each feature independently into token space.
    self.featureEmbed = nn.Linear(1, embedDim)
    # Learnable positional encoding per feature position.
    self.posEmbed = nn.Parameter(torch.randn(1, inputSize, embedDim) * 0.02)
    # Stack of attention interaction layers.
    self.attentionLayers = nn.ModuleList()
    for _ in range(numAttentionLayers):
      self.attentionLayers.append(AutoIntAttentionLayer(embedDim, numHeads, dropout=dropout))
    # Classification head with pooling and layer normalization.
    self.classifier = nn.Sequential(
      nn.LayerNorm(embedDim),
      nn.Linear(embedDim, numClasses)
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    r'''
    Execute ``forward``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.

    Returns:
      the result of `classifier(...)`.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchTabularModelsZoo import AutoIntModel

      # Execute ``forward``.
      instance = AutoIntModel(
      inputSize=256,
      numClasses=2,
      )

      result = instance(x=torch.zeros(2, 4))
      print(result)

    '''

    # Expects x: Tensor of shape (batch_size, inputSize).
    # Returns logits: Tensor of shape (batch_size, numClasses).
    # Ensure input is float tensor.
    x = x.float()
    # Embed each feature: (batch, inputSize, 1) -> (batch, inputSize, embedDim).
    x = x.unsqueeze(-1)
    h = self.featureEmbed(x)
    # Add positional encoding for feature order awareness.
    h = h + self.posEmbed
    # Apply attention interaction layers sequentially.
    for layer in self.attentionLayers:
      h = layer(h)
    # Global average pool over feature positions.
    h = h.mean(dim=1)
    # Apply classification head and return logits.
    return self.classifier(h)


class SAINTIntersampleAttention(nn.Module):
  r'''
  Intersample attention module for batch-level feature refinement.

  Computes attention across samples in a batch to enable
  few-shot generalization and context-aware representations.

  Parameters:
    embedDim (int): Embedding dimension per feature token.
    numHeads (int): Number of attention heads.
    dropout (float): Dropout probability after attention.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.PyTorchTabularModelsZoo import SAINTIntersampleAttention

    # Intersample attention module for batch-level feature refinement.
    instance = SAINTIntersampleAttention(
      embedDim=3,
      numHeads=2,
    )

    result = instance(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(self, embedDim: int, numHeads: int, dropout: float = 0.1):
    r'''
    Initialize the instance.

    Parameters:
      embedDim (int): Value supplied by the caller.
      numHeads (int): Value supplied by the caller.
      dropout (float, Optional): Value supplied by the caller. Default is 0.1.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import SAINTIntersampleAttention

      # Initialize the saint intersample attention instance.
      instance = SAINTIntersampleAttention(embedDim=1, numHeads=1)
      print(instance)

    '''
    # Validate attention parameters.
    if (embedDim % numHeads != 0):
      raise ValueError(f"embedDim {embedDim} must be divisible by numHeads {numHeads}")
    # Call superclass constructor.
    super(SAINTIntersampleAttention, self).__init__()
    self.embedDim = embedDim
    self.numHeads = numHeads
    self.headDim = embedDim // numHeads
    # Linear projections for intersample attention.
    self.qProj = nn.Linear(embedDim, embedDim)
    self.kProj = nn.Linear(embedDim, embedDim)
    self.vProj = nn.Linear(embedDim, embedDim)
    self.outProj = nn.Linear(embedDim, embedDim)
    self.norm = nn.LayerNorm(embedDim)
    self.dropout = nn.Dropout(dropout)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    r'''
    Execute ``forward``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.

    Returns:
      the value of `out`.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchTabularModelsZoo import SAINTIntersampleAttention

      # Execute ``forward``.
      instance = SAINTIntersampleAttention(
      embedDim=3,
      numHeads=2,
      )

      result = instance(x=torch.zeros(2, 4))
      print(result)

    '''

    # Expects x: Tensor of shape (batch_size, numFeatures, embedDim).
    # Returns: Tensor of shape (batch_size, numFeatures, embedDim).
    batchSize, numFeatures, _ = x.shape
    # Transpose to compute attention across batch dimension.
    # Reshape: (batch, features, embedDim) -> (features, batch, embedDim).
    xT = x.transpose(0, 1)
    # Compute projections for intersample attention.
    q = self.qProj(xT)
    k = self.kProj(xT)
    v = self.vProj(xT)
    # Reshape for multi-head: (features, heads, batch, headDim).
    q = q.view(numFeatures, batchSize, self.numHeads, self.headDim).transpose(1, 2)
    k = k.view(numFeatures, batchSize, self.numHeads, self.headDim).transpose(1, 2)
    v = v.view(numFeatures, batchSize, self.numHeads, self.headDim).transpose(1, 2)
    # Compute scaled dot-product attention across samples.
    scores = torch.matmul(q, k.transpose(-2, -1)) / (self.headDim ** 0.5)
    attnWeights = F.softmax(scores, dim=-1)
    attnWeights = self.dropout(attnWeights)
    # Apply attention and reshape back.
    context = torch.matmul(attnWeights, v)
    context = context.transpose(1, 2).contiguous().view(numFeatures, batchSize, self.embedDim)
    out = self.outProj(context)
    # Transpose back to (batch, features, embedDim).
    out = out.transpose(0, 1)
    # Apply residual connection and normalization.
    out = self.norm(x + out)
    # Return intersample-refined representations.
    return out


class SAINTModel(nn.Module):
  r'''
  SAINT: Self-Attention and Intersample Attention Transformer.

  Combines intra-sample feature attention with inter-sample
  attention across the batch for few-shot generalization.

  Parameters:
    inputSize (int): Number of input features.
    numClasses (int): Number of output classes.
    embedDim (int): Token embedding dimension.
    numHeads (int): Number of attention heads.
    numFeatureLayers (int): Number of intra-sample attention layers.
    numIntersampleLayers (int): Number of inter-sample attention layers.
    useIntersampleAttention (bool): Enable batch-level attention.
    dropout (float): Dropout probability in attention layers.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.PyTorchTabularModelsZoo import SAINTModel

    # SAINT: Self-Attention and Intersample Attention Transformer.
    instance = SAINTModel(
      inputSize=256,
      numClasses=2,
    )

    result = instance(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(
    self, inputSize: int, numClasses: int, embedDim: int = 32,
    numHeads: int = 2, numFeatureLayers: int = 2, numIntersampleLayers: int = 1,
    useIntersampleAttention: bool = True, dropout: float = 0.1
  ):
    r'''
    Initialize the instance.

    Parameters:
      inputSize (int): Value supplied by the caller.
      numClasses (int): Value supplied by the caller.
      embedDim (int, Optional): Value supplied by the caller. Default is 32.
      numHeads (int, Optional): Value supplied by the caller. Default is 2.
      numFeatureLayers (int, Optional): Value supplied by the caller. Default is 2.
      numIntersampleLayers (int, Optional): Value supplied by the caller. Default is 1.
      useIntersampleAttention (bool, Optional): Value supplied by the caller. Default is True.
      dropout (float, Optional): Value supplied by the caller. Default is 0.1.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import SAINTModel

      # Initialize the saint model instance.
      instance = SAINTModel(inputSize=1, numClasses=1)
      print(instance)

    '''
    # Validate input parameters.
    if (inputSize <= 0):
      raise ValueError(f"inputSize must be positive, got {inputSize}")
    if (numClasses < 1):
      raise ValueError(f"numClasses must be at least 1, got {numClasses}")
    # Call superclass constructor.
    super(SAINTModel, self).__init__()
    # Embed each feature independently.
    self.featureEmbed = nn.Linear(1, embedDim)
    self.posEmbed = nn.Parameter(torch.randn(1, inputSize, embedDim) * 0.02)
    # Intra-sample feature attention layers.
    self.featureAttention = nn.ModuleList()
    for _ in range(numFeatureLayers):
      self.featureAttention.append(AutoIntAttentionLayer(embedDim, numHeads, dropout=dropout))
    # Intersample attention layers (optional).
    self.useIntersample = useIntersampleAttention
    if (useIntersampleAttention):
      self.intersampleAttention = nn.ModuleList()
      for _ in range(numIntersampleLayers):
        self.intersampleAttention.append(SAINTIntersampleAttention(embedDim, numHeads, dropout=dropout))
    # Classification head.
    self.classifier = nn.Sequential(
      nn.LayerNorm(embedDim),
      nn.Linear(embedDim, numClasses)
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    r'''
    Execute ``forward``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.

    Returns:
      the result of `classifier(...)`.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchTabularModelsZoo import SAINTModel

      # Execute ``forward``.
      instance = SAINTModel(
      inputSize=256,
      numClasses=2,
      )

      result = instance(x=torch.zeros(2, 4))
      print(result)

    '''

    # Expects x: Tensor of shape (batch_size, inputSize).
    # Returns logits: Tensor of shape (batch_size, numClasses).
    # Ensure input is float tensor.
    x = x.float()
    # Embed features: (batch, inputSize, 1) -> (batch, inputSize, embedDim).
    x = x.unsqueeze(-1)
    h = self.featureEmbed(x)
    h = h + self.posEmbed
    # Apply intra-sample feature attention.
    for layer in self.featureAttention:
      h = layer(h)
    # Apply intersample attention if enabled.
    if (self.useIntersample):
      for layer in self.intersampleAttention:
        h = layer(h)
    # Global average pool over features.
    h = h.mean(dim=1)
    # Apply classification head.
    return self.classifier(h)


class ShapeFunctionNet(nn.Module):
  r'''
  Small subnetwork that processes a single feature for additive modeling.

  Parameters:
    hiddenSize (int): Hidden dimension of the shape function network.
    outputDim (int): Output dimension (typically 1 for additive models).
    dropout (float): Dropout probability.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.PyTorchTabularModelsZoo import ShapeFunctionNet

    # Small subnetwork that processes a single feature for additive modeling.
    instance = ShapeFunctionNet(hiddenSize=1)

    result = instance(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(self, hiddenSize: int, outputDim: int = 1, dropout: float = 0.1):
    r'''
    Initialize the instance.

    Parameters:
      hiddenSize (int): Value supplied by the caller.
      outputDim (int, Optional): Value supplied by the caller. Default is 1.
      dropout (float, Optional): Value supplied by the caller. Default is 0.1.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import ShapeFunctionNet

      # Initialize the shape function net instance.
      instance = ShapeFunctionNet(hiddenSize=1)
      print(instance)

    '''
    # Validate dimensions.
    if (hiddenSize <= 0 or outputDim <= 0):
      raise ValueError(f"Dimensions must be positive, got hidden={hiddenSize}, out={outputDim}")
    # Call superclass constructor.
    super(ShapeFunctionNet, self).__init__()
    # Build shape function subnetwork.
    self.net = nn.Sequential(
      nn.Linear(1, hiddenSize),
      nn.ReLU(),
      nn.Dropout(dropout),
      nn.Linear(hiddenSize, hiddenSize),
      nn.ReLU(),
      nn.Linear(hiddenSize, outputDim)
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    r'''
    Execute ``forward``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.

    Returns:
      the result of `net(...)`.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchTabularModelsZoo import ShapeFunctionNet

      # Execute ``forward``.
      instance = ShapeFunctionNet(hiddenSize=1)

      result = instance(x=torch.zeros(2, 4))
      print(result)

    '''

    # Expects x: Tensor of shape (batch_size, 1).
    # Returns: Tensor of shape (batch_size, outputDim).
    return self.net(x)


class NeuralAdditiveModel(nn.Module):
  r'''
  Interpretable neural additive model for tabular data.

  Each feature is processed by an independent subnetwork;
  outputs are summed for final prediction enabling interpretability.

  Parameters:
    inputSize (int): Number of input features.
    numClasses (int): Number of output classes.
    shapeFunctionHidden (int): Hidden size per feature subnetwork.
    dropout (float): Dropout probability in shape functions.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.PyTorchTabularModelsZoo import NeuralAdditiveModel

    # Interpretable neural additive model for tabular data.
    instance = NeuralAdditiveModel(
      inputSize=256,
      numClasses=2,
    )

    result = instance(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(self, inputSize: int, numClasses: int, shapeFunctionHidden: int = 32, dropout: float = 0.1):
    r'''
    Initialize the instance.

    Parameters:
      inputSize (int): Value supplied by the caller.
      numClasses (int): Value supplied by the caller.
      shapeFunctionHidden (int, Optional): Value supplied by the caller. Default is 32.
      dropout (float, Optional): Value supplied by the caller. Default is 0.1.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import NeuralAdditiveModel

      # Initialize the neural additive model instance.
      instance = NeuralAdditiveModel(inputSize=1, numClasses=1)
      print(instance)

    '''
    # Validate input parameters.
    if (inputSize <= 0):
      raise ValueError(f"inputSize must be positive, got {inputSize}")
    if (numClasses < 1):
      raise ValueError(f"numClasses must be at least 1, got {numClasses}")
    # Call superclass constructor.
    super(NeuralAdditiveModel, self).__init__()
    # Store input size for reference.
    self.inputSize = inputSize
    self.numClasses = numClasses
    # Create independent shape function for each feature.
    self.shapeFunctions = nn.ModuleList()
    for _ in range(inputSize):
      self.shapeFunctions.append(ShapeFunctionNet(shapeFunctionHidden, outputDim=numClasses, dropout=dropout))
    # Optional bias term for the additive model.
    self.bias = nn.Parameter(torch.zeros(numClasses))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    r'''
    Execute ``forward``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.

    Returns:
      a computed value.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchTabularModelsZoo import NeuralAdditiveModel

      # Execute ``forward``.
      instance = NeuralAdditiveModel(
      inputSize=256,
      numClasses=2,
      )

      result = instance(x=torch.zeros(2, 4))
      print(result)

    '''

    # Expects x: Tensor of shape (batch_size, inputSize).
    # Returns logits: Tensor of shape (batch_size, numClasses).
    # Ensure input is float tensor.
    x = x.float()
    # Initialize output logits accumulator.
    batchSize = x.size(0)
    logits = torch.zeros(batchSize, self.numClasses, device=x.device)
    # Process each feature through its shape function and accumulate.
    for i in range(self.inputSize):
      # Extract single feature column: (batch, 1).
      featureCol = x[:, i:i + 1]
      # Compute shape function output: (batch, numClasses).
      contribution = self.shapeFunctions[i](featureCol)
      # Accumulate additive contribution.
      logits = logits + contribution
    # Add bias term and return final logits.
    return logits + self.bias


class CrossLayer(nn.Module):
  r'''
  Cross network layer for explicit polynomial feature crossing.

  Implements: x_{l+1} = x_0 * (x_l^T * w_l + b_l) + x_l
  where x_0 is the original input and w_l, b_l are learned parameters.

  Parameters:
    inputSize (int): Number of input features (must match original input).

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.PyTorchTabularModelsZoo import CrossLayer

    # Cross network layer for explicit polynomial feature crossing.
    instance = CrossLayer(inputSize=256)

    result = instance(
      x0=torch.zeros(2, 4),
      xl=torch.zeros(2, 4),
    )
    print(result)

  '''

  def __init__(self, inputSize: int):
    r'''
    Initialize the instance.

    Parameters:
      inputSize (int): Value supplied by the caller.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import CrossLayer

      # Initialize the cross layer instance.
      instance = CrossLayer(inputSize=1)
      print(instance)

    '''
    # Validate input size.
    if (inputSize <= 0):
      raise ValueError(f"inputSize must be positive, got {inputSize}")
    # Call superclass constructor.
    super(CrossLayer, self).__init__()
    # Store input size for cross product computation.
    self.inputSize = inputSize
    # Learnable weight and bias for crossing transformation.
    self.weight = nn.Parameter(torch.randn(inputSize, 1) * 0.01)
    self.bias = nn.Parameter(torch.zeros(inputSize, 1))

  def forward(self, x0: torch.Tensor, xl: torch.Tensor) -> torch.Tensor:
    r'''
    Execute ``forward``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x0 (object): Required.
      xl (object): Required.

    Returns:
      a computed value.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchTabularModelsZoo import CrossLayer

      # Execute ``forward``.
      instance = CrossLayer(inputSize=256)

      result = instance(
      x0=torch.zeros(2, 4),
      xl=torch.zeros(2, 4),
      )
      print(result)

    '''

    # Expects x0: Original input (batch, inputSize).
    # Expects xl: Current layer output (batch, inputSize).
    # Returns: Crossed output (batch, inputSize).
    # Compute outer product term: xl^T * w -> (batch, 1).
    crossTerm = torch.matmul(xl, self.weight)
    # Apply bias and multiply by original input.
    crossOut = x0 * (crossTerm + self.bias.transpose(0, 1))
    # Add residual connection from current layer.
    return crossOut + xl


class DeepCrossNetwork(nn.Module):
  r'''
  Deep Cross Network for explicit low- and high-order feature crossing.

  Combines a cross network (polynomial feature interactions) with
  a deep network (non-linear transformations) in parallel.

  Parameters:
    inputSize (int): Number of input features.
    numClasses (int): Number of output classes.
    crossLayers (int): Number of cross network layers.
    deepHiddenSizes (list[int]): Hidden sizes for deep network branch.
    dropout (float): Dropout probability in deep network.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.PyTorchTabularModelsZoo import DeepCrossNetwork

    # Deep Cross Network for explicit low- and high-order feature crossing.
    instance = DeepCrossNetwork(
      inputSize=256,
      numClasses=2,
    )

    result = instance(x=torch.zeros(2, 4))
    print(result)

  '''

  def __init__(
    self, inputSize: int, numClasses: int, crossLayers: int = 3,
    deepHiddenSizes=None, dropout: float = 0.2
  ):
    r'''
    Initialize the instance.

    Parameters:
      inputSize (int): Value supplied by the caller.
      numClasses (int): Value supplied by the caller.
      crossLayers (int, Optional): Value supplied by the caller. Default is 3.
      deepHiddenSizes (Any, Optional): Value supplied by the caller. Default is None.
      dropout (float, Optional): Value supplied by the caller. Default is 0.2.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import DeepCrossNetwork

      # Initialize the deep cross network instance.
      instance = DeepCrossNetwork(inputSize=1, numClasses=1)
      print(instance)

    '''
    # Validate input parameters.
    if (inputSize <= 0):
      raise ValueError(f"inputSize must be positive, got {inputSize}")
    if (numClasses < 1):
      raise ValueError(f"numClasses must be at least 1, got {numClasses}")
    # Call superclass constructor.
    super(DeepCrossNetwork, self).__init__()
    # Set default deep network hidden sizes.
    if (deepHiddenSizes is None):
      deepHiddenSizes = [256, 128]
    # Build cross network stack.
    self.crossLayers = nn.ModuleList()
    for _ in range(crossLayers):
      self.crossLayers.append(CrossLayer(inputSize))
    # Build deep network branch.
    deepLayers = []
    currSize = inputSize
    for h in deepHiddenSizes:
      deepLayers.append(nn.Linear(currSize, h))
      deepLayers.append(nn.ReLU())
      deepLayers.append(nn.Dropout(dropout))
      currSize = h
    self.deepNet = nn.Sequential(*deepLayers)
    # Final concatenation and classification layer.
    self.classifier = nn.Linear(inputSize + currSize, numClasses)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    r'''
    Execute ``forward``.

    This helper performs one focused task used by the package's pipelines.

    Parameters:
      x (object): Required.

    Returns:
      the result of `classifier(...)`.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchTabularModelsZoo import DeepCrossNetwork

      # Execute ``forward``.
      instance = DeepCrossNetwork(
      inputSize=256,
      numClasses=2,
      )

      result = instance(x=torch.zeros(2, 4))
      print(result)

    '''

    # Expects x: Tensor of shape (batch_size, inputSize).
    # Returns logits: Tensor of shape (batch_size, numClasses).
    # Ensure input is float tensor.
    x = x.float()
    # Store original input for cross network.
    x0 = x
    # Apply cross network layers sequentially.
    xCross = x0
    for layer in self.crossLayers:
      xCross = layer(x0, xCross)
    # Apply deep network branch.
    xDeep = self.deepNet(x)
    # Concatenate cross and deep representations.
    combined = torch.cat([xCross, xDeep], dim=1)
    # Apply final classification layer.
    return self.classifier(combined)


class HierarchicalMultiTaskHead(nn.Module):
  r'''
  Multi-task classification head over a hierarchy of label levels.

  Each level has its own linear classifier applied to the same shared
  representation. The per-level loss weights are stored as buffers so
  they move with the module across devices.

  Parameters:
    inputDim (int): Dimension of the incoming shared representation.
    hierarchySpec (list of dict): Each dict must contain the keys "Name", "NumClasses", and "Alpha" (the per-level task weight).
    dropout (float): Dropout probability applied before each classifier.

  Examples
  --------
  .. code-block:: python

    from HMB.PyTorchTabularModelsZoo import HierarchicalMultiTaskHead

    # Instantiate a shared backbone from the zoo.
    sharedBackbone = GetModel("TabTransformerModel", inputSize=100, numClasses=2)

    # Define a hierarchy specification.
    hierarchySpecification = [
      {"Name": "Anomaly", "NumClasses": 2, "Alpha": 1.0},
      {"Name": "AttackFamily", "NumClasses": 5, "Alpha": 0.5},
      {"Name": "SocTriage", "NumClasses": 3, "Alpha": 0.5}
    ]
    # Instantiate the hierarchical multi-task head.
    multiTaskHead = HierarchicalMultiTaskHead(inputDim=100, hierarchySpec=hierarchySpecification, dropout=0.1)
    # Define a batch of input data.
    inputBatch = torch.randn(32, 100)  # Batch of 32 samples.
    # Forward pass through the shared backbone to get shared embeddings.
    sharedEmbeddings = sharedBackbone(inputBatch)
    # Forward pass through the multi-task head to get per-level logits.
    outputDict = multiTaskHead(sharedEmbeddings)
    # Define ground truth labels for each level.
    labelDict = {
      "Anomaly": torch.randint(0, 2, (32,)),
      "AttackFamily": torch.randint(0, 5, (32,)),
      "SocTriage": torch.randint(0, 3, (32,))
    }
    # Compute the hierarchical loss.
    totalLoss = multiTaskHead.ComputeHierarchicalLoss(outputDict, labelDict)

  '''

  def __init__(self, inputDim: int, hierarchySpec: list[dict], dropout: float = 0.1):
    r'''
    Initialize the per-level linear classifiers and buffers.

    Parameters:
      inputDim (int): Dimension of the incoming shared representation.
      hierarchySpec (list of dict): Each dict must contain the keys "Name", "NumClasses", and "Alpha" (the per-level task weight).
      dropout (float): Dropout probability applied before each classifier.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import HierarchicalMultiTaskHead

      # Initialize the per-level linear classifiers and buffers.
      instance = HierarchicalMultiTaskHead(
      inputDim=1,
      hierarchySpec=[1, 2, 3],
      )

    '''

    # Call the parent constructor.
    super(HierarchicalMultiTaskHead, self).__init__()
    # Store the hierarchy specification.
    self.hierarchySpec = hierarchySpec
    # Build a dropout layer.
    self.dropoutLayer = nn.Dropout(p=dropout)
    # Build a ModuleDict of linear heads keyed by level name.
    self.heads = nn.ModuleDict()
    # Iterate over each level in the hierarchy.
    for spec in hierarchySpec:
      # Extract the level name.
      levelName = spec["Name"]
      # Extract the number of classes.
      numClasses = spec["NumClasses"]
      # Build a linear classifier.
      self.heads[levelName] = nn.Linear(inputDim, numClasses)
    # Build a tensor of per-level task weights.
    alphaTensor = torch.tensor([spec["Alpha"] for spec in hierarchySpec], dtype=torch.float32)
    # Register the buffer so it moves with the module.
    self.registerBuffer("AlphaWeights", alphaTensor)

  def forward(self, sharedEmbedding: torch.Tensor) -> dict[str, torch.Tensor]:
    r'''
    Compute per-level logits from the shared representation.

    Parameters:
      sharedEmbedding (torch.Tensor): Tensor of shape (batch_size, inputDim).

    Returns:
      dict[str, torch.Tensor]: Dictionary mapping level names to logits tensors.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchTabularModelsZoo import HierarchicalMultiTaskHead

      # Compute per-level logits from the shared representation.
      instance = HierarchicalMultiTaskHead(
      inputDim=1,
      hierarchySpec=[1, 2, 3],
      )

      result = instance(sharedEmbedding=torch.zeros(2, 4))
      print(result)

    '''

    # Apply dropout to the shared representation.
    droppedEmbedding = self.dropoutLayer(sharedEmbedding)
    # Initialize the output dictionary.
    outputDict = {}
    # Iterate over the hierarchy specification.
    for i, spec in enumerate(self.hierarchySpec):
      # Extract the level name.
      levelName = spec["Name"]
      # Compute the logits for this level.
      logits = self.heads[levelName](droppedEmbedding)
      # Store in the output dictionary.
      outputDict[levelName] = logits
    # Return the output dictionary.
    return outputDict

  def ComputeHierarchicalLoss(self, outputDict: dict[str, torch.Tensor],
                              labelDict: dict[str, torch.Tensor]) -> torch.Tensor:
    r'''
    Compute the weighted hierarchical cross-entropy loss.

    Parameters:
      outputDict (dict): Dictionary of logits per level.
      labelDict (dict): Dictionary of ground truth labels per level.

    Returns:
      torch.Tensor: Scalar tensor representing the total weighted loss.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchTabularModelsZoo import HierarchicalMultiTaskHead

      # Compute the weighted hierarchical cross-entropy loss.
      instance = HierarchicalMultiTaskHead(
      inputDim=1,
      hierarchySpec=[1, 2, 3],
      )

      result = instance.ComputeHierarchicalLoss(
      outputDict=torch.zeros(2, 4),
      labelDict=torch.zeros(2, 4),
      )
      print(result)

    '''

    # Initialize the total loss.
    totalLoss = torch.zeros(1, device=next(self.parameters()).device)
    # Iterate over the hierarchy specification.
    for i, spec in enumerate(self.hierarchySpec):
      # Extract the level name.
      levelName = spec["Name"]
      # Extract the per-level weight.
      alpha = self.AlphaWeights[i]
      # Extract the logits.
      logits = outputDict[levelName]
      # Extract the labels.
      labels = labelDict[levelName]
      # Compute the cross-entropy for this level.
      ceLoss = F.cross_entropy(logits, labels)
      # Add the weighted loss to the total.
      totalLoss = totalLoss + alpha * ceLoss
    # Return the scalar loss.
    return totalLoss.squeeze()


class AttentionFusionGate(nn.Module):
  r'''
  Attention-gated fusion of K branch embeddings.

  The gate is computed by an MLP over the concatenated branch
  embeddings; a sigmoid activation produces per-dim gates that
  multiplicatively modulate the concatenated features.

  Parameters:
    branchDims (list[int]): Dimensionality of each branch embedding.
    hiddenDim (int): Internal MLP dimension.

  Examples
  --------
  .. code-block:: python

    from HMB.PyTorchTabularModelsZoo import AttentionFusionGate

    # Instantiate a gate for 3 branches with dimensions 10, 20, and 30, and a hidden dimension of 50.
    gate = AttentionFusionGate(branchDims=[10, 20, 30], hiddenDim=50)

    # Create dummy branch embeddings for testing.
    batchSize = 32
    branch1Features = torch.randn(batchSize, 10)  # Branch 1 embedding.
    branch2Features = torch.randn(batchSize, 20)  # Branch 2 embedding.
    branch3Features = torch.randn(batchSize, 30)  # Branch 3 embedding.

    # Forward pass through the attention fusion gate.
    fusedTensor, gateWeights = gate([branch1Features, branch2Features, branch3Features])

    # Check the shapes of the outputs.
    print(f"Fused tensor shape: {fusedTensor.shape}")  # Expected: (32, 60).
    print(f"Gate weights shape: {gateWeights.shape}")  # Expected: (32, 60).

  '''

  def __init__(self, branchDims: list[int], hiddenDim: int):
    r'''
    Initialize the gate MLP.

    Parameters:
      branchDims (list[int]): Per-branch embedding dimensions.
      hiddenDim (int): MLP hidden dimension.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import AttentionFusionGate

      # Initialize the gate MLP.
      instance = AttentionFusionGate(
      branchDims=[1, 2, 3],
      hiddenDim=3,
      )

    '''

    # Call the parent constructor.
    super(AttentionFusionGate, self).__init__()
    # Store the per-branch dimensions.
    self.branchDims = branchDims
    # Compute the total concatenated dimension.
    self.totalDim = sum(branchDims)
    # Build the gate MLP.
    self.gateMlp = nn.Sequential(
      # First linear layer.
      nn.Linear(self.totalDim, hiddenDim),
      # ReLU activation.
      nn.ReLU(),
      # Second linear layer.
      nn.Linear(hiddenDim, self.totalDim),
      # Sigmoid gate.
      nn.Sigmoid(),
    )

  def forward(self, branchEmbeddings: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    r'''
    Fuse branch embeddings through an attention gate.

    Parameters:
      branchEmbeddings (list[torch.Tensor]): Each tensor has shape (batchSize, branchDim_i).

    Returns:
      tuple[torch.Tensor, torch.Tensor]: Tuple of (fusedTensor, gateWeights) where fusedTensor
      has shape (batchSize, totalDim) and gateWeights has shape (batchSize, totalDim).

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchTabularModelsZoo import AttentionFusionGate

      # Fuse branch embeddings through an attention gate.
      instance = AttentionFusionGate(
      branchDims=[1, 2, 3],
      hiddenDim=3,
      )

      result = instance(branchEmbeddings=torch.zeros(2, 4))
      print(result)

    '''

    # Concatenate the branch embeddings.
    concatenated = torch.cat(branchEmbeddings, dim=1)
    # Compute the gate weights.
    gateWeights = self.gateMlp(concatenated)
    # Apply the gate multiplicatively.
    gatedFeatures = gateWeights * concatenated
    # Return the fused tensor and the weights.
    return (gatedFeatures, gateWeights)


def GetModel(name: str, inputSize: int, numClasses: int) -> nn.Module:
  r'''
  Factory that returns a model instance by its CamelCase name key.

  Parameters:
    name (str): CamelCase model identifier string.
    inputSize (int): Number of input features for the model.
    numClasses (int): Number of output classes for classification models.

  Returns:
    torch.nn.Module: The instantiated model. (A PyTorch module ready for training.)

  Examples
  --------
  .. code-block:: python

    from HMB.PyTorchTabularModelsZoo import GetModel

    # Factory that returns a model instance by its CamelCase name key.
    result = GetModel(
      name="example",
      inputSize=256,
      numClasses=2,
    )
    print(result)

  '''

  # Select and instantiate a model by its CamelCase name key.
  if (name == "MLPModel"):
    return MLPModel(inputSize, numClasses)
  if (name == "TCNModel"):
    return TCNModel(inputSize, numClasses)
  if (name == "TabTransformerModel"):
    return TabTransformerModel(inputSize, numClasses)
  if (name == "FTTransformer"):
    return FTTransformerModel(inputSize, numClasses)
  if (name == "GANDALF"):
    return GANDALFModel(inputSize, numClasses)
  if (name == "HybridCNNTransformer"):
    return HybridCNNTransformerModel(inputSize, numClasses)
  if (name == "VAEAnomalyDetector"):
    return VAEAnomalyDetector(inputSize)
  if (name == "ContrastiveEncoder"):
    return ContrastiveEncoder(inputSize)
  if (name == "VAEClassifier"):
    return VAEClassifier(inputSize, numClasses)
  if (name == "ContrastiveClassifier"):
    return ContrastiveClassifier(inputSize, numClasses)
  if (name == "GNNModel"):
    return GNNModel(inputSize, numClasses)
  if (name == "ResNetTabular"):
    return ResNetTabularModel(inputSize, numClasses)
  if (name == "AutoInt"):
    return AutoIntModel(inputSize, numClasses)
  if (name == "SAINT"):
    return SAINTModel(inputSize, numClasses)
  if (name == "NeuralAdditive"):
    return NeuralAdditiveModel(inputSize, numClasses)
  if (name == "DeepCross"):
    return DeepCrossNetwork(inputSize, numClasses)
  if (name == "ResidualCNN1D"):
    return ResidualCNN1DModel(inputSize, numClasses)
  if (name in ("LSTM", "LSTMClassifier")):
    return LSTMClassifierModel(inputSize, numClasses, cellType="LSTM")
  if (name in ("GRU", "GRUClassifier")):
    return LSTMClassifierModel(inputSize, numClasses, cellType="GRU")
  if (name in ("BiLSTM", "BiLSTMClassifier")):
    return LSTMClassifierModel(inputSize, numClasses, cellType="LSTM", bidirectional=True)
  if (name in ("SimpleRNN", "RNNClassifier")):
    return LSTMClassifierModel(inputSize, numClasses, cellType="SimpleRNN", bidirectional=False)
  # Fallback to MLPModel when name not recognized.
  return MLPModel(inputSize, numClasses)


class ResidualCNN1DModel(nn.Module):
  r'''
  1-D residual convolutional network for tabular feature vectors.

  The input row is treated as a one-channel 1-D signal: a Conv1d projection
  lifts it to ``numChannels`` channels, a stack of ``numBlocks`` residual
  blocks (two Conv1d + BatchNorm + ReLU layers with an additive skip) refines
  the representation, and a global average pool collapses the feature axis
  into a fixed-width embedding consumed by the classification head. The
  architecture is the tabular counterpart of a 1-D ResNet and complements the
  MLP/transformer families of the zoo on wide, locally-correlated feature
  layouts (adjacent sensor channels, one-hot blocks, spectral bands).

  An optional contrastive projection head (``ForwardEmbed``) exposes the
  pooled representation for supervised-contrastive objectives; the lazy
  input-dimension build defers layer construction to the first forward pass
  so the model can be instantiated before the feature count is known.

  Parameters:
    inputSize (int): Number of input features (the 1-D signal length).
    numClasses (int): Number of output classes.
    numChannels (int, optional): Convolutional channel width.
      Default is 32.
    numBlocks (int, optional): Number of residual blocks.
      Default is 3.
    dropout (float, optional): Dropout applied to the pooled representation.
      Default is 0.1.
    embeddingDim (int, optional): Width of the contrastive projection head.
      Default is 64.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.PyTorchTabularModelsZoo import GetModel

    # A tabular row of 64 features classified into 5 classes.
    model = GetModel("ResidualCNN1D", inputSize=64, numClasses=5)
    x = torch.randn(16, 64)
    print(model(x).shape)          # (16, 5) logits.
    print(model.ForwardEmbed(x).shape)  # (16, 64) contrastive embeddings.

  '''

  def __init__(self, inputSize, numClasses, numChannels=32, numBlocks=3, dropout=0.1, embeddingDim=64):
    r'''
    Initialize the instance.

    Parameters:
      inputSize (Any): Value supplied by the caller.
      numClasses (Any): Value supplied by the caller.
      numChannels (Any, Optional): Value supplied by the caller. Default is 32.
      numBlocks (Any, Optional): Value supplied by the caller. Default is 3.
      dropout (Any, Optional): Value supplied by the caller. Default is 0.1.
      embeddingDim (Any, Optional): Value supplied by the caller. Default is 64.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import ResidualCNN1DModel

      # Initialize the residual cnn 1 d model instance.
      instance = ResidualCNN1DModel(inputSize=1, numClasses=1)
      print(instance)

    '''
    # Call the parent constructor.
    super().__init__()
    # Store the input width.
    self.inputSize = inputSize
    # Store the class count.
    self.numClasses = numClasses
    # Store the channel width.
    self.numChannels = numChannels
    # Store the block count.
    self.numBlocks = numBlocks
    # Store the dropout rate.
    self.dropout = dropout
    # Store the embedding width.
    self.embeddingDim = embeddingDim
    # Build the input projection layer.
    self.inputProj = nn.Conv1d(1, numChannels, kernel_size=3, padding=1)
    # Build the residual blocks.
    blocks = []
    # Iterate over the block count.
    for _ in range(numBlocks):
      # Append one residual block.
      blocks.append(self._MakeBlock(numChannels))
    # Store the sequential block stack.
    self.blocks = nn.Sequential(*blocks)
    # Build the global pooling layer.
    self.globalPool = nn.AdaptiveAvgPool1d(1)
    # Build the dropout layer.
    self.drop = nn.Dropout(dropout)
    # Build the classification head.
    self.classHead = nn.Linear(numChannels, numClasses)
    # Build the contrastive projection head.
    self.projHead = nn.Linear(numChannels, embeddingDim)

  def _MakeBlock(self, channels):
    r'''
    Build the residual transformation as a sequential stack.

    Parameters:
      channels (Any): Value supplied by the caller.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import ResidualCNN1DModel

      # Build the residual transformation as a sequential stack.
      instance = ResidualCNN1DModel()
      result = instance._MakeBlock(channels=None)
      print(result)

    '''
    # Build the residual transformation as a sequential stack.
    return nn.Sequential(
      nn.Conv1d(channels, channels, kernel_size=3, padding=1),
      nn.BatchNorm1d(channels),
      nn.ReLU(),
      nn.Conv1d(channels, channels, kernel_size=3, padding=1),
      nn.BatchNorm1d(channels),
      nn.ReLU(),
    )

  def ForwardFeatures(self, x):
    r'''
    Project the input row into the channel space.

    Parameters:
      x (Any): Value supplied by the caller.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import ResidualCNN1DModel

      # Project the input row into the channel space.
      instance = ResidualCNN1DModel()
      result = instance.ForwardFeatures(x=None)
      print(result)

    '''
    # Project the input row into the channel space.
    h = self.inputProj(x.unsqueeze(1))
    # Iterate over the residual blocks with additive skips.
    for block in self.blocks:
      # Apply the block and add the skip connection.
      h = block(h) + h
    # Collapse the feature axis with a global pool.
    return self.globalPool(h).squeeze(-1)

  def forward(self, x):
    r'''
    Compute the pooled representation.

    Parameters:
      x (Any): Value supplied by the caller.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import ResidualCNN1DModel

      # Compute the pooled representation.
      instance = ResidualCNN1DModel()
      result = instance.forward(x=None)
      print(result)

    '''
    # Compute the pooled representation.
    h = self.ForwardFeatures(x)
    # Apply dropout to the pooled representation.
    h = self.drop(h)
    # Return the class logits.
    return self.classHead(h)

  def ForwardEmbed(self, x):
    r'''
    Compute the pooled representation.

    Parameters:
      x (Any): Value supplied by the caller.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import ResidualCNN1DModel

      # Compute the pooled representation.
      instance = ResidualCNN1DModel()
      result = instance.ForwardEmbed(x=None)
      print(result)

    '''
    # Compute the pooled representation.
    h = self.ForwardFeatures(x)
    # Return the projection head output for contrastive objectives.
    return self.projHead(h)


class LSTMClassifierModel(nn.Module):
  r'''
  Recurrent (LSTM/GRU/BiLSTM) sequence classifier for windowed multivariate signals.

  The input is a batch of windows of shape (batch, steps, features) as produced
  by sequence windowing utilities. The stack of recurrent layers (bidirectional
  when requested) processes the temporal axis; the final hidden state feeds a
  batch-norm + dropout + dense classification head. This fills the package's
  recurrent-model gap: until now the tabular zoo contained only 2-D-input
  architectures (MLP, TCN, transformers) with no sequence models.

  Parameters:
    inputSize (int): Number of features per time step.
    numClasses (int): Number of output classes.
    cellType (str, optional): "LSTM", "GRU", or "SimpleRNN".
      Default is "LSTM".
    hiddenSize (int, optional): Width of the recurrent hidden state.
      Default is 128.
    numLayers (int, optional): Number of stacked recurrent layers.
      Default is 2.
    bidirectional (bool, optional): Process the window in both temporal
      directions. Default is True.
    dropout (float, optional): Dropout between recurrent layers and before the
      head. Default is 0.3.
    denseSize (int, optional): Width of the pre-classification dense layer.
      Default is 64.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.PyTorchTabularModelsZoo import GetModel

    # A windowed signal: 16 windows of 30 steps x 6 features, 3 classes.
    model = GetModel("LSTM", inputSize=6, numClasses=3)
    x = torch.randn(16, 30, 6)
    print(model(x).shape)  # (16, 3) logits.

  '''

  def __init__(self, inputSize, numClasses, cellType="LSTM", hiddenSize=128, numLayers=2, bidirectional=True,
               dropout=0.3, denseSize=64):
    r'''
    Initialize the instance.

    Parameters:
      inputSize (Any): Value supplied by the caller.
      numClasses (Any): Value supplied by the caller.
      cellType (Any, Optional): Value supplied by the caller. Default is 'LSTM'.
      hiddenSize (Any, Optional): Value supplied by the caller. Default is 128.
      numLayers (Any, Optional): Value supplied by the caller. Default is 2.
      bidirectional (Any, Optional): Value supplied by the caller. Default is True.
      dropout (Any, Optional): Value supplied by the caller. Default is 0.3.
      denseSize (Any, Optional): Value supplied by the caller. Default is 64.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import LSTMClassifierModel

      # Initialize the lstm classifier model instance.
      instance = LSTMClassifierModel(inputSize=1, numClasses=1)
      print(instance)

    '''
    # Call the parent constructor.
    super().__init__()
    # Store the input feature width.
    self.inputSize = inputSize
    # Store the class count.
    self.numClasses = numClasses
    # Normalise the cell type key.
    self.cellType = str(cellType).lower()
    # Store the hidden width.
    self.hiddenSize = hiddenSize
    # Store the layer count.
    self.numLayers = numLayers
    # Store the directionality flag.
    self.bidirectional = bidirectional
    # Resolve the recurrent cell class.
    if (self.cellType == "lstm"):
      # Select the LSTM cell.
      cellCls = nn.LSTM
    elif (self.cellType == "gru"):
      # Select the GRU cell.
      cellCls = nn.GRU
    else:
      # Fall back to the simple recurrent cell.
      cellCls = nn.RNN
    # Build the recurrent stack with inter-layer dropout.
    self.recurrent = cellCls(
      input_size=inputSize,
      hidden_size=hiddenSize,
      num_layers=numLayers,
      batch_first=True,
      bidirectional=bidirectional,
      dropout=(dropout if (numLayers > 1) else 0.0),
    )
    # Resolve the output width of the recurrent stack.
    recurrentOut = hiddenSize * (2 if (bidirectional) else 1)
    # Build the batch-norm layer of the head.
    self.batchNorm = nn.BatchNorm1d(recurrentOut)
    # Build the dropout layer of the head.
    self.drop = nn.Dropout(dropout)
    # Build the dense layer of the head.
    self.dense = nn.Linear(recurrentOut, denseSize)
    # Build the classification head.
    self.classHead = nn.Linear(denseSize, numClasses)

  def forward(self, x):
    r'''
    Run the recurrent stack over the temporal axis.

    Parameters:
      x (Any): Value supplied by the caller.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import LSTMClassifierModel

      # Run the recurrent stack over the temporal axis.
      instance = LSTMClassifierModel()
      result = instance.forward(x=None)
      print(result)

    '''
    # Run the recurrent stack over the temporal axis.
    outputs, _ = self.recurrent(x)
    # Take the final hidden state of the last layer.
    if (self.bidirectional):
      # Concatenate the last states of both directions.
      finalHidden = torch.cat([outputs[:, -1, :self.hiddenSize], outputs[:, 0, self.hiddenSize:]], dim=1)
    else:
      # Take the last temporal output.
      finalHidden = outputs[:, -1, :]
    # Normalize the pooled representation.
    h = self.batchNorm(finalHidden)
    # Apply dropout.
    h = self.drop(h)
    # Project through the dense layer.
    h = torch.relu(self.dense(h))
    # Return the class logits.
    return self.classHead(h)


if (__name__ == "__main__"):
  # Run comprehensive validation of all models.
  print("\n" + "=" * 60)
  print("PyTorchTabularModelsZoo Validation Suite...")
  print("=" * 60)
  print("Configuration: inputSize=100, numClasses=10, batchSize=32")
  print("-" * 60)

  # Define test configurations for each model.
  # Format: (modelName, inputSize, numClasses, forwardFn, expectedOutputShape, extraArgs).
  # All models tested with 100 features and 10 classes for consistency.
  testConfigs = [
    # Standard classification models.
    ("MLPModel", 100, 10, lambda m, x: m(x), (32, 10), {}),
    ("TCNModel", 100, 10, lambda m, x: m(x), (32, 10), {}),
    ("TabTransformerModel", 100, 10, lambda m, x: m(x), (32, 10), {}),
    ("FTTransformer", 100, 10, lambda m, x: m(x), (32, 10), {}),
    ("GANDALF", 100, 10, lambda m, x: m(x), (32, 10), {}),
    ("HybridCNNTransformer", 100, 10, lambda m, x: m(x), (32, 10), {}),
    # New architecture additions.
    ("ResNetTabular", 100, 10, lambda m, x: m(x), (32, 10), {}),
    ("AutoInt", 100, 10, lambda m, x: m(x), (32, 10), {}),
    ("SAINT", 100, 10, lambda m, x: m(x), (32, 10), {}),
    ("NeuralAdditive", 100, 10, lambda m, x: m(x), (32, 10), {}),
    ("DeepCross", 100, 10, lambda m, x: m(x), (32, 10), {}),
    ("VAEClassifier", 100, 10, lambda m, x: m(x), (32, 10), {}),
    ("ContrastiveClassifier", 100, 10, lambda m, x: m(x), (32, 10), {}),
    # GNN model with adjacency matrix (node classification: output per node).
    ("GNNModel", 100, 10, lambda m, x: m(x, adj=torch.randint(0, 2, (100, 100)).float()), (100, 10), {}),
  ]

  # Track overall validation results.
  passedCount = 0
  failedCount = 0

  # Iterate over each test configuration.
  for config in testConfigs:
    # Unpack test configuration tuple.
    modelName, inputSize, numClasses, forwardFn, expectedShape, extraArgs = config
    try:
      # Instantiate the model via the GetModel factory.
      model = GetModel(modelName, inputSize=inputSize, numClasses=numClasses)
      # Choose batch size for the test input.
      batchSize = 32 if (modelName != "GNNModel") else 100
      # Create a random input tensor for the model.
      x = torch.randn(batchSize, inputSize)
      # Execute the forward function and capture output.
      output = forwardFn(model, x)
      # Compare output shape against expected shape and report.
      if (output.shape == expectedShape):
        print(f"✅ {modelName:25s}: PASSED (output: {list(output.shape)})")
        passedCount += 1
      else:
        print(f"❌ {modelName:25s}: FAILED (expected {expectedShape}, got {list(output.shape)})")
        failedCount += 1
    except Exception as e:
      # Report any exceptions that occurred during testing.
      print(f"❌ {modelName:25s}: ERROR - {type(e).__name__}: {e}")
      failedCount += 1

  # Print summary of validation results.
  print("\n" + "-" * 60)
  print(f"VALIDATION SUMMARY: {passedCount} passed, {failedCount} failed")
  print("-" * 60)

  # Report final status.
  if (failedCount == 0):
    print("🎉 All models validated successfully! PyTorchTabularModelsZoo is production-ready.")
  else:
    print(f"⚠️  {failedCount} model(s) failed validation. Please review errors above.")

  # Additional demonstration: show parameter counts for all models.
  print("\n" + "=" * 60)
  print("MODEL PARAMETER COUNTS (inputSize=100, numClasses=10)")
  print("=" * 60)
  # List all models in the zoo for comprehensive parameter reporting.
  allModels = [
    "MLPModel",
    "TCNModel",
    "TabTransformerModel",
    "FTTransformer",
    "GANDALF",
    "HybridCNNTransformer",
    "ResNetTabular",
    "AutoInt",
    "SAINT",
    "NeuralAdditive",
    "DeepCross",
    "VAEClassifier",
    "ContrastiveClassifier",
    "GNNModel",
  ]
  for name in allModels:
    try:
      # Instantiate model with consistent configuration.
      model = GetModel(name, inputSize=100, numClasses=10)
      # Count trainable parameters.
      paramCount = sum(p.numel() for p in model.parameters() if p.requires_grad)
      print(f"{name:25s}: {paramCount:>10,} parameters")
    except Exception as e:
      print(f"{name:25s}: ERROR - {e}")

  print("\n" + "=" * 60)
  print("PyTorchTabularModelsZoo validation complete.")
  print("=" * 60)


def ListAvailableModels():
  r'''
  List the tabular model names accepted by :func:`GetModel`.

  Returns:
    list: Sorted model names usable with the factory.

  Examples
  --------
  .. code-block:: python

    from HMB.PyTorchClassificationModelsZoo import ListAvailableModels
    ListAvailableModels

  '''

  # Keep in sync with GetModel's name dispatch.
  return sorted([
    "MLPModel", "TCNModel", "TabTransformerModel", "FTTransformer",
    "GANDALF", "HybridCNNTransformer", "VAEAnomalyDetector", "ContrastiveEncoder",
    "ResidualCNN1D", "LSTM", "GRU", "BiLSTM", "SimpleRNN",
  ])


class SwiGLUFeedForward(torch.nn.Module):
  r'''
  Gated linear unit feed-forward block: out((W1 x) * SiLU(W2 x)).

  Examples
  --------
  .. code-block:: python

    from HMB.PyTorchTabularModelsZoo import SwiGLUFeedForward

    # Gated linear unit feed-forward block: out((W1 x) * SiLU(W2 x)).
    instance = SwiGLUFeedForward(dim=256)

  '''

  def __init__(self, dim, hidden=None):
    r'''
    Initialize the instance.

    Parameters:
      dim (Any): Value supplied by the caller.
      hidden (Any, Optional): Value supplied by the caller. Default is None.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import SwiGLUFeedForward

      # Initialize the swi glu feed forward instance.
      instance = SwiGLUFeedForward(dim=None)
      print(instance)

    '''
    # Call the parent constructor.
    super().__init__()
    # Resolve the hidden width (double the input width by default).
    hidden = hidden or (dim * 2)
    # Define the first projection.
    self.w1 = torch.nn.Linear(dim, hidden)
    # Define the gate projection.
    self.w2 = torch.nn.Linear(dim, hidden)
    # Define the output projection.
    self.out = torch.nn.Linear(hidden, dim)

  def forward(self, x):
    r'''
    Compute the gated feed-forward output.

    Parameters:
      x (Any): Value supplied by the caller.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import SwiGLUFeedForward

      # Compute the gated feed-forward output.
      instance = SwiGLUFeedForward()
      result = instance.forward(x=None)
      print(result)

    '''
    # Compute the gated feed-forward output.
    return self.out(self.w1(x) * torch.nn.functional.silu(self.w2(x)))


class FiLMConditioning(torch.nn.Module):
  r'''
  Feature-wise linear modulation: y = gamma(cond) * x + beta(cond).

  Initialized as the identity so enabling the conditioning never destabilizes
  the first optimization steps.

  Examples
  --------
  .. code-block:: python

    from HMB.PyTorchTabularModelsZoo import FiLMConditioning

    # Feature-wise linear modulation: y = gamma(cond) * x + beta(cond).
    instance = FiLMConditioning(
      condDim=None,
      featDim=None,
    )

  '''

  def __init__(self, condDim, featDim):
    r'''
    Initialize the instance.

    Parameters:
      condDim (Any): Value supplied by the caller.
      featDim (Any): Value supplied by the caller.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import FiLMConditioning

      # Initialize the fi lm conditioning instance.
      instance = FiLMConditioning(condDim=None, featDim=None)
      print(instance)

    '''
    # Call the parent constructor.
    super().__init__()
    # Define the gamma head.
    self.toGamma = torch.nn.Linear(condDim, featDim)
    # Define the beta head.
    self.toBeta = torch.nn.Linear(condDim, featDim)
    # Initialize gamma to the identity.
    torch.nn.init.zeros_(self.toGamma.weight)
    torch.nn.init.ones_(self.toGamma.bias)
    # Initialize beta to zero.
    torch.nn.init.zeros_(self.toBeta.weight)
    torch.nn.init.zeros_(self.toBeta.bias)

  def forward(self, x, cond):
    r'''
    Resolve the modulation parameters from the conditioning vector.

    Parameters:
      x (Any): Value supplied by the caller.
      cond (Any): Value supplied by the caller.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import FiLMConditioning

      # Resolve the modulation parameters from the conditioning vector.
      instance = FiLMConditioning()
      result = instance.forward(x=None, cond=None)
      print(result)

    '''
    # Resolve the modulation parameters from the conditioning vector.
    gamma = self.toGamma(cond)
    beta = self.toBeta(cond)
    # Broadcast the parameters over sequence positions when needed.
    if ((x.dim() == 3) and (gamma.dim() == 2)):
      # Unsqueeze the modulation parameters.
      gamma = gamma.unsqueeze(1)
      beta = beta.unsqueeze(1)
    # Apply the affine modulation.
    return gamma * x + beta


class CrossAttentionFusion(torch.nn.Module):
  r'''
  Fusion block where tokens of modality A query tokens of modality B.

  Examples
  --------
  .. code-block:: python

    from HMB.PyTorchTabularModelsZoo import CrossAttentionFusion

    # Fusion block where tokens of modality A query tokens of modality B.
    instance = CrossAttentionFusion(dim=256)

  '''

  def __init__(self, dim, numHeads=4, dropout=0.1):
    r'''
    Initialize the instance.

    Parameters:
      dim (Any): Value supplied by the caller.
      numHeads (Any, Optional): Value supplied by the caller. Default is 4.
      dropout (Any, Optional): Value supplied by the caller. Default is 0.1.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import CrossAttentionFusion

      # Initialize the cross attention fusion instance.
      instance = CrossAttentionFusion(dim=None)
      print(instance)

    '''
    # Call the parent constructor.
    super().__init__()
    # Keep the head count compatible with the width.
    numHeads = max(1, numHeads)
    while ((dim % numHeads != 0) and (numHeads > 1)):
      # Decrease the head count until it divides the width.
      numHeads -= 1
    # Define the multi-head attention core.
    self.attn = torch.nn.MultiheadAttention(dim, numHeads, dropout=dropout, batch_first=True)
    # Define the normalization of the query stream.
    self.normA = torch.nn.LayerNorm(dim)
    # Define the normalization of the key/value stream.
    self.normB = torch.nn.LayerNorm(dim)

  def forward(self, a, b):
    r'''
    Apply cross attention with a residual connection.

    Parameters:
      a (Any): Value supplied by the caller.
      b (Any): Value supplied by the caller.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import CrossAttentionFusion

      # Apply cross attention with a residual connection.
      instance = CrossAttentionFusion()
      result = instance.forward(a=None, b=None)
      print(result)

    '''
    # Apply cross attention with a residual connection.
    out, _ = self.attn(self.normA(a), self.normB(b), self.normB(b), need_weights=False)
    # Return the fused stream.
    return a + out


class GatedFusion(torch.nn.Module):
  r'''
  Learned convex gate between two pooled modality embeddings.

  Examples
  --------
  .. code-block:: python

    from HMB.PyTorchTabularModelsZoo import GatedFusion

    # Learned convex gate between two pooled modality embeddings.
    instance = GatedFusion(dim=256)

  '''

  def __init__(self, dim):
    r'''
    Initialize the instance.

    Parameters:
      dim (Any): Value supplied by the caller.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import GatedFusion

      # Initialize the gated fusion instance.
      instance = GatedFusion(dim=None)
      print(instance)

    '''
    # Call the parent constructor.
    super().__init__()
    # Define the sigmoid gate over the concatenation.
    self.gate = torch.nn.Sequential(torch.nn.Linear(dim * 2, dim), torch.nn.Sigmoid())

  def forward(self, a, b):
    r'''
    Resolve the gate value from the concatenated embeddings.

    Parameters:
      a (Any): Value supplied by the caller.
      b (Any): Value supplied by the caller.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import GatedFusion

      # Resolve the gate value from the concatenated embeddings.
      instance = GatedFusion()
      result = instance.forward(a=None, b=None)
      print(result)

    '''
    # Resolve the gate value from the concatenated embeddings.
    g = self.gate(torch.cat([a, b], dim=-1))
    # Mix the two modalities by the gate.
    return g * a + (1.0 - g) * b


class ModalityRelevanceGate(torch.nn.Module):
  r'''
  Per-modality relevance gate that learns whether a modality matters.

  For every modality a scalar logit is learned from its pooled embedding; the
  sigmoid of the logit scales that modality's token sequence. The last gate
  values are registered on ``lastGates`` so interpretation code can report
  modality importance directly.

  Examples
  --------
  .. code-block:: python

    from HMB.PyTorchTabularModelsZoo import ModalityRelevanceGate

    # Per-modality relevance gate that learns whether a modality matters.
    instance = ModalityRelevanceGate(
      dim=256,
      numModalities=None,
    )

  '''

  def __init__(self, dim, numModalities):
    r'''
    Initialize the instance.

    Parameters:
      dim (Any): Value supplied by the caller.
      numModalities (Any): Value supplied by the caller.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import ModalityRelevanceGate

      # Initialize the modality relevance gate instance.
      instance = ModalityRelevanceGate(dim=None, numModalities=1)
      print(instance)

    '''
    # Call the parent constructor.
    super().__init__()
    # Define the scoring head of every modality.
    self.score = torch.nn.Sequential(torch.nn.Linear(dim, dim // 2), torch.nn.SiLU(), torch.nn.Linear(dim // 2, 1))
    # Store the modality count.
    self.numModalities = numModalities
    # Initialize the last gate values holder.
    self.lastGates = None

  def forward(self, pooledEmbeddings):
    r'''
    Stack the per-modality logits.

    Parameters:
      pooledEmbeddings (Any): Value supplied by the caller.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import ModalityRelevanceGate

      # Stack the per-modality logits.
      instance = ModalityRelevanceGate()
      result = instance.forward(pooledEmbeddings=None)
      print(result)

    '''
    # Stack the per-modality logits.
    logits = torch.stack([self.score(pool).squeeze(-1) for pool in pooledEmbeddings], dim=-1)
    # Resolve the sigmoid gates.
    gates = torch.sigmoid(logits)
    # Register the detached gates for interpretation.
    self.lastGates = gates.detach().cpu().numpy()
    # Return the raw logits.
    return logits


class FeatureBlockTokenizer(torch.nn.Module):
  r'''
  Split a flat feature vector into contiguous blocks and embed each one.

  When ``cumulativeEnds`` is provided (cumulative column ends, last equal to
  ``inDim``) the blocks follow those semantic boundaries instead of equal-width
  chunks; ``numTokens`` is then ignored.

  Examples
  --------
  .. code-block:: python

    from HMB.PyTorchTabularModelsZoo import FeatureBlockTokenizer

    # Split a flat feature vector into contiguous blocks and embed each one.
    instance = FeatureBlockTokenizer(
      inDim=None,
      numTokens=None,
      dModel=None,
    )

  '''

  def __init__(self, inDim, numTokens, dModel, dropout=0.1, cumulativeEnds=None):
    r'''
    Initialize the instance.

    Parameters:
      inDim (Any): Value supplied by the caller.
      numTokens (Any): Value supplied by the caller.
      dModel (Any): Value supplied by the caller.
      dropout (Any, Optional): Value supplied by the caller. Default is 0.1.
      cumulativeEnds (Any, Optional): Value supplied by the caller. Default is None.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import FeatureBlockTokenizer

      # Initialize the feature block tokenizer instance.
      instance = FeatureBlockTokenizer(inDim=None, numTokens=1, dModel=None)
      print(instance)

    '''
    # Call the parent constructor.
    super().__init__()
    # Resolve the block boundaries from the semantic ends when provided.
    if (cumulativeEnds):
      # Build the sorted boundary set.
      cumulative = sorted({0} | {int(end) for end in cumulativeEnds} | {inDim})
      # Derive the (low, high) bounds of every block.
      self.bounds = [(cumulative[i], cumulative[i + 1]) for i in range(len(cumulative) - 1) if
                     (cumulative[i + 1] > cumulative[i])]
      # Derive the block sizes.
      self.sizes = [high - low for low, high in self.bounds]
    else:
      # Clamp the requested token count to the input width.
      numTokens = max(1, min(numTokens, inDim))
      # Resolve the base width and remainder of the equal split.
      base, remainder = divmod(inDim, numTokens)
      # Derive the equal-ish block sizes.
      self.sizes = [base + (1 if (i < remainder) else 0) for i in range(numTokens)]
      # Initialize the boundary list.
      self.bounds = []
      # Initialize the running cursor.
      cursor = 0
      # Iterate the block sizes.
      for size in self.sizes:
        # Append the current block boundary.
        self.bounds.append((cursor, cursor + size))
        # Advance the cursor.
        cursor += size
    # Define the per-block projections.
    self.projs = torch.nn.ModuleList([torch.nn.Linear(size, dModel) for size in self.sizes])
    # Store the resolved token count.
    self.numTokens = len(self.sizes)
    # Define the learnable positional embedding.
    self.pos = torch.nn.Parameter(torch.zeros(1, self.numTokens, dModel))
    # Define the dropout layer.
    self.drop = torch.nn.Dropout(dropout)

  def forward(self, x):
    r'''
    Project every feature block into the model width.

    Parameters:
      x (Any): Value supplied by the caller.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import FeatureBlockTokenizer

      # Project every feature block into the model width.
      instance = FeatureBlockTokenizer()
      result = instance.forward(x=None)
      print(result)

    '''
    # Project every feature block into the model width.
    tokens = torch.stack([proj(x[:, low:high]) for (low, high), proj in zip(self.bounds, self.projs)], dim=1)
    # Add the positional embedding and apply dropout.
    return self.drop(tokens + self.pos)


class MaskedFeatureReconstructionHead(torch.nn.Module):
  r'''
  Temporary head for masked-feature pre-training: pooled representation to raw features.

  The head is built and trained during the self-supervised pre-training stage
  only and discarded afterwards; the encoder weights it warmed up carry over
  to the downstream task.

  Examples
  --------
  .. code-block:: python

    from HMB.PyTorchTabularModelsZoo import MaskedFeatureReconstructionHead

    # Temporary head for masked-feature pre-training: pooled representation to raw features.
    instance = MaskedFeatureReconstructionHead(
      dModel=None,
      inDim=None,
    )

  '''

  def __init__(self, dModel, inDim, inDim2=0, dropout=0.1):
    r'''
    Initialize the instance.

    Parameters:
      dModel (Any): Value supplied by the caller.
      inDim (Any): Value supplied by the caller.
      inDim2 (Any, Optional): Value supplied by the caller. Default is 0.
      dropout (Any, Optional): Value supplied by the caller. Default is 0.1.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import MaskedFeatureReconstructionHead

      # Initialize the masked feature reconstruction head instance.
      instance = MaskedFeatureReconstructionHead(dModel=None, inDim=None)
      print(instance)

    '''
    # Call the parent constructor.
    super().__init__()
    # Define the reconstruction network.
    self.net = torch.nn.Sequential(
      torch.nn.LayerNorm(dModel),
      torch.nn.Linear(dModel, dModel // 2),
      torch.nn.SiLU(),
      torch.nn.Dropout(dropout),
      torch.nn.Linear(dModel // 2, inDim + inDim2),
    )

  def forward(self, z):
    r'''
    Reconstruct the raw feature vector from the pooled representation.

    Parameters:
      z (Any): Value supplied by the caller.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchTabularModelsZoo import MaskedFeatureReconstructionHead

      # Reconstruct the raw feature vector from the pooled representation.
      instance = MaskedFeatureReconstructionHead()
      result = instance.forward(z=None)
      print(result)

    '''
    # Reconstruct the raw feature vector from the pooled representation.
    return self.net(z)


def MaskFeatureColumns(x, maskFraction, generator=None, secondaryX=None):
  r'''
  Apply masked-feature (MAE/VIME-style) corruption to the columns of a batch.

  A fraction of the feature columns is zeroed per row; the encoder must then
  reconstruct the missing values from the remaining columns, which is a
  self-supervised pretext task that needs no external pretrained weights.

  Parameters:
    x (torch.Tensor): Batch of shape (batch, features).
    maskFraction (float): Fraction of columns to hide per row (0-1).
    generator (numpy.random.Generator | None): Seeded generator; created unseeded when None.
    secondaryX (torch.Tensor | None): Optional second modality batch masked the same way.

  Returns:
    tuple: (maskedX, maskedSecondaryX, mask1, mask2) where a mask value of True marks a hidden column.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.PyTorchTabularModelsZoo import MaskFeatureColumns

    # Apply masked-feature (MAE/VIME-style) corruption to the columns of a batch.
    result = MaskFeatureColumns(
      x=torch.zeros(2, 4),
      maskFraction=0.5,
    )
    print(result)

  '''

  # Import numpy lazily.
  import numpy as np
  # Default the generator when absent.
  generator = generator if (generator is not None) else np.random.default_rng()
  # Resolve the column count of the primary batch.
  numColumns = x.shape[1]
  # Initialize the primary mask.
  mask1 = torch.zeros((x.shape[0], numColumns), dtype=torch.bool, device=x.device)
  # Iterate the rows of the primary batch.
  for i in range(x.shape[0]):
    # Resolve the number of hidden columns of the row.
    k = max(1, int(round(maskFraction * numColumns)))
    # Draw the hidden column indices without replacement.
    columns = generator.choice(numColumns, size=k, replace=False)
    # Flag the hidden columns.
    mask1[i, columns] = True
  # Clone the primary batch before masking.
  maskedX = x.clone()
  # Zero the hidden columns.
  maskedX[mask1] = 0.0
  # Default the secondary outputs.
  maskedSecondaryX = secondaryX
  mask2 = None
  # Mask the secondary modality when provided.
  if ((secondaryX is not None) and (secondaryX.shape[1] > 0)):
    # Resolve the column count of the secondary batch.
    numColumns2 = secondaryX.shape[1]
    # Initialize the secondary mask.
    mask2 = torch.zeros((secondaryX.shape[0], numColumns2), dtype=torch.bool, device=secondaryX.device)
    # Iterate the rows of the secondary batch.
    for i in range(secondaryX.shape[0]):
      # Resolve the number of hidden columns of the row.
      k2 = max(1, int(round(maskFraction * numColumns2)))
      # Draw the hidden column indices without replacement.
      columns2 = generator.choice(numColumns2, size=k2, replace=False)
      # Flag the hidden columns.
      mask2[i, columns2] = True
    # Clone the secondary batch before masking.
    maskedSecondaryX = secondaryX.clone()
    # Zero the hidden columns.
    maskedSecondaryX[mask2] = 0.0
  # Return the masked batches and their masks.
  return maskedX, maskedSecondaryX, mask1, mask2


def MaskedReconstructionLoss(pred, x, mask):
  r'''
  Compute the reconstruction mean squared error restricted to the masked columns.

  Parameters:
    pred (torch.Tensor): Reconstructed features aligned with x.
    x (torch.Tensor): Original features.
    mask (torch.Tensor): Boolean mask where True marks the hidden columns to score.

  Returns:
    torch.Tensor: The scalar reconstruction loss (zero when the mask is empty).

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.PyTorchTabularModelsZoo import MaskedReconstructionLoss

    # Compute the reconstruction mean squared error restricted to the masked columns.
    result = MaskedReconstructionLoss(
      pred=torch.zeros(2, 4),
      x=torch.zeros(2, 4),
      mask=torch.zeros(2, 4),
    )
    print(result)

  '''

  # Return a zero tensor when the mask is empty.
  if ((mask is None) or (not bool(mask.any()))):
    # Return the zero scalar on the prediction device.
    return torch.zeros((), device=pred.device)
  # Compute the squared error.
  error = (pred - x) ** 2
  # Average the error over the masked entries.
  return error[mask].mean()
