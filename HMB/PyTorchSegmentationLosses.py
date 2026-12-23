r'''
Helper module of the HMB Helpers Package covering py torch segmentation losses.

'''

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
  r'''
  Implements Dice Loss for binary segmentation tasks.
  Dice loss measures the overlap between predicted and ground truth masks.

  .. math::

    \text{Dice} = 1 - \frac{2 \times |X \cap Y| + \text{smooth}}{|X| + |Y| + \text{smooth}}

  Parameters:
    weight (optional): Not used, for compatibility.
    size_average (optional): Not used, for compatibility.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.PyTorchSegmentationLosses import DiceLoss

    # Implements Dice Loss for binary segmentation tasks.
    instance = DiceLoss(weight=0.1)

    result = instance(
      inputs=torch.zeros(2, 4),
      targets=torch.zeros(2, 4),
    )
    print(result)

  '''

  def __init__(self, weight=None, size_average=True):
    r'''
    Initialize the instance.

    Parameters:
      weight (Any, Optional): Value supplied by the caller. Default is None.
      size_average (Any, Optional): Value supplied by the caller. Default is True.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchSegmentationLosses import DiceLoss

      # Initialize the dice loss instance.
      instance = DiceLoss()
      print(instance)

    '''
    # Call the parent class constructor to initialize the module.
    super(DiceLoss, self).__init__()

  def forward(self, inputs, targets, smooth=1):
    r'''
    Computes the Dice loss between predictions and targets for binary segmentation.

    Parameters:
      inputs (torch.Tensor): Model outputs (logits or probabilities).
      targets (torch.Tensor): Ground truth binary mask.
      smooth (float, optional): Smoothing constant to avoid division by zero. Default is 1.

    Returns:
      torch.Tensor: Dice loss value.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchSegmentationLosses import DiceLoss

      # Computes the Dice loss between predictions and targets for binary segmentation.
      instance = DiceLoss(weight=0.1)

      result = instance(
      inputs=torch.zeros(2, 4),
      targets=torch.zeros(2, 4),
      )
      print(result)

    '''

    # Apply sigmoid activation to convert logits to probabilities.
    inputs = torch.sigmoid(inputs)
    # Flatten the input tensor to 1D for calculation.
    inputs = inputs.view(-1)
    # Flatten the target tensor to 1D for calculation.
    targets = targets.view(-1)
    # Calculate the intersection between inputs and targets.
    intersection = (inputs * targets).sum()
    # Compute Dice loss using the formula.
    diceLoss = 1.0 - (2.0 * intersection + smooth) / (inputs.sum() + targets.sum() + smooth)
    # Return the Dice loss value.
    return diceLoss


class DiceBCELoss(nn.Module):
  r'''
  Implements Dice + BCE Loss for binary segmentation tasks.
  Combines Dice loss and binary cross-entropy loss for improved performance on imbalanced data.

  .. math::

    \text{Loss} = \text{BCE}(X, Y) + \left[1 - \frac{2 \times |X \cap Y| + \text{smooth}}{|X| + |Y| + \text{smooth}}\right]

  Parameters:
    weight (optional): Not used, for compatibility.
    size_average (optional): Not used, for compatibility.

  Note:
    For best practice and autocasting safety, use raw logits as inputs.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.PyTorchSegmentationLosses import DiceBCELoss

    # Implements Dice + BCE Loss for binary segmentation tasks.
    instance = DiceBCELoss(weight=0.1)

    result = instance(
      inputs=torch.zeros(2, 4),
      targets=torch.zeros(2, 4),
    )
    print(result)

  '''

  def __init__(self, weight=None, size_average=True):
    r'''
    Initialize the instance.

    Parameters:
      weight (Any, Optional): Value supplied by the caller. Default is None.
      size_average (Any, Optional): Value supplied by the caller. Default is True.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchSegmentationLosses import DiceBCELoss

      # Initialize the dice bce loss instance.
      instance = DiceBCELoss()
      print(instance)

    '''
    # Call the parent class constructor to initialize the module.
    super(DiceBCELoss, self).__init__()

  def forward(self, inputs, targets, smooth=1):
    r'''
    Computes the sum of Dice loss and BCE loss for binary segmentation.

    Parameters:
      inputs (torch.Tensor): Model outputs (raw logits).
      targets (torch.Tensor): Ground truth binary mask.
      smooth (float, optional): Smoothing constant to avoid division by zero. Default is 1.

    Returns:
      torch.Tensor: Combined Dice + BCE loss value.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchSegmentationLosses import DiceBCELoss

      # Computes the sum of Dice loss and BCE loss for binary segmentation.
      instance = DiceBCELoss(weight=0.1)

      result = instance(
      inputs=torch.zeros(2, 4),
      targets=torch.zeros(2, 4),
      )
      print(result)

    '''

    # Compute BCE loss directly from logits for autocasting safety.
    bce = F.binary_cross_entropy_with_logits(inputs, targets, reduction="mean")
    # Apply sigmoid activation to convert logits to probabilities.
    inputs = torch.sigmoid(inputs)
    # Flatten the input tensor to 1D for calculation.
    inputs = inputs.view(-1)
    # Flatten the target tensor to 1D for calculation.
    targets = targets.view(-1)
    # Calculate the intersection between inputs and targets.
    intersection = (inputs * targets).sum()
    # Compute Dice loss using the formula.
    diceLoss = 1.0 - (2.0 * intersection + smooth) / (inputs.sum() + targets.sum() + smooth)
    # Return the sum of BCE and Dice loss values.
    return bce + diceLoss


class JaccardLoss(nn.Module):
  r'''
  Implements Jaccard Loss (IoU Loss) for binary segmentation tasks.
  Jaccard loss measures the intersection over union between predicted and ground truth masks.

  .. math::

    \text{Jaccard} = 1 - \frac{|X \cap Y| + \text{smooth}}{|X \cup Y| + \text{smooth}}

  Parameters:
    weight (optional): Not used, for compatibility.
    size_average (optional): Not used, for compatibility.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.PyTorchSegmentationLosses import JaccardLoss

    # Implements Jaccard Loss (IoU Loss) for binary segmentation tasks.
    instance = JaccardLoss(weight=0.1)

    result = instance(
      inputs=torch.zeros(2, 4),
      targets=torch.zeros(2, 4),
    )
    print(result)

  '''

  def __init__(self, weight=None, size_average=True):
    r'''
    Initialize the instance.

    Parameters:
      weight (Any, Optional): Value supplied by the caller. Default is None.
      size_average (Any, Optional): Value supplied by the caller. Default is True.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchSegmentationLosses import JaccardLoss

      # Initialize the jaccard loss instance.
      instance = JaccardLoss()
      print(instance)

    '''
    # Call the parent class constructor to initialize the module.
    super(JaccardLoss, self).__init__()

  def forward(self, inputs, targets, smooth=1):
    r'''
    Computes the Jaccard loss (1 - IoU) between predictions and targets for binary segmentation.

    Parameters:
      inputs (torch.Tensor): Model outputs (logits or probabilities).
      targets (torch.Tensor): Ground truth binary mask.
      smooth (float, optional): Smoothing constant to avoid division by zero. Default is 1.

    Returns:
      torch.Tensor: Jaccard loss value.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchSegmentationLosses import JaccardLoss

      # Computes the Jaccard loss (1 - IoU) between predictions and targets for binary segmentation.
      instance = JaccardLoss(weight=0.1)

      result = instance(
      inputs=torch.zeros(2, 4),
      targets=torch.zeros(2, 4),
      )
      print(result)

    '''

    # Apply sigmoid activation to convert logits to probabilities.
    inputs = torch.sigmoid(inputs)
    # Flatten the input tensor to 1D for calculation.
    inputs = inputs.view(-1)
    # Flatten the target tensor to 1D for calculation.
    targets = targets.view(-1)
    # Calculate the intersection between inputs and targets.
    intersection = (inputs * targets).sum()
    # Calculate the union between inputs and targets.
    total = (inputs + targets).sum()
    union = total - intersection
    # Compute Jaccard index and loss.
    jaccard = (intersection + smooth) / (union + smooth)
    # Return the Jaccard loss value.
    return 1.0 - jaccard


class TverskyLoss(nn.Module):
  r'''
  Implements Tversky Loss for binary segmentation tasks.
  Tversky loss generalizes Dice loss by allowing control over penalties for false positives and false negatives.

  .. math::

    \text{Tversky} = 1 - \frac{|X \cap Y| + \text{smooth}}{|X \cap Y| + \alpha \times |X \setminus Y| + \beta \times |Y \setminus X| + \text{smooth}}

  Parameters:
    alpha (float): Weight for false positives.
    beta (float): Weight for false negatives.
    weight (optional): Not used, for compatibility.
    size_average (optional): Not used, for compatibility.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.PyTorchSegmentationLosses import TverskyLoss

    # Implements Tversky Loss for binary segmentation tasks.
    instance = TverskyLoss(alpha=0.5)

    result = instance(
      inputs=torch.zeros(2, 4),
      targets=torch.zeros(2, 4),
    )
    print(result)

  '''

  def __init__(self, alpha=0.5, beta=0.5, weight=None, size_average=True):
    r'''
    Initialize the instance.

    Parameters:
      alpha (Any, Optional): Value supplied by the caller. Default is 0.5.
      beta (Any, Optional): Value supplied by the caller. Default is 0.5.
      weight (Any, Optional): Value supplied by the caller. Default is None.
      size_average (Any, Optional): Value supplied by the caller. Default is True.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchSegmentationLosses import TverskyLoss

      # Initialize the tversky loss instance.
      instance = TverskyLoss()
      print(instance)

    '''
    # Store alpha and beta parameters for loss calculation.
    super(TverskyLoss, self).__init__()
    self.alpha = alpha
    self.beta = beta

  def forward(self, inputs, targets, smooth=1):
    r'''
    Computes the Tversky loss between predictions and targets for binary segmentation.

    Parameters:
      inputs (torch.Tensor): Model outputs (logits or probabilities).
      targets (torch.Tensor): Ground truth binary mask.
      smooth (float, optional): Smoothing constant to avoid division by zero. Default is 1.

    Returns:
      torch.Tensor: Tversky loss value.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchSegmentationLosses import TverskyLoss

      # Computes the Tversky loss between predictions and targets for binary segmentation.
      instance = TverskyLoss(alpha=0.5)

      result = instance(
      inputs=torch.zeros(2, 4),
      targets=torch.zeros(2, 4),
      )
      print(result)

    '''

    # Apply sigmoid activation to convert logits to probabilities.
    inputs = torch.sigmoid(inputs)
    # Flatten the input tensor to 1D for calculation.
    inputs = inputs.view(-1)
    # Flatten the target tensor to 1D for calculation.
    targets = targets.view(-1)
    # Calculate true positives.
    truePos = (inputs * targets).sum()
    # Calculate false negatives.
    falseNeg = ((1.0 - inputs) * targets).sum()
    # Calculate false positives.
    falsePos = (inputs * (1 - targets)).sum()
    # Compute Tversky index and loss.
    tversky = (truePos + smooth) / (truePos + self.alpha * falsePos + self.beta * falseNeg + smooth)
    # Return the Tversky loss value.
    return 1.0 - tversky


class FocalLoss(nn.Module):
  r'''
  Implements Focal Loss for binary segmentation tasks.
  Focal loss focuses training on hard examples and addresses class imbalance.

  .. math::

    \text{Focal}(p_t) = - \alpha \times (1-p_t)^{\gamma} \times \log(p_t)

  Parameters:
    alpha (float): Weighting factor for the rare class. Default is 0.25.
    gamma (float): Focusing parameter for modulating factor (1 - p_t). Default is 2.0.
    reduction (str): Specifies the reduction to apply to the output. Default is "mean".

  Note:
    For autocasting safety, this implementation uses binary_cross_entropy_with_logits directly on logits.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.PyTorchSegmentationLosses import FocalLoss

    # Implements Focal Loss for binary segmentation tasks.
    instance = FocalLoss(alpha=0.25)

    result = instance(
      inputs=torch.zeros(2, 4),
      targets=torch.zeros(2, 4),
    )
    print(result)

  '''

  def __init__(self, alpha=0.25, gamma=2.0, reduction="mean"):
    r'''
    Initialize the instance.

    Parameters:
      alpha (Any, Optional): Value supplied by the caller. Default is 0.25.
      gamma (Any, Optional): Value supplied by the caller. Default is 2.0.
      reduction (Any, Optional): Value supplied by the caller. Default is 'mean'.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchSegmentationLosses import FocalLoss

      # Initialize the focal loss instance.
      instance = FocalLoss()
      print(instance)

    '''
    # Store alpha parameter for weighting the rare class.
    self.alpha = alpha
    # Store gamma parameter for focusing on hard examples.
    self.gamma = gamma
    # Store reduction method for output aggregation.
    self.reduction = reduction
    # Call the parent class constructor to initialize the module.
    super(FocalLoss, self).__init__()

  def forward(self, inputs, targets):
    r'''
    Computes the Focal loss between predictions and targets for binary segmentation.

    Parameters:
      inputs (torch.Tensor): Model outputs (logits).
      targets (torch.Tensor): Ground truth binary mask.

    Returns:
      torch.Tensor: Focal loss value.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchSegmentationLosses import FocalLoss

      # Computes the Focal loss between predictions and targets for binary segmentation.
      instance = FocalLoss(alpha=0.25)

      result = instance(
      inputs=torch.zeros(2, 4),
      targets=torch.zeros(2, 4),
      )
      print(result)

    '''

    # Compute the binary cross-entropy loss with logits for autocasting safety.
    bceLoss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    # Apply sigmoid activation to convert logits to probabilities.
    probs = torch.sigmoid(inputs)
    # Flatten the probability tensor for calculation.
    probs = probs.view(-1)
    # Flatten the target tensor for calculation.
    targets = targets.view(-1)
    # Compute pt, the probability of the true class for each element.
    pt = torch.where(targets == 1, probs, 1 - probs)
    # Compute the modulating factor for focal loss.
    focalFactor = self.alpha * (1 - pt) ** self.gamma
    # Compute the focal loss by multiplying the modulating factor with BCE loss.
    loss = focalFactor * bceLoss.view(-1)
    # Return the reduced loss value according to the specified reduction method.
    if (self.reduction == "mean"):
      # Return the mean of the loss values.
      return loss.mean()
    elif (self.reduction == "sum"):
      # Return the sum of the loss values.
      return loss.sum()
    else:
      # Return the unreduced loss values.
      return loss


class GeneralizedDiceLoss(nn.Module):
  r'''
  Implements Generalized Dice Loss for multi-class segmentation tasks.
  Weights each class inversely to its frequency to address class imbalance.

  .. math::

    \text{Generalized\ Dice} = 1 - \frac{2 \times \sum_c w_c \sum_i p_{ci} \times g_{ci}}{\sum_c w_c \sum_i (p_{ci} + g_{ci})}
    \quad \text{where} \quad w_c = \frac{1}{(\sum_i g_{ci})^2}

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.PyTorchSegmentationLosses import GeneralizedDiceLoss

    # Implements Generalized Dice Loss for multi-class segmentation tasks.
    instance = GeneralizedDiceLoss(epsilon=1e-06)

    result = instance(
      inputs=torch.zeros(2, 4),
      targets=torch.zeros(2, 4),
    )
    print(result)

  '''

  def __init__(self, epsilon=1e-6):
    r'''
    Initialize the instance.

    Parameters:
      epsilon (Any, Optional): Value supplied by the caller. Default is 1e-06.

    Examples
    --------
    .. code-block:: python

      from HMB.PyTorchSegmentationLosses import GeneralizedDiceLoss

      # Initialize the generalized dice loss instance.
      instance = GeneralizedDiceLoss()
      print(instance)

    '''
    # Store epsilon for numerical stability.
    super(GeneralizedDiceLoss, self).__init__()
    self.epsilon = epsilon

  def forward(self, inputs, targets):
    r'''
    Computes the Generalized Dice loss for multi-class segmentation.

    Parameters:
      inputs (torch.Tensor): Model outputs (logits) of shape (N, C, ...).
      targets (torch.Tensor): Ground truth one-hot mask of shape (N, C, ...).

    Returns:
      torch.Tensor: Generalized Dice loss value.

    Examples
    --------
    .. code-block:: python

      import torch
      from HMB.PyTorchSegmentationLosses import GeneralizedDiceLoss

      # Computes the Generalized Dice loss for multi-class segmentation.
      instance = GeneralizedDiceLoss(epsilon=1e-06)

      result = instance(
      inputs=torch.zeros(2, 4),
      targets=torch.zeros(2, 4),
      )
      print(result)

    '''

    # Apply softmax activation to convert logits to probabilities.
    inputs = torch.softmax(inputs, dim=1)
    # Flatten spatial dimensions.
    inputs = inputs.contiguous().view(inputs.shape[0], inputs.shape[1], -1)
    targets = targets.contiguous().view(targets.shape[0], targets.shape[1], -1)
    # Compute class weights inversely proportional to ground truth volume.
    w = 1.0 / (torch.sum(targets, dim=2) ** 2 + self.epsilon)
    # Compute intersection and union for each class.
    intersection = torch.sum(inputs * targets, dim=2)
    union = torch.sum(inputs + targets, dim=2)
    # Compute generalized dice score.
    numerator = torch.sum(w * intersection, dim=1)
    denominator = torch.sum(w * union, dim=1)
    diceScore = 2.0 * numerator / (denominator + self.epsilon)
    # Return the mean dice loss over the batch.
    return 1.0 - diceScore.mean()


if __name__ == "__main__":
  # Example usage for all loss functions.
  # Simulate model output tensor with random values (logits).
  predictions = torch.randn(1, 1, 256, 256).float()
  # Simulate ground truth mask tensor with binary values.
  targets = torch.randint(0, 2, (1, 1, 256, 256)).float()
  # Instantiate each loss class.
  diceLoss = DiceLoss()
  diceBceLoss = DiceBCELoss()
  jaccardLoss = JaccardLoss()
  tverskyLoss = TverskyLoss(alpha=0.7, beta=0.3)
  focalLoss = FocalLoss()
  generalizedDiceLoss = GeneralizedDiceLoss()

  # Compute and print each loss value.
  print(f"Dice Loss: {diceLoss(predictions, targets).item()}")
  print(f"Dice + BCE Loss: {diceBceLoss(predictions, targets).item()}")
  print(f"Jaccard Loss: {jaccardLoss(predictions, targets).item()}")
  print(f"Tversky Loss: {tverskyLoss(predictions, targets).item()}")
  # Example for Focal Loss (binary).
  print(f"Focal Loss: {focalLoss(predictions, targets).item()}")

  # Example for Generalized Dice Loss (multi-class).
  # Simulate multi-class logits and one-hot targets.
  mcLogits = torch.randn(2, 3, 256, 256)
  mcTargets = torch.zeros(2, 3, 256, 256)
  mcTargets[:, 0] = (torch.randint(0, 2, (2, 256, 256)) == 0).float()
  mcTargets[:, 1] = (torch.randint(0, 2, (2, 256, 256)) == 1).float()
  mcTargets[:, 2] = (torch.randint(0, 2, (2, 256, 256)) == 2).float()
  print(f"Generalized Dice Loss: {generalizedDiceLoss(mcLogits, mcTargets).item()}")


def GetLossByName(lossName, **kwargs):
  r'''
  Instantiate a segmentation loss class by its friendly name.

  Maps a lowercase name onto the module's loss classes so configuration files
  and CLI arguments can select losses without importing classes manually.

  Parameters:
    lossName (str): Loss name, case-insensitive; one of "dice", "dicebce", "jaccard",
      "tversky", "focal", "generalizeddice", or the exact class name.
    **kwargs: Constructor arguments forwarded to the loss class.

  Returns:
    nn.Module: A fresh, unconfigured loss instance.

  Raises:
    ValueError: If the loss name is unknown.

  Examples
  --------
  .. code-block:: python

    from HMB.PyTorchSegmentationLosses import GetLossByName

    # Instantiate a segmentation loss class by its friendly name.
    result = GetLossByName(lossName="auto")
    print(result)

  '''

  # Name registry: friendly lowercase key -> class.
  registry = {
    "dice"           : DiceLoss,
    "dicebce"        : DiceBCELoss,
    "jaccard"        : JaccardLoss,
    "tversky"        : TverskyLoss,
    "focal"          : FocalLoss,
    "generalizeddice": GeneralizedDiceLoss,
  }
  # Also accept the exact class name.
  for cls in registry.values():
    if (cls.__name__.lower() == str(lossName).lower().replace(" ", "")):
      return cls(**kwargs)
  key = str(lossName).lower().replace(" ", "").replace("_", "").replace("-", "")
  if (key not in registry):
    raise ValueError(f"Unknown loss name {lossName!r}; available: {ListAvailableLosses()}")
  return registry[key](**kwargs)


def ListAvailableLosses():
  r'''
  List the names accepted by :func:`GetLossByName`.

  Returns:
    list: Sorted friendly names usable with the factory.

  Examples
  --------
  .. code-block:: python

    from HMB.PyTorchClassificationLosses import ListAvailableLosses
    ListAvailableLosses

  '''

  # Keep in sync with GetLossByName's registry.
  return sorted(["dice", "dicebce", "jaccard", "tversky", "focal", "generalizeddice"])
