r'''
Helper module of the HMB Helpers Package covering inference server helper.

'''

import numpy as np
# Import the pathlib Path class for object-oriented filesystem paths.
from pathlib import Path

# Define the allowed image extensions for validation.
ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def ValidateAndLoadImage(imagePath, imageSize=224, allowedExtensions=None):
  r'''
  Validate an image file and load it as a resized RGB NumPy array.

  The validator checks existence and the extension allow-list, reads the file
  with OpenCV, converts BGR to RGB, and resizes to the model's square input.
  This is the reusable atom of any image-classification service (API server,
  batch scorer, UI backend): it never raises raw exceptions, only typed
  (status-code, message) errors a web layer can map directly to responses.

  Parameters:
    imagePath (str or Path): Path of the image file to validate and load.
    imageSize (int, optional): Target square size for the model input.
      Default is 224.
    allowedExtensions (set, optional): Allowed file extensions (lowercase,
      with dot). Default is None (the module allow-list).

  Returns:
    numpy.ndarray: The RGB image array of shape (imageSize, imageSize, 3),
    uint8.

  Raises:
    FileNotFoundError: If the file does not exist.
    ValueError: If the extension is unsupported or the file is unreadable.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from PIL import Image
    from HMB.InferenceServerHelper import ValidateAndLoadImage
    import tempfile, os

    # Write a small test image and validate it.
    tmp = tempfile.mkdtemp
    path = os.path.join(tmp, "tile.png")
    Image.fromarray(np.zeros((50, 50, 3), dtype=np.uint8)).save(path)
    img = ValidateAndLoadImage(path, imageSize=64)
    print(img.shape)  # (64, 64, 3).

  '''

  # Import the image processing library lazily so the module imports anywhere.
  import cv2
  # Convert the string path to a Path object for validation.
  filePath = Path(imagePath)
  # Resolve the extension allow-list.
  extensions = allowedExtensions if (allowedExtensions is not None) else ALLOWED_IMAGE_EXTENSIONS
  # Check if the file actually exists on the filesystem.
  if (not (filePath.exists())):
    # Raise the typed missing-file error.
    raise FileNotFoundError(f"Image file not found: {imagePath}")
  # Check if the file extension is in the allowed list.
  if (filePath.suffix.lower() not in extensions):
    # Raise the typed unsupported-format error.
    raise ValueError(f"Unsupported image format: {filePath.suffix}")
  # Load the image from disk using OpenCV.
  rawImage = cv2.imread(str(filePath))
  # Check if the image was loaded successfully without errors.
  if (rawImage is None):
    # Raise the typed unreadable-file error.
    raise ValueError(f"Failed to read the image file: {imagePath}")
  # Convert the image from BGR to RGB color space for PyTorch.
  rgbImage = cv2.cvtColor(rawImage, cv2.COLOR_BGR2RGB)
  # Resize the image to the target dimensions expected by the model.
  imgResized = cv2.resize(rgbImage, (imageSize, imageSize))
  # Return the preprocessed numpy array.
  return imgResized


def PreprocessImageToTensor(imageArray, device="cpu"):
  r'''
  Convert an HWC uint8 RGB array to a normalized NCHW float tensor.

  The conversion follows the standard PyTorch classification contract: the
  channel axis moves first, a batch axis is added, and the values are scaled
  to [0, 1]. Together with :func:`ValidateAndLoadImage` this is the complete
  preprocessing path of an image-classification service.

  Parameters:
    imageArray (numpy.ndarray): RGB image of shape (H, W, 3), uint8.
    device (str or torch.device, optional): Target device of the tensor.
      Default is "cpu".

  Returns:
    torch.Tensor: The normalized input tensor of shape (1, 3, H, W).

  Raises:
    ImportError: If torch is unavailable.

  Examples
  --------
  .. code-block:: python

    import numpy as np
    from HMB.InferenceServerHelper import PreprocessImageToTensor

    # Convert a dummy RGB image to a model-ready tensor.
    tensor = PreprocessImageToTensor(np.full((64, 64, 3), 255, dtype=np.uint8))
    print(tensor.shape, float(tensor.max))  # (1, 3, 64, 64) 1.0.

  '''

  # Import torch lazily so the module imports without the heavy dependency.
  import torch
  # Convert the numpy array to a tensor and adjust dimensions to NCHW.
  inputTensor = torch.from_numpy(np.ascontiguousarray(imageArray)).permute(2, 0, 1).unsqueeze(0).float()
  # Move the tensor to the target computation device.
  inputTensor = inputTensor.to(device)
  # Normalize the input tensor to the range [0, 1].
  inputTensor = inputTensor / 255.0
  # Return the preprocessed tensor.
  return inputTensor


def PredictImage(model, inputTensor):
  r'''
  Run a classification forward pass and reduce it to (label, confidence, probabilities).

  The helper tolerates tuple outputs of wrapped models and feature-model
  wrappers (the first element is taken as the logits), applies the softmax,
  and returns the argmax label, its confidence, and the full distribution.

  Parameters:
    model (torch.nn.Module): A model whose forward pass produces logits.
    inputTensor (torch.Tensor): Batched input of shape (B, ...).

  Returns:
    dict: {"Prediction" (int), "Confidence" (float), "Probabilities"
    (list of float)} for the first batch row.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.InferenceServerHelper import PredictImage

    # A tiny deterministic logits model.
    model = torch.nn.Linear(4, 3)
    tensor = torch.zeros(1, 4)
    result = PredictImage(model, tensor)
    print(result["Prediction"], len(result["Probabilities"]))  # label, 3.

  '''

  # Import torch lazily.
  import torch
  # Disable gradient computation for efficient inference.
  with torch.no_grad():
    # Perform the forward pass through the model.
    modelOutput = model(inputTensor)
    # Handle tuple outputs from wrapped models or specific architectures.
    if (isinstance(modelOutput, tuple)):
      # Extract the first element as the primary logits.
      modelOutput = modelOutput[0]
    # Apply softmax to convert raw logits to a probability distribution.
    probDistribution = torch.softmax(modelOutput, dim=1)
    # Get the maximum confidence score and the predicted class index.
    confScore, classPred = torch.max(probDistribution, dim=1)
  # Return the prediction record for the first row.
  return {
    "Prediction"   : int(classPred[0].item()),
    "Confidence"   : float(confScore[0].item()),
    "Probabilities": probDistribution[0].tolist(),
  }


def ExtractImageFeatures(model, inputTensor):
  r'''
  Extract the pooled feature embedding of an image through a model's forward_features path.

  Models exposing ``forward_features`` (ViTs, timm-style backbones) return
  pre-classifier features; sequence layouts (B, N, D) pool to the CLS token,
  spatial layouts (B, C, H, W) pool over the spatial axes, and anything else
  passes through unchanged. This is the feature-extraction atom of
  embedding services built on classification backbones.

  Parameters:
    model (torch.nn.Module): A model exposing ``forward_features``.
    inputTensor (torch.Tensor): Batched input of shape (1, ...).

  Returns:
    dict: {"Embeddings" (list of float), "FeatureDimension" (int)} of the
    first row.

  Raises:
    AttributeError: If the model exposes no ``forward_features``.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.InferenceServerHelper import ExtractImageFeatures

    # A tiny backbone exposing forward_features.
    class Tiny(torch.nn.Module):
      def __init__(self):
        super.__init__
        self.proj = torch.nn.Linear(4, 8)
      def forward(self, x): return torch.zeros(x.shape[0], 3)
      def forward_features(self, x): return self.proj(x).unsqueeze(1)  # (B, 1, 8).
    feats = ExtractImageFeatures(Tiny, torch.zeros(1, 4))
    print(feats["FeatureDimension"])  # 8.

  '''

  # Import torch lazily.
  import torch
  # Guard on the feature-extraction path.
  if (not (hasattr(model, "forward_features"))):
    # Raise the typed missing-path error.
    raise AttributeError("ExtractImageFeatures requires a model exposing forward_features.")
  # Disable gradient computation for efficient inference.
  with torch.no_grad():
    # Extract features using the model's forward_features method.
    features = model.forward_features(inputTensor)
    # Check if the features have a sequence dimension for Vision Transformers.
    if (features.dim() == 3):
      # Extract the CLS token which is typically at index zero.
      embeddings = features[:, 0, :]
    # Check if the features have spatial dimensions for CNNs.
    elif (features.dim() == 4):
      # Average the features over the spatial dimensions.
      embeddings = features.mean(dim=(2, 3))
      # Handle other potential architectures.
    else:
      # Use the features exactly as they are returned.
      embeddings = features
    # Move embeddings to CPU and convert to a flat numpy array.
    embeddingsNp = embeddings[0].cpu().numpy().ravel()
  # Return the extracted embedding record.
  return {"Embeddings": embeddingsNp.tolist(), "FeatureDimension": int(embeddingsNp.shape[0])}


def BuildInferenceApp(model, device="cpu", imageSize=224, title="HMB Inference API"):
  r'''
  Build a FastAPI application serving a PyTorch image-classification model.

  The factory wires the reusable atoms (:func:`ValidateAndLoadImage`,
  :func:`PreprocessImageToTensor`, :func:`PredictImage`,
  :func:`ExtractImageFeatures`) into a ready-to-serve app with a startup
  health state, JSON health check, single and batch prediction endpoints, a
  file-upload endpoint, a feature-extraction endpoint, and an ONNX export
  endpoint (wrapping ``HMB.PyTorchHelper.ExportModelToONNX``). The caller
  owns the model instance, so the factory is architecture-agnostic: any
  logits-producing PyTorch model works, including timm/ViT backbones with
  ``forward_features``.

  Parameters:
    model (torch.nn.Module): A model in evaluation-ready state (the factory
      switches it to eval and moves it to the device).
    device (str, optional): Target computation device. Default is "cpu".
    imageSize (int, optional): Square input size of the model.
      Default is 224.
    title (str, optional): API title of the OpenAPI document.
      Default is "HMB Inference API".

  Returns:
    fastapi.FastAPI: The configured application (serve with uvicorn).

  Raises:
    ImportError: If fastapi is unavailable.

  Examples
  --------
  .. code-block:: python

    import torch
    from HMB.InferenceServerHelper import BuildInferenceApp

    # Serve any logits model in three lines (run: uvicorn main:app).
    model = torch.nn.Linear(3 * 224 * 224, 2)
    app = BuildInferenceApp(model, device="cpu", imageSize=224, title="Demo API")

  '''

  # Import the web framework lazily so the module imports without it.
  from fastapi import FastAPI, HTTPException, UploadFile
  # Import the validation models lazily.
  from pydantic import BaseModel
  # Import the typing helpers.
  from typing import List, Optional
  # Switch the model to evaluation mode and move it to the device.
  model.to(device)
  # Set the model to evaluation mode for inference.
  model.eval()

  # Initialize the FastAPI application with the configured title.
  app = FastAPI(title=title)

  # Define the schema for the single image request.
  class ImageRequest(BaseModel):
    r'''
    Represent the image request component.

    Examples
    --------
    .. code-block:: python

      from HMB.InferenceServerHelper import ImageRequest

      # Construct the image request component.
      instance = ImageRequest()
      print(instance)

    '''
    # Define the image path field.
    ImagePath: str

  # Define the schema for the batch image request.
  class BatchImageRequest(BaseModel):
    r'''
    Represent the batch image request component.

    Examples
    --------
    .. code-block:: python

      from HMB.InferenceServerHelper import BatchImageRequest

      # Construct the batch image request component.
      instance = BatchImageRequest()
      print(instance)

    '''
    # Define the list of image paths.
    ImagePaths: List[str]

  # Define the schema for the prediction response.
  class PredictionResponse(BaseModel):
    r'''
    Represent the prediction response component.

    Examples
    --------
    .. code-block:: python

      from HMB.InferenceServerHelper import PredictionResponse

      # Construct the prediction response component.
      instance = PredictionResponse()
      print(instance)

    '''
    # Define the predicted class index.
    Prediction: int
    # Define the confidence score of the prediction.
    Confidence: float
    # Define the full probability distribution across all classes.
    Probabilities: List[float]

  # Define the schema for the batch prediction response.
  class BatchPredictionResponse(BaseModel):
    r'''
    Represent the batch prediction response component.

    Examples
    --------
    .. code-block:: python

      from HMB.InferenceServerHelper import BatchPredictionResponse

      # Construct the batch prediction response component.
      instance = BatchPredictionResponse()
      print(instance)

    '''
    # Define the list of predictions.
    Predictions: List[int]
    # Define the list of probability vectors.
    Probabilities: List[List[float]]
    # Define the list of confidence scores.
    Confidences: List[float]

  # Define the schema for the feature extraction response.
  class FeatureResponse(BaseModel):
    r'''
    Represent the feature response component.

    Examples
    --------
    .. code-block:: python

      from HMB.InferenceServerHelper import FeatureResponse

      # Construct the feature response component.
      instance = FeatureResponse()
      print(instance)

    '''
    # Define the extracted feature vector.
    Embeddings: List[float]
    # Define the dimensionality of the feature vector.
    FeatureDimension: int

  # Define the schema for the ONNX export request.
  class OnnxExportRequest(BaseModel):
    r'''
    Represent the onnx export request component.

    Examples
    --------
    .. code-block:: python

      from HMB.InferenceServerHelper import OnnxExportRequest

      # Construct the onnx export request component.
      instance = OnnxExportRequest()
      print(instance)

    '''
    # Define the optional output path for the ONNX model.
    OutputPath: Optional[str] = "deployed_model.onnx"

  # Define the schema for the health check response.
  class HealthResponse(BaseModel):
    r'''
    Represent the health response component.

    Examples
    --------
    .. code-block:: python

      from HMB.InferenceServerHelper import HealthResponse

      # Construct the health response component.
      instance = HealthResponse()
      print(instance)

    '''
    # Define the status of the API.
    Status: str
    # Define the computation device being used.
    Device: str
    # Define the status of the model loading.
    ModelLoaded: bool

  # Define the single-image scoring helper shared by the endpoints.
  def ScoreImage(imagePath):
    r'''
    Validate the file and load the image into memory.

    Parameters:
      imagePath (Any): Value supplied by the caller.

    Examples
    --------
    .. code-block:: python

      # Validate the file and load the image into memory (called inside its enclosing scope).
      result = ScoreImage(imagePath="path/to/input")
      print(result)

    '''
    # Validate the file and load the image into memory.
    imgResized = ValidateAndLoadImage(imagePath, imageSize=imageSize)
    # Preprocess the image array into a model-ready tensor.
    inputTensor = PreprocessImageToTensor(imgResized, device=device)
    # Return the prediction record.
    return PredictImage(model, inputTensor)

  # Define the health check endpoint to monitor API status.
  @app.get("/health", response_model=HealthResponse)
  def HealthCheck() -> dict:
    r'''
    Return the health status dictionary with CamelCase keys.

    Returns:
      dict: The value produced by this callable.

    Examples
    --------
    .. code-block:: python

      # Return the health status dictionary with CamelCase keys (called inside its enclosing scope).
      result = HealthCheck()
      print(result)

    '''
    # Return the health status dictionary with CamelCase keys.
    return {"Status": "Healthy", "Device": str(device), "ModelLoaded": True}

  # Define the prediction endpoint for single image inference.
  @app.post("/predict", response_model=PredictionResponse)
  def PredictResult(request: ImageRequest) -> dict:
    r'''
    Attempt the typed validation and scoring.

    Parameters:
      request (ImageRequest): Value supplied by the caller.

    Returns:
      dict: The value produced by this callable.

    Examples
    --------
    .. code-block:: python

      # Attempt the typed validation and scoring (called inside its enclosing scope).
      result = PredictResult(request=None)
      print(result)

    '''
    # Attempt the typed validation and scoring.
    try:
      # Score the requested image.
      result = ScoreImage(request.ImagePath)
    except FileNotFoundError as exc:
      # Map the typed error to the 404 response.
      raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
      # Map the typed error to the 400 response.
      raise HTTPException(status_code=400, detail=str(exc))
    # Return the prediction record.
    return result

  # Define the batch prediction endpoint.
  @app.post("/predict_batch", response_model=BatchPredictionResponse)
  def PredictBatch(request: BatchImageRequest) -> dict:
    r'''
    Initialize the result accumulators.

    Parameters:
      request (BatchImageRequest): Value supplied by the caller.

    Returns:
      dict: The value produced by this callable.

    Examples
    --------
    .. code-block:: python

      # Initialize the result accumulators (called inside its enclosing scope).
      result = PredictBatch(request=None)
      print(result)

    '''
    # Initialize the result accumulators.
    allPreds, allProbs, allConfs = [], [], []
    # Iterate through each image path in the batch.
    for imgPath in request.ImagePaths:
      # Attempt the typed validation and scoring.
      try:
        # Score the batch image.
        result = ScoreImage(imgPath)
      except FileNotFoundError as exc:
        # Map the typed error to the 404 response.
        raise HTTPException(status_code=404, detail=str(exc))
      except ValueError as exc:
        # Map the typed error to the 400 response.
        raise HTTPException(status_code=400, detail=str(exc))
      # Append the batch results.
      allPreds.append(result["Prediction"])
      # Append the probability vector.
      allProbs.append(result["Probabilities"])
      # Append the confidence.
      allConfs.append(result["Confidence"])
    # Return the batch results.
    return {"Predictions": allPreds, "Probabilities": allProbs, "Confidences": allConfs}

  # Define the image bytes prediction endpoint for direct uploads.
  @app.post("/predict_image_bytes", response_model=PredictionResponse)
  async def PredictImageBytes(file: UploadFile) -> dict:
    r'''
    Import the numpy decoder.

    Parameters:
      file (UploadFile): Value supplied by the caller.

    Returns:
      dict: The value produced by this callable.

    Examples
    --------
    .. code-block:: python

      # Import the numpy decoder (called inside its enclosing scope).
      result = PredictImageBytes(file="path/to/input")
      print(result)

    '''
    # Import the numpy decoder.
    import numpy as np
    # Import the PIL decoder.
    from PIL import Image
    # Import the in-memory stream.
    import io
    # Read the uploaded file bytes.
    fileBytes = await file.read()
    # Decode the uploaded bytes into an RGB array.
    pilImage = Image.open(io.BytesIO(fileBytes)).convert("RGB")
    # Resize to the model input.
    pilImage = pilImage.resize((imageSize, imageSize))
    # Convert the decoded image to a numpy array.
    imgArray = np.array(pilImage)
    # Preprocess the image array into a model-ready tensor.
    inputTensor = PreprocessImageToTensor(imgArray, device=device)
    # Return the prediction record.
    return PredictImage(model, inputTensor)

  # Define the feature extraction endpoint for downstream tasks.
  @app.post("/extract_features", response_model=FeatureResponse)
  def ExtractFeatures(request: ImageRequest) -> dict:
    r'''
    Attempt the typed validation and preprocessing.

    Parameters:
      request (ImageRequest): Value supplied by the caller.

    Returns:
      dict: The value produced by this callable.

    Examples
    --------
    .. code-block:: python

      # Attempt the typed validation and preprocessing (called inside its enclosing scope).
      result = ExtractFeatures(request=None)
      print(result)

    '''
    # Attempt the typed validation and preprocessing.
    try:
      # Validate and load the image.
      imgResized = ValidateAndLoadImage(request.ImagePath, imageSize=imageSize)
      # Preprocess the image to the tensor.
      inputTensor = PreprocessImageToTensor(imgResized, device=device)
    except FileNotFoundError as exc:
      # Map the typed error to the 404 response.
      raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
      # Map the typed error to the 400 response.
      raise HTTPException(status_code=400, detail=str(exc))
    # Attempt the feature extraction.
    try:
      # Extract the features of the image.
      return ExtractImageFeatures(model, inputTensor)
    except AttributeError as exc:
      # Map the missing forward_features path to a 422 response.
      raise HTTPException(status_code=422, detail=str(exc))

  # Define the ONNX export endpoint for edge deployment.
  @app.post("/export_onnx")
  def ExportToOnnx(request: OnnxExportRequest) -> dict:
    r'''
    Import the package ONNX exporter (wrap, never reimplement).

    Parameters:
      request (OnnxExportRequest): Value supplied by the caller.

    Returns:
      dict: The value produced by this callable.

    Examples
    --------
    .. code-block:: python

      # Import the package ONNX exporter (wrap, never reimplement) (called inside its enclosing scope).
      result = ExportToOnnx(request=None)
      print(result)

    '''
    # Import the package ONNX exporter (wrap, never reimplement).
    from HMB.PyTorchHelper import ExportModelToONNX
    # Attempt the export through the package helper.
    try:
      # Export the served model to the requested path.
      ExportModelToONNX(model, request.OutputPath, inputSize=imageSize)
    except Exception as exc:
      # Map any export failure to a 500 response.
      raise HTTPException(status_code=500, detail=f"ONNX export failed: {exc}")
    # Return the success record.
    return {"Message": f"Model exported to ONNX at {request.OutputPath}"}

  # Return the configured application.
  return app
