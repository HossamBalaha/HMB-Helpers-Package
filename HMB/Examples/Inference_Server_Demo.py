r'''
Example: serve any PyTorch image classifier with the HMB inference API.

The example builds a tiny logits model, wires it into the reusable
FastAPI app factory, and probes every endpoint (health, single and batch
prediction, upload prediction, feature extraction) through the test
client. Adapt it by replacing the model build with your own
LoadModel(BuildViTModel(...)) pipeline. Run: python -m HMB.Examples.Inference_Server_Demo
'''

# Import the torch library.
import torch
# Import numpy.
import numpy as np
# Import the app factory and the reusable inference atoms.
from HMB.InferenceServerHelper import BuildInferenceApp, ValidateAndLoadImage, PreprocessImageToTensor


def Main():
 r'''Run the example end-to-end.'''
  # Build a demo model producing 3-class logits from a 64x64 RGB input.
 class DemoModel(torch.nn.Module):
  # Define the demo classifier.
  def __init__(self):
   # Call the parent constructor.
   super().__init__()
   # Build the linear head over the flattened image.
   self.head = torch.nn.Linear(3 * 64 * 64, 3)
  # Define the forward pass.
  def forward(self, x):
   # Flatten the input and produce the logits.
   return self.head(x.flatten(1))
  # Expose pre-classifier features for the /extract_features endpoint.
  def forward_features(self, x):
   # Return the flattened image as the feature embedding.
   return x.flatten(1).unsqueeze(1)

  # Instantiate the demo model.
 model = DemoModel()
  # Build the FastAPI application around it.
 app = BuildInferenceApp(model, device="cpu", imageSize=64, title="HMB Demo Inference API")
  # Import the endpoint test client.
 from fastapi.testclient import TestClient
  # Bind the client to the app.
 client = TestClient(app)

  # Create a demo image on disk.
 import os, tempfile
  # Create the scratch directory.
 tmp = tempfile.mkdtemp()
  # Resolve the demo image path.
 imagePath = os.path.join(tmp, "demo.png")
  # Import the image writer.
 from PIL import Image
  # Write a small RGB image.
 Image.fromarray(np.full((50, 50, 3), 128, dtype=np.uint8)).save(imagePath)

  # Probe the health endpoint.
 print("health:", client.get("/health").json())
  # Probe the single prediction endpoint.
 print("predict:", client.post("/predict", json={"ImagePath": imagePath}).json())
  # Probe the batch prediction endpoint.
 print("predict_batch:", client.post("/predict_batch", json={"ImagePaths": [imagePath, imagePath]}).json())
  # Probe the upload endpoint.
 import io
  # Write the image bytes to an in-memory buffer.
 buffer = io.BytesIO()
  # Encode the image as PNG bytes.
 Image.fromarray(np.full((50, 50, 3), 64, dtype=np.uint8)).save(buffer, format="PNG")
  # Upload and predict.
 print("predict_image_bytes:", client.post("/predict_image_bytes", files={"file": ("demo.png", buffer.getvalue(), "image/png")}).json())
  # Probe the feature extraction endpoint.
 features = client.post("/extract_features", json={"ImagePath": imagePath}).json()
  # Report the feature dimension.
 print("extract_features: dimension", features["FeatureDimension"])

  # Reuse the atoms directly outside the API (same preprocessing contract).
 image = ValidateAndLoadImage(imagePath, imageSize=64)
  # Preprocess to the model tensor.
 tensor = PreprocessImageToTensor(image, device="cpu")
  # Report the direct tensor shape.
 print("direct preprocessing tensor:", tuple(tensor.shape))


if (__name__ == "__main__"):
  # Run the example.
 Main()