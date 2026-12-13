# Inference Server Demo (`Inference_Server_Demo.py`)

> **Companion example:** [`HMB/Examples/Inference_Server_Demo.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/Inference_Server_Demo.py)
> **Modules used:** `HMB.InferenceServerHelper` (`BuildInferenceApp`, `ValidateAndLoadImage`, `PreprocessImageToTensor`)
> **Run it:** `python -m HMB.Examples.Inference_Server_Demo` (builds a demo model in memory; no files needed)
> **Audience:** engineers wrapping a trained PyTorch classifier in a REST API in one call.

---

## 1. The Real-World Problem

After training, the model must serve. Hand-rolling a FastAPI app invites a dozen
predictable bugs: unvalidated uploads, device mismatches, batch endpoints that
degenerate, response schemas that drift between endpoints. The package ships an app
factory that already solved them; this demo builds a tiny model, wraps it, and probes
**every endpoint** through the FastAPI test client — no port, no curl, no server
process — so you see each JSON contract before deploying.

## 2. What the Pipeline Does

```mermaid
flowchart LR
    A["DemoModel:<br/>nn.Linear(3*64*64, 3)<br/>+ forward_features"] --> B["BuildInferenceApp(model,<br/>device='cpu', imageSize=64,<br/>title='HMB Demo Inference API')"]
    B --> C["TestClient(app)"]
    C --> D1["GET /health"]
    C --> D2["POST /predict<br/>{'ImagePath': path}"]
    C --> D3["POST /predict_batch<br/>{'ImagePaths': [...]}"]
    C --> D4["POST /predict_image_bytes<br/>multipart files={...}"]
    C --> D5["POST /extract_features<br/>-> FeatureDimension"]
    E["temp 50x50 gray PNG"] --> D2 & D3 & D4 & D5
    C --> F["direct atoms:<br/>ValidateAndLoadImage +<br/>PreprocessImageToTensor"]
```

## 3. API Table

| Function | Source | Notes |
|---|---|---|
| `BuildInferenceApp(model, device, imageSize, title)` | `HMB.InferenceServerHelper` | Returns a **FastAPI app** — run with uvicorn: `uvicorn mymodule:app` after storing the returned app |
| `ValidateAndLoadImage(imagePath, imageSize)` | same | Upload validation + resize to the app's `imageSize` |
| `PreprocessImageToTensor(image, device)` | same | The exact preprocessing the endpoints use |
| `TestClient(app)` | fastapi.testclient | In-process endpoint probing (requires fastapi installed even though no server starts) |

**Response keys to quote in client code:** `ImagePath` (request), `ImagePaths`
(batch request), `FeatureDimension` (feature response).

## 4. Adapting to a Real Model

Replace `DemoModel` with your loader — e.g. build a zoo model
(`BuildViTModel(...)` from `HMB.PyTorchClassificationModelsZoo`), `LoadPyTorchDict`
the checkpoint, and pass **the same `imageSize` your model expects** to
`BuildInferenceApp`. Then serve:

```python
app = BuildInferenceApp(model, device="cuda", imageSize=224, title="My Model API")
# uvicorn my_server:app --host 0.0.0.0 --port 8000
```

## 5. Pitfalls

1. **Your model must implement `forward_features`** for `/extract_features` to work —
   plain `nn.Module`s without it raise on that endpoint.
2. **`imageSize` is the contract**: the app resizes every upload to the size you pass
   the factory; a mismatch with the model's expectation yields confident garbage.
3. **fastapi is required** (TestClient) even though the demo never opens a socket —
   it is an API *contract* demo, not a socket demo.
4. The demo writes a temporary image to disk because the JSON endpoints take
   `ImagePath` strings; production callers upload bytes to `/predict_image_bytes`
   instead — keep both patterns in mind when designing your client.
