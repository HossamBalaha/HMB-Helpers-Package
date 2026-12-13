# PhikonV2 Embeddings Extraction (`PhikonV2_Embeddings_Extraction.py`)

> **Companion example:** [`HMB/Examples/PhikonV2_Embeddings_Extraction.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/PhikonV2_Embeddings_Extraction.py)
> **Modules used:** `HMB.ImagesToEmbeddings` (`TransformersEmbeddingModel`)
> **Audience:** digital-pathology researchers converting whole image datasets into foundation-model feature vectors for classical ML.

---

## 1. The Real-World Problem

Training a pathology classifier from scratch needs millions of tiles. Using a
foundation model (owkin/phikon-v2) as a frozen feature extractor needs only your
dataset and a GPU pass — the embeddings become rows for any sklearn/LightGBM model.
The bottleneck is logistics: walking a class-structured tree, keeping names unique,
and writing one artifact pair (pickle lookup + wide CSV) that downstream code trusts.

## 2. What the Pipeline Does

```mermaid
flowchart LR
    A["datasetFolder/<br/>classA/... classB/..."] --> B["TransformersEmbeddingModel(<br/>'owkin/phikon-v2', device).LoadModel()"]
    B --> C["per class, per image<br/>(skip non-files, wrong ext, 0-byte)"]
    C --> D["GetEmbedding(imagePath)<br/>-> reshape(1, -1)"]
    D --> E["lookupTable['Class_imageName']<br/>= float matrix row"]
    D --> F["CSV row: Filename, Class,<br/>EmbeddingPhikonV2_0..N-1"]
    E --> G["<storageKeyword>.p (pickle)"]
    F --> H["<storageKeyword>.csv"]
    G & H --> I["del + gc.collect +<br/>torch.cuda.empty_cache"]
```

## 3. API Table

| Function | Source | Notes |
|---|---|---|
| `TransformersEmbeddingModel(modelName, device)` | `HMB.ImagesToEmbeddings` | `.LoadModel()` then `.GetEmbedding(imagePath)` → 1×N float matrix; pass any HF-compatible model name to reuse the same script for other backbones |
| `CreateLookupTablePhikonV2(datasetFolder, storageKeyword, modelName, device)` | in-script | The walk + extract + persist loop; device autodetects |

## 4. Configuration (Edit in Script)

`keyword="BreakHis"` · `datasetFolder` (placeholder to edit) ·
`storageKeyword=f"{keyword}PhikonV2"` · accepted extensions:
`.png/.jpg/.jpeg/.tiff/.bmp/.gif`.

## 5. Pitfalls

1. **First run downloads phikon-v2 from the Hugging Face hub** — large; needs network
   and disk. Pre-download once on a connected machine for offline clusters.
2. **No resume support:** rerunning recomputes everything; the pickle is rewritten
   from scratch each time.
3. **A single unreadable image aborts the whole run** — clean the tree (the 0-byte
   guard catches empty files, not corrupt ones).
4. **The CSV is wide** (N embedding columns) — for large datasets the pickle lookup is
   the practical artifact; CSV is for inspection and pandas joins.
5. Keys are `"Class_imageName"` strings — collisions within a class silently overwrite;
   keep filenames unique per class.
