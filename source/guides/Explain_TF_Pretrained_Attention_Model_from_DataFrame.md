# Explain the Pretrained Attention Model (`Explain_TF_Pretrained_Attention_Model_from_DataFrame.py`)

> **Companion example:** [`HMB/Examples/Explain_TF_Pretrained_Attention_Model_from_DataFrame.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/Explain_TF_Pretrained_Attention_Model_from_DataFrame.py) · its training counterpart: [`Train_TF_Pretrained_Attention_Model_from_DataFrame.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/Train_TF_Pretrained_Attention_Model_from_DataFrame.py) (guide: [`Train_TF_Pretrained_Attention_Model_from_DataFrame.md`](Train_TF_Pretrained_Attention_Model_from_DataFrame.md))
> **Modules used:** `HMB.TFHelper`, `HMB.ExplainabilityHelper`
> **Audience:** anyone who must justify *why* a trained attention model predicts what it predicts.

---

## 1. The Real-World Problem

After the multi-trial training driver produces `BestModel.keras`, the reviewer question
arrives: "show me where the model looks." This script answers twice over: globally —
t-SNE/UMAP maps of the GAP feature space showing class separation — and locally — up to
**20 CAM variants** per test image (GradCAM, GradCAM++, XGradCAM, EigenCAM, ScoreCAM,
AttentionRollout, RISE, …), rendered as heatmap overlays.

## 2. What the Pipeline Does

```mermaid
flowchart LR
    A["--model BestModel.keras<br/>--dataRoot (Training/Test/Validation)"] --> B["PrepareDataFrame:<br/>LabelEncoder; category_encoded as STR"]
    B --> C["ImageDataGenerator(rescale=1/255)<br/>.flow_from_dataframe(shuffle=False)"]
    C --> D["BuildPretrainedAttentionModel(compile=False)<br/>+ load_weights"]
    D --> E["FindGlobalPoolingLayer -><br/>feature model from GAP output"]
    E --> F["featModel.predict -><br/>TSNEFeaturesExplainability +<br/>UMAPFeaturesExplainability"]
    D --> G{"--useCAM?"}
    G -- yes --> H["CAMExplainerTensorFlow(...).ProcessImage<br/>x numCAM images"]
    G -- "--camType all" --> I["20 methods per image"]
```

## 3. API Table

| Function | Source | Notes |
|---|---|---|
| `BuildPretrainedAttentionModel` / `FindGlobalPoolingLayer` | `HMB.TFHelper` | Rebuild the exact trained architecture; GAP layer anchors the feature model |
| `TSNEFeaturesExplainability` / `UMAPFeaturesExplainability` | `HMB.ExplainabilityHelper` | Feature-space maps (`--numUMAP` subsamples UMAP) |
| `CAMExplainerTensorFlow(...).ProcessImage` | `HMB.ExplainabilityHelper` | 20 methods: gradcam, gradcampp, xgradcam, eigencam, layercam, scorecam, ablationcam, saliency, smoothgrad, integratedgradients, occlusion, gradxinput, smoothgradcampp, hirescam, attentionrollout, rise, featureablation, vitgradcam, vitxgradcam, viteigencam |

## 4. Key CLI Flags

`--model --baseModelString --attentionBlockStr` (required) · `--dataRoot "Dataset"
--expDir . --imgSize 512 --batchSize 16 --numUMAP 1000 --useCAM --numCAM 32 --camType
gradcam|all --useGPU --alpha 0.45 --dpi 720`

## 5. Pitfalls

1. **The label column is a string for the generator, an int for the labels** — the
   script casts `category_encoded` to `str` for `flow_from_dataframe` and back for
   scoring. Preserve both casts when adapting, or labels silently misalign.
2. **All three split folders must exist** (`Training/Test/Validation/<class>`) — the
   script asserts and refuses otherwise.
3. **`--camType all` × `--numCAM 32` renders 640 heatmap jobs** at 512 px; start with
   one method and `--numCAM 4`.
4. Without `--useGPU`, 512-px CAM passes are CPU-bound; lower `--imgSize` for smoke runs.
