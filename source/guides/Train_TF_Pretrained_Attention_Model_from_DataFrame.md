# Pretrained Attention Model from a DataFrame (`Train_TF_Pretrained_Attention_Model_from_DataFrame.py`)

> **Companion example:** [`HMB/Examples/Train_TF_Pretrained_Attention_Model_from_DataFrame.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/Train_TF_Pretrained_Attention_Model_from_DataFrame.py) · its explainability counterpart: [`Explain_TF_Pretrained_Attention_Model_from_DataFrame.py`](https://github.com/HossamBalaha/HMB-Helpers-Package/blob/main/HMB/Examples/Explain_TF_Pretrained_Attention_Model_from_DataFrame.py)
> **Modules used:** `HMB.TFHelper`, `HMB.DatasetsHelper` (`RawImageFolder`)
> **Audience:** Keras users adding attention blocks to ImageNet backbones, multi-trial.

---

## 1. The Real-World Problem

"Would an ECA block on top of ResNet50V2 beat plain ResNet50V2 on *my* dataset?" is an
experimental-design question: one trial proves nothing, so you need ten trials per
(backbone × attention) cell, consistent encoders, phase discipline (train → evaluate →
aggregate), and identical data pipelines every time. This driver does exactly that from
one DataFrame source of truth: the folder tree is read once into a frame, and every
phase consumes the same frame.

## 2. What the Pipeline Does

```mermaid
flowchart TB
    A["RawImageFolder(basePaths, rootType='dict',<br/>categories).ToDataFrame()"] --> B{"CURRENT_PHASE<br/>(edit the constant)"}
    B -- TRAINING --> C["per trial 1..10:<br/>TrainPretrainedAttentionModelFromDataFrame(<br/>df, columnsMap, labelEncoder, imgShape,<br/>baseModelString='ResNet50V2',<br/>attentionBlockStr='ECA', ...)<br/>-> BestModel.keras per Trial_N"]
    B -- TESTING --> D["EvaluatePretrainedAttentionModelFromDataFrame(<br/>df, modelPath, ...)"]
    B -- STATISTICS --> E["StatisticsPretrainedAttentionModelFromDataFrame(<br/>-> Statistics/ folder"]
    C --> D --> E
```

## 3. API Table

| Function | Source | Notes |
|---|---|---|
| `RawImageFolder(...).ToDataFrame()` | `HMB.DatasetsHelper` | Folder tree → DataFrame (paths + encoded labels + split) |
| `TrainPretrainedAttentionModelFromDataFrame` | `HMB.TFHelper` | Two-stage training (initial + fine-tune), `monitor="val_loss"`, early stopping |
| `EvaluatePretrainedAttentionModelFromDataFrame` | `HMB.TFHelper` | Loads `BestModel.keras`, scores |
| `StatisticsPretrainedAttentionModelFromDataFrame` | `HMB.TFHelper` | Aggregates trials → plots + stats |

## 4. Configuration (Edit in Script)

`CURRENT_PHASE` ∈ {TRAINING, TESTING, STATISTICS, REPORTING, EXPLAINABILITY, ALL}
(default STATISTICS) · `initialEpochs=25`, `fineTuneEpochs=25`, `batchSize=32`,
`imgSize=(512,512)`, `baseModelString="ResNet50V2"`, `attentionBlockStr="ECA"`,
`noOfTrials=10`, `ensureCUDA=True`,
`columnsMap={"imagePath":"image_path","categoryEncoded":"category_encoded","split":"split"}`
· placeholder `baseDir`/`baseStorageDir` to edit. Output:
`Experiments/<BaseModel>_<AttentionBlock>/Trial_N/` + `Statistics/`.

## 5. Pitfalls

1. **The phase is a constant, not a CLI flag** — running "all phases" requires editing
   `CURRENT_PHASE` repeatedly (or writing your own loop).
2. **REPORTING/EXPLAINABILITY pass the gate check but have no code blocks here** —
   those phases live in sibling scripts; don't set them expecting output.
3. **512 px × 10 trials × 50 total epochs with `ensureCUDA=True`** is a multi-day
   GPU commitment; smoke-test with `imgSize=(224,224)`, `noOfTrials=1`.
4. The dataset layout must be `Training/Test/Validation/<class>` — the DataFrame
   builder keys off those literal names.
