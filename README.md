# captcha-solver and auto selector for tixcraft

## Installation

擴充功能的安裝方式請見 [`extension/README.md`](extension/README.md)。

## 目前使用的模型

ResNet-18 + Transformer encoder + CTC，用 Network Slimming 剪掉 ResNet-18 block 內部 70% 的通道。

| 項目 | 內容 |
|---|---|
| 輸入 | 灰階 1×64×160 |
| Backbone | ResNet-18 的 conv1–layer3（ImageNet 預訓練）。各 block 內部通道 37/33/48/30/72/49，原本是 64/64/128/128/256/256 |
| 序列模型 | 2 層 Transformer encoder（256 維、4 個 head、FFN 512），20 個時間步 |
| 輸出 | CTC，解碼時限制剛好 4 個字母 |
| 參數量 / MACs / FLOPs | 1.83 M / 147 M / 295 M |
| test 準確率（594 張） | fp32 99.16%，int8 98.82% |
| 和原本的 CRNN 相比 | 參數少 4.8 倍、MACs 少 9.4 倍、int8 小 4.4 倍 |

`models/` 裡的檔案：

| 檔案 | 說明 |
|---|---|
| `captcha_model.onnx` | fp32，7.3 MB，Chrome 版使用 |
| `captcha_model.int8.onnx` | int8，2.0 MB，Safari 版使用 |
| `meta.json` | 字元表、前處理（`gray`）、解碼方式（`ctc`、`label_length: 4`）、模型設定和準確率 |
| `split.json` | val / test 的圖片清單 |

訓練方式：`uv run scripts/train_model.py --epochs 60 --sparsity 0.3 --prune 0.7`。訓練、評估和實驗紀錄請見 [`scripts/README.md`](scripts/README.md)。
