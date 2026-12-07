# captcha-solver and auto selector for tixcraft

## Installation

擴充功能的安裝方式請見 [`extension/README.md`](extension/README.md)。

## 模型訓練

Python 環境由 [uv](https://docs.astral.sh/uv/) 管理（Python 3.12，套件版本鎖定在 `uv.lock`）：

```sh
uv sync   # 建立 .venv 並安裝依賴
```

訓練資料放在 `data/labeled/`，檔名格式是 `<答案>_<任意字串>.png`，例如 `aapo_517d8c90.png`。這個資料夾不會進 git。

```sh
# ResNet-18（ImageNet 預訓練）+ Transformer encoder + CTC，灰階輸入
uv run scripts/train_model.py

# 直接剪枝：一般訓練 → 依 BN γ 剪掉 50% 通道 → BN 重新校正 → 微調
uv run scripts/train_model.py --prune 0.5

# Network Slimming：稀疏訓練 → 剪掉 50% 通道 → BN 重新校正 → 微調
uv run scripts/train_model.py --sparsity 0.3 --prune 0.5

# 原本的 CRNN（固定 4 碼輸出）
uv run scripts/train_model.py --model crnn

# 試跑：只用 300 張、3 個 epoch，輸出到 runs/
uv run scripts/train_model.py --limit 300 --epochs 3 --out-dir runs/smoke
```

資料依檔名 `_` 後面的 ID 雜湊，切成約 train 70% / val 15% / test 15%，清單存在輸出資料夾的 `split.json`。修正標註（改 `_` 前面的答案）或新增圖片時，已有的圖片不會換組：

- **val**：訓練時用來提早停止、調整學習率、挑選最佳 epoch。
- **test**：訓練完成後只評估一次，結果寫進 `meta.json` 的 `test_acc`，不參與任何選擇。比較不同模型時請看這個數字。

剪枝流程（`--prune`，只剪 ResNet-18 每個 block 內部的通道，Transformer 不動）：

1. **稀疏訓練**（加上 `--sparsity` 時）：每一步之後把可剪通道的 BN γ 往 0 縮小 `sparsity × lr`（近端 L1，和 AdamW 分開）。這個階段學習率固定。每個 epoch 都會模擬剪掉 `--prune` 的比例並做 BN 校正，再用這時的 val 準確率挑 checkpoint 和決定何時停止。
2. **剪枝**：依 |γ| 在全部 block 間排序，剪掉最小的 `--prune` 比例，每層至少保留 `--min-keep`。模型會真的重建成比較小的模型。
3. **BN 重新校正**：用 `--recal-batches` 批沒有資料增強的訓練圖，重新估計 BN 的平均和變異數。
4. **微調**：一般訓練，依 val 準確率提早停止。

log 和 `meta.json` 的 `prune` 欄位會記錄三個 val 準確率：剪枝前、剛剪完、BN 校正後。

所有參數請見 `uv run scripts/train_model.py --help`。模型比較（參數量、MACs、FLOPs、大小）和剪枝實驗結果見 [`scripts/README.md`](scripts/README.md)。訓練時會顯示進度條，每個 epoch 更新 `training_curves.png`（loss、準確率、學習率、γ 稀疏度）；剪枝時另外輸出 `gamma_hist.png`。

預設輸出到 `models/`，擴充功能和 `predict.py` 都使用這個資料夾。想實驗而不覆蓋現有模型時，請加上 `--out-dir runs/<名稱>`。`meta.json` 和 ONNX 只在訓練全部完成時寫入，中途中斷不會影響現有模型。

訓練完成後：

```sh
# 產生 int8 版本，並用 test set 評估準確率
uv run scripts/quantize_model.py --eval data/labeled

# 辨識單張圖片
uv run predict.py path/to/captcha.png

# 重新建置擴充功能（前處理和解碼方式會依 models/meta.json 自動切換）
cd extension && npm run build && npm run build:safari
```
