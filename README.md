# captcha-solver and auto selector for tixcraft

## Installation

擴充功能的安裝方式請見 [`extension/README.md`](extension/README.md)。

## 模型訓練

Python 環境由 [uv](https://docs.astral.sh/uv/) 管理（Python 3.12，套件版本鎖定在 `uv.lock`）：

```sh
uv sync            # 建立 .venv 並安裝依賴（含 pytest）
uv run pytest -q   # 執行測試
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

所有參數請見 `uv run scripts/train_model.py --help`。訓練時會顯示進度條，每個 epoch 更新 `training_curves.png`（loss、準確率、學習率、γ 稀疏度）；剪枝時另外輸出 `gamma_hist.png`。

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

## 模型比較：原本的 CRNN vs ResNet-18

| | CRNN（原本） | ResNet-18 + Transformer（dense） | ResNet-18 + Transformer（剪枝 70%，**目前使用**） |
|---|---|---|---|
| 架構 | 7 層 CNN + 全連接層，固定輸出 4 碼 | ResNet-18 的 conv1–layer3（ImageNet 預訓練）+ 2 層 Transformer encoder + CTC | 同左，block 內部通道剪掉 70% |
| 參數量 | 8.70 M | 3.85 M（2.3× 少） | 1.83 M（**4.8× 少**） |
| MACs | 1,390 M | 376 M（3.7× 少） | 147 M（**9.4× 少**） |
| FLOPs | 2,780 M | 751 M | 295 M |
| 模型大小（ONNX fp32） | 34.8 MB | 15.4 MB | 7.3 MB |
| 模型大小（ONNX int8） | 8.7 MB | 4.0 MB（2.2× 小） | 2.0 MB（**4.4× 小**） |

- **MACs / FLOPs**：一張 1×64×160 輸入（batch 1）的 Conv、Linear、MatMul 乘加次數，Transformer 裡 attention 的 Q·K 和 A·V 也算在內。FLOPs = 2 × MACs。BatchNorm、LayerNorm、Softmax、激活函數和 pooling 不計入，這也是一般的計算慣例。
- **計算量的分佈**：
  - **CRNN**：幾乎全部（99.8%）在卷積層。第 4 和第 6 層卷積（256→256、512→512 的 3×3 卷積）各佔約 27%。
  - **ResNet-18（dense）**：layer3 佔 45%，layer1 佔 25%，layer2 佔 22%，Transformer 只佔 6%。
  - **ResNet-18（剪枝 70%）**：Transformer 和輸出層不剪，固定是 21 M MACs、1.08 M 參數，佔剪枝後模型 15% 的計算量和 59% 的參數。
- **模型大小**：直接取 `captcha_model.onnx` 和 `uv run scripts/quantize_model.py` 產生的 `captcha_model.int8.onnx` 的檔案大小。

重新計算（也適用於剪枝後的模型）：

```sh
uv run scripts/model_stats.py models runs/tf_dense
```

## 剪枝實驗（2026-12-07）

所有實驗都用同一份切分（train 2802 / val 603 / test 594），test 只在訓練結束後評估一次。test 594 張，1 張 = 0.17%，大約 ±1% 以內的差距都可能只是雜訊。

| 實驗 | 指令 | 各 block 通道數 | 參數量 | MACs | int8 | 剪完 → BN 校正後（val） | test fp32 | test int8 |
|---|---|---|---|---|---|---|---|---|
| 不剪 | `--out-dir runs/tf_dense` | 64/64/128/128/256/256 | 3.85 M | 376 M | 4.0 MB | — | 98.15% | 98.15% |
| 直接剪 50% | `--prune 0.5` | 33/37/90/78/145/65 | 2.34 M | 203 M | 2.5 MB | 0.0% → —¹ | 98.99% | 98.99% |
| 直接剪 70% | `--prune 0.7` | 25/31/43/50/76/44 | 1.84 M | 142 M | 2.0 MB | 0.0% → 0.0% | 98.15% | 96.80% |
| 直接剪 85% | `--prune 0.85` | 23/22/13/21/30/26 | 1.47 M | 96 M | 1.6 MB | 0.0% → 0.0% | 96.13% | 95.45% |
| **稀疏訓練 + 剪 70%** | `--epochs 60 --sparsity 0.3 --prune 0.7` | 37/33/48/30/72/49 | **1.83 M** | **147 M** | **2.0 MB** | **96.0% → 97.7%** | **99.16%** | **98.82%** |

¹ 這組在加入 BN 重新校正之前跑的。事後量到的值約 38%。

**結論**

- **直接剪，50% 以內沒有損失**：fp32 和 int8 都維持在約 99%。
- **直接剪 70%，int8 開始變差**：fp32 沒損失，int8 掉了約 2%（int8 和 fp32 只有 98.7% 的答案相同）。
- **直接剪 85%，fp32 也掉了**：多數層被剪到 `--min-keep 0.1` 的下限，微調也救不回來。
- **稀疏訓練讓剪 70% 變成幾乎沒有損失**：
  - **γ 分成兩群**：選中的 epoch 有 73% 的 γ 正好是 0，剪 70% 只會剪到 γ = 0 的通道（剪枝門檻 = 0）。
  - **微調起點高**：剪完、BN 校正後還有 97.7%，微調第 1 個 epoch 就有 98.2%。直接剪是 24%。
  - **test 準確率**：和 dense 一樣是約 99%。同樣剪 70%，int8 比直接剪多答對 12 張。
- **用「剪枝後 val 準確率」挑 epoch 是必要的**：
  - **剪枝後準確率要很久才上來**：前 25 個 epoch 都低於 20%，第 28–34 個 epoch 不需要的通道陸續歸零，才急速升到 96%。
  - **dense 準確率會挑錯**：照 dense 準確率挑會選到第 6 個 epoch，那時剪 70% 只剩約 1%。
  - **後期不穩定**：第 42 個 epoch 之後 γ 被壓得太小，dense 準確率在 62–97% 之間跳動。挑 epoch 的機制避開了這段，最後選在第 39 個 epoch。
- **剪枝的上限受 Transformer 限制**：Transformer 和輸出層（1.08 M 參數、21 M MACs）不剪，剪越多它佔的比例越大，換到的就越少。

重現實驗：

```sh
uv run scripts/train_model.py --out-dir runs/tf_dense
uv run scripts/train_model.py --prune 0.7 --out-dir runs/v2_prune70
uv run scripts/train_model.py --epochs 60 --sparsity 0.3 --prune 0.7 --out-dir runs/v2_prune70_l0.3
uv run scripts/quantize_model.py --model-dir runs/v2_prune70_l0.3 --eval data/labeled
uv run scripts/model_stats.py runs/tf_dense runs/v2_prune70 runs/v2_prune70_l0.3
```
