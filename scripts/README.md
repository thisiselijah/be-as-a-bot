# 模型訓練與實驗紀錄

目前使用的模型見根目錄的 [`README.md`](../README.md)。以下指令都在 repo 根目錄執行。

## 訓練

Python 環境由 [uv](https://docs.astral.sh/uv/) 管理（Python 3.12，套件版本鎖定在 `uv.lock`）：

```sh
uv sync   # 建立 .venv 並安裝依賴
```

訓練資料是 `data/manifest.jsonl` 加上 `data/raw/` 裡的圖片，`data/` 不會進 git。manifest 每行一張圖：

```json
{"file": "raw/001ae37ca1da6278.png", "sha256": "001ae37c…", "label": "QERU", "split": "test", "source": "qeru_95ea4c72.png"}
```

- 標註和分組只記在 manifest，圖片檔名是內容的 sha256 前 16 碼，所以同一張圖不會重複加入。
- 用 `scripts/captcha_manifest.py` 管理：

```sh
uv run scripts/captcha_manifest.py add new_images/            # 匯入 <答案>_<任意字串>.png（複製進 raw/，重複的圖會跳過）
uv run scripts/captcha_manifest.py add img.png --label ABCD   # 單張圖，直接給答案
uv run scripts/captcha_manifest.py relabel qeru_95ea4c72.png QERV   # 修正標註：用原檔名、raw 檔名或 sha 開頭
uv run scripts/captcha_manifest.py relabel                      # 互動式：逐張顯示 data/review/ 裡的圖，輸入標註後放回 raw/
uv run scripts/captcha_manifest.py check                      # 檢查檔案、hash、重複、標註和各組數量
```

```sh
# ResNet-18（ImageNet 預訓練）+ Transformer encoder + CTC，灰階輸入
uv run scripts/train_model.py

# 直接剪枝：一般訓練 → 依 BN γ 剪掉 50% 通道 → BN 重新校正 → 微調
uv run scripts/train_model.py --prune 0.5

# Network Slimming：稀疏訓練 → 剪掉 50% 通道 → BN 重新校正 → 微調
uv run scripts/train_model.py --sparsity 0.3 --prune 0.5

# 一次稀疏訓練、多個剪枝比例：從訓練好的 dense 模型開始，每個比例輸出到 runs/r18_sparse/p<比例>/
uv run scripts/train_model.py --init runs/tf_dense --sparsity 0.3 \
    --prune 0.5 0.7 0.8 0.9 --epochs 40 --out-dir runs/r18_sparse

# 之後想試別的比例，不用重新稀疏訓練：從存下來的 checkpoint 剪枝和微調
uv run scripts/train_model.py --from-sparse runs/r18_sparse --prune 0.85

# 低秩分解：Transformer 的 Linear 用 SVD 截成秩 64，再微調（不重新訓練）
uv run scripts/train_model.py --init runs/tf_dense --rank 64 --out-dir runs/tf_r64

# 剪枝加低秩分解：剪完、BN 校正後接著分解，一次微調兩者
uv run scripts/train_model.py --init runs/tf_dense --sparsity 0.3 --prune 0.7 --rank 64 --out-dir runs/r18_p70_r64

# 中間層 CTC：第 1 層的輸出也要能自己解碼
uv run scripts/train_model.py --inter-ctc 0.3 --out-dir runs/tf_ictc

# 原本的 CRNN（固定 4 碼輸出）
uv run scripts/train_model.py --model crnn

# 試跑：只用 300 張、3 個 epoch，輸出到 runs/
uv run scripts/train_model.py --limit 300 --epochs 3 --out-dir runs/smoke
```

每張圖屬於 train / val / test 哪一組，寫在 manifest 的 `split` 欄位。建立時用固定 seed 精確切成 70% / 15% / 15%，之後 `add` 的新圖依內容 hash 分組（約 70 / 15 / 15）。修正標註或新增圖片時，已有的圖片不會換組。每次訓練用到的 val / test 清單和 manifest 的 hash 存在輸出資料夾的 `split.json`：

- **val**：訓練時用來提早停止、調整學習率、挑選最佳 epoch。最佳 epoch 先比 val 準確率，同分再比 val loss（越低越好），所以 val 準確率到 100% 之後，仍會繼續挑 loss 更低的 epoch。
- **test**：訓練完成後只評估一次，結果寫進 `meta.json` 的 `test_acc`，不參與任何選擇。比較不同模型時請看這個數字。

剪枝流程（`--prune`，只剪 ResNet-18 每個 block 內部的通道，Transformer 不動）：

1. **稀疏訓練**（加上 `--sparsity` 時）：每一步之後把可剪通道的 BN γ 往 0 縮小 `sparsity × lr`（近端 L1，和 AdamW 分開）。這個階段學習率固定。每個 epoch 都會對 `--prune` 的**每一個**比例模擬剪枝和 BN 校正，量 val 準確率和 loss。每個比例各自保留表現最好的 epoch（準確率相同時看 loss），存成 `checkpoint_sparse_p<比例>.safetensors`。這個階段不做提前停止，一定跑滿 `--epochs`：剪枝比例高時，要等 L1 把夠多的 γ 壓到 0，剪完的準確率才會從 0% 開始上升，這需要幾十個 epoch。設定和選擇結果寫在 `sparse.json`，每個 epoch 更新，所以中斷的稀疏訓練也能用 `--from-sparse` 接著剪。
   - log 一開始會估計「沒用到的 γ 要幾個 epoch 才會被壓到 0」，太慢會警告。用 0.3 時，60 個 epoch 後有 73% 的通道 γ = 0。
   - `--init <資料夾>`：從訓練好的 dense 模型開始，不必從 ImageNet 權重重新訓練。
   - `--from-sparse <資料夾>`：跳過訓練，把已經存下來的每個稀疏 checkpoint 都剪成新的比例，選 val 最好的那個接著微調。
2. **剪枝**：依 |γ| 在全部 block 間排序，剪掉最小的 `--prune` 比例，每層至少保留 `--min-keep`。模型會真的重建成比較小的模型。
3. **BN 重新校正**：用 `--recal-batches` 批沒有資料增強的訓練圖，重新估計 BN 的平均和變異數。
4. **微調**：一般訓練，依 val 準確率提早停止。

log 和 `meta.json` 的 `prune` 欄位會記錄三個 val 準確率（剪枝前、剛剪完、BN 校正後），以及從哪個稀疏 epoch 剪的（`sparse_epoch`）。只給一個 `--prune` 比例時，結果直接寫在 `--out-dir`（和以前一樣）；給多個比例或用 `--from-sparse` 時，每個比例各有一個子資料夾。

低秩分解（`--rank R`）：Transformer 每一層的 qkv、輸出投影和 FFN 兩層都是 Linear。每個 m×n 的權重 W 用截斷 SVD 換成兩個小矩陣（n→R、R→m），只在 R×(m+n) < m×n、參數真的變少時才換。例如 256×256 的投影層要 R < 128 才會分解。分解後用 `--finetune-epochs` 和 `--finetune-lr` 微調。秩記在 `meta.json` 的 `model.rank`，分解前後的 val 準確率和參數量記在 `lowrank`。有剪枝時，分解接在 BN 校正之後，同一次微調一起處理。`--init` 加上 `--rank` 或 `--prune`、但沒有 `--sparsity` 時，不會重新訓練，直接分解或剪枝 `--init` 的模型。

在 `runs/tf_dense` 上的測量（val，只做 SVD、還沒微調）：

| 秩 | val 準確率 | val loss | 參數 | encoder MACs |
|---|---|---|---|---|
| 原始（256） | 99.10% | 0.0319 | 3.85 M | 21.4 M |
| 128 | 99.10% | 0.0304 | 3.59 M | — |
| 64 | 98.92% | 0.0304 | 3.20 M | 8.3 M |
| 32 | 98.92% | 0.0346 | 3.00 M | — |

中間層 CTC（`--inter-ctc W`）：除了最後一層，前面每一層 Transformer 的輸出也經過同一組 LayerNorm 和輸出層，算一次 CTC loss，所以不增加參數。loss = (1−W)·最後一層的 CTC + W·前面各層 CTC 的平均。每一層都要能自己解碼，後面的層就變成修正前面的錯誤。需要 `--layers 2` 以上。

- val 的 loss 和準確率只看最後一層，可以直接和沒有用中間層 CTC 的實驗比較。訓練 loss 包含中間層的部分，所以不能直接比較。
- 每個 epoch 都會記錄「只用前 k 層」的 val 準確率（`history.json` 的 `exit_val_acc`，曲線圖上的點線）。最終模型的這個數字也會寫進 `meta.json`。沒用 `--inter-ctc` 時也會記錄，方便比較。
- ONNX 匯出和推論只用最後一層的輸出，不受影響。

所有參數請見 `uv run scripts/train_model.py --help`。模型比較（參數量、MACs、FLOPs、大小）和剪枝實驗結果見下方。訓練時會顯示進度條，每個 epoch 更新 `training_curves.png`（loss、準確率、學習率、γ 稀疏度）；剪枝時另外輸出 `gamma_hist.png`。

預設輸出到 `models/`，擴充功能和 `predict.py` 都使用這個資料夾。想實驗而不覆蓋現有模型時，請加上 `--out-dir runs/<名稱>`。`meta.json` 和 ONNX 只在訓練全部完成時寫入，中途中斷不會影響現有模型。

訓練完成後：

```sh
# 產生 int8 版本，並用 test set 評估準確率
uv run scripts/quantize_model.py --eval

# 辨識單張圖片
uv run predict.py path/to/captcha.png

# 重新建置擴充功能（前處理和解碼方式會依 models/meta.json 自動切換）
cd extension && npm run build && npm run build:safari
```

## 模型比較：原本的 CRNN vs ResNet-18

| | CRNN（原本） | ResNet-18 + Transformer（dense） | 剪枝 70%（上一版） | 1 層 + 秩 64 + 剪枝 80%（**目前使用**） |
|---|---|---|---|---|
| 架構 | 7 層 CNN + 全連接層，固定輸出 4 碼 | ResNet-18 的 conv1–layer3（ImageNet 預訓練）+ 2 層 Transformer encoder + CTC | 同左，block 內部通道剪掉 70% | 1 層 Transformer，Linear 分解成秩 64，block 內部通道剪掉 80% |
| 參數量 | 8.70 M | 3.85 M（2.3× 少） | 1.83 M（4.8× 少） | 0.72 M（**12.1× 少**） |
| MACs | 1,390 M | 376 M（3.7× 少） | 147 M（9.4× 少） | 88 M（**15.8× 少**） |
| FLOPs | 2,780 M | 751 M | 295 M | 176 M |
| 模型大小（ONNX fp32） | 34.8 MB | 15.4 MB | 7.3 MB | 2.9 MB |
| 模型大小（ONNX int8） | 8.7 MB | 4.0 MB（2.2× 小） | 2.0 MB（4.4× 小） | 0.8 MB（**10.9× 小**） |

- **MACs / FLOPs**：一張 1×64×160 輸入（batch 1）的 Conv、Linear、MatMul 乘加次數，Transformer 裡 attention 的 Q·K 和 A·V 也算在內。FLOPs = 2 × MACs。BatchNorm、LayerNorm、Softmax、激活函數和 pooling 不計入，這也是一般的計算慣例。
- **計算量的分佈**：
  - **CRNN**：幾乎全部（99.8%）在卷積層。第 4 和第 6 層卷積（256→256、512→512 的 3×3 卷積）各佔約 27%。
  - **ResNet-18（dense）**：layer3 佔 45%，layer1 佔 25%，layer2 佔 22%，Transformer 只佔 6%。
  - **ResNet-18（剪枝 70%）**：Transformer 和輸出層不剪，固定是 21 M MACs、1.08 M 參數，佔剪枝後模型 15% 的計算量和 59% 的參數。
  - **1 層 + 秩 64 + 剪枝 80%**：Transformer 降到 4.1 M MACs，只佔 5%。layer1、layer2、layer3 各約 25 M MACs，conv1 有 8 M。
- **模型大小**：直接取 `captcha_model.onnx` 和 `uv run scripts/quantize_model.py` 產生的 `captcha_model.int8.onnx` 的檔案大小。

重新計算（也適用於剪枝後的模型）：

```sh
uv run scripts/model_stats.py models runs/tf_dense
```

## 單層 + 低秩 + 剪枝實驗（2026-12-09）

資料用 manifest 的切分（train 2590 / val 555 / test 555），並修正了 8 筆標註錯誤。選 epoch 的規則：先比 val 準確率，同分比 val loss。稀疏訓練一律 `--sparsity 0.3 --min-keep 0.05`，從 `runs/tf_l1`（1 層，從頭訓練）出發，剪完、BN 校正後再做秩 64 的低秩分解，最後一起微調。

| 模型 | 參數量 | MACs | val | val loss | test fp32 |
|---|---|---|---|---|---|
| 2 層（`tf_dense`） | 3.85 M | 376 M | 100% | 0.0062 | 99.82% |
| 2 層 + 秩 64 | 3.20 M | 362 M | 100% | 0.0015 | 99.82% |
| 1 層 | 3.33 M | 365 M | 100% | 0.0030 | 99.64% |
| 1 層 + 秩 64 | 3.00 M | 358 M | 100% | 0.0013 | 99.28% |
| 1 層 + 秩 64 + 剪 0.5（稀疏 40 epoch） | 1.68 M | 198 M | 100% | 0.0016 | 99.46% |
| 1 層 + 秩 64 + 剪 0.7（稀疏 40 epoch） | 0.92 M | 129 M | 99.82% | 0.0017 | 99.46% |
| **1 層 + 秩 64 + 剪 0.8（稀疏 40 epoch，目前使用）** | **0.72 M** | **88 M** | **99.82%** | **0.0032** | **99.10%**（int8 99.46%） |
| 1 層 + 秩 64 + 剪 0.9（稀疏 40 epoch） | 0.52 M | 56 M | 96.22% | 0.0498 | 94.05% |
| 1 層 + 秩 64 + 剪 0.9（稀疏 80 epoch） | 0.53 M | 56 M | 99.64% | 0.0127 | 98.56% |

## 剪枝實驗（2026-12-07）

所有實驗都用同一份切分（train 2802 / val 603 / test 594，改用 manifest 之前的舊資料：當時有 296 組重複圖片，test 有 81 張在 train / val 有相同的圖，還有 5 張標註錯誤），test 只在訓練結束後評估一次。test 594 張，1 張 = 0.17%，大約 ±1% 以內的差距都可能只是雜訊。

| 實驗 | 指令 | 各 block 通道數 | 參數量 | MACs | int8 | 剪完 → BN 校正後（val） | test fp32 | test int8 |
|---|---|---|---|---|---|---|---|---|
| 不剪 | `--out-dir runs/tf_dense` | 64/64/128/128/256/256 | 3.85 M | 376 M | 4.0 MB | — | 98.15% | 98.15% |
| 直接剪 50% | `--prune 0.5` | 33/37/90/78/145/65 | 2.34 M | 203 M | 2.5 MB | 0.0% → —¹ | 98.99% | 98.99% |
| 直接剪 70% | `--prune 0.7` | 25/31/43/50/76/44 | 1.84 M | 142 M | 2.0 MB | 0.0% → 0.0% | 98.15% | 96.80% |
| 直接剪 85% | `--prune 0.85` | 23/22/13/21/30/26 | 1.47 M | 96 M | 1.6 MB | 0.0% → 0.0% | 96.13% | 95.45% |
| **稀疏訓練 + 剪 70%** | `--epochs 60 --sparsity 0.3 --prune 0.7` | 37/33/48/30/72/49 | **1.83 M** | **147 M** | **2.0 MB** | **96.0% → 97.7%** | **99.16%** | **98.82%** |

¹ 這組在加入 BN 重新校正之前跑的。事後量到的值約 38%。
