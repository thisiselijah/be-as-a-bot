# captcha-solver and auto selector for tixcraft

## 安裝

```sh
npm install
npm run build
```

開啟 Chrome → `chrome://extensions` → 開啟「開發人員模式」→「載入未封裝項目」→ 選擇 `extension/dist`。

更新程式碼後重新執行 `npm run build`，再到 `chrome://extensions` 按外掛的重新載入。

## 設定

Chrome 版在擴充功能的「選項」頁設定，Safari 版在 TixExtension App 裡設定。

| 設定 | 作用 |
|---|---|
| 票數 | 在 `#TicketForm_ticketPrice_*` 自動選擇的張數；設 0 則不選 |
| 圖片驗證碼（僅 Safari） | 「自動填入」：辨識完直接填進 `#TicketForm_verifyCode`。「複製到剪貼簿」：不填入，只把答案寫進剪貼簿，頁面上不顯示任何東西；點輸入框後自己貼上 |
| 逐字輸入（僅 Chrome） | 開啟時文字欄位逐字輸入、字與字之間有停頓；關閉（預設）則一次輸入整串 |
| 驗證碼 | 購票前的驗證頁出現 `#form-ticket-verify` 的輸入框時自動填入（例如序號、信用卡前幾碼）。只填空白的輸入框，不會自動送出；留空則不填 |

### 填入方式

- **Chrome**：透過 `chrome.debugger`（CDP `Input.dispatchKeyEvent`）模擬真的鍵盤輸入，網頁收到的事件都是 `isTrusted: true`。
  - 同意條款是按 Space 勾選，票數是在下拉選單上打數字選取，文字欄位則是逐字輸入。
  - 擴充功能連上分頁期間，Chrome 會在上方顯示「tix_extension 已開始對這個瀏覽器進行偵錯」，這是正常現象。
  - 如果關掉這個提示列，之後到瀏覽器重開前，都會改用一般腳本事件（`isTrusted: false`）填入。
  - 安裝時會要求 `debugger` 權限。
- **Safari**：沒有對應的 API，用一般腳本事件填入（`src/input-synthetic.ts`）。
  - 圖片驗證碼可改成「複製到剪貼簿」（`src/copy.ts`），由你自己貼上，網頁收到的是真實的貼上事件（`isTrusted: true`）。
  - 網頁在沒有使用者操作時不能寫入剪貼簿，所以由 `SafariWebExtensionHandler.swift` 用 `UIPasteboard` 寫入，跟一般複製一樣。
  - 點驗證碼欄位時，網頁會再複製一次。iOS 27 鍵盤建議列的「貼上」只認前景 App（Safari）複製的內容，擴充功能在背景寫入的不算。
  - 寫入失敗時只在 console 留下警告。

## Safari（iOS / macOS）

Safari 沒有 `chrome.offscreen`，所以 Safari 版改在非常駐的 background page 裡直接執行模型（`src/background-safari.ts`），其他程式碼與 Chrome 版共用。

Safari 版沒有 options 頁面，**設定直接在 TixExtension App 裡調整**：

- App 把設定寫進 App Group `group.thisiselijah.tixextension`。
- 擴充功能的 background 透過 `sendNativeMessage` 向 `SafariWebExtensionHandler.swift` 讀取設定（`src/config-safari.ts` 在建置時會取代 `src/config.ts`）。
- 在 App 改完設定後，回到 Safari 重新整理頁面就會生效。

Safari 版使用 int8 量化的模型 `models/captcha_model.int8.onnx`（0.8 MB，fp32 模型是 2.9 MB），以符合 iOS 對擴充功能的記憶體限制。Chrome 版使用 fp32 模型。目前的模型是 ResNet-18（剪枝 80%）+ 1 層 Transformer（秩 64），見 [`scripts/README.md`](../scripts/README.md) 的「單層 + 低秩 + 剪枝實驗」。

```sh
uv run scripts/quantize_model.py   # 從原始模型產生 int8 版本（原始檔不會被修改）
# 也可以順便在 test set 上比較兩個模型的準確率：uv run scripts/quantize_model.py --eval
npm run build:safari               # 輸出到 extension/dist-safari
```

Xcode 專案在 `safari/TixExtension`，它直接參照 `extension/dist-safari` 的檔案，所以改完程式碼只要重跑 `npm run build:safari`，再用 Xcode 重新建置即可。

### 裝到 iPhone

1. Xcode → Settings → Components：安裝對應 iPhone 版本的 iOS platform。
2. 開啟 `safari/TixExtension/TixExtension.xcodeproj`，在 Signing & Capabilities 裡，App 和 Extension 兩個 target 都選你的 Team。免費 Apple ID 也可以，但每 7 天要重新安裝一次。如果 bundle id 衝突，請改掉 `thisiselijah.tixextension`（App Group 也要一起改）。
3. iPhone 開啟「設定 → 隱私權與安全性 → 開發者模式」。
4. Scheme 選 `TixExtension (iOS)`，目標選你的 iPhone，按下 Run。
5. iPhone：「設定 → App → Safari → 延伸功能 → TixExtension」，開啟後把 tixcraft.com 設為「允許」。

### 在 Mac 上測試

Scheme 選 `TixExtension (macOS)` 並執行 → Safari 設定 → 延伸功能 → 勾選 TixExtension。未簽署的版本需要先在「設定 → 開發者」裡開啟「允許未簽署的延伸功能」。

## 打包

```sh
npm run zip                 # Chrome：extension/tix_extension-chrome.zip（manifest.json 在 zip 根目錄，可直接上傳 Chrome Web Store）
npm run build:safari && ../safari/build-ipa.sh
                            # iOS：safari/build/TixExtension-unsigned.ipa
```

IPA 沒有簽章，無法直接安裝到 iPhone。用 AltStore、Sideloadly 這類工具安裝時，會用你的 Apple ID 重新簽章。

GitHub Actions（`.github/workflows/build.yml`）在每次 push 到 `main` 和每個 PR 時都會產生這兩個檔案，可以在該次執行的 Artifacts 下載。push `v*` tag（例如 `git tag v0.1.0 && git push origin v0.1.0`）時，還會把這兩個檔案附到同名的 GitHub Release；Release 不存在的話會自動建立。也可以先在 GitHub 網頁上建立 Release（會同時建立 tag），檔案會在幾分鐘後附上。
