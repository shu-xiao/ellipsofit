# 重建並發佈 ellipsofit 的 Claude Artifact

這份說明讓任何人（或任何 Claude session）從這個 repo 造出與作者相同的 Claude Artifact 網頁版，
並在 main 更新後把成品更新到最新。GitHub Pages 獨立版見 `webapp/README.md`。

## 1. 成品長什麼樣

一個多檔 Artifact，根目錄是 `webapp/dist/` 的內容（約 34 MB，18 個檔案）：

| 檔案 | 來源 | 用途 |
|---|---|---|
| `index.html` | `webapp/index.html`（嵌入範例資料） | 介面 |
| `core.js`、`jsmat.json` | `webapp/core.js`、`build_jsmat.py` | JS 計算核心與材料表，開頁 0.5 秒可用 |
| `digitize.js` | `webapp/digitize.js` | 曲線圖取點（本機） |
| `worker.js`、`pylib.json` | `webapp/worker.js`、`build_bundle.py` | Pyodide 背景執行緒與全部 Python 原始碼 |
| `pyodide/*` | jsDelivr 的 Pyodide 0.29.5，打包時下載 | **自帶**的 Python 執行環境 |
| `plotly-basic.min.js` | npm `plotly.js-basic-dist-min@2.35.2` | 畫圖（CDN 是後備） |
| `llms.txt` | `webapp/llms.txt` | 給 AI 讀的說明 |

## 2. 一定要知道的限制（CSP）

- Artifact 的 CSP 允許 `<script src>` 從 `cdn.jsdelivr.net/pyodide/` 載入，但 `fetch`（connect-src）只允許同網域。
  Pyodide 從 CDN 載入時，wasm 與 wheel 都是用 fetch 抓的，會**卡在「載入 Python 執行環境」而且沒有錯誤訊息**。
  所以 Pyodide 必須跟著 Artifact 一起發佈（`pyodide/`）。在雲端環境放行 jsDelivr 沒有用，被擋的是使用者的瀏覽器。
- Artifact 不能放 `.zip` / `.whl`，所以 `build_bundle.py` 把它們存成 `*.wasm`，`worker.js` 用 `py._api.install` 安裝，
  並改寫 `pyodide-lock.json` 的 sha256（scipy wheel 有瘦身）。
- 多檔 Artifact 要用「從檔案發佈」（例如 claude-artifacts 的 `publish_files`），不能用單一 HTML 的發佈方式。

## 3. 建置

    bash scripts/build_claude_artifact.sh

需要 Python 3.10+、`curl`、`openssl`、可連 pypi.org 與 cdn.jsdelivr.net。輸出在 `webapp/dist/`，
`webapp/dist/MANIFEST.json` 列出每個檔案的大小與 sha256。CI 的 `artifact-bundle` job 每次都跑這支，
並把結果上傳成可下載的 `claude-artifact-bundle`（Actions → 該次執行 → Artifacts）。

## 4. `.mat` 基板檔（公開 repo 沒有）

作者的成品在 `pylib.json` 裡多放了 9 個 WVASE `.mat` 基板檔（`MgO_g`、`Sapphire_e_sell`、`Sapphire_o_sell`、
`Sapphire_tl`、`SiO2_Palik`、`SiO2_jaw`、`SiO2_thermal`、`SiO_Palik_g`、`Silicon`）。它們不放在公開 repo。

- **不放 `.mat` 也能用**：基板會改用 `materials/` 裡 refractiveindex.info 的公開資料（Si、SiO₂、藍寶石、MgO 等），
  `MANIFEST.json` 的 `mat_files` 是空的。CI 建出來的就是這個版本。
- **要放自己的 `.mat`**：把檔案放在 repo 外的資料夾，`EF_MAT_DIR=/path/to/mats bash scripts/build_claude_artifact.sh`。
  `.mat` 來源例如 WVASE 安裝目錄的材料庫，或自己的量測。不要 commit。
- **更新已經含 `.mat` 的成品**：先下載目前成品的 `pylib.json`，取出再重建，`.mat` 才不會在更新時消失：

      python scripts/extract_mats_from_pylib.py old_pylib.json /tmp/mats
      EF_MAT_DIR=/tmp/mats bash scripts/build_claude_artifact.sh

## 5. 發佈（給 Claude）

- **第一次**：照 `MANIFEST.json` 的 `files`，把每個檔案以相同路徑（`as` = `path`）發佈成新 Artifact，標題「ellipsofit 橢偏擬合」。
- **更新**：先列出現有 Artifact 的檔案（`list_files` 會給 sha256），和 `MANIFEST.json` 比對，只發佈 sha256 不同的檔案（patch 模式，其他檔案保留）。
  通常只有 `index.html`、`core.js`、`digitize.js`、`jsmat.json`、`pylib.json`、`worker.js`、`llms.txt` 會變；`pyodide/*` 只有升級 Pyodide 時才變。
- 若成品原本含 `.mat`，照第 4 節先取出再重建，否則新的 `pylib.json` 會把它們拿掉。
- 作者的成品由一個 Claude 排程任務依上述流程同步到 `main`；`main` 的 Tests 沒通過就不發佈。

## 6. 驗證

1. 本機：`python3 -m http.server 8811 --directory webapp/dist`，再
   `BASE_URL=http://127.0.0.1:8811/ ONLY=S1,S2 node tests/ux/run_ux.js`（需要 Playwright）。應該 23/23 通過。
2. 發佈後在 Artifact 裡：狀態列約 8 秒內出現「Python 已就緒（可以擬合）」；按「載入範例」→ Auto fit（Quick）約 15 秒完成，
   厚度 40.006 nm、MSE ≈ 1.03。若停在「載入 Python 執行環境」，就是 Pyodide 沒有自帶（見第 2 節）。
3. 曲線圖取點：`tests/test_curve_digitizer.py` 會用公開範例資料畫出 WVASE 風格的多角度照片（交叉曲線、紅色 Model Fit 蓋住虛線）
   檢查追蹤誤差。
