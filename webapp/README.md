# ellipsofit 網頁版（Claude Artifact）

瀏覽器裡跑的 ellipsofit，不需要安裝。兩層計算核心：

- **JS 核心**（`core.js` + `jsmat.json`）：開頁約 0.5 秒就能用。讀資料檔、色散模型、多層膜 TMM（Ψ/Δ、T）、
  MSE，負責「只計算模型」、改參數即時預覽、ε₁ε₂ 拖曳調振盪器、ENZ。逐式移植自 Python 核心，
  `tests/test_js_core.py` 用 node 逐點比對（Ψ、Δ、T、n、k、ε 誤差 < 1e-8）。
- **Python 核心**（Pyodide）：擬合、Auto fit、多樣品、Generate Data。上傳資料後才在背景載入（第一次約 30 MB），
  JS 不支援的情況（例如上傳 .mat 材料、非相干膜層）也自動交給 Python。

- `index.html`：介面（資料上傳、膜層模型、擬合設定、Plotly 圖、參數表）
- `core.js`：JS 計算核心；`build_jsmat.py`：從 `pylib.json` 產生 JS 用的材料表 `jsmat.json`
- `worker.js`：背景執行緒，載入 Pyodide 0.29.5 與 `pylib.json`，執行擬合
- `webapi.py`：JSON 進出的薄介面，呼叫 `ellipsometry.core`
- `build_bundle.py`：打包成 `dist/`（`pylib.json` 含 ellipsometry 原始碼、materials、.mat 材料檔，
  以及 Pyodide 沒內建的純 Python 套件 lmfit / asteval / dill / tmm）

打包（一鍵版、`.mat` 處理與發佈步驟見 `docs/CLAUDE_ARTIFACT.md`）：

    bash scripts/build_claude_artifact.sh

手動：

    python3 webapp/build_bundle.py --site-packages <site-packages 目錄>

`--mat-dir` 預設是 `private/data/substrate/`（只有私人 repo 有 .mat 材料檔）；公開 repo 沒有這個資料夾，
打包出來就不含 .mat，基板改用 refractiveindex.info 的對應資料。

然後把 `dist/` 的三個檔案和 `dist/pyodide/` 整個資料夾（約 31 MB）發佈成 Artifact。

注意：Artifact 的 CSP 只允許 script 從 cdn.jsdelivr.net 載入，fetch（connect-src）只允許同網域。
所以 Pyodide 不能從 CDN 載（會停在「載入 Python 執行環境」不動），必須自帶在 `pyodide/` 裡。

## GitHub Pages（獨立版）

`make_standalone.py` 把 Artifact 版轉成不需要 Claude 的網頁：擬合紀錄和材料預設存在瀏覽器 localStorage
（可匯出 / 匯入 JSON），下載改用一般瀏覽器下載（.dat），拍照讀數據（要呼叫 Claude）自動隱藏。

    python3 webapp/build_bundle.py --site-packages ...
    python3 webapp/make_standalone.py webapp/dist/index.html site/index.html
    cp -r webapp/dist/worker.js webapp/dist/pylib.json webapp/dist/core.js webapp/dist/jsmat.json webapp/dist/pyodide site/

`.github/workflows/pages.yml` 在公開 repo 推上 main 時自動做這幾步並部署（Settings → Pages → Source 選 GitHub Actions）。
私人 repo 不會跑這個 workflow。

## 電腦版（desktop.py）
`python webapp/desktop.py` 會：
1. 用 `make_standalone.transform()` 把 `index.html` 轉成獨立版，再注入一小段 adapter。
2. adapter 把 `new Worker('worker.js')` 換成 `EFLocalWorker`：訊息用 POST `/api/msg` 送到本機，結果用 SSE `/api/events` 回來。
3. 後端在子行程直接 import `webapi.py` 跑擬合（不經 Pyodide），只接受白名單內的指令。「停止」會結束子行程再重開一個。
4. 擬合紀錄與材料預設存在 `~/.ellipsofit/records.json`（`--data-dir` 可改），可在頁面上匯出／匯入 JSON。

安全：只綁 127.0.0.1，每個請求要帶啟動時產生的 token，並檢查 Host header。
WSL 下會用 `wslview`、`cmd.exe` 或 `explorer.exe` 打開 Windows 瀏覽器。

