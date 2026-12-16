# Windows 7 獨立安裝版（點兩下即用、高效能、使用者可自行修改）實作方案

本文件記錄將 `ellipsofit` 打包為 **Windows 7 SP1 64-bit 獨立軟體** 的實作方案。設計目標同時滿足四個條件：
1. **點兩下即用**：無需預裝 Python、無需預裝現代瀏覽器、不跳黑框、關窗自動結束。
2. **完全離線**：所有材料庫、Plotly 與瀏覽器核心皆內建，避開 Win7 舊憑證／無網路問題。
3. **以效能為重**：原生 CPython + OpenBLAS（比網頁 Pyodide 快 5–15×）＋ Chromium 109 硬體加速繪圖＋核心演算法優化。
4. **使用者可自行修改程式碼**：安裝目錄保留完整明文 `.py` 與 `webapp/`，改完存檔重開立即生效（不需重新打包）。

---

## 1. 架構選型（放棄 PyInstaller 打包原始碼，改用 Embeddable Python）

> [!IMPORTANT]
> **為何不用 PyInstaller 打包 `ellipsometry/`？**
> PyInstaller 會把 `.py` 編譯成 `.pyc` 封進二進位檔，使用者無法直接修改程式碼，也多了一層解壓與 `sys._MEIPASS` 路徑改寫成本。
> 改採 **「內附免安裝 Python 3.8.10 x64 + 明文原始碼 + 極小 Launcher `.exe` + 內附 Chromium 109」**，不但**更簡單、啟動更快、零路徑改造**，而且使用者用任何編輯器就能直接修改程式。

### 目錄結構

```text
ellipsofit/
├── ellipsofit.exe              # 超薄啟動器（無黑框，只負責跑 python\pythonw.exe webapp\desktop.py）
├── python/                     # 內附免安裝 Python 3.8.10 x64（含 numpy 1.24 + scipy 1.10 + lmfit + tmm + PyYAML）
│   ├── pythonw.exe
│   └── Lib/site-packages/
├── browser/                    # 內附可攜式 Chromium 109 x64（Win7 最後支援版）
│   └── chrome.exe
├── ellipsometry/               # 明文 Python 核心（使用者可直接修改，重開即生效）
│   └── core/
├── webapp/                     # 明文前端與本機伺服器（使用者可直接修改）
│   ├── desktop.py
│   ├── webapi.py
│   ├── index.html
│   ├── core.js
│   ├── digitize.js
│   ├── demo_R.dat / demo_T.dat
│   └── plotly-basic.min.js     # 離線 Plotly 2.35.2
└── materials/                  # 內建材料 *.csv（使用者也可直接新增 CSV）
```

### 點兩下後的執行流程
1. 使用者雙擊桌面捷徑（指向 `ellipsofit.exe`）。
2. `ellipsofit.exe`（僅約數十 KB 的無黑框啟動器，可用 C 寫 20 行或 Inno Setup / `pythonw.exe` 捷徑）直接執行 `python\pythonw.exe webapp\desktop.py`。
3. `desktop.py` 在 `127.0.0.1` 啟動 `ThreadingHTTPServer` 與計算子程序，並啟動內附的 `browser\chrome.exe`：
   ```text
   browser\chrome.exe --app=http://127.0.0.1:{port}/ --user-data-dir=<app_data>\profile --no-first-run --no-default-browser-check --disable-extensions
   ```
   - `--app=` 開啟無網址列、無分頁列的獨立應用程式視窗。
4. `desktop.py` 等待瀏覽器行程結束（`proc.wait()`），**關掉視窗即自動結束 Python 後端與計算子程序**，無背景殘留。

---

## 2. 效能優先策略（兼顧可修改性）

| 優化層級 | 具體做法 | 預期效益 | 是否影響使用者修改 |
|---|---|---|---|
| **1. 原生執行環境** | 本機 Python 3.8.10 x64 + NumPy 1.24 (OpenBLAS) + SciPy 1.10 取代網頁 Pyodide WASM | 較網頁版提速 **5–15×**，無 WASM 2 GB 記憶體限制 | 不影響（純 `.py`） |
| **2. 核心演算法優化（Batch 5C，最高 ROI）** | ① 合併 `Fitter.fit` 雙重統計 Jacobian 並支援 `compute_stats=False`（`autofit` 粗掃略過統計）<br>② `incoherent_substrate_vec` 共用膜層相位指數 `exp(-iδ)`（省 4× 重複計算）<br>③ 批次向量化 `point_by_point` 取代逐波長呼叫 `least_squares`<br>④ `desktop.py` Pipe 直傳 JSON 字串（省三層序列化）與 `webapi._clean` NumPy 快速路徑 | Auto-fit 再提速 **30–50%+**；`point_by_point` 提速 **10× 以上**；介面回傳延遲大幅降低 | **完全不影響**（仍為可讀可改的純 Python） |
| **3. 繪圖與互動效能** | 內附 **Chromium 109**（比 PyQt5 `QtWebEngine` 的 Chromium 87 新且支援完整硬體加速） | Plotly 大量光譜點縮放、拖曳振盪器、`digitize.js` 曲線取點皆流暢 | 不影響（明文 HTML/JS） |
| **4. 選配：Cython 加速純數學熱點** | 僅當上述優化後仍需極限速度時，將 `tmm_vec.py` 單獨編譯成選用加速模組 `_tmm_fast.pyd`，主程式採 `try: from ._tmm_fast import ... except ImportError:` fallback | 單次 TMM 再提速 **2–4×** | 使用者刪除 `.pyd` 即可退回修改純 `.py` |

---

## 3. 打包前必做的 4 項小改動（極低改動量）

因為不走 PyInstaller 打包業務碼，**完全不需要改 `sys._MEIPASS` 路徑**，只需做以下 4 件小事：

1. **`webapp/desktop.py`**：
   - **離線 Plotly**（第 330–331 行）：若 `HERE / 'plotly-basic.min.js'` 存在就直接回傳，避免 Win7 連外網 CDN。
   - **內附瀏覽器啟動與關窗收尾**：偵測 `ROOT / 'browser' / 'chrome.exe'` 存在時以 `--app=` 啟動，並於瀏覽器關閉後呼叫 `srv.shutdown()`。
   - **無 Console 保護**：以 `pythonw.exe` 執行時 `sys.stdout` / `sys.stderr` 為 `None`，啟動時若為 `None` 改導向 `~/.ellipsofit/desktop.log` 或 `os.devnull`，避免 `print()` 報錯。
   - 依 [TODO.md](../TODO.md) 的 `## 桌面版` 補齊 `Backend.stop()` `kill()`/`close()` 與 Windows SSE `ConnectionAbortedError` 處理。
2. **`webapp/index.html`**：
   - 第 21 行 `background: light-dark(var(--acc), #102a7a)` 改為一般 CSS 變數（`light-dark()` 需 Chrome 123+，在 Chrome 109 會失效）。
   - 第 121 行 `:has()` 在 Chrome 109 已支援，**不需修改**。
3. **守住 Python 3.8 相容紅線**：
   - 清除 `ellipsometry/core/dispersion.py:500` 死碼 `np.trapezoid`（NumPy 2.0 專用）。
   - `ellipsometry/core/tmm_vec.py:213` 的 `list | None` 改為 `Optional[list]`。
   - 桌面版路徑檢查使用 `os.path.commonpath()` 而非 Python 3.9+ 的 `Path.is_relative_to()`。
4. **準備一個極薄的 `ellipsofit.exe` 啟動器**（或直接用 Inno Setup 建立指向 `python\pythonw.exe "webapp\desktop.py"` 的捷徑）：
   - 若希望使用者在資料夾裡也能直接點兩下 `.exe`：寫一支 15 行 C 程式（編譯為 GUI subsystem `/SUBSYSTEM:WINDOWS`，不跳黑框），呼叫 `CreateProcessW("python\\pythonw.exe", "webapp\\desktop.py")` 即可，體積 < 50 KB。

---

## 4. 建置步驟（於 Windows 10/11 產出給 Win7 SP1 x64 使用）

### 步驟 1：組裝免安裝 Python 3.8.10 x64 環境
1. 下載官方 **Python 3.8.10 Windows embeddable package (64-bit)** 解壓至 `dist\ellipsofit\python\`。
2. 編輯 `python\python38._pth`：取消註解 `import site`，並加上一行 `..`（讓 Python 自動找到上層的 `ellipsometry/` 與 `webapp/`）。
3. 安裝核心相依至 `dist\ellipsofit\python\Lib\site-packages\`（省略 `jupyter`/`matplotlib`/`plotly`/`streamlit` 縮小體積；若使用 `_NumpyTable` 甚至可省略 `pandas`）：
   ```powershell
   py -3.8 -m pip install --target dist\ellipsofit\python\Lib\site-packages ^
     "numpy==1.24.4" "scipy==1.10.1" "pandas==2.0.3" PyYAML lmfit tmm uncertainties
   ```

### 步驟 2：複製明文原始碼、離線 Plotly 與內附 Chromium 109
1. 複製 `ellipsometry/`、`webapp/`、`materials/` 至 `dist\ellipsofit\`（排除 `__pycache__`、`.pyc`）。
2. 放入 `plotly-basic-2.35.2.min.js` 至 `dist\ellipsofit\webapp\plotly-basic.min.js`。
3. 將可攜式 **Chromium 109 x64** 解壓至 `dist\ellipsofit\browser\`。
4. 放入薄啟動器 `ellipsofit.exe` 至 `dist\ellipsofit\`。

### 步驟 3：打包為單檔安裝程式（Inno Setup）或免安裝 ZIP
- **Inno Setup 安裝程式**：
  - 預設安裝至 `{localappdata}\ellipsofit`（**使用者目錄無需系統管理員權限**，方便使用者直接修改裡面的 `.py` / `index.html` 而不被 Windows UAC 擋下！）。
  - 內附 **VC++ 2015–2019 Redistributable (x64)**（含 Win7 SP1 必需的 Universal C Runtime），安裝時自動靜默安裝。
  - 建立桌面與開始功能表捷徑。
- **免安裝版**：直接將 `dist\ellipsofit\` 壓成 `.zip`（約 130–160 MB），解壓後點兩下 `ellipsofit.exe` 即可使用。

---

## 5. Windows 7 實機／VM 實測檢查清單

測試時建議先**拔除網路線或停用網卡**，並在未安裝 Python、未安裝現代瀏覽器（僅系統預設 IE11）的 Win7 環境下逐項確認：

### A. 目標機系統環境檢查（測試前確認）
- [ ] **確認為 64-bit SP1**：按 `Win+R` 輸入 `winver` 確認為 Windows 7 **Service Pack 1**；於命令提示字元執行 `wmic os get caption,osarchitecture` 確認為 **64-bit**。
- [ ] **檢查 Universal C Runtime (UCRT / KB2999226)**：確認 `C:\Windows\System32\ucrtbase.dll` 是否存在（若為乾淨未更新的 Win7 SP1，實測離線安裝檔是否能自動補裝內附的 `vc_redist.x64.exe`，不會跳出 `遺失 api-ms-win-crt-runtime-l1-1-0.dll`）。
- [ ] **確認完全斷網**：`ping 8.8.8.8` 失敗，確保後續所有功能皆為 100% 離線運作。

### B. 安裝、攜帶與啟動檢查
- [ ] **免管理員權限安裝**：以一般使用者帳號執行 `ellipsofit-setup-win7-x64.exe`，預設安裝至 `{localappdata}\ellipsofit` 過程無需 UAC 提權（除非系統缺 VC++ runtime 需要補裝一次）。
- [ ] **攜帶版隨身碟測試**：將解壓後的資料夾移至含**空白或中文路徑**（例如 `D:\實驗室 軟體\ellipsofit`），點兩下啟動仍正常運作。
- [ ] **點兩下體驗**：雙擊桌面捷徑或 `ellipsofit.exe`，**不跳黑色終端機視窗**，5 秒內開啟獨立應用程式視窗（無瀏覽器網址列與分頁列）。
- [ ] **攜帶模式資料儲存**：測試傳入 `--data-dir .\user_data` 時，擬合紀錄確實寫入程式資料夾內的 `user_data\records.json` 而非 `C:\Users\<user>\.ellipsofit`。

### C. 介面與 Chromium 109 相容性檢查
- [ ] **深淺色主題與頁首配色**：切換亮／暗色主題，頁首背景與文字清晰正常（驗證 `index.html:21` 的 `light-dark()` 已替換）。
- [ ] **字型與符號顯示**：中文介面、希臘字母（`Ψ`, `Δ`, `ε₁`, `ε₂`, `λ`）及表格排版無亂碼或重疊。
- [ ] **斷網離線繪圖**：載入內建 Demo R+T，確認本地 `/plotly-basic.min.js` 載入成功，圖表縮放、平移、Hover 數值與匯出圖檔皆正常（F12 Console 無 Plotly CDN 404、SRI 或網路錯誤）。

### D. 核心計算、效能與 I/O 檢查
- [ ] **載檔與材料庫**：上傳本機 `.dat`（反射／穿透）與自訂 `.csv` 材料檔皆正常解析；內建材料選單（Si、SiO₂、Al₂O₃、Au 等）全部可選且無需連網。
- [ ] **擬合效能與功能**：執行 **Quick Auto-fit**、**Full Auto-fit**、手動微調與**拖曳調振盪器**，確認計算流暢且無 `NaN` 或崩潰。
- [ ] **曲線取點 (`digitize.js`)**：貼上截圖（`Ctrl+V`）或上傳圖片，確認 Canvas 透視拉正與追蹤取點正常。
- [ ] **匯出與紀錄**：匯出 CSV（確認 UTF-8 BOM 在 Windows Excel 開啟無亂碼）、匯出 HTML 報告、儲存擬合紀錄後重開軟體可正常讀回。

### E. 使用者自行修改程式碼驗證
- [ ] **無權限阻擋修改**：以一般使用者帳號直接用記事本修改 `ellipsometry/core/` 或 `webapp/index.html`（例如改動介面標題文字），存檔不會被 UAC 拒絕。
- [ ] **修改立即生效**：關閉後重開軟體，修改內容立刻生效；於 `materials/` 放入新 `.csv` 材料檔，重開後可於選單看到。

### F. 異常復原與行程乾淨收尾
- [ ] **中斷長擬合**：啟動 Full Auto-fit 或 Global fit 後按下「停止」，確認能立即中斷並自動重啟計算子程序，之後可繼續正常擬合。
- [ ] **關窗無殘留行程**：直接按視窗右上角 `X` 關閉後，開啟 Windows 工作管理員（`Ctrl+Shift+Esc`），確認背景**沒有殘留** `pythonw.exe`、`python.exe`、`ellipsofit.exe` 或內附的 `chrome.exe`。
- [ ] **連續重複開關**：關閉後立刻再次點兩下啟動，確認 port 不會衝突或卡住。
- [ ] **完整移除**：從「控制台 → 程式和功能」解除安裝（或直接刪除攜帶版資料夾），確認安裝目錄乾淨移除。
