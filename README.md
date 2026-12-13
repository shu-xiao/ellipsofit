# ellipsofit

[![Tests](https://github.com/shu-xiao/ellipsofit/actions/workflows/test.yml/badge.svg)](https://github.com/shu-xiao/ellipsofit/actions/workflows/test.yml)

擬合 ellipsometry 量測資料 (Ψ, Δ, T) 到光學模型，採用橢偏分析的標準工作流程。

## 快速啟動

### 桌面版（推薦，以 `webapp/desktop.py` 為主）
和網頁版同一個畫面、同一份計算核心，但用本機 Python 跑，速度較快，擬合紀錄存在 `~/.ellipsofit/records.json`。只用 Python 標準庫開 127.0.0.1 本機伺服器，不需要另外裝 pywebview 或打包工具；關掉視窗或 Ctrl-C 就結束。
- **Windows 原生 Python**：雙擊 **`run_web.bat`**
- **Windows + WSL**：雙擊 **`run_web_wsl.bat`**（在 WSL 裡跑，Windows 瀏覽器自動打開）
- **Linux / macOS / WSL 終端機**：`bash run_web.sh`（`--port`、`--no-browser`、`--data-dir` 可選）

### 網頁版（不用安裝）
直接打開 https://shu-xiao.github.io/ellipsofit/ ，計算在你的瀏覽器裡跑（Pyodide），擬合紀錄存在這個瀏覽器。

### 舊版 GUI（Streamlit，已不再維護主要功能）
> 舊版介面保留給既有工作流程相容使用；新功能皆以桌面版（`webapp/desktop.py`）與網頁版為主。

- **Windows（WSL 後台）**：雙擊 `run_gui_wsl.bat`（結束：`stop_gui_wsl.bat`）
- **Windows 原生 Python**：雙擊 `run_gui.bat`（http://localhost:8501）
- **macOS**：首次 `chmod +x run_gui.command run_gui.sh stop_gui.sh`，之後雙擊 `run_gui.command`（結束：`bash stop_gui.sh`）
- **Linux / WSL2**：`bash run_gui.sh`（`-d` 背景、`-p 8888` 指定 port，`bash stop_gui.sh` 停止）

Linux 桌面環境另可把 `ellipsofit.desktop` 拖到 `~/.local/share/applications/` 變成應用程式選單項目。

## 功能

- **桌面版 / 網頁版 (`webapp/desktop.py`, `webapp/index.html`)** — 主要介面，支援即時預覽、WVASE LM、Global Fit、多樣品聯合擬合、進階分析與匯出
- **CLI 介面** — `python -m ellipsometry.core.fitter config.yaml` 批次處理
- **舊版 GUI (Streamlit, `gui/app.py`)** — 舊版相容介面
- 14 個內建材料 (Si, SiO2, MgO, Al2O3, TiO2, Au×3, Al)
- 10 種色散模型 (Cauchy, Drude-Lorentz, GenOsc, Tauc-Lorentz, ...)
- 橢偏標準 MSE + Levenberg-Marquardt 擬合
- 三種 fit 模式 (both / e2_only / e1_only)
- 透明基板背面非相干處理（backside correction）

## 安裝

```bash
pip3 install -r requirements.txt
python3 materials/download_materials.py  # 下載內建材料 (已下載則跳過)
```

## 目錄結構

```
ellipsofit/
├── webapp/               ← 主要介面（網頁版 + desktop.py 桌面版）
│   ├── desktop.py        ← 桌面版入口（本機 Python 伺服器）
│   ├── index.html        ← 前端介面
│   ├── core.js           ← 即時預覽計算核心
│   └── webapi.py         ← Python 計算 API
├── ellipsometry/core/    ← 核心模組
│   ├── io.py             ← 讀橢偏儀匯出的 .dat
│   ├── dispersion.py     ← 色散模型
│   ├── tmm_calc.py       ← TMM 計算
│   ├── fitter.py         ← 擬合引擎（亦提供 CLI 入口）
│   └── units.py          ← 單位換算
├── gui/app.py            ← 舊版 Streamlit GUI 入口
├── materials/            ← 內建材料 nk csv
├── data/                 ← 樣品資料（含 3 個 fake 範例）
├── tests/                ← 測試
├── config.example.yaml   ← 完整 config 範例
└── run_web.sh / .bat     ← 桌面版啟動腳本（run_gui.* 為舊版 Streamlit）
```

## 工作流程

1. **啟動桌面版**（`run_web.bat` / `run_web.sh`）→ 上傳 R.dat (與 T.dat 可選) 或點「用範例」
2. **選基板** → Si / MgO / Sapphire / SiO2 / SiO2 thermal
3. **選薄膜**：
   - **built-in**: 內建材料庫直接選（適合已知材料只 fit 厚度）
   - **GenOsc**: 自己組振盪器（含 Lorentz/Gaussian/Drude/Tauc-Lorentz 任意混合）
4. **設擬合參數** → 點「開始擬合」
5. **看結果** → Ψ/Δ/T 對比圖、n,k 色散、最佳化參數表
6. **下載** → config.yaml / nk csv / e1e2 txt / 擬合曲線 csv
