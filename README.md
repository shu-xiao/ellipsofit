# ellipsofit

[![Tests](https://github.com/shu-xiao/ellipsofit/actions/workflows/test.yml/badge.svg)](https://github.com/shu-xiao/ellipsofit/actions/workflows/test.yml)

光譜橢偏（Spectroscopic Ellipsometry）量測資料 `(Ψ, Δ, T)` 擬合工具，對齊 WVASE 慣例並提供純瀏覽器版、本機桌面版、Python API 與 CLI。

> **給 AI 助手／自動化代理**：請直接閱讀 [docs/AI_GUIDE.md](docs/AI_GUIDE.md)（簡明入口、API 用法、WVASE 慣例與常見工作流）。

---

## 快速啟動

### 1. 網頁版（免安裝）
直接開啟 **https://shu-xiao.github.io/ellipsofit/**
- 以 Pyodide + JS 雙核心在瀏覽器本機運算，量測資料與材料檔不會上傳到伺服器。
- 例外：「AI 讀圖」是選用功能，你自己填 API Key 並按下讀圖時，選的圖片會直接送到你選的服務商（Google Gemini、OpenAI 或 Anthropic），金鑰只暫存在這個瀏覽器分頁（關掉就清掉）。不用這個功能就不會送出任何東西。
- 擬合紀錄與材料預設保存在本機瀏覽器，支援 JSON 匯出／匯入。

### 2. 桌面版（推薦，速度較快）
與網頁版完全相同的介面，改由本機 Python 執行計算（只用標準庫起 `127.0.0.1` 伺服器，紀錄存在 `~/.ellipsofit/records.json`）：
- **Windows 原生 Python**：雙擊 **`run_web.bat`**
- **Windows + WSL**：雙擊 **`run_web_wsl.bat`**
- **Linux / macOS / WSL 終端機**：`bash run_web.sh`（支援 `--port`、`--no-browser`、`--data-dir`）
- 用系統瀏覽器開頁時，頁面全部關掉約 3 分鐘後本機伺服器會自己結束（`--idle-exit 秒數` 可調，`0` 關閉；`--no-browser` 時不會自動結束）。

```bash
pip install -r requirements.txt
python materials/download_materials.py  # 下載內建材料（已存在會自動跳過）
```

---

## 主要功能

- **Auto fit（Quick / Full）**
  - **Quick**：依材料類別（金屬／半導體／絕緣體）幾秒內粗掃厚度與變體，**自動套用建議模型並立即顯示曲線**；背景接續完成完整擬合、**精修 MSE 前 3 名候選（若收斂出更佳或不同厚度解會主動提醒）**，並在殘差偏高時自動測試表面粗糙層 EMA、補振盪器、背面反射與角度偏移診斷。
  - **Full**：由簡入繁逐步建模（含逐點 `n, k` 與多厚度路線比較）。
  - 進階功能可調整 Quick / Full 粗掃與精修預設迭代次數、一鍵還原預設，並在 Global / Quick / Full 預計耗時較久時即時提醒。
- **資料輸入**
  - 支援 WVASE 匯出 `.dat`（反射 `VASEmethod`、穿透 `RTmethod` / `pT`、`%Depol`、`nm / eV / Å / µm / cm⁻¹`）、簡易兩欄／寬格式／ΨΔ 分開檔（預設 `nm`，表頭寫 `eV` 自動換算或手動切換）。
  - **本機曲線圖取點（免 AI、< 0.3 秒）**：支援手機翻拍螢幕或直接 `Ctrl+V` 貼上截圖，自動找傾斜黑框拉正、去 LCD 摩爾紋、排除紅色 `Model Fit`、動態規劃追蹤暗線虛線。
- **光學模型與擬合引擎**
  - 內建常用基板與材料庫（Si、SiO₂、Al₂O₃、MgO、TiO₂、Au、Al 等），支援上傳 `.mat` / `.csv`。
  - 色散模型：Cauchy、`GenOsc`（Lorentz、Gaussian、Harmonic、Drude、Drude $\rho,\tau$、Tauc-Lorentz、Cody-Lorentz、TOLO、CPM0、Tanguy）、UV/IR Pole（WVASE $A_n\text{ eV}^2$ 慣例）、Bruggeman / Maxwell-Garnett / Linear EMA 耦合表面粗糙層（一鍵插入 50% 粗糙層）。
  - 引擎：WVASE Marquardt（預設）與 `lmfit`，提供 `±90% FOM`、`±90% 統計誤差（sandwich）`、相關矩陣、Global fit（Grid / Random）、Profile likelihood、逐點 `n, k`＋n,k 物理一致性（KK）檢查、厚度掃描、Hampel 異常點過濾與多樣品聯合擬合。
- **結果檢視與匯出**
  - 圖表分頁：`Ψ`、`Δ`、`T`、`ε₁, ε₂`、`n, k`、`殘差`、`⟨ε⟩ 量測`、`拖曳調振盪器`（支援 `nm / eV` 切換與 ENZ 標註）。
  - 頂部即時顯示擬合厚度、MSE、帶隙 $E_g$（半導體）與迭代次數。
  - CSV 匯出（含 UTF-8 BOM，Windows Excel 直接開啟無亂碼）：預設匯出波長＋`ε₁, ε₂` 或 `n, k`，可自選附加原始量測資料、擬合曲線、擬合參數與相關矩陣；另支援 HTML 報告（列印轉 PDF）與 WVASE `e1e2 .txt`。

---

## 目錄結構

```text
ellipsofit/
├── webapp/               # 主要介面（網頁版 + desktop.py 桌面版）
│   ├── index.html        # 前端介面
│   ├── core.js           # JS 預覽與讀檔核心（與 Python 逐點對齊）
│   ├── digitize.js       # 本機曲線圖透視拉正與 DP 追蹤模組
│   ├── webapi.py         # Python 計算橋接 API
│   ├── worker.js         # Pyodide Web Worker
│   └── desktop.py        # 本機桌面版伺服器入口
├── ellipsometry/core/    # 核心光學與擬合模組（io, dispersion, tmm_calc, fitter, autofit, advanced）
├── materials/            # 內建材料光學常數 (.csv)
├── docs/                 # 說明文件（含 AI_GUIDE.md、OSCILLATORS.md、UX_TEST_PLAN.md）
├── tests/                # Python 單元測試、JS/Python 一致性測試、Playwright UX 與隨選 UI 檢查
└── run_web.bat / .sh     # 桌面版一鍵啟動腳本
```

---

## CLI 與測試

```bash
# CLI 批次擬合
python -m ellipsometry.core.fitter config.example.yaml

# 執行單元與雙核心一致性測試
pytest -q

# 隨選 UI 視覺與重疊檢查（手動執行，涵蓋 1920×1080 / 1440×900 / 手機 375×812）
NODE_PATH=<playwright_node_modules> SITE_DIR=tests/ux/.site node tests/ux/ui_audit.js
```


## License & Disclaimer

Licensed under [GNU GPL v3.0](LICENSE). Third-party notices are listed in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt).

*WVASE® and CompleteEASE® are registered trademarks of J.A. Woollam Co., Inc. This project is an independent open-source tool and is not affiliated with, endorsed by, or sponsored by J.A. Woollam Co., Inc.*