<p align="center">
  <a href="README.md">English</a> | <b>繁體中文</b>
</p>

# ellipsofit

[![Tests](https://github.com/shu-xiao/ellipsofit/actions/workflows/test.yml/badge.svg)](https://github.com/shu-xiao/ellipsofit/actions/workflows/test.yml)
[![Live Web App](https://img.shields.io/badge/Try%20Live-Browser%20App-0ea5e9)](https://shu-xiao.github.io/ellipsofit/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

光譜橢偏（Spectroscopic Ellipsometry）量測資料 `(Ψ, Δ, T)` 光學建模與擬合工具，對齊 WVASE 慣例並提供**純瀏覽器免安裝版（Pyodide + JS）**、**本機桌面版**、**Python API** 與 **CLI**。

> **給 AI 助手／自動化代理**：請直接閱讀 [docs/AI_GUIDE.md](docs/AI_GUIDE.md)（架構入口、API 用法、WVASE 慣例與常見工作流）。

<!-- 放入介面截圖或 GIF 到 docs/assets/hero_demo.png 後，取消下面註解即可顯示
![ellipsofit 網頁版擬合 Ψ、Δ 與光學常數介面](docs/assets/hero_demo.png)
-->

## 為什麼選擇 ellipsofit？

| 特性 | 商業軟體（WVASE / CompleteEASE） | 純程式碼 Python 套件 | **ellipsofit** |
| :--- | :--- | :--- | :--- |
| 授權與平台 | 付費授權、僅限 Windows | 免費、跨平台 | **免費開源（GPLv3）、瀏覽器 / Win / macOS / Linux** |
| 互動式圖形介面 | 有 | 無 | **有（免安裝網頁版＋本機桌面版）** |
| WVASE 慣例與 Marquardt | 原生 | 各異 | **對齊（UV/IR pole、FOM、GenOsc、EMA）** |
| 離線曲線圖取點 | 無 | 無 | **內建（< 0.3 秒，透視校正＋去摩爾紋）** |
| Python API 與 CLI 批次 | 有限 | 有 | **有** |

## 快速啟動

### 1. 網頁版（免安裝）
直接開啟 **[https://shu-xiao.github.io/ellipsofit/](https://shu-xiao.github.io/ellipsofit/)**。
- 以 **Pyodide + JS 雙核心**在瀏覽器本機運算，量測資料與材料檔不會上傳到伺服器。
- 例外：「AI 讀圖」是選用功能，你自己填 API Key 並按下讀圖時，選的圖片會直接送到你選的服務商（Google Gemini、OpenAI 或 Anthropic），金鑰只暫存在該分頁的 `sessionStorage`（關掉分頁就清掉）。不用這個功能就不會送出任何資料。
- 擬合紀錄與自訂材料預設保存在本機瀏覽器，支援 JSON 匯出／匯入。

### 2. 桌面版（推薦，速度較快）
與網頁版完全相同的介面，改由本機 Python 執行計算（只用標準庫起 `127.0.0.1` 伺服器，紀錄存在 `~/.ellipsofit/records.json`）：
- **Windows 原生 Python**：雙擊 **`run_web.bat`**
- **Windows + WSL**：雙擊 **`run_web_wsl.bat`**
- **Linux / macOS / WSL 終端機**：`bash run_web.sh`（支援 `--port`、`--no-browser`、`--data-dir`、`--idle-exit`）
- 用系統瀏覽器開頁時，頁面全部關掉約 3 分鐘後本機伺服器會自動結束（`--idle-exit 0` 可關閉；`--no-browser` 時不會自動結束）。

```bash
git clone https://github.com/shu-xiao/ellipsofit.git
cd ellipsofit
pip install -r requirements.txt
python materials/download_materials.py  # 下載內建材料（已存在會自動跳過）
bash run_web.sh
```

### 3. Python API

```python
from ellipsometry.core.io import read_reflection, read_transmission
from ellipsometry.core.autofit import quick_autofit

R = read_reflection("sample_R.dat")       # 支援 WVASE .dat、寬格式、Ψ/Δ 分開檔
T = read_transmission("sample_T.dat")     # 選用；自動分辨 0–1 與 %

cfg = {
    "layers": [
        {"name": "air", "material": "air", "thickness": "infinite"},
        {
            "name": "film", "thickness": 30.0, "coherent": True, "fit_thickness": True,
            "material": {"model": "cauchy", "params": {"A": 1.5, "B": 0.01, "C": 0.0}, "fit": [], "bounds": {}},
        },
        {"name": "sub", "material": "sapphire", "thickness": 1e6, "coherent": False, "fit_thickness": False},
    ],
    "model_options": {"angle_offset": 0.0, "backside_reflections": 0.0},
    "fit": {"target": "both", "engine": "wvase", "max_iter": 50},
}

out = quick_autofit(cfg, R, T, film_index=1, material="metal")
best = out["candidates"][0]
print(best["thickness"], best["mse"], best["light"])
```

## 主要功能

- **Auto fit（`Quick` / `Full`）**
  - **Quick**：依材料類別（金屬／半導體／絕緣體）幾秒內粗掃厚度與變體，**自動套用建議模型並立即顯示曲線**；背景接續完成完整擬合、**精修 MSE 前 3 名候選（若收斂出更佳或不同厚度解會主動提醒）**，並在殘差偏高時自動測試表面粗糙層 EMA、補振盪器、背面反射與角度偏移診斷。
  - **Full**：由簡入繁逐步建模（含逐點 `n, k` 與多厚度路線比較）。
  - 進階功能可調整 Quick / Full 粗掃與精修預設迭代次數、一鍵還原預設，並在 Global / Quick / Full 預計耗時較久時即時提醒。
- **資料輸入與本機曲線圖取點**
  - 支援 WVASE 匯出 `.dat`（反射 `VASEmethod`、穿透 `RTmethod` / `pT`、`%Depol`、`nm / eV / Å / µm / cm⁻¹`）、簡易兩欄／寬格式／ΨΔ 分開檔（預設 `nm`，表頭寫 `eV` 自動換算或手動切換）。
  - **本機曲線圖取點（免 AI、`< 0.3 秒`）**：支援手機翻拍螢幕或直接 `Ctrl+V` 貼上截圖，自動找傾斜黑框拉正、去 LCD 摩爾紋、排除紅色 `Model Fit`、動態規劃追蹤暗線虛線。
- **光學模型與擬合引擎**
  - 內建常用基板與材料庫（Si、SiO₂、Al₂O₃、Sapphire、MgO、TiO₂、Au、Al 等），支援上傳自訂 `.mat` / `.csv`。
  - 色散模型：Cauchy、Sellmeier、`GenOsc`（Lorentz、Gaussian、Harmonic、Drude、Drude $\rho,\tau$、Tauc-Lorentz、Cody-Lorentz、TOLO、CPM0、Tanguy）、UV/IR Pole（WVASE $A_n\text{ eV}^2$ 慣例）、Bruggeman / Maxwell-Garnett / Linear EMA 耦合表面粗糙層（一鍵插入 50% 粗糙層），以及精確 $2\times 2$ **c 軸單軸非等向**層（`Uniaxial` / `sapphire_uniaxial`）。
  - 引擎與統計診斷：WVASE Marquardt（預設）與 `lmfit`，支援拉丁超立方（LHS）Global fit＋前 3 名精修、`±90% FOM`、`±90% 統計誤差（sandwich）`、參數相關矩陣、Profile likelihood、逐點 `n, k`＋Kramers-Kronig 物理一致性檢查、Durbin-Watson 殘差自相關診斷、厚度掃描、Hampel 異常點過濾與多樣品聯合擬合。
- **結果檢視與匯出**
  - 圖表分頁：`Ψ`、`Δ`、`T`、`ε₁, ε₂`、`n, k`、`殘差`、`⟨ε⟩ 量測`、`拖曳調振盪器`（支援 `nm / eV` 切換與 ENZ 標註）。
  - 頂部即時顯示擬合厚度、MSE、帶隙 $E_g$（半導體）與迭代次數。
  - CSV 匯出（含 UTF-8 BOM，Windows Excel 直接開啟無亂碼）：預設匯出波長＋`ε₁, ε₂` 或 `n, k`，可自選附加原始量測資料、擬合曲線、擬合參數與相關矩陣；另支援 HTML 報告（列印轉 PDF）與 WVASE `e1e2 .txt`。

## 驗證與品質保證

每次 push 與 PR 皆透過自動化 CI 跨 **Python 3.8、3.10、3.11、3.12（Linux 與 Windows）**、**Pyodide 網頁版**與 **Node.js JS/Python 一致性**驗證（460+ 項測試）：
- **WVASE 對齊驗證**：自動化回歸測試確認 `Ψ, Δ, T`、MSE、各振盪器色散、UV/IR pole 與 Marquardt 收斂皆符合 WVASE 慣例。
- **第一性原理物理不變量**：驗證透明等向與 c 軸單軸多層膜能量守恆（$R + T = 1$，誤差 $< 10^{-12}$）與互易性、被動振盪器耗散條件（$\operatorname{Im}(\varepsilon) \ge 0$、$R + T \le 1$）與零厚度極限連續性。
- **雙核心一致性**：`webapp/core.js` 與 Python 光學／讀檔核心逐點比對測試。

## 目錄結構

```text
ellipsofit/
├── webapp/               # 主要介面（GitHub Pages 網頁版 + desktop.py 桌面版）
│   ├── index.html        # 前端介面
│   ├── core.js           # JS 預覽與讀檔核心（與 Python 逐點對齊）
│   ├── digitize.js       # 本機曲線圖透視拉正與 DP 追蹤模組
│   ├── webapi.py         # Python 計算橋接 API
│   ├── worker.js         # Pyodide Web Worker
│   └── desktop.py        # 本機桌面版伺服器入口
├── ellipsometry/core/    # 核心光學與擬合模組（io, dispersion, tmm_vec, tmm_calc, fitter, autofit, advanced）
├── materials/            # 內建材料光學常數 (.csv)
├── docs/                 # 說明文件（含 AI_GUIDE.md、OSCILLATORS.md、UX_TEST_PLAN.md）
├── tests/                # 單元測試、WVASE 回歸、物理不變量、JS/Python 一致性與 Playwright UX
└── run_web.bat / .sh     # 桌面版一鍵啟動腳本
```

## CLI 與測試

```bash
# CLI 批次擬合
python -m ellipsometry.core.fitter config.example.yaml

# 執行完整單元、物理不變量與雙核心一致性測試
python -m pytest -q

# 隨選 UI 視覺與重疊檢查（手動執行，涵蓋 1920×1080 / 1440×900 / 手機 375×812）
NODE_PATH=<playwright_node_modules> SITE_DIR=tests/ux/.site node tests/ux/ui_audit.js
```

## 引用方式

若你在學術研究中使用 `ellipsofit`，請參考 [CITATION.cff](CITATION.cff) 引用：

```bibtex
@software{ellipsofit,
  author  = {shu-xiao},
  title   = {ellipsofit: Spectroscopic Ellipsometry Modeling and Fitting Tool},
  url     = {https://github.com/shu-xiao/ellipsofit},
  year    = {2026}
}
```

## License & Disclaimer

本專案採用 [GNU GPL v3.0 or later](LICENSE) 授權。第三方授權聲明列於 [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt)。

*WVASE® and CompleteEASE® are registered trademarks of J.A. Woollam Co., Inc. This project is an independent open-source tool and is not affiliated with, endorsed by, or sponsored by J.A. Woollam Co., Inc.*
