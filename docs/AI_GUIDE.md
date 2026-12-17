# ellipsofit — AI / Agent 快速使用說明

本文件供 AI 助手或自動化腳本快速了解如何使用與操作 `ellipsofit`。

## 1. 最快上手方式

### Python API（分析資料、批次擬合）
```python
from ellipsometry.core.io import read_reflection, read_transmission
from ellipsometry.core.autofit import quick_autofit, staged_autofit
from ellipsometry.core.fitter import Fitter

# 1) 讀檔（自動支援 WVASE .dat、寬格式、分開檔；簡易檔表頭有 eV 會自動轉 nm，無標頭預設 nm）
R = read_reflection("sample_R.dat")                     # 可指定 x_unit='nm' | 'eV'
T = read_transmission("sample_T.dat")                   # 可選；unit='auto' 自動分辨 0-1 與 %

# 2) 建立基本模型設定
cfg = {
    "layers": [
        {"name": "air", "material": "air", "thickness": "infinite"},
        {"name": "film", "thickness": 30.0, "coherent": True, "fit_thickness": True,
         "material": {"model": "cauchy", "params": {"A": 1.5, "B": 0.01, "C": 0.0}, "fit": [], "bounds": {}}},
        # 藍寶石基板用 "sapphire"（Malitson o 光）；"Al2O3" 是非晶薄膜氧化鋁（n≈1.69），不是藍寶石
        {"name": "sub", "material": "sapphire", "thickness": 1e6, "coherent": False, "fit_thickness": False},
    ],
    "model_options": {"angle_offset": 0.0, "backside_reflections": 0.0},
    "fit": {"target": "both", "engine": "wvase", "max_iter": 50,
            "weighting": {"sigma_psi": 0.05, "sigma_delta": 0.1, "sigma_T": 0.005}},
}

# 3) Quick Auto fit（material: 'metal' | 'semiconductor' | 'insulator'）
out = quick_autofit(cfg, R, T, film_index=1, material="metal", thickness_guess=None)
best = out["candidates"][0]
print(best["thickness"], best["mse"], best["light"], best["reasons"])
```

### CLI 批次執行
```bash
python -m ellipsometry.core.fitter config.yaml
```
設定檔格式參考根目錄的 `config.example.yaml`。

### 網頁／桌面版橋接 API（`webapp/webapi.py`）
前端所有操作都對應到 `webapp/webapi.py` 的純字串 JSON 函式：
- `materials()` / `register_material(name, path)`（上傳的材料名稱不可和內建材料相同，否則丟 `ValueError`）
- `load_reflection(path, x_unit='auto')` / `load_reflection_split(files_json, opts_json)` / `load_transmission(path, unit='auto', x_unit='auto')` / `clear_transmission()`
- `simulate(cfg_json)` / `fit(cfg_json, progress=None)` / `material_nk(spec_json, wl_json)` / `material_eps(spec_json, e_json)`
- `quick(cfg_json, opts_json, progress=None)` / `quick_extra(cfg_json, opts_json, progress=None)` / `staged(cfg_json, opts_json, progress=None)`
- 多樣品：`load_sample(name, path, kind='R')` / `remove_sample(name)` / `multi_fit(cfg_json, progress=None)`；產生模擬資料：`generate(cfg_json, opts_json)`
- 進階分析都經 `advanced(kind, cfg_json, opts_json, progress=None)`，`kind` 為 `profile`（profile likelihood）、`pbp_kk`（逐點 n,k + KK 檢查）、`thk_scan`（厚度掃描）、`hampel` / `hampel_undo`（離群點過濾與復原）
- ε₁/ε₂ 匯出在網頁端（JS）做，沒有對應的 webapi 函式

---

## 2. 關鍵物理與資料慣例（修改程式或解讀數值必看）

1. **Δ 慣例**：WVASE 匯出檔為 $\Delta_{\text{WVASE}} = 180^\circ - \Delta_{\text{tmm}}$。`io.py` 讀檔時會自動轉為內部 `tmm` 慣例（`[-180, 180]`），顯示與匯出時再轉回 WVASE 慣例。所有反射檔（WVASE 原始檔、長／寬格式、Ψ/Δ 分開檔預設）都當成 WVASE 慣例讀；只有 Ψ/Δ 分開檔可以用 `wvase_delta=False` 指定檔案已是內部慣例。
2. **Pole 強度**：統一採用 WVASE 定義 $A_n\ (\text{eV}^2)$，$\varepsilon_1 = A / (E_n^2 - E^2)$；IR pole 固定在 `0 eV`（$-A / E^2$）。
3. **波長與能量換算**：全專案統一使用 `ellipsometry.core.units.HC_eVnm = 1239.841984`（`webapp/core.js` 的 `EFCore.HC` 同值）。
4. **穿透率 `T`**：
   - 內部一律為 `0–1` 分數。WVASE `pT/sT/uT` 檔依手冊 Vol4 p.13 **一律是 0–1 分數，絕不自動除以 100**（只有使用者明確選 % 才除）。只有簡易兩欄檔才看標頭 `%`/`%T` 或最大值 `> 1.5` 判斷為 %，網頁會顯示判斷結果並可切換 0–1 / %。
   - WVASE `pT <nm> <AOI> <T> <σ>`：讀入射角（`TransmissionData.angle`）與偏振（`polarization`：p/s/u），`calculate(T_aoi_deg=, T_pol=)` 在該角度、該偏振計算 T；一個檔只能有單一入射角與單一偏振，混合會丟錯。
   - 若僅有反射資料，基板預設 `thickness: 'infinite'`；有穿透 `T` 時基板以非相干有限厚度（預設 `1 mm = 1e6 nm`）計算穿透。
5. **雙核心一致性**：`webapp/core.js` 與 `ellipsometry/core/` 共用相同的色散、TMM 與讀檔邏輯，改動其一時務必同步另一邊並跑 `pytest tests/test_js_core.py`。

---

## 3. 常用指令

```bash
# 核心與雙核心測試
pytest -q

# 打包獨立網頁版
python webapp/build_bundle.py --site-packages <sp_dir>
python webapp/make_standalone.py webapp/dist/index.html <site_dir>/index.html

# 隨選 UI 視覺與重疊檢查（手機 375×812 + 桌機 1920×1080 / 1440×900，不放 CI）
NODE_PATH=<playwright_node_modules> SITE_DIR=<site_dir> node tests/ux/ui_audit.js
```
