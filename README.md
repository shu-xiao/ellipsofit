<p align="center">
  <b>English</b> | <a href="README.zh-TW.md">繁體中文</a>
</p>

# ellipsofit

[![Tests](https://github.com/shu-xiao/ellipsofit/actions/workflows/test.yml/badge.svg)](https://github.com/shu-xiao/ellipsofit/actions/workflows/test.yml)
[![Live Web App](https://img.shields.io/badge/Try%20Live-Browser%20App-0ea5e9)](https://shu-xiao.github.io/ellipsofit/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

Spectroscopic ellipsometry (`Ψ, Δ, T`) optical modeling and fitting tool aligned with WVASE conventions — available as a **zero-install browser app (Pyodide + JS)**, **local desktop server**, **Python API**, and **CLI**.

> **For AI assistants / coding agents**: Start with [docs/AI_GUIDE.md](docs/AI_GUIDE.md) for architecture, API entry points, WVASE conventions, and common workflows.

<!-- Uncomment after adding a screenshot or GIF at docs/assets/hero_demo.png
![ellipsofit Web UI fitting Psi, Delta, and optical constants](docs/assets/hero_demo.png)
-->

## Why ellipsofit?

| Capability | Commercial (WVASE / CompleteEASE) | Code-only Python libraries | **ellipsofit** |
| :--- | :--- | :--- | :--- |
| Cost & platform | Paid license, Windows-only | Free, cross-platform | **Free (GPLv3), Browser / Win / macOS / Linux** |
| Interactive GUI | Yes | No | **Yes (zero-install web + local desktop)** |
| WVASE conventions & Marquardt | Native | Varies | **Aligned (UV/IR poles, FOM, GenOsc, EMA)** |
| Offline plot digitizer | No | No | **Built-in (< 0.3 s, perspective & moiré removal)** |
| Scriptable Python API & CLI | Limited | Yes | **Yes** |

## Quick Start

### 1. Browser App (Zero Install)
Open **[https://shu-xiao.github.io/ellipsofit/](https://shu-xiao.github.io/ellipsofit/)**.
- Runs locally in your browser via a **Pyodide + JS dual core**; measurement data and material files are never uploaded to any server.
- Exception: the optional **AI Image Reader** sends the selected image directly to your chosen provider (Google Gemini, OpenAI, or Anthropic) only when you enter an API key and trigger it. The key is kept in `sessionStorage` for the current browser tab only and cleared when the tab closes.
- Fitting history and custom materials are saved locally in the browser with JSON export/import.

### 2. Local Desktop App (Recommended, Faster)
Uses the exact same web interface backed by local Python (stdlib `127.0.0.1` server; records stored in `~/.ellipsofit/records.json`):
- **Windows (native Python)**: double-click **`run_web.bat`**
- **Windows + WSL**: double-click **`run_web_wsl.bat`**
- **Linux / macOS / WSL terminal**: `bash run_web.sh` (supports `--port`, `--no-browser`, `--data-dir`, `--idle-exit`)
- When launched with the system browser, the local server automatically exits ~3 minutes after all browser tabs are closed (`--idle-exit 0` disables auto-exit; disabled automatically under `--no-browser`).

```bash
git clone https://github.com/shu-xiao/ellipsofit.git
cd ellipsofit
pip install -r requirements.txt
python materials/download_materials.py  # Downloads built-in materials (skips existing files)
bash run_web.sh
```

### 3. Python API

```python
from ellipsometry.core.io import read_reflection, read_transmission
from ellipsometry.core.autofit import quick_autofit

R = read_reflection("sample_R.dat")       # WVASE .dat, wide format, or split Psi/Delta
T = read_transmission("sample_T.dat")     # Optional; auto-detects 0–1 vs %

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

## Key Features

- **Auto Fit (`Quick` / `Full`)**
  - **Quick**: Performs a rapid thickness and model-variant coarse scan tailored to material class (`metal` / `semiconductor` / `insulator`), immediately applies the top recommendation, and refines the **top-3 MSE candidates** in the background (alerting you if a better or alternative thickness solution is found). Automatically tests EMA surface roughness, additional oscillators, backside reflections, and angle-offset diagnostics when residuals remain high.
  - **Full**: Staged modeling from simple to complex, including point-by-point `n, k` and multi-thickness branch comparison.
  - Configurable coarse/refine iteration budgets with one-click reset and runtime warnings for expensive scans.
- **Data Input & Offline Plot Digitizer**
  - Native WVASE `.dat` support (reflection `VASEmethod`, transmission `RTmethod` / `pT`, `%Depol`, units `nm / eV / Å / µm / cm⁻¹`), simple two-column, wide-format, and split `Ψ` / `Δ` files.
  - **Offline plot digitizer (no AI required, `< 0.3 s`)**: Supports phone photos of instrument screens or `Ctrl+V` screenshots — automatically rectifies tilted plot frames, suppresses LCD moiré patterns, decides per curve whether to follow the red `Model Fit` line (when it coincides with the data) or only the measured data, and traces via dynamic programming.
- **Optical Models & Fitting Engine**
  - Built-in substrate and material library (Si, SiO₂, Al₂O₃, Sapphire, MgO, TiO₂, Au, Al, etc.) plus custom `.mat` / `.csv` upload.
  - Dispersion models: Cauchy, Sellmeier, `GenOsc` (Lorentz, Gaussian, Harmonic, Drude, Drude $\rho,\tau$, Tauc-Lorentz, Cody-Lorentz, TOLO, CPM0, Tanguy), UV/IR poles (WVASE $A_n\text{ eV}^2$ convention), Bruggeman / Maxwell-Garnett / Linear EMA roughness layers (one-click 50% roughness insertion), and exact $2\times 2$ **c-axis uniaxial** anisotropy (`Uniaxial` / `sapphire_uniaxial`).
  - Engines & uncertainty analysis: WVASE Marquardt (default) and `lmfit`, Latin Hypercube global search + top-3 refinement, `±90%` FOM and sandwich statistical errors, parameter correlation matrix, profile likelihood, point-by-point `n, k` with Kramers-Kronig consistency check, Durbin-Watson residual autocorrelation diagnostics, thickness scan, Hampel outlier filtering, and multi-sample joint fitting.
- **Visualization & Export**
  - Interactive plots for `Ψ`, `Δ`, `T`, `ε₁, ε₂`, `n, k`, residuals, pseudodielectric `⟨ε⟩`, and interactive oscillator dragging (`nm / eV` toggle and ENZ markers).
  - Live header readout of fitted thickness, MSE, semiconductor bandgap $E_g$, and iteration count.
  - UTF-8 BOM CSV export (opens cleanly in Windows Excel) with optional raw data, fitted curves, parameters, and correlation matrix; also exports standalone HTML reports (print-to-PDF) and WVASE `e1e2 .txt`.

## Validation & Quality Assurance

Every push and pull request is verified by automated CI across **Python 3.8, 3.10, 3.11, 3.12 (Linux & Windows)**, **Pyodide web builds**, and **Node.js JS/Python parity** (`460+` tests):
- **WVASE Parity**: Automated regression tests verify `Ψ, Δ, T`, MSE, oscillator dispersion, UV/IR poles, and Marquardt convergence against WVASE reference conventions.
- **First-Principles Physics Invariants**: Verified energy conservation ($R + T = 1$ to $< 10^{-12}$) and reciprocity for transparent isotropic and c-axis uniaxial stacks, passivity ($\operatorname{Im}(\varepsilon) \ge 0$, $R + T \le 1$) for absorbing oscillators, and exact zero-thickness continuity.
- **Dual-Core Consistency**: `webapp/core.js` is tested point-by-point against the Python optical and I/O core.

## Repository Structure

```text
ellipsofit/
├── webapp/               # Web app (GitHub Pages / Pyodide) & desktop.py local server
│   ├── index.html        # Frontend UI
│   ├── core.js           # JS preview & parser core (aligned with Python)
│   ├── digitize.js       # Offline perspective rectification & DP curve digitizer
│   ├── webapi.py         # Python JSON bridge API
│   ├── worker.js         # Pyodide Web Worker
│   └── desktop.py        # Local desktop HTTP server
├── ellipsometry/core/    # Optical physics & fitting engine (io, dispersion, tmm_vec, tmm_calc, fitter, autofit, advanced)
├── materials/            # Built-in optical constant tables (.csv)
├── docs/                 # Documentation (AI_GUIDE.md, OSCILLATORS.md, UX_TEST_PLAN.md)
├── tests/                # Unit tests, WVASE regression, physics invariants, JS/Python parity & Playwright UX
└── run_web.bat / .sh     # One-click desktop launchers
```

## CLI & Testing

```bash
# Batch fitting via CLI
python -m ellipsometry.core.fitter config.example.yaml

# Run full unit, physics-invariant, and Python/JS parity test suite
python -m pytest -q

# On-demand UI layout & overlap audit (1920×1080 / 1440×900 / mobile 375×812)
NODE_PATH=<playwright_node_modules> SITE_DIR=tests/ux/.site node tests/ux/ui_audit.js
```

## Citation

If you use `ellipsofit` in your research, please cite it using [CITATION.cff](CITATION.cff):

```bibtex
@software{ellipsofit,
  author  = {shu-xiao},
  title   = {ellipsofit: Spectroscopic Ellipsometry Modeling and Fitting Tool},
  url     = {https://github.com/shu-xiao/ellipsofit},
  year    = {2026}
}
```

## License & Disclaimer

Licensed under [GNU GPL v3.0 or later](LICENSE). Third-party notices are listed in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt).

*WVASE® and CompleteEASE® are registered trademarks of J.A. Woollam Co., Inc. This project is an independent open-source tool and is not affiliated with, endorsed by, or sponsored by J.A. Woollam Co., Inc.*
