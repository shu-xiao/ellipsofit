"""Regression tests for peer-review Tier 2 fixes:
- sapphire alias resolves to single-crystal Sapphire_o_Sellmeier (n ≈ 1.768 @ 589.3 nm)
- param_display & core.js propagate stat90 using full sandwich correlation matrix
- cody_lorentz_eps2 avoids 1/E low-energy divergence and dynamic E_max aligns Python & JS
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ellipsometry.core.dispersion import MaterialLibrary
from ellipsometry.core.oscillators import cody_lorentz_eps, cody_lorentz_eps2
from ellipsometry.core.param_display import param_rows

ROOT = Path(__file__).resolve().parent.parent


def test_sapphire_alias_resolves_to_single_crystal_sellmeier():
    """sapphire 別名應指向單晶 Sapphire_o_Sellmeier（589.3 nm 處 n ≈ 1.768）。"""
    sap = MaterialLibrary.get("sapphire")
    ref = MaterialLibrary.get("Sapphire_o_Sellmeier")
    wl = np.array([589.3])
    nk_sap = np.sqrt(sap.epsilon(wl))
    nk_ref = np.sqrt(ref.epsilon(wl))
    np.testing.assert_allclose(nk_sap, nk_ref, rtol=1e-12)
    assert 1.76 < nk_sap[0].real < 1.775


def test_cody_lorentz_low_energy_no_divergence_and_dynamic_emax():
    """Cody-Lorentz 在 E < E_cut 時應單調衰減至 0，不再因 1/E 反彈發散。"""
    E_low = np.array([0.004, 0.05, 0.1, 0.3])
    e2 = cody_lorentz_eps2(E_low, 50.0, 4.0, 1.5, 1.5, 1.0, 0.2, 0.3)
    assert np.all(np.isfinite(e2))
    assert np.all(e2 >= 0.0)
    assert e2[0] < e2[1] < e2[2] < e2[3]

    # 高 E0=6.0 eV 時動態 E_max (> 60 eV) 結果平滑有限
    E_vis = np.linspace(1.5, 5.0, 30)
    eps = cody_lorentz_eps(E_vis, 50.0, 6.0, 1.5, 2.0, 1.0, 0.2, 0.1)
    assert np.all(np.isfinite(eps.real)) and np.all(np.isfinite(eps.imag))


def test_param_display_uses_sandwich_correlation_for_stat90():
    """報告模式傳遞 stat90 時若提供 corr_by_error，應使用 sandwich 相關矩陣而非 FOM 相關矩陣。"""
    layers = [
        {"name": "air", "material": "air"},
        {
            "name": "film",
            "thickness": 50.0,
            "material": {
                "model": "gen_osc",
                "layer": {"e1_offset": 1.0},
                "oscillators": [{"type": "drude", "style": 1, "amp": 25.0, "br": 0.2}],
                "fit": ["oscillators[0].amp", "oscillators[0].br"],
            },
        },
        {"name": "sub", "material": "Si"},
    ]
    vary = ["L1__oscillators_0__amp", "L1__oscillators_0__br"]
    params = {"L1__oscillators_0__amp": 25.0, "L1__oscillators_0__br": 0.2}
    errs = {
        "fom90": {"L1__oscillators_0__amp": 1.0, "L1__oscillators_0__br": 0.02},
        "stat": {"L1__oscillators_0__amp": 1.0, "L1__oscillators_0__br": 0.02},
    }
    corr_fom = [[1.0, 0.9], [0.9, 1.0]]
    corr_stat = [[1.0, -0.9], [-0.9, 1.0]]

    rows = param_rows(
        layers, params, vary, errors=errs,
        correlation=corr_fom, corr_names=vary, mode="report",
        corr_by_error={"stat": corr_stat},
    )
    rho_row = next(r for r in rows if "ρ" in r["label"])
    # ρ ∝ Γ / ωp²：正相關時誤差相消較小，負相關時誤差相加較大
    assert rho_row["err"]["stat"] > rho_row["err"]["fom90"] * 1.5


def test_cody_lorentz_low_energy_python_js_parity():
    """Python 與 webapp/core.js 在低能端 Cody-Lorentz 結果逐點一致。"""
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    E = [0.004, 0.05, 0.1, 0.3, 1.5, 2.5, 4.0]
    py_eps = cody_lorentz_eps(np.array(E), 50.0, 6.0, 1.5, 1.5, 1.0, 0.2, 0.3)
    js_code = f"""
const fs = require('fs');
const vm = require('vm');
const ctx = {{self: {{}}, console}};
vm.createContext(ctx);
vm.runInContext(fs.readFileSync({json.dumps(str(ROOT / 'webapp' / 'core.js'))}, 'utf8'), ctx);
const EFCore = ctx.self.EFCore;
const wl = {json.dumps(E)}.map(e => EFCore.HC / e);
const spec = {{model: 'gen_osc', layer: {{e1_offset: 0}}, oscillators: [{{type: 'cody_lorentz', amp: 50, en: 6, br: 1.5, Eg: 1.5, Ep: 1.0, Et: 0.2, Eu: 0.3}}]}};
const out = EFCore.epsilonOf(spec, wl);
console.log(JSON.stringify(out));
"""
    proc = subprocess.run([node, "-e", js_code], capture_output=True, text=True, encoding='utf-8', check=True)
    js_eps = json.loads(proc.stdout)
    js_re = np.array([c["re"] for c in js_eps])
    js_im = np.array([c["im"] for c in js_eps])
    np.testing.assert_allclose(js_re, py_eps.real, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(js_im, py_eps.imag, atol=1e-6, rtol=1e-6)
