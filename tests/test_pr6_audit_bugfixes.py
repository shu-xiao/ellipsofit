"""PR #6 實質缺陷修正回歸測試：
1. MultiFitter 啟用 global fit 不再因呼叫 _forward 而崩潰
2. 單軸層開啟非理想效應（angle_spread / bandwidth）保留 ne_table，不再靜默退化為等向
3. wvase_statistics 直接對 J 做 SVD，在高條件數 κ(J)=1e8 時仍準確求解 (J^T J)^-1
4. core.js 對 uniaxial / polynomial_nk 明確拋 Unsupported、遮罩 NaN / sigma<=0、展開 [*]
5. ellipsofit_launcher.c 移除無邊界 wsprintfW，且 CITATION.cff / THIRD_PARTY_NOTICES.txt 對齊 GPL-3.0-or-later
"""
import json
import shutil
import subprocess
from pathlib import Path
import numpy as np
import pytest

from ellipsometry.core.dispersion import Cauchy, Constant, MaterialLibrary
from ellipsometry.core.tmm_calc import Layer, calculate
from ellipsometry.core.multifit import MultiFitter
from ellipsometry.core.wvase_fit import wvase_statistics
from ellipsometry.core.io import EllipsometryData

ROOT = Path(__file__).resolve().parent.parent


def test_multifitter_global_fit_succeeds():
    wl = np.linspace(450.0, 800.0, 20)
    sub = Constant(n=3.8, k=0.02)
    samples = []
    for name, thk, init_thk in [("s1", 80.0, 95.0), ("s2", 140.0, 125.0)]:
        layers = [
            Layer("air", Constant(1.0, 0.0), np.inf, coherent=False),
            Layer("film", Cauchy(A=1.55, B=0.005), thk, coherent=True),
            Layer("sub", sub, np.inf, coherent=False),
        ]
        sim = calculate(layers, wl, [65.0], compute_transmission=False)
        cfg = {
            "layers": [
                {"name": "air", "material": "air", "thickness": "infinite", "coherent": False},
                {"name": "film", "material": {"model": "cauchy", "params": {"A": 1.48, "B": 0.005}, "fit": ["A"], "bounds": {"A": [1.3, 1.8]}},
                 "thickness": init_thk, "thickness_bounds": [40.0, 200.0], "coherent": True, "fit_thickness": True},
                {"name": "sub", "material": {"model": "constant", "params": {"n": 3.8, "k": 0.02}}, "thickness": "infinite", "coherent": False},
            ],
        }
        samples.append({
            "name": name,
            "config": cfg,
            "data": EllipsometryData(wavelength=wl, angles=[65.0], psi=sim.psi.copy(), delta=sim.delta.copy()),
        })

    fit_cfg = {"global": {"method": "random", "n_random": 4, "iterations": 4, "seed": 7, "top_k": 2}}
    res = MultiFitter(samples, couplings=[{"param": "S1__L1__A", "to": "S0__L1__A"}], fit_cfg=fit_cfg).fit(verbose=False)
    assert res.success
    assert res.global_results and len(res.global_results) >= 1
    assert abs(res.params["S0__L1__A"] - 1.55) < 0.02


def test_uniaxial_nonideal_preserves_anisotropy():
    wl = np.linspace(400.0, 1000.0, 25)
    L_uni = [
        Layer("air", Constant(1.0, 0.0), np.inf, coherent=False),
        Layer("sub", MaterialLibrary.get("sapphire_uniaxial"), np.inf, coherent=False),
    ]
    L_iso = [
        Layer("air", Constant(1.0, 0.0), np.inf, coherent=False),
        Layer("sub", MaterialLibrary.get("Sapphire_o_Sellmeier"), np.inf, coherent=False),
    ]
    r_uni_ideal = calculate(L_uni, wl, [70.0], compute_transmission=False)
    r_iso_ideal = calculate(L_iso, wl, [70.0], compute_transmission=False)
    diff_ideal = float(np.max(np.abs(r_uni_ideal.psi - r_iso_ideal.psi)))
    assert diff_ideal > 0.05

    r_uni_ni = calculate(L_uni, wl, [70.0], compute_transmission=False, nonideal={"angle_spread": 0.01})
    r_iso_ni = calculate(L_iso, wl, [70.0], compute_transmission=False, nonideal={"angle_spread": 0.01})
    diff_ni = float(np.max(np.abs(r_uni_ni.psi - r_iso_ni.psi)))
    # 開啟極小角度展寬後，單軸與等向差異應幾乎不變（不會靜默歸零）
    assert abs(diff_ni - diff_ideal) < 1e-3


def test_wvase_statistics_direct_svd_high_condition_number():
    # 建構條件數 κ(J) = 1e8 的正交矩陣（J^T J 條件數將達 1e16，直接求逆會失效）
    rng = np.random.default_rng(123)
    Q, _ = np.linalg.qr(rng.normal(size=(50, 3)))
    s = np.array([1.0, 1e-4, 1e-8])
    J = Q * s[None, :]
    st = wvase_statistics(None, np.ones(3), np.zeros(3), np.full(3, 10.0), mse=1.0, J=J)
    assert st["singular"] is False
    expected_stderr = 1.0 / s
    np.testing.assert_allclose(st["stderr"], expected_stderr, rtol=1e-6)


def test_core_js_uniaxial_unsupported_nan_mask_and_wildcard(tmp_path):
    if shutil.which("node") is None:
        pytest.skip("node not installed")
    core_js = (ROOT / "webapp" / "core.js").as_posix()
    runner = tmp_path / "test_core_pr6.js"
    runner.write_text(
        f"""
const fs = require('fs');
const assert = require('assert');
global.self = global;
eval(fs.readFileSync({json.dumps(core_js)}, 'utf8'));
const C = self.EFCore;

// 1. uniaxial & polynomial_nk 必須明確拋 Unsupported
assert.throws(() => C.materialEps('sapphire_uniaxial', [2.0]), /不支援/);
assert.throws(() => C.materialEps({{model: 'uniaxial', params: {{ordinary: 'air', extraordinary: 'air'}}}}, [2.0]), /不支援/);
assert.throws(() => C.materialEps({{model: 'polynomial_nk', params: {{}}}}, [2.0]), /不支援/);

// 2. simulate() 遇到 NaN 與 sigma<=0 不得產生 NaN / Infinity
const R = {{
  wavelength: [500, 600, 700],
  angles: [65],
  psi: [[20], [NaN], [25]],
  delta: [[100], [110], [null]],
  sigma_psi: [[0], [1], [-2]],
  sigma_delta: [[1], [0], [1]],
}};
const job = {{
  model: {{
    layers: [
      {{name: 'air', material: 'air', thickness: 'infinite', coherent: false}},
      {{name: 'film', material: {{model: 'gen_osc', oscillators: [{{type: 'lorentz', amp: 2, en: 3, br: 0.5}}, {{type: 'lorentz', amp: 1, en: 4, br: 0.6}}], fit: ['oscillators[*].amp']}}, thickness: 100, coherent: true, fit_thickness: true}},
      {{name: 'sub', material: {{model: 'cauchy', params: {{A: 3.8, B: 0}}}}, thickness: 'infinite', coherent: false}},
    ],
  }},
}};
const out = C.simulate(job, R, null);
assert.ok(out.mse !== null && isFinite(out.mse));
// [*] 應展開為 2 個振盪器參數 + 1 個厚度 = 3
assert.strictEqual(out.vary.length, 3);
console.log('CORE_PR6_OK');
""",
        encoding="utf-8",
    )
    proc = subprocess.run(["node", str(runner)], capture_output=True, text=True, encoding='utf-8', check=True)
    assert "CORE_PR6_OK" in proc.stdout


def test_launcher_no_wsprintfw_and_spdx_unified():
    c_src = (ROOT / "ellipsofit_launcher.c").read_text(encoding="utf-8")
    assert "wsprintfW" not in c_src
    assert "_snwprintf" in c_src
    cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert "license: GPL-3.0-or-later" in cff
    notices = (ROOT / "THIRD_PARTY_NOTICES.txt").read_text(encoding="utf-8")
    assert "GPL-3.0-or-later" in notices
