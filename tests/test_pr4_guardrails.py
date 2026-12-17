"""PR #4 高實用性防呆與 bug 修正回歸測試：
1. _global_search 在 sin_cos 模式下使用 WVASE 2N-M 分母（無 sqrt(2/3) 低估）並執行 Top-K 精修
2. global_starts(..., method='random') 使用確定性 LHS 空間均勻抽樣
3. check_active_bounds 偵測撞界並記入 FitResult.warnings
4. desktop._assert_in_upload_dir 阻擋路徑穿越與外部讀檔
5. webapp/index.html 綠燈相關門檻收緊至 0.95、顯示殘差 DW／診斷警告、專案檔含 app_version 與 hampel_applied
"""
from html.parser import HTMLParser
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np
import pytest

from ellipsometry.core.dispersion import Cauchy, Constant
from ellipsometry.core.tmm_calc import Layer, calculate
from ellipsometry.core.fitter import Fitter
from ellipsometry.core.wvase_fit import global_starts
from ellipsometry.core.io import EllipsometryData
from webapp.desktop import _assert_in_upload_dir

ROOT = Path(__file__).resolve().parent.parent


def test_global_search_sin_cos_mse_matches_wvase_and_topk():
    wl = np.linspace(400.0, 800.0, 25)
    true_layers = [
        Layer("ambient", Constant(n=1.0, k=0.0), np.inf, coherent=False),
        Layer("film", Cauchy(A=1.50, B=0.004), 120.0, coherent=True),
        Layer("sub", Constant(n=3.8, k=0.02), np.inf, coherent=False),
    ]
    sim = calculate(true_layers, wl, [65.0])
    rng = np.random.default_rng(7)
    data = EllipsometryData(
        wavelength=wl,
        angles=[65.0],
        psi=sim.psi + rng.normal(0.0, 0.05, sim.psi.shape),
        delta=sim.delta + rng.normal(0.0, 0.1, sim.delta.shape),
    )
    cfg = {
        "fit": {
            "delta_residual_mode": "sin_cos",
            "global": {"method": "random", "n_random": 6, "iterations": 5, "seed": 42, "top_k": 3},
        },
        "layers": [
            {"name": "ambient", "material": {"model": "constant", "params": {"n": 1.0, "k": 0.0}}, "thickness": "infinite", "coherent": False},
            {"name": "film", "material": {"model": "cauchy", "params": {"A": 1.45, "B": 0.004}, "fit": ["A"], "bounds": {"A": [1.3, 1.8]}},
             "thickness": 90.0, "thickness_bounds": [60.0, 180.0], "coherent": True, "fit_thickness": True},
            {"name": "sub", "material": {"model": "constant", "params": {"n": 3.8, "k": 0.02}}, "thickness": "infinite", "coherent": False},
        ],
    }
    res = Fitter(cfg, data).fit(verbose=False)
    assert res.global_results and len(res.global_results) >= 1
    best_global_mse = res.global_results[0][0]
    assert best_global_mse >= res.mse * 0.99
    assert abs(res.params["L1__thickness"] - 120.0) < 2.0


def test_global_starts_random_lhs_deterministic_and_stratified():
    s1 = global_starts([1.5, 100.0], [1.0, 50.0], [2.0, 150.0], method="random", n_random=10, seed=123)
    s2 = global_starts([1.5, 100.0], [1.0, 50.0], [2.0, 150.0], method="random", n_random=10, seed=123)
    np.testing.assert_allclose(s1, s2)
    assert s1.shape == (10, 2)
    assert np.all(s1[:, 0] >= 1.0) and np.all(s1[:, 0] <= 2.0)
    assert np.all(s1[:, 1] >= 50.0) and np.all(s1[:, 1] <= 150.0)
    bins0 = np.floor((s1[:, 0] - 1.0) * 10.0).astype(int)
    assert len(set(bins0)) == 10


def test_active_bounds_detected_in_fit_warnings():
    wl = np.linspace(400.0, 700.0, 20)
    true_layers = [
        Layer("ambient", Constant(n=1.0, k=0.0), np.inf, coherent=False),
        Layer("film", Cauchy(A=1.50, B=0.004), 120.0, coherent=True),
        Layer("sub", Constant(n=3.8, k=0.02), np.inf, coherent=False),
    ]
    sim = calculate(true_layers, wl, [65.0])
    data = EllipsometryData(wavelength=wl, angles=[65.0], psi=sim.psi.copy(), delta=sim.delta.copy())
    cfg = {
        "layers": [
            {"name": "ambient", "material": {"model": "constant", "params": {"n": 1.0, "k": 0.0}}, "thickness": "infinite", "coherent": False},
            {"name": "film", "material": {"model": "cauchy", "params": {"A": 1.50, "B": 0.004}},
             "thickness": 95.0, "thickness_bounds": [50.0, 100.0], "coherent": True, "fit_thickness": True},
            {"name": "sub", "material": {"model": "constant", "params": {"n": 3.8, "k": 0.02}}, "thickness": "infinite", "coherent": False},
        ],
    }
    res = Fitter(cfg, data).fit(verbose=False)
    assert any("upper bound" in w for w in res.warnings)


def test_desktop_assert_in_upload_dir(tmp_path):
    up = tmp_path / "uploads"
    sub = up / "u1"
    sub.mkdir(parents=True)
    ok_file = sub / "sample.dat"
    ok_file.write_text("ok", encoding="utf-8")
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")

    assert _assert_in_upload_dir(str(ok_file), str(up)) == os.path.realpath(str(ok_file))
    with pytest.raises(PermissionError):
        _assert_in_upload_dir(str(outside), str(up))
    with pytest.raises(PermissionError):
        _assert_in_upload_dir(str(sub / ".." / ".." / "secret.txt"), str(up))
    with pytest.raises(PermissionError):
        _assert_in_upload_dir(str(up), str(up))


def test_index_html_tightened_light_and_project_provenance(tmp_path):
    html = (ROOT / "webapp" / "index.html").read_text(encoding="utf-8")
    assert "app_version:" in html
    assert "hampel_applied:" in html
    assert "r.resid_dw" in html
    assert "r.warnings" in html

    class _ScriptExtractor(HTMLParser):
        def __init__(self):
            super().__init__()
            self._in = False
            self.scripts = []
        def handle_starttag(self, tag, attrs):
            if tag.lower() == "script" and not any(k.lower() == "src" for k, _ in attrs):
                self._in = True
                self.scripts.append([])
        def handle_endtag(self, tag):
            if tag.lower() == "script" and self._in:
                self._in = False
        def handle_data(self, data):
            if self._in:
                self.scripts[-1].append(data)

    parser = _ScriptExtractor()
    parser.feed(html)
    js_all = "\n".join("".join(parts) for parts in parser.scripts)
    start = js_all.index("function computeCandLight")
    end = js_all.index("function candStatusTag")
    snippet = "const candEffMse = (c) => (c && c.fullMse != null ? +c.fullMse : +c.mse);\n" + js_all[start:end]
    runner = tmp_path / "check_light.js"
    runner.write_text(
        snippet + """
const assert = require('assert');
assert.strictEqual(computeCandLight({mse: 1.5, max_corr: 0.90}, 1.2), 'green');
assert.strictEqual(computeCandLight({mse: 1.5, max_corr: 0.96}, 1.2), 'yellow');
assert.strictEqual(computeCandLight({mse: 1.5, max_corr: 0.96, light: 'green'}, 1.2), 'yellow');
console.log('LIGHT_OK');
""",
        encoding="utf-8",
    )
    if shutil.which("node") is None:
        pytest.skip("node not installed")
    proc = subprocess.run(["node", str(runner)], capture_output=True, text=True, encoding='utf-8', check=True)
    assert "LIGHT_OK" in proc.stdout
