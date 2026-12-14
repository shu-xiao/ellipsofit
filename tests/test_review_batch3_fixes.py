"""Regression tests for Code Review Batch 3 (GUI fixes & core/WebApp performance optimizations)."""
import os
import py_compile
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from ellipsometry.core import oscillators as O
from ellipsometry.core.dispersion import Constant, DispersionModel
from ellipsometry.core.tmm_calc import Layer, calculate

ROOT = Path(__file__).resolve().parents[1]


def test_kk_kernel_cache_hits_and_matches():
    """kk_eps1_uniform 快取 kernel FFT 後結果一致且實際命中快取"""
    O._KK_KERNEL_CACHE.clear()
    H = 0.01
    E = np.arange(1001) * H
    e2 = (2.0 * 3.0 * 0.5 * E) / ((3.0 ** 2 - E ** 2) ** 2 + (0.5 * E) ** 2)
    r1 = O.kk_eps1_uniform(e2, H)
    assert len(O._KK_KERNEL_CACHE) == 1
    r2 = O.kk_eps1_uniform(e2, H)
    assert len(O._KK_KERNEL_CACHE) == 1
    np.testing.assert_allclose(r1, r2, rtol=0, atol=0)


class _CountingDispersion(DispersionModel):
    def __init__(self, n_val=2.0 + 0.1j):
        self.n_val = n_val
        self.calls = 0

    def epsilon(self, wavelength_nm):
        self.calls += 1
        return np.full(np.shape(wavelength_nm), self.n_val ** 2, dtype=complex)


def test_nonideal_reuses_nk_table_across_thickness_and_angle():
    """_calculate_nonideal 對同一波長位移只算一次 nk_table（不再乘以 t_axis × a_axis）"""
    film_mat = _CountingDispersion(2.1 + 0.05j)
    layers = [
        Layer('air', Constant(1.0, 0.0), np.inf),
        Layer('film', film_mat, 100.0, coherent=True),
        Layer('sub', Constant(1.5, 0.0), 1e6, coherent=False),
    ]
    wl = np.linspace(400.0, 800.0, 21)
    res = calculate(
        layers, wl, [65.0, 75.0],
        compute_transmission=True,
        nonideal={
            'thickness_nonuniformity': 5.0,
            'bandwidth': 0.0,
            'angle_spread': 1.0,
            'n_points': 5,
            'profile': 'gaussian',
        },
    )
    # bandwidth=0 只有 1 個 shift，即使 t_axis(5) × a_axis(5) = 25 次向量計算，材料只應被呼叫 1 次
    assert film_mat.calls == 1, f"Expected 1 material eval, got {film_mat.calls}"
    assert np.all(np.isfinite(res.psi))
    assert np.all(np.isfinite(res.delta))
    assert res.T is not None and np.all(np.isfinite(res.T))


def test_gui_app_compiles_and_has_batch3_fixes():
    """gui/app.py 語法正確且包含上傳簽章、YAML 防重載迴圈、active 檢查與完整預覽參數"""
    app_path = ROOT / "gui" / "app.py"
    py_compile.compile(str(app_path), doraise=True)
    src = app_path.read_text(encoding="utf-8")
    assert "_last_R_sig" in src and "_last_T_sig" in src
    assert "_last_sess_sig" in src
    assert "if osc.get('active', True) and osc.get('fit', True):" in src
    assert "add_script_run_ctx" not in src
    # _render_live_preview 應使用 OSC_PARAMS 並保留 style
    idx_preview = src.index("def _render_live_preview():")
    preview_src = src[idx_preview:idx_preview + 2800]
    assert "OSC_PARAMS[o['type']]" in preview_src
    assert "'style': o['style']" in preview_src


def test_webapp_eps_drag_uses_raf():
    """webapp/index.html 振盪器拖曳改用 requestAnimationFrame 節流並快取 rect/scale"""
    html = (ROOT / "webapp" / "index.html").read_text(encoding="utf-8")
    assert "let epsDragRaf = 0;" in html
    assert "requestAnimationFrame(() => { epsDragRaf = 0; if (eps.drag) refreshEps(); })" in html
    assert "cancelAnimationFrame(epsDragRaf)" in html
