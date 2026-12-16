"""逐點 n,k 的快速路徑要用上單軸基板的 n_e（c 切藍寶石）。

以前快速路徑只用 n_o 算 p 偏振，c 切藍寶石上的金屬薄膜 Ψ 約差 0.08°，
逐點 n,k 偏離真值好幾成（review P1-2）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ellipsometry.core import autofit as af  # noqa: E402
from ellipsometry.core.dispersion import create_dispersion  # noqa: E402
from ellipsometry.core.generate import generate_data  # noqa: E402

AIR = {'name': 'air', 'material': 'air', 'thickness': 'infinite'}


def _cfg(sub_thk, coherent, backside):
    rep = {'e1': 2.0, 'oscs': [{'type': 'drude', 'amp': 30.0, 'br': 1.2},
                               {'type': 'lorentz', 'amp': 3.0, 'en': 3.0, 'br': 2.0}], 'pole': None}
    return {
        'layers': [
            AIR,
            {'name': 'film', 'material': af.quick_spec(rep, fit=False), 'thickness': 20.0, 'coherent': True},
            {'name': 'sub', 'material': 'sapphire_uniaxial', 'thickness': sub_thk, 'coherent': coherent},
        ],
        'model_options': {'backside_reflections': backside},
        'fit': {'target': 'both'},
    }


@pytest.mark.parametrize('sub_thk,coherent,backside', [
    (5e5, False, np.inf),      # 0.5 mm 非相干基板、背面反射全收（review 的重現條件）
    (5e5, False, 0.0),         # 非相干、無背面反射
    ('infinite', False, 0.0),  # 半無限基板
])
def test_point_by_point_uses_ne_of_uniaxial_substrate(sub_thk, coherent, backside):
    cfg = _cfg(sub_thk, coherent, backside)
    wl = np.array([400.0, 600.0, 1000.0, 1500.0])
    d, _ = generate_data(cfg, wl, [60.0, 70.0], include_T=False, seed=0)
    nk_true = create_dispersion(cfg['layers'][1]['material']).n_complex(wl)

    n, k, ok = af.point_by_point(cfg, 1, d, None, 20.0, lambda w: (2.0, 2.0))
    assert ok.all()
    # 無雜訊資料，正確模型應回到真值；以前只用 n_o 時誤差 0.003（無背面）到 0.1（背面全收）
    np.testing.assert_allclose(n, nk_true.real, atol=1e-6)
    np.testing.assert_allclose(k, nk_true.imag, atol=1e-6)

    # 與通用後備路徑（Fitter + tmm_calc，本來就處理 n_e）一致
    order = np.argsort(wl)[::-1]
    n_fb, k_fb, ok_fb = af._point_by_point_fallback(cfg, 1, d, 20.0, lambda w: (2.0, 2.0), order)
    assert ok_fb.all()
    np.testing.assert_allclose(n, n_fb, atol=5e-3)
    np.testing.assert_allclose(k, k_fb, atol=5e-3)
