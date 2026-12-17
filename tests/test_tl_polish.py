"""TL 薄膜（類 SiN，Eg 在量測範圍內、有 Ψ≈86–88° 的點）：準確 Jacobian 與收斂後精修

在 Ψ 接近 90° 的點，Δ 對參數的曲率極大；WVASE 的 0.001 前向差分 Jacobian：
- 經過高度相關參數（Eg–A 相關係數 0.96）的 (JᵀJ)⁻¹ 放大，σ 偏差 0.13–1.56 倍；
- 讓 Marquardt 步伐方向不準，擬合在平坦谷底提早停住，參數偏 1σ 以上、MSE 不是最小值。
stat90 改用 adaptive_jacobian；wvase 引擎停下後再用準確 J 精修（convergence.polish，預設開）。
90% 覆蓋率的蒙地卡羅在 test_error_bar_coverage.py（慢測試）。
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ellipsometry.core.fitter import Fitter  # noqa: E402
from ellipsometry.core.generate import generate_data  # noqa: E402

WL = np.arange(300.0, 1000.1, 5.0)
ANG = [65.0, 70.0, 75.0]
TL_TRUE = {'L1__thickness': 80.0, 'L1__oscillators_0__amp': 50.0, 'L1__oscillators_0__en': 6.0,
           'L1__oscillators_0__br': 3.0, 'L1__oscillators_0__Eg': 3.5}
NOISE = 0.05


def tl_cfg(t=80.0, A=50.0, E0=6.0, C=3.0, Eg=3.5, convergence=None):
    return {'layers': [
        {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
        {'name': 'film', 'thickness': t, 'coherent': True, 'fit_thickness': True,
         'thickness_bounds': [10.0, 300.0],
         'material': {
             'model': 'gen_osc', 'layer': {'e1_offset': 1.0, 'egap': 0.0, 'poles': {}},
             'oscillators': [{'type': 'tauc_lorentz', 'style': 0, 'amp': A, 'en': E0, 'br': C, 'Eg': Eg}],
             'params': {'oscillators': [{'amp': A, 'en': E0, 'br': C, 'Eg': Eg}]},
             'fit': ['oscillators[0].amp', 'oscillators[0].en', 'oscillators[0].br', 'oscillators[0].Eg'],
             'bounds': {'oscillators[0].amp': [1, 500], 'oscillators[0].en': [3.6, 15],
                        'oscillators[0].br': [0.1, 10], 'oscillators[0].Eg': [0.5, 5.9]}}},
        {'name': 'sub', 'material': 'Si', 'thickness': 'infinite'}],
        'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 80,
                'convergence': dict(convergence or {}),
                'delta_residual_mode': 'sin_cos',
                'weighting': {'sigma_psi': NOISE, 'sigma_delta': NOISE}}}


def tl_start_cfg(convergence=None):
    """起點偏離真值幾 %（和覆蓋率 MC 同一組）"""
    return tl_cfg(80.0 * 1.03, 50.0 * 1.05, 6.0 * 0.98, 3.0 * 1.05, 3.5 * 1.02, convergence)


def tl_data(seed):
    d, _ = generate_data(tl_cfg(), WL, ANG, include_T=False, seed=seed,
                         noise_psi=NOISE, noise_delta=NOISE)
    return d


def _fit(seed, **conv):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return Fitter(tl_start_cfg(conv), tl_data(seed), None).fit(verbose=False)


def test_data_has_near_90deg_psi():
    """這組資料的重點：有 Ψ 接近 90° 的點（不然測不到問題）"""
    assert float(np.max(tl_data(1).psi)) > 85.0


def test_polish_reaches_lower_mse_and_removes_bias():
    """精修前停在起點那一側（MSE 偏高），精修後到真正的最小值，與整段都用小步長的結果相同"""
    off = _fit(3, polish=False)
    on = _fit(3)
    small = _fit(3, polish=False, derivative_increment=1e-5)   # 對照：整段都用準確導數
    assert on.mse < off.mse
    assert on.mse == pytest.approx(small.mse, rel=1e-6)
    for k in TL_TRUE:
        # 谷底很平坦，用誤差棒當尺度比：兩者相差 < 5% 的 stat90
        assert abs(on.params[k] - small.params[k]) < 0.05 * on.params_stat90[k], k
        # 精修前的點和最小值差得遠（不然這個測試沒意義）
    assert max(abs(off.params[k] - small.params[k]) / on.params_stat90[k] for k in TL_TRUE) > 0.3


def test_polish_off_is_pure_wvase():
    """polish=False 時完全不精修（純 WVASE 行為可重現）"""
    off = _fit(3, polish=False)
    on = _fit(3)
    assert off.polish_iter == 0
    assert on.polish_iter > 0           # 這組資料 WVASE 停下的點不是最小值，精修一定會走


def test_stat90_uses_accurate_jacobian_on_tl():
    """收斂到最小值後：stat90 ≈ 用小步長算的 FOM90（準確 J），WVASE FOM90 偏小"""
    on = _fit(3)
    ref = _fit(3, polish=False, derivative_increment=1e-5)
    for k in TL_TRUE:
        assert on.params_stat90[k] == pytest.approx(ref.params_fom90[k], rel=2e-2), k
    # WVASE 定義（0.001 前向差分）在 Eg 上明顯偏小，照原定義保留
    assert on.params_fom90['L1__oscillators_0__Eg'] < 0.5 * on.params_stat90['L1__oscillators_0__Eg']
