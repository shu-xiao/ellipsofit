"""審查「靜默出錯」修正的回歸測試：
1. WVASE LM 因 max_iter 停下時要有 fit warning
2. Global fit 自動補的 ±50% bounds 不能殘留到最後的局部擬合
3. autofit._max_corr 把 NaN（無法決定的參數）視為完全簡併
4. .mat 不支援的振盪器型別代碼要明確報錯
5. EMA 含單軸成分要警告
6. Cauchy 吸收尾用能量（eV）定義
"""
import warnings

import numpy as np
import pytest

from ellipsometry.core.dispersion import Cauchy, Constant, EMA, Uniaxial
from ellipsometry.core.fitter import Fitter
from ellipsometry.core.io import EllipsometryData
from ellipsometry.core.tmm_calc import Layer, calculate


def _data(thk=200.0, wl=None, noise=0.0):
    wl = np.linspace(350.0, 900.0, 50) if wl is None else wl
    layers = [
        Layer('ambient', Constant(n=1.0, k=0.0), np.inf, coherent=False),
        Layer('film', Cauchy(A=1.50, B=0.004), thk, coherent=True),
        Layer('sub', Constant(n=3.8, k=0.02), np.inf, coherent=False),
    ]
    sim = calculate(layers, wl, [65.0, 70.0])
    return EllipsometryData(wavelength=wl, angles=[65.0, 70.0], psi=sim.psi.copy(),
                            delta=sim.delta.copy())


def _cfg(thk0, fit_extra=None, thk_bounds=None):
    film = {'name': 'film', 'material': {'model': 'cauchy', 'params': {'A': 1.50, 'B': 0.004}},
            'thickness': thk0, 'coherent': True, 'fit_thickness': True}
    if thk_bounds:
        film['thickness_bounds'] = thk_bounds
    return {'fit': dict(fit_extra or {}),
            'layers': [
                {'name': 'ambient', 'material': {'model': 'constant', 'params': {'n': 1.0, 'k': 0.0}},
                 'thickness': 'infinite', 'coherent': False},
                film,
                {'name': 'sub', 'material': {'model': 'constant', 'params': {'n': 3.8, 'k': 0.02}},
                 'thickness': 'infinite', 'coherent': False}]}


def test_max_iter_stop_adds_warning_but_keeps_success():
    res = Fitter(_cfg(120.0, {'max_iter': 1, 'polish': False}), _data()).fit(verbose=False)
    if res.stop_reason == 'max_iter':
        assert res.success
        assert any('最大迭代次數' in w for w in res.warnings)
    else:                                  # 一步就收斂則不應有此警告
        assert not any('最大迭代次數' in w for w in res.warnings)


def test_global_auto_bounds_not_kept_in_final_local_fit():
    # 起點 130 nm、沒填 bounds：自動 bounds = [65, 195]；真值 210 nm 在邊界外
    glob = {'method': 'grid', 'guesses': 5, 'iterations': 10}
    res = Fitter(_cfg(130.0, {'global': glob, 'max_iter': 60}), _data(210.0)).fit(verbose=False)
    thk = res.params['L1__thickness']
    assert abs(thk - 195.0) > 1.0, f'厚度卡在自動上界：{thk}'
    assert abs(thk - 210.0) < 1.0


def test_max_corr_treats_nan_as_degenerate():
    from ellipsometry.core.autofit import _max_corr

    class R:
        correlation = np.array([[1.0, 0.1, np.nan], [0.1, 1.0, np.nan], [np.nan, np.nan, np.nan]])

    assert _max_corr(R()) == 1.0

    class R2:
        correlation = np.array([[1.0, 0.3], [0.3, 1.0]])

    assert _max_corr(R2()) == pytest.approx(0.3)


def test_wvase_mat_unsupported_osc_type_raises():
    from ellipsometry.core.wvase_mat import _parse_osc_line
    with pytest.raises(ValueError, match='type=99'):
        _parse_osc_line([1, 99, 0, 1.0, 3.0, 0.5, 0, 0], 'x')


def test_ema_warns_on_uniaxial_component():
    uni = Uniaxial(ordinary=Constant(1.7, 0.0), extraordinary=Constant(1.8, 0.0))
    ema = EMA(material_a=uni, material_b=Constant(1.0, 0.0), fraction=0.5)
    with pytest.warns(UserWarning, match='單軸'):
        ema.epsilon(np.array([500.0]))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        EMA(material_a=Constant(1.7, 0.0), material_b=Constant(1.0, 0.0)).epsilon(np.array([500.0]))


def test_cauchy_absorption_tail_uses_energy():
    c = Cauchy(A=1.5, B=0.01, k0=0.01, B_k=2.0, lambda_edge_nm=500.0)
    wl = np.array([400.0, 500.0, 600.0])
    n = 1.5 + 0.01 / (wl / 1000) ** 2
    E = 1.23984 / (wl / 1000)
    k = 0.01 * np.exp(2.0 * (E - 1.23984 / 0.5))
    np.testing.assert_allclose(c.epsilon(wl), (n + 1j * k) ** 2, rtol=1e-12)
