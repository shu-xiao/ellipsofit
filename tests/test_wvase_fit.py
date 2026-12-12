"""
第二批 WVASE 對齊測試：WVASE LM 引擎、Global Fit（grid/random/de）、Fit|Stats、MSE0、AOI offset

資料由本程式的正向計算產生（SiO2 / Si，含已知 AOI 偏移與小量雜訊），答案已知。
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from ellipsometry.core.fitter import Fitter, build_layers_from_params, build_lmfit_parameters
from ellipsometry.core.io import EllipsometryData
from ellipsometry.core.tmm_calc import calculate
from ellipsometry.core.wvase_fit import (wvase_lm, global_starts, grid_points,
                                         wvase_statistics)

TRUE_D = 285.0
TRUE_OFFSET = 0.3


def _cfg(d0=250.0, **fit):
    f = {'target': 'both', 'max_iter': 50,
         'weighting': {'sigma_psi': 0.05, 'sigma_delta': 0.1}}
    f.update(fit)
    return {
        'layers': [
            {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
            {'name': 'SiO2', 'material': 'SiO2', 'thickness': d0, 'coherent': True,
             'fit_thickness': True, 'thickness_bounds': [150, 450]},
            {'name': 'Si', 'material': 'Si', 'thickness': 'infinite'},
        ],
        'fit': f,
    }


@pytest.fixture(scope='module')
def data():
    cfg = _cfg(TRUE_D)
    params, mapping = build_lmfit_parameters(cfg)
    layers = build_layers_from_params(cfg, params, mapping)
    wl = np.linspace(400, 1000, 61)
    angles = [65.0, 70.0, 75.0]
    res = calculate(layers, wl, [a + TRUE_OFFSET for a in angles])
    rng = np.random.default_rng(0)
    return EllipsometryData(wavelength=wl, angles=angles,
                            psi=res.psi + rng.normal(0, 0.02, res.psi.shape),
                            delta=res.delta + rng.normal(0, 0.04, res.delta.shape))


# ---------------------------------------------------------------- 純數學部分

def test_wvase_lm_linear_least_squares():
    A = np.array([[1, 0], [1, 1], [1, 2], [1, 3.]])
    y = np.array([1, 3, 5, 7.1])
    fun = lambda x: A @ x - y
    r = wvase_lm(fun, [0, 0], [-np.inf] * 2, [np.inf] * 2, max_iter=50, delta_mse=1e-10)
    x_ls = np.linalg.lstsq(A, y, rcond=None)[0]
    assert np.allclose(r.x, x_ls, atol=1e-5)
    assert r.history == sorted(r.history, reverse=True)


def test_wvase_lm_respects_bounds():
    fun = lambda x: np.array([x[0] - 10.0])
    r = wvase_lm(fun, [0.0], [-1.0], [2.0], max_iter=20)
    assert r.x[0] == pytest.approx(2.0)


def test_grid_points_spacing():
    ax = grid_points([0.0], [10.0], [5])[0]
    assert np.allclose(ax, [1, 3, 5, 7, 9])
    assert grid_points([0.0], [10.0], [1])[0] is None


def test_global_starts_grid_and_random():
    g = global_starts([1.0, 5.0], [0, 0], [10, 10], 'grid', guesses=[3, 1])
    assert g.shape == (3, 2) and np.all(g[:, 1] == 5.0)
    r = global_starts([1.0, 5.0], [0, 0], [10, 10], 'random', n_random=20, seed=1)
    assert r.shape == (20, 2) and np.all((r >= 0) & (r <= 10))
    with pytest.raises(ValueError):
        global_starts([1.0], [-np.inf], [1.0], 'grid', guesses=[2])


def test_statistics_match_linear_regression():
    """FOM、相關係數 對線性迴歸的解析解"""
    rng = np.random.default_rng(3)
    xs = np.linspace(0, 1, 40)
    y = 2 + 3 * xs + rng.normal(0, 0.1, xs.size)
    sigma = 0.1
    A = np.stack([np.ones_like(xs), xs], 1)
    fun = lambda p: (A @ p - y) / sigma
    p = np.linalg.lstsq(A, y, rcond=None)[0]
    r = fun(p)
    mse = np.sqrt(np.sum(r**2) / (r.size - 2))
    st = wvase_statistics(fun, p, [-np.inf] * 2, [np.inf] * 2, mse, deriv_inc=1e-6)
    C = np.linalg.inv(A.T @ A / sigma**2)
    assert np.allclose(st['fom90'], 1.65 * mse * np.sqrt(np.diag(C)), rtol=1e-4)
    assert st['correlation'][0, 1] == pytest.approx(C[0, 1] / np.sqrt(C[0, 0] * C[1, 1]), rel=1e-4)
    assert np.allclose(np.diag(st['correlation']), 1.0)


# ---------------------------------------------------------------- Fitter 整合

def _fit(cfg, data):
    return Fitter(cfg, data).fit(verbose=False)


def test_wvase_engine_recovers_thickness(data):
    cfg = _cfg(270.0, engine='wvase')
    cfg['model_options'] = {'angle_offset': 0.0, 'fit': ['angle_offset'],
                            'bounds': {'angle_offset': [-2, 2]}}
    r = _fit(cfg, data)
    assert r.engine == 'wvase'
    assert r.params['L1__thickness'] == pytest.approx(TRUE_D, abs=0.3)
    assert r.params['MO__angle_offset'] == pytest.approx(TRUE_OFFSET, abs=0.03)
    assert r.mse < 1.0
    # Fit|Stats
    assert set(r.params_fom90) == {'L1__thickness', 'MO__angle_offset'}
    assert all(v > 0 for v in r.params_fom90.values())
    assert r.correlation.shape == (2, 2)
    assert r.mse0 < r.mse          # M = 0 → 自由度較大 → MSE 較小


def test_lmfit_engine_also_reports_stats(data):
    cfg = _cfg(270.0)
    cfg['model_options'] = {'fit': ['angle_offset'], 'bounds': {'angle_offset': [-2, 2]}}
    r = _fit(cfg, data)
    assert r.engine == 'lmfit'
    assert r.params['L1__thickness'] == pytest.approx(TRUE_D, abs=0.3)
    assert r.params_fom90 is not None and r.correlation is not None


def test_without_offset_fit_is_worse(data):
    r = _fit(_cfg(270.0), data)
    r2 = _fit({**_cfg(270.0), 'model_options': {'fit': ['angle_offset'],
                                                'bounds': {'angle_offset': [-2, 2]}}}, data)
    assert r2.mse < r.mse


@pytest.mark.parametrize('method', ['grid', 'random', 'de'])
def test_global_fit_escapes_local_minimum(data, method):
    """SiO2 厚度起點在錯誤的干涉級次（~165 nm）；global fit 應找回 285 nm"""
    cfg = _cfg(165.0, engine='wvase',
               **{'global': {'method': method, 'guesses': 8, 'n_random': 8, 'iterations': 4}})
    r = _fit(cfg, data)
    assert r.params['L1__thickness'] == pytest.approx(TRUE_D, abs=2.0)
    if method != 'de':
        assert len(r.global_results) == 9  # 8 global starts + the current start (x0)
        assert r.global_results[0][0] <= r.global_results[-1][0]


def test_two_stage_maps_to_de(data):
    f = Fitter({**_cfg(), 'fit': {**_cfg()['fit'], 'two_stage': True}}, data)
    assert f.global_cfg['method'] == 'de'


def test_unknown_model_option_rejected(data):
    cfg = _cfg()
    cfg['model_options'] = {'fit': ['nonsense']}
    with pytest.raises(ValueError):
        Fitter(cfg, data)
