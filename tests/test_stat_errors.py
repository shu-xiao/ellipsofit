"""統計誤差欄（params_stat90）：FOM90 保留 WVASE 定義，另給一欄依實際權重推算的 90% 誤差

有穿透 T 時，WVASE 的 √(dof_tot/dof_T) 係數同時進了 FOM 用的 C = (JᵀWJ)⁻¹，
使 FOM90 低估參數的實際散布；統計誤差用只除以 σ 的殘差與擬合實際權重（sandwich 共變異數），
以 Monte Carlo（固定種子）檢查它和實際 90% 散布一致。
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ellipsometry.core.fitter import Fitter, statistical_errors  # noqa: E402
from ellipsometry.core.generate import generate_data  # noqa: E402
from ellipsometry.core.multifit import MultiFitter  # noqa: E402
from ellipsometry.core.wvase_fit import wvase_statistics  # noqa: E402

WL = np.linspace(300.0, 2000.0, 171)
ANG = [65.0, 70.0, 75.0]
NOISE = dict(noise_psi=0.05, noise_delta=0.1, noise_T=0.002)


def metal_cfg(thk=20.0, engine='wvase'):
    """類 NbTiN 金屬薄膜（Drude + 一個 Lorentz）在藍寶石上，擬合厚度與三個振盪器參數"""
    return {'layers': [
        {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
        {'name': 'film', 'thickness': thk, 'coherent': True, 'fit_thickness': True,
         'thickness_bounds': [1.0, 200.0],
         'material': {
             'model': 'gen_osc', 'layer': {'e1_offset': 2.0, 'egap': 0.0, 'poles': {}},
             'oscillators': [{'type': 'drude', 'style': 0, 'amp': 60.0, 'br': 0.8},
                             {'type': 'lorentz', 'style': 0, 'amp': 8.0, 'en': 4.0, 'br': 2.0}],
             'params': {'oscillators': [{'amp': 60.0, 'br': 0.8},
                                        {'amp': 8.0, 'en': 4.0, 'br': 2.0}]},
             'fit': ['oscillators[0].amp', 'oscillators[0].br', 'oscillators[1].amp'],
             'bounds': {'oscillators[0].amp': [1, 500], 'oscillators[0].br': [0.01, 10],
                        'oscillators[1].amp': [0.1, 100]}}},
        {'name': 'sub', 'material': 'Al2O3', 'thickness': 5e5, 'coherent': False,
         'fit_thickness': False}],
        'model_options': {'backside_reflections': 0},
        'fit': {'target': 'both', 'engine': engine, 'max_iter': 60,
                'delta_residual_mode': 'sin_cos',
                'weighting': {'sigma_psi': 0.05, 'sigma_delta': 0.1, 'sigma_T': 0.002,
                              'T_weight_percent': 100.0}}}


def _fit(seed, with_T, engine='wvase'):
    d, T = generate_data(metal_cfg(), WL, ANG, include_T=with_T, seed=seed,
                         **{k: v for k, v in NOISE.items() if with_T or k != 'noise_T'})
    c = metal_cfg(engine=engine)
    c['layers'][1]['thickness'] = 21.0
    return Fitter(c, d, T if with_T else None).fit(verbose=False)


def _monte_carlo(with_T, n=60, engine='wvase'):
    vals, fom, stat = [], [], []
    for s in range(n):
        r = _fit(100 + s, with_T, engine)
        names = list(r.params_fom90)
        vals.append([r.params[k] for k in names])
        fom.append([r.params_fom90[k] for k in names])
        stat.append([r.params_stat90[k] for k in names])
    actual = 1.645 * np.std(vals, axis=0, ddof=1)
    return names, actual, np.mean(fom, axis=0), np.mean(stat, axis=0)


def test_statistical_errors_linear_optimal_weights_equal_fom():
    """線性模型、權重 = 1、只有一組：sandwich 化簡成 MSE²·(JᵀJ)⁻¹，與 WVASE FOM 一致"""
    rng = np.random.default_rng(0)
    t = np.linspace(0, 1, 50)
    y = 2.0 + 3.0 * t + rng.normal(0, 0.1, t.size)

    def fun(x):
        return (x[0] + x[1] * t - y) / 0.1
    x = np.linalg.lstsq(np.c_[np.ones_like(t), t], y, rcond=None)[0]
    mse = np.sqrt(np.sum(fun(x) ** 2) / (t.size - 2))
    st = statistical_errors(fun, x, [-np.inf] * 2, [np.inf] * 2,
                            np.ones(t.size), np.zeros(t.size, int), 2)
    w = wvase_statistics(fun, x, [-np.inf] * 2, [np.inf] * 2, mse)
    np.testing.assert_allclose(st['stat90'], w['fom90'], rtol=1e-6)


def test_statistical_errors_reweighting_matches_sandwich():
    """權重非最佳時 = H⁻¹ B H⁻¹（線性模型解析解）"""
    t = np.linspace(0, 1, 40)
    J = np.c_[np.ones_like(t), t]
    y = 1.0 + t + np.sin(7 * t) * 0.05
    a = np.where(t > 0.5, 3.0, 1.0)
    group = (t > 0.5).astype(int)
    x = np.linalg.lstsq(a[:, None] * J, a * y, rcond=None)[0]

    def fun(xx):
        return J @ xx - y
    u = fun(x)
    v = np.where(group == 1, np.sum(u[group == 1] ** 2), np.sum(u[group == 0] ** 2))
    n0, n1 = (group == 0).sum(), (group == 1).sum()
    v = v / np.where(group == 1, n1 - 2 * n1 / u.size, n0 - 2 * n0 / u.size)
    Hi = np.linalg.inv(J.T @ (a[:, None] ** 2 * J))
    cov = Hi @ (J.T @ ((a ** 4 * v)[:, None] * J)) @ Hi
    st = statistical_errors(fun, x, [-np.inf] * 2, [np.inf] * 2, a, group, 2)
    np.testing.assert_allclose(st['stat90'], 1.65 * np.sqrt(np.diag(cov)), rtol=1e-5)


@pytest.mark.parametrize('engine', ['wvase', 'lmfit'])
def test_without_T_stat_equals_fom(engine):
    """沒有 T 時兩欄只差在 Jacobian：FOM90 用 WVASE 的 0.001 前向差分，stat90 用準確 J
    （中央差分 + 動態步長）。平滑模型上兩者只差約 0.2%（曲率大時見 test_adaptive_jacobian）"""
    r = _fit(7, with_T=False, engine=engine)
    assert set(r.params_stat90) == set(r.params_fom90)
    for k in r.params_fom90:
        assert r.params_stat90[k] == pytest.approx(r.params_fom90[k], rel=1e-2)


def test_monte_carlo_with_T_stat_matches_spread_fom_underestimates():
    """有 T：統計誤差 ≈ 實際 90% 散布；WVASE FOM90 的厚度明顯偏小（保留原定義）"""
    names, actual, fom, stat = _monte_carlo(with_T=True)
    ratio = stat / actual
    assert np.all((ratio > 0.75) & (ratio < 1.33)), dict(zip(names, ratio))
    i = names.index('L1__thickness')
    assert fom[i] < 0.8 * stat[i]                  # FOM 照 WVASE 算，有 T 時偏小
    assert abs(np.log(stat[i] / actual[i])) < abs(np.log(fom[i] / actual[i]))


def test_monte_carlo_without_T_stat_matches_spread():
    names, actual, fom, stat = _monte_carlo(with_T=False)
    ratio = stat / actual
    assert np.all((ratio > 0.75) & (ratio < 1.33)), dict(zip(names, ratio))
    np.testing.assert_allclose(stat, fom, rtol=1e-2)   # 只差在 Jacobian 的差分方式


def test_multisample_reports_stat90():
    samples = []
    for k, thk in enumerate([20.0, 40.0]):
        d, T = generate_data(metal_cfg(thk), WL[::3], ANG, include_T=True, seed=k, **NOISE)
        samples.append({'name': f's{k}', 'config': metal_cfg(thk + 1.0), 'data': d, 'T_data': T})
    cpl = [{'param': f'S1__L1__oscillators_{p}', 'to': f'S0__L1__oscillators_{p}'}
           for p in ('0__amp', '0__br', '1__amp')]
    r = MultiFitter(samples, couplings=cpl).fit(verbose=False)
    assert set(r.params_stat90) == set(r.params_fom90)
    assert all(np.isfinite(v) and v > 0 for v in r.params_stat90.values())
    assert set(r.samples[1].params_stat90) == {'L1__thickness'}
    # 有 T：厚度的統計誤差大於 WVASE FOM
    assert r.params_stat90['S0__L1__thickness'] > r.params_fom90['S0__L1__thickness']
