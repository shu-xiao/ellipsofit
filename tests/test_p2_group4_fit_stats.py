"""審查 P2 擬合與統計（協調清單第 8–14 項）的回歸測試

8.  wvase 引擎 no_improvement（已在局部最小）不再報 success=False
9.  min_mse 停止條件改用對外回報的 MSE
10. 停在邊界內側一點點（fraction-to-boundary）的參數要標記
11. sandwich 分組自由度：刻意保留比例分攤，只補說明（見 PR；行為由 test_peer_review_tier1 鎖住）
12. 殘差自相關：Ψ、Δ 都看、除以 σ、DW 置中、不跨越 NaN 缺口
13. Full staged autofit 加振盪器要 ΔAIC < −10，候選依 AIC 排序
14. FOM 1.65：照 WVASE 定義不改（見 PR）
"""
from types import SimpleNamespace

import lmfit
import numpy as np
import pytest

from ellipsometry.core import fitter as F
from ellipsometry.core import autofit as AF
from ellipsometry.core.dispersion import Cauchy, Constant
from ellipsometry.core.io import EllipsometryData
from ellipsometry.core.tmm_calc import Layer, calculate
from ellipsometry.core.wvase_fit import wvase_lm


def _cauchy_case(min_mse=0.0, noise=0.05):
    wl = np.linspace(400.0, 800.0, 30)
    true = [Layer('amb', Constant(1.0, 0.0), np.inf, coherent=False),
            Layer('film', Cauchy(A=1.50, B=0.004), 120.0),
            Layer('sub', Constant(3.8, 0.02), np.inf, coherent=False)]
    sim = calculate(true, wl, [65.0])
    rng = np.random.default_rng(3)
    data = EllipsometryData(wavelength=wl, angles=[65.0],
                            psi=sim.psi + noise * rng.normal(size=sim.psi.shape),
                            delta=sim.delta + 2 * noise * rng.normal(size=sim.psi.shape))
    cfg = {'layers': [
        {'name': 'amb', 'material': {'model': 'constant', 'params': {'n': 1.0, 'k': 0.0}},
         'thickness': 'infinite', 'coherent': False},
        {'name': 'film', 'material': {'model': 'cauchy', 'params': {'A': 1.46, 'B': 0.004}, 'fit': ['A']},
         'thickness': 110.0, 'coherent': True, 'fit_thickness': True},
        {'name': 'sub', 'material': {'model': 'constant', 'params': {'n': 3.8, 'k': 0.02}},
         'thickness': 'infinite', 'coherent': False}],
        'fit': {'engine': 'wvase', 'delta_residual_mode': 'sin_cos',
                'weighting': {'sigma_psi': 0.05, 'sigma_delta': 0.1},
                'convergence': {'min_mse': min_mse}}}
    return cfg, data


# ---------- 8 ----------

@pytest.mark.parametrize('reason,ok', [('no_improvement', True), ('delta_mse', True),
                                       ('non_finite', False), ('aborted', False)])
def test_wvase_success_by_stop_reason(monkeypatch, reason, ok):
    real = F.wvase_lm

    def fake(*a, **k):
        r = real(*a, **k)
        r.reason = reason
        return r
    monkeypatch.setattr(F, 'wvase_lm', fake)
    cfg, data = _cauchy_case()
    res = F.Fitter(cfg, data).fit(verbose=False)
    assert res.stop_reason == reason or reason in (res.message or '')
    assert res.success is ok


# ---------- 9 ----------

def test_wvase_lm_min_mse_uses_report_mse():
    fun = lambda x: np.array([x[0] - 1.0, x[0] - 1.0, 0.1, 0.1])   # noqa: E731
    x0 = np.array([1.2])                    # 內部 MSE ≈ 0.25
    lo, hi = np.array([-10.0]), np.array([10.0])
    r_old = wvase_lm(fun, x0, lo, hi, min_mse=0.5)
    assert r_old.reason == 'min_mse' and r_old.n_iter == 0
    # 回報的 MSE 是內部的 3 倍：還沒低於 0.5，要繼續擬合
    rep = lambda x: 3.0 * float(np.sqrt(np.sum(fun(x) ** 2) / 3))   # noqa: E731
    assert rep(x0) > 0.5
    r_new = wvase_lm(fun, x0, lo, hi, min_mse=0.5, mse_report=rep)
    assert r_new.n_iter > 0
    assert r_new.reason == 'min_mse' and rep(r_new.x) < 0.5


def test_fitter_passes_reported_mse_to_min_mse(monkeypatch):
    seen = {}
    real = F.wvase_lm

    def spy(fun, x0, lo, hi, **k):
        seen['rep0'] = None if k.get('mse_report') is None else k['mse_report'](np.array(x0))
        return real(fun, x0, lo, hi, **k)
    monkeypatch.setattr(F, 'wvase_lm', spy)
    cfg, data = _cauchy_case(min_mse=0.01)
    res = F.Fitter(cfg, data).fit(verbose=False)
    assert seen['rep0'] == pytest.approx(res.mse_start, rel=1e-9)
    # min_mse = 0 時不額外算（沒有多餘的正向計算）
    seen.clear()
    cfg, data = _cauchy_case(min_mse=0.0)
    F.Fitter(cfg, data).fit(verbose=False)
    assert seen['rep0'] is None


def test_min_mse_stop_respects_reported_value():
    cfg, data = _cauchy_case(min_mse=0.0)
    full = F.Fitter(cfg, data).fit(verbose=False)
    thr = 0.5 * (full.mse_start + full.mse)
    cfg, data = _cauchy_case(min_mse=thr)
    r = F.Fitter(cfg, data).fit(verbose=False)
    if r.stop_reason == 'min_mse':
        assert r.mse < thr


# ---------- 10 ----------

def _p(v, lo, hi):
    ps = lmfit.Parameters()
    ps.add('x', value=v, min=lo, max=hi, vary=True)
    return ps


def test_active_bound_fraction_to_boundary_flagged():
    assert any('upper bound' in d for d in F.check_active_bounds(_p(9.999977, 0.0, 10.0)))
    assert F.check_active_bounds(_p(9.9, 0.0, 10.0)) == []
    assert any('lower bound' in d for d in F.check_active_bounds(_p(0.1 + 2e-6 * 50, 0.1, 50.1)))


def test_active_bound_zero_lower_large_span_not_overflagged():
    assert F.check_active_bounds(_p(0.5, 0.0, 1e4)) == []        # 小而合法的振幅
    assert any('lower bound' in d for d in F.check_active_bounds(_p(2e-5, 0.0, 1e4)))


# 11：比例分攤自由度的行為由 tests/test_peer_review_tier1.py::test_statistical_errors_proportional_dof_small_second_group 鎖住


# ---------- 12 ----------

def test_autocorr_does_not_difference_across_nan_gap():
    a = np.array([1.0, 1.0, 1.0, 1.0, np.nan, -1.0, -1.0, -1.0, -1.0])
    l1, dw = F.residual_autocorrelation(a)
    assert dw == pytest.approx(0.0, abs=1e-12)      # 舊版跨缺口差分得 0.5
    assert l1 == pytest.approx(6 / 8)               # 只用缺口兩側以外的 6 對相鄰點


def test_dw_centered_with_offset():
    rng = np.random.default_rng(0)
    u = 10.0 + rng.normal(size=2000)
    _, dw = F.residual_autocorrelation(u)
    assert dw == pytest.approx(2.0, abs=0.15)       # 舊版未置中：≈ 2/101


def test_fit_autocorr_sees_delta_trend():
    cfg, data = _cauchy_case(noise=0.0)
    # Δ 加一個平滑的系統偏差，Ψ 不加：只看 Ψ 的舊版看不到
    data.delta = data.delta + 1.5 * np.sin(np.linspace(0, 2 * np.pi, data.delta.shape[0]))[:, None]
    cfg['layers'][1]['fit_thickness'] = False
    cfg['layers'][1]['material']['fit'] = []
    cfg['layers'][1]['thickness'] = 120.0
    cfg['layers'][1]['material']['params']['A'] = 1.50
    cfg['fit']['max_iter'] = 1
    res = F.Fitter(cfg, data).fit(verbose=False)
    assert res.resid_lag1 > 0.4


# ---------- 13 ----------

def _r(mse, k, n):
    return SimpleNamespace(mse=mse, n_param=k, n_data=n, aic=None)


def test_extra_osc_needs_aic_gain():
    assert AF._extra_osc_kept(_r(0.89, 8, 100), _r(1.0, 5, 100), 0.5)
    # MSE 也降了 11%，但點數少、多 3 個參數：ΔAIC ≈ −3，舊規則會留下
    assert not AF._extra_osc_kept(_r(0.89, 8, 20), _r(1.0, 5, 20), 0.5)
    assert not AF._extra_osc_kept(_r(0.5, 8, 100), _r(1.0, 5, 100), 0.99)


def test_set_daic_relative_to_best():
    cs = [{'aic': 5.0}, {'aic': -3.0}, {'label': 'no aic'}]
    AF._set_daic(cs)
    assert cs[1]['dAIC'] == 0 and cs[0]['dAIC'] == 8.0 and 'dAIC' not in cs[2]
