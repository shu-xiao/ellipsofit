"""sin_cos Δ 殘差模式（Fitter 與網頁預設）：最佳化器的目標函數與回報 MSE 用同一組殘差

沒有 T 時目標函數 = 回報的 MSE²。有 T 時目標函數把 M 依點數比例分攤到橢偏與 T
（_rt_dofs split_m=True），回報的 MSE 仍是 WVASE 定義（兩組各扣 M）。

回報的 MSE（WVASE 定義）：Δ 用 wrap(Δc−Δm)，Ψ、Δ 各算一點（2N−M）；有 T 時依 WVASE 手冊
eq. 11.22–11.24 為 MSE_E² + MSE_T²。sin_cos 模式把一個 Δ 拆成兩個分量，
舊版 (1) 分量平方和是弦長 4·sin²(w/2) 而非 w²（現在 |w| ≤ 10° 時為弧長 w²），(2) 合併 R+T 時用 r_E.size（3N）當 N_E，
使最佳化目標和回報 MSE 不同、R 與 T 的相對權重也不同。
另：自動起始厚度改成 MSE 最低的 3 個格點各放開厚度細修，用細修後的 MSE 挑（Python 3.8 回歸）。
"""
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'webapp'))
sys.path.insert(0, str(ROOT / 'tests'))

from ellipsometry.core.advanced import thickness_scan  # noqa: E402
from ellipsometry.core.fitter import (  # noqa: E402
    Fitter, _SINCOS_KNEE, _combine_rt_residuals, _delta_residual, _rt_dofs, _sincos_magnitude)
from ellipsometry.core.generate import generate_data  # noqa: E402
from ellipsometry.core.io import TransmissionData  # noqa: E402
from ellipsometry.core.multifit import MultiFitter  # noqa: E402
from test_phase1_regressions import _rt_cfg  # noqa: E402


@pytest.fixture(scope='module')
def rt_data():
    """R 350–1200 nm 兩角度；T 只量 500–950 nm，且整體偏 3%（模型與 T 不完全相符，R 與 T 要取捨）"""
    wl = np.linspace(350.0, 1200.0, 35)
    d, T = generate_data(_rt_cfg(thk=35.0, amp=4.0), wl, [65.0, 75.0], include_T=True, seed=0)
    rng = np.random.default_rng(1)
    d.psi = d.psi + rng.normal(0, 0.15, d.psi.shape)
    d.delta = d.delta + rng.normal(0, 0.3, d.delta.shape)
    m = (wl >= 500) & (wl <= 950)
    Tn = TransmissionData(wavelength=wl[m], T=T.T[m] * 1.03, sigma_T=None)
    return d, Tn


def _at(f, values):
    p = f.params.copy()
    for k, v in values.items():
        if k in p:
            p[k].value = float(v)
    return p


def _reported_mse(f, p):
    _, res = f._forward(p)
    return f._compute_wvase_mse(res.psi, res.delta, res.T, len(f._vary_names(p)), res.depol)


def _split_objective_residual(f, p):
    """目標函數的 wrap 版殘差：WVASE 殘差（Ψ、Δ wrap、T）依 split_m=True 的自由度合併"""
    _, res = f._forward(p)
    e, t = f._wvase_residual_parts(res.psi, res.delta, res.T, res.depol)
    return _combine_rt_residuals(e, t, len(f._vary_names(p)), split_m=True)


def _pair_at(f, d, off):
    """把計算的 Δ 設成量測值 + off，回傳 (r_sin, r_cos)"""
    class R:
        pass
    res = R()
    res.psi, res.delta, res.T, res.depol = d.psi.copy(), d.delta + off, None, None
    f._forward = lambda *a, **k: (None, res)
    r = f._residual_both(f.params)
    n = d.delta.size
    return r[n:2 * n], r[2 * n:3 * n]


def test_sincos_pair_is_arc_length_and_continuous(rt_data):
    d, _ = rt_data
    f = Fitter(_rt_cfg(delta_mode='sin_cos'), d, None)
    sd = np.deg2rad(d.sigma_delta if d.sigma_delta is not None else f.sigma_delta).ravel()
    # |Δc−Δm| ≤ 10°（任何合理的擬合結果都在這範圍內）：兩分量平方和 = 回報 MSE 用的 [wrap(Δc−Δm)/σΔ]²
    off = np.linspace(-9.9, 9.9, d.delta.size).reshape(d.delta.shape)
    r_sin, r_cos = _pair_at(f, d, off)
    w = np.deg2rad(_delta_residual(d.delta + off, d.delta, True)).ravel() / sd
    np.testing.assert_allclose(r_sin ** 2 + r_cos ** 2, w ** 2, rtol=1e-10)
    # 跨過 ±180° 時兩分量連續
    a = np.concatenate(_pair_at(f, d, np.full(d.delta.shape, 179.999)))
    b = np.concatenate(_pair_at(f, d, np.full(d.delta.shape, -179.999)))
    np.testing.assert_allclose(a, b, atol=1e-3 * np.abs(a).max())


def test_sincos_magnitude_shape():
    """g(w)：10° 內為 w，10° 處值與斜率連續，±180° 處斜率為 0（兩分量在 wrap 點 C¹），單調有界"""
    w0 = _SINCOS_KNEE
    w = np.linspace(-np.pi, np.pi, 20001)
    g = _sincos_magnitude(w)
    inner = np.abs(w) <= w0
    np.testing.assert_array_equal(g[inner], w[inner])
    h = 1e-7
    for x in (w0, -w0):
        assert (_sincos_magnitude(x + h) - _sincos_magnitude(x - h)) / (2 * h) == pytest.approx(1.0, abs=1e-5)
    assert (_sincos_magnitude(np.pi) - _sincos_magnitude(np.pi - h)) / h == pytest.approx(0.0, abs=1e-5)
    assert np.all(np.diff(g) >= 0)
    assert _sincos_magnitude(np.pi) < np.pi


@pytest.mark.parametrize('mode', ['sin_cos', 'wrap'])
def test_objective_split_dof_with_T(rt_data, mode):
    d, T = rt_data
    f = Fitter(_rt_cfg(thk=34.7, amp=3.9, delta_mode=mode), d, T)
    _, res = f._forward(f.params)
    assert np.abs(_delta_residual(res.delta, d.delta, True)).max() < np.rad2deg(_SINCOS_KNEE)   # g(w) = w 的範圍內
    M = len(f._vary_names(f.params))
    n_E = 2 * d.psi.size
    n_T = int(np.isfinite(f.T_data.T).sum())
    assert n_T < d.wavelength.size          # 範圍外的 T 不算
    r = f._residual_both(f.params)
    e, t = f._wvase_residual_parts(res.psi, res.delta, res.T, res.depol)
    assert e.size == n_E and t.size == n_T
    dE, dT, dtot = _rt_dofs(n_E, n_T, M, split_m=True)
    # sin_cos 一個 Δ 兩個分量，N_E 仍以 2N 計（舊版用 3N 會讓 R、T 權重錯）
    assert np.sum(r ** 2) / dtot == pytest.approx(np.sum(e ** 2) / dE + np.sum(t ** 2) / dT, rel=1e-12)
    # 回報的 MSE 仍是 WVASE 定義
    wE, wT, _ = _rt_dofs(n_E, n_T, M, split_m=False)
    assert np.sqrt(np.sum(e ** 2) / wE + np.sum(t ** 2) / wT) == pytest.approx(_reported_mse(f, f.params), rel=1e-12)


@pytest.mark.parametrize('engine', ['wvase', 'lmfit'])
def test_sincos_fit_minimises_objective(rt_data, engine):
    """sin_cos 擬合的結果就是目標函數的最小值（直接對目標函數再最小化，降不下來）；回報的是該點的 WVASE MSE"""
    d, T = rt_data
    f = Fitter(_rt_cfg(thk=30.0, amp=3.0, delta_mode='sin_cos', engine=engine), d, T)
    r = f.fit(verbose=False)
    names = f._vary_names(f.params)
    x0 = np.array([r.params[n] for n in names])
    lo = np.array([f.params[n].min for n in names])
    hi = np.array([f.params[n].max for n in names])
    sol = least_squares(lambda x: _split_objective_residual(f, _at(f, dict(zip(names, x)))), x0,
                        bounds=(lo, hi), x_scale='jac', xtol=1e-12, ftol=1e-14)
    assert r.mse == pytest.approx(_reported_mse(f, _at(f, r.params)), rel=1e-12)
    assert r.mse == pytest.approx(_reported_mse(f, _at(f, dict(zip(names, sol.x)))), rel=1e-6)
    assert r.params['L1__thickness'] == pytest.approx(sol.x[names.index('L1__thickness')], abs=2e-4)


def test_multifit_sincos_objective_split_dof(rt_data):
    d, T = rt_data
    mf = MultiFitter(
        [{'name': 's0', 'config': _rt_cfg(thk=34.7, amp=3.9, delta_mode='sin_cos'), 'data': d, 'T_data': T},
         {'name': 's1', 'config': _rt_cfg(thk=35.3, amp=3.9, delta_mode='sin_cos'), 'data': d, 'T_data': T}],
        couplings=[{'param': 'S1__L1__oscillators_0__amp', 'to': 'S0__L1__oscillators_0__amp'}],
    )
    M = len(mf._vary_names(mf.params))
    n_E = 2 * 2 * d.psi.size
    n_T = 2 * int(np.isfinite(mf.fitters[0].T_data.T).sum())
    r = mf._residual_both(mf.params)
    rE, rT = [], []
    for k, f in enumerate(mf.fitters):
        _, res = f._forward(mf._sub_params(k, mf.params))
        a, b = f._wvase_residual_parts(res.psi, res.delta, res.T, res.depol)
        rE.append(a)
        rT.append(b)
    rE, rT = np.concatenate(rE), np.concatenate(rT)
    assert rE.size == n_E and rT.size == n_T
    dE, dT, dtot = _rt_dofs(n_E, n_T, M, split_m=True)
    assert np.sum(r ** 2) / dtot == pytest.approx(np.sum(rE ** 2) / dE + np.sum(rT ** 2) / dT, rel=1e-12)


def test_auto_thickness_refines_best_grid_points():
    """demo 從厚度 0 開始：厚度固定的格點 MSE 排序不可靠（Python 3.8 曾挑 26 nm、最後停在 28.8 nm），
    取 MSE 最低的 3 個格點放開厚度細修後，起始厚度要落在真值 40 nm"""
    import webapi
    from test_fit_regression import DATA, demo_job
    webapi.load_reflection(os.path.join(DATA, 'demo_R.dat'))
    webapi.load_transmission(os.path.join(DATA, 'demo_T.dat'))
    cfg = json.loads(json.dumps(demo_job('lmfit', thk=0)))
    d, T = webapi._prepare(cfg)
    m = copy.deepcopy(cfg['model'])
    m['layers'][1]['thickness'] = 10.0
    m['fit']['engine'] = 'wvase'
    out = thickness_scan(m, d, T, 1, 1.0, 2000.0, n=15, log=True, max_iter=8,
                         refine=3, refine_iter=30, refine_from='grid')
    assert out['best'] == pytest.approx(40.0, abs=0.5)
    assert out['best_mse'] < 1.5
    assert out['best_params']['L1__thickness'] == pytest.approx(out['best'])
    auto = webapi._auto_thickness(json.loads(json.dumps(demo_job('lmfit', thk=0))), d, T)
    assert auto[0][1] == pytest.approx(40.0, abs=0.5)
    with pytest.raises(ValueError):
        thickness_scan(m, d, T, 1, 1.0, 2000.0, n=3, max_iter=1, refine_from='bogus')


def test_grid_candidates_include_neighbours_of_best():
    """格點排序被捨入擾動、真正谷底那一格掉到第 4 名時，仍會因為是最低格點的鄰點被細修"""
    from ellipsometry.core.advanced import _grid_candidates
    # 26 nm（index 6）最低；真值附近的 44.7 nm（index 7）只排第 4
    mse = [71.4, 61.5, 59.3, 57.2, 50.5, 50.6, 50.0, 51.5, 583.9, 925.1]
    assert int(np.argsort(mse)[3]) == 7
    cand = _grid_candidates(mse, 3)
    assert cand == [6, 4, 5, 7]               # 前 3 名 + 最低格點的鄰點（5 已在內、補 7）
    assert _grid_candidates(mse, 0) == []
    assert _grid_candidates([np.nan, 2.0, np.nan], 3) == [1]   # 非有限值不當候選
    assert _grid_candidates([1.0, 2.0, 3.0], 3) == [0, 1, 2]   # 端點：只有一側鄰點
