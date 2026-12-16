"""code-review 修正：讀檔邊界情況、R+T 目標函數、自相關修正誤差、多樣品自動起始厚度"""
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'webapp'))

import ellipsometry.core.io as eio  # noqa: E402
from ellipsometry.core.fitter import (  # noqa: E402
    Fitter, _combine_rt_residuals, _rt_dofs, statistical_errors)
from ellipsometry.core.io import TransmissionData  # noqa: E402


# ---------------------------------------------------------------- 讀檔

@pytest.mark.parametrize('use_pandas', [True, False])
def test_transmission_header_shorter_than_data(tmp_path, monkeypatch, use_pandas):
    """表頭「nm T」配三欄資料：第 0 欄仍是波長，第 3 欄是 σ（pandas 與 Pyodide 無 pandas 路徑一致）"""
    if not use_pandas:
        monkeypatch.setattr(eio, 'pd', None)
    elif eio.pd is None:
        pytest.skip('沒有 pandas')
    f = tmp_path / 't.dat'
    f.write_text('nm T\n400 0.50 0.01\n500 0.60 0.01\n600 0.70 0.01\n', encoding='utf-8')
    t = eio.read_transmission(f)
    np.testing.assert_allclose(t.wavelength, [400, 500, 600])
    np.testing.assert_allclose(t.T, [0.5, 0.6, 0.7])
    np.testing.assert_allclose(t.sigma_T, [0.01, 0.01, 0.01])


def test_long_format_inline_comment(tmp_path):
    f = tmp_path / 'long.dat'
    f.write_text('% AOI = 70\n400 20 100 % note\n500 21 101 # note\n', encoding='utf-8')
    d = eio.read_reflection(f)
    np.testing.assert_allclose(d.psi[:, 0], [20, 21])


def test_write_transmission_roundtrip_sigma(tmp_path):
    T = TransmissionData(wavelength=np.array([400., 500.]), T=np.array([0.5, 0.6]),
                         sigma_T=np.array([0.002, 0.003]))
    p = tmp_path / 't.dat'
    eio.write_transmission(p, T)
    back = eio.read_transmission(p)
    np.testing.assert_allclose(back.T, T.T)          # 分數，不是 %
    np.testing.assert_allclose(back.sigma_T, T.sigma_T)


# ---------------------------------------------------------------- R+T 自由度

def test_rt_dofs_split_and_wvase():
    # WVASE 定義：兩組各扣完整 M
    assert _rt_dofs(1026, 15, 12, split_m=False) == (1014, 3, 1029)
    # 目標函數：M 依點數比例分攤，總和 = N − M
    dE, dT, dtot = _rt_dofs(1026, 15, 12, split_m=True)
    assert dE + dT == pytest.approx(dtot)
    assert dT > 14            # 不會被夾到 1
    # 預設（給 FOM / profile 用）仍是 WVASE 定義
    r = _combine_rt_residuals(np.ones(1026), np.ones(15), 12)
    assert r[-1] == pytest.approx(np.sqrt(1029 / 3))


# ---------------------------------------------------------------- 自相關修正誤差

def _ar1_series(n, rho, rng):
    e = rng.normal(size=n)
    x = np.empty(n)
    x[0] = e[0] / np.sqrt(1 - rho ** 2)
    for i in range(1, n):
        x[i] = rho * x[i - 1] + e[i]
    return x


def test_ar1_errors_inflate_mean_estimate():
    """估計平均值：AR(1) ρ 時 Var(mean) ≈ v/n·(1+ρ)/(1−ρ)，修正因子 ≈ √((1+ρ)/(1−ρ))"""
    rng = np.random.default_rng(1)
    rho, n = 0.8, 4000
    u = _ar1_series(n, rho, rng)
    J = np.ones((n, 1))
    out = statistical_errors(None, np.zeros(1), [-np.inf], [np.inf], np.ones(n), np.zeros(n, int), 1,
                             u0=u, J=J, series=np.zeros(n, int), order=np.arange(n, dtype=float))
    ratio = out['stat90_ar1'][0] / out['stat90'][0]
    assert ratio == pytest.approx(np.sqrt((1 + rho) / (1 - rho)), rel=0.12)
    assert out['rho'][0] == pytest.approx(rho, abs=0.05)


def test_ar1_errors_equal_plain_for_white_noise_order_shuffled():
    """白雜訊（ρ≈0）時與一般統計誤差幾乎相同；序列順序用 order 排，不依陣列位置"""
    rng = np.random.default_rng(2)
    n = 3000
    u = rng.normal(size=n)
    J = np.column_stack([np.ones(n), np.linspace(-1, 1, n)])
    perm = rng.permutation(n)
    out = statistical_errors(None, np.zeros(2), [-np.inf] * 2, [np.inf] * 2, np.ones(n), np.zeros(n, int), 2,
                             u0=u[perm], J=J[perm], series=np.zeros(n, int), order=np.arange(n, dtype=float)[perm])
    np.testing.assert_allclose(out['stat90_ar1'], out['stat90'], rtol=0.1)


def _cauchy_cfg():
    return {'layers': [
        {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
        {'name': 'film', 'thickness': 100.0, 'fit_thickness': True, 'thickness_bounds': [1, 500],
         'material': {'model': 'cauchy', 'params': {'A': 1.5, 'B': 0.005, 'C': 0.0},
                      'fit': ['A'], 'bounds': {'A': [1.0, 3.0]}}},
        {'name': 'sub', 'material': 'Si', 'thickness': 'infinite'}],
        'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 20}}


def test_fit_reports_ar1_errors_and_wvase_mse_unchanged():
    from ellipsometry.core.generate import generate_data
    cfg = _cauchy_cfg()
    wl = np.linspace(400, 1000, 61)
    d, _ = generate_data(cfg, wl, [65, 70, 75], noise_psi=0.02, noise_delta=0.05, seed=3)
    f = Fitter(cfg, d)
    r = f.fit(verbose=False)
    assert set(r.params_stat90_ar1) == set(r.params_stat90)
    assert all(np.isfinite(v) and v > 0 for v in r.params_stat90_ar1.values())
    # 回報的 MSE 仍是 WVASE 定義
    mse = f._compute_wvase_mse(r.psi_fit, r.delta_fit, None, r.n_param)
    assert r.mse == pytest.approx(mse)


def test_point_by_point_silent_when_not_verbose(capsys):
    from ellipsometry.core.generate import generate_data
    cfg = _cauchy_cfg()
    d, _ = generate_data(cfg, np.linspace(500, 900, 9), [70], seed=0)
    f = Fitter(cfg, d)
    f._extract_eps_per_angle()
    assert '[point-by-point]' not in capsys.readouterr().out


# ---------------------------------------------------------------- 多樣品自動起始厚度

def test_multi_fit_auto_thickness(tmp_path):
    webapi = pytest.importorskip('webapi')
    sys.path.insert(0, os.path.join(ROOT, 'tests'))
    from test_webapi_multi import _model
    files = {}
    for thk, nm in [(40, 'a'), (80, 'b')]:
        g = json.loads(webapi.generate(json.dumps({'model': _model(thk)}), json.dumps(
            {'wmin': 300, 'wmax': 1500, 'step': 25, 'angles': [65, 70, 75], 'noise_psi': 0.02,
             'noise_delta': 0.05, 'seed': thk})))
        p = tmp_path / f'{nm}_R.dat'
        p.write_text(g['R_text'], encoding='utf-8')
        files[nm] = str(p)
    webapi.load_reflection(files['a'])
    webapi.load_sample('B2', files['b'], 'R')
    m = _model(0)                      # 厚度 0 = 自動
    cfg = {'model': m, 'angles': [65, 70, 75], 'wavelength_range': [300, 1500], 'use_T': False,
           'main_name': 'A', 'samples': [{'name': 'B2', 'thk': {'1': 70}}]}
    r = json.loads(webapi.multi_fit(json.dumps(cfg), None))
    assert r['auto_thickness'] and r['auto_thickness'][0]['layer'] == 1
    assert r['params']['S0__L1__thickness'] == pytest.approx(40, abs=1.0)
    assert set(r['stat90_ar1']) == set(r['stat90'])
