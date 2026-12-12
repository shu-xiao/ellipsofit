"""ellipsofit 擬合核心回歸測試（2026-12-12 修正「開始擬合讓 MSE 變差」）

範例資料 = webapp/demo_R.dat、demo_T.dat（index.html 的 DEMO / DEMO_T：0.5 mm 藍寶石上 40 nm 吸收膜，模擬 R + T）。
EF_SRC / EF_DATA 可改指向解開的 pylib.json 與資料目錄（用來測 Artifact 裡的核心）；預設是這個 repo。
"""
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.environ.get('EF_SRC', ROOT)
DATA = os.environ.get('EF_DATA', os.path.join(ROOT, 'webapp'))
sys.path.insert(0, SRC)
sys.path.insert(0, os.path.join(SRC, 'webapp'))
os.chdir(SRC)
import webapi  # noqa: E402
from ellipsometry.core.wvase_fit import wvase_lm  # noqa: E402

OSC = {'drude': ['amp', 'br'], 'lorentz': ['amp', 'en', 'br']}


def demo_job(engine='wvase', thk=30.0, max_iter=50, glob=None):
    """與 index.html buildConfig() 對範例模型 dlFilm('吸收膜', 30) + Al2O3 0.5 mm 產生的設定相同"""
    oscs = [{'type': 'drude', 'amp': 30.0, 'br': 0.5},
            {'type': 'lorentz', 'amp': 3.0, 'en': 2.5, 'br': 1.5},
            {'type': 'lorentz', 'amp': 3.0, 'en': 6.0, 'br': 3.0}]
    bnd = {'e1_offset': [-20, 50],
           'oscillators[0].amp': [0, 1e4], 'oscillators[0].br': [0.001, 20],
           'oscillators[1].amp': [0, 1e4], 'oscillators[1].en': [0.05, 30], 'oscillators[1].br': [0.01, 20],
           'oscillators[2].amp': [0, 1e4], 'oscillators[2].en': [0.05, 30], 'oscillators[2].br': [0.01, 20]}
    mat = {'model': 'gen_osc', 'layer': {'e1_offset': 2.0, 'egap': 0, 'poles': {}}, 'oscillators': oscs,
           'params': {'e1_offset': 2.0, 'poles': {},
                      'oscillators': [{k: v for k, v in o.items() if k != 'type'} for o in oscs]},
           'fit': list(bnd), 'bounds': bnd}
    cfg = {'layers': [{'name': '環境', 'material': 'air', 'thickness': 'infinite'},
                      {'name': '吸收膜', 'material': mat, 'thickness': thk, 'coherent': True,
                       'fit_thickness': True, 'thickness_bounds': [0, 2000]},
                      {'name': '基板', 'material': 'Al2O3', 'thickness': 0.5e6, 'coherent': False,
                       'fit_thickness': False}],
           'model_options': {'angle_offset': 0, 'thickness_nonuniformity': 0, 'backside_reflections': 0,
                             'fit': [], 'bounds': {}},
           'fit': {'target': 'both', 'engine': engine, 'max_iter': max_iter,
                   'weighting': {'sigma_psi': 0.05, 'sigma_delta': 0.1, 'sigma_T': 0.005}}}
    if glob:
        cfg['fit']['global'] = glob
    return {'model': cfg, 'angles': [65, 70, 75], 'wavelength_range': [300, 2000], 'use_T': True}


@pytest.fixture(scope='module', autouse=True)
def load_demo():
    webapi.load_reflection(os.path.join(DATA, 'demo_R.dat'))
    webapi.load_transmission(os.path.join(DATA, 'demo_T.dat'))


def run(fn, job):
    return json.loads(getattr(webapi, fn)(json.dumps(job)))


@pytest.mark.parametrize('engine', ['wvase', 'lmfit'])
def test_fit_lowers_mse_from_start(engine):
    job = demo_job(engine)
    start = run('simulate', job)['mse']
    r = run('fit', job)
    assert r['mse_start'] == pytest.approx(start, rel=1e-9)
    assert r['mse'] < r['mse_start']
    # MSE0 是擬合結果在 M = 0 的 MSE，不是起點；永遠 ≤ MSE
    assert r['mse0'] <= r['mse']


def test_wvase_engine_reaches_true_film():
    r = run('fit', demo_job('wvase'))
    assert r['mse'] < 1.5
    assert r['params']['L1__thickness'] == pytest.approx(40.0, abs=0.5)
    assert r['params']['L1__thickness'] > 1.0          # 舊版：一步夾到 0 nm


def test_engines_share_mse_definition():
    """同一組參數，兩個引擎的設定算出的 MSE 相同（MSE 與引擎無關）"""
    r = run('fit', demo_job('wvase'))
    job_l = demo_job('lmfit')
    mat = job_l['model']['layers'][1]['material']
    p = r['params']
    job_l['model']['layers'][1]['thickness'] = p['L1__thickness']
    mat['layer']['e1_offset'] = mat['params']['e1_offset'] = p['L1__e1_offset']
    for j, o in enumerate(mat['oscillators']):
        for k in OSC[o['type']]:
            o[k] = mat['params']['oscillators'][j][k] = p[f'L1__oscillators_{j}__{k}']
    assert run('simulate', job_l)['mse'] == pytest.approx(r['mse'], rel=1e-6)
    assert run('simulate', demo_job('wvase'))['mse'] == pytest.approx(run('simulate', demo_job('lmfit'))['mse'])


@pytest.mark.parametrize('engine', ['wvase', 'lmfit'])
def test_auto_thickness(engine):
    r = run('fit', demo_job(engine, thk=0))
    assert r['mse'] < 1.5
    assert r['params']['L1__thickness'] == pytest.approx(40.0, abs=0.5)


def test_global_random_not_worse_than_local():
    r = run('fit', demo_job('wvase', glob={'method': 'random', 'n_random': 20}))
    assert r['mse'] < r['mse_start']
    assert r['mse'] < 1.5


# ---------- wvase_lm 單元測試 ----------

def _quad(center, scale):
    center, scale = np.asarray(center, float), np.asarray(scale, float)
    return lambda x: (np.asarray(x) - center) / scale


def test_lm_never_worse_than_start():
    rng = np.random.default_rng(0)
    for _ in range(20):
        c = rng.uniform(-5, 5, 3)
        f = lambda x, c=c: np.concatenate([np.sin(x - c), 0.1 * (x - c) ** 3])
        x0 = rng.uniform(-5, 5, 3)
        r0 = np.sqrt(np.sum(f(x0) ** 2) / max(f(x0).size - 3, 1))
        res = wvase_lm(f, x0, -6 * np.ones(3), 6 * np.ones(3), max_iter=30)
        assert res.mse <= r0 + 1e-12


def test_lm_does_not_slam_to_bound():
    """最小值在界外很遠：每一步只走到離界 90%，不會一步落在界上"""
    f = _quad([-100.0], [1.0])
    res = wvase_lm(f, [10.0], [0.0], [50.0], max_iter=1)
    assert 0.0 < res.x[0] < 10.0
    res = wvase_lm(f, [10.0], [0.0], [50.0], max_iter=200, delta_mse=0)
    assert res.x[0] == pytest.approx(0.0, abs=1e-6)   # 多次迭代後仍可逼近界


def test_lm_starts_on_bound_and_leaves_it():
    """起點在界上、梯度往界內：參數要能離開（舊 lmfit 的 sin 轉換在界上導數為 0）"""
    f = _quad([3.0, 1.0], [1.0, 1.0])
    res = wvase_lm(f, [0.0, 0.0], [0.0, 0.0], [10.0, 10.0], max_iter=50)
    assert res.x == pytest.approx([3.0, 1.0], abs=1e-3)


def test_lm_pinned_param_stays_on_bound():
    """起點在界上、梯度往界外：這個參數固定在界上，其餘照常擬合"""
    f = _quad([-5.0, 2.0], [1.0, 1.0])
    res = wvase_lm(f, [0.0, 0.0], [0.0, -10.0], [10.0, 10.0], max_iter=50)
    assert res.x[0] == 0.0
    assert res.x[1] == pytest.approx(2.0, abs=1e-3)


def test_delta_mse_needs_consecutive_iterations():
    f = _quad([1.0, 2.0], [1.0, 1.0])
    res = wvase_lm(f, [5.0, 5.0], [-10, -10], [10, 10], max_iter=50, patience=3)
    assert res.reason in ('delta_mse', 'min_mse', 'no_improvement')
    assert res.x == pytest.approx([1.0, 2.0], abs=1e-3)
