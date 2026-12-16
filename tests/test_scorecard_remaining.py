"""外部評鑑剩餘項目：Hampel 載入重套、DE 預算、Global 多解、TOLO 被動性、假設 σ 提示"""
import json
import os
import sys
import warnings

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'webapp'))

import ellipsometry.core.fitter as fitter_mod  # noqa: E402
from ellipsometry.core.fitter import Fitter  # noqa: E402
from ellipsometry.core.generate import generate_data  # noqa: E402


def _cauchy_cfg(global_cfg=None):
    cfg = {'layers': [
        {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
        {'name': 'film', 'thickness': 100.0, 'fit_thickness': True, 'thickness_bounds': [1, 500],
         'material': {'model': 'cauchy', 'params': {'A': 1.5, 'B': 0.005, 'C': 0.0},
                      'fit': ['A'], 'bounds': {'A': [1.0, 3.0]}}},
        {'name': 'sub', 'material': 'Si', 'thickness': 'infinite'}],
        'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 10}}
    if global_cfg is not None:
        cfg['fit']['global'] = global_cfg
    return cfg


# ---------------------------------------------------------------- DE 預算

def test_de_budget_allows_many_generations(monkeypatch):
    """舊預算 100·n_vary 只夠 ~6 代；現在直接以代數控制（預設 40 代、族群 15）"""
    seen = {}
    real = fitter_mod.differential_evolution

    def spy(fn, bounds, **kw):
        seen.update(kw)
        kw['maxiter'] = 2                # 測試只要看參數，不真的跑完
        return real(fn, bounds, **kw)

    monkeypatch.setattr(fitter_mod, 'differential_evolution', spy)
    cfg = _cauchy_cfg({'method': 'de'})
    d, _ = generate_data(cfg, np.linspace(500, 900, 9), [70], seed=0)
    Fitter(cfg, d).fit(verbose=False)
    assert seen['popsize'] == 15 and seen['maxiter'] == 40

    seen.clear()
    cfg = _cauchy_cfg({'method': 'de', 'de_generations': 10, 'de_popsize': 8})
    Fitter(cfg, d).fit(verbose=False)
    assert seen['popsize'] == 8 and seen['maxiter'] == 10


def test_de_returns_population_best(monkeypatch):
    """回傳值必須是搜尋過程中最好的點（lmfit 版撞評估數上限時回傳最後一個試驗向量）"""
    best = {'s': np.inf}
    real_call = fitter_mod._DEObjective.__call__

    def rec(self, x):
        s = real_call(self, x)
        best['s'] = min(best['s'], s)
        return s

    monkeypatch.setattr(fitter_mod._DEObjective, '__call__', rec)
    cfg = _cauchy_cfg({'method': 'de', 'de_generations': 5})
    d, _ = generate_data(cfg, np.linspace(500, 900, 9), [70], seed=0)
    f = Fitter(cfg, d)
    names = f._vary_names(f.params)
    p, _ = f._global_search(f._residual_both, f._auto_finite_bounds(f.params.copy(), verbose=False),
                            None, False)
    r = f._residual_both(p)
    assert float(np.sum(r * r)) == pytest.approx(best['s'], rel=1e-9)
    assert len(names) == 2


# ---------------------------------------------------------------- Global 多解

def test_distinct_minima_picks_separated_near_equal_solutions():
    names, lo, hi = ['t', 'A'], [0.0, 1.0], [100.0, 3.0]
    res = [(1.00, {'t': 50.0, 'A': 2.0}),
           (1.02, {'t': 50.5, 'A': 2.01}),    # 同一谷底（差 < 5% 範圍）
           (1.05, {'t': 80.0, 'A': 2.0}),     # 另一個谷底
           (1.06, {'t': 80.4, 'A': 2.0}),     # 與上一個同谷
           (1.50, {'t': 10.0, 'A': 1.2})]     # MSE 差太多
    alt = Fitter._distinct_minima(res, names, lo, hi)
    assert len(alt) == 1
    assert alt[0]['mse'] == pytest.approx(1.05)
    assert alt[0]['differs'] == ['t']
    assert Fitter._distinct_minima(res[:1], names, lo, hi) == []
    assert Fitter._distinct_minima([], names, lo, hi) == []


def test_global_fit_result_has_alternatives_field():
    cfg = _cauchy_cfg({'method': 'grid', 'guesses': 2, 'iterations': 3})
    d, _ = generate_data(cfg, np.linspace(500, 900, 9), [70], seed=0)
    r = Fitter(cfg, d).fit(verbose=False)
    assert isinstance(r.global_alternatives, list)
    for a in r.global_alternatives:
        assert {'mse', 'params', 'differs'} <= set(a)


# ---------------------------------------------------------------- TOLO 被動性

def _tolo_cfg(blo, passivity=True):
    osc = {'type': 'tolo', 'amp': 1.0, 'elo': 3.0, 'blo': blo, 'en': 2.5, 'br': 0.1}
    return {'layers': [
        {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
        {'name': 't', 'thickness': 30.0, 'fit_thickness': False,
         'material': {'model': 'gen_osc', 'oscillators': [osc],
                      'params': {'e1_offset': 2.0,
                                 'oscillators': [{k: v for k, v in osc.items() if k != 'type'}]},
                      'fit': ['oscillators[0].blo'], 'bounds': {'oscillators[0].blo': [0.001, 2.0]}}},
        {'name': 'sub', 'material': 'Si', 'thickness': 'infinite'}],
        'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 5, 'tolo_passivity': passivity}}


def _tolo_fitter(blo, passivity=True):
    cfg = _tolo_cfg(blo, passivity)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        d, _ = generate_data(_tolo_cfg(0.12), np.linspace(600, 1600, 11), [70], seed=0)
        return Fitter(cfg, d)


def test_tolo_penalty_zero_when_passive_positive_when_violated():
    # 被動：Blo ≥ Bto(0.1) 且 Bto·Elo² (0.9) ≥ Blo·Eto² → Blo ≤ 0.144
    f = _tolo_fitter(0.12)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r_ok = f._residual_both(f.params)
        pen_ok = f._tolo_penalty(10)
        p_bad = f.params.copy()
        p_bad['L1__oscillators_0__blo'].value = 1.0          # Bto·Elo² < Blo·Eto²
        r_bad = f._residual_both(p_bad)
        pen_bad = f._tolo_penalty(10)
    assert pen_ok is not None and np.all(pen_ok == 0)
    assert pen_bad[1] > 0
    assert r_ok.size == r_bad.size                          # 殘差長度固定


def test_tolo_penalty_off_and_absent():
    f = _tolo_fitter(1.0, passivity=False)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        f._residual_both(f.params)
    assert f._tolo_penalty(10) is None
    cfg = _cauchy_cfg()
    d, _ = generate_data(cfg, np.linspace(500, 900, 9), [70], seed=0)
    g = Fitter(cfg, d)
    g._residual_both(g.params)
    assert g._tolo_penalty(10) is None


def test_tolo_fit_ends_passive():
    """從違反被動性的起點擬合，罰項把 Blo 推回被動區"""
    f = _tolo_fitter(1.0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = f.fit(verbose=False, compute_stats=False)
    blo = r.params['L1__oscillators_0__blo']
    assert blo * 2.5 ** 2 <= 0.1 * 3.0 ** 2 * 1.01      # Bto·Elo² ≥ Blo·Eto²（容許 1% 罰項殘留）


# ---------------------------------------------------------------- 假設 σ

def test_webapi_fit_flags_assumed_sigma(tmp_path):
    import webapi
    p = tmp_path / 'r.dat'
    rows = ['r', 'VASEmethod[test, no sigma]', 'Original[test]', 'nm']
    cfg = _cauchy_cfg()
    d, _ = generate_data(cfg, np.linspace(500, 900, 9), [70], seed=0)
    for i, w in enumerate(d.wavelength):
        rows.append(f'{w}\t70\t{d.psi[i, 0]}\t{d.delta[i, 0]}')
    p.write_text('\n'.join(rows) + '\n', encoding='utf-8')
    webapi.load_reflection(str(p))
    webapi.clear_transmission()
    job = {'model': {'layers': cfg['layers'], 'model_options': {'fit': [], 'bounds': {}},
                     'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 2,
                             'weighting': {'sigma_psi': 0.05, 'sigma_delta': 0.1}}},
           'angles': [], 'wavelength_range': [400, 1000], 'use_T': False}
    out = json.loads(webapi.fit(json.dumps(job)))
    assert out['sigma_assumed'] == {'psi': 0.05, 'delta': 0.1}
    assert 'global_alternatives' in out

    webapi.load_reflection(os.path.join(ROOT, 'webapp', 'demo_R.dat'))   # 有 σ 欄
    out2 = json.loads(webapi.fit(json.dumps(job)))
    assert out2['sigma_assumed'] is None


# ---------------------------------------------------------------- Hampel 載入重套（前端）

def test_project_load_reapplies_hampel():
    html = open(os.path.join(ROOT, 'webapp', 'index.html'), encoding='utf-8').read()
    i = html.index('async function loadProjectPayload')
    body = html[i:html.index('\nif ($(\'btnSaveProj\'))', i)]
    assert 'proj.hampel_applied' in body and 'applyHampel(' in body
    # 重套要在還原擬合結果快照之前（applyFilteredData 會清掉 lastRes）
    assert body.index('applyHampel(') < body.index('if (proj.lastRes)')
