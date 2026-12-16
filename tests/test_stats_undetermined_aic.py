"""fitter 統計三項修正（快測試；Monte Carlo 覆蓋率在 test_error_bar_coverage.py，每晚跑）

1. 誤差棒：FOM90 保留 WVASE 定義（加權或有 T 時偏小，畫面標出來）；統計誤差 stat90 依實際權重推算，
   加權時也和實際散布一致；含自相關版 stat90_ar1 的 ρ 扣掉樣本 lag-1 自相關的小樣本偏差。
2. 參數退化（J 的某些方向沒資訊）：FOM90／stat90 回傳 NaN 並列進 params_undetermined（無法決定），
   不再是 0；報告單位換算後也是 NaN（Python 與 core.js 一致）。
3. AIC：橢偏、穿透 T 各自的雜訊尺度（fit_aic），多一個沒用的參數 ΔAIC ≈ +1（懲罰 2）；
   舊式 (MSE_E² + MSE_T²)·(N−k) 在 R+T 時每個參數的有效懲罰約 5–6。沒有 T 時與舊式相同。
"""
import json
import math
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ellipsometry.core.autofit import _aic  # noqa: E402
from ellipsometry.core.fitter import (Fitter, ar1_rho_unbiased, fit_aic,  # noqa: E402
                                      residual_autocorrelation, statistical_errors)
from ellipsometry.core.generate import generate_data  # noqa: E402
from ellipsometry.core.param_display import param_rows, propagate  # noqa: E402
from ellipsometry.core.wvase_fit import gauss_newton_inverse, wvase_statistics  # noqa: E402
from test_stat_errors import ANG, NOISE, WL, metal_cfg  # noqa: E402


# ---------------------------------------------------------------------------
# 2. 無法決定（退化）
# ---------------------------------------------------------------------------

def _rand_J(m=60, n=3, seed=0):
    return np.random.default_rng(seed).normal(size=(m, n)) * np.array([1.0, 1e-3, 50.0])[:n]


def test_gauss_newton_inverse_full_rank_matches_inverse():
    J = _rand_J()
    C, und = gauss_newton_inverse(J)
    assert not und.any()
    np.testing.assert_allclose(C, np.linalg.inv(J.T @ J), rtol=1e-10)


def test_gauss_newton_inverse_zero_column_is_undetermined():
    J = np.c_[_rand_J(), np.zeros(60)]
    C, und = gauss_newton_inverse(J)
    assert und.tolist() == [False, False, False, True]
    assert np.all(np.isnan(C[3])) and np.all(np.isnan(C[:, 3]))
    np.testing.assert_allclose(C[:3, :3], np.linalg.inv(J[:, :3].T @ J[:, :3]), rtol=1e-10)


def test_gauss_newton_inverse_duplicate_columns_are_undetermined():
    J0 = _rand_J()
    J = np.c_[J0, 2.0 * J0[:, 0]]          # 第 0 與第 3 個參數只有組合可決定
    C, und = gauss_newton_inverse(J)
    assert und.tolist() == [True, False, False, True]
    assert np.all(np.isfinite(C[1:3, 1:3]))


def test_wvase_statistics_degenerate_gives_nan_not_zero():
    J = np.c_[_rand_J(), np.zeros(60)]
    st = wvase_statistics(None, np.ones(4), [-np.inf] * 4, [np.inf] * 4, 1.3, J=J)
    assert st['singular'] and st['undetermined'].tolist() == [False, False, False, True]
    assert np.isnan(st['fom90'][3]) and np.isnan(st['stderr'][3])
    assert np.all(np.isfinite(st['fom90'][:3])) and np.all(st['fom90'][:3] > 0)


def test_statistical_errors_degenerate_gives_nan_not_zero():
    rng = np.random.default_rng(1)
    J = np.c_[_rand_J(), np.zeros(60)]
    u0 = rng.normal(size=60)
    se = statistical_errors(None, np.ones(4), [-np.inf] * 4, [np.inf] * 4, np.ones(60),
                            np.zeros(60, dtype=int), 4, u0=u0, J=J,
                            series=np.zeros(60, dtype=int), order=np.arange(60.0))
    assert se['undetermined'].tolist() == [False, False, False, True]
    assert np.isnan(se['stat90'][3]) and np.isnan(se['stat90_ar1'][3])
    assert np.all(np.isfinite(se['stat90'][:3])) and np.all(se['stat90'][:3] > 0)
    assert np.all(np.isfinite(se['stat90_ar1'][:3]))


def _dead_osc_cfg():
    """第二個 Lorentz 振幅固定 0 → 它的位置、寬度完全不影響資料（舊版顯示 ± 0）"""
    c = metal_cfg(20.0)
    m = c['layers'][1]['material']
    m['oscillators'][1]['amp'] = 0.0
    m['params']['oscillators'][1]['amp'] = 0.0
    m['fit'] = ['oscillators[0].amp', 'oscillators[0].br', 'oscillators[1].en', 'oscillators[1].br']
    m['bounds'] = {'oscillators[0].amp': [1, 500], 'oscillators[0].br': [0.01, 10],
                   'oscillators[1].en': [0.5, 8], 'oscillators[1].br': [0.1, 10]}
    return c


@pytest.mark.parametrize('with_T', [False, True])
def test_fit_dead_oscillator_reported_undetermined(with_T):
    c = _dead_osc_cfg()
    d, T = generate_data(c, WL, ANG, include_T=with_T, seed=3,
                         **{k: v for k, v in NOISE.items() if with_T or k != 'noise_T'})
    r = Fitter(_dead_osc_cfg(), d, T if with_T else None).fit(verbose=False)
    dead = ['L1__oscillators_1__en', 'L1__oscillators_1__br']
    assert sorted(r.params_undetermined) == sorted(dead)
    for n in dead:
        assert math.isnan(r.params_fom90[n]) and math.isnan(r.params_stat90[n])
        assert math.isnan(r.params_stat90_ar1[n])
    for n in ('L1__thickness', 'L1__oscillators_0__amp', 'L1__oscillators_0__br'):
        assert 0 < r.params_fom90[n] < np.inf and 0 < r.params_stat90[n] < np.inf


def test_webapi_fit_lists_undetermined():
    sys.path.insert(0, os.path.join(ROOT, 'webapp'))
    import webapi
    from ellipsometry.core.fitter import Fitter as F
    c = _dead_osc_cfg()
    d, _ = generate_data(c, WL, ANG, seed=3, noise_psi=0.05, noise_delta=0.1)
    r = F(_dead_osc_cfg(), d, None).fit(verbose=False)
    out = json.loads(json.dumps(webapi._clean({'fom90': r.params_fom90, 'undetermined': r.params_undetermined})))
    assert out['fom90']['L1__oscillators_1__en'] is None           # NaN → null（JSON 安全）
    assert 'L1__oscillators_1__en' in out['undetermined']           # 畫面靠這個顯示「無法決定」


def test_propagate_nan_error_gives_nan():
    assert math.isnan(propagate({'a': 1.0, 'b': 2.0}, {'a': float('nan'), 'b': 1.0}, None, None))
    # 換算量和無法決定的參數無關（J = 0）→ 不受影響
    assert propagate({'a': 0.0, 'b': 2.0}, {'a': float('nan'), 'b': 1.0}, None, None) == pytest.approx(2.0)


@pytest.mark.skipif(shutil.which('node') is None, reason='需要 node')
def test_js_report_rows_nan_matches_python(tmp_path):
    """報告單位：Drude 振幅無法決定 → ωp、ρ 等換算量也是無法決定（core.js 與 Python 一致）"""
    from test_param_display import CORR, FOM, PARAMS, START, STAT, VARY, _layers
    und = 'L1__oscillators_0__amp'
    fom = dict(FOM, **{und: float('nan')})
    stat = dict(STAT, **{und: float('nan')})
    py = param_rows(_layers(), PARAMS, VARY, {'fom90': fom, 'stat90': stat}, CORR, VARY, 'report', START)
    runner = r"""
const fs = require('fs');
global.self = global;
eval(fs.readFileSync(process.argv[2], 'utf8'));
const inp = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
inp.fom[inp.und] = NaN; inp.stat[inp.und] = NaN;
const rows = EFCore.paramRows(inp.layers, {params: inp.params, vary: inp.vary, correlation: inp.corr, corr_names: inp.vary, start: inp.start}, 'report', {fom90: inp.fom, stat90: inp.stat});
fs.writeFileSync(process.argv[4], JSON.stringify(rows, (k, v) => (typeof v === 'number' && Number.isNaN(v)) ? 'NaN' : v));
"""
    inp = {'layers': _layers(), 'params': PARAMS, 'vary': VARY, 'corr': CORR, 'fom': FOM, 'stat': STAT,
           'start': START, 'und': und}
    (tmp_path / 'in.json').write_text(json.dumps(inp, ensure_ascii=False), encoding='utf-8')
    (tmp_path / 'run.js').write_text(runner, encoding='utf-8')
    subprocess.run(['node', str(tmp_path / 'run.js'), os.path.join(ROOT, 'webapp', 'core.js'),
                    str(tmp_path / 'in.json'), str(tmp_path / 'out.json')], check=True, timeout=60)
    js = json.loads((tmp_path / 'out.json').read_text(encoding='utf-8'))
    assert [r['key'] for r in js] == [r['key'] for r in py]
    n_nan = 0
    for a, b in zip(js, py):
        for e in ('fom90', 'stat90'):
            ea, eb = a['err'][e], b['err'][e]
            if eb is not None and math.isnan(eb):
                assert ea == 'NaN', (a['key'], e, ea)
                n_nan += 1
            else:
                assert ea != 'NaN', (a['key'], e)
    assert n_nan >= 4      # ωp 等 Drude 換算量（兩個誤差欄）


# ---------------------------------------------------------------------------
# 3. AIC
# ---------------------------------------------------------------------------

def _old_aic(n, k, mse):
    rss = mse * mse * max(n - k, 1)
    return n * np.log(rss / n) + 2 * k


def test_fit_aic_single_group_equals_old_formula():
    n, k, rss = 1026, 4, 1100.0
    mse = math.sqrt(rss / (n - k))
    assert fit_aic([(n, rss)], k) == pytest.approx(_old_aic(n, k, mse), rel=1e-12)


def test_fit_aic_penalty_is_two_per_param_with_T():
    g = [(1026, 1020.0), (171, 168.0)]
    assert fit_aic(g, 5) - fit_aic(g, 4) == pytest.approx(2.0)
    # 舊式（MSE_E² + MSE_T²，各除以自己的 N−k）同樣 RSS 下每個參數懲罰遠大於 2
    def old(k):
        mse = math.sqrt(1020.0 / (1026 - k) + 168.0 / (171 - k))
        return _old_aic(1026 + 171, k, mse)
    assert old(5) - old(4) > 4.0


def test_fit_aic_T_weight_scale_cancels_in_differences():
    a = fit_aic([(1026, 1020.0), (171, 168.0)], 4) - fit_aic([(1026, 1000.0), (171, 160.0)], 5)
    b = fit_aic([(1026, 1020.0), (171, 0.04 * 168.0)], 4) - fit_aic([(1026, 1000.0), (171, 0.04 * 160.0)], 5)
    assert a == pytest.approx(b, abs=1e-9)


def _extra_param_cfg():
    c = metal_cfg(20.0)
    m = c['layers'][1]['material']
    m['fit'] = m['fit'] + ['oscillators[1].en']
    m['bounds']['oscillators[1].en'] = [1.0, 8.0]
    return c


def test_superfluous_param_daic_with_T_is_about_one():
    """真值模型 vs 多放一個不需要的參數：ΔAIC 的期望值 = 2 − E[χ²₁] = +1；舊式約 +4.5"""
    new, old = [], []
    for s in range(8):
        d, T = generate_data(metal_cfg(20.0), WL, ANG, include_T=True, seed=200 + s, **NOISE)
        r1 = Fitter(metal_cfg(20.0), d, T).fit(verbose=False)
        r2 = Fitter(_extra_param_cfg(), d, T).fit(verbose=False)
        new.append(_aic(r2) - _aic(r1))
        old.append(_old_aic(r2.n_data, r2.n_param, r2.mse) - _old_aic(r1.n_data, r1.n_param, r1.mse))
    assert -1.0 < np.mean(new) < 2.5, new
    assert np.mean(old) > 3.5, old       # 舊式的偏差（確認這個測試抓得到）


def test_fit_aic_without_T_matches_old_formula():
    d, _ = generate_data(metal_cfg(20.0), WL, ANG, seed=5, noise_psi=0.05, noise_delta=0.1)
    r = Fitter(metal_cfg(20.0), d, None).fit(verbose=False)
    assert r.aic == pytest.approx(_old_aic(r.n_data, r.n_param, r.mse), rel=1e-9)
    assert _aic(r) == r.aic


# ---------------------------------------------------------------------------
# 1. 誤差棒
# ---------------------------------------------------------------------------

def _ar1_series(rng, n, rho):
    e = rng.normal(0, math.sqrt(1 - rho * rho), n)
    x = np.empty(n)
    x[0] = rng.normal()
    for i in range(1, n):
        x[i] = rho * x[i - 1] + e[i]
    return x


def test_ar1_rho_unbiased_removes_small_sample_bias():
    rng = np.random.default_rng(7)
    raw, fixed = [], []
    for _ in range(600):
        x = _ar1_series(rng, 171, 0.7)
        raw.append(residual_autocorrelation(x)[0])
        fixed.append(ar1_rho_unbiased(x))
    assert np.mean(raw) < 0.69                       # 樣本 lag-1 自相關偏低
    assert np.mean(fixed) == pytest.approx(0.7, abs=0.006)


def test_stat90_matches_scatter_with_angle_weights():
    """角度權重不等時，WVASE FOM90 偏小；stat90 依實際權重推算，和 Monte Carlo 散布一致"""
    vals, fom, stat = [], [], []
    for s in range(60):
        d, _ = generate_data(metal_cfg(), WL, ANG, seed=300 + s, noise_psi=0.05, noise_delta=0.1)
        c = metal_cfg()
        c['layers'][1]['thickness'] = 21.0
        c['fit']['weighting']['angle_weights'] = {65.0: 1.0, 70.0: 4.0, 75.0: 0.25}
        r = Fitter(c, d, None).fit(verbose=False)
        names = list(r.params_fom90)
        vals.append([r.params[k] for k in names])
        fom.append([r.params_fom90[k] for k in names])
        stat.append([r.params_stat90[k] for k in names])
    actual = 1.645 * np.std(vals, axis=0, ddof=1)
    ratio_stat = np.mean(stat, axis=0) / actual
    ratio_fom = np.mean(fom, axis=0) / actual
    assert np.all((ratio_stat > 0.8) & (ratio_stat < 1.25)), dict(zip(names, ratio_stat))
    assert np.all(ratio_fom < np.mean(stat, axis=0) / actual), dict(zip(names, ratio_fom))
