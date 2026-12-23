"""2026-12-23 審查第 4–8 項的回歸測試（全部用合成資料）"""
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ellipsometry.core import autofit as af
from ellipsometry.core.fitter import Fitter
from ellipsometry.core.generate import generate_data
from ellipsometry.core.io import TransmissionData, align_transmission, fill_sigma_T
from ellipsometry.core.multifit import MultiFitter

ROOT = Path(__file__).resolve().parent.parent
AIR = {'name': 'air', 'material': 'air', 'thickness': 'infinite'}
WEIGHT = {'sigma_psi': 0.05, 'sigma_delta': 0.1, 'sigma_T': 0.005, 'T_weight_percent': 100}


def _cfg(material, thk, sub='Si', **film):
    return {'layers': [AIR, {'name': 'film', 'material': material, 'thickness': thk, 'coherent': True, **film},
                       {'name': 'sub', 'material': sub, 'thickness': 'infinite'}],
            'fit': {'target': 'both', 'weighting': WEIGHT, 'engine': 'wvase', 'max_iter': 60}}


def _data(cfg, step=10.0, seed=7):
    d, _ = generate_data(cfg, np.arange(300, 1001, step), [65, 70, 75], noise_psi=.05, noise_delta=.1,
                         include_T=False, seed=seed)
    return d


# ---- 第 4 項：Quick 絕緣體 -------------------------------------------------

@pytest.mark.parametrize('material, thk', [
    ('SiO2', 500.0),      # 舊版 173.5 nm（條紋階數對錯）
    ('TiO2', 300.0),      # 短波長會吸收，只有 UV pole 擬不出來
    ('TiO2', 900.0),      # 舊版 616 nm
])
def test_quick_insulator_finds_thickness_without_guess(material, thk):
    cfg = _cfg(material, thk)
    best = af.quick_autofit(cfg, _data(cfg), None, material='insulator')['candidates'][0]
    assert best['thickness'] == pytest.approx(thk, rel=0.02)


def test_quick_insulator_advises_full_when_residual_stays_large():
    cfg = _cfg('SiO2', 900.0)
    best = af.quick_autofit(cfg, _data(cfg), None, material='insulator')['candidates'][0]
    if best['mse'] > af.QUICK_RESCAN_MSE:
        assert best['light'] != 'green' and '改跑 Full' in best['advice']


# ---- 第 5 項：綠燈 ---------------------------------------------------------

def _cand(mse, file_sigma):
    return {'min_e2': 0.0, 'at_bounds': [], 'max_corr': 0.1, 'mse': mse, 'thickness': 40.0, 'file_sigma': file_sigma}


def test_green_light_needs_mse_near_one_when_file_has_sigma():
    assert af._judge(_cand(1.2, True), None, None)[0] == 'green'
    light, why = af._judge(_cand(3.0, True), None, None)
    assert light == 'yellow' and '明顯大於 1' in why[0] and '誤差棒不含模型' in why[0]
    # 檔案沒有逐點誤差：MSE 的絕對大小沒有意義，維持原本的門檻
    assert af._judge(_cand(3.0, False), None, None)[0] == 'green'
    assert af._judge(_cand(6.0, False), None, None)[0] == 'yellow'


def test_extra_variants_use_the_same_green_rule():
    cfg = _cfg('Au', 30.0)
    d = _data(cfg, 20.0)
    base = af.quick_autofit(cfg, d, None, material='metal')['candidates'][0]
    # 強迫補跑額外候選（門檻只看基準候選的 MSE）
    out = af.quick_extra_variants(cfg, d, None, {**base, 'mse': 50.0}, material='metal')
    assert out['candidates']
    assert all(c['file_sigma'] for c in out['candidates'])


# ---- 第 6 項：多樣品警告 ----------------------------------------------------

def test_multifit_reports_active_bounds():
    spec = {'model': 'cauchy', 'params': {'A': 1.45, 'B': 0.0, 'C': 0.0}, 'fit': ['A'], 'bounds': {'A': [1.3, 1.5]}}
    samples = []
    for k, t in enumerate((50.0, 90.0)):
        cfg = _cfg(spec, t, fit_thickness=True, thickness_bounds=[1, 500])
        truth = _cfg({'model': 'cauchy', 'params': {'A': 1.8, 'B': 0.0, 'C': 0.0}}, t)
        samples.append({'name': f's{k}', 'config': cfg, 'data': _data(truth, 25.0), 'T_data': None})
    r = MultiFitter(samples, [{'param': 'S1__L1__A', 'to': 'S0__L1__A'}]).fit(verbose=False)
    assert any('S0__L1__A' in w and 'upper bound' in w for w in r.warnings), r.warnings


# ---- 第 7 項：壞的 σ_T -----------------------------------------------------

def test_fill_sigma_T_only_touches_bad_points():
    s, n = fill_sigma_T([0.001, 0.0, 0.003, -1.0, np.nan, 0.002], np.ones(6, bool))
    assert n == 3
    np.testing.assert_allclose(s, [0.001, 0.002, 0.003, 0.002, 0.002, 0.002])
    assert fill_sigma_T([0.0, 0.0], np.ones(2, bool)) == (None, 2)


def test_one_bad_sigma_T_keeps_the_others():
    cfg = _cfg('SiO2', 40.0, sub='Al2O3', fit_thickness=True)
    d = _data(cfg, 25.0)
    sig = np.full(d.n_wavelength, 0.001)
    sig[3] = 0.0
    T = TransmissionData(wavelength=d.wavelength, T=np.full(d.n_wavelength, 0.8), sigma_T=sig)
    f = Fitter(cfg, d, T)
    np.testing.assert_allclose(f._sigma_T_eff(f._T_ok), 0.001)
    assert any('σ_T' in w for w in f.fit(verbose=False).warnings)
    # 波長不同要內插時，壞的 σ 不可以把旁邊的點拉小
    al = align_transmission(TransmissionData(wavelength=d.wavelength + 5, T=T.T, sigma_T=sig), d.wavelength)
    np.testing.assert_allclose(al.sigma_T[np.isfinite(al.T)], 0.001)


# ---- 網頁：JS σ_T 與化學式下標 ---------------------------------------------

def _node(code, *args):
    node = shutil.which('node')
    if not node:
        pytest.skip('需要 node')
    return json.loads(subprocess.run([node, '-e', code, *args], check=True, capture_output=True, encoding='utf-8').stdout)


def test_js_fill_sigma_T_matches_python():
    sig, T = [0.001, 0.0, 0.003, -1.0, 0.002], [0.5] * 5
    out = _node("global.self = global; eval(require('fs').readFileSync(process.argv[1], 'utf8'));"
                "console.log(JSON.stringify(EFCore.fillSigmaT(...JSON.parse(process.argv[2]))));",
                str(ROOT / 'webapp' / 'core.js'), json.dumps([sig, T]))
    s, n = fill_sigma_T(sig, np.ones(5, bool))
    assert out['nBad'] == n
    np.testing.assert_allclose(out['sig'], s)


def test_chem_subscripts():
    html = (ROOT / 'webapp' / 'index.html').read_text(encoding='utf-8')
    src = re.search(r"const ELEMENTS = .*?\nfunction chem\(s\) \{.*?\n\}\n", html, re.S).group(0)
    cases = {'Al2O3': 'Al₂O₃', 'SiO2': 'SiO₂', 'Al2O3_Palik': 'Al₂O₃_Palik', 'SiO2_thermal': 'SiO₂_thermal',
             'TiO2 · 厚度 nm': 'TiO₂ · 厚度 nm', 'Y3Al5O12': 'Y₃Al₅O₁₂', 'Si3N4': 'Si₃N₄',
             # 不是化學式的不動
             'Glass_BK7': 'Glass_BK7', 'S1': 'S1', 'L1': 'L1', 'NbN15': 'NbN15', 'Au_JC': 'Au_JC', '膜1': '膜1',
             'HC3': 'HC3', 'MgO': 'MgO'}
    out = _node(src + "console.log(JSON.stringify(JSON.parse(process.argv[1]).map(chem)));", json.dumps(list(cases)))
    assert out == list(cases.values())


# ---- 帶目前參數改跑 Full ------------------------------------------------------

def test_seed_thickness_adds_a_start_without_narrowing_the_scan():
    grid = [5, 10, 20, 40]
    o = dict(af.FULL_DEFAULTS)
    assert af._thk_grid(grid, o) == grid
    assert af._thk_grid(grid, {**o, 'seed_thickness': 173.5}) == [5, 10, 20, 40, 173.5]
    assert af._thk_grid(grid, {**o, 'seed_thickness': 20.1}) == grid            # 已經有差不多的起點
    assert af._thk_grid(grid, {**o, 'thickness_guess': 100, 'seed_thickness': 30}) == [30, 60, 100, 160]


def test_full_recovers_from_a_wrong_carried_thickness():
    """Quick 的厚度錯（173.5 nm）時帶過去，Full 仍要找到 500 nm"""
    cfg = _cfg('SiO2', 500.0)
    out = af.staged_autofit(cfg, _data(cfg), None, kind='dielectric', opts={'seed_thickness': 173.5})
    best = next((c for c in out['candidates'] if c.get('recommended')), out['candidates'][0])
    assert best['thickness'] == pytest.approx(500.0, rel=0.02)
