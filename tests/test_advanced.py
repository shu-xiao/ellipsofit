"""進階分析（ellipsometry.core.advanced）：用已知答案的模擬資料檢查"""
import copy
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'webapp'))

import numpy as np
import pytest

from ellipsometry.core import advanced as adv
from ellipsometry.core.generate import generate_data

WL = np.arange(400, 1001, 10.0)
AIR = {'name': 'air', 'material': 'air', 'thickness': 'infinite'}
SI = {'name': 'sub', 'material': 'Si', 'thickness': 'infinite'}


def _cauchy(A=1.5, B=0.005, fit=('A', 'B')):
    return {'model': 'cauchy', 'params': {'A': A, 'B': B, 'C': 0.0}, 'fit': list(fit),
            'bounds': {'A': [1.2, 2.2], 'B': [0.0, 0.05]}}


def _cfg(thk, A=1.5, B=0.005, fit_thk=True):
    return {'layers': [AIR, {'name': 'film', 'material': _cauchy(A, B), 'thickness': thk,
                             'coherent': True, 'fit_thickness': fit_thk,
                             'thickness_bounds': [1, 2000]}, SI],
            'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 40}}


@pytest.fixture(scope='module')
def sim():
    d, _ = generate_data(_cfg(250.0), WL, [65, 70, 75], noise_psi=0.02, noise_delta=0.05, seed=3)
    return d


def test_profile_likelihood_brackets_truth(sim):
    out = adv.profile_likelihood(_cfg(240.0, 1.45, 0.004), sim, None, 'L1__thickness', n=9)
    assert out['bounded']
    lo, hi = out['ci90']
    assert lo < out['best'] < hi
    assert out['best'] == pytest.approx(250.0, abs=0.2)
    # 單一參數、近似線性時，profile 的 90% 區間 ≈ WVASE 的 ±90%
    assert (hi - lo) / 2 == pytest.approx(out['fom90'], rel=0.5)
    # Δ(−2 ln L) 在最小值處為 0、兩側都超過門檻 2.706
    assert min(out['profile']) == 0.0 and out['threshold'] == pytest.approx(2.706)
    assert out['profile'][0] > out['threshold'] and out['profile'][-1] > out['threshold']


def test_profile_rescans_when_grid_too_coarse(sim):
    """只給 base（沒有 FOM90）時先用 ±5% 的粗格點，區間太窄會自動在附近重掃"""
    from ellipsometry.core.fitter import Fitter
    r = Fitter(_cfg(245.0), sim, None).fit(verbose=False)
    out = adv.profile_likelihood(_cfg(245.0), sim, None, 'L1__thickness', n=9, base_params=r.params)
    lo, hi = out['ci90']
    assert out["bounded"] and np.ptp(out["values"]) < 3.0     # 第二次掃描比 ±5%（25 nm）窄很多
    assert (hi - lo) / 2 == pytest.approx(r.params_fom90['L1__thickness'], rel=0.5)


def test_profile_unbounded_when_param_unconstrained(sim):
    """固定在遠離最佳值、範圍又小時，χ² 不會回到門檻內 → 至少一側沒有交點"""
    out = adv.profile_likelihood(_cfg(250.0), sim, None, 'L1__thickness',
                                 values=np.linspace(250.0, 250.2, 3))
    assert not out['bounded']


def test_thickness_scan_finds_true_minimum(sim):
    out = adv.thickness_scan(_cfg(100.0, 1.45, 0.004), sim, None, 1, 50.0, 500.0, n=19)
    assert len(out['thickness']) == 19
    assert out['minima'][0]['thickness'] == pytest.approx(250.0, abs=13.0)
    assert out['minima'][0]['refined_thickness'] == pytest.approx(250.0, abs=1.0)
    assert out['best'] == pytest.approx(250.0, abs=1.0)
    assert out['minima'][0]['mse'] < 3.0
    # 厚膜：Ψ/Δ 週期性 → 應該有不只一個局部極小
    assert len(out['minima']) >= 2


def test_kk_consistency_on_physical_and_broken_eps():
    E = np.linspace(1.2, 5.0, 120)
    wl = adv.HC / E
    # 物理的 Lorentz：ε = 2 + A/(E0² − E² − iΓE)
    eps = 2.0 + 8.0 / (3.5 ** 2 - E ** 2 - 1j * 0.6 * E)
    nk = np.sqrt(eps)
    good = adv.kk_consistency(wl, nk.real, nk.imag)
    assert good['consistent'] and good['rel_rms'] < 0.02
    # 把 ε1 加一個 ε2 解釋不了的凸起 → 不一致
    bad_eps = eps + 3.0 * np.exp(-((E - 2.0) / 0.15) ** 2)
    nk2 = np.sqrt(bad_eps)
    bad = adv.kk_consistency(wl, nk2.real, nk2.imag)
    assert bad['rel_rms'] > 3 * good['rel_rms']
    assert bad['worst_wavelength'] == pytest.approx(adv.HC / 2.0, rel=0.1)


def test_pbp_with_kk_recovers_film_nk(sim):
    cfg = _cfg(250.0)
    out = adv.pbp_with_kk(cfg, sim.crop_wavelength(500, 900), 1)
    n = np.array(out['n'], dtype=float)
    wl = np.array(out['wavelength'])
    truth = 1.5 + 0.005 / (wl / 1000.0) ** 2
    ok = np.array(out['ok'])
    assert ok.mean() > 0.9
    assert np.nanmax(np.abs(n[ok] - truth[ok])) < 0.02
    assert out['kk']['consistent']


def test_hampel_flags_spikes_only(sim):
    d = sim
    psi = d.psi.copy()
    spikes = [20, 30, 45]   # 400–470 nm 干涉結構太尖（10 nm 取樣不足），那段的小尖刺抓不到
    psi[spikes, 1] += 2.0
    from ellipsometry.core.io import EllipsometryData
    d2 = EllipsometryData(wavelength=d.wavelength, angles=d.angles, psi=psi, delta=d.delta,
                          sigma_psi=d.sigma_psi, sigma_delta=d.sigma_delta)
    clean = set(np.flatnonzero(adv.hampel_reflection(d)))
    assert len(clean) <= 3          # 純雜訊（含 250 nm 膜的尖銳干涉結構）誤報很少
    bad = adv.hampel_reflection(d2)
    assert set(spikes) <= set(np.flatnonzero(bad))
    assert len(set(np.flatnonzero(bad)) - set(spikes) - clean) == 0
    d3 = adv.drop_wavelengths(d2, bad)
    assert d3.psi.shape == (len(d.wavelength) - int(bad.sum()), 3)


def test_webapi_advanced_roundtrip(sim, tmp_path):
    import webapi
    from ellipsometry.core.io import write_wvase_data
    p = tmp_path / 'r.dat'
    write_wvase_data(p, sim)
    webapi.load_reflection(str(p))
    job = {'model': _cfg(245.0), 'use_T': False}
    h = json.loads(webapi.advanced('hampel', '', json.dumps({'apply': True})))
    assert h['n_bad'] <= 3 and len(h['data']['wavelength']) == len(sim.wavelength) - h['n_bad']
    r = json.loads(webapi.advanced('profile', json.dumps(job), json.dumps({'param': 'L1__thickness', 'n': 5})))
    assert r['ci90'][0] is not None and len(r['chi2']) == 5
    s = json.loads(webapi.advanced('thk_scan', json.dumps(job), json.dumps({'layer': 1, 'lo': 200, 'hi': 300, 'n': 5})))
    assert len(s['mse']) == 5
    u = json.loads(webapi.advanced('hampel_undo', '', ''))
    assert len(u['data']['wavelength']) == len(sim.wavelength)


def test_profile_deviance_single_group_matches_reduced_chi2():
    """只有一組時 D − D_min ≈ Δχ²/s²（s² = χ²_min/(N−M)），與舊版門檻等價"""
    groups_min = [(500, 480.0)]
    groups = [(500, 480.0 + 2.706 * 480.0 / (500 - 3))]
    d = adv._deviance(groups, 3) - adv._deviance(groups_min, 3)
    assert d == pytest.approx(2.706, rel=5e-3)


def test_profile_reweights_when_psi_delta_noise_differs_from_sigma():
    """σ 欄寫 Ψ 0.05／Δ 0.1、實際 0.01／0.3：Profile 依殘差重新標定兩組 σ 後再掃，
    區間寬度與「直接給真實 σ」的 FOM90 一致（未重新標定時寬 5 倍以上）"""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_stat_errors import ANG as A2, WL as W2, metal_cfg
    from ellipsometry.core.fitter import Fitter
    d, _ = generate_data(metal_cfg(20.0), W2, A2, include_T=False, seed=1, sigma_psi=0.05, sigma_delta=0.1)
    rng = np.random.default_rng(50003)
    d.psi = d.psi + rng.normal(0, 0.01, d.psi.shape)
    d.delta = d.delta + rng.normal(0, 0.3, d.delta.shape)
    c = metal_cfg(20.0)
    out = adv.profile_likelihood(c, d, None, 'L1__thickness', n=9)
    assert out['reweighted']
    assert out['noise_scale']['Ψ'] == pytest.approx(0.2, rel=0.1)
    assert out['noise_scale']['Δ'] == pytest.approx(3.0, rel=0.1)
    lo, hi = out['ci90']
    d_or = copy.copy(d)
    d_or.sigma_psi = np.full(d.psi.shape, 0.01)
    d_or.sigma_delta = np.full(d.delta.shape, 0.3)
    r_or = Fitter(c, d_or, None).fit(verbose=False)
    assert (hi - lo) / 2 == pytest.approx(r_or.params_fom90['L1__thickness'], rel=0.15)
    assert out['center'] == pytest.approx(r_or.params['L1__thickness'], abs=1e-3)


def test_profile_no_reweight_effect_when_sigma_right(sim):
    """σ 欄比例正確時各組比例接近、中心值等於原本的擬合"""
    out = adv.profile_likelihood(_cfg(240.0, 1.45, 0.004), sim, None, 'L1__thickness', n=9)
    sc = list(out['noise_scale'].values()) or [1.0]
    assert max(sc) < 1.2 * min(sc)
    assert out['center'] == pytest.approx(out['fit_center'], abs=0.05)
