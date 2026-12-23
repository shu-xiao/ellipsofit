"""Phase 1 回歸測試：T 不外插對齊、WVASE eq. 11.22–11.24 R+T 權重對齊、Snell 分支、generate 暫存清理、CLI"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'webapp'))

from ellipsometry.core import advanced as adv
from ellipsometry.core.fitter import Fitter, _rt_dofs, fit_from_config
from ellipsometry.core.generate import generate_data
from ellipsometry.core.io import (
    TransmissionData, align_transmission, grid_mismatch_note, write_transmission, write_wvase_data,
)
from ellipsometry.core.multifit import MultiFitter
from ellipsometry.core.tmm_vec import _snell_cos, forward_cos


def _rt_cfg(thk=30.0, amp=3.0, delta_mode='wrap', engine='wvase'):
    return {
        'layers': [
            {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
            {'name': 'film', 'thickness': thk, 'coherent': True, 'fit_thickness': True,
             'thickness_bounds': [5.0, 200.0],
             'material': {
                 'model': 'gen_osc',
                 'layer': {'e1_offset': 2.0, 'egap': 0.0, 'poles': {}},
                 'oscillators': [{'type': 'lorentz', 'style': 0, 'amp': amp, 'en': 3.0, 'br': 1.2}],
                 'params': {'oscillators': [{'amp': amp, 'en': 3.0, 'br': 1.2}]},
                 'fit': ['oscillators[0].amp'],
                 'bounds': {'oscillators[0].amp': [0.1, 20.0]},
             }},
            {'name': 'sub', 'material': 'Al2O3', 'thickness': 5e5, 'coherent': False,
             'fit_thickness': False},
        ],
        'model_options': {'backside_reflections': 0},
        'fit': {
            'target': 'both', 'engine': engine, 'max_iter': 40,
            'delta_residual_mode': delta_mode,
            'weighting': {'sigma_psi': 0.05, 'sigma_delta': 0.1, 'sigma_T': 0.005,
                          'T_weight_percent': 100.0},
        },
    }


def test_align_transmission_excludes_out_of_range():
    wl_r = np.array([300.0, 400.0, 500.0, 600.0, 700.0, 800.0])
    # 故意倒序 + 範圍窄於 R
    T = TransmissionData(
        wavelength=np.array([700.0, 600.0, 450.0]),
        T=np.array([0.8, 0.7, 0.4]),
        sigma_T=np.array([0.01, 0.008, 0.005]),
    )
    al = align_transmission(T, wl_r)
    assert np.all(np.isnan(al.T[:2]))       # 300, 400 < 450
    assert np.isnan(al.T[-1])               # 800 > 700
    assert np.all(np.isnan(al.sigma_T[:2]))
    assert np.isnan(al.sigma_T[-1])
    assert al.T[2] == pytest.approx(0.4 + (0.7 - 0.4) * (500.0 - 450.0) / (600.0 - 450.0))
    assert al.T[3] == pytest.approx(0.7)
    assert al.T[4] == pytest.approx(0.8)
    assert al.sigma_T[3] == pytest.approx(0.008)


def test_align_transmission_uses_each_measured_point_once():
    """T 比 R 稀疏時不可內插到每個 R 波長：同一批量測重複計算會讓誤差棒太小"""
    wl_r = np.arange(300.0, 2001.0, 20.0)
    tw = np.arange(300.0, 2001.0, 100.0)
    al = align_transmission(TransmissionData(wavelength=tw, T=tw / 2000.0, sigma_T=np.full(tw.size, 0.01)), wl_r)
    used = np.isfinite(al.T)
    assert np.array_equal(wl_r[used], tw)
    assert np.allclose(al.T[used], tw / 2000.0)
    assert np.array_equal(np.isfinite(al.sigma_T), used)
    # 波長錯開（不共點）也一樣：用到的點數不多於量測點數
    al = align_transmission(TransmissionData(wavelength=tw + 7.0, T=tw / 2000.0), wl_r)
    assert 0 < np.isfinite(al.T).sum() <= tw.size
    # T 比 R 密、或兩者相同：每個 R 波長都有值
    dense = np.arange(300.0, 2001.0, 5.0)
    assert np.isfinite(align_transmission(TransmissionData(wavelength=dense, T=dense / 2000.0), wl_r).T).all()
    same = TransmissionData(wavelength=wl_r.copy(), T=wl_r / 2000.0)
    assert align_transmission(same, wl_r) is same


def test_grid_mismatch_note():
    r = np.arange(300.0, 2001.0, 20.0)
    assert grid_mismatch_note(r, r[::-1]) is None
    assert grid_mismatch_note(r, r + 0.01) is None       # 小數位數造成的差異
    msg = grid_mismatch_note(r, np.arange(300.0, 2001.0, 100.0))
    assert '86 點' in msg and '18 點（300–2000 nm），相同的有 18 點' in msg
    assert grid_mismatch_note(r, r[:-5]) is not None


def test_fitter_ignores_out_of_range_T_and_preserves_sigma_T():
    wl_r = np.linspace(350.0, 1200.0, 35)
    cfg = _rt_cfg(thk=35.0, amp=4.0)
    d, T_full = generate_data(cfg, wl_r, [65.0, 75.0], include_T=True, seed=0)
    # 截窄 T 到 [500, 950] nm 並附逐點 sigma_T
    mask = (wl_r >= 500.0) & (wl_r <= 950.0)
    T_narrow = TransmissionData(
        wavelength=wl_r[mask],
        T=T_full.T[mask],
        sigma_T=np.full(mask.sum(), 0.002),
    )
    f = Fitter(_rt_cfg(thk=30.0, amp=3.0), d, T_narrow)
    assert int(np.sum(np.isfinite(f.T_data.T))) == int(mask.sum())
    # 有效點上的逐點 sigma_T 應被採用，不會因範圍外 NaN 退回 weighting.sigma_T (0.005)
    ok = np.isfinite(f.T_data.T)
    np.testing.assert_allclose(f._sigma_T_eff(ok), 0.002)

    r = f.fit(verbose=False)
    assert r.n_data == d.psi.size * 2 + int(mask.sum())
    assert r.mse < 1e-4
    assert r.params['L1__thickness'] == pytest.approx(35.0, abs=0.05)


def test_rt_optimizer_and_stats_match_wvase_mse_total():
    """WVASE eq. 11.22–11.24：wvase_stat_residual 與 MSE_total² 一致；最佳化器的目標函數把 M 依點數分攤
    （dof_E + dof_T = N − M），兩組 SSE 與 WVASE 相同、只差自由度"""
    wl = np.linspace(400.0, 1000.0, 31)
    d, T = generate_data(_rt_cfg(thk=35.0, amp=4.0), wl, [65.0, 70.0, 75.0],
                         noise_psi=0.02, noise_delta=0.05, noise_T=0.002,
                         include_T=True, seed=7)
    f = Fitter(_rt_cfg(thk=28.0, amp=2.5, delta_mode='wrap'), d, T)
    M = len(f._vary_names(f.params))
    _, res = f._forward(f.params)
    mse_total = f._compute_wvase_mse(res.psi, res.delta, res.T, M, res.depol)

    r_opt = f._residual_both(f.params)
    r_stat = f._wvase_stat_residual(f.params)
    e, t = f._wvase_residual_parts(res.psi, res.delta, res.T, res.depol)
    dE, dT, dtot = _rt_dofs(e.size, t.size, M, split_m=True)
    assert np.sum(r_opt ** 2) / dtot == pytest.approx(np.sum(e ** 2) / dE + np.sum(t ** 2) / dT, rel=1e-12)
    assert np.sqrt(np.sum(r_stat ** 2) / (r_stat.size - M)) == pytest.approx(mse_total, rel=1e-12)

    # MultiFitter 亦同
    mf = MultiFitter(
        [{'name': 's0', 'config': _rt_cfg(thk=28.0, amp=2.5, delta_mode='wrap'), 'data': d, 'T_data': T},
         {'name': 's1', 'config': _rt_cfg(thk=30.0, amp=2.5, delta_mode='wrap'), 'data': d, 'T_data': T}],
        couplings=[{'param': 'S1__L1__oscillators_0__amp', 'to': 'S0__L1__oscillators_0__amp'}],
    )
    Mm = len(mf._vary_names(mf.params))
    jmse = mf._joint_mse(mf.params, Mm)
    mr_stat = mf._wvase_stat_residual(mf.params)
    assert np.sqrt(np.sum(mr_stat ** 2) / (mr_stat.size - Mm)) == pytest.approx(jmse, rel=1e-12)


def test_rt_profile_likelihood_aligned_with_fom90():
    """R+T 聯合擬合時，profile_likelihood 的 χ² 尺度與 wvase_statistics FOM90 對齊 MSE_total²"""
    wl = np.linspace(400.0, 1000.0, 31)
    d, T = generate_data(_rt_cfg(thk=35.0, amp=4.0), wl, [65.0, 75.0],
                         noise_psi=0.02, noise_delta=0.05, noise_T=0.002,
                         include_T=True, seed=11)
    cfg = _rt_cfg(thk=33.0, amp=3.5, delta_mode='wrap')
    f = Fitter(cfg, d, T)
    r = f.fit(verbose=False)
    c_best, npts = adv._chi2(f, r.params)
    assert np.sqrt(c_best / (npts - r.n_param)) == pytest.approx(r.mse, rel=1e-12)

    out = adv.profile_likelihood(cfg, d, T, 'L1__thickness', n=9)
    assert out['bounded']
    lo, hi = out['ci90']
    assert lo < out['best'] < hi
    assert out['best'] == pytest.approx(35.0, abs=0.3)
    assert (hi - lo) / 2 == pytest.approx(out['fom90'], rel=0.5)


def test_fit_from_config_aligns_mismatched_T_grid(tmp_path):
    """CLI fit_from_config 支援與 R 不同波長網格且較窄的 T 檔"""
    wl_r = np.linspace(400.0, 1000.0, 25)
    wl_t = np.linspace(500.0, 850.0, 15)
    truth = _rt_cfg(thk=35.0, amp=4.0)
    d, _ = generate_data(truth, wl_r, [70.0], include_T=False, seed=1)
    _, T_sub = generate_data(truth, wl_t, [70.0], include_T=True, seed=1)
    p_r = tmp_path / 'r.dat'
    p_t = tmp_path / 't.dat'
    p_cfg = tmp_path / 'cfg.yaml'
    write_wvase_data(p_r, d)
    write_transmission(p_t, T_sub)
    cfg = _rt_cfg(thk=30.0, amp=3.0)
    cfg['data'] = {
        'reflection': {'file': str(p_r)},
        'transmission': {'file': str(p_t)},
        'wavelength_range': [400.0, 1000.0],
    }
    p_cfg.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    r = fit_from_config(p_cfg, verbose=False)
    assert r.mse < 1e-3
    assert r.params['L1__thickness'] == pytest.approx(35.0, abs=0.1)
    assert int(np.sum(np.isfinite(r.T_meas))) == int(np.sum((wl_r >= 500.0) & (wl_r <= 850.0)))


def test_snell_cos_lossless_matches_forward_cos():
    """_snell_cos 與 forward_cos 在無吸收、吸收與全內反射分支選擇完全一致"""
    n_first = np.array([1.5 + 0j, 1.5 + 0j, 1.0 + 0j])
    n_layers = [
        n_first,
        np.array([1.0 + 0j, 2.0 + 0j, 0.2 + 3.5j]),  # 第 0 點在 60° 發生全內反射
        np.array([1.46 + 0j, 3.8 + 0.02j, 1.5 + 0j]),
    ]
    theta = np.deg2rad(60.0)
    got = _snell_cos(n_first, theta, n_layers)
    nsin = n_first * np.sin(theta)
    expect = [forward_cos(n_i, nsin) for n_i in n_layers]
    for a, b in zip(got, expect):
        np.testing.assert_allclose(a, b, atol=1e-15)


def test_webapi_generate_returns_text_without_leaking_tempdir(monkeypatch):
    import tempfile
    import webapi

    created = []
    real_td = tempfile.TemporaryDirectory

    class TrackTD(real_td):
        def __enter__(self):
            d = super().__enter__()
            created.append(Path(d))
            return d

    monkeypatch.setattr(tempfile, 'TemporaryDirectory', TrackTD)
    cfg = {'model': _rt_cfg(thk=30.0, amp=3.0)}
    opts = {'wmin': 400, 'wmax': 600, 'step': 50, 'angles': [70], 'include_T': True}
    out = json.loads(webapi.generate(json.dumps(cfg), json.dumps(opts)))
    assert out['R_text'] and out['T_text']
    assert len(created) == 1 and not created[0].exists()
