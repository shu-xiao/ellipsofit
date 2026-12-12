"""
第三批：非理想效應（ThkUni / BndWdth / AngSprd）與 Uniqueness Fit

非理想效應的參考值用 tmm 套件逐一算 rs、rp，再以強度量（Mueller）加權相加，
與 tmm_calc 的實作無共用程式碼。
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
import tmm

from ellipsometry.core.fitter import Fitter, build_layers_from_params, build_lmfit_parameters
from ellipsometry.core.io import EllipsometryData
from ellipsometry.core.tmm_calc import calculate, convolution_profile

WL = np.linspace(400, 1000, 31)
ANG = [65.0, 75.0]


def _cfg(d=285.0, **fit):
    f = {'target': 'both', 'max_iter': 40, 'engine': 'wvase',
         'weighting': {'sigma_psi': 0.05, 'sigma_delta': 0.1}}
    f.update(fit)
    return {'layers': [
        {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
        {'name': 'SiO2', 'material': 'SiO2', 'thickness': d, 'coherent': True,
         'fit_thickness': True, 'thickness_bounds': [150, 450]},
        {'name': 'Si', 'material': 'Si', 'thickness': 'infinite'}], 'fit': f}


def _layers(d=285.0):
    cfg = _cfg(d)
    p, m = build_lmfit_parameters(cfg)
    return build_layers_from_params(cfg, p, m)


def _ref(layers, samples):
    """samples: [(thickness_scale, wl_shift, aoi_shift, weight)] → psi, delta（度）"""
    Spp = np.zeros((len(WL), len(ANG))); Sss = np.zeros_like(Spp)
    Sps = np.zeros_like(Spp, dtype=complex)
    for sc, dw, da, w in samples:
        for i, wl in enumerate(WL):
            n = [ly.material.n_complex(np.array([wl + dw]))[0] for ly in layers]
            d = [np.inf, layers[1].thickness_nm * sc, np.inf]
            for j, a in enumerate(ANG):
                th = np.deg2rad(a + da)
                rs = tmm.coh_tmm('s', n, d, th, wl + dw)['r']
                rp = tmm.coh_tmm('p', n, d, th, wl + dw)['r']
                Spp[i, j] += w * abs(rp) ** 2
                Sss[i, j] += w * abs(rs) ** 2
                Sps[i, j] += w * rp * np.conj(rs)
    psi = np.degrees(np.arctan(np.sqrt(Spp / Sss)))
    X = -Sps
    delta = np.degrees(np.arccos(np.clip(X.real / np.sqrt(Spp * Sss), -1, 1))) * np.sign(X.imag)
    return psi, delta


def test_profiles():
    for prof in ('gaussian', 'uniform', 'triangle'):
        u, w = convolution_profile(5, prof)
        assert np.allclose(u, [-1, -0.5, 0, 0.5, 1])
        assert w.sum() == pytest.approx(1.0) and np.allclose(w, w[::-1])
    assert np.allclose(convolution_profile(5, 'triangle')[1] * 9, [1, 2, 3, 2, 1])
    assert len(convolution_profile(4)[0]) == 5      # 偶數補成奇數


def test_zero_nonideal_is_ideal():
    ly = _layers()
    a = calculate(ly, WL, ANG)
    b = calculate(ly, WL, ANG, nonideal={'thickness_nonuniformity': 0, 'bandwidth': 0})
    assert np.allclose(a.psi, b.psi) and np.allclose(a.delta, b.delta)


@pytest.mark.parametrize('kind', ['thk', 'bw', 'ang'])
def test_nonideal_vs_reference(kind):
    ly = _layers()
    u, w = convolution_profile(5, 'uniform')
    if kind == 'thk':
        ni = {'thickness_nonuniformity': 4.0}
        samples = [(1 + 0.04 * uk, 0, 0, wk) for uk, wk in zip(u, w)]
    elif kind == 'bw':
        ni = {'bandwidth': 10.0}
        samples = [(1, 5.0 * uk, 0, wk) for uk, wk in zip(u, w)]
    else:
        ni = {'angle_spread': 4.0}
        samples = [(1, 0, 2.0 * uk, wk) for uk, wk in zip(u, w)]
    ni['profile'] = 'uniform'
    r = calculate(ly, WL, ANG, nonideal=ni)
    psi, delta = _ref(ly, samples)
    assert np.allclose(r.psi, psi, atol=1e-6)
    assert np.allclose(r.delta, delta, atol=1e-5)
    assert r.depol.max() > 1e-4          # 非相干疊加 → 有去偏振


@pytest.fixture(scope='module')
def thkuni_data():
    ly = _layers()
    r = calculate(ly, WL, ANG, nonideal={'thickness_nonuniformity': 3.0})
    rng = np.random.default_rng(5)
    return EllipsometryData(wavelength=WL, angles=ANG,
                            psi=r.psi + rng.normal(0, 0.005, r.psi.shape),
                            delta=r.delta + rng.normal(0, 0.01, r.delta.shape))


def test_fit_thickness_nonuniformity(thkuni_data):
    cfg = _cfg(280.0)
    cfg['model_options'] = {'thickness_nonuniformity': 1.0, 'fit': ['thickness_nonuniformity'],
                            'bounds': {'thickness_nonuniformity': [0, 10]}}
    r = Fitter(cfg, thkuni_data).fit(verbose=False)
    assert r.params['MO__thickness_nonuniformity'] == pytest.approx(3.0, abs=0.05)
    assert r.params['L1__thickness'] == pytest.approx(285.0, abs=0.1)


def test_uniqueness_fit_minimum_at_truth(thkuni_data):
    cfg = _cfg(285.0)
    cfg['model_options'] = {'thickness_nonuniformity': 3.0, 'fit': ['thickness_nonuniformity'],
                            'bounds': {'thickness_nonuniformity': [0, 10]}}
    f = Fitter(cfg, thkuni_data)
    vals = [281, 283, 285, 287, 289]
    rows = f.uniqueness_fit('L1__thickness', vals, max_iter=15)
    assert [r['value'] for r in rows] == vals
    best = min(rows, key=lambda r: r['mse0'])
    assert best['value'] == 285
    assert best['mse0rel'] == pytest.approx(1.0)
    assert all(r['params']['L1__thickness'] == r['value'] for r in rows)
    assert 'L1__thickness' not in rows[0]['fom90']
