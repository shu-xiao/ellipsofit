"""
第五批：多樣品聯合擬合、Generate Data、%Depolarization
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from ellipsometry.core.fitter import Fitter
from ellipsometry.core.generate import generate_data
from ellipsometry.core.io import read_reflection, write_wvase_data
from ellipsometry.core.multifit import MultiFitter

WL = np.linspace(400, 1000, 31)
ANG = [65.0, 75.0]


def film_cfg(d, amp, fit_amp=True, engine='wvase', **mo):
    cfg = {'layers': [
        {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
        {'name': 'film', 'thickness': d, 'coherent': True, 'fit_thickness': True,
         'thickness_bounds': [1, 200], 'material': {
             'model': 'gen_osc', 'layer': {'e1_offset': 1.5, 'egap': 0.0, 'poles': {}},
             'oscillators': [{'type': 'lorentz', 'style': 0, 'amp': amp, 'en': 3.0, 'br': 1.0}],
             'params': {'oscillators': [{'amp': amp, 'en': 3.0, 'br': 1.0}]},
             'fit': ['oscillators[0].amp'] if fit_amp else [],
             'bounds': {'oscillators[0].amp': [0.1, 20]}}},
        {'name': 'Si', 'material': 'Si', 'thickness': 'infinite'}],
        'fit': {'target': 'both', 'engine': engine, 'max_iter': 60,
                'weighting': {'sigma_psi': 0.02, 'sigma_delta': 0.05}}}
    if mo:
        cfg['model_options'] = mo
    return cfg


def test_generate_roundtrip(tmp_path):
    data, _ = generate_data(film_cfg(20, 4.0), WL, ANG, noise_psi=0.01, noise_delta=0.02,
                            include_depol=True, seed=1)
    p = tmp_path / 'sim_r.dat'
    write_wvase_data(p, data)
    back = read_reflection(p)
    assert back.angles == ANG
    assert np.allclose(back.psi, data.psi, atol=1e-6)
    assert np.allclose(back.delta, data.delta, atol=1e-5)
    assert np.allclose(back.sigma_psi, data.sigma_psi)
    assert np.allclose(back.depol, data.depol, atol=1e-6)


def test_generate_matches_forward():
    cfg = film_cfg(20, 4.0)
    data, _ = generate_data(cfg, WL, ANG)
    f = Fitter(cfg, data)
    assert f.fit(verbose=False).mse < 1e-6


@pytest.fixture(scope='module')
def two_samples():
    out = []
    for k, d in enumerate([15.0, 45.0]):
        data, _ = generate_data(film_cfg(d, 4.0), WL, ANG, noise_psi=0.01, noise_delta=0.02,
                                seed=10 + k)
        out.append(data)
    return out


@pytest.mark.parametrize('engine', ['wvase', 'lmfit'])
def test_joint_fit_shared_optical_constants(two_samples, engine):
    samples = [{'name': 'thin', 'config': film_cfg(20, 2.0, engine=engine), 'data': two_samples[0]},
               {'name': 'thick', 'config': film_cfg(40, 2.0, engine=engine), 'data': two_samples[1]}]
    mf = MultiFitter(samples, couplings=[{'param': 'S1__L1__oscillators_0__amp',
                                          'to': 'S0__L1__oscillators_0__amp'}])
    r = mf.fit(verbose=False)
    assert r.n_param == 3                                    # 2 厚度 + 1 共用 amp
    assert r.params['S0__L1__thickness'] == pytest.approx(15.0, abs=0.2)
    assert r.params['S1__L1__thickness'] == pytest.approx(45.0, abs=0.3)
    assert r.params['S0__L1__oscillators_0__amp'] == pytest.approx(4.0, abs=0.05)
    assert r.params['S1__L1__oscillators_0__amp'] == r.params['S0__L1__oscillators_0__amp']
    assert r.mse < 2.0 and r.mse0 < r.mse
    assert set(r.params_fom90) == {'S0__L1__thickness', 'S1__L1__thickness',
                                   'S0__L1__oscillators_0__amp'}
    assert len(r.samples) == 2 and r.samples[1].psi_fit.shape == two_samples[1].psi.shape


def test_ratio_and_offset_coupling(two_samples):
    samples = [{'config': film_cfg(20, 4.0, fit_amp=False), 'data': two_samples[0]},
               {'config': film_cfg(40, 4.0, fit_amp=False), 'data': two_samples[1]}]
    mf = MultiFitter(samples, couplings=[{'param': 'S1__L1__thickness', 'to': 'S0__L1__thickness',
                                          'mode': 'ratio', 'value': 3.0}])
    r = mf.fit(verbose=False)
    assert r.n_param == 1
    assert r.params['S0__L1__thickness'] == pytest.approx(15.0, abs=0.2)
    assert r.params['S1__L1__thickness'] == pytest.approx(3 * r.params['S0__L1__thickness'])
    mf2 = MultiFitter(samples, couplings=[{'param': 'S1__L1__thickness',
                                           'to': 'S0__L1__thickness', 'mode': 'offset',
                                           'value': 30.0}])
    r2 = mf2.fit(verbose=False)
    assert r2.params['S1__L1__thickness'] == pytest.approx(r2.params['S0__L1__thickness'] + 30)


def test_bad_coupling_rejected(two_samples):
    s = [{'config': film_cfg(20, 4.0), 'data': two_samples[0]}]
    with pytest.raises(KeyError):
        MultiFitter(s, couplings=[{'param': 'S0__nope', 'to': 'S0__L1__thickness'}])


def test_depolarization_data_used_in_fit():
    """ThkUni 造成的去偏振：有 %Depol 資料時納入殘差與 MSE，並能找回 ThkUni"""
    truth = film_cfg(45, 4.0, fit_amp=False, thickness_nonuniformity=8.0)
    data, _ = generate_data(truth, WL, ANG, include_depol=True, noise_depol=0.02, seed=3)
    assert np.nanmax(data.depol) > 0.1
    cfg = film_cfg(44, 4.0, fit_amp=False, thickness_nonuniformity=3.0,
                   fit=['thickness_nonuniformity'], bounds={'thickness_nonuniformity': [0, 20]})
    f = Fitter(cfg, data)
    assert f.use_depol
    assert f._residual_both(f.params).size == data.psi.size * 4   # Ψ + sinΔ + cosΔ + depol
    r = f.fit(verbose=False)
    assert r.params['MO__thickness_nonuniformity'] == pytest.approx(8.0, abs=0.2)
    assert r.depol_fit is not None and r.depol_fit.shape == data.psi.shape
    off = Fitter({**cfg, 'fit': {**cfg['fit'], 'fit_depolarization': False}}, data)
    assert not off.use_depol


def test_joint_stat_variance_groups_per_sample(two_samples):
    """多樣品 stat90 的雜訊分組：樣品 k 的 Ψ/Δ 為 4k + {0, 1}"""
    samples = [{'config': film_cfg(15, 4.0), 'data': two_samples[0]},
               {'config': film_cfg(45, 4.0), 'data': two_samples[1]}]
    mf = MultiFitter(samples)
    u_E, _, u_T, _ = mf._stat_parts_raw(mf.params)
    g = mf._joint_var_groups(u_E.size, 0)
    assert u_T is None and g.size == u_E.size
    n0, n1 = two_samples[0].psi.size, two_samples[1].psi.size
    assert list(np.unique(g[:2 * n0])) == [0, 1] and list(np.unique(g[2 * n0:])) == [4, 5]
    assert g.size == 2 * (n0 + n1)
