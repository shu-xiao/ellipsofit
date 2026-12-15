"""Regression tests for code review Batch 5B (TMM/EMA/oscillator numerical robustness, fitter/io/advanced edge cases)."""
from __future__ import annotations

import numpy as np
import pytest

from ellipsometry.core import oscillators as O
from ellipsometry.core.advanced import hampel_mask, kk_consistency, profile_likelihood
from ellipsometry.core.autofit import point_by_point
from ellipsometry.core.dispersion import Constant, ema_epsilon
from ellipsometry.core.fitter import Fitter
from ellipsometry.core.generate import generate_data
from ellipsometry.core.io import EllipsometryData, _read_wvase_long, _read_wvase_real
from ellipsometry.core.tmm_calc import Layer, calculate
from ellipsometry.core.tmm_vec import coh_rt_vec, coherent_full_vec, ellips_vec
from ellipsometry.core.wvase_fit import wvase_lm
from ellipsometry.core.wvase_mat import read_wvase_mat


def test_coh_rt_vec_grazing_incidence_and_many_absorbing_layers():
    wl = np.array([400.0, 600.0, 800.0])
    # Grazing incidence (theta0 = 90 deg -> cos0 == 0 -> t01 == 0)
    n_list = [np.full(wl.shape, 1.0 + 0j, dtype=complex),
              np.full(wl.shape, 1.5 + 0.1j, dtype=complex),
              np.full(wl.shape, 3.8 + 0.02j, dtype=complex)]
    d_list = [np.inf, 50.0, np.inf]
    nsin = np.full(wl.shape, 1.0 + 0j, dtype=complex)
    for pol in ('s', 'p'):
        r, t, _ = coh_rt_vec(pol, n_list, d_list, nsin, wl)
        assert np.all(np.isfinite(r))
        assert np.all(np.isfinite(t))
        assert np.all(t == 0.0)

    # >20 thick absorbing layers (previously overflowed float64 -> NaN)
    n_many = ([np.full(wl.shape, 1.0 + 0j, dtype=complex)]
              + [np.full(wl.shape, 2.0 + 2.0j, dtype=complex)] * 25
              + [np.full(wl.shape, 3.5 + 0.1j, dtype=complex)])
    d_many = [np.inf] + [5000.0] * 25 + [np.inf]
    r_many, t_many, _ = coh_rt_vec('s', n_many, d_many, np.sin(np.deg2rad(70.0)), wl)
    assert np.all(np.isfinite(r_many))
    assert np.all(np.isfinite(t_many))


def test_ellips_vec_and_coherent_full_vec_zero_rs_no_nan():
    wl = np.array([400.0, 600.0])
    # Index-matched stack -> rs == rp == 0
    n_same = [np.full(wl.shape, 1.5 + 0j, dtype=complex)] * 3
    d_same = [np.inf, 50.0, np.inf]
    r1 = ellips_vec(n_same, d_same, np.deg2rad(70.0), wl)
    assert np.all(np.isfinite(r1['psi'])) and np.all(np.isfinite(r1['Delta']))
    r2 = coherent_full_vec(n_same, d_same, np.deg2rad(70.0), wl, want_T=False)
    assert np.all(np.isfinite(r2['psi'])) and np.all(np.isfinite(r2['delta']))
    r3 = coherent_full_vec(n_same, d_same, np.deg2rad(70.0), wl, want_T=True)
    assert np.all(np.isfinite(r3['psi'])) and np.all(np.isfinite(r3['delta']))


def test_calculate_nonideal_clamps_negative_thickness_and_nonpositive_wl():
    layers = [
        Layer('air', Constant(1.0, 0.0), np.inf, False),
        Layer('film', Constant(2.0, 0.5), 50.0, True),
        Layer('sub', Constant(1.5, 0.0), 5e5, False),
    ]
    wl = np.array([10.0, 500.0, 800.0])
    res = calculate(
        layers, wl, [70.0],
        compute_transmission=True,
        nonideal={'thickness_nonuniformity': 150.0, 'bandwidth': 40.0, 'angle_spread': 0.0, 'n_points': 5, 'profile': 'gaussian'},
    )
    assert np.all(np.isfinite(res.psi))
    assert np.all(np.isfinite(res.delta))
    assert res.T is not None and np.all(np.isfinite(res.T))


def test_calculate_incoherent_film_fallback_delta_and_infinite_sub_T():
    wl = np.linspace(400.0, 800.0, 10)
    layers = [
        Layer('air', Constant(1.0, 0.0), np.inf, False),
        Layer('top_coh', Constant(1.6, 0.0), 30.0, True),
        Layer('mid_inc', Constant(1.4, 0.0), 1e5, False),
        Layer('sub', Constant(1.5, 0.0), np.inf, False),
    ]
    res = calculate(layers, wl, [70.0], compute_transmission=True)
    assert np.all(np.isfinite(res.psi))
    assert np.all(np.isfinite(res.delta))
    assert res.T is not None and np.all(res.T > 0.5)


def test_ema_bruggeman_q_near_one_no_cancellation():
    ea = np.array([2.25 + 0j, 4.0 + 0.5j])
    eb = np.array([9.0 + 0j, 1.0 + 0.1j])
    f = 0.4
    exact_q1 = (ea * eb) / (f * ea + (1.0 - f) * eb)
    near_q1 = ema_epsilon(ea, eb, f, ema_type='bruggeman', depolarization=1.0 - 1e-12)
    assert np.all(np.isfinite(near_q1))
    assert np.allclose(near_q1, exact_q1, rtol=1e-6)

    # Maxwell-Garnett plasmonic pole (den == 0) should stay finite
    mg_pole = ema_epsilon(np.array([1.0 + 0j]), np.array([-2.0 + 0j]), 0.0, ema_type='maxwell_garnett', depolarization=1.0 / 3.0)
    assert np.all(np.isfinite(mg_pole))


def test_oscillators_zero_broadening_and_ep_zero_finite():
    E = np.array([1.0, 2.0, 3.0, 4.0])
    assert np.all(np.isfinite(O.cody_lorentz_eps2(E, 50.0, 3.0, 0.0, 2.0, 0.0, -0.5, 0.5)))
    assert np.all(np.isfinite(O.gaussian_eps(E, 5.0, 3.0, 0.0)))
    assert np.all(np.isfinite(O.gaussian_eps(E, 5.0, 3.0, -0.5)))
    assert np.all(np.isfinite(O.cppb_eps(E, 1.0, 3.0, 0.0, 0.0, 0.0)))
    assert np.all(np.isfinite(O.cppb_eps(E, 1.0, 3.0, 0.0, -0.5, 0.0)))
    assert np.all(np.isfinite(O.cpm_eps(E, 1, 1.0, 3.0, 0.0)))
    assert np.all(np.isfinite(O.cpm_eps(E, 2, 1.0, 3.0, 0.0)))


def test_fitter_and_wvase_lm_handle_nan_measurements():
    wl = np.linspace(400.0, 800.0, 12)
    cfg = {
        'layers': [
            {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
            {'name': 'film', 'material': {'model': 'cauchy', 'params': {'A': 1.5, 'B': 0.005, 'C': 0.0}},
             'thickness': 50.0, 'fit_thickness': True, 'thickness_bounds': [10.0, 200.0], 'coherent': True},
            {'name': 'sub', 'material': 'Si', 'thickness': 'infinite', 'coherent': False},
        ],
        'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 10},
    }
    d, _ = generate_data(cfg, wl, [70.0], include_T=False, seed=3)
    d.psi[2, 0] = np.nan
    d.delta[5, 0] = np.nan
    f = Fitter(cfg, d)
    r = f._residual_both(f.params)
    assert np.all(np.isfinite(r))

    # wvase_lm exits immediately without wasting Jacobian calls if initial residual is NaN
    calls = {'n': 0}

    def nan_fun(x):
        calls['n'] += 1
        return np.full(6, np.nan)

    lm_res = wvase_lm(nan_fun, np.array([1.0, 2.0]), np.array([0.0, 0.0]), np.array([5.0, 5.0]))
    assert lm_res.reason == 'non_finite'
    assert calls['n'] == 1


def test_point_by_point_handles_zero_sigma_and_single_angle_nan():
    wl = np.linspace(400.0, 700.0, 6)
    cfg = {
        'layers': [
            {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
            {'name': 'film', 'material': {'model': 'cauchy', 'params': {'A': 1.6, 'B': 0.005, 'C': 0.0}},
             'thickness': 50.0, 'coherent': True},
            {'name': 'sub', 'material': 'Si', 'thickness': 'infinite', 'coherent': False},
        ],
        'fit': {'target': 'both', 'weighting': {'sigma_psi': 0.0, 'sigma_delta': 0.0}},
    }
    d, _ = generate_data(cfg, wl, [65.0, 75.0], include_T=False, seed=4)
    d.psi[2, 0] = np.nan   # only one angle is NaN; wavelength 2 should still solve via angle 75 deg
    n_out, k_out, ok = point_by_point(cfg, 1, d, None, 50.0, lambda w: (1.5, 0.0))
    assert ok.all()
    assert np.all(np.isfinite(n_out))


def test_wvase_mat_truncated_genosc_and_duplicate_ev(tmp_path):
    bad_gen = tmp_path / 'trunc.mat'
    bad_gen.write_text('header\nGENOSC\n0\n', encoding='utf-8')
    with pytest.raises(ValueError, match='不完整'):
        read_wvase_mat(str(bad_gen))

    dup_mat = tmp_path / 'dup.mat'
    dup_mat.write_text(
        'Test dup\neV\nNK\n0.0 1.5 0.0\n2.0 1.5 0.0\n2.0 1.5 0.0\n3.0 1.6 0.1\n',
        encoding='utf-8',
    )
    m = read_wvase_mat(str(dup_mat))
    assert np.all(np.isfinite(m.n_complex(np.array([450.0, 550.0]))))


def test_io_empty_repr_and_wvase_long_sort_and_mismatch(tmp_path):
    empty = EllipsometryData(wavelength=np.array([]), angles=[70.0],
                             psi=np.empty((0, 1)), delta=np.empty((0, 1)))
    assert '0 λ' in repr(empty)

    # Empty AOI section
    p_empty = tmp_path / 'empty_sec.dat'
    p_empty.write_text('% AOI = 70\n', encoding='utf-8')
    with pytest.raises(ValueError, match='沒有數據列'):
        _read_wvase_long(p_empty)

    # Descending nm order -> sorted ascending
    p_desc = tmp_path / 'desc.dat'
    p_desc.write_text('% AOI = 70\n800 20 120\n600 22 118\n400 25 115\n', encoding='utf-8')
    d = _read_wvase_long(p_desc)
    assert np.all(np.diff(d.wavelength) > 0)

    # Mismatched AOI lengths in _read_wvase_real -> clean ValueError
    p_mis = tmp_path / 'mis.dat'
    p_mis.write_text('VASEmethod header\nnm\nE 400 65 20 120 0.1 0.1\nE 500 65 21 119 0.1 0.1\nE 400 75 18 110 0.1 0.1\n',
                     encoding='utf-8')
    with pytest.raises(ValueError, match='不一致'):
        _read_wvase_real(p_mis)


def test_advanced_edge_cases():
    # profile_likelihood rejects missing param immediately without fitting
    wl = np.linspace(400.0, 700.0, 8)
    cfg = {
        'layers': [
            {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
            {'name': 'film', 'material': {'model': 'cauchy', 'params': {'A': 1.5, 'B': 0.0, 'C': 0.0}},
             'thickness': 50.0, 'fit_thickness': True, 'thickness_bounds': [10.0, 200.0], 'coherent': True},
            {'name': 'sub', 'material': 'Si', 'thickness': 'infinite', 'coherent': False},
        ],
        'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 5},
    }
    d, _ = generate_data(cfg, wl, [70.0], include_T=False, seed=5)
    with pytest.raises(ValueError, match='沒有勾選擬合'):
        profile_likelihood(cfg, d, None, 'NON_EXISTENT_PARAM')

    # kk_consistency filters non-positive wl and skips colliding Euv
    wl_bad = np.array([-100.0, 0.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0])
    n_arr = np.full_like(wl_bad, 1.5)
    k_arr = np.full_like(wl_bad, 0.01)
    kk = kk_consistency(wl_bad, n_arr, k_arr, uv_positions=[1239.841984 / 400.0, 8.0])
    assert np.isfinite(kk['rms'])

    # hampel_mask catches spike on clean/noiseless linear segment (mad == 0)
    y = np.linspace(10.0, 20.0, 21)
    y[10] += 5.0
    mask = hampel_mask(y)
    assert mask[10]
    assert mask.sum() == 1
