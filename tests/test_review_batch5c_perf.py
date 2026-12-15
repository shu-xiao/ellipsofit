"""Equivalence and regression tests for Batch 5C performance optimizations."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'webapp'))

from ellipsometry.core.dispersion import Constant
from ellipsometry.core.fitter import Fitter
from ellipsometry.core.generate import generate_data
from ellipsometry.core.multifit import MultiFitter
from ellipsometry.core.tmm_calc import Layer, calculate, convolution_profile
from ellipsometry.core.wvase_fit import wvase_statistics


def _cauchy_cfg(thk=50.0, t_weight=200.0):
    return {
        'layers': [
            {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
            {'name': 'film', 'material': {'model': 'cauchy', 'params': {'A': 1.52, 'B': 0.004, 'C': 0.0},
                                          'fit': ['A'], 'bounds': {'A': [1.2, 2.2]}},
             'thickness': thk, 'fit_thickness': True, 'thickness_bounds': [10.0, 200.0], 'coherent': True},
            {'name': 'sub', 'material': 'Al2O3', 'thickness': 5e5, 'coherent': False},
        ],
        'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 15,
                'weighting': {'T_weight_percent': t_weight}},
    }


@pytest.mark.parametrize('include_T', [False, True])
def test_fitter_single_jacobian_stats_match_independent_and_skip_flag(include_T):
    wl = np.linspace(400.0, 800.0, 20)
    truth = _cauchy_cfg(60.0, t_weight=150.0)
    d, T = generate_data(truth, wl, [65.0, 75.0], noise_psi=0.02, noise_delta=0.05,
                         noise_T=0.002, include_T=include_T, seed=11)

    init = _cauchy_cfg(52.0, t_weight=150.0)
    f = Fitter(init, d, T if include_T else None)
    r_full = f.fit(verbose=False, compute_stats=True)

    # Compare against independent wvase_statistics + _statistical_errors
    names = f._vary_names(f.params)
    p_fit = f.params.copy()
    for n, val in r_full.params.items():
        p_fit[n].value = val
    x = np.array([p_fit[n].value for n in names])
    lo = [p_fit[n].min for n in names]
    hi = [p_fit[n].max for n in names]
    ref_w = wvase_statistics(
        f._params_fun(p_fit, names, f._wvase_stat_residual),
        x, lo, hi, r_full.mse, f.convergence['derivative_increment'])
    ref_s = f._statistical_errors(p_fit, names)

    for i, n in enumerate(names):
        assert r_full.params_fom90[n] == pytest.approx(ref_w['fom90'][i], rel=1e-10)
        assert r_full.params_stderr[n] == pytest.approx(ref_w['stderr'][i], rel=1e-10)
        assert r_full.params_stat90[n] == pytest.approx(ref_s['stat90'][i], rel=1e-10)
    assert np.allclose(r_full.correlation, ref_w['correlation'], rtol=1e-10, atol=1e-12)

    # compute_stats=False skips stats but gives identical fit
    f2 = Fitter(_cauchy_cfg(52.0, t_weight=150.0), d, T if include_T else None)
    r_fast = f2.fit(verbose=False, compute_stats=False)
    assert r_fast.params_fom90 is None
    assert r_fast.params_stat90 is None
    assert r_fast.correlation is None
    assert r_fast.mse == pytest.approx(r_full.mse, rel=1e-12)


def test_multifitter_single_jacobian_stats_and_skip_flag():
    wl = np.linspace(400.0, 800.0, 15)
    c1 = _cauchy_cfg(50.0, t_weight=120.0)
    c2 = _cauchy_cfg(80.0, t_weight=180.0)
    d1, T1 = generate_data(c1, wl, [70.0], noise_psi=0.02, noise_delta=0.05, noise_T=0.002, include_T=True, seed=1)
    d2, T2 = generate_data(c2, wl, [70.0], noise_psi=0.02, noise_delta=0.05, noise_T=0.002, include_T=True, seed=2)

    mf = MultiFitter(
        [{'name': 's1', 'config': _cauchy_cfg(45.0, 120.0), 'data': d1, 'T_data': T1},
         {'name': 's2', 'config': _cauchy_cfg(75.0, 180.0), 'data': d2, 'T_data': T2}],
        couplings=[{'param': 'S1__L1__A', 'to': 'S0__L1__A', 'mode': 'ratio', 'value': 1.0}],
    )
    r = mf.fit(verbose=False, compute_stats=True)
    assert r.params_fom90 is not None and r.params_stat90 is not None
    assert all(np.isfinite(v) for v in r.params_fom90.values())
    assert all(np.isfinite(v) for v in r.params_stat90.values())

    r_no = mf.fit(verbose=False, compute_stats=False)
    assert r_no.params_fom90 is None and r_no.params_stat90 is None
    assert r_no.mse == pytest.approx(r.mse, rel=1e-12)


def test_nonideal_batched_angle_spread_matches_manual_loop():
    wl = np.linspace(400.0, 800.0, 12)
    layers = [
        Layer('air', Constant(1.0, 0.0), np.inf, False),
        Layer('film', Constant(2.1, 0.15), 45.0, True),
        Layer('sub', Constant(1.75, 0.0), 5e5, False),
    ]
    aois = [65.0, 70.0, 75.0]
    ni = {'thickness_nonuniformity': 0.0, 'bandwidth': 0.0, 'angle_spread': 2.0,
          'n_points': 5, 'profile': 'gaussian'}
    batched = calculate(layers, wl, aois, compute_transmission=True, nonideal=ni)

    u, w = convolution_profile(5, 'gaussian')
    Spp = np.zeros((wl.size, len(aois)))
    Sss = np.zeros((wl.size, len(aois)))
    Sps = np.zeros((wl.size, len(aois)), dtype=complex)
    for uk, wk in zip(u, w):
        da = 0.5 * 2.0 * uk
        r = calculate(layers, wl, [a + da for a in aois], compute_transmission=False)
        Spp += wk * r.S_pp
        Sss += wk * r.S_ss
        Sps += wk * r.S_ps
    assert np.allclose(batched.S_pp, Spp, rtol=1e-12, atol=1e-12)
    assert np.allclose(batched.S_ss, Sss, rtol=1e-12, atol=1e-12)
    assert np.allclose(batched.S_ps, Sps, rtol=1e-12, atol=1e-12)


def test_webapi_clean_fast_path_handles_finite_and_nonfinite_arrays():
    import webapi

    finite = np.array([[1.0, 2.5], [3.0, 4.0]])
    assert webapi._clean(finite) == [[1.0, 2.5], [3.0, 4.0]]

    nonfin = np.array([1.0, np.nan, np.inf, -np.inf, 2.0])
    assert webapi._clean(nonfin) == [1.0, None, None, None, 2.0]

    assert webapi._clean(np.array([1, 2, 3], dtype=np.int64)) == [1, 2, 3]
    assert webapi._clean(np.array([True, False])) == [True, False]
    assert webapi._clean(np.array([], dtype=float)) == []
    # Valid JSON output
    s = json.dumps(webapi._clean({'a': nonfin, 'b': finite}), allow_nan=False)
    assert json.loads(s)['a'][1] is None
