"""Regression tests for code review Batch 5A (oscillators, Pyodide I/O, MultiFitter, autofit bounds, webapi, CI)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'webapp'))

from ellipsometry.core import oscillators as O
from ellipsometry.core.autofit import OSC_BOUNDS, _at_bounds, _is_dead
from ellipsometry.core.generate import generate_data
from ellipsometry.core.io import _NumpyTable
from ellipsometry.core.multifit import MultiFitter


def test_tauc_lorentz_zero_and_nonpositive_guards():
    E = np.linspace(0.5, 5.0, 20)
    for args in [
        (50.0, 3.5, 0.0, 1.0),    # C == 0
        (50.0, 0.0, 1.0, 0.0),    # E0 == 0
        (50.0, -2.0, 1.0, 0.0),   # E0 < 0
        (0.0, 3.5, 1.0, 1.0),     # A == 0
    ]:
        out = O.tauc_lorentz_eps(E, *args)
        assert out.shape == E.shape
        assert np.all(np.isfinite(out))
        assert np.all(out == 0.0)


def test_tanguy_edge_cases_finite():
    E = np.array([0.0, 0.5, 2.0, 3.0, 4.5])
    # Eg == 0 (previously hit digamma(0) -> NaN), R <= 0, A == 0
    for args in [
        (10.0, 0.0, 0.05, 0.02, 1.0),
        (10.0, 3.0, 0.05, 0.0, 1.0),
        (10.0, 3.0, 0.05, -0.02, 1.0),
        (0.0, 3.0, 0.05, 0.02, 1.0),
    ]:
        out = O.tanguy_eps(E, *args)
        assert out.shape == E.shape
        assert np.all(np.isfinite(out))
        assert np.all(out == 0.0)

    # Extreme lng (overflow/underflow guard) and br == 0 at E == 0
    out_hi = O.tanguy_eps(E, 10.0, 3.0, 0.05, 0.02, 1000.0)
    out_lo = O.tanguy_eps(E, 10.0, 3.0, 0.05, 0.02, -1000.0)
    out_z0 = O.tanguy_eps(E, 10.0, 3.0, 0.0, 0.02, 1.0)
    assert np.all(np.isfinite(out_hi))
    assert np.all(np.isfinite(out_lo))
    assert np.all(np.isfinite(out_z0))


def test_numpy_table_from_lines_empty_and_comments():
    for lines, has_header in [
        ([], False),
        ([], True),
        (['% comment only\n', '   \n'], False),
        (['wl psi delta\n'], True),
    ]:
        tbl = _NumpyTable.from_lines(lines, [], has_header)
        assert len(tbl) == 0


def test_autofit_weak_oscillator_not_flagged_dead_or_at_bounds():
    assert not _is_dead({'type': 'lorentz', 'amp': 0.05})
    assert not _is_dead({'type': 'lorentz', 'amp': 0.005})
    assert _is_dead({'type': 'lorentz', 'amp': 0.0})
    assert _is_dead({'type': 'lorentz', 'amp': 1e-6})

    class _DummyRes:
        def __init__(self, params):
            self.params = params

    spec = {'bounds': {'oscillators[0].amp': OSC_BOUNDS['amp']}}
    assert _at_bounds(_DummyRes({'L1__oscillators_0__amp': 0.05, 'L1__thickness': 50.0}), spec, 1, (1.0, 500.0)) == []
    assert _at_bounds(_DummyRes({'L1__oscillators_0__amp': 1e-6, 'L1__thickness': 50.0}), spec, 1, (1.0, 500.0)) == ['oscillators[0].amp']


def test_multifitter_uniqueness_fit():
    wl = np.linspace(400.0, 800.0, 15)
    base_cfg = {
        'layers': [
            {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
            {'name': 'film', 'material': {'model': 'cauchy', 'params': {'A': 1.5, 'B': 0.005, 'C': 0.0},
                                          'fit': ['A'], 'bounds': {'A': [1.2, 2.0]}},
             'thickness': 50.0, 'fit_thickness': True, 'thickness_bounds': [10.0, 200.0], 'coherent': True},
            {'name': 'sub', 'material': 'Si', 'thickness': 'infinite', 'coherent': False},
        ],
        'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 10},
    }
    d1, _ = generate_data(base_cfg, wl, [70.0], include_T=False, seed=1)
    cfg2 = json.loads(json.dumps(base_cfg))
    cfg2['layers'][1]['thickness'] = 80.0
    d2, _ = generate_data(cfg2, wl, [70.0], include_T=False, seed=2)

    mf = MultiFitter(
        [{'name': 's1', 'config': base_cfg, 'data': d1},
         {'name': 's2', 'config': cfg2, 'data': d2}],
        couplings=[{'param': 'S1__L1__A', 'to': 'S0__L1__A', 'mode': 'ratio', 'value': 1.0}],
    )
    rows = mf.uniqueness_fit('S0__L1__thickness', [45.0, 50.0, 55.0], max_iter=6, compute_stats=False)
    assert len(rows) == 3
    assert all(np.isfinite(r['mse']) and np.isfinite(r['mse0rel']) for r in rows)
    assert rows[1]['mse'] <= rows[0]['mse'] and rows[1]['mse'] <= rows[2]['mse']


def test_webapi_generate_rejects_oom_and_invalid_wavelengths():
    import webapi

    cfg = json.dumps({'model': {'layers': []}})
    for bad_opts in [
        {'wmin': 300, 'wmax': 1e12, 'step': 1e-6, 'angles': [70]},   # would OOM before size check
        {'wmin': 0, 'wmax': 800, 'step': 10, 'angles': [70]},        # wmin <= 0
        {'wmin': -100, 'wmax': 800, 'step': 10, 'angles': [70]},     # negative wmin
        {'wmin': 300, 'wmax': float('inf'), 'step': 10, 'angles': [70]},
    ]:
        with pytest.raises(ValueError):
            webapi.generate(cfg, json.dumps(bad_opts))


def test_pages_workflow_scopes_deploy_permissions():
    wf = yaml.safe_load((ROOT / '.github' / 'workflows' / 'pages.yml').read_text(encoding='utf-8'))
    top_perms = wf.get('permissions') or {}
    assert 'pages' not in top_perms
    assert 'id-token' not in top_perms
    deploy_perms = wf['jobs']['deploy'].get('permissions') or {}
    assert deploy_perms.get('pages') == 'write'
    assert deploy_perms.get('id-token') == 'write'


def test_run_gui_wsl_bat_avoids_repo_shell_interpolation():
    text = (ROOT / 'run_gui_wsl.bat').read_text(encoding='utf-8')
    assert 'wsl.exe --cd' in text
    assert '%REPO%' not in text
