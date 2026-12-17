"""Regression and behavior tests for Tier 2 performance optimizations:
1. autofit.point_by_point using _coh_r_sp_parratt
2. Python & JS Cody-Lorentz KK grid LRU caching
3. Fitter._LayerUpdater dynamic-layer _nk_memo (skip dispersion on thickness-only updates, invalidate on material/EMA change)
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from ellipsometry.core import oscillators as osc
from ellipsometry.core.autofit import point_by_point
from ellipsometry.core.fitter import Fitter
from ellipsometry.core.generate import generate_data
from ellipsometry.core.io import EllipsometryData

ROOT = Path(__file__).resolve().parent.parent


def test_cody_lorentz_cache_hit_identical_and_fast():
    E = np.linspace(0.6, 5.5, 200)
    osc._CODY_KK_CACHE.clear()
    t0 = time.perf_counter()
    e1 = osc.cody_lorentz_eps(E, 25.0, 4.0, 1.2, 1.8, 2.0, 0.2, 0.1)
    dt_miss = time.perf_counter() - t0
    assert len(osc._CODY_KK_CACHE) == 1

    t1 = time.perf_counter()
    e2 = osc.cody_lorentz_eps(E, 25.0, 4.0, 1.2, 1.8, 2.0, 0.2, 0.1)
    dt_hit = time.perf_counter() - t1
    np.testing.assert_array_equal(e1, e2)
    assert dt_hit < dt_miss * 0.5

    # Different E array still reuses the cached KK grid
    e3 = osc.cody_lorentz_eps(E[::2], 25.0, 4.0, 1.2, 1.8, 2.0, 0.2, 0.1)
    np.testing.assert_allclose(e3, e1[::2], rtol=1e-12, atol=1e-12)
    assert len(osc._CODY_KK_CACHE) == 1


def test_layer_updater_skips_dispersion_on_thickness_only_and_invalidates_on_ema(monkeypatch):
    wl = np.linspace(400.0, 800.0, 25)
    data = EllipsometryData(wavelength=wl, angles=[70.0],
                            psi=np.full((25, 1), 25.0), delta=np.full((25, 1), 120.0))
    cfg = {
        'layers': [
            {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
            {'name': 'rough', 'material': {'model': 'ema', 'material_a': 'below', 'material_b': 'air',
                                           'params': {'fraction': 0.5}},
             'thickness': 2.0, 'fit_thickness': True, 'thickness_bounds': [0.0, 20.0], 'coherent': True},
            {'name': 'film', 'material': {'model': 'cauchy', 'params': {'A': 1.5, 'B': 0.005, 'C': 0.0}, 'fit': ['A']},
             'thickness': 50.0, 'fit_thickness': True, 'thickness_bounds': [5.0, 200.0], 'coherent': True},
            {'name': 'sub', 'material': 'Si', 'thickness': 'infinite', 'coherent': False},
        ],
        'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 2},
    }
    f = Fitter(cfg, data)
    film_mat = f._layer_updater._layers[2].material
    rough_mat = f._layer_updater._layers[1].material
    calls = {'film': 0, 'rough': 0}

    orig_film_nk = film_mat.n_complex
    orig_rough_nk = rough_mat.n_complex

    def count_film(w):
        calls['film'] += 1
        return orig_film_nk(w)

    def count_rough(w):
        calls['rough'] += 1
        return orig_rough_nk(w)

    monkeypatch.setattr(film_mat, 'n_complex', count_film)
    monkeypatch.setattr(rough_mat, 'n_complex', count_rough)

    p = f.params.copy()
    r1 = f._residual_both(p)
    c1_film, c1_rough = calls['film'], calls['rough']
    assert c1_film >= 1 and c1_rough == 1

    # Perturb only film thickness -> neither film nor EMA roughness should recompute n_complex
    p['L2__thickness'].value = 55.0
    r2 = f._residual_both(p)
    assert not np.allclose(r1, r2)
    assert calls['film'] == c1_film and calls['rough'] == c1_rough

    # Perturb film Cauchy A -> both film AND coupled EMA roughness MUST recompute
    p['L2__A'].value = 1.8
    r3 = f._residual_both(p)
    assert not np.allclose(r2, r3)
    assert calls['film'] > c1_film and calls['rough'] == c1_rough + 1
    # _nk_cache still contains only static layers (air, Si)
    assert len(f._nk_cache) == 2


def test_point_by_point_parratt_recovers_nk():
    wl = np.linspace(400.0, 900.0, 25)
    cfg = {
        'layers': [
            {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
            {'name': 'film', 'material': {'model': 'cauchy', 'params': {'A': 2.0, 'B': 0.01, 'C': 0.0}},
             'thickness': 60.0, 'coherent': True},
            {'name': 'sub', 'material': 'Si', 'thickness': 'infinite', 'coherent': False},
        ],
        'fit': {'target': 'both', 'engine': 'wvase'},
    }
    d, _ = generate_data(cfg, wl, [65.0, 70.0, 75.0], noise_psi=0.0, noise_delta=0.0, include_T=False)
    n_est, k_est, ok = point_by_point(cfg, 1, d, None, 60.0, lambda w: (1.9, 0.05))
    assert int(ok.sum()) == len(wl)
    n_true = 2.0 + 0.01 / (wl / 1000.0) ** 2
    assert np.max(np.abs(n_est - n_true)) < 1e-3
    assert np.max(np.abs(k_est)) < 1e-3


def test_js_cody_lorentz_cache_identical_and_fast():
    node = shutil.which('node')
    if not node:
        pytest.skip('node not installed')
    script = r"""
const fs = require('fs');
const vm = require('vm');
const ctx = {self: {}};
vm.runInNewContext(fs.readFileSync('webapp/core.js', 'utf8'), ctx);
const EFCore = ctx.self.EFCore;
const wl = Array.from({length: 100}, (_, i) => 300 + i * 10);
const spec = {
  model: 'gen_osc',
  layer: {e1_offset: 2.0, egap: 0.0, poles: {}},
  oscillators: [{type: 'cody_lorentz', amp: 25, en: 4.0, br: 1.2, Eg: 1.8, Ep: 2.0, Et: 0.2, Eu: 0.1}],
};
const t0 = performance.now();
const e1 = EFCore.epsilonOf(spec, wl);
const dtMiss = performance.now() - t0;
const t1 = performance.now();
const e2 = EFCore.epsilonOf(spec, wl);
const dtHit = performance.now() - t1;
let maxDiff = 0;
for (let i = 0; i < e1.length; i++) {
  maxDiff = Math.max(maxDiff, Math.abs(e1[i].re - e2[i].re), Math.abs(e1[i].im - e2[i].im));
}
console.log(JSON.stringify({dtMiss, dtHit, maxDiff}));
"""
    p = subprocess.run([node, '-e', script], cwd=str(ROOT), capture_output=True, text=True, encoding='utf-8', check=True)
    res = json.loads(p.stdout)
    assert res['maxDiff'] == 0.0
    assert res['dtHit'] < res['dtMiss'] * 0.5
