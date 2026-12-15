"""Regression tests for code review batch 4 (security, numerical guards, frontend & scripts)."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ellipsometry.core.dispersion import MaterialLibrary
from ellipsometry.core.fitter import Fitter
from ellipsometry.core.io import EllipsometryData, _fast_load

ROOT = Path(__file__).resolve().parent.parent


def test_material_library_blocks_path_traversal():
    for bad in ('../README', '../../etc/passwd', 'sub/Si', 'sub\\Si', '/etc/passwd', ''):
        with pytest.raises(ValueError):
            MaterialLibrary.get(bad)


def test_fitter_sanitizes_zero_and_nan_sigma():
    wl = np.linspace(400.0, 800.0, 15)
    psi = np.full((15, 1), 25.0)
    delta = np.full((15, 1), 120.0)
    sp = np.full((15, 1), 0.05)
    sd = np.full((15, 1), 0.1)
    sp[0, 0] = 0.0
    sp[3, 0] = np.nan
    sd[1, 0] = -0.2
    sd[4, 0] = np.inf
    data = EllipsometryData(wavelength=wl, angles=[70.0], psi=psi, delta=delta,
                            sigma_psi=sp, sigma_delta=sd)
    cfg = {
        'layers': [
            {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
            {'name': 'film', 'material': {'model': 'cauchy', 'params': {'A': 1.5, 'B': 0.005, 'C': 0.0}},
             'thickness': 50.0, 'fit_thickness': True, 'thickness_bounds': [5.0, 200.0], 'coherent': True},
            {'name': 'sub', 'material': 'Si', 'thickness': 'infinite', 'coherent': False},
        ],
        'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 5},
    }
    f = Fitter(cfg, data)
    r = f._residual_both(f.params)
    assert np.all(np.isfinite(r))


def test_global_search_ignores_nan_first_start(monkeypatch):
    wl = np.linspace(400.0, 800.0, 10)
    data = EllipsometryData(wavelength=wl, angles=[70.0],
                            psi=np.full((10, 1), 25.0), delta=np.full((10, 1), 120.0))
    cfg = {
        'layers': [
            {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
            {'name': 'film', 'material': {'model': 'cauchy', 'params': {'A': 1.5, 'B': 0.005, 'C': 0.0}},
             'thickness': 50.0, 'fit_thickness': True, 'thickness_bounds': [10.0, 100.0], 'coherent': True},
            {'name': 'sub', 'material': 'Si', 'thickness': 'infinite', 'coherent': False},
        ],
        'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 2,
                'global': {'method': 'grid', 'n_per_param': 3, 'iterations': 1}},
    }
    f = Fitter(cfg, data)
    call_idx = {'n': 0}

    def fake_local(res_fn, p0, max_iter, abort_check, verbose):
        out = p0.copy()
        out['L1__thickness'].value = 20.0 + 15.0 * call_idx['n']
        return out, {}

    def fake_res(p):
        call_idx['n'] += 1
        if call_idx['n'] == 1:
            return np.full(20, np.nan)
        return np.full(20, 1.0)

    monkeypatch.setattr(f, '_local_fit', fake_local)
    best_p, results = f._global_search(fake_res, f.params, None, verbose=False)
    assert len(results) >= 2
    assert np.isfinite(results[0][0])
    assert np.isnan(results[-1][0])
    assert best_p['L1__thickness'].value == pytest.approx(results[0][1]['L1__thickness'])
    assert best_p['L1__thickness'].value != pytest.approx(results[-1][1]['L1__thickness'])


def test_fast_load_preserves_scientific_notation_first_row(tmp_path):
    p = tmp_path / 'sci.dat'
    p.write_text('3.0e2 25.1 120.2\n4.0e2 26.2 119.8\n5.0E2 27.3 118.5\n', encoding='utf-8')
    tbl = _fast_load(p)
    assert len(tbl) == 3
    assert float(tbl.iloc[:, 0].to_numpy(dtype=float)[0]) == pytest.approx(300.0)


def test_classify_data_file_temperature_and_thickness_not_T():
    node = shutil.which('node')
    if not node:
        pytest.skip('node not installed')
    script = r"""
const fs = require('fs');
const vm = require('vm');
const ctx = {self: {}};
vm.runInNewContext(fs.readFileSync('webapp/core.js', 'utf8'), ctx);
const c = ctx.self.EFCore.classifyDataFile;
const out = {
  tempK: c('NbTiN_T300K.dat', '400 20 120\n500 22 118\n'),
  tempC: c('sample_T25C.dat', '400 20 120\n500 22 118\n'),
  thkNm: c('Au_T15nm.dat', '400 20 120\n500 22 118\n'),
  realT: c('sample_T.dat', '400 0.85\n500 0.87\n'),
  realT1: c('sample_T1.dat', '400 0.85\n500 0.87\n'),
};
console.log(JSON.stringify(out));
"""
    p = subprocess.run([node, '-e', script], cwd=str(ROOT), capture_output=True, text=True, check=True)
    res = json.loads(p.stdout)
    assert res['tempK'] == 'R'
    assert res['tempC'] == 'R'
    assert res['thkNm'] == 'R'
    assert res['realT'] == 'T'
    assert res['realT1'] == 'T'


def test_digitize_exclude_red_option_honored():
    node = shutil.which('node')
    if not node:
        pytest.skip('node not installed')
    script = r"""
const dig = require('./webapp/digitize.js');
const W = 20, H = 20;
const rgba = new Uint8ClampedArray(W * H * 4);
for (let i = 0; i < W * H; i++) {
  rgba[i * 4] = 240; rgba[i * 4 + 1] = 240; rgba[i * 4 + 2] = 240; rgba[i * 4 + 3] = 255;
}
// Draw a dark red horizontal line at y = 10 (r=180, g=20, b=20)
for (let x = 4; x < 16; x++) {
  const i = (10 * W + x) * 4;
  rgba[i] = 180; rgba[i + 1] = 20; rgba[i + 2] = 20;
}
const ex = dig.buildDarknessMap(rgba, W, H, {excludeRed: true});
const keep = dig.buildDarknessMap(rgba, W, H, {excludeRed: false});
console.log(JSON.stringify({ex: ex[10 * W + 10], keep: keep[10 * W + 10]}));
"""
    p = subprocess.run([node, '-e', script], cwd=str(ROOT), capture_output=True, text=True, check=True)
    res = json.loads(p.stdout)
    assert res['ex'] == 0
    assert res['keep'] > 20


def test_index_html_and_scripts_batch4_guards():
    html = (ROOT / 'webapp' / 'index.html').read_text(encoding='utf-8')
    assert "altM.layers[c.roughness ? c.film + 1 : c.film]" in html
    assert "excludeBand: excl" in html
    assert "excludeBands:" not in html
    assert "delete jsData._rawR;" in html
    assert "delete jsData._rawT;" in html

    bat = (ROOT / 'run_web_wsl.bat').read_text(encoding='utf-8')
    assert 'wsl.exe --cd "%~dp0."' in bat

    desktop = (ROOT / 'ellipsofit.desktop').read_text(encoding='utf-8')
    assert 'cd %k/..' not in desktop
    assert 'Path=%k/..' not in desktop
