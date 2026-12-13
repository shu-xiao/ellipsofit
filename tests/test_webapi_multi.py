"""網頁版介面：Generate Data 與多樣品擬合（共用光學常數、厚度各自獨立）"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'webapp'))

import pytest

webapi = pytest.importorskip('webapi')


def _model(thk):
    film = {'name': 'film', 'thickness': thk, 'coherent': True, 'fit_thickness': True,
            'thickness_bounds': [0, 500],
            'material': {'model': 'gen_osc', 'layer': {'e1_offset': 2.2, 'egap': 0, 'poles': {}},
                         'oscillators': [{'type': 'lorentz', 'amp': 6, 'en': 3.6, 'br': 1.2}],
                         'params': {'e1_offset': 2.2,
                                    'oscillators': [{'amp': 6, 'en': 3.6, 'br': 1.2}]},
                         'fit': ['oscillators[0].amp', 'oscillators[0].en', 'e1_offset'],
                         'bounds': {'oscillators[0].amp': [0, 100],
                                    'oscillators[0].en': [0.1, 10], 'e1_offset': [-20, 50]}}}
    return {'layers': [{'name': 'air', 'material': 'air', 'thickness': 'infinite'}, film,
                       {'name': 's', 'material': 'Al2O3', 'thickness': 5e5, 'coherent': False}],
            'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 50}}


def test_generate_and_multi_fit(tmp_path):
    files = {}
    for thk, nm in [(40, 'a'), (80, 'b')]:
        g = json.loads(webapi.generate(json.dumps({'model': _model(thk)}), json.dumps(
            {'wmin': 300, 'wmax': 2000, 'step': 20, 'angles': [65, 70, 75], 'noise_psi': 0.02,
             'noise_delta': 0.05, 'noise_T': 0.001, 'include_T': True, 'seed': thk})))
        assert g['n_wl'] == 86 and g['T_text']
        for k in ('R', 'T'):
            p = tmp_path / f'{nm}_{k}.dat'
            p.write_text(g[f'{k}_text'], encoding='utf-8')
            files[nm, k] = str(p)
    webapi.load_reflection(files['a', 'R'])
    webapi.load_transmission(files['a', 'T'])
    webapi.load_sample('B', files['b', 'R'], 'R')
    webapi.load_sample('B', files['b', 'T'], 'T')
    m = _model(30)
    for o in (m['layers'][1]['material']['oscillators'][0],
              m['layers'][1]['material']['params']['oscillators'][0]):
        o.update(amp=4, en=3.2)
    cfg = {'model': m, 'angles': [65, 70, 75], 'wavelength_range': [300, 2000], 'use_T': True,
           'main_name': 'A', 'samples': [{'name': 'B', 'thk': {'1': 70}}]}
    r = json.loads(webapi.multi_fit(json.dumps(cfg), None))
    p = r['params']
    assert r['mse'] < 1.5
    assert p['S0__L1__thickness'] == pytest.approx(40, abs=0.3)
    assert p['S1__L1__thickness'] == pytest.approx(80, abs=0.5)
    assert p['S0__L1__oscillators_0__en'] == pytest.approx(3.6, abs=0.02)
    # 光學常數共用：第 2 個樣品的振盪器參數不是獨立擬合參數
    assert 'S1__L1__oscillators_0__en' not in r['vary']
    assert [s['name'] for s in r['samples']] == ['A', 'B']
    assert set(r['stat90']) == set(r['fom90']) and set(r['samples'][0]['stat90'])   # 統計誤差欄
    webapi.remove_sample('B')
