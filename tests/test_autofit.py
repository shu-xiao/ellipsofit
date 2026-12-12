"""Auto fit 模式 B（逐步建模）：用已知答案的模擬資料檢查能不能自己找回模型"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from ellipsometry.core.autofit import staged_autofit
from ellipsometry.core.generate import generate_data


def test_staged_autofit_recovers_lorentz_film():
    truth = {'layers': [
        {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
        {'name': 'film', 'thickness': 40.0, 'coherent': True, 'material': {
            'model': 'gen_osc', 'layer': {'e1_offset': 2.2, 'egap': 0.0, 'poles': {}},
            'oscillators': [{'type': 'lorentz', 'amp': 6.0, 'en': 3.6, 'br': 1.2}]}},
        {'name': 'sub', 'material': 'Al2O3', 'thickness': 5e5, 'coherent': False}],
        'fit': {'target': 'both'}}
    d, T = generate_data(truth, np.arange(300, 2001, 20.0), [65, 70, 75], noise_psi=0.02,
                         noise_delta=0.05, noise_T=0.001, include_T=True, seed=3)
    start = {**truth, 'layers': [truth['layers'][0], {'name': 'film', 'material': 'air',
                                                      'thickness': 10}, truth['layers'][2]]}
    out = staged_autofit(start, d, T, film_index=1, kind='dielectric')
    best = out['candidates'][0]
    assert best['thickness'] == pytest.approx(40.0, abs=0.5)
    assert best['mse'] < 1.5
    assert best['e1_offset'] == pytest.approx(2.2, abs=0.2)
    lor = [o for o in best['oscillators'] if o['type'] == 'lorentz' and 2 < o['en'] < 5]
    assert lor and lor[0]['en'] == pytest.approx(3.6, abs=0.05)
    assert 'dielectric' in out['pbp']


@pytest.mark.parametrize('thk', [8.0, 120.0])
def test_staged_simple_thickness_without_T(thk):
    """沒有 T 時，由簡入繁不可停在只用 Drude 定出的假厚度（8 nm 曾跑到 1.4 nm、120 nm 跑到 7.9 nm）"""
    from ellipsometry.core.autofit import quick_spec
    air = {'name': 'air', 'material': 'air', 'thickness': 'infinite'}
    sub = {'name': 'sub', 'material': 'Al2O3', 'thickness': 5e5, 'coherent': False}
    rep = {'e1': 2.0, 'oscs': [{'type': 'drude', 'amp': 60.0, 'br': 0.8},
                               {'type': 'lorentz', 'amp': 6.0, 'en': 2.5, 'br': 1.5}], 'pole': None}
    truth = {'layers': [air, {'name': 'film', 'material': quick_spec(rep, fit=False), 'thickness': thk,
                              'coherent': True}, sub], 'fit': {'target': 'both'}}
    d, _ = generate_data(truth, np.arange(300, 2001, 10.0), [65, 70, 75], noise_psi=0.02,
                         noise_delta=0.05, include_T=False, seed=1)
    start = {**truth, 'layers': [air, {'name': 'film', 'material': 'air', 'thickness': 10}, sub]}
    out = staged_autofit(start, d, None, film_index=1, kind='simple', n_lorentz=3)
    best = out['candidates'][0]
    assert abs(best['thickness'] - thk) < 0.1 * thk
    assert best['mse'] < 2.0
