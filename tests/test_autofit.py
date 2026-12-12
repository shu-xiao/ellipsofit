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
