"""Auto fit 迭代次數上限設定（Quick / Full / 套用後）與硬上限防護測試"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from ellipsometry.core import autofit as af
from ellipsometry.core.generate import generate_data

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / 'webapp'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(WEB))


def test_clamp_autofit_max_iter_bounds():
    assert af.clamp_autofit_max_iter(None) == af.AUTOFIT_REFINE_MAX_ITER == 60
    assert af.clamp_autofit_max_iter(0) == af.AUTOFIT_MIN_ITER == 5
    assert af.clamp_autofit_max_iter(-10) == 5
    assert af.clamp_autofit_max_iter(9999) == af.AUTOFIT_HARD_MAX_ITER == 300
    assert af.clamp_autofit_max_iter(120) == 120


def test_effective_max_iter_default_and_custom_caps():
    # 預設（無 context）：維持原本行為
    assert af._effective_max_iter(60, coarse=False) == 60
    assert af._effective_max_iter(40, coarse=False) == 40
    assert af._effective_max_iter(120, coarse=False) == 60
    assert af._effective_max_iter(15, coarse=True) == 15
    assert af._effective_max_iter(50, coarse=True) == 15

    # 調高至 180：精修可超過 60、粗掃維持 ≤ 15
    with af._iter_cap_context(180):
        assert af._effective_max_iter(60, coarse=False) == 180
        assert af._effective_max_iter(40, coarse=False) == 120
        assert af._effective_max_iter(15, coarse=True) == 15

    # 調低至 12：精修與粗掃皆受限於 12
    with af._iter_cap_context(12):
        assert af._effective_max_iter(60, coarse=False) == 12
        assert af._effective_max_iter(40, coarse=False) == 8
        assert af._effective_max_iter(15, coarse=True) == 12

    # 離開 context 後恢復預設（即使內部拋例外也一樣）
    with pytest.raises(RuntimeError):
        with af._iter_cap_context(200):
            raise RuntimeError('boom')
    assert af._effective_max_iter(120, coarse=False) == 60


def test_quick_and_staged_respect_custom_max_iter(monkeypatch):
    """quick_autofit 與 staged_autofit 傳入 max_iter 時，所有內部 _fit 皆遵守該上限"""
    seen_refine = []
    orig_fit = af.Fitter.fit

    def spy_fit(self, *args, **kwargs):
        mi = int(self.config.get('fit', {}).get('max_iter', 0))
        seen_refine.append(mi)
        return orig_fit(self, *args, **kwargs)

    monkeypatch.setattr(af.Fitter, 'fit', spy_fit)

    wl = np.linspace(400, 1200, 30)
    oscs = [{'type': 'drude', 'amp': 30.0, 'br': 1.2},
            {'type': 'lorentz', 'amp': 3.0, 'en': 3.0, 'br': 1.0}]
    truth = {
        'layers': [
            {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
            {'name': 'film', 'thickness': 25.0, 'coherent': True, 'fit_thickness': True,
             'material': {'model': 'gen_osc', 'layer': {'e1_offset': 2.0, 'egap': 0.0, 'poles': {}},
                          'oscillators': oscs,
                          'params': {'e1_offset': 2.0, 'poles': {},
                                     'oscillators': [{k: v for k, v in o.items() if k != 'type'} for o in oscs]},
                          'fit': [], 'bounds': {}}},
            {'name': 'sub', 'material': 'Si', 'thickness': 'infinite'},
        ],
        'model_options': {'angle_offset': 0.0, 'backside_reflections': 0.0},
        'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 50,
                'weighting': {'sigma_psi': 0.05, 'sigma_delta': 0.1}},
    }
    data, _ = generate_data(truth, wl, [70.0], noise_psi=0.0, noise_delta=0.0)

    seen_refine.clear()
    af.quick_autofit(truth, data, None, film_index=1, material='metal',
                     thickness_guess=25.0, variants=False, max_iter=12)
    assert seen_refine and max(seen_refine) <= 12

    seen_refine.clear()
    af.staged_autofit(truth, data, None, film_index=1, kind='simple', n_lorentz=1,
                      opts={'thickness_guess': 25.0, 'scan': False, 'pbp_points': 20, 'extras': False},
                      max_iter=14)
    assert seen_refine and max(seen_refine) <= 14


def test_webapi_and_html_iter_controls():
    import webapi
    webapi.load_reflection(str(WEB / 'demo_R.dat'))
    webapi.load_transmission(str(WEB / 'demo_T.dat'))
    cfg = {
        'model': {
            'layers': [
                {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
                {'name': 'film', 'material': {'model': 'cauchy', 'params': {'A': 1.5, 'B': 0.01, 'C': 0.0},
                                              'fit': [], 'bounds': {}},
                 'thickness': 40.0, 'coherent': True, 'fit_thickness': True},
                {'name': 'sub', 'material': 'Al2O3', 'thickness': 0.5e6, 'coherent': False, 'fit_thickness': False},
            ],
            'model_options': {'angle_offset': 0.0, 'backside_reflections': 0.0},
            'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 50,
                    'weighting': {'sigma_psi': 0.05, 'sigma_delta': 0.1, 'sigma_T': 0.005}},
        },
        'angles': [70.0], 'wavelength_range': [400, 1200], 'use_T': False,
    }
    out = json.loads(webapi.quick(
        json.dumps(cfg),
        json.dumps({'film': 1, 'material': 'metal', 'thickness': 40, 'variants': False, 'max_iter': 10}),
    ))
    assert out['candidates']

    html = (WEB / 'index.html').read_text(encoding='utf-8')
    for tok in ('id="iterBox"', 'id="iterQuick"', 'id="iterFull"', 'id="iterApply"', 'id="iterReset"', 'AUTO_ITER_MAX = 300'):
        assert tok in html
