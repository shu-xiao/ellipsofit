"""
WVASE 對照 regression test

1. GenOsc 振幅 style（WVASE 手冊 Vol2 8-9/8-10、8-16）：
   Lor.0 / Lor.1 / Lor.2 及 cm⁻¹ 版本（.5/.6/.7）換算後應給相同 ε
2. 舊版 config（不寫 style）行為不變：lorentz = Lor.2、gaussian = Gau.0
3. Fitter：擬合中的層不進 nk 快取，固定層只算一次；有無快取結果一致
4. model_options 背面修正設定解析

執行：python3 -m pytest tests/test_wvase_regression.py -q
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from ellipsometry.core.dispersion import GenOsc, GenOscOscillator, Pole, MaterialLibrary
from ellipsometry.core.fitter import Fitter, parse_backside_options
from ellipsometry.core.tmm_calc import Layer, calculate

WL = np.linspace(250, 2000, 50)
from ellipsometry.core.units import HC_eVnm
CM1 = HC_eVnm * 1e-7       # eV per cm⁻¹


def _eps(osc):
    return GenOsc(e1_offset=0.0, oscillators=[osc]).epsilon(WL)


@pytest.mark.parametrize('typ', ['lorentz', 'gaussian'])
def test_styles_equivalent(typ):
    A0, En, Br = 2.0, 3.0, 0.8
    ref = _eps(GenOscOscillator(type=typ, amp=A0, en=En, br=Br, style=0))
    variants = [
        GenOscOscillator(type=typ, amp=A0 * Br, en=En, br=Br, style=1),
        GenOscOscillator(type=typ, amp=A0 * Br / En, en=En, br=Br, style=2),
        GenOscOscillator(type=typ, amp=A0, en=En / CM1, br=Br / CM1, style=5),
        GenOscOscillator(type=typ, amp=A0 * Br / CM1, en=En / CM1, br=Br / CM1, style=6),
        GenOscOscillator(type=typ, amp=A0 * Br / En, en=En / CM1, br=Br / CM1, style=7),
    ]
    for v in variants:
        np.testing.assert_allclose(_eps(v), ref, rtol=1e-9, atol=1e-12)


def test_lor0_formula():
    """Lor.0 = Amp·Br·En/(En²−E²−iBr·E)：ε2(En) = Amp"""
    A, En, Br = 1.7, 2.5, 0.4
    E = HC_eVnm / WL
    expect = A * Br * En / (En**2 - E**2 - 1j * Br * E)
    got = GenOsc(e1_offset=0.0, kk_n_grid=60000,
                 oscillators=[GenOscOscillator(type='lorentz', amp=A, en=En, br=Br, style=0)]
                 ).epsilon(WL)
    np.testing.assert_allclose(got, expect, rtol=2e-3, atol=2e-4)


def test_legacy_default_unchanged():
    """不寫 style 的舊 config：lorentz 為 Lor.2（Amp·En²），gaussian 為 Gau.0"""
    A, En, Br = 1.3, 4.0, 0.9
    legacy = _eps(GenOscOscillator(type='lorentz', amp=A, en=En, br=Br))
    np.testing.assert_allclose(
        legacy, _eps(GenOscOscillator(type='lorentz', amp=A, en=En, br=Br, style=2)))
    legacy_g = _eps(GenOscOscillator(type='gaussian', amp=A, en=En, br=Br))
    np.testing.assert_allclose(
        legacy_g, _eps(GenOscOscillator(type='gaussian', amp=A, en=En, br=Br, style=0)))


def test_parse_backside_options():
    assert parse_backside_options({}) == {'n_reflections': 0.0, 'first_reflection': 1.0}
    o = parse_backside_options({'model_options': {'backside_reflections': '1.5',
                                                  'first_reflection': 0.9}})
    assert o == {'n_reflections': 1.5, 'first_reflection': 0.9}
    assert parse_backside_options(
        {'model_options': {'backside_reflections': 'inf'}})['n_reflections'] == np.inf


def _small_fit_config():
    return {
        'layers': [
            {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
            {'name': 'film', 'thickness': 30.0, 'coherent': True, 'fit_thickness': True,
             'thickness_bounds': [5, 80],
             'material': {'model': 'gen_osc', 'layer': {'e1_offset': 1.0},
                          'oscillators': [{'type': 'lorentz', 'amp': 3.0, 'en': 3.5,
                                           'br': 1.0, 'style': 0}],
                          'params': {}, 'fit': []}},
            {'name': 'sub', 'material': 'Al2O3', 'thickness': 1e6, 'coherent': False},
        ],
        'fit': {'target': 'both', 'max_iter': 5,
                'weighting': {'sigma_psi': 0.1, 'sigma_delta': 0.2}},
    }


def test_fitter_nk_cache_only_static_layers():
    from ellipsometry.core.io import EllipsometryData
    from ellipsometry.core.fitter import build_layers_from_params
    cfg = _small_fit_config()
    wl = np.linspace(300, 1500, 40)
    # 造一組假資料（不重要，只測快取行為）
    psi = np.full((len(wl), 2), 30.0)
    delta = np.full((len(wl), 2), 100.0)
    data = EllipsometryData(wavelength=wl, angles=[65.0, 70.0], psi=psi, delta=delta)
    f = Fitter(cfg, data)
    # 所有層材料參數都不 fit（只 fit 厚度）→ 全部是 static
    assert set(f._static_materials) == {0, 1, 2}
    r1 = f._residual_both(f.params)
    n_cache = len(f._nk_cache)
    r2 = f._residual_both(f.params)
    assert len(f._nk_cache) == n_cache            # 不會隨迭代變大
    np.testing.assert_allclose(r1, r2)
    # 無快取重算應一致
    layers = build_layers_from_params(cfg, f.params, f.mapping)
    res = calculate(layers, wl, [65.0, 70.0], compute_transmission=False)
    res_c = calculate(build_layers_from_params(cfg, f.params, f.mapping, f._static_materials),
                      wl, [65.0, 70.0], compute_transmission=False, nk_cache=f._nk_cache)
    np.testing.assert_allclose(res.psi, res_c.psi)
    np.testing.assert_allclose(res.delta, res_c.delta)


def test_fitted_material_not_cached():
    """材料參數在 fit 的層：每次重建且不進快取（不會拿到上一輪的 nk）"""
    from ellipsometry.core.io import EllipsometryData
    cfg = _small_fit_config()
    cfg['layers'][1]['material'] = {
        'model': 'cauchy', 'params': {'A': 1.5, 'B': 0.005, 'C': 0.0}, 'fit': ['A']}
    wl = np.linspace(300, 1500, 30)
    data = EllipsometryData(wavelength=wl, angles=[70.0],
                            psi=np.full((30, 1), 20.0), delta=np.full((30, 1), 150.0))
    f = Fitter(cfg, data)
    assert 1 not in f._static_materials
    p = f.params.copy()
    r_a = f._residual_both(p)
    p['L1__A'].value = 2.0
    r_b = f._residual_both(p)
    p['L1__A'].value = 1.5
    r_a2 = f._residual_both(p)
    assert not np.allclose(r_a, r_b)
    np.testing.assert_allclose(r_a, r_a2)
    # 快取裡只有 static 層（air, substrate）
    assert len(f._nk_cache) == 2
