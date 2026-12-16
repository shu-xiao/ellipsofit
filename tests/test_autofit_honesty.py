"""自動擬合要誠實回報：偏差時不給綠燈、錯誤不吞掉、Tauc-Lorentz 不偷改參數（review P1）。"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ellipsometry.core import autofit as af  # noqa: E402
from ellipsometry.core.generate import generate_data  # noqa: E402
from ellipsometry.core.oscillators import tauc_lorentz_eps  # noqa: E402

AIR = {'name': 'air', 'material': 'air', 'thickness': 'infinite'}
SI = {'name': 'sub', 'material': 'Si', 'thickness': 'infinite'}
METAL = af.quick_spec({'e1': 2.5, 'oscs': [{'type': 'drude', 'amp': 40.0, 'br': 0.4},
                                           {'type': 'lorentz', 'amp': 4.0, 'en': 3.2, 'br': 1.8}],
                       'pole': None}, fit=False)


def _ox(t):
    return {'name': 'ox', 'material': 'SiO2', 'thickness': t, 'coherent': True}


# ---------------------------------------------------------------- Quick 燈號
def test_quick_not_green_when_fixed_interlayer_is_wrong():
    """真值：10 nm 金屬 / 2.5 nm SiO2 / Si；模型把 SiO2 固定在 1.5 nm。

    以前基本模型給 10.27 ± 0.008 nm、綠燈；誤差棒不含固定參數，真值落在 30 個誤差棒外。
    """
    truth = {'layers': [AIR, {'name': 'film', 'material': METAL, 'thickness': 10.0, 'coherent': True},
                        _ox(2.5), SI], 'fit': {'target': 'both'}}
    d, _ = generate_data(truth, np.arange(300, 1701, 20.0), [65, 70, 75], noise_psi=0.02,
                         noise_delta=0.05, include_T=False, seed=1)
    start = {**truth, 'layers': [AIR, {'name': 'film', 'material': 'air', 'thickness': 10}, _ox(1.5), SI]}
    out = af.quick_autofit(start, d, None, material='metal', thickness_guess=10.0)
    base = out['candidates'][0]
    assert abs(base['thickness'] - 10.0) > 3 * base['fom90']['L1__thickness']  # 的確有偏差
    assert base['light'] != 'green'
    sys_ = base['thk_sys']
    assert sys_['exceeds_fom'] and sys_['total'] > sys_['limit']
    assert sys_['shifts']
    assert any('誤差棒沒有包含' in r for r in base['reasons'])


def test_green_candidate_with_large_daic_is_downgraded():
    c = {'light': 'green', 'reasons': ['檢查全部通過'], 'dAIC': 1403.0}
    af._downgrade_by_daic(c)
    assert c['light'] == 'yellow'
    assert any('AIC' in r and '10' in r for r in c['reasons'])
    c2 = {'light': 'green', 'reasons': ['檢查全部通過'], 'dAIC': 4.0}
    af._downgrade_by_daic(c2)
    assert c2['light'] == 'green'
    c3 = {'light': 'red', 'reasons': ['x'], 'dAIC': 50.0}
    af._downgrade_by_daic(c3)
    assert c3['light'] == 'red'


# ---------------------------------------------------------------- 錯誤回報
def _tiny_data():
    truth = {'layers': [AIR, {'name': 'film', 'material': 'Au_JC', 'thickness': 20, 'coherent': True}, SI],
             'fit': {'target': 'both'}}
    d, _ = generate_data(truth, np.arange(300, 1701, 50.0), [65, 70], seed=1)
    return truth, d


@pytest.mark.parametrize('runner', ['quick', 'staged'])
def test_missing_material_raises_instead_of_empty_result(runner):
    """以前基板材料打錯時兩個自動擬合都安靜地回傳 0 個候選。"""
    truth, d = _tiny_data()
    bad = {**truth, 'layers': [AIR, {'name': 'film', 'material': 'air', 'thickness': 10},
                               {'name': 'sub', 'material': 'NoSuchMaterial', 'thickness': 'infinite'}]}
    with pytest.raises(Exception, match='NoSuchMaterial'):
        if runner == 'quick':
            af.quick_autofit(bad, d, None, material='metal', thickness_guess=20)
        else:
            af.staged_autofit(bad, d, None, kind='simple', opts={'thickness_guess': 20})


def test_numerical_failures_are_reported_and_all_failed_raises():
    @af._reports_errors
    def all_fail():
        for _ in range(3):
            try:
                raise ValueError('singular matrix')
            except Exception as ex:
                af._note_error('_fit_candidate', ex)
        return {'candidates': []}

    with pytest.raises(af.AutofitError, match='singular matrix'):
        all_fail()

    @af._reports_errors
    def some_fail():
        try:
            raise FloatingPointError('overflow')
        except Exception as ex:
            af._note_error('_fit_candidate', ex)
        return {'candidates': [{'label': 'ok'}]}

    out = some_fail()
    assert len(out['errors']) == 1 and 'overflow' in out['errors'][0]

    @af._reports_errors
    def programming_error():
        try:
            raise TypeError('bad arg')
        except Exception as ex:
            af._note_error('_fit_candidate', ex)
        return {'candidates': []}

    with pytest.raises(TypeError):     # 程式錯誤直接往外丟，不混進候選
        programming_error()


def test_nested_calls_share_one_error_log():
    @af._reports_errors(raise_if_empty=False)
    def inner():
        try:
            raise ValueError('inner boom')
        except Exception as ex:
            af._note_error('inner', ex)
        return {'candidates': []}

    @af._reports_errors
    def outer():
        inner()
        return {'candidates': [{'label': 'x'}]}

    out = outer()
    assert any('inner boom' in e for e in out['errors'])


# ---------------------------------------------------------------- Tauc-Lorentz
def test_tauc_lorentz_eg_above_e0_is_not_clamped():
    E = np.linspace(0.5, 6.5, 61)
    eps = tauc_lorentz_eps(E, 100.0, 3.0, 2.0, 4.0)
    assert np.all(eps.imag[E <= 4.0] == 0.0)
    assert np.any(eps.imag[E > 4.0] > 0.0)
    # 以前 Eg 被夾到 E0=3：3–4 eV 之間會有吸收
    clamped = tauc_lorentz_eps(E, 100.0, 3.0, 2.0, 3.0 * (1 - 1e-9))
    assert np.max(np.abs(clamped.imag[(E > 3.0) & (E <= 4.0)])) > 1.0


def test_tauc_lorentz_eps1_still_kk_consistent_when_eg_above_e0():
    from scipy.integrate import quad
    A, E0, C, Eg = 100.0, 3.0, 2.0, 4.5

    def e2(x):
        return tauc_lorentz_eps(np.array([x]), A, E0, C, Eg).imag[0]

    for E in (1.0, 2.0, 4.0):    # 都在 Eg 以下，主值積分沒有奇點
        v, _ = quad(lambda x: x * e2(x) / (x * x - E * E), Eg, 400, limit=400)
        assert tauc_lorentz_eps(np.array([E]), A, E0, C, Eg).real[0] == pytest.approx(2 / np.pi * v, abs=5e-4)


def test_tauc_lorentz_c_clamp_warns():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        tauc_lorentz_eps(np.array([2.0]), 100.0, 3.0, 7.0, 1.0)
    assert any('2·E0' in str(x.message) for x in w)


def test_tauc_lorentz_bound_messages_say_what_happens():
    from ellipsometry.core.dispersion import create_dispersion
    from ellipsometry.core.fitter import check_tauc_lorentz_bounds
    from ellipsometry.core.tmm_calc import Layer
    mat = create_dispersion({'model': 'gen_osc', 'layer': {'e1_offset': 1.5, 'egap': 0, 'poles': {}},
                             'oscillators': [{'type': 'tauc_lorentz', 'amp': 80.0, 'en': 3.0, 'br': 7.0,
                                              'Eg': 4.0}]})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        msgs = check_tauc_lorentz_bounds([Layer('tl', mat, 30.0)])
    assert any('Eg' in m and 'WVASE' in m for m in msgs), msgs
    assert any('2·E0' in m and 'C 沒有作用' in m for m in msgs), msgs
