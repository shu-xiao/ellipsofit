"""KK 物理一致性檢查（advanced.kk_consistency）的回歸測試

審查 P0-1：49eab55 用 lsq_linear 把 UV/IR pole 鎖非負，但基底太少又幾乎共線，
結果本身就滿足 KK 的 ε（Drude+Lorentz、Si）被判不一致，而厚度猜錯反解出的 n,k 反而一致。
現在範圍外吸收改成一組固定位置的非負 pole（NNLS），這裡固定正、反對照。
資料全部是合成的解析模型。
"""
import copy

import numpy as np
import pytest

from ellipsometry.core import advanced as adv
from ellipsometry.core.generate import generate_data

WL = np.linspace(300.0, 2000.0, 171)
E = adv.HC / WL


def _nbtin_like(E):
    return 4.0 - 90.0 / (E ** 2 + 1j * 1.5 * E) + 20.0 / (5.0 ** 2 - E ** 2 - 1j * 2.0 * E)


GOOD = {
    'drude': lambda E: 3.0 - 60.0 / (E ** 2 + 1j * 0.8 * E),
    'drude+lorentz': _nbtin_like,
    'drude+lorentz_2': lambda E: 2.5 - 40.0 / (E ** 2 + 1j * 0.5 * E) + 10.0 / (4.5 ** 2 - E ** 2 - 1j * 1.2 * E),
    'lorentz': lambda E: 2.0 + 8.0 / (3.5 ** 2 - E ** 2 - 1j * 0.6 * E),
    'cauchy_like': lambda E: 2.1 + 0.02 * E ** 2 + 0j,
}

BAD = {
    # 透明區 ε₁ 隨能量下降：需要負強度的 pole 才能解釋
    'negative_pole': lambda E: 4.0 - 15.0 / (6.0 ** 2 - E ** 2) + 0j,
    # ε₂ 解釋不了的 ε₁ 凸起
    'lorentz+bump': lambda E: GOOD['lorentz'](E) + 3.0 * np.exp(-((E - 2.0) / 0.15) ** 2),
    'metal+bump': lambda E: _nbtin_like(E) + 0.8 * np.exp(-((E - 2.0) / 0.15) ** 2),
}


@pytest.mark.parametrize('name', sorted(GOOD))
def test_exact_kk_models_are_consistent(name):
    nk = np.sqrt(GOOD[name](E))
    out = adv.kk_consistency(WL, nk.real, nk.imag)
    assert out['consistent'], (name, out['rel_rms'], out['tol'])
    assert out['rel_rms'] < 0.003
    assert out['uv_amp'] >= 0 and out['ir_amp'] >= 0


@pytest.mark.parametrize('name', sorted(BAD))
def test_non_kk_eps_is_flagged(name):
    nk = np.sqrt(BAD[name](E))
    out = adv.kk_consistency(WL, nk.real, nk.imag)
    assert not out['consistent'], (name, out['rel_rms'], out['tol'])


def test_bump_location_is_reported():
    nk = np.sqrt(BAD['lorentz+bump'](E))
    out = adv.kk_consistency(WL, nk.real, nk.imag)
    assert out['worst_wavelength'] == pytest.approx(adv.HC / 2.0, rel=0.05)


def test_noisy_good_model_passes_and_tolerance_widens():
    """0.5% 逐點雜訊：門檻跟著雜訊放寬，正確的模型仍判一致；大的系統偏差仍抓得到"""
    rng = np.random.default_rng(1)
    nk = np.sqrt(GOOD['drude+lorentz'](E))
    f = 1.0 + 0.005 * rng.standard_normal((2, E.size))
    out = adv.kk_consistency(WL, nk.real * f[0], nk.imag * f[1])
    assert out['noise_rel'] > 0.002
    assert out['tol'] > adv.KK_REL_TOL
    assert out['consistent']
    nk = np.sqrt(BAD['lorentz+bump'](E))
    out = adv.kk_consistency(WL, nk.real * f[0], nk.imag * f[1])
    assert not out['consistent']


_METAL = {'model': 'gen_osc', 'layer': {'e1_offset': 4.0, 'egap': 0.0, 'poles': {}},
          'oscillators': [{'type': 'drude', 'amp': 90.0, 'br': 1.5},
                          {'type': 'lorentz', 'amp': 20.0, 'en': 5.0, 'br': 2.0}]}


def _cfg(t):
    return {'layers': [{'name': 'air', 'material': 'air', 'thickness': 'infinite'},
                       {'name': 'film', 'material': copy.deepcopy(_METAL), 'thickness': t,
                        'coherent': True, 'fit_thickness': False},
                       {'name': 'sub', 'material': 'Si', 'thickness': 'infinite'}],
            'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 5}}


def test_pbp_true_thickness_of_thin_metal_is_consistent():
    """10 nm 金屬膜（無雜訊）：真實厚度反解的 n,k 必須判一致，且殘差在真值附近最小。

    也記錄一個限制：厚度猜錯（6–15 nm）反解出的 n,k 同樣滿足 KK，
    所以這個檢查只說明 n,k 是否物理，不能拿來確認薄金屬膜的厚度。
    """
    wl = np.arange(300.0, 2001.0, 10.0)
    d, _ = generate_data(_cfg(10.0), wl, [65, 70, 75], include_T=False,
                         noise_psi=0.0, noise_delta=0.0, seed=1)
    rel = {}
    for t in (6.0, 10.0, 15.0):
        out = adv.pbp_with_kk(_cfg(t), d, 1)
        assert np.mean(out['ok']) > 0.95
        rel[t] = out['kk']['rel_rms']
        assert out['kk']['consistent'], (t, out['kk']['rel_rms'], out['kk']['tol'])
    assert rel[10.0] < rel[6.0] and rel[10.0] < rel[15.0]
    assert rel[10.0] < 0.002
