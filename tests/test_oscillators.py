"""
第四批：GenOsc 振盪器（Vol2 Chapter 8）

主要檢查 KK 一致性：把解析 ε2 用獨立的數值 Hilbert 轉換（Maclaurin 法）算 ε1，
與解析 ε1 比對（容許一個常數差，來自積分上限截斷）。
"""
import os
import sys
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
from scipy.integrate import quad

from ellipsometry.core import oscillators as O
from ellipsometry.core.dispersion import GenOsc, GenOscOscillator, create_dispersion
from ellipsometry.core.units import HC_eVnm

H, EMAX = 0.002, 200.0
EG = np.arange(int(EMAX / H) + 1) * H
EQ = np.array([0.5, 1.0, 2.0, 3.0, 4.0, 5.0])


def _kk_mismatch(fn):
    e = fn(EG)
    d = np.interp(EQ, EG, O.kk_eps1_uniform(e.imag, H)) - np.interp(EQ, EG, e.real)
    return d - d.mean(), e.imag.min()


def test_kk_hilbert_against_quad():
    """數值 KK 本身：Lorentz ε2 → ε1 對解析解"""
    A, E0, G = 2.0, 3.0, 0.5
    e = A * E0 ** 2 / (E0 ** 2 - EG ** 2 - 1j * G * EG)
    e1 = O.kk_eps1_uniform(e.imag, H)
    assert np.allclose(np.interp(EQ, EG, e1), np.interp(EQ, EG, e.real), atol=2e-3)


@pytest.mark.parametrize('name,fn', [
    ('harmonic', lambda E: O.harmonic_eps(E, 1.5, 3.0, 0.5)),
    ('tolo', lambda E: O.tolo_eps(E, 1.0, 3.5, 0.3, 3.0, 0.2)),
    ('tauc_lorentz', lambda E: O.tauc_lorentz_eps(E, 125, 3.5, 2.5, 1.1)),
    ('tauc_lorentz_eg0', lambda E: O.tauc_lorentz_eps(E, 30, 4.0, 1.0, 0.0)),
    ('gaussian', lambda E: O.gaussian_eps(E, 5, 3, 0.8)),
    ('cpm0', lambda E: O.cpm_eps(E, 0, 1, 3, 0.2)),
    ('cpm1', lambda E: O.cpm_eps(E, 1, 1, 3, 0.2)),
    ('tanguy', lambda E: O.tanguy_eps(E, 10, 3, 0.05, 0.02, np.log(50))),
])
def test_kk_consistency(name, fn):
    mis, e2min = _kk_mismatch(fn)
    assert np.abs(mis).max() < 3e-3, mis
    if name != 'tolo':
        assert e2min >= -1e-9


def test_tauc_lorentz_manual_example():
    """手冊圖 8-23（ε∞ = 1, A = 125, En = 3.5, C = 2.5, Eg = 1.1）：ε1 峰約 20.5 在 ~2.4 eV"""
    E = np.linspace(0.7, 5, 400)
    e = 1 + O.tauc_lorentz_eps(E, 125, 3.5, 2.5, 1.1)
    assert 19.5 < e.real.max() < 21.5
    assert 2.2 < E[np.argmax(e.real)] < 2.7
    assert 21 < e.imag.max() < 24


def test_cody_lorentz():
    p = dict(A=80, E0=3.8, br=2.2, Eg=1.6, Ep=1.2, Et=0.045, Eu=1.8)
    e2 = O.cody_lorentz_eps2(EG, *p.values())
    assert e2.min() >= 0
    Et = p['Eg'] + p['Et']
    i = np.searchsorted(EG, Et)
    assert abs(e2[i] - e2[i - 1]) < 1e-3          # Urbach 銜接連續
    # ε1：數值 KK（較粗格點）對 quad 主值積分
    E = 3.0
    ref = 2 / np.pi * quad(lambda x: x * O.cody_lorentz_eps2(np.array([x]), *p.values())[0]
                           / (x + E), 0, 200, weight='cauchy', wvar=E, limit=400)[0]
    got = O.cody_lorentz_eps(np.array([E]), *p.values()).real[0]
    assert got == pytest.approx(ref, abs=0.02)
    # 手冊圖 8-26：ε2 峰約 27–28 在 ~3.7 eV
    Es = np.linspace(1, 5, 401)
    e2s = O.cody_lorentz_eps2(Es, *p.values())
    assert 26 < e2s.max() < 29 and 3.5 < Es[np.argmax(e2s)] < 3.9


def test_harmonic_styles_match_lorentz_rules():
    E = np.linspace(1, 5, 50)
    wl = HC_eVnm / E
    A0, En, Br = 2.0, 3.0, 0.8
    ref = GenOsc(e1_offset=0, oscillators=[GenOscOscillator('harmonic', A0, En, Br, style=0)]).epsilon(wl)
    expect = A0 * Br * En / (En ** 2 - E ** 2 + Br ** 2 / 4 - 1j * Br * E)
    assert np.allclose(ref, expect)
    for st, amp in [(1, A0 * Br), (2, A0 * Br / En)]:
        v = GenOsc(e1_offset=0, oscillators=[GenOscOscillator('harmonic', amp, En, Br, style=st)]).epsilon(wl)
        assert np.allclose(v, ref)


def test_cppb_branches():
    E = np.linspace(1, 5, 9)
    z = 2 * 3 - 2 * E - 1j * 0.2
    assert np.allclose(O.cppb_eps(E, 1, 3, 0.2, 0.5, 0), (0.2 / z) ** 0.5)
    assert np.allclose(O.cppb_eps(E, 1, 3, 0.2, 0, 0), np.log(z))


def test_genosc_yaml_new_types():
    m = create_dispersion({'model': 'gen_osc', 'e1_offset': 1.0, 'oscillators': [
        {'type': 'cody_lorentz', 'amp': 80, 'en': 3.8, 'br': 2.2, 'Eg': 1.6, 'Ep': 1.2,
         'Et': 0.045, 'Eu': 1.8},
        {'type': 'tolo', 'amp': 0.0, 'en': 0.05, 'br': 0.001, 'elo': 0.09, 'blo': 0.001},
        {'type': 'cppb', 'amp': 0.1, 'en': 3.0, 'br': 0.1, 'mu': 0.5, 'phase': 0.2},
        {'type': 'tanguy', 'amp': 1, 'Eg': 3, 'br': 0.05, 'R': 0.02, 'lng': 3.9},
    ]})
    n = m.n_complex(np.array([400.0, 600.0]))
    assert np.all(np.isfinite(n))


# WVASE .mat 不在公開 repo；私人 repo 放在 private/data/substrate/，或用 ELLIPSOFIT_MAT_DIR 指定
_ROOT = Path(__file__).resolve().parents[1]
MAT_DIR = Path(os.environ.get('ELLIPSOFIT_MAT_DIR', _ROOT / 'private' / 'data' / 'substrate'))


@pytest.mark.parametrize('name,n500,tol', [
    ('MgO_g', 1.7436, 0.003),          # MgO 文獻 n(500 nm) ≈ 1.743
    ('Sapphire_tl', 1.774, 0.006),     # 藍寶石 n_o(500 nm) ≈ 1.774
    ('SiO2_Palik', 1.4623, 0.001),
])
def test_wvase_mat_files(name, n500, tol):
    from ellipsometry.core.wvase_mat import read_wvase_mat
    f = MAT_DIR / f'{name}.mat'
    if not f.exists():
        pytest.skip(f'沒有 {f}')
    n, k = read_wvase_mat(f).n_k(np.array([500.0]))
    assert n[0] == pytest.approx(n500, abs=tol)
    assert k[0] < 1e-4


def test_type26_is_cody_lorentz():
    from ellipsometry.core.wvase_mat import _parse_osc_line
    o = _parse_osc_line([1, 26, 0, 23.87, 5.15, 11.1, 2.09, 2.36, 0, 0.5], 'x')
    assert o.type == 'cody_lorentz'
    assert (o.Eg, o.Ep, o.Et, o.Eu) == (2.09, 2.36, 0, 0.5)


def test_genosc_fit_params_reach_model():
    """GUI 產生的 gen_osc 設定：擬合值寫在 params，必須影響材料（舊版被忽略）"""
    from ellipsometry.core.fitter import Fitter, build_layers_from_params
    from ellipsometry.core.io import EllipsometryData
    from ellipsometry.core.tmm_calc import calculate

    def cfg(amp):
        return {'layers': [
            {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
            {'name': 'film', 'thickness': 30.0, 'coherent': True, 'material': {
                'model': 'gen_osc', 'layer': {'e1_offset': 1.0, 'egap': 0.0, 'poles': {}},
                'oscillators': [{'type': 'lorentz', 'style': 0, 'amp': amp, 'en': 3.5, 'br': 0.6}],
                'params': {'e1_offset': 1.0, 'oscillators': [{'amp': amp, 'en': 3.5, 'br': 0.6}]},
                'fit': ['oscillators[0].amp'], 'bounds': {'oscillators[0].amp': [0, 20]}}},
            {'name': 'Si', 'material': 'Si', 'thickness': 'infinite'}],
            'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 30,
                    'weighting': {'sigma_psi': 0.05, 'sigma_delta': 0.1}}}

    wl = np.linspace(400, 900, 26)
    truth = cfg(5.0)
    f0 = Fitter(truth, EllipsometryData(wavelength=wl, angles=[70.0],
                                        psi=np.zeros((26, 1)), delta=np.zeros((26, 1))))
    layers = build_layers_from_params(truth, f0.params, f0.mapping)
    r = calculate(layers, wl, [70.0])
    data = EllipsometryData(wavelength=wl, angles=[70.0], psi=r.psi, delta=r.delta)
    res = Fitter(cfg(2.0), data).fit(verbose=False)
    assert res.params['L1__oscillators_0__amp'] == pytest.approx(5.0, abs=1e-3)


def test_ir_pole_zero_position():
    """WVASE 0 eV IR pole：position=0 時貢獻 -A/E²（不再回傳 0）"""
    from ellipsometry.core.dispersion import GenOsc, Pole
    from ellipsometry.core.units import HC_eVnm

    wl = np.linspace(300.0, 2000.0, 50)
    E = HC_eVnm / wl
    ir = Pole(position=0.0, magnitude=0.75)
    np.testing.assert_allclose(ir.eps1_contrib(E), -0.75 / (E ** 2), rtol=1e-12)
    np.testing.assert_allclose(Pole(position=0.0, magnitude=0.0).eps1_contrib(E), 0.0)

    m = GenOsc(e1_offset=2.5, ir_pole=ir)
    eps = m.epsilon(wl)
    np.testing.assert_allclose(eps.real, 2.5 - 0.75 / (E ** 2), rtol=1e-12)
    np.testing.assert_allclose(eps.imag, 0.0, atol=1e-15)


def test_wvase_mat_ir_pole_zero_position(tmp_path):
    """WVASE .mat 檔含 ir_pos = 0、ir_mag != 0 時不再被跳過"""
    from ellipsometry.core.dispersion import Pole
    from ellipsometry.core.units import HC_eVnm
    from ellipsometry.core.wvase_mat import read_wvase_mat

    mat = tmp_path / 'ir_zero_pole.mat'
    mat.write_text(
        'Test IR zero pole\n'
        'GENOSC\n'
        '0 0 0 0 0 0 0 0 0 0 0 0 0 0\n'
        '11.0 121.0 0.0 0.5 1.5 0.0\n'
        '0.5 5.0 0.01\n',
        encoding='utf-8',
    )
    m = read_wvase_mat(mat)
    assert m.ir_pole == Pole(position=0.0, magnitude=0.5)
    assert m.uv_pole == Pole(position=11.0, magnitude=1.0)
    wl = np.array([400.0, 800.0, 1600.0])
    E = HC_eVnm / wl
    expect = 1.5 + 121.0 / (11.0 ** 2 - E ** 2) - 0.5 / (E ** 2)
    eps = m.epsilon(wl)
    np.testing.assert_allclose(eps.real, expect, rtol=1e-12)
    np.testing.assert_allclose(eps.imag, 0.0, atol=1e-15)
