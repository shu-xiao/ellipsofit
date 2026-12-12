"""
向量化 TMM 對 tmm 套件（純量、獨立實作）的逐點比對

涵蓋：
    1. coh_rt_vec 的 r, t 振幅 == tmm.coh_tmm（s/p、吸收層、多角度）
    2. 非相干厚基板，背面光束數 = ∞：R_s, R_p, T == tmm.inc_tmm
    3. 背面光束數 = 0：Ψ, Δ == 半無限基板的相干 ellips
    4. 分數背面光束（N = 1.5）：Ψ, Δ == 用 tmm.coh_tmm 振幅逐束相加的純量參考
       （WVASE Vol4 eq. 9.3 / 9.4）

執行：python3 -m pytest tests/test_tmm_vec_vs_tmm.py -q
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
import tmm

from ellipsometry.core.tmm_vec import (
    coh_rt_vec, incoherent_substrate_vec, coherent_full_vec,
)

WL = np.linspace(300, 2000, 23)
ANGLES = [0.0, 55.0, 70.0, 75.0]


def _stack(kind):
    """回傳 (films_n list, films_d list, n_sub)，每個 n 是 (Nw,) complex"""
    e = 1240.0 / WL
    # 簡單 Drude-like 金屬 + 透明介電 + 吸收基板/透明基板
    eps_metal = 1 - 9.0**2 / (e**2 + 1j * 1.2 * e) + 5.5 * 8.5**2 / (8.5**2 - e**2 - 1j * 10 * e)
    n_metal = np.sqrt(eps_metal)
    n_metal = np.where(n_metal.imag < 0, -n_metal, n_metal)
    n_diel = 1.46 + 0.004 * 1e6 / WL**2 + 0j
    n_sap = 1.75 + 0.01 * 1e6 / WL**2 + 0j
    n_absorb_sub = 3.6 + 0.02j + 0 * WL
    if kind == 'metal_on_sapphire':
        return [n_metal], [15.0], n_sap
    if kind == 'diel_metal_on_sapphire':
        return [n_diel, n_metal], [120.0, 20.0], n_sap
    if kind == 'diel_on_absorbing':
        return [n_diel], [285.0], n_absorb_sub
    if kind == 'bare_sapphire':
        return [], [], n_sap
    raise ValueError(kind)


KINDS = ['metal_on_sapphire', 'diel_metal_on_sapphire', 'diel_on_absorbing', 'bare_sapphire']


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('aoi', ANGLES)
@pytest.mark.parametrize('pol', ['s', 'p'])
def test_coh_rt_matches_tmm(kind, aoi, pol):
    films_n, films_d, n_sub = _stack(kind)
    n0 = np.ones_like(WL, dtype=complex)
    n_list = [n0] + films_n + [n_sub]
    d_list = [np.inf] + films_d + [np.inf]
    th = np.deg2rad(aoi)
    r, t, _ = coh_rt_vec(pol, n_list, d_list, n0 * np.sin(th), WL)
    for i, w in enumerate(WL):
        ref = tmm.coh_tmm(pol, [arr[i] for arr in n_list], d_list, th, w)
        assert abs(r[i] - ref['r']) < 1e-10
        assert abs(t[i] - ref['t']) < 1e-10


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('aoi', ANGLES)
def test_incoherent_inf_matches_inc_tmm(kind, aoi):
    films_n, films_d, n_sub = _stack(kind)
    n0 = np.ones_like(WL, dtype=complex)
    d_sub = 0.5e6
    th = np.deg2rad(aoi)
    out = incoherent_substrate_vec(n0, films_n, films_d, n_sub, d_sub, n0, th, WL,
                                   n_back=np.inf, want_T=True)
    n_list = [n0] + films_n + [n_sub, n0]
    d_list = [np.inf] + films_d + [d_sub, np.inf]
    c_list = ['i'] + ['c'] * len(films_n) + ['i', 'i']
    for i, w in enumerate(WL):
        nl = [arr[i] for arr in n_list]
        Rs = tmm.inc_tmm('s', nl, d_list, c_list, th, w)
        Rp = tmm.inc_tmm('p', nl, d_list, c_list, th, w)
        assert abs(out['Sss'][i] - Rs['R']) < 1e-9
        assert abs(out['Spp'][i] - Rp['R']) < 1e-9
        assert abs(out['T'][i] - 0.5 * (Rs['T'] + Rp['T'])) < 1e-9


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('aoi', [55.0, 70.0])
def test_no_backside_equals_semi_infinite(kind, aoi):
    films_n, films_d, n_sub = _stack(kind)
    n0 = np.ones_like(WL, dtype=complex)
    th = np.deg2rad(aoi)
    out = incoherent_substrate_vec(n0, films_n, films_d, n_sub, 0.5e6, n0, th, WL, n_back=0)
    n_list = [n0] + films_n + [n_sub]
    d_list = [np.inf] + films_d + [np.inf]
    for i, w in enumerate(WL):
        ref = tmm.ellips([arr[i] for arr in n_list], d_list, th, w)
        assert abs(out['psi'][i] - ref['psi']) < 1e-10
        dd = (out['delta'][i] - ref['Delta'] + np.pi) % (2 * np.pi) - np.pi
        assert abs(dd) < 1e-7   # arccos 在 Δ≈0/180° 附近精度 ~√eps


def _scalar_wvase_eb(nl_fwd, d_fwd, n_sub, d_sub, th, w, n_back, first_frac):
    """純量參考：用 tmm.coh_tmm 振幅逐束相加（WVASE eq. 9.3/9.4）"""
    n0 = nl_fwd[0]
    films = nl_fwd[1:-1]
    fd = d_fwd[1:-1]
    rev_n = [n_sub] + films[::-1] + [n0]
    rev_d = [np.inf] + fd[::-1] + [np.inf]
    beams = {}
    for pol in ('s', 'p'):
        f = tmm.coh_tmm(pol, nl_fwd, d_fwd, th, w)
        th_sub = f['th_list'][-1]
        r = tmm.coh_tmm(pol, rev_n, rev_d, th_sub, w)
        b = tmm.coh_tmm(pol, [n_sub, n0], [np.inf, np.inf], th_sub, w)
        kz = 2 * np.pi * n_sub * np.cos(th_sub) / w
        P = np.exp(2j * kz * d_sub)
        amps = [f['r']]
        weights = [first_frac]
        X = f['t'] * b['r'] * r['t'] * P
        k = 1
        while k <= int(np.ceil(n_back)):
            amps.append(X)
            weights.append(1.0 if k <= np.floor(n_back) else n_back - np.floor(n_back))
            X = X * r['r'] * b['r'] * P
            k += 1
        beams[pol] = (amps, weights)
    Spp = sum(wt * abs(a) ** 2 for a, wt in zip(*beams['p']))
    Sss = sum(wt * abs(a) ** 2 for a, wt in zip(*beams['s']))
    Sps = sum(wt * ap * np.conj(as_) for ap, as_, wt in
              zip(beams['p'][0], beams['s'][0], beams['p'][1]))
    psi = np.arctan(np.sqrt(Spp / Sss))
    X = -Sps
    delta = np.arccos(np.clip(X.real / np.sqrt(Spp * Sss), -1, 1)) * (-1 if X.imag < -1e-12 * np.sqrt(Spp * Sss) else 1)
    return psi, delta


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('n_back', [0.5, 1.0, 1.5, 3.0])
def test_fractional_backside_matches_scalar_reference(kind, n_back):
    films_n, films_d, n_sub = _stack(kind)
    n0 = np.ones_like(WL, dtype=complex)
    th = np.deg2rad(70.0)
    d_sub = 0.43e6
    out = incoherent_substrate_vec(n0, films_n, films_d, n_sub, d_sub, n0, th, WL,
                                   n_back=n_back, first_frac=0.97)
    n_list = [n0] + films_n + [n_sub]
    d_list = [np.inf] + films_d + [np.inf]
    for i, w in enumerate(WL):
        psi, delta = _scalar_wvase_eb([arr[i] for arr in n_list], d_list,
                                      n_sub[i], d_sub, th, w, n_back, 0.97)
        assert abs(out['psi'][i] - psi) < 1e-10
        dd = (out['delta'][i] - delta + np.pi) % (2 * np.pi) - np.pi
        assert abs(dd) < 1e-7   # arccos 在 Δ≈0/180° 附近精度 ~√eps


@pytest.mark.parametrize('kind', ['metal_on_sapphire', 'diel_on_absorbing'])
def test_coherent_full_matches_tmm(kind):
    films_n, films_d, n_sub = _stack(kind)
    n0 = np.ones_like(WL, dtype=complex)
    th = np.deg2rad(65.0)
    n_list = [n0] + films_n + [n_sub, n0]
    d_list = [np.inf] + films_d + [2000.0, np.inf]
    out = coherent_full_vec(n_list, d_list, th, WL, want_T=True)
    for i, w in enumerate(WL):
        nl = [arr[i] for arr in n_list]
        ref = tmm.ellips(nl, d_list, th, w)
        assert abs(out['psi'][i] - ref['psi']) < 1e-10
        dd = (out['delta'][i] - ref['Delta'] + np.pi) % (2 * np.pi) - np.pi
        assert abs(dd) < 1e-7   # arccos 在 Δ≈0/180° 附近精度 ~√eps
        Ts = tmm.coh_tmm('s', nl, d_list, th, w)['T']
        Tp = tmm.coh_tmm('p', nl, d_list, th, w)['T']
        assert abs(out['T'][i] - 0.5 * (Ts + Tp)) < 1e-10


def test_thick_strong_absorber_is_finite():
    """很厚又強吸收的膜（Random Global 會隨機到）不能溢位成 NaN"""
    import numpy as np
    from ellipsometry.core.tmm_vec import coh_rt_vec
    wl = np.linspace(300, 2000, 50)
    n_film = np.full(wl.shape, 3.0 + 8.0j)
    nsin = np.sin(np.deg2rad(70.0))
    for pol in ('s', 'p'):
        out = coh_rt_vec(pol, [np.ones_like(wl, complex), n_film, np.full(wl.shape, 1.76 + 0j)],
                         [np.inf, 5000.0, np.inf], nsin, wl)
        for v in (out if isinstance(out, tuple) else (out,)):
            assert np.all(np.isfinite(np.asarray(v)))
