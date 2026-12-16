"""PR #5 c-axis 單軸各向異性（n_o, n_e）2×2 精確 TMM 物理與端對端測試：
1. 各向同性退化恆等：Uniaxial(m, m) 與各向同性 m 誤差 < 1e-12
2. 單軸布魯斯特角解析解：sin²θ_B = n_e²(n_o²-1) / (n_o² n_e² - 1) 處 |r_p| < 1e-12
3. 斜入射無吸收能量守恆：R_s + T_s = 1 且 R_p + T_p = 1（誤差 < 1e-12）
4. 正向入射對稱性與 n_e 無關性：θ=0° 時 Ψ=45° 且結果不受 n_e 影響
5. 內建 sapphire_uniaxial 與 Fitter 端對端擬合
"""
import numpy as np

from ellipsometry.core.dispersion import (
    Cauchy,
    Constant,
    MaterialLibrary,
    Uniaxial,
)
from ellipsometry.core.tmm_vec import coherent_full_vec
from ellipsometry.core.tmm_calc import Layer, calculate
from ellipsometry.core.fitter import Fitter
from ellipsometry.core.io import EllipsometryData


def test_uniaxial_reduces_identically_to_isotropic():
    wl = np.linspace(400.0, 900.0, 30)
    film_iso = Cauchy(A=1.8, B=0.01)
    film_uni = Uniaxial(ordinary=film_iso, extraordinary=film_iso)
    sub_iso = Constant(n=1.76, k=0.0)
    sub_uni = Uniaxial(ordinary=sub_iso, extraordinary=sub_iso)

    for finite_sub, coh_sub in [(False, False), (True, True), (True, False)]:
        d_sub = 500000.0 if finite_sub else np.inf
        L_iso = [
            Layer("air", Constant(1.0, 0.0), np.inf, coherent=False),
            Layer("film", film_iso, 120.0, coherent=True),
            Layer("sub", sub_iso, d_sub, coherent=coh_sub),
        ]
        L_uni = [
            Layer("air", Constant(1.0, 0.0), np.inf, coherent=False),
            Layer("film", film_uni, 120.0, coherent=True),
            Layer("sub", sub_uni, d_sub, coherent=coh_sub),
        ]
        r_iso = calculate(L_iso, wl, [45.0, 65.0, 75.0], compute_transmission=True, compute_R=True)
        r_uni = calculate(L_uni, wl, [45.0, 65.0, 75.0], compute_transmission=True, compute_R=True)
        np.testing.assert_allclose(r_uni.psi, r_iso.psi, atol=1e-12)
        np.testing.assert_allclose(r_uni.delta, r_iso.delta, atol=1e-12)
        np.testing.assert_allclose(r_uni.T, r_iso.T, atol=1e-12)
        np.testing.assert_allclose(r_uni.R_unp, r_iso.R_unp, atol=1e-12)


def test_uniaxial_exact_brewster_angle():
    wl = np.array([500.0, 632.8, 800.0])
    for no, ne in [(1.768, 1.760), (2.2, 1.5), (1.5, 2.1)]:
        # Azzam & Bashara §4.7: sin²θ_B = ne²(no² - 1) / (no² ne² - 1)
        sin2_b = (ne**2 * (no**2 - 1.0)) / (no**2 * ne**2 - 1.0)
        theta_b_deg = float(np.rad2deg(np.arcsin(np.sqrt(sin2_b))))
        layers = [
            Layer("air", Constant(1.0, 0.0), np.inf, coherent=False),
            Layer("sub", Uniaxial(Constant(no, 0.0), Constant(ne, 0.0)), np.inf, coherent=False),
        ]
        res = calculate(layers, wl, [theta_b_deg], compute_transmission=False)
        assert np.max(np.abs(res.psi)) < 1e-10
        assert np.all(res.S_ss > 0.05)


def test_uniaxial_oblique_energy_conservation():
    wl = np.linspace(450.0, 850.0, 25)
    n_air = np.ones_like(wl, dtype=complex)
    n_o = np.full_like(wl, 2.3 + 0j)
    n_e = np.full_like(wl, 1.6 + 0j)
    n_sub = np.full_like(wl, 1.52 + 0j)

    theta = np.deg2rad(65.0)
    out = coherent_full_vec(
        [n_air, n_o, n_sub],
        [np.inf, 140.0, np.inf],
        theta,
        wl,
        want_T=True,
        ne_list=[None, n_e, None],
    )
    # s、p 各自守恆（平均會讓兩個偏振的誤差互相抵銷，所以分開檢查）
    np.testing.assert_allclose(out["Sss"] + out["Ts"], 1.0, atol=1e-12)
    np.testing.assert_allclose(out["Spp"] + out["Tp"], 1.0, atol=1e-12)
    R_unp = 0.5 * (out["Spp"] + out["Sss"])
    np.testing.assert_allclose(R_unp + out["T"], 1.0, atol=1e-12)


def test_uniaxial_normal_incidence_independent_of_ne():
    wl = np.linspace(400.0, 700.0, 15)
    L1 = [
        Layer("air", Constant(1.0, 0.0), np.inf, coherent=False),
        Layer("film", Uniaxial(Constant(2.0, 0.1), Constant(1.4, 0.0)), 80.0, coherent=True),
        Layer("sub", Constant(1.5, 0.0), np.inf, coherent=False),
    ]
    L2 = [
        Layer("air", Constant(1.0, 0.0), np.inf, coherent=False),
        Layer("film", Uniaxial(Constant(2.0, 0.1), Constant(3.2, 0.5)), 80.0, coherent=True),
        Layer("sub", Constant(1.5, 0.0), np.inf, coherent=False),
    ]
    r1 = calculate(L1, wl, [0.0], compute_transmission=True)
    r2 = calculate(L2, wl, [0.0], compute_transmission=True)
    np.testing.assert_allclose(r1.psi, 45.0, atol=1e-12)
    np.testing.assert_allclose(r1.psi, r2.psi, atol=1e-12)
    np.testing.assert_allclose(r1.T, r2.T, atol=1e-12)


def test_sapphire_uniaxial_alias_and_fitter_end_to_end():
    sap = MaterialLibrary.get("sapphire_uniaxial")
    assert isinstance(sap, Uniaxial)
    wl = np.linspace(400.0, 800.0, 25)
    no = sap.n_complex(wl)
    ne = sap.n_complex_e(wl)
    assert np.all(np.abs(no - ne) > 0.005)

    # 驗證 create_dispersion({'model': 'uniaxial', ...}) 與 Fitter 擬合
    true_layers = [
        Layer("air", Constant(1.0, 0.0), np.inf, coherent=False),
        Layer("film", Cauchy(A=2.0, B=0.01), 95.0, coherent=True),
        Layer("sub", sap, np.inf, coherent=False),
    ]
    sim = calculate(true_layers, wl, [65.0, 75.0], compute_transmission=False)
    data = EllipsometryData(wavelength=wl, angles=[65.0, 75.0], psi=sim.psi.copy(), delta=sim.delta.copy())
    cfg = {
        "layers": [
            {"name": "air", "material": "air", "thickness": "infinite", "coherent": False},
            {"name": "film", "material": {"model": "cauchy", "params": {"A": 1.95, "B": 0.01}, "fit": ["A"]},
             "thickness": 85.0, "coherent": True, "fit_thickness": True},
            {"name": "sub", "material": {"model": "uniaxial", "params": {
                "ordinary": "Sapphire_o_Sellmeier", "extraordinary": "Sapphire_e_Sellmeier"}},
             "thickness": "infinite", "coherent": False},
        ],
    }
    res = Fitter(cfg, data).fit(verbose=False)
    assert res.success
    assert abs(res.params["L1__thickness"] - 95.0) < 0.05
    assert abs(res.params["L1__A"] - 2.0) < 1e-3
