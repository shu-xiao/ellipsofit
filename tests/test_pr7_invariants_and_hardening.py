"""PR #7 物理第一原理不變量、數值邊界保護與桌面安全強化回歸測試：
1. 無吸收多層堆疊能量守恆 R + T = 1（含等向與單軸層、多入射角）
2. 吸收介質與被動振盪器滿足 Im(ε) >= 0 與 R + T <= 1
3. 斜入射光學互易性 T_fwd == T_rev 與零厚度薄膜連續性
4. 厚非相干單軸基板背面反射含雙折射相位因子（同厚等向退化恆等）
5. Cauchy 指數溢位防護與 Sellmeier 極點除零防護
6. desktop.py 安全標頭、Origin 檢查、隱藏檔名剝除，以及 index.html API Key 改存 sessionStorage
"""
from pathlib import Path
import numpy as np
import pytest

from ellipsometry.core.dispersion import (
    Cauchy,
    Constant,
    Drude,
    Gaussian,
    Lorentz,
    Sellmeier,
    TaucLorentz,
    Uniaxial,
)
from ellipsometry.core.oscillators import cody_lorentz_eps, tolo_eps
from ellipsometry.core.tmm_vec import coherent_full_vec, incoherent_substrate_vec
from ellipsometry.core.tmm_calc import Layer, calculate

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("aoi_deg", [0.0, 35.0, 65.0, 75.0])
def test_transparent_multilayer_energy_conservation_and_reciprocity(aoi_deg):
    wl = np.linspace(450.0, 900.0, 20)
    n0 = np.ones_like(wl, dtype=complex)
    n1 = Cauchy(A=1.46, B=0.003).n_complex(wl)
    n2_o = np.full_like(wl, 2.25 + 0j, dtype=complex)
    n2_e = np.full_like(wl, 1.75 + 0j, dtype=complex)
    n3 = np.full_like(wl, 1.52 + 0j, dtype=complex)
    theta = np.deg2rad(aoi_deg)

    fwd = coherent_full_vec(
        [n0, n1, n2_o, n3, n0],
        [np.inf, 90.0, 140.0, 60.0, np.inf],
        theta, wl, want_T=True,
        ne_list=[None, None, n2_e, None, None],
    )
    R_unp = 0.5 * (fwd["Spp"] + fwd["Sss"])
    np.testing.assert_allclose(R_unp + fwd["T"], 1.0, atol=1e-11)

    # 反向入射光學互易性：T_fwd == T_rev
    rev = coherent_full_vec(
        [n0, n3, n2_o, n1, n0],
        [np.inf, 60.0, 140.0, 90.0, np.inf],
        theta, wl, want_T=True,
        ne_list=[None, None, n2_e, None, None],
    )
    np.testing.assert_allclose(fwd["T"], rev["T"], atol=1e-11)


def test_passive_oscillators_and_absorbing_stack_passivity():
    wl = np.linspace(250.0, 1500.0, 60)
    E = 1239.841984 / wl
    models = [
        Lorentz(eps_inf=1.5, oscillators=[{"A": 4.0, "E0": 3.2, "gamma": 0.6}]),
        Gaussian(eps_inf=1.5, oscillators=[{"A": 3.0, "E0": 3.5, "gamma": 0.8}]),
        Drude(eps_inf=1.0, omega_p=6.0, gamma=0.15),
        TaucLorentz(eps_inf=1.2, Eg=1.5, oscillators=[{"A": 60.0, "E0": 3.5, "C": 1.8}]),
    ]
    for m in models:
        eps = m.epsilon(wl)
        assert np.all(np.isfinite(eps))
        assert np.min(eps.imag) >= -1e-10

    eps_cl = cody_lorentz_eps(E, 50.0, 4.0, 1.5, 1.5, 1.0, 0.2, 0.3)
    assert np.min(eps_cl.imag) >= -1e-10
    eps_tolo = tolo_eps(E, 2.0, 0.12, 0.02, 0.08, 0.01)
    assert np.min(eps_tolo.imag) >= -1e-10

    # 吸收堆疊 R + T <= 1
    out = coherent_full_vec(
        [np.ones_like(wl, dtype=complex), models[0].n_complex(wl), np.full_like(wl, 1.5 + 0j, dtype=complex)],
        [np.inf, 80.0, np.inf],
        np.deg2rad(65.0), wl, want_T=True,
    )
    R_unp = 0.5 * (out["Spp"] + out["Sss"])
    assert np.all(R_unp + out["T"] <= 1.0 + 1e-10)


def test_zero_thickness_film_vanishes():
    wl = np.linspace(400.0, 800.0, 15)
    bare = [
        Layer("air", Constant(1.0, 0.0), np.inf, coherent=False),
        Layer("sub", Constant(3.8, 0.02), np.inf, coherent=False),
    ]
    with_zero = [
        Layer("air", Constant(1.0, 0.0), np.inf, coherent=False),
        Layer("film", Uniaxial(Constant(2.3, 0.1), Constant(1.7, 0.05)), 0.0, coherent=True),
        Layer("sub", Constant(3.8, 0.02), np.inf, coherent=False),
    ]
    r0 = calculate(bare, wl, [65.0, 75.0], compute_transmission=False)
    r1 = calculate(with_zero, wl, [65.0, 75.0], compute_transmission=False)
    np.testing.assert_allclose(r1.psi, r0.psi, atol=1e-12)
    np.testing.assert_allclose(r1.delta, r0.delta, atol=1e-12)


def test_incoherent_uniaxial_substrate_backside_phase_effect():
    wl = np.array([500.0, 550.0, 600.0])
    n_air = np.ones_like(wl, dtype=complex)
    n_o = np.full_like(wl, 1.77 + 0j, dtype=complex)
    n_e = np.full_like(wl, 1.76 + 0j, dtype=complex)
    # 有限厚透明單軸基板開啟背面反射時，Sps 應受雙折射相位影響（與等向不同，且有限）
    o_uni = incoherent_substrate_vec(
        n_air, [], [], n_o, 500000.0, n_air, np.deg2rad(65.0), wl,
        n_back=np.inf, ne_sub=n_e,
    )
    o_iso = incoherent_substrate_vec(
        n_air, [], [], n_o, 500000.0, n_air, np.deg2rad(65.0), wl,
        n_back=np.inf, ne_sub=n_o,
    )
    assert np.all(np.isfinite(o_uni["Sps"]))
    assert np.max(np.abs(o_uni["Sps"] - o_iso["Sps"])) > 1e-4


def test_cauchy_overflow_and_sellmeier_pole_guards():
    wl = np.array([200.0, 400.0, 500.0, 1000.0])
    # 極端 B_k 不應溢位成 inf/nan
    c_ext = Cauchy(A=1.5, B=0.01, k0=0.01, B_k=5000.0, lambda_edge_nm=800.0)
    eps_c = c_ext.epsilon(wl)
    assert np.all(np.isfinite(eps_c))

    # Sellmeier 精確踩在共振波長 λ = C：模型沒有定義，回傳 NaN（不再給 n ≈ 3.5e5 這種看似有限的
    # 垃圾值，見審查 P2 第 4 項）；其他波長要有限，n² < 0 的那段回傳負的實數 ε（複數根）
    s_pole = Sellmeier(coefficients=[1.2, 0.5])  # C = 0.5 um = 500 nm
    eps_s = s_pole.epsilon(wl)
    assert np.isnan(eps_s[2])
    assert np.all(np.isfinite(eps_s[[0, 1, 3]]))
    assert eps_s[1].real < 0 and abs(eps_s[1].imag) < 1e-12


def test_security_hardening_desktop_and_sessionstorage_key():
    desk = (ROOT / "webapp" / "desktop.py").read_text(encoding="utf-8")
    assert "X-Frame-Options" in desk
    assert "X-Content-Type-Options" in desk
    assert "Cross-Origin-Resource-Policy" in desk
    assert "def _ok_origin" in desk
    assert ".lstrip('.')" in desk

    html = (ROOT / "webapp" / "index.html").read_text(encoding="utf-8")
    assert "sessionStorage.setItem('ef_ai_key'" in html
    assert "sessionStorage.getItem('ef_ai_key')" in html
