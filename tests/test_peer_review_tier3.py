"""PR #3 (Peer Review Tier 3) 回歸測試：
1. TOLO 被動性檢查與 UserWarning（不更動 WVASE 公式）
2. 中間非相干層：Ψ、Δ 以 Stokes 疊加精確計算（不再近似、不再警告）
3. 殘差自相關 residual_autocorrelation（白雜訊 vs 系統性趨勢）與 FitResult 欄位
4. Tauc-Lorentz 非侵入式後置邊界診斷 check_tauc_lorentz_bounds（GenOsc 與 TaucLorentz）
"""
import warnings
import numpy as np
import pytest

from ellipsometry.core.oscillators import tolo_eps, check_tolo_passivity
from ellipsometry.core.dispersion import Cauchy, Constant, GenOsc, GenOscOscillator, TaucLorentz
from ellipsometry.core.tmm_calc import Layer, calculate
from ellipsometry.core.fitter import (
    Fitter,
    residual_autocorrelation,
    check_tauc_lorentz_bounds,
)
from ellipsometry.core.io import EllipsometryData


def test_tolo_passivity_warning_and_formula_preserved():
    E = np.linspace(0.02, 0.2, 50)
    # 合法參數：Elo >= Eto 且 Blo >= Bto，不應發警告
    assert check_tolo_passivity(0.12, 0.02, 0.08, 0.01) == []
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        eps_ok = tolo_eps(E, 2.0, 0.12, 0.02, 0.08, 0.01)
    assert len(rec) == 0
    assert np.all(np.isfinite(eps_ok))

    # 違規參數：Elo < Eto 且 Blo < Bto，應發出 UserWarning 但公式維持原樣
    issues = check_tolo_passivity(0.06, 0.005, 0.08, 0.01)
    assert len(issues) == 2
    with pytest.warns(UserWarning, match="passivity"):
        eps_bad = tolo_eps(E, 2.0, 0.06, 0.005, 0.08, 0.01)
    expected = 2.0 * (0.06**2 - E**2 - 1j * 0.005 * E) / (0.08**2 - E**2 - 1j * 0.01 * E)
    np.testing.assert_allclose(eps_bad, expected)


def test_intermediate_incoherent_layer_exact_stokes():
    wl = np.linspace(400.0, 700.0, 15)
    # 一般相干薄膜 + 非相干基板：approx_delta 應為 False
    layers_std = [
        Layer("ambient", Constant(n=1.0, k=0.0), np.inf, coherent=False),
        Layer("film", Cauchy(A=1.46, B=0.003), 100.0, coherent=True),
        Layer("sub", Constant(n=1.52, k=0.0), 500000.0, coherent=False),
    ]
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        res_std = calculate(layers_std, wl, [65.0])
    assert res_std.approx_delta is False
    assert not any("approx_delta" in str(w.message) for w in rec)

    # 中間有非相干薄膜：Ψ、Δ、去偏振同一組 Stokes 強度和，不再近似也不再警告
    layers_mid_inc = [
        Layer("ambient", Constant(n=1.0, k=0.0), np.inf, coherent=False),
        Layer("top", Cauchy(A=1.46, B=0.003), 80.0, coherent=True),
        Layer("mid_inc", Constant(n=1.50, k=0.0), 50000.0, coherent=False),
        Layer("sub", Constant(n=3.8, k=0.02), np.inf, coherent=False),
    ]
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        res_inc = calculate(layers_mid_inc, wl, [65.0])
    assert res_inc.approx_delta is False
    assert not any("incoherent" in str(w.message).lower() for w in rec)
    assert res_inc.depol is not None and np.all(res_inc.depol > 0)   # 多光束非相干 → 部分去偏振
    np.testing.assert_allclose(np.tan(np.deg2rad(res_inc.psi)) ** 2,
                               res_inc.S_pp / res_inc.S_ss, rtol=1e-10)


def test_inc_stokes_matches_tmm_inc_and_backside_path():
    """pp、ss 通道等於 tmm.inc_tmm 的 R；只有基板非相干時與向量化背面修正（n_back=inf）一致。"""
    import tmm
    from ellipsometry.core.tmm_calc import _inc_stokes_R
    from ellipsometry.core.tmm_vec import stokes_to_ellips
    th = np.deg2rad(65.0)
    nl = [1.0, 1.46, 1.5 + 1e-5j, 2.0 + 0.05j, 3.8 + 0.02j, 1.0]
    d = [np.inf, 80.0, 50000.0, 60.0, 500000.0, np.inf]
    c = ['i', 'c', 'i', 'c', 'i', 'i']
    for w in (450.0, 633.0, 880.0):
        spp, sss, _ = _inc_stokes_R(nl, d, c, th, w)
        assert abs(spp - tmm.inc_tmm('p', nl, d, c, th, w)['R']) < 1e-12
        assert abs(sss - tmm.inc_tmm('s', nl, d, c, th, w)['R']) < 1e-12

    wl = np.linspace(400.0, 900.0, 7)
    layers = [Layer("amb", Constant(n=1.0, k=0.0), np.inf, coherent=False),
              Layer("film", Constant(n=1.46, k=0.0), 100.0, coherent=True),
              Layer("sub", Constant(n=1.52, k=0.0), 500000.0, coherent=False)]
    rv = calculate(layers, wl, [65.0], backside={'n_reflections': np.inf, 'first_reflection': 1.0})
    S = np.array([_inc_stokes_R([1.0, 1.46, 1.52, 1.0], [np.inf, 100.0, 500000.0, np.inf],
                                ['i', 'c', 'i', 'i'], th, w) for w in wl])
    p, dl, dp = stokes_to_ellips(S[:, 0].real, S[:, 1].real, S[:, 2])
    np.testing.assert_allclose(np.rad2deg(p), rv.psi[:, 0], atol=1e-9)
    np.testing.assert_allclose(np.rad2deg(dl), rv.delta[:, 0], atol=1e-9)
    np.testing.assert_allclose(dp, rv.depol[:, 0], atol=1e-12)


def test_residual_autocorrelation_and_fit_result_fields():
    rng = np.random.default_rng(42)
    white = rng.normal(0.0, 1.0, 400)
    lag1_w, dw_w = residual_autocorrelation(white)
    assert abs(lag1_w) < 0.2
    assert 1.6 < dw_w < 2.4

    x = np.linspace(0.0, 2.0 * np.pi, 200)
    trend = np.sin(x)
    lag1_t, dw_t = residual_autocorrelation(trend)
    assert lag1_t > 0.9
    assert dw_t < 0.2

    # 端對端檢查 FitResult 具備 resid_lag1 / resid_dw / warnings
    wl = np.linspace(400.0, 800.0, 30)
    true_layers = [
        Layer("ambient", Constant(n=1.0, k=0.0), np.inf, coherent=False),
        Layer("film", Cauchy(A=1.50, B=0.004), 120.0, coherent=True),
        Layer("sub", Constant(n=3.8, k=0.02), np.inf, coherent=False),
    ]
    sim = calculate(true_layers, wl, [65.0])
    data = EllipsometryData(
        wavelength=wl,
        angles=[65.0],
        psi=sim.psi + 0.05 * np.sin(np.linspace(0, 3, len(wl)))[:, None],
        delta=sim.delta.copy(),
    )
    cfg = {
        "layers": [
            {"name": "ambient", "material": {"model": "constant", "params": {"n": 1.0, "k": 0.0}}, "thickness": "infinite", "coherent": False},
            {"name": "film", "material": {"model": "cauchy", "params": {"A": 1.48, "B": 0.004}, "fit": ["A"]}, "thickness": 115.0, "coherent": True, "fit_thickness": True},
            {"name": "sub", "material": {"model": "constant", "params": {"n": 3.8, "k": 0.02}}, "thickness": "infinite", "coherent": False},
        ],
    }
    res = Fitter(cfg, data).fit(verbose=False)
    assert np.isfinite(res.resid_lag1)
    assert np.isfinite(res.resid_dw)
    assert isinstance(res.warnings, list)


def test_check_tauc_lorentz_bounds():
    # 合法 GenOsc Tauc-Lorentz
    valid_gen = Layer(
        "film_ok",
        GenOsc(e1_offset=1.0, Egap=1.5, oscillators=[
            GenOscOscillator(type="tauc_lorentz", amp=80.0, en=3.5, br=2.0, Eg=1.5),
        ]),
        100.0,
    )
    assert check_tauc_lorentz_bounds([valid_gen]) == []

    # 違規 GenOsc：Eg >= E0 且 C >= 2*E0
    bad_gen = Layer(
        "film_bad",
        GenOsc(e1_offset=1.0, Egap=4.0, oscillators=[
            GenOscOscillator(type="tauc_lorentz", amp=80.0, en=3.0, br=6.5, Eg=3.2),
        ]),
        100.0,
    )
    diags_gen = check_tauc_lorentz_bounds([bad_gen])
    assert len(diags_gen) == 2
    assert any("Eg" in d and "E0" in d for d in diags_gen)
    assert any("2·E0" in d for d in diags_gen)

    # 違規獨立 TaucLorentz 模型
    bad_tl = Layer(
        "tl_bad",
        TaucLorentz(eps_inf=1.0, Eg=3.5, oscillators=[{"A": 50.0, "E0": 3.0, "C": 7.0}]),
        100.0,
    )
    diags_tl = check_tauc_lorentz_bounds([bad_tl])
    assert len(diags_tl) == 2
