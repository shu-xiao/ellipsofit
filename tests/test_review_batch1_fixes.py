"""Regression tests for Code Review Batch 1 (P0 physics, I/O, and statistics fixes)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from ellipsometry.core import oscillators as O
from ellipsometry.core.dispersion import GenOsc, GenOscOscillator, ema_epsilon
from ellipsometry.core.io import _fast_load, read_psi_delta
from ellipsometry.core.wvase_fit import numerical_jacobian, wvase_statistics


def test_cpm2_cpm3_kk_consistent_and_zero_limit():
    """CPM2/CPM3 必須嚴格滿足 Kramers-Kronig 一致性，且 χ→0 / En<=0 不產生 NaN"""
    H, EMAX = 0.002, 200.0
    EG = np.arange(int(EMAX / H) + 1) * H
    EQ = np.array([0.5, 1.0, 2.0, 3.0, 4.0, 5.0])

    for kind in (0, 1, 2, 3):
        eps = O.cpm_eps(EG, kind, 1.0, 3.0, 0.2)
        assert np.all(np.isfinite(eps))
        d = np.interp(EQ, EG, O.kk_eps1_uniform(eps.imag, H)) - np.interp(EQ, EG, eps.real)
        assert np.abs(d - d.mean()).max() < 3e-3, f"CPM{kind} KK mismatch: {d - d.mean()}"

    # χ = 0 (E = 0, br = 0) 應回傳有限 Taylor 極限而非 NaN
    for kind in (0, 1, 2, 3):
        v = O.cpm_eps(np.array([0.0]), kind, 2.0, 3.0, 0.0)
        assert np.all(np.isfinite(v))

    # En <= 0 防護
    for kind in (0, 1, 2, 3):
        v = O.cpm_eps(np.array([1.0, 2.0]), kind, 2.0, 0.0, 0.1)
        assert np.all(v == 0.0)


def test_ema_epsilon_scalar_and_broadcast():
    """ema_epsilon 接受純量複數輸入不再拋出 TypeError"""
    res_scalar = ema_epsilon(2.0 + 0j, 1.0 + 0j, fraction=0.5, ema_type='bruggeman')
    res_arr = ema_epsilon(np.array([2.0 + 0j]), np.array([1.0 + 0j]), fraction=0.5, ema_type='bruggeman')
    assert np.isfinite(res_scalar)
    assert np.isclose(res_scalar, res_arr[0])

    # 實數相等分枝 (real_tie) 與複數純量
    res_c = ema_epsilon(2.0 + 0.5j, 1.0 + 0.0j, fraction=0.3, ema_type='bruggeman')
    assert np.isfinite(res_c) and res_c.imag >= 0


def test_genosc_lorentz_harmonic_zero_en_or_br_no_zerodiv():
    """GenOsc Lorentz/Harmonic 在 en=0 或 br=0 時不應拋出 ZeroDivisionError"""
    wl = np.array([400.0, 600.0, 800.0])
    for osc_type in ('lorentz', 'harmonic'):
        for style in (None, 0, 1, 2, 5, 6, 7):
            m_en0 = GenOsc(e1_offset=1.5, oscillators=[
                GenOscOscillator(osc_type, amp=2.0, en=0.0, br=0.5, style=style)
            ])
            eps1 = m_en0.epsilon(wl)
            assert np.all(np.isfinite(eps1))

            m_br0 = GenOsc(e1_offset=1.5, oscillators=[
                GenOscOscillator(osc_type, amp=2.0, en=3.0, br=0.0, style=style)
            ])
            eps2 = m_br0.epsilon(wl)
            assert np.all(np.isfinite(eps2))


def test_fast_load_hash_comments_and_csv(tmp_path):
    """_fast_load 正確跳過 '#' 與 '%' 註解（含檔案中段與行尾）並支援逗號分隔"""
    p = tmp_path / "hash_comments.dat"
    p.write_text(
        "# leading hash comment\n"
        "% leading percent comment\n"
        "\n"
        "nm, Psi, Delta\n"
        "400, 30.1, 120.2  # inline comment\n"
        "# middle comment\n"
        "500, 31.2, 118.4  % percent inline\n",
        encoding="utf-8",
    )
    df = _fast_load(p)
    assert len(df) == 2
    assert df.shape == (2, 3)
    assert np.allclose(df.iloc[:, 0].to_numpy(), [400.0, 500.0])
    assert np.allclose(df.iloc[:, 1].to_numpy(), [30.1, 31.2])
    assert np.allclose(df.iloc[:, 2].to_numpy(), [120.2, 118.4])

    # 同步驗證無 pandas（Pyodide）路徑 _NumpyTable
    import ellipsometry.core.io as io_mod
    orig_pd = io_mod.pd
    try:
        io_mod.pd = None
        df_np = _fast_load(p)
        assert len(df_np) == 2
        assert df_np.shape == (2, 3)
        assert np.allclose(df_np.iloc[:, 0].to_numpy(), [400.0, 500.0])
    finally:
        io_mod.pd = orig_pd


def test_read_psi_delta_unwrap_and_independent_sigma():
    """read_psi_delta 跨 ±180° 插值不產生 0° 假點，且獨立保留 sigma_psi / sigma_delta"""
    psi_txt = "400 30.0 0.05\n450 31.0 0.05\n500 32.0 0.05\n"
    # Delta 網格少了 450 nm，跨過 179° → -179° (差 2°)
    del_txt = "400 179.0\n500 -179.0\n"
    d = read_psi_delta(
        [('s_psi_70.dat', psi_txt)],
        [('s_del_70.dat', del_txt)],
        wvase_delta=False,
    )
    # 450 nm 應在 ±180° 附近，而非錯誤線性插值的 0°
    mid_delta = float(d.delta[1, 0])
    assert abs(abs(mid_delta) - 180.0) < 1e-6, f"Expected ~±180°, got {mid_delta}"
    # sigma_psi 獨立保留，sigma_delta 維持 None
    assert d.sigma_psi is not None
    assert d.sigma_delta is None
    assert np.allclose(d.sigma_psi[:, 0], [0.05, 0.05, 0.05])


def test_numerical_jacobian_respects_narrow_bounds():
    """numerical_jacobian 在窄邊界 [lo, hi] 內絕不步出邊界"""
    seen = []

    def fun(x):
        seen.append(x.copy())
        return np.array([2.0 * x[0] + 3.0 * x[1]])

    x0 = np.array([0.0, 1.0])
    lo = np.array([0.0, 0.9997])
    hi = np.array([0.0005, 1.0])
    J, nfev = numerical_jacobian(fun, x0, fun(x0), lo, hi, deriv_inc=0.001)
    assert nfev == 2
    for v in seen:
        assert np.all(v >= lo - 1e-15) and np.all(v <= hi + 1e-15), f"Out of bounds: {v}"
    assert np.allclose(J[0], [2.0, 3.0], atol=1e-9)


def test_wvase_statistics_ill_conditioned_and_nan():
    """wvase_statistics 處理病態矩陣與 NaN Jacobian 時不崩潰"""
    # 1. Rank-deficient (第 2 個參數無梯度)
    def fun_rank_def(x):
        return np.array([x[0], 2.0 * x[0], 3.0 * x[0]])

    st = wvase_statistics(
        fun_rank_def,
        x=np.array([1.0, 0.0]),
        lo=np.array([0.0, 0.0]),
        hi=np.array([10.0, 10.0]),
        mse=1.0,
    )
    assert st['singular'] is True
    assert np.isfinite(st['fom90'][0])
    assert np.all(np.abs(st['correlation'][np.isfinite(st['correlation'])]) <= 1.0)

    # 2. NaN residual 不應讓 SVD 崩潰
    def fun_nan(x):
        return np.array([np.nan, 1.0])

    st_nan = wvase_statistics(
        fun_nan,
        x=np.array([1.0]),
        lo=np.array([0.0]),
        hi=np.array([10.0]),
        mse=1.0,
    )
    assert st_nan['singular'] is True
    assert np.isnan(st_nan['fom90'][0])
