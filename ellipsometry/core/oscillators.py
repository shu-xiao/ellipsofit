"""
WVASE GenOsc 振盪器函式（手冊 Vol2 Chapter 8 — General Oscillator Layer）

全部以光子能量 E (eV) 為自變數，回傳複數 ε 貢獻（ε1 + iε2）。

    harmonic_eps      Harmonic (Vol2 8-17)
    tolo_eps          TOLO (8-19)
    tauc_lorentz_eps  Tauc-Lorentz (8-23)，Jellison & Modine 1996 + Erratum 的 KK 解析解
    cody_lorentz_eps  Cody-Lorentz (8-24/8-26)，ε2 解析、ε1 用數值 KK
    gaussian_eps      Gaussian，ε1 用 Dawson 函數（解析 KK）
    cppb_eps          CPPB (8-40)
    cpm_eps           Adachi CPM0–CPM3 (8-41)
    tanguy_eps        Tanguy (8-42)

數值 KK：`kk_eps1_uniform` 用 Maclaurin 法（奇偶點交錯）做 Hilbert 轉換，FFT 卷積。
"""
from __future__ import annotations

import numpy as np
from scipy.special import dawsn, psi as _digamma


# -----------------------------------------------------------------------------
# 數值 Kramers-Kronig
# -----------------------------------------------------------------------------

def kk_eps1_uniform(eps2: np.ndarray, h: float) -> np.ndarray:
    """ε1(E) − ε1(∞) = (2/π) P∫₀^∞ ξ ε2(ξ)/(ξ² − E²) dξ

    eps2 : 等距格點 E_j = j·h（j = 0..N，含 E = 0）上的 ε2
    以 ε2 的奇延拓做 Hilbert 轉換；Maclaurin 公式：H_i = (2/π) Σ_{k 奇數} f_{i+k}/k
    """
    f = np.asarray(eps2, dtype=float)
    N = f.size - 1
    f_ext = np.concatenate([-f[:0:-1], f])            # index 0 ↔ j = −N
    k = np.arange(-2 * N, 2 * N + 1)
    kern = np.zeros(k.size)
    odd = (k % 2) != 0
    kern[odd] = 1.0 / k[odd]
    # H_i = Σ_k f_{i+k} K_k  = (f ⋆ K)；以卷積 f * K' 實作，K'_m = K_{−m}
    n = f_ext.size + kern.size - 1
    nfft = 1 << (n - 1).bit_length()
    conv = np.fft.irfft(np.fft.rfft(f_ext, nfft) * np.fft.rfft(kern[::-1], nfft), nfft)[:n]
    # conv[m] = Σ_j f_ext[j] K'[m − j]；f_ext[j] ↔ ξ index j − N，K'[q] = K_{2N − q}
    # H(E_i) 需要 Σ_j f_ext[j]·K_{(j − N) − i} → K'[2N − (j − N − i)] → m = 3N + i
    i = np.arange(N + 1)
    return (2.0 / np.pi) * conv[3 * N + i]


def kk_on_grid(eps2_fn, E_query, E_max: float = 60.0, h: float = 0.004):
    """在 [0, E_max] 格點上算 ε2 → 數值 KK → 內插到 E_query；回傳複數 ε"""
    N = int(np.ceil(E_max / h))
    Eg = np.arange(N + 1) * h
    e2 = eps2_fn(Eg)
    e1 = kk_eps1_uniform(e2, h)
    Eq = np.asarray(E_query, dtype=float)
    return np.interp(Eq, Eg, e1) + 1j * eps2_fn(Eq)


# -----------------------------------------------------------------------------
# 解析型振盪器
# -----------------------------------------------------------------------------

def harmonic_eps(E, num, en, br):
    """Harmonic：num/(En² − E² + Br²/4 − i·Br·E)；num 由 style 決定（Har.0: A·Br·En）"""
    E = np.asarray(E, dtype=float)
    return num / (en ** 2 - E ** 2 + 0.25 * br ** 2 - 1j * br * E)


def tolo_eps(E, amp, elo, blo, eto, bto):
    """TOLO：A·(Elo² − E² − iBlo·E)/(Eto² − E² − iBto·E)（A 已含 style 換算）

    依手冊 8-19 的單項形式加到 GenOsc 總和（多個 TOLO 在文獻中是相乘，WVASE 的實作
    是否相乘手冊未說明，這裡依手冊方程式逐項相加）。
    """
    E = np.asarray(E, dtype=float)
    return amp * (elo ** 2 - E ** 2 - 1j * blo * E) / (eto ** 2 - E ** 2 - 1j * bto * E)


def tauc_lorentz_eps(E, A, E0, C, Eg):
    """Tauc-Lorentz（Jellison & Modine, APL 69, 371 (1996) 與 Erratum 69, 2137）

    ε2 = A·E0·C·(E − Eg)² / [(E² − E0²)² + C²E²] / E   (E > Eg)，否則 0
    ε1 為完整解析 KK（不含 ε∞）。WVASE 內部限制 Eg < E0、C < 2E0（Vol2 8-23 註 [b]）。
    """
    E = np.asarray(E, dtype=float)
    E0 = float(E0)
    C = float(min(abs(C), 2 * E0 * (1 - 1e-9)))
    Eg = float(min(Eg, E0 * (1 - 1e-9)))
    Eg = max(Eg, 0.0)
    e2 = np.zeros_like(E)
    m = E > Eg
    Em = E[m]
    e2[m] = A * E0 * C * (Em - Eg) ** 2 / ((Em ** 2 - E0 ** 2) ** 2 + C ** 2 * Em ** 2) / Em

    a_ln = (Eg ** 2 - E0 ** 2) * E ** 2 + Eg ** 2 * C ** 2 - E0 ** 2 * (E0 ** 2 + 3 * Eg ** 2)
    a_at = (E ** 2 - E0 ** 2) * (E0 ** 2 + Eg ** 2) + Eg ** 2 * C ** 2
    alpha = np.sqrt(4 * E0 ** 2 - C ** 2)
    gamma2 = E0 ** 2 - C ** 2 / 2
    zeta4 = (E ** 2 - gamma2) ** 2 + alpha ** 2 * C ** 2 / 4
    Es = np.where(np.abs(E - Eg) < 1e-12, Eg + 1e-12, E)     # 避開 ln 0
    t1 = A * C * a_ln / (2 * np.pi * zeta4 * alpha * E0) * np.log(
        (E0 ** 2 + Eg ** 2 + alpha * Eg) / (E0 ** 2 + Eg ** 2 - alpha * Eg))
    t2 = -A * a_at / (np.pi * zeta4 * E0) * (
        np.pi - np.arctan((2 * Eg + alpha) / C) + np.arctan((alpha - 2 * Eg) / C))
    t3 = 4 * A * E0 * Eg * (E ** 2 - gamma2) / (np.pi * zeta4 * alpha) * (
        np.arctan((alpha + 2 * Eg) / C) + np.arctan((alpha - 2 * Eg) / C))
    with np.errstate(divide='ignore', invalid='ignore'):
        t4 = np.where(E > 0, -A * E0 * C * (E ** 2 + Eg ** 2) / (np.pi * zeta4 * np.where(E > 0, E, 1))
                      * np.log(np.abs(Es - Eg) / (Es + Eg)), 0.0)
    if Eg == 0:
        t4 = np.where(E > 0, t4, 0.0)
    t5 = 2 * A * E0 * C * Eg / (np.pi * zeta4) * np.log(
        np.abs(Es - Eg) * (Es + Eg) / np.sqrt((E0 ** 2 - Eg ** 2) ** 2 + Eg ** 2 * C ** 2))
    if Eg == 0:
        t5 = np.zeros_like(E)
    return (t1 + t2 + t3 + t4 + t5) + 1j * e2


def cody_lorentz_eps2(E, A, E0, br, Eg, Ep, Et, Eu):
    """Cody-Lorentz ε2（Ferlauto 2002；WVASE 的 Et 為相對 Eg 的偏移，Vol2 8-24）"""
    E = np.asarray(E, dtype=float)

    def GL(x):
        G = (x - Eg) ** 2 / ((x - Eg) ** 2 + Ep ** 2)
        L = A * E0 * br * x / ((x ** 2 - E0 ** 2) ** 2 + br ** 2 * x ** 2)
        return G * L

    Et_abs = Eg + Et
    e2 = np.zeros_like(E)
    hi = E > Et_abs
    e2[hi] = GL(E[hi])
    lo = (E > 0) & ~hi
    if Et > 0 and Eu > 0 and np.any(lo):
        E1 = Et_abs * GL(Et_abs)
        e2[lo] = E1 / E[lo] * np.exp((E[lo] - Et_abs) / Eu)
    return e2


def cody_lorentz_eps(E, A, E0, br, Eg, Ep, Et, Eu, E_max: float = 60.0, h: float = 0.004):
    """Cody-Lorentz：ε2 解析、ε1 數值 KK（WVASE 用解析解；數值誤差 ~1e-3）"""
    return kk_on_grid(lambda x: cody_lorentz_eps2(x, A, E0, br, Eg, Ep, Et, Eu),
                      E, E_max=E_max, h=h)


def gaussian_eps(E, amp, en, br):
    """Gaussian（峰高 amp、FWHM br）：ε2 = A[exp(−((E−En)/σ)²) − exp(−((E+En)/σ)²)]
    ε1 = (2A/√π)[D((E+En)/σ) − D((E−En)/σ)]，D = Dawson 函數，σ = Br/(2√ln2)
    """
    E = np.asarray(E, dtype=float)
    s = br / (2 * np.sqrt(np.log(2)))
    e2 = amp * (np.exp(-((E - en) / s) ** 2) - np.exp(-((E + en) / s) ** 2))
    e1 = 2 * amp / np.sqrt(np.pi) * (dawsn((E + en) / s) - dawsn((E - en) / s))
    return e1 + 1j * e2


def cppb_eps(E, phi, Eg, br, mu, phase):
    """CPPB（Aspnes）：Φ·e^{iθ}·(Γ/(2Eg − 2E − iΓ))^μ（μ = ±½），μ = 0 時 Φ·e^{iθ}·ln(2Eg − 2E − iΓ)"""
    E = np.asarray(E, dtype=float)
    z = 2 * Eg - 2 * E - 1j * br
    pre = phi * np.exp(1j * phase)
    if abs(mu) < 1e-12:
        return pre * np.log(z)
    return pre * (br / z) ** mu


def cpm_eps(E, kind: int, A, En, br):
    """Adachi 臨界點 CPM0–CPM3（Vol2 8-41）"""
    E = np.asarray(E, dtype=float)
    if kind in (0, 1):
        chi = (E + 1j * br) / En
    else:
        chi = (En - E + 1j * br) / En
    if kind in (0, 3):
        return A / (En ** 1.5 * chi ** 2) * (2 - np.sqrt(1 + chi) - np.sqrt(1 - chi))
    return -A / chi ** 2 * np.log(1 - chi ** 2)


def _g_tilde(xi, g):
    return -2 * _digamma(g / xi) - xi / g - 2 * _digamma(1 - xi) - 1 / xi


def tanguy_eps(E, A, Eg, br, R, lng):
    """Tanguy Wannier 激子（PRL 75, 4090 (1995)；PRB 60, 10660 (1999)）

    ε = A√R/(E + iΓ)² · {g̃(ξ(E + iΓ)) + g̃(ξ(−E − iΓ)) − 2g̃(ξ(0))}
    ξ(z) = 2 / [√(g(Eg − z)/R) + √(g(Eg − z)/R + 4)]，g = e^{lng}

    註：手冊 8-42 的 ξ(z) 排版不清（看似 "E·e^{ln g} − z"），這裡依 Tanguy 原文寫成
    g·(Eg − z)/R，並以 KK 一致性與 ε2 ≥ 0 測試驗證分支選擇。
    """
    E = np.asarray(E, dtype=float)
    g = np.exp(lng)

    def xi(z):
        u = g * (Eg - z) / R
        return 2.0 / (np.sqrt(u) + np.sqrt(u + 4.0))

    z = E + 1j * br
    bracket = _g_tilde(xi(z), g) + _g_tilde(xi(-z), g) - 2 * _g_tilde(xi(np.zeros_like(z)), g)
    return A * np.sqrt(R) / z ** 2 * bracket
