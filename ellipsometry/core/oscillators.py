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

from collections import OrderedDict

import warnings

import numpy as np
from scipy.special import dawsn, psi as _digamma


# -----------------------------------------------------------------------------
# 數值 Kramers-Kronig
# -----------------------------------------------------------------------------

_KK_KERNEL_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _kk_kernel_fft(N: int, nfft: int) -> np.ndarray:
    """快取 Maclaurin Hilbert 轉換核的 rfft，避免每次 Cody-Lorentz 評估都重建與重複 FFT"""
    key = (N, nfft)
    hit = _KK_KERNEL_CACHE.get(key)
    if hit is not None:
        return hit
    k = np.arange(-2 * N, 2 * N + 1)
    kern = np.zeros(k.size)
    odd = (k % 2) != 0
    kern[odd] = 1.0 / k[odd]
    k_fft = np.fft.rfft(kern[::-1], nfft)
    if len(_KK_KERNEL_CACHE) >= 8:
        _KK_KERNEL_CACHE.clear()
    _KK_KERNEL_CACHE[key] = k_fft
    return k_fft


def kk_eps1_uniform(eps2: np.ndarray, h: float) -> np.ndarray:
    """ε1(E) − ε1(∞) = (2/π) P∫₀^∞ ξ ε2(ξ)/(ξ² − E²) dξ

    eps2 : 等距格點 E_j = j·h（j = 0..N，含 E = 0）上的 ε2
    以 ε2 的奇延拓做 Hilbert 轉換；Maclaurin 公式：H_i = (2/π) Σ_{k 奇數} f_{i+k}/k
    """
    f = np.asarray(eps2, dtype=float)
    N = f.size - 1
    f_ext = np.concatenate([-f[:0:-1], f])            # index 0 ↔ j = −N
    # H_i = Σ_k f_{i+k} K_k  = (f ⋆ K)；以卷積 f * K' 實作，K'_m = K_{−m}
    n = f_ext.size + (4 * N + 1) - 1
    nfft = 1 << (n - 1).bit_length()
    k_fft = _kk_kernel_fft(N, nfft)
    conv = np.fft.irfft(np.fft.rfft(f_ext, nfft) * k_fft, nfft)[:n]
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


def check_tolo_passivity(elo: float, blo: float, eto: float, bto: float) -> list:
    """檢查 TOLO 振盪器是否違反被動性（所有 E > 0 都要 Im(ε) ≥ 0，A > 0）。

    Im ε ∝ E·[(Bto·Elo² − Blo·Eto²) + E²·(Blo − Bto)] / |Eto² − E² − iBto·E|²，
    對所有 E > 0 非負的充要條件是 Blo ≥ Bto 且 Bto·Elo² ≥ Blo·Eto²。
    舊版只查 Elo ≥ Eto 與 Blo ≥ Bto，漏掉第二個條件（例如 Blo 比 Bto 大很多、Elo 只比 Eto
    略大時，低能量端 Im ε < 0）。Elo < Eto 仍列出（WVASE 慣例的必要條件）。
    """
    elo, blo, eto, bto = float(elo), float(blo), float(eto), float(bto)
    issues = []
    if elo < eto:
        issues.append(f"Elo ({elo:g}) < Eto ({eto:g})")
    if blo < bto:
        issues.append(f"Blo ({blo:g}) < Bto ({bto:g})")
    if bto * elo ** 2 < blo * eto ** 2 * (1 - 1e-12):
        issues.append(f"Bto·Elo² ({bto * elo ** 2:g}) < Blo·Eto² ({blo * eto ** 2:g})")
    return issues


def tolo_eps(E, amp, elo, blo, eto, bto):
    """TOLO：A·(Elo² − E² − iBlo·E)/(Eto² − E² − iBto·E)（A 已含 style 換算）

    依手冊 8-19 的單項形式加到 GenOsc 總和（多個 TOLO 在文獻中是相乘，WVASE 的實作
    是否相乘手冊未說明，這裡依手冊方程式逐項相加）。
    若違反被動性條件（見 check_tolo_passivity），維持 WVASE 公式不變但發出 UserWarning。
    """
    issues = check_tolo_passivity(elo, blo, eto, bto)
    if issues:
        warnings.warn(
            f"TOLO oscillator violates passivity condition ({', '.join(issues)}); "
            "Im(ε) may become negative.",
            UserWarning,
            stacklevel=2,
        )
    E = np.asarray(E, dtype=float)
    return amp * (elo ** 2 - E ** 2 - 1j * blo * E) / (eto ** 2 - E ** 2 - 1j * bto * E)


def tauc_lorentz_eps(E, A, E0, C, Eg):
    """Tauc-Lorentz（Jellison & Modine, APL 69, 371 (1996) 與 Erratum 69, 2137）

    ε2 = A·E0·C·(E − Eg)² / [(E² − E0²)² + C²E²] / E   (E > Eg)，否則 0
    ε1 為完整解析 KK（不含 ε∞）。WVASE 內部限制 Eg < E0、C < 2E0（Vol2 8-23 註 [b]）。

    Eg ≥ E0：照公式算（E ≤ Eg 時 ε2 = 0，解析 ε1 與數值 KK 一致到 1e-5），不再默默把 Eg
    夾到 E0；超出 WVASE 區間由 fitter.check_tauc_lorentz_bounds 與 Auto fit 燈號告訴使用者。
    C ≥ 2E0：α = √(4E0² − C²) 變成虛數，公式不成立，只能把 C 夾到 2E0（C 再大也沒有作用），
    所以發出 UserWarning。
    """
    E = np.asarray(E, dtype=float)
    A = float(A)
    E0 = float(E0)
    if A == 0.0 or E0 <= 0.0 or abs(float(C)) < 1e-12:
        return np.zeros(E.shape, dtype=complex)
    C = abs(float(C))
    if C >= 2 * E0 * (1 - 1e-9):
        # 訊息不含數值：擬合每次迭代都會算，固定文字才會被 warnings 預設過濾成只顯示一次
        warnings.warn('Tauc-Lorentz C >= 2·E0: formula undefined, C clamped to 2·E0', UserWarning, stacklevel=2)
        C = 2 * E0 * (1 - 1e-9)
    Eg = max(float(Eg), 0.0)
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

    br_eff = max(abs(float(br)), 1e-12)

    def GL(x):
        dx2 = (x - Eg) ** 2
        den_g = dx2 + Ep ** 2
        G = np.where(den_g > 0.0, dx2 / np.where(den_g > 0.0, den_g, 1.0), 0.0)
        L = A * E0 * br_eff * x / ((x ** 2 - E0 ** 2) ** 2 + br_eff ** 2 * x ** 2)
        return G * L

    Et_abs = Eg + Et
    e2 = np.zeros_like(E)
    hi = E > Et_abs
    e2[hi] = GL(E[hi])
    lo = (E > 0) & ~hi
    if Et > 0 and Eu > 0 and np.any(lo):
        E1 = Et_abs * GL(Et_abs)
        # E < E_cut 時 1/E 因子會反彈發散並破壞時間反演對稱 ε2(0)=0；
        # 取 E_cut = min(Eu, 0.5*Et_abs) 確保 Et_abs 處永遠連續，低能端以 E/E_cut² 單調歸零
        E_cut = min(float(Eu), 0.5 * float(Et_abs)) if Et_abs > 0 else float(Eu)
        Elo = E[lo]
        pref = np.where(Elo >= E_cut, 1.0 / Elo, Elo / (E_cut * E_cut)) if E_cut > 0 else 0.0
        e2[lo] = E1 * pref * np.exp((Elo - Et_abs) / Eu)
    return e2


_CODY_KK_CACHE: OrderedDict = OrderedDict()
_CODY_KK_CACHE_MAX = 32


def cody_lorentz_eps(E, A, E0, br, Eg, Ep, Et, Eu, E_max: float = 60.0, h: float = 0.004):
    """Cody-Lorentz：ε2 解析、ε1 數值 KK（WVASE 用解析解；數值誤差 ~1e-3）。

    依振盪器參數快取均勻網格上的 KK 積分結果（最多 32 組），
    避免厚度或其他振盪器擾動時重複執行 65,536 點 FFT。
    """
    E = np.asarray(E, dtype=float)
    E_max_eff = min(max(float(E_max), 15.0 * abs(float(E0))), 200.0)
    key = (float(A), float(E0), float(br), float(Eg),
           float(Ep), float(Et), float(Eu), E_max_eff, float(h))
    hit = _CODY_KK_CACHE.get(key)
    if hit is not None:
        _CODY_KK_CACHE.move_to_end(key)
        E_grid, e1_grid = hit
    else:
        N = int(round(E_max_eff / h))
        E_grid = np.arange(N + 1) * h
        e2_grid = cody_lorentz_eps2(E_grid, A, E0, br, Eg, Ep, Et, Eu)
        e1_grid = kk_eps1_uniform(e2_grid, h)
        _CODY_KK_CACHE[key] = (E_grid, e1_grid)
        if len(_CODY_KK_CACHE) > _CODY_KK_CACHE_MAX:
            _CODY_KK_CACHE.popitem(last=False)
    e1 = np.interp(E, E_grid, e1_grid)
    e2 = cody_lorentz_eps2(E, A, E0, br, Eg, Ep, Et, Eu)
    return e1 + 1j * e2


def gaussian_eps(E, amp, en, br):
    """Gaussian（峰高 amp、FWHM br）：ε2 = A[exp(−((E−En)/σ)²) − exp(−((E+En)/σ)²)]
    ε1 = (2A/√π)[D((E+En)/σ) − D((E−En)/σ)]，D = Dawson 函數，σ = Br/(2√ln2)
    """
    E = np.asarray(E, dtype=float)
    br_abs = abs(float(br))
    if br_abs < 1e-12:
        return np.zeros(E.shape, dtype=complex)
    s = br_abs / (2 * np.sqrt(np.log(2)))
    e2 = amp * (np.exp(-((E - en) / s) ** 2) - np.exp(-((E + en) / s) ** 2))
    e1 = 2 * amp / np.sqrt(np.pi) * (dawsn((E + en) / s) - dawsn((E - en) / s))
    return e1 + 1j * e2


def cppb_eps(E, phi, Eg, br, mu, phase):
    """CPPB（Aspnes）：Φ·e^{iθ}·(Γ/(2Eg − 2E − iΓ))^μ（μ = ±½），μ = 0 時 Φ·e^{iθ}·ln(2Eg − 2E − iΓ)"""
    E = np.asarray(E, dtype=float)
    br_eff = max(abs(float(br)), 1e-12)
    z = 2 * Eg - 2 * E - 1j * br_eff
    pre = phi * np.exp(1j * phase)
    if abs(mu) < 1e-12:
        return pre * np.log(z)
    return pre * (br_eff / z) ** mu


def cpm_eps(E, kind: int, A, En, br):
    """Adachi 臨界點 CPM0–CPM3（Vol2 8-41）

    - CPM0 (3D M0 下緣)： +A / (En^1.5 · χ²) · (2 − √(1+χ) − √(1−χ))
    - CPM1 (2D M0/M1 下緣)：−A / χ² · ln(1 − χ²)
    - CPM2 (2D M2 上緣，配對下緣使用)：+A / χ² · ln(1 − χ²) = −CPM1
    - CPM3 (3D M3 上緣，配對下緣使用)：−A / (En^1.5 · χ²) · (2 − √(1+χ) − √(1−χ)) = −CPM0
    其中 χ = (E + iΓ) / En，全部奇異點皆在下半複平面，嚴格滿足因果性與 Kramers–Kronig 一致性。
    """
    E = np.asarray(E, dtype=float)
    if En <= 0:
        return np.zeros(E.shape, dtype=complex)
    br_eff = max(abs(float(br)), 1e-12)
    chi = (E + 1j * br_eff) / En
    small = np.abs(chi) < 1e-4
    chi_safe = np.where(small, 0.5, chi)
    sign = 1.0 if kind in (0, 1) else -1.0
    if kind in (0, 3):
        # χ → 0 極限：(2 − √(1+χ) − √(1−χ)) / χ² = 1/4 + 5/64·χ² + O(χ⁴)
        f = np.where(
            small,
            0.25 + (5.0 / 64.0) * chi * chi,
            (2.0 - np.sqrt(1.0 + chi_safe) - np.sqrt(1.0 - chi_safe)) / (chi_safe * chi_safe),
        )
        return sign * (A / (En ** 1.5)) * f
    # χ → 0 極限：−ln(1 − χ²) / χ² = 1 + 1/2·χ² + O(χ⁴)
    g = np.where(
        small,
        1.0 + 0.5 * chi * chi,
        -np.log(1.0 - chi_safe * chi_safe) / (chi_safe * chi_safe),
    )
    return sign * A * g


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
    A = float(A)
    Eg = float(Eg)
    R = float(R)
    if A == 0.0 or R <= 0.0 or Eg <= 0.0:
        return np.zeros(E.shape, dtype=complex)
    g = np.exp(float(np.clip(lng, -30.0, 100.0)))

    def xi(z):
        u = g * (Eg - z) / R
        return 2.0 / (np.sqrt(u) + np.sqrt(u + 4.0))

    br_eff = max(abs(float(br)), 1e-12)
    z = E + 1j * br_eff
    g0 = _g_tilde(xi(0.0 + 0j), g)
    bracket = _g_tilde(xi(z), g) + _g_tilde(xi(-z), g) - 2.0 * g0
    return A * np.sqrt(R) / (z ** 2) * bracket


# -----------------------------------------------------------------------------
# 量子修正 Drude（無序金屬薄膜，NbN / NbTiN 類）
# -----------------------------------------------------------------------------
#
# Kern et al., "Optical and transport properties of NbN thin films revisited",
# arXiv:2405.03704 (2024), Eq. (1)–(3)：
#
#   Re σ(ω) = σ0/(1 + x²) · [1 − Q²·(1 − √(Ω/Γ))·exp(−x²/2)],   x = ħω/ħΓ
#   ħΩ      = √((ħω)² + (π k_B T)²)                                  (Eq. 2)
#   Im σ(ω) = Hilbert 轉換（Kramers–Kronig）
#
# σ0 = ε0 ωp²/Γ（Drude 直流電導率），Q = quantumness（≈ 1/k_F l），T = 量測溫度。
# 寫成 ε（E = ħω，eV）：ε = −ωp²/(E² + iΓE) + Δε，
#
#   h(x)  = (1 − √(Ω/Γ))·exp(−x²/2)/(1 + x²)
#   Δε    = (ωp² Q²/(Γ E))·[H[h](x) − i·h(x)]
#   H[h](x) = (2x/π)·P∫₀^∞ h(s)/(x² − s²) ds
#
# Q = 0 時就是標準 Drude（Drd.1）。0 ≤ Q ≤ 1 時 ε2 ≥ 0（因 (1 − √(Ω/Γ))e^{−x²/2} ≤ 1）。
# 直流：σ_DC = σ0·[1 − Q²(1 − √(πk_BT/ħΓ))]；T → 0 即論文的 σ_DC = σ0(1 − Q²)。
#
# H[h] 用數值積分：先扣掉 h(x) 去掉主值奇點，
#   P∫₀^S h(s)/(x² − s²) ds = ∫₀^S [h(s) − h(x)]/(x² − s²) ds + h(x)·ln|(S + x)/(S − x)|/(2x)
# s > S = 12 時 h < 1e-23 可忽略；s = u² 換變數吸收 T = 0 時 √s 的折點，
# u ∈ [0, √S] 用 64 段 × 16 點 Gauss–Legendre。Kern 附錄 E 的近似解析式 (E4) 誤差 ~1%，
# 這裡的數值解與 scipy quad(weight='cauchy') 相差 < 1e-9（tests/test_drude_qc.py）。

KB_EV = 8.617333262e-5          # Boltzmann 常數 (eV/K)
_QCD_S_MAX = 12.0
_QCD_PANELS = 64
_QCD_ORDER = 16
_QCD_NODES: dict = {}


def _qcd_nodes():
    hit = _QCD_NODES.get('n')
    if hit is not None:
        return hit
    xg, wg = np.polynomial.legendre.leggauss(_QCD_ORDER)
    umax = np.sqrt(_QCD_S_MAX)
    edges = np.linspace(0.0, umax, _QCD_PANELS + 1)
    a, b = edges[:-1, None], edges[1:, None]
    u = (0.5 * (b - a) * xg[None, :] + 0.5 * (a + b)).ravel()
    wu = (0.5 * (b - a) * wg[None, :]).ravel()
    s = u * u
    w = wu * 2.0 * u                 # ds = 2u du
    _QCD_NODES['n'] = (s, w)
    return s, w


def qcd_h(x, t):
    """量子修正形狀函數 h(x) = (1 − (x² + t²)^{1/4})·exp(−x²/2)/(1 + x²)，t = πk_BT/ħΓ"""
    x = np.asarray(x, dtype=float)
    return (1.0 - (x * x + t * t) ** 0.25) * np.exp(-0.5 * x * x) / (1.0 + x * x)


def hilbert_even(fn, x):
    """偶函數 f(s) 的 KK 像：(2x/π)·P∫₀^∞ f(s)/(x² − s²) ds（f 在 s > 12 必須可忽略）

    以 f = 1/(1 + s²)（Drude）驗證：結果 = x/(1 + x²)。
    """
    x = np.atleast_1d(np.asarray(x, dtype=float))
    s, w = _qcd_nodes()
    fx = fn(x)
    fs = fn(s)
    X = x[:, None]
    den = X * X - s[None, :] * s[None, :]
    num = fs[None, :] - fx[:, None]
    near = np.abs(X - s[None, :]) < 1e-7 * np.maximum(1.0, X)
    if np.any(near):
        # 可去奇點：[f(s) − f(x)]/(x² − s²) → −f′(x)/(2x)
        dx = 1e-6 * np.maximum(1.0, x)
        fp = (fn(x + dx) - fn(np.maximum(x - dx, 0.0))) / (x + dx - np.maximum(x - dx, 0.0))
        lim = np.broadcast_to((-fp / (2.0 * np.maximum(x, 1e-300)))[:, None], den.shape)
        den = np.where(near, 1.0, den)
        q = np.where(near, lim, num / den)
    else:
        q = num / den
    integ = q @ w
    S = _QCD_S_MAX
    xs = np.where(np.abs(x - S) < 1e-9, S * (1 + 1e-9), x)
    log_term = 0.5 * np.log(np.abs((S + xs) / (S - xs)))     # = x·[ln|(S+x)/(S−x)|/(2x)]
    return (2.0 / np.pi) * (x * integ + fx * log_term)


def drude_qc_eps(E, wp2, gamma, Q, T_K=300.0):
    """量子修正 Drude（Kern et al. 2024, arXiv:2405.03704 Eq. 3）的 ε 貢獻

    E [eV]；wp2 = (ħωp)² [eV²]（同 Drd.1 的 Amp）；gamma = ħΓ [eV]；Q 無因次；T_K [K]。
    """
    E = np.asarray(E, dtype=float)
    wp2 = float(wp2)
    g = float(gamma)
    if wp2 <= 0.0 or g <= 0.0:
        return np.zeros(E.shape, dtype=complex)
    eps = -wp2 / (E ** 2 + 1j * g * E)
    q2 = float(Q) ** 2
    if q2 == 0.0:
        return eps
    t = np.pi * KB_EV * max(float(T_K), 0.0) / g
    x = np.abs(E) / g

    def h(z):
        return qcd_h(z, t)

    hx = h(x)
    Hh = hilbert_even(h, x.ravel()).reshape(x.shape)
    pre = wp2 * q2 / (g * E)
    return eps + pre * (Hh - 1j * hx)


def drude_qc_dc(wp2, gamma, Q, T_K=300.0) -> dict:
    """直流極限：σ0 = ε0ωp²/Γ、σ_DC = σ0·[1 − Q²(1 − √(πk_BT/ħΓ))]；回傳 ρ（μΩ·cm）等"""
    hbar, eps0 = 6.582119569e-16, 8.854187817e-12
    wp2, g, Q = float(wp2), float(gamma), float(Q)
    if wp2 <= 0 or g <= 0:
        return {'sigma0': 0.0, 'sigma_dc': 0.0, 'rho_opt': float('inf'), 'rho_dc': float('inf')}
    sigma0 = eps0 * wp2 / (hbar * g)                       # S/m（ωp²/Γ 換回 rad/s 要除 ħ）
    t = np.pi * KB_EV * max(float(T_K), 0.0) / g
    sigma_dc = sigma0 * (1.0 - Q * Q * (1.0 - np.sqrt(t)))
    return {'sigma0': sigma0, 'sigma_dc': sigma_dc,
            'rho_opt': 1e8 / sigma0,
            'rho_dc': (1e8 / sigma_dc) if sigma_dc > 0 else float('inf')}
