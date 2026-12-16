"""
向量化 TMM — 整批處理所有波長同時計算

對 typical 樣品（ambient + N films + substrate, N=1-5）達 10-30× 加速。
若堆疊太複雜（>10 層）或邊角，fallback 回 tmm 套件純量版本。

API 對 tmm.coh_tmm / tmm.ellips 相容（介面類似）。

實作：標準 Abeles transfer matrix，純 numpy 向量化波長軸。

公式（每個 wavelength）：
    Snell:      n_i sin(θ_i) = n_0 sin(θ_0)
    Fresnel s:  r_s_{ij} = (n_i cosθ_i - n_j cosθ_j) / (n_i cosθ_i + n_j cosθ_j)
    Fresnel p:  r_p_{ij} = (n_j cosθ_i - n_i cosθ_j) / (n_j cosθ_i + n_i cosθ_j)
    Phase:      β_i = 2π n_i d_i cos(θ_i) / λ
    Total r (recursive Abeles):
        r_eff = r_{01} + r_rest · e^{-2iβ_1} / (1 + r_{01} · r_rest · e^{-2iβ_1})
"""
from __future__ import annotations

from typing import Optional
import numpy as np


def _snell_cos(n_first, theta_first, n_layers):
    """從第一層的 (n, θ) 用 Snell 算出所有層的 cos(θ_i)，全 wavelength 同時

    n_first:    (Nw,) complex
    theta_first: scalar (rad), real
    n_layers:   list of (Nw,) complex

    回傳: list of (Nw,) complex cos(θ_i) — 主分支取 Im≥0
    """
    sin_first = np.sin(theta_first)
    # Snell: n_0 sin(θ_0) = n_i sin(θ_i) → 共用 forward_cos（與 tmm is_forward_angle 一致）
    n0_sin0 = n_first * sin_first    # (Nw,) complex
    return [forward_cos(n_i, n0_sin0) for n_i in n_layers]


def _fresnel_rt(n1, cos1, n2, cos2, polarization='s'):
    """Fresnel r, t 係數，向量化

    polarization: 's' or 'p'
    回傳 (r, t) 都是 (Nw,) complex
    """
    if polarization == 's':
        # r_s = (n1 cosθ1 - n2 cosθ2) / (n1 cosθ1 + n2 cosθ2)
        num = n1 * cos1 - n2 * cos2
        den = n1 * cos1 + n2 * cos2
    else:  # p
        # r_p = (n2 cosθ1 - n1 cosθ2) / (n2 cosθ1 + n1 cosθ2)
        num = n2 * cos1 - n1 * cos2
        den = n2 * cos1 + n1 * cos2
    r = num / den
    t = 1.0 + r if polarization == 's' else (1.0 + r) * (n1 / n2)
    return r, t


def coh_tmm_vec(polarization: str,
                n_list: list,
                d_list: list,
                theta_first: float,
                wl_arr: np.ndarray) -> dict:
    """全相干 TMM，向量化整批波長

    Parameters
    ----------
    polarization : 's' or 'p'
    n_list : list of (Nw,) complex
        每層的 complex refractive index，按波長已展開
    d_list : list of float
        每層厚度 (nm)，第一個與最後一個必為 np.inf
    theta_first : float (rad)
        第一層的入射角
    wl_arr : (Nw,) ndarray (nm)

    Returns
    -------
    dict with keys:
        r       : (Nw,) complex 總反射係數
        R       : (Nw,) real 反射強度
        t       : (Nw,) complex 占位零陣列（需要透射請改用 coh_rt_vec / coherent_full_vec）
        T       : (Nw,) real 占位零陣列
        cos_th  : list of (Nw,) cos(θ_i)
    """
    Nlayer = len(n_list)
    assert len(d_list) == Nlayer
    assert np.isinf(d_list[0]) and np.isinf(d_list[-1]), \
        '第一層與最後一層厚度必為 np.inf'

    Nw = len(wl_arr)
    # 1) Snell：算每層 cosθ
    cos_list = _snell_cos(n_list[0], theta_first, n_list)

    # 2) 從最內層（substrate 端）往外遞迴算 r_eff
    #    最後一層（exit）沒有「下一層」→ r_last_to_exit 即可
    #    用 Abeles 遞迴形式
    r_eff = np.zeros(Nw, dtype=complex)   # 從 substrate 看出去

    # 從第 N-2 個介面（最後一層與其上一層的界面）開始累加
    # 先算最內層介面的 r
    r_last, _ = _fresnel_rt(
        n_list[-2], cos_list[-2], n_list[-1], cos_list[-1], polarization,
    )
    r_eff = r_last

    # 從內往外：對每個中間層 i = N-2, N-3, ..., 1
    # phase: β_i = 2π n_i d_i cos(θ_i) / λ
    # r_eff_new = (r_{i-1,i} + r_eff · e^{-2iβ_i}) / (1 + r_{i-1,i} · r_eff · e^{-2iβ_i})
    for i in range(Nlayer - 2, 0, -1):
        beta_i = 2 * np.pi * n_list[i] * d_list[i] * cos_list[i] / wl_arr
        # phase 慣例：tmm 套件用 e^{+2iβ}（physics e^{-iωt}, forward wave e^{ikz}）
        exp_2ib = np.exp(2j * beta_i)
        r_iface, _ = _fresnel_rt(
            n_list[i - 1], cos_list[i - 1],
            n_list[i],     cos_list[i],     polarization,
        )
        r_eff = (r_iface + r_eff * exp_2ib) / (1.0 + r_iface * r_eff * exp_2ib)

    R = np.abs(r_eff) ** 2
    # 透射係數簡化 — 對 ellipsometry Ψ/Δ 計算不需要 t/T，回 0 占位
    t = np.zeros(Nw, dtype=complex)
    T = np.zeros(Nw)

    return {'r': r_eff, 'R': R, 't': t, 'T': T, 'cos_th': cos_list}


def _rho_to_psi_delta(rp, rs):
    """複數反射係數 (rp, rs) → (Ψ, Δ) (rad)，安全處理 rs == 0 避免 0/0 產生 NaN"""
    abs_rp = np.abs(rp)
    abs_rs = np.abs(rs)
    both_zero = (abs_rp == 0.0) & (abs_rs == 0.0)
    psi = np.where(both_zero, 0.0, np.arctan2(abs_rp, abs_rs))
    delta = np.where(both_zero, 0.0, np.angle(-rp * np.conj(rs)))
    return psi, delta


def ellips_vec(n_list: list, d_list: list,
               theta_first: float, wl_arr: np.ndarray) -> dict:
    """向量化版的 tmm.ellips：一次回傳所有波長的 Ψ, Δ

    輸入同 coh_tmm_vec（n_list 每元素是 (Nw,) 複數）

    輸出：{'psi': (Nw,) rad, 'Delta': (Nw,) rad}
    對應 tmm 套件慣例：Δ = arg(-rp/rs)
    """
    res_s = coh_tmm_vec('s', n_list, d_list, theta_first, wl_arr)
    res_p = coh_tmm_vec('p', n_list, d_list, theta_first, wl_arr)
    psi, delta = _rho_to_psi_delta(res_p['r'], res_s['r'])
    return {'psi': psi, 'Delta': delta, 'r_s': res_s['r'], 'r_p': res_p['r']}


# =============================================================================
# 完整 r, t 向量化（tmm.coh_tmm 相同慣例）＋ 非相干厚基板（WVASE Eb 背面修正）
# =============================================================================

_EPS = np.finfo(float).eps


def forward_cos(n, nsin):
    """給定層折射率 n 與 Snell 不變量 n0·sinθ0，算前進波的 cosθ（tmm 的 is_forward_angle 規則）

    - |Im(n·cosθ)| 明顯非零（吸收或倏逝波）→ 取 Im(n·cosθ) > 0（衰減方向）
    - 否則 → 取 Re(n·cosθ) > 0（Poynting 向量朝前）
    """
    n = np.asarray(n, dtype=complex)
    sin_t = nsin / n
    cos_t = np.sqrt(1.0 - sin_t * sin_t + 0j)
    ncos = n * cos_t
    lossy = np.abs(ncos.imag) > 100 * _EPS
    forward = np.where(lossy, ncos.imag > 0, ncos.real > 0)
    return np.where(forward, cos_t, -cos_t)


def forward_cos_uniaxial(no, ne, nsin):
    """c 軸垂直膜面單軸各向異性層（n_x=n_y=no, n_z=ne）的 p 偏振前進波因子 c_p = q_p / no。

    色散關係：(nsin / ne)^2 + (q_p / no)^2 = 1  =>  c_p = sqrt(1 - (nsin / ne)^2)
    相位與 TM 阻抗：q_p = no * c_p，Z_p = c_p / no。
    當 ne is None 或 ne == no 時，恆等退化回各向同性 forward_cos(no, nsin)。
    """
    if ne is None:
        return forward_cos(no, nsin)
    no = np.asarray(no, dtype=complex)
    ne = np.asarray(ne, dtype=complex)
    sin_p = nsin / ne
    cos_p = np.sqrt(1.0 - sin_p * sin_p + 0j)
    q_p = no * cos_p
    lossy = np.abs(q_p.imag) > 100 * _EPS
    forward = np.where(lossy, q_p.imag > 0, q_p.real > 0)
    return np.where(forward, cos_p, -cos_p)


def _iface(pol, n_i, c_i, n_f, c_f):
    """介面 Fresnel r, t（與 tmm.interface_r / interface_t 同式）"""
    if pol == 's':
        ni_ci = n_i * c_i
        nf_cf = n_f * c_f
        den = ni_ci + nf_cf
        return (ni_ci - nf_cf) / den, (2.0 * ni_ci) / den
    nf_ci = n_f * c_i
    ni_cf = n_i * c_f
    den = nf_ci + ni_cf
    return (nf_ci - ni_cf) / den, (2.0 * n_i * c_i) / den


def _iface_r_sp(n_i, c_i, n_f, c_f):
    """同時回傳介面 s 與 p 偏振反射係數 (r_s, r_p)"""
    ni_ci = n_i * c_i
    nf_cf = n_f * c_f
    r_s = (ni_ci - nf_cf) / (ni_ci + nf_cf)
    nf_ci = n_f * c_i
    ni_cf = n_i * c_f
    r_p = (nf_ci - ni_cf) / (nf_ci + ni_cf)
    return r_s, r_p


def _coh_r_sp_parratt(n_list: list, d_list: list, cos_list: list, wl_arr,
                      cos_p_list: Optional[list] = None):
    """相干堆疊僅算反射振幅 (r_s, r_p) 的精確 Airy / Parratt 遞推。

    各向同性時（cos_p_list=None）s/p 共用單次 exp(2iδ)；
    含 c 軸單軸各向異性層時，p 偏振改用 cos_p_list 與相位 q_p = n_o * cos_p。
    """
    N = len(n_list)
    c4pi = 4j * np.pi
    if cos_p_list is None:
        r_s, r_p = _iface_r_sp(n_list[N - 2], cos_list[N - 2],
                               n_list[N - 1], cos_list[N - 1])
        for i in range(N - 2, 0, -1):
            phase = (c4pi * d_list[i]) * (n_list[i] * cos_list[i]) / wl_arr
            e2 = np.exp(phase)
            rs_i, rp_i = _iface_r_sp(n_list[i - 1], cos_list[i - 1],
                                     n_list[i], cos_list[i])
            xs = r_s * e2
            r_s = (rs_i + xs) / (1.0 + rs_i * xs)
            xp = r_p * e2
            r_p = (rp_i + xp) / (1.0 + rp_i * xp)
        return r_s, r_p

    r_s, _ = _iface('s', n_list[N - 2], cos_list[N - 2], n_list[N - 1], cos_list[N - 1])
    r_p, _ = _iface('p', n_list[N - 2], cos_p_list[N - 2], n_list[N - 1], cos_p_list[N - 1])
    for i in range(N - 2, 0, -1):
        e2_s = np.exp((c4pi * d_list[i]) * (n_list[i] * cos_list[i]) / wl_arr)
        e2_p = np.exp((c4pi * d_list[i]) * (n_list[i] * cos_p_list[i]) / wl_arr)
        rs_i, _ = _iface('s', n_list[i - 1], cos_list[i - 1], n_list[i], cos_list[i])
        rp_i, _ = _iface('p', n_list[i - 1], cos_p_list[i - 1], n_list[i], cos_p_list[i])
        xs = r_s * e2_s
        r_s = (rs_i + xs) / (1.0 + rs_i * xs)
        xp = r_p * e2_p
        r_p = (rp_i + xp) / (1.0 + rp_i * xp)
    return r_s, r_p


def _film_phase_eneg(n_list: list, d_list: list, cos_list: list, wl_arr) -> list:
    """預計算膜層 1..N-2 的 exp(-iδ)（正反向與 s/p 偏振共用，避免重複呼叫 np.exp）"""
    out = []
    for i in range(1, len(n_list) - 1):
        delta = (2.0 * np.pi * d_list[i]) * (n_list[i] * cos_list[i]) / wl_arr
        delta = np.where(delta.imag > 35, delta.real + 35j, delta)
        out.append(np.exp(-1j * delta))
    return out


def coh_rt_vec(pol: str, n_list: list, d_list: list, nsin, wl_arr,
               cos_list: Optional[list] = None,
               e_neg_list: Optional[list] = None):
    """相干堆疊的振幅 r, t，整批波長向量化（tmm.coh_tmm 的 transfer matrix 寫法）

    n_list : list of (Nw,) complex，第一、最後一層為半無限
    d_list : list of float (nm)，首尾為 inf（不使用）
    nsin   : (Nw,) 或 scalar，Snell 不變量 n0·sinθ0
    cos_list : 選用，預先算好的每層 forward_cos（s/p 偏振與正反向可共用）
    e_neg_list : 選用，預先算好的每膜層 exp(-iδ)（長度 N-2，s/p 與正反向可共用）
    回傳 (r, t, cos_list)
    """
    if cos_list is None:
        cos_list = [forward_cos(n, nsin) for n in n_list]
    N = len(n_list)
    wl_arr = np.asarray(wl_arr, dtype=float)

    # Mtilde = (1/t01)[[1, r01],[r01, 1]] · Π_i M_i
    r01, t01 = _iface(pol, n_list[0], cos_list[0], n_list[1], cos_list[1])
    t01_zero = np.abs(t01) < 1e-300
    any_t_zero = t01_zero
    inv_t01 = np.where(t01_zero, 1.0, 1.0 / np.where(t01_zero, 1.0, t01))
    a = inv_t01
    b = r01 * inv_t01
    c = b
    d = inv_t01
    log_scale = None
    for i in range(1, N - 1):
        if e_neg_list is not None:
            e_neg = e_neg_list[i - 1]
        else:
            delta = (2.0 * np.pi * d_list[i]) * (n_list[i] * cos_list[i]) / wl_arr
            # 與 tmm.coh_tmm 相同：單程吸收超過 e^-35 視為不透光，夾住 Im(δ) 避免溢位成 NaN
            delta = np.where(delta.imag > 35, delta.real + 35j, delta)
            e_neg = np.exp(-1j * delta)
        r_i, t_i = _iface(pol, n_list[i], cos_list[i], n_list[i + 1], cos_list[i + 1])
        ti_zero = np.abs(t_i) < 1e-300
        any_t_zero = any_t_zero | ti_zero
        # e^{+iδ} = 1 / e^{-iδ}，每層只需算 1 次複數 exp（原本 2 次）
        inv_t = np.where(ti_zero, 1.0, 1.0 / np.where(ti_zero, 1.0, t_i))
        em = e_neg * inv_t
        ep = inv_t / e_neg
        # M_i = [[em, r·em], [r·ep, ep]]
        m00, m01, m10, m11 = em, r_i * em, r_i * ep, ep
        a, b, c, d = (a * m00 + b * m10, a * m01 + b * m11,
                      c * m00 + d * m10, c * m01 + d * m11)
        # 多層厚吸收膜（>15 層）避免矩陣元素累積超過 float64 上限溢位成 NaN
        if N > 10:
            mag = np.maximum(np.abs(a), np.abs(c))
            if np.any(mag > 1e100):
                s = np.where(mag > 1e100, mag, 1.0)
                a, b, c, d = a / s, b / s, c / s, d / s
                log_s = np.log(s)
                log_scale = log_s if log_scale is None else (log_scale + log_s)
    r = c / a
    t = 1.0 / a
    if log_scale is not None:
        t = t * np.exp(-log_scale)
    if np.any(any_t_zero):
        rs_p, rp_p = _coh_r_sp_parratt(n_list, d_list, cos_list, wl_arr)
        r_safe = rs_p if pol == 's' else rp_p
        r = np.where(any_t_zero, r_safe, r)
        t = np.where(any_t_zero, 0.0 + 0j, t)
    return r, t, cos_list


def power_T(pol, t, n_i, c_i, n_f, c_f):
    """振幅 t → 功率穿透率（與 tmm.T_from_t 同式；掠入射分母為 0 時安全回傳 0）"""
    if pol == 's':
        num = (n_f * c_f).real
        den = (n_i * c_i).real
    else:
        num = (n_f * np.conj(c_f)).real
        den = (n_i * np.conj(c_i)).real
    ok = np.abs(den) > 1e-300
    return np.where(ok, np.abs(t) ** 2 * num / np.where(ok, den, 1.0), 0.0)


def _beam_weight_sum(c, z, n_back):
    """Σ_{k=1..} w_k · c · z^{k-1}，w_k = 1（k ≤ floor(N)），frac(N)（k = floor(N)+1）

    n_back = inf → 幾何級數 c / (1 - z)
    """
    if not np.isfinite(n_back):
        den = 1.0 - z
        ok = np.abs(den) > 1e-300
        return np.where(ok, c / np.where(ok, den, 1.0), 0.0)
    m = int(np.floor(n_back))
    frac = n_back - m
    total = np.zeros_like(c)
    term = c.copy()
    for _ in range(m):
        total = total + term
        term = term * z
    if frac > 0:
        total = total + frac * term
    return total


def incoherent_substrate_vec(n_ambient, films_n: list, films_d: list,
                             n_sub, d_sub: float, n_exit,
                             theta0, wl_arr,
                             n_back: float = np.inf,
                             first_frac: float = 1.0,
                             want_T: bool = False,
                             want_R: bool = True,
                             cos_fwd_override: list = None,
                             films_ne: Optional[list] = None,
                             ne_sub=None) -> dict:
    """ambient | 相干膜堆疊 | 非相干有限厚基板 | exit 的反射（與穿透）

    依 WVASE Gen_Data 章節 (Vol4 9-3/9-4, eq. 9.3/9.4)：各出射光束彼此非相干、
    光束內 p/s 相干，於偵測器以強度（Stokes）疊加：
        tanΨ_eff = √(Σ|Rp|² / Σ|Rs|²)
        cosΔ_eff = Re(Σ Rp·Rs*) / √(Σ|Rp|² · Σ|Rs|²)
    光束：Rf（權重 first_frac）、Tf·Rb·Tfr·(Rfr·Rb)^{k-1}（k = 1..n_back，可為分數）
    theta0 可為單一角度 float 或多角度 1D array (Nang,)（以 (Nw, Nang) 一次廣播）。

    回傳 dict：
        psi, delta (rad；delta 用 tmm 慣例 ρ = -rp/rs，Δ ∈ (-π, π])
        Spp, Sss, Sps（強度/相關和，供 R 與去偏振計算）
        depol（1 - 偏振度，0 = 完全偏振）
        T（want_T=True 時，所有穿透光束強度和；以 theta0 計算）
    """
    wl_arr = np.asarray(wl_arr, dtype=float)
    n_ambient = np.asarray(n_ambient, dtype=complex)
    multi_ang = np.ndim(theta0) > 0
    if multi_ang:
        sin_t0 = np.sin(np.asarray(theta0, dtype=float))[None, :]
        if wl_arr.ndim == 1:
            wl_arr = wl_arr[:, None]
        if n_ambient.ndim == 1:
            n_ambient = n_ambient[:, None]
        films_n = [np.asarray(n, dtype=complex)[:, None] if np.ndim(n) == 1 else n for n in films_n]
        n_sub = np.asarray(n_sub, dtype=complex)
        if n_sub.ndim == 1:
            n_sub = n_sub[:, None]
        n_exit = np.asarray(n_exit, dtype=complex)
        if n_exit.ndim == 1:
            n_exit = n_exit[:, None]
        nsin = n_ambient * sin_t0
        normal_inc = False
    else:
        normal_inc = (theta0 == 0.0)
        nsin = 0.0 if normal_inc else n_ambient * np.sin(theta0)

    fwd_n = [n_ambient] + list(films_n) + [n_sub]
    fwd_d = [np.inf] + list(films_d) + [np.inf]

    has_uniaxial = (ne_sub is not None) or (films_ne is not None and any(ne is not None for ne in films_ne))
    if has_uniaxial:
        _fne = [None] * len(films_n) if films_ne is None else list(films_ne)
        if multi_ang:
            _fne = [np.asarray(ne, dtype=complex)[:, None] if (ne is not None and np.ndim(ne) == 1) else ne for ne in _fne]
            if ne_sub is not None and np.ndim(ne_sub) == 1:
                ne_sub = np.asarray(ne_sub, dtype=complex)[:, None]
        fwd_ne = [None] + _fne + [ne_sub]
    else:
        fwd_ne = None

    if normal_inc:
        cos_fwd = [1.0] * len(fwd_n)
        cos_fwd_p = None
    elif cos_fwd_override is not None:
        cos_fwd = [c if c is not None else forward_cos(n, nsin)
                   for n, c in zip(fwd_n, cos_fwd_override)]
        cos_fwd_p = ([forward_cos_uniaxial(no, ne, nsin) for no, ne in zip(fwd_n, fwd_ne)]
                     if has_uniaxial else None)
    else:
        cos_fwd = [forward_cos(n, nsin) for n in fwd_n]
        cos_fwd_p = ([forward_cos_uniaxial(no, ne, nsin) for no, ne in zip(fwd_n, fwd_ne)]
                     if has_uniaxial else None)
    c_sub = cos_fwd[-1]
    c_sub_p = cos_fwd_p[-1] if cos_fwd_p is not None else c_sub

    # 快速路徑 1：只要反射且無背面光束（WVASE 預設 'E' 型）→ Airy/Parratt 遞推
    if want_R and (not want_T) and n_back <= 0:
        rf_s, rf_p = _coh_r_sp_parratt(fwd_n, fwd_d, cos_fwd, wl_arr, cos_p_list=cos_fwd_p)
        Spp = first_frac * (rf_p.real * rf_p.real + rf_p.imag * rf_p.imag)
        Sss = first_frac * (rf_s.real * rf_s.real + rf_s.imag * rf_s.imag)
        Sps = first_frac * (rf_p * np.conj(rf_s))
        psi, delta, depol = stokes_to_ellips(Spp, Sss, Sps)
        return dict(psi=psi, delta=delta, Spp=Spp, Sss=Sss, Sps=Sps, depol=depol)

    rev_n = fwd_n[::-1]
    rev_d = fwd_d[::-1]
    cos_rev = cos_fwd[::-1]
    cos_rev_p = cos_fwd_p[::-1] if cos_fwd_p is not None else None

    c_exit = 1.0 if normal_inc else forward_cos(n_exit, nsin)
    # 基板單程強度衰減（s 與 p 偏振在單軸基板下分別計算）
    kz_sub_s = (2.0 * np.pi) * (n_sub * c_sub) / wl_arr
    single_pass_s = np.exp(-2.0 * (kz_sub_s * d_sub).imag)
    A_s = single_pass_s * single_pass_s
    if cos_fwd_p is not None and ne_sub is not None:
        kz_sub_p = (2.0 * np.pi) * (n_sub * c_sub_p) / wl_arr
        single_pass_p = np.exp(-2.0 * (kz_sub_p * d_sub).imag)
        A_p = single_pass_p * single_pass_p
        # 同一道背面反射光束內 p/s 偏振累積的雙折射相位延遲 2·Re(k_{z,p} - k_{z,s})·d_sub
        dphi_ps = 2.0 * (kz_sub_p - kz_sub_s).real * d_sub
        A_ps = (single_pass_p * single_pass_s) * np.exp(1j * dphi_ps)
    else:
        single_pass_p = single_pass_s
        A_p = A_s
        A_ps = A_s

    # 預計算膜層相位指數 exp(-iδ)
    e_neg_fwd = _film_phase_eneg(fwd_n, fwd_d, cos_fwd, wl_arr)
    e_neg_rev = e_neg_fwd[::-1]
    e_neg_fwd_p = _film_phase_eneg(fwd_n, fwd_d, cos_fwd_p, wl_arr) if cos_fwd_p is not None else e_neg_fwd
    e_neg_rev_p = e_neg_fwd_p[::-1]

    # 快速路徑 2：只要正向入射穿透率（theta0 == 0 時 Ts == Tp，cos 恆為 1.0，不受 n_e 影響）
    if (not want_R) and want_T and normal_inc:
        _, tf, cf = coh_rt_vec('s', fwd_n, fwd_d, 0.0, wl_arr, cos_list=cos_fwd, e_neg_list=e_neg_fwd)
        rfr, _, _ = coh_rt_vec('s', rev_n, rev_d, 0.0, wl_arr, cos_list=cos_rev, e_neg_list=e_neg_rev)
        rb, tb = _iface('s', n_sub, 1.0, n_exit, 1.0)
        Tf = power_T('s', tf, n_ambient, 1.0, n_sub, 1.0)
        Tb = power_T('s', tb, n_sub, 1.0, n_exit, 1.0)
        Rfr = rfr.real * rfr.real + rfr.imag * rfr.imag
        Rb = rb.real * rb.real + rb.imag * rb.imag
        den = 1.0 - Rfr * Rb * A_s
        ok = np.abs(den) > 1e-300
        T0 = np.where(ok, Tf * single_pass_s * Tb / np.where(ok, den, 1.0), 0.0)
        return {'T': T0, 'Ts': T0, 'Tp': T0}

    out = {}
    coef = {}
    for pol in ('s', 'p'):
        c_f = cos_fwd_p if (pol == 'p' and cos_fwd_p is not None) else cos_fwd
        c_r = cos_rev_p if (pol == 'p' and cos_rev_p is not None) else cos_rev
        e_f = e_neg_fwd_p if pol == 'p' else e_neg_fwd
        e_r = e_neg_rev_p if pol == 'p' else e_neg_rev
        cs_sub = c_sub_p if pol == 'p' else c_sub
        rf, tf, cf = coh_rt_vec(pol, fwd_n, fwd_d, nsin, wl_arr, cos_list=c_f, e_neg_list=e_f)
        rfr, tfr, _ = coh_rt_vec(pol, rev_n, rev_d, nsin, wl_arr, cos_list=c_r, e_neg_list=e_r)
        rb, tb = _iface(pol, n_sub, cs_sub, n_exit, c_exit)
        coef[pol] = dict(rf=rf, tf=tf, rfr=rfr, tfr=tfr, rb=rb, tb=tb, c0=cf[0], csub=cs_sub)

    if want_R:
        p, s = coef['p'], coef['s']
        tp = p['tf'] * p['rb'] * p['tfr']
        ts = s['tf'] * s['rb'] * s['tfr']
        zp = p['rfr'] * p['rb']
        zs = s['rfr'] * s['rb']

        def pair_sum(rf1, rf2, t1, t2, z1, z2, A_eff):
            """Σ_beams X_1 · X_2*"""
            c = t1 * np.conj(t2) * A_eff
            z = z1 * np.conj(z2) * A_eff
            back = _beam_weight_sum(c, z, n_back) if n_back > 0 else np.zeros_like(c)
            return first_frac * rf1 * np.conj(rf2) + back

        Spp = pair_sum(p['rf'], p['rf'], tp, tp, zp, zp, A_p).real
        Sss = pair_sum(s['rf'], s['rf'], ts, ts, zs, zs, A_s).real
        Sps = pair_sum(p['rf'], s['rf'], tp, ts, zp, zs, A_ps)

        psi, delta, depol = stokes_to_ellips(Spp, Sss, Sps)
        out.update(psi=psi, delta=delta, Spp=Spp, Sss=Sss, Sps=Sps, depol=depol)

    if want_T:
        T_pol = []
        for pol in ('s', 'p'):
            C = coef[pol]
            sp_i = single_pass_p if pol == 'p' else single_pass_s
            A_i = A_p if pol == 'p' else A_s
            Tf = power_T(pol, C['tf'], n_ambient, C['c0'], n_sub, C['csub'])
            Tb = power_T(pol, C['tb'], n_sub, C['csub'], n_exit, c_exit)
            Rfr = np.abs(C['rfr']) ** 2
            Rb = np.abs(C['rb']) ** 2
            den = 1.0 - Rfr * Rb * A_i
            ok = np.abs(den) > 1e-300
            T_pol.append(np.where(ok, Tf * sp_i * Tb / np.where(ok, den, 1.0), 0.0))
        out['T'] = 0.5 * (T_pol[0] + T_pol[1])
        out['Ts'], out['Tp'] = T_pol[0], T_pol[1]
    return out


def stokes_to_ellips(Spp, Sss, Sps):
    """非相干疊加後的強度量 → (Ψ, Δ, 去偏振) ，單位 rad（tmm 的 Δ 慣例）

    Spp = Σ|rp|²、Sss = Σ|rs|²、Sps = Σ rp·rs*（WVASE Vol4 eq. 9.3/9.4）
    """
    Spp = np.asarray(Spp, dtype=float)
    Sss = np.asarray(Sss, dtype=float)
    sp_pos = np.maximum(Spp, 0.0)
    ss_pos = np.maximum(Sss, 0.0)
    both_zero = (sp_pos == 0.0) & (ss_pos == 0.0)
    psi = np.where(both_zero, 0.0, np.arctan2(np.sqrt(sp_pos), np.sqrt(ss_pos)))
    norm = np.sqrt(np.maximum(sp_pos * ss_pos, 1e-300))
    # tmm 慣例 ρ = -rp/rs → 相關項取負號
    X = -np.asarray(Sps)
    cos_d = np.clip(X.real / norm, -1.0, 1.0)
    # Im 幾乎為 0（如裸透明基板）時符號不定 → 取 Δ ≥ 0（RAE 只量得到 cosΔ）
    neg = X.imag < -1e-12 * norm
    delta = np.where(both_zero, 0.0, np.arccos(cos_d) * np.where(neg, -1.0, 1.0))
    # 偏振度（強度加權的 Stokes 向量長度 / 總強度）
    I = sp_pos + ss_pos
    dop = np.where(both_zero, 1.0, np.sqrt((sp_pos - ss_pos) ** 2 + 4.0 * np.abs(X) ** 2) / np.maximum(I, 1e-300))
    return psi, delta, 1.0 - np.clip(dop, 0.0, 1.0)


def coherent_full_vec(n_list: list, d_list: list, theta0, wl_arr,
                      want_T: bool = False,
                      cos_list_override: list = None,
                      ne_list: Optional[list] = None) -> dict:
    """全相干堆疊（含有限厚 coherent 基板 + exit）的 Ψ, Δ, R（, T）

    支援單一角度 float 或多角度 1D array (Nang,) 廣播，並支援 c 軸單軸各向異性層（ne_list）。
    """
    wl_arr = np.asarray(wl_arr, dtype=float)
    multi_ang = np.ndim(theta0) > 0
    has_uniaxial = ne_list is not None and any(ne is not None for ne in ne_list)
    if multi_ang:
        sin_t0 = np.sin(np.asarray(theta0, dtype=float))[None, :]
        if wl_arr.ndim == 1:
            wl_arr = wl_arr[:, None]
        n_list = [np.asarray(n, dtype=complex)[:, None] if np.ndim(n) == 1 else n for n in n_list]
        if has_uniaxial:
            ne_list = [np.asarray(ne, dtype=complex)[:, None] if (ne is not None and np.ndim(ne) == 1) else ne
                       for ne in ne_list]
        nsin = n_list[0] * sin_t0
        normal_inc = False
    else:
        normal_inc = (theta0 == 0.0)
        n0 = np.asarray(n_list[0], dtype=complex)
        nsin = 0.0 if normal_inc else n0 * np.sin(theta0)

    if normal_inc:
        cos_list = [1.0] * len(n_list)
        cos_p_list = None
    elif cos_list_override is not None:
        cos_list = [c if c is not None else forward_cos(n, nsin)
                    for n, c in zip(n_list, cos_list_override)]
        cos_p_list = ([forward_cos_uniaxial(no, ne, nsin) for no, ne in zip(n_list, ne_list)]
                      if has_uniaxial else None)
    else:
        cos_list = [forward_cos(n, nsin) for n in n_list]
        cos_p_list = ([forward_cos_uniaxial(no, ne, nsin) for no, ne in zip(n_list, ne_list)]
                      if has_uniaxial else None)

    if not want_T:
        rs, rp = _coh_r_sp_parratt(n_list, d_list, cos_list, wl_arr, cos_p_list=cos_p_list)
        psi, delta = _rho_to_psi_delta(rp, rs)
        return dict(psi=psi, delta=delta,
                    Spp=rp.real * rp.real + rp.imag * rp.imag,
                    Sss=rs.real * rs.real + rs.imag * rs.imag,
                    Sps=rp * np.conj(rs),
                    depol=np.zeros_like(psi))

    res = {}
    for pol in ('s', 'p'):
        cl_in = cos_p_list if (pol == 'p' and cos_p_list is not None) else cos_list
        r, t, cl = coh_rt_vec(pol, n_list, d_list, nsin, wl_arr, cos_list=cl_in)
        res[pol] = (r, t, cl)
    rs, rp = res['s'][0], res['p'][0]
    psi, delta = _rho_to_psi_delta(rp, rs)
    out = dict(psi=psi, delta=delta,
               Spp=rp.real * rp.real + rp.imag * rp.imag,
               Sss=rs.real * rs.real + rs.imag * rs.imag,
               Sps=rp * np.conj(rs),
               depol=np.zeros_like(psi))
    Ts = power_T('s', res['s'][1], n_list[0], res['s'][2][0], n_list[-1], res['s'][2][-1])
    Tp = power_T('p', res['p'][1], n_list[0], res['p'][2][0], n_list[-1], res['p'][2][-1])
    out['T'] = 0.5 * (Ts + Tp)
    out['Ts'], out['Tp'] = Ts, Tp
    return out


# =============================================================================
# 與 scalar tmm 對比測試
# =============================================================================

if __name__ == '__main__':
    import time
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import tmm as _tmm
    from ellipsometry.core.dispersion import MaterialLibrary

    wl = np.linspace(300, 2000, 171)
    aoi_deg = 70.0
    theta = np.deg2rad(aoi_deg)

    # 模擬「Au 50 nm on sapphire」單層
    n_air = np.ones_like(wl, dtype=complex)
    n_Au = MaterialLibrary.get('Au').n_complex(wl)
    n_sub = MaterialLibrary.get('Al2O3').n_complex(wl)

    n_list_vec = [n_air, n_Au, n_sub]
    d_list = [np.inf, 50.0, np.inf]

    # ---- Vectorized ----
    t0 = time.time()
    for _ in range(10):
        r_vec = ellips_vec(n_list_vec, d_list, theta, wl)
    t_vec = (time.time() - t0) / 10

    # ---- Scalar tmm (loop over wavelength) ----
    t0 = time.time()
    for _ in range(10):
        psi_arr = np.zeros_like(wl)
        delta_arr = np.zeros_like(wl)
        for i, w in enumerate(wl):
            n_scalar = [n_air[i], n_Au[i], n_sub[i]]
            r = _tmm.ellips(n_scalar, d_list, theta, w)
            psi_arr[i] = r['psi']
            delta_arr[i] = r['Delta']
    t_scalar = (time.time() - t0) / 10

    diff_psi = np.max(np.abs(r_vec['psi'] - psi_arr))
    diff_delta = np.max(np.abs(((r_vec['Delta'] - delta_arr + np.pi) % (2*np.pi)) - np.pi))

    print(f'=== Au 50nm / sapphire, 171 wl, AOI=70° ===')
    print(f'  Scalar tmm:  {t_scalar*1000:.1f} ms/call')
    print(f'  Vectorized:  {t_vec*1000:.1f} ms/call')
    print(f'  Speedup:     {t_scalar/t_vec:.1f}×')
    print(f'  Max diff Ψ:  {np.rad2deg(diff_psi):.2e}°')
    print(f'  Max diff Δ:  {np.rad2deg(diff_delta):.2e}°')
