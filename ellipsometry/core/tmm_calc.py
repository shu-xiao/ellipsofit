"""
TMM (Transfer Matrix Method) 計算模組

封裝 tmm 套件，將色散模型 (DispersionModel) 組成的層堆疊轉換為：
    - 反射：Ψ(λ, AOI), Δ(λ, AOI)
    - 穿透：T(λ) at AOI=0
    - 偽介電函數 <ε>(λ, AOI)（用於探索/快速看圖）
    - 點對點 nk 反演（給 fit e2_only 模式用）

對應 WVASE 「Substrate Backside Correction = ON」行為：
    薄膜層 coherent=True → 干涉
    基板層 coherent=False + 有限厚度 → 強度疊加（無 fringes）
    自動在最後加 air exit 處理穿透

Usage:
    layers = [
        Layer('ambient', MaterialLibrary.get('air'),   np.inf, coherent=False),
        Layer('film',    drude_lorentz_model,           50.0,   coherent=True),
        Layer('subst',   MaterialLibrary.get('Si'),     1e6,    coherent=False),
    ]
    res = calculate(layers, wl_nm, [65, 70, 75])
    print(res.psi.shape)   # (Nw, 3)
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np
import tmm

from .dispersion import DispersionModel
from .tmm_vec import (forward_cos,
                      incoherent_substrate_vec, coherent_full_vec, stokes_to_ellips)


# =============================================================================
# 資料容器
# =============================================================================

@dataclass
class Layer:
    """單層膜定義

    Attributes
    ----------
    name : str
        識別名稱（log 用）
    material : DispersionModel
        色散模型（可呼叫 .n_complex(wl)）
    thickness_nm : float
        厚度 (nm)。np.inf 表示半無限（最後一層基板用）
    coherent : bool
        True=相干（薄膜應 True），False=非相干（厚基板應 False）
    """
    name: str
    material: DispersionModel
    thickness_nm: float
    coherent: bool = True

    def __post_init__(self):
        # 負厚度或 NaN 在 TMM 裡也算得出「看似合理」的 Ψ/Δ（相位反向），不能默默接受
        t = float(self.thickness_nm)
        if not (t >= 0.0):
            raise ValueError(f'膜層 {self.name!r} 的厚度必須 ≥ 0 nm（收到 {self.thickness_nm!r}）')


@dataclass
class TMMResult:
    """計算結果"""
    wavelength: np.ndarray             # (Nw,) nm
    angles: list                       # [AOI 度]
    psi: np.ndarray                    # (Nw, Nangle) 度
    delta: np.ndarray                  # (Nw, Nangle) 度
    T: Optional[np.ndarray] = None     # (Nw,) 穿透率 (0-1) at AOI=0
    R_unp: Optional[np.ndarray] = None # (Nw, Nangle) 非偏振反射強度
    layers: list = field(default_factory=list)   # 紀錄用
    depol: Optional[np.ndarray] = None # (Nw, Nangle) 去偏振 1-DOP（背面光束 / 非理想效應造成）
    # 強度量（Mueller 相加用）：Σ|rp|²、Σ|rs|²、Σ rp·rs*，(Nw, Nangle)
    S_pp: Optional[np.ndarray] = None
    S_ss: Optional[np.ndarray] = None
    approx_delta: bool = False         # 舊欄位（相容用）：中間非相干層現在以 Stokes 疊加精確計算，恆為 False
    S_ps: Optional[np.ndarray] = None


# 背面修正預設（WVASE Model|Options）：
#   n_reflections — 收進偵測器的背面反射光束數（可為分數；0 = WVASE 預設 'E' 資料型別，
#                   inf = 全部，≥3 實務上等同 inf）
#   first_reflection — 主光束（前表面反射）收集比例，WVASE 參數 1stRefl（0–1）
DEFAULT_BACKSIDE = {'n_reflections': 0.0, 'first_reflection': 1.0}

# 非理想效應（WVASE Model|Options，Vol2 p.7-79～7-83），預設全關
#   thickness_nonuniformity — ThkUni，%：所有膜層厚度在 ±% 內取樣（基板不變）
#   bandwidth               — BndWdth，nm：波長在中心 ±bandwidth/2 內取樣（全寬，推論）
#   angle_spread            — AngSprd，度：AOI 在 ±angle_spread/2 內取樣（全寬，推論）
#   n_points                — 每種效應的取樣點數（奇數，手冊建議 5）
#   profile                 — 'gaussian'（邊緣 = ±2σ，推論）/ 'uniform' / 'triangle'
# 各取樣結構的 Mueller 矩陣（即 Spp、Sss、Sps 強度量）加權相加，產生去偏振。
DEFAULT_NONIDEAL = {'thickness_nonuniformity': 0.0, 'bandwidth': 0.0, 'angle_spread': 0.0,
                    'n_points': 5, 'profile': 'gaussian'}


def convolution_profile(n_points: int, profile: str = 'gaussian'):
    """回傳 (u, w)：u ∈ [-1, 1] 等距 n 點（邊緣 = 最大偏移），w 已正規化"""
    n = int(n_points)
    if n < 1:
        raise ValueError('n_points 至少 1')
    if n % 2 == 0:
        n += 1                      # 手冊要求奇數
    u = np.linspace(-1.0, 1.0, n) if n > 1 else np.zeros(1)
    if profile == 'uniform':
        w = np.ones(n)
    elif profile == 'triangle':
        w = (n + 1) / 2 - np.abs(np.arange(n) - (n - 1) / 2)
    elif profile == 'gaussian':
        w = np.exp(-0.5 * (2.0 * u) ** 2)
    else:
        raise ValueError(f'未知 convolution profile: {profile}')
    return u, w / w.sum()


def _nk_cached(material, wl, nk_cache):
    """查 / 存固定材料的 nk；動態層若有 _nk_memo 單槽快取且波長物件相同亦直接命中。

    只將 material.cache_nk 為 True 的材料放進 nk_cache（Fitter 對不擬合的層設定），
    並在 value 中保留 material 與 wl 的參考：避免物件被回收後 id 被重用而取到舊值。
    """
    if nk_cache is None or not getattr(material, 'cache_nk', False):
        memo = getattr(material, '_nk_memo', None)
        if memo is not None and memo[0] is wl:
            return memo[1]
        nk = material.n_complex(wl)
        if hasattr(material, '_nk_memo'):
            material._nk_memo = (wl, nk)
        return nk
    key = (id(material), id(wl))
    hit = nk_cache.get(key)
    if hit is not None and hit[0] is material and hit[1] is wl:
        return hit[2]
    nk = material.n_complex(wl)
    if len(nk_cache) > 256:
        nk_cache.clear()
    nk_cache[key] = (material, wl, nk)
    return nk


# =============================================================================
# 主計算函式
# =============================================================================

def _seg_coeffs(pol, n_list, d_list, th_list, a, b, lam):
    """非相干層 a 與 b 之間（中間全為相干層）的振幅係數 (r, t, r', t')：
    r, t 為由 a 入射往 b；r', t' 為由 b 入射往 a。相鄰兩非相干層直接用 Fresnel 介面係數。"""
    if b == a + 1:
        return (tmm.interface_r(pol, n_list[a], n_list[b], th_list[a], th_list[b]),
                tmm.interface_t(pol, n_list[a], n_list[b], th_list[a], th_list[b]),
                tmm.interface_r(pol, n_list[b], n_list[a], th_list[b], th_list[a]),
                tmm.interface_t(pol, n_list[b], n_list[a], th_list[b], th_list[a]))
    ns = list(n_list[a:b + 1])
    ds = [np.inf] + list(d_list[a + 1:b]) + [np.inf]
    fw = tmm.coh_tmm(pol, ns, ds, th_list[a], lam)
    bw = tmm.coh_tmm(pol, ns[::-1], ds[::-1], th_list[b], lam)
    return fw['r'], fw['t'], bw['r'], bw['t']


def _inc_stokes_R(n_list, d_list, c_list, th0, lam, n_back=np.inf, first_frac=1.0, sub_idx=None):
    """含任意非相干層的堆疊反射 Stokes 強度量 (Σ|rp|², Σ|rs|², Σ rp·rs*)，tmm 振幅慣例。

    每條光束的 p、s 振幅各自是沿途係數的乘積，所以 Σ_光束 a_p·a_s* 也逐元素相乘，
    三個通道 (pp, ss, ps) 都滿足和非相干強度一樣的幾何級數：
        R_X(a) = R_X + T_X·L·Rb_X·L·T'_X / (1 − R'_X·L·Rb_X·L)
    其中 R_pp = |r_p|²、R_ps = r_p·r_s*（T、R' 同理），L = |exp(iδ_b)|²。
    非相干層為各向同性，p、s 的相位 δ 相同，所以 ps 通道的 L 也是 |exp(iδ)|²（相位抵消），
    這就是 p/s 相關性能穿過厚非相干層而保留下來的原因。由底往上遞迴到 ambient。
    pp、ss 兩通道與 tmm.inc_tmm 的 R 相同（測試有對照）。

    背面修正（與 _calculate_vectorized 的 incoherent_substrate_vec 同一套語意）：
    sub_idx 為有限厚非相干基板的索引時，基板內的來回光束只收 n_back 條（可為分數，
    0 = WVASE 'E' 資料型別、inf = 全部），first_frac 乘在「沒進過基板背面」的光束上。
    n_back 為 0 或 inf 時精確；介於中間時，被上方非相干層反射回基板的光束不另計次數（近似）。
    """
    if sub_idx is None or (not np.isfinite(n_back) and first_frac == 1.0):
        return _inc_stokes_core(n_list, d_list, c_list, th0, lam, None, np.inf)
    full = _inc_stokes_core(n_list, d_list, c_list, th0, lam, sub_idx, n_back)
    if first_frac == 1.0:
        return full
    front = _inc_stokes_core(n_list, d_list, c_list, th0, lam, sub_idx, 0.0)
    return tuple(first_frac * f + (a - f) for a, f in zip(full, front))


def _inc_stokes_core(n_list, d_list, c_list, th0, lam, sub_idx, n_back):
    from .tmm_vec import _beam_weight_sum
    n_arr = np.asarray(n_list, dtype=complex)
    th_list = tmm.list_snell(n_arr, th0)
    inc = [i for i, c in enumerate(c_list) if c == 'i']
    Rb = {'pp': 0.0, 'ss': 0.0, 'ps': 0.0 + 0.0j}          # 最底層半無限：沒有往回的光
    for a, b in zip(inc[-2::-1], inc[:0:-1]):
        rp, tp, rpr, tpr = _seg_coeffs('p', n_list, d_list, th_list, a, b, lam)
        rs, ts, rsr, tsr = _seg_coeffs('s', n_list, d_list, th_list, a, b, lam)
        if b == len(n_list) - 1 or not np.isfinite(d_list[b]):
            L = 0.0
        else:
            delta_b = 2 * np.pi * n_arr[b] * np.cos(th_list[b]) * d_list[b] / lam
            L = float(np.exp(-2.0 * np.imag(delta_b))) if np.imag(delta_b) < 350 else 0.0
        ch = {'pp': (abs(rp) ** 2, abs(tp) ** 2, abs(rpr) ** 2, abs(tpr) ** 2),
              'ss': (abs(rs) ** 2, abs(ts) ** 2, abs(rsr) ** 2, abs(tsr) ** 2),
              'ps': (rp * np.conj(rs), tp * np.conj(ts), rpr * np.conj(rsr), tpr * np.conj(tsr))}
        new = {}
        for X, (R, Tf, Rr, Tr) in ch.items():
            loop = Rr * L * Rb[X] * L
            c = Tf * L * Rb[X] * L * Tr
            if b == sub_idx:
                # 基板內來回的光束：只收 n_back 條
                back = _beam_weight_sum(np.asarray(c), np.asarray(loop), n_back) if n_back > 0 else 0.0
                new[X] = R + complex(np.asarray(back))
            else:
                den = 1.0 - loop
                new[X] = R + (c / den if abs(den) > 1e-300 else 0.0)
        Rb = new
    return float(np.real(Rb['pp'])), float(np.real(Rb['ss'])), complex(Rb['ps'])


def calculate(layers: list[Layer],
              wavelength_nm: np.ndarray,
              aoi_deg_list: list[float],
              compute_transmission: bool = True,
              compute_R: bool = False,
              nk_cache: Optional[dict] = None,
              backside: Optional[dict] = None,
              nonideal: Optional[dict] = None,
              T_aoi_deg: float = 0.0,
              T_pol: str = 'u') -> TMMResult:
    """正向計算 Ψ, Δ, T

    Parameters
    ----------
    layers : list[Layer]
        從入射側到基板（含 ambient 和基板）
    wavelength_nm : array (Nw,)
    aoi_deg_list : list[float]
    compute_transmission : bool
        True=計算 T（入射角 T_aoi_deg、偏振 T_pol），需要基板有有限厚度
    T_aoi_deg, T_pol : float, str
        穿透量測的入射角（度）與偏振：'u' 非偏振（uT）、'p'（pT）、's'（sT）。預設 0°、'u'
    compute_R : bool
        True=額外回傳非偏振反射強度
    nk_cache : dict, optional
        固定材料 nk 快取（只對 material.cache_nk=True 的材料生效）
    backside : dict, optional
        非相干有限厚基板的背面修正（WVASE Eb 資料型別）：
        {'n_reflections': inf, 'first_reflection': 1.0}，見 DEFAULT_BACKSIDE
    nonideal : dict, optional
        厚度不均 / 頻寬 / 角度發散，見 DEFAULT_NONIDEAL（預設全關）

    計算路徑（全部向量化於波長軸）：
        - 基板半無限                       → 全相干
        - 基板有限 + coherent，膜層全相干   → 全相干（含 exit）
        - 基板有限 + incoherent，膜層全相干 → WVASE 背面修正（Vol4 eq. 9.3/9.4）
        - 其他（中間有 incoherent 層）      → 逐波長 Stokes 疊加（Ψ, Δ, 去偏振；T 用 tmm.inc_tmm）

    Returns
    -------
    TMMResult
    """
    if len(layers) < 2:
        raise ValueError(f'至少需要 ambient + 基板兩層，收到 {len(layers)} 層')

    ni = dict(DEFAULT_NONIDEAL)
    if nonideal:
        ni.update({k: v for k, v in nonideal.items() if v is not None})
    if any(float(ni[k]) != 0.0 for k in ('thickness_nonuniformity', 'bandwidth', 'angle_spread')):
        return _calculate_nonideal(layers, wavelength_nm, aoi_deg_list, compute_transmission,
                                   compute_R, nk_cache, backside, ni, T_aoi_deg=T_aoi_deg, T_pol=T_pol)

    wl = np.asarray(wavelength_nm, dtype=float)
    Nw = len(wl)
    Nang = len(aoi_deg_list)
    bs = dict(DEFAULT_BACKSIDE)
    if backside:
        bs.update({k: v for k, v in backside.items() if v is not None})
    n_back = float(bs['n_reflections'])
    first_frac = float(bs['first_reflection'])

    # 先預計算所有層的複數折射率 (Nw,)；單軸各向異性層另取面外折射率 n_e
    nk_table = [_nk_cached(ly.material, wl, nk_cache) for ly in layers]
    ne_table = [ly.material.n_complex_e(wl) if hasattr(ly.material, 'n_complex_e') else None
                for ly in layers]
    if not any(ne is not None for ne in ne_table):
        ne_table = None

    substrate = layers[-1]
    substrate_finite = np.isfinite(substrate.thickness_nm)
    films = layers[1:-1]
    films_coherent = all(ly.coherent for ly in films)

    if films_coherent:
        return _calculate_vectorized(layers, nk_table, wl, aoi_deg_list,
                                     compute_transmission, compute_R,
                                     n_back, first_frac, nk_cache=nk_cache,
                                     ne_table=ne_table, T_aoi_deg=T_aoi_deg, T_pol=T_pol)

    # ---------- 以下為舊版 fallback（中間有 incoherent 層）----------
    if ne_table is not None:
        # fallback 的相干段走 tmm.coh_tmm（各向同性），會把 n_e 靜默當成 n_o（實測差到 ΔΔ≈56°）。
        # 在支援之前明確報錯，不要給錯的 Ψ/Δ。
        raise ValueError('中間有非相干層時暫不支援單軸（Uniaxial）材料：請把該層改成相干，'
                         '或改用各向同性材料')

    # 判斷基板是否為有限厚度（決定要不要加 air exit）
    substrate = layers[-1]
    substrate_finite = np.isfinite(substrate.thickness_nm)

    # 建構反射用堆疊
    # - 若基板有限：[ambient, films..., substrate, air_exit]
    # - 若基板無限：[ambient, films..., substrate(inf)]
    if substrate_finite:
        d_R = [np.inf] + [ly.thickness_nm for ly in layers[1:]] + [np.inf]
        c_R = ['i']    + [_coh_flag(ly) for ly in layers[1:]] + ['i']
        n_arrays_R = nk_table + [np.ones_like(wl, dtype=complex)]  # air exit
    else:
        d_R = [np.inf] + [ly.thickness_nm for ly in layers[1:]]
        c_R = ['i']    + [_coh_flag(ly) for ly in layers[1:]]
        n_arrays_R = nk_table

    aoi_rad = [np.deg2rad(a) for a in aoi_deg_list]
    # 有限厚非相干基板：背面修正（n_reflections／first_reflection）只作用在它身上，
    # 與 _calculate_vectorized 一致；相干或無限厚基板沒有背面光束可截斷
    sub_idx = len(d_R) - 2 if (substrate_finite and c_R[-2] == 'i') else None

    R_unp = np.zeros((Nw, Nang)) if compute_R else None
    T = np.zeros(Nw) if compute_transmission else None

    # 反射：各光束彼此非相干、光束內 p/s 相干，以 Stokes 強度量 Σ|rp|²、Σ|rs|²、Σ rp·rs* 疊加
    # （與基板背面修正同一套，WVASE Vol4 eq. 9.3/9.4）。Ψ、Δ、去偏振都來自同一組和。
    S_pp = np.zeros((Nw, Nang))
    S_ss = np.zeros((Nw, Nang))
    S_ps = np.zeros((Nw, Nang), dtype=complex)
    for j, theta in enumerate(aoi_rad):
        for i, wlam in enumerate(wl):
            n_list = [arr[i] for arr in n_arrays_R]
            S_pp[i, j], S_ss[i, j], S_ps[i, j] = _inc_stokes_R(n_list, d_R, c_R, theta, wlam,
                                                               n_back, first_frac, sub_idx)
    psi_r, delta_r, depol = stokes_to_ellips(S_pp, S_ss, S_ps)
    psi, delta = np.rad2deg(psi_r), np.rad2deg(delta_r)
    if compute_R:
        R_unp = 0.5 * (S_pp + S_ss)

    # 穿透：入射角 T_aoi_deg、偏振 T_pol（無限厚基板對齊 _calculate_vectorized，預設以 1e6 nm 估算）
    if compute_transmission:
        pol = _check_T_pol(T_pol)
        th_T = np.deg2rad(float(T_aoi_deg))
        if substrate_finite:
            n_T, d_T, c_T = n_arrays_R, d_R, c_R
        else:
            n_T = nk_table + [np.ones_like(wl, dtype=complex)]
            d_T = [np.inf] + [ly.thickness_nm for ly in layers[1:-1]] + [1e6, np.inf]
            c_T = ['i'] + [_coh_flag(ly) for ly in layers[1:-1]] + ['i', 'i']
        for i, wlam in enumerate(wl):
            n_list = [arr[i] for arr in n_T]
            if th_T == 0.0:
                T[i] = tmm.inc_tmm('s', n_list, d_T, c_T, 0.0, wlam)['T']
            else:
                Ts = tmm.inc_tmm('s', n_list, d_T, c_T, th_T, wlam)['T'] if pol != 'p' else 0.0
                Tp = tmm.inc_tmm('p', n_list, d_T, c_T, th_T, wlam)['T'] if pol != 's' else 0.0
                T[i] = {'s': Ts, 'p': Tp, 'u': 0.5 * (Ts + Tp)}[pol]

    return TMMResult(
        wavelength=wl, angles=list(aoi_deg_list),
        psi=psi, delta=delta, T=T, R_unp=R_unp,
        layers=layers, depol=depol, S_pp=S_pp, S_ss=S_ss, S_ps=S_ps,
        approx_delta=False,
    )


_COS_CACHE: dict = {}
_COS_CACHE_MAX = 256


def _static_cos_override(layers, nk_table, wl, theta_arr, aoi_deg_list, nk_cache, include_exit=False):
    """對固定材料（cache_nk=True）快取 (Nw, Nang) forward_cos，避免每次殘差重算 ambient 與基板幾何。

    使用獨立的模組級有界快取 _COS_CACHE，不混入 nk_cache（維持 nk_cache 只存 (mat, wl) → nk）。
    """
    if nk_cache is None or not getattr(layers[0].material, 'cache_nk', False):
        return None
    cache = _COS_CACHE
    amb_mat = layers[0].material
    theta_key = tuple(float(a) for a in aoi_deg_list)
    nsin_key = ('nsin', id(amb_mat), id(wl), theta_key)
    hit = cache.get(nsin_key)
    if hit is not None and hit[0] is amb_mat and hit[1] is wl:
        nsin = hit[2]
    else:
        nsin = np.asarray(nk_table[0], dtype=complex)[:, None] * np.sin(theta_arr)[None, :]
        if len(cache) > _COS_CACHE_MAX:
            cache.clear()
        cache[nsin_key] = (amb_mat, wl, nsin)

    out = []
    for ly, nk in zip(layers, nk_table):
        mat = ly.material
        if getattr(mat, 'cache_nk', False):
            ckey = ('cos', id(mat), id(amb_mat), id(wl), theta_key)
            chit = cache.get(ckey)
            if chit is not None and chit[0] is mat and chit[1] is amb_mat and chit[2] is wl:
                out.append(chit[3])
            else:
                c = forward_cos(np.asarray(nk, dtype=complex)[:, None], nsin)
                if len(cache) > _COS_CACHE_MAX:
                    cache.clear()
                cache[ckey] = (mat, amb_mat, wl, c)
                out.append(c)
        else:
            out.append(None)
    if include_exit:
        ekey = ('cos_exit', id(amb_mat), id(wl), theta_key)
        ehit = cache.get(ekey)
        if ehit is not None and ehit[0] is amb_mat and ehit[1] is wl:
            out.append(ehit[2])
        else:
            c_exit = forward_cos(np.ones((len(wl), 1), dtype=complex), nsin)
            if len(cache) > _COS_CACHE_MAX:
                cache.clear()
            cache[ekey] = (amb_mat, wl, c_exit)
            out.append(c_exit)
    return out


def _check_T_pol(T_pol) -> str:
    pol = str(T_pol or 'u').strip().lower()
    pol = {'ut': 'u', 'pt': 'p', 'st': 's', 't': 'u'}.get(pol, pol)
    if pol not in ('u', 'p', 's'):
        raise ValueError(f"不支援的穿透偏振：{T_pol!r}（可用 'u' / 'p' / 's'）")
    return pol


def _pick_T(o: dict, pol: str):
    if pol == 'u':
        return o['T']
    return o['Tp'] if pol == 'p' else o['Ts']


def _calculate_vectorized(layers, nk_table, wl, aoi_deg_list,
                          compute_transmission, compute_R, n_back, first_frac,
                          nk_cache=None, ne_table=None, T_aoi_deg=0.0, T_pol='u'):
    """膜層全相干時的向量化路徑（見 calculate docstring），所有 AOI 以 (Nw, Nang) 一次廣播"""
    Nw, Nang = len(wl), len(aoi_deg_list)
    substrate = layers[-1]
    finite = np.isfinite(substrate.thickness_nm)
    n_amb = nk_table[0]
    films_n = nk_table[1:-1]
    films_d = [ly.thickness_nm for ly in layers[1:-1]]
    n_sub = nk_table[-1]
    n_exit = np.ones_like(wl, dtype=complex)
    films_ne = ne_table[1:-1] if ne_table is not None else None
    ne_sub = ne_table[-1] if ne_table is not None else None

    if Nang > 0:
        theta_arr = np.deg2rad(np.asarray(aoi_deg_list, dtype=float))
        if not finite:
            cos_ov = _static_cos_override(layers, nk_table, wl, theta_arr, aoi_deg_list, nk_cache)
            ne_full = ([None] + films_ne + [ne_sub]) if ne_table is not None else None
            o = coherent_full_vec([n_amb] + films_n + [n_sub],
                                  [np.inf] + films_d + [np.inf],
                                  theta_arr, wl, want_T=False,
                                  cos_list_override=cos_ov, ne_list=ne_full)
        elif substrate.coherent:
            cos_ov = _static_cos_override(layers, nk_table, wl, theta_arr, aoi_deg_list,
                                          nk_cache, include_exit=True)
            ne_full = ([None] + films_ne + [ne_sub, None]) if ne_table is not None else None
            o = coherent_full_vec([n_amb] + films_n + [n_sub, n_exit],
                                  [np.inf] + films_d + [substrate.thickness_nm, np.inf],
                                  theta_arr, wl, want_T=False,
                                  cos_list_override=cos_ov, ne_list=ne_full)
        else:
            cos_ov = _static_cos_override(layers, nk_table, wl, theta_arr, aoi_deg_list, nk_cache)
            o = incoherent_substrate_vec(n_amb, films_n, films_d, n_sub,
                                         substrate.thickness_nm, n_exit,
                                         theta_arr, wl,
                                         n_back=n_back, first_frac=first_frac,
                                         want_T=False, cos_fwd_override=cos_ov,
                                         films_ne=films_ne, ne_sub=ne_sub)
        psi = np.rad2deg(o['psi'])
        delta = np.rad2deg(o['delta'])
        depol = o['depol']
        S_pp = o['Spp']
        S_ss = o['Sss']
        S_ps = o['Sps']
        R_unp = 0.5 * (S_pp + S_ss) if compute_R else None
    else:
        psi = np.zeros((Nw, 0))
        delta = np.zeros((Nw, 0))
        depol = np.zeros((Nw, 0))
        S_pp = np.zeros((Nw, 0))
        S_ss = np.zeros((Nw, 0))
        S_ps = np.zeros((Nw, 0), dtype=complex)
        R_unp = np.zeros((Nw, 0)) if compute_R else None

    T = None
    if compute_transmission:
        pol = _check_T_pol(T_pol)
        th_T = float(np.deg2rad(float(T_aoi_deg)))
        oblique = th_T != 0.0
        if finite and substrate.coherent:
            ne_T = ([None] + films_ne + [ne_sub, None]) if (oblique and ne_table is not None) else None
            T = _pick_T(coherent_full_vec([n_amb] + films_n + [n_sub, n_exit],
                                          [np.inf] + films_d + [substrate.thickness_nm, np.inf],
                                          th_T, wl, want_T=True, ne_list=ne_T), pol)
        else:
            # 穿透：所有穿透光束都收（WVASE Et/pT 不受 Model|Options 光束數影響）；
            # 若基板厚度未填（infinite），以 1 mm 非相干基板估算（透明基板近似無吸收、不透明基板自動歸零），避免回傳全 0 水平線
            d_sub_T = substrate.thickness_nm if finite else 1e6
            ne_kw = (dict(films_ne=films_ne, ne_sub=ne_sub)
                     if (oblique and ne_table is not None) else {})
            T = _pick_T(incoherent_substrate_vec(n_amb, films_n, films_d, n_sub,
                                                 d_sub_T, n_exit, th_T, wl,
                                                 n_back=np.inf, want_T=True, want_R=False,
                                                 **ne_kw), pol)

    return TMMResult(wavelength=wl, angles=list(aoi_deg_list),
                     psi=psi, delta=delta, T=T, R_unp=R_unp,
                     layers=layers, depol=depol, S_pp=S_pp, S_ss=S_ss, S_ps=S_ps)


def _shifted_wl(wl, shift, nk_cache):
    """位移後的波長陣列；放進 nk_cache 讓同一位移在每次迭代都是同一物件（nk 快取命中）"""
    if shift == 0.0:
        return wl
    if nk_cache is None:
        return np.maximum(wl + shift, 1e-3)
    key = ('shifted_wl', id(wl), float(shift))
    hit = nk_cache.get(key)
    if hit is not None and hit[0] is wl:
        return hit[1]
    arr = np.maximum(wl + shift, 1e-3)
    nk_cache[key] = (wl, arr)
    return arr


def _calculate_nonideal(layers, wavelength_nm, aoi_deg_list, compute_transmission,
                        compute_R, nk_cache, backside, ni, T_aoi_deg=0.0, T_pol='u'):
    """非理想效應：對厚度 / 波長 / AOI 取樣，Mueller（強度量）加權相加"""
    if not all(ly.coherent for ly in layers[1:-1]):
        raise NotImplementedError('非理想效應目前只支援膜層全為 coherent 的模型')
    wl = np.asarray(wavelength_nm, dtype=float)
    u, w = convolution_profile(ni['n_points'], ni['profile'])
    thk = float(ni['thickness_nonuniformity']) / 100.0
    bw = float(ni['bandwidth'])
    asp = float(ni['angle_spread'])
    t_axis = [(max(0.0, 1.0 + thk * uk), wk) for uk, wk in zip(u, w)] if thk else [(1.0, 1.0)]
    b_axis = [(0.5 * bw * uk, wk) for uk, wk in zip(u, w)] if bw else [(0.0, 1.0)]
    a_axis = [(0.5 * asp * uk, wk) for uk, wk in zip(u, w)] if asp else [(0.0, 1.0)]

    bs = dict(DEFAULT_BACKSIDE)
    if backside:
        bs.update({k: v for k, v in backside.items() if v is not None})
    n_back = float(bs['n_reflections'])
    first_frac = float(bs['first_reflection'])

    # 預先建好各厚度縮放的層堆疊
    scaled_layers = [
        layers if scale == 1.0 else (
            [layers[0]] + [replace(ly, thickness_nm=ly.thickness_nm * scale)
                           for ly in layers[1:-1]] + [layers[-1]])
        for scale, _ in t_axis
    ]

    Nw, Nang = len(wl), len(aoi_deg_list)
    Spp = np.zeros((Nw, Nang)); Sss = np.zeros((Nw, Nang))
    Sps = np.zeros((Nw, Nang), dtype=complex)
    T = np.zeros(Nw) if compute_transmission else None
    got_T = False
    # 將角度發散軸攤平為單次向量化角度列表（避免在 a_axis 上重複跑多次 TMM）
    n_a = len(a_axis)
    flat_aois = [a + da for da, _ in a_axis for a in aoi_deg_list]
    wa_arr = np.array([wa for _, wa in a_axis], dtype=float)

    # 以波長位移為外層：每個 shift 只算一次 nk_table，避免在 t_axis × a_axis 重算最多 25×
    for shift, wb in b_axis:
        wl_k = _shifted_wl(wl, shift, nk_cache)
        nk_table = [_nk_cached(ly.material, wl_k, nk_cache) for ly in layers]
        ne_table = [ly.material.n_complex_e(wl_k) if hasattr(ly.material, 'n_complex_e') else None
                    for ly in layers]
        if not any(ne is not None for ne in ne_table):
            ne_table = None
        for (scale, wt), lys in zip(t_axis, scaled_layers):
            res = _calculate_vectorized(
                lys, nk_table, wl_k, flat_aois,
                compute_transmission=compute_transmission, compute_R=False,
                n_back=n_back, first_frac=first_frac, nk_cache=nk_cache,
                ne_table=ne_table, T_aoi_deg=T_aoi_deg, T_pol=T_pol,
            )
            w_tb = wt * wb
            if n_a == 1:
                ww = w_tb * wa_arr[0]
                Spp += ww * res.S_pp
                Sss += ww * res.S_ss
                Sps += ww * res.S_ps
            else:
                Spp += w_tb * np.tensordot(res.S_pp.reshape(Nw, n_a, Nang), wa_arr, axes=([1], [0]))
                Sss += w_tb * np.tensordot(res.S_ss.reshape(Nw, n_a, Nang), wa_arr, axes=([1], [0]))
                Sps += w_tb * np.tensordot(res.S_ps.reshape(Nw, n_a, Nang), wa_arr, axes=([1], [0]))
            if compute_transmission and res.T is not None:
                T += w_tb * res.T     # T 在 T_aoi_deg，不套用 AOI 發散
                got_T = True
    psi, delta, depol = stokes_to_ellips(Spp, Sss, Sps)
    return TMMResult(wavelength=wl, angles=list(aoi_deg_list),
                     psi=np.rad2deg(psi), delta=np.rad2deg(delta),
                     T=T if got_T else (T if compute_transmission else None),
                     R_unp=0.5 * (Spp + Sss) if compute_R else None,
                     layers=layers, depol=depol, S_pp=Spp, S_ss=Sss, S_ps=Sps)


def _coh_flag(layer: Layer) -> str:
    """Layer.coherent → tmm 的 'c'/'i' 字串"""
    return 'c' if layer.coherent else 'i'


# =============================================================================
# 偽介電函數 (pseudo-eps) — 直接從 Ψ, Δ 反推（單一介面近似）
# =============================================================================

def pseudo_epsilon(psi_deg: np.ndarray, delta_deg: np.ndarray,
                   aoi_deg: float, convention: str = 'tmm') -> np.ndarray:
    """偽介電函數 <ε>（假設樣品是半無限均勻體）

        ρ = rp/rs（物理慣例 e^{-iωt}、ñ = n + ik、rp 用 tmm 的 Fresnel 式）
        <ε> = sin²θ · [1 + tan²θ · ((1-ρ)/(1+ρ))²]      （ambient ε = 1）

    Parameters
    ----------
    convention : 'tmm'、'wvase' 或 'standard'
        'tmm'      — Δ = arg(−rp/rs)（tmm 套件慣例，本程式內部、EllipsometryData.delta 皆用此）
                     → ρ = −tanΨ·e^{iΔ}
        'wvase'    — WVASE 檔案原始 Δ（Nebraska 慣例；io 讀檔時 Δ_tmm = 180° − Δ_WVASE）
                     → ρ = tanΨ·e^{−iΔ}。兩者差的不只是 180°，Δ 的正負號也相反
        'standard' — Δ = arg(rp/rs)，同樣是物理慣例 e^{-iωt}（= Δ_tmm + 180°）→ ρ = tanΨ·e^{iΔ}。
                     不要把 WVASE 的 Δ 直接餵這個選項：會得到 ε2 < 0 的共軛結果

    回傳複數 <ε>（被動介質 Im<ε> ≥ 0）
    """
    psi = np.deg2rad(psi_deg)
    delta = np.deg2rad(delta_deg)
    if convention == 'tmm':
        rho = -np.tan(psi) * np.exp(1j * delta)
    elif convention == 'wvase':
        rho = np.tan(psi) * np.exp(-1j * delta)
    elif convention == 'standard':
        rho = np.tan(psi) * np.exp(1j * delta)
    else:
        raise ValueError(f'unknown convention: {convention}')

    sin_t = np.sin(np.deg2rad(aoi_deg))
    sin_t2 = sin_t**2
    tan_t2 = (sin_t / np.cos(np.deg2rad(aoi_deg)))**2
    inner = ((1 - rho) / (1 + rho))**2
    return sin_t2 * (1 + tan_t2 * inner)


# =============================================================================
# 點對點 nk 反演 (point-by-point inversion)
# =============================================================================

PBP_N_MAX = 10.0
PBP_K_MAX = 50.0   # 舊上限 20 太緊：Al 在 2000 nm k ≈ 20.3，解會被卡在邊界


def invert_nk_pointbypoint(measured_psi: np.ndarray,
                           measured_delta: np.ndarray,
                           wavelength_nm: np.ndarray,
                           aoi_deg: float,
                           fixed_layers_above: list[Layer],
                           target_thickness_nm: float,
                           substrate: Layer,
                           initial_nk: Optional[np.ndarray] = None,
                           verbose: bool = False,
                           fixed_layers_below: Optional[list[Layer]] = None) -> np.ndarray:
    """對每個波長 λᵢ 解 2×2 方程組找 (n, k)，使 TMM 算出 Ψ, Δ 吻合實驗

    Parameters
    ----------
    measured_psi, measured_delta : (Nw,) array
        實驗值（單一 AOI）
    wavelength_nm : (Nw,)
    aoi_deg : float
    fixed_layers_above : list[Layer]
        目標薄膜之上的層（含 ambient），nk 已知不變
    target_thickness_nm : float
        目標薄膜厚度（必須已知並固定）
    substrate : Layer
        基板（nk 已知）
    initial_nk : (Nw, 2) array, optional
        每個 λ 的初始 (n, k) 猜測。未給時第一個 λ 用 (1.5, 0.01)，之後用前一個 λ 的解
        （warm start：n, k 隨 λ 連續，避免每點從同一起點出發而在多重解之間跳支）
    verbose : bool

    Returns
    -------
    nk : (Nw, 2) array
        反推的 n(λᵢ), k(λᵢ)
    """
    from scipy.optimize import least_squares
    from .dispersion import Constant

    Nw = len(wavelength_nm)
    warm_start = initial_nk is None
    if warm_start:
        initial_nk = np.tile([1.5, 0.01], (Nw, 1))
    prev_ok = None

    result = np.zeros((Nw, 2))

    for i, wl in enumerate(wavelength_nm):
        n0, k0 = initial_nk[i]
        if warm_start and prev_ok is not None:
            n0, k0 = prev_ok
        psi_meas = measured_psi[i]
        delta_meas = measured_delta[i]

        def residual(params):
            n_try, k_try = params
            if k_try < 0:
                return [1e6, 1e6]
            target_layer = Layer(
                name='_target', material=Constant(n=n_try, k=k_try),
                thickness_nm=target_thickness_nm, coherent=True,
            )
            stack = list(fixed_layers_above) + [target_layer] + list(fixed_layers_below or []) + [substrate]
            res = calculate(
                stack, np.array([wl]), [aoi_deg],
                compute_transmission=False, compute_R=False,
            )
            d_psi = res.psi[0, 0] - psi_meas
            d_delta = ((res.delta[0, 0] - delta_meas + 180) % 360) - 180  # wrap
            return [d_psi, d_delta]

        try:
            sol = least_squares(residual, [n0, k0],
                                bounds=([0.01, 0], [PBP_N_MAX, PBP_K_MAX]),
                                max_nfev=50)
            result[i] = sol.x
            if sol.success and np.all(np.isfinite(sol.x)):
                prev_ok = (float(sol.x[0]), float(sol.x[1]))
            if verbose and i % 50 == 0:
                print(f'  λ={wl:.0f}nm  n={sol.x[0]:.3f}  k={sol.x[1]:.3f}  '
                      f'cost={sol.cost:.2e}')
        except Exception as e:
            if verbose:
                print(f'  ✗ λ={wl:.0f}nm 失敗: {e}')
            result[i] = [n0, k0]

    return result


# =============================================================================
# 自測：python -m ellipsometry.core.tmm_calc
# =============================================================================

if __name__ == '__main__':
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

    from ellipsometry.core.dispersion import MaterialLibrary
    import numpy as np

    wl = np.arange(300, 2001, 50, dtype=float)

    # 測試 1：bare Si
    print('=== Test 1: bare Si wafer ===')
    layers = [
        Layer('air', MaterialLibrary.get('air'), np.inf, coherent=False),
        Layer('Si',  MaterialLibrary.get('Si'),  1e6,    coherent=False),
    ]
    res = calculate(layers, wl, [65, 70, 75])
    print(f'  Ψ shape: {res.psi.shape}')
    print(f'  Ψ @ 500nm AOI=70°: {res.psi[wl==500, 1][0]:.3f} deg')
    print(f'  Δ @ 500nm AOI=70°: {res.delta[wl==500, 1][0]:.3f} deg')
    print(f'  T @ 1500nm: {res.T[wl==1500][0]:.4f} (應 > 0, Si 在 IR 透光)')
    print(f'  T @ 500nm:  {res.T[wl==500][0]:.4f} (應 ≈ 0, Si 吸光)')

    # 測試 2：50 nm Au / sapphire
    print('\n=== Test 2: 50 nm Au / sapphire ===')
    layers = [
        Layer('air',      MaterialLibrary.get('air'),   np.inf, coherent=False),
        Layer('Au',       MaterialLibrary.get('Au'),    50.0,   coherent=True),
        Layer('sapphire', MaterialLibrary.get('Al2O3'), 1e6,    coherent=False),
    ]
    res = calculate(layers, wl, [65, 70, 75])
    print(f'  Ψ範圍: [{res.psi.min():.2f}, {res.psi.max():.2f}] deg')
    print(f'  Δ範圍: [{res.delta.min():.2f}, {res.delta.max():.2f}] deg')
    print(f'  T 範圍: [{res.T.min():.4f}, {res.T.max():.4f}]')

    # 測試 3：與 fake data 對比
    print('\n=== Test 3: 對比 fake data (應一致或極接近) ===')
    from ellipsometry.core.io import read_reflection
    truth = read_reflection('data/sample1_Au50_sapphire/R_long.dat')
    wl_full = truth.wavelength
    layers_full = [
        Layer('air',      MaterialLibrary.get('air'),   np.inf, coherent=False),
        Layer('Au',       MaterialLibrary.get('Au'),    50.0,   coherent=True),
        Layer('sapphire', MaterialLibrary.get('Al2O3'), 1e6,    coherent=False),
    ]
    res_full = calculate(layers_full, wl_full, truth.angles)
    diff_psi = np.abs(res_full.psi - truth.psi).max()
    diff_delta = np.abs(((res_full.delta - truth.delta + 180) % 360) - 180).max()
    print(f'  Ψ max diff: {diff_psi:.4f} deg')
    print(f'  Δ max diff (wrap-aware): {diff_delta:.4f} deg')

    # 測試 4：pseudo_epsilon 的數學恆等式（只對半無限基板成立）
    print('\n=== Test 4: pseudo_epsilon @ 半無限 Si（應等於真實 ε）===')
    res2 = calculate(
        [Layer('air', MaterialLibrary.get('air'), np.inf, coherent=False),
         Layer('Si',  MaterialLibrary.get('Si'),  np.inf, coherent=False)],   # ← np.inf
        np.array([500.0]), [70.0],
    )
    eps_pseudo = pseudo_epsilon(res2.psi[0, 0], res2.delta[0, 0], 70.0)
    eps_true = MaterialLibrary.get('Si').epsilon(np.array([500.0]))[0]
    print(f'  <ε> pseudo: {eps_pseudo:.4f}')
    print(f'  ε true:    {eps_true:.4f}')
    print(f'  Δε:        {abs(eps_pseudo - eps_true):.4e}  (應 ≈ 0)')
