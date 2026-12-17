"""
進階分析：Profile likelihood 信賴區間、逐點 n,k + KK 一致性檢查、厚度掃描（MSE 地圖）、
Hampel 尖刺過濾。網頁版（webapp/webapi.py）和命令列都可直接呼叫。

統計慣例（WVASE 的 MSE 不是真正的 χ²，σ 常估得不準）：
  Profile 用分組的 profile deviance（每組雜訊尺度未知、各自以最大概似消去）：
    D(p) = Σ_g dof_g · ln RSS_g(p)，RSS_g = Σ_g u²，u = (calc − meas)/σ（不含使用者權重）
    組 = {Ψ, Δ, %Depol, T}（與 stat90 同一套，見 Fitter._stat_var_groups），
    dof_g = N_g − M·N_g/N（自由度依點數比例分攤，同 stat90）
  90% 區間：D(p) ≤ D_min + 2.706。只有一組時 D(p) − D_min ≈ Δχ²/s²、s² = χ²_min/(N − M)，
  與舊版「χ² ≤ χ²_min + 2.706·s²」相同；σ_Ψ:σ_Δ 比例寫錯時舊版會把錯的比例帶進區間。
  目標函數一致性：中心擬合、IRLS 重新標定、每個固定值的重擬都改用同一個目標 Σ_g Σ u²/v_g
  （u 只除以 σ；IRLS 把各組 σ 標定到 RSS_g ≈ dof_g，即 v_g = 1），不含使用者的角度／波長權重與
  T_weight，也不含 _combine_rt_residuals 的 √(dof_tot/dof) 係數。它的駐點才和上面的 D 一致；
  若重擬沿用含權重的目標，D 就不是 profile 的最小值而是上界，區間偏窄（反保守）：
  MC 90% 覆蓋率有 T 時 0.84、有波長權重時 0.78（見 tests/test_error_bar_coverage.py）。
"""
from __future__ import annotations

import copy

import numpy as np

from .fitter import Fitter, fix_param_at
from .io import EllipsometryData, TransmissionData
from .oscillators import kk_eps1_uniform
from .units import HC_eVnm

HC = HC_eVnm
DCHI2_90 = 2.706  # χ²(1 自由度) 的 90% 分位數


# ---------------------------------------------------------------------------
# 1. Profile likelihood
# ---------------------------------------------------------------------------

def _set(f: Fitter, values: dict):
    p = f.params.copy()
    for k, v in values.items():
        if k in p:
            p[k].value = float(v)
    return p


def _group_rss_by_kind(f: Fitter, values: dict) -> dict | None:
    """{組: (N_g, RSS_g)}，組 0 = Ψ、1 = Δ、2 = %Depol、3 = T；u 只除以 σ。分組對不上回 None"""
    u_E, _, u_T, _ = f._stat_parts_raw(_set(f, values))
    n_T = 0 if u_T is None else int(u_T.size)
    u = u_E if not n_T else np.concatenate([u_E, u_T])
    g = f._stat_var_groups(int(u_E.size), n_T)
    if g is None or g.size != u.size:
        return None
    return {int(k): (int(np.sum(g == k)), float(np.sum(u[g == k] ** 2))) for k in np.unique(g)}


def _group_rss(f: Fitter, values: dict) -> list:
    """[(N_g, RSS_g), ...]：分組同 stat90（Ψ、Δ、%Depol、T）；對不上時退回橢偏／T 兩組"""
    by = _group_rss_by_kind(f, values)
    if by is not None:
        return list(by.values())
    u_E, _, u_T, _ = f._stat_parts_raw(_set(f, values))
    out = [(int(u_E.size), float(np.sum(u_E ** 2)))]
    if u_T is not None and u_T.size:
        out.append((int(u_T.size), float(np.sum(u_T ** 2))))
    return out


def _profile_resid(f: Fitter):
    """Profile 用的殘差函式：concat(u_E, u_T)，u = (calc − meas)/σ，不含使用者權重與 T_weight、
    不含 √(dof_tot/dof) 係數；平方和 = Σ_g RSS_g，與 _group_rss_by_kind 同一組殘差"""
    def fn(params):
        u_E, _, u_T, _ = f._stat_parts_raw(params)
        return u_E if u_T is None or not u_T.size else np.concatenate([u_E, u_T])
    return fn


def _profile_refit(f: Fitter, p0, max_iter: int):
    p_fit, _ = f._local_fit(_profile_resid(f), p0, max_iter, None, False)
    return p_fit


GROUP_NAMES = {0: 'Ψ', 1: 'Δ', 2: '%Depol', 3: 'T'}


def _reweight_by_group(config, data, T, f: Fitter, params: dict, max_iter: int,
                       rounds: int = 4, tol: float = 0.01):
    """各組（Ψ、Δ、%Depol、T）的 σ 乘上「實際散布 ÷ σ」再重擬，直到比例都在 1 ± tol

    Profile likelihood 假設中心值是最大概似估計。σ 欄的 Ψ:Δ 比例和實際雜訊不符時，原本的擬合權重
    不是最佳的：估計值的實際散布比 likelihood 曲率顯示的大，區間會偏窄（σ_Ψ 0.05／σ_Δ 0.1、實際
    0.01／0.3 的 MC：90% 區間只涵蓋 30–59%）。各組 σ 依殘差重新標定後再擬合（迭代加權最小平方，
    收斂到每組雜訊未知時的最大概似解），profile 才有正確的覆蓋率。目標函數見模組說明（不含使用者權重）。
    回傳 (Fitter, params, {組名: 累積比例})；比例接近 1 時不重擬、直接回傳原本的 Fitter。
    """
    m = len(f._vary_names(f.params))
    total = {}
    # 中心先用 profile 的目標函數重擬（不含使用者權重／T_weight），駐點才和 deviance 一致
    params = {k: v.value for k, v in _profile_refit(f, _set(f, params), max_iter).items()}
    for _ in range(rounds):
        by = _group_rss_by_kind(f, params)
        if not by or len(by) < 2:
            break
        n_tot = sum(n for n, _ in by.values())
        scale = {k: np.sqrt(rss / max(n - m * n / n_tot, 1.0)) for k, (n, rss) in by.items()}
        if not all(np.isfinite(v) and v > 0 for v in scale.values()):
            break
        if all(abs(v - 1.0) < tol for v in scale.values()):
            break
        for k, v in scale.items():
            total[k] = total.get(k, 1.0) * v
        d2 = copy.copy(data)
        shp = np.shape(data.psi)
        if 0 in scale:
            d2.sigma_psi = np.broadcast_to(f._sigma_psi_eff, shp) * scale[0]
        if 1 in scale:
            d2.sigma_delta = np.broadcast_to(f._sigma_del_eff, shp) * scale[1]
        if 2 in scale and data.depol is not None:
            sd = data.sigma_depol
            sd = (np.where(np.isfinite(sd) & (sd > 0), sd, f.sigma_depol) if sd is not None
                  else np.full(np.shape(data.depol), float(f.sigma_depol)))
            d2.sigma_depol = sd * scale[2]
        T2 = T
        if T is not None and 3 in scale:
            T2 = copy.copy(T)
            T2.sigma_T = np.broadcast_to(np.asarray(f._sigma_T_eff(None), float),
                                         np.shape(T.T)) * scale[3]
        data, T = d2, T2
        f = Fitter(config, data, T)
        p0 = _set(f, params)
        p_fit = _profile_refit(f, p0, max_iter)
        params = {k: p_fit[k].value for k in p_fit}
    return f, params, {GROUP_NAMES.get(k, str(k)): float(v) for k, v in total.items()}


def _deviance(groups: list, m: int) -> float:
    """D = Σ_g dof_g · ln RSS_g，dof_g = N_g − m·N_g/N"""
    n_tot = sum(n for n, _ in groups)
    if n_tot <= 0:
        return float('nan')
    tot = 0.0
    for n_g, rss in groups:
        if not np.isfinite(rss):
            return float('inf')
        dof = max(n_g - m * n_g / n_tot, 1.0)
        tot += dof * np.log(max(rss, 1e-300))
    return float(tot)


def _chi2(f: Fitter, values: dict) -> tuple[float, int]:
    p = f.params.copy()
    for k, v in values.items():
        if k in p:
            p[k].value = float(v)
    r = f._wvase_stat_residual(p)
    return float(np.sum(r ** 2)), int(r.size)


def _crossing(x, y, thr, i0, step):
    """從最小值 i0 往 step 方向找 y 第一次超過 thr 的位置（線性內插）；找不到回 None"""
    i = i0
    while 0 <= i + step < len(x):
        j = i + step
        if y[j] > thr:
            if y[j] == y[i]:
                return float(x[j])
            return float(x[i] + (thr - y[i]) * (x[j] - x[i]) / (y[j] - y[i]))
        i = j
    return None


def profile_likelihood(config: dict, data: EllipsometryData, T: TransmissionData | None,
                       param: str, values=None, n: int = 11, base_params: dict | None = None,
                       max_iter: int = 20, progress=None, fom90: float | None = None) -> dict:
    """把 param 固定在一串值上，其他參數重新擬合，畫 χ²(param)

    values 沒給時：先正常擬合，以最佳值為中心、± 4·FOM90（沒有 FOM90 時 ±5%）取 n 點；
    區間比格點還窄時自動在區間附近再掃一次。
    回傳 values、chi2、mse、最佳值、90% 區間（lo/hi；曲線沒超過門檻的一側為 None，表示
    在掃描範圍內沒有約束 → 參數可能和別的參數簡併）、以及 WVASE 式 ±90% 供比較。
    """
    f = Fitter(config, data, T)
    if param not in f.params:
        raise ValueError(f'參數 {param} 目前沒有勾選擬合，請先勾選它再算 Profile')
    fom = fom90
    if base_params is None:
        r = f.fit(verbose=False)
        base_params = r.params
        fom = (r.params_fom90 or {}).get(param)
    # 各組雜訊重新標定後重擬（σ 欄比例和實際雜訊不符時；見 _reweight_by_group）
    fit_center = float(base_params.get(param, f.params[param].value))
    f, base_params, noise_scale = _reweight_by_group(config, data, T, f, dict(base_params),
                                                     max(int(max_iter), 30))
    p = f.params[param]
    center = float(base_params.get(param, p.value))
    auto_grid = values is None
    if values is None:
        ok = fom is not None and np.isfinite(fom) and fom > 0       # 無法決定的參數 FOM 為 NaN
        half = 4.0 * abs(fom) if ok else max(0.05 * abs(center), 1e-3)
        half = max(half, 1e-6 * max(abs(center), 1.0))
        lo = max(center - half, p.min) if np.isfinite(p.min) else center - half
        hi = min(center + half, p.max) if np.isfinite(p.max) else center + half
        values = np.linspace(lo, hi, max(int(n), 3))
    out = _profile_scan(f, param, np.sort(np.asarray(values, dtype=float)), base_params, max_iter, progress)
    lo, hi = out['ci90']
    step = float(np.min(np.diff(out['values']))) if len(out['values']) > 1 else 0.0
    if auto_grid and lo is not None and hi is not None and (hi - lo) < 2.5 * step:
        # 區間比格點還窄：以第一次的區間為準、在 ±2 倍區間內再掃一次
        c, w = 0.5 * (lo + hi), max(hi - lo, 1e-9)
        v2 = np.linspace(c - 2 * w, c + 2 * w, len(out['values']))
        if np.isfinite(p.min):
            v2 = v2[v2 >= p.min]
        if np.isfinite(p.max):
            v2 = v2[v2 <= p.max]
        if v2.size >= 5:
            out = _profile_scan(f, param, v2, base_params, max_iter, progress)
    out.update(param=param, center=center, fom90=fom, fit_center=fit_center,
               noise_scale=noise_scale, reweighted=bool(noise_scale))
    return out


def _fit_fixed(f: Fitter, param: str, v: float, base_params: dict, max_iter: int) -> dict:
    """param 固定在 v，其他參數用 profile 目標函數重擬（取代 uniqueness_fit：它用含權重的目標）"""
    p0 = _set(f, base_params)
    fix_param_at(p0[param], v)
    p_fit = _profile_refit(f, p0, max_iter)
    names = f._vary_names(p_fit)
    _, res = f._forward(p_fit)
    mse = f._compute_wvase_mse(res.psi, res.delta, res.T, len(names), res.depol)
    return {'value': float(v), 'mse': mse, 'params': {n: p_fit[n].value for n in p_fit}}


def _profile_scan(f, param, values, base_params, max_iter, progress):
    rows = []
    for i, v in enumerate(values):
        if progress:
            progress(f'Profile {param}：{i + 1}/{len(values)}')
        rows.append(_fit_fixed(f, param, v, base_params, max_iter))
    chi2, dev, npts = [], [], 0
    m_full = len(f._vary_names(f.params))
    n_groups = 0
    for r in rows:
        c, npts = _chi2(f, r['params'])
        chi2.append(c)
        grp = _group_rss(f, r['params'])
        n_groups = len(grp)
        dev.append(_deviance(grp, m_full))
    chi2 = np.array(chi2, dtype=float)
    dev = np.array(dev, dtype=float)
    dev[~np.isfinite(chi2)] = np.nan
    if not np.any(np.isfinite(dev)):
        return {'values': values.tolist(), 'chi2': chi2.tolist(), 'profile': dev.tolist(),
                'mse': [r['mse'] for r in rows], 'best': float(values[0]) if len(values) else float('nan'),
                'threshold': float('nan'), 'ci90': [None, None], 'n_points': npts, 'bounded': False,
                'n_groups': n_groups}
    i0 = int(np.nanargmin(dev))
    prof = dev - dev[i0]            # Δ(−2 ln L)，最小值處為 0
    thr = DCHI2_90
    lo = _crossing(values, prof, thr, i0, -1)
    hi = _crossing(values, prof, thr, i0, +1)
    # 交點就在最小值旁邊一格內時，線性內插太粗：改用三點拋物線
    if 0 < i0 < len(values) - 1:
        x3, y3 = values[i0 - 1:i0 + 2], prof[i0 - 1:i0 + 2]
        if np.unique(x3).size == 3 and np.all(np.isfinite(y3)):
            a2, a1, a0 = np.polyfit(x3, y3, 2)
            if a2 > 0:
                xm = -a1 / (2 * a2)
                ym = a0 - a1 ** 2 / (4 * a2)
                dx = np.sqrt(max(thr - ym, 0.0) / a2)
                if lo is not None and lo >= x3[0]:
                    lo = float(xm - dx)
                if hi is not None and hi <= x3[2]:
                    hi = float(xm + dx)
    # profile／threshold：畫圖與判斷用的 Δ(−2 ln L) 與門檻 2.706；chi2 保留原始 Σr² 供參考
    return {'values': values.tolist(), 'chi2': chi2.tolist(), 'profile': prof.tolist(),
            'mse': [r['mse'] for r in rows], 'best': float(values[i0]),
            'threshold': float(thr), 'ci90': [lo, hi], 'n_points': npts,
            'bounded': lo is not None and hi is not None, 'n_groups': n_groups}


# ---------------------------------------------------------------------------
# 2. 逐點 n,k + Kramers–Kronig 物理一致性
# ---------------------------------------------------------------------------

KK_REL_TOL = 0.005


def _nnls(A, b, max_iter=None, tol=None):
    """非負最小平方 min ||Ax − b||, x ≥ 0（Lawson–Hanson active set）

    自己寫而不用 scipy.optimize.nnls：scipy 1.12–1.14 的版本（網頁 Pyodide 釘 1.14.1）
    在這類病態矩陣上會丟「Maximum number of iterations reached」，各版結果也不一致。
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    m, n = A.shape
    max_iter = max_iter or 3 * n
    tol = tol if tol is not None else 10 * np.finfo(float).eps * np.linalg.norm(A, 1) * max(m, n)
    x = np.zeros(n)
    P = np.zeros(n, dtype=bool)
    w = A.T @ (b - A @ x)
    for _ in range(max_iter):
        if P.all() or np.max(w[~P]) <= tol:
            break
        j = np.argmax(np.where(P, -np.inf, w))
        P[j] = True
        while True:
            z = np.zeros(n)
            z[P] = np.linalg.lstsq(A[:, P], b, rcond=None)[0]
            if np.all(z[P] > 0):
                x = z
                break
            neg = P & (z <= 0)
            alpha = np.min(x[neg] / (x[neg] - z[neg]))
            x = x + alpha * (z - x)
            P &= x > tol
            x[~P] = 0.0
        w = A.T @ (b - A @ x)
    return x   # 「一致」門檻：RMS[(ε₁,KK − ε₁)/|ε|]


def kk_consistency(wavelength, n, k, uv_positions=None) -> dict:
    """檢查逐點 ε = (n + ik)² 是否可能來自被動（吸收 ≥ 0）的介質

    ε₁(E) = 常數 + KK[量測範圍內的 ε₂] + Σ_j w_j /(P_j² − E²)，w_j ≥ 0

    量測範圍外的吸收展開成一組固定位置的 pole（範圍下方含 E = 0 的 Drude 型 −1/E²，
    範圍上方多個 UV pole），權重用 NNLS 鎖非負：任何被動介質在範圍外的 ε₂ ≥ 0
    都能寫成這種形式，所以真正滿足 KK 的 ε 不會被誤判；而需要「負吸收」才能解釋的
    ε₁（例如透明區的反常色散、ε₂ 解釋不了的凸起）會留下殘差。
    範圍內的 ε₂ 在兩端各外延一小段（下端 10%、上端 5%）再截斷，讓截斷造成的
    對數奇點落在資料點之外。

    rel_rms = RMS[(ε₁,KK − ε₁)/|ε|]；noise_rel 由殘差的二階差分估逐點雜訊（推論：
    平滑的系統偏差幾乎不進二階差分）。rel_rms < tol = KK_REL_TOL + 2·noise_rel 判為一致，
    所以雜訊大時小的系統偏差看不出來（例如 0.5% 雜訊下 ~1% 的 ε₁ 凸起）。
    注意：這只檢查 n,k 本身的物理一致性。對薄金屬膜，假設厚度錯了反解出的 n,k
    多半仍然一致，所以不能拿來確認厚度。
    """
    wl = np.asarray(wavelength, dtype=float)
    n = np.asarray(n, dtype=float)
    k = np.asarray(k, dtype=float)
    ok = np.isfinite(wl) & (wl > 0) & np.isfinite(n) & np.isfinite(k)
    E = HC / wl[ok]
    order = np.argsort(E)
    E = E[order]
    if E.size < 5:
        raise ValueError('有效的逐點資料太少（< 5 點）')
    eps = (n[ok][order] + 1j * k[ok][order]) ** 2
    e1, e2 = eps.real, eps.imag
    emin, emax = float(E[0]), float(E[-1])
    lo_edge, hi_edge = 0.9 * emin, 1.05 * emax
    top = 1.1 * emax
    h = top / 4000.0
    Eg = np.arange(4001) * h
    e2g = np.interp(Eg, E, e2)
    e2g[(Eg < lo_edge) | (Eg > hi_edge)] = 0.0
    kk = np.interp(E, Eg, kk_eps1_uniform(e2g, h))

    span = emax - emin
    d = lo_edge * np.geomspace(1e-4, 1.0, 32)
    lo_poles = np.unique(np.clip(np.concatenate([[0.0], lo_edge - d]), 0.0, lo_edge - h))
    hi_poles = hi_edge + span * np.geomspace(1e-4, 50.0, 32)
    if uv_positions:
        hi_poles = np.concatenate([hi_poles, [p for p in uv_positions if p > hi_edge]])
    poles = np.concatenate([lo_poles, hi_poles])
    den = poles[None, :] ** 2 - E[:, None] ** 2
    keep = np.all(np.abs(den) > 1e-12, axis=0)
    poles, den = poles[keep], den[:, keep]
    B = 1.0 / den
    s = np.abs(B).max(axis=0)
    B = B / s
    A = np.column_stack([np.ones_like(E), -np.ones_like(E), B])   # 常數可正可負
    c = _nnls(A, e1 - kk)
    fit = kk + A @ c
    w = c[2:] / s                                    # 各 pole 的實際權重（≥ 0）
    dev = fit - e1
    absr = np.maximum(np.abs(eps), 1e-6)
    rel = float(np.sqrt(np.mean((dev / absr) ** 2)))
    rms = float(np.sqrt(np.mean(dev ** 2)))
    # 逐點雜訊：殘差的二階差分（平滑的系統偏差幾乎不進來）；白雜訊時 Var(Δ²x) = 6σ²
    d2 = np.diff(dev / absr, 2)
    noise = float(np.sqrt(np.mean(d2 ** 2) / 6.0)) if d2.size else 0.0
    tol = KK_REL_TOL + 2.0 * noise
    is_hi = poles > emax
    uv_pole = float(poles[is_hi][int(np.argmax(w[is_hi]))]) if np.any(w[is_hi] > 0) else float('nan')
    return {'E': E.tolist(), 'wavelength': (HC / E).tolist(), 'e1': e1.tolist(), 'e2': e2.tolist(),
            'e1_kk': fit.tolist(), 'rms': rms, 'rel_rms': rel, 'noise_rel': noise, 'tol': tol,
            'uv_pole': uv_pole, 'eps_inf': float(c[0] - c[1]),
            'uv_amp': float(np.sum(w[is_hi])), 'ir_amp': float(np.sum(w[~is_hi])),
            'drude_amp': float(w[0]) if poles[0] == 0.0 else 0.0,
            'worst_wavelength': float(HC / E[int(np.argmax(np.abs(dev) / absr))]),
            'consistent': bool(rel < tol)}


def pbp_with_kk(config: dict, data: EllipsometryData, layer: int, progress=None) -> dict:
    """把第 layer 層換成逐點 n,k（厚度與其他層固定在目前值），再做 KK 檢查"""
    from .autofit import point_by_point
    f = Fitter(config, data, None)
    layers, _ = f._forward(f.params, compute_T=False)
    L = layers[layer]
    thk = float(L.thickness_nm)
    if not np.isfinite(thk):
        raise ValueError('逐點擬合要選有限厚度的膜層')
    if thk < 0.5:
        raise ValueError(f'這層目前厚度 {thk:.2f} nm，太薄沒辦法逐點解 n,k；先把厚度擬合好（或用厚度掃描找起點）')

    def nk0(w):
        c = complex(np.atleast_1d(L.material.n_complex(np.array([w])))[0])
        return float(c.real), float(c.imag)

    cfg = copy.deepcopy(config)
    for i, Ly in enumerate(cfg['layers']):          # 其他層用目前擬合值，不再動
        if i != layer and isinstance(Ly, dict):
            Ly['fit_thickness'] = False
    n, k, ok = point_by_point(cfg, layer, data, None, thk, nk0, say=progress)
    out = {'wavelength': data.wavelength.tolist(), 'n': n.tolist(), 'k': k.tolist(),
           'ok': ok.tolist(), 'thickness': thk, 'layer': layer}
    nm = np.real(L.material.n_complex(data.wavelength))
    km = np.imag(L.material.n_complex(data.wavelength))
    out['n_model'], out['k_model'] = nm.tolist(), km.tolist()
    try:
        out['kk'] = kk_consistency(data.wavelength, n, k)
    except ValueError as e:
        out['kk'] = {'error': str(e)}
    return out


# ---------------------------------------------------------------------------
# 3. 厚度掃描（MSE 地圖）
# ---------------------------------------------------------------------------

def _grid_candidates(mse, refine: int) -> list:
    """厚度掃描 refine_from='grid' 的細修候選：MSE 最低的 refine 個格點 ∪ 最低格點的左右鄰點

    對數格點間距大（例如 26、44.8 nm），真正的谷底常落在兩格點之間；格點迭代數少時
    兩邊 MSE 很接近，誰進前幾名取決於 CPU／BLAS 的捨入（CI 的 Python 3.8 曾只挑 26 nm
    一側、細修停在 28.8 nm，真值 40 nm）。把最低點兩側都放進來，排序怎麼抖都會試到。
    """
    mse = np.asarray(mse, dtype=float)
    if refine <= 0:
        return []
    order = [int(i) for i in np.argsort(mse, kind='stable') if np.isfinite(mse[i])]
    if not order:
        return []
    nb = [j for j in (order[0] - 1, order[0] + 1) if 0 <= j < mse.size and np.isfinite(mse[j])]
    cand = []
    for i in order[:refine] + nb:
        if i not in cand:
            cand.append(i)
    return cand


def thickness_scan(config: dict, data: EllipsometryData, T: TransmissionData | None, layer: int,
                   lo: float, hi: float, n: int = 25, log: bool = False, max_iter: int = 20,
                   progress=None, refine: int = 3, refine_iter: int | None = None,
                   refine_from: str = 'minima', continuation: bool | str = True) -> dict:
    """厚度固定在 lo..hi 的每個值，其他參數重新擬合；回傳 MSE(d) 與所有局部極小

    continuation：
      - True（預設，適合線性細掃描）：每點從前一點的結果接著擬合。
      - False：每點從原始初始參數出發。
      - 'smart'（適合對數粗掃描）：在該厚度比較前一點參數與原始初始參數的前向 MSE，
        挑起始 MSE 較低者出發——既保留平滑區間的累積收斂（例如拖曳過振盪器後），
        又避免極薄格點（1 nm）為了補償厚度把 Drude/Lorentz 拉爆後污染後面格點。

    refine：前幾個候選再把厚度放開擬一次（refine_iter 次迭代，預設 = max_iter），
    best 取細修後 MSE 最低的。refine_from='minima' 的候選是 MSE(d) 的局部極小；
    'grid' 則是 MSE 最低的幾個格點。厚度固定時其他參數（例如 Drude 項）常能部分補償，
    格點 MSE 的排序不一定反映谷底的排序，且迭代數少時對 numpy/scipy 版本很敏感，
    所以自動起始厚度用 'grid'、讓細修決定。
    """
    cfg = copy.deepcopy(config)
    cfg['layers'][layer]['fit_thickness'] = True
    f = Fitter(cfg, data, T)
    name = f'L{layer}__thickness'
    if name not in f.params:
        raise KeyError(f'第 {layer} 層沒有可掃描的厚度')
    grid = (np.geomspace(max(lo, 1e-3), hi, n) if log else np.linspace(lo, hi, n))

    def _start_mse(pdict, dval):
        p = f.params.copy()
        if pdict is not None:
            for k, v in pdict.items():
                if k in p:
                    p[k].value = float(v)
        fix_param_at(p[name], dval)
        _, res = f._forward(p)
        return f._compute_wvase_mse(res.psi, res.delta, res.T, len(f._vary_names(p)), res.depol)

    base = None
    mse, params = [], []
    for i, d in enumerate(grid):
        if progress:
            progress(f'厚度掃描：{i + 1}/{len(grid)}（{d:.1f} nm）')
        use_base = base
        if continuation == 'smart' and base is not None:
            m_cont = _start_mse(base, d)
            m_fresh = _start_mse(None, d)
            if not (np.isfinite(m_cont) and m_cont <= m_fresh):
                use_base = None
        elif not continuation:
            use_base = None
        r = f.uniqueness_fit(name, [d], max_iter=max_iter, base_params=use_base,
                             compute_stats=False)[0]
        if continuation:
            base = r['params']
        mse.append(r['mse'])
        params.append(r['params'])
    mse = np.array(mse)
    mins = [i for i in range(len(grid))
            if (i == 0 or mse[i] <= mse[i - 1]) and (i == len(grid) - 1 or mse[i] <= mse[i + 1])]
    mins.sort(key=lambda i: mse[i])
    if refine_from == 'grid':
        cand = _grid_candidates(mse, refine)
    elif refine_from == 'minima':
        cand = mins[:refine]
    else:
        raise ValueError(f'refine_from 只能是 minima 或 grid：{refine_from!r}')
    n_it = max_iter if refine_iter is None else refine_iter

    def _refine(i, rank):
        """從格點出發、厚度也放開再擬一次，得到谷底真正的位置"""
        if progress:
            progress(f'厚度掃描：細修第 {rank + 1} 個候選（{grid[i]:.1f} nm 附近）')
        p0 = f.params.copy()
        for k, v in params[i].items():
            if k in p0:
                p0[k].value = float(v)
        p0[name].set(vary=True)
        pf, _ = f._local_fit(f._residual_both, p0, n_it, None, False)
        _, res = f._forward(pf)
        return dict(refined_thickness=float(pf[name].value),
                    refined_mse=f._compute_wvase_mse(res.psi, res.delta, res.T,
                                                     len(f._vary_names(pf)), res.depol),
                    params={k: pf[k].value for k in pf})

    refined = {}
    refine_errors = []
    for rank, i in enumerate(cand):
        try:
            refined[i] = _refine(i, rank)
        except Exception as e:      # 單一候選失敗不中斷掃描，但記下來（以前直接吞掉）
            refine_errors.append({'thickness': float(grid[i]), 'error': f'{type(e).__name__}: {e}'})
    minima = []
    for i in mins:
        m = {'thickness': float(grid[i]), 'mse': float(mse[i]), 'params': params[i]}
        m.update(refined.get(i, {}))
        minima.append(m)
    pool = minima + [dict(thickness=float(grid[i]), mse=float(mse[i]), **r)
                     for i, r in refined.items() if i not in mins]
    finite_pool = [m for m in pool if np.isfinite(m.get('refined_mse', m['mse']))]
    if finite_pool:
        best = min(finite_pool, key=lambda m: m.get('refined_mse', m['mse']))
    elif np.any(np.isfinite(mse)):
        i_best = int(np.nanargmin(mse))
        best = {'thickness': float(grid[i_best]), 'mse': float(mse[i_best]), 'params': params[i_best]}
    else:
        raise ValueError('厚度掃描所有點皆產生非有限 MSE')
    best_d = best.get('refined_thickness', best['thickness'])
    best_m = best.get('refined_mse', best['mse'])
    if continuation == 'smart' and refine > 0 and np.isfinite(best_d) and best_m > 2.0:
        # 對數粗掃由薄格點往後延續時，若使用者初始振盪器尚未擬合（前向 MSE 很高），
        # smart 比較會一路沿用 1 nm 格點撞界的變形參數；在已定出的最佳厚度處補試一次原始初值
        try:
            r_fr = f.uniqueness_fit(name, [best_d], max_iter=max_iter, base_params=None,
                                    compute_stats=False)[0]
            p0 = f.params.copy()
            for k, v in r_fr['params'].items():
                if k in p0:
                    p0[k].value = float(v)
            p0[name].set(value=float(best_d), vary=True)
            pf, _ = f._local_fit(f._residual_both, p0, n_it, None, False)
            _, res = f._forward(pf)
            m_fr = f._compute_wvase_mse(res.psi, res.delta, res.T,
                                        len(f._vary_names(pf)), res.depol)
            if np.isfinite(m_fr) and m_fr < best_m:
                best = {'thickness': float(best_d), 'mse': float(r_fr['mse']),
                        'refined_thickness': float(pf[name].value), 'refined_mse': float(m_fr),
                        'params': {k: pf[k].value for k in pf}}
        except Exception:
            pass
    return {'thickness': grid.tolist(), 'mse': mse.tolist(), 'minima': minima,
            'best': best.get('refined_thickness', best['thickness']),
            'best_mse': best.get('refined_mse', best['mse']), 'best_params': best['params'],
            'refined_from': [float(grid[i]) for i in cand], 'refine_errors': refine_errors}


# ---------------------------------------------------------------------------
# 4. Hampel 尖刺過濾
# ---------------------------------------------------------------------------

def hampel_mask(y, window: int = 11, nsig: float = 4.0, sigma=None) -> np.ndarray:
    """單點尖刺偵測（Hampel 式）

    Ψ/Δ 本身有斜率和尖銳的干涉結構，直接對 y 做滑動中位數會把真實結構當尖刺。
    所以先算每點偏離左右鄰點連線的量 r_i = y_i − (y_{i−1} + y_{i+1})/2：平滑曲線的 r
    緩慢變化，單點尖刺則是 r 的孤立大值、而且兩鄰點的 r 反號約一半。再對 r 做 Hampel
    （滑動中位數 ± nsig·1.4826·MAD），同時要求這個反號樣式。頭尾兩點無法判斷，不標。sigma（量測 σ，可為陣列）給了的話，偏差還要超過 nsig·σ·√1.5（r 的雜訊標準差），
    避免平滑區 MAD 太小時把雜訊當尖刺。（推論）
    """
    y = np.asarray(y, dtype=float)
    n = y.size
    bad = np.zeros(n, bool)
    if n < 5:
        return bad
    r = np.full(n, np.nan)
    r[1:-1] = y[1:-1] - 0.5 * (y[:-2] + y[2:])
    half = max(int(window) // 2, 2)
    for i in range(1, n - 1):
        if not np.isfinite(r[i]):
            continue
        seg = r[max(1, i - half): min(n - 1, i + half + 1)]
        seg = seg[np.isfinite(seg)]
        if seg.size < 4:
            continue
        others = np.delete(seg, np.argmin(np.abs(seg - r[i])))   # 不讓自己撐大 MAD
        med = np.median(others)
        mad = 1.4826 * np.median(np.abs(others - med))
        dev = abs(r[i] - med)
        floor = nsig * np.sqrt(1.5) * float(np.atleast_1d(sigma)[min(i, np.size(sigma) - 1)]) if sigma is not None else 0.0
        if dev <= max(nsig * mad, floor, 1e-12):
            continue
        # 非極大抑制：尖刺旁邊的點 r 也會偏，只留偏最多的那點
        if any(1 <= i + s < n - 1 and np.isfinite(r[i + s]) and abs(r[i + s] - med) > dev for s in (-1, 1)):
            continue
        nb = [r[i + s] - med for s in (-1, 1) if 1 <= i + s < n - 1 and np.isfinite(r[i + s])]
        if len(nb) == 2 and all(np.sign(v) == -np.sign(r[i] - med) for v in nb):
            bad[i] = True
    return bad


def _unwrap_deg_finite(arr: np.ndarray) -> np.ndarray:
    """只對有限元素做角度 unwrap，避免單一 NaN 污染後續整個陣列"""
    out = np.asarray(arr, dtype=float).copy()
    ok = np.isfinite(out)
    if np.sum(ok) >= 2:
        out[ok] = np.degrees(np.unwrap(np.radians(out[ok])))
    return out


def hampel_reflection(d: EllipsometryData, window: int = 11, nsig: float = 4.0) -> np.ndarray:
    """任一角度的 Ψ 或 Δ（先 unwrap）是尖刺，就標記整個波長；回傳波長方向的 bool 陣列"""
    order = np.argsort(d.wavelength)
    bad = np.zeros(d.wavelength.size, bool)
    for j in range(len(d.angles)):
        sp = d.sigma_psi[order, j] if d.sigma_psi is not None else None
        sd = d.sigma_delta[order, j] if d.sigma_delta is not None else None
        for y, sg in ((d.psi[order, j], sp), (_unwrap_deg_finite(d.delta[order, j]), sd)):
            bad[order] |= hampel_mask(y, window, nsig, sg)
    return bad


def drop_wavelengths(d: EllipsometryData, bad) -> EllipsometryData:
    keep = ~np.asarray(bad, bool)
    sub = lambda a: a[keep] if a is not None else None
    return EllipsometryData(wavelength=d.wavelength[keep], angles=list(d.angles),
                            psi=d.psi[keep], delta=d.delta[keep],
                            sigma_psi=sub(d.sigma_psi), sigma_delta=sub(d.sigma_delta),
                            source=d.source, depol=sub(d.depol), sigma_depol=sub(d.sigma_depol),
                            x_unit=d.x_unit)


def drop_transmission(t: TransmissionData, bad) -> TransmissionData:
    keep = ~np.asarray(bad, bool)
    return TransmissionData(wavelength=t.wavelength[keep], T=t.T[keep], angle=t.angle,
                            sigma_T=t.sigma_T[keep] if t.sigma_T is not None else None,
                            source=t.source, unit=t.unit, x_unit=t.x_unit,
                            polarization=t.polarization)
