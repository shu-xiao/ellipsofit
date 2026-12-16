"""
進階分析：Profile likelihood 信賴區間、逐點 n,k + KK 一致性檢查、厚度掃描（MSE 地圖）、
Hampel 尖刺過濾。網頁版（webapp/webapi.py）和命令列都可直接呼叫。

統計慣例（WVASE 的 MSE 不是真正的 χ²，σ 常估得不準）：
  χ² = Σ r²，r = (calc − meas)/σ（與 MSE 用的殘差相同，含 T）
  Profile 的 90% 區間：χ²(p) ≤ χ²_min + 2.706 · s²，s² = χ²_min /(N − M)
  （用約化 χ² 把 σ 的整體尺度校正掉，等同 scipy curve_fit 的 absolute_sigma=False；推論）
"""
from __future__ import annotations

import copy

import numpy as np
from scipy.optimize import lsq_linear

from .fitter import Fitter
from .io import EllipsometryData, TransmissionData
from .oscillators import kk_eps1_uniform
from .units import HC_eVnm

HC = HC_eVnm
DCHI2_90 = 2.706  # χ²(1 自由度) 的 90% 分位數


# ---------------------------------------------------------------------------
# 1. Profile likelihood
# ---------------------------------------------------------------------------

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
    p = f.params[param]
    center = float(base_params.get(param, p.value))
    auto_grid = values is None
    if values is None:
        half = 4.0 * abs(fom) if fom else max(0.05 * abs(center), 1e-3)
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
    out.update(param=param, center=center, fom90=fom)
    return out


def _profile_scan(f, param, values, base_params, max_iter, progress):
    rows = []
    for i, v in enumerate(values):
        if progress:
            progress(f'Profile {param}：{i + 1}/{len(values)}')
        rows += f.uniqueness_fit(param, [v], max_iter=max_iter, base_params=base_params,
                                 compute_stats=False)
    chi2, npts = [], 0
    for r in rows:
        c, npts = _chi2(f, r['params'])
        chi2.append(c)
    chi2 = np.array(chi2, dtype=float)
    m_full = len(f._vary_names(f.params))
    if not np.any(np.isfinite(chi2)):
        return {'values': values.tolist(), 'chi2': chi2.tolist(),
                'mse': [r['mse'] for r in rows], 'best': float(values[0]) if len(values) else float('nan'),
                'threshold': float('nan'), 'ci90': [None, None], 'n_points': npts, 'bounded': False}
    i0 = int(np.nanargmin(chi2))
    s2 = chi2[i0] / max(npts - m_full, 1)
    thr = chi2[i0] + DCHI2_90 * s2
    lo = _crossing(values, chi2, thr, i0, -1)
    hi = _crossing(values, chi2, thr, i0, +1)
    # 交點就在最小值旁邊一格內時，線性內插太粗：改用三點拋物線
    if 0 < i0 < len(values) - 1:
        x3, y3 = values[i0 - 1:i0 + 2], chi2[i0 - 1:i0 + 2]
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
    return {'values': values.tolist(), 'chi2': chi2.tolist(),
            'mse': [r['mse'] for r in rows], 'best': float(values[i0]),
            'threshold': float(thr), 'ci90': [lo, hi], 'n_points': npts,
            'bounded': lo is not None and hi is not None}


# ---------------------------------------------------------------------------
# 2. 逐點 n,k + Kramers–Kronig 一致性
# ---------------------------------------------------------------------------

def kk_consistency(wavelength, n, k, uv_positions=None) -> dict:
    """檢查逐點 ε = (n + ik)² 是否滿足 KK

    量測範圍外的吸收用三個線性項吸收掉：ε1 = ε∞ + KK[ε2 在範圍內] + A/(E_uv² − E²) − B/E²
    （UV pole 位置在幾個候選中挑最好的，IR pole 在 E = 0）。殘差大或集中在某段，
    表示逐點解不物理（多半是厚度錯、或有多重解跳支），或模型漏了吸收。
    """
    wl = np.asarray(wavelength, dtype=float)
    ok = np.isfinite(wl) & (wl > 0) & np.isfinite(n) & np.isfinite(k)
    E = HC / wl[ok]
    order = np.argsort(E)
    E = E[order]
    if E.size < 5:
        raise ValueError('有效的逐點資料太少（< 5 點）')
    eps = (np.asarray(n, dtype=float)[ok][order] + 1j * np.asarray(k, dtype=float)[ok][order]) ** 2
    e1, e2 = eps.real, eps.imag
    emax = float(E[-1])
    h = emax / 4000.0
    Eg = np.arange(4001) * h
    e2g = np.interp(Eg, E, e2, left=0.0, right=0.0)   # 範圍外設 0，交給 pole 項
    kk = np.interp(E, Eg, kk_eps1_uniform(e2g, h))
    best = None
    emin = float(E[0])
    # 量測範圍兩端把 ε2 截斷成 0，KK 會在端點附近多出對數項；把「端點階梯」的 KK
    # （∝ ln|(Eₑ−E)/(Eₑ+E)|）也當成可調的基底吸收掉
    with np.errstate(divide='ignore'):
        step_hi = np.log(np.abs((emax + h - E) / (emax + h + E)))
        step_lo = np.log(np.abs((E - emin + h) / (E + emin - h)))
    for Euv in (uv_positions or [emax + d for d in (0.5, 1.5, 3.0, 6.0)]):
        den = Euv ** 2 - E ** 2
        if np.any(np.abs(den) < 1e-12):
            continue
        A = np.column_stack([np.ones_like(E), 1.0 / den, -1.0 / E ** 2, step_hi, step_lo])
        # 被動介質要求 UV pole (coef[1] >= 0) 與 IR pole (coef[2] >= 0)；
        # ε∞ 與端點階梯修正仍可為負值，不能全部鎖非負
        lb = np.array([-np.inf, 0.0, 0.0, -np.inf, -np.inf])
        ub = np.full(5, np.inf)
        coef = lsq_linear(A, e1 - kk, bounds=(lb, ub)).x
        fit = kk + A @ coef
        rms = float(np.sqrt(np.mean((fit - e1) ** 2)))
        if best is None or rms < best[0]:
            best = (rms, Euv, coef, fit)
    if best is None:
        raise ValueError('所有候選 UV pole 位置都落在量測能量點上，無法進行 KK 擬合')
    rms, Euv, coef, fit = best
    scale = float(max(np.ptp(e1), np.max(np.abs(e2)), 1e-6))
    rel = rms / scale
    dev = fit - e1
    return {'E': E.tolist(), 'wavelength': (HC / E).tolist(), 'e1': e1.tolist(), 'e2': e2.tolist(),
            'e1_kk': fit.tolist(), 'rms': rms, 'rel_rms': rel, 'uv_pole': Euv,
            'eps_inf': float(coef[0]), 'uv_amp': float(coef[1]), 'ir_amp': float(coef[2]),
            'worst_wavelength': float(HC / E[int(np.argmax(np.abs(dev)))]),
            'consistent': bool(rel < 0.05)}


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
        p[name].set(value=float(dval), vary=False)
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
        cand = [int(i) for i in np.argsort(mse, kind='stable')[:refine]]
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
    for rank, i in enumerate(cand):
        try:
            refined[i] = _refine(i, rank)
        except Exception:
            pass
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
            'best_mse': best.get('refined_mse', best['mse']), 'best_params': best['params']}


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
