"""
Auto fit 模式 B：照 WVASE 的標準流程逐步建立一層未知膜的模型

    1. 定厚度：介電膜用 Cauchy 擬合長波長（透明）區；金屬膜用 Drude + UV Lorentz 擬合全波段。
       厚度從一串起點（grid）各做短擬合，避開干涉造成的局部極小。
    2. 逐點求 n, k（point-by-point）：厚度固定，每個波長各自解 n、k，由長波往短波，
       上一個波長的解當下一個的起點。
    3. 由逐點 ε 自動放 GenOsc 振盪器：ε2 的峰放 Lorentz，金屬加 Drude，範圍外的 UV 吸收放一個
       高能 Lorentz；先在 ε 空間把振盪器擬合到逐點結果，得到好的初值。
    4. 用全部資料擬合：先固定厚度只擬振盪器，再全部放開。
    5. 依殘差加振盪器：模型 ε2 與逐點 ε2 差最多的地方加一個 Gaussian，重擬；只有 MSE 降超過
       10% 且參數相關性不超過 0.98 才保留（避免過擬合）。

回傳數個候選模型（各自的 MSE、參數數、最大相關性），讓使用者挑。
"""
from __future__ import annotations

import copy
from typing import Callable, Optional

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks, peak_widths

from .dispersion import create_dispersion
from .fitter import Fitter
from .io import EllipsometryData, TransmissionData

HC = 1239.84193


# ---------------------------------------------------------------------------
# 簡單的振盪器表示法 ↔ ellipsofit config
# ---------------------------------------------------------------------------

OSC_KEYS = {'lorentz': ('amp', 'en', 'br'), 'gaussian': ('amp', 'en', 'br'), 'drude': ('amp', 'br')}
OSC_BOUNDS = {'amp': (0.0, 1e4), 'en': (0.05, 30.0), 'br': (0.01, 20.0)}


def genosc_spec(e1, oscs, fit=True, fit_e1=True):
    """rep → gen_osc material spec（含 fit 路徑與邊界）"""
    oscillators = [dict(o) for o in oscs]
    spec = {'model': 'gen_osc', 'layer': {'e1_offset': float(e1), 'egap': 0.0, 'poles': {}},
            'oscillators': oscillators,
            'params': {'e1_offset': float(e1),
                       'oscillators': [{k: o[k] for k in OSC_KEYS[o['type']]} for o in oscs]}}
    if fit:
        f, b = [], {}
        if fit_e1:
            f.append('e1_offset'); b['e1_offset'] = [-20.0, 50.0]
        for j, o in enumerate(oscs):
            for k in OSC_KEYS[o['type']]:
                p = f'oscillators[{j}].{k}'
                f.append(p); b[p] = list(OSC_BOUNDS[k])
        spec['fit'], spec['bounds'] = f, b
    return spec


def _eps_of(e1, oscs, E):
    m = create_dispersion(genosc_spec(e1, oscs, fit=False))
    return m.n_complex(HC / E) ** 2


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------

def _with_film(cfg, idx, material, thickness, fit_thk, thk_bounds=(0.5, 5000.0)):
    c = copy.deepcopy(cfg)
    c['layers'][idx] = {'name': c['layers'][idx].get('name', 'film'), 'material': material,
                        'thickness': float(thickness), 'coherent': True,
                        'fit_thickness': bool(fit_thk), 'thickness_bounds': list(thk_bounds)}
    return c


def _fit(cfg, data, T, max_iter=40):
    c = copy.deepcopy(cfg)
    c.setdefault('fit', {})
    c['fit'].update({'engine': 'wvase', 'max_iter': max_iter, 'target': 'both'})
    c['fit'].pop('global', None)
    # Auto fit 的篩選擬合只給 10–60 次迭代，λ0 = 1e-3（接近 Gauss-Newton）才收斂得到；
    # 上下界仍用 fraction-to-boundary，不會像舊版一步把厚度撞到 0。
    conv = dict(c['fit'].get('convergence') or {})
    conv.setdefault('initial_lambda', 1e-3)
    c['fit']['convergence'] = conv
    f = Fitter(c, data, T)
    return f.fit(verbose=False)


def _crop(data, T, lo, hi):
    d = data.crop_wavelength(lo, hi)
    t = T.crop_wavelength(lo, hi) if T is not None else None
    return d, t


def _max_corr(r):
    c = r.correlation
    if c is None or len(c) < 2:
        return 0.0
    c = np.abs(np.array(c, dtype=float))
    np.fill_diagonal(c, 0.0)
    return float(np.nanmax(c))


def _read_back(r, idx, e1, oscs):
    """FitResult 參數寫回 rep"""
    p = r.params
    thk = p.get(f'L{idx}__thickness')
    e1 = p.get(f'L{idx}__e1_offset', e1)
    oscs = [dict(o) for o in oscs]
    for j, o in enumerate(oscs):
        for k in OSC_KEYS[o['type']]:
            v = p.get(f'L{idx}__oscillators_{j}__{k}')
            if v is not None:
                o[k] = float(v)
    return thk, float(e1), oscs


# ---------------------------------------------------------------------------
# 1. 厚度
# ---------------------------------------------------------------------------

def _thickness_dielectric(cfg, idx, data, T, say):
    wl = data.wavelength
    # 透明區：長波長那一半（至少 600 nm 起），避開吸收尾巴
    lo = max(float(wl.min()), min(max(600.0, 0.5 * float(wl.max())), float(np.percentile(wl, 50))))
    # 只用 Ψ/Δ：T 對很小的吸收尾巴極敏感（σ_T 常只有 0.001），Cauchy（k=0）硬擬 T 會把厚度拉歪
    d, t = _crop(data, None, lo, float(wl.max()))
    mat = {'model': 'cauchy', 'params': {'A': 1.6, 'B': 0.01, 'C': 0.0}, 'fit': ['A', 'B'],
           'bounds': {'A': [1.0, 4.5], 'B': [-0.05, 0.5]}}
    results = []
    grid = [5, 10, 20, 40, 70, 100, 150, 220, 320, 450, 650, 900]
    for k, th in enumerate(grid):
        say(f'定厚度（介電，{lo:.0f} nm 以上透明區）：起點 {th} nm（{k+1}/{len(grid)}）')
        try:
            results.append(_fit(_with_film(cfg, idx, mat, th, True), d, t, max_iter=15))
        except Exception:
            continue
    if not results:
        return None
    # 薄膜在透明區 n 與厚度高度相關，MSE 最低的不一定是真的厚度：
    # 留下最多 3 個彼此差 10% 以上的厚度，後面各自走完逐點與振盪器擬合再比
    results.sort(key=lambda r: r.mse)
    alts = []
    for r in results:
        thk = float(r.params[f'L{idx}__thickness'])
        if all(abs(thk - a['thk']) > 0.1 * a['thk'] for a in alts):
            A, B = r.params[f'L{idx}__A'], r.params[f'L{idx}__B']
            alts.append({'thk': thk, 'mse': float(r.mse), 'range': [lo, float(wl.max())],
                         'nk': lambda w, A=A, B=B: (A + B / (w / 1000) ** 2, 0.0)})
        if len(alts) == 3:
            break
    return dict(alts[0], alts=alts)


def _thickness_metal(cfg, idx, data, T, say):
    oscs = [{'type': 'drude', 'amp': 60.0, 'br': 1.0},
            {'type': 'lorentz', 'amp': 3.0, 'en': 6.0, 'br': 3.0}]
    best = None
    grid = [3, 6, 10, 15, 20, 30, 45, 70, 100]
    for k, th in enumerate(grid):
        say(f'定厚度（金屬，Drude + UV Lorentz）：起點 {th} nm（{k+1}/{len(grid)}）')
        try:
            r = _fit(_with_film(cfg, idx, genosc_spec(3.0, oscs), th, True), data, T, max_iter=15)
        except Exception:
            continue
        if best is None or r.mse < best[0].mse:
            best = (r, th)
    if best is None:
        return None
    r = best[0]
    thk, e1, o2 = _read_back(r, idx, 3.0, oscs)
    return {'thk': float(thk), 'mse': float(r.mse), 'range': [float(data.wavelength.min()),
                                                              float(data.wavelength.max())],
            'nk': lambda w, e1=e1, o2=o2: _nk_from_rep(e1, o2, w), 'e1': e1, 'oscs': o2}


def _nk_from_rep(e1, oscs, w):
    nc = np.sqrt(_eps_of(e1, oscs, np.atleast_1d(HC / np.asarray(w, dtype=float))))
    return float(np.real(nc)[0]), float(abs(np.imag(nc)[0]))


# ---------------------------------------------------------------------------
# 2. 逐點 n, k
# ---------------------------------------------------------------------------

def point_by_point(cfg, idx, data, T, thk, nk0, say=None):
    wl = data.wavelength
    order = np.argsort(wl)[::-1]
    n_out, k_out, ok = np.full(wl.size, np.nan), np.full(wl.size, np.nan), np.zeros(wl.size, bool)
    n, k = nk0(wl[order[0]])
    for c, i in enumerate(order):
        w = float(wl[i])
        if say and c % 20 == 0:
            say(f'逐點求 n,k：{c+1}/{wl.size}（{w:.0f} nm）')
        # 只用 Ψ/Δ：厚度還不準時，σ 很小的 T 會把逐點 n,k 拉到錯的解；T 留到後面全資料擬合再用
        d1, t1 = _crop(data, None, w - 1e-6, w + 1e-6)
        mat = {'model': 'constant', 'params': {'n': max(n, 0.05), 'k': max(k, 0.0)},
               'fit': ['n', 'k'], 'bounds': {'n': [0.02, 12.0], 'k': [0.0, 12.0]}}
        try:
            r = _fit(_with_film(cfg, idx, mat, thk, False), d1, t1, max_iter=25)
            n, k = r.params[f'L{idx}__n'], r.params[f'L{idx}__k']
            n_out[i], k_out[i], ok[i] = n, k, True
        except Exception:
            pass
    return n_out, k_out, ok


# ---------------------------------------------------------------------------
# 3. 自動放振盪器並擬合到逐點 ε
# ---------------------------------------------------------------------------

def place_oscillators(E, eps, metal):
    e2 = np.imag(eps)
    s = np.argsort(E)
    E, eps, e2 = E[s], eps[s], e2[s]
    oscs = []
    if metal:
        oscs.append({'type': 'drude', 'amp': 60.0, 'br': 1.0})
    span = max(float(np.nanmax(e2) - np.nanmin(e2)), 1e-3)
    if np.nanmax(e2) > 0.05:
        pk, _ = find_peaks(e2, prominence=0.08 * span)
        if pk.size:
            w = peak_widths(e2, pk, rel_height=0.5)[0] * float(np.mean(np.diff(E)))
            for p, ww in sorted(zip(pk, w), key=lambda x: -e2[x[0]])[:3]:
                oscs.append({'type': 'lorentz', 'amp': float(max(e2[p], 0.05)),
                             'en': float(E[p]), 'br': float(np.clip(ww, 0.1, 5.0))})
    # 高能端還在上升 → 範圍外的 UV 吸收
    emax = float(E[-1])
    uv_amp = float(max(e2[-1], 0.5)) if e2[-1] > 0.6 * np.nanmax(e2) or not oscs else 1.0
    oscs.append({'type': 'lorentz', 'amp': uv_amp, 'en': emax + 2.0, 'br': 3.0})
    return oscs


def fit_to_eps(E, eps, e1, oscs):
    """在 ε 空間最小平方擬合振盪器（給全資料擬合好的初值）"""
    keys = [(j, k) for j, o in enumerate(oscs) for k in OSC_KEYS[o['type']]]
    x0 = [e1] + [oscs[j][k] for j, k in keys]
    lo = [-20.0] + [OSC_BOUNDS[k][0] for _, k in keys]
    hi = [50.0] + [OSC_BOUNDS[k][1] for _, k in keys]
    x0 = np.clip(x0, np.array(lo) + 1e-9, np.array(hi) - 1e-9)
    scale = np.maximum(np.abs(eps), 1.0)

    def unpack(x):
        o2 = [dict(o) for o in oscs]
        for (j, k), v in zip(keys, x[1:]):
            o2[j][k] = float(v)
        return float(x[0]), o2

    def res(x):
        e, o2 = unpack(x)
        m = _eps_of(e, o2, E)
        r = (m - eps) / scale
        return np.concatenate([r.real, r.imag])

    try:
        sol = least_squares(res, x0, bounds=(lo, hi), max_nfev=400)
        return unpack(sol.x)
    except Exception:
        return e1, oscs


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def _full_fit(cfg, idx, data, T, thk, e1, oscs, say, label):
    say(f'{label}：固定厚度擬合振盪器')
    r1 = _fit(_with_film(cfg, idx, genosc_spec(e1, oscs), thk, False), data, T, max_iter=40)
    t1, e1, oscs = _read_back(r1, idx, e1, oscs)
    say(f'{label}：全部參數一起擬合')
    r2 = _fit(_with_film(cfg, idx, genosc_spec(e1, oscs), thk, True), data, T, max_iter=60)
    thk2, e1, oscs = _read_back(r2, idx, e1, oscs)
    return r2, (thk2 if thk2 is not None else thk), e1, oscs


def _candidate(label, r, thk, e1, oscs):
    return {'label': label, 'mse': float(r.mse), 'n_param': int(r.n_param),
            'max_corr': _max_corr(r), 'thickness': float(thk), 'e1_offset': e1,
            'oscillators': oscs, 'fom90': r.params_fom90 or {}}


def drude_lorentz_start(n_lorentz: int = 2, Emin: float = 0.6, Emax: float = 4.1):
    """預設結構：Drude + n 個 Lorentz，中心能量平均分布在量測範圍到 UV 外"""
    oscs = [{'type': 'drude', 'amp': 30.0, 'br': 0.5}]
    ens = np.linspace(Emin + 0.4 * (Emax - Emin), Emax + 2.5, n_lorentz) if n_lorentz > 1 \
        else np.array([Emax + 2.0])
    for en in ens:
        oscs.append({'type': 'lorentz', 'amp': 3.0, 'en': float(en), 'br': float(max(1.0, 0.3 * en))})
    return oscs


def staged_drude_lorentz(cfg, data, T, film_index=1, n_lorentz=2, progress=None, max_extra=1):
    """預設流程：固定 Drude + n 個 Lorentz 的結構

    1. 厚度 grid：每個厚度起點用 Drude + n Lorentz 全部參數短擬合
    2. 取 MSE 最好的兩個起點完整擬合（先固定厚度，再全放）
    3. 用逐點 n,k 的 ε 重新校正振盪器初值，再完整擬合一次（避免卡在局部極小）
    4. 另外試多一個 Lorentz（n+1），只當參考候選，不改預設結構
    """
    say = progress or (lambda s: None)
    idx = film_index
    E = HC / data.wavelength
    e1_0, base = 2.0, drude_lorentz_start(n_lorentz, float(E.min()), float(E.max()))
    tag = f'Drude + {n_lorentz} Lorentz'
    trials = []
    grid = [3, 6, 10, 15, 20, 30, 45, 70, 100, 150, 220, 320, 450]
    for k, th in enumerate(grid):
        say(f'{tag}：厚度起點 {th} nm（{k+1}/{len(grid)}）')
        try:
            r = _fit(_with_film(cfg, idx, genosc_spec(e1_0, base), th, True), data, T, max_iter=12)
            trials.append((r.mse, r))
        except Exception:
            continue
    if not trials:
        return {'candidates': [], 'pbp': {}}
    trials.sort(key=lambda x: x[0])
    cands, best = [], None
    for rank, (_, r0) in enumerate(trials[:2]):
        thk, e1, oscs = _read_back(r0, idx, e1_0, base)
        try:
            r, thk, e1, oscs = _full_fit(cfg, idx, data, T, thk, e1, oscs, say, f'{tag}（起點 {rank+1}）')
        except Exception:
            continue
        c = _candidate(f'{tag}（厚度起點 {r0.params[f"L{idx}__thickness"]:.0f} nm 附近）', r, thk, e1, oscs)
        cands.append(c)
        if best is None or r.mse < best[0].mse:
            best = (r, thk, e1, oscs)
    if best is None:
        return {'candidates': [], 'pbp': {}}
    r, thk, e1, oscs = best
    # 3. 逐點 ε 校正
    n, k, ok = point_by_point(cfg, idx, data, T, thk, lambda w: _nk_from_rep(e1, oscs, w),
                              lambda s: say(f'{tag}：{s}'))
    pbp = {}
    if ok.sum() >= 5:
        eps = (n[ok] + 1j * k[ok]) ** 2
        pbp['drude_lorentz'] = {'wavelength': data.wavelength[ok], 'n': n[ok], 'k': k[ok], 'thickness': thk}
        say(f'{tag}：用逐點 ε 校正振盪器初值')
        e1b, ob = fit_to_eps(E[ok], eps, e1, oscs)
        try:
            rb, thkb, e1b, ob = _full_fit(cfg, idx, data, T, thk, e1b, ob, say, f'{tag}（逐點校正）')
            cands.append(_candidate(f'{tag}（逐點 ε 校正後）', rb, thkb, e1b, ob))
            if rb.mse < r.mse:
                r, thk, e1, oscs = rb, thkb, e1b, ob
        except Exception:
            pass
        # 4. 多一個 Lorentz 當參考
        for extra in range(max_extra):
            m2 = np.imag(_eps_of(e1, oscs, E[ok]))
            diff = np.convolve(np.imag(eps) - m2, np.ones(5) / 5, mode='same')
            j = int(np.argmax(np.abs(diff)))
            trial = oscs + [{'type': 'lorentz', 'amp': float(max(abs(diff[j]), 0.1)),
                             'en': float(E[ok][j]), 'br': 0.8}]
            say(f'{tag}：試加第 {n_lorentz + 1} 個 Lorentz（{E[ok][j]:.2f} eV）')
            try:
                r3, thk3, e13, o3 = _full_fit(cfg, idx, data, T, thk, e1, trial, say, f'{tag}+1')
            except Exception:
                break
            c3 = _candidate(f'Drude + {n_lorentz + 1} Lorentz（參考：多一個振盪器）', r3, thk3, e13, o3)
            c3['extra'] = True
            if not (r3.mse < 0.9 * r.mse and c3['max_corr'] < 0.98):
                c3['rejected'] = True
            cands.append(c3)
    # 預設結構的最好結果排第一；多振盪器的參考版若明顯更好也只排在後面，由使用者決定
    cands.sort(key=lambda c: (c.get('extra', False), c.get('rejected', False), c['mse']))
    return {'candidates': cands, 'pbp': pbp}


def staged_autofit(cfg: dict, data: EllipsometryData, T: Optional[TransmissionData] = None,
                   film_index: int = 1, kind: str = 'drude_lorentz',
                   progress: Optional[Callable[[str], None]] = None, max_extra: int = 2,
                   n_lorentz: int = 2) -> dict:
    say = progress or (lambda s: None)
    if kind == 'drude_lorentz':
        return staged_drude_lorentz(cfg, data, T, film_index, n_lorentz, progress)
    branches = ['dielectric', 'metal'] if kind == 'auto' else [kind]
    cands, pbp = [], {}
    wl = data.wavelength
    E = HC / wl
    for br in branches:
        name = '介電' if br == 'dielectric' else '金屬'
        st = (_thickness_dielectric if br == 'dielectric' else _thickness_metal)(cfg, film_index, data, T, say)
        if st is None:
            continue
        best = None
        for a, st1 in enumerate(st.get('alts') or [st]):
            thk = st1['thk']
            tag = f'{name}（厚度起點 {thk:.0f} nm）' if len(st.get('alts') or []) > 1 else name
            n, k, ok = point_by_point(cfg, film_index, data, T, thk, st1['nk'],
                                      lambda s, tag=tag: say(f'{tag}：{s}'))
            if ok.sum() < 5:
                continue
            eps1 = (n[ok] + 1j * k[ok]) ** 2
            oscs = place_oscillators(E[ok], eps1, metal=(br == 'metal'))
            say(f'{tag}：自動放了 {len(oscs)} 個振盪器，先對逐點 ε 擬合')
            e1, oscs = fit_to_eps(E[ok], eps1, 1.0 if br == 'dielectric' else 3.0, oscs)
            try:
                r, thk2, e1, oscs = _full_fit(cfg, film_index, data, T, thk, e1, oscs, say, tag)
            except Exception as ex:
                say(f'{tag}：擬合失敗 {ex}')
                continue
            if best is None or r.mse < best[0].mse:
                best = (r, thk2, e1, oscs, ok, eps1, n, k, thk)
        if best is None:
            continue
        r, thk2, e1, oscs, ok, eps, n, k, thk = best
        pbp[br] = {'wavelength': wl[ok], 'n': n[ok], 'k': k[ok], 'thickness': thk}
        cands.append(_candidate(f'{name}：{len(oscs)} 個振盪器', r, thk2, e1, oscs))
        # 5. 依殘差加振盪器
        for extra in range(max_extra):
            m2 = np.imag(_eps_of(e1, oscs, E[ok]))
            diff = np.convolve(np.imag(eps) - m2, np.ones(5) / 5, mode='same')
            j = int(np.argmax(np.abs(diff)))
            if abs(diff[j]) < 0.05 * max(np.nanmax(np.imag(eps)), 0.1):
                break
            trial = oscs + [{'type': 'gaussian', 'amp': float(max(abs(diff[j]), 0.05)),
                             'en': float(E[ok][j]), 'br': 0.8}]
            say(f'{name}：在 {E[ok][j]:.2f} eV 試加一個 Gaussian')
            try:
                r3, thk3, e13, o3 = _full_fit(cfg, film_index, data, T, thk2, e1, trial, say,
                                              f'{name}+{extra+1}')
            except Exception:
                break
            c3 = _candidate(f'{name}：{len(o3)} 個振盪器（加 Gaussian @ {E[ok][j]:.2f} eV）',
                            r3, thk3, e13, o3)
            if r3.mse < 0.9 * r.mse and c3['max_corr'] < 0.98:
                cands.append(c3)
                r, thk2, e1, oscs = r3, thk3, e13, o3
            else:
                c3['rejected'] = True
                cands.append(c3)
                break
    cands.sort(key=lambda c: (c.get('rejected', False), c['mse']))
    return {'candidates': cands, 'pbp': pbp}


# ===========================================================================
# Quick auto fit：使用者只給基板、材料類別、大約厚度，程式自動擬合
# ===========================================================================
#
#   1. 基板：反射量測預設不透明（不算背面反射）；有穿透數據才保留非相干背面。
#   2. 定厚度：在厚度猜測值 ÷2～×2 取幾個起點（不知道厚度就 1 nm～2 µm），
#      用該類材料的固定少參數模型各做短擬合。
#   3. 完整擬合：最好的起點先固定厚度擬色散，再全部放開。
#   4. 變體比較：e1 offset 放開／固定為 1、厚度放開／固定在猜測值、加或不加 UV pole，
#      以 AIC 排序。
#   5. 燈號：ε2 < 0、參數撞邊界、參數相關、厚度偏離猜測、多重解 → 綠／黃／紅。
#
# 跳過：數據前處理、逐點 n,k、結構精修（粗糙層等）。需要的話用 staged_autofit。

QUICK_KEYS = {**OSC_KEYS, 'tauc_lorentz': ('amp', 'en', 'br', 'Eg')}
QUICK_BOUNDS = {**OSC_BOUNDS, 'Eg': (0.1, 10.0)}
POLE_MAG_BOUNDS = (0.0, 500.0)
MATERIAL_CLASSES = ('metal', 'semiconductor', 'insulator')
_CLASS_NAME = {'metal': '金屬', 'semiconductor': '半導體', 'insulator': '絕緣體'}
OSC_NAME = {'drude': 'Drude', 'lorentz': 'Lorentz', 'tauc_lorentz': 'Tauc-Lorentz', 'gaussian': 'Gaussian'}


def quick_spec(rep: dict, fit: bool = True) -> dict:
    """rep = {'e1', 'oscs', 'pole' (None 或 {'position','magnitude'}), 'fit_e1'} → gen_osc spec

    pole 位置一律固定，只擬合強度（位置、強度與 e1 offset 在量測範圍內高度相關）。
    """
    oscs = [dict(o) for o in rep['oscs']]
    poles = {'uv': dict(rep['pole'])} if rep.get('pole') else {}
    params = {'e1_offset': float(rep['e1']),
              'oscillators': [{k: o[k] for k in QUICK_KEYS[o['type']]} for o in oscs],
              'poles': {k: dict(v) for k, v in poles.items()}}
    spec = {'model': 'gen_osc', 'layer': {'e1_offset': float(rep['e1']), 'egap': 0.0, 'poles': poles},
            'oscillators': oscs, 'params': params}
    if fit:
        f, b = [], {}
        if rep.get('fit_e1', True):
            f.append('e1_offset'); b['e1_offset'] = [-20.0, 50.0]
        if poles:
            f.append('poles.uv.magnitude'); b['poles.uv.magnitude'] = list(POLE_MAG_BOUNDS)
        for j, o in enumerate(oscs):
            for k in QUICK_KEYS[o['type']]:
                p = f'oscillators[{j}].{k}'
                f.append(p); b[p] = list(QUICK_BOUNDS[k])
        spec['fit'], spec['bounds'] = f, b
    return spec


def quick_start_model(material: str, Emin: float, Emax: float, egap: Optional[float] = None) -> dict:
    """各類材料的固定少參數起始模型

    金屬：e1 offset + Drude + 2 Lorentz（帶間吸收在量測範圍內，不加 pole）
    半導體：e1 offset + UV pole（只擬強度）+ 1 個 Tauc-Lorentz
    絕緣體：e1 offset + UV pole（只擬強度）
    """
    pole = {'position': float(Emax + 3.0), 'magnitude': 1.0}
    if material == 'metal':
        return {'e1': 2.0, 'oscs': drude_lorentz_start(2, Emin, Emax), 'pole': None}
    if material == 'semiconductor':
        eg = float(egap) if egap else float(Emin + 0.4 * (Emax - Emin))
        tl = {'type': 'tauc_lorentz', 'amp': 50.0, 'en': float(max(eg + 1.5, Emax - 0.5)),
              'br': 2.0, 'Eg': eg}
        return {'e1': 1.5, 'oscs': [tl], 'pole': pole}
    if material == 'insulator':
        return {'e1': 1.5, 'oscs': [], 'pole': pole}
    raise ValueError(f'未知材料類別: {material}（可用 {MATERIAL_CLASSES}）')


def _quick_read_back(r, idx, rep):
    p = r.params
    out = {**rep, 'oscs': [dict(o) for o in rep['oscs']],
           'pole': dict(rep['pole']) if rep.get('pole') else None}
    out['e1'] = float(p.get(f'L{idx}__e1_offset', rep['e1']))
    if out['pole'] is not None:
        out['pole']['magnitude'] = float(p.get(f'L{idx}__poles__uv__magnitude', out['pole']['magnitude']))
    for j, o in enumerate(out['oscs']):
        for k in QUICK_KEYS[o['type']]:
            v = p.get(f'L{idx}__oscillators_{j}__{k}')
            if v is not None:
                o[k] = float(v)
    thk = p.get(f'L{idx}__thickness')
    return (float(thk) if thk is not None else None), out


def _opaque_substrate(cfg: dict) -> dict:
    """最後一層（基板）改成半無限厚：反射量測不算背面反射"""
    c = copy.deepcopy(cfg)
    sub = dict(c['layers'][-1])
    sub['thickness'] = 'infinite'
    sub.pop('coherent', None)
    c['layers'][-1] = sub
    return c


def _max_corr_quick(r, idx) -> float:
    """最大參數相關，但不算 e1 offset 與 UV pole 強度這一對

    兩者在量測範圍內都只給 ε1 一個近乎常數的偏移，本來就高度相關；
    它們互相抵換不影響 n(λ) 與厚度，所以不拿來判斷燈號。"""
    c, names = r.correlation, r.corr_names
    if c is None or names is None or len(c) < 2:
        return _max_corr(r)
    c = np.abs(np.array(c, dtype=float))
    np.fill_diagonal(c, 0.0)
    pair = {f'L{idx}__e1_offset', f'L{idx}__poles__uv__magnitude'}
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if a in pair and b in pair:
                c[i, j] = 0.0
    return float(np.nanmax(c))


def _aic(r) -> float:
    n, k = max(int(r.n_data), 1), int(r.n_param)
    chi2 = float(r.chi_square) if np.isfinite(r.chi_square) and r.chi_square > 0 else \
        float(r.mse) ** 2 * max(n - k, 1)
    return float(n * np.log(max(chi2, 1e-300) / n) + 2 * k)


def _at_bounds(r, spec, idx, thk_bounds, rel=1e-5) -> list:
    hits = []
    for path, (lo, hi) in (spec.get('bounds') or {}).items():
        v = r.params.get(f'L{idx}__' + path.replace('[', '_').replace(']', '').replace('.', '__'))
        if v is None:
            continue
        span = max(abs(hi - lo), 1e-12)
        if abs(v - lo) < rel * span or abs(v - hi) < rel * span:
            hits.append(path)
    t = r.params.get(f'L{idx}__thickness')
    if t is not None and (t <= thk_bounds[0] * (1 + rel) or t >= thk_bounds[1] * (1 - rel)):
        hits.append('thickness')
    return hits


def _judge(c: dict, thickness_guess: Optional[float], rival: Optional[dict]) -> tuple:
    """燈號：回傳 ('green'|'yellow'|'red', [原因])"""
    red, yellow = [], []
    if c['min_e2'] < -1e-3:
        red.append(f'ε2 出現負值（最小 {c["min_e2"]:.3g}），不符物理')
    if c['at_bounds']:
        red.append('參數停在邊界：' + '、'.join(c['at_bounds']))
    mc = c['max_corr']
    if mc > 0.995:
        red.append(f'參數相關 {mc:.3f}，這組數據分不開它們')
    elif mc > 0.98:
        yellow.append(f'參數相關偏高（{mc:.3f}）')
    if thickness_guess and c['thickness'] is not None:
        ratio = c['thickness'] / thickness_guess
        if ratio > 3 or ratio < 1 / 3:
            yellow.append(f'厚度 {c["thickness"]:.1f} nm 和猜測的 {thickness_guess:g} nm 差超過 3 倍')
    if rival is not None:
        yellow.append(f'另一個厚度起點（{rival["thickness"]:.1f} nm）MSE 只差 {rival["gap"]*100:.0f}%，'
                      '可能有多重解')
    if red:
        return 'red', red + yellow
    if yellow:
        return 'yellow', yellow
    return 'green', ['檢查全部通過']


def _advice(material: str, thin: bool, has_T: bool) -> str:
    tips = []
    if not has_T and material != 'metal':
        tips.append('加量穿透率')
    if material == 'metal' and not has_T:
        tips.append('加量穿透率（透明基板時最有效）')
    if thin:
        tips.append('提供 XRR 或輪廓儀厚度，或用材料庫 ε 固定光學常數')
    tips.append('同一材料不同厚度的第二片樣品做多樣品擬合')
    tips.append('改跑徹底模式（staged_autofit）')
    return '建議：' + '；'.join(tips)


def quick_autofit(cfg: dict, data: EllipsometryData, T: Optional[TransmissionData] = None,
                  film_index: int = 1, material: str = 'metal',
                  thickness_guess: Optional[float] = None, egap: Optional[float] = None,
                  library_material: Optional[str] = None,
                  substrate_opaque: Optional[bool] = None, variants: bool = True,
                  progress: Optional[Callable[[str], None]] = None) -> dict:
    """Quick auto fit（見本節開頭說明）

    Parameters
    ----------
    material : 'metal' | 'semiconductor' | 'insulator'
    thickness_guess : 大約厚度（nm），None = 不知道
    egap : 半導體大約帶隙（eV），可省略
    library_material : 材料庫名稱（如 'Au_JC'）。厚度猜測 < 10 nm 時固定這個 ε、只擬厚度
    substrate_opaque : None = 有穿透數據就保留背面反射，否則不透明
    variants : 是否比較 e1 offset／厚度／pole 的放開與固定

    Returns
    -------
    {'candidates': [...]（依 AIC 排序，第一個是建議）, 'starts': [...], 'material': ..., 'elapsed': 秒}
    """
    import time
    t0 = time.time()
    say = progress or (lambda s: None)
    if material not in MATERIAL_CLASSES:
        raise ValueError(f'未知材料類別: {material}（可用 {MATERIAL_CLASSES}）')
    idx = film_index
    name = _CLASS_NAME[material]
    if substrate_opaque is None:
        substrate_opaque = T is None
    base_cfg = _opaque_substrate(cfg) if substrate_opaque else copy.deepcopy(cfg)
    E = HC / data.wavelength
    Egrid = np.linspace(float(E.min()), float(E.max()), 200)
    thin = bool(thickness_guess) and thickness_guess < 10.0

    if thickness_guess:
        g = float(thickness_guess)
        starts = sorted(set(np.round(np.geomspace(g / 2, g * 2, 5), 2).tolist()) | {round(g, 2)})
        thk_bounds = (max(0.1, g / 10), g * 10)
    else:
        starts = np.round(np.geomspace(1.0, 2000.0, 10), 1).tolist()
        thk_bounds = (0.1, 5000.0)

    # ---- 超薄 + 材料庫：固定 ε，只擬厚度 ----
    if thin and library_material:
        trials = []
        for k, th in enumerate(starts):
            say(f'超薄膜：固定 {library_material} 的 ε，厚度起點 {th} nm（{k+1}/{len(starts)}）')
            try:
                r = _fit(_with_film(base_cfg, idx, library_material, th, True, thk_bounds), data, T, 30)
                trials.append(r)
            except Exception:
                continue
        if not trials:
            return {'candidates': [], 'starts': [], 'material': material, 'elapsed': time.time() - t0}
        r = min(trials, key=lambda x: x.mse)
        thk = float(r.params[f'L{idx}__thickness'])
        c = {'label': f'超薄：{library_material} 固定 ε，只擬厚度', 'mse': float(r.mse),
             'aic': _aic(r), 'n_param': int(r.n_param), 'max_corr': 0.0, 'thickness': thk,
             'material_spec': library_material, 'e1_offset': None, 'oscillators': [], 'pole': None,
             'min_e2': 0.0, 'at_bounds': _at_bounds(r, {}, idx, thk_bounds),
             'fom90': r.params_fom90 or {}, 'dAIC': 0.0}
        c['light'], c['reasons'] = _judge(c, thickness_guess, None)
        c['reasons'].append('光學常數來自材料庫，超薄膜的實際 ε 可能和塊材不同')
        c['advice'] = _advice(material, True, T is not None)
        return {'candidates': [c], 'starts': [(th, None) for th in starts], 'material': material,
                'elapsed': time.time() - t0}

    rep0 = quick_start_model(material, float(E.min()), float(E.max()), egap)

    # ---- 1. 定厚度 ----
    trials = []
    for k, th in enumerate(starts):
        say(f'{name}：厚度起點 {th} nm（{k+1}/{len(starts)}）')
        try:
            r = _fit(_with_film(base_cfg, idx, quick_spec(rep0), th, True, thk_bounds), data, T, 10)
            trials.append((float(r.mse), th, r))
        except Exception:
            continue
    if not trials:
        return {'candidates': [], 'starts': [], 'material': material, 'elapsed': time.time() - t0}
    trials.sort(key=lambda x: x[0])
    start_table = [(th, mse) for mse, th, _ in trials]

    # ---- 2. 完整擬合（最好的起點）----
    _, th0, r0 = trials[0]
    thk, rep = _quick_read_back(r0, idx, rep0)
    say(f'{name}：固定厚度擬合色散')
    r1 = _fit(_with_film(base_cfg, idx, quick_spec(rep), thk, False, thk_bounds), data, T, 30)
    _, rep = _quick_read_back(r1, idx, rep)
    say(f'{name}：全部參數一起擬合')
    rbest = _fit(_with_film(base_cfg, idx, quick_spec(rep), thk, True, thk_bounds), data, T, 60)
    thk_b, rep_b = _quick_read_back(rbest, idx, rep)

    # 振幅被壓到 0 的振盪器拿掉再擬一次（模型比數據需要的多，留著只會讓相關 = 1）
    for _ in range(len(rep_b['oscs'])):
        dead = [j for j, o in enumerate(rep_b['oscs'])
                if o['type'] != 'drude' and o.get('amp', 1.0) <= QUICK_BOUNDS['amp'][0] + 1e-5 * (QUICK_BOUNDS['amp'][1] - QUICK_BOUNDS['amp'][0])]
        if not dead or len(rep_b['oscs']) - len(dead) < 1:
            break
        rep_p = {**rep_b, 'oscs': [o for j, o in enumerate(rep_b['oscs']) if j not in dead]}
        say(f'{name}：{len(dead)} 個振盪器振幅為 0，拿掉後重擬')
        try:
            rp = _fit(_with_film(base_cfg, idx, quick_spec(rep_p), thk_b, True, thk_bounds), data, T, 60)
        except Exception:
            break
        if rp.mse > 1.05 * rbest.mse:
            break
        rbest = rp
        thk_b, rep_b = _quick_read_back(rp, idx, rep_p)

    # 第二好的起點若收斂到不同厚度且 MSE 接近 → 多重解警告
    rival = None
    for mse, th, r in trials[1:3]:
        t2 = r.params.get(f'L{idx}__thickness')
        if t2 is None or abs(t2 - thk_b) < 0.2 * max(thk_b, 1.0):
            continue
        try:
            t2r, rep2 = _quick_read_back(r, idx, rep0)
            r2 = _fit(_with_film(base_cfg, idx, quick_spec(rep2), t2r, True, thk_bounds), data, T, 40)
            t2f = r2.params.get(f'L{idx}__thickness', t2r)
            gap = (r2.mse - rbest.mse) / max(rbest.mse, 1e-12)
            if abs(t2f - thk_b) > 0.2 * max(thk_b, 1.0) and gap < 0.1:
                rival = {'thickness': float(t2f), 'gap': float(max(gap, 0.0))}
                break
        except Exception:
            continue

    def candidate(label, r, rep_c, thk_c, fit_thk, base=False):
        spec = quick_spec(rep_c, fit=True)
        t_out, rep_out = _quick_read_back(r, idx, rep_c)
        t_out = t_out if t_out is not None else thk_c
        eps = _eps_of_rep(rep_out, Egrid)
        c = {'label': label, 'mse': float(r.mse), 'aic': _aic(r), 'n_param': int(r.n_param),
             'max_corr': _max_corr_quick(r, idx), 'thickness': float(t_out), 'fit_thickness': fit_thk,
             'e1_offset': rep_out['e1'], 'fit_e1': rep_out.get('fit_e1', True),
             'oscillators': rep_out['oscs'], 'pole': rep_out['pole'],
             'material_spec': quick_spec(rep_out, fit=False),
             'min_e2': float(np.min(np.imag(eps))), 'fom90': r.params_fom90 or {},
             'at_bounds': _at_bounds(r, spec, idx, thk_bounds if fit_thk else (0, np.inf))}
        c['light'], c['reasons'] = _judge(c, thickness_guess, rival if base else None)
        return c

    n_osc = len(rep_b['oscs'])
    pole_txt = ' + UV pole' if rep_b.get('pole') else ''
    cands = [candidate(f'{name}：基本模型（{n_osc} 個振盪器{pole_txt}）',
                       rbest, rep_b, thk_b, True, base=True)]

    # ---- 3. 變體：e1 offset／厚度／pole 放開或固定 ----
    if variants:
        trials_v = []
        # 振幅掉到下限（0）的振盪器其實沒用到，例如選了金屬但膜沒有自由載子 → Drude 振幅變 0、Br 跑到上限，
        # 這組參數一定停在邊界（紅燈）。去掉這些振盪器再試一次
        hit = cands[0]['at_bounds']
        dead = [j for j, o in enumerate(cands[0]['oscillators'])
                if f'oscillators[{j}].amp' in hit and o.get('amp', 1.0) <= QUICK_BOUNDS['amp'][0] + 1e-5 * (QUICK_BOUNDS['amp'][1] - QUICK_BOUNDS['amp'][0])]   # 下限那一側（同 _at_bounds 的容差）
        if dead and len(dead) < len(rep_b['oscs']):
            names = '、'.join(sorted({OSC_NAME.get(rep_b['oscs'][j]['type'], rep_b['oscs'][j]['type']) for j in dead}))
            rb = _quick_read_back(rbest, idx, rep_b)[1]
            trials_v.append((f'去掉振幅為 0 的 {names}', {**rb, 'oscs': [o for j, o in enumerate(rb['oscs']) if j not in dead]},
                             thk_b, True))
        rep_e1 = {**rep_b, 'e1': 1.0, 'fit_e1': False}
        trials_v.append(('e1 offset 固定為 1', rep_e1, thk_b, True))
        if thickness_guess:
            trials_v.append((f'厚度固定在猜測值 {thickness_guess:g} nm', rep_b, float(thickness_guess), False))
        if rep_b.get('pole'):
            trials_v.append(('不加 UV pole', {**rep_b, 'pole': None}, thk_b, True))
        else:
            trials_v.append(('加 UV pole（位置固定、擬強度）',
                             {**rep_b, 'pole': {'position': float(E.max() + 3.0), 'magnitude': 0.5}},
                             thk_b, True))
        for label, rv, tv, fit_t in trials_v:
            say(f'{name}：變體「{label}」')
            try:
                rr = _fit(_with_film(base_cfg, idx, quick_spec(rv), tv, fit_t, thk_bounds), data, T, 40)
                cands.append(candidate(f'{name}：{label}', rr, rv, tv, fit_t))
            except Exception as ex:
                say(f'{name}：變體「{label}」失敗 {ex}')

    # AIC 排序；紅燈排後面
    order = {'green': 0, 'yellow': 1, 'red': 2}
    a0 = min(c['aic'] for c in cands)
    for c in cands:
        c['dAIC'] = c['aic'] - a0
    cands.sort(key=lambda c: (order[c['light']] == 2, c['aic']))
    best = cands[0]
    if best['light'] != 'green':
        best['advice'] = _advice(material, thin, T is not None)
    elif material == 'metal' and '去掉振幅為 0 的' in best['label'] and 'Drude' in best['label']:
        best['advice'] = ('Drude 振幅擬合到 0：在這個波長範圍看不到自由載子吸收，這層的光學行為不像金屬'
                          '（也可能是載子吸收落在量測範圍外）。可以改選「半導體」或保留這個只用 Lorentz 的結果。')
    if thin and not library_material:
        best.setdefault('reasons', []).append('厚度 < 10 nm 且沒有指定材料庫 ε：厚度與光學常數可能分不開')
    return {'candidates': cands, 'starts': start_table, 'material': material,
            'substrate_opaque': bool(substrate_opaque), 'elapsed': time.time() - t0}


def _eps_of_rep(rep, E):
    m = create_dispersion(quick_spec(rep, fit=False))
    return m.n_complex(HC / E) ** 2
