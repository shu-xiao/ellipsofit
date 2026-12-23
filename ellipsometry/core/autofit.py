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
       10%、ΔAIC < −10 且參數相關性不超過 0.98 才保留（避免過擬合）。候選依 AIC 排序。

kind='simple'（由簡入繁，給吸收膜，例如 NbTiN）：不用 Cauchy；用 e1 + Drude + 2 Lorentz 掃描定厚度
（只用 Drude 定厚度在沒有 T 時會掉進假解），在該厚度先擬 e1 + Drude，再依逐點 ε2 殘差一次加一個
Lorentz（先放 Amp、再 Br、再 En，再固定厚度擬全部振盪器，最後連厚度一起放），每一步要 MSE 降 ≥ 10%、
ΔAIC < −10、相關性 < 0.98 才保留（MSE 降 ≥ 50% 時相關高也保留，但標警告），否則停止。

厚度多重解：定厚度的粗掃保留最多 3 條厚度不同的路線，各自用全部數據精修後依 AIC 挑；另一條路線
MSE 只差 10% 以內時，建議的候選附多重解警告（note / rival）。起點少（有填大約厚度）時每個起點也試
「先固定厚度擬色散再放開」。

多餘振盪器：最大參數相關 ≥ 0.98（或有振幅為 0 的振盪器）時，逐一試拿掉振盪器（Drude 除外）重擬，
AIC 變好或 MSE 只差 1% 以內就拿掉（Quick 的基本模型、Full 金屬／介電分支、由簡入繁的完整模型）。

回傳數個候選模型（各自的 MSE、參數數、最大相關性），讓使用者挑。
"""
from __future__ import annotations

import contextlib
import contextvars
import copy
import dataclasses
import functools
from typing import Callable, Optional

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks, peak_widths

from .dispersion import create_dispersion, resolve_material_spec
from .fitter import (Fitter, _delta_residual, _sincos_magnitude,
                     model_option_values)
from .io import EllipsometryData, TransmissionData, align_transmission
from .tmm_vec import (_beam_weight_sum, _coh_r_sp_parratt, _iface,
                      coh_rt_vec, forward_cos, forward_cos_uniaxial,
                      stokes_to_ellips)
from .units import HC_eVnm

HC = HC_eVnm


# ---------------------------------------------------------------------------
# 擬合失敗回報：單一起點／變體擬合失敗可以略過，但要記下來交給使用者
# ---------------------------------------------------------------------------

class AutofitError(RuntimeError):
    """Auto fit 每個起點都失敗，沒有任何候選"""


# 這些例外代表程式或設定錯誤（找不到材料檔、參數名稱打錯、型別錯…），換個起點也一樣會錯，
# 所以不略過、直接拋給呼叫端；其他例外（數值發散、矩陣奇異、參數超出定義域）才當成擬合失敗略過。
_RERAISE = (TypeError, AttributeError, NameError, KeyError, IndexError, ImportError,
            AssertionError, NotImplementedError, OSError)

_STEP_NAME = {
    'quick_autofit': 'Quick', 'quick_extra_variants': 'Quick 背景變體',
    'staged_autofit': 'Full', 'staged_simple': 'Full 由簡入繁', 'staged_drude_lorentz': 'Full Drude + Lorentz',
    '_scan_thickness_genosc': '厚度起點掃描', '_thickness_dielectric': '定厚度（介電）',
    '_prune_oscillators': '拿掉多餘振盪器', 'point_by_point': '逐點 n,k',
    '_point_by_point_fallback': '逐點 n,k', 'fit_to_eps': '振盪器對逐點 ε 擬合',
}

_ERRLOG: contextvars.ContextVar[Optional[list]] = contextvars.ContextVar('autofit_errors', default=None)


def _note_error(where: str, ex: BaseException, record: bool = True) -> None:
    """在 except 區塊裡呼叫：設定／程式錯誤直接重新拋出，擬合失敗記到這次 Auto fit 的 errors"""
    if isinstance(ex, _RERAISE):
        raise ex
    log = _ERRLOG.get()
    if record and log is not None:
        log.append(f'{_STEP_NAME.get(where, where)}：{type(ex).__name__}: {ex}')


def _summarize_errors(log: list, limit: int = 8) -> list:
    """同樣的訊息合併成一行並註明次數（逐點 n,k 可能每個波長各失敗一次）"""
    counts: dict = {}
    for m in log:
        counts[m] = counts.get(m, 0) + 1
    out = [m if n == 1 else f'{m}（{n} 次）' for m, n in counts.items()]
    if len(out) > limit:
        out = out[:limit] + [f'…另有 {len(out) - limit} 種錯誤']
    return out


def _reports_errors(fn=None, *, raise_if_empty: bool = True):
    """公開的 Auto fit 函式：收集略過的擬合失敗放進 out['errors']；
    raise_if_empty 時，因為擬合失敗而沒有任何候選就拋 AutofitError（不再回傳空結果假裝成功）"""
    if fn is None:
        return functools.partial(_reports_errors, raise_if_empty=raise_if_empty)

    @functools.wraps(fn)
    def wrap(*a, **k):
        if _ERRLOG.get() is not None:      # 巢狀呼叫：沿用外層的紀錄
            return fn(*a, **k)
        log: list = []
        tok = _ERRLOG.set(log)
        try:
            out = fn(*a, **k)
        finally:
            _ERRLOG.reset(tok)
        if isinstance(out, dict):
            out['errors'] = _summarize_errors(log)
            if raise_if_empty and log and not out.get('candidates') and not out.get('skipped'):
                raise AutofitError('所有起點都擬合失敗，沒有任何候選。第一個錯誤：' + log[0])
        return out
    return wrap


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


AUTOFIT_COARSE_MAX_ITER = 15   # Auto fit 厚度起點粗掃單次預設上限
AUTOFIT_REFINE_MAX_ITER = 60   # Auto fit 完整／精修單次預設次數（不再靜默截斷 40/60）
AUTOFIT_MAX_ITER = AUTOFIT_REFINE_MAX_ITER   # 相容別名
AUTOFIT_MIN_ITER = 5           # 精修可調最小迭代次數
AUTOFIT_HARD_MAX_ITER = 300    # 精修安全硬上限（防瀏覽器／Pyodide 過久卡死）
AUTOFIT_COARSE_MIN_ITER = 3    # 粗掃可調最小迭代次數
AUTOFIT_COARSE_HARD_MAX = 60   # 粗掃安全硬上限

_ACTIVE_REFINE_CAP: contextvars.ContextVar[Optional[int]] = contextvars.ContextVar(
    'autofit_refine_cap', default=None
)
_ACTIVE_COARSE_CFG: contextvars.ContextVar[Optional[tuple[int, int]]] = contextvars.ContextVar(
    'autofit_coarse_cfg', default=None   # (user_coarse_iter, default_base_iter)
)


def clamp_autofit_max_iter(max_iter: Optional[int]) -> int:
    """把使用者設定的 Auto fit 精修迭代次數夾在 [AUTOFIT_MIN_ITER, AUTOFIT_HARD_MAX_ITER]"""
    if max_iter is None:
        return AUTOFIT_REFINE_MAX_ITER
    return min(max(int(max_iter), AUTOFIT_MIN_ITER), AUTOFIT_HARD_MAX_ITER)


def clamp_autofit_coarse_iter(coarse_iter: Optional[int], default: int = 10) -> int:
    """把使用者設定的 Auto fit 粗掃迭代次數夾在 [AUTOFIT_COARSE_MIN_ITER, AUTOFIT_COARSE_HARD_MAX]"""
    if coarse_iter is None:
        return default
    return min(max(int(coarse_iter), AUTOFIT_COARSE_MIN_ITER), AUTOFIT_COARSE_HARD_MAX)


@contextlib.contextmanager
def _iter_cap_context(max_iter: Optional[int], coarse_iter: Optional[int] = None, coarse_base: int = 10):
    if max_iter is None and coarse_iter is None:
        yield
        return
    t_ref = _ACTIVE_REFINE_CAP.set(clamp_autofit_max_iter(max_iter)) if max_iter is not None else None
    t_crs = (_ACTIVE_COARSE_CFG.set((clamp_autofit_coarse_iter(coarse_iter, coarse_base), coarse_base))
             if coarse_iter is not None else None)
    try:
        yield
    finally:
        if t_crs is not None:
            _ACTIVE_COARSE_CFG.reset(t_crs)
        if t_ref is not None:
            _ACTIVE_REFINE_CAP.reset(t_ref)


def _effective_max_iter(max_iter: int, coarse: bool = False) -> int:
    """套用目前生效的迭代次數：未自訂或等於預設值時行為完全不變，自訂時按設定套用並受安全上限保護"""
    req = int(max_iter)
    if coarse:
        cfg = _ACTIVE_COARSE_CFG.get()
        if cfg is None:
            return min(req, AUTOFIT_COARSE_MAX_ITER)
        user_c, base_c = cfg
        if user_c == base_c:
            return min(req, AUTOFIT_COARSE_MAX_ITER)
        scaled = int(round(req * user_c / max(base_c, 1)))
        return min(max(scaled, AUTOFIT_COARSE_MIN_ITER), AUTOFIT_COARSE_HARD_MAX)
    active = _ACTIVE_REFINE_CAP.get()
    if active is None or active == AUTOFIT_REFINE_MAX_ITER:
        return min(req, AUTOFIT_REFINE_MAX_ITER)
    scaled = int(round(req * active / AUTOFIT_REFINE_MAX_ITER))
    return min(max(scaled, AUTOFIT_MIN_ITER), active)


def _fit(cfg, data, T, max_iter=40, coarse: bool = False, compute_stats: Optional[bool] = None):
    c = copy.deepcopy(cfg)
    c.setdefault('fit', {})
    c['fit'].update({'engine': 'wvase', 'max_iter': _effective_max_iter(max_iter, coarse=coarse), 'target': 'both'})
    c['fit'].pop('global', None)
    # Auto fit 的篩選擬合只給 10–60 次迭代，λ0 = 1e-3（接近 Gauss-Newton）才收斂得到；
    # 上下界仍用 fraction-to-boundary，不會像舊版一步把厚度撞到 0。
    conv = dict(c['fit'].get('convergence') or {})
    conv.setdefault('initial_lambda', 1e-3)
    c['fit']['convergence'] = conv
    f = Fitter(c, data, T)
    do_stats = (not coarse) if compute_stats is None else bool(compute_stats)
    if do_stats:
        return f.fit(verbose=False)
    try:
        return f.fit(verbose=False, compute_stats=False)
    except TypeError:
        return f.fit(verbose=False)


SCAN_POINTS = 40          # 厚度起點掃描只用這麼多個波長（均勻抽樣），最好的起點再用全部數據精修
SCAN_MIN_T_POINTS = 12    # 粗掃時 T 有效區間保底點數（低於此值則粗掃暫忽略 T，避免 N_T ≤ M）


def _take(obj, idx):
    """依索引取 dataclass 數據的子集（第一維是波長的陣列才取）"""
    n = len(obj.wavelength)
    kw = {}
    for fld in dataclasses.fields(obj):
        v = getattr(obj, fld.name)
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n:
            v = v[idx]
        kw[fld.name] = v
    return type(obj)(**kw)


def _subsample(data, T, n=None, min_T_points=None):
    """均勻抽 n 個波長給厚度掃描用；若附窄範圍 T，在 T 有效區間內保底點數。

    - 原始資料落在 T 有效波長範圍內的點數 < min_T_points 時，粗掃階段暫忽略 T（回傳 Ts=None），
      避免 N_T ≤ M 使自由度 (N_T − M) 失真；完整資料精修仍使用全部 T。
    - 否則確保抽樣後的波長至少有 min_T_points 個落在 T 有效範圍內，並保留 T 端點不縮窄有效區間。
    """
    n = SCAN_POINTS if n is None else n
    min_t = SCAN_MIN_T_POINTS if min_T_points is None else int(min_T_points)

    orig_in_t = None
    if T is not None:
        t_valid = np.isfinite(T.wavelength) & np.isfinite(T.T)
        if not np.any(t_valid):
            T = None
        else:
            if not np.all(t_valid):
                T = _take(T, np.flatnonzero(t_valid))
            # 真的會用到 T 的反射波長（T 較稀疏時只有一部分，見 io.align_transmission）
            orig_in_t = np.flatnonzero(np.isfinite(align_transmission(T, data.wavelength).T))
            if min_t > 0 and orig_in_t.size < min_t:
                T = None
                orig_in_t = None

    if not n or data.n_wavelength <= 1.5 * n:
        return data, T

    i = np.unique(np.round(np.linspace(0, data.n_wavelength - 1, n)).astype(int))
    if orig_in_t is not None and min_t > 0:
        in_t_sel = np.isin(i, orig_in_t)
        if int(in_t_sel.sum()) < min_t:
            need = min(min_t, orig_in_t.size)
            extra = orig_in_t[np.unique(np.round(np.linspace(0, orig_in_t.size - 1, need)).astype(int))]
            i = np.unique(np.concatenate([i, extra]))
    d = _take(data, i)
    if T is None or len(T.wavelength) <= 1.5 * n:
        return d, T
    j = np.abs(T.wavelength[None, :] - d.wavelength[:, None]).argmin(axis=1)
    t_valid_idx = np.flatnonzero(np.isfinite(T.wavelength) & np.isfinite(T.T))
    t_lo_idx = t_valid_idx[int(np.argmin(T.wavelength[t_valid_idx]))]
    t_hi_idx = t_valid_idx[int(np.argmax(T.wavelength[t_valid_idx]))]
    j = np.unique(np.concatenate([j, [t_lo_idx, t_hi_idx]]))
    return d, _take(T, j)


def _aic(r) -> float:
    """擬合結果的 AIC：Fitter 已算好的 r.aic（橢偏、穿透 T 各自的雜訊尺度，見 fitter.fit_aic）；
    沒有時（舊結果、MultiFitResult）退回以回報的 WVASE MSE 計算的單組 AIC"""
    a = getattr(r, 'aic', None)
    if a is not None and np.isfinite(a):
        return float(a)
    n, k = max(int(r.n_data), 1), int(r.n_param)
    mse = float(r.mse)
    if not np.isfinite(mse):
        return float('inf')
    rss = mse * mse * max(n - k, 1)
    return float(n * np.log(max(rss, 1e-300) / n) + 2 * k)


def _crop(data, T, lo, hi):
    d = data.crop_wavelength(lo, hi)
    t = T.crop_wavelength(lo, hi) if T is not None else None
    return d, t


def _max_corr(r):
    c = r.correlation
    if c is None or len(c) < 2:
        return 0.0
    c = np.abs(np.array(c, dtype=float))
    # 無法決定的參數在相關矩陣中是 NaN 列：視為完全簡併（1.0），不能被 nanmax 略過
    c[np.isnan(c)] = 1.0
    np.fill_diagonal(c, 0.0)
    return float(np.max(c))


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
# 厚度多重解：保留數條厚度路線各自用全部數據精修，以 AIC 挑；MSE 相近時給多重解警告
# ---------------------------------------------------------------------------

BRANCH_KEEP = 3          # 粗掃後保留幾條彼此不同的厚度路線用全部數據精修
BRANCH_SEP = 0.15        # 厚度相差超過 15% 才算不同路線
RIVAL_GAP = 0.10         # 另一條路線精修後 MSE 只差 10% 以內 → 多重解警告
FIX_FIRST_MAX_STARTS = 5  # 厚度起點不多於此數時，每個起點也試「先固定厚度擬色散再放開」


def _distinct_by_thk(items, thk_of, k=BRANCH_KEEP, sep=BRANCH_SEP):
    """items 已依好壞排序；取前 k 個厚度彼此相差 > sep 的"""
    out = []
    for it in items:
        t = thk_of(it)
        if t is None or not np.isfinite(t):
            continue
        if all(abs(t - thk_of(o)) > sep * max(min(t, thk_of(o)), 1.0) for o in out):
            out.append(it)
        if len(out) >= k:
            break
    return out


def _rival(paths, thk_of, mse_of, sep=BRANCH_SEP, gap=RIVAL_GAP):
    """paths 依 AIC 排好；回傳和最佳解厚度不同、MSE 只差 gap 以內的第一條（多重解），否則 None"""
    if len(paths) < 2:
        return None
    t0, m0 = thk_of(paths[0]), mse_of(paths[0])
    for p in paths[1:]:
        t, m = thk_of(p), mse_of(p)
        if t is None or t0 is None or abs(t - t0) <= sep * max(min(t, t0), 1.0):
            continue
        g = (m - m0) / max(m0, 1e-12)
        if g < gap:
            return {'thickness': float(t), 'mse': float(m), 'gap': float(max(g, 0.0))}
    return None


def _rival_note(rv) -> str:
    return (f'⚠️ 另一個厚度 {rv["thickness"]:.3g} nm 的 MSE 只差 {rv["gap"] * 100:.0f}%，'
            '可能有多重解，建議加 T、多角度或用其他方法確認厚度')


def _scan_thickness_genosc(cfg, idx, data, T, e1_0, oscs0, grid, say, tag,
                           coarse_iter=12, refine_iter=40, fix_first=None):
    """GenOsc 起始模型掃厚度起點，回傳依 AIC 排序的精修路線 [(r, thk, e1, oscs), ...] 與多重解資訊

    每個起點粗掃（抽樣波長）厚度和色散一起放開。起點少時（有填大約厚度、或關掉完整掃描；
    fix_first=None 時以 ≤ FIX_FIRST_MAX_STARTS 個起點判斷）每個起點再加一種：先固定厚度擬色散、
    再一起放開，避免起始色散太差時厚度一動就被拉到旁邊的局部極小（例如 20 nm 被拉到 15 nm）。
    粗掃結果依 MSE 排序後取 BRANCH_KEEP 條厚度不同的路線，各自用全部數據精修，依 AIC 挑。
    """
    ds, Ts = _subsample(data, T)
    if fix_first is None:
        fix_first = len(grid) <= FIX_FIRST_MAX_STARTS
    pool = []
    for k, th in enumerate(grid):
        say(f'{tag}：厚度起點 {th} nm（{k+1}/{len(grid)}）')
        try:
            r = _fit(_with_film(cfg, idx, genosc_spec(e1_0, oscs0), th, True), ds, Ts,
                     max_iter=coarse_iter, coarse=True)
            pool.append((r, _read_back(r, idx, e1_0, oscs0)))
        except Exception as ex:
            _note_error('_scan_thickness_genosc', ex)
            pass
        if not fix_first:
            continue
        try:
            r1 = _fit(_with_film(cfg, idx, genosc_spec(e1_0, oscs0), th, False), ds, Ts,
                      max_iter=coarse_iter, coarse=True)
            _, e1f, of = _read_back(r1, idx, e1_0, oscs0)
            e1f, of = _clip_rep(e1f, of)
            r2 = _fit(_with_film(cfg, idx, genosc_spec(e1f, of), th, True), ds, Ts,
                      max_iter=coarse_iter, coarse=True)
            pool.append((r2, _read_back(r2, idx, e1f, of)))
        except Exception as ex:
            _note_error('_scan_thickness_genosc', ex)
            pass
    pool = [p for p in pool if np.isfinite(p[0].mse) and p[1][0] is not None]
    if not pool:
        return [], None
    pool.sort(key=lambda p: p[0].mse)
    picks = _distinct_by_thk(pool, lambda p: float(p[1][0]))
    paths = []
    for rank, (_, (t0, e10, o0)) in enumerate(picks):
        say(f'{tag}：厚度路線 {rank+1}/{len(picks)}（{t0:.3g} nm）用全部數據精修')
        try:
            e10, o0 = _clip_rep(e10, o0)
            rf = _fit(_with_film(cfg, idx, genosc_spec(e10, o0), t0, True), data, T, max_iter=refine_iter)
        except Exception as ex:
            _note_error('_scan_thickness_genosc', ex)
            continue
        tf, e1f, of = _read_back(rf, idx, e10, o0)
        paths.append((rf, float(tf if tf is not None else t0), e1f, of))
    paths.sort(key=lambda p: _aic(p[0]))
    # 精修後收斂到同一個厚度的路線只留最好的一條
    uniq = _distinct_by_thk(paths, lambda p: p[1], k=len(paths))
    return uniq, _rival(uniq, lambda p: p[1], lambda p: float(p[0].mse))


# ---------------------------------------------------------------------------
# 多餘振盪器：拿掉後重擬，AIC 變好（或 MSE 幾乎不變）就拿掉
# ---------------------------------------------------------------------------

PRUNE_CORR = 0.98        # 最大參數相關超過這個值（或有振幅為 0 的振盪器）才試著拿掉振盪器
PRUNE_MSE_TOL = 0.01     # 拿掉後 MSE 變差不超過 1% 也算「幾乎不變」
PRUNE_KEEP_TYPES = ('drude',)   # Drude 不在這裡拿：振幅為 0 時另有「拿掉 Drude」的步驟與說明


def _bound_tol(lo: float, hi: float, side: str = 'lo', rel: float = 1e-5) -> float:
    """邊界判定容差：當下界為 0 且跨度很大（如 amp=(0, 1e4)）時，避免 rel*span=0.1 誤殺合法弱振盪器"""
    span = max(abs(hi - lo), 1e-12)
    tol = rel * span
    if side == 'lo' and lo == 0.0:
        return min(tol, 1e-3)
    return tol


def _is_dead(o) -> bool:
    lo, hi = OSC_BOUNDS['amp']
    return float(o.get('amp', 1.0)) <= lo + _bound_tol(lo, hi, 'lo')


def _prune_oscillators(r, state, oscs_of, drop, refit, corr_of, say, tag):
    """反向逐一剔除：每輪試拿掉每個可拿的振盪器並重擬，取 AIC 最好的；
    AIC 變好或 MSE 只差 PRUNE_MSE_TOL 以內就拿掉，再看下一輪。

    state 是呼叫端自己的模型表示；oscs_of(state) 回傳振盪器 list，drop(state, j) 回傳少第 j 個的
    state，refit(state) 用全部數據重擬並回傳 (FitResult, 新 state)，corr_of(r) 回傳最大參數相關。
    回傳 (r, state, 拿掉的振盪器說明 list)。
    """
    removed = []
    while True:
        oscs = oscs_of(state)
        cand = [j for j, o in enumerate(oscs) if o['type'] not in PRUNE_KEEP_TYPES]
        if len(oscs) < 2 or not cand:
            break
        if corr_of(r) < PRUNE_CORR and not any(_is_dead(oscs[j]) for j in cand):
            break
        a0, m0, best = _aic(r), float(r.mse), None
        for j in cand:
            try:
                rj, sj = refit(drop(state, j))
            except Exception as ex:
                _note_error('_prune_oscillators', ex)
                continue
            if not np.isfinite(rj.mse):
                continue
            if (_aic(rj) < a0 or rj.mse <= (1.0 + PRUNE_MSE_TOL) * m0) and \
                    (best is None or _aic(rj) < _aic(best[0])):
                best = (rj, sj, j)
        if best is None:
            break
        o = oscs[best[2]]
        desc = OSC_NAME.get(o['type'], o['type']) + (f' @ {o["en"]:.2f} eV' if 'en' in o else '')
        say(f'{tag}：拿掉多餘的 {desc}（MSE {m0:.3g} → {best[0].mse:.3g}）')
        removed.append(desc)
        r, state = best[0], best[1]
    return r, state, removed


def _prune_genosc(cfg, idx, data, T, r, thk, e1, oscs, say, tag, max_iter=60):
    """GenOsc（e1 + 振盪器 + 厚度）版的 _prune_oscillators；回傳 (r, thk, e1, oscs, removed)"""
    def refit(st):
        t, e, oo = st
        e, oo = _clip_rep(e, oo)
        rr = _fit(_with_film(cfg, idx, genosc_spec(e, oo), t, True), data, T, max_iter=max_iter)
        t2, e2, o2 = _read_back(rr, idx, e, oo)
        return rr, (t2 if t2 is not None else t, e2, o2)

    r, (thk, e1, oscs), removed = _prune_oscillators(
        r, (thk, e1, oscs), lambda st: st[2],
        lambda st, j: (st[0], st[1], [o for i, o in enumerate(st[2]) if i != j]),
        refit, _max_corr, say, tag)
    return r, thk, e1, oscs, removed


# ---------------------------------------------------------------------------
# 1. 厚度
# ---------------------------------------------------------------------------

def _cauchy_spec(n0: float) -> dict:
    return {'model': 'cauchy', 'params': {'A': float(n0), 'B': 0.01, 'C': 0.0}, 'fit': ['A', 'B'],
            'bounds': {'A': [1.0, 4.5], 'B': [-0.05, 0.5]}}


def _cauchy_grid_starts(cfg, idx, d, thk_bounds, keep=6) -> list:
    """不擬合、只算模型：厚度 × 折射率的密格點比 MSE，回傳最好的幾個起點 [(厚度, 折射率), ...]

    厚膜的干涉條紋讓 MSE 對厚度有很多局部極小，間隔幾十 nm 就換一個谷；密格點比從少數起點擬合可靠也快。
    """
    if d.n_wavelength > 20:
        d = _take(d, np.unique(np.round(np.linspace(0, d.n_wavelength - 1, 20)).astype(int)))
    f = Fitter(_with_film(cfg, idx, _cauchy_spec(1.6), 100.0, True, thk_bounds), d, None)
    p = f.params.copy()
    lo, hi = max(thk_bounds[0], 2.0), min(thk_bounds[1], 1000.0)
    pts = []
    for n0 in (1.4, 1.5, 1.65, 1.8, 2.0, 2.2, 2.4):
        p[f'L{idx}__A'].value = n0
        for th in np.unique(np.concatenate([np.geomspace(lo, hi, 15), np.arange(lo, hi, 15.0)])):
            p[f'L{idx}__thickness'].value = float(th)
            _, res = f._forward(p)
            m = f._compute_wvase_mse(res.psi, res.delta, None, 0)
            if np.isfinite(m):
                pts.append((m, float(th), n0))
    pts.sort()
    out = []
    for _, th, n0 in pts:
        if all(abs(th - t) > max(20.0, 0.05 * t) or abs(n0 - n) > 0.25 for t, n in out):
            out.append((round(th, 1), n0))
        if len(out) == keep:
            break
    return out


def _thickness_dielectric(cfg, idx, data, T, say, o=None, starts=None):
    """介電膜定厚度：長波長透明區用 Cauchy 從各厚度起點擬合，留最多 3 個不同的厚度

    starts = None 用預設厚度清單（折射率從 1.6 起）；也可以給 [(厚度, 折射率), ...]
    """
    wl = data.wavelength
    # 透明區：長波長那一半（至少 600 nm 起），避開吸收尾巴
    lo = max(float(wl.min()), min(max(600.0, 0.5 * float(wl.max())), float(np.percentile(wl, 50))))
    # 只用 Ψ/Δ：T 對很小的吸收尾巴極敏感（σ_T 常只有 0.001），Cauchy（k=0）硬擬 T 會把厚度拉歪
    d, t = _crop(data, None, lo, float(wl.max()))
    results = []
    if starts is None:
        grid = _thk_grid([5, 10, 20, 40, 70, 100, 150, 220, 320, 450, 650, 900], o or FULL_DEFAULTS)
        starts = [(th, 1.6) for th in grid]
    elif callable(starts):
        starts = starts(d)
    for k, (th, n0) in enumerate(starts):
        say(f'定厚度（介電，{lo:.0f} nm 以上透明區）：起點 {th:g} nm（{k+1}/{len(starts)}）')
        try:
            results.append(_fit(_with_film(cfg, idx, _cauchy_spec(n0), th, True), d, t, max_iter=15, coarse=True))
        except Exception as ex:
            _note_error('_thickness_dielectric', ex)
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


def _thickness_metal(cfg, idx, data, T, say, o=None):
    """金屬膜定厚度：Drude + UV Lorentz 掃厚度起點，保留最多 3 條厚度路線（多重解時各自走完再比）"""
    oscs = [{'type': 'drude', 'amp': 60.0, 'br': 1.0},
            {'type': 'lorentz', 'amp': 3.0, 'en': 6.0, 'br': 3.0}]
    grid = _thk_grid([3, 6, 10, 15, 20, 30, 45, 70, 100], o or FULL_DEFAULTS)
    paths, rival = _scan_thickness_genosc(cfg, idx, data, T, 3.0, oscs, grid, say,
                                          '定厚度（金屬，Drude + UV Lorentz）', coarse_iter=15)
    if not paths:
        return None
    rng = [float(data.wavelength.min()), float(data.wavelength.max())]
    alts = [{'thk': thk, 'mse': float(r.mse), 'range': rng, 'e1': e1, 'oscs': o2,
             'nk': lambda w, e1=e1, o2=o2: _nk_from_rep(e1, o2, w)} for r, thk, e1, o2 in paths]
    return dict(alts[0], alts=alts, rival=rival)


# Full 模式可以關掉的步驟（UI「要跑的步驟」）。預設照舊，只有逐點 n,k 預設取部分波長：
# pbp_points='auto' → 由簡入繁、Drude + Lorentz 只取 40 個波長（逐點只拿來找殘差峰、校正初值）；
# 介電／金屬／自動判斷靠逐點 ε 直接放振盪器，波長太少會放錯，所以照舊用全部波長。
FULL_DEFAULTS = {'thickness_guess': None, 'seed_thickness': None, 'scan': True, 'pbp_points': 'auto', 'extras': True}
PBP_FAST_POINTS = 40


def _full_opts(opts, kind=None) -> dict:
    o = dict(FULL_DEFAULTS)
    o.update({k: v for k, v in (opts or {}).items() if k in FULL_DEFAULTS})
    if o['pbp_points'] == 'auto':
        o['pbp_points'] = PBP_FAST_POINTS if kind in ('simple', 'drude_lorentz') else None
    return o


def _thk_grid(grid, o):
    """厚度起點：有大約厚度就只試它附近 3 個；關掉完整掃描就從預設清單取 5 個

    seed_thickness（目前模型的厚度）只多加一個起點，不縮小掃描範圍：目前的厚度可能就是錯的。
    """
    g = o.get('thickness_guess')
    if g and float(g) > 0:
        g = float(g)
        out = [round(g * f, 1) for f in (0.6, 1.0, 1.6)]
    elif not o.get('scan', True):
        idx = np.unique(np.round(np.linspace(0, len(grid) - 1, 5)).astype(int))
        out = [grid[i] for i in idx]
    else:
        out = list(grid)
    s = float(o.get('seed_thickness') or 0.0)
    if s > 0 and all(abs(s - t) > 0.02 * s for t in out):
        out = sorted(out + [round(s, 2)])
    return out


def _nk_from_rep(e1, oscs, w):
    nc = np.sqrt(_eps_of(e1, oscs, np.atleast_1d(HC / np.asarray(w, dtype=float))))
    return float(np.real(nc)[0]), float(abs(np.imag(nc)[0]))


# ---------------------------------------------------------------------------
# 2. 逐點 n, k
# ---------------------------------------------------------------------------

def _point_by_point_fallback(cfg, idx, data, thk, nk0, order, say=None):
    """非理想效應或中間含非相干層時的通用後備路徑（透過 Fitter 單點擬合）"""
    wl = data.wavelength
    n_out, k_out, ok = np.full(wl.size, np.nan), np.full(wl.size, np.nan), np.zeros(wl.size, bool)
    if order.size == 0:
        return n_out, k_out, ok
    n, k = nk0(wl[order[0]])
    for c, i in enumerate(order):
        w = float(wl[i])
        if say and c % 20 == 0:
            say(f'逐點求 n,k：{c+1}/{order.size}（{w:.0f} nm）')
        d1, t1 = _crop(data, None, w - 1e-6, w + 1e-6)
        mat = {'model': 'constant', 'params': {'n': max(n, 0.05), 'k': max(k, 0.0)},
               'fit': ['n', 'k'], 'bounds': {'n': [0.02, 12.0], 'k': [0.0, 12.0]}}
        try:
            r = _fit(_with_film(cfg, idx, mat, thk, False), d1, t1, max_iter=25)
            n, k = r.params[f'L{idx}__n'], r.params[f'L{idx}__k']
            n_out[i], k_out[i], ok[i] = n, k, True
        except Exception as ex:
            _note_error('_point_by_point_fallback', ex)
            pass
    return n_out, k_out, ok


def point_by_point(cfg, idx, data, T, thk, nk0, say=None, max_points=None):
    """逐波長求 n,k。max_points：波長太多時只均勻取這麼多個（只拿來放振盪器，不用每個波長都算）

    迴圈外一次預計算固定層複數折射率，迴圈內直接對單波長以 2 變數 least_squares
    呼叫 tmm_vec（角度軸同步向量化、上一波長解作 warm-start），消除逐波長重建 Fitter 與 deepcopy。
    """
    wl = np.asarray(data.wavelength, dtype=float)
    order = np.argsort(wl)[::-1]
    if max_points and order.size > int(max_points):
        order = order[np.unique(np.round(np.linspace(0, order.size - 1, int(max_points))).astype(int))]
    n_out, k_out, ok = np.full(wl.size, np.nan), np.full(wl.size, np.nan), np.zeros(wl.size, bool)
    if order.size == 0:
        return n_out, k_out, ok

    layers_cfg = cfg['layers']
    mo = model_option_values(cfg, None)
    has_nonideal = any(float(mo[k]) != 0.0 for k in ('thickness_nonuniformity', 'bandwidth', 'angle_spread'))
    films_coherent = all(ld.get('coherent', True) for ld in layers_cfg[1:-1])
    # 若有其他 EMA 層動態耦合到 idx（例如粗糙層參考 'below'），退回 Fitter fallback 維持耦合一致
    def _ema_refs_idx(li, ld):
        m = ld.get('material')
        if not (isinstance(m, dict) and str(m.get('model', '')).lower() == 'ema'):
            return False
        p = m.get('params') if isinstance(m.get('params'), dict) else {}
        for k in ('material_a', 'material_b'):
            ref = m.get(k, p.get(k))
            if isinstance(ref, dict) and 'ref' in ref:
                ref = ref['ref']
            if isinstance(ref, str):
                tok = ref.strip().lower()
                if tok == 'below' and li + 1 == idx:
                    return True
                if tok == 'above' and li - 1 == idx:
                    return True
            elif isinstance(ref, int) and ref == idx:
                return True
        return False

    ema_coupled = any(_ema_refs_idx(li, ld) for li, ld in enumerate(layers_cfg) if li != idx)
    if len(layers_cfg) < 3 or not (1 <= idx <= len(layers_cfg) - 2) or not films_coherent or has_nonideal or ema_coupled:
        return _point_by_point_fallback(cfg, idx, data, thk, nk0, order, say=say)

    # 迴圈外預計算固定層複數折射率（僅算 order 中需要的波長；展開 EMA 耦合參照）
    wl_ord = wl[order]
    # 單軸（c 軸垂直膜面）層另取 n_e：p 偏振的 cos、相位、介面阻抗與基板吸收都要用它（例如 c 切藍寶石）
    disp_ord = [None if li == idx else create_dispersion(resolve_material_spec(layers_cfg, li))
                for li in range(len(layers_cfg))]
    nk_ord = [None if d is None else d.n_complex(wl_ord) for d in disp_ord]
    ne_ord = [d.n_complex_e(wl_ord) if (d is not None and hasattr(d, 'n_complex_e')) else None
              for d in disp_ord]
    uniaxial = any(ne is not None for ne in ne_ord)

    films_d = [float(ld['thickness']) for ld in layers_cfg[1:-1]]
    films_d[idx - 1] = float(thk)
    sub_ld = layers_cfg[-1]
    d_sub_raw = sub_ld['thickness']
    d_sub = np.inf if (isinstance(d_sub_raw, str) and d_sub_raw.lower() == 'infinite') else float(d_sub_raw)
    sub_finite = np.isfinite(d_sub)
    sub_coh = bool(sub_ld.get('coherent', True))
    n_back = float(mo['backside_reflections'])
    first_frac = float(mo['first_reflection'])

    sin_thetas = np.sin(np.deg2rad([a + mo['angle_offset'] for a in data.angles]))
    fit_cfg = cfg.get('fit', {}) or {}
    delta_mode = fit_cfg.get('delta_residual_mode', 'sin_cos')
    if 'unwrap_delta' in fit_cfg and 'delta_residual_mode' not in fit_cfg:
        delta_mode = 'wrap' if fit_cfg['unwrap_delta'] else 'raw'
    w_cfg = fit_cfg.get('weighting', {}) or {}
    ang_w = np.array([w_cfg.get('angle_weights', {}).get(a, 1.0) for a in data.angles], dtype=float)
    ang_factor = np.sqrt(ang_w)
    sp_def_raw = float(w_cfg.get('sigma_psi', 1.0))
    sd_def_raw = float(w_cfg.get('sigma_delta', 1.0))
    sigma_psi_def = sp_def_raw if (np.isfinite(sp_def_raw) and sp_def_raw > 0) else 1.0
    sigma_del_def = sd_def_raw if (np.isfinite(sd_def_raw) and sd_def_raw > 0) else 1.0

    if sub_finite and sub_coh:
        fwd_d = [np.inf] + films_d + [d_sub, np.inf]
    else:
        fwd_d = [np.inf] + films_d + [np.inf]
    rev_d = fwd_d[::-1]

    n, k = nk0(wl[order[0]])
    n = float(n) if np.isfinite(n) else 2.0
    k = float(k) if np.isfinite(k) else 0.0

    for c, i in enumerate(order):
        w = float(wl[i])
        if say and c % 20 == 0:
            say(f'逐點求 n,k：{c+1}/{order.size}（{w:.0f} nm）')

        n_amb = complex(nk_ord[0][c])
        n_sub = complex(nk_ord[-1][c])
        nsin = n_amb * sin_thetas     # (Nang,)

        if sub_finite and sub_coh:
            fwd_n = [complex(nk_ord[li][c]) if li != idx else (1.0 + 0j)
                     for li in range(len(layers_cfg))] + [1.0 + 0j]
            cos_fwd = [forward_cos(val, nsin) if li != idx else None
                       for li, val in enumerate(fwd_n)]
            fwd_ne = [None if ne_ord[li] is None else complex(ne_ord[li][c])
                      for li in range(len(layers_cfg))] + [None]
        else:
            fwd_n = [complex(nk_ord[li][c]) if li != idx else (1.0 + 0j)
                     for li in range(len(layers_cfg))]
            cos_fwd = [forward_cos(val, nsin) if li != idx else None
                       for li, val in enumerate(fwd_n)]
            fwd_ne = [None if ne_ord[li] is None else complex(ne_ord[li][c])
                      for li in range(len(layers_cfg))]
        # p 偏振的前進波因子；各向同性時與 s 共用（cos_p = None 交給 parratt 走原本路徑）
        cos_p = ([forward_cos_uniaxial(val, ne, nsin) if li != idx else None
                  for li, (val, ne) in enumerate(zip(fwd_n, fwd_ne))] if uniaxial else None)

        use_backside = sub_finite and (not sub_coh) and (n_back > 0)
        if use_backside:
            c_sub = cos_fwd[-1]
            c_exit = forward_cos(1.0 + 0j, nsin)
            kz_sub = 2.0 * np.pi * n_sub * c_sub / w
            one_s = np.exp(-2.0 * (kz_sub * d_sub).imag)
            A = A_p = A_ps = one_s * one_s
            rb_s, _ = _iface('s', n_sub, c_sub, 1.0 + 0j, c_exit)
            c_sub_p = c_sub if cos_p is None else cos_p[-1]
            rb_p, _ = _iface('p', n_sub, c_sub_p, 1.0 + 0j, c_exit)
            if cos_p is not None and fwd_ne[-1] is not None:
                # 與 tmm_vec.incoherent_substrate_vec 相同：p/s 各自衰減，同一光束內累積雙折射相位
                kz_sub_p = 2.0 * np.pi * n_sub * c_sub_p / w
                one_p = np.exp(-2.0 * (kz_sub_p * d_sub).imag)
                A_p = one_p * one_p
                A_ps = one_p * one_s * np.exp(2j * (kz_sub_p - kz_sub).real * d_sub)

        psi_m = np.asarray(data.psi[i], dtype=float)
        del_m = np.asarray(data.delta[i], dtype=float)
        ok_p = np.isfinite(psi_m)
        ok_d = np.isfinite(del_m)
        if not (np.any(ok_p) or np.any(ok_d)):
            continue
        psi_m_safe = np.where(ok_p, psi_m, 0.0)
        del_m_safe = np.where(ok_d, del_m, 0.0)
        del_m_rad = np.deg2rad(del_m_safe)
        sp_raw = data.sigma_psi[i] if data.sigma_psi is not None else sigma_psi_def
        sd_raw = data.sigma_delta[i] if data.sigma_delta is not None else sigma_del_def
        sp = np.where(np.isfinite(sp_raw) & (sp_raw > 0), sp_raw, sigma_psi_def)
        sd = np.where(np.isfinite(sd_raw) & (sd_raw > 0), sd_raw, sigma_del_def)
        psi_scale = np.where(ok_p, ang_factor / sp, 0.0)
        del_scale = np.where(ok_d, ang_factor / sd, 0.0)
        del_rad_scale = np.where(ok_d, ang_factor / np.deg2rad(sd), 0.0)

        def res_fn(x):
            nc = complex(x[0], x[1])
            fwd_n[idx] = nc
            cos_fwd[idx] = forward_cos(nc, nsin)
            if cos_p is not None:
                cos_p[idx] = cos_fwd[idx]

            if not sub_finite or sub_coh:
                rs, rp = _coh_r_sp_parratt(fwd_n, fwd_d, cos_fwd, w, cos_p_list=cos_p)
                psi_c = np.rad2deg(np.arctan2(np.abs(rp), np.abs(rs)))
                del_c = np.rad2deg(np.angle(-rp * np.conj(rs)))
            elif not use_backside:
                rs, rp = _coh_r_sp_parratt(fwd_n, fwd_d, cos_fwd, w, cos_p_list=cos_p)
                Spp = first_frac * (rp.real * rp.real + rp.imag * rp.imag)
                Sss = first_frac * (rs.real * rs.real + rs.imag * rs.imag)
                Sps = first_frac * (rp * np.conj(rs))
                psi_r, del_r, _ = stokes_to_ellips(Spp, Sss, Sps)
                psi_c, del_c = np.rad2deg(psi_r), np.rad2deg(del_r)
            else:
                rev_n = fwd_n[::-1]
                cos_rev = cos_fwd[::-1]
                cp_f = cos_fwd if cos_p is None else cos_p
                rf_s, tf_s, _ = coh_rt_vec('s', fwd_n, fwd_d, nsin, w, cos_list=cos_fwd)
                rfr_s, tfr_s, _ = coh_rt_vec('s', rev_n, rev_d, nsin, w, cos_list=cos_rev)
                rf_p, tf_p, _ = coh_rt_vec('p', fwd_n, fwd_d, nsin, w, cos_list=cp_f)
                rfr_p, tfr_p, _ = coh_rt_vec('p', rev_n, rev_d, nsin, w, cos_list=cp_f[::-1])
                tp_term = tf_p * rb_p * tfr_p
                ts_term = tf_s * rb_s * tfr_s
                zp_term = rfr_p * rb_p
                zs_term = rfr_s * rb_s
                Spp = (first_frac * (rf_p * np.conj(rf_p))
                       + _beam_weight_sum(tp_term * np.conj(tp_term) * A_p,
                                          zp_term * np.conj(zp_term) * A_p, n_back)).real
                Sss = (first_frac * (rf_s * np.conj(rf_s))
                       + _beam_weight_sum(ts_term * np.conj(ts_term) * A,
                                          zs_term * np.conj(zs_term) * A, n_back)).real
                Sps = (first_frac * (rf_p * np.conj(rf_s))
                       + _beam_weight_sum(tp_term * np.conj(ts_term) * A_ps,
                                          zp_term * np.conj(zs_term) * A_ps, n_back))
                psi_r, del_r, _ = stokes_to_ellips(Spp, Sss, Sps)
                psi_c, del_c = np.rad2deg(psi_r), np.rad2deg(del_r)

            r_psi = (psi_c - psi_m_safe) * psi_scale
            if delta_mode == 'sin_cos':
                dw = np.deg2rad(_delta_residual(del_c, del_m_safe, True))
                g_s = _sincos_magnitude(dw) * del_rad_scale
                mu = del_m_rad + 0.5 * dw
                return np.concatenate([r_psi, g_s * np.cos(mu), -g_s * np.sin(mu)])
            if delta_mode == 'wrap':
                return np.concatenate([r_psi, _delta_residual(del_c, del_m_safe, True) * del_scale])
            return np.concatenate([r_psi, (del_c - del_m_safe) * del_scale])

        x0 = np.array([float(np.clip(n, 0.05, 11.999)), float(np.clip(k, 0.0, 11.999))])
        try:
            sol = least_squares(
                res_fn, x0, bounds=([0.02, 0.0], [12.0, 12.0]),
                xtol=1e-6, ftol=1e-6, gtol=1e-6, max_nfev=60,
            )
            converged = bool(sol.success) or (sol.status == 0 and np.isfinite(sol.cost) and sol.cost < 1e3)
            if converged and np.all(np.isfinite(sol.x)):
                n, k = float(sol.x[0]), float(sol.x[1])
                n_out[i], k_out[i], ok[i] = n, k, True
        except Exception as ex:
            _note_error('point_by_point', ex)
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
    except Exception as ex:
        _note_error('fit_to_eps', ex)
        return e1, oscs


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def _full_fit(cfg, idx, data, T, thk, e1, oscs, say, label):
    say(f'{label}：固定厚度擬合振盪器')
    r1 = _fit(_with_film(cfg, idx, genosc_spec(e1, oscs), thk, False), data, T, max_iter=40, compute_stats=False)
    t1, e1, oscs = _read_back(r1, idx, e1, oscs)
    say(f'{label}：全部參數一起擬合')
    r2 = _fit(_with_film(cfg, idx, genosc_spec(e1, oscs), thk, True), data, T, max_iter=60)
    thk2, e1, oscs = _read_back(r2, idx, e1, oscs)
    return r2, (thk2 if thk2 is not None else thk), e1, oscs


EXTRA_OSC_MIN_GAIN = 0.10     # 加振盪器：MSE 要降超過 10%
EXTRA_OSC_DAIC = -10.0        # 而且 ΔAIC < −10（與由簡入繁 staged_simple 的 daic_min 相同）
EXTRA_OSC_MAX_CORR = 0.98


def _extra_osc_kept(r_new, r_old, max_corr) -> bool:
    """Full staged autofit／Drude + Lorentz 參考候選：多加的振盪器要不要保留。
    MSE 降超過 10%、ΔAIC < −10、最大參數相關 < 0.98 三個條件都要成立（模組說明的規則）。"""
    return (float(r_new.mse) < (1.0 - EXTRA_OSC_MIN_GAIN) * float(r_old.mse)
            and _aic(r_new) - _aic(r_old) < EXTRA_OSC_DAIC
            and max_corr < EXTRA_OSC_MAX_CORR)


def _set_daic(cands) -> None:
    a = [c['aic'] for c in cands if np.isfinite(c.get('aic', np.inf))]
    if not a:
        return
    a0 = min(a)
    for c in cands:
        if np.isfinite(c.get('aic', np.inf)):
            c['dAIC'] = c['aic'] - a0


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


@_reports_errors
def staged_drude_lorentz(cfg, data, T, film_index=1, n_lorentz=2, progress=None, max_extra=1, opts=None):
    """預設流程：固定 Drude + n 個 Lorentz 的結構

    1. 厚度 grid：每個厚度起點用 Drude + n Lorentz 全部參數短擬合
    2. 取 MSE 最好的兩個起點完整擬合（先固定厚度，再全放）
    3. 用逐點 n,k 的 ε 重新校正振盪器初值，再完整擬合一次（避免卡在局部極小）
    4. 另外試多一個 Lorentz（n+1），只當參考候選，不改預設結構
    """
    say = progress or (lambda s: None)
    o = _full_opts(opts, 'drude_lorentz')
    if not o['extras']:
        max_extra = 0
    idx = film_index
    E = HC / data.wavelength
    e1_0, base = 2.0, drude_lorentz_start(n_lorentz, float(E.min()), float(E.max()))
    tag = f'Drude + {n_lorentz} Lorentz'
    trials = []
    ds, Ts = _subsample(data, T)
    grid = _thk_grid([3, 6, 10, 15, 20, 30, 45, 70, 100, 150, 220, 320, 450], o)
    for k, th in enumerate(grid):
        say(f'{tag}：厚度起點 {th} nm（{k+1}/{len(grid)}）')
        try:
            r = _fit(_with_film(cfg, idx, genosc_spec(e1_0, base), th, True), ds, Ts, max_iter=12, coarse=True)
            trials.append((r.mse, r))
        except Exception as ex:
            _note_error('staged_drude_lorentz', ex)
            continue
    if not trials:
        return {'candidates': [], 'pbp': {}}
    trials.sort(key=lambda x: x[0])
    cands, best = [], None
    for rank, (_, r0) in enumerate(trials[:2]):
        thk, e1, oscs = _read_back(r0, idx, e1_0, base)
        try:
            r, thk, e1, oscs = _full_fit(cfg, idx, data, T, thk, e1, oscs, say, f'{tag}（起點 {rank+1}）')
        except Exception as ex:
            _note_error('staged_drude_lorentz', ex)
            continue
        c = _candidate(f'{tag}（厚度起點 {r0.params[f"L{idx}__thickness"]:.0f} nm 附近）', r, thk, e1, oscs)
        c['aic'] = _aic(r)
        cands.append(c)
        if best is None or r.mse < best[0].mse:
            best = (r, thk, e1, oscs)
    if best is None:
        return {'candidates': [], 'pbp': {}}
    r, thk, e1, oscs = best
    # 3. 逐點 ε 校正
    n, k, ok = point_by_point(cfg, idx, data, T, thk, lambda w: _nk_from_rep(e1, oscs, w),
                              lambda s: say(f'{tag}：{s}'), o['pbp_points'])
    pbp = {}
    if ok.sum() >= 5:
        eps = (n[ok] + 1j * k[ok]) ** 2
        pbp['drude_lorentz'] = {'wavelength': data.wavelength[ok], 'n': n[ok], 'k': k[ok], 'thickness': thk}
        say(f'{tag}：用逐點 ε 校正振盪器初值')
        e1b, ob = fit_to_eps(E[ok], eps, e1, oscs)
        try:
            rb, thkb, e1b, ob = _full_fit(cfg, idx, data, T, thk, e1b, ob, say, f'{tag}（逐點校正）')
            cb = _candidate(f'{tag}（逐點 ε 校正後）', rb, thkb, e1b, ob)
            cb['aic'] = _aic(rb)          # 沒有 aic 會被當成 inf 排到最後、也算不出 dAIC
            cands.append(cb)
            if rb.mse < r.mse:
                r, thk, e1, oscs = rb, thkb, e1b, ob
        except Exception as ex:
            _note_error('staged_drude_lorentz', ex)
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
            except Exception as ex:
                _note_error('staged_drude_lorentz', ex)
                break
            c3 = _candidate(f'Drude + {n_lorentz + 1} Lorentz（參考：多一個振盪器）', r3, thk3, e13, o3)
            c3['extra'] = True
            c3['aic'] = _aic(r3)
            if not _extra_osc_kept(r3, r, c3['max_corr']):
                c3['rejected'] = True
            cands.append(c3)
    # 預設結構的最好結果排第一；多振盪器的參考版若明顯更好也只排在後面，由使用者決定
    cands.sort(key=lambda c: (c.get('extra', False), c.get('rejected', False), c.get('aic', np.inf)))
    _set_daic(cands)
    return {'candidates': cands, 'pbp': pbp}


# ---------------------------------------------------------------------------
# 由簡入繁（WVASE 手冊 Vol3 p40–46、p55）：Drude 起始，逐一加 Lorentz
# ---------------------------------------------------------------------------
#
#   吸收膜（例如 NbTiN）沒有透明區，不能先用 Cauchy 定厚度，所以起點是 e1 offset + Drude：
#     1. 厚度 grid：e1 + Drude + 厚度一起短擬合，取最好的兩個起點完整擬合。
#     2. 固定厚度求逐點 n,k，得到「數據要的」ε2。
#     3. 在 ε2 殘差（逐點 − 模型）最深的地方加一個 Lorentz；殘差最大值在高能端邊緣時放在量測範圍外。
#        依序只放開新振盪器的 Amp → Amp、Br → Amp、Br、En，最後全部參數（含厚度）一起擬。
#     4. MSE 降超過 10%、ΔAIC < −10、參數相關 < 0.98 才保留，否則停止（記成「未採用」）。
#     5. 最後 Drude 振幅若被壓到 0（膜其實沒有自由載子），試拿掉 Drude。
#   每一步都回傳成候選，附 ΔAIC（和上一步比）與保留／未採用。

def _partial_spec(e1, oscs, free):
    """genosc spec，但只放開 free 裡列的路徑（例如 ['oscillators[2].amp']）"""
    spec = genosc_spec(e1, oscs, fit=True)
    spec['fit'] = [p for p in spec['fit'] if p in free]
    spec['bounds'] = {p: b for p, b in spec['bounds'].items() if p in free}
    return spec


def _clip_rep(e1, oscs, rel=1e-4):
    """參數離邊界內縮一點，避免從邊界起跳（fraction-to-boundary 在邊界上走不動）"""
    o2 = [dict(o) for o in oscs]
    for o in o2:
        for k in OSC_KEYS[o['type']]:
            lo, hi = OSC_BOUNDS[k]
            m = rel * (hi - lo)
            o[k] = float(np.clip(o[k], lo + m, hi - m))
    return float(np.clip(e1, -20.0 + 7e-3, 50.0 - 7e-3)), o2


def _residual_lorentz(E, eps_pbp, e1, oscs):
    """在 ε2 殘差最深的地方放一個 Lorentz；回傳 (osc, 殘差峰高, 位置說明)"""
    s = np.argsort(E)
    Es, e2 = E[s], np.imag(eps_pbp)[s]
    m2 = np.imag(_eps_of(e1, oscs, Es))
    k = min(5, max(1, Es.size // 20))
    diff = np.convolve(e2 - m2, np.ones(k) / k, mode='same')
    j = int(np.argmax(diff))
    top = float(diff[j])
    dE = float(np.mean(np.diff(Es))) if Es.size > 1 else 0.1
    if 0 < j < diff.size - 1 and diff[j] > diff[j - 1] and diff[j] > diff[j + 1]:
        try:
            w = float(peak_widths(diff, [j], rel_height=0.5)[0][0]) * dE
        except Exception as ex:
            _note_error('_residual_lorentz', ex, record=False)
            w = 1.0
    else:
        w = 1.0
    if j >= int(0.95 * (Es.size - 1)):
        # 殘差一路升到高能端：吸收峰在量測範圍外
        return ({'type': 'lorentz', 'amp': float(max(top, 0.5)), 'en': float(Es[-1] + 1.0),
                 'br': float(np.clip(max(w, 1.5), 0.3, 6.0))}, top, f'範圍外 {Es[-1] + 1.0:.2f} eV')
    return ({'type': 'lorentz', 'amp': float(max(top, 0.1)), 'en': float(Es[j]),
             'br': float(np.clip(w, 0.15, 5.0))}, top, f'{Es[j]:.2f} eV')


def _step_fit(cfg, idx, data, T, thk, e1, oscs, free, fit_thk, max_iter):
    e1c, oc = _clip_rep(e1, oscs)
    r = _fit(_with_film(cfg, idx, _partial_spec(e1c, oc, free), thk, fit_thk), data, T, max_iter=max_iter)
    t2, e12, o2 = _read_back(r, idx, e1c, oc)
    return r, (t2 if t2 is not None else thk), e12, o2


@_reports_errors
def staged_simple(cfg, data, T, film_index=1, max_lorentz=3, progress=None,
                  min_gain=0.10, max_corr=0.98, daic_min=-10.0, opts=None, big_gain=0.5):
    """由簡入繁（見本節說明）。回傳 {'candidates': [...], 'pbp': {...}, 'steps': [...]}"""
    say = progress or (lambda s: None)
    o = _full_opts(opts, 'simple')
    idx = film_index
    E = HC / data.wavelength
    all_free = lambda e1, oscs: genosc_spec(e1, oscs)['fit']   # noqa: E731
    e1_0, base = 2.0, [{'type': 'drude', 'amp': 30.0, 'br': 0.5}]
    tag = '由簡入繁'

    # 1. 定厚度：用完整起始模型（e1 + Drude + 2 Lorentz）掃厚度起點。
    #    只用 Drude 定厚度在沒有 T 時會掉進假解（例如 1.5 nm、ε 很大），後面每一步都救不回來。
    full0 = drude_lorentz_start(2, float(E.min()), float(E.max()))
    grid = _thk_grid([3, 6, 10, 15, 20, 30, 45, 70, 100, 150, 220, 320, 450], o)
    paths, rival = _scan_thickness_genosc(cfg, idx, data, T, e1_0, full0, grid, say,
                                          f'{tag} 第 1 步（完整模型定厚度）')
    if not paths:
        return {'candidates': [], 'pbp': {}, 'steps': []}
    rf, tf, e10, o0 = paths[0]
    best_thk = (rf.mse, float(tf), rf, (tf, e10, o0))
    thk = best_thk[1]
    # 由簡入繁從 Drude 開始：厚度先固定在上面定的值，之後加 Lorentz 時才放開
    try:
        say(f'{tag} 第 1 步（e1 + Drude，厚度固定 {thk:.3g} nm）')
        r = _fit(_with_film(cfg, idx, genosc_spec(e1_0, base), thk, False), data, T, max_iter=40)
    except Exception as ex:
        _note_error('staged_simple', ex)
        return {'candidates': [], 'pbp': {}, 'steps': []}
    _, e1, oscs = _read_back(r, idx, e1_0, base)
    c0 = _candidate(f'第 1 步：e1 + Drude', r, thk, e1, oscs)
    c0.update({'aic': _aic(r), 'step': 1, 'kept': True, 'note': '起點：吸收膜不用 Cauchy；厚度由 Drude + 2 Lorentz 掃描決定，這步只擬 e1 + Drude'})
    cands, steps = [c0], [c0]

    # 2. 逐點 ε（數據要的 ε2）
    def pbp_at(thk_, e1_, oscs_):
        n, k, ok = point_by_point(cfg, idx, data, T, thk_, lambda w: _nk_from_rep(e1_, oscs_, w),
                                  lambda s: say(f'{tag}：{s}'), o['pbp_points'])
        return n, k, ok
    n, k, ok = pbp_at(thk, e1, oscs)
    pbp_thk, refreshed = thk, False
    if ok.sum() < 5:
        return {'candidates': cands, 'pbp': {}, 'steps': steps}
    eps = (n[ok] + 1j * k[ok]) ** 2
    pbp = {'simple': {'wavelength': data.wavelength[ok], 'n': n[ok], 'k': k[ok], 'thickness': thk}}

    # 3. 逐一加 Lorentz
    for step in range(max_lorentz):
        new, top, where = _residual_lorentz(E[ok], eps, e1, oscs)
        nL = sum(o['type'] == 'lorentz' for o in oscs) + 1
        if top < 0.02 * max(float(np.nanmax(np.imag(eps))), 0.1):
            steps.append({'label': f'第 {step + 2} 步：不用再加', 'note': f'ε2 殘差最大只剩 {top:.3g}，停止',
                          'step': step + 2, 'kept': False})
            break
        trial = [dict(o) for o in oscs] + [new]
        j = len(trial) - 1
        lab = f'第 {step + 2} 步：+ Lorentz #{nL}（{where}）'
        try:
            t2, e12, o2 = thk, e1, trial
            for free, name in ((['amp'], 'Amp'), (['amp', 'br'], 'Amp、Br'), (['amp', 'br', 'en'], 'Amp、Br、En')):
                say(f'{tag} {lab}：只放開新振盪器的 {name}')
                rr, t2, e12, o2 = _step_fit(cfg, idx, data, T, t2, e12, o2,
                                            [f'oscillators[{j}].{q}' for q in free], False, 20)
            # 先固定厚度把全部振盪器擬好，再放開厚度：直接全放開時厚度約束弱（厚的金屬膜、
            # 沒有 T）會被振盪器帶走到別的極小（120 nm 跑到 500 nm）
            say(f'{tag} {lab}：全部振盪器一起擬合（厚度固定）')
            rr, t2, e12, o2 = _step_fit(cfg, idx, data, T, t2, e12, o2, all_free(e12, o2), False, 60)
            say(f'{tag} {lab}：全部參數（含厚度）一起擬合')
            rr, t2, e12, o2 = _step_fit(cfg, idx, data, T, t2, e12, o2, all_free(e12, o2), True, 60)
        except Exception as ex:
            _note_error('staged_simple', ex)
            say(f'{tag} {lab}：擬合失敗 {ex}')
            break
        c = _candidate(lab, rr, t2, e12, o2)
        c.update({'aic': _aic(rr), 'step': step + 2})
        daic = c['aic'] - steps_kept_aic(steps)
        gain = 1.0 - rr.mse / max(r.mse, 1e-300)
        c['dAIC_step'] = daic
        big = gain >= big_gain and daic < daic_min      # MSE 大降：相關高也保留，只標警告
        if (gain >= min_gain and daic < daic_min and c['max_corr'] < max_corr) or big:
            c['kept'] = True
            c['note'] = f'保留：MSE 降 {gain * 100:.0f}%，ΔAIC {daic:+.0f}'
            if c['max_corr'] >= max_corr:
                c['corr_warning'] = True
                c['note'] += (f'；⚠️ 參數相關 {c["max_corr"]:.3f}（厚度和振幅分不開），'
                              '建議加 T 或多角度數據')
            cands.append(c); steps.append(c)
            r, thk, e1, oscs = rr, t2, e12, o2
            if not refreshed and abs(thk - pbp_thk) > 0.1 * max(pbp_thk, 1.0):
                # 厚度變很多：用新厚度重算一次逐點 ε（只重算一次，避免太慢）
                say(f'{tag}：厚度從 {pbp_thk:.1f} 變成 {thk:.1f} nm，重算逐點 n,k')
                n2, k2, ok2 = pbp_at(thk, e1, oscs)
                if ok2.sum() >= 5:
                    n, k, ok = n2, k2, ok2
                    eps = (n[ok] + 1j * k[ok]) ** 2
                    pbp['simple'] = {'wavelength': data.wavelength[ok], 'n': n[ok], 'k': k[ok], 'thickness': thk}
                    pbp_thk = thk
                refreshed = True
        else:
            why = []
            if gain < min_gain:
                why.append(f'MSE 只降 {gain * 100:.0f}%（要 ≥ {min_gain * 100:.0f}%）')
            if daic >= daic_min:
                why.append(f'ΔAIC {daic:+.0f}（要 < {daic_min:.0f}）')
            if c['max_corr'] >= max_corr:
                why.append(f'參數相關 {c["max_corr"]:.3f}')
            c['kept'], c['rejected'] = False, True
            c['note'] = '未採用：' + '、'.join(why)
            cands.append(c); steps.append(c)
            break

    # 4. Drude 振幅被壓到 0 → 拿掉 Drude 試試
    dr = [jj for jj, o in enumerate(oscs) if o['type'] == 'drude']
    if o['extras'] and dr and len(oscs) > 1 and _is_dead(oscs[dr[0]]):
        o3 = [o for jj, o in enumerate(oscs) if jj not in dr]
        try:
            say(f'{tag}：Drude 振幅接近 0，試拿掉 Drude')
            r3, t3, e13, o3 = _step_fit(cfg, idx, data, T, thk, e1, o3, all_free(e1, o3), True, 60)
            c = _candidate('拿掉 Drude（振幅已接近 0）', r3, t3, e13, o3)
            c.update({'aic': _aic(r3), 'step': len(steps) + 1, 'dAIC_step': _aic(r3) - steps_kept_aic(steps)})
            if r3.mse <= 1.05 * r.mse:
                c['kept'], c['note'] = True, f'保留：少 2 個參數，MSE {r3.mse:.3g}（原 {r.mse:.3g}）'
            else:
                c['kept'], c['rejected'] = False, True
                c['note'] = f'未採用：MSE 變成 {r3.mse:.3g}（原 {r.mse:.3g}）'
            cands.append(c); steps.append(c)
        except Exception as ex:
            _note_error('staged_simple', ex)
            pass

    # 排序：最後一個保留的（建議）排第一，其他保留的往前回溯，未採用的放最後
    kept = [c for c in cands if c.get('kept')]
    rej = [c for c in cands if not c.get('kept')]
    out = kept[::-1] + rej
    # 保險：定厚度用的完整模型（e1 + Drude + 2 Lorentz）若 AIC 明顯比由簡入繁的結果好，
    # 表示逐步加振盪器沒走到（例如 Drude 不適用的膜）→ 列出來並改推薦它
    _, _, rref, (tref, e1ref, oref) = best_thk
    tref = tref if tref is not None else thk
    rref, tref, e1ref, oref, removed = _prune_genosc(cfg, idx, data, T, rref, tref, e1ref, oref, say,
                                                     f'{tag}（完整模型）')
    lab = '完整模型（定厚度用的 e1 + Drude + 2 Lorentz）'
    if removed:
        lab = f'完整模型（定厚度用，拿掉多餘的 {"、".join(removed)} 後剩 {len(oref)} 個振盪器）'
    cref = _candidate(lab, rref, tref, e1ref, oref)
    cref.update({'aic': _aic(rref), 'kept': False, 'reference': True})
    a_rec = out[0]['aic'] if out and 'aic' in out[0] else float('inf')
    if cref['aic'] < a_rec + daic_min:
        cref['kept'] = True
        cref['note'] = (f'由簡入繁停在 MSE {out[0]["mse"]:.3g}；完整模型 MSE {cref["mse"]:.3g}、'
                        f'ΔAIC {cref["aic"] - a_rec:+.0f}，改推薦完整模型')
        out = [cref] + out
    else:
        cref['note'] = '參考：定厚度用的完整模型，AIC 沒有比由簡入繁的結果好'
        out = out + [cref]
    if out:
        out[0]['recommended'] = True
        # 定厚度時另一條厚度路線 MSE 只差 10% 以內，且和建議的厚度不同 → 多重解警告
        if rival and abs(rival['thickness'] - out[0]['thickness']) > BRANCH_SEP * max(
                min(rival['thickness'], out[0]['thickness']), 1.0):
            out[0]['rival'] = rival
            out[0]['note'] = '；'.join(x for x in (out[0].get('note'), _rival_note(rival)) if x)
        a0 = min(c['aic'] for c in out if 'aic' in c)
        for c in out:
            if 'aic' in c:
                c['dAIC'] = c['aic'] - a0
    return {'candidates': out, 'pbp': pbp,
            'steps': [{'label': c['label'], 'note': c.get('note', ''), 'kept': bool(c.get('kept')),
                       'mse': c.get('mse'), 'dAIC_step': c.get('dAIC_step')} for c in steps]}


def steps_kept_aic(steps) -> float:
    """最後一個保留步驟的 AIC"""
    for c in reversed(steps):
        if c.get('kept') and 'aic' in c:
            return c['aic']
    return float('inf')


@_reports_errors
def staged_autofit(cfg: dict, data: EllipsometryData, T: Optional[TransmissionData] = None,
                   film_index: int = 1, kind: str = 'drude_lorentz',
                   progress: Optional[Callable[[str], None]] = None, max_extra: int = 2,
                   n_lorentz: int = 2, opts: Optional[dict] = None,
                   max_iter: Optional[int] = None,
                   coarse_iter: Optional[int] = None) -> dict:
    """opts（都可省略）：thickness_guess 大約厚度 nm（有填就只試附近 3 個起點）、
    seed_thickness 目前模型的厚度（多加一個起點）、scan 完整厚度掃描（False 只取 5 個起點）、pbp_points 逐點 n,k 最多取幾個波長
    （None = 全部；'auto' = 由簡入繁和 Drude + Lorentz 取 40 個，其他全部）、
    extras 最後試加振盪器／拿掉 Drude；max_iter 精修迭代次數（5–300，預設 60）、
    coarse_iter 粗掃起點迭代次數（3–60，預設 12）"""
    if max_iter is not None or coarse_iter is not None:
        with _iter_cap_context(max_iter, coarse_iter, coarse_base=12):
            return staged_autofit(cfg, data, T, film_index=film_index, kind=kind,
                                  progress=progress, max_extra=max_extra,
                                  n_lorentz=n_lorentz, opts=opts)
    say = progress or (lambda s: None)
    if kind == 'simple':
        return staged_simple(cfg, data, T, film_index, max_lorentz=max(1, int(n_lorentz)), progress=progress, opts=opts)
    if kind == 'drude_lorentz':
        return staged_drude_lorentz(cfg, data, T, film_index, n_lorentz, progress, opts=opts)
    o = _full_opts(opts, kind)
    if not o['extras']:
        max_extra = 0
    branches = ['dielectric', 'metal'] if kind == 'auto' else [kind]
    cands, pbp = [], {}
    wl = data.wavelength
    E = HC / wl
    for br in branches:
        name = '介電' if br == 'dielectric' else '金屬'
        st = (_thickness_dielectric if br == 'dielectric' else _thickness_metal)(cfg, film_index, data, T, say, o)
        if st is None:
            continue
        done = []
        for a, st1 in enumerate(st.get('alts') or [st]):
            thk = st1['thk']
            tag = f'{name}（厚度起點 {thk:.0f} nm）' if len(st.get('alts') or []) > 1 else name
            n, k, ok = point_by_point(cfg, film_index, data, T, thk, st1['nk'],
                                      lambda s, tag=tag: say(f'{tag}：{s}'), o['pbp_points'])
            if ok.sum() < 5:
                continue
            eps1 = (n[ok] + 1j * k[ok]) ** 2
            oscs = place_oscillators(E[ok], eps1, metal=(br == 'metal'))
            say(f'{tag}：自動放了 {len(oscs)} 個振盪器，先對逐點 ε 擬合')
            e1, oscs = fit_to_eps(E[ok], eps1, 1.0 if br == 'dielectric' else 3.0, oscs)
            try:
                r, thk2, e1, oscs = _full_fit(cfg, film_index, data, T, thk, e1, oscs, say, tag)
            except Exception as ex:
                _note_error('staged_autofit', ex)
                say(f'{tag}：擬合失敗 {ex}')
                continue
            done.append((r, thk2, e1, oscs, ok, eps1, n, k, thk))
        if not done:
            continue
        # 每條厚度路線都走完逐點與振盪器擬合後依 AIC 挑；厚度不同但 MSE 相近 → 多重解警告
        done.sort(key=lambda b: _aic(b[0]))
        rival = _rival(done, lambda b: b[1], lambda b: float(b[0].mse))
        r, thk2, e1, oscs, ok, eps, n, k, thk = done[0]
        r, thk2, e1, oscs, removed = _prune_genosc(cfg, film_index, data, T, r, thk2, e1, oscs, say, name)
        pbp[br] = {'wavelength': wl[ok], 'n': n[ok], 'k': k[ok], 'thickness': thk}
        c0 = _candidate(f'{name}：{len(oscs)} 個振盪器', r, thk2, e1, oscs)
        c0['aic'] = _aic(r)
        notes = []
        if removed:
            notes.append('已拿掉多餘的振盪器：' + '、'.join(removed) + '（拿掉後 AIC 較好或 MSE 幾乎不變）')
        if rival:
            c0['rival'] = rival
            notes.append(_rival_note(rival))
        if notes:
            c0['note'] = '；'.join(notes)
        cands.append(c0)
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
            except Exception as ex:
                _note_error('staged_autofit', ex)
                break
            c3 = _candidate(f'{name}：{len(o3)} 個振盪器（加 Gaussian @ {E[ok][j]:.2f} eV）',
                            r3, thk3, e13, o3)
            c3['aic'] = _aic(r3)
            if _extra_osc_kept(r3, r, c3['max_corr']):
                cands.append(c3)
                r, thk2, e1, oscs = r3, thk3, e13, o3
            else:
                c3['rejected'] = True
                cands.append(c3)
                break
    # 依 AIC 排序（介電、金屬兩條分支參數數不同，只比 MSE 會偏向參數多的）
    cands.sort(key=lambda c: (c.get('rejected', False), c.get('aic', np.inf)))
    _set_daic(cands)
    return {'candidates': cands, 'pbp': pbp}


# ===========================================================================
# Quick auto fit：使用者只給基板、材料類別、大約厚度，程式自動擬合
# ===========================================================================
#
#   1. 基板：反射量測預設不透明（不算背面反射）；有穿透數據才保留非相干背面。
#   2. 定厚度：在厚度猜測值 ÷2～×2 取幾個起點（不知道厚度就 1～200 nm，金屬 1～100 nm），
#      用該類材料的固定少參數模型各做短擬合。
#   3. 完整擬合：最好的起點整個模型（厚度 + 色散）直接一起擬合，不分步。
#   4. 變體比較：e1 offset 放開／固定為 1、厚度放開／固定在猜測值、加或不加 UV pole，
#      以 AIC 排序。
#   5. 燈號：ε2 < 0、參數撞邊界、參數相關、厚度偏離猜測、多重解 → 綠／黃／紅。
#
# 跳過：數據前處理、逐點 n,k、結構精修（粗糙層等）。需要的話用 staged_autofit。

QUICK_KEYS = {**OSC_KEYS, 'tauc_lorentz': ('amp', 'en', 'br', 'Eg')}
QUICK_BOUNDS = {**OSC_BOUNDS, 'Eg': (0.1, 10.0)}
POLE_MAG_BOUNDS = (0.0, 500.0)
QUICK_RESCAN_MSE = 5.0   # 絕緣體 Quick：殘差超過這個值就用透明區厚度掃描重找厚度、試加吸收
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


def _pole_rep_from_nk(rep, nk, E) -> dict:
    """讓 e1 offset + UV pole 在 E（透明區）貼近已知的 n（Cauchy 掃厚度的結果），當色散起點"""
    E = np.asarray(E, dtype=float)
    unit = np.real(_eps_of_rep({**rep, 'e1': 0.0, 'oscs': [], 'pole': {**rep['pole'], 'magnitude': 1.0}}, E))
    eps = np.array([nk(HC / e)[0] ** 2 for e in E])
    (e1, mag), *_ = np.linalg.lstsq(np.column_stack([np.ones_like(E), unit]), eps, rcond=None)
    if mag <= 0:                                   # 量測範圍內幾乎沒有色散
        e1, mag = float(np.mean(eps)), 0.01
    return {**rep, 'e1': float(e1), 'pole': {**rep['pole'], 'magnitude': float(min(mag, POLE_MAG_BOUNDS[1]))}}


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
    # 這裡刻意略過 NaN（和 _max_corr 不同）：Quick 的無法決定參數幾乎都是振幅掉到 0 的振盪器，
    # 已由「停在邊界」燈號與「去掉振幅為 0 的振盪器」變體處理。若把 NaN 當 1.0，那個起點會被
    # 判成完全簡併而落選，去掉死振盪器的變體就不會出現；NaN 是否出現又取決於 SVD 門檻，
    # 不同 CPU／BLAS 結果不同（CI 3.11/3.12 曾因此失敗）。
    np.fill_diagonal(c, 0.0)
    pair = {f'L{idx}__e1_offset', f'L{idx}__poles__uv__magnitude'}
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if a in pair and b in pair:
                c[i, j] = 0.0
    return float(np.nanmax(c))


def _at_bounds(r, spec, idx, thk_bounds, rel=1e-5) -> list:
    hits = []
    for path, (lo, hi) in (spec.get('bounds') or {}).items():
        v = r.params.get(f'L{idx}__' + path.replace('[', '_').replace(']', '').replace('.', '__'))
        if v is None:
            continue
        tol_lo = _bound_tol(lo, hi, 'lo', rel)
        tol_hi = _bound_tol(lo, hi, 'hi', rel)
        if abs(v - lo) < tol_lo or abs(v - hi) < tol_hi:
            hits.append(path)
    t = r.params.get(f'L{idx}__thickness')
    if t is not None and (t <= thk_bounds[0] * (1 + rel) or t >= thk_bounds[1] * (1 - rel)):
        hits.append('thickness')
    return hits


METAL_THK_LIMIT = 100.0   # nm：金屬膜超過約 50–100 nm 光到不了膜底，厚度擬不準（Woollam / HORIBA 教學）


def _judge(c: dict, thickness_guess: Optional[float], rival: Optional[dict],
           material: Optional[str] = None) -> tuple:
    """燈號：回傳 ('green'|'yellow'|'red', [原因])"""
    red, yellow = [], []
    if c['min_e2'] < -1e-3:
        red.append(f'ε2 出現負值（最小 {c["min_e2"]:.3g}），不符物理')
    if c['at_bounds']:
        red.append('參數停在邊界：' + '、'.join(c['at_bounds']))
    mc = c['max_corr']
    if mc > 0.995:
        # 超薄金屬等樣品的厚度與 ε 本來就高度相關，標黃燈提醒而非紅燈排到最後
        yellow.append(f'參數相關極高（{mc:.3f}），這組數據可能分不開它們')
    elif mc > 0.98:
        yellow.append(f'參數相關偏高（{mc:.3f}）')
    mse = c.get('mse')
    if mse is not None and np.isfinite(mse) and float(mse) > 5.0:
        yellow.append(f'擬合殘差偏大（MSE = {float(mse):.3g}），可能停在局部極小或模型不夠完整')
    elif c.get('file_sigma') and mse is not None and np.isfinite(mse) and float(mse) > SIGMA_MSE_YELLOW:
        # 檔案有逐點量測誤差時，模型正確的 MSE 應接近 1
        yellow.append(f'MSE = {float(mse):.3g}，明顯大於 1：殘差比檔案裡的量測誤差大，模型可能還不完整；'
                      '誤差棒不含模型本身的誤差')
    if thickness_guess and c['thickness'] is not None:
        ratio = c['thickness'] / thickness_guess
        if ratio > 3 or ratio < 1 / 3:
            yellow.append(f'厚度 {c["thickness"]:.1f} nm 和猜測的 {thickness_guess:g} nm 差超過 3 倍')
    if material == 'metal' and c.get('thickness') is not None and c['thickness'] > METAL_THK_LIMIT:
        yellow.append(f'厚度超過約 {METAL_THK_LIMIT:.0f} nm（{c["thickness"]:.0f} nm），只有光學常數可信')
    if rival is not None:
        yellow.append(f'另一個厚度起點（{rival["thickness"]:.1f} nm）MSE 只差 {rival["gap"]*100:.0f}%，'
                      '可能有多重解')
    for o in c.get('oscillators') or []:
        if o.get('type') != 'tauc_lorentz':
            continue
        e0, br, eg = float(o.get('en', 0.0)), abs(float(o.get('br', 0.0))), o.get('Eg')
        if eg is not None and e0 > 0 and float(eg) >= e0:
            yellow.append(f'Tauc-Lorentz 的 Eg（{float(eg):.3g} eV）≥ E0（{e0:.3g} eV），超出 WVASE 允許範圍')
        if e0 > 0 and br >= 2 * e0 * (1 - 1e-6):
            yellow.append(f'Tauc-Lorentz 的 C（{br:.3g} eV）≥ 2·E0，計算時被夾到 2·E0，C 沒有作用')
    sens = c.get('thk_sys')
    fom_t = _thk_fom(c)
    if sens and sens.get('total') is not None and c.get('fit_thickness', True):
        tot = float(sens['total'])
        detail = '、'.join(f'{k} → {v:.2g} nm' for k, v in sens['shifts'].items())
        # 門檻：擬合誤差 FOM 與厚度的 SENS_REL 取大者。FOM 對金屬膜常只有 0.01 nm，單用它幾乎不會有綠燈；
        # 低於厚度 2% 的系統偏移比 TEM 等交叉量測的不確定度還小，不另外警告
        lim = max(fom_t or 0.0, SENS_REL * abs(float(c.get('thickness') or 0.0)))
        sens['limit'] = lim
        if tot > lim:
            yellow.append(f'固定參數的不確定度會讓厚度移動約 ±{tot:.2g} nm（{detail}），'
                          f'超過擬合誤差與厚度 {SENS_REL:.0%} 的較大者（±{lim:.2g} nm）；'
                          '誤差棒沒有包含這部分，厚度可能有偏差')
            sens['exceeds_fom'] = True
        else:
            sens['exceeds_fom'] = False
    if red:
        return 'red', red + yellow
    if yellow:
        return 'yellow', yellow
    ok = ['檢查全部通過']
    if sens and sens.get('total') is not None:
        ok.append(f'固定參數（{"、".join(sens["shifts"])}）的不確定度只讓厚度移動 ±{float(sens["total"]):.2g} nm，'
                  '在容許範圍內（誤差棒不含這部分）')
    else:
        ok.append('誤差棒只含擬合統計誤差，不含固定參數（中間層厚度、入射角）的不確定度')
    return 'green', ok


SIGMA_MSE_YELLOW = 2.0   # 檔案有逐點 σ 時，MSE 超過這個值最多給黃燈
DAIC_YELLOW = 10.0   # ΔAIC 比最佳候選差超過這個值：資料明顯比較支持最佳候選（Burnham & Anderson 2002：Δ > 10 幾乎沒有支持）


def _downgrade_by_daic(c: dict, ref: str = '最佳候選') -> None:
    """綠燈但 ΔAIC > 10 的候選改黃燈：它本身可能沒問題，但和最佳候選比資料明顯不支持它"""
    d = c.get('dAIC')
    if c.get('light') == 'green' and d is not None and np.isfinite(d) and d > DAIC_YELLOW:
        c['light'] = 'yellow'
        c['reasons'] = [f'AIC 比{ref}差 {d:.0f}（> {DAIC_YELLOW:g}），資料明顯比較支持{ref}；'
                        '這個候選的厚度可能有偏差'] + [r for r in c.get('reasons', []) if r != '檢查全部通過']


def _thk_fom(c: dict) -> Optional[float]:
    for k, v in (c.get('fom90') or {}).items():
        if k.endswith('__thickness') and v is not None and np.isfinite(v):
            return float(v)
    return None


SENS_LAYER_DT = 1.0     # nm：固定的薄中間層（原生氧化層等）厚度假設的典型不確定度
SENS_LAYER_MAX = 20.0   # nm：只對這麼薄的固定層做敏感度（厚層通常另外量過）
SENS_AOI = 0.2          # 度：入射角校正的典型不確定度
SENS_REL = 0.02         # 系統偏移超過 max(FOM, 厚度 × 2%) 才降成黃燈


def _fixed_param_sensitivity(base_cfg, idx, data, T, rep, thk, thk_bounds, max_iter=40) -> Optional[dict]:
    """固定參數敏感度：每個固定的薄中間層厚度 ±1 nm、入射角 ±0.2°，重新擬合看膜厚移動多少

    固定參數錯了不會讓 MSE 變大很多（其他參數會補償），但膜厚會系統性偏移，而 FOM 誤差棒完全不含這部分。
    回傳 {'shifts': {來源: 最大 |Δ厚度|}, 'total': 平方和開根號}，沒有可擾動的固定參數時回傳 None。
    """
    layers = base_cfg.get('layers') or []
    perturb = []
    for j, L in enumerate(layers):
        if j in (0, idx, len(layers) - 1) or not isinstance(L, dict) or L.get('fit_thickness'):
            continue
        t = L.get('thickness')
        if isinstance(t, str) or t is None or not np.isfinite(float(t)) or float(t) > SENS_LAYER_MAX:
            continue
        label = f'{L.get("name") or f"第 {j} 層"} 厚度 ±{SENS_LAYER_DT:g} nm'
        for sgn in (1, -1):
            tv = max(0.0, float(t) + sgn * SENS_LAYER_DT)
            if tv == float(t):
                continue
            c = copy.deepcopy(base_cfg)
            c['layers'][j]['thickness'] = tv
            perturb.append((label, c))
    mo = base_cfg.get('model_options') or {}
    if 'angle_offset' not in (mo.get('fit') or []):
        a0 = float(mo.get('angle_offset', 0.0) or 0.0)
        for sgn in (1, -1):
            c = copy.deepcopy(base_cfg)
            c.setdefault('model_options', {})
            c['model_options']['angle_offset'] = a0 + sgn * SENS_AOI
            perturb.append((f'入射角 ±{SENS_AOI:g}°', c))
    if not perturb:
        return None
    shifts: dict = {}
    for label, c in perturb:
        try:
            r = _fit(_with_film(c, idx, quick_spec(rep), thk, True, thk_bounds), data, T, max_iter,
                     compute_stats=False)
        except Exception as ex:
            _note_error('quick_autofit', ex)
            continue
        t2 = r.params.get(f'L{idx}__thickness')
        if t2 is not None and np.isfinite(t2):
            shifts[label] = max(shifts.get(label, 0.0), abs(float(t2) - float(thk)))
    if not shifts:
        return None
    return {'shifts': shifts, 'total': float(np.sqrt(sum(v * v for v in shifts.values())))}


def _advice(material: str, thin: bool, has_T: bool) -> str:
    tips = []
    if not has_T and material != 'metal':
        tips.append('加量穿透率')
    if material == 'metal' and not has_T:
        tips.append('加量穿透率（透明基板時最有效）')
    if thin:
        tips.append('提供 XRR 或輪廓儀厚度，或用材料庫 ε 固定光學常數')
    tips.append('同一材料不同厚度的第二片樣品做多樣品擬合')
    tips.append('改跑 Full 模式（staged_autofit）')
    return '建議：' + '；'.join(tips)


@_reports_errors
def quick_autofit(cfg: dict, data: EllipsometryData, T: Optional[TransmissionData] = None,
                  film_index: int = 1, material: str = 'metal',
                  thickness_guess: Optional[float] = None, egap: Optional[float] = None,
                  library_material: Optional[str] = None,
                  substrate_opaque: Optional[bool] = None, variants: bool = True,
                  progress: Optional[Callable[[str], None]] = None, direct: bool = True,
                  max_iter: Optional[int] = None,
                  coarse_iter: Optional[int] = None, sensitivity: bool = True) -> dict:
    """Quick auto fit（見本節開頭說明）

    direct=True（預設）：每個厚度起點都是整個模型一起擬合，最好的起點再整個模型直接擬合一次，
    中間不先固定厚度擬色散（不「由簡入繁」；由簡入繁在 staged_autofit(kind='simple')）。

    Parameters
    ----------
    material : 'metal' | 'semiconductor' | 'insulator'
    thickness_guess : 大約厚度（nm），None = 不知道
    egap : 半導體大約帶隙（eV），可省略
    library_material : 材料庫名稱（如 'Au_JC'）。厚度猜測 < 10 nm 時固定這個 ε、只擬厚度
    substrate_opaque : None = 有穿透數據就保留背面反射，否則不透明
    variants : 是否比較 e1 offset／厚度／pole 的放開與固定
    sensitivity : 對基本模型做固定參數敏感度（固定的薄中間層 ±1 nm、入射角 ±0.2°）；
                  厚度移動超過擬合誤差 FOM 就不給綠燈（結果存在 candidate['thk_sys']）
    max_iter : 全資料精修迭代次數（5–300，預設 60）
    coarse_iter : 厚度起點粗掃迭代次數（3–60，預設 10）

    Returns
    -------
    {'candidates': [...]（依 AIC 排序，第一個是建議）, 'starts': [...], 'material': ..., 'elapsed': 秒}
    """
    if max_iter is not None or coarse_iter is not None:
        with _iter_cap_context(max_iter, coarse_iter, coarse_base=10):
            return quick_autofit(cfg, data, T, film_index=film_index, material=material,
                                 thickness_guess=thickness_guess, egap=egap,
                                 library_material=library_material,
                                 substrate_opaque=substrate_opaque, variants=variants,
                                 progress=progress, direct=direct, sensitivity=sensitivity)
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
        # 沒填厚度：金屬起點只試 100 nm 以內（再厚就擬不出厚度）；
        # 其他類別涵蓋到厚度上限 1000 nm（原本只到 200 nm，600 nm 的膜會停在 ~198 nm）
        if material == 'metal':
            starts = np.round(np.geomspace(1.0, METAL_THK_LIMIT, 8), 1).tolist()
        else:
            starts = np.round(np.geomspace(1.0, 1000.0, 12), 1).tolist()
        thk_bounds = (0.1, 1000.0)   # 沒填厚度：上限 1 µm

    # ---- 超薄 + 材料庫：固定 ε，只擬厚度 ----
    if thin and library_material:
        trials = []
        for k, th in enumerate(starts):
            say(f'超薄膜：固定 {library_material} 的 ε，厚度起點 {th} nm（{k+1}/{len(starts)}）')
            try:
                r = _fit(_with_film(base_cfg, idx, library_material, th, True, thk_bounds), data, T, 30)
                trials.append(r)
            except Exception as ex:
                _note_error('quick_autofit', ex)
                continue
        if not trials:
            return {'candidates': [], 'starts': [], 'material': material, 'elapsed': time.time() - t0}
        r = min(trials, key=lambda x: x.mse)
        thk = float(r.params[f'L{idx}__thickness'])
        c = {'label': f'超薄：{library_material} 固定 ε，只擬厚度', 'mse': float(r.mse),
             'aic': _aic(r), 'n_param': int(r.n_param), 'max_corr': 0.0, 'thickness': thk,
             'material_spec': library_material, 'e1_offset': None, 'oscillators': [], 'pole': None,
             'min_e2': 0.0, 'at_bounds': _at_bounds(r, {}, idx, thk_bounds),
             'file_sigma': data.sigma_psi is not None,
             'fom90': r.params_fom90 or {}, 'dAIC': 0.0}
        c['light'], c['reasons'] = _judge(c, thickness_guess, None, material)
        c['reasons'].append('光學常數來自材料庫，超薄膜的實際 ε 可能和塊材不同')
        c['advice'] = _advice(material, True, T is not None)
        return {'candidates': [c], 'starts': [(th, None) for th in starts], 'material': material,
                'elapsed': time.time() - t0}

    rep0 = quick_start_model(material, float(E.min()), float(E.max()), egap)

    # ---- 1. 定厚度 ----
    trials = []
    ds, Ts = _subsample(data, T)
    for k, th in enumerate(starts):
        say(f'{name}：厚度起點 {th} nm（{k+1}/{len(starts)}）')
        try:
            r = _fit(_with_film(base_cfg, idx, quick_spec(rep0), th, True, thk_bounds), ds, Ts, 10, coarse=True)
            trials.append((float(r.mse), th, r))
        except Exception as ex:
            _note_error('quick_autofit', ex)
            continue
    if not trials:
        return {'candidates': [], 'starts': [], 'material': material, 'elapsed': time.time() - t0}
    trials.sort(key=lambda x: x[0])
    start_table = [(th, mse) for mse, th, _ in trials]

    # ---- 2. 完整擬合 ----
    # 起點掃描只用抽樣波長與 10 次迭代，排名可能和全數據不同：
    # 挑前 3 個起點（含不同厚度分支）用全部數據完整擬合，並視需要加「先固定厚度擬色散再放開」起點避免卡局部極小。
    pruned = []

    def _prune_extra(rbest, thk_b, rep_b):
        """拿掉多餘的振盪器：振幅為 0，或參數相關很高且拿掉後 AIC 較好／MSE 幾乎不變（Drude 不拿）"""
        def refit(st):
            t, rp = st
            rr = _fit(_with_film(base_cfg, idx, quick_spec(rp), t, True, thk_bounds), data, T, 60)
            t2, rp2 = _quick_read_back(rr, idx, rp)
            return rr, (t2 if t2 is not None else t, rp2)

        rbest, (thk_b, rep_b), removed = _prune_oscillators(
            rbest, (thk_b, rep_b), lambda st: st[1]['oscs'],
            lambda st, j: (st[0], {**st[1], 'oscs': [o for i, o in enumerate(st[1]['oscs']) if i != j]}),
            refit, lambda rr: _max_corr_quick(rr, idx), say, name)
        pruned[:] = removed
        return rbest, thk_b, rep_b

    def full_from(r0, fix_first: bool = False):
        thk, rep = _quick_read_back(r0, idx, rep0)
        if fix_first or not direct:
            say(f'{name}：固定厚度擬合色散')
            r1 = _fit(_with_film(base_cfg, idx, quick_spec(rep), thk, False, thk_bounds), data, T, 30, compute_stats=False)
            _, rep = _quick_read_back(r1, idx, rep)
        say(f'{name}：整個模型（厚度 + 全部振盪器）直接一起擬合')
        rbest = _fit(_with_film(base_cfg, idx, quick_spec(rep), thk, True, thk_bounds), data, T, 60)
        thk_b, rep_b = _quick_read_back(rbest, idx, rep)
        return rbest, thk_b, rep_b

    def full_from_thk(th_init: float, start: Optional[dict] = None):
        """從原始起始色散 + 指定厚度出發：先固定厚度擬色散，再全部放開（避開同時動厚度掉進局部極小）"""
        say(f'{name}：厚度固定 {th_init:g} nm 先擬色散')
        rs = start or rep0
        r1 = _fit(_with_film(base_cfg, idx, quick_spec(rs), th_init, False, thk_bounds), data, T, 30, compute_stats=False)
        _, rep1 = _quick_read_back(r1, idx, rs)
        say(f'{name}：厚度 {th_init:g} nm 起點全部參數放開精修')
        r2 = _fit(_with_film(base_cfg, idx, quick_spec(rep1), th_init, True, thk_bounds), data, T, 60)
        thk_b, rep_b = _quick_read_back(r2, idx, rep1)
        return r2, thk_b, rep_b

    # 挑前 3 個起點用全部數據完整擬合；若有不同厚度的後續起點優先補進第 3 席
    picked = list(trials[:2])
    for cand_t in trials[2:]:
        if len(picked) >= 3:
            break
        t_cur = cand_t[2].params.get(f'L{idx}__thickness', cand_t[1])
        if all(abs(t_cur - p[2].params.get(f'L{idx}__thickness', p[1])) > 0.2 * max(t_cur, 1.0) for p in picked):
            picked.append(cand_t)
    if len(picked) < 3 and len(trials) >= 3:
        picked.append(trials[2])

    best_path = None
    for rank, (_, th0, r0) in enumerate(picked):
        try:
            path = full_from(r0)
        except Exception as ex:
            _note_error('quick_autofit', ex)
            if rank == 0:
                raise
            continue
        if best_path is None or _aic(path[0]) < _aic(best_path[0]):
            best_path = path

    # 若直接聯擬殘差仍偏高（或猜了厚度），額外跑「先固定厚度擬色散再放開」起點，避免卡在局部極小
    if best_path is None or best_path[0].mse > 2.5:
        extra_thks = []
        if thickness_guess:
            extra_thks.append(float(thickness_guess))
        for _, th0, _ in picked[:2]:
            if all(abs(th0 - e) > 0.2 * max(th0, 1.0) for e in extra_thks):
                extra_thks.append(float(th0))
        if not thickness_guess and material == 'metal':
            # 沒猜厚度時補一個典型中薄金屬膜起點（20 nm），防粗掃全偏到厚膜谷底
            if all(abs(20.0 - e) > 4.0 for e in extra_thks):
                extra_thks.append(20.0)
        for th_init in extra_thks[:3]:
            try:
                path = full_from_thk(th_init)
            except Exception as ex:
                _note_error('quick_autofit', ex)
                continue
            if best_path is None or _aic(path[0]) < _aic(best_path[0]):
                best_path = path

    # 絕緣體殘差仍大：多半是厚膜干涉條紋對到隔壁的階數，或膜在短波長會吸收（只有 UV pole 擬不出來）。
    # 用 Full 模式的透明區厚度掃描重找厚度，並試加一個 Tauc-Lorentz
    if material == 'insulator' and best_path[0].mse > QUICK_RESCAN_MSE:
        say(f'{name}：殘差仍大，用透明區重找厚度')
        try:
            st = _thickness_dielectric(base_cfg, idx, data, None, say,
                                       starts=lambda d: _cauchy_grid_starts(base_cfg, idx, d, thk_bounds))
        except Exception as ex:
            _note_error('quick_autofit', ex)
            st = None
        alts = [a for a in (st or {}).get('alts', []) if thk_bounds[0] <= a['thk'] <= thk_bounds[1]]
        for a in alts:
            if a['mse'] > 3 * alts[0]['mse']:      # 透明區就明顯較差的厚度不用再試
                break
            rep_a = _pole_rep_from_nk(rep0, a['nk'], E[E <= HC / a['range'][0]])
            seeds = [rep_a] + [{**rep_a, 'oscs': [{'type': 'tauc_lorentz', 'amp': 20.0, 'en': float(E.max() + 0.5),
                                                   'br': 1.5, 'Eg': float(E.min() + f * (E.max() - E.min()))}]}
                               for f in (0.6, 0.7, 0.8)]
            for start in seeds:
                try:
                    path = full_from_thk(a['thk'], start)
                except Exception as ex:
                    _note_error('quick_autofit', ex)
                    continue
                if _aic(path[0]) < _aic(best_path[0]):
                    best_path = path
                if best_path[0].mse < 2.5:     # 已經擬得好，其餘起點不用再試
                    break

    rbest, thk_b, rep_b = best_path
    # 只對選中的路線拿掉多餘振盪器（每條路線都做太慢）
    rbest, thk_b, rep_b = _prune_extra(rbest, thk_b, rep_b)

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
        except Exception as ex:
            _note_error('quick_autofit', ex)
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
             'at_bounds': _at_bounds(r, spec, idx, thk_bounds if fit_thk else (0, np.inf)),
             'file_sigma': data.sigma_psi is not None}
        if base and sensitivity:
            say(f'{name}：固定參數敏感度（中間層厚度 ±{SENS_LAYER_DT:g} nm、入射角 ±{SENS_AOI:g}°）')
            c['thk_sys'] = _fixed_param_sensitivity(base_cfg, idx, data, T, rep_out, float(t_out), thk_bounds)
        c['light'], c['reasons'] = _judge(c, thickness_guess, rival if base else None, material)
        return c

    n_osc = len(rep_b['oscs'])
    pole_txt = ' + UV pole' if rep_b.get('pole') else ''
    cands = [candidate(f'{name}：基本模型（{n_osc} 個振盪器{pole_txt}）',
                       rbest, rep_b, thk_b, True, base=True)]
    if pruned:
        cands[0]['pruned'] = list(pruned)
        cands[0]['reasons'].append('已拿掉多餘的振盪器：' + '、'.join(pruned) + '（拿掉後 AIC 較好或 MSE 幾乎不變）')

    # ---- 3. 變體：e1 offset／厚度／pole 放開或固定 ----
    if variants:
        trials_v = []
        # 振幅掉到下限（0）的振盪器其實沒用到，例如選了金屬但膜沒有自由載子 → Drude 振幅變 0、Br 跑到上限，
        # 這組參數一定停在邊界（紅燈）。去掉這些振盪器再試一次
        hit = cands[0]['at_bounds']
        dead = [j for j, o in enumerate(cands[0]['oscillators'])
                if f'oscillators[{j}].amp' in hit and o.get('amp', 1.0) <= QUICK_BOUNDS['amp'][0] + _bound_tol(*QUICK_BOUNDS['amp'], 'lo')]   # 下限那一側（同 _at_bounds 的容差）
        if dead and len(dead) < len(rep_b['oscs']):
            names = '、'.join(sorted({OSC_NAME.get(rep_b['oscs'][j]['type'], rep_b['oscs'][j]['type']) for j in dead}))
            rb = _quick_read_back(rbest, idx, rep_b)[1]
            trials_v.append((f'去掉振幅為 0 的 {names}', {**rb, 'oscs': [o for j, o in enumerate(rb['oscs']) if j not in dead]},
                             thk_b, True))
        # 常駐結構精簡變體：非 Drude 振盪器 ≥ 2 個時試著拿掉貢獻最小（或與另一峰最接近）的 1 個，
        # 即使相關性低於 PRUNE_CORR（0.98）也能直接比較「少 1 個 Lorentz」的 AIC 與簡潔度
        rb_now = _quick_read_back(rbest, idx, rep_b)[1]
        non_drude = [j for j, o in enumerate(rb_now['oscs']) if o['type'] != 'drude' and j not in dead]
        if len(non_drude) >= 2:
            def _osc_strength(j):
                o = rb_now['oscs'][j]
                return abs(float(o.get('amp', 0.0))) * max(abs(float(o.get('br', 1.0))), 1e-3)

            drop_j = None
            best_overlap = None
            for a_i in range(len(non_drude)):
                for b_i in range(a_i + 1, len(non_drude)):
                    ja, jb = non_drude[a_i], non_drude[b_i]
                    oa, ob = rb_now['oscs'][ja], rb_now['oscs'][jb]
                    if 'en' in oa and 'en' in ob:
                        gap = abs(float(oa['en']) - float(ob['en']))
                        w = 0.5 * (abs(float(oa.get('br', 0.5))) + abs(float(ob.get('br', 0.5))))
                        if gap < w and (best_overlap is None or gap < best_overlap):
                            best_overlap = gap
                            drop_j = ja if _osc_strength(ja) <= _osc_strength(jb) else jb
            if drop_j is None:
                drop_j = min(non_drude, key=_osc_strength)
            otype = OSC_NAME.get(rb_now['oscs'][drop_j]['type'], rb_now['oscs'][drop_j]['type'])
            trials_v.append((f'少 1 個 {otype}（簡化）',
                             {**rb_now, 'oscs': [o for k, o in enumerate(rb_now['oscs']) if k != drop_j]},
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
                _note_error('quick_autofit', ex)
                say(f'{name}：變體「{label}」失敗 {ex}')

    # 排序：不物理的負 ε2 排最後；MSE 明顯較差（> 1.5× 最佳）不可因燈號排到前面；
    # MSE 相近時非紅燈優先於紅燈，最後依 AIC 排序（非有限值一律排最後）。
    finite_aic = [c['aic'] for c in cands if np.isfinite(c['aic'])]
    finite_mse = [c['mse'] for c in cands if np.isfinite(c['mse'])]
    a0 = min(finite_aic) if finite_aic else 0.0
    best_mse = min(finite_mse) if finite_mse else np.inf
    for c in cands:
        c['dAIC'] = (c['aic'] - a0) if np.isfinite(c['aic']) else np.inf
        _downgrade_by_daic(c)
    cands.sort(key=lambda c: (
        not np.isfinite(c['mse']),
        c['min_e2'] < -1e-3,
        (c['mse'] > 1.5 * max(best_mse, 1e-12)) if np.isfinite(best_mse) else False,
        c['light'] == 'red',
        c['aic'] if np.isfinite(c['aic']) else np.inf,
    ))
    best = cands[0]
    if best['light'] != 'green':
        best['advice'] = _advice(material, thin, T is not None)
        if material == 'insulator' and best['mse'] > QUICK_RESCAN_MSE:
            best['advice'] = '殘差仍大，建議改跑 Full（材料選介電）。' + best['advice']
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


def _wavelength_residual_profile(cfg: dict, data: EllipsometryData, T: Optional[TransmissionData]):
    """計算目前模型在各波長的加權 Ψ/Δ 均方殘差，回傳 (wl, rms_per_wl)"""
    f = Fitter(cfg, data, T)
    _, res = f._forward(f.params, compute_T=False)
    sp_def = float((cfg.get('fit', {}).get('weighting') or {}).get('sigma_psi', 0.05))
    sd_def = float((cfg.get('fit', {}).get('weighting') or {}).get('sigma_delta', 0.1))
    sp = np.where(np.isfinite(data.sigma_psi) & (data.sigma_psi > 0), data.sigma_psi, sp_def) if data.sigma_psi is not None else sp_def
    sd = np.where(np.isfinite(data.sigma_delta) & (data.sigma_delta > 0), data.sigma_delta, sd_def) if data.sigma_delta is not None else sd_def
    dpsi = (res.psi - data.psi) / sp
    ddel = _delta_residual(res.delta, data.delta) / sd
    rms = np.sqrt(0.5 * np.mean(dpsi ** 2 + ddel ** 2, axis=1))
    return data.wavelength, rms


# 背景進階變體（表面粗糙層等）的觸發門檻：基準 MSE 超過才試。原本 2.0；wvase 引擎改成收斂後
# 用準確導數精修（見 wvase_fit.WVASE_FIT_DEFAULTS['polish']）後，同樣欠擬合的 MSE 會再低一些
# （含 6 nm 粗糙層的無雜訊金屬膜：平面模型 2.x → 1.72），門檻跟著降到 1.5。網頁 index.html 同一個值。
EXTRA_VARIANTS_MSE = 1.5


@_reports_errors(raise_if_empty=False)   # 背景變體是選用的，全部失敗也只回報、不中斷
def quick_extra_variants(cfg: dict, data: EllipsometryData,
                         T: Optional[TransmissionData] = None,
                         base_cand: Optional[dict] = None,
                         *, film_index: int = 1,
                         material: str = 'metal',
                         thickness_guess: Optional[float] = None,
                         substrate_opaque: Optional[bool] = None,
                         progress=None,
                         max_iter: Optional[int] = None) -> dict:
    """Quick Auto fit 第二階段（背景條件變體）：僅在基本／已套用解仍欠擬合時觸發。

    不改變第一階段速度（好擬的資料 MSE ≤ EXTRA_VARIANTS_MSE（1.5）直接略過，零額外耗時）。
    條件觸發順序（one-at-a-time，不做排列組合）：
      1. ＋ 表面粗糙層（50% 耦合 Bruggeman EMA）：thk ≥ 5 nm 且 MSE > EXTRA_VARIANTS_MSE（1.5）
      2. 欠擬合補 1 個關鍵振盪器（MSE > 3.0）：
         - metal：在最大殘差能量處補 +1 Lorentz
         - semiconductor：補 +1 Drude（尚未含 Drude 時，救 TCO／高摻雜）
         - insulator：短波長前 25% 殘差 > 3× 長波長時補 +1 Tauc-Lorentz
      3. 進階診斷變體（MSE > 3.0）：
         - 透明有限厚基板、未上傳 T、長波長殘差偏高 → 試開背面反射
         - 多角度 → 試放開 angle_offset（±1.5°，僅作診斷提示）
    """
    if max_iter is not None:
        with _iter_cap_context(max_iter):
            return quick_extra_variants(cfg, data, T, base_cand, film_index=film_index,
                                        material=material, thickness_guess=thickness_guess,
                                        substrate_opaque=substrate_opaque, progress=progress)
    import time
    t0 = time.time()
    say = progress or (lambda s: None)
    if not base_cand:
        return {'candidates': [], 'tested': [], 'skipped': True, 'reason': '缺少基準候選', 'elapsed': 0.0}

    base_mse = float(base_cand.get('mse') or 0.0)
    base_aic = float(base_cand.get('aic') or 0.0)
    base_thk = float(base_cand.get('thickness') or 0.0)
    if base_mse <= EXTRA_VARIANTS_MSE:
        return {'candidates': [], 'tested': [], 'skipped': True,
                'reason': f'MSE 已夠好（{base_mse:.2f} ≤ {EXTRA_VARIANTS_MSE}）', 'elapsed': 0.0}

    idx = int(film_index)
    name = _CLASS_NAME.get(material, material)
    if substrate_opaque is None:
        substrate_opaque = T is None
    base_cfg = _opaque_substrate(cfg) if substrate_opaque else copy.deepcopy(cfg)

    E = HC / data.wavelength
    Emin, Emax = float(E.min()), float(E.max())
    Egrid = np.linspace(Emin, Emax, 200)
    if thickness_guess:
        g = float(thickness_guess)
        thk_bounds = (max(0.1, g / 10.0), g * 10.0)
    else:
        thk_bounds = (0.1, 1000.0)

    is_lib = isinstance(base_cand.get('material_spec'), str)
    rep_b = None if is_lib else {
        'e1': float(base_cand.get('e1_offset', 2.0)),
        'fit_e1': bool(base_cand.get('fit_e1', True)),
        'oscs': copy.deepcopy(base_cand.get('oscillators') or []),
        'pole': copy.deepcopy(base_cand.get('pole')),
    }

    # 用基準候選算一次波長殘差分布（供補振盪器位置與 UV/IR 比例判斷）
    if is_lib:
        cur_cfg = _with_film(base_cfg, idx, base_cand['material_spec'], base_thk, True, thk_bounds)
    else:
        cur_cfg = _with_film(base_cfg, idx, quick_spec(rep_b), base_thk, bool(base_cand.get('fit_thickness', True)), thk_bounds)
    try:
        wl_arr, rms_wl = _wavelength_residual_profile(cur_cfg, data, T)
        order_wl = np.argsort(wl_arr)
        rms_s = rms_wl[order_wl]
        wl_s = wl_arr[order_wl]
        n_w = len(wl_s)
        q25 = max(1, n_w // 4)
        q50 = max(1, n_w // 2)
        q30 = max(1, (3 * n_w) // 10)
        uv_rms = float(np.mean(rms_s[:q25]))
        ir_rms_half = float(np.mean(rms_s[n_w - q50:]))
        ir_rms_30 = float(np.mean(rms_s[n_w - q30:]))
        uv_ratio = uv_rms / max(ir_rms_half, 1e-9)
        ir_ratio = ir_rms_30 / max(uv_rms, 1e-9)
        E_worst = float(np.clip(HC / float(wl_s[int(np.argmax(rms_s))]), Emin + 0.1, Emax + 0.5))
    except Exception as ex:
        _note_error('quick_extra_variants', ex, record=False)
        uv_ratio, ir_ratio, E_worst = 1.0, 1.0, 0.5 * (Emin + Emax)

    cands = []
    tested = []

    def _build_cand(label, r, *, rep_c, thk_c, fit_thk=True, film_idx_r=idx,
                    roughness=None, model_options=None, diagnostic=False, extra_note=None):
        if rep_c is None:
            t_out = float(r.params.get(f'L{film_idx_r}__thickness', thk_c))
            c = {'label': label, 'mse': float(r.mse), 'aic': _aic(r), 'n_param': int(r.n_param),
                 'max_corr': _max_corr_quick(r, film_idx_r), 'thickness': t_out, 'fit_thickness': fit_thk,
                 'e1_offset': None, 'fit_e1': False, 'oscillators': [], 'pole': None,
                 'material_spec': base_cand['material_spec'], 'min_e2': 0.0,
                 'fom90': r.params_fom90 or {},
                 'at_bounds': _at_bounds(r, {}, film_idx_r, thk_bounds if fit_thk else (0, np.inf))}
        else:
            spec = quick_spec(rep_c, fit=True)
            t_out, rep_out = _quick_read_back(r, film_idx_r, rep_c)
            t_out = t_out if t_out is not None else thk_c
            eps = _eps_of_rep(rep_out, Egrid)
            c = {'label': label, 'mse': float(r.mse), 'aic': _aic(r), 'n_param': int(r.n_param),
                 'max_corr': _max_corr_quick(r, film_idx_r), 'thickness': float(t_out), 'fit_thickness': fit_thk,
                 'e1_offset': rep_out['e1'], 'fit_e1': rep_out.get('fit_e1', True),
                 'oscillators': rep_out['oscs'], 'pole': rep_out['pole'],
                 'material_spec': quick_spec(rep_out, fit=False),
                 'min_e2': float(np.min(np.imag(eps))), 'fom90': r.params_fom90 or {},
                 'at_bounds': _at_bounds(r, spec, film_idx_r, thk_bounds if fit_thk else (0, np.inf))}
        c['file_sigma'] = data.sigma_psi is not None
        c['light'], c['reasons'] = _judge(c, thickness_guess, None, material)
        if extra_note:
            c['reasons'].append(extra_note)
        c['dAIC'] = float(c['aic'] - base_aic)
        _downgrade_by_daic(c, '基本模型')
        c['roughness'] = roughness
        c['model_options'] = model_options
        c['diagnostic'] = bool(diagnostic)
        c['extra'] = True
        c['better'] = bool(
            (not diagnostic)
            and c['min_e2'] >= -1e-3
            and c['light'] != 'red'
            and c['mse'] < 0.85 * base_mse
            and c['aic'] < base_aic - 4.0
        )
        return c

    # ---- 1. ＋ 表面粗糙層（50% 耦合 Bruggeman EMA，thk ≥ 5 nm 且 MSE > EXTRA_VARIANTS_MSE）----
    prev_mat = base_cfg['layers'][idx - 1].get('material') if idx > 0 else None
    has_rough_above = isinstance(prev_mat, dict) and str(prev_mat.get('model', '')).lower() == 'ema'
    if base_thk >= 5.0 and base_mse > EXTRA_VARIANTS_MSE and not has_rough_above:
        tested.append('表面粗糙層')
        say(f'{name}（背景）：試加 50% Bruggeman 表面粗糙層')
        try:
            r_hi = min(50.0, max(5.0, 0.5 * base_thk))
            rough_layer = {
                'name': '表面粗糙層',
                'thickness': min(2.0, 0.25 * base_thk),
                'coherent': True,
                'fit_thickness': True,
                'thickness_bounds': [0.0, r_hi],
                'material': {
                    'model': 'ema', 'ema_type': 'bruggeman',
                    'material_a': 'below', 'material_b': 'air',
                    'params': {'fraction': 0.5, 'depolarization': 1.0 / 3.0},
                    'fit': [], 'bounds': {'fraction': [0.0, 1.0], 'depolarization': [0.0, 1.0]},
                },
            }
            # Step 1：先固定膜層色散、只擬粗糙層厚度與主膜厚度
            c1 = copy.deepcopy(base_cfg)
            c1['layers'].insert(idx, copy.deepcopy(rough_layer))
            if is_lib:
                c1 = _with_film(c1, idx + 1, base_cand['material_spec'], base_thk, True, thk_bounds)
            else:
                c1 = _with_film(c1, idx + 1, quick_spec(rep_b, fit=False), base_thk, True, thk_bounds)
            r1 = _fit(c1, data, T, 20, compute_stats=False)
            rt1 = float(r1.params.get(f'L{idx}__thickness', 2.0))
            ft1 = float(r1.params.get(f'L{idx + 1}__thickness', base_thk))

            # Step 2：全部放開精修
            c2 = copy.deepcopy(base_cfg)
            rl2 = copy.deepcopy(rough_layer)
            rl2['thickness'] = max(0.05, min(rt1, r_hi - 0.05))
            c2['layers'].insert(idx, rl2)
            if is_lib:
                c2 = _with_film(c2, idx + 1, base_cand['material_spec'], ft1, True, thk_bounds)
            else:
                c2 = _with_film(c2, idx + 1, quick_spec(rep_b, fit=True), ft1, True, thk_bounds)
            r2 = _fit(c2, data, T, 40)
            rt2 = float(r2.params.get(f'L{idx}__thickness', rt1))
            rep_final = rep_b
            # 加入粗糙層後，原本硬湊粗糙度的多餘振盪器或 UV pole 振幅可能歸零（停在下限變紅燈）→ 去掉歸零項再微調
            if rep_b is not None:
                ft2, rep_out2 = _quick_read_back(r2, idx + 1, rep_b)
                lo_a, hi_a = QUICK_BOUNDS['amp']
                alive = [o for o in rep_out2['oscs']
                         if o['type'] == 'drude' or float(o.get('amp', 1.0)) > lo_a + _bound_tol(lo_a, hi_a, 'lo')]
                pole_dead = bool(rep_out2.get('pole')) and float(rep_out2['pole'].get('magnitude', 1.0)) <= 1e-4
                if (alive and len(alive) < len(rep_out2['oscs'])) or pole_dead:
                    rep_trim = {**rep_out2, 'oscs': alive or rep_out2['oscs'],
                                'pole': None if pole_dead else rep_out2.get('pole')}
                    c3 = copy.deepcopy(base_cfg)
                    rl3 = copy.deepcopy(rough_layer)
                    rl3['thickness'] = max(0.05, min(rt2, r_hi - 0.05))
                    c3['layers'].insert(idx, rl3)
                    c3 = _with_film(c3, idx + 1, quick_spec(rep_trim, fit=True),
                                    ft2 if ft2 is not None else ft1, True, thk_bounds)
                    r3 = _fit(c3, data, T, 35)
                    if r3.mse <= 1.05 * max(r2.mse, 1e-6):
                        r2, rep_final = r3, rep_trim
                        rt2 = float(r2.params.get(f'L{idx}__thickness', rt2))
            if rt2 > 0.05 or r2.mse < 0.95 * base_mse:
                cands.append(_build_cand(
                    f'{name}：＋ 表面粗糙層（{rt2:.2f} nm，50% Bruggeman）',
                    r2, rep_c=rep_final, thk_c=ft1, fit_thk=True, film_idx_r=idx + 1,
                    roughness={'thickness': rt2, 'fraction': 0.5, 'ema_type': 'bruggeman'},
                    extra_note=f'加入 50% void Bruggeman 粗糙層（厚度 {rt2:.2f} nm），與主膜即時連動',
                ))
        except Exception as ex:
            _note_error('quick_extra_variants', ex)
            say(f'{name}（背景）：表面粗糙層嘗試失敗 {ex}')

    # ---- 2. 欠擬合補 1 個關鍵振盪器（MSE > 3.0）----
    if base_mse > 3.0 and rep_b is not None:
        add_trials = []
        osc_types = {o['type'] for o in rep_b['oscs']}
        if material == 'metal':
            new_osc = {'type': 'lorentz', 'amp': 2.0, 'en': round(E_worst, 3), 'br': 1.0}
            add_trials.append((f'補 1 個 Lorentz（@ {E_worst:.2f} eV）',
                               {**rep_b, 'oscs': rep_b['oscs'] + [new_osc]}))
        elif material == 'semiconductor' and 'drude' not in osc_types:
            new_osc = {'type': 'drude', 'amp': 5.0, 'br': 0.5}
            add_trials.append(('補 1 個 Drude（TCO／高摻雜半導體）',
                               {**rep_b, 'oscs': [new_osc] + rep_b['oscs']}))
        elif material == 'insulator' and uv_ratio > 3.0 and 'tauc_lorentz' not in osc_types:
            eg_init = max(0.5, round(Emax - 1.0, 2))
            en_init = min(round(Emax + 0.8, 2), 8.0)
            new_osc = {'type': 'tauc_lorentz', 'amp': 40.0, 'en': en_init, 'br': 1.5, 'Eg': eg_init}
            add_trials.append(('補 1 個 UV Tauc-Lorentz（近 UV 吸收邊）',
                               {**rep_b, 'oscs': rep_b['oscs'] + [new_osc]}))
        for lab, rv in add_trials:
            tested.append(lab)
            say(f'{name}（背景）：試「{lab}」')
            try:
                rr = _fit(_with_film(base_cfg, idx, quick_spec(rv), base_thk, True, thk_bounds), data, T, 60)
                cands.append(_build_cand(f'{name}：{lab}', rr, rep_c=rv, thk_c=base_thk, fit_thk=True))
            except Exception as ex:
                _note_error('quick_extra_variants', ex)
                say(f'{name}（背景）：「{lab}」失敗 {ex}')

    # ---- 3. 進階診斷變體（MSE > 3.0）----
    if base_mse > 3.0:
        # 3a. 透明基板、未上傳 T、長波長殘差偏大 → 試開背面反射（即使預設為半無限厚，對常見透明基板以 1 mm 診斷）
        orig_sub = cfg['layers'][-1]
        sub_t = orig_sub.get('thickness')
        sub_finite = isinstance(sub_t, (int, float)) and np.isfinite(sub_t) and sub_t > 0
        sub_mat_name = str(orig_sub.get('material') or '').lower()
        sub_transparent = any(tok in sub_mat_name for tok in ('al2o3', 'sapphire', 'sio2', 'mgo', 'quartz', 'glass', 'bk7', 'caf2'))
        orig_back = (cfg.get('model_options') or {}).get('backside_reflections', 0)
        can_try_back = (sub_finite and not orig_sub.get('coherent', True)) or (not sub_finite and sub_transparent)
        if can_try_back and T is None and orig_back in (0, 0.0, '0', None) and ir_ratio > 1.5:
            tested.append('開啟背面反射')
            say(f'{name}（背景）：長波長殘差偏高，試開啟基板背面反射')
            try:
                cb = copy.deepcopy(cfg)
                if not sub_finite:
                    cb['layers'][-1]['thickness'] = 1e6
                    cb['layers'][-1]['coherent'] = False
                mo = cb.setdefault('model_options', {})
                mo['backside_reflections'] = 1.0
                mo['fit'] = list(dict.fromkeys(list(mo.get('fit') or []) + ['backside_reflections']))
                mo.setdefault('bounds', {})['backside_reflections'] = [0.0, 5.0]
                if is_lib:
                    cb = _with_film(cb, idx, base_cand['material_spec'], base_thk, True, thk_bounds)
                else:
                    cb = _with_film(cb, idx, quick_spec(rep_b), base_thk, True, thk_bounds)
                rb = _fit(cb, data, T, 40)
                nb = float(rb.params.get('MO__backside_reflections', 1.0))
                if nb > 0.05:
                    cand_b = _build_cand(
                        f'{name}：開啟背面反射（約 {nb:.2f} 次）',
                        rb, rep_c=rep_b, thk_c=base_thk, fit_thk=True,
                        model_options={'backside_reflections': round(nb, 3)},
                        extra_note=f'透明基板未載入 T 時，長波長可能收到背面反射（擬合值 {nb:.2f}）',
                    )
                    if not sub_finite:
                        cand_b['substrate_thickness_mm'] = 1.0
                    cands.append(cand_b)
            except Exception as ex:
                _note_error('quick_extra_variants', ex)
                say(f'{name}（背景）：背面反射嘗試失敗 {ex}')

        # 3b. 多角度 → 試放開 angle_offset（±1.5°，僅作診斷提示，不搶第一名）
        orig_fit_mo = list((base_cfg.get('model_options') or {}).get('fit') or [])
        if len(data.angles) >= 2 and 'angle_offset' not in orig_fit_mo:
            tested.append('角度偏移診斷')
            say(f'{name}（背景）：多角度診斷，試放開角度偏移（±1.5°）')
            try:
                ca = copy.deepcopy(base_cfg)
                mo = ca.setdefault('model_options', {})
                mo['angle_offset'] = 0.0
                mo['fit'] = list(dict.fromkeys(list(mo.get('fit') or []) + ['angle_offset']))
                mo.setdefault('bounds', {})['angle_offset'] = [-1.5, 1.5]
                if is_lib:
                    ca = _with_film(ca, idx, base_cand['material_spec'], base_thk, True, thk_bounds)
                else:
                    ca = _with_film(ca, idx, quick_spec(rep_b), base_thk, True, thk_bounds)
                ra = _fit(ca, data, T, 40)
                aoi = float(ra.params.get('MO__angle_offset', 0.0))
                if abs(aoi) > 0.05 and ra.mse < 0.9 * base_mse:
                    cands.append(_build_cand(
                        f'{name}：診斷——角度偏移 {aoi:+.2f}°',
                        ra, rep_c=rep_b, thk_c=base_thk, fit_thk=True,
                        model_options={'angle_offset': round(aoi, 4)},
                        diagnostic=True,
                        extra_note=f'僅作儀器入射角校正診斷（偏移 {aoi:+.2f}°）；確認非樣品傾斜前建議先檢查模型本身',
                    ))
            except Exception as ex:
                _note_error('quick_extra_variants', ex)
                say(f'{name}（背景）：角度偏移診斷失敗 {ex}')

    cands.sort(key=lambda c: (
        c['diagnostic'],
        c['min_e2'] < -1e-3,
        c['light'] == 'red',
        c['aic'],
    ))
    return {'candidates': cands, 'tested': tested, 'skipped': False, 'elapsed': time.time() - t0}
