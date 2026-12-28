"""
擬合引擎 (Fit Engine)

把 config (yaml) + 量測資料 → 跑 lmfit Levenberg-Marquardt（與 WVASE 一致）→ 結果

支援三種 fit 目標（對應 WVASE GenOsc 的 Fit e1/e2/Both）：
    both     — 直接擬合 Ψ, Δ, T（透過 TMM 正向計算，預設）
    e2_only  — 先 point-by-point 反推 ε，再擬合 ε2（KK consistent 模型，使用者習慣）
    e1_only  — 同上但 fit ε1

支援 WVASE-style weighting：
    sigma_psi, sigma_delta, sigma_T, angle_weights, wavelength_weights

MSE 公式（與 WVASE 對齊）：
    MSE = √(1/(2N-M) · Σ {[(Ψc-Ψm)/σΨ]² + [(Δc-Δm)/σΔ]²})
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml
import lmfit
from scipy.optimize import differential_evolution

from .io import (EllipsometryData, TransmissionData, align_transmission, grid_mismatch_note, fill_sigma_T,
                 read_reflection, read_transmission)
from .tmm_calc import Layer, calculate, invert_nk_pointbypoint
from .wvase_fit import (WVASE_FIT_DEFAULTS, wvase_lm, global_starts,
                        gauss_newton_inverse, numerical_jacobian, wvase_statistics,
                        adaptive_jacobian)
from .dispersion import (
    DispersionModel, create_dispersion, ema_ref_target, MaterialRangeWarning, NonPassiveWarning,
    GenOsc, TaucLorentz, Cauchy, Drude, Constant, EMA,
)


# =============================================================================
# 結果容器
# =============================================================================

@dataclass
class FitResult:
    """擬合結果"""
    success: bool
    message: str
    mse: float                       # WVASE-style MSE（可與 WVASE 直接比）
    chi_square: float                # lmfit χ²
    n_data: int
    n_param: int
    n_iter: int
    params: dict                     # {name: value}
    params_stderr: dict              # {name: stderr 或 None}

    # 重組後的層堆疊（含最佳化後的 material 物件）
    layers: list

    # 對比資料（給畫圖用）
    wavelength: np.ndarray
    angles: list
    psi_meas: np.ndarray
    delta_meas: np.ndarray
    T_meas: Optional[np.ndarray]
    psi_fit: np.ndarray
    delta_fit: np.ndarray
    T_fit: Optional[np.ndarray]

    target: str                      # 'both' / 'e2_only' / 'e1_only'

    # lmfit 原始物件（debug 用）
    _lmfit_result: Any = None

    # ---- WVASE Fit|Stats（Vol2 11-14/11-15）----
    mse0: float = float('nan')               # 擬合結果在 M = 0 時的 MSE（不是起點 MSE）
    mse_start: float = float('nan')          # 起始參數的 MSE（與 mse 同定義，可直接比較）
    params_fom90: Optional[dict] = None      # 90% confidence FOM = 1.65·MSE·√C_ii（WVASE 定義）
    params_stat90: Optional[dict] = None     # 統計誤差（90%）= 1.65·σ，σ 由只除以 σ 的殘差與擬合權重推算
    params_stat90_ar1: Optional[dict] = None # 同上，再加沿波長 AR(1) 殘差自相關修正（非 WVASE 定義，另列參考）
    params_stat90_hc3: Optional[dict] = None # 同上，HC3：每點用自己的殘差估變異數，不假設同組雜訊相同（非 WVASE 定義）
    correlation: Optional[np.ndarray] = None # 兩參數相關係數矩陣 S_jk
    corr_names: Optional[list] = None        # correlation 的參數順序
    stat_correlation: Optional[np.ndarray] = None  # sandwich 共變異數對應之相關矩陣
    params_undetermined: list = field(default_factory=list)  # 資料無法決定的參數（誤差為 NaN，不是 0）
    aic: float = float('nan')                # AIC（E 與 T 各自的雜訊尺度，見 fit_aic）
    # ---- Global fit / 引擎資訊 ----
    global_results: Optional[list] = None    # [(MSE, {name: value}), ...] 由小到大
    global_alternatives: list = field(default_factory=list)  # 參數明顯不同、MSE 相近的其他解（可能多解）
    engine: str = 'lmfit'
    stop_reason: str = ''
    polish_iter: int = 0          # wvase 引擎停下後用準確 Jacobian 精修接受的步數（非 WVASE，見 wvase_lm）
    depol_fit: Optional[np.ndarray] = None   # 模型 %Depol（(Nw, Nangle)）
    depol_meas: Optional[np.ndarray] = None
    # ---- 殘差自相關與物理邊界診斷 ----
    resid_lag1: float = float('nan')         # 沿波長方向 lag-1 殘差自相關（白雜訊≈0，系統誤差→1）
    resid_dw: float = float('nan')           # Durbin-Watson 統計量（白雜訊≈2，強正自相關→0）
    warnings: list = field(default_factory=list)


def residual_autocorrelation(r) -> tuple:
    """計算 1D 殘差序列的 (lag1_autocorr, durbin_watson)。

    白雜訊期望值：lag1 ≈ 0，DW ≈ 2；若存在模型結構性系統偏差，lag1 → +1 且 DW → 0。
    序列先扣平均（lag1 與 DW 用同一個置中後的分母）；NaN 缺口（被遮掉的點）不刪掉接起來，
    只用兩端都有值的相鄰點做 lag-1 乘積與差分，避免跨越缺口。
    """
    arr = np.asarray(r, dtype=float).ravel()
    fin = np.isfinite(arr)
    if fin.sum() < 3:
        return float('nan'), float('nan')
    c = np.where(fin, arr - float(np.mean(arr[fin])), 0.0)
    denom = float(np.dot(c[fin], c[fin]))
    pair = fin[:-1] & fin[1:]
    if denom <= 0.0 or not pair.any():
        return float('nan'), float('nan')
    lag1 = float(np.dot(c[:-1][pair], c[1:][pair]) / denom)
    d = (c[1:] - c[:-1])[pair]
    dw = float(np.dot(d, d) / denom)
    return lag1, dw


def check_material_warnings(layers: list, wavelength_nm) -> list:
    """在最終波長格點上重算每層材料一次，收集表格外推（MaterialRangeWarning）與非被動
    （NonPassiveWarning）提示，回傳不重複的訊息列表（給網頁、桌面版的「診斷警告」）。

    只看最終層堆疊，擬合過程中途試過的非被動參數不算。其他種類的 warning 照常發出。
    """
    import warnings as _w
    wl = np.asarray(wavelength_nm, dtype=float)
    msgs: list = []
    with _w.catch_warnings(record=True) as log:
        _w.simplefilter('always')
        for L in layers or []:
            mat = getattr(L, 'material', None)
            if mat is None or wl.size == 0:
                continue
            for fn in ('n_complex', 'n_complex_e'):
                f = getattr(mat, fn, None)
                if f is None:
                    continue
                try:
                    f(wl)
                except Exception:
                    pass
    for rec in log:
        if issubclass(rec.category, (MaterialRangeWarning, NonPassiveWarning)):
            m = str(rec.message)
            if m not in msgs:
                msgs.append(m)
        else:
            _w.warn_explicit(rec.message, rec.category, rec.filename, rec.lineno)
    return msgs


def check_tauc_lorentz_bounds(layers: list) -> list:
    """檢查擬合後層堆疊中的 Tauc-Lorentz 參數是否違反 WVASE 物理區間（Eg < E0、C < 2·E0）。

    不介入 LM 殘差（避免破壞收斂與 Jacobian 方向），改以非侵入式後置診斷回報。
    """
    diags = []
    for li, ly in enumerate(layers or []):
        mat = getattr(ly, 'material', None)
        lname = getattr(ly, 'name', f'layer[{li}]')
        if isinstance(mat, GenOsc):
            for oi, osc in enumerate(getattr(mat, 'oscillators', []) or []):
                if getattr(osc, 'type', None) != 'tauc_lorentz':
                    continue
                e0 = float(getattr(osc, 'en', 0.0))
                c = float(getattr(osc, 'br', 0.0))
                eg = getattr(osc, 'Eg', None)
                eg = float(mat.Egap if eg is None else eg)
                if e0 > 0.0:
                    if eg >= e0:
                        diags.append(
                            f"{lname} oscillators[{oi}] (Tauc-Lorentz): Eg ({eg:.4g} eV) >= E0 ({e0:.4g} eV)，超出 WVASE 允許範圍（ε2 在 Eg 以下為 0）"
                        )
                    if c >= 2.0 * e0:
                        diags.append(
                            f"{lname} oscillators[{oi}] (Tauc-Lorentz): C ({c:.4g} eV) >= 2·E0 ({2.0 * e0:.4g} eV)，計算時 C 被夾到 2·E0，C 沒有作用"
                        )
        elif isinstance(mat, TaucLorentz):
            for oi, osc in enumerate(getattr(mat, 'oscillators', []) or []):
                e0 = float(osc.get('E0', 0.0))
                c = float(osc.get('C', osc.get('gamma', 0.5)))
                eg = float(osc.get('Eg', mat.Eg))
                if e0 > 0.0:
                    if eg >= e0:
                        diags.append(
                            f"{lname} oscillators[{oi}] (Tauc-Lorentz): Eg ({eg:.4g} eV) >= E0 ({e0:.4g} eV)，超出 WVASE 允許範圍（ε2 在 Eg 以下為 0）"
                        )
                    if c >= 2.0 * e0:
                        diags.append(
                            f"{lname} oscillators[{oi}] (Tauc-Lorentz): C ({c:.4g} eV) >= 2·E0 ({2.0 * e0:.4g} eV)，計算時 C 被夾到 2·E0，C 沒有作用"
                        )
    return diags


def check_substrate_material(config: dict) -> list:
    """基板選 'Al2O3' 時提醒：materials/Al2O3.csv 是非晶 Al₂O₃ 薄膜（Boidin 2016，n≈1.69 @500 nm），
    不是單晶藍寶石（n_o≈1.774）。拿它當藍寶石基板，70° 的 Ψ 會偏約 1.5–1.8°、T 偏約 2%。"""
    layers = (config or {}).get('layers') or []
    if not layers:
        return []
    mat = layers[-1].get('material') if isinstance(layers[-1], dict) else None
    if isinstance(mat, str) and mat.strip().lower() == 'al2o3':
        return ["Substrate 'Al2O3' uses amorphous thin-film alumina data (Boidin 2016, n≈1.69), "
                "not single-crystal sapphire (n_o≈1.774); for sapphire use 'sapphire' / "
                "'Sapphire_o_Sellmeier' (or 'sapphire_uniaxial' for c-cut)."]
    return []


ACTIVE_BOUND_REL = 1e-4   # 邊界判定容差（相對於上下限跨度）


def active_bound_tol(v: float, lo: float, hi: float) -> dict:
    """參數「停在邊界」的容差。

    wvase 引擎的 fraction-to-boundary 規則每步只走到離界距離的 90%，收斂時常停在離界
    約 1e-6–1e-5·span 處（例：γ = 9.999977，上限 10），舊的 1e-6·span 會漏標。改成 1e-4·span；
    下限是 0 且跨度很大時（例如 amp 0–1e4）最多 1e-3，免得把小而合法的值當成碰界
    （同 autofit._bound_tol）。沒有有限跨度時用 1e-6·max(1, |v|)。
    界不是 0 時，容差另外不超過 0.1·max(|v|, |界|)：WVASE 式的寬範圍（例如 ρ 1e-9–1000 Ω·cm、
    跨度 1e3）用 1e-4·span = 0.1 會把 ρ = 1e-4 當成停在下限。
    """
    v = float(v)
    base = 1e-6 * max(1.0, abs(v))
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return {'lo': base, 'hi': base}
    t = max(ACTIVE_BOUND_REL * abs(hi - lo), base)

    def cap(b):
        return max(0.1 * max(abs(v), abs(b)), base)
    return {'lo': min(t, 1e-3) if lo == 0.0 else min(t, cap(lo)),
            'hi': t if hi == 0.0 else min(t, cap(hi))}


def check_active_bounds(params_fit: lmfit.Parameters) -> list:
    """檢查擬合參數是否停在上下限邊界（active bound），回傳診斷警告清單。"""
    diags = []
    for name, p in params_fit.items():
        if not getattr(p, 'vary', False):
            continue
        v = float(p.value)
        lo, hi = p.min, p.max
        tol = active_bound_tol(v, lo, hi)
        if np.isfinite(lo) and abs(v - lo) <= tol['lo']:
            diags.append(f"Parameter '{name}' hit lower bound ({lo:g})")
        elif np.isfinite(hi) and abs(v - hi) <= tol['hi']:
            diags.append(f"Parameter '{name}' hit upper bound ({hi:g})")
    return diags


# =============================================================================
# 參數路徑展開（處理 [*] 萬用字元）
# =============================================================================

def _expand_param_paths(paths: list, params_dict: dict) -> list:
    """展開含 [*] 的參數路徑

    範例：
        'lorentz[*].A' + lorentz 有 2 個振盪器 → ['lorentz[0].A', 'lorentz[1].A']
    """
    expanded = []
    for p in paths:
        if '[*]' in p:
            list_obj = _resolve_path(params_dict, p.split('[*]')[0])
            if not isinstance(list_obj, list):
                raise ValueError(f'[*] 用在非 list 欄位: {p}')
            for i in range(len(list_obj)):
                expanded.append(p.replace('[*]', f'[{i}]', 1))
        else:
            expanded.append(p)
    return expanded


def _resolve_path(obj, path: str):
    """跟隨 dot/bracket 路徑取值
       'drude.omega_p'    → obj['drude']['omega_p']
       'lorentz[0].A'     → obj['lorentz'][0]['A']
    """
    cur = obj
    tokens = _tokenize_path(path)
    for tok in tokens:
        if isinstance(tok, int):
            cur = cur[tok]
        else:
            cur = cur[tok]
    return cur


def _set_path(obj, path: str, value):
    """設定路徑值（in-place）"""
    tokens = _tokenize_path(path)
    cur = obj
    for tok in tokens[:-1]:
        cur = cur[tok]
    cur[tokens[-1]] = value


def _tokenize_path(path: str) -> list:
    """'lorentz[0].A' → ['lorentz', 0, 'A']"""
    tokens = []
    for part in path.split('.'):
        # 處理 lorentz[0] 之類
        while '[' in part:
            base, rest = part.split('[', 1)
            idx_str, after = rest.split(']', 1)
            if base:
                tokens.append(base)
                base = ''
            tokens.append(int(idx_str))
            part = after
        if part:
            tokens.append(part)
    return tokens


def _param_name(layer_idx: int, path: str) -> str:
    """把 path 變成 lmfit 合法的參數名

        layer1 + 'drude.omega_p'  → 'L1__drude__omega_p'
        layer1 + 'lorentz[0].A'   → 'L1__lorentz_0__A'
    """
    s = path.replace('[', '_').replace(']', '').replace('.', '__')
    return f'L{layer_idx}__{s}'


# =============================================================================
# 從 config 建立 lmfit Parameters
# =============================================================================

def build_lmfit_parameters(config: dict) -> tuple[lmfit.Parameters, dict]:
    """掃描 config['layers']，產生 lmfit.Parameters 與 mapping

    Returns
    -------
    params : lmfit.Parameters
    mapping : dict
        { lmfit_name: (layer_idx, path_in_material_params) }
        path = None 表示這是厚度參數
    """
    params = lmfit.Parameters()
    mapping = {}

    for li, layer in enumerate(config['layers']):
        # ---- thickness ----
        if layer.get('fit_thickness', False):
            tname = f'L{li}__thickness'
            t = float(layer['thickness'])
            bounds = layer.get('thickness_bounds', [None, None])
            lo = 0.0 if bounds[0] is None else max(float(bounds[0]), 0.0)   # 厚度不可為負
            params.add(tname, value=t,
                       min=lo,
                       max=bounds[1] if bounds[1] is not None else np.inf,
                       vary=True)
            mapping[tname] = (li, None)   # None = thickness

        # ---- material params ----
        mat = layer.get('material')
        if not isinstance(mat, dict):
            continue        # 內建材料字串，無 fittable param

        fit_paths = mat.get('fit', [])
        if not fit_paths:
            continue

        material_params = mat.get('params', {})
        expanded = _expand_param_paths(fit_paths, material_params)

        bounds_cfg = mat.get('bounds', {})
        for path in expanded:
            value = _resolve_path(material_params, path)
            pname = _param_name(li, path)

            # 找對應 bounds（先找展開後的精確 path，再找含 [*] 的通用 path）
            b = bounds_cfg.get(path)
            if b is None:
                for bp, bv in bounds_cfg.items():
                    if '[*]' in bp:
                        if _matches_wildcard(path, bp):
                            b = bv
                            break
            b = b or [None, None]

            params.add(pname, value=float(value),
                       min=b[0] if b[0] is not None else -np.inf,
                       max=b[1] if b[1] is not None else np.inf,
                       vary=True)
            mapping[pname] = (li, path)

    return params, mapping


def _matches_wildcard(concrete: str, pattern: str) -> bool:
    """'lorentz[0].A' 是否符合 'lorentz[*].A'"""
    import re
    regex = pattern.replace('[*]', r'\[\d+\]').replace('.', r'\.')
    return re.fullmatch(regex, concrete) is not None


# =============================================================================
# 從 lmfit Parameters 還原 Layer 列表
# =============================================================================

def _ema_deps(config: dict) -> dict[int, list[tuple[str, int]]]:
    """掃描每層的 EMA 耦合依賴：{li: [('material_a', target_idx), ...]}"""
    layers = config['layers']
    n = len(layers)
    deps: dict[int, list[tuple[str, int]]] = {}
    for li, ld in enumerate(layers):
        mat = ld.get('material')
        if not isinstance(mat, dict) or str(mat.get('model', '')).lower() != 'ema':
            continue
        pairs = []
        for field_name in ('material_a', 'material_b'):
            target = ema_ref_target(mat.get(field_name, 'air'), li, n)
            if target is not None:
                pairs.append((field_name, target))
        if pairs:
            deps[li] = pairs
    return deps


def _topo_order(n_layers: int, deps: dict[int, list[tuple[str, int]]]) -> list[int]:
    """依 EMA 耦合依賴排序：被參照的層先建立；偵測循環參照"""
    state = [0] * n_layers   # 0=未訪、1=訪問中、2=已完成
    order: list[int] = []

    def visit(i: int):
        if state[i] == 2:
            return
        if state[i] == 1:
            raise ValueError(f'EMA 耦合層形成循環參照（L{i}）')
        state[i] = 1
        for _, target in deps.get(i, ()):
            visit(target)
        state[i] = 2
        order.append(i)

    for idx in range(n_layers):
        visit(idx)
    return order


def material_fit_layers(mapping: dict, config: Optional[dict] = None) -> set:
    """哪些層的材料參數在 fit（或經由 EMA 耦合到動態層，需要隨迭代更新）"""
    dynamic = {li for (li, path) in mapping.values() if path is not None}
    if config is None:
        return dynamic
    deps = _ema_deps(config)
    changed = True
    while changed:
        changed = False
        for li, pairs in deps.items():
            if li not in dynamic and any(target in dynamic for _, target in pairs):
                dynamic.add(li)
                changed = True
    return dynamic


def build_static_materials(config: dict, mapping: dict) -> dict:
    """預先建好「材料參數不擬合、且未耦合到動態層」的材料物件（只建一次，可快取 nk）

    回傳 {layer_idx: DispersionModel}，並把物件標記 cache_nk=True。
    """
    dynamic = material_fit_layers(mapping, config)
    deps = _ema_deps(config)
    layers = config['layers']
    n = len(layers)
    static: dict[int, DispersionModel] = {}
    for li in _topo_order(n, deps):
        if li in dynamic:
            continue
        ld = layers[li]
        resolver = (lambda ref, i=li: static[ema_ref_target(ref, i, n)]) if li in deps else None
        mat = create_dispersion(ld['material'], layer_resolver=resolver)
        try:
            mat.cache_nk = True
        except AttributeError:
            pass
        static[li] = mat
    return static


def _bind_direct_setter(mat: DispersionModel, path: str):
    """嘗試把材料參數路徑綁定為 (target_obj, attr_name)，成功就能就地 setattr 而不重建材料"""
    tokens = _tokenize_path(path)
    if isinstance(mat, GenOsc):
        if tokens == ['e1_offset']:
            return (mat, 'e1_offset')
        if tokens == ['egap']:
            return (mat, 'Egap')
        if (len(tokens) == 3 and tokens[0] == 'oscillators'
                and isinstance(tokens[1], int) and isinstance(tokens[2], str)):
            j = tokens[1]
            if 0 <= j < len(mat.oscillators) and hasattr(mat.oscillators[j], tokens[2]):
                return (mat.oscillators[j], tokens[2])
        if (len(tokens) == 3 and tokens[0] == 'poles'
                and tokens[1] in ('uv', 'ir') and isinstance(tokens[2], str)):
            pole = mat.uv_pole if tokens[1] == 'uv' else mat.ir_pole
            if pole is not None and hasattr(pole, tokens[2]):
                return (pole, tokens[2])
        return None
    if isinstance(mat, EMA):
        if len(tokens) == 1 and tokens[0] in ('fraction', 'depolarization'):
            return (mat, tokens[0])
        return None
    if isinstance(mat, (Constant, Cauchy, Drude)):
        if len(tokens) == 1 and isinstance(tokens[0], str) and hasattr(mat, tokens[0]):
            return (mat, tokens[0])
    return None


class _LayerUpdater:
    """免 deepcopy 的就地層堆疊更新器（供 Fitter 熱迴圈重複使用）

    - 靜態材料層直接沿用 static_materials，厚度變更只改 Layer.thickness_nm。
    - 動態材料層若所有擬合路徑皆可綁定至模型屬性（GenOsc / EMA / Constant / Cauchy / Drude），
      每次殘差評估只做就地 setattr，免 deepcopy 也免重建 DispersionModel。
    - 耦合 EMA 層直接持有目標層的 DispersionModel 參照，底層就地更新時自動連動；
      若目標層走重建路徑，重建後亦同步刷新 EMA 的成分參照。
    - 其他動態模型保留一份工作用 dict 並預解析路徑容器，免 deepcopy 與重複字串解析，
      更新數值後再呼叫 create_dispersion。
    """

    def __init__(self, config: dict, mapping: dict, static_materials: dict):
        layers_cfg = config['layers']
        n = len(layers_cfg)
        deps = _ema_deps(config)
        self._deps = deps
        self._topo = _topo_order(n, deps)
        self._layers: list[Optional[Layer]] = [None] * n
        self._thk_bindings: list[tuple[str, Layer]] = []
        self._attr_bindings: list[tuple[str, Any, str, int]] = []
        self._dict_bindings: list[tuple[str, Any, Any, int]] = []
        self._rebuild_layers: list[tuple[int, Layer, dict]] = []
        self._ema_links: list[tuple[EMA, str, Layer]] = []
        self._last_mat_vals: dict[str, float] = {}

        per_layer_paths: dict[int, list[tuple[str, str]]] = {}
        for pname, (li, path) in mapping.items():
            if path is not None:
                per_layer_paths.setdefault(li, []).append((pname, path))

        rebuilt_indices: set[int] = set()
        for li in self._topo:
            ld = layers_cfg[li]
            thk = ld['thickness']
            if isinstance(thk, str) and thk.lower() == 'infinite':
                thk = np.inf
            if li in static_materials:
                mat = static_materials[li]
                layer = Layer(
                    name=ld.get('name', f'layer{li}'),
                    material=mat,
                    thickness_nm=float(thk),
                    coherent=ld.get('coherent', True),
                )
                self._layers[li] = layer
                continue

            work_ld = copy.deepcopy(ld)
            resolver = (lambda ref, i=li: self._layers[ema_ref_target(ref, i, n)].material) if li in deps else None
            mat = create_dispersion(work_ld['material'], layer_resolver=resolver)
            mat._nk_memo = None
            layer = Layer(
                name=work_ld.get('name', f'layer{li}'),
                material=mat,
                thickness_nm=float(thk),
                coherent=work_ld.get('coherent', True),
            )
            self._layers[li] = layer

            if isinstance(mat, EMA) and li in deps:
                for field_name, target in deps[li]:
                    if target in rebuilt_indices:
                        self._ema_links.append((mat, field_name, self._layers[target]))

            pitems = per_layer_paths.get(li, [])
            bound = [(pname, _bind_direct_setter(mat, path)) for pname, path in pitems]
            if bound and all(b is not None for _, b in bound):
                for pname, (obj, attr) in bound:
                    self._attr_bindings.append((pname, obj, attr, li))
            elif pitems:
                pdict = work_ld['material']['params']
                for pname, path in pitems:
                    tokens = _tokenize_path(path)
                    cur = pdict
                    for tok in tokens[:-1]:
                        cur = cur[tok]
                    self._dict_bindings.append((pname, cur, tokens[-1], li))
                self._rebuild_layers.append((li, layer, work_ld['material']))
                rebuilt_indices.add(li)

        for pname, (li, path) in mapping.items():
            if path is None:
                self._thk_bindings.append((pname, self._layers[li]))

    def update(self, params: lmfit.Parameters) -> list[Layer]:
        for pname, layer in self._thk_bindings:
            layer.thickness_nm = float(params[pname].value)
        dirty: set[int] = set()
        last = self._last_mat_vals
        for pname, obj, attr, li in self._attr_bindings:
            val = float(params[pname].value)
            if last.get(pname) != val or pname not in last:
                setattr(obj, attr, val)
                last[pname] = val
                dirty.add(li)
        if self._rebuild_layers:
            for pname, container, key, li in self._dict_bindings:
                val = float(params[pname].value)
                if last.get(pname) != val or pname not in last:
                    container[key] = val
                    last[pname] = val
                    dirty.add(li)
            if dirty:
                for li, layer, mat_spec in self._rebuild_layers:
                    if li in dirty:
                        mat = create_dispersion(mat_spec)
                        mat._nk_memo = None
                        layer.material = mat
                for ema_obj, field_name, target_layer in self._ema_links:
                    setattr(ema_obj, field_name, target_layer.material)
        if dirty:
            for li in self._topo:
                if li not in dirty and li in self._deps:
                    if any(target in dirty for _, target in self._deps[li]):
                        dirty.add(li)
            for li in dirty:
                mat = self._layers[li].material
                if hasattr(mat, '_nk_memo'):
                    mat._nk_memo = None
        return self._layers


def build_layers_from_params(config: dict, params: lmfit.Parameters,
                             mapping: dict,
                             static_materials: Optional[dict] = None) -> list[Layer]:
    """套用 lmfit 當前參數值到 config 上，重建 Layer 物件列表

    static_materials : {layer_idx: DispersionModel}，給定時這些層直接沿用材料物件，
        只有材料參數在 fit（或耦合到動態層）的層才會 deepcopy + 重建（省時，且讓 nk 快取有效）。
    """
    static_materials = static_materials or {}
    layers_cfg = config['layers']
    n = len(layers_cfg)
    deps = _ema_deps(config)
    layer_dicts = []
    for li, ld in enumerate(layers_cfg):
        if li in static_materials:
            layer_dicts.append(dict(ld))            # 淺拷貝：只會改 thickness
        else:
            layer_dicts.append(copy.deepcopy(ld))

    # 寫回 params 到 layer_dicts
    for pname, (li, path) in mapping.items():
        val = params[pname].value
        if path is None:
            layer_dicts[li]['thickness'] = val
        else:
            _set_path(layer_dicts[li]['material']['params'], path, val)

    # 依耦合依賴順序建 Layer 物件
    layers: list[Optional[Layer]] = [None] * n
    for li in _topo_order(n, deps):
        ld = layer_dicts[li]
        if li in static_materials:
            material = static_materials[li]
        else:
            resolver = (lambda ref, i=li: layers[ema_ref_target(ref, i, n)].material) if li in deps else None
            material = create_dispersion(ld['material'], layer_resolver=resolver)
        thickness = ld['thickness']
        if isinstance(thickness, str) and thickness.lower() == 'infinite':
            thickness = np.inf
        layers[li] = Layer(
            name=ld.get('name', f'layer{li}'),
            material=material,
            thickness_nm=float(thickness),
            coherent=ld.get('coherent', True),
        )
    return layers


# =============================================================================
# Δ 殘差（處理 ±180° wrap）
# =============================================================================

def parse_backside_options(config: dict) -> dict:
    """讀 config['model_options'] 的背面修正設定（對應 WVASE Model|Options）

        model_options:
          backside_reflections: 0      # 收進偵測器的背面光束數（可分數；0 = WVASE 預設 'E' 型，不含背面）
          first_reflection: 1.0        # 主光束收集比例（WVASE 1stRefl，0–1）
    """
    mo = config.get('model_options', {}) or {}
    n_back = mo.get('backside_reflections', 0.0)
    if isinstance(n_back, str):
        n_back = np.inf if n_back.strip().lower() in ('inf', 'infinite', 'all') else float(n_back)
    return {'n_reflections': float(n_back),
            'first_reflection': float(mo.get('first_reflection', 1.0))}


# 可擬合的 Model|Options 參數（lmfit 名稱前綴 MO__）
MODEL_OPTION_DEFAULTS = {
    'angle_offset': 0.0,            # AOI 偏移（度），WVASE 的 Angle0 類參數；計算用 AOI = 名目 + offset
    'backside_reflections': 0.0,    # WVASE # of backside reflections
    'first_reflection': 1.0,        # WVASE 1stRefl
    'thickness_nonuniformity': 0.0, # WVASE ThkUni（%）
    'bandwidth': 0.0,               # WVASE BndWdth（nm）
    'angle_spread': 0.0,            # WVASE AngSprd（度）
}


def _mo_value(v):
    if isinstance(v, str):
        return np.inf if v.strip().lower() in ('inf', 'infinite', 'all') else float(v)
    return float(v)


def build_model_option_parameters(config: dict, params: lmfit.Parameters) -> list:
    """把 model_options.fit 列出的項目加進 lmfit Parameters（名稱 MO__<key>）

        model_options:
          angle_offset: 0.0
          fit: [angle_offset]
          bounds: {angle_offset: [-2, 2]}
    """
    mo = config.get('model_options', {}) or {}
    names = []
    bounds = mo.get('bounds', {}) or {}
    for key in mo.get('fit', []) or []:
        if key not in MODEL_OPTION_DEFAULTS:
            raise ValueError(f'model_options.fit 不支援 {key}（可用：{list(MODEL_OPTION_DEFAULTS)}）')
        val = _mo_value(mo.get(key, MODEL_OPTION_DEFAULTS[key]))
        if not np.isfinite(val):
            raise ValueError(f'model_options.{key} = inf 時不能擬合，請給有限初始值')
        b = bounds.get(key, [None, None])
        params.add(f'MO__{key}', value=val,
                   min=b[0] if b[0] is not None else -np.inf,
                   max=b[1] if b[1] is not None else np.inf, vary=True)
        names.append(f'MO__{key}')
    return names


def model_option_values(config: dict, params=None) -> dict:
    """目前的 model options 值（params 中有 MO__ 參數時以其為準）"""
    mo = config.get('model_options', {}) or {}
    out = {k: _mo_value(mo.get(k, d)) for k, d in MODEL_OPTION_DEFAULTS.items()}
    if params is not None:
        for k in out:
            name = f'MO__{k}'
            if name in params:
                out[k] = float(params[name].value)
    return out


def _delta_residual(delta_calc, delta_meas, unwrap: bool = True):
    """Δ 殘差：unwrap 後再相減，避免 179° vs -179° 看起來差 358°"""
    if unwrap:
        diff = ((delta_calc - delta_meas + 180) % 360) - 180
    else:
        diff = delta_calc - delta_meas
    return diff


_SINCOS_KNEE = np.pi / 18   # |Δc−Δm| ≤ 10°：sin_cos 殘差的大小 = 弧長，和回報 MSE 完全一致


def _sincos_magnitude(w):
    """sin_cos 殘差的大小 g(w)（w 為弧度、已 wrap 到 [−π, π]）

    |w| ≤ 10°：g = w。|w| > 10°：g = sgn(w)·[w0 + A·sin((|w|−w0)·π / (2(π−w0)))]，
    A = 2(π−w0)/π，使 g 與 g' 在 10° 連續、g'(±π) = 0（w0 = 0 時就是舊版的弦長 2·sin(w/2)）。
    """
    w0 = _SINCOS_KNEE
    a = np.abs(w)
    amp = 2.0 * (np.pi - w0) / np.pi
    tail = w0 + amp * np.sin((a - w0) * np.pi / (2.0 * (np.pi - w0)))
    return np.where(a <= w0, w, np.sign(w) * tail)


def _rt_dofs(n_E: int, n_T: int, nvarys: int, split_m: bool) -> tuple:
    """(dof_E, dof_T, dof_tot)。split_m=False：WVASE 定義，兩組各扣完整 M；
    split_m=True：M 依點數比例分攤（dof_E + dof_T = N − M），N_T 接近 M 時 T 權重不會暴增。"""
    n_tot = n_E + n_T
    dof_tot = max(n_tot - nvarys, 1)
    if split_m and n_tot > 0:
        dof_E = max(n_E - nvarys * n_E / n_tot, 1.0)
        dof_T = max(n_T - nvarys * n_T / n_tot, 1.0)
    else:
        dof_E = max(n_E - nvarys, 1)
        dof_T = max(n_T - nvarys, 1)
    return dof_E, dof_T, dof_tot


class _DEObjective:
    """DE 用的純量目標 Σr²（模組層級類別才能被多程序 pickle）"""

    def __init__(self, fitter, base, names, residual_fn):
        self.fitter, self.base, self.names, self.residual_fn = fitter, base, names, residual_fn

    def __call__(self, x):
        r = np.asarray(self.residual_fn(self.fitter._to_params(self.base, self.names, x)), dtype=float)
        s = float(np.sum(r * r))
        return s if np.isfinite(s) else 1e300


def fix_param_at(param, value: float) -> None:
    """把參數固定在 value（Uniqueness Fit／thickness_scan 用）

    lmfit 的 Parameter.set(value=) 會把值靜默夾到 [min, max]，掃描點超出 bounds 時
    所有超界點都變成同一個邊界值、MSE 曲線變平。固定參數不再受 bounds 約束，
    所以先把 bounds 放寬到包含 value 再設值。
    """
    v = float(value)
    lo = param.min if np.isfinite(param.min) and param.min <= v else -np.inf
    hi = param.max if np.isfinite(param.max) and param.max >= v else np.inf
    param.set(min=lo, max=hi)
    param.set(value=v, vary=False)


def _combine_rt_residuals(r_E: np.ndarray, r_T: Optional[np.ndarray],
                          nvarys: int, n_E: Optional[int] = None,
                          split_m: bool = False) -> np.ndarray:
    """把橢偏與穿透殘差依自由度正規化合併，使 ‖r‖² / max(N_tot − M, 1) = MSE_E² + MSE_T²。

    依 WVASE 手冊 Vol2 eq. 11.22–11.24：MSE_total² = MSE_E² + MSE_T²，
    其中 MSE_E² 以 1/(N_E − M)、MSE_T² 以 1/(N_T − M) 正規化。
    - 無有效 T 點時原樣回傳 r_E；
    - 有 T 時 r_E 乘 √(dof_tot / dof_E)、r_T 乘 √(dof_tot / dof_T)，
      兩者相對權重即 (1/√dof_E) : (1/√dof_T)。
    - split_m=False（預設）：WVASE 定義，Fit|Stats（FOM）與 profile_likelihood 用，
      尺度和回報的 MSE 完全一致。
    - split_m=True：最佳化器的目標函數。WVASE 定義兩組各扣一次完整 M，N_T 接近 M 時
      dof_T 被夾到 1、T 權重暴增；這裡改成 M 依點數比例分攤（dof_E + dof_T = N − M）。
      回報的 MSE 仍一律用 WVASE 定義（_compute_wvase_mse）。
    - n_E：橢偏的「資料點數」N_E（Ψ、Δ 各算一點，有 %Depol 再加）。預設 r_E.size；
      sin_cos 模式一個 Δ 拆成 sin、cos 兩個分量，r_E.size 比 N_E 多 N，要另外傳 n_E，
      否則 MSE_E 會變成以 3N−M 正規化，和回報的 MSE（2N−M）不同。
    """
    if r_T is None or r_T.size == 0:
        return r_E
    nE = int(r_E.size if n_E is None else n_E)
    dof_E, dof_T, dof_tot = _rt_dofs(nE, int(r_T.size), nvarys, split_m)
    return np.concatenate([
        r_E * np.sqrt(dof_tot / dof_E),
        r_T * np.sqrt(dof_tot / dof_T),
    ])


def _combine_stat_parts(u_E, a_E, u_T, a_T, nvarys: int):
    """把統計誤差用的殘差／權重合併成 (u, a, group)。

    u：只除以 σ 的殘差（Ψ、Δ wrap、%Depol、T），不含任何權重；
    a：最佳化器實際用在每一點的振幅權重（角度／波長權重、T_weight，以及有 T 時
       _combine_rt_residuals(split_m=True) 的 √(dof_tot/dof_E)、√(dof_tot/dof_T)）；
    group：0 = 橢偏、1 = T，用來各自估計雜訊變異數。
    """
    if u_T is None or u_T.size == 0:
        return u_E, a_E, np.zeros(u_E.size, dtype=int)
    dof_E, dof_T, dof_tot = _rt_dofs(int(u_E.size), int(u_T.size), nvarys, split_m=True)
    return (np.concatenate([u_E, u_T]),
            np.concatenate([a_E * np.sqrt(dof_tot / dof_E), a_T * np.sqrt(dof_tot / dof_T)]),
            np.concatenate([np.zeros(u_E.size, dtype=int), np.ones(u_T.size, dtype=int)]))


def fit_aic(groups, n_param: int) -> float:
    """AIC = Σ_g N_g·ln(RSS_g / N_g) + 2k，每組資料（橢偏 E、穿透 T）各有自己的雜訊尺度

    groups：[(N_g, RSS_g), ...]，RSS_g = Σ [(c−m)/σ]²（與回報 MSE 同一殘差，不含使用者權重；
    T 的 T_weight 只讓 ln RSS_T 多一個常數，比較同一份資料的模型時抵銷）。
    每組的變異數尺度未知、各自以最大概似估計（σ_g² = RSS_g/N_g），所以多一個不改善擬合的參數
    AIC 剛好 +2。只有一組時等於舊式 N·ln(RSS/N) + 2k（RSS = MSE²·(N−k)）。

    舊式把 R+T 的 RSS 寫成 (MSE_E² + MSE_T²)·(N−k)，兩組各除以自己的 N−k：
    T 只有一百多點時，每個參數的有效懲罰約 5–6（不是 2），自動剪枝會過度偏好少參數。
    """
    total = 0.0
    n_all = 0
    for n_g, rss_g in groups:
        n_g = int(n_g)
        if n_g <= 0:
            continue
        rss_g = float(rss_g)
        if not np.isfinite(rss_g):
            return float('inf')
        total += n_g * np.log(max(rss_g, 1e-300) / n_g)
        n_all += n_g
    if n_all == 0:
        return float('inf')
    return float(total + 2 * int(n_param))


AR1_RHO_MAX = 0.95   # 自相關修正時 ρ 的上限（ρ → 1 時修正因子發散）


def ar1_rho_unbiased(r) -> float:
    """沿波長殘差的 AR(1) ρ，扣掉樣本 lag-1 自相關的小樣本偏差

    樣本 lag-1 自相關（先扣平均）對 AR(1) 序列偏低：E[ρ̂] ≈ ρ − (1 + 3ρ)/n
    （Kendall 1954, Biometrika 41, 403；Marriott & Pope 1954, Biometrika 41, 390）。
    反解得 ρ ≈ (n·ρ̂ + 1)/(n − 3)。沒修正時 ρ = 0.7、n = 171 的 ρ̂ 約 0.68，
    修正因子 √((1+ρ)/(1−ρ)) 少約 4%，Monte Carlo 覆蓋率偏低。
    """
    arr = np.asarray(r, dtype=float)
    n = int(np.isfinite(arr).sum())
    rho = residual_autocorrelation(arr)[0]
    if not np.isfinite(rho) or n <= 4:
        return rho
    return float((n * rho + 1.0) / (n - 3.0))


def _ar1_apply(X: np.ndarray, rho: float) -> np.ndarray:
    """回傳 R·X，R_ij = ρ^|i−j|（AR(1) 相關矩陣），O(n) 前後向遞迴，不建 n×n 矩陣"""
    if rho == 0.0 or X.shape[0] < 2:
        return X.copy()
    f = np.empty_like(X)
    b = np.empty_like(X)
    f[0] = X[0]
    for t in range(1, X.shape[0]):
        f[t] = X[t] + rho * f[t - 1]
    b[-1] = X[-1]
    for t in range(X.shape[0] - 2, -1, -1):
        b[t] = X[t] + rho * b[t + 1]
    return f + b - X


def statistical_errors(fun_u, x, lo, hi, a, group, nvarys: int,
                       deriv_inc: float = WVASE_FIT_DEFAULTS['derivative_increment'],
                       u0: Optional[np.ndarray] = None,
                       J: Optional[np.ndarray] = None,
                       series: Optional[np.ndarray] = None,
                       order: Optional[np.ndarray] = None) -> dict:
    """參數的統計誤差（sandwich 共變異數），回傳 {'stat90', 'stderr', 'covariance'}

    另給 series（每一點屬於哪條序列，例如「Ψ、AOI 70°」）與 order（序列內的排序鍵，
    即波長）時，再加算殘差自相關修正版 'stat90_ar1'（與 'rho'：各序列的 ρ）：
    每條序列沿波長的雜訊視為 AR(1)，V_s = v·R(ρ_s)，ρ_s 取該序列殘差的 lag-1 自相關
    （夾在 [0, AR1_RHO_MAX]），B = Σ_s (WJ)_sᵀ V_s (WJ)_s。ρ = 0 時與 stat90 完全相同；
    ρ 大時約放大 √((1+ρ)/(1−ρ)) 倍。這不是 WVASE 的定義，只另外列出供參考。

    另回傳 'stat90_hc3'：HC3 逐點變異數版（不假設同組雜訊相同，見下方程式註解）。

    fun_u : x → 只除以 σ 的殘差 u（不乘任何權重）；若已提供 u0 與 J 則可為 None
    a     : 最佳化器在每一點用的振幅權重（目標函數 = Σ a_i² u_i²）
    group : 每一點屬於哪一組；各組雜訊變異數 v_g = Σ_g u² / dof_g 各自估計。
            Fitter／MultiFitter 傳「樣品 × {Ψ, Δ, %Depol, T}」：使用者給的 σ_Ψ:σ_Δ 比例不對、
            或多樣品品質不同時，每組用自己的實際散布，誤差棒不會一邊偏寬一邊偏窄。
            分組對不上時退回 _combine_stat_parts 的「橢偏 / T」兩組。

    J = ∂u/∂x，W = diag(a²)，V = diag(v)：
        H = Jᵀ W J，B = Jᵀ W V W J，Cov = H⁻¹ B H⁻¹
    權重 a 若剛好是最佳權重（W ∝ V⁻¹，例如沒有 T 時），Cov 化簡成 MSE²·(JᵀJ)⁻¹，
    和 WVASE FOM 相同；有 T 時 WVASE 的 √(dof_tot/dof_T) 係數讓 T 權重偏高，
    FOM 用的 (JᵀWJ)⁻¹ 會低估實際散布，這裡依實際權重傳遞雜訊，不會低估。
    stat90 = 1.65·√Cov_ii（與 FOM90 同一個信賴水準，可並排比較）。
    """
    x = np.asarray(x, dtype=float)
    if u0 is None:
        u0 = np.asarray(fun_u(x), dtype=float)
    if J is None:
        # 準確 Jacobian（中央差分 + 動態步長）；FOM90 才用 WVASE 的 deriv_inc 前向差分
        J, _ = adaptive_jacobian(fun_u, x, u0, np.asarray(lo, float), np.asarray(hi, float),
                                 h0=deriv_inc)
    a = np.asarray(a, dtype=float)
    group = np.asarray(group)
    w = a ** 2
    # H⁻¹ = (JᵀWJ)⁻¹，與 FOM 同一個 SVD 求法；退化方向上的參數標成無法決定（NaN），不是 0
    Hi, und = gauss_newton_inverse(a[:, None] * J, x.size)
    Hi0 = np.where(np.isfinite(Hi), Hi, 0.0)
    # 槓桿 h_i = X_i H⁻¹ X_iᵀ（X = aJ）；Σ_i h_i = M。HC3 也用同一份
    X = a[:, None] * J
    h = np.clip(np.einsum('ij,jk,ik->i', X, Hi0, X), 0.0, 0.99)
    v = np.empty_like(u0)
    for g in np.unique(group):
        m = group == g
        n_g = int(m.sum())
        # 各組自由度 dof_g = N_g − Σ_{i∈g} h_i：該組實際被擬合吸收的自由度（槓桿和）。
        # 比「M 依點數比例分攤」準：點數少但主導某參數的小組（例如 T）吸收的比例遠大於點數比例。
        # 只有一組時 Σh = M，退回 n_g − nvarys。刻意和回報的 MSE 不同：WVASE 的 MSE 每組各扣完整 M
        # （Vol2 11.22–11.24，照使用者規則不改），但拿來估雜訊時 T 點數接近 M 會讓 v_T 暴增。
        dof_g = max(n_g - float(np.sum(h[m])), 1.0)
        v[m] = np.sum(u0[m] ** 2) / dof_g
    B = J.T @ ((w * w * v)[:, None] * J)
    cov = Hi0 @ B @ Hi0
    cov[und, :] = np.nan
    cov[:, und] = np.nan
    diag = np.diag(cov)
    with np.errstate(divide='ignore', invalid='ignore'):
        sd = np.sqrt(np.clip(diag, 0, None))
        denom = np.outer(sd, sd)
        stat_corr = np.where(denom > 0, cov / denom, np.eye(len(sd)))
    stat_corr[und, :] = np.nan
    stat_corr[:, und] = np.nan
    out = {'stat90': 1.65 * sd, 'stderr': sd, 'covariance': cov, 'correlation': stat_corr,
           'undetermined': und}
    # HC3（MacKinnon & White 1985, J. Econometrics 29, 305）：每一點用自己的殘差平方當變異數，
    # 不假設同一組內雜訊相同（例如 UV 端雜訊較大）。e_i = a_i·u_i 為加權殘差，
    # h_i = X_i H⁻¹ X_iᵀ（X = aJ）為槓桿，除以 (1 − h_i)² 補回擬合吸收掉的殘差。
    # B = Σ X_iᵀ X_i · e_i² / (1 − h_i)²。非 WVASE 定義，另列參考。
    e = a * u0 / (1.0 - h)
    B_hc3 = X.T @ ((e * e)[:, None] * X)
    cov_hc3 = Hi0 @ B_hc3 @ Hi0
    sd_hc3 = np.sqrt(np.clip(np.diag(cov_hc3), 0, None))
    sd_hc3[und] = np.nan
    out['stat90_hc3'] = 1.65 * sd_hc3
    if series is not None and order is not None and len(series) == u0.size == len(order):
        series = np.asarray(series)
        order = np.asarray(order, dtype=float)
        X_all = (w * np.sqrt(v))[:, None] * J        # V = D^½ R D^½，D = diag(v)
        B_ar1 = np.zeros_like(B)
        rhos = {}
        for s in np.unique(series):
            idx = np.flatnonzero(series == s)
            idx = idx[np.argsort(order[idx], kind='stable')]
            rho = ar1_rho_unbiased(u0[idx])
            rho = float(np.clip(rho, 0.0, AR1_RHO_MAX)) if np.isfinite(rho) else 0.0
            rhos[int(s)] = rho
            X = X_all[idx]
            B_ar1 += X.T @ _ar1_apply(X, rho)
        cov_ar1 = Hi0 @ B_ar1 @ Hi0
        sd_ar1 = np.sqrt(np.clip(np.diag(cov_ar1), 0, None))
        sd_ar1[und] = np.nan
        out['stat90_ar1'] = 1.65 * sd_ar1
        out['rho'] = rhos
    return out


# =============================================================================
# 主擬合類別
# =============================================================================

class Fitter:
    """主擬合器

    config: 完整 yaml 解析結果（dict）
    data:   EllipsometryData
    T_data: TransmissionData or None
    """

    def __init__(self, config: dict,
                 data: EllipsometryData,
                 T_data: Optional[TransmissionData] = None):
        self.config = config
        self.data = data
        self.T_data = align_transmission(T_data, data.wavelength) if T_data is not None else None

        # 解析 fit 設定
        fit_cfg = config.get('fit', {})
        self.target = fit_cfg.get('target', 'both')
        self.method = fit_cfg.get('method', 'leastsq')
        # max_iter：使用者輸入「LM 迭代次數」，預設 35（與 WVASE 對齊）
        # 內部會視 method 換算成 max_nfev
        self.max_iter = fit_cfg.get('max_iter', 35)

        # Δ 殘差模式（新）
        # 'wrap'    — (Δc-Δm) 對 ±180° wrap，標準
        # 'sin_cos' — 拆成 sin/cos 兩個殘差，topology 正確（建議預設）
        # 'raw'     — 直接相減（debug 用）
        self.delta_residual_mode = fit_cfg.get('delta_residual_mode', 'sin_cos')
        # 舊參數相容
        if 'unwrap_delta' in fit_cfg and 'delta_residual_mode' not in fit_cfg:
            self.delta_residual_mode = 'wrap' if fit_cfg['unwrap_delta'] else 'raw'

        # Robust loss（新）
        # 'linear' / 'soft_l1' / 'huber' / 'cauchy' / 'arctan'
        # 對 outlier 漸進不敏感。只在 method='least_squares' 時生效。
        self.loss = fit_cfg.get('loss', 'linear')

        # 兩段式擬合（新）：先 DE 全域搜索，再 LM 精調
        self.two_stage = fit_cfg.get('two_stage', False)
        # DE 平行 workers：-1 用全部 CPU，1 單核（Notebook／網頁版安全預設）
        self.de_workers = fit_cfg.get('de_workers', 1)

        # weighting
        w = fit_cfg.get('weighting', {})
        self.sigma_psi   = w.get('sigma_psi', 1.0)
        self.sigma_delta = w.get('sigma_delta', 1.0)
        self.sigma_T     = w.get('sigma_T', 0.005)
        self.angle_weights = w.get('angle_weights', {})
        self.wl_weights = w.get('wavelength_weights', [])

        # 建 lmfit Parameters
        self.params, self.mapping = build_lmfit_parameters(config)
        self._check_valid_target()

        # 加速：材料參數不擬合的層只建一次材料物件，nk 只算一次
        # （擬合中的層每次迭代重建，不進快取 → 不會取到舊 nk）
        self._static_materials = build_static_materials(config, self.mapping)
        self._nk_cache: dict = {}

        # WVASE Model|Options（背面修正、AOI offset；可擬合者加進 params）
        self.backside = parse_backside_options(config)
        self._mo_names = build_model_option_parameters(config, self.params)

        # 擬合引擎（Vol2 11-6/11-8）
        #   'lmfit' — lmfit/MINPACK（舊版行為，預設）
        #   'wvase' — WVASE 式 Marquardt：Minimum MSE / Change in MSE / Derivative increment
        self.engine = fit_cfg.get('engine', 'lmfit')
        conv = dict(WVASE_FIT_DEFAULTS)
        conv.update(fit_cfg.get('convergence', {}) or {})
        conv['max_iter'] = self.max_iter
        self.convergence = conv

        # Global fit（Vol2 11-23、11-26）：grid（WVASE 預設）/ random / de
        #   fit:
        #     global:
        #       method: grid        # grid / random / de
        #       guesses: 3          # grid 每參數猜測數（可給 dict {param: n}，未列者用 default_guesses）
        #       n_random: 50        # random 起點數
        #       iterations: 5       # 每個起點的 LM 迭代數
        #       seed: 42
        #   two_stage: true 視同 global.method = de（舊設定相容）
        g = fit_cfg.get('global')
        if g is None and self.two_stage:
            g = {'method': 'de'}
        if g is True:
            g = {}
        self.global_cfg = None if (g is None or g is False) else {
            'method': g.get('method', 'grid'),
            'guesses': g.get('guesses', 1),
            'default_guesses': g.get('default_guesses', 1),
            'n_random': g.get('n_random', 50),
            'iterations': g.get('iterations', 5),
            'top_k': g.get('top_k', 3),
            'seed': g.get('seed', 42),
            'de_generations': g.get('de_generations', 40),   # method=de：最多幾代
            'de_popsize': g.get('de_popsize', 15),           # method=de：族群 = popsize × 參數數
        }

        # R&T weighting（Vol2 11-13：T 對總 MSE 的 RMS 貢獻；100% = 與 Ψ/Δ 同等）
        self.T_weight = float(w.get('T_weight_percent', 100.0)) / 100.0

        # WVASE %Depolarization 資料型別：資料有 depol 時預設納入（fit.fit_depolarization: false 可關）
        self.sigma_depol = float(w.get('sigma_depol', 0.1))       # %，資料沒給 σ 時使用
        self.use_depol = (getattr(data, 'depol', None) is not None
                          and bool(fit_cfg.get('fit_depolarization', True)))

        # 熱迴圈快取：就地層更新器、固定 model options 與權重因子（避免每次殘差評估重複配置）
        self._layer_updater = _LayerUpdater(config, self.mapping, self._static_materials)
        # TOLO 被動性（fit.tolo_passivity，預設開）：參數違反 Im ε ≥ 0 條件時，
        # 目標函數多一個只在違反時非零的罰項，把解推回被動區；可行區內與 WVASE 完全相同
        self._tolo_passivity = bool(fit_cfg.get('tolo_passivity', True))
        self._has_mo_params = bool(self._mo_names)
        self._mo_cfg = self.config.get('model_options', {}) or {}
        self._base_mo = model_option_values(self.config, None)
        self._base_angles = [a + self._base_mo['angle_offset'] for a in self.data.angles]
        self._base_backside = {
            'n_reflections': self._base_mo['backside_reflections'],
            'first_reflection': self._base_mo['first_reflection'],
        }
        self._base_nonideal = {
            'thickness_nonuniformity': self._base_mo['thickness_nonuniformity'],
            'bandwidth': self._base_mo['bandwidth'],
            'angle_spread': self._base_mo['angle_spread'],
            'n_points': self._mo_cfg.get('convolution_points', 5),
            'profile': self._mo_cfg.get('convolution_profile', 'gaussian'),
        }
        self._build_weight_cache()

    def _build_weight_cache(self):
        """預計算角度／波長權重因子與有效 σ，避免在殘差熱迴圈中重複配置陣列"""
        ang_w = np.array([self.angle_weights.get(a, 1.0) for a in self.data.angles], dtype=float)
        wl_w = np.ones_like(self.data.wavelength, dtype=float)
        for wrng in self.wl_weights:
            mask = ((self.data.wavelength >= wrng['range'][0]) &
                    (self.data.wavelength <= wrng['range'][1]))
            wl_w[mask] = wrng['weight']
        self._ew_factor = np.sqrt(ang_w)[np.newaxis, :] * np.sqrt(wl_w)[:, np.newaxis]

        def _safe_sigma(arr, fallback):
            fb = float(fallback) if (np.isfinite(fallback) and fallback > 0) else 1.0
            if arr is None:
                return fb
            a = np.asarray(arr, dtype=float)
            return np.where(np.isfinite(a) & (a > 0), a, fb)

        sigma_psi = _safe_sigma(self.data.sigma_psi, self.sigma_psi)
        sigma_del = _safe_sigma(self.data.sigma_delta, self.sigma_delta)
        self._sigma_psi_eff = sigma_psi
        self._sigma_del_eff = sigma_del
        self._psi_ok = np.isfinite(self.data.psi)
        self._del_ok = np.isfinite(self.data.delta)
        self._psi_meas_safe = np.where(self._psi_ok, self.data.psi, 0.0)
        self._del_meas_safe = np.where(self._del_ok, self.data.delta, 0.0)
        self._psi_scale = np.where(self._psi_ok, self._ew_factor / sigma_psi, 0.0)
        self._del_scale = np.where(self._del_ok, self._ew_factor / sigma_del, 0.0)
        self._del_rad_scale = np.where(self._del_ok, self._ew_factor / np.deg2rad(sigma_del), 0.0)
        self._delta_meas_rad = np.deg2rad(self._del_meas_safe)

        self._T_ok = None
        self._T_has_ok = False
        self._T_meas_ok = None
        self._T_scale = None
        self._T_stat_scale = None
        if self.T_data is not None:
            ok = np.isfinite(self.T_data.T)
            self._T_ok = ok
            self._T_has_ok = bool(np.any(ok))
            if self._T_has_ok:
                wl_w_T = np.ones_like(self.T_data.wavelength, dtype=float)
                for wrng in self.wl_weights:
                    mask = ((self.T_data.wavelength >= wrng['range'][0]) &
                            (self.T_data.wavelength <= wrng['range'][1]))
                    wl_w_T[mask] = wrng['weight']
                sigma_T_ok = self._sigma_T_eff(ok)
                self._T_meas_ok = self.T_data.T[ok]
                self._T_scale = (np.sqrt(wl_w_T[ok]) * self.T_weight) / sigma_T_ok
                self._T_stat_scale = self.T_weight / sigma_T_ok

    def _check_valid_target(self):
        if self.target in ('e2_only', 'e1_only'):
            # 不能 fit 厚度
            has_thickness_fit = any(
                pname.endswith('__thickness') and self.params[pname].vary
                for pname in self.params)
            if has_thickness_fit:
                raise ValueError(
                    f'target={self.target} 不能 fit 厚度（需要先用 both 鎖定厚度）')

    # ---------- 殘差函式 ----------

    def _forward(self, params, compute_T=None, fresh_layers: bool = False):
        """用目前參數做正向計算（含 AOI offset 與背面修正設定）

        fresh_layers=False（熱迴圈預設）：透過 _LayerUpdater 就地更新免 deepcopy；
        fresh_layers=True：回傳全新獨立的 Layer 物件列表（供 FitResult 保存快照用）。
        """
        if fresh_layers:
            layers = build_layers_from_params(self.config, params, self.mapping,
                                              self._static_materials)
        else:
            layers = self._layer_updater.update(params)

        if self._has_mo_params:
            mo = model_option_values(self.config, params)
            angles = [a + mo['angle_offset'] for a in self.data.angles]
            backside = {'n_reflections': mo['backside_reflections'],
                        'first_reflection': mo['first_reflection']}
            nonideal = {'thickness_nonuniformity': mo['thickness_nonuniformity'],
                        'bandwidth': mo['bandwidth'], 'angle_spread': mo['angle_spread'],
                        'n_points': self._mo_cfg.get('convolution_points', 5),
                        'profile': self._mo_cfg.get('convolution_profile', 'gaussian')}
        else:
            angles = self._base_angles
            backside = self._base_backside
            nonideal = self._base_nonideal

        res = calculate(
            layers, self.data.wavelength, angles,
            compute_transmission=(self.T_data is not None) if compute_T is None else compute_T,
            nk_cache=self._nk_cache,
            backside=backside,
            nonideal=nonideal,
            T_aoi_deg=float(getattr(self.T_data, 'angle', 0.0) or 0.0) if self.T_data is not None else 0.0,
            T_pol=getattr(self.T_data, 'polarization', 'u') if self.T_data is not None else 'u',
        )
        return layers, res

    def _residual_both_parts(self, params):
        """target=both 殘差分開回傳 (r_E, r_T)，供單樣品與多樣品依 WVASE eq. 11.22–11.24 合併"""
        _, res = self._forward(params)

        r_psi = (res.psi - self._psi_meas_safe) * self._psi_scale

        if self.delta_residual_mode == 'sin_cos':
            # 拆 sin/cos 兩個分量 — 跨過 ±180° 時連續，不會像 wrap 一樣跳號
            # (r_sin, r_cos) = g(w) · (cos μ, −sin μ) / σ，  w = wrap(Δc − Δm)，μ = Δm + w/2
            # |w| ≤ 10° 時 g(w) = w（弧長），平方和恰為 (w/σ)²：收斂點附近最佳化器最小化的
            # 就是回報的 MSE。|w| > 10° 時 g 平滑變平（g'(±180°) = 0）。
            w = np.deg2rad(_delta_residual(res.delta, self._del_meas_safe, True))
            g_scaled = _sincos_magnitude(w) * self._del_rad_scale
            mu = self._delta_meas_rad + 0.5 * w
            r_sin = g_scaled * np.cos(mu)
            r_cos = -g_scaled * np.sin(mu)
            e_parts = [r_psi.ravel(), r_sin.ravel(), r_cos.ravel()]
        elif self.delta_residual_mode == 'wrap':
            r_del = _delta_residual(res.delta, self._del_meas_safe, True) * self._del_scale
            e_parts = [r_psi.ravel(), r_del.ravel()]
        else:   # raw
            r_del = (res.delta - self._del_meas_safe) * self._del_scale
            e_parts = [r_psi.ravel(), r_del.ravel()]

        if self.use_depol and res.depol is not None:
            e_parts.append((self._depol_residual(res.depol) * self._ew_factor).ravel())
        r_E = np.concatenate(e_parts)

        r_T = None
        if self._T_has_ok and res.T is not None:
            r_T = (res.T[self._T_ok] - self._T_meas_ok) * self._T_scale

        return r_E, r_T

    def _residual_both(self, params):
        """target=both 殘差：直接 fit Ψ, Δ, T（最小化 MSE_E² + MSE_T²）"""
        r_E, r_T = self._residual_both_parts(params)
        nvarys = sum(1 for p in params.values() if p.vary)
        r = _combine_rt_residuals(r_E, r_T, nvarys,
                                  n_E=self._n_E_points(r_E), split_m=True)
        pen = self._tolo_penalty(self._n_E_points(r_E))
        return r if pen is None else np.concatenate([r, pen])

    # 罰項權重：每 eV 違反量相當於 MSE² 增加 TOLO_PENALTY_PER_EV²（0.01 eV → +1）
    TOLO_PENALTY_PER_EV = 100.0

    def _tolo_penalty(self, n_points: int):
        """TOLO 被動性罰項（在 _forward 更新層之後呼叫）；模型沒有 TOLO 或關閉時回傳 None。

        條件（見 oscillators.check_tolo_passivity）：Blo ≥ Bto 且 Bto·Elo² ≥ Blo·Eto²
        （兩者合起來已隱含 Elo ≥ Eto）。違反量以 eV 計，乘 √N 讓尺度和 ‖r‖² ≈ N·MSE² 一致；
        可行區內全為 0，所以不改變 WVASE 的解，也不影響回報的 MSE（另外計算）。
        長度固定（每個 TOLO 兩項），最佳化過程中殘差長度不變。
        """
        if not self._tolo_passivity:
            return None
        from .dispersion import _style_factor
        vals = []
        for L in self._layer_updater._layers:
            mat = getattr(L, 'material', None)
            for osc in (getattr(mat, 'oscillators', None) or []):
                if str(getattr(osc, 'type', '')).lower() != 'tolo':
                    continue
                _, eto, bto, k = _style_factor(osc.style, osc.amp, osc.en, osc.br)
                elo, blo = osc.elo * k, osc.blo * k
                vals.append(max(0.0, bto - blo))
                vals.append(max(0.0, blo * eto ** 2 - bto * elo ** 2) / max(eto ** 2, 1e-12))
        if not vals:
            self._tolo_passivity = False      # 模型結構固定：沒有 TOLO 就不用再查
            return None
        return np.asarray(vals) * (self.TOLO_PENALTY_PER_EV * np.sqrt(max(n_points, 1)))

    def _n_E_points(self, r_E: np.ndarray) -> int:
        """橢偏有效資料點數 N_E（Ψ、Δ 各一點，排除 NaN；僅當 r_E 實際含 %Depol 時才加計）"""
        n_e = int(np.sum(self._psi_ok) + np.sum(self._del_ok))
        base_sz = self.data.psi.size * (3 if self.delta_residual_mode == 'sin_cos' else 2)
        if r_E.size > base_sz and self.use_depol and getattr(self.data, 'depol', None) is not None:
            n_e += int(np.sum(np.isfinite(self.data.depol)))
        return n_e

    def _residual_e2(self, params, eps_extracted_per_angle):
        """target=e2_only 殘差：fit oscillator 的 ε2 到 extracted ε2"""
        layers = self._layer_updater.update(params)
        # 找「目標層」= 第一個含 fittable material params 的層
        target_li = self._find_target_layer_index()
        target_mat: DispersionModel = layers[target_li].material

        # 計算目標層的 ε2(λ)
        eps_model = target_mat.epsilon(self.data.wavelength)
        e2_model = eps_model.imag

        residuals = []
        for ai, aoi in enumerate(self.data.angles):
            e2_ext = eps_extracted_per_angle[ai].imag
            r = (e2_model - e2_ext) / 0.05  # 無因次 ε 尺度，避免除以度數單位的 sigma_psi
            residuals.append(r)
        return np.concatenate(residuals)

    def _residual_e1(self, params, eps_extracted_per_angle):
        """target=e1_only 殘差"""
        layers = self._layer_updater.update(params)
        target_li = self._find_target_layer_index()
        target_mat: DispersionModel = layers[target_li].material

        eps_model = target_mat.epsilon(self.data.wavelength)
        e1_model = eps_model.real

        residuals = []
        for ai, aoi in enumerate(self.data.angles):
            e1_ext = eps_extracted_per_angle[ai].real
            r = (e1_model - e1_ext) / 0.05  # 無因次 ε 尺度，避免除以度數單位的 sigma_psi
            residuals.append(r)
        return np.concatenate(residuals)

    def _find_target_layer_index(self) -> int:
        """找哪一層是「待擬合的目標薄膜」（第一個有 material.fit 的層）"""
        for li, layer in enumerate(self.config['layers']):
            mat = layer.get('material')
            if isinstance(mat, dict) and mat.get('fit'):
                return li
        raise ValueError('找不到目標層（沒有任何層的 material.fit 不為空）')

    # ---------- 點對點 ε 反演（e2_only / e1_only 用）----------

    def _extract_eps_per_angle(self, verbose: bool = False) -> list:
        """對每個 AOI 做 point-by-point nk 反演，回傳 [ε(λ) at aoi1, ε(λ) at aoi2, ...]"""
        target_li = self._find_target_layer_index()
        layers_init = build_layers_from_params(self.config, self.params, self.mapping,
                                              self._static_materials)

        fixed_above = layers_init[:target_li]
        fixed_below = layers_init[target_li + 1:-1]
        substrate = layers_init[-1]
        target_d = layers_init[target_li].thickness_nm
        # 起點用目標層目前模型的 n, k：單角度逐點反演對厚膜有多重解，
        # 從固定的 (1.5, 0.01) 出發常落在錯的分支（300 nm TiO2/Si 幾乎全錯）
        init_nk = None
        try:
            nc0 = np.asarray(layers_init[target_li].material.n_complex(self.data.wavelength), dtype=complex)
            if nc0.shape == self.data.wavelength.shape and np.all(np.isfinite(nc0)):
                init_nk = np.column_stack([np.clip(nc0.real, 0.011, 9.99), np.clip(nc0.imag, 0.0, 19.99)])
        except Exception:
            init_nk = None

        eps_list = []
        for ai, aoi in enumerate(self.data.angles):
            psi_aoi = self.data.psi[:, ai]
            del_aoi = self.data.delta[:, ai]
            if verbose:
                print(f'    [point-by-point] AOI={aoi}°...')
            nk = invert_nk_pointbypoint(
                psi_aoi, del_aoi, self.data.wavelength, aoi,
                fixed_above, target_d, substrate,
                initial_nk=init_nk,
                verbose=False,
                fixed_layers_below=fixed_below,
            )
            n = nk[:, 0]; k = nk[:, 1]
            eps = (n + 1j * k)**2
            eps_list.append(eps)
        return eps_list

    # ---------- 主擬合驅動 ----------

    def _depol_residual(self, depol_frac):
        """(%Depol_model − %Depol_data)/σ；資料 NaN 的點殘差為 0（不計）

        模型值 NaN 而資料有值時保留 NaN：當成 0 會讓壞掉的模型看起來完美符合這一點（和 Ψ、Δ 的處理一致）。
        """
        d = self.data.depol
        sd = self.data.sigma_depol
        sd = np.where(np.isfinite(sd) & (sd > 0), sd, self.sigma_depol) if sd is not None \
            else self.sigma_depol
        r = (100.0 * depol_frac - d) / sd
        return np.where(np.isfinite(d), r, 0.0)

    def _wvase_residual_parts(self, psi_fit, delta_fit, T_fit, depol_fit=None):
        """WVASE MSE 用的殘差（(c−m)/σ，Δ 用 wrap，不含使用者角度/波長權重）

        量測值為 NaN 的點與超出 T 實測波長範圍的點不計入殘差。
        有 %Depol 資料時併入橢偏部分（與 Ψ、Δ 同等計入 N，推論）。
        """
        ok_p = self._psi_ok.ravel()
        ok_d = self._del_ok.ravel()
        parts = [((psi_fit - self._psi_meas_safe) / self._sigma_psi_eff).ravel()[ok_p],
                 (_delta_residual(delta_fit, self._del_meas_safe, True) / self._sigma_del_eff).ravel()[ok_d]]
        if self.use_depol and depol_fit is not None:
            ok = np.isfinite(self.data.depol).ravel()
            parts.append(self._depol_residual(depol_fit).ravel()[ok])
        r_E = np.concatenate(parts)
        r_T = None
        if T_fit is not None and self._T_has_ok:
            r_T = (T_fit[self._T_ok] - self._T_meas_ok) * self._T_stat_scale
        return r_E, r_T

    def _sigma_T_eff(self, mask=None):
        """T 的 σ：逐點 σ（WVASE pT 第 4 欄）；壞的點（0、負值、NaN）用其他點的中位數，全壞才用 weighting.sigma_T"""
        sd = getattr(self.T_data, 'sigma_T', None)
        if sd is not None:
            sd = np.asarray(sd, dtype=float)
            if sd.shape == np.shape(self.T_data.T):
                filled, _ = fill_sigma_T(sd, np.isfinite(self.T_data.T))
                if filled is not None:
                    return filled[mask] if mask is not None else filled
        return self.sigma_T

    def _compute_wvase_mse(self, psi_fit, delta_fit, T_fit, nvarys, depol_fit=None):
        """獨立算 WVASE-style MSE（與優化用的殘差脫鉤，可直接和 WVASE 對）

            MSE_E = √(1/(2N−M) · Σ {[(Ψc−Ψm)/σΨ]² + [wrap(Δc−Δm)/σΔ]²})
            有 T 時依 WVASE 手冊 Vol2 eq. 11.22–11.24：MSE = √(MSE_E² + MSE_T²)，
            MSE_T = √(1/(N_T−M) · Σ [w_T·(Tc−Tm)/σT]²)，w_T = T_weight_percent/100

        永遠用 wrap mode 算 Δ，不受 delta_residual_mode 影響。
        """
        r_E, r_T = self._wvase_residual_parts(psi_fit, delta_fit, T_fit, depol_fit)
        mse2 = np.sum(r_E**2) / max(r_E.size - nvarys, 1)
        if r_T is not None and r_T.size > 0:
            mse2 += np.sum(r_T**2) / max(r_T.size - nvarys, 1)
        return float(np.sqrt(mse2))

    def _aic_from_parts(self, calc, nvarys: int) -> float:
        """擬合結果的 AIC（fit_aic）：橢偏一組、穿透 T 一組，用回報 MSE 的同一殘差"""
        r_E, r_T = self._wvase_residual_parts(calc.psi, calc.delta, calc.T,
                                              calc.depol if self.use_depol else None)
        groups = [(r_E.size, float(np.sum(r_E ** 2)))]
        if r_T is not None and r_T.size > 0:
            groups.append((r_T.size, float(np.sum(r_T ** 2))))
        return fit_aic(groups, nvarys)

    def _stat_parts_raw(self, params):
        """統計誤差用：(u_E, a_E, u_T, a_T)。u 只除以 σ（Δ 用 wrap），a 為最佳化器的振幅權重
        （角度／波長權重；T 另含 T_weight），尚未乘 √(dof_tot/dof) 係數。"""
        _, res = self._forward(params)
        ew = np.broadcast_to(self._ew_factor, self.data.psi.shape).ravel()
        ok_p = self._psi_ok.ravel()
        ok_d = self._del_ok.ravel()
        u = [((res.psi - self._psi_meas_safe) / self._sigma_psi_eff).ravel()[ok_p],
             (_delta_residual(res.delta, self._del_meas_safe, True) / self._sigma_del_eff).ravel()[ok_d]]
        a = [ew[ok_p], ew[ok_d]]
        if self.use_depol and res.depol is not None:
            ok = np.isfinite(self.data.depol).ravel()
            u.append(self._depol_residual(res.depol).ravel()[ok])
            a.append(ew.ravel()[ok])
        u_T = a_T = None
        if res.T is not None and self._T_has_ok:
            sT = self._sigma_T_eff(self._T_ok)
            u_T = (res.T[self._T_ok] - self._T_meas_ok) / sT
            a_T = self._T_scale * sT
        return np.concatenate(u), np.concatenate(a), u_T, a_T

    def _stat_series(self, n_E: int, n_T: int):
        """_stat_parts_raw 每一點的 (序列編號, 波長)，順序與 u_E、u_T 相同，供自相關修正。

        序列：每個 AOI 的 Ψ、Δ（有 %Depol 再加）各一條，T 一條。回傳 (sid_E, key_E, sid_T, key_T)；
        點數對不上（例如資料遮罩不同）時回傳 None。"""
        Nw, Na = self.data.psi.shape
        wl = np.asarray(self.data.wavelength, dtype=float)
        iw, ja = np.indices((Nw, Na))
        iw, ja = iw.ravel(), ja.ravel()
        masks = [self._psi_ok.ravel(), self._del_ok.ravel()]
        if self.use_depol and getattr(self.data, 'depol', None) is not None:
            masks.append(np.isfinite(self.data.depol).ravel())
        sid = np.concatenate([b * Na + ja[m] for b, m in enumerate(masks)])
        key = np.concatenate([wl[iw[m]] for m in masks])
        if sid.size != n_E:
            if self.use_depol and sid.size - int(masks[-1].sum()) == n_E:
                sid, key = sid[:n_E], key[:n_E]     # 這次前向計算沒有 %Depol
            else:
                return None
        sid_T = key_T = np.empty(0)
        if n_T:
            if self._T_ok is None or int(np.sum(self._T_ok)) != n_T:
                return None
            sid_T = np.full(n_T, 3 * Na)
            key_T = wl[self._T_ok]
        return sid, key, sid_T, key_T

    def _stat_var_groups(self, n_E: int, n_T: int):
        """stat90 的雜訊變異數分組：0 = Ψ、1 = Δ、2 = %Depol、3 = T（順序同 u_E、u_T）；對不上回 None"""
        lay = self._stat_series(n_E, n_T)
        if lay is None:
            return None
        na = self.data.psi.shape[1]
        return np.concatenate([np.asarray(lay[0]) // na, np.asarray(lay[2]) // na]).astype(int)

    def _combined_fit_stats(self, params_fit, names, mse_wvase: float) -> tuple:
        """單次計算無權重殘差 Jacobian J_u，同時產出 WVASE Fit|Stats 與 sandwich 統計誤差（省 50% TMM 呼叫）"""
        nv = len(names)
        u_E0, a_E, u_T0, a_T = self._stat_parts_raw(params_fit)
        u0, a, group = _combine_stat_parts(u_E0, a_E, u_T0, a_T, nv)

        def u_of(p):
            return _combine_stat_parts(*self._stat_parts_raw(p), nv)[0]

        x = np.array([params_fit[n].value for n in names], dtype=float)
        lo = np.array([params_fit[n].min for n in names], dtype=float)
        hi = np.array([params_fit[n].max for n in names], dtype=float)
        deriv_inc = self.convergence['derivative_increment']
        fun_u = self._params_fun(params_fit, names, u_of)
        J_u, _ = numerical_jacobian(fun_u, x, u0, lo, hi, deriv_inc)

        if u_T0 is None or u_T0.size == 0:
            J_wvase = J_u
        else:
            dof_E = max(u_E0.size - nv, 1)
            dof_T = max(u_T0.size - nv, 1)
            dof_tot = max(u_E0.size + u_T0.size - nv, 1)
            t_w = np.broadcast_to(self._T_stat_scale * self._sigma_T_eff(self._T_ok), u_T0.shape)
            w_scale = np.concatenate([
                np.full(u_E0.size, np.sqrt(dof_tot / dof_E)),
                t_w * np.sqrt(dof_tot / dof_T),
            ])
            J_wvase = w_scale[:, None] * J_u

        stats = wvase_statistics(None, x, lo, hi, mse_wvase, deriv_inc, J=J_wvase)
        n_T = 0 if u_T0 is None else int(u_T0.size)
        lay = self._stat_series(int(u_E0.size), n_T)
        series = order = None
        if lay is not None:
            series = np.concatenate([lay[0], lay[2]])
            order = np.concatenate([lay[1], lay[3]])
        vg = self._stat_var_groups(int(u_E0.size), n_T)
        if vg is not None and vg.size == u0.size:
            group = vg
        # FOM90（WVASE）用上面的前向差分 J；stat90 另算準確 J（見 adaptive_jacobian）
        J_acc, _ = adaptive_jacobian(fun_u, x, u0, lo, hi, h0=deriv_inc)
        stat_err = statistical_errors(None, x, lo, hi, a, group, nv, deriv_inc, u0=u0, J=J_acc,
                                      series=series, order=order)
        return stats, stat_err

    def _statistical_errors(self, params_fit, names) -> dict:
        """統計誤差（見 statistical_errors）；u 用 _stat_parts_raw，權重與最佳化器一致"""
        nv = len(names)
        u_E0, a_E, u_T0, a_T = self._stat_parts_raw(params_fit)
        _, a, group = _combine_stat_parts(u_E0, a_E, u_T0, a_T, nv)
        vg = self._stat_var_groups(int(u_E0.size), 0 if u_T0 is None else int(u_T0.size))
        if vg is not None and vg.size == group.size:
            group = vg                      # 與 _combined_fit_stats 同一套分組

        def u_of(p):
            return _combine_stat_parts(*self._stat_parts_raw(p), nv)[0]
        x = np.array([params_fit[n].value for n in names])
        return statistical_errors(
            self._params_fun(params_fit, names, u_of), x,
            [params_fit[n].min for n in names], [params_fit[n].max for n in names],
            a, group, nv, self.convergence['derivative_increment'])

    def _wvase_stat_residual(self, params):
        """Fit|Stats 與 profile_likelihood 用的殘差向量（與 _compute_wvase_mse 同一目標函數）"""
        _, res = self._forward(params)
        r_E, r_T = self._wvase_residual_parts(res.psi, res.delta, res.T, res.depol)
        return _combine_rt_residuals(r_E, r_T, len(self._vary_names(params)))

    def _auto_finite_bounds(self, params: 'lmfit.Parameters',
                            verbose: bool = True) -> 'lmfit.Parameters':
        """確保所有 vary=True 參數都有 finite bounds（DE 必需）

        沒設的用 ±50% 邊界（最小 ±1.0），印警告列出哪些被自動填。
        """
        auto_filled = []
        for name, p in params.items():
            if not p.vary:
                continue
            lo, hi = p.min, p.max
            if not (np.isfinite(lo) and np.isfinite(hi)):
                v = abs(p.value)
                pad = max(v * 0.5, 1.0)
                new_lo = p.value - pad if not np.isfinite(lo) else lo
                new_hi = p.value + pad if not np.isfinite(hi) else hi
                # 厚度等不能負的常識保護
                if 'thickness' in name and new_lo < 0:
                    new_lo = max(p.value * 0.1, 0.01)
                p.min = new_lo
                p.max = new_hi
                auto_filled.append((name, new_lo, new_hi))
        if auto_filled and verbose:
            print('  ⚠️  以下參數自動補 bounds (DE 需要 finite)：')
            for n, lo, hi in auto_filled:
                print(f'      {n}: [{lo:.4g}, {hi:.4g}]')
        return params

    def _max_nfev(self, nvarys: int) -> int:
        """把 WVASE-style「LM 迭代次數」換算成 lmfit 的 max_nfev (函式評估數)

        LM 每次迭代約用 (nvarys + 1) 次函式評估（gradient 算 nvarys，function 1 次）
        DE 等全域演算法用較大上限。
        """
        if self.method in ('leastsq', 'least_squares'):
            return int(self.max_iter * (nvarys + 1))
        return int(self.max_iter * 100)   # DE 等

    # ---------- 參數向量 ↔ lmfit Parameters ----------

    def _vary_names(self, params) -> list:
        return [n for n, p in params.items() if p.vary]

    def _to_params(self, base, names, x):
        p = base.copy()
        for n, v in zip(names, x):
            p[n].value = float(v)
        if any(q.expr for q in p.values()):
            p.update_constraints()       # 耦合參數（expr）跟著更新
        return p

    def _params_fun(self, base, names, fn):
        """回傳 x -> fn(params)，重複使用同一份工作用 Parameters（不每次 deepcopy）。

        殘差函式每次評估都 copy 一份 lmfit Parameters 很貴（deepcopy + asteval），
        這裡只 copy 一次；fn 不得保留傳入的 params 物件。
        """
        work = base.copy()
        has_expr = any(q.expr for q in work.values())
        pars = [work[n] for n in names]

        def f(x):
            for p, v in zip(pars, x):
                p.value = float(v)
            if has_expr:
                work.update_constraints()
            return fn(work)
        return f

    def _local_fit(self, residual_fn, params_init, max_iter, abort_check, verbose,
                   polish=None):
        """單次局部擬合（依 self.engine）。回傳 (params, info dict)

        polish：None＝依設定；False＝關閉精修（Global 逐起點用，只在最後一次主擬合精修）
        """
        names = self._vary_names(params_init)
        if not names:
            # 全部參數固定（或 thickness_scan／profile_likelihood 把唯一的變數也固定了）：
            # 沒有東西可擬合，直接回傳；least_squares／DE 對 0 維問題會崩潰
            r = residual_fn(params_init)
            return params_init.copy(), {'nfev': 1, 'n_iter': 0, 'reason': 'no_vary', 'success': True,
                                        'message': '沒有可變參數，只計算一次',
                                        'chisqr': float(np.sum(np.asarray(r) ** 2)), 'lmfit': None}
        if self.engine == 'wvase':
            lo = np.array([params_init[n].min for n in names], dtype=float)
            hi = np.array([params_init[n].max for n in names], dtype=float)
            x0 = np.array([params_init[n].value for n in names], dtype=float)
            fun = self._params_fun(params_init, names, residual_fn)
            c = self.convergence
            # min_mse 停止條件要和對外回報的 MSE 同一個定義（審查 P2：sin_cos 目標內部 MSE 0.749
            # vs 回報 0.919，設 0.9 會在回報 0.920 時就停）
            rep_fn = None
            if float(c.get('min_mse') or 0) > 0 and residual_fn == self._residual_both:
                n_v = len(names)
                rep_fn = self._params_fun(params_init, names,
                                          lambda p: self._eval_global_mse(p, residual_fn, n_v))
            lm = wvase_lm(fun, x0, lo, hi, max_iter=max_iter,
                          min_mse=c['min_mse'], delta_mse=c['delta_mse'],
                          deriv_inc=c['derivative_increment'], abort_check=abort_check,
                          lam0=float(c.get('initial_lambda', WVASE_FIT_DEFAULTS['initial_lambda'])),
                          patience=int(c.get('delta_mse_count', WVASE_FIT_DEFAULTS['delta_mse_count'])),
                          bound_mode=str(c.get('bound_mode', WVASE_FIT_DEFAULTS['bound_mode'])),
                          mse_report=rep_fn,
                          # 非 WVASE：停下後用準確 Jacobian 精修（見 WVASE_FIT_DEFAULTS['polish']）
                          polish=(bool(c.get('polish', WVASE_FIT_DEFAULTS['polish']))
                                  if polish is None else bool(polish)),
                          polish_max_iter=int(c.get('polish_max_iter', WVASE_FIT_DEFAULTS['polish_max_iter'])),
                          polish_delta_mse=float(c.get('polish_delta_mse',
                                                       WVASE_FIT_DEFAULTS['polish_delta_mse'])))
            out = self._to_params(params_init, names, lm.x)
            chisqr = float(np.sum(lm.r ** 2)) if lm.r is not None else float(np.sum(fun(lm.x) ** 2))
            return out, {'nfev': lm.nfev, 'n_iter': lm.n_iter, 'reason': lm.reason,
                         'polish_iter': lm.polish_iter,
                         # no_improvement = 16 個 λ 都降不了 MSE，即已在局部最小，是正常收斂
                         'success': lm.reason not in ('aborted', 'non_finite'),
                         'message': f'WVASE LM 停止：{lm.reason}', 'chisqr': chisqr,
                         'lmfit': None}

        def _iter_cb(params, iternum, resid, *args, **kws):
            if abort_check is not None and abort_check():
                return True
            return None

        fit_kwargs = {'method': self.method,
                      'max_nfev': int(max_iter * (len(names) + 1))
                      if self.method in ('leastsq', 'least_squares') else int(max_iter * 100),
                      'iter_cb': _iter_cb}
        if self.method == 'least_squares':
            fit_kwargs['loss'] = self.loss
        elif self.method == 'leastsq' and self.loss != 'linear':
            if verbose:
                print(f'  ⚠️  loss={self.loss} 只在 method=least_squares 時生效，自動切換')
            fit_kwargs['method'] = 'least_squares'
            fit_kwargs['loss'] = self.loss
        if fit_kwargs['method'] == 'leastsq' and self.engine == 'lmfit':
            # 與 WVASE derivative increment 對應的 MINPACK 步長：√epsfcn = 相對步長
            # （看實際送出的 method：robust loss 會把 leastsq 換成 least_squares，後者不收 epsfcn）
            if 'derivative_increment' in (self.config.get('fit', {}).get('convergence') or {}):
                fit_kwargs['epsfcn'] = self.convergence['derivative_increment'] ** 2
        r = lmfit.minimize(residual_fn, params_init, **fit_kwargs)
        return r.params, {'nfev': getattr(r, 'nfev', 0), 'n_iter': getattr(r, 'nfev', 0),
                          'reason': 'lmfit', 'success': getattr(r, 'success', False),
                          'message': str(getattr(r, 'message', '')),
                          'chisqr': float(getattr(r, 'chisqr', float('nan')) or float('nan')),
                          'lmfit': r}

    def _eval_global_mse(self, p_fit, residual_fn, n_vary: int) -> float:
        """計算與主擬合一致的 MSE（target='both' 使用 WVASE 2N-M 定義，避免 sin_cos 3N 分母低估）。"""
        if residual_fn == self._residual_both:
            _, calc = self._forward(p_fit)
            return float(self._compute_wvase_mse(calc.psi, calc.delta, calc.T, n_vary, calc.depol))
        r = residual_fn(p_fit)
        if not np.all(np.isfinite(r)):
            return float('nan')
        return float(np.sqrt(np.sum(r**2) / max(r.size - n_vary, 1)))

    def _global_search(self, residual_fn, params_init, abort_check, verbose):
        """Global fit：回傳 (最佳起點 params, [(MSE, {name: value}), ...])"""
        g = self.global_cfg
        names = self._vary_names(params_init)
        n_vary = len(names)
        if g['method'] == 'de':
            if verbose:
                print('  Global: differential_evolution 全域搜索...')
            # scipy DE 每一代評估 popsize × n_vary 次；舊預算 100·n_vary 只夠約 6–7 代。
            # 預設給 40 代（tol 收斂時會提早停），之後還有主擬合的局部 LM 精調。
            popsize = max(int(g.get('de_popsize', 15)), 5)
            gens = max(int(g.get('de_generations', 40)), 1)
            if verbose:
                print(f'    DE：族群 {popsize}×{n_vary}，最多 {gens} 代')
            # 直接呼叫 scipy：lmfit 的 DE 把「代數上限」與「評估數上限」綁在同一個 max_nfev，
            # 評估數一到就丟 AbortFitException、回傳最後一個試驗向量而不是族群最佳（實測差到上千倍）；
            # workers≠1 時這個例外還會直接往外拋。這裡用 maxiter=代數、callback 中止，結果恆為族群最佳。
            de = differential_evolution(
                _DEObjective(self, params_init, names, residual_fn),
                [(params_init[n].min, params_init[n].max) for n in names],
                maxiter=gens, popsize=popsize, tol=0.01, seed=g['seed'], polish=False,
                x0=[params_init[n].value for n in names],
                # callback 在主程序執行，多程序時也能中途停止
                callback=(lambda *a, **k: bool(abort_check())) if abort_check is not None else None,
                workers=self.de_workers,
                updating='deferred' if self.de_workers != 1 else 'immediate')
            p_best = self._to_params(params_init, names, de.x)
            mse = self._eval_global_mse(p_best, residual_fn, n_vary)
            return p_best, [(mse, {n: p_best[n].value for n in names})]

        lo = [params_init[n].min for n in names]
        hi = [params_init[n].max for n in names]
        x0 = [params_init[n].value for n in names]
        gs = g['guesses']
        if isinstance(gs, dict):
            guesses = [int(gs.get(n, g['default_guesses'])) for n in names]
        else:
            guesses = [int(gs)] * len(names)
        starts = global_starts(x0, lo, hi, method=g['method'], guesses=guesses,
                               n_random=g['n_random'], seed=g['seed'])
        # 目前的起點也算一個候選，Global 結果不會比使用者原本的起點差
        starts = np.vstack([np.asarray(x0, dtype=float)[None, :], starts])
        if verbose:
            print(f'  Global ({g["method"]}): {len(starts)} 個起點 × {g["iterations"]} 次 LM 迭代')
        if len(starts) > 2000 and verbose:
            print(f'  ⚠️  起點數 {len(starts)} 很多，會跑很久')
        candidates = []
        for k, x in enumerate(starts):
            if abort_check is not None and abort_check():
                break
            p0 = self._to_params(params_init, names, x)
            p_fit, _ = self._local_fit(residual_fn, p0, g['iterations'], abort_check, False,
                                       polish=False)
            mse = self._eval_global_mse(p_fit, residual_fn, n_vary)
            candidates.append((mse, p_fit))
        candidates.sort(key=lambda t: t[0] if np.isfinite(t[0]) else np.inf)
        # Top-K 精修：避免只跑少數步就過早淘汰窄谷候選
        top_k = min(int(g.get('top_k', 3)), len(candidates))
        refine_iters = max(int(g['iterations']) * 2, 15)
        for idx in range(top_k):
            if abort_check is not None and abort_check():
                break
            c_mse, c_p = candidates[idx]
            if not np.isfinite(c_mse):
                break
            p_ref, _ = self._local_fit(residual_fn, c_p, refine_iters, abort_check, False,
                                       polish=False)
            m_ref = self._eval_global_mse(p_ref, residual_fn, n_vary)
            if np.isfinite(m_ref) and m_ref < c_mse:
                candidates[idx] = (m_ref, p_ref)
        refined = {id(candidates[i][1]) for i in range(top_k)}
        candidates.sort(key=lambda t: t[0] if np.isfinite(t[0]) else np.inf)
        results = [(m, {n: p[n].value for n in names}) for m, p in candidates]
        best = candidates[0] if candidates and np.isfinite(candidates[0][0]) else None
        # 多解檢查：只看精修過的候選（其他只跑幾步，MSE 不可靠）
        refined_res = [results[i] for i, (_, p) in enumerate(candidates) if id(p) in refined]
        self.global_alternatives = self._distinct_minima(refined_res, names, lo, hi)
        if verbose and results:
            print(f'    最佳起點 MSE = {results[0][0]:.4g}')
            if self.global_alternatives:
                print(f'    ⚠️  另有 {len(self.global_alternatives)} 個參數明顯不同、MSE 相近的解'
                      '（可能多解/簡併）；誤差棒只描述最佳解附近')
        return (best[1] if best else params_init), results

    # 多解判定門檻：MSE 在最佳值 × (1+GLOBAL_ALT_MSE_TOL) 以內，且某個參數相差超過可調範圍的 GLOBAL_ALT_SEP
    GLOBAL_ALT_MSE_TOL = 0.10
    GLOBAL_ALT_SEP = 0.05

    @classmethod
    def _distinct_minima(cls, results, names, lo, hi):
        """從已排序 [(MSE, {name: value})] 挑出與最佳解參數明顯不同、MSE 相近的其他谷底。

        距離用各參數的可調範圍正規化；範圍無限大時用 max(|值|, 1e-12) 當尺度。
        回傳 [{'mse', 'params', 'differs': [參數名]}]，不含最佳解本身。
        """
        ok = [(m, p) for m, p in results if np.isfinite(m)]
        if len(ok) < 2:
            return []
        best_m, best_p = ok[0]
        scale = {}
        for n, a, b in zip(names, lo, hi):
            span = (b - a) if np.isfinite(a) and np.isfinite(b) and b > a else np.nan
            scale[n] = span if np.isfinite(span) else max(abs(best_p[n]), 1e-12)
        kept = [best_p]
        out = []
        for m, p in ok[1:]:
            if m > best_m * (1.0 + cls.GLOBAL_ALT_MSE_TOL):
                break
            if any(max(abs(p[n] - q[n]) / scale[n] for n in names) <= cls.GLOBAL_ALT_SEP
                   for q in kept):
                continue          # 跟已收錄的某個解是同一個谷底
            kept.append(p)
            out.append({'mse': float(m), 'params': dict(p),
                        'differs': [n for n in names
                                    if abs(p[n] - best_p[n]) / scale[n] > cls.GLOBAL_ALT_SEP]})
        return out

    def fit(self, verbose: bool = True, abort_check=None, compute_stats: bool = True) -> FitResult:
        """跑擬合並回傳結果

        流程：(Global fit) → 局部擬合（lmfit 或 WVASE LM）→ WVASE MSE / MSE0 / Fit|Stats
        """
        n_vary = sum(1 for p in self.params.values() if p.vary)
        n_T_valid = int(np.sum(np.isfinite(self.T_data.T))) if self.T_data is not None else 0
        if verbose:
            print(f'\n=== 開始擬合 ===')
            print(f'  Target:        {self.target}')
            print(f'  Engine:        {self.engine}'
                  + (f' (method={self.method})' if self.engine == 'lmfit' else ''))
            print(f'  Δ residual:    {self.delta_residual_mode}')
            print(f'  Global fit:    {self.global_cfg["method"] if self.global_cfg else "off"}')
            print(f'  Max iterations:{self.max_iter}')
            print(f'  變數參數:      {n_vary} 個')
            print(f'  資料點:        {self.data.psi.size * 2}'
                  + (f' + {n_T_valid}' if self.T_data is not None else ''))

        # 預備殘差函式
        if self.target == 'both':
            residual_fn = self._residual_both
        elif self.target in ('e2_only', 'e1_only'):
            if verbose:
                print(f'  先做 point-by-point ε 反演...')
            eps_extracted = self._extract_eps_per_angle(verbose)
            if self.target == 'e2_only':
                residual_fn = lambda p: self._residual_e2(p, eps_extracted)
            else:
                residual_fn = lambda p: self._residual_e1(p, eps_extracted)
        else:
            raise ValueError(f'未知 fit target: {self.target}')

        params_init = self.params
        global_results = None

        # 起始 MSE（與最後的 MSE 同一定義、同一個 M），讓「擬合前 → 擬合後」可以直接比
        _, start_calc = self._forward(params_init)
        mse_start = self._compute_wvase_mse(start_calc.psi, start_calc.delta, start_calc.T,
                                            n_vary, start_calc.depol)
        need_bounds = self.global_cfg is not None or self.method == 'differential_evolution'
        user_bounds = {n: (p.min, p.max) for n, p in params_init.items()}
        if need_bounds:
            params_init = self._auto_finite_bounds(params_init.copy(), verbose=verbose)
        self.global_alternatives = []
        if self.global_cfg is not None and n_vary > 0:
            params_init, global_results = self._global_search(
                residual_fn, params_init, abort_check, verbose)
            # 自動補的 ±50% bounds 只供全域搜索用；最後的局部 LM 還原使用者原本的 bounds，
            # 否則真值在自動邊界之外時參數會卡在邊界上
            if self.method != 'differential_evolution':
                params_init = params_init.copy()
                for n, (lo0, hi0) in user_bounds.items():
                    if n in params_init:
                        params_init[n].min, params_init[n].max = lo0, hi0
                        # 起點需落在還原後的 bounds 內（lmfit 會夾回，這裡明確處理）
                        params_init[n].value = min(max(params_init[n].value, lo0), hi0)

        # 主擬合（或 global 之後的精調）
        params_fit, info = self._local_fit(residual_fn, params_init, self.max_iter,
                                           abort_check, verbose)

        # 重建 final layers + 算 final calc（fresh_layers=True 確保 FitResult 持有獨立快照）
        final_layers, final_calc = self._forward(params_fit, fresh_layers=True)

        names = self._vary_names(params_fit)
        nvarys = len(names)
        n_depol_valid = (int(np.sum(np.isfinite(self.data.depol)))
                         if self.use_depol and final_calc.depol is not None and self.data.depol is not None
                         else 0)
        ndata = int(np.sum(self._psi_ok) + np.sum(self._del_ok)) + n_T_valid + n_depol_valid

        # WVASE-style MSE / MSE0（永遠獨立計算，可直接與 WVASE 對比）
        mse_wvase = self._compute_wvase_mse(final_calc.psi, final_calc.delta, final_calc.T, nvarys,
                                            final_calc.depol)
        mse0 = self._compute_wvase_mse(final_calc.psi, final_calc.delta, final_calc.T, 0,
                                       final_calc.depol)

        # WVASE Fit|Stats：90% FOM、相關係數矩陣（單次 Jacobian 同時算 FOM 與 sandwich 統計誤差）
        fom90 = stderr = corr = stat90 = stat_corr = stat90_ar1 = stat90_hc3 = None
        undetermined = []
        if compute_stats and nvarys > 0 and self.target == 'both':
            stats, stat_err = self._combined_fit_stats(params_fit, names, mse_wvase)
            und = np.asarray(stats['undetermined']) | np.asarray(stat_err['undetermined'])
            undetermined = [n for n, u in zip(names, und) if u]
            fom90 = dict(zip(names, stats['fom90']))
            stderr = dict(zip(names, stats['stderr']))
            corr = stats['correlation']
            stat90 = dict(zip(names, stat_err['stat90']))
            stat_corr = stat_err.get('correlation')
            if 'stat90_ar1' in stat_err:
                stat90_ar1 = dict(zip(names, stat_err['stat90_ar1']))
            if 'stat90_hc3' in stat_err:
                stat90_hc3 = dict(zip(names, stat_err['stat90_hc3']))

        params_stderr = {k: v.stderr for k, v in params_fit.items()}
        # 兩個引擎統一以 wvase_statistics 作為標準誤差來源，與 params_fom90 (= 1.65·stderr) 一致
        if stderr is not None:
            params_stderr.update(stderr)

        if verbose:
            print(f'\n=== 擬合結果 ===')
            print(f'  Success: {info["success"]}')
            print(f'  Message: {info["message"]}')
            print(f'  Function evals: {info["nfev"]}')
            print(f'  MSE (WVASE-comparable): {mse_start:.4e} → {mse_wvase:.4e}   MSE0: {mse0:.4e}')
            print(f'\n  最佳化參數（± 90% FOM［WVASE］／統計誤差 90%）：')
            for pname in names:
                if pname in undetermined:
                    print(f'    {pname:<40} = {params_fit[pname].value:.5g} 無法決定（和其他參數簡併或不影響資料）')
                    continue
                f9 = f'± {fom90[pname]:.4g}' if fom90 else ''
                s9 = f' ／ ± {stat90[pname]:.4g}' if stat90 else ''
                a9 = f'（含自相關 ± {stat90_ar1[pname]:.4g}）' if stat90_ar1 else ''
                h9 = f'（逐點 HC3 ± {stat90_hc3[pname]:.4g}）' if stat90_hc3 else ''
                print(f'    {pname:<40} = {params_fit[pname].value:.5g} {f9}{s9}{a9}{h9}')

        # 沿波長排序計算殘差自相關與 Durbin-Watson：每個角度的 Ψ、Δ 各一條序列（除以 σ，
        # Δ 用 wrap），被遮掉的點保留成 NaN 缺口，所有序列取平均
        wl_order = np.argsort(self.data.wavelength)
        shp = self.data.psi.shape
        u_psi = np.where(self._psi_ok, (final_calc.psi - self._psi_meas_safe)
                         / np.broadcast_to(self._sigma_psi_eff, shp), np.nan)
        u_del = np.where(self._del_ok, _delta_residual(final_calc.delta, self._del_meas_safe, True)
                         / np.broadcast_to(self._sigma_del_eff, shp), np.nan)
        lag1_vals, dw_vals = [], []
        for u in (u_psi, u_del):
            for j in range(shp[1]):
                l1, dw = residual_autocorrelation(u[wl_order, j])
                if np.isfinite(l1):
                    lag1_vals.append(l1)
                if np.isfinite(dw):
                    dw_vals.append(dw)
        resid_lag1 = float(np.mean(lag1_vals)) if lag1_vals else float('nan')
        resid_dw = float(np.mean(dw_vals)) if dw_vals else float('nan')

        fit_warnings = (check_tauc_lorentz_bounds(final_layers) + check_active_bounds(params_fit)
                        + check_material_warnings(final_layers, self.data.wavelength))
        if self.T_data is not None and getattr(self.T_data, 'sigma_T', None) is not None:
            _, n_bad = fill_sigma_T(self.T_data.sigma_T, np.isfinite(self.T_data.T))
            if n_bad:
                fit_warnings.append(f'穿透檔有 {n_bad} 個點的誤差 σ_T 無效（0、負值或缺值），已用其他點的中位數代替；'
                                    '全部無效時用預設值')
        # WVASE LM 用完迭代次數才停：success 仍為 True（語意不變），但提醒使用者可能未收斂
        if info.get('reason') == 'max_iter':
            fit_warnings.append(f'擬合達到最大迭代次數（{self.max_iter}）才停止，可能尚未收斂；'
                                '請增加 LM 迭代次數或檢查起始值')

        return FitResult(
            success=bool(info['success']),
            message=info['message'],
            mse=mse_wvase,             # 對外永遠回傳 WVASE-comparable MSE
            chi_square=info['chisqr'],
            n_data=ndata, n_param=nvarys, n_iter=info['n_iter'],
            params={k: v.value for k, v in params_fit.items()},
            params_stderr=params_stderr,
            layers=final_layers,
            wavelength=self.data.wavelength,
            angles=self.data.angles,
            psi_meas=self.data.psi,
            delta_meas=self.data.delta,
            T_meas=self.T_data.T if self.T_data else None,
            psi_fit=final_calc.psi,
            delta_fit=final_calc.delta,
            T_fit=final_calc.T,
            target=self.target,
            _lmfit_result=info['lmfit'],
            mse0=mse0,
            mse_start=mse_start,
            params_fom90=fom90,
            params_stat90=stat90,
            params_stat90_ar1=stat90_ar1,
            params_stat90_hc3=stat90_hc3,
            correlation=corr,
            corr_names=names if corr is not None else None,
            stat_correlation=stat_corr,
            params_undetermined=undetermined,
            aic=self._aic_from_parts(final_calc, nvarys),
            global_results=global_results,
            global_alternatives=list(self.global_alternatives),
            engine=self.engine,
            stop_reason=info['reason'],
            polish_iter=int(info.get('polish_iter', 0) or 0),
            depol_fit=(100.0 * final_calc.depol) if final_calc.depol is not None else None,
            depol_meas=getattr(self.data, 'depol', None),
            resid_lag1=resid_lag1,
            resid_dw=resid_dw,
            warnings=fit_warnings,
        )


    # ---------- Uniqueness Fit（WVASE Fit|Fit_Studies|Uniqueness_Fit，Vol2 p.11-27）----------

    def uniqueness_fit(self, param: str, values, max_iter: int = 20,
                       base_params=None, verbose: bool = False,
                       compute_stats: bool = True) -> list:
        """把 param 依序固定在 values 的每個值，其他參數重新擬合

        base_params：起始值（建議用前一次正常擬合的結果，例如 FitResult.params）。
        compute_stats：False 時略過每點 wvase_statistics 雅可比計算（供 thickness_scan / profile_likelihood 加速）。
        回傳 [{'value', 'mse', 'mse0', 'mse0rel', 'params', 'fom90'}, ...]，
        mse0rel = mse0 / min(mse0)（WVASE 的定義未詳，這裡用相對最小值，推論）。
        """
        if self.target != 'both':
            raise ValueError('Uniqueness fit 只支援 target=both')
        base = self.params.copy()
        if base_params is not None:
            for k, v in base_params.items():
                if k in base:
                    base[k].value = float(v)
        if param not in base:
            raise KeyError(f'找不到參數 {param}（可用：{self._vary_names(base)}）')
        rows = []
        for v in values:
            p0 = base.copy()
            fix_param_at(p0[param], v)
            p_fit, info = self._local_fit(self._residual_both, p0, max_iter, None, False)
            names = self._vary_names(p_fit)
            _, res = self._forward(p_fit)
            mse = self._compute_wvase_mse(res.psi, res.delta, res.T, len(names), res.depol)
            mse0 = self._compute_wvase_mse(res.psi, res.delta, res.T, 0, res.depol)
            fom = None
            if compute_stats and names:
                x = np.array([p_fit[n].value for n in names])
                st = wvase_statistics(
                    self._params_fun(p_fit, names, self._wvase_stat_residual),
                    x, [p_fit[n].min for n in names], [p_fit[n].max for n in names], mse,
                    self.convergence['derivative_increment'])
                fom = dict(zip(names, st['fom90']))
            rows.append({'value': float(v), 'mse': mse, 'mse0': mse0,
                         'params': {n: p_fit[n].value for n in p_fit}, 'fom90': fom})
            if verbose:
                print(f'  {param} = {v:.5g}: MSE {mse:.4g}  MSE0 {mse0:.4g}')
        m0 = min(r['mse0'] for r in rows) if rows else 1.0
        for r in rows:
            r['mse0rel'] = (r['mse0'] / m0 if m0 > 0
                            else (1.0 if r['mse0'] == 0 else np.inf))
        return rows


# =============================================================================
# Config 載入便利函式
# =============================================================================

def load_config(path: str | Path) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def fit_from_config(config_path: str | Path, verbose: bool = True) -> FitResult:
    """端到端便利函式：讀 config → 讀資料 → 跑擬合"""
    cfg = load_config(config_path)

    # 讀資料
    R_cfg = cfg['data']['reflection']
    data = read_reflection(R_cfg['file'])
    raw_wl, grid_note = data.wavelength, None
    # 波長範圍截取
    wr = cfg['data'].get('wavelength_range')
    if wr:
        data = data.crop_wavelength(*wr)

    T_data = None
    if 'transmission' in cfg['data']:
        T_cfg = cfg['data']['transmission']
        T_data = read_transmission(T_cfg['file'])
        grid_note = grid_mismatch_note(raw_wl, T_data.wavelength)

    fitter = Fitter(cfg, data, T_data)
    result = fitter.fit(verbose=verbose)
    # 基板材料檢查只在 YAML 入口做：網頁範例刻意用 Al2O3（示範資料由它產生），
    # 放進 Fitter.fit() 會讓網頁每次跑範例都多一行警告、把參數表擠出畫面
    sub_warn = check_substrate_material(cfg) + ([grid_note] if grid_note else [])
    if sub_warn:
        result.warnings = list(result.warnings or []) + sub_warn
        if verbose:
            for w in sub_warn:
                print(f'⚠ {w}')
    return result


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(
        prog='python -m ellipsometry.core.fitter',
        description='依 YAML 設定檔執行橢偏擬合',
    )
    ap.add_argument('config', help='YAML 設定檔路徑（參考 config.example.yaml）')
    ap.add_argument('-q', '--quiet', action='store_true', help='安靜模式（不印詳細過程）')
    args = ap.parse_args()
    fit_from_config(args.config, verbose=not args.quiet)
