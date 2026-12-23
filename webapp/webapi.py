"""
瀏覽器版（Pyodide）用的薄介面：JSON 進、JSON 出。

所有函式接受 / 回傳可 JSON 化的 dict，讓 worker.js 直接轉給頁面。
計算核心完全沿用 ellipsometry.core，不另寫一套。
"""
from __future__ import annotations

import copy
import json
import math
import re
import time

from pathlib import Path

import numpy as np

from ellipsometry.core.dispersion import MaterialLibrary, create_dispersion
from ellipsometry.core.units import HC_eVnm
from ellipsometry.core.fitter import Fitter, check_tauc_lorentz_bounds, check_material_warnings
from ellipsometry.core.io import (EllipsometryData, align_transmission,
                                  read_psi_delta, read_reflection, read_transmission)

_DATA = {}          # 'R' / 'T' → 已讀入的資料物件


def _clean(x):
    """numpy → list，NaN/inf → None（JSON 安全；數值陣列走向量化快速路徑避免逐點 Python 遞迴）"""
    if isinstance(x, np.ndarray):
        if np.issubdtype(x.dtype, np.floating):
            if x.size == 0 or np.isfinite(x).all():
                return x.tolist()
            arr = x.astype(object)
            arr[~np.isfinite(x)] = None
            return arr.tolist()
        if np.issubdtype(x.dtype, np.integer) or x.dtype == np.bool_:
            return x.tolist()
        return _clean(x.tolist())
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def materials() -> str:
    return json.dumps(MaterialLibrary.list_available())


_RESERVED_MATERIALS = {'air', 'sapphire', 'sapphire_uniaxial', 'al2o3_uniaxial'}


def _builtin_material_names() -> set:
    """內建材料名稱（小寫）：materials/*.csv、substrate .mat、以及 air / sapphire 等別名。不含使用者上傳的。"""
    orig = getattr(MaterialLibrary, '_orig_list_available', None)
    names = orig() if orig is not None else MaterialLibrary.list_available()
    return {str(n).lower() for n in names} | _RESERVED_MATERIALS


def register_material(name: str, path: str) -> str:
    """使用者上傳的 .mat / .csv 材料檔 → 加進材料庫快取

    名稱和內建材料相同（不分大小寫，例如 Si.csv、air.csv）時拒絕：否則上傳檔會無聲取代內建材料，
    之後用到同名材料的層都會算錯。網頁會先把撞名的檔名改成 <名稱>_user 再送進來。
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError('材料名稱不能是空的')
    if name.lower() in _builtin_material_names():
        raise ValueError(f'材料名稱 {name} 和內建材料相同，請把檔名改成別的名稱再上傳')
    if path.lower().endswith('.mat'):
        from ellipsometry.core.wvase_mat import read_wvase_mat
        model = read_wvase_mat(path)
    else:
        from ellipsometry.core.dispersion import Pointwise
        df = np.genfromtxt(path, delimiter=',', names=True, dtype=float, encoding='utf-8-sig')
        wl = np.atleast_1d(np.asarray(df['wavelength_nm'], dtype=float))
        n_arr = np.atleast_1d(np.asarray(df['n'], dtype=float))
        k_arr = np.atleast_1d(np.asarray(df['k'], dtype=float))
        ok = np.isfinite(wl) & np.isfinite(n_arr) & np.isfinite(k_arr)
        wl, n_arr, k_arr = wl[ok], n_arr[ok], k_arr[ok]
        order = np.argsort(wl)
        wl_u, uniq_idx = np.unique(wl[order], return_index=True)
        if wl_u.size < 2:
            raise ValueError(f'材料檔 {name} 有效不重複波長點數不足 2 點')
        model = Pointwise(wl_u, n_arr[order][uniq_idx], k_arr[order][uniq_idx],
                          method='pchip', name=name)
    for method in ('pchip', 'linear', 'cubic'):
        MaterialLibrary._cache[(name, method)] = model
    MaterialLibrary._user = getattr(MaterialLibrary, '_user', set()) | {name}
    return json.dumps({'name': name})


def _patch_list_available():
    if getattr(MaterialLibrary, '_webapi_patched', False):
        return
    orig = MaterialLibrary.list_available.__func__
    MaterialLibrary._orig_list_available = classmethod(orig).__get__(None, MaterialLibrary)

    @classmethod
    def list_available(cls):
        return sorted(set(orig(cls)) | getattr(cls, '_user', set()))
    MaterialLibrary.list_available = list_available
    MaterialLibrary._webapi_patched = True


_patch_list_available()


def _restore_raw():
    """載入新檔時取消先前的 Hampel 排除：兩個檔都回到原始資料，不留下只排除一半的狀態"""
    for k in ('R', 'T'):
        if k in _RAW:
            _DATA[k] = _RAW.pop(k)


def _data_json(d: EllipsometryData):
    return {'wavelength': d.wavelength, 'angles': d.angles, 'psi': d.psi, 'delta': d.delta,
            'depol': d.depol, 'x_unit': d.x_unit}


def load_reflection(path: str, x_unit: str = 'auto') -> str:
    d = read_reflection(path, x_unit=x_unit)
    _restore_raw()
    _DATA['R'] = d
    return json.dumps(_clean(_data_json(d)))


def load_reflection_split(files_json: str, opts_json: str = '{}') -> str:
    """Ψ、Δ 分開的檔：files = [{path, kind: 'psi'|'delta'}]；opts = {angles, wvase_delta, x_unit}"""
    files, opts = json.loads(files_json), json.loads(opts_json or '{}')
    d = read_psi_delta([f['path'] for f in files if f['kind'] == 'psi'],
                       [f['path'] for f in files if f['kind'] == 'delta'],
                       angles=opts.get('angles') or None,
                       wvase_delta=opts.get('wvase_delta', True),
                       x_unit=opts.get('x_unit', 'auto'))
    _restore_raw()
    _DATA['R'] = d
    return json.dumps(_clean(_data_json(d)))


def load_transmission(path: str, unit: str = 'auto', x_unit: str = 'auto') -> str:
    t = read_transmission(path, unit=unit, x_unit=x_unit)
    _restore_raw()
    _DATA['T'] = t
    return json.dumps(_clean({'wavelength': t.wavelength, 'T': t.T, 'unit': t.unit, 'x_unit': t.x_unit,
                              'angle': float(t.angle or 0.0), 'polarization': t.polarization,
                              'is_wvase': bool(getattr(t, 'is_wvase', False))}))


def clear_transmission() -> str:
    _DATA.pop('T', None)
    _RAW.pop('T', None)
    return '{}'


def _prepare(cfg):
    d = _DATA.get('R')
    if d is None:
        raise ValueError('請先上傳反射資料（Ψ/Δ）')
    return _prepare_pair(d, _DATA.get('T') if cfg.get('use_T') else None, cfg)


def _prepare_pair(d, T, cfg):
    rng = cfg.get('wavelength_range')
    if rng:
        d = d.crop_wavelength(*rng)
    if d.n_wavelength == 0:
        raise ValueError('所選波長範圍內沒有任何量測資料點，請調整波長上下限')
    if T is not None:
        # 對齊到反射波長；超出 T 實測範圍的點設為 NaN（不外插），稀疏的 T 不重複計算，sigma_T 一併對齊
        T = align_transmission(T, d.wavelength)
    sel = cfg.get('angles')
    if sel:
        idx = [i for i, a in enumerate(d.angles) if any(abs(a - s) < 1e-6 for s in sel)]
        if not idx:
            raise ValueError(f'所選入射角 {sel} 與資料檔中的角度 {d.angles} 沒有交集')
        d = EllipsometryData(
            wavelength=d.wavelength, angles=[d.angles[i] for i in idx],
            psi=d.psi[:, idx], delta=d.delta[:, idx],
            sigma_psi=d.sigma_psi[:, idx] if d.sigma_psi is not None else None,
            sigma_delta=d.sigma_delta[:, idx] if d.sigma_delta is not None else None,
            source=d.source,
            depol=d.depol[:, idx] if d.depol is not None else None,
            sigma_depol=d.sigma_depol[:, idx] if d.sigma_depol is not None else None,
            x_unit=d.x_unit)
    return d, T


def _nk_of_layers(layers, wl):
    out = []
    for i, L in enumerate(layers):
        try:
            nc = L.material.n_complex(wl)
        except Exception:
            continue
        out.append({'index': i, 'name': L.name, 'n': np.real(nc), 'k': np.imag(nc),
                    'thickness': L.thickness_nm if np.isfinite(L.thickness_nm) else None})
    return out


def simulate(cfg_json: str) -> str:
    """不擬合，只用目前參數算模型曲線（Generate 的預覽）"""
    cfg = json.loads(cfg_json)
    d, T = _prepare(cfg)
    f = Fitter(cfg['model'], d, T)
    layers, res = f._forward(f.params, compute_T=T is not None)
    names = f._vary_names(f.params)
    mse = f._compute_wvase_mse(res.psi, res.delta, res.T, len(names), res.depol)
    return json.dumps(_clean({
        'wavelength': d.wavelength, 'angles': d.angles,
        'psi_meas': d.psi, 'delta_meas': d.delta, 'psi_fit': res.psi, 'delta_fit': res.delta,
        'T_meas': T.T if T is not None else None, 'T_fit': res.T if T is not None else None,
        'mse': mse, 'nk': _nk_of_layers(layers, d.wavelength),
        'params': {n: p.value for n, p in f.params.items()},
        'vary': names,
        'warnings': check_tauc_lorentz_bounds(layers) + check_material_warnings(layers, d.wavelength)}))


METAL_AUTO_THK_MAX = 150.0   # nm：含 Drude 的金屬膜超過 ~100–150 nm 趨膚深度幾乎不透光，粗掃上限不應開到 2000 nm


def _layer_has_drude(layer_cfg: dict) -> bool:
    """此膜層是否包含啟用中的 Drude（自由載子／金屬）項"""
    mat = layer_cfg.get('material')
    if not isinstance(mat, dict):
        return False
    m = str(mat.get('model', '')).lower()
    if m in ('drude', 'drude_lorentz'):
        return True
    if m == 'gen_osc':
        return any(
            str(o.get('type', '')).lower() in ('drude', 'drude_rt', 'drude_qc') and o.get('active', True)
            for o in (mat.get('oscillators') or [])
        )
    return False


def _auto_thickness(cfg, d, T, say=None):
    """起始厚度填 0 或空白的膜（環境與基板以外）：先粗掃厚度（含 Drude 膜 1–150 nm，其餘 1–2000 nm，
    對數 15 點，其他參數每點少量迭代），MSE 最低的 3 個格點再把厚度放開細修，挑細修後 MSE 最低的當起點。
    回傳 [(層, 厚度, 起始參數)]"""
    from ellipsometry.core.advanced import thickness_scan
    layers = cfg['model']['layers']
    done = []
    for i in range(1, len(layers) - 1):
        L = layers[i]
        t = L.get('thickness')
        if isinstance(t, str) and t.strip().lower() == 'infinite':
            continue
        try:
            tv = float(t) if t not in (None, '') else 0.0
        except (TypeError, ValueError):
            continue
        if tv > 0:
            continue
        L['thickness'] = 10.0
        # 粗掃一律用 WVASE LM（厚度固定、每點 8 次迭代），結果與使用者選的引擎無關
        scan_model = copy.deepcopy(cfg['model'])
        scan_model.setdefault('fit', {})['engine'] = 'wvase'
        scan_model['fit'].pop('global', None)
        scan_hi = METAL_AUTO_THK_MAX if _layer_has_drude(L) else 2000.0
        bounds = L.get('thickness_bounds')
        if isinstance(bounds, (list, tuple)) and len(bounds) == 2 and bounds[1] is not None:
            try:
                b_hi = float(bounds[1])
                if math.isfinite(b_hi) and b_hi > 1.0:
                    scan_hi = min(scan_hi, b_hi)
            except (TypeError, ValueError):
                pass
        # 厚度固定時 Drude 等參數會部分補償，格點 MSE 的排序不可靠（迭代少，對 numpy/scipy
        # 版本也很敏感：demo 在 Python 3.8 曾挑到 26 nm、最後停在 28.8 nm）。
        # 所以取 MSE 最低的 3 個格點，厚度放開各細修 30 次，用細修後的 MSE 挑起點
        out = thickness_scan(scan_model, d, T, i, 1.0, scan_hi, n=15, log=True, max_iter=8,
                             progress=say, refine=3, refine_iter=30, refine_from='grid',
                             continuation='smart')
        L['thickness'] = out['best']
        L['fit_thickness'] = True
        # 掃描在最佳厚度時已把這層的其他參數（ε1 offset、振盪器…）擬過一輪，一起當起點
        start = {k: v for k, v in (out.get('best_params') or {}).items()
                 if k.startswith(f'L{i}__') and k != f'L{i}__thickness'}
        done.append((i, out['best'], start))
    return done


def _apply_auto_start(params, auto, prefix: str = ''):
    """把 _auto_thickness 掃到的其他參數起點寫進 params（多樣品擬合時參數名前加 prefix，如 'S0__'）"""
    for _, _, start in auto:
        for k, v in start.items():
            k = prefix + k
            if k in params and params[k].vary and not params[k].expr:
                if v is None or not math.isfinite(float(v)):
                    continue
                p = params[k]
                # 掃描結果可能正好在界上（例如振幅 0）；起點放在界上 lmfit 會動不了，往內移一點，
                # 但下界為 0 且跨度很大時限制內縮量，避免將合法弱振盪器硬推高
                span = (p.max - p.min) if np.isfinite(p.max - p.min) else 0.0
                eps_hi = 1e-4 * span
                eps_lo = min(eps_hi, 1e-3) if p.min == 0.0 else eps_hi
                if span > 0 and p.min + eps_lo >= p.max - eps_hi:
                    eps_lo = eps_hi = 0.25 * span
                p.value = float(min(max(float(v), p.min + eps_lo), p.max - eps_hi))


def fit(cfg_json: str, progress=None) -> str:
    cfg = json.loads(cfg_json)
    d, T = _prepare(cfg)
    t_start = time.time()
    auto = _auto_thickness(cfg, d, T,
                           (lambda m: progress(json.dumps({'msg': m, 'calls': 0, 'elapsed': time.time() - t_start})))
                           if progress is not None else None)
    f = Fitter(cfg['model'], d, T)
    _apply_auto_start(f.params, auto)
    t0 = time.time()
    count = [0]

    def tick():
        count[0] += 1
        if progress is not None and count[0] % 5 == 1:
            progress(json.dumps({'calls': count[0], 'elapsed': time.time() - t0}))
        return False

    r = f.fit(verbose=False, abort_check=tick)
    corr = r.correlation
    return json.dumps(_clean({
        'success': r.success, 'message': r.message, 'stop_reason': r.stop_reason,
        'polish_iter': int(getattr(r, 'polish_iter', 0) or 0),
        'engine': r.engine, 'mse': r.mse, 'mse0': r.mse0, 'mse_start': r.mse_start,
        'n_iter': r.n_iter,
        'n_param': r.n_param, 'elapsed': time.time() - t0,
        'params': r.params, 'fom90': r.params_fom90 or {},
        'stat90': r.params_stat90 or {}, 'stat90_ar1': r.params_stat90_ar1 or {},
        'stat90_hc3': r.params_stat90_hc3 or {},
        'undetermined': list(r.params_undetermined or []), 'aic': r.aic,
        'stderr': r.params_stderr, 'vary': f._vary_names(f.params),
        'bounds': {n: [f.params[n].min, f.params[n].max] for n in f._vary_names(f.params)},
        'correlation': corr, 'stat_correlation': r.stat_correlation, 'corr_names': r.corr_names,
        'global_results': [[m, p] for m, p in (r.global_results or [])][:10],
        'global_alternatives': list(getattr(r, 'global_alternatives', None) or [])[:5],
        'wavelength': r.wavelength, 'angles': r.angles,
        'psi_meas': r.psi_meas, 'delta_meas': r.delta_meas,
        'psi_fit': r.psi_fit, 'delta_fit': r.delta_fit,
        'T_meas': r.T_meas, 'T_fit': r.T_fit,
        'nk': _nk_of_layers(r.layers, r.wavelength),
        'resid_lag1': r.resid_lag1, 'resid_dw': r.resid_dw,
        'warnings': r.warnings,
        # 檔案沒附 σ 時 MSE 是用設定裡假設的 σ 算的，數值只能相對比較
        'sigma_assumed': None if d.sigma_psi is not None and d.sigma_delta is not None
        else {'psi': float(f.sigma_psi), 'delta': float(f.sigma_delta)},
        'auto_thickness': [{'layer': i, 'start': t} for i, t, _ in auto]}))


def material_nk(spec_json: str, wl_json: str) -> str:
    """單一材料 / 色散模型的 n,k（給材料預覽用）"""
    spec = json.loads(spec_json)
    wl = np.asarray(json.loads(wl_json), dtype=float)
    m = create_dispersion(spec)
    nc = m.n_complex(wl)
    return json.dumps(_clean({'n': np.real(nc), 'k': np.imag(nc)}))


def material_eps(spec_json: str, e_json: str) -> str:
    """材料在能量格點上的 ε1、ε2；GenOsc 另外回傳每個振盪器單獨的 ε2（拖曳把手用）"""
    spec = json.loads(spec_json)
    E = np.asarray(json.loads(e_json), dtype=float)
    if E.size == 0 or not np.all(np.isfinite(E) & (E > 0)):
        raise ValueError('能量格點 E 必須全部為有限正值 (eV > 0)')
    wl = HC_eVnm / E
    m = create_dispersion(spec)
    eps = m.n_complex(wl) ** 2
    parts = []
    if isinstance(spec, dict) and spec.get('model') == 'gen_osc':
        for o in spec.get('oscillators', []):
            one = {'model': 'gen_osc', 'layer': {'e1_offset': 0.0, 'egap': 0.0, 'poles': {}},
                   'oscillators': [o]}
            try:
                parts.append(np.imag(create_dispersion(one).n_complex(wl) ** 2))
            except Exception:
                parts.append(None)
    return json.dumps(_clean({'E': E, 'e1': np.real(eps), 'e2': np.imag(eps), 'parts': parts}))


def staged(cfg_json: str, opts_json: str, progress=None) -> str:
    """Auto fit 模式 B：照 WVASE 流程逐步建模（見 ellipsometry.core.autofit）"""
    from ellipsometry.core.autofit import staged_autofit
    cfg = json.loads(cfg_json)
    opts = json.loads(opts_json)
    d, T = _prepare(cfg)
    t0 = time.time()

    def say(msg):
        if progress is not None:
            progress(json.dumps({'msg': msg, 'elapsed': time.time() - t0}))

    def opt_int(k):
        v = opts.get(k)
        return int(float(v)) if v not in (None, '') else None

    out = staged_autofit(cfg['model'], d, T, film_index=int(opts.get('film', 1)),
                         kind=opts.get('kind', 'drude_lorentz'), progress=say,
                         n_lorentz=int(opts.get('n_lorentz', 2)), opts=opts.get('steps'),
                         max_iter=opt_int('max_iter'), coarse_iter=opt_int('coarse_iter'))
    out['elapsed'] = time.time() - t0
    return json.dumps(_clean(out))



def quick(cfg_json: str, opts_json: str, progress=None) -> str:
    """Quick auto fit：基板 + 材料類別 + 大約厚度（見 ellipsometry.core.autofit.quick_autofit）"""
    from ellipsometry.core.autofit import quick_autofit
    cfg = json.loads(cfg_json)
    opts = json.loads(opts_json)
    d, T = _prepare(cfg)
    t0 = time.time()

    def say(msg):
        if progress is not None:
            progress(json.dumps({'msg': msg, 'elapsed': time.time() - t0}))

    def opt_num(k):
        v = opts.get(k)
        return float(v) if v not in (None, '') else None

    def opt_int(k):
        v = opts.get(k)
        return int(float(v)) if v not in (None, '') else None

    out = quick_autofit(cfg['model'], d, T, film_index=int(opts.get('film', 1)),
                        material=opts.get('material', 'metal'),
                        thickness_guess=opt_num('thickness'), egap=opt_num('egap'),
                        library_material=opts.get('library') or None,
                        variants=bool(opts.get('variants', True)), progress=say,
                        max_iter=opt_int('max_iter'), coarse_iter=opt_int('coarse_iter'))
    return json.dumps(_clean(out))


def quick_extra(cfg_json: str, opts_json: str, progress=None) -> str:
    """Quick auto fit 第二階段（背景條件變體）：表面粗糙層、補 1 個振盪器、背面反射／角度偏移診斷"""
    from ellipsometry.core.autofit import quick_extra_variants
    cfg = json.loads(cfg_json)
    opts = json.loads(opts_json)
    d, T = _prepare(cfg)
    t0 = time.time()

    def say(msg):
        if progress is not None:
            progress(json.dumps({'msg': msg, 'elapsed': time.time() - t0}))

    def opt_num(k):
        v = opts.get(k)
        return float(v) if v not in (None, '') else None

    def opt_int(k):
        v = opts.get(k)
        return int(float(v)) if v not in (None, '') else None

    out = quick_extra_variants(cfg['model'], d, T, opts.get('base'),
                               film_index=int(opts.get('film', 1)),
                               material=opts.get('material', 'metal'),
                               thickness_guess=opt_num('thickness'),
                               substrate_opaque=opts.get('substrate_opaque'),
                               progress=say, max_iter=opt_int('max_iter'))
    return json.dumps(_clean(out))


# ---------------------------------------------------------------------------
# 多樣品擬合
# ---------------------------------------------------------------------------

_SAMPLES = {}       # 名稱 → {'R': EllipsometryData, 'T': TransmissionData 或 None}


def load_sample(name: str, path: str, kind: str = 'R') -> str:
    s = _SAMPLES.setdefault(name, {'R': None, 'T': None})
    if kind == 'T':
        s['T'] = read_transmission(path)
        return json.dumps({'name': name, 'n': int(len(s['T'].wavelength))})
    s['R'] = read_reflection(path)
    d = s['R']
    return json.dumps(_clean({'name': name, 'angles': d.angles,
                              'range': [float(d.wavelength.min()), float(d.wavelength.max())],
                              'n': int(len(d.wavelength))}))


def remove_sample(name: str) -> str:
    _SAMPLES.pop(name, None)
    return '{}'


_INDEPENDENT = re.compile(r'^(L\d+__thickness|MO__angle_offset|MO__thickness_nonuniformity|MO__backside_reflections|MO__first_reflection)$')


def multi_fit(cfg_json: str, progress=None) -> str:
    """多個樣品一起擬合：光學常數共用，膜厚與 AOI 偏移每個樣品各自獨立

    cfg: 與 fit 相同，另加 main_name 與 samples: [{name, thk: {層 index: 起始厚度}}]
    """
    from ellipsometry.core.multifit import MultiFitter
    cfg = json.loads(cfg_json)
    d0, T0 = _prepare(cfg)
    t_start = time.time()
    # 厚度 0（自動）的膜：和單樣品擬合一樣，先用主樣品掃出起始厚度與其他參數起點；
    # 其他樣品沒有自己的 thk 時沿用這個起點（下面 deepcopy 的是已填好厚度的 model）
    auto = _auto_thickness(cfg, d0, T0,
                           (lambda m: progress(json.dumps({'msg': m, 'calls': 0, 'elapsed': time.time() - t_start})))
                           if progress is not None else None)
    samples = [{'name': cfg.get('main_name') or '樣品 1', 'config': cfg['model'],
                'data': d0, 'T_data': T0}]
    for s in cfg.get('samples', []):
        st = _SAMPLES.get(s['name'])
        if st is None or st['R'] is None:
            raise ValueError(f'樣品 {s["name"]} 還沒有反射資料')
        d, T = _prepare_pair(st['R'], st['T'] if cfg.get('use_T') else None, cfg)
        c = copy.deepcopy(cfg['model'])
        for i, v in (s.get('thk') or {}).items():
            if v is not None and str(v) != '':
                c['layers'][int(i)]['thickness'] = float(v)
        samples.append({'name': s['name'], 'config': c, 'data': d, 'T_data': T})
    if len(samples) < 2:
        raise ValueError('至少要再加一個樣品')
    base = Fitter(cfg['model'], d0, T0)
    shared = [n for n, p in base.params.items() if p.vary and not p.expr
              and not _INDEPENDENT.match(n)]
    couplings = [{'param': f'S{k}__{n}', 'to': f'S0__{n}'}
                 for k in range(1, len(samples)) for n in shared]
    mf = MultiFitter(samples, couplings)
    _apply_auto_start(mf.params, auto, prefix='S0__')
    t0 = time.time()
    count = [0]

    def tick():
        count[0] += 1
        if progress is not None and count[0] % 5 == 1:
            progress(json.dumps({'calls': count[0], 'elapsed': time.time() - t0}))
        return False

    r = mf.fit(verbose=False, abort_check=tick)
    out = {'multi': True, 'success': r.success, 'message': r.message,
           'stop_reason': r.stop_reason, 'engine': r.engine, 'mse': r.mse, 'mse0': r.mse0,
           'mse_start': r.mse_start, 'n_iter': r.n_iter, 'n_param': r.n_param, 'elapsed': time.time() - t0,
           'params': r.params, 'fom90': r.params_fom90 or {},
           'stat90': r.params_stat90 or {}, 'stat90_ar1': r.params_stat90_ar1 or {},
        'stat90_hc3': r.params_stat90_hc3 or {},
           'undetermined': list(r.params_undetermined or []),
           'vary': mf._vary_names(mf.params), 'correlation': r.correlation,
           'corr_names': r.corr_names, 'global_results': [[m, p] for m, p in (r.global_results or [])][:10],
           'global_alternatives': list(r.global_alternatives or [])[:5], 'shared': shared,
           'sample_names': r.sample_names, 'samples': [], 'warnings': r.warnings,
           'auto_thickness': [{'layer': i, 'start': t} for i, t, _ in auto]}
    for k, sr in enumerate(r.samples):
        out['samples'].append({
            'name': r.sample_names[k], 'mse': sr.mse, 'params': sr.params,
            'fom90': sr.params_fom90 or {},
            'stat90': sr.params_stat90 or {}, 'stat90_ar1': sr.params_stat90_ar1 or {},
            'stat90_hc3': sr.params_stat90_hc3 or {},
            'undetermined': list(sr.params_undetermined or []),
            'wavelength': sr.wavelength, 'angles': sr.angles,
            'psi_meas': sr.psi_meas, 'delta_meas': sr.delta_meas,
            'psi_fit': sr.psi_fit, 'delta_fit': sr.delta_fit,
            'T_meas': sr.T_meas, 'T_fit': sr.T_fit,
            'nk': _nk_of_layers(sr.layers, sr.wavelength)})
    return json.dumps(_clean(out))


# ---------------------------------------------------------------------------
# Generate Data
# ---------------------------------------------------------------------------

def generate(cfg_json: str, opts_json: str) -> str:
    """用目前模型產生模擬資料，回傳 WVASE 格式文字（R）與兩欄文字（T）"""
    import tempfile
    from ellipsometry.core.generate import generate_data
    from ellipsometry.core.io import write_transmission, write_wvase_data
    cfg = json.loads(cfg_json)
    o = json.loads(opts_json)
    w0, w1, dw = float(o['wmin']), float(o['wmax']), float(o['step'])
    if not (math.isfinite(w0) and math.isfinite(w1) and math.isfinite(dw) and w0 > 0 and dw > 0 and w1 > w0):
        raise ValueError('波長範圍或間隔不對')
    if (w1 - w0) / dw > 5000:
        raise ValueError('波長點太多（上限 5000），請加大間隔')
    wl = np.arange(w0, w1 + dw / 2, dw)
    if wl.size > 5000:
        raise ValueError('波長點太多（上限 5000），請加大間隔')
    angles = [float(a) for a in o['angles']]
    if not angles:
        raise ValueError('至少要一個入射角')
    if any(not (math.isfinite(a) and 0.0 <= a < 90.0) for a in angles):
        raise ValueError('入射角必須介於 0° 到 90°（不含 90°）之間')
    inc_T = bool(o.get('include_T'))
    d, T = generate_data(cfg['model'], wl, angles,
                         noise_psi=float(o.get('noise_psi') or 0),
                         noise_delta=float(o.get('noise_delta') or 0),
                         noise_T=float(o.get('noise_T') or 0), include_T=inc_T,
                         seed=o.get('seed'))
    with tempfile.TemporaryDirectory() as tmp:
        pr, pt = Path(tmp) / 'gen_r.dat', Path(tmp) / 'gen_t.dat'
        write_wvase_data(pr, d, comment='ellipsofit Generate Data')
        out = {'R_text': pr.read_text(encoding='utf-8'), 'T_text': None,
               'n_wl': int(wl.size), 'angles': angles}
        if T is not None:
            write_transmission(pt, T, comment='ellipsofit Generate Data')
            out['T_text'] = pt.read_text(encoding='utf-8')
    return json.dumps(out)


# ---------------------------------------------------------------------------
# 進階分析（ellipsometry.core.advanced）
# ---------------------------------------------------------------------------

_RAW = {}           # Hampel 過濾前的原始資料，讓使用者能復原


def advanced(kind: str, cfg_json: str, opts_json: str, progress=None) -> str:
    """kind = profile / pbp_kk / thk_scan / hampel / hampel_undo"""
    from ellipsometry.core import advanced as adv
    cfg = json.loads(cfg_json) if cfg_json else {}
    opts = json.loads(opts_json) if opts_json else {}
    t0 = time.time()

    def say(msg):
        if progress is not None:
            progress(json.dumps({'msg': msg, 'elapsed': time.time() - t0}))

    if kind == 'hampel':
        d = _RAW['R'] if 'R' in _RAW else _DATA.get('R')
        if d is None:
            raise ValueError('請先上傳反射資料（Ψ/Δ）')
        w, s = int(opts.get('window', 11)), float(opts.get('nsig', 4.0))
        bad = adv.hampel_reflection(d, w, s)
        out = {'wavelength': d.wavelength, 'bad': bad, 'n_bad': int(bad.sum()),
               'bad_wavelengths': d.wavelength[bad]}
        Td = _RAW['T'] if 'T' in _RAW else _DATA.get('T')
        if Td is not None:
            o = np.argsort(Td.wavelength)
            sT = Td.sigma_T[o] if Td.sigma_T is not None else 0.001   # 沒有 σ 時當 0.1%（推論）
            bt = adv.hampel_mask(Td.T[o], w, s, sT)
            badT = np.zeros(Td.T.size, bool)
            badT[np.argsort(Td.wavelength)] = bt
            out.update(T_bad=badT, n_bad_T=int(badT.sum()), T_bad_wavelengths=Td.wavelength[badT])
        if opts.get('apply'):
            _RAW.setdefault('R', d)
            _DATA['R'] = adv.drop_wavelengths(d, bad)
            if Td is not None:
                _RAW.setdefault('T', Td)
                _DATA['T'] = adv.drop_transmission(Td, out['T_bad'])
            out['data'] = _data_json(_DATA['R'])
        return json.dumps(_clean(out))
    if kind == 'hampel_undo':
        _restore_raw()
        return json.dumps(_clean({'data': _data_json(_DATA['R']) if 'R' in _DATA else None}))

    d, T = _prepare(cfg)
    if kind == 'profile':
        out = adv.profile_likelihood(cfg['model'], d, T, opts['param'], n=int(opts.get('n', 11)),
                                     base_params=opts.get('base') or None, progress=say,
                                     fom90=opts.get('fom'))
    elif kind == 'pbp_kk':
        out = adv.pbp_with_kk(cfg['model'], d, int(opts['layer']), progress=say)
    elif kind == 'thk_scan':
        out = adv.thickness_scan(cfg['model'], d, T, int(opts['layer']), float(opts['lo']),
                                 float(opts['hi']), n=int(opts.get('n', 25)),
                                 log=bool(opts.get('log')), progress=say)
    else:
        raise ValueError(f'未知的進階分析：{kind}')
    out['elapsed'] = time.time() - t0
    return json.dumps(_clean(out))
