"""
參數顯示換算：「WVASE」與「報告」兩種模式（只影響顯示與匯出，不影響擬合）

WVASE 模式：參數名稱、單位、數值和 WVASE GenOsc 畫面一樣
    （Pole Mag = A，單位 eV²；Amp/En/Br 依振盪器 style，cm⁻¹ style 照 cm⁻¹ 顯示）。
報告模式：換成對外報告常用的物理量
    Drude → ωp (eV)、Γ (eV)、ρ (μΩ·cm)、τ (fs)
    Lorentz / Harmonic → E0、γ、Δε（對 ε1(0) 的貢獻）
    Gaussian → 中心、FWHM、ε2 峰值
    Pole → 位置、Δε1(0) = A/En²；0 eV pole → ωp = √A
    cm⁻¹ style 一律換成 eV
誤差（FOM 90%、統計誤差等）用 Jacobian 和相關矩陣傳遞：
    σ_q² = Σ_ij (∂q/∂p_i)(∂q/∂p_j) σ_i σ_j ρ_ij

webapp/core.js 的 paramRows() 用同一套算法，兩邊由 tests/test_param_display.py 對照。
"""
from __future__ import annotations

import math
import re
from typing import Optional

from .units import HC_eVnm

CM1_TO_EV = HC_eVnm * 1e-7
HBAR_eV_s = 6.582119569e-16
EPS0 = 8.854187817e-12

_KEY = re.compile(r'^L(\d+)__(.+)$')
_OSC = re.compile(r'^oscillators_(\d+)__(\w+)$')
_POLE = re.compile(r'^poles__(uv|ir)__(\w+)$')

TYPE_ABBR = {'lorentz': 'Lor', 'gaussian': 'Gau', 'harmonic': 'Har', 'drude': 'Drd',
             'drude_rt': 'Drude(ρ,τ)', 'drude_qc': 'Drude-QC', 'tauc_lorentz': 'Tauc-Lor', 'cody_lorentz': 'Cody-Lor',
             'tolo': 'TOLO', 'cppb': 'CPPB', 'cpm0': 'CPM0', 'cpm1': 'CPM1', 'cpm2': 'CPM2',
             'cpm3': 'CPM3', 'tanguy': 'Tanguy'}
STYLED = ('lorentz', 'gaussian', 'harmonic', 'drude', 'tolo', 'cppb')
PNAME = {'amp': 'Amp', 'en': 'En', 'br': 'Br', 'Eg': 'Eg', 'Ep': 'Ep', 'Et': 'Et', 'Eu': 'Eu',
         'elo': 'ELO', 'blo': 'BLO', 'mu': 'mu', 'phase': 'Phase', 'R': 'R', 'lng': 'ln g',
         'rho': 'ρ', 'tau': 'τ', 'Q': 'Q', 'temp': 'T'}
KB_eV = 8.617333262e-5


def default_style(t: str) -> Optional[int]:
    t = t.lower()
    if t in ('lorentz', 'harmonic'):
        return 2
    if t == 'drude':
        return 1
    if t in ('gaussian', 'tolo', 'cppb'):
        return 0
    return None


def osc_style(o: dict) -> Optional[int]:
    s = o.get('style')
    return default_style(o.get('type', '')) if s is None or s == '' else int(s)


def wvase_unit(o: dict, k: str) -> str:
    """WVASE 顯示的單位"""
    t = o.get('type', '').lower()
    st = osc_style(o)
    cm = st is not None and st >= 5
    if k == 'rho':
        return 'Ω·cm'
    if k == 'tau':
        return 'fs'
    if k in ('mu', 'lng', 'Q'):
        return ''
    if k == 'temp':
        return 'K'
    if k == 'phase':
        return 'rad'
    if k == 'amp':
        if t == 'drude':
            return {0: 'eV', 1: 'eV²', 5: 'cm⁻¹', 6: 'cm⁻²'}[st]
        if t == 'drude_qc':
            return 'eV²'
        if t in ('lorentz', 'gaussian', 'harmonic'):
            return {1: 'eV', 6: 'cm⁻¹'}.get(st, '')
        if t in ('tauc_lorentz', 'cody_lorentz'):
            return 'eV'
        return ''
    if t in STYLED and cm and k in ('en', 'br', 'elo', 'blo'):
        return 'cm⁻¹'
    return 'eV'


def osc_tag(o: dict) -> str:
    t = o.get('type', '').lower()
    ab = TYPE_ABBR.get(t, t)
    st = osc_style(o)
    return f'{ab}.{st}' if t in STYLED else ab


def _pname(t: str, k: str) -> str:
    if k == 'br' and t in ('tauc_lorentz', 'cody_lorentz'):
        return 'C'
    return PNAME.get(k, k)


# ---------------------------------------------------------------------------
# 由 config 的層 + 參數值 → 解析後的層（每層 e1、poles、oscillators、厚度）
# ---------------------------------------------------------------------------

def pole_A(p: Optional[dict]) -> float:
    if not p:
        return 0.0
    if p.get('A') is not None:
        return float(p['A'])
    pos = float(p.get('position') or 0.0)
    mag = float(p.get('magnitude') or 0.0)
    return mag if pos == 0 else mag * pos * pos


def _merge_pole(base, ov):
    out = dict(base or {})
    ov = dict(ov or {})
    if 'A' in ov:
        out.pop('magnitude', None)
    if 'magnitude' in ov:
        out.pop('A', None)
    out.update(ov)
    return out


def resolve_layer(layer: dict, i: int, vals: dict) -> dict:
    """config 層 + 參數值（'L{i}__…'）→ {'thickness', 'e1', 'poles', 'oscs'}"""
    mat = layer.get('material')
    thk = layer.get('thickness')
    out = {'thickness': vals.get(f'L{i}__thickness', thk if isinstance(thk, (int, float)) else None),
           'e1': None, 'poles': {}, 'oscs': [], 'other': {}}
    if not isinstance(mat, dict):
        return out
    p = mat.get('params') or {}
    if mat.get('model') == 'gen_osc':
        lay = mat.get('layer') or {}
        out['e1'] = p.get('e1_offset', lay.get('e1_offset', 1.0))
        poles = {k: dict(v) for k, v in (lay.get('poles') or {}).items()}
        for k, v in (p.get('poles') or {}).items():
            poles[k] = _merge_pole(poles.get(k), v)
        oscs = [dict(o) for o in (mat.get('oscillators') or [])]
        for j, po in enumerate(p.get('oscillators') or []):
            if j < len(oscs) and isinstance(po, dict):
                oscs[j].update(po)
        out['poles'], out['oscs'] = poles, oscs
    else:
        out['other'] = dict(p)
    pre = f'L{i}__'
    for key, v in vals.items():
        if not key.startswith(pre):
            continue
        rest = key[len(pre):]
        if rest == 'e1_offset':
            out['e1'] = v
            continue
        m = _OSC.match(rest)
        if m and int(m.group(1)) < len(out['oscs']):
            out['oscs'][int(m.group(1))][m.group(2)] = v
            continue
        m = _POLE.match(rest)
        if m:
            d = out['poles'].setdefault(m.group(1), {'position': 0.0})
            if m.group(2) == 'A':
                d.pop('magnitude', None)
            elif m.group(2) == 'magnitude':
                d.pop('A', None)
            d[m.group(2)] = v
            continue
        if rest != 'thickness':
            out['other'][rest] = v
    return out


# ---------------------------------------------------------------------------
# 物理量
# ---------------------------------------------------------------------------

def drude_wp2_gamma(o: dict) -> tuple:
    st = osc_style(o)
    k = CM1_TO_EV if st >= 5 else 1.0
    amp, br = float(o.get('amp') or 0), float(o.get('br') or 0)
    wp2 = amp * br * k * k if st in (0, 5) else amp * k * k
    return max(wp2, 0.0), br * k


def rho_tau_from(wp_eV: float, g_eV: float) -> tuple:
    """(ωp, Γ) [eV] → (ρ [μΩ·cm], τ [fs])；ρ = ħΓ/(ε0 ωp²)，τ = ħ/Γ"""
    rho = HBAR_eV_s * g_eV / (EPS0 * wp_eV ** 2) * 1e8 if wp_eV > 0 else math.inf
    tau = HBAR_eV_s / g_eV * 1e15 if g_eV > 0 else math.inf
    return rho, tau


def drude_qc_rho_dc(wp_eV: float, g_eV: float, Q: float, T_K: float) -> float:
    """量子修正 Drude 的直流電阻率 [μΩ·cm]（Kern 2024）：σ_DC = σ0·[1 − Q²(1 − √(πk_BT/ħΓ))]"""
    rho_opt = rho_tau_from(wp_eV, g_eV)[0]
    if not math.isfinite(rho_opt) or g_eV <= 0:
        return math.inf
    f = 1.0 - Q * Q * (1.0 - math.sqrt(math.pi * KB_eV * max(T_K, 0.0) / g_eV))
    return rho_opt / f if f > 0 else math.inf


def _qc_temp(o: dict) -> float:
    v = o.get('temp')
    return 300.0 if v is None or v == '' else float(v)


def wp_gamma_from_rt(rho_ohm_cm: float, tau_fs: float) -> tuple:
    rho = rho_ohm_cm * 0.01
    tau = tau_fs * 1e-15
    g = HBAR_eV_s / tau
    wp = HBAR_eV_s * math.sqrt(1.0 / (EPS0 * rho * tau))
    return wp, g


def peak_params(o: dict) -> tuple:
    """(ε2 峰高, En eV, Br eV)，同 dispersion.GenOscOscillator.peak_params"""
    st = osc_style(o)
    cm = st >= 5
    base = st - 5 if cm else st
    k = CM1_TO_EV if cm else 1.0
    en, br = float(o.get('en') or 0) * k, float(o.get('br') or 0) * k
    amp = float(o.get('amp') or 0) * (k if st == 6 else 1.0)
    a = amp if base == 0 else amp / br if base == 1 else amp * en / br
    return a, en, br


def style_factor(o: dict) -> tuple:
    """TOLO / CPPB：(A_eff, en eV, br eV, k)"""
    st = osc_style(o)
    cm = st >= 5
    base = st - 5 if cm else st
    k = CM1_TO_EV if cm else 1.0
    en, br = float(o.get('en') or 0) * k, float(o.get('br') or 0) * k
    a = float(o.get('amp') or 0) * (k if st == 6 else 1.0)
    a = a if base == 0 else a / br if base == 1 else a * en / br
    return a, en, br, k


def report_quantities(o: dict) -> list:
    """報告模式：一個振盪器的 [(名稱, 單位, f(o))]"""
    t = o.get('type', '').lower()
    if t == 'drude':
        def wp(x): return math.sqrt(drude_wp2_gamma(x)[0])
        def g(x): return drude_wp2_gamma(x)[1]
        return [('ωp', 'eV', wp), ('Γ', 'eV', g),
                ('ρ', 'μΩ·cm', lambda x: rho_tau_from(wp(x), g(x))[0]),
                ('τ', 'fs', lambda x: rho_tau_from(wp(x), g(x))[1])]
    if t == 'drude_rt':
        def wg(x): return wp_gamma_from_rt(float(x['rho']), float(x['tau']))
        return [('ωp', 'eV', lambda x: wg(x)[0]), ('Γ', 'eV', lambda x: wg(x)[1]),
                ('ρ', 'μΩ·cm', lambda x: float(x['rho']) * 1e6), ('τ', 'fs', lambda x: float(x['tau']))]
    if t == 'drude_qc':
        def wq(x): return math.sqrt(max(float(x.get('amp') or 0), 0.0))
        def gq(x): return float(x.get('br') or 0)
        def qq(x): return float(x.get('Q') or 0)
        return [('ωp', 'eV', wq), ('Γ', 'eV', gq), ('Q', '', qq),
                ('k_F·l ≈ 1/Q', '', lambda x: 1.0 / qq(x) if qq(x) > 0 else math.inf),
                ('ρ（光學，σ0）', 'μΩ·cm', lambda x: rho_tau_from(wq(x), gq(x))[0]),
                ('ρ_DC（推算）', 'μΩ·cm', lambda x: drude_qc_rho_dc(wq(x), gq(x), qq(x), _qc_temp(x))),
                ('τ', 'fs', lambda x: rho_tau_from(wq(x), gq(x))[1])]
    if t == 'lorentz':
        return [('E0', 'eV', lambda x: peak_params(x)[1]), ('γ', 'eV', lambda x: peak_params(x)[2]),
                ('Δε', '', lambda x: peak_params(x)[0] * peak_params(x)[2] / peak_params(x)[1])]
    if t == 'harmonic':
        def de(x):
            a, en, br = peak_params(x)
            return a * br * en / (en * en + br * br / 4)
        return [('E0', 'eV', lambda x: peak_params(x)[1]), ('γ', 'eV', lambda x: peak_params(x)[2]),
                ('Δε', '', de)]
    if t == 'gaussian':
        return [('中心', 'eV', lambda x: peak_params(x)[1]), ('FWHM', 'eV', lambda x: peak_params(x)[2]),
                ('ε2 峰值', '', lambda x: peak_params(x)[0])]
    if t == 'tolo':
        return [('A', '', lambda x: style_factor(x)[0]),
                ('E_LO', 'eV', lambda x: float(x.get('elo') or 0) * style_factor(x)[3]),
                ('Γ_LO', 'eV', lambda x: float(x.get('blo') or 0) * style_factor(x)[3]),
                ('E_TO', 'eV', lambda x: style_factor(x)[1]), ('Γ_TO', 'eV', lambda x: style_factor(x)[2])]
    if t == 'cppb':
        return [('A', '', lambda x: style_factor(x)[0]), ('Eg', 'eV', lambda x: style_factor(x)[1]),
                ('Γ', 'eV', lambda x: style_factor(x)[2]),
                ('mu', '', lambda x: float(x.get('mu', -0.5))), ('Phase', 'rad', lambda x: float(x.get('phase') or 0))]
    keys = {'tauc_lorentz': ['amp', 'en', 'br', 'Eg'],
            'cody_lorentz': ['amp', 'en', 'br', 'Eg', 'Ep', 'Et', 'Eu'],
            'tanguy': ['amp', 'Eg', 'br', 'R', 'lng']}.get(t, ['amp', 'en', 'br'])
    lab = {'amp': 'A', 'en': 'E0'}
    return [(lab.get(k, _pname(t, k)), wvase_unit(o, k), (lambda kk: lambda x: float(x.get(kk) or 0))(k))
            for k in keys]


# ---------------------------------------------------------------------------
# 表格
# ---------------------------------------------------------------------------

class _Row:
    __slots__ = ('key', 'layer', 'label', 'unit', 'fn', 'deps', 'param')

    def __init__(self, key, layer, label, unit, fn, deps, param=None):
        self.key, self.layer, self.label, self.unit = key, layer, label, unit
        self.fn, self.deps, self.param = fn, deps, param


def _osc_of(rest):
    m = _OSC.match(rest)
    return (int(m.group(1)), m.group(2)) if m else (None, None)


def _rows(layers: list, vary: list, mode: str) -> list:
    """建立要顯示的列（每列：從解析後的層算值的函式 + 它依賴的擬合參數）"""
    rows = []
    by_layer: dict = {}
    for n in vary:
        m = _KEY.match(n)
        if not m or int(m.group(1)) >= len(layers):
            rows.append(_Row(n, None, None, None, None, [n], param=n))
            continue
        by_layer.setdefault(int(m.group(1)), []).append(n)
    for i in sorted(by_layer):
        names = by_layer[i]
        L = resolve_layer(layers[i], i, {})
        deps = [n for n in names]
        done = set()
        for n in names:
            rest = _KEY.match(n).group(2)
            if rest == 'thickness':
                rows.append(_Row(n, i, 'Thickness', 'nm', lambda R: R['thickness'], [n], param=n))
            elif rest == 'e1_offset':
                rows.append(_Row(n, i, 'e1 Offset' if mode == 'wvase' else 'ε1 offset', '',
                                 lambda R: R['e1'], [n], param=n))
            elif _POLE.match(rest):
                side, k = _POLE.match(rest).groups()
                num = '#1' if side == 'uv' else '#2'
                if mode == 'wvase':
                    if k == 'position':
                        rows.append(_Row(n, i, f'Pole {num} Pos', 'eV',
                                         lambda R, s=side: float(R['poles'][s].get('position') or 0), [n], param=n))
                    else:
                        rows.append(_Row(n, i, f'Pole {num} Mag', 'eV²',
                                         lambda R, s=side: pole_A(R['poles'][s]), deps,
                                         param=n if k == 'A' else None))
                elif ('pole', side) not in done:
                    done.add(('pole', side))
                    pos0 = float((L['poles'].get(side) or {}).get('position') or 0)
                    if pos0 == 0:
                        rows.append(_Row(n, i, f'Pole {num}（0 eV）ωp', 'eV',
                                         lambda R, s=side: math.sqrt(max(pole_A(R['poles'][s]), 0)), deps))
                    else:
                        rows.append(_Row(n, i, f'Pole {num} 位置', 'eV',
                                         lambda R, s=side: float(R['poles'][s].get('position') or 0), deps))
                        rows.append(_Row(n + '#de', i, f'Pole {num} Δε1(0)', '',
                                         lambda R, s=side: pole_A(R['poles'][s]) / float(R['poles'][s]['position']) ** 2,
                                         deps))
            else:
                j, k = _osc_of(rest)
                if j is None or j >= len(L['oscs']):
                    mat = layers[i].get('material')
                    is_ema = isinstance(mat, dict) and str(mat.get('model', '')).lower() == 'ema'
                    if is_ema and rest == 'fraction':
                        if mode == 'wvase':
                            rows.append(_Row(n, i, 'EMA Fraction', '',
                                             lambda R: float(R['other'].get('fraction', 0.0)), [n], param=n))
                        else:
                            rows.append(_Row(n, i, 'EMA 體積分率', '%',
                                             lambda R: float(R['other'].get('fraction', 0.0)) * 100.0, [n]))
                    elif is_ema and rest == 'depolarization':
                        lab = 'Depolarization q' if mode == 'wvase' else '去極化因子 q'
                        rows.append(_Row(n, i, lab, '',
                                         lambda R: float(R['other'].get('depolarization', 1.0 / 3.0)), [n], param=n))
                    else:
                        rows.append(_Row(n, i, rest, '', lambda R, rr=rest: R['other'].get(rr), [n], param=n))
                    continue
                o = L['oscs'][j]
                t = o.get('type', '').lower()
                if mode == 'wvase':
                    rows.append(_Row(n, i, f'osc{j + 1} {osc_tag(o)} {_pname(t, k)}', wvase_unit(o, k),
                                     lambda R, jj=j, kk=k: float(R['oscs'][jj].get(kk) or 0), [n], param=n))
                elif ('osc', j) not in done:
                    done.add(('osc', j))
                    tag = TYPE_ABBR.get(t, t)
                    for q, (lab, unit, f) in enumerate(report_quantities(o)):
                        rows.append(_Row(f'L{i}__oscillators_{j}#{q}', i, f'osc{j + 1} {tag} {lab}', unit,
                                         lambda R, jj=j, ff=f: ff(R['oscs'][jj]), deps))
    return rows


def _eval(row, layers, vals):
    if row.layer is None:
        return vals.get(row.param)
    R = resolve_layer(layers[row.layer], row.layer, vals)
    try:
        v = row.fn(R)
        return None if v is None else float(v)
    except (ZeroDivisionError, ValueError, KeyError, TypeError):
        return None


def _jac(row, layers, vals, vary_in_row):
    """數值 Jacobian（中央差分，相對步長 1e-6）"""
    J = {}
    for n in vary_in_row:
        p = float(vals[n])
        h = 1e-6 * max(abs(p), 1e-3)
        up, dn = dict(vals), dict(vals)
        up[n], dn[n] = p + h, p - h
        a, b = _eval(row, layers, up), _eval(row, layers, dn)
        if a is None or b is None or not math.isfinite(a) or not math.isfinite(b):
            J[n] = math.nan
        else:
            J[n] = (a - b) / (2 * h)
    return J


def propagate(J: dict, err: dict, corr: Optional[list], corr_names: Optional[list]) -> Optional[float]:
    """σ_q = sqrt(Σ_ij J_i J_j σ_i σ_j ρ_ij)；全部 J = 0 時回傳 None（與擬合參數無關）"""
    names = [n for n, v in J.items() if v != 0]
    if not names:
        return None
    # 有參數無法決定（誤差為 NaN）→ 換算的量也無法決定（與 core.js 相同）
    for n in names:
        e = (err or {}).get(n)
        if e is not None and isinstance(e, (int, float)) and math.isnan(float(e)):
            return float('nan')
    idx = {n: k for k, n in enumerate(corr_names or [])}
    s = 0.0
    for a in names:
        for b in names:
            ea, eb = (err or {}).get(a), (err or {}).get(b)
            if ea is None or eb is None or not math.isfinite(J[a]) or not math.isfinite(J[b]):
                return None
            if a == b:
                r = 1.0
            elif corr is not None and a in idx and b in idx:
                r = corr[idx[a]][idx[b]]
                if r is None:
                    return None
            else:
                r = 0.0
            s += J[a] * J[b] * float(ea) * float(eb) * float(r)
    return math.sqrt(max(s, 0.0))


def param_rows(layers: list, params: dict, vary: list, errors: Optional[dict] = None,
               correlation: Optional[list] = None, corr_names: Optional[list] = None,
               mode: str = 'wvase', start: Optional[dict] = None,
               corr_by_error: Optional[dict] = None) -> list:
    """參數表。

    layers: config['layers']（webapp buildConfig 的 job.model.layers）
    params: 擬合後所有參數值；vary: 擬合的參數名
    errors: {'fom90': {...}, 'stat': {...}, …}，每種誤差各自傳遞
    回傳 [{'key', 'layer', 'label', 'unit', 'direct', 'value', 'start', 'err': {name: σ}}]
    direct = True：這列就是擬合參數本身（值、誤差、Profile 區間都可直接沿用）
    """
    if mode not in ('wvase', 'report'):
        raise ValueError(f'未知顯示模式 {mode!r}')
    errors = errors or {}
    out = []
    for row in _rows(layers, list(vary), mode):
        val = _eval(row, layers, params)
        st = _eval(row, layers, {**params, **start}) if start else None
        if row.param is not None:
            err = {k: (e or {}).get(row.param) for k, e in errors.items()}
        else:
            J = _jac(row, layers, params, [n for n in row.deps if n in params])
            err = {
                k: propagate(J, e, (corr_by_error or {}).get(k, correlation), corr_names)
                for k, e in errors.items()
            }
        out.append({'key': row.key, 'layer': row.layer, 'label': row.label, 'unit': row.unit,
                    'direct': row.param is not None, 'value': val, 'start': st, 'err': err})
    return out
