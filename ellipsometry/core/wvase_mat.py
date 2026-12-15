"""
WVASE .mat 檔解析器

支援兩種 WVASE 材料檔格式：

    1. 表格式 (tabulated)               ✅ 完整支援
        comment
        eV  或 nm
        NK  或 e1e2
        <x>  <col2>  <col3>
        ...

    2. GenOsc 模型                       ⚠️ 部分支援
        comment
        GENOSC
        <flags 14 個數> ─→ flags[0] = 振盪器數量 N
        <UV_pos UV_mag IR_pos IR_mag e1_offset Egap>
        <fit_range_min fit_range_max fit_range_step>  (eV，僅供顯示)
        <oscillator 1>  format: 1 TYPE STYLE P1 P2 P3 P4 P5 P6 P7
        <oscillator 2>
        ...

GenOsc 公式（WVASE 對應）：
    ε(E) = e1_offset
         + UV_mag / (UV_pos² − E²)         (UV pole, 對 ε1 貢獻)
         + IR_mag / (IR_pos² − E²)         (IR pole)
         + Σᵢ ε_osc_i(E)

WVASE 振盪器類型代號（部分逆向）：
    來源：ivergara/Genosc-Parser GitHub + 自行對照
    0  = Lorentz       (Amp, En, Br)              ✅
    2  = Gaussian      (Amp, En, Br)              ⚠️ amp 慣例可能不同
    6  = Drude         (Amp, Br)                  ✅
    7  = Tauc-Lorentz  (Amp, En, Br, Eg)          ⚠️ 推測，amp 可能不同
    其他 → 警告並用 Lorentz 近似

⚠️ 已知限制：
   - 複雜多振盪器 GenOsc 模型（如 MgO_g.mat 含 9 個 Gauss/TL）
     會給錯誤結果，因為 WVASE 的 Gaussian/TL amp 慣例（integrated area？）
     與我們不同
   - 解法：對應材料用 refractiveindex.info 抓 tabulated 版本，
     或用 WVASE 自己跑一次後匯出成 NK 表格式

✅ 已驗證 OK：
   - Tabulated NK / e1e2 (Silicon.mat, SiO2_jaw.mat)
   - 純 pole 模型 (Sapphire_e/o_sell.mat) — 0.4% 內

Usage:
    from ellipsometry.core.wvase_mat import read_wvase_mat
    sapph = read_wvase_mat('data/substrate/Sapphire_e_sell.mat')
    n, k = sapph.n_k(np.array([500.0]))   # 1.773 (vs WVASE 1.766, 0.4%)
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

from .dispersion import (
    DispersionModel, Pointwise, GenOsc, GenOscOscillator, Pole,
)
from .units import eV_to_nm


# WVASE 振盪器類型對照
# 來源：ivergara/Genosc-Parser GitHub + 反推 NbN/MgO/SiO 案例
_WVASE_OSC_TYPES = {
    0:  'lorentz',         # 確認 (GitHub parser + 對照 SiO_Palik_g)
    2:  'gaussian',        # 確認 (GitHub parser)
    6:  'drude',           # 確認 (GitHub parser, 2 params)
    7:  'tauc_lorentz',    # (Amp, En, C, Eg)；Sapphire_tl.mat、MgO_g.mat 的 Eg 7.6–8.5 eV 合理
    26: 'cody_lorentz',    # (Amp, En, Br, Eg, Ep, Et, Eu) 7 參數，見 SiO_Palik_g.mat（推論）
}


def read_wvase_mat(path: str | Path) -> DispersionModel:
    """讀 WVASE .mat 檔，自動偵測格式並回傳對應 dispersion model

    Returns
    -------
    Pointwise (若為表格式) 或 GenOsc (若為 GenOsc 模型)
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'找不到 .mat 檔：{path}')

    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        lines = [ln.rstrip('\r\n') for ln in f]

    if len(lines) < 3:
        raise ValueError(f'檔案太短：{path}')

    # 第 2 行決定格式
    fmt_line = lines[1].strip().upper()
    if fmt_line == 'GENOSC':
        return _parse_genosc(lines, name=path.stem)
    if fmt_line in ('EV', 'NM', 'UM', 'MICRONS', 'A', 'ANGSTROMS'):
        return _parse_tabulated(lines, name=path.stem)
    raise ValueError(f'未知 .mat 格式 (line 2 = {lines[1]!r}): {path}')


# =============================================================================
# 表格式
# =============================================================================

def _parse_tabulated(lines: list[str], name: str) -> Pointwise:
    """解析 tabulated 格式（eV/nm + NK/e1e2 + 3 col 數據）"""
    unit = lines[1].strip().lower()       # 'ev' / 'nm' / 'um'（microns）/ 'a'（Å）
    data_type = lines[2].strip().upper()  # 'NK' or 'E1E2'

    # 4 行起為資料
    rows = []
    for ln in lines[3:]:
        ln = ln.strip()
        if not ln:
            continue
        try:
            parts = [float(x) for x in ln.replace(',', ' ').split()]
        except ValueError:
            continue
        if len(parts) >= 3:
            rows.append(parts[:3])
    if not rows:
        raise ValueError(f'{name}: 找不到資料')

    arr = np.array(rows)
    x = arr[:, 0]
    c1 = arr[:, 1]
    c2 = arr[:, 2]

    # 統一轉成 (nm, n, k)
    if unit == 'nm':
        wl_nm = x.copy()
    elif unit in ('um', 'microns'):
        wl_nm = x * 1000.0
    elif unit in ('a', 'angstroms'):
        wl_nm = x / 10.0
    else:
        valid_e = np.isfinite(x) & (x > 0)
        x = x[valid_e]
        c1 = c1[valid_e]
        c2 = c2[valid_e]
        if x.size == 0:
            raise ValueError(f'{name}: 沒有有效的正能量（eV > 0）數據')
        wl_nm = eV_to_nm(x)

    if data_type == 'NK':
        n_arr, k_arr = c1, c2
    elif data_type == 'E1E2':
        eps = c1 + 1j * c2
        nc = np.sqrt(eps)
        nc = np.where(nc.imag < 0, np.conj(nc), nc)
        n_arr, k_arr = nc.real, nc.imag
    else:
        raise ValueError(f'{name}: 未知 data type {data_type!r}')

    valid = np.isfinite(wl_nm) & (wl_nm > 0) & np.isfinite(n_arr) & np.isfinite(k_arr)
    wl_nm, n_arr, k_arr = wl_nm[valid], n_arr[valid], k_arr[valid]
    if wl_nm.size == 0:
        raise ValueError(f'{name}: 沒有有效的光學常數數據')

    # 反轉成升冪並去除重複波長（PchipInterpolator 要求嚴格遞增）
    order = np.argsort(wl_nm)
    wl_s, n_s, k_s = wl_nm[order], n_arr[order], k_arr[order]
    wl_u, uniq_idx = np.unique(wl_s, return_index=True)
    if wl_u.size < 2:
        raise ValueError(f'{name}: 有效不重複波長點數不足 2 點（僅 {wl_u.size} 點）')
    return Pointwise(
        wl_u, n_s[uniq_idx], k_s[uniq_idx],
        method='pchip', name=name,
    )


# =============================================================================
# GenOsc 模型
# =============================================================================

def _parse_floats(s: str) -> list[float]:
    """解析一行內所有數字，容忍科學記號與多空白"""
    out = []
    for tok in s.replace(',', ' ').split():
        try:
            out.append(float(tok))
        except ValueError:
            pass
    return out


def _parse_genosc(lines: list[str], name: str) -> GenOsc:
    """解析 WVASE GenOsc 模型"""
    # 找到 GENOSC 行的索引
    gen_idx = None
    for i, ln in enumerate(lines):
        if ln.strip().upper() == 'GENOSC':
            gen_idx = i
            break
    if gen_idx is None:
        raise ValueError(f'{name}: 找不到 GENOSC 標記')
    if gen_idx + 2 >= len(lines):
        raise ValueError(f'{name}: GENOSC 檔案不完整（缺少參數行）')

    # Line gen_idx+1: flags (14 numbers)
    flags = _parse_floats(lines[gen_idx + 1])
    n_osc = int(flags[0]) if flags else 0

    # Line gen_idx+2: poles + offset+egap (6 numbers)
    # [UV_pos, UV_mag, IR_pos, IR_mag, e1_offset, Egap]
    poles_row = _parse_floats(lines[gen_idx + 2])
    if len(poles_row) < 6:
        poles_row += [0.0] * (6 - len(poles_row))
    uv_pos, uv_mag, ir_pos, ir_mag, e1_offset, egap = poles_row[:6]

    # Line gen_idx+3: fit range (3 numbers, 略過)
    # gen_idx+4 起：N 個 osc 行（n_osc == 0 時不可誤讀檔尾其他數字列）
    osc_lines = []
    if n_osc > 0:
        for ln in lines[gen_idx + 4:]:
            s = ln.strip()
            if not s:
                continue
            vals = _parse_floats(s)
            if len(vals) >= 3:
                osc_lines.append(vals)
            if len(osc_lines) >= n_osc:
                break

    oscillators = []
    for vals in osc_lines:
        osc = _parse_osc_line(vals, name)
        if osc is not None:
            oscillators.append(osc)

    # 建 GenOsc model
    # WVASE pole 公式（Vol.2 GenOsc Pole #1 & #2）：ε1_pole = A / (En² − E²)，A 單位 eV²。
    # .mat 存的就是 A（Pole Mag），Pole 直接用 A，數值和 WVASE 畫面一樣。
    # En = 0（0 eV IR pole）時為 −A / E²。
    uv_pole = None
    ir_pole = None
    if uv_mag != 0 and uv_pos > 0:
        uv_pole = Pole(position=uv_pos, A=uv_mag)
    if ir_mag != 0 and ir_pos >= 0:
        ir_pole = Pole(position=ir_pos, A=ir_mag)

    return GenOsc(
        e1_offset=e1_offset,
        Egap=egap,
        uv_pole=uv_pole,
        ir_pole=ir_pole,
        oscillators=oscillators,
    )


def _parse_osc_line(vals: list[float], name: str):
    """解析單一振盪器行：[1 TYPE 0 P1 P2 P3 P4 P5 P6 P7]

    回傳 GenOscOscillator 或 None（無法解析時）

    WVASE 振盪器標準形式：
        type=0  (Lorentz):       依 style 換算，預設 Amp · En² / (En² − E² − iBr·E)
        type=2  (Gaussian):      Gaussian 振盪器（KK 解析 Dawson 函數）
        type=7  (Tauc-Lorentz):  TL 公式含 Eg

    我們 Lorentz 同公式，Tauc-Lorentz 同公式，可直接對應。
    """
    if len(vals) < 6:
        return None
    # 前三個整數：[1, TYPE, 0/other]
    osc_type_code = int(vals[1])
    osc_name = _WVASE_OSC_TYPES.get(osc_type_code)
    is_fallback = False

    if osc_name is None:
        warnings.warn(f'{name}: 未支援的 WVASE 振盪器 type={osc_type_code}, '
                      f'用 lorentz 近似 (前 3 個參數)',
                      stacklevel=3)
        osc_name = 'lorentz'
        is_fallback = True

    # 參數從 index 3 開始
    p = vals[3:]
    amp = p[0] if len(p) > 0 else 0.0
    en  = p[1] if len(p) > 1 else 0.0
    br  = p[2] if len(p) > 2 else 0.0
    if osc_name == 'drude':
        # Drude 沒有 En：參數順序 Amp, Br（依 Genosc-Parser 的 DrudeOsc(row[3], row[4])）。
        # 尚未用 WVASE 實際存出的 Drude .mat 驗證；若第 2 欄是 0 而第 3 欄 > 0，
        # 當成 Amp, En(=0), Br 的排法。
        b1 = p[1] if len(p) > 1 else 0.0
        b2 = p[2] if len(p) > 2 else 0.0
        en, br = 0.0, (b1 if b1 > 0 or b2 <= 0 else b2)
    eg  = p[3] if (len(p) > 3 and osc_name in ('tauc_lorentz', 'cody_lorentz')) else 0.0
    extra = {}
    if osc_name == 'cody_lorentz':
        extra = {'Ep': p[4] if len(p) > 4 else 0.0,
                 'Et': p[5] if len(p) > 5 else 0.0,
                 'Eu': p[6] if len(p) > 6 else 0.0}
    # 第三欄 = WVASE style（0/1/2 eV、5/6/7 cm⁻¹；手冊 Vol2 8-9）。
    # 例：MgO_g.mat 的 '1 0 5 …' = Lor.5（En 396.66 cm⁻¹ = MgO TO 聲子）
    # Drude：Drd.0 / Drd.1（eV）、Drd.5 / Drd.6（cm⁻¹）；手冊 Vol2 8-20
    raw_style = int(vals[2])
    if is_fallback:
        style = None
    elif osc_name in ('lorentz', 'gaussian', 'harmonic'):
        style = raw_style if raw_style in (0, 1, 2, 5, 6, 7) else None
    elif osc_name == 'drude':
        style = raw_style if raw_style in (0, 1, 5, 6) else None
    else:
        style = None
    return GenOscOscillator(
        type=osc_name, amp=amp, en=en, br=br, Eg=eg, active=True, style=style, **extra,
    )


# =============================================================================
# 自測：python -m ellipsometry.core.wvase_mat
# =============================================================================

if __name__ == '__main__':
    import sys
    test_files = sys.argv[1:] if len(sys.argv) > 1 else [
        'data/substrate/Sapphire_e_sell.mat',
        'data/substrate/Sapphire_o_sell.mat',
        'data/substrate/MgO_g.mat',
        'data/substrate/SiO2_jaw.mat',
        'data/substrate/Silicon.mat',
    ]

    expected = {
        'Sapphire_e_sell': ('500 nm n_e', 1.7660, 1.768),
        'Sapphire_o_sell': ('500 nm n_o', 1.7742, 1.776),
        'SiO2_jaw':        ('500 nm n', 1.4624, 1.464),
        'Silicon':         ('500 nm n', 4.30, 4.32),
    }

    for f in test_files:
        try:
            print(f'\n=== {f} ===')
            mat = read_wvase_mat(f)
            wl = np.array([300, 500, 800, 1500.0])
            n, k = mat.n_k(wl)
            for w, nn, kk in zip(wl, n, k):
                print(f'  λ={w:5.0f} nm: n={nn:.4f}  k={kk:.4f}')
            # 驗證 500nm 值
            stem = Path(f).stem
            if stem in expected:
                label, expect_val, tol = expected[stem]
                idx = list(wl).index(500.0)
                ok = abs(n[idx] - expect_val) < (tol - expect_val + 0.005)
                mark = '✓' if ok else '✗'
                print(f'  Expected {label} ≈ {expect_val:.4f}, '
                      f'got {n[idx]:.4f} {mark}')
        except Exception as e:
            print(f'  ✗ 失敗：{type(e).__name__}: {e}')
