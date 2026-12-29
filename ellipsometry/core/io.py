"""
WVASE / 通用 .dat 檔讀取模組

支援格式：
    1. WVASE 長格式（每個 AOI 一個區段，以 "% AOI = xx" 標記）
       % nm  Psi  Delta  Err(Psi)  Err(Delta)
       % AOI = 65.000
       300.000  22.140  150.320  0.020  0.100
       ...
       % AOI = 70.000
       300.000  25.670  148.110  0.020  0.100

    2. WVASE 寬格式（一個 row 含所有 AOI 的 Psi/Delta）
       nm  Psi_65  Del_65  Psi_70  Del_70  Psi_75  Del_75
       300  22.14  150.32  25.67  148.11  29.01  145.88

    3. Ψ、Δ 分開的兩個檔（可沒有 header，用檔名含 psi / del 分辨）
       read_psi_delta(['s_psi_70.dat'], ['s_del_70.dat'])
       欄位：nm 值（角度從檔名）、nm 值1 值2 …、或 nm AOI 值

    4. 通用穿透格式
       nm  T
       300  0.85
       ...

API：
    data = read_reflection('sample_R.dat')           # 自動偵測格式
    data = read_reflection('sample_R.dat', format='wvase_long')
    t    = read_transmission('sample_T.dat')

回傳 dataclass:
    EllipsometryData(wavelength, angles, psi, delta, sigma_psi, sigma_delta)
    TransmissionData(wavelength, T, sigma_T)
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Optional

import numpy as np
try:                      # pandas 只用來加速讀檔；瀏覽器版（Pyodide）不載 pandas 以縮短下載
    import pandas as pd
except ImportError:       # pragma: no cover - exercised in the web build
    pd = None


# =============================================================================
# 資料容器
# =============================================================================

@dataclass
class EllipsometryData:
    """反射 ellipsometry 量測資料

    Attributes
    ----------
    wavelength : ndarray (Nw,)
        波長 (nm)，遞增排序
    angles : list[float]
        入射角 (度)
    psi : ndarray (Nw, Nangle)
        Ψ 值 (度)
    delta : ndarray (Nw, Nangle)
        Δ 值 (度)
    sigma_psi, sigma_delta : ndarray (Nw, Nangle) or None
        測量誤差 (度)，沒有則為 None
    source : str
        原始檔案路徑（紀錄用）
    """
    wavelength: np.ndarray
    angles: list[float]
    psi: np.ndarray
    delta: np.ndarray
    sigma_psi: Optional[np.ndarray] = None
    sigma_delta: Optional[np.ndarray] = None
    source: str = ''
    # WVASE %Depolarization 資料型別（單位 %，(Nw, Nangle)），沒有則為 None
    depol: Optional[np.ndarray] = None
    sigma_depol: Optional[np.ndarray] = None
    x_unit: str = 'nm'              # 原檔橫軸單位（'nm'、'ev'、'um' 等，已換算為 nm）

    @property
    def n_wavelength(self) -> int:
        return len(self.wavelength)

    @property
    def n_angle(self) -> int:
        return len(self.angles)

    def crop_wavelength(self, w_min: float, w_max: float) -> 'EllipsometryData':
        """截取波長範圍，回傳新物件（不改原物件）"""
        mask = (self.wavelength >= w_min) & (self.wavelength <= w_max)
        return EllipsometryData(
            wavelength=self.wavelength[mask],
            angles=self.angles,
            psi=self.psi[mask],
            delta=self.delta[mask],
            sigma_psi=self.sigma_psi[mask] if self.sigma_psi is not None else None,
            sigma_delta=self.sigma_delta[mask] if self.sigma_delta is not None else None,
            source=self.source,
            depol=self.depol[mask] if self.depol is not None else None,
            sigma_depol=self.sigma_depol[mask] if self.sigma_depol is not None else None,
            x_unit=self.x_unit,
        )

    def __repr__(self):
        if self.n_wavelength == 0:
            return f'EllipsometryData(0 λ, angles={self.angles})'
        return (f'EllipsometryData({self.n_wavelength} λ, angles={self.angles}, '
                f'range=[{self.wavelength.min():.0f}, {self.wavelength.max():.0f}] nm)')


@dataclass
class TransmissionData:
    """穿透量測資料

    angle：量測入射角（度）；polarization：'u'（非偏振，uT / 一般 T）、'p'（pT）、's'（sT）。
    0° 時三種相同。模型的 T 依這兩個值計算（tmm_calc.calculate 的 T_aoi_deg / T_pol）。
    """
    wavelength: np.ndarray
    T: np.ndarray
    sigma_T: Optional[np.ndarray] = None
    angle: float = 0.0
    source: str = ''
    unit: str = 'fraction'          # 'fraction' (0–1) 或 'percent' (原檔為 0–100%，已除以 100)
    x_unit: str = 'nm'              # 原檔橫軸單位（'nm'、'ev'、'um' 等，已換算為 nm）
    polarization: str = 'u'         # 'u' / 'p' / 's'

    def crop_wavelength(self, w_min: float, w_max: float) -> 'TransmissionData':
        mask = (self.wavelength >= w_min) & (self.wavelength <= w_max)
        return TransmissionData(
            wavelength=self.wavelength[mask],
            T=self.T[mask],
            sigma_T=self.sigma_T[mask] if self.sigma_T is not None else None,
            angle=self.angle,
            source=self.source,
            unit=self.unit,
            x_unit=self.x_unit,
            polarization=self.polarization,
        )

    def __repr__(self):
        rng = (f'[{self.wavelength.min():.0f}, {self.wavelength.max():.0f}] nm'
               if len(self.wavelength) else 'empty')
        return (f'TransmissionData({len(self.wavelength)} λ, {self.polarization}T AOI={self.angle}°, '
                f'range={rng})')


def _nearest_measured(wl: np.ndarray, tw: np.ndarray) -> np.ndarray:
    """每個 T 量測點（tw，遞增）最近的反射波長索引；只看兩者重疊的範圍。"""
    cand = np.flatnonzero((wl >= tw[0]) & (wl <= tw[-1]))
    if cand.size == 0:
        return cand
    tol = 1e-8 + 1e-5 * np.abs(tw)
    t_in = tw[(tw >= wl.min() - tol) & (tw <= wl.max() + tol)]
    cand = cand[np.argsort(wl[cand], kind='stable')]
    x = wl[cand]
    hi = np.clip(np.searchsorted(x, t_in), 0, x.size - 1)
    lo = np.maximum(hi - 1, 0)
    return np.unique(cand[np.where(np.abs(t_in - x[lo]) <= np.abs(x[hi] - t_in), lo, hi)])


def _same_wl(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """檔案小數位數或 eV 換算造成的差異（0.05 nm 或萬分之一）不算「波長不同」"""
    return np.abs(a - b) <= np.maximum(0.05, 1e-4 * np.abs(a))


def grid_mismatch_note(r_wl, t_wl) -> Optional[str]:
    """反射與穿透的波長點不同時回傳一句說明，相同時回傳 None（和 core.js gridMismatchNote 相同）。"""
    r = np.sort(np.asarray(r_wl, dtype=float))
    t = np.sort(np.asarray(t_wl, dtype=float))
    if r.size == 0 or t.size == 0:
        return None
    if r.size == t.size and np.all(_same_wl(r, t)):
        return None
    common = int(np.sum(np.any(_same_wl(r[:, None], t[None, :]), axis=1)))
    return (f'反射和穿透的波長點不同：反射 {r.size} 點（{r[0]:.0f}–{r[-1]:.0f} nm），'
            f'穿透 {t.size} 點（{t[0]:.0f}–{t[-1]:.0f} nm），相同的有 {common} 點')


def fill_sigma_T(sigma, valid) -> tuple:
    """補上壞掉的 T 誤差：valid 的點裡 σ 不是正有限值的，用其他好點的中位數代替

    回傳 (σ 或 None, 補了幾點)；沒有任何好點時 σ = None（改用 weighting.sigma_T）。
    """
    s = np.asarray(sigma, dtype=float)
    ok = np.isfinite(s) & (s > 0)
    good = ok & np.asarray(valid, dtype=bool)
    n_bad = int(np.sum(np.asarray(valid, dtype=bool) & ~ok))
    if not good.any():
        return None, n_bad
    return np.where(ok, s, float(np.median(s[good]))), n_bad


def align_transmission(T: TransmissionData, wavelength: np.ndarray) -> TransmissionData:
    """把穿透資料對齊到反射波長網格；超出 T 實測波長範圍的點設為 NaN（不外插）。

    兩者波長點不同時，每個 T 量測點只對應到最近的一個反射波長（該處的值由 T 內插），其餘設為 NaN。
    這樣用到的 T 點數不會多於實際量到的點數；若把稀疏的 T 內插到每個反射波長，
    同一批量測會被重複計算，誤差棒會太小。
    """
    wl = np.asarray(wavelength, dtype=float)
    tw = np.asarray(T.wavelength, dtype=float)
    tv = np.asarray(T.T, dtype=float)
    ts = np.asarray(T.sigma_T, dtype=float) if T.sigma_T is not None else None
    if tw.size == wl.size and np.allclose(tw, wl):
        return T
    good = np.isfinite(tw) & np.isfinite(tv)      # NaN 點不能進內插，會把旁邊的好點也變成 NaN
    tw, tv = tw[good], tv[good]
    if ts is not None:
        ts, _ = fill_sigma_T(ts[good], np.ones(int(good.sum()), dtype=bool))   # 先補再內插，壞的 σ 才不會影響旁邊的點
    if tw.size == 0:
        nan = np.full(wl.shape, np.nan, dtype=float)
        return TransmissionData(
            wavelength=wl, T=nan,
            sigma_T=(np.full(wl.shape, np.nan, dtype=float) if ts is not None else None),
            angle=T.angle, source=T.source, unit=T.unit, x_unit=T.x_unit,
            polarization=T.polarization,
        )
    if tw.size > 1 and np.any(np.diff(tw) < 0):
        order = np.argsort(tw)
        tw, tv = tw[order], tv[order]
        if ts is not None:
            ts = ts[order]
    T_al = np.interp(wl, tw, tv, left=np.nan, right=np.nan)
    sig_al = np.interp(wl, tw, ts, left=np.nan, right=np.nan) if ts is not None else None
    unused = np.ones(wl.shape, dtype=bool)
    unused[_nearest_measured(wl, tw)] = False
    T_al[unused] = np.nan
    if sig_al is not None:
        sig_al[unused] = np.nan
    return TransmissionData(
        wavelength=wl, T=T_al, sigma_T=sig_al, angle=T.angle, source=T.source,
        unit=T.unit, x_unit=T.x_unit, polarization=T.polarization,
    )


# =============================================================================
# 主要 API
# =============================================================================

def read_reflection(path: str | Path, format: str = 'auto',
                    x_unit: str = 'auto') -> EllipsometryData:
    """讀反射 ellipsometry 資料

    Parameters
    ----------
    path : str or Path
    format : 'auto' / 'wvase_long' / 'wvase_wide' / 'generic'
        'auto' 會嘗試自動偵測
    x_unit : 'auto' / 'nm' / 'eV'
        橫軸單位。'auto' 時 WVASE 檔依單位行、簡易檔看標頭是否明示 eV，否則預設 nm。

    Returns
    -------
    EllipsometryData
    """
    x_unit = _normalize_x_unit(x_unit)
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'找不到檔案：{path}')

    if format == 'auto':
        format = _detect_format(path)

    if format == 'wvase_real':
        return _read_wvase_real(path, x_unit=x_unit)
    if format == 'wvase_long':
        return _read_wvase_long(path, x_unit=x_unit)
    if format == 'wvase_wide':
        return _read_wvase_wide(path, x_unit=x_unit)
    if format == 'generic':
        # 嘗試先當寬格式再退回長格式
        try:
            return _read_wvase_wide(path, x_unit=x_unit)
        except Exception:
            return _read_wvase_long(path, x_unit=x_unit)
    raise ValueError(f'不支援的格式: {format}')


_T_PERCENT_HEADER_RE = re.compile(
    r'(%T\b|T\s*%|T\s*\(\s*%\s*\)|\(\s*%\s*T?\s*\)|\bpercent\b|百分比)',
    re.IGNORECASE,
)


def _header_mentions_percent(lines: list[str]) -> bool:
    """檢查資料前標頭是否明確標示穿透率單位為 %（忽略行首 % / # 註解前綴）"""
    for raw in lines[:20]:
        s = raw.strip()
        if not s:
            continue
        # 去掉行首註解符號再看是不是數值行
        if not s.startswith(('%', '#')):
            toks = s.split('%')[0].strip().replace(',', ' ').split()
            if len(toks) >= 2:
                try:
                    float(toks[0]); float(toks[1])
                    break
                except ValueError:
                    pass
        body = re.sub(r'^[%#]+\s*', '', s)
        if _T_PERCENT_HEADER_RE.search(body):
            return True
    return False


_X_EV_HEADER_RE = re.compile(
    r'(?:^|[\s,;(\[_/])ev(?:$|[\s,;)\]_/])|(?:energy|photon|hnu|hv)[_\s]*ev\b',
    re.IGNORECASE,
)
_X_NM_HEADER_RE = re.compile(
    r'(?:^|[\s,;(\[_/])nm(?:$|[\s,;)\]_/])|wavelength[_\s]*nm\b',
    re.IGNORECASE,
)


def _normalize_x_unit(x_unit: str) -> str:
    u = str(x_unit or 'auto').strip().lower()
    if u not in ('auto', 'nm', 'ev'):
        raise ValueError(f'不支援的橫軸單位設定：{x_unit!r}（可用 auto / nm / eV）')
    return u


def _header_x_unit(lines: list[str]) -> str:
    """從簡易文字檔前 20 行（數據行之前）偵測橫軸單位：明示 eV 回傳 'ev'，否則一律預設 'nm'。"""
    non_comment = []
    comments = []
    for raw in lines[:20]:
        s = raw.strip()
        if not s:
            continue
        if s.startswith(('%', '#')):
            comments.append(re.sub(r'^[%#]+\s*', '', s))
            continue
        toks = s.split('%')[0].strip().replace(',', ' ').split()
        if len(toks) >= 2:
            try:
                float(toks[0]); float(toks[1])
                break
            except ValueError:
                pass
        non_comment.append(s)
    for group in (non_comment, comments):
        for body in group:
            if _X_EV_HEADER_RE.search(body) and not _X_NM_HEADER_RE.search(body):
                return 'ev'
            if _X_NM_HEADER_RE.search(body):
                return 'nm'
    return 'nm'


def read_transmission(path: str | Path, unit: str = 'auto',
                      x_unit: str = 'auto') -> TransmissionData:
    """讀穿透資料

    支援兩種格式：
        簡易：兩欄 nm,T（或三欄含 σ）；標頭明示 eV 時自動換算成 nm（預設 nm）
        WVASE 真實：開頭 't' + RTmethod[...]，欄位
            <pT>  <nm>  <AOI>  <T>  <σ_T>

    unit : 'auto' | 'fraction' | 'percent'
        - WVASE 真實 pT 檔依手冊（Vol4 p.13）為 0–1 絕對穿透率，auto 時一律視為 fraction（不除以 100）。
        - 簡易兩欄檔在 auto 時若標頭明示 %（例如 %T、T(%)、(%)）或最大值 > 1.5 則視為 percent（除以 100）。
    x_unit : 'auto' | 'nm' | 'eV'
        橫軸單位。'auto' 時 WVASE 檔依單位行、簡易檔看標頭是否明示 eV，否則預設 nm。
    """
    if unit not in ('auto', 'fraction', 'percent'):
        raise ValueError(f'不支援的穿透率單位設定：{unit!r}（可用 auto / fraction / percent）')
    x_unit = _normalize_x_unit(x_unit)
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'找不到檔案：{path}')

    # 偵測是否為 WVASE 真實格式
    with _open_text(path) as f:
        head_lines = [next(f, '') for _ in range(20)]
    head = ''.join(head_lines[:5])

    if re.search(r'RTmethod\[', head):
        return _read_transmission_wvase_real(path, unit=unit, x_unit=x_unit)

    # 簡易格式：直接 pandas / numpy
    df = _fast_load(path)
    if df.shape[1] < 2:
        raise ValueError(f'穿透檔需至少 2 欄 (nm, T)，實際 {df.shape[1]} 欄')

    wavelength = df.iloc[:, 0].to_numpy(dtype=float)
    T = df.iloc[:, 1].to_numpy(dtype=float)
    sigma_T = df.iloc[:, 2].to_numpy(dtype=float) if df.shape[1] >= 3 else None

    resolved_x = _header_x_unit(head_lines) if x_unit == 'auto' else x_unit
    if resolved_x != 'nm':
        wavelength = to_nm(wavelength, resolved_x)
    if wavelength.size > 1 and np.any(np.diff(wavelength) < 0):
        order = np.argsort(wavelength)
        wavelength = wavelength[order]
        T = T[order]
        if sigma_T is not None:
            sigma_T = sigma_T[order]

    if unit == 'auto':
        is_pct = _header_mentions_percent(head_lines) or (T.size > 0 and float(np.nanmax(T)) > 1.5)
        resolved = 'percent' if is_pct else 'fraction'
    else:
        resolved = unit

    if resolved == 'percent':
        T = T / 100.0
        if sigma_T is not None:
            sigma_T = sigma_T / 100.0

    return TransmissionData(
        wavelength=wavelength, T=T, sigma_T=sigma_T,
        angle=0.0, source=str(path), unit=resolved, x_unit=resolved_x,
    )


def _read_transmission_wvase_real(path: Path, unit: str = 'auto',
                                  x_unit: str = 'auto') -> TransmissionData:
    """WVASE 真實 T 檔：
        t
        RTmethod[...]
        Original[...]
        nm
        pT  <nm>  <AOI>  <T>  <σ_T>

    依 WVASE 手冊 Vol4 p.13，WVASE 穿透資料（pT / sT / uT）一律為 0–1 絕對分數：
    unit='auto' 永遠視為分數，不依數值大小自動除以 100（低穿透的檔可到 ~0.001）。
    只有明確指定 unit='percent' 才除以 100。

    入射角（第 2 欄）與偏振（pT → 'p'、sT → 's'、uT / T → 'u'）會保存下來，模型的 T
    依該角度與偏振計算。同一個檔混了不同入射角或偏振時直接報錯（請分檔載入）。
    """
    pol_of = {'pT': 'p', 'sT': 's', 'uT': 'u', 'T': 'u'}
    rows, pols = [], []
    with _open_text(path) as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            # 第一欄如果是 'pT' / 'sT' 等字母前綴 → 記下偏振，跳過該欄
            pol = 'u'
            try:
                vals = list(map(float, parts))
            except ValueError:
                if len(parts) >= 5 and parts[0] in pol_of:
                    try:
                        vals = list(map(float, parts[1:]))
                    except ValueError:
                        continue
                    pol = pol_of[parts[0]]
                else:
                    continue
            rows.append(vals)
            pols.append(pol)

    if not rows:
        raise ValueError(f'找不到數據於 {path}')
    ncol = min(len(r) for r in rows)
    arr = np.array([r[:ncol] for r in rows], dtype=float)

    # 預期欄位：nm AOI T σ_T（4 欄）；少於 4 欄沿用舊行為（第 2 欄為 T，視為 0°）
    resolved_x = wvase_unit(_header_lines(path)) if x_unit == 'auto' else x_unit
    wavelength = to_nm(arr[:, 0], resolved_x)
    if arr.shape[1] >= 4:
        aoi = arr[:, 1]
        T = arr[:, 2]
        sigma_T = arr[:, 3]
    else:
        aoi = np.zeros(arr.shape[0])
        T = arr[:, 1]
        sigma_T = None

    angles = np.unique(np.round(aoi, 6))
    if angles.size > 1:
        raise ValueError(f'這個 T 檔含多個入射角（{", ".join(f"{a:g}°" for a in angles)}）；'
                         '目前一次只能擬合一個入射角的 T，請分成單一角度的檔再載入')
    upol = sorted(set(pols))
    if len(upol) > 1:
        raise ValueError(f'這個 T 檔混了不同偏振（{", ".join(p + "T" for p in upol)}）；請分成單一偏振的檔再載入')
    angle = float(angles[0])
    polarization = upol[0]

    # 排序
    s = np.argsort(wavelength)
    wavelength = wavelength[s]
    T = T[s]
    if sigma_T is not None:
        sigma_T = sigma_T[s]

    resolved = 'fraction' if unit == 'auto' else unit
    if resolved == 'percent':
        T = T / 100.0
        if sigma_T is not None:
            sigma_T = sigma_T / 100.0

    return TransmissionData(
        wavelength=wavelength, T=T, sigma_T=sigma_T,
        angle=angle, source=str(path), unit=resolved, x_unit=resolved_x,
        polarization=polarization,
    )


# =============================================================================
# 內部：格式偵測
# =============================================================================

def _sniff_encoding(path) -> str:
    """文字資料檔的編碼：UTF-16（有 BOM，或沒有 BOM 但一半位元組是 0）、UTF-8（含 BOM）

    有些 Windows 工具把 .dat 存成 UTF-16；舊版一律當 UTF-8 讀，字元間夾著 \\x00，
    VASEmethod[ 認不出來，最後報「寬格式 header 找不到 Psi_xx 欄」。網頁端 core.js normalizeTextBytes 同規則。
    """
    with open(path, 'rb') as f:
        head = f.read(512)
    if head.startswith((b'\xff\xfe', b'\xfe\xff')):
        return 'utf-16'
    if head.startswith(b'\xef\xbb\xbf'):
        return 'utf-8-sig'
    n = len(head) & ~1
    half = n // 2
    if half >= 2:
        even = head[0:n:2].count(0)
        odd = head[1:n:2].count(0)
        if odd > 0.4 * half and even < 0.1 * half:
            return 'utf-16-le'
        if even > 0.4 * half and odd < 0.1 * half:
            return 'utf-16-be'
    return 'utf-8'


def _open_text(path):
    """依 _sniff_encoding 開檔；換行 CRLF / LF / CR 都由 Python 的 universal newlines 處理"""
    return open(path, 'r', encoding=_sniff_encoding(path), errors='ignore')


def _read_text(path) -> str:
    with _open_text(path) as f:
        return f.read()


_AOI_PATTERN = re.compile(r'AOI\s*=\s*([\d.]+)', re.IGNORECASE)


def _detect_format(path: Path) -> str:
    """偵測檔案格式：wvase_real / wvase_long / wvase_wide"""
    with _open_text(path) as f:
        head = ''.join([next(f, '') for _ in range(50)])

    # WVASE 真實檔：開頭 'r' 或 't'，第 2 行 VASEmethod[...] 或 RTmethod[...]
    if re.search(r'(VASEmethod|RTmethod)\[', head):
        return 'wvase_real'
    if _AOI_PATTERN.search(head):
        return 'wvase_long'
    # 看 header 有沒有 Psi_xx / Del_xx 之類的欄位
    if re.search(r'(Psi|Ψ)[_\-]?\d+', head, re.IGNORECASE):
        return 'wvase_wide'
    # 預設嘗試寬格式
    return 'wvase_wide'


# =============================================================================
# 內部：快速讀檔
# =============================================================================

def _fast_load(path: Path, comment: str = '%', skip_blank: bool = True) -> pd.DataFrame:
    """pandas C 引擎讀數值資料（比 np.loadtxt 快 5-10x）

    自動：
    - 跳過 '%' 或 '#' 開頭的註解行（並剝除行尾註解）
    - 自動偵測 header（第一個含字母的非註解行）
    - 支援空白與逗號分隔
    """
    with _open_text(path) as f:
        lines = f.readlines()

    cleaned = []
    for line in lines:
        for ch in ('%', '#'):
            idx = line.find(ch)
            if idx != -1:
                line = line[:idx]
        s = line.strip()
        if not s:
            if not skip_blank:
                cleaned.append('')
            continue
        cleaned.append(s.replace(',', ' '))

    # 資料前可以有好幾行文字（例如「Sample X」再一行「nm T」）：只留最接近資料的那行當 header。
    # 舊版只認第一行，第二行文字被當成資料，float('nm') 報錯（JS 端則讀得進來，兩邊不一致）
    def _is_numeric_line(s: str) -> bool:
        try:
            [float(t) for t in s.split()]
            return True
        except ValueError:
            return False
    first_num = next((i for i, s in enumerate(cleaned) if s and _is_numeric_line(s)), None)
    if first_num is not None and first_num > 1:
        cleaned = cleaned[first_num - 1:]

    has_header = False
    if cleaned:
        tokens = cleaned[0].split()
        for t in tokens:
            try:
                float(t)
            except ValueError:
                has_header = True
                break

    if pd is None:
        return _NumpyTable.from_lines(cleaned, [], has_header)
    if not cleaned:
        return pd.DataFrame()
    if has_header:
        # header 欄名比資料欄少（例如「nm T」配三欄 nm、T、σ）時，pandas 會把多出來的
        # 前幾欄當 index，波長變成 T、T 變成 σ。這裡補齊欄名，第 0 欄永遠是波長
        names = cleaned[0].split()
        ncol = _data_ncol(cleaned[1:])
        if ncol > len(names):
            names = names + [f'_col{i}' for i in range(len(names), ncol)]
        return pd.read_csv(
            StringIO('\n'.join(cleaned[1:]) + '\n'),
            sep=r'\s+', engine='c', header=None, names=names, index_col=False,
            skip_blank_lines=skip_blank,
            dtype=np.float64, on_bad_lines='skip',
        )
    return pd.read_csv(
        StringIO('\n'.join(cleaned) + '\n'),
        sep=r'\s+', engine='c',
        header=None,
        skip_blank_lines=skip_blank,
        dtype=np.float64, on_bad_lines='skip',
    )


def _data_ncol(lines) -> int:
    """資料行最常見的欄數（只看能全部轉成數字的行；沒有資料行時回 0）"""
    counts = {}
    for ln in lines:
        toks = ln.split()
        if not toks:
            continue
        try:
            [float(t) for t in toks]
        except ValueError:
            continue
        counts[len(toks)] = counts.get(len(toks), 0) + 1
    return max(counts, key=lambda k: (counts[k], k)) if counts else 0


class _NumpyTable:
    """沒有 pandas 時 _fast_load 的替代品：只實作本模組用到的 DataFrame 介面"""

    class _Col:
        def __init__(self, a):
            self._a = a

        def to_numpy(self, dtype=None):
            return np.asarray(self._a, dtype=dtype) if dtype is not None else self._a

    class _ILoc:
        def __init__(self, t):
            self._t = t

        def __getitem__(self, key):
            return _NumpyTable._Col(self._t._data[key])

    def __init__(self, data: np.ndarray, columns: list):
        self._data = data
        self.columns = columns
        self.shape = data.shape
        self.iloc = _NumpyTable._ILoc(self)

    def __len__(self):
        return len(self._data)

    def __getitem__(self, col):
        return _NumpyTable._Col(self._data[:, self.columns.index(col)])

    @classmethod
    def from_lines(cls, lines, skiprows, has_header):
        skip = set(skiprows)
        body = [ln.split('%')[0].split() for i, ln in enumerate(lines) if i not in skip]
        body = [t for t in body if t]
        columns = None
        if has_header and body:
            columns, body = body[0], body[1:]
        rows = []
        for t in body:
            try:
                rows.append([float(x) for x in t])
            except ValueError:
                continue                       # 同 pandas on_bad_lines='skip'
        ncol_data = _data_ncol([' '.join(map(str, r)) for r in rows])
        if columns:
            columns = list(columns)
            if ncol_data > len(columns):      # header 欄名比資料欄少：補齊，第 0 欄永遠是波長
                columns += [f'_col{i}' for i in range(len(columns), ncol_data)]
            ncol = len(columns)
            # header 比資料欄多時，同 pandas：缺的欄補 NaN
            rows = [r + [np.nan] * (ncol - len(r)) if len(r) == ncol_data < ncol else r for r in rows]
        else:
            ncol = max((len(r) for r in rows), default=0)
        if ncol == 0:
            return cls(np.empty((0, 0), dtype=float), [])
        rows = [r for r in rows if len(r) == ncol]
        if not rows:
            return cls(np.empty((0, ncol), dtype=float), columns if columns else list(range(ncol)))
        data = np.array(rows, dtype=float).reshape(-1, ncol)
        return cls(data, columns if columns else list(range(ncol)))


# =============================================================================
# 內部：WVASE 長格式（多 AOI 區段）
# =============================================================================

def _wvase_to_tmm_delta(delta):
    """WVASE 慣例 Δ（0–360°）→ 內部 tmm 慣例（[-180, 180]）：Δ_tmm = 180° − Δ_WVASE

    所有反射讀檔（WVASE 原始檔、長／寬格式、Ψ/Δ 分開檔預設）都假設檔案是 WVASE 慣例，
    和畫面顯示、匯出一致：讀進來再存出去，Δ 不變。
    """
    return (180.0 - np.asarray(delta, dtype=float) + 180.0) % 360.0 - 180.0


def _read_wvase_long(path: Path, x_unit: str = 'auto') -> EllipsometryData:
    """讀 WVASE 長格式：每個 AOI 一個區段，以 '% AOI = xx' 標記"""
    with _open_text(path) as f:
        lines = f.readlines()

    # 分區段：找 AOI 標記
    sections: list[tuple[float, list[str]]] = []
    cur_aoi: Optional[float] = None
    cur_lines: list[str] = []

    for line in lines:
        m = _AOI_PATTERN.search(line)
        if m:
            if cur_aoi is not None:
                sections.append((cur_aoi, cur_lines))
            cur_aoi = float(m.group(1))
            cur_lines = []
        elif cur_aoi is not None:
            # 去掉行尾 % / # 註解（例如「400 20 100 % note」），整行註解就變成空行
            stripped = line.split('%')[0].split('#')[0].strip()
            if stripped:
                # 非數字 token → header，跳過
                try:
                    [float(t) for t in stripped.split()]
                    cur_lines.append(stripped)
                except ValueError:
                    pass

    if cur_aoi is not None:
        sections.append((cur_aoi, cur_lines))

    if not sections:
        raise ValueError(f'找不到任何 "AOI = xxx" 區段於 {path}')

    # 解析每個區段：[wavelength, psi, delta, (err_psi, err_delta)]
    parsed = []
    for aoi, data_lines in sections:
        if not data_lines:
            raise ValueError(f'AOI={aoi}° 區段沒有數據列')
        vals = [list(map(float, ln.split())) for ln in data_lines]
        ncol = min(len(v) for v in vals)          # 欄數不一的區段取共同欄數，避免 ragged array
        rows = np.array([v[:ncol] for v in vals])
        if rows.ndim != 2 or rows.shape[1] < 3:
            raise ValueError(f'AOI={aoi}° 區段欄位 < 3（需至少 nm, Psi, Delta）')
        parsed.append((aoi, rows))

    # 取共同波長（以第一段為基準，檢查所有段一致）
    resolved_x = _header_x_unit(lines[:20]) if x_unit == 'auto' else x_unit
    ref_w = parsed[0][1][:, 0]
    for aoi, rows in parsed[1:]:
        if len(rows) != len(ref_w) or not np.allclose(rows[:, 0], ref_w, atol=1e-6):
            raise ValueError(f'AOI={aoi}° 與第一段的波長不一致')

    angles = [aoi for aoi, _ in parsed]
    psi = np.column_stack([rows[:, 1] for _, rows in parsed])    # (Nw, Nangle)
    delta = np.column_stack([rows[:, 2] for _, rows in parsed])
    delta = _wvase_to_tmm_delta(delta)

    # 誤差欄（若有）
    sigma_psi = sigma_delta = None
    if parsed[0][1].shape[1] >= 5:
        sigma_psi = np.column_stack([rows[:, 3] for _, rows in parsed])
        sigma_delta = np.column_stack([rows[:, 4] for _, rows in parsed])

    if resolved_x != 'nm':
        ref_w = to_nm(ref_w, resolved_x)
    order = np.argsort(ref_w)
    ref_w = ref_w[order]
    psi = psi[order]
    delta = delta[order]
    if sigma_psi is not None:
        sigma_psi = sigma_psi[order]
        sigma_delta = sigma_delta[order]

    return EllipsometryData(
        wavelength=ref_w, angles=angles,
        psi=psi, delta=delta,
        sigma_psi=sigma_psi, sigma_delta=sigma_delta,
        source=str(path), x_unit=resolved_x,
    )



# =============================================================================
# WVASE .dat 的單位行（第 4 行，通常是 nm；也可能是 eV、Å、µm、cm⁻¹）
# =============================================================================

from .units import HC_eVnm

_HC_UNIT = HC_eVnm
_UNIT_TO_NM = {
    'nm': lambda x: x,
    'a': lambda x: x / 10.0, 'å': lambda x: x / 10.0, 'angstrom': lambda x: x / 10.0,
    'angstroms': lambda x: x / 10.0, 'ang': lambda x: x / 10.0,
    'um': lambda x: x * 1000.0, 'µm': lambda x: x * 1000.0, 'μm': lambda x: x * 1000.0,
    'micron': lambda x: x * 1000.0, 'microns': lambda x: x * 1000.0,
    'ev': lambda x: _HC_UNIT / x,
    'cm-1': lambda x: 1e7 / x, '1/cm': lambda x: 1e7 / x, 'cm^-1': lambda x: 1e7 / x,
    'cm⁻¹': lambda x: 1e7 / x, 'wavenumber': lambda x: 1e7 / x, 'wavenumbers': lambda x: 1e7 / x,
}
_FILE_TAGS = {'r', 't', 'rt', 'e', 'dpole', 'pt', 'st'}


def wvase_unit(header_lines) -> str:
    """從 WVASE .dat 的檔頭（資料行之前的那幾行）找單位行，回傳正規化後的單位

    單位行是只有一個字、不含 [ ] 的那一行（'r'、't' 這類檔頭標記除外）。
    找不到就當 nm（舊檔沒有單位行）；有單位行但不認得就丟錯，不要悄悄當成 nm。
    """
    first = True
    for line in header_lines:
        t = line.strip()
        if not t:
            continue
        is_first, first = first, False
        if '[' in t or len(t.split()) != 1:
            continue
        u = t.lower()
        if u in _FILE_TAGS:
            continue
        if u in _UNIT_TO_NM:
            return u
        if is_first:
            # WVASE 格式第一行固定是註解／樣品名（如 SampleA、NbTiN_15nm），不會是單位行
            continue
        raise ValueError(f'不認得的單位行「{t}」：可用 nm、eV、Å（A）、µm（um）、cm-1')
    return 'nm'


def to_nm(x, unit: str):
    """單位行的數值 → nm"""
    x = np.asarray(x, dtype=float)
    if unit != 'nm' and np.any(x <= 0):
        raise ValueError(f'單位是 {unit} 時，第一欄不能有 0 或負值')
    return _UNIT_TO_NM[unit](x)


def _header_lines(path: Path, max_lines: int = 20) -> list:
    """資料行之前的檔頭（遇到第一個數字開頭或 E/dpolE/pT 資料行就停）"""
    out = []
    with _open_text(path) as f:
        for _ in range(max_lines):
            line = f.readline()
            if not line:
                break
            parts = line.split()
            if not parts:
                continue
            first = parts[0]
            if len(parts) >= 3 and first.lower() in ('e', 'dpole', 'pt', 'st', 't'):
                break
            try:
                float(first)
                break
            except ValueError:
                out.append(line)
    return out

# =============================================================================
# 內部：WVASE 真實格式（VASEmethod[...] header + AOI 為欄位）
# =============================================================================

def _read_wvase_real(path: Path, x_unit: str = 'auto') -> EllipsometryData:
    """讀真實 WVASE 匯出格式

        r                                          ← 檔頭 'r' (反射) 或 't' (穿透)
        VASEmethod[...]                            ← 儀器設定元資料
        Original[xxx.dat]                          ← 原始檔名
        nm                                         ← 波長單位
        <nm>  <AOI>  <Psi>  <Delta>  <σ_Psi>  <σ_Delta>
        ...

    ⚠️ Δ convention 自動轉換：
       WVASE Δ 用 ρ = (rp/rs)* (共軛) 慣例
       本程式內部與 tmm 套件用 Δ_tmm = arg(-rp/rs) 慣例
       關係：Δ_tmm = 180° − Δ_WVASE
       讀檔時直接套用，使用者不用煩惱
    """
    rows = []
    dpol_rows = []
    with _open_text(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            first = parts[0]
            # 帶標籤的資料行（WVASE 新格式，推論）：'E wl aoi Ψ Δ σΨ σΔ'、'dpolE wl aoi dp σdp'
            tag = first.lower()
            if tag in ('e', 'dpole'):
                try:
                    vals = list(map(float, parts[1:]))
                except ValueError:
                    continue
                if tag == 'e' and len(vals) >= 4:
                    rows.append(vals)
                elif tag == 'dpole' and len(vals) >= 3:
                    dpol_rows.append(vals)
                continue
            # 跳過 header 行（非數字開頭）
            try:
                float(first)
            except ValueError:
                continue
            if len(parts) < 4:
                continue
            try:
                vals = list(map(float, parts))
            except ValueError:
                continue
            rows.append(vals)

    if not rows:
        raise ValueError(f'找不到任何數據行於 {path}')

    min_cols = min(len(x) for x in rows)
    arr = np.array([r[:min_cols] for r in rows])
    if arr.shape[1] < 4:
        raise ValueError(f'欄位 < 4（需 nm AOI Psi Delta）: shape={arr.shape}')
    unit = wvase_unit(_header_lines(path)) if x_unit == 'auto' else x_unit
    if unit != 'nm':
        arr[:, 0] = to_nm(arr[:, 0], unit)
        for v in dpol_rows:
            v[0] = float(to_nm(v[0], unit))

    # 依 AOI 分組
    wl_all = arr[:, 0]
    aoi_all = arr[:, 1]
    psi_all = arr[:, 2]
    delta_all = arr[:, 3]
    has_sigma = arr.shape[1] >= 6
    if has_sigma:
        sp_all = arr[:, 4]
        sd_all = arr[:, 5]
    # 8 欄：... σΔ、%Depol、σ%Depol（推論的匯出格式）
    has_dp = arr.shape[1] >= 8

    unique_aois = sorted(np.unique(aoi_all).tolist())
    # 用第一個 AOI 的波長作基準
    mask0 = aoi_all == unique_aois[0]
    ref_wl = wl_all[mask0]
    # 排序
    sort = np.argsort(ref_wl)
    ref_wl = ref_wl[sort]
    Nw = len(ref_wl)
    Nang = len(unique_aois)

    psi = np.zeros((Nw, Nang))
    delta = np.zeros((Nw, Nang))
    sigma_psi = np.zeros((Nw, Nang)) if has_sigma else None
    sigma_delta = np.zeros((Nw, Nang)) if has_sigma else None

    dp = np.full((Nw, Nang), np.nan) if (has_dp or dpol_rows) else None
    sdp = np.full((Nw, Nang), np.nan) if dp is not None else None
    if has_dp:
        for j, aoi in enumerate(unique_aois):
            m = aoi_all == aoi
            w_m = wl_all[m]
            s_ = np.argsort(w_m)
            if len(w_m) != Nw or not np.allclose(w_m[s_], ref_wl):
                raise ValueError(
                    f'AOI={aoi}° 的波長與第一個 AOI 不一致 '
                    f'(Nw={len(w_m)} vs {Nw})')
            dp[:, j] = arr[m, 6][s_]
            sdp[:, j] = arr[m, 7][s_]
    for vals in dpol_rows:
        wl_v, aoi_v = vals[0], vals[1]
        if aoi_v in unique_aois:
            i = int(np.argmin(np.abs(ref_wl - wl_v)))
            if abs(ref_wl[i] - wl_v) < 1e-6:
                j = unique_aois.index(aoi_v)
                dp[i, j] = vals[2]
                sdp[i, j] = vals[3] if len(vals) > 3 else np.nan

    for j, aoi in enumerate(unique_aois):
        m = aoi_all == aoi
        w = wl_all[m]
        # 按波長排序保持一致
        s = np.argsort(w)
        if len(w) != Nw or not np.allclose(w[s], ref_wl):
            raise ValueError(
                f'AOI={aoi}° 的波長與第一個 AOI 不一致 '
                f'(Nw={len(w)} vs {Nw})')
        psi[:, j] = psi_all[m][s]
        delta[:, j] = delta_all[m][s]
        if has_sigma:
            sigma_psi[:, j] = sp_all[m][s]
            sigma_delta[:, j] = sd_all[m][s]

    # ⚠️ WVASE Δ convention → tmm 內部 convention
    # Δ_tmm = 180° − Δ_WVASE （已驗證對 17nm NbN 樣品 RMSE 從 98° → 3.8°）
    delta = (180.0 - delta + 180) % 360 - 180   # 轉換 + 包到 [-180, 180]

    return EllipsometryData(
        wavelength=ref_wl, angles=unique_aois,
        psi=psi, delta=delta,
        sigma_psi=sigma_psi, sigma_delta=sigma_delta,
        source=str(path),
        depol=dp, sigma_depol=sdp,
        x_unit=unit,
    )


def write_wvase_data(path: str | Path, data: EllipsometryData,
                     comment: str = 'ellipsofit generated data') -> None:
    """寫成 WVASE 匯出格式（讀得回 read_reflection）

    Δ 轉回 WVASE 慣例（Δ_WVASE = 180° − Δ_tmm）。有 %Depol 時寫成 8 欄。
    沒有 σ 時寫 0.01°/0.05° 佔位。
    """
    Nw, Na = data.psi.shape
    sp = data.sigma_psi if data.sigma_psi is not None else np.full((Nw, Na), 0.01)
    sd = data.sigma_delta if data.sigma_delta is not None else np.full((Nw, Na), 0.05)
    d_w = (180.0 - data.delta) % 360.0
    lines = ['r', f'VASEmethod[{comment}]', 'Original[ellipsofit]', 'nm']
    for j, aoi in enumerate(data.angles):
        for i, wl in enumerate(data.wavelength):
            vals = [wl, aoi, data.psi[i, j], d_w[i, j], sp[i, j], sd[i, j]]
            if data.depol is not None:
                sdp = data.sigma_depol[i, j] if data.sigma_depol is not None else 0.1
                vals += [data.depol[i, j], sdp]
            lines.append('\t'.join(f'{v:.8g}' for v in vals))
    Path(path).write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_transmission(path: str | Path, T: TransmissionData,
                       comment: str = 'ellipsofit generated data') -> None:
    """寫成 nm / T（0–1 分數，不是 %）文字檔，有 sigma_T 時加第三欄 σ_T；讀得回 read_transmission 的 auto 偵測"""
    lines = ['% ' + comment]
    if T.sigma_T is not None:
        lines.append('% wavelength_nm  T  sigma_T')
        lines += [f'{w:.6g}\t{t:.8g}\t{s:.6g}' for w, t, s in
                  zip(T.wavelength, T.T, np.broadcast_to(T.sigma_T, np.shape(T.T)))]
    else:
        lines.append('% wavelength_nm  T')
        lines += [f'{w:.6g}\t{t:.8g}' for w, t in zip(T.wavelength, T.T)]
    Path(path).write_text('\n'.join(lines) + '\n', encoding='utf-8')


# =============================================================================
# 光學常數匯出：ε1、ε2 文字檔
# =============================================================================
# 和橢偏儀軟體匯出的 e1e2 .txt 一樣：沒有表頭，每行「波長 nm <tab> ε1 <tab> ε2」，
# CRLF 換行（最後一行也有），波長 %g、ε1/ε2 五位有效數字（%.5g），例如
#   300\t-3.1416\t12.5\r\n
# 預設 300–2000 nm、每 10 nm（171 行）。

E1E2_DEFAULT = (300.0, 2000.0, 10.0)


def e1e2_grid(wmin: float = 300.0, wmax: float = 2000.0, step: float = 10.0) -> np.ndarray:
    """wmin 到 wmax（含）每 step 一點；用整數倍數算，避免累加誤差（300, 310, … 不會變成 309.9999）"""
    if not (step > 0 and wmax >= wmin > 0):
        raise ValueError(f'波長範圍不合理：{wmin}–{wmax} nm，間隔 {step}')
    n = int(round((wmax - wmin) / step))
    if n > 200000:
        raise ValueError('點數太多（超過 200000）')
    return np.round(wmin + step * np.arange(n + 1), 10)


def e1e2_of_material(material, wavelength_nm) -> tuple:
    """色散模型（DispersionModel，或 MaterialLibrary 名稱、create_dispersion 的 spec）→ (ε1, ε2)"""
    if isinstance(material, str):
        from .dispersion import MaterialLibrary
        material = MaterialLibrary.get(material)
    elif isinstance(material, dict):
        from .dispersion import create_dispersion
        material = create_dispersion(material)
    eps = np.asarray(material.n_complex(np.asarray(wavelength_nm, dtype=float))) ** 2
    return np.real(eps), np.imag(eps)


def format_e1e2(wavelength_nm, e1, e2) -> str:
    """三欄 e1e2 文字（CRLF 換行，沒有表頭）"""
    return ''.join('%g\t%.5g\t%.5g\r\n' % (w, a, b) for w, a, b in zip(wavelength_nm, e1, e2))


def write_e1e2(path: str | Path, material, wmin: float = 300.0, wmax: float = 2000.0,
               step: float = 10.0) -> str:
    """把一層膜的 ε1、ε2 寫成 e1e2 .txt（預設 300–2000 nm、每 10 nm），回傳寫出的文字"""
    wl = e1e2_grid(wmin, wmax, step)
    text = format_e1e2(wl, *e1e2_of_material(material, wl))
    with open(path, 'w', encoding='ascii', newline='') as f:
        f.write(text)
    return text


def read_e1e2(path: str | Path) -> tuple:
    """讀 e1e2 .txt（有沒有表頭都可以）→ (波長 nm, ε1, ε2)"""
    rows = []
    for ln in Path(path).read_text(encoding='utf-8', errors='replace').splitlines():
        try:
            v = [float(x) for x in ln.replace(',', ' ').split()]
        except ValueError:
            continue
        if len(v) >= 3:
            rows.append(v[:3])
    if not rows:
        raise ValueError(f'{path}: 找不到三欄數字')
    a = np.array(rows)
    return a[:, 0], a[:, 1], a[:, 2]


# =============================================================================
# 內部：WVASE 寬格式（一 row 含所有 AOI）
# =============================================================================

_COLNAME_PATTERN = re.compile(
    r'^(Psi|Ψ|Del|Delta|Δ|sigma_?Psi|sigma_?Del|Err)[_\-\(\s]*(\d+(?:\.\d+)?)',
    re.IGNORECASE,
)


def _read_wvase_wide(path: Path, x_unit: str = 'auto') -> EllipsometryData:
    """讀 WVASE 寬格式：欄名類似 Psi_65, Del_65, Psi_70, ..."""
    with _open_text(path) as f:
        head_lines = [next(f, '') for _ in range(20)]
    resolved_x = _header_x_unit(head_lines) if x_unit == 'auto' else x_unit
    df = _fast_load(path)
    # 若全部欄名都是整數（0, 1, 2...）代表沒有 header
    if not all(isinstance(c, str) for c in df.columns):
        raise ValueError(f'寬格式必須有 header (例如 Psi_65, Del_65)，{path}')

    # 從欄名抽出 (種類, AOI)
    cols = {'psi': {}, 'delta': {}, 'sigma_psi': {}, 'sigma_delta': {}}
    wavelength_col = df.columns[0]
    for col in df.columns[1:]:
        m = _COLNAME_PATTERN.match(str(col))
        if not m:
            continue
        kind_raw = m.group(1).lower()
        aoi = float(m.group(2))
        kind_map = {
            'psi': 'psi', 'ψ': 'psi',
            'del': 'delta', 'delta': 'delta', 'δ': 'delta',
            'sigma_psi': 'sigma_psi', 'sigmapsi': 'sigma_psi',
            'sigma_del': 'sigma_delta', 'sigmadel': 'sigma_delta',
            'err': None,  # 模糊，留給後續
        }
        kind = kind_map.get(kind_raw)
        if kind is None:
            continue
        cols[kind][aoi] = col

    if not cols['psi']:
        raise ValueError(f'寬格式 header 找不到 Psi_xx 欄：{list(df.columns)}')

    angles = sorted(cols['psi'].keys())
    if set(cols['delta'].keys()) != set(angles):
        raise ValueError(f'Psi 與 Delta 的角度不一致：Psi={list(cols["psi"])}, Delta={list(cols["delta"])}')

    wavelength = df[wavelength_col].to_numpy()
    psi = np.column_stack([df[cols['psi'][a]].to_numpy() for a in angles])
    delta = np.column_stack([df[cols['delta'][a]].to_numpy() for a in angles])
    delta = _wvase_to_tmm_delta(delta)

    sigma_psi = sigma_delta = None
    if set(cols['sigma_psi'].keys()) == set(angles):
        sigma_psi = np.column_stack([df[cols['sigma_psi'][a]].to_numpy() for a in angles])
    if set(cols['sigma_delta'].keys()) == set(angles):
        sigma_delta = np.column_stack([df[cols['sigma_delta'][a]].to_numpy() for a in angles])

    if resolved_x != 'nm':
        wavelength = to_nm(wavelength, resolved_x)
    if wavelength.size > 1 and np.any(np.diff(wavelength) < 0):
        order = np.argsort(wavelength)
        wavelength = wavelength[order]
        psi = psi[order]
        delta = delta[order]
        if sigma_psi is not None:
            sigma_psi = sigma_psi[order]
        if sigma_delta is not None:
            sigma_delta = sigma_delta[order]

    return EllipsometryData(
        wavelength=wavelength, angles=angles,
        psi=psi, delta=delta,
        sigma_psi=sigma_psi, sigma_delta=sigma_delta,
        source=str(path), x_unit=resolved_x,
    )


# =============================================================================
# Ψ、Δ 分開的檔案（可沒有 header，用檔名分辨）
# =============================================================================

_PSI_NAME = re.compile(r'psi|Ψ|ψ', re.IGNORECASE)
_DEL_NAME = re.compile(r'(?<!mo)del|Δ|δ', re.IGNORECASE)   # model 不算
# 檔名或 header 裡的角度：10–89.x 的數字，不接單位（15nm、300s 之類不算）
_ANGLE_TOKEN = re.compile(r'(?<![\d.])(\d{2}(?:\.\d+)?)(?![\d.]|\s*(?:nm|um|µm|mm|s|min|h|k|K|C|°C|%))')


_PSI_HEAD = re.compile(r'(?<![a-z])(psi|ψ)(?![a-z])|Ψ', re.IGNORECASE)
_DEL_HEAD = re.compile(r'(?<![a-z])(del|delta|δ)(?![a-z])|Δ', re.IGNORECASE)
SPLIT_HEADER_HINT = ('檔名沒有 psi／del 時，檔案開頭要有一行 header 標明這是哪一種，'
                     '例如「nm  Psi_70」或「nm  Delta_70」（也可以用 % 或 # 開頭）')


def header_text(text: str, max_lines: int = 20) -> str:
    """資料開始前的文字行（去掉開頭的 % / #），用來看 header 標示"""
    out = []
    for line in text.splitlines()[:max_lines]:
        s = line.strip().lstrip('%#').strip()
        if not s:
            continue
        first = re.split(r'[\s,;]+', s.strip(',; '))[0]
        try:
            float(first)
            if not line.strip().startswith(('%', '#')):
                break
        except ValueError:
            out.append(s)
    return '\n'.join(out)


def classify_psi_delta(name: str, text: Optional[str] = None) -> Optional[str]:
    """判斷是 Ψ 還是 Δ 檔：先看檔名；檔名看不出來就看 header（需要 text）。都不像就回 None"""
    stem = Path(name).stem
    p, d = bool(_PSI_NAME.search(stem)), bool(_DEL_NAME.search(stem))
    if p != d:
        return 'psi' if p else 'delta'
    if text is not None and not (p and d):
        h = header_text(text)
        hp, hd = bool(_PSI_HEAD.search(h)), bool(_DEL_HEAD.search(h))
        if hp != hd:
            return 'psi' if hp else 'delta'
    return None   # 都沒有，或兩個都有（合在一個檔）


def angles_from_text(text: str) -> list[float]:
    """抓出 10–89.x 之間的角度數字（依出現順序，去重）"""
    out = []
    for m in _ANGLE_TOKEN.finditer(text):
        a = float(m.group(1))
        if 10 <= a < 90 and a not in out:
            out.append(a)
    return out


def _numeric_rows(text: str):
    """回傳 (header 文字或 '', 數值列)。'%'/'#' 開頭當註解；第一個非數字行當 header"""
    header, rows = '', []
    for line in text.splitlines():
        s = line.split('%')[0].split('#')[0].strip()
        if not s:
            continue
        parts = re.split(r'[\s,;]+', s.strip(',; '))
        try:
            rows.append([float(x) for x in parts])
        except ValueError:
            if not rows and not header:
                header = s
    if not rows:
        raise ValueError('找不到任何數據行')
    n = min(len(r) for r in rows)
    if n < 2:
        raise ValueError('每行至少要有 2 欄（波長、數值）')
    return header, np.array([r[:n] for r in rows], float)


def _is_angle_column(col: np.ndarray) -> bool:
    u = np.unique(col)
    return 1 <= len(u) <= 12 and len(col) >= 2 * len(u) and np.all((u >= 5) & (u < 90))


def _split_table(text: str, name: str, angles=None, x_unit: str = 'auto') -> tuple:
    """把一個 Ψ 或 Δ 檔讀成 ({角度: (波長, 數值, σ 或 None)}, resolved_x_unit)

    欄位猜法：
      波長, 角度, 值[, σ]     第 2 欄只有少數幾個 5–90 的值、每個重複很多次
      波長, 值               角度從 angles / header / 檔名來，只能一個
      波長, 值1 … 值n        n 個角度
      波長, 值1, σ1 … 值n, σn 欄數 = 2n+1
    """
    resolved_x = _header_x_unit(text.splitlines()[:20]) if x_unit == 'auto' else x_unit
    header, a = _numeric_rows(text)
    if resolved_x != 'nm':
        a = a.copy()
        a[:, 0] = to_nm(a[:, 0], resolved_x)
    ncol = a.shape[1]
    if ncol >= 3 and _is_angle_column(a[:, 1]):
        out = {}
        for ang in np.unique(a[:, 1]):
            g = a[a[:, 1] == ang]
            g = g[np.argsort(g[:, 0])]
            out[float(ang)] = (g[:, 0], g[:, 2], g[:, 3] if ncol >= 4 else None)
        return out, resolved_x
    hint = list(angles) if angles else (angles_from_text(header) or angles_from_text(Path(name).stem))
    k = ncol - 1
    a = a[np.argsort(a[:, 0])]
    wl = a[:, 0]
    if not hint:
        raise ValueError(f'{name}：看不出入射角。請把角度寫在檔名（例如 psi_70.dat）或在網頁填角度')
    n = len(hint)
    if k == n:
        return {float(hint[j]): (wl, a[:, 1 + j], None) for j in range(n)}, resolved_x
    if k == 2 * n:
        return {float(hint[j]): (wl, a[:, 1 + 2 * j], a[:, 2 + 2 * j]) for j in range(n)}, resolved_x
    raise ValueError(f'{name}：有 {k} 個數值欄，但角度是 {hint}（{n} 個），對不起來')


def read_psi_delta(psi_files, delta_files, angles=None, wvase_delta: bool = True,
                   x_unit: str = 'auto') -> EllipsometryData:
    """讀 Ψ、Δ 分開存的檔案並合併

    psi_files, delta_files : 路徑，或 (名稱, 文字) tuple 的 list
    angles : 指定入射角（覆蓋 header / 檔名）
    wvase_delta : Δ 是 WVASE 慣例時轉成 tmm 慣例（Δ_tmm = 180° − Δ_WVASE），同 WVASE 原始檔
    x_unit : 'auto' | 'nm' | 'eV'
    """
    x_unit = _normalize_x_unit(x_unit)
    resolved_units = set()

    def load(items):
        merged = {}
        for it in items:
            name, text = it if isinstance(it, tuple) else (str(it), _read_text(it))
            tbl, xu = _split_table(text, name, angles, x_unit=x_unit)
            resolved_units.add(xu)
            merged.update(tbl)
        return merged

    P, D = load(psi_files), load(delta_files)
    if not P or not D:
        raise ValueError('需要 Ψ 和 Δ 各至少一個檔')
    angs = sorted(set(P) & set(D))
    if not angs:
        raise ValueError(f'Ψ 和 Δ 檔的角度對不上：Ψ={sorted(P)}，Δ={sorted(D)}')
    wl = P[angs[0]][0]

    def on_grid(x, y):
        if len(x) == len(wl) and np.allclose(x, wl, rtol=1e-5, atol=1e-8):
            return y
        if wl[0] < x[0] - 1e-6 or wl[-1] > x[-1] + 1e-6:
            raise ValueError('Ψ、Δ 或各角度的波長範圍不一致，無法對齊')
        return np.interp(wl, x, y)

    def on_grid_angle(x, y):
        if len(x) == len(wl) and np.allclose(x, wl, rtol=1e-5, atol=1e-8):
            return y
        if wl[0] < x[0] - 1e-6 or wl[-1] > x[-1] + 1e-6:
            raise ValueError('Ψ、Δ 或各角度的波長範圍不一致，無法對齊')
        y_rad = np.deg2rad(y)
        ok = np.isfinite(y_rad)
        if np.all(ok):
            return np.rad2deg(np.interp(wl, x, np.unwrap(y_rad)))
        if np.sum(ok) < 2:
            return np.interp(wl, x, y)
        return np.rad2deg(np.interp(wl, x[ok], np.unwrap(y_rad[ok])))

    cols = {k: [] for k in ('psi', 'delta', 'sp', 'sd')}
    for ang in angs:
        pw, pv, ps = P[ang]
        dw, dv, ds = D[ang]
        cols['psi'].append(on_grid(pw, pv))
        cols['delta'].append(on_grid_angle(dw, dv))
        cols['sp'].append(None if ps is None else on_grid(pw, ps))
        cols['sd'].append(None if ds is None else on_grid(dw, ds))
    delta = np.column_stack(cols['delta'])
    if wvase_delta:
        delta = (180.0 - delta + 180) % 360 - 180
    has_sp = all(x is not None for x in cols['sp'])
    has_sd = all(x is not None for x in cols['sd'])
    return EllipsometryData(
        wavelength=wl, angles=[float(x) for x in angs],
        psi=np.column_stack(cols['psi']), delta=delta,
        sigma_psi=np.column_stack(cols['sp']) if has_sp else None,
        sigma_delta=np.column_stack(cols['sd']) if has_sd else None,
        source=';'.join(str(x[0] if isinstance(x, tuple) else x) for x in list(psi_files) + list(delta_files)),
        x_unit='ev' if 'ev' in resolved_units else 'nm',
    )


def read_reflection_files(files, angles=None, wvase_delta: bool = True,
                          x_unit: str = 'auto') -> EllipsometryData:
    """一或多個反射檔：一個就照舊讀；多個就用檔名分 Ψ／Δ 後合併"""
    files = list(files)
    def text_of(f):
        try:
            return _read_text(f)
        except Exception:
            return None
    if len(files) == 1 and classify_psi_delta(str(files[0]), text_of(files[0])) is None:
        return read_reflection(files[0], x_unit=x_unit)
    groups = {'psi': [], 'delta': []}
    for f in files:
        kind = classify_psi_delta(str(f), text_of(f))
        if kind is None:
            raise ValueError(f'{Path(f).name}：檔名和 header 都看不出是 Ψ 還是 Δ。{SPLIT_HEADER_HINT}')
        groups[kind].append(f)
    return read_psi_delta(groups['psi'], groups['delta'], angles=angles,
                          wvase_delta=wvase_delta, x_unit=x_unit)


# =============================================================================
# 命令列自測：python -m ellipsometry.core.io <file>
# =============================================================================

if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print('用法：python -m ellipsometry.core.io <file.dat>')
        sys.exit(1)

    fpath = sys.argv[1]
    print(f'讀取：{fpath}')
    try:
        data = read_reflection(fpath)
        print(f'  → {data}')
        print(f'  Ψ shape: {data.psi.shape}')
        print(f'  Ψ範圍 (deg): [{data.psi.min():.2f}, {data.psi.max():.2f}]')
        print(f'  Δ範圍 (deg): [{data.delta.min():.2f}, {data.delta.max():.2f}]')
        if data.sigma_psi is not None:
            print('  ✓ 含 σ_Ψ, σ_Δ 誤差欄')
    except Exception as e:
        print(f'  反射讀取失敗：{e}')
        print('  嘗試以穿透格式讀取...')
        try:
            t = read_transmission(fpath)
            print(f'  → {t}')
        except Exception as e2:
            print(f'  穿透讀取也失敗：{e2}')
