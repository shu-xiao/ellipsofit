"""
色散模型 (Dispersion Models)

實作模型清單：
    Pointwise          — 從 csv 插值（內建材料 Si, SiO2, Au... 用這個）
    Constant           — 固定 n + ik
    Cauchy             — 透明介電 n = A + B/λ² + C/λ⁴
    Sellmeier          — 寬頻透明 n² = 1 + Σ Bᵢλ²/(λ²-Cᵢ²)
    Lorentz            — 單一 Lorentz 振盪器
    Drude              — 純金屬（自由電子）
    DrudeLorentz       — Drude + N 個 Lorentz
    TaucLorentz        — 非晶半導體（含 Egap）
    Gaussian           — KK consistent Gaussian 振盪器
    GenOsc             — WVASE 風格綜合模型
                         (e1_offset + Egap + UV/IR poles + 多種振盪器混用)

所有模型都實作 epsilon(wavelength_nm) → complex ε(λ) 介面。
"""
from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline

from . import oscillators as _osc
from .units import nm_to_eV, HC_eVnm

# 1 cm⁻¹ 對應的光子能量 (eV)：hc = HC_eVnm (1239.841984 eV·nm) → 1 cm⁻¹ = 1e-7 nm⁻¹
_CM1_TO_EV = HC_eVnm * 1e-7


# =============================================================================
# 抽象基底類別
# =============================================================================

class MaterialRangeWarning(UserWarning):
    """表格材料被要求超出資料範圍的波長（端點常數外推）"""


class NonPassiveWarning(UserWarning):
    """材料在部分波長 ε2 < 0（不符合被動吸收），ñ 會被取共軛"""


# 這兩句提示網頁 JS 核心（webapp/core.js）用一模一樣的字串，改這裡要一起改
NON_PASSIVE_MSG = ('有材料在部分波長 ε2 < 0（不符合被動吸收），計算時 ñ 取了共軛，等於把 ε2 當正值；'
                   '請檢查振盪器參數（例如 TOLO 的 Elo、Blo、Eto、Bto）')
NON_PASSIVE_TOL = 1e-6   # Im(ñ) 小於 −1e-6 才算非被動，避開數值捨入


def range_warning_msg(name: str, lo: float, hi: float) -> str:
    return f'材料 {name} 的 n,k 表格範圍是 {lo:.0f}–{hi:.0f} nm，超出的波長用端點值代替，那段的結果不可靠'


class DispersionModel(ABC):
    """色散模型的抽象基底

    子類別必須實作 epsilon(wavelength_nm)，回傳複數 ε(λ)
    """

    @abstractmethod
    def epsilon(self, wavelength_nm: np.ndarray) -> np.ndarray:
        """回傳複數介電函數 ε(λ) = ε1 + i·ε2"""

    def n_complex(self, wavelength_nm: np.ndarray) -> np.ndarray:
        """回傳複數折射率 ñ = √ε（取主分支 Im(ñ) ≥ 0）"""
        eps = self.epsilon(wavelength_nm)
        n = np.sqrt(eps)
        # 保證 Im(ñ) ≥ 0；ε2 < 0（非被動）時取共軛會把增益變成吸收，所以發 NonPassiveWarning，
        # 不再默默改掉（網頁、桌面版會把它列進「診斷警告」）
        if np.any(np.imag(n) < -NON_PASSIVE_TOL):
            warnings.warn(NON_PASSIVE_MSG, NonPassiveWarning, stacklevel=2)
        n = np.where(n.imag < 0, np.conj(n), n)
        return n

    def n_k(self, wavelength_nm: np.ndarray):
        """回傳 (n, k) 兩個實數陣列"""
        nc = self.n_complex(wavelength_nm)
        return nc.real, nc.imag

    def eps1_eps2(self, wavelength_nm: np.ndarray):
        """回傳 (ε1, ε2) 兩個實數陣列"""
        e = self.epsilon(wavelength_nm)
        return e.real, e.imag


# =============================================================================
# 1. Pointwise — 從 csv 插值（內建材料用）
# =============================================================================

class Pointwise(DispersionModel):
    """從 (wavelength_nm, n, k) 表格插值，支援多種插值法

    method:
        'linear' — np.interp（最快，最簡單，但有折角）
        'cubic'  — scipy CubicSpline（平滑但可能過衝）
        'pchip'  — scipy PchipInterpolator（預設，形狀保留，無過衝）

    超出範圍時用最近端值常數外推並發 MaterialRangeWarning（同一訊息 Python 預設只顯示一次；
    網頁、桌面版會把它列進「診斷警告」）。
    """

    def __init__(self, wavelength_nm, n, k, method: str = 'pchip', name: str = ''):
        wl = np.asarray(wavelength_nm, dtype=float)
        n_arr = np.asarray(n, dtype=float)
        k_arr = np.asarray(k, dtype=float)
        ok = np.isfinite(wl) & (wl > 0) & np.isfinite(n_arr) & np.isfinite(k_arr)
        wl, n_arr, k_arr = wl[ok], n_arr[ok], k_arr[ok]
        sort = np.argsort(wl, kind='stable')
        wl, n_arr, k_arr = wl[sort], n_arr[sort], k_arr[sort]
        # 重複波長（例如 refractiveindex.info 兩段資料接縫，Al2O3_Palik 有 2 處）取平均，
        # 否則 PCHIP / CubicSpline 要求嚴格遞增會直接拋錯，整個材料無法載入
        wl_u, inv = np.unique(wl, return_inverse=True)
        if wl_u.size != wl.size:
            cnt = np.bincount(inv)
            n_arr = np.bincount(inv, weights=n_arr) / cnt
            k_arr = np.bincount(inv, weights=k_arr) / cnt
            wl = wl_u
        self.wl = wl
        self.n = n_arr
        self.k = k_arr
        self.method = method.lower()
        self.name = name
        self._build_interpolator()

    def _build_interpolator(self):
        if self.method == 'linear':
            self._n_fn = None  # 用 np.interp
            self._k_fn = None
        elif self.method == 'cubic':
            self._n_fn = CubicSpline(self.wl, self.n, bc_type='natural', extrapolate=False)
            self._k_fn = CubicSpline(self.wl, self.k, bc_type='natural', extrapolate=False)
        elif self.method == 'pchip':
            self._n_fn = PchipInterpolator(self.wl, self.n, extrapolate=False)
            self._k_fn = PchipInterpolator(self.wl, self.k, extrapolate=False)
        else:
            raise ValueError(f'未知插值法: {self.method} (linear/cubic/pchip)')

    @classmethod
    def from_csv(cls, path: Union[str, Path], method: str = 'pchip',
                 name: str = '') -> 'Pointwise':
        # 不用 pandas（瀏覽器版不載），numpy 讀有欄名的 CSV
        df = np.genfromtxt(path, delimiter=',', names=True, dtype=float, encoding='utf-8-sig')
        return cls(df['wavelength_nm'], df['n'], df['k'],
                   method=method, name=name or Path(path).stem)

    def _interp(self, wl, fn, data):
        """執行插值，超範圍用最近端值外推"""
        if fn is None:  # linear
            return np.interp(wl, self.wl, data)
        out = fn(wl)
        # PCHIP / CubicSpline 超範圍會傳 NaN → 用端點值補
        if np.any(np.isnan(out)):
            below = wl < self.wl[0]
            above = wl > self.wl[-1]
            out = np.where(below, data[0], out)
            out = np.where(above, data[-1], out)
        return out

    def epsilon(self, wavelength_nm: np.ndarray) -> np.ndarray:
        wl = np.asarray(wavelength_nm, dtype=float)
        if wl.size and (np.nanmin(wl) < self.wl[0] or np.nanmax(wl) > self.wl[-1]):
            warnings.warn(range_warning_msg(self.name, self.wl[0], self.wl[-1]),
                          MaterialRangeWarning, stacklevel=2)
        n = self._interp(wl, self._n_fn, self.n)
        k = self._interp(wl, self._k_fn, self.k)
        nc = n + 1j * k
        return nc * nc


# =============================================================================
# 1b. PolynomialNK — n(E), k(E) 多項式（係數可參與 fit）
# =============================================================================

@dataclass
class PolynomialNK(DispersionModel):
    """n(E), k(E) 各為 E (eV) 的多項式

        n(E) = a0 + a1·E + a2·E² + ... + a_N·E^N
        k(E) = b0 + b1·E + b2·E² + ... + b_M·E^M

    係數可參與擬合（透過 fitter 設定）。

    用途：
        1. 從現有 Pointwise 材料抽出近似（fit_from_data），減少 fit 參數量
        2. 直接給高次多項式作為 nk 模型，係數全部可調

    domain_eV: 多項式在這個 eV 範圍訓練/有效
    """
    n_coeffs: list = field(default_factory=lambda: [1.5])
    k_coeffs: list = field(default_factory=lambda: [0.0])
    domain_eV: tuple = (0.5, 6.0)

    def epsilon(self, wavelength_nm: np.ndarray) -> np.ndarray:
        E = nm_to_eV(wavelength_nm)
        # 多項式由低次到高次評估
        n = np.polynomial.polynomial.polyval(E, self.n_coeffs)
        k = np.polynomial.polynomial.polyval(E, self.k_coeffs)
        # 避免 k < 0：取絕對值而非夾在 0。
        # np.maximum(k, 0) 在 k < 0 的區段對係數的梯度是 0，Jacobian 整段消失、LM 會卡住；
        # |k| 在 k ≥ 0 時數值完全不變，k < 0 時仍有梯度（±1），擬合可以把係數拉回來。
        k = np.abs(k)
        nc = n + 1j * k
        return nc * nc

    @classmethod
    def fit_from_data(cls, wavelength_nm, n_data, k_data,
                      n_degree: int = 4, k_degree: Optional[int] = None,
                      target_mse: Optional[float] = None,
                      max_degree: int = 12, verbose: bool = True) -> 'PolynomialNK':
        """從現有 n, k 資料擬合多項式（WVASE-style）

        兩種模式：
          1. 指定 degree：固定階數做最小平方擬合
          2. 指定 target_mse：從 degree=1 開始增加，直到 MSE ≤ target 或達 max_degree

        Parameters
        ----------
        wavelength_nm, n_data, k_data : array
        n_degree : int
            n 的多項式階數（target_mse 給時當作起始）
        k_degree : int or None
            k 的階數，None=同 n_degree
        target_mse : float or None
            目標 MSE = √(<(n_fit-n)² + (k_fit-k)²>)，None=不自動
        max_degree : int
            自動模式的最大階數上限
        """
        if k_degree is None:
            k_degree = n_degree

        wl = np.asarray(wavelength_nm, dtype=float)
        n_d = np.asarray(n_data, dtype=float)
        k_d = np.asarray(k_data, dtype=float)
        E = nm_to_eV(wl)

        def fit_with_degree(deg_n, deg_k):
            # 用 numpy.polynomial.polynomial.polyfit (低次到高次)
            cn = np.polynomial.polynomial.polyfit(E, n_d, deg_n)
            ck = np.polynomial.polynomial.polyfit(E, k_d, deg_k)
            n_fit = np.polynomial.polynomial.polyval(E, cn)
            k_fit = np.polynomial.polynomial.polyval(E, ck)
            mse = float(np.sqrt(np.mean((n_fit - n_d)**2 + (k_fit - k_d)**2)))
            return cn.tolist(), ck.tolist(), mse

        if target_mse is None:
            # 模式 1：固定 degree
            cn, ck, mse = fit_with_degree(n_degree, k_degree)
            if verbose:
                print(f'  PolynomialNK fit: n_deg={n_degree}, k_deg={k_degree}, MSE={mse:.4e}')
        else:
            # 模式 2：自動增 degree 直到達標
            best = None
            for deg in range(max(1, n_degree), max_degree + 1):
                cn, ck, mse = fit_with_degree(deg, deg)
                if verbose:
                    print(f'  PolynomialNK try deg={deg:2d}: MSE={mse:.4e}  '
                          f'{"✓ 達標" if mse <= target_mse else ""}')
                best = (cn, ck, mse, deg)
                if mse <= target_mse:
                    break
            cn, ck, mse, deg = best
            if mse > target_mse:
                print(f'  ⚠️  未達 target MSE={target_mse:.2e}，最終 deg={deg} MSE={mse:.4e}')

        return cls(
            n_coeffs=cn, k_coeffs=ck,
            domain_eV=(float(E.min()), float(E.max())),
        )


# =============================================================================
# 2. Constant — 固定 n + ik
# =============================================================================

@dataclass
class Constant(DispersionModel):
    n: float = 1.0
    k: float = 0.0

    def epsilon(self, wavelength_nm: np.ndarray) -> np.ndarray:
        nc = self.n + 1j * self.k
        return np.full_like(np.asarray(wavelength_nm, dtype=float), nc * nc, dtype=complex)


# =============================================================================
# 3. Cauchy — 透明介電
# =============================================================================

@dataclass
class Cauchy(DispersionModel):
    """n(λ) = A + B/λ² + C/λ⁴   (λ 單位 μm)

    k = k0·exp(B_k·(1/λ - 1/λ_edge))  — extension band (預設關閉 k=0)
    """
    A: float = 1.5
    B: float = 0.01
    C: float = 0.0
    # extension band (吸收尾)
    k0: float = 0.0
    B_k: float = 0.0
    lambda_edge_nm: float = 400.0

    def epsilon(self, wavelength_nm: np.ndarray) -> np.ndarray:
        wl_um = np.asarray(wavelength_nm, dtype=float) / 1000.0
        n = self.A + self.B / wl_um**2 + self.C / wl_um**4
        if self.k0 > 0:
            lam_edge_um = max(float(self.lambda_edge_nm) / 1000.0, 1e-6)
            expo = np.clip(self.B_k * (1.0 / wl_um - 1.0 / lam_edge_um), -300.0, 300.0)
            k = self.k0 * np.exp(expo)
        else:
            k = np.zeros_like(wl_um)
        nc = n + 1j * k
        return nc * nc


# =============================================================================
# 4. Sellmeier — 寬頻透明
# =============================================================================

@dataclass
class Sellmeier(DispersionModel):
    """n²(λ) = 1 + Σᵢ Bᵢ λ² / (λ² - Cᵢ²)   (λ 單位 μm)

    coefficients: [B1, C1, B2, C2, B3, C3, ...] 列表

    共振以下 n² < 0 時回傳實數負的 ε（ñ = √(n²+0j) 是純虛數，強反射），不再夾成 0；
    剛好落在極點（|λ²−C²| < 1e-12）模型沒有定義，回傳 NaN，不給 1e12 這種假數值。
    """
    coefficients: list = field(default_factory=list)

    def epsilon(self, wavelength_nm: np.ndarray) -> np.ndarray:
        wl_um = np.asarray(wavelength_nm, dtype=float) / 1000.0
        n_sq = np.ones_like(wl_um)
        for i in range(0, len(self.coefficients), 2):
            B = self.coefficients[i]
            C = self.coefficients[i + 1]
            denom = wl_um**2 - C**2
            pole = np.abs(denom) < 1e-12
            n_sq = n_sq + np.where(pole, np.nan, B * wl_um**2 / np.where(pole, 1.0, denom))
        n = np.sqrt(n_sq + 0j)
        return n * n


# =============================================================================
# 5. Lorentz 振盪器（KK consistent）
# =============================================================================

def _lorentz_eps(E_eV: np.ndarray, A: float, E0: float, gamma: float) -> np.ndarray:
    """單一 Lorentz 振盪器的複數 ε 貢獻

    ε_L(E) = A · E0² / (E0² - E² - iγE)

    自動 KK consistent（複數一行算完）
    """
    return A * E0**2 / (E0**2 - E_eV**2 - 1j * gamma * E_eV)


@dataclass
class Lorentz(DispersionModel):
    """單一 Lorentz：ε = ε∞ + Σ A·E0²/(E0²-E²-iγE)

    oscillators: list of (A, E0, gamma) tuples 或 dict
    """
    eps_inf: float = 1.0
    oscillators: list = field(default_factory=list)

    def epsilon(self, wavelength_nm: np.ndarray) -> np.ndarray:
        E = nm_to_eV(wavelength_nm)
        eps = np.full_like(E, self.eps_inf, dtype=complex)
        for osc in self.oscillators:
            A, E0, g = _osc_unpack(osc)
            eps += _lorentz_eps(E, A, E0, g)
        return eps


# =============================================================================
# 6. Drude — 純金屬
# =============================================================================

def _drude_eps(E_eV: np.ndarray, omega_p: float, gamma: float) -> np.ndarray:
    """Drude 自由電子貢獻 (ωp, Γ) 形式

    ε_D(E) = -ωₚ² / (E² + iγE)
    """
    return -omega_p**2 / (E_eV**2 + 1j * gamma * E_eV)


# 物理常數（與 (ρ, τ) ↔ (ωp, Γ) 換算用）
_HBAR_eV_s = 6.582119569e-16   # eV·s
_EPS0      = 8.854187817e-12   # F/m


def drude_rho_tau_to_omegap_gamma(rho_ohm_cm: float, tau_fs: float) -> tuple:
    """Drude (resistivity ρ, scattering time τ) → (ωp, Γ) (WVASE 替代形式)

    公式：
        Γ  = ℏ/τ
        ωp² = 1/(ε₀·ρ·τ)             （SI 單位內部換算）
        ℏωp = √(ℏ²/(ε₀·ρ·τ))         （回到 eV）

    輸入：
        ρ  in Ω·cm  （典型金屬 1e-6 - 1e-3；半導體 0.01 - 1000）
        τ  in fs    （典型金屬 5-50；半導體 1-100）

    輸出：
        ωp (eV), Γ (eV)

    驗證（Au @ RT）：ρ≈2.2e-6, τ≈30 → ωp≈8.6 eV, Γ≈0.022 eV ✓
    """
    rho_SI = rho_ohm_cm * 0.01      # Ω·m
    tau_SI = tau_fs * 1e-15         # s
    gamma = _HBAR_eV_s / tau_SI
    omega_p_sq_rad2 = 1.0 / (_EPS0 * rho_SI * tau_SI)
    omega_p_eV = _HBAR_eV_s * np.sqrt(omega_p_sq_rad2)
    return omega_p_eV, gamma


def _drude_eps_rho_tau(E_eV: np.ndarray, rho_ohm_cm: float, tau_fs: float) -> np.ndarray:
    """Drude (ρ, τ) 形式直接算 ε（內部轉成 ωp/Γ 再算）"""
    if rho_ohm_cm <= 0 or tau_fs <= 0:
        return np.zeros_like(np.asarray(E_eV, dtype=float), dtype=complex)
    omega_p, gamma = drude_rho_tau_to_omegap_gamma(rho_ohm_cm, tau_fs)
    return _drude_eps(E_eV, omega_p, gamma)


@dataclass
class Drude(DispersionModel):
    """ε = ε∞ - ωₚ²/(E²+iΓE)"""
    eps_inf: float = 1.0
    omega_p: float = 8.0       # eV
    gamma: float = 0.05        # eV

    def epsilon(self, wavelength_nm: np.ndarray) -> np.ndarray:
        E = nm_to_eV(wavelength_nm)
        return self.eps_inf + _drude_eps(E, self.omega_p, self.gamma)


# =============================================================================
# 7. Drude-Lorentz — Drude + N 個 Lorentz
# =============================================================================

@dataclass
class DrudeLorentz(DispersionModel):
    """ε = ε∞ + Drude + Σ Lorentz

    drude: {'omega_p': ..., 'gamma': ...}   或 None 表示不含 Drude
    lorentz: [{'A':..., 'E0':..., 'gamma':...}, ...]
    """
    eps_inf: float = 1.0
    drude: Optional[dict] = None
    lorentz: list = field(default_factory=list)

    def epsilon(self, wavelength_nm: np.ndarray) -> np.ndarray:
        E = nm_to_eV(wavelength_nm)
        eps = np.full_like(E, self.eps_inf, dtype=complex)
        if self.drude:
            eps += _drude_eps(E, self.drude['omega_p'], self.drude['gamma'])
        for osc in self.lorentz:
            A, E0, g = _osc_unpack(osc)
            eps += _lorentz_eps(E, A, E0, g)
        return eps


# =============================================================================
# 8. Tauc-Lorentz — 非晶半導體
# =============================================================================

def _tauc_lorentz_eps2(E_eV: np.ndarray, A: float, E0: float, C: float, Eg: float) -> np.ndarray:
    """Tauc-Lorentz ε2（見 oscillators.tauc_lorentz_eps）"""
    return _osc.tauc_lorentz_eps(E_eV, A, E0, C, Eg).imag


def _tauc_lorentz_eps1_analytic(E_eV: np.ndarray, A: float, E0: float, C: float, Eg: float) -> np.ndarray:
    """Tauc-Lorentz ε1（Jellison & Modine 1996 + Erratum，不含 ε∞）

    舊版實作的 term3/term4 有誤（與數值 KK 差到 ~10），已改用 oscillators.tauc_lorentz_eps。
    """
    return _osc.tauc_lorentz_eps(E_eV, A, E0, C, Eg).real


@dataclass
class TaucLorentz(DispersionModel):
    """Tauc-Lorentz：非晶半導體（a-Si, a-SiN）

    每個 oscillator: {'A':..., 'E0':..., 'C':..., 'Eg':...}
    (注意 Tauc-Lorentz 的廣度叫 C 不叫 gamma)
    """
    eps_inf: float = 1.0
    Eg: float = 1.0                # 全模型的 bandgap (eV)
    oscillators: list = field(default_factory=list)

    def epsilon(self, wavelength_nm: np.ndarray) -> np.ndarray:
        E = nm_to_eV(wavelength_nm)
        eps = np.full(E.shape, self.eps_inf, dtype=complex)
        for osc in self.oscillators:
            A = osc['A']
            E0 = osc['E0']
            C = osc.get('C', osc.get('gamma', 0.5))
            Eg = osc.get('Eg', self.Eg)
            eps += _osc.tauc_lorentz_eps(E, A, E0, C, Eg)
        return eps


# =============================================================================
# 9. Gaussian 振盪器（KK consistent，解析 Dawson 函數算 ε1）
# =============================================================================


@dataclass
class Gaussian(DispersionModel):
    """Gaussian 振盪器（以解析 Dawson 函數算 ε1，嚴格滿足 KK 一致性）

    oscillators: [{'A':..., 'E0':..., 'Br':...}, ...]
    """
    eps_inf: float = 1.0
    oscillators: list = field(default_factory=list)
    # KK 積分用的隱含 E grid 範圍與密度
    kk_E_min: float = 0.01
    kk_E_max: float = 30.0
    kk_n_grid: int = 2000

    def epsilon(self, wavelength_nm: np.ndarray) -> np.ndarray:
        E = nm_to_eV(wavelength_nm)
        eps = np.full(E.shape, self.eps_inf, dtype=complex)
        for osc in self.oscillators:
            A, E0, Br = _osc_unpack(osc)
            eps += _osc.gaussian_eps(E, A, E0, Br)     # ε1 用 Dawson 函數（解析 KK）
        return eps


# =============================================================================
# 10. GenOsc — WVASE 風格綜合模型
# =============================================================================

class Pole:
    """UV / IR pole — 只對 ε1 有貢獻（無吸收），與 WVASE GenOsc「Pole」相同

    WVASE 慣例（WVASE Vol.2 GenOsc「Pole #1 & #2」）：
        ε1_pole(E) = A / (En² − E²)
        A  = 強度（WVASE 的 Pole Mag，單位 eV²）
        En = 位置（eV）；En = 0 時為 −A / E²（Drude 型的 IR pole）

    標準參數是 A（eV²），和 WVASE 顯示、.mat 檔存的數值一樣。

    舊版存檔用 magnitude（無單位，ε1(0) 的增量 Δε1(0) = A/En²）。為了相容：
      - Pole(position, magnitude=…) 仍可用，代表舊慣例，A = magnitude·En²
      - .magnitude 屬性可讀寫（En > 0 時 = A/En²；En = 0 時 = A）
    兩種寫法記住「以哪個為準」：用 A 建立／設定時，改位置 A 不變（WVASE 行為）；
    用 magnitude 建立／設定時，改位置 Δε1(0) 不變（舊版行為），舊模型擬合結果不變。
    """

    def __init__(self, position: float, A: Optional[float] = None,
                 magnitude: Optional[float] = None):
        if A is not None and magnitude is not None:
            raise ValueError('Pole: A 和 magnitude 只能給一個')
        self.position = float(position)
        if A is not None:
            self._A, self._by_A = float(A), True
        else:
            self._mag, self._by_A = float(magnitude or 0.0), False

    # --- WVASE 強度 A（eV²）---
    @property
    def A(self) -> float:
        if self._by_A:
            return self._A
        return self._mag * self.position ** 2 if self.position != 0 else self._mag

    @A.setter
    def A(self, v: float):
        self._A, self._by_A = float(v), True

    # --- 舊慣例 magnitude = Δε1(0)（En = 0 時等於 A）---
    @property
    def magnitude(self) -> float:
        if not self._by_A:
            return self._mag
        return self._A / self.position ** 2 if self.position != 0 else self._A

    @magnitude.setter
    def magnitude(self, v: float):
        self._mag, self._by_A = float(v), False

    def __repr__(self):
        return f'Pole(position={self.position!r}, A={self.A!r})'

    def __eq__(self, other):
        if not isinstance(other, Pole):
            return NotImplemented
        return (np.isclose(self.position, other.position, rtol=1e-12, atol=0)
                and np.isclose(self.A, other.A, rtol=1e-12, atol=1e-300))

    def to_spec(self) -> dict:
        return {'position': self.position, 'A': self.A}

    def eps1_contrib(self, E_eV: np.ndarray) -> np.ndarray:
        E = np.asarray(E_eV, dtype=float)
        A = self.A
        if A == 0:
            return np.zeros_like(E)
        if self.position == 0:
            return -A / (E ** 2)
        return A / (self.position ** 2 - E ** 2)


def pole_spec_merge(base: dict, override: dict) -> dict:
    """合併 pole spec：override 給了 A 就丟掉 base 的 magnitude，反之亦然"""
    out = dict(base or {})
    ov = dict(override or {})
    if 'A' in ov:
        out.pop('magnitude', None)
    if 'magnitude' in ov:
        out.pop('A', None)
    out.update(ov)
    return out


@dataclass
class GenOscOscillator:
    """單一振盪器（GenOsc 用）

    參數依類型而異（對應 WVASE GenOsc style strings）：
        lorentz / gaussian / harmonic:  (amp, en, br)  3 參數
        drude:        (amp, br)             2 參數，無 en（共振在 E=0）
                                            amp = ωp² (eV²), br = Γ (eV)
        drude_rt:     (rho, tau)            WVASE 替代，rho [Ω·cm], tau [fs]
        drude_qc:     (amp, br, Q, temp)    量子修正 Drude（Kern 2024），amp = ωp² (eV²),
                                            br = Γ (eV), Q ≈ 1/(k_F·l), temp = T (K)
        tauc_lorentz: (amp, en, br, Eg)     4 參數

    無關參數會被忽略（不影響計算）。
    """
    type: str             # 'lorentz' / 'gaussian' / 'drude' / 'drude_rt' / 'tauc_lorentz' / 'harmonic'
    amp: float = 0.0      # Amp（drude_rt 不用）
    en: float = 0.0       # En (eV)（Drude/Drude_rt 不用）
    br: float = 0.0       # Br (eV)（drude_rt 不用）
    rho: float = 0.0      # Resistivity (Ω·cm)，僅 drude_rt
    tau: float = 0.0      # Scattering time (fs)，僅 drude_rt
    active: bool = True
    Eg: float = 0.0       # Tauc-Lorentz / Cody-Lorentz / Tanguy 的能隙
    # Cody-Lorentz（WVASE C-L.0）：Ep、Et（相對 Eg 的偏移）、Eu
    Ep: float = 0.0
    Et: float = 0.0
    Eu: float = 0.0
    # TOLO：en/br = Eto/Bto，另加 Elo/Blo
    elo: float = 0.0
    blo: float = 0.0
    # CPPB：exponent μ（−½ / 0 / ½）與 phase θ（rad）；en = Eg、br = Γ
    mu: float = -0.5
    phase: float = 0.0
    # Tanguy：R（束縛能，eV）、lng = ln(g)
    R: float = 0.0
    lng: float = 0.0
    # 量子修正 Drude（drude_qc）：Q ≈ 1/(k_F·l)，temp = 溫度 (K)
    Q: float = 0.0
    temp: float = 300.0
    # WVASE 振幅 style（手冊 Vol2 8-9/8-10、8-16）：只影響 Lorentz / Gaussian / Harmonic 的 Amp 定義
    #   0 (5) — Amp = ε2 峰高                  Lor.0: Amp·Br·En/(En²−E²−iBr·E)
    #   1 (6) — Amp/Br = ε2 峰高（∝ 面積）       Lor.1: Amp·En/(…)
    #   2 (7) — Amp·En/Br = ε2 峰高（= Δε1）     Lor.2: Amp·En²/(…)
    #   5/6/7 — 同 0/1/2，但 En、Br（style 6 的 Amp）以 cm⁻¹ 為單位
    # None = 舊版行為（lorentz/harmonic 視為 style 2、gaussian 視為 style 0）
    style: Optional[int] = None

    def peak_params(self) -> tuple:
        """回傳 (A_peak, En_eV, Br_eV)：A_peak = ε2 在 En 的峰高（= Lor.0 / Gau.0 的 Amp）"""
        t = self.type.lower()
        style = self.style
        if style is None:
            style = 0 if t == 'gaussian' else 2
        style = int(style)
        if style not in (0, 1, 2, 5, 6, 7):
            raise ValueError(f'不支援的振幅 style: {style}')
        cm = style >= 5
        base = style - 5 if cm else style
        k = _CM1_TO_EV if cm else 1.0
        en = self.en * k
        br = self.br * k
        amp = self.amp * (k if style == 6 else 1.0)
        if base == 0:
            a_peak = amp
        elif base == 1:
            a_peak = amp / br if br != 0 else 0.0
        else:
            a_peak = amp * en / br if br != 0 else 0.0
        return a_peak, en, br

    def lorentz_num_params(self) -> tuple:
        """Lorentz / Harmonic 分子與 (en, br)（eV），直接依 style 計算，避免 en=0 或 br=0 除零"""
        style = 2 if self.style is None else int(self.style)
        if style not in (0, 1, 2, 5, 6, 7):
            raise ValueError(f'不支援的振幅 style: {style}')
        cm = style >= 5
        base = style - 5 if cm else style
        k = _CM1_TO_EV if cm else 1.0
        en = self.en * k
        br = self.br * k
        amp = self.amp * (k if style == 6 else 1.0)
        if base == 0:
            num = amp * br * en
        elif base == 1:
            num = amp * en
        else:
            num = amp * en * en
        return num, en, br

    def drude_params(self) -> tuple:
        """Drude 的 (ωp² [eV²], Γ [eV])，依 WVASE Drude style（手冊 Vol.2 8-20）：

            Drd.0：ε = −Amp·Br/(E² + iBr·E)     Amp [eV]、Br [eV]     → ωp² = Amp·Br
            Drd.1：ε = −Amp/(E² + iBr·E)        Amp [eV²]、Br [eV]    → ωp² = Amp
            Drd.5：同 Drd.0，Amp、Br 用 cm⁻¹                          → ωp² = Amp·Br·k²
            Drd.6：同 Drd.1，Amp 用 cm⁻²、Br 用 cm⁻¹                  → ωp² = Amp·k²
        k = 1 cm⁻¹ 換成 eV。style None 視為 Drd.1（舊版行為）。
        """
        style = 1 if self.style is None else int(self.style)
        if style not in (0, 1, 5, 6):
            raise ValueError(f'不支援的 Drude style: {style}')
        k = _CM1_TO_EV if style >= 5 else 1.0
        g = self.br * k
        if style in (0, 5):
            wp2 = self.amp * self.br * k * k
        else:
            wp2 = self.amp * k * k
        return max(wp2, 0.0), g


# 每種振盪器需要的參數（GUI 與驗證用）
OSC_PARAMS = {
    'lorentz':       ['amp', 'en', 'br'],
    'gaussian':      ['amp', 'en', 'br'],
    'harmonic':      ['amp', 'en', 'br'],
    'drude':         ['amp', 'br'],          # ⚠️ Drude (ωp²,Γ) 無 En
    'drude_rt':      ['rho', 'tau'],         # ⚠️ Drude (ρ,τ) 形式（WVASE 替代）
    'drude_qc':      ['amp', 'br', 'Q', 'temp'],  # 量子修正 Drude（Kern 2024），無 En
    'tauc_lorentz':  ['amp', 'en', 'br', 'Eg'],
    'cody_lorentz':  ['amp', 'en', 'br', 'Eg', 'Ep', 'Et', 'Eu'],
    'tolo':          ['amp', 'elo', 'blo', 'en', 'br'],     # en/br = Eto/Bto
    'cppb':          ['amp', 'en', 'br', 'mu', 'phase'],    # en = Eg
    'cpm0':          ['amp', 'en', 'br'],
    'cpm1':          ['amp', 'en', 'br'],
    'cpm2':          ['amp', 'en', 'br'],
    'cpm3':          ['amp', 'en', 'br'],
    'tanguy':        ['amp', 'Eg', 'br', 'R', 'lng'],
}

# 參數標籤（GUI 顯示用）：(顯示名稱, 單位, 物理意義)
PARAM_LABELS_GENERIC = {
    'amp': ('Amp', '',   'Amplitude (振幅)'),
    'en':  ('En',  'eV', 'Center energy (中心能量)'),
    'br':  ('Br',  'eV', 'Broadening FWHM (展寬)'),
    'Eg':  ('Eg',  'eV', 'Bandgap (能隙)'),
    'Ep':  ('Ep',  'eV', 'Cody–Lorentz 轉換能量（相對 Eg）'),
    'Et':  ('Et',  'eV', 'Urbach 分界（相對 Eg）'),
    'Eu':  ('Eu',  'eV', 'Urbach 衰減能量'),
    'elo': ('Elo', 'eV', 'LO 聲子能量'),
    'blo': ('Blo', 'eV', 'LO 展寬'),
    'mu':  ('mu',  '',   'CPPB 指數（−½ / 0 / ½）'),
    'phase': ('Phase', 'rad', 'CPPB 相位'),
    'R':   ('R',   'eV', 'Tanguy 束縛能'),
    'lng': ('ln g', '',  'Tanguy 屏蔽因子 ln(g)'),
}

# 量子修正 Drude（Kern 2024）
PARAM_LABELS_DRUDE_QC = {
    'amp':  ('Amp', 'eV²', 'ωp² plasma frequency squared'),
    'br':   ('Br',  'eV',  'Γ damping (Drude 阻尼)'),
    'Q':    ('Q',   '',    '量子修正強度 ≈ 1/(k_F·l)，0 = 一般 Drude'),
    'temp': ('T',   'K',   '溫度（通常固定 300 K）'),
}

# Drude (ωp², Γ) 專用標籤
PARAM_LABELS_DRUDE = {
    'amp': ('Amp', 'eV²', 'ωp² plasma frequency squared'),
    'br':  ('Br',  'eV',  'Γ damping (Drude 阻尼)'),
}

# Drude (ρ, τ) 形式（WVASE 替代參數化）
PARAM_LABELS_DRUDE_RT = {
    'rho': ('ρ',   'Ω·cm', 'Resistivity (電阻率, Au≈2.2e-6)'),
    'tau': ('τ',   'fs',   'Scattering time (散射時間, Au≈30)'),
}


def osc_param_labels(osc_type: str) -> dict:
    """取得振盪器類型對應的參數標籤 dict"""
    if osc_type == 'drude':
        return PARAM_LABELS_DRUDE
    if osc_type == 'drude_rt':
        return PARAM_LABELS_DRUDE_RT
    if osc_type == 'drude_qc':
        return PARAM_LABELS_DRUDE_QC
    return PARAM_LABELS_GENERIC


@dataclass
class GenOsc(DispersionModel):
    """WVASE-style General Oscillator Layer

    結構：ε(E) = e1_offset + Σ poles + Σ oscillators
    """
    e1_offset: float = 1.0
    Egap: float = 0.0     # 預設 bandgap (給 Tauc-Lorentz 用)
    uv_pole: Optional[Pole] = None
    ir_pole: Optional[Pole] = None
    oscillators: list = field(default_factory=list)
    # KK 數值積分設定（給 Gaussian 振盪器用）
    kk_E_min: float = 0.01
    kk_E_max: float = 30.0
    kk_n_grid: int = 2000

    def epsilon(self, wavelength_nm: np.ndarray) -> np.ndarray:
        """解析型振盪器直接在查詢能量計算；只有 Cody-Lorentz 的 ε1 用數值 KK"""
        E = nm_to_eV(wavelength_nm)
        eps = np.full(np.shape(E), self.e1_offset, dtype=complex)

        # ---- Poles (only ε1) ----
        if self.uv_pole:
            eps += self.uv_pole.eps1_contrib(E)
        if self.ir_pole:
            eps += self.ir_pole.eps1_contrib(E)

        for osc in self.oscillators:
            if osc.active:
                eps += _genosc_term(osc, E, self.Egap)
        return eps


def _style_factor(style, amp, en, br, cm_scale_amp=True):
    """TOLO / CPPB 的 style：0 → A、1 → A/Br、2 → A·En/Br（5/6/7 為 cm⁻¹）；回傳 (A_eff, en, br)"""
    style = 0 if style is None else int(style)
    cm = style >= 5
    base = style - 5 if cm else style
    k = _CM1_TO_EV if cm else 1.0
    en_e, br_e = en * k, br * k
    a = amp * (k if (style == 6 and cm_scale_amp) else 1.0)
    if base == 0:
        return a, en_e, br_e, k
    if base == 1:
        return (a / br_e if br_e != 0 else 0.0), en_e, br_e, k
    return (a * en_e / br_e if br_e != 0 else 0.0), en_e, br_e, k


def _genosc_term(osc, E, egap_default):
    """單一 GenOsc 振盪器的複數 ε 貢獻"""
    t = osc.type.lower()
    if t == 'lorentz':
        # WVASE Lor.n 形式：num/(En²−E²−iBr·E)（直接算分子，避免 en=0 或 br=0 除零）
        num, en, br = osc.lorentz_num_params()
        return num / (en ** 2 - E ** 2 - 1j * br * E)
    if t == 'harmonic':
        # WVASE Har.n：num/(En² − E² + Br²/4 − iBr·E)，num 與 Lorentz 同 style 規則
        num, en, br = osc.lorentz_num_params()
        return _osc.harmonic_eps(E, num, en, br)
    if t == 'gaussian':
        a_pk, en, br = osc.peak_params()
        return _osc.gaussian_eps(E, a_pk, en, br)
    if t == 'drude':
        # Drude（無 En），Amp/Br 的意義依 WVASE Drd style，見 drude_params()
        wp2, g = osc.drude_params()
        return _drude_eps(E, np.sqrt(wp2), g)
    if t == 'drude_rt':
        return _drude_eps_rho_tau(E, osc.rho, osc.tau)
    if t == 'drude_qc':
        # 量子修正 Drude（Kern 2024 Eq. 3）：Amp = ωp² (eV²)、Br = Γ (eV)，ε1 由數值 KK 得到
        return _osc.drude_qc_eps(E, osc.amp, osc.br, osc.Q, osc.temp)
    if t == 'tauc_lorentz':
        Eg = osc.Eg if osc.Eg > 0 else egap_default
        return _osc.tauc_lorentz_eps(E, osc.amp, osc.en, osc.br, Eg)
    if t == 'cody_lorentz':
        Eg = osc.Eg if osc.Eg > 0 else egap_default
        return _osc.cody_lorentz_eps(E, osc.amp, osc.en, osc.br, Eg, osc.Ep, osc.Et, osc.Eu)
    if t == 'tolo':
        a, eto, bto, k = _style_factor(osc.style, osc.amp, osc.en, osc.br)
        return _osc.tolo_eps(E, a, osc.elo * k, osc.blo * k, eto, bto)
    if t == 'cppb':
        phi, eg, br, _ = _style_factor(osc.style, osc.amp, osc.en, osc.br)
        return _osc.cppb_eps(E, phi, eg, br, osc.mu, osc.phase)
    if t in ('cpm0', 'cpm1', 'cpm2', 'cpm3'):
        return _osc.cpm_eps(E, int(t[-1]), osc.amp, osc.en, osc.br)
    if t == 'tanguy':
        return _osc.tanguy_eps(E, osc.amp, osc.Eg, osc.br, osc.R, osc.lng)
    raise ValueError(f'未知振盪器類型: {osc.type}')


# =============================================================================
# 振盪器參數打包輔助
# =============================================================================

def _osc_unpack(osc):
    """支援多種寫法：tuple/list (A, E0, Br) 或 dict {'A','E0','gamma'/'Br'/'br'}"""
    if isinstance(osc, (list, tuple)):
        A, E0, g = osc[:3]
    elif isinstance(osc, dict):
        A = osc.get('A', osc.get('amp'))
        E0 = osc.get('E0', osc.get('en'))
        g = osc.get('gamma', osc.get('Br', osc.get('br')))
    else:
        raise TypeError(f'unknown oscillator format: {osc}')
    return float(A), float(E0), float(g)


# =============================================================================
# 11. EMA — 有效介質近似（Bruggeman / Maxwell-Garnett / Linear，WVASE Vol.2 §7.8）
# =============================================================================

_EMA_ALIASES = {
    'bruggeman': 'bruggeman', 'bema': 'bruggeman',
    'maxwell_garnett': 'maxwell_garnett', 'maxwell-garnett': 'maxwell_garnett', 'mg': 'maxwell_garnett',
    'linear': 'linear',
}


def ema_epsilon(eps_a: np.ndarray, eps_b: np.ndarray,
                fraction: float = 0.5,
                ema_type: str = 'bruggeman',
                depolarization: float = 1.0 / 3.0) -> np.ndarray:
    """兩成分有效介質近似（對齊 WVASE Vol.1 Eq. 2.68–2.70 / Vol.2 §7.8）

    Parameters
    ----------
    eps_a : complex array
        材料 A（宿主 / Material #1）的複數介電函數，體積分率 f_a = 1 − f。
    eps_b : complex array
        材料 B（夾雜 / 空隙 / Material #2）的複數介電函數，體積分率 f_b = fraction。
    fraction : float
        材料 B 的體積分率（0–1；預設 0.5 = 50% 粗糙層空隙）。
    ema_type : str
        'bruggeman'（對稱自洽，預設）、'maxwell_garnett'（A 為宿主）、'linear'（線性 ε）。
    depolarization : float
        去極化因子 q ∈ [0, 1]，預設 1/3（球形夾雜；q=0 平行極限、q=1 串聯極限）。
    """
    ea = np.asarray(eps_a, dtype=complex)
    eb = np.asarray(eps_b, dtype=complex)
    kind = _EMA_ALIASES.get(str(ema_type or 'bruggeman').strip().lower())
    if kind is None:
        raise ValueError(f'未知 EMA 類型: {ema_type}')
    f = float(fraction)
    q = float(depolarization)

    if f == 0.0:
        return ea.copy()
    if f == 1.0:
        return eb.copy()

    if kind == 'linear':
        return (1.0 - f) * ea + f * eb

    if kind == 'maxwell_garnett':
        # (ε - εa) / [εa + q(ε - εa)] = f · (εb - εa) / [εa + q(εb - εa)]
        if q <= 0.0:
            return (1.0 - f) * ea + f * eb
        q_eff = min(q, 1.0)
        diff = eb - ea
        num = ea * (ea + (q_eff + f * (1.0 - q_eff)) * diff)
        den = ea + q_eff * (1.0 - f) * diff
        den_ok = np.abs(den) > 1e-30
        return np.where(den_ok, num / np.where(den_ok, den, 1.0), 0.0 + 0j)

    # Bruggeman：(1-f)(εa-ε)/[ε+q(εa-ε)] + f(εb-ε)/[ε+q(εb-ε)] = 0
    # 整理為二次式：(1-q)ε² - Bε - q εa εb = 0，B = (1-f-q)εa + (f-q)εb
    if q <= 0.0:
        return (1.0 - f) * ea + f * eb
    if q >= 1.0:
        den = f * ea + (1.0 - f) * eb
        den_ok = np.abs(den) > 1e-30
        return np.where(den_ok, (ea * eb) / np.where(den_ok, den, 1.0), 0.0 + 0j)

    def _bruggeman_roots(e_a, e_b):
        B_ = (1.0 - f - q) * e_a + (f - q) * e_b
        disc_ = B_ * B_ + 4.0 * q * (1.0 - q) * e_a * e_b
        s_ = np.sqrt(disc_)
        # 選與 B 同向的較大根避免 q → 1⁻ 時 B − s 災難性抵消，另一根改用韋達定理
        same_dir = (B_.real * s_.real + B_.imag * s_.imag) >= 0.0
        s_aligned = np.where(same_dir, s_, -s_)
        r_big = (B_ + s_aligned) * (0.5 / (1.0 - q))
        big_ok = np.abs(r_big) > 1e-300
        r_small = np.where(
            big_ok,
            (-q * e_a * e_b) / ((1.0 - q) * np.where(big_ok, r_big, 1.0)),
            0.0 + 0j,
        )
        return r_big, r_small

    r1, r2 = _bruggeman_roots(ea, eb)

    # 物理分枝：對被動介質（Im εa, Im εb ≥ 0），Bruggeman 為 Herglotz 函數，
    # 物理根滿足 Im(ε) ≥ 0，非物理根滿足 Im(ε) ≤ 0；
    # 若兩成分皆為純實數（Im(r1) ≈ Im(r2) ≈ 0），對 ε 加極小 +iδ 判定物理分枝，
    # 再回傳未擾動的精確實數根，避免多出殘餘虛部。
    is_scalar = (ea.ndim == 0 and eb.ndim == 0)
    if is_scalar:
        ea = ea.reshape(1)
        eb = eb.reshape(1)
        r1 = r1.reshape(1)
        r2 = r2.reshape(1)
    else:
        ea, eb = np.broadcast_arrays(ea, eb)
    scale = np.maximum(np.abs(ea) + np.abs(eb), 1.0)
    use_r1 = np.array(r1.imag >= r2.imag, dtype=bool)
    real_tie = np.abs(r1.imag - r2.imag) <= 1e-13 * scale
    if np.any(real_tie):
        delta = 1e-9 * scale[real_tie]
        eap = ea[real_tie] + 1j * delta
        ebp = eb[real_tie] + 1j * delta
        rp1, rp2 = _bruggeman_roots(eap, ebp)
        rp = np.where(rp1.imag >= rp2.imag, rp1, rp2)
        use_r1[real_tie] = np.abs(r1[real_tie] - rp) <= np.abs(r2[real_tie] - rp)
    out = np.where(use_r1, r1, r2)
    return out.reshape(()) if is_scalar else out


@dataclass
class EMA(DispersionModel):
    """兩成分有效介質近似（Bruggeman / Maxwell-Garnett / Linear）

    可作為表面粗糙層（50% 下方薄膜 + 50% 空氣 void，對應 WVASE srough.mat）
    或兩材料混合／界面互混層。當耦合至下方薄膜層時，material_a 直接指向該層
    的 DispersionModel，底層參數變動時即時連動。
    """
    material_a: DispersionModel = field(default_factory=lambda: Constant(1.0, 0.0))
    material_b: DispersionModel = field(default_factory=lambda: Constant(1.0, 0.0))
    fraction: float = 0.5
    ema_type: str = 'bruggeman'
    depolarization: float = 1.0 / 3.0

    def epsilon(self, wavelength_nm: np.ndarray) -> np.ndarray:
        ea = self.material_a.n_complex(wavelength_nm) ** 2
        eb = self.material_b.n_complex(wavelength_nm) ** 2
        return ema_epsilon(ea, eb, self.fraction, self.ema_type, self.depolarization)


def ema_ref_target(ref, layer_index: int, n_layers: int) -> Optional[int]:
    """若 EMA 成分規格為耦合參照（'below' / 'above' / {'ref': ...}），回傳目標層索引，否則回傳 None"""
    token = None
    if isinstance(ref, str):
        low = ref.strip().lower()
        if low in ('below', 'above'):
            token = low
    elif isinstance(ref, dict) and 'ref' in ref:
        token = str(ref['ref']).strip().lower()
    if token is None:
        return None
    target = layer_index + 1 if token == 'below' else layer_index - 1
    if not (0 <= target < n_layers):
        raise ValueError(f'層 L{layer_index} 的 EMA 耦合參照 "{token}" 超出膜層範圍（共 {n_layers} 層）')
    return target


def resolve_material_spec(layers: list, index: int, _seen: Optional[set] = None):
    """把第 index 層的材料規格展開成獨立可用的 spec（把 EMA 的 'below'/'above' 解析為具體材料）"""
    seen = set() if _seen is None else set(_seen)
    if index in seen:
        raise ValueError(f'EMA 耦合層形成循環參照（L{index}）')
    seen.add(index)
    spec = layers[index]['material']
    if not isinstance(spec, dict) or str(spec.get('model', '')).lower() != 'ema':
        return spec
    out = dict(spec)
    for key in ('material_a', 'material_b'):
        val = out.get(key, 'air')
        target = ema_ref_target(val, index, len(layers))
        if target is not None:
            out[key] = resolve_material_spec(layers, target, seen)
    return out


# =============================================================================
# 工廠函式：從 config dict 建模型
# =============================================================================

def create_dispersion(spec, *, layer_resolver=None) -> DispersionModel:
    """從 config 的 material 欄位建模型

    支援兩種寫法：
      1) 字串：'Si' / 'Au_JC' / ...  → 從 materials/ 載入 Pointwise
      2) dict：{'model': 'cauchy', 'params': {...}}
    """
    if isinstance(spec, DispersionModel):
        return spec
    if isinstance(spec, str):
        return MaterialLibrary.get(spec)

    if not isinstance(spec, dict):
        raise TypeError(f'material 必須是 str 或 dict，收到 {type(spec)}')

    model = spec.get('model', '').lower()
    p = spec.get('params', {})

    if model == 'pointwise':
        # 從 csv 載入並指定插值法
        source = spec.get('source') or p.get('source')
        method = p.get('method', 'pchip')
        if source:
            return MaterialLibrary.get(source, method=method)
        # 或直接提供 nk 表
        return Pointwise(
            p['wavelength_nm'], p['n'], p['k'],
            method=method, name=p.get('name', 'custom'),
        )
    if model == 'polynomial_nk':
        # 模式 A: 直接給 coeffs
        if 'n_coeffs' in p:
            return PolynomialNK(
                n_coeffs=p['n_coeffs'], k_coeffs=p.get('k_coeffs', [0.0]),
                domain_eV=tuple(p.get('domain_eV', (0.5, 6.0))),
            )
        # 模式 B: 從現有材料 fit
        if 'fit_from' in p:
            base = MaterialLibrary.get(p['fit_from'])
            assert isinstance(base, Pointwise), f'fit_from 只能是 Pointwise 材料'
            return PolynomialNK.fit_from_data(
                base.wl, base.n, base.k,
                n_degree=p.get('n_degree', 4),
                k_degree=p.get('k_degree'),
                target_mse=p.get('target_mse'),
                max_degree=p.get('max_degree', 12),
                verbose=p.get('verbose', True),
            )
        raise ValueError('polynomial_nk 需要 n_coeffs 或 fit_from')
    if model == 'constant':
        return Constant(n=p.get('n', 1.0), k=p.get('k', 0.0))
    if model == 'cauchy':
        return Cauchy(**p)
    if model == 'sellmeier':
        return Sellmeier(coefficients=p.get('coefficients', []))
    if model == 'lorentz':
        return Lorentz(eps_inf=p.get('eps_inf', 1.0),
                       oscillators=p.get('oscillators', []))
    if model == 'drude':
        return Drude(eps_inf=p.get('eps_inf', 1.0),
                     omega_p=p.get('omega_p', 8.0),
                     gamma=p.get('gamma', 0.05))
    if model == 'drude_lorentz':
        return DrudeLorentz(eps_inf=p.get('eps_inf', 1.0),
                            drude=p.get('drude'),
                            lorentz=p.get('lorentz', []))
    if model == 'tauc_lorentz':
        return TaucLorentz(eps_inf=p.get('eps_inf', 1.0),
                           Eg=p.get('Eg', 1.0),
                           oscillators=p.get('oscillators', []))
    if model == 'gaussian':
        return Gaussian(eps_inf=p.get('eps_inf', 1.0),
                        oscillators=p.get('oscillators', []))
    if model == 'gen_osc':
        # 解析 poles 與 oscillators
        # 擬合值寫在 spec['params']（Fitter 的路徑如 'e1_offset'、'oscillators[0].amp'），
        # 這裡把 params 疊到 layer / oscillators 上；舊版忽略 params，GUI 擬合 GenOsc 參數無效
        layer = dict(spec.get('layer', {}))
        for k in ('e1_offset', 'egap'):
            if k in p:
                layer[k] = p[k]
        oscs_raw = [dict(o) for o in spec.get('oscillators', [])]
        for i, po in enumerate(p.get('oscillators', []) or []):
            if i < len(oscs_raw) and isinstance(po, dict):
                oscs_raw[i].update(po)
        poles_raw = dict(layer.get('poles', {}))
        for k, v in (p.get('poles', {}) or {}).items():
            poles_raw[k] = pole_spec_merge(poles_raw.get(k, {}), v)

        uv = Pole(**poles_raw['uv']) if 'uv' in poles_raw else None
        ir = Pole(**poles_raw['ir']) if 'ir' in poles_raw else None

        oscs = []
        for o in oscs_raw:
            # 用 .get 避免 KeyError（每類型需要的欄位不同：Drude 無 en，
            # drude_rt 用 rho/tau 而非 amp/en/br）
            oscs.append(GenOscOscillator(
                type=o['type'],
                amp=o.get('amp', 0.0),
                en=o.get('en', 0.0),
                br=o.get('br', 0.0),
                rho=o.get('rho', 0.0),
                tau=o.get('tau', 0.0),
                active=o.get('active', True),
                Eg=o.get('Eg', 0.0),
                style=o.get('style'),
                **{k: o[k] for k in ('Ep', 'Et', 'Eu', 'elo', 'blo', 'mu', 'phase', 'R', 'lng',
                                          'Q', 'temp')
                   if k in o},
            ))
        return GenOsc(
            e1_offset=layer.get('e1_offset', 1.0),
            Egap=layer.get('egap', 0.0),
            uv_pole=uv, ir_pole=ir,
            oscillators=oscs,
        )
    if model == 'ema':
        def _resolve_sub(sub):
            if isinstance(sub, str) and sub.strip().lower() in ('below', 'above'):
                if layer_resolver is None:
                    raise ValueError(f'EMA 耦合參照 "{sub}" 需要透過膜層堆疊解析')
                return layer_resolver(sub.strip().lower())
            if isinstance(sub, dict) and 'ref' in sub:
                if layer_resolver is None:
                    raise ValueError(f'EMA 耦合參照 "{sub["ref"]}" 需要透過膜層堆疊解析')
                return layer_resolver(str(sub['ref']).strip().lower())
            return create_dispersion(sub, layer_resolver=layer_resolver)

        mat_a = _resolve_sub(spec.get('material_a', 'air'))
        mat_b = _resolve_sub(spec.get('material_b', 'air'))
        return EMA(
            material_a=mat_a,
            material_b=mat_b,
            fraction=float(p.get('fraction', spec.get('fraction', 0.5))),
            ema_type=str(spec.get('ema_type', p.get('ema_type', 'bruggeman'))),
            depolarization=float(p.get('depolarization', spec.get('depolarization', 1.0 / 3.0))),
        )
    if model == 'uniaxial':
        ord_spec = spec.get('ordinary', p.get('ordinary', p.get('o', p.get('no'))))
        ext_spec = spec.get('extraordinary', p.get('extraordinary', p.get('e', p.get('ne'))))
        if ord_spec is None or ext_spec is None:
            raise ValueError('uniaxial 模型需要指定 ordinary 與 extraordinary 色散模型')
        mat_o = create_dispersion(ord_spec, layer_resolver=layer_resolver)
        mat_e = create_dispersion(ext_spec, layer_resolver=layer_resolver)
        return Uniaxial(ordinary=mat_o, extraordinary=mat_e)
    raise ValueError(f'未知色散模型: {model}')


@dataclass
class Uniaxial(DispersionModel):
    """c 軸垂直膜面的單軸各向異性材料（面內 n_o = n_x = n_y，面外 n_e = n_z）

    s 偏振僅感測 ordinary (n_o)；p 偏振同時感測 ordinary (n_o) 與 extraordinary (n_e)。
    """
    ordinary: DispersionModel
    extraordinary: DispersionModel

    def epsilon(self, wavelength_nm: np.ndarray) -> np.ndarray:
        return self.ordinary.epsilon(wavelength_nm)

    def n_complex(self, wavelength_nm: np.ndarray) -> np.ndarray:
        return self.ordinary.n_complex(wavelength_nm)

    def n_complex_e(self, wavelength_nm: np.ndarray) -> np.ndarray:
        return self.extraordinary.n_complex(wavelength_nm)


# =============================================================================
# 內建材料庫
# =============================================================================

class MaterialLibrary:
    """內建材料庫 — 對 materials/*.csv 包裝 Pointwise 模型，含快取

    用法：
        m = MaterialLibrary.get('Si')                  # 預設 PCHIP
        m = MaterialLibrary.get('Au_JC', method='cubic')
        m = MaterialLibrary.get('air')                 # 空氣 (n=1, k=0)
    """
    _MATERIALS_DIR = Path(__file__).resolve().parents[2] / 'materials'
    _cache: dict = {}
    # WVASE 基板 .mat 名稱 → refractiveindex.info 資料中最接近的 materials/*.csv
    # （data/substrate/ 有該 .mat 時仍用 .mat；比較結果見 materials/SOURCES.md）
    MAT_ALIASES = {
        'mgo_g': 'MgO',
        'sapphire_e_sell': 'Sapphire_e_Sellmeier',
        'sapphire_o_sell': 'Sapphire_o_Sellmeier',
        'sapphire_tl': 'Sapphire_o_Sellmeier',
        'sio2_palik': 'SiO2',
        'sio2_jaw': 'SiO2',
        'sio2_thermal': 'SiO2',
        'silicon': 'Si',
        'sio_palik_g': 'SiO',
    }

    @classmethod
    def get(cls, name: str, method: str = 'pchip') -> DispersionModel:
        key = (name, method)
        if key in cls._cache:
            return cls._cache[key]

        if name == 'air':
            model: DispersionModel = Constant(n=1.0, k=0.0)
        elif isinstance(name, str) and name.lower() in ('sapphire_uniaxial', 'al2o3_uniaxial'):
            model = Uniaxial(
                ordinary=cls.get('Sapphire_o_Sellmeier', method=method),
                extraordinary=cls.get('Sapphire_e_Sellmeier', method=method),
            )
        else:
            real_name = 'Sapphire_o_Sellmeier' if name == 'sapphire' else name
            if (not isinstance(real_name, str) or not real_name
                    or '/' in real_name or '\\' in real_name or '..' in real_name):
                raise ValueError(f'不合法的材料名稱: {name!r}')
            base_dir = cls._MATERIALS_DIR.resolve()
            path = (base_dir / f'{real_name}.csv').resolve()
            if path.parent != base_dir:
                raise ValueError(f'材料路徑超出允許目錄: {name!r}')
            if path.exists():
                model = Pointwise.from_csv(path, method=method, name=name)
            else:
                # 試找對應的 WVASE .mat 檔（data/substrate/）
                mat_path = cls._find_wvase_mat(real_name)
                alias = cls.MAT_ALIASES.get(real_name.lower())
                if mat_path:
                    from .wvase_mat import read_wvase_mat
                    model = read_wvase_mat(mat_path)
                elif alias:
                    # 沒有 .mat 檔（例如網頁版）：改用 refractiveindex.info 最接近的資料
                    model = Pointwise.from_csv(cls._MATERIALS_DIR / f'{alias}.csv',
                                               method=method, name=name)
                else:
                    raise FileNotFoundError(
                        f'材料 "{name}" 找不到。可用：{cls.list_available()}')

        cls._cache[key] = model
        return model

    @classmethod
    def _substrate_dirs(cls):
        """放 WVASE .mat 的資料夾：data/substrate/（自己的檔）、private/data/substrate/（私人 repo）。
        公開 repo 兩個都沒有，會改用 refractiveindex.info 的對應資料（MAT_ALIASES）。"""
        root = cls._MATERIALS_DIR.parent
        return [d for d in (root / 'data' / 'substrate', root / 'private' / 'data' / 'substrate')
                if d.exists()]

    @classmethod
    def _find_wvase_mat(cls, name: str):
        """在 data/substrate/、private/data/substrate/ 找 .mat 檔（大小寫不敏感）"""
        for substrate_dir in cls._substrate_dirs():
            for f in substrate_dir.glob('*.mat'):
                if f.stem.lower() == name.lower():
                    return f
        return None

    @classmethod
    def list_available(cls) -> list:
        csv_mats = {p.stem for p in cls._MATERIALS_DIR.glob('*.csv')}
        # 加上 data/substrate/、private/data/substrate/ 的 .mat 檔
        for substrate_dir in cls._substrate_dirs():
            csv_mats.update(p.stem for p in substrate_dir.glob('*.mat'))
        return sorted(csv_mats)


# =============================================================================
# 自測：python -m ellipsometry.core.dispersion
# =============================================================================

if __name__ == '__main__':
    print('=== 內建材料 ===')
    print(' ', MaterialLibrary.list_available())

    # ---- 插值法比較（取 Au_JC，49 點稀疏資料，差異最明顯）----
    print('\n=== 插值法比較：Au_JC @ 555 nm（介於資料點之間）===')
    wl_test = np.array([555.0])
    for method in ['linear', 'cubic', 'pchip']:
        n, k = MaterialLibrary.get('Au_JC', method=method).n_k(wl_test)
        print(f'  {method:7s}: n={n[0]:.5f}  k={k[0]:.5f}')

    # ---- PolynomialNK 自動 degree（從 Au McPeak fit）----
    print('\n=== PolynomialNK: 從 Au 自動 fit 多項式（target MSE=0.05）===')
    au = MaterialLibrary.get('Au')
    poly = PolynomialNK.fit_from_data(
        au.wl, au.n, au.k,
        n_degree=1, target_mse=0.05, max_degree=12,
    )
    print(f'  最終 n_coeffs 階數 = {len(poly.n_coeffs) - 1}')
    print(f'  最終 k_coeffs 階數 = {len(poly.k_coeffs) - 1}')

    # ---- 基本範例 ----
    wl = np.array([300, 500, 800, 1500, 2000.0])
    print(f'\n=== Pointwise: Au @ {wl} nm (PCHIP) ===')
    n, k = MaterialLibrary.get('Au').n_k(wl)
    for w, nn, kk in zip(wl, n, k):
        print(f'  λ={w:6.0f} nm  n={nn:.3f}  k={kk:.3f}')

    print('\n=== Cauchy: A=1.5 B=0.01 C=0 @ 同上 ===')
    n, k = Cauchy(A=1.5, B=0.01, C=0).n_k(wl)
    for w, nn, kk in zip(wl, n, k):
        print(f'  λ={w:6.0f} nm  n={nn:.4f}  k={kk:.4f}')

    print('\n=== Drude-Lorentz (Au-like) @ 同上 ===')
    dl = DrudeLorentz(
        eps_inf=9.84,
        drude={'omega_p': 9.01, 'gamma': 0.072},
        lorentz=[
            {'A': 5.6, 'E0': 4.18, 'gamma': 0.83},   # interband ~ 300 nm
            {'A': 3.1, 'E0': 2.4,  'gamma': 0.43},   # ~ 520 nm
        ],
    )
    n, k = dl.n_k(wl)
    for w, nn, kk in zip(wl, n, k):
        print(f'  λ={w:6.0f} nm  n={nn:.3f}  k={kk:.3f}')

    print('\n=== GenOsc: 1 Lorentz + UV pole ===')
    go = create_dispersion({
        'model': 'gen_osc',
        'layer': {
            'e1_offset': 1.0,
            'poles': {'uv': {'position': 20.0, 'A': 40000.0}},
        },
        'oscillators': [
            {'type': 'lorentz', 'amp': 3.0, 'en': 4.5, 'br': 0.3},
        ],
    })
    n, k = go.n_k(wl)
    for w, nn, kk in zip(wl, n, k):
        print(f'  λ={w:6.0f} nm  n={nn:.3f}  k={kk:.3f}')
