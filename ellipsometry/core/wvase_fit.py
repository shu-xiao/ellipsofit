"""
WVASE 風格的擬合工具（手冊 Vol2 Chapter 11 — The Fit Window）

    wvase_lm()          — Marquardt-Levenberg，停止條件同 WVASE Fit|Defaults：
                          最大迭代數 / Minimum MSE / Change in MSE；數值微分用 Derivative increment；
                          上下界用投影 + fraction-to-boundary（不會一步把參數撞到界上）
    global_starts()     — Global Fit 起點：grid（WVASE 預設，N 維等距格點）或 random
    wvase_statistics()  — Fit|Stats：90% confidence FOM = 1.65·MSE·√C_ii、相關係數矩陣
                          （C = 曲率矩陣 α 的反矩陣，eq. 11.25–11.27）

參數以「向量 + 上下界」表示，與 lmfit 無關，方便 Fitter 兩種引擎共用。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

# WVASE Fit|Defaults 的預設值
#   derivative_increment 0.001 — 手冊 Vol2 11-8 明載
#   max_iter / min_mse / delta_mse — 手冊未載明預設值，以下為推論值
WVASE_FIT_DEFAULTS = {
    'max_iter': 35,
    'min_mse': 0.0,
    'delta_mse': 1e-4,          # 相對改善量 < 此值即停止（推論）
    'derivative_increment': 0.001,
    'initial_lambda': 1.0,      # Marquardt λ 起始值（推論；舊版 1e-3，第一步幾乎是純 Gauss-Newton）
    'delta_mse_count': 3,       # Change in MSE 需連續成立的次數（推論）
    'bound_mode': 'fraction',   # 'fraction'：碰界只走 90%；'clip'：舊版夾回邊界
    # 以下不是 WVASE：Marquardt 照 WVASE 停下後，改用準確 Jacobian（adaptive_jacobian）再精修。
    # 資料有 Ψ 接近 0°／90° 的點時，0.001 前向差分的步伐方向不準，擬合在平坦谷底提早停住，
    # 參數偏 1σ 以上（TL 薄膜 MC：Eg 偏差 +1.2σ、90% 覆蓋率 55%；精修後回到約 90%）。
    # 只接受讓 MSE 下降的步，平滑模型上通常一步就停、結果不變。設 False 回到純 WVASE 行為。
    'polish': True,
    'polish_max_iter': 30,
    'polish_delta_mse': 1e-7,
}



@dataclass
class LMResult:
    x: np.ndarray
    mse: float
    n_iter: int
    nfev: int
    reason: str
    history: list = field(default_factory=list)   # 每次接受步後的 MSE
    jac: Optional[np.ndarray] = None
    r: Optional[np.ndarray] = None
    polish_iter: int = 0                            # 收斂後用準確 J 精修接受的步數（見 wvase_lm）


def _mse(r: np.ndarray, m: int) -> float:
    dof = max(r.size - m, 1)
    return float(np.sqrt(np.sum(r * r) / dof))


def numerical_jacobian(fun: Callable, x: np.ndarray, r0: np.ndarray,
                       lo: np.ndarray, hi: np.ndarray,
                       deriv_inc: float) -> tuple:
    """前向差分 Jacobian；步長 = deriv_inc·|x|（x = 0 時用 deriv_inc），嚴格保持在 [lo, hi] 內"""
    n = x.size
    J = np.empty((r0.size, n))
    nfev = 0
    for k in range(n):
        h = deriv_inc * abs(x[k]) if x[k] != 0 else deriv_inc
        xk = x.copy()
        if xk[k] + h > hi[k]:
            if xk[k] - h >= lo[k]:
                h = -h
            else:
                up = hi[k] - xk[k]
                dn = xk[k] - lo[k]
                h = up if up >= dn else -dn
        elif xk[k] + h < lo[k]:
            h = min(hi[k] - xk[k], abs(h))
        if h == 0.0 or not np.isfinite(h):
            J[:, k] = 0.0
            continue
        xk[k] += h
        J[:, k] = (fun(xk) - r0) / h
        nfev += 1
    return J, nfev


def adaptive_jacobian(fun: Callable, x: np.ndarray, r0: np.ndarray,
                      lo: np.ndarray, hi: np.ndarray, h0: float = 1e-3,
                      levels: int = 5, rtol: float = 1e-7, scale_floor: bool = True) -> tuple:
    """誤差估計用的準確 Jacobian：中央差分 + 逐欄動態步長（步長減半 + Richardson 外插）

    不是 WVASE 的作法。WVASE 的 FOM 直接用迭代那組 0.001 前向差分（Vol2 11-8、式 11.26），
    numerical_jacobian 照做；但資料裡有 Ψ 接近 0°／90° 的點時 Δ 對參數的曲率極大，
    前向差分的截斷誤差 O(h) 經過高度相關參數的 (JᵀJ)⁻¹ 放大，σ 可以偏差好幾倍
    （實測 TL 薄膜 σ 比值 0.13–1.56，蒙地卡羅 90% 覆蓋率只有 72%）。

    每一欄從 h = h0·max(|x|, s) 開始（s = 典型尺度，見程式註解），每層步長減半：
        D_j = 中央差分（太靠近邊界時改用二階單邊公式，仍是 O(h²)）
        R_j = (4·D_j − D_{j−1}) / 3     （Richardson，O(h⁴)）
    相鄰兩層 R 的差當誤差估計，取誤差最小的那層；誤差 < rtol·|R| 就提早停。
    函數平滑時兩、三層就停；遇到曲率大的欄會自動用更小的步長。
    步長太小時捨入誤差會讓估計變大，所以不是一直取最小步長，而是取誤差估計最小的。

    回傳 (J, nfev)。
    """
    x = np.asarray(x, dtype=float)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    J = np.zeros((r0.size, x.size))
    nfev = 0
    for k in range(x.size):
        # 典型尺度下限 s：有限邊界取 1e-3·(hi − lo)，否則 1.0；x 接近 0（例如 Cauchy B = 1e-8）時
        # h0·|x| 會小到被捨入誤差吃掉
        # WVASE 式寬範圍（amp −1e7–1e9、厚度 0–1e8、ρ 1e-9–1000）時 1e-3·span 比參數本身大好幾個數量級，
        # 步長會跨過整個曲率區；所以 s 不超過 max(|x|, 1)，下限 > 0 的參數（ρ、τ、Br、En）不超過 |x|
        span0 = hi[k] - lo[k]
        s_k = 1e-3 * span0 if (np.isfinite(span0) and span0 > 0) else 1.0
        s_k = min(s_k, abs(x[k]) if (lo[k] > 0 and x[k] != 0) else max(abs(x[k]), 1.0))
        if not scale_floor:            # 精修（polish）沿用原本步長，不改變擬合軌跡
            s_k = abs(x[k]) if x[k] != 0 else 1.0
        h = h0 * max(abs(x[k]), s_k)
        if not np.isfinite(h) or h <= 0:
            continue
        span = hi[k] - lo[k]
        if np.isfinite(span) and span > 0:
            h = min(h, 0.25 * span)

        def ev(step):
            xk = x.copy()
            xk[k] += step
            return fun(xk)

        def diff(step):
            nonlocal nfev
            up_ok = x[k] + step <= hi[k]
            dn_ok = x[k] - step >= lo[k]
            if up_ok and dn_ok:
                nfev += 2
                return (ev(step) - ev(-step)) / (2 * step)
            if up_ok and x[k] + 2 * step <= hi[k]:          # 貼著下界：往上的二階單邊
                nfev += 2
                return (-3 * r0 + 4 * ev(step) - ev(2 * step)) / (2 * step)
            if dn_ok and x[k] - 2 * step >= lo[k]:          # 貼著上界：往下的二階單邊
                nfev += 2
                return (3 * r0 - 4 * ev(-step) + ev(-2 * step)) / (2 * step)
            return None

        D_prev = diff(h)
        if D_prev is None:
            continue
        best, best_err, R_prev = D_prev, np.inf, None
        for _ in range(levels):
            h *= 0.5
            D = diff(h)
            if D is None:
                break
            R = (4 * D - D_prev) / 3
            if R_prev is not None:
                scale = max(np.linalg.norm(R), 1e-300)
                err = np.linalg.norm(R - R_prev) / scale
                if err < best_err:
                    best, best_err = R, err
                elif err > 2 * best_err:     # 捨入誤差開始主導，再縮步長只會更糟
                    break
                if err < rtol:
                    break
            elif best_err == np.inf:
                best = R
            D_prev, R_prev = D, R
        J[:, k] = best
    return J, nfev


def _wvase_lm_clip(fun: Callable, x0, lo, hi,
             max_iter: int = WVASE_FIT_DEFAULTS['max_iter'],
             min_mse: float = WVASE_FIT_DEFAULTS['min_mse'],
             delta_mse: float = WVASE_FIT_DEFAULTS['delta_mse'],
             deriv_inc: float = WVASE_FIT_DEFAULTS['derivative_increment'],
             abort_check: Optional[Callable] = None,
             lam0: float = 1e-3, patience: int = 1,
             mse_report: Optional[Callable] = None) -> LMResult:
    """舊版（bound_mode='clip'，λ0 = 1e-3、Change in MSE 只看一次）：試探步直接夾回邊界。
    只留著重現舊結果用；一般擬合用 wvase_lm 的預設 'fraction'（見 wvase_lm 說明）。

    fun : x → 殘差向量（已除以 σ、已加權）
    lo, hi : 上下界（可為 ±inf）。試探步超出邊界時夾回邊界（WVASE range limits）。
    停止條件（任一成立）：
        - 迭代數達 max_iter（回傳最佳迭代結果）
        - MSE < min_mse
        - 一次被接受的步驟相對改善 (MSE_old − MSE_new)/MSE_old < delta_mse
    """
    x = np.clip(np.asarray(x0, dtype=float), lo, hi)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    m = x.size
    r = fun(x)
    nfev = 1
    mse = _mse(r, m)
    history = [mse]
    _rep_cache = {}

    def _below_min(xv, mse_int):
        if not (min_mse > 0):
            return False
        if mse_report is None:
            return mse_int < min_mse
        key = xv.tobytes()
        if key not in _rep_cache:
            _rep_cache.clear()
            _rep_cache[key] = float(mse_report(xv.copy()))
        return _rep_cache[key] < min_mse
    lam = lam0
    reason = 'max_iter'
    J = None
    it = 0
    small = 0
    if m == 0:
        return LMResult(x=x, mse=mse, n_iter=0, nfev=nfev, reason='no_params', history=history, r=r)
    if not np.isfinite(mse):
        return LMResult(x=x, mse=mse, n_iter=0, nfev=nfev, reason='non_finite', history=history, r=r)
    while it < max_iter:
        if abort_check is not None and abort_check():
            reason = 'aborted'
            break
        if _below_min(x, mse):
            reason = 'min_mse'
            break
        J, n_extra = numerical_jacobian(fun, x, r, lo, hi, deriv_inc)
        nfev += n_extra
        if not np.all(np.isfinite(J)):
            reason = 'non_finite'
            break
        A = J.T @ J
        g = J.T @ r
        if not (np.all(np.isfinite(A)) and np.all(np.isfinite(g))):
            reason = 'non_finite'
            break
        accepted = False
        for _ in range(12):
            D = np.diag(np.maximum(np.diag(A), 1e-30))
            try:
                step = -np.linalg.solve(A + lam * D, g)
            except np.linalg.LinAlgError:
                try:
                    step = -np.linalg.lstsq(A + lam * D, g, rcond=None)[0]
                except np.linalg.LinAlgError:
                    lam *= 10.0
                    continue
            x_try = np.clip(x + step, lo, hi)
            r_try = fun(x_try)
            nfev += 1
            mse_try = _mse(r_try, m)
            if np.isfinite(mse_try) and mse_try < mse:
                accepted = True
                break
            lam *= 10.0
        it += 1
        if not accepted:
            reason = 'no_improvement'
            break
        improvement = (mse - mse_try) / mse if (np.isfinite(mse) and mse > 0) else 0.0
        x, r, mse = x_try, r_try, mse_try
        history.append(mse)
        lam = max(lam / 10.0, 1e-12)
        if _below_min(x, mse):
            reason = 'min_mse'
            break
        small = small + 1 if improvement < delta_mse else 0
        if small >= patience:
            reason = 'delta_mse'
            break
    return LMResult(x=x, mse=mse, n_iter=it, nfev=nfev, reason=reason,
                    history=history, jac=J, r=r)


def wvase_lm(fun: Callable, x0, lo, hi,
             max_iter: int = WVASE_FIT_DEFAULTS['max_iter'],
             min_mse: float = WVASE_FIT_DEFAULTS['min_mse'],
             delta_mse: float = WVASE_FIT_DEFAULTS['delta_mse'],
             deriv_inc: float = WVASE_FIT_DEFAULTS['derivative_increment'],
             abort_check: Optional[Callable] = None,
             lam0: float = WVASE_FIT_DEFAULTS['initial_lambda'],
             patience: int = WVASE_FIT_DEFAULTS['delta_mse_count'],
             bound_mode: str = WVASE_FIT_DEFAULTS['bound_mode'],
             boundary_fraction: float = 0.9,
             mse_report: Optional[Callable] = None,
             jac_mode: str = 'wvase',
             polish: bool = False,
             polish_max_iter: int = WVASE_FIT_DEFAULTS['polish_max_iter'],
             polish_delta_mse: float = WVASE_FIT_DEFAULTS['polish_delta_mse']) -> LMResult:
    """Marquardt-Levenberg（WVASE Normal Fit 的停止邏輯）

    fun : x → 殘差向量（已除以 σ、已加權）
    lo, hi : 上下界（可為 ±inf）。
    bound_mode :
        'fraction'（預設）— 投影 Marquardt：
            · 已在界上、且梯度要把它往界外推的參數，這一步固定不動（active set），其餘參數照常解；
            · 試探步若會越界，該參數只走到「離界距離的 boundary_fraction（90%）」，不直接落在界上
              （interior-point 的 fraction-to-boundary 規則）。參數可以逐步逼近界，但不會一步撞上。
        'clip'（舊版）— 越界的分量直接夾回邊界。範例資料上第一步就把膜厚夾到 0：膜消失後
            MSE（1563）剛好比起點（1838）低所以被接受，之後光學常數的導數全為 0，擬合卡在「沒有膜」。
    阻尼：Marquardt 對角縮放，λ 起始 lam0（預設 1，第一步比純 Gauss-Newton 保守），步成功 λ/10、
        失敗 λ×10。只接受讓 MSE 下降的步，所以結果永遠不會比起點差。
    停止條件（任一成立）：
        - 迭代數達 max_iter
        - MSE < min_mse
        - 連續 patience 次（預設 3）被接受的步，相對改善 (MSE_old − MSE_new)/MSE_old < delta_mse
          （舊版只看一次：λ 剛被放大後的一小步就會讓擬合提早停。連續次數是推論）
        - 試了 16 個 λ 都找不到讓 MSE 下降的步（no_improvement，已在局部最小）
    mse_report : x → 對外回報的 MSE（例如 WVASE 2N−M 定義）。給了時 min_mse 停止條件用它判斷，
        不用內部殘差的 √(Σr²/(r.size−M))（sin_cos 目標 r.size = 3N、有 T 時分母不同，兩者會差很多）。
        步驟接受與否仍看內部目標函數。
    jac_mode : 'wvase'（deriv_inc 前向差分，WVASE 作法）或 'adaptive'（adaptive_jacobian，較貴但準）。
    polish : 上面的迭代停下後（delta_mse／max_iter／no_improvement），從停下的點改用 'adaptive'
        再跑最多 polish_max_iter 次（λ 從 1e-3 起、相對改善 < polish_delta_mse 就停）。
        只接受讓 MSE 下降的步。回傳的 reason 是原本的停止原因，polish_iter 記精修走了幾步。
    """
    if polish:
        res = wvase_lm(fun, x0, lo, hi, max_iter=max_iter, min_mse=min_mse, delta_mse=delta_mse,
                       deriv_inc=deriv_inc, abort_check=abort_check, lam0=lam0, patience=patience,
                       bound_mode=bound_mode, boundary_fraction=boundary_fraction,
                       mse_report=mse_report, jac_mode=jac_mode, polish=False)
        if res.reason not in ('delta_mse', 'max_iter', 'no_improvement') or polish_max_iter <= 0:
            return res
        pol = wvase_lm(fun, res.x, lo, hi, max_iter=polish_max_iter, min_mse=min_mse,
                       delta_mse=polish_delta_mse, deriv_inc=deriv_inc, abort_check=abort_check,
                       lam0=1e-3, patience=1, bound_mode='fraction',
                       boundary_fraction=boundary_fraction, mse_report=mse_report,
                       jac_mode='adaptive', polish=False)
        res.nfev += pol.nfev
        if pol.reason in ('aborted', 'non_finite') or not (pol.mse < res.mse):
            if pol.reason == 'aborted':
                res.reason = 'aborted'
            return res
        res.polish_iter = len(pol.history) - 1
        res.x, res.mse, res.r, res.jac = pol.x, pol.mse, pol.r, pol.jac
        res.history = res.history + pol.history[1:]
        return res
    if bound_mode == 'clip':
        return _wvase_lm_clip(fun, x0, lo, hi, max_iter=max_iter, min_mse=min_mse,
                              delta_mse=delta_mse, deriv_inc=deriv_inc, abort_check=abort_check,
                              lam0=lam0, patience=patience, mse_report=mse_report)
    if bound_mode != 'fraction':
        raise ValueError(f'未知 bound_mode: {bound_mode}')
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    x = np.clip(np.asarray(x0, dtype=float), lo, hi)
    m = x.size
    r = fun(x)
    nfev = 1
    mse = _mse(r, m)
    history = [mse]
    _rep_cache = {}

    def _below_min(xv, mse_int):
        if not (min_mse > 0):
            return False
        if mse_report is None:
            return mse_int < min_mse
        key = xv.tobytes()
        if key not in _rep_cache:
            _rep_cache.clear()
            _rep_cache[key] = float(mse_report(xv.copy()))
        return _rep_cache[key] < min_mse
    if m == 0:
        return LMResult(x=x, mse=mse, n_iter=0, nfev=nfev, reason='no_params', history=history, r=r)
    if not np.isfinite(mse):
        return LMResult(x=x, mse=mse, n_iter=0, nfev=nfev, reason='non_finite', history=history, r=r)
    span = np.where(np.isfinite(hi - lo), hi - lo, 1.0)
    tau = float(boundary_fraction)
    lam = lam0
    reason = 'max_iter'
    J = None
    it = 0
    small = 0
    while it < max_iter:
        if abort_check is not None and abort_check():
            reason = 'aborted'
            break
        if _below_min(x, mse):
            reason = 'min_mse'
            break
        if jac_mode == 'adaptive':
            J, n_extra = adaptive_jacobian(fun, x, r, lo, hi, h0=deriv_inc, scale_floor=False)
        else:
            J, n_extra = numerical_jacobian(fun, x, r, lo, hi, deriv_inc)
        nfev += n_extra
        if not np.all(np.isfinite(J)):
            reason = 'non_finite'
            break
        A = J.T @ J
        g = J.T @ r
        if not (np.all(np.isfinite(A)) and np.all(np.isfinite(g))):
            reason = 'non_finite'
            break
        tol = 1e-12 * span
        pinned = ((x - lo <= tol) & (g > 0)) | ((hi - x <= tol) & (g < 0))
        free = ~pinned & (np.diag(A) > 0)
        if not free.any():
            reason = 'no_improvement'
            it += 1
            break
        Af = A[np.ix_(free, free)]
        gf = g[free]
        Df = np.diag(np.maximum(np.diag(Af), 1e-30))
        accepted = False
        for _ in range(16):
            step = np.zeros(m)
            try:
                step[free] = -np.linalg.solve(Af + lam * Df, gf)
            except np.linalg.LinAlgError:
                try:
                    step[free] = -np.linalg.lstsq(Af + lam * Df, gf, rcond=None)[0]
                except np.linalg.LinAlgError:
                    lam *= 10.0
                    continue
            x_try = x + step
            below, above = x_try < lo, x_try > hi
            x_try[below] = x[below] - tau * (x[below] - lo[below])
            x_try[above] = x[above] + tau * (hi[above] - x[above])
            x_try = np.clip(x_try, lo, hi)
            r_try = fun(x_try)
            nfev += 1
            mse_try = _mse(r_try, m)
            if np.isfinite(mse_try) and mse_try < mse:
                accepted = True
                break
            lam *= 10.0
        it += 1
        if not accepted:
            reason = 'no_improvement'
            break
        improvement = (mse - mse_try) / mse if (np.isfinite(mse) and mse > 0) else 0.0
        x, r, mse = x_try, r_try, mse_try
        history.append(mse)
        lam = max(lam / 10.0, 1e-12)
        if _below_min(x, mse):
            reason = 'min_mse'
            break
        small = small + 1 if improvement < delta_mse else 0
        if small >= patience:
            reason = 'delta_mse'
            break
    return LMResult(x=x, mse=mse, n_iter=it, nfev=nfev, reason=reason,
                    history=history, jac=J, r=r)


# -----------------------------------------------------------------------------
# Global Fit 起點
# -----------------------------------------------------------------------------

def grid_points(lo, hi, guesses) -> list:
    """每個參數在 [min, max] 內取 n 個等距點（間距 = (max−min)/n，取各區間中點）

    WVASE：『guess values are spaced at equal increments between the minimum and maximum
    parameter limits, where the increment is (max − min)/(# of guesses)』（Vol2 11-23）。
    起點放在區間中點是推論（手冊未說是否含端點）。guesses = 1 → 用目前值。
    """
    axes = []
    for a, b, n in zip(lo, hi, guesses):
        n = int(max(n, 1))
        if n == 1:
            axes.append(None)
        else:
            inc = (b - a) / n
            axes.append(a + inc * (np.arange(n) + 0.5))
    return axes


MAX_GRID_STARTS = 50000


def global_starts(x0, lo, hi, method: str = 'grid', guesses=None,
                  n_random: int = 50, seed: int = 42,
                  max_grid: int = MAX_GRID_STARTS) -> np.ndarray:
    """回傳起點矩陣 (n_starts, n_params)

    method:
        'grid'   — WVASE Grid Global（預設）：各參數 guesses 個點的完整格點
        'random' — WVASE Random Global：在 [min, max] 內均勻隨機 n_random 點
    """
    x0 = np.asarray(x0, dtype=float)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise ValueError('Global fit 需要每個擬合參數都有有限的 min/max')
    if method == 'random':
        n_pts = int(n_random)
        if n_pts <= 0:
            return np.empty((0, x0.size), dtype=float)
        try:
            from scipy.stats import qmc
            sampler = qmc.LatinHypercube(d=x0.size, seed=seed)
            u = sampler.random(n=n_pts)
        except Exception:
            rng = np.random.default_rng(seed)
            u = rng.random((n_pts, x0.size))
        return lo + (hi - lo) * u
    if method != 'grid':
        raise ValueError(f'未知 global method: {method}')
    guesses = guesses if guesses is not None else [1] * x0.size
    axes = grid_points(lo, hi, guesses)
    grids = [ax if ax is not None else np.array([x0[i]]) for i, ax in enumerate(axes)]
    total = 1
    for g_ax in grids:
        total *= len(g_ax)
        if total > max_grid:
            raise ValueError(f'Grid Global 起點總數超過上限（>{max_grid}），請減少每參數猜測數或改用 Random Global')
    mesh = np.meshgrid(*grids, indexing='ij')
    return np.stack([g.ravel() for g in mesh], axis=1)


# -----------------------------------------------------------------------------
# Fit|Stats
# -----------------------------------------------------------------------------

# 參數「無法決定」的門檻：J 每一欄先除以自己的長度（與參數單位無關）再做 SVD，
# 奇異值 ≤ UNDETERMINED_RTOL·最大奇異值的方向視為沒有資訊；在這些方向上分量
# 超過 NULL_LOADING_TOL 的參數，誤差是無限大（無法決定），回傳 NaN 而不是 0。
UNDETERMINED_RTOL = 1e-6
NULL_LOADING_TOL = 1e-3


def gauss_newton_inverse(A: np.ndarray, n: Optional[int] = None) -> tuple:
    """(AᵀA)⁻¹ 與「無法決定」的參數遮罩 (C, undetermined)。

    A 的各欄先除以欄長度再做 SVD（避免參數單位影響門檻，也不顯式組 AᵀA 平方條件數）。
    - 整欄為 0（參數完全不影響殘差，例如振幅為 0 的振盪器的位置、寬度）→ 無法決定；
    - 縮放後奇異值 ≤ UNDETERMINED_RTOL·s_max 的方向上分量 > NULL_LOADING_TOL 的參數 → 無法決定；
    - 其餘參數的 C 只用有資訊的方向（這些參數在無資訊方向上的分量可忽略，結果不受影響）。
    無法決定的參數在 C 中整列、整行為 NaN。舊版把這些方向的 1/s² 設成 0，
    使退化參數的 FOM／統計誤差顯示成 0，看起來像「非常準」。
    """
    A = np.asarray(A, dtype=float)
    if n is None:
        n = A.shape[1] if A.ndim == 2 else 0
    C = np.full((n, n), np.nan)
    und = np.ones(n, dtype=bool)
    if n == 0:
        return np.zeros((0, 0)), np.zeros(0, dtype=bool)
    if A.ndim != 2 or A.shape[1] != n or A.size == 0 or not np.all(np.isfinite(A)):
        return C, und
    norms = np.sqrt(np.sum(A * A, axis=0))
    idx = np.flatnonzero(norms > 0)
    k = idx.size
    if k == 0:
        return C, und
    As = A[:, idx] / norms[idx]
    if As.shape[0] < k:                    # 點數比參數少：補 0 列，讓 vt 含完整的零空間
        As = np.vstack([As, np.zeros((k - As.shape[0], k))])
    try:
        _, sv, vt = np.linalg.svd(As, full_matrices=False)
    except np.linalg.LinAlgError:
        return C, und
    keep = sv > UNDETERMINED_RTOL * sv[0] if sv[0] > 0 else np.zeros(k, dtype=bool)
    null = vt[~keep]
    bad = (np.any(np.abs(null) > NULL_LOADING_TOL, axis=0) if null.size
           else np.zeros(k, dtype=bool))
    Ck = (vt[keep].T / sv[keep] ** 2) @ vt[keep]
    Ck = Ck / np.outer(norms[idx], norms[idx])
    C[np.ix_(idx, idx)] = Ck
    und[idx] = bad
    C[und, :] = np.nan
    C[:, und] = np.nan
    return C, und


def wvase_statistics(fun: Optional[Callable], x, lo, hi, mse: float,
                     deriv_inc: float = WVASE_FIT_DEFAULTS['derivative_increment'],
                     J: Optional[np.ndarray] = None) -> dict:
    """WVASE Fit|Stats（Vol2 11-14/11-15）

    fun : x → WVASE MSE 用的殘差向量（(c−m)/σ，未加使用者權重）；若已提供 J 則可為 None
    α_kl = Σ (∂r/∂a_k)(∂r/∂a_l)，C = α⁻¹
    FOM_i = 1.65·MSE·√C_ii（WVASE 顯示的 90% confidence limit）
    S_jk  = C_jk / √(C_jj·C_kk)
    參數退化（J 的某些方向沒有資訊）時，相關的參數 fom90／stderr 為 NaN、
    'undetermined' 為 True（無法決定），而不是 0；見 gauss_newton_inverse。
    """
    x = np.asarray(x, dtype=float)
    if J is None:
        r0 = fun(x)
        J, _ = numerical_jacobian(fun, x, r0, np.asarray(lo, float), np.asarray(hi, float),
                                  deriv_inc)
    n = x.size
    C, und = gauss_newton_inverse(J, n)
    diag = np.diag(C)                      # 無法決定的參數為 NaN
    with np.errstate(invalid='ignore'):
        sd = np.sqrt(np.clip(diag, 0, None))
        d = np.where(diag > 0, sd, np.nan)
        corr = np.clip(C / np.outer(d, d), -1.0, 1.0)
    return {'fom90': 1.65 * mse * sd, 'stderr': mse * sd, 'correlation': corr,
            'covariance': C, 'singular': bool(np.any(und)), 'undetermined': und}
