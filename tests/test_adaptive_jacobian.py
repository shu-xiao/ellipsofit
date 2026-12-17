"""stat90 用的準確 Jacobian（中央差分 + 動態步長）；FOM90 仍是 WVASE 的 0.001 前向差分

背景：資料裡有 Ψ 接近 0°／90° 的點時，Δ 對參數曲率極大，前向差分的截斷誤差經過
高度相關參數的 (JᵀJ)⁻¹ 放大，TL 薄膜的 σ 可偏差 0.13–1.56 倍（MC 90% 覆蓋率只有 72%）。
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ellipsometry.core.wvase_fit import adaptive_jacobian, numerical_jacobian  # noqa: E402
from ellipsometry.core.fitter import statistical_errors  # noqa: E402

T = np.linspace(0.0, 1.0, 40)


def f(x):
    # 第 0 欄曲率很大（相當於 Ψ→90° 附近 Δ 的快速變化），第 1、2 欄平滑
    return np.concatenate([np.sin(300.0 * x[0] * T), x[1] * np.exp(x[2] * T), x[0] * x[1] * T])


def J_exact(x):
    J = np.zeros((3 * T.size, 3))
    J[:T.size, 0] = 300.0 * T * np.cos(300.0 * x[0] * T)
    J[T.size:2 * T.size, 1] = np.exp(x[2] * T)
    J[T.size:2 * T.size, 2] = x[1] * T * np.exp(x[2] * T)
    J[2 * T.size:, 0] = x[1] * T
    J[2 * T.size:, 1] = x[0] * T
    return J


X = np.array([1.3, 2.0, -0.7])
INF = np.full(3, np.inf)


def test_adaptive_matches_analytic():
    J, nfev = adaptive_jacobian(f, X, f(X), -INF, INF, h0=1e-3)
    Je = J_exact(X)
    rel = np.linalg.norm(J - Je, axis=0) / np.linalg.norm(Je, axis=0)
    assert np.all(rel < 1e-6), rel
    assert nfev <= 3 * 2 * 6


def test_forward_difference_is_worse_on_curved_column():
    """對照：WVASE 的前向差分在高曲率欄誤差大很多（這正是 stat90 要換掉的原因）"""
    Jf, _ = numerical_jacobian(f, X, f(X), -INF, INF, 1e-3)
    Je = J_exact(X)
    assert np.linalg.norm(Jf[:, 0] - Je[:, 0]) / np.linalg.norm(Je[:, 0]) > 1e-2


@pytest.mark.parametrize('side', ['upper', 'lower'])
def test_adaptive_near_bounds_stays_inside(side):
    lo, hi = -INF.copy(), INF.copy()
    if side == 'upper':
        hi[1] = X[1] + 1e-6
    else:
        lo[1] = X[1] - 1e-6
    seen = []

    def g(x):
        seen.append(x[1])
        return f(x)
    J, _ = adaptive_jacobian(g, X, f(X), lo, hi, h0=1e-3)
    assert all(lo[1] <= v <= hi[1] for v in seen)
    Je = J_exact(X)
    assert np.linalg.norm(J[:, 1] - Je[:, 1]) / np.linalg.norm(Je[:, 1]) < 1e-5


def test_zero_parameter_uses_absolute_step():
    x = np.array([1.3, 2.0, 0.0])
    J, _ = adaptive_jacobian(f, x, f(x), -INF, INF, h0=1e-3)
    Je = J_exact(x)
    assert np.linalg.norm(J[:, 2] - Je[:, 2]) / np.linalg.norm(Je[:, 2]) < 1e-6


def test_near_zero_parameter_uses_typical_scale_floor():
    """x = 1e-8（例如 Cauchy B）：h0·|x| = 1e-11 會被函數的捨入誤差（量化到 1e-10）吃掉；
    步長下限取典型尺度後仍準確"""
    def q(x):
        return np.round(np.concatenate([x[0] * T + x[1] ** 2, np.exp(x[1] * T)]), 10)
    x = np.array([2.0, 1e-8])
    Je = np.zeros((2 * T.size, 2))
    Je[:T.size, 0] = T
    Je[T.size:, 1] = T                       # d exp(x T)/dx ≈ T（x ≈ 0）
    J, _ = adaptive_jacobian(q, x, q(x), -INF[:2], INF[:2], h0=1e-3)
    assert np.linalg.norm(J[:, 1] - Je[:, 1]) / np.linalg.norm(Je[:, 1]) < 1e-2
    # 有限邊界：下限 = 1e-3·(hi − lo)
    J2, _ = adaptive_jacobian(q, x, q(x), np.array([0.0, -1.0]), np.array([10.0, 1.0]), h0=1e-3)
    assert np.linalg.norm(J2[:, 1] - Je[:, 1]) / np.linalg.norm(Je[:, 1]) < 1e-2


def test_statistical_errors_uses_accurate_jacobian():
    """沒給 J 時 stat90 = 用解析 J 算出的值（舊版用前向差分，會偏）"""
    u0 = f(X)
    a = np.ones_like(u0)
    group = np.zeros(u0.size, dtype=int)
    se = statistical_errors(f, X, -INF, INF, a, group, 3, 1e-3, u0=u0)
    ref = statistical_errors(None, X, -INF, INF, a, group, 3, 1e-3, u0=u0, J=J_exact(X))
    np.testing.assert_allclose(se['stat90'], ref['stat90'], rtol=1e-5)
