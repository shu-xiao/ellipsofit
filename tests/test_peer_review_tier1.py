"""Regression tests for peer-review Tier 1 fixes:
- kk_consistency non-negative passive pole bounds (uv_amp >= 0, ir_amp >= 0)
- invert_nk_pointbypoint fixed_layers_below preservation on multi-layer stacks
- statistical_errors proportional per-group dof (no double subtraction)
"""
from __future__ import annotations

import numpy as np

from ellipsometry.core.advanced import HC, kk_consistency
from ellipsometry.core.dispersion import Cauchy, Constant, MaterialLibrary
from ellipsometry.core.fitter import statistical_errors
from ellipsometry.core.tmm_calc import Layer, calculate, invert_nk_pointbypoint


def test_kk_consistency_enforces_non_negative_poles():
    """被動介質檢驗不允許負強度 UV/IR pole 掩蓋非物理 ε1。"""
    E = np.linspace(1.2, 4.5, 100)
    wl = HC / E
    # 故意構造「純負 UV pole」的非物理 ε1（ε2 = 0，但 ε1 隨能量上升反而下降）
    e1_bad = 4.0 - 15.0 / (6.0 ** 2 - E ** 2)
    n_bad = np.sqrt(np.clip(e1_bad, 1e-4, None))
    k_bad = np.zeros_like(E)
    out = kk_consistency(wl, n_bad, k_bad)
    assert out["uv_amp"] >= 0.0
    assert out["ir_amp"] >= 0.0
    assert not out["consistent"]


def test_invert_nk_pointbypoint_respects_fixed_layers_below():
    """含中間固定層（待測膜 / SiO2 / Si）時，逐點反演必須保留 fixed_layers_below。"""
    wl = np.array([450.0, 550.0, 650.0, 750.0])
    air = Layer("air", MaterialLibrary.get("air"), np.inf, coherent=False)
    target_true = Layer("film", Constant(n=2.1, k=0.15), 40.0, coherent=True)
    sio2_below = Layer("SiO2", Cauchy(A=1.45, B=0.0035), 100.0, coherent=True)
    si_sub = Layer("Si", MaterialLibrary.get("Si"), 1e6, coherent=False)

    sim = calculate([air, target_true, sio2_below, si_sub], wl, [70.0],
                    compute_transmission=False, compute_R=False)

    nk_with = invert_nk_pointbypoint(
        sim.psi[:, 0], sim.delta[:, 0], wl, 70.0,
        fixed_layers_above=[air],
        target_thickness_nm=40.0,
        substrate=si_sub,
        initial_nk=np.tile([2.0, 0.1], (len(wl), 1)),
        fixed_layers_below=[sio2_below],
    )
    nk_without = invert_nk_pointbypoint(
        sim.psi[:, 0], sim.delta[:, 0], wl, 70.0,
        fixed_layers_above=[air],
        target_thickness_nm=40.0,
        substrate=si_sub,
        initial_nk=np.tile([2.0, 0.1], (len(wl), 1)),
    )
    assert np.max(np.abs(nk_with[:, 0] - 2.1)) < 1e-2
    assert np.max(np.abs(nk_with[:, 1] - 0.15)) < 1e-2
    # 確認忽略中間 SiO2 層確實會偏差很大（測試有效）
    assert np.max(np.abs(nk_without[:, 0] - 2.1)) > 0.2


def test_statistical_errors_proportional_dof_small_second_group():
    """當第二組點數接近 nvarys 時，不應因重複扣除完整 nvarys 導致變異數膨脹。"""
    rng = np.random.default_rng(42)
    n0, n1 = 100, 6
    nvarys = 5
    X = rng.normal(size=(n0 + n1, nvarys))
    y = rng.normal(scale=1.0, size=n0 + n1)
    a = np.ones(n0 + n1)
    group = np.array([0] * n0 + [1] * n1)
    x = np.linalg.lstsq(X, y, rcond=None)[0]
    u = X @ x - y

    st = statistical_errors(lambda xx: X @ xx - y, x,
                            [-np.inf] * nvarys, [np.inf] * nvarys,
                            a, group, nvarys)

    # 各組自由度 = N_g − Σ_{i∈g} h_i（槓桿和）的解析參考解；小組 h 較大，dof1 比點數比例分攤小
    Hi = np.linalg.inv(X.T @ X)
    h = np.clip(np.einsum('ij,jk,ik->i', X, Hi, X), 0.0, 0.99)
    dof0 = n0 - h[group == 0].sum()
    dof1 = max(n1 - h[group == 1].sum(), 1.0)
    v = np.where(group == 0, np.sum(u[group == 0] ** 2) / dof0,
                 np.sum(u[group == 1] ** 2) / dof1)
    cov = Hi @ (X.T @ (v[:, None] * X)) @ Hi
    np.testing.assert_allclose(st["stat90"], 1.65 * np.sqrt(np.diag(cov)), rtol=1e-5)
