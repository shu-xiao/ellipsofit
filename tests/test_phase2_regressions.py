"""Phase 2 回歸測試：point_by_point 加速精度、Fitter 就地層更新、autofit 遺留清理"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ellipsometry.core import autofit as af  # noqa: E402
from ellipsometry.core.dispersion import create_dispersion  # noqa: E402
from ellipsometry.core.fitter import Fitter, build_layers_from_params  # noqa: E402
from ellipsometry.core.generate import generate_data  # noqa: E402
from ellipsometry.core.io import TransmissionData  # noqa: E402

AIR = {'name': 'air', 'material': 'air', 'thickness': 'infinite'}
SUB_AL2O3 = {'name': 'sub', 'material': 'Al2O3', 'thickness': 5e5, 'coherent': False}


def _metal_cfg(backside: float = 0.0) -> dict:
    rep = {
        'e1': 2.5,
        'oscs': [
            {'type': 'drude', 'amp': 40.0, 'br': 0.4},
            {'type': 'lorentz', 'amp': 4.0, 'en': 3.2, 'br': 1.8},
        ],
        'pole': {'position': 9.0, 'magnitude': 1.5},
    }
    return {
        'layers': [
            AIR,
            {'name': 'film', 'material': af.quick_spec(rep, fit=True),
             'thickness': 20.0, 'coherent': True, 'fit_thickness': True,
             'thickness_bounds': [2.0, 200.0]},
            SUB_AL2O3,
        ],
        'model_options': {'backside_reflections': backside},
        'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 30},
    }


@pytest.mark.parametrize('backside', [0.0, np.inf])
def test_point_by_point_fast_matches_truth_and_fallback(backside):
    cfg = _metal_cfg(backside=backside)
    wl = np.linspace(350.0, 1600.0, 25)
    d, _ = generate_data(cfg, wl, [65.0, 70.0, 75.0], include_T=False, seed=0)
    true_mat = create_dispersion(cfg['layers'][1]['material'])
    nk_true = true_mat.n_complex(wl)

    n_fast, k_fast, ok_fast = af.point_by_point(cfg, 1, d, None, 20.0, lambda w: (2.0, 2.0))
    assert ok_fast.all()
    np.testing.assert_allclose(n_fast, nk_true.real, atol=5e-3)
    np.testing.assert_allclose(k_fast, nk_true.imag, atol=5e-3)

    # 與通用後備路徑逐點結果一致
    order = np.argsort(wl)[::-1]
    n_fb, k_fb, ok_fb = af._point_by_point_fallback(cfg, 1, d, 20.0, lambda w: (2.0, 2.0), order)
    assert ok_fb.all()
    np.testing.assert_allclose(n_fast, n_fb, atol=5e-3)
    np.testing.assert_allclose(k_fast, k_fb, atol=5e-3)


def test_fitter_inplace_updater_matches_fresh_build_and_isolates_snapshot():
    cfg = _metal_cfg(backside=0.0)
    wl = np.linspace(400.0, 1400.0, 31)
    d, T = generate_data(cfg, wl, [65.0, 75.0], include_T=True, seed=1)

    cfg_start = copy.deepcopy(cfg)
    cfg_start['layers'][1]['thickness'] = 24.0
    f = Fitter(cfg_start, d, T)

    # 驗證 _LayerUpdater 直接屬性綁定生效（GenOsc 不需重建材料）
    assert not f._layer_updater._rebuild_layers

    # 隨意改一組參數，快取就地路徑與全新 build_layers_from_params 必須逐點一致
    p1 = f.params.copy()
    p1['L1__thickness'].value = 19.5
    p1['L1__e1_offset'].value = 2.8
    p1['L1__oscillators_0__amp'].value = 38.0
    p1['L1__poles__uv__magnitude'].value = 2.1

    _, res_fast = f._forward(p1, fresh_layers=False)
    _, res_fresh = f._forward(p1, fresh_layers=True)
    np.testing.assert_allclose(res_fast.psi, res_fresh.psi, atol=1e-12)
    np.testing.assert_allclose(res_fast.delta, res_fresh.delta, atol=1e-12)
    np.testing.assert_allclose(res_fast.T, res_fresh.T, atol=1e-12)

    # FitResult.layers 必須是獨立快照，不受後續 _forward(p2) 影響
    res_fit = f.fit(verbose=False)
    snap_thk = res_fit.layers[1].thickness_nm
    snap_e1 = res_fit.layers[1].material.e1_offset
    p2 = f.params.copy()
    p2['L1__thickness'].value = 77.0
    p2['L1__e1_offset'].value = 9.9
    f._forward(p2, fresh_layers=False)
    assert res_fit.layers[1].thickness_nm == snap_thk
    assert res_fit.layers[1].material.e1_offset == snap_e1


def test_fitter_inplace_updater_handles_dict_rebuild_models():
    """DrudeLorentz 等巢狀 dict 模型走免 deepcopy 的 dict-slot 重建路徑，結果與全新重建一致"""
    cfg = {
        'layers': [
            AIR,
            {
                'name': 'film', 'thickness': 30.0, 'coherent': True, 'fit_thickness': True,
                'thickness_bounds': [5.0, 100.0],
                'material': {
                    'model': 'drude_lorentz',
                    'params': {'eps_inf': 1.5,
                               'drude': {'omega_p': 7.5, 'gamma': 0.1},
                               'lorentz': [{'A': 2.0, 'E0': 3.0, 'gamma': 1.0}]},
                    'fit': ['eps_inf', 'drude.omega_p', 'lorentz[0].A'],
                    'bounds': {'eps_inf': [0.5, 5.0], 'drude.omega_p': [2.0, 15.0],
                               'lorentz[0].A': [0.0, 20.0]},
                },
            },
            SUB_AL2O3,
        ],
        'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 15},
    }
    wl = np.linspace(400.0, 1200.0, 21)
    d, _ = generate_data(cfg, wl, [70.0], include_T=False, seed=0)
    f = Fitter(cfg, d, None)
    assert f._layer_updater._rebuild_layers

    p = f.params.copy()
    p['L1__drude__omega_p'].value = 8.2
    p['L1__lorentz_0__A'].value = 3.5
    _, r_fast = f._forward(p, fresh_layers=False)
    _, r_fresh = f._forward(p, fresh_layers=True)
    np.testing.assert_allclose(r_fast.psi, r_fresh.psi, atol=1e-12)
    np.testing.assert_allclose(r_fast.delta, r_fresh.delta, atol=1e-12)


def test_autofit_max_iter_coarse_vs_refine_not_truncated(monkeypatch):
    seen = []

    class DummyFitter:
        def __init__(self, cfg, data, T):
            seen.append(cfg['fit']['max_iter'])

        def fit(self, verbose=False):
            return 'ok'

    monkeypatch.setattr(af, 'Fitter', DummyFitter)
    cfg = {'layers': [AIR, SUB_AL2O3], 'fit': {}}
    af._fit(cfg, None, None, max_iter=60)
    af._fit(cfg, None, None, max_iter=40)
    af._fit(cfg, None, None, max_iter=40, coarse=True)
    af._fit(cfg, None, None, max_iter=10, coarse=True)
    assert seen == [60, 40, af.AUTOFIT_COARSE_MAX_ITER, 10]


def test_autofit_single_aic_uses_reported_mse():
    assert not hasattr(af, '_aic_r')

    class FakeResult:
        def __init__(self, mse, n_data, n_param, chi_square):
            self.mse = mse
            self.n_data = n_data
            self.n_param = n_param
            self.chi_square = chi_square

    # chi_square 刻意設成與 mse 脫鉤（模擬 sin_cos 3N 或加權後 χ²），_aic 仍應完全由 r.mse 決定
    r1 = FakeResult(mse=2.0, n_data=200, n_param=5, chi_square=99999.0)
    r2 = FakeResult(mse=2.0, n_data=200, n_param=5, chi_square=1.0)
    assert af._aic(r1) == pytest.approx(af._aic(r2), rel=1e-12)
    expected = 200 * np.log((2.0 ** 2 * 195) / 200) + 10
    assert af._aic(r1) == pytest.approx(expected, rel=1e-12)


def test_subsample_protects_narrow_T_and_drops_insufficient_T():
    wl = np.linspace(300.0, 2000.0, 200)
    cfg = _metal_cfg()
    d, T_full = generate_data(cfg, wl, [65.0, 75.0], include_T=True, seed=2)

    # 情境 1：T 只有窄區間 [500, 700] nm（原始約 24 點 ≥ 12），抽 40 點時不能只剩 4–5 點
    m_narrow = (wl >= 500.0) & (wl <= 700.0)
    T_narrow = TransmissionData(wavelength=wl[m_narrow], T=T_full.T[m_narrow])
    ds, Ts = af._subsample(d, T_narrow, n=40, min_T_points=12)
    assert Ts is not None
    in_t = (ds.wavelength >= Ts.wavelength.min()) & (ds.wavelength <= Ts.wavelength.max())
    assert int(in_t.sum()) >= 12
    # 端點未被縮窄
    assert Ts.wavelength.min() == pytest.approx(T_narrow.wavelength.min())
    assert Ts.wavelength.max() == pytest.approx(T_narrow.wavelength.max())

    # 情境 2：T 極窄（原始僅 5 點 < min_T_points=12）→ 粗掃暫忽略 T
    m_tiny = (wl >= 500.0) & (wl <= 540.0)
    T_tiny = TransmissionData(wavelength=wl[m_tiny], T=T_full.T[m_tiny])
    assert m_tiny.sum() < 12
    ds2, Ts2 = af._subsample(d, T_tiny, n=40, min_T_points=12)
    assert Ts2 is None
    assert ds2.n_wavelength == 40
