"""物理／光學審查修正的回歸測試

1. 藍寶石基板：Al2O3.csv 是非晶薄膜氧化鋁（Boidin 2016），不是藍寶石；當基板時要有警告
2. Pointwise 重複波長（refractiveindex.info 資料接縫）不可讓材料整個載入失敗
3. pseudo_epsilon 的 WVASE Δ 慣例（Δ_tmm = 180° − Δ_WVASE，不只是差 180°）
4. 逐點 n,k 反演（e1_only / e2_only 用）以前一個波長的解 warm start
"""
import os
import sys
import warnings

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ellipsometry.core.dispersion import MaterialLibrary, Pointwise  # noqa: E402
from ellipsometry.core.fitter import check_substrate_material  # noqa: E402
from ellipsometry.core.tmm_calc import (Layer, calculate, invert_nk_pointbypoint,  # noqa: E402
                                        pseudo_epsilon)


def test_al2o3_csv_is_not_sapphire_and_sapphire_alias_is():
    wl = np.array([500.0])
    n_film = MaterialLibrary.get('Al2O3').n_k(wl)[0][0]
    n_sap = MaterialLibrary.get('sapphire').n_k(wl)[0][0]
    assert abs(n_sap - 1.7742) < 2e-3          # Malitson 1962 o 光
    assert n_sap - n_film > 0.05               # Al2O3.csv（非晶膜）明顯比藍寶石低


def test_substrate_al2o3_warning():
    cfg = {'layers': [{'material': 'air'}, {'material': 'Si'}, {'material': 'Al2O3'}]}
    assert check_substrate_material(cfg)
    cfg['layers'][-1]['material'] = 'sapphire'
    assert check_substrate_material(cfg) == []
    cfg['layers'][-1]['material'] = {'model': 'cauchy'}
    assert check_substrate_material(cfg) == []


def test_substrate_warning_only_on_yaml_entry(tmp_path):
    """基板警告只在 fit_from_config（YAML 入口）加入；Fitter.fit() 不加，
    避免網頁範例（刻意用 Al2O3）每次都多一行警告把參數表擠出畫面（UX S2.12）"""
    import yaml
    from ellipsometry.core.fitter import Fitter, fit_from_config
    from ellipsometry.core.generate import generate_data
    from ellipsometry.core.io import write_wvase_data
    cfg = {
        'layers': [
            {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
            {'name': 'film', 'material': {'model': 'cauchy', 'A': 1.6, 'B': 0.0, 'C': 0.0},
             'thickness': 50.0, 'coherent': True, 'fit_thickness': True,
             'thickness_bounds': [5.0, 200.0]},
            {'name': 'sub', 'material': 'Al2O3', 'thickness': 5e5, 'coherent': False,
             'fit_thickness': False},
        ],
        'model_options': {'backside_reflections': 0},
        'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 20},
    }
    wl = np.linspace(400.0, 900.0, 21)
    d, _ = generate_data(cfg, wl, [70.0], include_T=False, seed=1)
    msg = 'amorphous thin-film alumina'
    r_direct = Fitter(cfg, d).fit(verbose=False)
    assert not any(msg in w for w in r_direct.warnings)
    p_r = tmp_path / 'r.dat'
    write_wvase_data(p_r, d)
    cfg_y = dict(cfg, data={'reflection': {'file': str(p_r)}})
    p_cfg = tmp_path / 'cfg.yaml'
    p_cfg.write_text(yaml.safe_dump(cfg_y), encoding='utf-8')
    r_yaml = fit_from_config(p_cfg, verbose=False)
    assert any(msg in w for w in r_yaml.warnings)


def test_pointwise_duplicate_wavelengths_average():
    p = Pointwise([400, 500, 500, 600], [1.0, 2.0, 3.0, 4.0], [0, 0, 0.2, 0], method='pchip')
    assert np.all(np.diff(p.wl) > 0)
    n, k = p.n_k(np.array([500.0]))
    assert abs(n[0] - 2.5) < 1e-12 and abs(k[0] - 0.1) < 1e-12


@pytest.mark.parametrize('name', ['Al2O3', 'SiO2', 'MgO', 'MgO_Palik', 'TiO2', 'TiO2_Palik',
                                  'Sapphire_o_Sellmeier', 'Sapphire_e_Sellmeier', 'Glass_BK7',
                                  'Glass_SodaLime', 'Quartz_o'])
def test_dielectric_material_files_are_dielectric(name):
    """舊 Al2O3_Palik.csv 其實是金屬鋁（n≈0.67、k≈5.2 @500 nm）；守門：介電材料檔在可見光要透明"""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = MaterialLibrary.get(name)
    n, k = m.n_k(np.array([500.0, 633.0, 1000.0]))
    assert np.all(n > 1.2) and np.all(k < 0.05)


def test_pseudo_epsilon_conventions():
    air, si = MaterialLibrary.get('air'), MaterialLibrary.get('Si')
    wl = np.array([400.0, 633.0, 1200.0])
    r = calculate([Layer('a', air, np.inf), Layer('s', si, np.inf)], wl, [70.0],
                  compute_transmission=False)
    eps = si.epsilon(wl)
    psi, d_tmm = r.psi[:, 0], r.delta[:, 0]
    d_wvase = (180.0 - d_tmm) % 360.0          # io.read_reflection 的反向轉換
    d_std = d_tmm + 180.0
    for conv, d in (('tmm', d_tmm), ('wvase', d_wvase), ('standard', d_std)):
        got = pseudo_epsilon(psi, d, 70.0, convention=conv)
        assert np.max(np.abs(got - eps)) < 1e-9, conv
        assert np.all(got.imag >= -1e-12), conv


def test_pointbypoint_warm_start_recovers_metal_film():
    air, gold, glass = (MaterialLibrary.get(n) for n in ('air', 'Au_JC', 'SiO2'))
    wl = np.arange(400.0, 1001.0, 25.0)
    d = 20.0
    stack = [Layer('a', air, np.inf), Layer('f', gold, d), Layer('s', glass, np.inf)]
    r = calculate(stack, wl, [70.0], compute_transmission=False)
    nk = invert_nk_pointbypoint(r.psi[:, 0], r.delta[:, 0], wl, 70.0,
                                [stack[0]], d, stack[2])
    n_true, k_true = gold.n_k(wl)
    assert np.max(np.abs(nk[:, 0] - n_true)) < 5e-3
    assert np.max(np.abs(nk[:, 1] - k_true)) < 5e-3


def test_e2_only_seeds_pointbypoint_with_model_nk():
    """厚介電膜的單角度逐點反演有多重解：Fitter 要用目前模型的 n,k 當起點"""
    from ellipsometry.core.fitter import Fitter
    from ellipsometry.core.io import EllipsometryData
    air, si = MaterialLibrary.get('air'), MaterialLibrary.get('Si')
    wl = np.arange(500.0, 1001.0, 20.0)
    d = 300.0
    true_film = {'model': 'cauchy', 'params': {'A': 2.20, 'B': 0.020, 'C': 0.0}}
    from ellipsometry.core.dispersion import create_dispersion
    truth = create_dispersion(true_film)
    r = calculate([Layer('a', air, np.inf), Layer('f', truth, d), Layer('s', si, np.inf)],
                  wl, [70.0], compute_transmission=False)
    data = EllipsometryData(wavelength=wl, angles=[70.0], psi=r.psi, delta=r.delta)
    cfg = {'layers': [
        {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
        {'name': 'film', 'thickness': d, 'fit_thickness': False,
         'material': {'model': 'cauchy', 'params': {'A': 2.15, 'B': 0.018, 'C': 0.0},
                      'fit': ['A', 'B']}},
        {'name': 'sub', 'material': 'Si', 'thickness': 'infinite'}],
        'fit': {'target': 'e2_only'}}
    eps = Fitter(cfg, data)._extract_eps_per_angle()[0]
    nk = np.sqrt(eps)
    n_true, _ = truth.n_k(wl)
    assert np.max(np.abs(nk.real - n_true)) < 1e-3
