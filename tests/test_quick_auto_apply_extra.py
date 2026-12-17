"""PR #29 回歸測試：Quick「少 1 個 Lorentz」簡化變體、背景條件變體（quick_extra_variants）與自動套用介面"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from ellipsometry.core.autofit import EXTRA_VARIANTS_MSE, quick_autofit, quick_extra_variants
from ellipsometry.core.generate import generate_data

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / 'webapp'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(WEB))


def _base_cfg(sub='Si'):
    return {
        'layers': [
            {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
            {'name': 'film', 'material': {'model': 'cauchy', 'params': {'A': 1.5, 'B': 0.01, 'C': 0.0},
                                          'fit': [], 'bounds': {}},
             'thickness': 20.0, 'coherent': True, 'fit_thickness': True},
            {'name': 'sub', 'material': sub, 'thickness': 'infinite'},
        ],
        'model_options': {'angle_offset': 0.0, 'backside_reflections': 0.0},
        'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 50,
                'weighting': {'sigma_psi': 0.05, 'sigma_delta': 0.1}},
    }


def _genosc_film(e1, oscs, thk=30.0):
    return {
        'name': 'film', 'thickness': thk, 'coherent': True, 'fit_thickness': True,
        'material': {
            'model': 'gen_osc',
            'layer': {'e1_offset': e1, 'egap': 0.0, 'poles': {}},
            'oscillators': oscs,
            'params': {'e1_offset': e1, 'poles': {},
                       'oscillators': [{k: v for k, v in o.items() if k != 'type'} for o in oscs]},
            'fit': [], 'bounds': {},
        },
    }


# =============================================================================
# 1. Quick 常駐「少 1 個 Lorentz（簡化）」變體
# =============================================================================

def test_quick_metal_includes_or_prunes_to_fewer_lorentz():
    """真實膜只有 Drude + 1 Lorentz 時，Quick 應能簡化（自動剪掉或提供「少 1 個 Lorentz」變體）"""
    wl = np.linspace(350, 1600, 65)
    oscs = [{'type': 'drude', 'amp': 30.0, 'br': 1.2},
            {'type': 'lorentz', 'amp': 4.0, 'en': 3.2, 'br': 1.4}]
    truth = _base_cfg('Si')
    truth['layers'][1] = _genosc_film(2.0, oscs, thk=25.0)
    data, _ = generate_data(truth, wl, [65.0, 75.0], noise_psi=0.02, noise_delta=0.05, seed=7)

    out = quick_autofit(_base_cfg('Si'), data, None, film_index=1, material='metal', thickness_guess=25.0)
    cands = out['candidates']
    assert cands
    # 必須有「少 1 個 Lorentz」變體，或是基本模型已被 _prune_extra 剪到只剩 2 個振盪器（Drude + 1 Lorentz）
    has_drop_var = any('少 1 個 Lorentz' in c['label'] for c in cands)
    already_pruned = len(cands[0]['oscillators']) <= 2
    assert has_drop_var or already_pruned, [c['label'] for c in cands]
    assert cands[0]['mse'] < 2.0
    assert abs(cands[0]['thickness'] - 25.0) < 1.5


# =============================================================================
# 2. quick_extra_variants：MSE ≤ EXTRA_VARIANTS_MSE（1.5）零額外耗時略過
# =============================================================================

def test_quick_extra_skips_when_mse_already_good():
    wl = np.linspace(400, 1200, 30)
    truth = _base_cfg('Si')
    truth['layers'][1] = _genosc_film(2.0, [{'type': 'drude', 'amp': 25.0, 'br': 1.0}], thk=20.0)
    data, _ = generate_data(truth, wl, [70.0], noise_psi=0.0, noise_delta=0.0)
    base_cand = {'mse': 1.2, 'aic': 10.0, 'thickness': 20.0, 'e1_offset': 2.0,
                 'oscillators': [{'type': 'drude', 'amp': 25.0, 'br': 1.0}], 'pole': None}
    ex = quick_extra_variants(_base_cfg('Si'), data, None, base_cand, material='metal')
    assert ex['skipped'] is True
    assert ex['candidates'] == []


# =============================================================================
# 3. quick_extra_variants：表面粗糙層 Bruggeman EMA 救援
# =============================================================================

def test_quick_extra_discovers_surface_roughness_ema():
    """含 6 nm 表面粗糙層的金屬膜：平面模型欠擬合（MSE > 1.5 觸發門檻），背景進階測試應找出粗糙層並大幅降 MSE"""
    wl = np.linspace(350, 1600, 55)
    oscs = [{'type': 'drude', 'amp': 35.0, 'br': 1.0},
            {'type': 'lorentz', 'amp': 4.5, 'en': 3.0, 'br': 1.2}]
    rough_layer = {
        'name': 'rough', 'thickness': 6.0, 'coherent': True, 'fit_thickness': False,
        'material': {
            'model': 'ema', 'ema_type': 'bruggeman',
            'material_a': 'below', 'material_b': 'air',
            'params': {'fraction': 0.5, 'depolarization': 1.0 / 3.0},
            'fit': [], 'bounds': {},
        },
    }
    truth = {
        'layers': [
            {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
            rough_layer,
            _genosc_film(2.2, oscs, thk=30.0),
            {'name': 'sub', 'material': 'Si', 'thickness': 'infinite'},
        ],
        'model_options': {'angle_offset': 0.0, 'backside_reflections': 0.0},
        'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 50,
                'weighting': {'sigma_psi': 0.05, 'sigma_delta': 0.1}},
    }
    data, _ = generate_data(truth, wl, [65.0, 75.0], noise_psi=0.0, noise_delta=0.0)

    # 先跑不含粗糙層的 Quick 基本模型（假裝粗糙層未知）
    base_cfg = _base_cfg('Si')
    q = quick_autofit(base_cfg, data, None, film_index=1, material='metal', thickness_guess=32.0, variants=False)
    base_cand = q['candidates'][0]
    # 無雜訊資料：正確模型 MSE ≈ 0，平面模型明顯欠擬合即可（wvase 引擎收斂後會用準確導數精修，
    # 平面模型的 MSE 從 2.x 降到約 1.7，仍遠大於 0；真正要測的是下面粗糙層候選把 MSE 砍半）
    assert base_cand['mse'] > EXTRA_VARIANTS_MSE, f'預期無粗糙層欠擬合 MSE > 門檻，實際 {base_cand["mse"]}'

    ex = quick_extra_variants(base_cfg, data, None, base_cand, film_index=1,
                              material='metal', thickness_guess=32.0)
    assert not ex['skipped']
    rough_cands = [c for c in ex['candidates'] if c.get('roughness')]
    assert rough_cands, f'應產出表面粗糙層候選，實際：{[c["label"] for c in ex["candidates"]]}'
    rc = rough_cands[0]
    assert rc['mse'] < 0.5 * base_cand['mse']
    assert rc['better'] is True
    assert 3.0 <= rc['roughness']['thickness'] <= 9.0


# =============================================================================
# 4. quick_extra_variants：TCO 誤選成半導體時補 Drude、多角度 AOI 偏移診斷
# =============================================================================

def test_quick_extra_adds_drude_for_misclassified_tco():
    """含強 Drude 的導電膜被誤選成「半導體」欠擬合時，背景進階測試應補上 Drude 並明顯降低 MSE"""
    wl = np.linspace(400, 1800, 50)
    oscs = [{'type': 'drude', 'amp': 12.0, 'br': 0.4},
            {'type': 'tauc_lorentz', 'amp': 50.0, 'en': 4.2, 'br': 1.5, 'Eg': 2.8}]
    truth = _base_cfg('Si')
    truth['layers'][1] = _genosc_film(1.8, oscs, thk=60.0)
    data, _ = generate_data(truth, wl, [65.0, 75.0], noise_psi=0.0, noise_delta=0.0)

    # 基準候選為無 Drude 的半導體模型（欠擬合）
    base_cand = {
        'mse': 15.0, 'aic': 500.0, 'thickness': 60.0, 'fit_thickness': True,
        'e1_offset': 1.8, 'fit_e1': True,
        'oscillators': [{'type': 'tauc_lorentz', 'amp': 50.0, 'en': 4.2, 'br': 1.5, 'Eg': 2.8}],
        'pole': None,
    }
    ex = quick_extra_variants(_base_cfg('Si'), data, None, base_cand, film_index=1,
                              material='semiconductor', thickness_guess=60.0)
    drude_cands = [c for c in ex['candidates'] if 'Drude' in c['label']]
    assert drude_cands, [c['label'] for c in ex['candidates']]
    dc = drude_cands[0]
    assert dc['mse'] < 3.0
    assert dc['better'] is True
    drd = next(o for o in dc['oscillators'] if o['type'] == 'drude')
    assert abs(drd['amp'] - 12.0) < 0.5
    assert abs(drd['br'] - 0.4) < 0.05


def test_quick_extra_angle_offset_is_diagnostic_only():
    """多角度有角度偏移時，背景診斷應檢出偏移並標記 diagnostic=True（better=False，不搶第一名）"""
    wl = np.linspace(400, 1400, 40)
    oscs = [{'type': 'drude', 'amp': 30.0, 'br': 1.0},
            {'type': 'lorentz', 'amp': 3.0, 'en': 3.0, 'br': 1.2}]
    truth = _base_cfg('Si')
    truth['layers'][1] = _genosc_film(2.0, oscs, thk=30.0)
    truth['model_options']['angle_offset'] = 0.8
    data, _ = generate_data(truth, wl, [60.0, 70.0, 75.0], noise_psi=0.0, noise_delta=0.0)

    base_cand = {
        'mse': 12.0, 'aic': 400.0, 'thickness': 30.0, 'fit_thickness': True,
        'e1_offset': 2.0, 'fit_e1': True, 'oscillators': oscs, 'pole': None,
    }
    ex = quick_extra_variants(_base_cfg('Si'), data, None, base_cand, film_index=1,
                              material='metal', thickness_guess=30.0)
    aoi_cands = [c for c in ex['candidates'] if (c.get('model_options') or {}).get('angle_offset') is not None]
    assert aoi_cands, [c['label'] for c in ex['candidates']]
    ac = aoi_cands[0]
    assert ac['diagnostic'] is True
    assert ac['better'] is False
    assert abs(ac['model_options']['angle_offset'] - 0.8) < 0.25


# =============================================================================
# 5. webapi / worker / desktop / index.html 接線檢查
# =============================================================================

def test_webapi_worker_desktop_and_html_auto_apply_wiring():
    import webapi
    webapi.load_reflection(str(WEB / 'demo_R.dat'))
    webapi.load_transmission(str(WEB / 'demo_T.dat'))
    cfg = {'model': _base_cfg('Al2O3'), 'angles': [65, 70, 75], 'wavelength_range': [300, 2000], 'use_T': True}
    out = json.loads(webapi.quick_extra(
        json.dumps(cfg),
        json.dumps({'film': 1, 'material': 'metal', 'base': {'mse': 1.0, 'aic': 1.0, 'thickness': 40.0,
                                                            'e1_offset': 2.0, 'oscillators': [], 'pole': None}}),
    ))
    assert out['skipped'] is True

    worker_src = (WEB / 'worker.js').read_text(encoding='utf-8')
    assert "cmd === 'quick_extra'" in worker_src
    desktop_src = (WEB / 'desktop.py').read_text(encoding='utf-8')
    assert "'quick_extra'" in desktop_src
    html = (WEB / 'index.html').read_text(encoding='utf-8')
    assert 'applyCandidate(0, {auto: true' in html
    assert 'runQuickAltFits(' in html
    assert 'bgAltNote' in html
    assert 'runQuickExtra(' in html
    assert 'bgExtraNote' in html
    assert (ROOT / 'docs' / 'AI_GUIDE.md').exists()
