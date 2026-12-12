"""Quick auto fit：用已知答案的模擬資料檢查只給材料類別與大約厚度能否找回模型"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from ellipsometry.core.autofit import quick_autofit, quick_spec
from ellipsometry.core.generate import generate_data

WL = np.arange(300, 1701, 10.0)
AIR = {'name': 'air', 'material': 'air', 'thickness': 'infinite'}


def _sim(film_mat, thk, sub, include_T=False, seed=1):
    truth = {'layers': [AIR, {'name': 'film', 'material': film_mat, 'thickness': thk, 'coherent': True},
                        sub], 'fit': {'target': 'both'}}
    d, T = generate_data(truth, WL, [65, 70, 75], noise_psi=0.02, noise_delta=0.05,
                         noise_T=0.001 if include_T else 0.0, include_T=include_T, seed=seed)
    start = {**truth, 'layers': [AIR, {'name': 'film', 'material': 'air', 'thickness': 10}, sub]}
    return start, d, T


def _genosc(e1, oscs, pole=None):
    return quick_spec({'e1': e1, 'oscs': oscs, 'pole': pole}, fit=False)


def test_quick_metal_on_sapphire_with_T():
    film = _genosc(2.5, [{'type': 'drude', 'amp': 40.0, 'br': 0.4},
                         {'type': 'lorentz', 'amp': 4.0, 'en': 3.2, 'br': 1.8}])
    sub = {'name': 'sub', 'material': 'Al2O3', 'thickness': 5e5, 'coherent': False}
    start, d, T = _sim(film, 18.0, sub, include_T=True)
    out = quick_autofit(start, d, T, material='metal', thickness_guess=15)
    best = out['candidates'][0]
    assert out['substrate_opaque'] is False          # 有穿透數據 → 保留背面反射
    assert best['thickness'] == pytest.approx(18.0, abs=1.0)
    assert best['mse'] < 2.0
    assert {c['label'].split('：')[1] for c in out['candidates']} >= {'e1 offset 固定為 1'}


def test_quick_insulator_on_si_opaque_substrate():
    film = _genosc(1.2, [], {'position': 9.0, 'magnitude': 0.9})
    sub = {'name': 'sub', 'material': 'Si', 'thickness': 'infinite'}
    start, d, _ = _sim(film, 120.0, sub)
    out = quick_autofit(start, d, None, material='insulator', thickness_guess=100)
    best = out['candidates'][0]
    assert out['substrate_opaque'] is True
    assert best['thickness'] == pytest.approx(120.0, abs=2.0)
    assert best['mse'] < 5.0      # 真實 pole 在 9 eV，Quick 固定在量測上限 + 3 eV，MSE 不會到 1
    assert best['light'] in ('green', 'yellow')
    assert best['min_e2'] >= 0.0


def test_quick_semiconductor_tauc_lorentz():
    film = _genosc(1.4, [{'type': 'tauc_lorentz', 'amp': 120.0, 'en': 3.8, 'br': 2.2, 'Eg': 1.7}],
                   {'position': 8.0, 'magnitude': 0.5})
    sub = {'name': 'sub', 'material': 'Si', 'thickness': 'infinite'}
    start, d, _ = _sim(film, 60.0, sub)
    out = quick_autofit(start, d, None, material='semiconductor', thickness_guess=50, egap=1.5)
    best = out['candidates'][0]
    assert best['thickness'] == pytest.approx(60.0, abs=2.0)
    assert best['mse'] < 3.0
    tl = [o for o in best['oscillators'] if o['type'] == 'tauc_lorentz'][0]
    assert tl['Eg'] == pytest.approx(1.7, abs=0.15)


def test_quick_ultrathin_library_material():
    sub = {'name': 'sub', 'material': 'Si', 'thickness': 'infinite'}
    start, d, _ = _sim('Au_JC', 5.0, sub)
    out = quick_autofit(start, d, None, material='metal', thickness_guess=6,
                        library_material='Au_JC')
    best = out['candidates'][0]
    assert best['thickness'] == pytest.approx(5.0, abs=0.3)
    assert best['n_param'] == 1


def test_quick_rejects_unknown_class():
    sub = {'name': 'sub', 'material': 'Si', 'thickness': 'infinite'}
    start, d, _ = _sim('Au_JC', 5.0, sub)
    with pytest.raises(ValueError):
        quick_autofit(start, d, None, material='plasma')


def test_webapi_quick(tmp_path):
    import json
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(root, 'webapp'))
    webapi = pytest.importorskip('webapi')
    film = _genosc(1.2, [], {'position': 9.0, 'magnitude': 0.9})
    sub = {'name': 'sub', 'material': 'Si', 'thickness': 'infinite'}
    model = {'layers': [AIR, {'name': 'film', 'material': film, 'thickness': 120.0, 'coherent': True},
                        sub], 'fit': {'target': 'both'}}
    g = json.loads(webapi.generate(json.dumps({'model': model}), json.dumps(
        {'wmin': 300, 'wmax': 1700, 'step': 10, 'angles': [65, 70, 75], 'noise_psi': 0.02,
         'noise_delta': 0.05, 'include_T': False, 'seed': 1})))
    p = tmp_path / 'r.dat'
    p.write_text(g['R_text'], encoding='utf-8')
    webapi.load_reflection(str(p))
    start = {**model, 'layers': [AIR, {'name': 'film', 'material': 'air', 'thickness': 10}, sub]}
    out = json.loads(webapi.quick(json.dumps({'model': start}), json.dumps(
        {'film': 1, 'material': 'insulator', 'thickness': '100', 'egap': '', 'library': ''})))
    best = out['candidates'][0]
    assert best['thickness'] == pytest.approx(120.0, abs=2.0)
    assert best['light'] in ('green', 'yellow', 'red')
    assert out['substrate_opaque'] is True


def test_metal_class_on_lorentz_film_drops_dead_drude():
    """選了金屬但膜沒有自由載子：Drude 振幅掉到 0 → 自動加一個去掉 Drude 的候選，不是紅燈而且排第一"""
    film = _genosc(2.0, [{'type': 'lorentz', 'amp': 3.0, 'en': 2.5, 'br': 1.5}])
    sub = {'name': 'sub', 'material': 'Al2O3', 'thickness': 5e5, 'coherent': False}
    start, d, T = _sim(film, 40.0, sub, include_T=True)
    out = quick_autofit(start, d, T, material='metal')
    labels = [c['label'] for c in out['candidates']]
    drop = [c for c in out['candidates'] if '去掉振幅為 0 的 Drude' in c['label']]
    assert drop, labels
    assert drop[0]['light'] != 'red'                       # 不再卡在邊界
    assert out['candidates'][0] is drop[0]                  # 排第一（建議）
    assert all(o['type'] != 'drude' for o in drop[0]['oscillators'])


def test_metal_thick_warning_and_starts():
    """金屬：厚度 > 100 nm 給黃燈；沒填厚度時起點只到 100 nm"""
    from ellipsometry.core.autofit import _judge, METAL_THK_LIMIT
    c = {'min_e2': 0.0, 'at_bounds': [], 'max_corr': 0.5, 'thickness': 150.0}
    light, why = _judge(c, None, None, 'metal')
    assert light == 'yellow' and any('只有光學常數可信' in w for w in why)
    assert _judge(c, None, None, 'insulator')[0] == 'green'
    assert _judge({**c, 'thickness': 40.0}, None, None, 'metal')[0] == 'green'
    # 沒填厚度的金屬：起點只到 100 nm，仍找回 18 nm
    film = _genosc(2.5, [{'type': 'drude', 'amp': 40.0, 'br': 0.4},
                         {'type': 'lorentz', 'amp': 4.0, 'en': 3.2, 'br': 1.8}])
    sub = {'name': 'sub', 'material': 'Al2O3', 'thickness': 5e5, 'coherent': False}
    start, d, T = _sim(film, 18.0, sub, include_T=True)
    out = quick_autofit(start, d, T, material='metal', thickness_guess=None, variants=False)
    assert max(th for th, _ in out['starts']) <= METAL_THK_LIMIT
    assert out['candidates'][0]['thickness'] == pytest.approx(18.0, abs=1.5)
