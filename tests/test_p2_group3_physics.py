"""審查 P2 第 1–5 項的回歸測試（物理檢查）

1. TOLO 被動性少了 Bto·Elo² ≥ Blo·Eto² 這個條件
2. 表格材料端點外推只印在 stdout → 改成 MaterialRangeWarning，並列進網頁「診斷警告」
3. 非被動材料默默取共軛 → 照舊取共軛，但發 NonPassiveWarning 並列進診斷警告
4. Sellmeier：n² < 0 改用複數根；剛好在極點回傳 NaN，不給假數值
5. 逐點 n,k 反推 k 上限 20 太緊（Al 在 2000 nm k ≈ 20.3）
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'webapp'))

from ellipsometry.core import oscillators as O  # noqa: E402
from ellipsometry.core.dispersion import (  # noqa: E402
    Constant, MaterialLibrary, MaterialRangeWarning, NonPassiveWarning, Pointwise, Sellmeier,
    create_dispersion,
)
from ellipsometry.core.fitter import check_material_warnings  # noqa: E402
from ellipsometry.core.tmm_calc import Layer, calculate, invert_nk_pointbypoint  # noqa: E402


# ---------- 1. TOLO ----------

def test_tolo_cross_condition_flagged_and_really_nonpassive():
    # Elo > Eto、Blo > Bto（舊檢查會放過），但 Bto·Elo² = 7.2e-5 < Blo·Eto² = 1e-4
    elo, blo, eto, bto = 0.12, 0.01, 0.10, 0.005
    issues = O.check_tolo_passivity(elo, blo, eto, bto)
    assert len(issues) == 1 and 'Bto·Elo²' in issues[0]
    E = np.linspace(0.005, 0.3, 400)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        eps = O.tolo_eps(E, 1.0, elo, blo, eto, bto)
    assert np.min(eps.imag) < 0          # 確實有 Im ε < 0（在低能量端）


def test_tolo_passive_set_not_flagged():
    elo, blo, eto, bto = 3.5, 0.2, 3.0, 0.2
    assert O.check_tolo_passivity(elo, blo, eto, bto) == []
    E = np.linspace(0.01, 10, 2000)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        eps = O.tolo_eps(E, 1.0, elo, blo, eto, bto)
    assert np.min(eps.imag) >= -1e-12


@pytest.mark.parametrize('elo,blo,eto,bto', [(3.0, 1.0, 2.5, 0.1), (2.0, 0.3, 2.2, 0.1), (3.0, 0.1, 2.0, 0.3)])
def test_tolo_check_agrees_with_actual_sign(elo, blo, eto, bto):
    E = np.linspace(1e-3, 20, 20000)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        neg = np.min(O.tolo_eps(E, 1.0, elo, blo, eto, bto).imag) < -1e-12
    # Elo < Eto 是 WVASE 慣例的必要條件，會被列出；其餘兩條和 Im ε 的正負完全對應
    sign_issues = [s for s in O.check_tolo_passivity(elo, blo, eto, bto) if not s.startswith('Elo')]
    assert bool(sign_issues) == neg


# ---------- 2. 表格外推 ----------

def test_pointwise_out_of_range_warns_not_prints(capsys):
    m = Pointwise([400, 500, 600], [1.5, 1.5, 1.5], [0, 0, 0], name='tbl')
    with pytest.warns(MaterialRangeWarning, match='tbl.*400–600 nm'):
        m.n_complex(np.array([300.0, 500.0, 700.0]))
    assert capsys.readouterr().out == ''
    # 每次都檢查（不再是物件的一次性旗標），網頁每次模擬都拿得到
    with pytest.warns(MaterialRangeWarning):
        m.n_complex(np.array([700.0]))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        m.n_complex(np.array([450.0, 550.0]))     # 範圍內不警告


def test_check_material_warnings_collects_range_once():
    au = MaterialLibrary.get('Au')
    wl = np.linspace(300, 2000, 30)
    layers = [Layer('air', Constant(1.0, 0.0), np.inf), Layer('au', au, 20.0),
              Layer('au2', au, 5.0), Layer('sub', Constant(3.8, 0.0), np.inf)]
    msgs = check_material_warnings(layers, wl)
    assert len(msgs) == 1 and 'Au' in msgs[0] and '1700' in msgs[0]
    assert check_material_warnings(layers, np.linspace(400, 1600, 10)) == []


# ---------- 3. 非被動 ----------

def _nonpassive_genosc():
    return create_dispersion({'model': 'gen_osc', 'params': {'e1_offset': 2.0, 'oscillators': [
        {'amp': 1.0, 'elo': 3.0, 'blo': 1.0, 'en': 2.5, 'br': 0.1}]},
        'oscillators': [{'type': 'tolo', 'amp': 1.0, 'elo': 3.0, 'blo': 1.0, 'en': 2.5, 'br': 0.1}]})


def test_nonpassive_still_conjugated_but_warns():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = _nonpassive_genosc()
        wl = np.linspace(600, 2000, 20)
        eps = m.epsilon(wl)
    assert np.min(eps.imag) < 0
    with pytest.warns(NonPassiveWarning):
        n = m.n_complex(wl)
    assert np.all(n.imag >= 0)                      # 數值行為不變（網頁與 Python 一致）
    np.testing.assert_allclose(n, np.conj(np.sqrt(eps)) * (np.sqrt(eps).imag < 0) + np.sqrt(eps) * (np.sqrt(eps).imag >= 0))


def test_passive_material_no_nonpassive_warning():
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        Constant(1.5, 0.0).n_complex(np.array([500.0, 600.0]))
        Constant(0.2, 3.0).n_complex(np.array([500.0, 600.0]))


def test_webapi_simulate_lists_material_warnings(tmp_path):
    import webapi
    webapi.load_reflection(str(ROOT / 'webapp' / 'demo_R.dat'))
    webapi.clear_transmission()
    osc = [{'type': 'tolo', 'amp': 1.0, 'elo': 3.0, 'blo': 1.0, 'en': 2.5, 'br': 0.1}]
    cfg = {'model': {'layers': [
        {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
        {'name': 'au', 'material': 'Au', 'thickness': 15.0, 'coherent': True, 'fit_thickness': False},
        {'name': 't', 'thickness': 30.0, 'coherent': True, 'fit_thickness': False,
         'material': {'model': 'gen_osc', 'oscillators': osc,
                      'params': {'e1_offset': 2.0, 'oscillators': [{k: v for k, v in o.items() if k != 'type'} for o in osc]},
                      'fit': [], 'bounds': {}}},
        {'name': 'sub', 'material': 'Si', 'thickness': 'infinite'}],
        'model_options': {'fit': [], 'bounds': {}},
        'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 1}},
        'angles': [], 'wavelength_range': [300, 2000], 'use_T': False}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = json.loads(webapi.simulate(json.dumps(cfg)))
    ws = out['warnings']
    assert any('Au' in w and '表格範圍' in w for w in ws)
    assert any('ε2 < 0' in w for w in ws)


# ---------- 4. Sellmeier ----------

def test_sellmeier_negative_nsq_gives_complex_root():
    s = Sellmeier(coefficients=[1.0, 0.5])         # C = 500 nm
    wl = np.array([400.0])
    n_sq = 1 + 1.0 * 0.16 / (0.16 - 0.25)          # −0.7778
    eps = s.epsilon(wl)
    assert eps[0].real == pytest.approx(n_sq, rel=1e-12) and abs(eps[0].imag) < 1e-12
    n = s.n_complex(wl)
    assert n[0].real == pytest.approx(0.0, abs=1e-12)
    assert n[0].imag == pytest.approx(np.sqrt(-n_sq), rel=1e-12)
    # 舊版把 n² 夾成 0（ñ = 0），Ψ/Δ 變成 NaN；現在像金屬一樣強反射、結果有限
    res = calculate([Layer('air', Constant(1.0, 0.0), np.inf), Layer('s', s, np.inf)], wl, [70.0])
    assert np.isfinite(res.psi).all() and np.isfinite(res.delta).all()


def test_sellmeier_transparent_region_unchanged():
    s = Sellmeier(coefficients=[1.4313493, 0.0726631, 0.65054713, 0.1193242, 5.3414021, 18.028251])
    wl = np.array([400.0, 800.0, 1500.0])
    u = wl / 1000
    ref = 1 + 1.4313493 * u**2 / (u**2 - 0.0726631**2) + 0.65054713 * u**2 / (u**2 - 0.1193242**2) \
        + 5.3414021 * u**2 / (u**2 - 18.028251**2)
    np.testing.assert_allclose(s.epsilon(wl).real, ref, rtol=1e-13)


def test_sellmeier_exact_pole_is_nan_not_junk():
    s = Sellmeier(coefficients=[1.2, 0.5])
    eps = s.epsilon(np.array([500.0, 499.0, 501.0]))
    assert np.isnan(eps[0])                          # 舊版回傳 n ≈ 3.5e5 的假數值
    assert np.all(np.isfinite(eps[1:]))


# ---------- 5. 逐點反推 k 上限 ----------

def test_pointbypoint_recovers_al_k_above_20():
    wl = np.array([2000.0])
    n_true, k_true = 2.1, 20.3                       # Al 在 2000 nm 附近
    sub = Layer('sub', Constant(1.45, 0.0), np.inf, coherent=False)
    air = Layer('air', Constant(1.0, 0.0), np.inf, coherent=False)
    film = Layer('al', Constant(n_true, k_true), 200.0)
    meas = calculate([air, film, sub], wl, [70.0], compute_transmission=False, compute_R=False)
    nk = invert_nk_pointbypoint(meas.psi[:, 0], meas.delta[:, 0], wl, 70.0, [air], 200.0, sub,
                                initial_nk=np.array([[2.0, 18.0]]))
    assert nk[0, 1] == pytest.approx(k_true, rel=1e-3)
    assert nk[0, 0] == pytest.approx(n_true, rel=1e-2)
