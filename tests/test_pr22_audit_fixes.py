"""PR #22 回歸測試：高優先審查項目 (#1–#5) 與低風險小項 (#11、#12、#15)"""
from __future__ import annotations

import copy
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / 'webapp'
for p in (str(ROOT), str(WEB)):
    if p not in sys.path:
        sys.path.insert(0, p)

from ellipsometry.core import advanced as adv  # noqa: E402
from ellipsometry.core import autofit as af  # noqa: E402
from ellipsometry.core import io as ef_io  # noqa: E402
from ellipsometry.core.fitter import Fitter, build_lmfit_parameters  # noqa: E402
from ellipsometry.core.generate import generate_data  # noqa: E402
from ellipsometry.core.units import HC_eVnm  # noqa: E402

AIR = {'name': 'air', 'material': 'air', 'thickness': 'infinite'}
SUB_AL2O3 = {'name': 'sub', 'material': 'Al2O3', 'thickness': 5e5, 'coherent': False}
SUB_SI = {'name': 'sub', 'material': 'Si', 'thickness': 'infinite'}
WL = np.arange(300.0, 2001.0, 10.0)


def _nbtin_like_film():
    return af.quick_spec({
        'e1': 2.0,
        'oscs': [
            {'type': 'drude', 'amp': 30.0, 'br': 1.5},
            {'type': 'lorentz', 'amp': 5.0, 'en': 3.5, 'br': 1.5},
        ],
        'pole': None,
    }, fit=False)


# ---- #1 & #2: Quick 排序、局部極小逃離、高殘差不亮綠燈 ----

def test_quick_judge_high_corr_and_high_mse_are_yellow_not_green_or_red():
    base = {'min_e2': 0.0, 'at_bounds': [], 'max_corr': 0.999, 'thickness': 5.0, 'mse': 1.4}
    light, reasons = af._judge(base, None, None, 'metal')
    assert light == 'yellow'
    assert any('相關' in r for r in reasons)

    bad_mse = {'min_e2': 0.0, 'at_bounds': [], 'max_corr': 0.5, 'thickness': 13.0, 'mse': 11.5}
    light2, reasons2 = af._judge(bad_mse, None, None, 'metal')
    assert light2 == 'yellow'
    assert any('殘差' in r for r in reasons2)


def test_quick_ultrathin_metal_with_T_ranks_true_thickness_first():
    """#1：藍寶石上 5 nm 金屬膜 + T、不填厚度時，正確的 ~5 nm 解不可因高相關被排到 MSE 極差的候選後面"""
    truth = {'layers': [AIR, {'name': 'film', 'material': _nbtin_like_film(),
                              'thickness': 5.0, 'coherent': True}, SUB_AL2O3],
             'fit': {'target': 'both'}}
    d, T = generate_data(truth, WL, [65, 70, 75], noise_psi=0.02, noise_delta=0.05,
                         noise_T=0.001, include_T=True, seed=1)
    start = {**truth, 'layers': [AIR, {'name': 'film', 'material': 'air', 'thickness': 10}, SUB_AL2O3]}
    out = af.quick_autofit(start, d, T, material='metal', thickness_guess=None)
    best = out['candidates'][0]
    assert best['thickness'] == pytest.approx(5.0, abs=0.4)
    assert best['mse'] < 2.0


@pytest.mark.parametrize('guess', [None, 20.0, 30.0])
def test_quick_metal_on_si_without_T_recovers_20nm(guess):
    """#2：矽上 20 nm 金屬膜無 T，不論是否填猜測厚度都能脫離局部極小回到 ~20 nm"""
    truth = {'layers': [AIR, {'name': 'film', 'material': _nbtin_like_film(),
                              'thickness': 20.0, 'coherent': True}, SUB_SI],
             'fit': {'target': 'both'}}
    d, _ = generate_data(truth, WL, [65, 70, 75], noise_psi=0.02, noise_delta=0.05,
                         include_T=False, seed=1)
    start = {**truth, 'layers': [AIR, {'name': 'film', 'material': 'air', 'thickness': 10}, SUB_SI]}
    out = af.quick_autofit(start, d, None, material='metal', thickness_guess=guess)
    best = out['candidates'][0]
    assert best['thickness'] == pytest.approx(20.0, abs=1.0)
    assert best['mse'] < 2.0


# ---- #3: 含 Drude 金屬膜自動厚度上限 <= 150 nm ----

def test_auto_thickness_caps_drude_metal_scan_and_recovers_20nm():
    """#3：一般 Fit 厚度留空時，含 Drude 的金屬膜掃描上限收斂至 150 nm，不再掃到 680 nm"""
    import webapi

    assert webapi._layer_has_drude({'material': {'model': 'gen_osc', 'oscillators': [{'type': 'drude'}]}})
    assert webapi._layer_has_drude({'material': {'model': 'drude'}})
    assert not webapi._layer_has_drude({'material': {'model': 'cauchy'}})
    assert not webapi._layer_has_drude({'material': {'model': 'gen_osc', 'oscillators': [{'type': 'lorentz'}]}})

    truth = {'layers': [AIR, {'name': 'film', 'material': _nbtin_like_film(),
                              'thickness': 20.0, 'coherent': True}, SUB_SI],
             'fit': {'target': 'both'}}
    d, _ = generate_data(truth, WL, [65, 70, 75], noise_psi=0.02, noise_delta=0.05,
                         include_T=False, seed=1)

    start_rep = {
        'e1': 2.0,
        'oscs': [
            {'type': 'drude', 'amp': 35.0, 'br': 1.0},
            {'type': 'lorentz', 'amp': 4.0, 'en': 3.0, 'br': 2.0},
        ],
        'pole': None,
    }
    cfg = {
        'model': {
            'layers': [
                AIR,
                {'name': 'film', 'thickness': 0.0, 'coherent': True, 'fit_thickness': True,
                 'thickness_bounds': [0.5, 5000.0], 'material': af.quick_spec(start_rep, fit=True)},
                SUB_SI,
            ],
            'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 35},
        },
        'use_T': False,
    }
    auto = webapi._auto_thickness(copy.deepcopy(cfg), d, None)
    assert len(auto) == 1
    assert auto[0][1] <= webapi.METAL_AUTO_THK_MAX
    assert auto[0][1] == pytest.approx(20.0, abs=1.5)


def test_auto_thickness_demo_after_oscillator_drag_still_recovers_40nm():
    """S4.7 回歸：範例模型拖曳振盪器後厚度設 0（自動）仍須回到 40 ± 2 nm"""
    import webapi
    from test_fit_regression import DATA, demo_job

    webapi.load_reflection(str(Path(DATA) / 'demo_R.dat'))
    webapi.load_transmission(str(Path(DATA) / 'demo_T.dat'))
    cfg = copy.deepcopy(demo_job('wvase', thk=0))
    # 模擬 S4.4 拖曳第一個 Lorentz 遠離原值
    cfg['model']['layers'][1]['material']['oscillators'][1]['en'] = 3.2
    cfg['model']['layers'][1]['material']['oscillators'][1]['amp'] = 8.0
    cfg['model']['layers'][1]['material']['params']['oscillators'][1]['en'] = 3.2
    cfg['model']['layers'][1]['material']['params']['oscillators'][1]['amp'] = 8.0
    d, T = webapi._prepare(cfg)
    auto = webapi._auto_thickness(copy.deepcopy(cfg), d, T)
    assert auto[0][1] == pytest.approx(40.0, abs=2.0)
    r = json.loads(webapi.fit(json.dumps(cfg)))
    assert r['params']['L1__thickness'] == pytest.approx(40.0, abs=2.0)
    assert r['mse'] < 2.0


# ---- #4: 穿透率單位判斷（WVASE pT 固定分數 + 簡易 %T 標頭與手動切換） ----

def test_transmission_unit_wvase_pt_fraction_and_simple_percent(tmp_path):
    """#4：WVASE pT 依手冊 Vol4 p.13 固定為 0–1 分數；簡易低穿透 %T 檔依標頭或手動切換除以 100"""
    import webapi

    # 1) WVASE 真實 pT 檔（厚金屬 T = 0.0043 = 0.43%）：auto 必須保持分數，不可除以 100
    pt_file = tmp_path / 'wvase_t.dat'
    pt_file.write_text(
        't\nRTmethod[PolRT=0.00]\nOriginal[t.dat]\nnm\n'
        'pT\t300\t0\t0.0043\t0.0050\n'
        'pT\t600\t0\t0.0031\t0.0050\n',
        encoding='utf-8',
    )
    t_wv = ef_io.read_transmission(pt_file)
    assert t_wv.unit == 'fraction'
    np.testing.assert_allclose(t_wv.T, [0.0043, 0.0031])
    np.testing.assert_allclose(t_wv.sigma_T, [0.0050, 0.0050])

    # 2) 簡易兩欄檔有 %T 標頭、數值全部 < 1.5（厚金屬 0.8% / 0.4%）：auto 應除以 100
    pct_hdr = tmp_path / 'low_pct_header.txt'
    pct_hdr.write_text('nm\tT(%)\n300\t0.80\n600\t0.40\n', encoding='utf-8')
    t_ph = ef_io.read_transmission(pct_hdr)
    assert t_ph.unit == 'percent'
    np.testing.assert_allclose(t_ph.T, [0.008, 0.004])

    # 3) 行首 % 註解（非單位！）不可誤判成百分比
    cmt_file = tmp_path / 'comment_only.txt'
    cmt_file.write_text('% nm  T\n300  0.50\n600  0.30\n', encoding='utf-8')
    t_cm = ef_io.read_transmission(cmt_file)
    assert t_cm.unit == 'fraction'
    np.testing.assert_allclose(t_cm.T, [0.50, 0.30])

    # 4) 無標頭的低穿透 % 檔，可透過 unit='percent' 手動切換（含 webapi.load_transmission）
    plain_low = tmp_path / 'plain_low.txt'
    plain_low.write_text('300 0.80\n600 0.40\n', encoding='utf-8')
    t_auto = ef_io.read_transmission(plain_low, unit='auto')
    assert t_auto.unit == 'fraction' and t_auto.T[0] == pytest.approx(0.80)
    t_force = ef_io.read_transmission(plain_low, unit='percent')
    assert t_force.unit == 'percent' and t_force.T[0] == pytest.approx(0.008)
    out = json.loads(webapi.load_transmission(str(plain_low), 'percent'))
    assert out['unit'] == 'percent' and out['T'][0] == pytest.approx(0.008)


def test_read_transmission_without_pandas_pyodide_path(tmp_path, monkeypatch):
    """模擬 Pyodide（無 pandas，走 _NumpyTable）讀取 demo_T.dat 與簡易 %T 檔不會 TypeError"""
    monkeypatch.setattr(ef_io, 'pd', None)
    t_demo = ef_io.read_transmission(WEB / 'demo_T.dat')
    assert t_demo.unit == 'fraction' and len(t_demo.wavelength) > 50
    pct_hdr = tmp_path / 'low_pct.txt'
    pct_hdr.write_text('nm\tT(%)\n300\t0.80\n600\t0.40\n', encoding='utf-8')
    t_pct = ef_io.read_transmission(pct_hdr)
    assert t_pct.unit == 'percent'
    np.testing.assert_allclose(t_pct.T, [0.008, 0.004])


def test_hidden_attribute_beats_row_flex_so_t_unit_box_stays_hidden():
    """S1.4 回歸：#tUnitBox 同時有 class="row"（display:flex）與 hidden；
    必須有全域 [hidden]{display:none!important}，否則沒載入 T 時也佔一行，把「開始 Auto fit」推出第一屏"""
    html = (WEB / 'index.html').read_text(encoding='utf-8')
    css = re.sub(r'\s+', '', html.split('</style>', 1)[0])
    assert '[hidden]{display:none!important}' in css
    tag = re.search(r'<div[^>]*id="tUnitBox"[^>]*>', html).group(0)
    assert re.search(r'\shidden[\s>]', tag) and 'class="row"' in tag


# ---- #5: 上傳檔名含非 ASCII（Ψ/Δ、中文）不互相覆蓋 ----

def test_worker_js_and_desktop_upload_prevent_non_ascii_collision():
    """#5：worker.js 使用獨立序號目錄防止 NbTiN_Ψ.txt 與 NbTiN_Δ.txt 互蓋"""
    worker_src = (WEB / 'worker.js').read_text(encoding='utf-8')
    assert 'uploadSeq' in worker_src
    assert re.search(r"/upload/u['\"]\s*\+\s*\(\+\+uploadSeq\)", worker_src)

    desktop_src = (WEB / 'desktop.py').read_text(encoding='utf-8')
    assert 'upload_seq' in desktop_src


# ---- #11, #12, #15: CLI 預設值、lmfit 統一 wvase_statistics、HC 與 PeakPropertyWarning ----

def test_cli_defaults_nonnegative_thickness_and_sigma_T():
    """#11：未設 thickness_bounds 時下限為 0（非 -inf）；未設 sigma_T 時預設 0.005（非 1.0）"""
    cfg = {
        'layers': [
            AIR,
            {'name': 'film', 'material': 'SiO2', 'thickness': 80.0, 'fit_thickness': True},
            SUB_SI,
        ],
        'fit': {'target': 'both'},
    }
    params, _ = build_lmfit_parameters(cfg)
    assert params['L1__thickness'].min == 0.0

    d, _ = generate_data(cfg, np.linspace(400.0, 900.0, 11), [70.0], include_T=False, seed=0)
    f = Fitter(cfg, d, None)
    assert f.sigma_T == pytest.approx(0.005)


def test_lmfit_and_wvase_share_wvase_statistics_stderr():
    """#12：lmfit 與 wvase 兩個引擎的 params_stderr 都來自 wvase_statistics（與 params_fom90 / 1.65 一致）"""
    cfg_base = {
        'layers': [
            AIR,
            {'name': 'film', 'material': 'SiO2', 'thickness': 110.0, 'fit_thickness': True,
             'thickness_bounds': [10.0, 500.0]},
            SUB_SI,
        ],
        'fit': {'target': 'both', 'engine': 'lmfit', 'max_iter': 30},
    }
    truth = copy.deepcopy(cfg_base)
    truth['layers'][1]['thickness'] = 120.0
    d, _ = generate_data(truth, np.linspace(400.0, 1000.0, 21), [65.0, 75.0],
                         noise_psi=0.02, noise_delta=0.05, include_T=False, seed=3)

    r_lm = Fitter(copy.deepcopy(cfg_base), d, None).fit(verbose=False)
    cfg_wv = copy.deepcopy(cfg_base)
    cfg_wv['fit']['engine'] = 'wvase'
    r_wv = Fitter(cfg_wv, d, None).fit(verbose=False)

    assert r_lm.params_stderr['L1__thickness'] == pytest.approx(
        r_lm.params_fom90['L1__thickness'] / 1.65, rel=1e-6)
    assert r_lm.params_stderr['L1__thickness'] == pytest.approx(
        r_wv.params_stderr['L1__thickness'], rel=1e-3)


def test_hc_constant_unified_and_no_peak_width_warning():
    """#15：HC 常數統一為 units.HC_eVnm；邊界殘差峰不發 PeakPropertyWarning"""
    assert af.HC == HC_eVnm
    assert adv.HC == HC_eVnm
    assert ef_io._HC_UNIT == HC_eVnm

    E = np.linspace(0.6, 4.1, 50)
    # 單調遞增的 ε2 殘差（最大值落在右邊界），過去會觸發 scipy PeakPropertyWarning
    eps_pbp = 1.0 + 1j * np.linspace(0.1, 5.0, 50)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        osc, top, where = af._residual_lorentz(E, eps_pbp, 1.0, [{'type': 'drude', 'amp': 1.0, 'br': 1.0}])
    assert not caught, [str(w.message) for w in caught]
    assert osc['type'] == 'lorentz' and top > 0 and where
