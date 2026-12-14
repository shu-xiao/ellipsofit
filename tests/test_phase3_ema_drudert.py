"""Phase 3 回歸測試：Bruggeman / Maxwell-Garnett / Linear EMA、耦合表面粗糙層、drude_rt、sticky S1.4"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ellipsometry.core.dispersion import (
    EMA, Cauchy, Constant, GenOsc, GenOscOscillator,
    create_dispersion, ema_epsilon, resolve_material_spec,
)
from ellipsometry.core.fitter import Fitter, build_layers_from_params
from ellipsometry.core.generate import generate_data
from ellipsometry.core.io import write_e1e2
from ellipsometry.core.param_display import param_rows

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / 'webapp'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(WEB))


# =============================================================================
# 1. EMA 物理公式與邊界性質
# =============================================================================

@pytest.mark.parametrize('f', [0.0, 0.15, 0.5, 0.85, 1.0])
@pytest.mark.parametrize('q', [0.1, 1.0 / 3.0, 0.7])
def test_bruggeman_self_consistency_and_symmetry(f, q):
    """Bruggeman 解滿足自洽方程式、交換對稱性與 Im(ε) ≥ 0 物理分枝"""
    # 涵蓋金屬（Re < 0, Im > 0）、強吸收半導體、弱吸收介電與純實數介電
    ea = np.array([-25.0 + 4.0j, -2.0 + 8.0j, 12.0 + 15.0j, 2.25 + 0.0j, -10.0 + 0.0j])
    eb = np.array([1.0 + 0.0j, 1.0 + 0.0j, 2.1 + 0.05j, 1.0 + 0.0j, 1.0 + 0.0j])
    eps = ema_epsilon(ea, eb, fraction=f, ema_type='bruggeman', depolarization=q)

    # 物理分枝：被動介質 Im(ε) ≥ 0
    assert np.all(eps.imag >= -1e-13), f'出現非物理負虛部: {eps}'

    # 自洽方程式殘差
    res = ((1.0 - f) * (ea - eps) / (eps + q * (ea - eps))
           + f * (eb - eps) / (eps + q * (eb - eps)))
    assert np.max(np.abs(res)) < 1e-11

    # 對稱性：交換 A/B 並以 1-f 取代 f 結果相同
    eps_swap = ema_epsilon(eb, ea, fraction=1.0 - f, ema_type='bruggeman', depolarization=q)
    assert np.allclose(eps, eps_swap, rtol=1e-12, atol=1e-12)


def test_bruggeman_lossless_dielectric_stays_purely_real():
    """純透明介電（k=0）與空氣混合時，Bruggeman 不應產生多餘虛部且介於兩者之間"""
    ea = np.array([2.25, 4.0, 12.0], dtype=complex)
    eb = np.ones_like(ea)
    eps = ema_epsilon(ea, eb, fraction=0.5, ema_type='bruggeman', depolarization=1.0 / 3.0)
    assert np.all(eps.imag == 0.0)
    assert np.all((eps.real > 1.0) & (eps.real < ea.real))


def test_bruggeman_lossless_negative_eps_branch():
    """無損負 ε（90% εa=-10 + 10% void）應選接近 -8.24 的物理根而非 -0.61"""
    ea = np.array([-10.0 + 0.0j])
    eb = np.array([1.0 + 0.0j])
    eps = ema_epsilon(ea, eb, fraction=0.1, ema_type='bruggeman', depolarization=1.0 / 3.0)
    assert eps[0].imag == 0.0
    assert abs(eps[0].real - (-8.24)) < 0.05


@pytest.mark.parametrize('f', [0.0, 0.2, 0.5, 1.0])
@pytest.mark.parametrize('q', [0.0, 1.0 / 3.0, 0.6, 1.0])
def test_maxwell_garnett_and_wiener_bounds(f, q):
    """Maxwell-Garnett 滿足解析式，q=0/1 時與 Bruggeman 皆退化為 Wiener 平行／串聯極限"""
    ea = np.array([-15.0 + 3.0j, 4.0 + 0.5j, 2.25 + 0.0j])
    eb = np.array([1.0 + 0.0j, 1.0 + 0.0j, 1.0 + 0.0j])
    mg = ema_epsilon(ea, eb, fraction=f, ema_type='maxwell_garnett', depolarization=q)
    if 0 < f < 1:
        lhs = (mg - ea) / (ea + q * (mg - ea))
        rhs = f * (eb - ea) / (ea + q * (eb - ea))
        assert np.allclose(lhs, rhs, rtol=1e-12, atol=1e-12)
    if q == 0.0:
        lin = ema_epsilon(ea, eb, fraction=f, ema_type='linear')
        brg = ema_epsilon(ea, eb, fraction=f, ema_type='bruggeman', depolarization=0.0)
        assert np.allclose(mg, lin, rtol=1e-12)
        assert np.allclose(brg, lin, rtol=1e-12)
    if q == 1.0:
        series = 1.0 / ((1.0 - f) / ea + f / eb)
        brg = ema_epsilon(ea, eb, fraction=f, ema_type='bruggeman', depolarization=1.0)
        assert np.allclose(mg, series, rtol=1e-12)
        assert np.allclose(brg, series, rtol=1e-12)


# =============================================================================
# 2. 耦合 EMA（srough: 50% below + 50% air）與 Fitter 連動
# =============================================================================

def _metal_with_roughness_cfg(rough_thk=3.0, film_thk=30.0, fit_frac=False, frac=0.5,
                              e1=2.0, amp=30.0, br=1.5):
    oscs = [{'type': 'drude', 'amp': amp, 'br': br},
            {'type': 'lorentz', 'amp': 3.0, 'en': 3.0, 'br': 1.2}]
    film_mat = {
        'model': 'gen_osc',
        'layer': {'e1_offset': e1, 'egap': 0.0, 'poles': {}},
        'oscillators': oscs,
        'params': {'e1_offset': e1, 'poles': {},
                   'oscillators': [{k: v for k, v in o.items() if k != 'type'} for o in oscs]},
        'fit': ['e1_offset', 'oscillators[0].amp', 'oscillators[0].br'],
        'bounds': {'e1_offset': [0.5, 10.0], 'oscillators[0].amp': [1.0, 200.0], 'oscillators[0].br': [0.05, 10.0]},
    }
    rough_mat = {
        'model': 'ema',
        'ema_type': 'bruggeman',
        'material_a': 'below',
        'material_b': 'air',
        'params': {'fraction': frac, 'depolarization': 1.0 / 3.0},
        'fit': ['fraction'] if fit_frac else [],
        'bounds': {'fraction': [0.05, 0.95], 'depolarization': [0.0, 1.0]},
    }
    return {
        'layers': [
            {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
            {'name': '表面粗糙層', 'material': rough_mat, 'thickness': rough_thk,
             'coherent': True, 'fit_thickness': True, 'thickness_bounds': [0.0, 50.0]},
            {'name': '金屬膜', 'material': film_mat, 'thickness': film_thk,
             'coherent': True, 'fit_thickness': True, 'thickness_bounds': [1.0, 200.0]},
            {'name': '基板', 'material': 'Si', 'thickness': 'infinite'},
        ],
        'model_options': {'angle_offset': 0.0, 'backside_reflections': 0.0},
        'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 60,
                'weighting': {'sigma_psi': 0.05, 'sigma_delta': 0.1}},
    }


def test_coupled_ema_tracks_underlying_genosc_inplace_and_recovers_roughness():
    """耦合粗糙層隨底層 GenOsc 就地更新即時連動，並能從合成資料準確擬合回粗糙層厚度與底層參數"""
    wl = np.linspace(350, 1600, 55)
    truth_cfg = _metal_with_roughness_cfg(rough_thk=4.0, film_thk=28.0, e1=2.2, amp=35.0, br=1.2)
    data, _ = generate_data(truth_cfg, wl, [65.0, 75.0], noise_psi=0.0, noise_delta=0.0)

    # 從偏移的初始值出發
    init_cfg = _metal_with_roughness_cfg(rough_thk=1.5, film_thk=22.0, e1=1.5, amp=25.0, br=0.8)
    f = Fitter(init_cfg, data)

    # 驗證熱迴圈就地更新（_LayerUpdater）與全新 build_layers_from_params 逐點一致
    p = f.params.copy()
    p['L2__e1_offset'].value = 3.1
    p['L2__oscillators_0__amp'].value = 45.0
    p['L1__thickness'].value = 5.5
    layers_inplace = f._layer_updater.update(p)
    layers_fresh = build_layers_from_params(init_cfg, p, f.mapping, f._static_materials)
    assert isinstance(layers_inplace[1].material, EMA)
    assert layers_inplace[1].material.material_a is layers_inplace[2].material
    assert np.allclose(layers_inplace[1].material.n_complex(wl),
                       layers_fresh[1].material.n_complex(wl), rtol=1e-14, atol=1e-14)

    # 執行完整擬合，驗證粗糙層厚度、主膜厚度與 Drude 參數皆收斂至真值
    r = f.fit(verbose=False)
    assert r.mse < 0.05, f'MSE 過高: {r.mse}'
    assert abs(r.params['L1__thickness'] - 4.0) < 0.05
    assert abs(r.params['L2__thickness'] - 28.0) < 0.1
    assert abs(r.params['L2__e1_offset'] - 2.2) < 0.05
    assert abs(r.params['L2__oscillators_0__amp'] - 35.0) < 0.2


def test_coupled_ema_fit_fraction_and_export_e1e2(tmp_path):
    """擬合 EMA 體積分率 f、以及展開耦合 EMA 匯出 e1e2 .txt"""
    wl = np.linspace(400, 1200, 41)
    truth_cfg = _metal_with_roughness_cfg(rough_thk=6.0, film_thk=30.0, fit_frac=True, frac=0.35)
    # 固定底層光學常數與厚度，只擬合粗糙層厚度與分率（測試 EMA 就地屬性綁定）
    truth_cfg['layers'][2]['fit_thickness'] = False
    truth_cfg['layers'][2]['material']['fit'] = []
    data, _ = generate_data(truth_cfg, wl, [65.0, 75.0], noise_psi=0.0, noise_delta=0.0)

    init_cfg = _metal_with_roughness_cfg(rough_thk=3.0, film_thk=30.0, fit_frac=True, frac=0.6)
    init_cfg['layers'][2]['fit_thickness'] = False
    init_cfg['layers'][2]['material']['fit'] = []
    f = Fitter(init_cfg, data)
    r = f.fit(verbose=False)
    assert r.mse < 0.05
    assert abs(r.params['L1__thickness'] - 6.0) < 0.05
    assert abs(r.params['L1__fraction'] - 0.35) < 0.01

    # resolve_material_spec + write_e1e2 匯出耦合粗糙層
    resolved = resolve_material_spec(truth_cfg['layers'], 1)
    out_file = tmp_path / 'rough_e1e2.txt'
    write_e1e2(out_file, resolved, wmin=400.0, wmax=1200.0, step=20.0)
    lines = out_file.read_text(encoding='utf-8').splitlines()
    assert len(lines) == 41
    cols = [float(x) for x in lines[0].split('\t')]
    assert len(cols) == 3 and cols[0] == pytest.approx(400.0) and cols[2] > 0


def test_coupled_ema_cycle_and_oob_raise():
    """EMA 循環耦合與越界參照必須報錯"""
    cyc = [
        {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
        {'name': 'a', 'material': {'model': 'ema', 'material_a': 'below', 'material_b': 'air'}, 'thickness': 2.0},
        {'name': 'b', 'material': {'model': 'ema', 'material_a': 'above', 'material_b': 'air'}, 'thickness': 2.0},
        {'name': 'sub', 'material': 'Si', 'thickness': 'infinite'},
    ]
    with pytest.raises(ValueError, match='循環'):
        resolve_material_spec(cyc, 1)

    oob = [
        {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
        {'name': 'sub', 'material': {'model': 'ema', 'material_a': 'below', 'material_b': 'air'}, 'thickness': 'infinite'},
    ]
    with pytest.raises(ValueError, match='超出'):
        resolve_material_spec(oob, 1)


# =============================================================================
# 3. Python ↔ JS 核心一致（EMA、drude_rt、param_display）
# =============================================================================

@pytest.mark.skipif(shutil.which('node') is None, reason='需要 node')
def test_js_python_parity_ema_and_drude_rt(tmp_path):
    """core.js 與 Python 在 Bruggeman / MG / Linear EMA、耦合粗糙層模擬、drude_rt 與參數顯示逐點一致"""
    import webapi

    # 1) 準備測試模型：金屬膜（含 drude_rt）+ 上方耦合 Bruggeman 表面粗糙層
    wl = np.linspace(350, 1800, 45)
    E = list(np.round(np.linspace(0.7, 5.0, 44), 6))
    film_spec = {
        'model': 'gen_osc',
        'layer': {'e1_offset': 2.1, 'egap': 0.0, 'poles': {}},
        'oscillators': [
            {'type': 'drude_rt', 'rho': 1.2e-4, 'tau': 2.5},
            {'type': 'lorentz', 'amp': 3.5, 'en': 3.2, 'br': 1.4},
        ],
        'params': {'e1_offset': 2.1, 'poles': {},
                   'oscillators': [{'rho': 1.2e-4, 'tau': 2.5}, {'amp': 3.5, 'en': 3.2, 'br': 1.4}]},
        'fit': ['oscillators[0].rho', 'oscillators[0].tau'],
        'bounds': {},
    }
    rough_spec = {
        'model': 'ema', 'ema_type': 'bruggeman',
        'material_a': 'below', 'material_b': 'air',
        'params': {'fraction': 0.5, 'depolarization': 1.0 / 3.0},
        'fit': ['fraction', 'depolarization'], 'bounds': {},
    }
    layers_cfg = [
        {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
        {'name': '表面粗糙層', 'material': rough_spec, 'thickness': 3.5, 'coherent': True, 'fit_thickness': True},
        {'name': 'NbTiN', 'material': film_spec, 'thickness': 25.0, 'coherent': True, 'fit_thickness': True},
        {'name': '基板', 'material': 'Al2O3', 'thickness': 0.5e6, 'coherent': False, 'fit_thickness': False},
    ]
    job = {
        'model': {
            'layers': layers_cfg,
            'model_options': {'angle_offset': 0.0, 'backside_reflections': 0.0, 'thickness_nonuniformity': 0.0,
                              'fit': [], 'bounds': {}},
            'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 5,
                    'weighting': {'sigma_psi': 0.05, 'sigma_delta': 0.1, 'sigma_T': 0.005}},
        },
        'angles': [65.0, 70.0, 75.0],
        'wavelength_range': [300, 2000],
        'use_T': True,
    }

    # Python simulate
    webapi.load_reflection(str(WEB / 'demo_R.dat'))
    webapi.load_transmission(str(WEB / 'demo_T.dat'))
    py_sim = json.loads(webapi.simulate(json.dumps(job)))

    # 3 種 EMA 類型各自算 materialEps
    ema_specs = [
        {'model': 'ema', 'ema_type': et, 'material_a': film_spec, 'material_b': 'air',
         'params': {'fraction': 0.4, 'depolarization': q}}
        for et, q in [('bruggeman', 1.0 / 3.0), ('bruggeman', 0.2), ('maxwell_garnett', 1.0 / 3.0), ('linear', 1.0 / 3.0)]
    ]
    py_eps = [json.loads(webapi.material_eps(json.dumps(s), json.dumps(E))) for s in [film_spec] + ema_specs]

    # param_display（含 EMA fraction / depolarization 與 drude_rt）
    res_mock = {
        'params': {'L1__thickness': 3.5, 'L1__fraction': 0.42, 'L1__depolarization': 0.33,
                   'L2__oscillators_0__rho': 1.2e-4, 'L2__oscillators_0__tau': 2.5},
        'vary': ['L1__thickness', 'L1__fraction', 'L1__depolarization',
                 'L2__oscillators_0__rho', 'L2__oscillators_0__tau'],
        'correlation': np.eye(5).tolist(),
        'corr_names': ['L1__thickness', 'L1__fraction', 'L1__depolarization',
                       'L2__oscillators_0__rho', 'L2__oscillators_0__tau'],
    }
    errs_mock = {'fom90': {k: 0.01 * abs(v) for k, v in res_mock['params'].items()}}
    py_pd = {
        m: param_rows(layers_cfg, res_mock['params'], res_mock['vary'],
                      errors=errs_mock, correlation=res_mock['correlation'],
                      corr_names=res_mock['corr_names'], mode=m)
        for m in ('wvase', 'report')
    }

    # 準備材料庫給 JS
    from ellipsometry.core.dispersion import MaterialLibrary
    lib = {}
    for nm in ('Al2O3', 'Si'):
        m = MaterialLibrary.get(nm)
        lib[nm] = {'wl': m.wl.tolist(), 'n': m.n.tolist(), 'k': m.k.tolist()}

    inp = {
        'lib': lib,
        'R': (WEB / 'demo_R.dat').read_text(encoding='utf-8'),
        'T': (WEB / 'demo_T.dat').read_text(encoding='utf-8'),
        'job': job,
        'E': E,
        'eps_specs': [film_spec] + ema_specs,
        'pd': {'layers': layers_cfg, 'res': res_mock, 'errs': errs_mock},
    }
    p_in, p_out = tmp_path / 'in.json', tmp_path / 'out.json'
    p_in.write_text(json.dumps(inp), encoding='utf-8')
    runner = tmp_path / 'run.js'
    runner.write_text(r"""
const fs = require('fs');
global.self = global;
eval(fs.readFileSync(process.argv[2], 'utf8'));
const inp = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
EFCore.loadLibrary(inp.lib);
const R = EFCore.parseReflection(inp.R), T = EFCore.parseTransmission(inp.T);
const sim = EFCore.simulate(inp.job, R, T);
const eps = inp.eps_specs.map(s => EFCore.materialEps(s, inp.E));
const resolved = EFCore.resolveMaterialSpec(inp.job.model.layers, 1);
const resolvedEps = EFCore.materialEps(resolved, inp.E);
const pd = {
  wvase: EFCore.paramRows(inp.pd.layers, inp.pd.res, 'wvase', inp.pd.errs),
  report: EFCore.paramRows(inp.pd.layers, inp.pd.res, 'report', inp.pd.errs),
};
fs.writeFileSync(process.argv[4], JSON.stringify({sim, eps, resolvedEps, pd}));
""", encoding='utf-8')
    subprocess.run(['node', str(runner), str(WEB / 'core.js'), str(p_in), str(p_out)], check=True)
    js = json.loads(p_out.read_text(encoding='utf-8'))

    # 比對 simulate（含耦合粗糙層 + drude_rt + R + T）
    assert np.allclose(js['sim']['psi_fit'], py_sim['psi_fit'], rtol=1e-11, atol=1e-11)
    assert np.allclose(js['sim']['delta_fit'], py_sim['delta_fit'], rtol=1e-11, atol=1e-10)
    assert np.allclose(js['sim']['T_fit'], py_sim['T_fit'], rtol=1e-11, atol=1e-11)
    assert abs(js['sim']['mse'] - py_sim['mse']) < 1e-10

    # 比對 drude_rt 與各 EMA 類型 materialEps
    for j_e, p_e in zip(js['eps'], py_eps):
        assert np.allclose(j_e['e1'], p_e['e1'], rtol=1e-12, atol=1e-12)
        assert np.allclose(j_e['e2'], p_e['e2'], rtol=1e-12, atol=1e-12)

    # 比對耦合粗糙層展開後的 ε（對應 e1e2 匯出路徑）
    py_res_eps = json.loads(webapi.material_eps(json.dumps(resolve_material_spec(layers_cfg, 1)), json.dumps(E)))
    assert np.allclose(js['resolvedEps']['e1'], py_res_eps['e1'], rtol=1e-12, atol=1e-12)
    assert np.allclose(js['resolvedEps']['e2'], py_res_eps['e2'], rtol=1e-12, atol=1e-12)

    # 比對 param_display（WVASE / Report）
    for mode in ('wvase', 'report'):
        assert len(js['pd'][mode]) == len(py_pd[mode])
        for jr, pr in zip(js['pd'][mode], py_pd[mode]):
            assert jr['label'] == pr['label']
            assert jr['unit'] == pr['unit']
            assert jr['value'] == pytest.approx(pr['value'], rel=1e-10, abs=1e-12)
            assert jr['err']['fom90'] == pytest.approx(pr['err']['fom90'], rel=1e-7, abs=1e-12)


# =============================================================================
# 4. 前端 UI 結構檢查（S1.4 sticky、表面粗糙層捷徑、drude_rt）
# =============================================================================

def test_index_html_phase3_controls_and_sticky_css():
    html = (WEB / 'index.html').read_text(encoding='utf-8')
    # S1.4 根治：主操作列採 position: sticky
    assert re.search(r'body\.m-auto\s+#autoCta.*position\s*:\s*sticky', html)
    assert re.search(r'body\.m-man\s+#manAct.*position\s*:\s*sticky', html)
    # 表面粗糙層一鍵捷徑與 EMA 模型選項
    assert 'id="addRough"' in html
    assert 'value="ema"' in html
    assert 'EFCore.resolveMaterialSpec' in html
    # drude_rt 振盪器支援
    assert "drude_rt:['rho','tau']" in html
