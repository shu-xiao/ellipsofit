"""WVASE 慣例（Pole A、Drude style）與參數顯示切換（WVASE／報告）

- Pole 強度 = WVASE 的 A（eV²），ε1 = A/(En² − E²)；舊慣例 magnitude（= A/En²）仍可讀
- 舊存檔（沒有版本）載入時 UV pole 強度乘 En²（webapp/index.html migrateModel）
- Drude style Drd.0/.1/.5/.6（WVASE Vol.2 8-20）：計算、.mat 匯入
- 參數表換算：Python param_display 與 webapp/core.js paramRows 一致，誤差依相關矩陣傳遞
"""
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ellipsometry.core.dispersion import (GenOscOscillator, Pole, _genosc_term, create_dispersion,  # noqa: E402
                                          drude_rho_tau_to_omegap_gamma, pole_spec_merge)
from ellipsometry.core.param_display import param_rows, propagate, rho_tau_from  # noqa: E402
from ellipsometry.core.units import HC_eVnm  # noqa: E402

CM1 = HC_eVnm * 1e-7
WL = np.array([300.0, 500.0, 900.0, 1600.0, 2000.0])
E = HC_eVnm / WL
HAS_NODE = shutil.which('node') is not None


# ---------------------------------------------------------------------------
# Pole
# ---------------------------------------------------------------------------

def test_pole_A_is_wvase_formula():
    p = Pole(position=9.0, A=40.0)
    np.testing.assert_allclose(p.eps1_contrib(E), 40.0 / (81.0 - E ** 2), rtol=1e-14)
    assert p.magnitude == pytest.approx(40.0 / 81.0)
    ir = Pole(position=0.0, A=0.7)
    np.testing.assert_allclose(ir.eps1_contrib(E), -0.7 / E ** 2, rtol=1e-14)
    assert ir.magnitude == ir.A == 0.7


def test_pole_legacy_magnitude_same_eps():
    """舊慣例 magnitude = A/En²：同一個 ε；En = 0 時兩者相同"""
    old, new = Pole(position=8.0, magnitude=0.5), Pole(position=8.0, A=32.0)
    assert old == new
    np.testing.assert_allclose(old.eps1_contrib(E), new.eps1_contrib(E), rtol=1e-14)
    assert Pole(position=0.0, magnitude=0.3) == Pole(position=0.0, A=0.3)
    with pytest.raises(ValueError):
        Pole(position=1.0, A=1.0, magnitude=1.0)


def test_pole_keeps_its_convention_when_position_changes():
    """用 A 建立：改位置 A 不變（WVASE）；用 magnitude 建立：改位置 Δε1(0) 不變（舊行為）"""
    a = Pole(position=10.0, A=50.0)
    a.position = 5.0
    assert a.A == 50.0
    m = Pole(position=10.0, magnitude=0.5)
    m.position = 5.0
    assert m.magnitude == 0.5 and m.A == pytest.approx(12.5)
    m.A = 7.0          # 設 A 後改用 A 為準
    m.position = 2.0
    assert m.A == 7.0


def _gen(poles, params_poles=None):
    return {'model': 'gen_osc', 'layer': {'e1_offset': 1.5, 'egap': 0, 'poles': poles},
            'oscillators': [], 'params': {'poles': params_poles or {}}}


def test_create_dispersion_A_and_legacy_specs():
    new = create_dispersion(_gen({'uv': {'position': 10.0, 'A': 30.0}, 'ir': {'position': 0.0, 'A': 0.4}}))
    old = create_dispersion(_gen({'uv': {'position': 10.0, 'magnitude': 0.3}, 'ir': {'position': 0.0, 'magnitude': 0.4}}))
    np.testing.assert_allclose(new.epsilon(WL), old.epsilon(WL), rtol=1e-13)
    expect = 1.5 + 30.0 / (100.0 - E ** 2) - 0.4 / E ** 2
    np.testing.assert_allclose(new.epsilon(WL).real, expect, rtol=1e-13)
    # params 用 A 蓋過 layer 的舊 magnitude：不能兩個都留著
    mixed = create_dispersion(_gen({'uv': {'position': 10.0, 'magnitude': 0.3}}, {'uv': {'A': 30.0}}))
    assert mixed.uv_pole == Pole(position=10.0, A=30.0)
    assert pole_spec_merge({'position': 1, 'A': 2}, {'magnitude': 3}) == {'position': 1, 'magnitude': 3}


def test_fitter_binds_pole_A_path():
    from ellipsometry.core.fitter import _bind_direct_setter
    mat = create_dispersion(_gen({'uv': {'position': 10.0, 'A': 30.0}}))
    obj, attr = _bind_direct_setter(mat, 'poles.uv.A')
    setattr(obj, attr, 45.0)
    np.testing.assert_allclose(mat.epsilon(WL).real, 1.5 + 45.0 / (100.0 - E ** 2), rtol=1e-13)


def test_wvase_mat_pole_is_A(tmp_path):
    from ellipsometry.core.wvase_mat import read_wvase_mat
    f = tmp_path / 'p.mat'
    f.write_text('t\nGENOSC\n0 0 0 0 0 0 0 0 0 0 0 0 0 0\n11.0 60.5 0.0 0.5 1.5 0.0\n0.5 5.0 0.01\n')
    m = read_wvase_mat(f)
    assert m.uv_pole.A == 60.5 and m.uv_pole.position == 11.0 and m.ir_pole.A == 0.5


# ---------------------------------------------------------------------------
# Drude style
# ---------------------------------------------------------------------------

def _drude(style, amp, br):
    return _genosc_term(GenOscOscillator(type='drude', amp=amp, br=br, style=style), E, 0.0)


def test_drude_styles_equivalent():
    wp2, g = 30.0, 0.25
    ref = -wp2 / (E ** 2 + 1j * g * E)
    np.testing.assert_allclose(_drude(None, wp2, g), ref, rtol=1e-13)       # 舊行為 = Drd.1
    np.testing.assert_allclose(_drude(1, wp2, g), ref, rtol=1e-13)
    np.testing.assert_allclose(_drude(0, wp2 / g, g), ref, rtol=1e-13)      # Drd.0：Amp·Br = ωp²
    np.testing.assert_allclose(_drude(6, wp2 / CM1 ** 2, g / CM1), ref, rtol=1e-12)
    np.testing.assert_allclose(_drude(5, wp2 / g / CM1, g / CM1), ref, rtol=1e-12)


def test_drude_manual_example_rho_tau():
    """WVASE Vol.2 Fig 8-22：Drd.1 An=0.20385 eV²、Bn=0.08227 eV ≡ ρ=0.003 Ω·cm、τ=8 fs"""
    wp, g = drude_rho_tau_to_omegap_gamma(0.003, 8.0)
    assert wp ** 2 == pytest.approx(0.20385, rel=2e-4)
    assert g == pytest.approx(0.08227, rel=2e-4)
    rho, tau = rho_tau_from(math.sqrt(0.20385), 0.08227)
    assert rho == pytest.approx(3000.0, rel=3e-4)      # μΩ·cm
    assert tau == pytest.approx(8.0, rel=3e-4)


@pytest.mark.parametrize('style', [0, 1])
def test_wvase_mat_drude_round_trip(tmp_path, style):
    """.mat 的 Drude 行（type 6）：style 欄與 Amp、Br 讀進來，ε 和手冊公式一樣"""
    from ellipsometry.core.wvase_mat import read_wvase_mat
    amp, br = (120.0, 0.25) if style == 0 else (30.0, 0.25)
    f = tmp_path / 'd.mat'
    f.write_text('t\nGENOSC\n1 0 0 0 0 0 0 0 0 0 0 0 0 0\n0 0 0 0 1.0 0.0\n0.5 5.0 0.01\n'
                 f'1 6 {style} {amp} {br} 0 0 0 0 0\n')
    m = read_wvase_mat(f)
    o = m.oscillators[0]
    assert (o.type, o.style, o.amp, o.br) == ('drude', style, amp, br)
    ref = -(amp * br if style == 0 else amp) / (E ** 2 + 1j * br * E)
    np.testing.assert_allclose(m.epsilon(WL), 1.0 + ref, rtol=1e-12)


# ---------------------------------------------------------------------------
# 參數表換算
# ---------------------------------------------------------------------------

def _layers():
    oscs = [{'type': 'drude', 'amp': 30.0, 'br': 0.2, 'style': 1},
            {'type': 'lorentz', 'amp': 3.0, 'en': 2.5, 'br': 1.5},
            {'type': 'gaussian', 'amp': 2000.0, 'en': 30000.0, 'br': 4000.0, 'style': 5},
            {'type': 'harmonic', 'amp': 1.2, 'en': 4.0, 'br': 0.8, 'style': 1},
            {'type': 'drude', 'amp': 150.0, 'br': 0.2, 'style': 0}]
    poles = {'uv': {'position': 9.0, 'A': 40.0}, 'ir': {'position': 0.0, 'A': 0.5}}
    film = {'name': 'f', 'thickness': 30.0, 'material': {
        'model': 'gen_osc', 'layer': {'e1_offset': 1.2, 'egap': 0, 'poles': poles}, 'oscillators': oscs,
        'params': {'e1_offset': 1.2, 'poles': poles, 'oscillators': [{k: v for k, v in o.items() if k != 'type'} for o in oscs]}}}
    return [{'name': 'air', 'material': 'air', 'thickness': 'infinite'}, film,
            {'name': 's', 'material': 'Si', 'thickness': 'infinite'}]


VARY = ['L1__thickness', 'L1__e1_offset', 'L1__poles__uv__A', 'L1__poles__ir__A',
        'L1__oscillators_0__amp', 'L1__oscillators_0__br', 'L1__oscillators_1__amp', 'L1__oscillators_1__en',
        'L1__oscillators_2__en', 'L1__oscillators_3__br', 'L1__oscillators_4__amp', 'MO__angle_offset']
PARAMS = {'L1__thickness': 31.0, 'L1__e1_offset': 1.3, 'L1__poles__uv__A': 42.0, 'L1__poles__ir__A': 0.6,
          'L1__oscillators_0__amp': 28.0, 'L1__oscillators_0__br': 0.21, 'L1__oscillators_1__amp': 3.1,
          'L1__oscillators_1__en': 2.6, 'L1__oscillators_2__en': 30500.0, 'L1__oscillators_3__br': 0.9,
          'L1__oscillators_4__amp': 140.0, 'MO__angle_offset': 0.1}
FOM = {n: abs(v) * 0.02 + 0.001 for n, v in PARAMS.items()}
_rng = np.random.default_rng(3)
_A = _rng.normal(size=(len(VARY), len(VARY)))
_C = _A @ _A.T + len(VARY) * np.eye(len(VARY))
_d = np.sqrt(np.diag(_C))
CORR = (_C / np.outer(_d, _d)).tolist()
START = {n: v * 0.9 for n, v in PARAMS.items()}
STAT = {n: abs(v) * 0.03 + 0.002 for n, v in PARAMS.items()}   # 「± 90% 統計誤差」欄


def _rows(mode):
    return param_rows(_layers(), PARAMS, VARY, {'fom90': FOM, 'stat90': STAT}, CORR, VARY, mode, START)


def test_wvase_mode_is_raw_values_with_wvase_units():
    rows = {r['key']: r for r in _rows('wvase')}
    assert len(rows) == len(VARY)
    for n in VARY:
        assert rows[n]['value'] == pytest.approx(PARAMS[n]) and rows[n]['err']['fom90'] == pytest.approx(FOM[n])
        assert rows[n]['direct']
    assert rows['L1__poles__uv__A']['label'] == 'Pole #1 Mag' and rows['L1__poles__uv__A']['unit'] == 'eV²'
    assert rows['L1__poles__ir__A']['label'] == 'Pole #2 Mag'
    assert rows['L1__oscillators_0__amp']['label'] == 'osc1 Drd.1 Amp' and rows['L1__oscillators_0__amp']['unit'] == 'eV²'
    assert rows['L1__oscillators_4__amp']['unit'] == 'eV'                        # Drd.0
    assert rows['L1__oscillators_1__amp']['label'] == 'osc2 Lor.2 Amp'           # 預設 style
    assert rows['L1__oscillators_2__en']['unit'] == 'cm⁻¹'                       # Gau.5
    assert rows['L1__oscillators_3__br']['unit'] == 'eV'
    assert rows['L1__thickness']['unit'] == 'nm'


def test_wvase_mode_legacy_magnitude_key_shows_A():
    lay = _layers()
    lay[1]['material']['layer']['poles'] = {'uv': {'position': 9.0, 'magnitude': 0.5}}
    lay[1]['material']['params']['poles'] = {'uv': {'position': 9.0, 'magnitude': 0.5}}
    r = param_rows(lay, {'L1__poles__uv__magnitude': 0.5}, ['L1__poles__uv__magnitude'],
                   {'fom90': {'L1__poles__uv__magnitude': 0.01}}, [[1.0]], ['L1__poles__uv__magnitude'], 'wvase')[0]
    assert r['value'] == pytest.approx(40.5) and r['err']['fom90'] == pytest.approx(0.81, rel=1e-6)
    assert not r['direct']


def _report():
    return {r['label']: r for r in _rows('report')}


def test_report_mode_quantities():
    R = _report()
    wp2, g = 28.0, 0.21
    assert R['osc1 Drd ωp']['value'] == pytest.approx(math.sqrt(wp2))
    assert R['osc1 Drd Γ']['value'] == pytest.approx(g)
    rho, tau = rho_tau_from(math.sqrt(wp2), g)
    assert R['osc1 Drd ρ']['value'] == pytest.approx(rho) and R['osc1 Drd ρ']['unit'] == 'μΩ·cm'
    assert R['osc1 Drd τ']['value'] == pytest.approx(tau) and R['osc1 Drd τ']['unit'] == 'fs'
    assert R['osc5 Drd ωp']['value'] == pytest.approx(math.sqrt(140.0 * 0.2))      # Drd.0
    # Lorentz (style 2)：a_pk = amp·En/Br，Δε = a_pk·Br/En = amp
    assert R['osc2 Lor E0']['value'] == pytest.approx(2.6)
    assert R['osc2 Lor Δε']['value'] == pytest.approx(3.1)
    # Gaussian cm⁻¹ → eV
    assert R['osc3 Gau 中心']['value'] == pytest.approx(30500.0 * CM1)
    assert R['osc3 Gau FWHM']['value'] == pytest.approx(4000.0 * CM1)
    # Harmonic style 1：a_pk = amp/br，Δε = a_pk·br·en/(en²+br²/4)
    assert R['osc4 Har Δε']['value'] == pytest.approx(1.2 * 4.0 / (16.0 + 0.81 / 4))
    assert R['Pole #1 Δε1(0)']['value'] == pytest.approx(42.0 / 81.0)
    assert R['Pole #1 位置']['value'] == pytest.approx(9.0)
    assert R['Pole #2（0 eV）ωp']['value'] == pytest.approx(math.sqrt(0.6))
    assert R['Thickness']['value'] == 31.0 and R['Thickness']['err']['fom90'] == pytest.approx(FOM['L1__thickness'])
    assert R['Thickness']['start'] == pytest.approx(31.0 * 0.9)
    # Pole 位置沒有擬合：與擬合參數無關 → 沒有誤差
    assert R['Pole #1 位置']['err']['fom90'] is None


def test_report_error_propagation_matches_analytic():
    R = _report()
    i, j = VARY.index('L1__oscillators_0__amp'), VARY.index('L1__oscillators_0__br')
    sa, sb, r = FOM['L1__oscillators_0__amp'], FOM['L1__oscillators_0__br'], CORR[i][j]
    a, b = 28.0, 0.21
    assert R['osc1 Drd ωp']['err']['fom90'] == pytest.approx(sa / (2 * math.sqrt(a)), rel=1e-5)
    assert R['osc1 Drd Γ']['err']['fom90'] == pytest.approx(sb, rel=1e-5)
    # ρ ∝ Γ/ωp² = b/a：σ²/ρ² = (σb/b)² + (σa/a)² − 2ρ_ab(σa/a)(σb/b)
    rho = R['osc1 Drd ρ']['value']
    rel = math.sqrt((sb / b) ** 2 + (sa / a) ** 2 - 2 * r * (sa / a) * (sb / b))
    assert R['osc1 Drd ρ']['err']['fom90'] == pytest.approx(rho * rel, rel=1e-5)
    # Δε1(0) = A/En²，En 固定
    assert R['Pole #1 Δε1(0)']['err']['fom90'] == pytest.approx(FOM['L1__poles__uv__A'] / 81.0, rel=1e-5)


def test_propagate_independent_when_no_corr():
    assert propagate({'a': 2.0, 'b': 3.0}, {'a': 1.0, 'b': 1.0}, None, None) == pytest.approx(math.sqrt(13))
    assert propagate({'a': 0.0}, {'a': 1.0}, None, None) is None
    assert propagate({'a': 1.0}, {'a': None}, None, None) is None


# ---------------------------------------------------------------------------
# core.js：paramRows 與 Python 一致、舊存檔換算
# ---------------------------------------------------------------------------

NODE = r"""
const fs = require('fs');
global.self = global;
eval(fs.readFileSync(process.argv[2], 'utf8'));
const inp = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const out = {};
for (const mode of ['wvase', 'report']) out[mode] = EFCore.paramRows(inp.layers, {params: inp.params, vary: inp.vary, correlation: inp.corr, corr_names: inp.vary, start: inp.start}, mode, {fom90: inp.fom, stat90: inp.stat});
// index.html 的舊存檔換算（同一段程式碼）
eval(inp.mig + '; out.mig = migrateModel(inp.old); out.mig2 = migrateModel(JSON.parse(JSON.stringify(out.mig)));');
fs.writeFileSync(process.argv[4], JSON.stringify(out));
"""


def _mig_src():
    html = (ROOT / 'webapp' / 'index.html').read_text(encoding='utf-8')
    a = html.index('const MODEL_VER')
    b = html.index('const parseModel')
    return html[a:b]


OLD_MODEL = {'layers': [
    {'kind': 'lib', 'name': 'air', 'material': 'air'},
    {'kind': 'genosc', 'name': 'f', 'thk': {'v': 20}, 'e1': {'v': 2},
     'uvE': {'v': 10, 'fit': False, 'min': 5, 'max': 30}, 'uvA': {'v': 0.4, 'fit': True, 'min': 0, 'max': 500},
     'irA': {'v': 0.3, 'fit': True, 'min': 0, 'max': 100}, 'osc': []},
    {'kind': 'lib', 'name': 's', 'material': 'Si'}]}


@pytest.mark.skipif(not HAS_NODE, reason='需要 node')
def test_js_param_rows_match_python_and_migration(tmp_path):
    inp = {'layers': _layers(), 'params': PARAMS, 'vary': VARY, 'corr': CORR, 'fom': FOM, 'stat': STAT, 'start': START,
           'old': OLD_MODEL, 'mig': _mig_src()}
    (tmp_path / 'in.json').write_text(json.dumps(inp, ensure_ascii=False), encoding='utf-8')
    (tmp_path / 'run.js').write_text(NODE, encoding='utf-8')
    subprocess.run(['node', str(tmp_path / 'run.js'), str(ROOT / 'webapp' / 'core.js'),
                    str(tmp_path / 'in.json'), str(tmp_path / 'out.json')], check=True, timeout=60)
    out = json.loads((tmp_path / 'out.json').read_text(encoding='utf-8'))
    for mode in ('wvase', 'report'):
        py = _rows(mode)
        js = out[mode]
        assert [r['key'] for r in js] == [r['key'] for r in py]
        for a, b in zip(js, py):
            assert (a['label'], a['unit'], a['layer'], a['direct']) == (b['label'], b['unit'], b['layer'], b['direct'])
            for k in ('value', 'start'):
                assert (a[k] is None) == (b[k] is None)
                if b[k] is not None:
                    assert a[k] == pytest.approx(b[k], rel=1e-12)
            for e in ('fom90', 'stat90'):       # FOM 和統計誤差欄都換算
                ea, eb = a['err'][e], b['err'][e]
                assert (ea is None) == (eb is None)
                if eb is not None:
                    assert ea == pytest.approx(eb, rel=1e-6, abs=1e-15)
    L = out['mig']['layers'][1]
    assert out['mig']['ver'] == 2 and L['pv'] == 2
    assert L['uvA'] == {'v': 40.0, 'fit': True, 'min': 0, 'max': 50000.0}     # ×En²（En = 10）
    assert L['irA']['v'] == 0.3                                                # 0 eV pole：A 不變
    assert out['mig2']['layers'][1]['uvA']['v'] == 40.0                         # 已換過不再換
    # 換算後的模型與舊模型算出同一個 ε（Python：舊 magnitude vs 新 A）
    old = create_dispersion(_gen({'uv': {'position': 10.0, 'magnitude': 0.4}, 'ir': {'position': 0, 'magnitude': 0.3}}))
    new = create_dispersion(_gen({'uv': {'position': 10.0, 'A': L['uvA']['v']}, 'ir': {'position': 0, 'A': L['irA']['v']}}))
    np.testing.assert_allclose(new.epsilon(WL), old.epsilon(WL), rtol=1e-13)


@pytest.mark.skipif(not HAS_NODE, reason='需要 node')
def test_js_drude_styles_match_python(tmp_path):
    runner = r"""
const fs = require('fs'); global.self = global;
eval(fs.readFileSync(process.argv[2], 'utf8'));
const inp = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
fs.writeFileSync(process.argv[4], JSON.stringify(inp.specs.map(s => EFCore.epsilonOf(s, inp.wl))));
"""
    specs = []
    for st, amp, br in [(0, 120.0, 0.25), (1, 30.0, 0.25), (5, 2000.0, 2000.0), (6, 5e8, 2000.0), (None, 30.0, 0.25)]:
        o = {'type': 'drude', 'amp': amp, 'br': br}
        if st is not None:
            o['style'] = st
        specs.append({'model': 'gen_osc', 'layer': {'e1_offset': 1.0, 'egap': 0,
                      'poles': {'uv': {'position': 9.0, 'A': 40.0}, 'ir': {'position': 0, 'magnitude': 0.2}}},
                      'oscillators': [o], 'params': {}})
    (tmp_path / 'in.json').write_text(json.dumps({'specs': specs, 'wl': WL.tolist()}))
    (tmp_path / 'run.js').write_text(runner)
    subprocess.run(['node', str(tmp_path / 'run.js'), str(ROOT / 'webapp' / 'core.js'),
                    str(tmp_path / 'in.json'), str(tmp_path / 'out.json')], check=True, timeout=60)
    js = json.loads((tmp_path / 'out.json').read_text())
    for s, e in zip(specs, js):
        py = create_dispersion(s).epsilon(WL)
        np.testing.assert_allclose([c['re'] for c in e], py.real, rtol=1e-11)
        np.testing.assert_allclose([c['im'] for c in e], py.imag, rtol=1e-11)


def test_stat90_column_propagated():
    """「± 90% 統計誤差」欄和 FOM 欄一樣換算（σ 不同、相關矩陣相同）"""
    R = {r['label']: r for r in _rows('report') if r['layer'] == 1}
    sa, sb = STAT['L1__oscillators_0__amp'], STAT['L1__oscillators_0__br']
    a = PARAMS['L1__oscillators_0__amp']
    assert R['osc1 Drd Γ']['err']['stat90'] == pytest.approx(sb, rel=1e-5)
    assert R['osc1 Drd ωp']['err']['stat90'] == pytest.approx(sa / (2 * math.sqrt(a)), rel=1e-5)
    W = {r['key']: r for r in _rows('wvase')}
    assert W['L1__thickness']['err']['stat90'] == pytest.approx(STAT['L1__thickness'])
