"""量子修正 Drude（drude_qc，Kern et al. 2024, arXiv:2405.03704 Eq. 3）

- 數值 KK（hilbert_even）對 Drude 解析解與 scipy quad(weight='cauchy')
- Q = 0 退回一般 Drude；0 ≤ Q ≤ 1 時 ε2 ≥ 0
- 低頻極限 = σ_DC = σ0·[1 − Q²(1 − √(πk_BT/ħΓ))]，並對照論文 6 nm 樣品的片電阻
- GenOsc 規格（含擬合參數疊加）、參數表（WVASE／報告）與 core.js 一致
"""
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ellipsometry.core import oscillators as O  # noqa: E402
from ellipsometry.core.dispersion import OSC_PARAMS, create_dispersion, osc_param_labels  # noqa: E402
from ellipsometry.core.param_display import param_rows, report_quantities  # noqa: E402
from ellipsometry.core.units import HC_eVnm  # noqa: E402

HBAR = 6.582119569e-16
EPS0 = 8.854187817e-12
X = np.array([1e-3, 0.05, 0.3, 0.999, 1.0, 1.7, 3.0, 7.5, 11.0, 25.0, 60.0])


def test_hilbert_of_gaussian_is_analytic():
    # 高斯有解析的 Hilbert 像：H[e^{-s²/2}](x) = (2/√π)·D(x/√2)，D = Dawson 函數
    # （1/(1+s²) 的尾巴超過積分上限 12，不適用 hilbert_even）
    f = lambda s: np.exp(-0.5 * s * s)  # noqa: E731
    from scipy.special import dawsn
    ref = 2.0 / np.sqrt(np.pi) * dawsn(X / np.sqrt(2.0))
    np.testing.assert_allclose(O.hilbert_even(f, X), ref, atol=1e-11)


@pytest.mark.parametrize('t', [0.0, 0.045, 0.5])
def test_hilbert_matches_scipy_cauchy(t):
    from scipy.integrate import quad
    h = lambda s: float(O.qcd_h(s, t))  # noqa: E731
    got = O.hilbert_even(lambda s: O.qcd_h(s, t), X)
    for x, g in zip(X, got):
        # (2x/π)·P∫₀^∞ h/(x²−s²) = (1/π)·P∫₀^∞ h(s)·[1/(x−s) + 1/(x+s)] ds
        a = -quad(h, 0, 40, weight='cauchy', wvar=x, limit=400)[0] if x < 40 else \
            quad(lambda s: h(s) / (x - s), 0, 40, limit=400)[0]
        b = quad(lambda s: h(s) / (x + s), 0, 40, limit=400)[0]
        assert g == pytest.approx((a + b) / np.pi, abs=1e-10)


def test_q0_is_plain_drude_and_passive():
    E = HC_eVnm / np.linspace(300, 2000, 171)
    wp2, g = 121.7, 1.86
    np.testing.assert_allclose(O.drude_qc_eps(E, wp2, g, 0.0), -wp2 / (E ** 2 + 1j * g * E), rtol=1e-14)
    Ew = np.geomspace(1e-3, 30, 400)
    for Q in (0.25, 0.5, 0.75, 1.0):
        for T in (0.0, 300.0):
            assert np.all(O.drude_qc_eps(Ew, wp2, g, Q, T).imag >= 0)
    assert np.all(O.drude_qc_eps(E, 0.0, g, 0.5) == 0) and np.all(O.drude_qc_eps(E, wp2, 0.0, 0.5) == 0)


@pytest.mark.parametrize('T', [0.0, 300.0])
def test_low_frequency_limit_is_sigma_dc(T):
    wp2, g, Q = 121.7, 1.86, 0.75
    E = 1e-5
    sigma1 = EPS0 * (E / HBAR) * O.drude_qc_eps(np.array([E]), wp2, g, Q, T)[0].imag   # S/m
    dc = O.drude_qc_dc(wp2, g, Q, T)
    assert sigma1 == pytest.approx(dc['sigma_dc'], rel=5e-3)
    if T == 0.0:
        assert dc['sigma_dc'] == pytest.approx(dc['sigma0'] * (1 - Q * Q), rel=1e-12)


def test_kern_6nm_sample_dc_resistance():
    # Kern Table I（6.0 nm）：σ0 = 0.88 S/μm、ħΓ = 1.86 eV、Q = 0.75；Table II：R□ = 340 Ω（300 K）
    g, Q, sigma0 = 1.86, 0.75, 0.88e6
    wp2 = sigma0 * HBAR * g / EPS0
    dc = O.drude_qc_dc(wp2, g, Q, 300.0)
    assert dc['sigma0'] == pytest.approx(sigma0, rel=1e-12)
    assert dc['sigma_dc'] == pytest.approx(1.0 / (340.0 * 6.0e-9), rel=0.02)


def test_genosc_spec_and_fit_params_override():
    o = {'type': 'drude_qc', 'amp': 121.7, 'br': 1.86, 'Q': 0.75, 'temp': 300.0}
    spec = {'model': 'gen_osc', 'layer': {'e1_offset': 1.6}, 'oscillators': [o]}
    wl = np.array([300.0, 633.0, 1000.0, 2000.0])
    E = HC_eVnm / wl
    np.testing.assert_allclose(create_dispersion(spec).epsilon(wl), 1.6 + O.drude_qc_eps(E, 121.7, 1.86, 0.75, 300.0),
                               rtol=1e-12)
    spec2 = dict(spec, params={'oscillators': [{'Q': 0.3, 'temp': 10.0}]})
    np.testing.assert_allclose(create_dispersion(spec2).epsilon(wl), 1.6 + O.drude_qc_eps(E, 121.7, 1.86, 0.3, 10.0),
                               rtol=1e-12)
    # temp 沒給時用 300 K
    spec3 = {'model': 'gen_osc', 'layer': {'e1_offset': 1.6}, 'oscillators': [{k: v for k, v in o.items() if k != 'temp'}]}
    np.testing.assert_allclose(create_dispersion(spec3).epsilon(wl), create_dispersion(spec).epsilon(wl), rtol=1e-14)
    assert OSC_PARAMS['drude_qc'] == ['amp', 'br', 'Q', 'temp']
    assert osc_param_labels('drude_qc')['amp'][1] == 'eV²'


def _layers():
    o = {'type': 'drude_qc', 'amp': 121.7, 'br': 1.86, 'Q': 0.75, 'temp': 300.0}
    film = {'name': 'NbN', 'thickness': 6.0, 'material': {
        'model': 'gen_osc', 'layer': {'e1_offset': 1.6, 'egap': 0, 'poles': {}}, 'oscillators': [o],
        'params': {'e1_offset': 1.6, 'poles': {}, 'oscillators': [{k: v for k, v in o.items() if k != 'type'}]}}}
    return [{'name': 'air', 'material': 'air', 'thickness': 'infinite'}, film,
            {'name': 's', 'material': 'Si', 'thickness': 'infinite'}]


VARY = ['L1__thickness', 'L1__oscillators_0__amp', 'L1__oscillators_0__br', 'L1__oscillators_0__Q']
PARAMS = {'L1__thickness': 6.1, 'L1__oscillators_0__amp': 118.0, 'L1__oscillators_0__br': 1.8,
          'L1__oscillators_0__Q': 0.7}
FOM = {n: abs(v) * 0.02 + 0.001 for n, v in PARAMS.items()}
STAT = {n: abs(v) * 0.03 + 0.002 for n, v in PARAMS.items()}
CORR = [[1.0, 0.2, 0.1, 0.1], [0.2, 1.0, 0.6, -0.7], [0.1, 0.6, 1.0, -0.9], [0.1, -0.7, -0.9, 1.0]]
START = {n: v * 0.9 for n, v in PARAMS.items()}


def _rows(mode):
    return param_rows(_layers(), PARAMS, VARY, {'fom90': FOM, 'stat90': STAT}, CORR, VARY, mode, START)


def test_param_rows_wvase_and_report():
    w = {r['key']: r for r in _rows('wvase')}
    assert w['L1__oscillators_0__amp']['label'] == 'osc1 Drude-QC Amp' and w['L1__oscillators_0__amp']['unit'] == 'eV²'
    assert w['L1__oscillators_0__Q']['unit'] == '' and w['L1__oscillators_0__Q']['value'] == pytest.approx(0.7)
    rep = {r['label']: r for r in _rows('report')}
    wp, g, Q = math.sqrt(118.0), 1.8, 0.7
    rho_opt = HBAR * g / (EPS0 * wp * wp) * 1e8
    assert rep['osc1 Drude-QC ωp']['value'] == pytest.approx(wp)
    assert rep['osc1 Drude-QC k_F·l ≈ 1/Q']['value'] == pytest.approx(1 / Q)
    assert rep['osc1 Drude-QC ρ（光學，σ0）']['value'] == pytest.approx(rho_opt)
    dc = O.drude_qc_dc(118.0, g, Q, 300.0)
    assert rep['osc1 Drude-QC ρ_DC（推算）']['value'] == pytest.approx(dc['rho_dc'], rel=1e-12)
    assert rep['osc1 Drude-QC ρ_DC（推算）']['err']['fom90'] is not None
    labels = [lab for lab, _, _ in report_quantities({'type': 'drude_qc'})]
    assert labels[:3] == ['ωp', 'Γ', 'Q']


NODE = r"""
const fs = require('fs');
global.self = global;
eval(fs.readFileSync(process.argv[2], 'utf8'));
const inp = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const out = {};
for (const mode of ['wvase', 'report']) out[mode] = EFCore.paramRows(inp.layers, {params: inp.params, vary: inp.vary, correlation: inp.corr, corr_names: inp.vary, start: inp.start}, mode, {fom90: inp.fom, stat90: inp.stat});
fs.writeFileSync(process.argv[4], JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which('node') is None, reason='需要 node')
def test_js_param_rows_match_python(tmp_path):
    inp = {'layers': _layers(), 'params': PARAMS, 'vary': VARY, 'corr': CORR, 'fom': FOM, 'stat': STAT, 'start': START}
    (tmp_path / 'in.json').write_text(json.dumps(inp, ensure_ascii=False), encoding='utf-8')
    (tmp_path / 'run.js').write_text(NODE, encoding='utf-8')
    subprocess.run(['node', str(tmp_path / 'run.js'), str(ROOT / 'webapp' / 'core.js'),
                    str(tmp_path / 'in.json'), str(tmp_path / 'out.json')], check=True, timeout=60)
    out = json.loads((tmp_path / 'out.json').read_text(encoding='utf-8'))
    for mode in ('wvase', 'report'):
        py, js = _rows(mode), out[mode]
        assert [r['key'] for r in js] == [r['key'] for r in py]
        for a, b in zip(js, py):
            assert (a['label'], a['unit']) == (b['label'], b['unit'])
            assert a['value'] == pytest.approx(b['value'], rel=1e-10)
            for e in ('fom90', 'stat90'):
                ea, eb = a['err'][e], b['err'][e]
                assert (ea is None) == (eb is None)
                if eb is not None:
                    assert ea == pytest.approx(eb, rel=1e-5, abs=1e-12)
