"""WVASE pT/sT/uT 穿透檔：讀入射角與偏振、一律 0–1 分數（不自動除以 100）

回歸：舊版把 `pT <nm> <AOI> <T> <σ>` 的 AOI 欄丟掉，T 永遠以 0° 非偏振計算，
且 T 最大值 > 1.5 時自動當成 % 除以 100。WVASE 手冊 Vol4 p.13：pT/sT/uT 一律是 0–1 分數。
全部用合成資料。
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / 'webapp'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(WEB))

from ellipsometry.core.io import read_transmission  # noqa: E402

HDR = 't\nRTmethod[PolRT=0]\nOriginal[synthetic.dat]\nnm\n'

# 合成金屬薄膜（10 nm Drude+Lorentz）在 0.5 mm 玻璃上，非相干基板
METAL = {'model': 'gen_osc', 'layer': {'e1_offset': 4.0, 'egap': 0},
         'oscillators': [{'type': 'drude', 'amp': 90.0, 'br': 1.5},
                         {'type': 'lorentz', 'amp': 20.0, 'en': 5.0, 'br': 2.0}]}


def _config(sub_thk=0.5e6):
    return {'layers': [{'name': 'air', 'material': 'air', 'thickness': 'infinite'},
                       {'name': 'metal', 'material': METAL, 'thickness': 10.0, 'fit_thickness': False},
                       {'name': 'glass', 'material': 'SiO2', 'thickness': sub_thk, 'coherent': False,
                        'fit_thickness': False}],
            'model_options': {'backside_reflections': 'inf'},
            'fit': {'target': 'both'}}


def _wvase_text(prefix, wl, aoi, T, sig=0.002):
    return HDR + ''.join(f'{prefix} {w:g} {aoi:g} {t:.8g} {sig:g}\n' for w, t in zip(wl, T))


def _node(runner_body, payload, tmp_path):
    if shutil.which('node') is None:
        pytest.skip('需要 node')
    runner = ("const fs = require('fs'); global.self = global;\n"
              "eval(fs.readFileSync(process.argv[2], 'utf8'));\n"
              "const inp = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));\n"
              f"const out = ({runner_body})(EFCore, inp);\n"
              "fs.writeFileSync(process.argv[4], JSON.stringify(out));\n")
    (tmp_path / 'run.js').write_text(runner, encoding='utf-8')
    (tmp_path / 'in.json').write_text(json.dumps(payload), encoding='utf-8')
    subprocess.run(['node', str(tmp_path / 'run.js'), str(WEB / 'core.js'), str(tmp_path / 'in.json'),
                    str(tmp_path / 'out.json')], check=True)
    return json.loads((tmp_path / 'out.json').read_text(encoding='utf-8'))


@pytest.mark.parametrize('prefix,pol,aoi', [('pT', 'p', 0.0), ('pT', 'p', 60.0), ('sT', 's', 45.0),
                                            ('uT', 'u', 60.0)])
def test_read_aoi_and_polarization(tmp_path, prefix, pol, aoi):
    p = tmp_path / 't.dat'
    p.write_text(_wvase_text(prefix, [300, 500, 800], aoi, [0.10, 0.20, 0.30]), encoding='utf-8')
    t = read_transmission(p)
    assert t.angle == pytest.approx(aoi)
    assert t.polarization == pol
    np.testing.assert_allclose(t.T, [0.10, 0.20, 0.30])
    np.testing.assert_allclose(t.sigma_T, [0.002] * 3)


def test_low_T_fraction_never_divided_by_100(tmp_path):
    """使用者的 pT 低到 ~0.0012；也包含 >1.5 的（不合物理但不能偷偷除以 100）"""
    low = [0.0012, 0.0035, 0.0100]
    p = tmp_path / 'low.dat'
    p.write_text(_wvase_text('pT', [300, 600, 900], 60, low), encoding='utf-8')
    t = read_transmission(p)
    assert t.unit == 'fraction'
    np.testing.assert_allclose(t.T, low)
    big = [2.0, 3.0, 4.0]
    p2 = tmp_path / 'big.dat'
    p2.write_text(_wvase_text('pT', [300, 600, 900], 0, big), encoding='utf-8')
    t2 = read_transmission(p2)
    assert t2.unit == 'fraction'
    np.testing.assert_allclose(t2.T, big)
    # 明確指定 percent 才除以 100
    np.testing.assert_allclose(read_transmission(p2, unit='percent').T, np.array(big) / 100)


def test_simple_two_column_still_detects_percent(tmp_path):
    p = tmp_path / 'pct.txt'
    p.write_text('nm\tT(%)\n300\t50\n600\t40\n', encoding='utf-8')
    t = read_transmission(p)
    assert t.unit == 'percent' and t.angle == 0 and t.polarization == 'u'
    np.testing.assert_allclose(t.T, [0.5, 0.4])


@pytest.mark.parametrize('text', [
    HDR + 'pT 300 0 0.1 0.002\npT 300 60 0.2 0.002\n',
    HDR + 'pT 300 60 0.1 0.002\nsT 300 60 0.2 0.002\n',
])
def test_mixed_aoi_or_polarization_rejected(tmp_path, text):
    p = tmp_path / 'mixed.dat'
    p.write_text(text, encoding='utf-8')
    with pytest.raises(ValueError):
        read_transmission(p)
    out = _node("(C, inp) => inp.map(t => { try { C.parseTransmission(t); return 'ok'; }"
                " catch (e) { return 'err'; } })", [text], tmp_path)
    assert out == ['err']


def test_T_at_oblique_incidence_matches_tmm_package():
    """60° p/s/u 穿透（非相干玻璃基板、雙面反射）與 tmm 套件 inc_tmm 一致"""
    tmm = pytest.importorskip('tmm')
    from ellipsometry.core.dispersion import create_dispersion
    from ellipsometry.core.generate import generate_data
    wl = np.array([400.0, 700.0, 1200.0])
    metal, glass = create_dispersion(METAL), create_dispersion('SiO2')
    nm_, ng = metal.n_complex(wl), glass.n_complex(wl)
    th = np.deg2rad(60.0)
    for pol in ('p', 's', 'u'):
        _, t = generate_data(_config(), wl, [65.0], include_T=True, T_angle=60.0, T_pol=pol)
        ref = []
        for i, w in enumerate(wl):
            n = [1.0, nm_[i], ng[i], 1.0]
            d = [np.inf, 10.0, 0.5e6, np.inf]
            c = ['i', 'c', 'i', 'i']
            ts = tmm.inc_tmm('s', n, d, c, th, w)['T']
            tp = tmm.inc_tmm('p', n, d, c, th, w)['T']
            ref.append({'s': ts, 'p': tp, 'u': 0.5 * (ts + tp)}[pol])
        np.testing.assert_allclose(t.T, ref, rtol=1e-6, atol=1e-10)


def test_fitter_uses_file_aoi_and_polarization(tmp_path):
    """60° pT 檔讀入後，Fitter 的 T 模型 = 60° p 偏振的模擬值，而不是 0° 非偏振"""
    from ellipsometry.core.fitter import Fitter
    from ellipsometry.core.generate import generate_data
    wl = np.arange(300.0, 2001.0, 50.0)
    cfg = _config()
    _, t60 = generate_data(cfg, wl, [65.0], include_T=True, T_angle=60.0, T_pol='p')
    _, t0 = generate_data(cfg, wl, [65.0], include_T=True)
    assert np.max(np.abs(t60.T - t0.T)) > 0.01          # 60° p 與 0° 明顯不同
    p = tmp_path / 'pT60.dat'
    p.write_text(_wvase_text('pT', wl, 60, t60.T), encoding='utf-8')
    t = read_transmission(p)
    d, _ = generate_data(cfg, wl, [65.0])
    f = Fitter(cfg, d, t)
    _, res = f._forward(f.params, compute_T=True)
    np.testing.assert_allclose(res.T, t60.T, rtol=1e-6, atol=1e-9)


def test_js_parse_and_simulate_match_python_at_60deg(tmp_path):
    """網頁 core.js 與 Python 對同一個 60° pT 檔：解析出的角度/偏振、T 模型與 MSE 一致"""
    import webapi
    from test_js_core import _job, _osc_film, _pointwise_lib, DL
    wl = np.arange(300.0, 2001.0, 20.0)
    T = 0.002 + 0.3 * np.exp(-((wl - 900.0) / 500.0) ** 2)
    text = _wvase_text('pT', wl, 60, T)
    jobs = [_job([_osc_film('膜', DL)], sub_thk=0.5e6, back=0, use_T=True),
            _job([_osc_film('膜', DL)], sub_thk=0.5e6, back='inf', use_T=True)]
    R = (WEB / 'demo_R.dat').read_text(encoding='utf-8')
    js = _node("(C, inp) => { C.loadLibrary(inp.lib); const R = C.parseReflection(inp.R), T = C.parseTransmission(inp.T);"
               " return {T, sims: inp.jobs.map(j => C.simulate(j, R, T)),"
               " sims0: inp.jobs.map(j => C.simulate(j, R, {...T, angle: 0, polarization: 'u'}))}; }",
               {'lib': _pointwise_lib(), 'R': R, 'T': text, 'jobs': jobs}, tmp_path)
    assert js['T']['angle'] == 60 and js['T']['polarization'] == 'p' and js['T']['unit'] == 'fraction'
    (tmp_path / 'pT60.dat').write_text(text, encoding='utf-8')
    webapi.load_reflection(str(WEB / 'demo_R.dat'))
    info = json.loads(webapi.load_transmission(str(tmp_path / 'pT60.dat')))
    assert info['angle'] == 60 and info['polarization'] == 'p'
    try:
        for j, a, a0 in zip(jobs, js['sims'], js['sims0']):
            b = json.loads(webapi.simulate(json.dumps(j)))
            np.testing.assert_allclose(a['T_fit'], b['T_fit'], rtol=1e-6, atol=1e-10)
            assert a['mse'] == pytest.approx(b['mse'], rel=1e-7)
            assert np.max(np.abs(np.array(a['T_fit']) - np.array(a0['T_fit']))) > 1e-3
    finally:
        webapi.load_transmission(str(WEB / 'demo_T.dat'))
