"""JS 計算核心（webapp/core.js）與 Python 核心逐點比對

網頁版開頁時用 core.js 預覽模型、拖曳調參（不用等 Pyodide），擬合才交給 Python。
這裡把同一組模型、資料丟給兩邊，檢查 Ψ、Δ、T、n、k、ε、MSE 一致。需要 node。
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

pytestmark = pytest.mark.skipif(shutil.which('node') is None, reason='需要 node')

NODE_RUNNER = r"""
const fs = require('fs');
global.self = global;
// 載入本 repo 自己的 webapp/core.js（瀏覽器 classic script，掛在 self 上）
eval(fs.readFileSync(process.argv[2], 'utf8'));
const inp = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
EFCore.loadLibrary(inp.lib);
const R = EFCore.parseReflection(inp.R), T = EFCore.parseTransmission(inp.T);
const out = {data: {R, T}, sims: inp.jobs.map(j => EFCore.simulate(j, R, T)),
  eps: inp.eps.map(c => EFCore.materialEps(c.spec, c.E))};
fs.writeFileSync(process.argv[4], JSON.stringify(out));
"""


def _osc_film(name, oscs, e1=2.0, thk=40.0, uv=None, ir=None):
    poles = {}
    if uv:
        poles['uv'] = uv
    if ir:
        poles['ir'] = ir
    return {'name': name, 'thickness': thk, 'coherent': True, 'fit_thickness': True,
            'material': {'model': 'gen_osc', 'layer': {'e1_offset': e1, 'egap': 0, 'poles': poles},
                         'oscillators': oscs,
                         'params': {'e1_offset': e1, 'poles': poles,
                                    'oscillators': [{k: v for k, v in o.items() if k != 'type'} for o in oscs]},
                         'fit': ['e1_offset', 'oscillators[0].amp'], 'bounds': {}}}


DL = [{'type': 'drude', 'amp': 20.0, 'br': 0.3},
      {'type': 'lorentz', 'amp': 3.0, 'en': 2.5, 'br': 1.5},
      {'type': 'lorentz', 'amp': 3.0, 'en': 6.0, 'br': 3.0}]


def _job(films, sub='Al2O3', sub_thk='infinite', back=0, aoi=0.0, thkuni=0.0, use_T=False, angles=None,
         rng=(300, 2000)):
    sub_layer = {'name': '基板', 'material': sub, 'thickness': sub_thk}
    if sub_thk != 'infinite':
        sub_layer.update(coherent=False, fit_thickness=False)
    return {'model': {'layers': [{'name': 'air', 'material': 'air', 'thickness': 'infinite'}] + films + [sub_layer],
                      'model_options': {'angle_offset': aoi, 'thickness_nonuniformity': thkuni,
                                        'backside_reflections': back, 'fit': [], 'bounds': {}},
                      'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 5,
                              'weighting': {'sigma_psi': 0.05, 'sigma_delta': 0.1, 'sigma_T': 0.005}}},
            'angles': angles or [], 'wavelength_range': list(rng), 'use_T': use_T}


JOBS = [
    _job([_osc_film('膜', DL)]),
    _job([_osc_film('膜', DL)], sub_thk=0.5e6, back=0, use_T=True),
    _job([_osc_film('膜', DL)], sub_thk=0.5e6, back='inf', use_T=True, aoi=0.3),
    _job([_osc_film('膜', DL)], sub_thk=0.5e6, back=1.5, use_T=True, thkuni=5.0),
    _job([{'name': 'c', 'thickness': 120.0, 'coherent': True, 'fit_thickness': False,
           'material': {'model': 'cauchy', 'params': {'A': 1.46, 'B': 0.004, 'C': 0.0}, 'fit': [], 'bounds': {}}}],
         sub='Si', angles=[70.0], rng=(400, 900)),
    _job([_osc_film('a', DL, thk=12.0),
          _osc_film('b', [{'type': 'tauc_lorentz', 'amp': 80.0, 'en': 3.5, 'br': 2.0, 'Eg': 1.6}],
                    e1=1.5, thk=60.0, uv={'position': 9.0, 'magnitude': 2.0},
                    ir={'position': 0.0, 'magnitude': 0.4})], sub='MgO'),
    _job([_osc_film('g', [{'type': 'gaussian', 'amp': 2.0, 'en': 3.0, 'br': 1.0}], thk=25.0)], sub='Au_JC'),
    # 量子修正 Drude（NbN 類，Kern 2024 的 6 nm 參數）+ 紫外 Lorentz，10 nm 在 Si 上
    _job([_osc_film('qc', [{'type': 'drude_qc', 'amp': 121.7, 'br': 1.86, 'Q': 0.75, 'temp': 300.0},
                           {'type': 'lorentz', 'amp': 5.0, 'en': 5.6, 'br': 2.4}], e1=1.6, thk=10.0)],
         sub='Si', angles=[55.0, 65.0, 75.0]),
    # Tauc-Lorentz 的 Eg 大於 E0（WVASE 不允許）：兩邊都照公式算、不再把 Eg 夾到 E0，並且都要警告
    _job([_osc_film('tl', [{'type': 'tauc_lorentz', 'amp': 80.0, 'en': 3.0, 'br': 2.0, 'Eg': 4.0}],
                    e1=1.5, thk=40.0)], sub='Si', angles=[70.0]),
]
TL_BAD_JOB = len(JOBS) - 1
JOBS += [
    # 審查 P2 第 2 項：Au 表格只到 1700 nm，量 300–2000 nm 會端點外推 → 兩邊都要列出同一句警告
    _job([{'name': 'au', 'thickness': 20.0, 'coherent': True, 'fit_thickness': False, 'material': 'Au'}],
         sub='Si', angles=[70.0]),
    # 審查 P2 第 1、3 項：非被動 TOLO（Bto·Elo² < Blo·Eto²）→ ε2 < 0，ñ 取共軛照舊但兩邊都要警告
    _job([_osc_film('tolo', [{'type': 'tolo', 'amp': 1.0, 'elo': 3.0, 'blo': 1.0, 'en': 2.5, 'br': 0.1}],
                    e1=2.0, thk=30.0)], sub='Si', angles=[70.0]),
]

E = list(np.round(np.linspace(0.5, 6.5, 121), 6))
EPS = [{'type': 'lorentz', 'amp': 3.0, 'en': 2.5, 'br': 1.5, 'style': 0},
       {'type': 'lorentz', 'amp': 3.0, 'en': 2.5, 'br': 1.5, 'style': 6},
       {'type': 'harmonic', 'amp': 2.0, 'en': 3.0, 'br': 0.8},
       {'type': 'gaussian', 'amp': 2.0, 'en': 3.0, 'br': 1.0},
       {'type': 'drude', 'amp': 30.0, 'br': 0.2},
       {'type': 'drude_rt', 'rho': 1.0e-4, 'tau': 3.0},
       {'type': 'drude_qc', 'amp': 121.7, 'br': 1.86, 'Q': 0.75, 'temp': 300.0},
       {'type': 'drude_qc', 'amp': 90.0, 'br': 0.9, 'Q': 0.5, 'temp': 0.0},
       {'type': 'drude_qc', 'amp': 60.0, 'br': 2.2, 'Q': 0.0},
       {'type': 'tauc_lorentz', 'amp': 100.0, 'en': 3.5, 'br': 2.0, 'Eg': 1.5},
       {'type': 'tauc_lorentz', 'amp': 100.0, 'en': 3.0, 'br': 2.0, 'Eg': 4.0},
       {'type': 'cody_lorentz', 'amp': 100.0, 'en': 3.5, 'br': 2.0, 'Eg': 1.5, 'Ep': 1.0, 'Et': 0.1, 'Eu': 0.05},
       {'type': 'tolo', 'amp': 1.0, 'elo': 0.12, 'blo': 0.01, 'en': 0.1, 'br': 0.01},
       {'type': 'cpm0', 'amp': 5.0, 'en': 3.0, 'br': 0.5},
       {'type': 'cpm1', 'amp': 5.0, 'en': 3.0, 'br': 0.5},
       {'type': 'tanguy', 'amp': 5.0, 'Eg': 3.0, 'br': 0.1, 'R': 0.02, 'lng': 1.0}]


def _eps_cases():
    cases = [{'spec': {'model': 'gen_osc', 'layer': {'e1_offset': 1.2, 'egap': 0,
                                                     'poles': {'uv': {'position': 10.0, 'magnitude': 3.0}}},
                       'oscillators': [o]}, 'E': E} for o in EPS]
    cases.append({'spec': {'model': 'gen_osc', 'layer': {'e1_offset': 2.5, 'egap': 0,
                                                         'poles': {'uv': {'position': 10.0, 'magnitude': 2.0},
                                                                   'ir': {'position': 0.0, 'magnitude': 0.6}}},
                           'oscillators': [{'type': 'lorentz', 'amp': 2.0, 'en': 3.0, 'br': 1.0, 'style': 0}]},
                  'E': E})
    cases += [{'spec': name, 'E': E} for name in ('Si', 'Au_JC', 'SiO2', 'Al2O3')]
    return cases


def _pointwise_lib():
    from ellipsometry.core.dispersion import MaterialLibrary, Pointwise
    lib = {}
    for name in MaterialLibrary.list_available():
        if name == 'air':
            continue
        try:
            m = MaterialLibrary.get(name)
        except Exception:
            continue
        if isinstance(m, Pointwise):
            lib[name] = {'wl': m.wl.tolist(), 'n': m.n.tolist(), 'k': m.k.tolist()}
    return lib


@pytest.fixture(scope='module')
def both(tmp_path_factory):
    import webapi
    tmp = tmp_path_factory.mktemp('js')
    inp = {'lib': _pointwise_lib(), 'R': (WEB / 'demo_R.dat').read_text(encoding='utf-8'), 'T': (WEB / 'demo_T.dat').read_text(encoding='utf-8'),
           'jobs': JOBS, 'eps': _eps_cases()}
    (tmp / 'in.json').write_text(json.dumps(inp), encoding='utf-8')
    (tmp / 'run.js').write_text(NODE_RUNNER, encoding='utf-8')
    subprocess.run(['node', str(tmp / 'run.js'), str(WEB / 'core.js'), str(tmp / 'in.json'), str(tmp / 'out.json')],
                   check=True)
    js = json.loads((tmp / 'out.json').read_text(encoding='utf-8'))

    webapi.load_reflection(str(WEB / 'demo_R.dat'))
    webapi.load_transmission(str(WEB / 'demo_T.dat'))
    py = {'sims': [json.loads(webapi.simulate(json.dumps(j))) for j in JOBS],
          'eps': [json.loads(webapi.material_eps(json.dumps(c['spec']), json.dumps(c['E']))) for c in _eps_cases()]}
    return js, py


def _close(a, b, atol, rtol=1e-6):
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    assert a.shape == b.shape
    np.testing.assert_allclose(a, b, atol=atol, rtol=rtol)


def test_data_parsing(both):
    from ellipsometry.core.io import read_reflection, read_transmission
    js, _ = both
    d = read_reflection(WEB / 'demo_R.dat')
    t = read_transmission(WEB / 'demo_T.dat')
    _close(js['data']['R']['wavelength'], d.wavelength, 1e-12)
    assert js['data']['R']['angles'] == list(d.angles)
    _close(js['data']['R']['psi'], d.psi, 1e-12)
    _close(js['data']['R']['delta'], d.delta, 1e-9)
    _close(js['data']['R']['sigma_psi'], d.sigma_psi, 1e-12)
    _close(js['data']['T']['T'], t.T, 1e-12)


@pytest.mark.parametrize('i', range(len(JOBS)))
def test_simulate_matches_python(both, i):
    js, py = both
    a, b = js['sims'][i], py['sims'][i]
    _close(a['psi_fit'], b['psi_fit'], 1e-8)
    d = (np.array(a['delta_fit']) - np.array(b['delta_fit']) + 180) % 360 - 180
    assert np.max(np.abs(d)) < 1e-7
    if b['T_fit'] is not None:
        _close(a['T_fit'], b['T_fit'], 1e-10)
    for la, lb in zip(a['nk'], b['nk']):
        _close(la['n'], lb['n'], 1e-9)
        _close(la['k'], lb['k'], 1e-9)
    assert a['mse'] == pytest.approx(b['mse'], rel=1e-7)


@pytest.mark.parametrize('i', range(len(JOBS)))
def test_simulate_warnings_match_python(both, i):
    js, py = both
    # 表格外推與非被動兩種提示的字串兩邊一模一樣（Tauc-Lorentz 的提示措辭本來就不同，不比）
    pick = lambda ws: sorted(w for w in ws if '表格範圍' in w or 'ε2 < 0' in w)  # noqa: E731
    assert pick(js['sims'][i]['warnings']) == pick(py['sims'][i]['warnings'])


def test_range_and_nonpassive_warnings_listed(both):
    js, py = both
    rng = [w for w in py['sims'][-2]['warnings'] if '表格範圍' in w]
    assert rng and 'Au' in rng[0] and '1700' in rng[0]
    assert any('ε2 < 0' in w for w in py['sims'][-1]['warnings'])
    assert any('ε2 < 0' in w for w in js['sims'][-1]['warnings'])


@pytest.mark.parametrize('i', range(len(_eps_cases())))
def test_material_eps_matches_python(both, i):
    js, py = both
    a, b = js['eps'][i], py['eps'][i]
    tol = 1e-8
    _close(a['e1'], b['e1'], tol)
    _close(a['e2'], b['e2'], tol)


def test_per_point_sigma_T_mse_matches_python(tmp_path):
    """穿透檔帶逐點 σ（第 3 欄）時，JS 與 Python 都用它算 T 的 MSE"""
    import webapi
    rows = [l.split() for l in (WEB / 'demo_T.dat').read_text(encoding='utf-8').splitlines() if l.strip() and not l.startswith('%')]
    t_txt = '\n'.join(f'{w}\t{t}\t{0.002 + 0.01 * i / len(rows):.6f}' for i, (w, t) in enumerate(rows)) + '\n'
    (tmp_path / 'T_sig.dat').write_text(t_txt, encoding='utf-8')
    jobs = [JOBS[1], JOBS[3]]
    inp = {'lib': _pointwise_lib(), 'R': (WEB / 'demo_R.dat').read_text(encoding='utf-8'), 'T': t_txt, 'jobs': jobs, 'eps': []}
    (tmp_path / 'in.json').write_text(json.dumps(inp), encoding='utf-8')
    (tmp_path / 'run.js').write_text(NODE_RUNNER, encoding='utf-8')
    subprocess.run(['node', str(tmp_path / 'run.js'), str(WEB / 'core.js'), str(tmp_path / 'in.json'),
                    str(tmp_path / 'out.json')], check=True)
    js = json.loads((tmp_path / 'out.json').read_text(encoding='utf-8'))
    assert js['data']['T']['sigma_T'][0] == pytest.approx(0.002)
    webapi.load_reflection(str(WEB / 'demo_R.dat'))
    webapi.load_transmission(str(tmp_path / 'T_sig.dat'))
    try:
        for j, a in zip(jobs, js['sims']):
            b = json.loads(webapi.simulate(json.dumps(j)))
            assert a['mse'] == pytest.approx(b['mse'], rel=1e-7)
    finally:
        webapi.load_transmission(str(WEB / 'demo_T.dat'))


def test_narrow_T_range_no_extrapolation_and_sigma_T_matches_python(tmp_path):
    """T 波長範圍窄於 R 且網格錯開並附逐點 σ_T：超出範圍不外插（為 null），JS 與 Python MSE 一致"""
    import webapi
    raw = [(float(p[0]), float(p[1])) for l in (WEB / 'demo_T.dat').read_text(encoding='utf-8').splitlines()
           if l.strip() and not l.startswith('%') for p in [l.split()]]
    # 只取 500–1200 nm 並偏移 +3 nm（製造不同網格 + 兩端超出實測範圍），附逐點 σ_T
    sub = [(w + 3.0, t, 0.003 + 0.005 * (w - 500.0) / 700.0) for w, t in raw if 500.0 <= w <= 1200.0]
    t_txt = '\n'.join(f'{w:.1f}\t{t:.6f}\t{s:.6f}' for w, t, s in sub) + '\n'
    (tmp_path / 'T_narrow.dat').write_text(t_txt, encoding='utf-8')
    jobs = [JOBS[1], JOBS[3]]
    inp = {'lib': _pointwise_lib(), 'R': (WEB / 'demo_R.dat').read_text(encoding='utf-8'), 'T': t_txt, 'jobs': jobs, 'eps': []}
    (tmp_path / 'in.json').write_text(json.dumps(inp), encoding='utf-8')
    (tmp_path / 'run.js').write_text(NODE_RUNNER, encoding='utf-8')
    subprocess.run(['node', str(tmp_path / 'run.js'), str(WEB / 'core.js'), str(tmp_path / 'in.json'),
                    str(tmp_path / 'out.json')], check=True)
    js = json.loads((tmp_path / 'out.json').read_text(encoding='utf-8'))
    webapi.load_reflection(str(WEB / 'demo_R.dat'))
    webapi.load_transmission(str(tmp_path / 'T_narrow.dat'))
    try:
        for j, a in zip(jobs, js['sims']):
            b = json.loads(webapi.simulate(json.dumps(j)))
            wl = a['wavelength']
            # 超出 [sub[0][0], sub[-1][0]] 的點在兩邊皆必須為 None（不外插）
            for w, ta, tb in zip(wl, a['T_meas'], b['T_meas']):
                if w < sub[0][0] or w > sub[-1][0]:
                    assert ta is None and tb is None
                else:
                    assert ta is not None and tb is not None
                    assert ta == pytest.approx(tb, abs=1e-12)
            assert any(t is None for t in a['T_meas'])
            assert any(t is not None for t in a['T_meas'])
            assert a['mse'] == pytest.approx(b['mse'], rel=1e-7)
    finally:
        webapi.load_transmission(str(WEB / 'demo_T.dat'))


def test_transmission_unit_detection_matches_python(tmp_path):
    """WVASE pT 固定分數、簡易 %T 標頭與手動切換單位在 JS 與 Python 完全一致"""
    from ellipsometry.core.io import read_transmission

    cases = [
        ('pt.dat', 't\nRTmethod[PolRT=0]\nOriginal[t.dat]\nnm\npT 300 0 0.0043 0.005\npT 600 0 0.0031 0.005\n', 'auto'),
        ('pct_hdr.txt', 'nm\tT(%)\n300\t0.80\n600\t0.40\n', 'auto'),
        ('cmt.txt', '% nm T\n300 0.50\n600 0.30\n', 'auto'),
        ('force.txt', '300 0.80\n600 0.40\n', 'percent'),
    ]
    runner = (
        "const fs = require('fs'); global.self = global;\n"
        "eval(fs.readFileSync(process.argv[2], 'utf8'));\n"
        "const cs = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));\n"
        "const out = cs.map(c => EFCore.parseTransmission(c.text, c.unit));\n"
        "fs.writeFileSync(process.argv[4], JSON.stringify(out));\n"
    )
    (tmp_path / 'trun.js').write_text(runner, encoding='utf-8')
    (tmp_path / 'tin.json').write_text(json.dumps([{'text': t, 'unit': u} for _, t, u in cases]), encoding='utf-8')
    subprocess.run(['node', str(tmp_path / 'trun.js'), str(WEB / 'core.js'),
                    str(tmp_path / 'tin.json'), str(tmp_path / 'tout.json')], check=True)
    js_out = json.loads((tmp_path / 'tout.json').read_text(encoding='utf-8'))
    for (fname, text, unit), js_t in zip(cases, js_out):
        p = tmp_path / fname
        p.write_text(text, encoding='utf-8')
        py_t = read_transmission(p, unit=unit)
        assert js_t['unit'] == py_t.unit
        np.testing.assert_allclose(js_t['T'], py_t.T, rtol=1e-12, atol=1e-12)


def test_tauc_lorentz_eg_above_e0_warns_on_both_sides(both):
    js, py = both
    for side in (js, py):
        sim = side['sims'][TL_BAD_JOB]
        assert any('Eg' in w and 'WVASE' in w for w in sim['warnings']), sim['warnings']
    for i, _ in enumerate(JOBS[:TL_BAD_JOB]):
        assert not any('Tauc-Lorentz' in w for w in py['sims'][i]['warnings'])
        assert not any('Tauc-Lorentz' in w for w in js['sims'][i]['warnings'])


SPARSE_RUNNER = r"""
const fs = require('fs');
global.self = global;
eval(fs.readFileSync(process.argv[2], 'utf8'));
const cases = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
console.log(JSON.stringify(cases.map((c) => {
  const col = c.r.map(() => [1]);
  const R = {wavelength: c.r, angles: [70], psi: col, delta: col};
  const out = EFCore.prepare(R, {wavelength: c.t, T: c.T, sigma_T: c.sig}, {use_T: true, wavelength_range: null, angles: []});
  return {T: out.T, sig: out.sigT, note: EFCore.gridMismatchNote(c.r, c.t)};
})));
"""


def test_transmission_grid_alignment_matches_python(tmp_path):
    """R、T 波長不同時，JS 和 Python 挑同樣的點、同樣的值、同一句通知"""
    from ellipsometry.core.io import TransmissionData, align_transmission, grid_mismatch_note
    r = np.arange(300.0, 2001.0, 20.0)
    grids = [r, r[::-1], np.arange(300.0, 2001.0, 100.0), np.arange(453.0, 1500.0, 70.0),
             np.arange(290.0, 2100.0, 7.0), 1239.84 / np.linspace(0.7, 4.0, 25), np.array([805.0, 1010.0])]
    cases = [{'r': r.tolist(), 't': t.tolist(), 'T': (t / 3000).tolist(), 'sig': (t / 1e5).tolist()} for t in grids]
    (tmp_path / 'in.json').write_text(json.dumps(cases), encoding='utf-8')
    (tmp_path / 'run.js').write_text(SPARSE_RUNNER, encoding='utf-8')
    js = json.loads(subprocess.run(['node', str(tmp_path / 'run.js'), str(WEB / 'core.js'), str(tmp_path / 'in.json')],
                                   check=True, capture_output=True, encoding='utf-8').stdout)
    for t, out in zip(grids, js):
        al = align_transmission(TransmissionData(wavelength=t, T=t / 3000, sigma_T=t / 1e5), r)
        np.testing.assert_allclose(np.array(out['T'], dtype=float), al.T, rtol=1e-12)
        np.testing.assert_allclose(np.array(out['sig'], dtype=float), al.sigma_T, rtol=1e-12)
        assert out['note'] == grid_mismatch_note(r, t)
