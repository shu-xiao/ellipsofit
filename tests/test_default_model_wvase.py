"""預設膜層模型 = 使用者 WVASE「Edit Fit Parameters」的金屬膜（Drude ρ/τ + 2 Lorentz）

1. index.html 的 defaultModel() 真的給出這組起始值、上下限，而且全部擬合（用 node 執行頁面裡的函式）。
2. 用這組模型在 Si 上產生合成資料，從偏離的起點擬合，能回到原值；WVASE 式寬範圍
   （ρ 1e-9–1000、Amp −1e7–1e9、厚度 0–1e8）不會讓正常值被標成「停在界上」，
   ±90% 統計誤差也和窄範圍時一樣（不受上下限跨度影響）。
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / 'webapp'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(WEB))

# (值, 下限, 上限)，照 WVASE 截圖
WVASE_DEFAULT = {
    'rho': (0.00011142, 1e-9, 1000),      # Ω·cm
    'tau': (1.0806, 1e-6, 1000),          # fs
    'amp2': (39.073, -1e7, 1e9), 'en2': (0.90016, 1e-5, 100), 'br2': (2.2179, 1e-4, 10),
    'amp3': (7.2063, -1e7, 1e9), 'en3': (6.0419, 1e-5, 100), 'br3': (2.8259, 1e-4, 10),
    'thk': (52.744, 0, 1e8),              # nm
    'e1': (3.1099, -10, 30),
}


def _js_default_model():
    html = (WEB / 'index.html').read_text(encoding='utf-8')
    head = html[html.index('const OSC = {'):html.index('let model = migrateModel')]
    m = re.search(r'^function newOsc\(type\)\{.*?\n return o; \}', html, re.S | re.M)
    assert m, 'index.html 找不到 newOsc()'
    src = head + '\n' + m.group(0) + '\nprocess.stdout.write(JSON.stringify(defaultModel()));\n'
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / 'dm.js'
        p.write_text(src, encoding='utf-8')
        out = subprocess.run(['node', str(p)], capture_output=True, text=True, encoding='utf-8', check=True, timeout=60).stdout
    return json.loads(out)


@pytest.mark.skipif(shutil.which('node') is None, reason='需要 node')
def test_index_default_model_matches_wvase():
    model = _js_default_model()
    film = model['layers'][1]
    assert film['kind'] == 'genosc'
    d, l2, l3 = film['osc']
    assert [o['type'] for o in film['osc']] == ['drude_rt', 'lorentz', 'lorentz']

    def same(p, key):
        v, lo, hi = WVASE_DEFAULT[key]
        assert (p['v'], p['min'], p['max'], p['fit']) == (v, lo, hi, True), key

    same(d['rho'], 'rho'); same(d['tau'], 'tau')
    for o, n in ((l2, '2'), (l3, '3')):
        same(o['amp'], 'amp' + n); same(o['en'], 'en' + n); same(o['br'], 'br' + n)
    same(film['thk'], 'thk'); same(film['e1'], 'e1')
    # 其他層不變：空氣 / Si 基板
    assert model['layers'][0]['material'] == 'air' and model['layers'][2]['material'] == 'Si'


def _cfg(vals, wide=True):
    """與 index.html buildConfig() 對預設模型產生的設定相同（基板 Si，半無限）"""
    v = {k: (vals[k] if k in vals else WVASE_DEFAULT[k][0]) for k in WVASE_DEFAULT}
    if wide:
        b = {k: [WVASE_DEFAULT[k][1], WVASE_DEFAULT[k][2]] for k in WVASE_DEFAULT}
    else:   # 舊的預設範圍，當對照組
        b = {'rho': [1e-8, 100], 'tau': [0.01, 1000], 'amp2': [0, 1e4], 'en2': [0.05, 30], 'br2': [0.01, 20],
             'amp3': [0, 1e4], 'en3': [0.05, 30], 'br3': [0.01, 20], 'thk': [0, 2000], 'e1': [-20, 50]}
    oscs = [{'type': 'drude_rt', 'rho': v['rho'], 'tau': v['tau']},
            {'type': 'lorentz', 'amp': v['amp2'], 'en': v['en2'], 'br': v['br2']},
            {'type': 'lorentz', 'amp': v['amp3'], 'en': v['en3'], 'br': v['br3']}]
    bnd = {'e1_offset': b['e1'], 'oscillators[0].rho': b['rho'], 'oscillators[0].tau': b['tau']}
    for j, n in ((1, '2'), (2, '3')):
        bnd.update({f'oscillators[{j}].amp': b['amp' + n], f'oscillators[{j}].en': b['en' + n],
                    f'oscillators[{j}].br': b['br' + n]})
    mat = {'model': 'gen_osc', 'layer': {'e1_offset': v['e1'], 'egap': 0, 'poles': {}}, 'oscillators': oscs,
           'params': {'e1_offset': v['e1'], 'poles': {},
                      'oscillators': [{k: x for k, x in o.items() if k != 'type'} for o in oscs]},
           'fit': list(bnd), 'bounds': bnd}
    model = {'layers': [{'name': '環境', 'material': 'air', 'thickness': 'infinite'},
                        {'name': '薄膜', 'material': mat, 'thickness': v['thk'], 'coherent': True,
                         'fit_thickness': True, 'thickness_bounds': b['thk']},
                        {'name': '基板', 'material': 'Si', 'thickness': 'infinite'}],
             'model_options': {'angle_offset': 0, 'thickness_nonuniformity': 0, 'backside_reflections': 0,
                               'fit': [], 'bounds': {}},
             'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 100,
                     'weighting': {'sigma_psi': 0.05, 'sigma_delta': 0.1, 'sigma_T': 0.005}}}
    return {'model': model, 'angles': [65, 70, 75], 'wavelength_range': [300, 2000], 'use_T': False}


@pytest.fixture(scope='module')
def webapi_synth(tmp_path_factory):
    cwd = os.getcwd()
    os.chdir(ROOT)
    import webapi
    g = json.loads(webapi.generate(json.dumps(_cfg({})),
                                   json.dumps({'wmin': 300, 'wmax': 2000, 'step': 20, 'angles': [65, 70, 75],
                                               'noise_psi': 0.02, 'noise_delta': 0.05, 'seed': 1})))
    p = tmp_path_factory.mktemp('wvdef') / 'synth_R.dat'
    p.write_text(g['R_text'], encoding='utf-8')
    webapi.load_reflection(str(p))
    yield webapi
    os.chdir(cwd)


START = {'rho': 2e-4, 'tau': 0.7, 'amp2': 30, 'en2': 1.2, 'br2': 2.0, 'amp3': 6, 'en3': 5.5, 'br3': 3, 'thk': 45, 'e1': 2.5}
NAMES = {'rho': 'L1__oscillators_0__rho', 'tau': 'L1__oscillators_0__tau', 'thk': 'L1__thickness',
         'amp2': 'L1__oscillators_1__amp', 'e1': 'L1__e1_offset'}


def test_default_model_fits_back_without_false_bound_flags(webapi_synth):
    r = json.loads(webapi_synth.fit(json.dumps(_cfg(START))))
    assert r['mse'] < 1.2 < r['mse_start']
    for k, n in NAMES.items():
        true = WVASE_DEFAULT[k][0]
        assert abs(r['params'][n] - true) <= 3 * r['stat90'][n], (k, r['params'][n], r['stat90'][n])
    assert not [w for w in r.get('warnings', []) if 'bound' in w], r['warnings']


def test_stat_errors_do_not_depend_on_bound_span(webapi_synth):
    wide = json.loads(webapi_synth.fit(json.dumps(_cfg(START, wide=True))))
    narrow = json.loads(webapi_synth.fit(json.dumps(_cfg(START, wide=False))))
    for n in NAMES.values():
        assert wide['params'][n] == pytest.approx(narrow['params'][n], rel=1e-3)
        assert wide['stat90'][n] == pytest.approx(narrow['stat90'][n], rel=0.05), n


def test_active_bound_tol_wide_positive_range():
    from ellipsometry.core.fitter import active_bound_tol
    lo, hi = 1e-9, 1000.0
    assert 1.1142e-4 - lo > active_bound_tol(1.1142e-4, lo, hi)['lo']      # 一般 ρ 不算停在下限
    assert 1.00001e-9 - lo <= active_bound_tol(1.00001e-9, lo, hi)['lo']   # 真的貼著下限
    # 原本的行為不變：上限 10 停在 9.999977、下限 0 最多 1e-3
    assert 10 - 9.999977 <= active_bound_tol(9.999977, 0.0001, 10)['hi']
    assert active_bound_tol(5e-4, 0.0, 1e4)['lo'] == 1e-3
