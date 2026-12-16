"""審查 P2 第 5 組（21–22）：把只比對原始碼字串的測試換成跑得起來的行為測試，
並給擬合測試加上便宜的物理檢查。

- 桌面伺服器：真的開一個 127.0.0.1 伺服器，檢查回應標頭、外來 Origin / Host 被擋
- 桌面計算子程序：真的送一個帶 ../ 和開頭點的檔名，檢查存檔位置
- worker.js：抽出上傳那段，用假的 FS 跑，檢查檔名清理與舊檔清掉
- index.html：抽出 AI 金鑰存取和 arrMin/arrMax，用 node 跑
- 擬合：擬合完的模型 R、T 在 0–1、R+T ≤ 1、各層 k ≥ 0、Ψ 在 0–90°
"""
from __future__ import annotations

import http.client
import json
import re
import shutil
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer
from multiprocessing import Pipe
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
WEBAPP = ROOT / 'webapp'
sys.path[:0] = [str(ROOT), str(WEBAPP)]


# ---------------------------------------------------------------- 桌面伺服器

def _server(tmp_path):
    import desktop
    app = desktop.App(tmp_path)

    class _H(desktop.BaseHTTPRequestHandler):
        pass

    srv = ThreadingHTTPServer(('127.0.0.1', 0), _H)
    port = srv.server_address[1]
    srv.RequestHandlerClass = desktop.make_handler(app, port)
    srv.daemon_threads = True
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return app, srv, port


def _req(port, path, headers=None, method='GET', body=b''):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    h = {'Host': f'127.0.0.1:{port}'}
    if method == 'POST':
        h['Content-Length'] = str(len(body))
    h.update(headers or {})
    conn.putrequest(method, path, skip_host=True)
    for k, v in h.items():
        conn.putheader(k, v)
    conn.endheaders(body if method == 'POST' else None)
    r = conn.getresponse()
    r.read()
    hdrs = {k.lower(): v for k, v in r.getheaders()}
    conn.close()
    return r.status, hdrs


def test_desktop_responses_carry_security_headers_and_reject_foreign_origin(tmp_path):
    app, srv, port = _server(tmp_path)
    try:
        code, h = _req(port, f'/api/ping?token={app.token}')
        assert code == 200
        assert h.get('x-frame-options') == 'DENY'
        assert h.get('x-content-type-options') == 'nosniff'
        assert h.get('cross-origin-resource-policy') == 'same-origin'
        assert _req(port, '/')[1].get('x-frame-options') == 'DENY'           # 頁面本身也帶
        # 外來 Host 一律 403；會改東西的 POST 另外擋外來 Origin（同源的照常處理）
        assert _req(port, f'/api/ping?token={app.token}', {'Host': f'evil.example:{port}'})[0] == 403
        tok = {'X-EF-Token': app.token, 'Content-Type': 'application/json'}
        post = lambda origin: _req(port, '/api/db', dict(tok, Origin=origin), 'POST', b'{}')[0]
        assert post(f'http://localhost:{port}') != 403
        assert post('http://evil.example') == 403
        assert post(f'http://127.0.0.1:{port + 1}') == 403
        assert post('null') == 403
    finally:
        srv.shutdown()
        srv.server_close()


def test_desktop_backend_upload_name_cannot_escape_or_hide(tmp_path):
    import base64
    import desktop
    up = tmp_path / 'up'
    up.mkdir()
    parent, child = Pipe()
    th = threading.Thread(target=desktop.backend_main, args=(child, str(up)), daemon=True)
    th.start()
    msgs = []
    while True:                      # 等 ready（或 fatal）
        m = parent.recv()
        msgs.append(m)
        if m.get('type') in ('ready', 'fatal'):
            break
    assert m['type'] == 'ready', m
    names = ['../../.evil.dat', '....hidden', '..', 'ok name.dat']
    paths = []
    for i, name in enumerate(names):
        parent.send({'id': i, 'cmd': 'upload', 'args': {'name': name, 'b64': base64.b64encode(b'x').decode()}})
        while True:
            m = parent.recv()
            if m.get('id') == i and m.get('type') in ('result', 'error'):
                break
        assert m['type'] == 'result', m
        paths.append(Path(m['data']))
    for p in paths:
        assert p.is_file()
        assert up.resolve() in p.resolve().parents            # 沒跑出上傳資料夾
        assert not p.name.startswith('.')                     # 沒有隱藏檔、沒有 ..
        assert '/' not in p.name and '\\' not in p.name
    parent.close()
    th.join(timeout=10)
    assert paths[2].name == 'file'                            # 只剩點的名字 → 'file'
    assert paths[3].name == 'ok_name.dat'


# ---------------------------------------------------------------- node 抽函式

def _node():
    node = shutil.which('node')
    if not node:
        pytest.skip('node not installed')
    return node


def _run_node(script):
    p = subprocess.run([_node(), '-e', script], cwd=str(ROOT), capture_output=True, text=True, encoding='utf-8', check=True)
    return json.loads(p.stdout)


def test_worker_js_upload_sanitizes_names_and_drops_old_files():
    src = (WEBAPP / 'worker.js').read_text(encoding='utf-8')
    i = src.index("if (cmd === 'upload')")
    j = src.index('\n    }', i)
    block = src[i:j + len('\n    }')]
    script = r"""
const vm = require('vm');
const files = new Map(), dirs = new Set();
const py = {FS: {
  mkdir(d) { dirs.add(d); }, mkdirTree(d) { dirs.add(d); },
  writeFile(p, b) { files.set(p, b.length); },
  unlink(p) { if (!files.delete(p)) throw new Error('no file'); },
  rmdir(d) { dirs.delete(d); },
  analyzePath(p) { return {exists: files.has(p) || dirs.has(p)}; },
}};
const out = [];
const ctx = {py, uploadSeq: 0, uploadHistory: [], out, Uint8Array, String, Date, Math, JSON, Error};
const BLOCK = %s;
const fn = new vm.Script('(function(cmd, args, id){ ' + BLOCK + ' })');
const f = fn.runInNewContext(Object.assign(ctx, {
  postMessage: (m) => out.push(m), self: {postMessage: (m) => out.push(m)},
}));
const names = ['../../.evil.dat', '....hidden', '..', 'a b.dat'];
const got = [];
for (let n = 0; n < 30; n++) {
  const before = new Set(files.keys());
  try { f('upload', {name: names[n %% names.length], bytes: [1, 2]}, n); } catch (e) { got.push('ERR ' + e.message); continue; }
  const added = [...files.keys()].filter((k) => !before.has(k));
  got.push(added[0] || null);
}
console.log(JSON.stringify({got, nFiles: files.size}));
""" % json.dumps(block)
    res = _run_node(script)
    got = res['got']
    assert all(g and not g.startswith('ERR') for g in got), got
    for g in got:
        base = g.rsplit('/', 1)[-1]
        assert not base.startswith('.') and base != ''
        assert '..' not in g.split('/')
    assert got[2].rsplit('/', 1)[-1] == 'file'
    assert res['nFiles'] <= 24                        # 舊上傳會被清掉，不會一直累積


def _extract_fn(html, name):
    m = re.search(r'function %s\([^)]*\)\s*\{[\s\S]*?\n\}' % re.escape(name), html)
    assert m, name
    return m.group(0)


def test_ai_key_lives_only_in_session_storage():
    html = (WEBAPP / 'index.html').read_text(encoding='utf-8')
    load_src = re.search(r'function load\(k\)\{.*\}', html).group(0)
    defaults = re.search(r'const AI_DEFAULTS = \{[\s\S]*?\n\};', html).group(0)
    code = '\n'.join([load_src, defaults, _extract_fn(html, 'getAiCfg'), _extract_fn(html, 'saveAiCfg')])
    script = r"""
const vm = require('vm');
function store() { const m = new Map(); return {getItem: (k) => m.has(k) ? m.get(k) : null,
  setItem: (k, v) => m.set(k, String(v)), removeItem: (k) => m.delete(k), dump: () => Object.fromEntries(m)}; }
const localStorage = store(), sessionStorage = store();
const ctx = {localStorage, sessionStorage, JSON, String};
vm.runInNewContext(%s + '\nthis.getAiCfg = getAiCfg; this.saveAiCfg = saveAiCfg;', ctx);
ctx.saveAiCfg({provider: 'openai', key: '  sk-test  ', model: 'gpt-4o'});
const afterSave = {local: localStorage.dump(), session: sessionStorage.dump(), cfg: ctx.getAiCfg()};
ctx.saveAiCfg({provider: 'openai', key: ''});
const afterClear = {local: localStorage.dump(), session: sessionStorage.dump()};
// 舊版把金鑰明文存在 localStorage：讀一次就搬進 sessionStorage 並從 localStorage 拿掉
localStorage.setItem('ef_ai_cfg', JSON.stringify({provider: 'gemini', key: 'AIzaOLD', model: ''}));
const migrated = ctx.getAiCfg();
const afterMigrate = {local: localStorage.dump(), session: sessionStorage.dump()};
console.log(JSON.stringify({afterSave, afterClear, migrated, afterMigrate}));
""" % json.dumps(code)
    r = _run_node(script)
    assert r['afterSave']['session'] == {'ef_ai_key': 'sk-test'}
    assert 'sk-test' not in json.dumps(r['afterSave']['local'])
    assert r['afterSave']['cfg'] == {'provider': 'openai', 'key': 'sk-test', 'model': 'gpt-4o'}
    assert r['afterClear'] == {'local': {}, 'session': {}}
    assert r['migrated']['key'] == 'AIzaOLD'
    assert r['afterMigrate']['session'] == {'ef_ai_key': 'AIzaOLD'}
    assert 'AIzaOLD' not in json.dumps(r['afterMigrate']['local'])


def test_arr_min_max_handle_large_arrays():
    html = (WEBAPP / 'index.html').read_text(encoding='utf-8')
    code = '\n'.join(re.search(r'const %s = .*;' % n, html).group(0) for n in ('arrMin', 'arrMax'))
    script = r"""
const vm = require('vm');
const ctx = {Infinity};
vm.runInNewContext(%s + '\nthis.arrMin = arrMin; this.arrMax = arrMax;', ctx);
const big = Float64Array.from({length: 600000}, (_, i) => Math.sin(i) * 3);
console.log(JSON.stringify({mn: ctx.arrMin(big), mx: ctx.arrMax(big), small: [ctx.arrMin([3, -1, 2]), ctx.arrMax([3, -1, 2])]}));
""" % json.dumps(code)
    r = _run_node(script)
    assert r['small'] == [-1, 3]
    assert -3.0 <= r['mn'] < -2.99 and 2.99 < r['mx'] <= 3.0


# ---------------------------------------------------------------- 擬合結果的物理檢查

def assert_physical_stack(layers, wl, aoi=70.0):
    """擬合完的模型要守物理：各層 k ≥ 0（被動）、R、T 在 0–1、R + T ≤ 1、Ψ 在 0–90°"""
    from ellipsometry.core.tmm_calc import calculate
    for ly in layers:
        eps = ly.material.epsilon(wl)       # 看 ε 本身：n_complex 會把 ε2 < 0 取共軛蓋掉
        assert np.all(np.isfinite(eps)), ly.name
        assert np.all(eps.imag >= -1e-9), f'{ly.name} ε2 < 0'
    r = calculate(layers, wl, [aoi], compute_transmission=True, compute_R=True, T_aoi_deg=aoi)
    R = r.R_unp[:, 0]
    assert np.all((r.psi >= 0) & (r.psi <= 90))
    assert np.all((R >= 0) & (R <= 1 + 1e-12))
    assert np.all((r.T >= 0) & (r.T <= 1 + 1e-12))
    assert np.all(R + r.T <= 1 + 1e-9)
    assert np.all(r.S_pp <= 1 + 1e-12) and np.all(r.S_ss <= 1 + 1e-12)


def test_fitted_metal_film_model_stays_physical():
    from ellipsometry.core.dispersion import Constant, Drude
    from ellipsometry.core.fitter import Fitter
    from ellipsometry.core.io import EllipsometryData
    from ellipsometry.core.tmm_calc import Layer, calculate

    wl = np.linspace(300.0, 2000.0, 60)
    true = [
        Layer('air', Constant(1.0, 0.0), np.inf, coherent=False),
        Layer('film', Drude(eps_inf=1.0, omega_p=8.0, gamma=0.12), 18.0, coherent=True),
        Layer('sub', Constant(1.5, 0.0), np.inf, coherent=False),
    ]
    sim = calculate(true, wl, [65.0, 75.0], compute_transmission=False)
    data = EllipsometryData(wavelength=wl, angles=[65.0, 75.0], psi=sim.psi.copy(), delta=sim.delta.copy())
    cfg = {'layers': [
        {'name': 'air', 'material': 'air', 'thickness': 'infinite', 'coherent': False},
        {'name': 'film', 'material': {'model': 'drude', 'params': {'eps_inf': 1.0, 'omega_p': 7.5, 'gamma': 0.12},
                                      'fit': ['omega_p']},
         'thickness': 16.0, 'coherent': True, 'fit_thickness': True},
        {'name': 'sub', 'material': {'model': 'constant', 'params': {'n': 1.5, 'k': 0.0}},
         'thickness': 'infinite', 'coherent': False},
    ]}
    res = Fitter(cfg, data).fit(verbose=False)
    assert res.success
    assert abs(res.params['L1__thickness'] - 18.0) < 0.05
    assert abs(res.params['L1__omega_p'] - 8.0) < 0.01
    assert all(np.isfinite(v) for v in res.params.values())
    assert all(s is None or s >= 0 for s in res.params_stderr.values())
    assert_physical_stack(res.layers, wl)


def test_physical_stack_check_catches_gain_medium():
    """反向檢查：k < 0 的模型要被抓到（避免上面的檢查形同虛設）"""
    from ellipsometry.core.dispersion import Constant
    from ellipsometry.core.tmm_calc import Layer
    wl = np.linspace(400.0, 800.0, 5)
    bad = [
        Layer('air', Constant(1.0, 0.0), np.inf, coherent=False),
        Layer('gain', Constant(2.0, -0.5), 50.0, coherent=True),
        Layer('sub', Constant(1.5, 0.0), np.inf, coherent=False),
    ]
    with pytest.raises(AssertionError, match='ε2 < 0'):
        assert_physical_stack(bad, wl)


