"""審查 P2 第 2 組（15–16）回歸測試：非物理輸入、桌面伺服器殘留與非 ASCII token"""
import http.client
import json
import shutil
import subprocess
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / 'webapp'
for _p in (str(ROOT), str(WEB)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ellipsometry.core.dispersion import MaterialLibrary  # noqa: E402
from ellipsometry.core.tmm_calc import Layer, calculate  # noqa: E402


# ---- 15：負厚度、NaN 厚度不能默默算出 Ψ/Δ ----

@pytest.mark.parametrize('thk', [-800.0, -1e-9, float('nan')])
def test_layer_rejects_negative_or_nan_thickness(thk):
    with pytest.raises(ValueError, match='厚度'):
        Layer('Au', MaterialLibrary.get('Au'), thk)


def test_layer_accepts_zero_and_infinite_thickness_and_zero_equals_bare():
    air, si = MaterialLibrary.get('air'), MaterialLibrary.get('Si')
    wl = np.array([500.0, 800.0])
    bare = calculate([Layer('air', air, np.inf), Layer('Si', si, np.inf)], wl, [70.0])
    zero = calculate([Layer('air', air, np.inf), Layer('Au', MaterialLibrary.get('Au'), 0.0),
                      Layer('Si', si, np.inf)], wl, [70.0])
    assert np.allclose(bare.psi, zero.psi, atol=1e-10) and np.allclose(bare.delta, zero.delta, atol=1e-10)


def test_build_params_clamps_negative_thickness_lower_bound():
    from ellipsometry.core.fitter import build_lmfit_parameters as build_params
    cfg = {'layers': [{'material': 'air', 'thickness': 'infinite'},
                      {'material': 'Au', 'thickness': 20.0, 'fit_thickness': True, 'thickness_bounds': [-50, 100]},
                      {'material': 'Si', 'thickness': 'infinite'}]}
    params, _ = build_params(cfg)
    assert params['L1__thickness'].min == 0.0 and params['L1__thickness'].max == 100.0


@pytest.mark.skipif(shutil.which('node') is None, reason='需要 node')
def test_js_core_rejects_negative_thickness_like_python():
    src = (WEB / 'core.js').read_text(encoding='utf-8')
    i = src.index('function toLayers(cfg)')
    j = src.index('\nfunction ', i + 10)
    script = src[i:j] + r"""
const res = [];
for (const t of [-5, 'abc', 0, 10, 'infinite']) {
  try { toLayers({layers: [{name: 'f', material: 'Si', thickness: t}]}); res.push('ok'); }
  catch (e) { res.push(/厚度/.test(e.message) ? 'err' : 'other'); }
}
console.log(JSON.stringify(res));
"""
    r = subprocess.run(['node', '-e', script], capture_output=True, text=True, encoding='utf-8', timeout=30)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == ['err', 'err', 'ok', 'ok', 'ok']


def _depol_fitter():
    from ellipsometry.core.fitter import Fitter
    from ellipsometry.core.io import EllipsometryData
    wl = np.linspace(400, 800, 5)
    psi = np.full((5, 1), 20.0)
    delta = np.full((5, 1), 120.0)
    depol = np.array([[1.0], [2.0], [np.nan], [1.5], [1.0]])
    data = EllipsometryData(wavelength=wl, angles=[70.0], psi=psi, delta=delta, depol=depol)
    cfg = {'layers': [{'material': 'air', 'thickness': 'infinite'},
                      {'material': 'Si', 'thickness': 'infinite'}]}
    return Fitter(cfg, data)


def test_depol_residual_keeps_nan_model_values_visible():
    f = _depol_fitter()
    model = np.array([[0.01], [np.nan], [0.03], [0.015], [0.01]])
    r = f._depol_residual(model).ravel()
    assert r[2] == 0.0                 # 資料 NaN 的點：不計
    assert np.isnan(r[1])              # 模型 NaN、資料有值：不能當成殘差 0
    assert np.allclose(r[[0, 3, 4]], 0.0)


# ---- 16：桌面伺服器：非 ASCII token、閒置自動結束 ----

def _server(tmp_path):
    import desktop
    app = desktop.App(tmp_path)

    class _H(desktop.BaseHTTPRequestHandler):
        pass

    srv = ThreadingHTTPServer(('127.0.0.1', 0), _H)
    port = srv.server_address[1]
    srv.RequestHandlerClass = desktop.make_handler(app, port)
    srv.daemon_threads = True
    return desktop, app, srv, port


def _get(port, path, headers=None):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    h = {'Host': f'127.0.0.1:{port}'}
    h.update(headers or {})
    conn.putrequest('GET', path, skip_host=True)
    for k, v in h.items():
        conn.putheader(k, v.encode('latin-1') if isinstance(v, str) else v)
    conn.endheaders()
    r = conn.getresponse()
    body = r.read()
    conn.close()
    return r.status, body


def test_non_ascii_token_gets_403_not_crash(tmp_path):
    desktop, app, srv, port = _server(tmp_path)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        assert _get(port, '/api/ping', {'X-EF-Token': 'é' * 8})[0] == 403
        assert _get(port, '/api/ping?token=%E4%B8%AD%E6%96%87')[0] == 403
        assert app.last_seen is None                      # 被拒的請求不算頁面報到
        code, body = _get(port, f'/api/ping?token={app.token}')
        assert code == 200 and json.loads(body) == {'ok': True}
        assert app.last_seen is not None
    finally:
        srv.shutdown()
        srv.server_close()


def test_idle_expired_rules(tmp_path):
    import desktop
    app = desktop.App(tmp_path)
    t0 = app.t_start
    assert not app.idle_expired(60, 600, now=t0 + 300)    # 還沒有頁面連上、仍在寬限期
    assert app.idle_expired(60, 600, now=t0 + 601)
    app.last_seen = t0 + 10
    assert not app.idle_expired(60, 600, now=t0 + 69)
    assert app.idle_expired(60, 600, now=t0 + 71)
    app.stream_opened()                                    # 計算中、事件串流開著就不結束
    assert not app.idle_expired(60, 600, now=app.last_seen + 1e6)
    app.stream_closed()
    assert app.active_streams == 0


def test_watch_idle_shuts_server_down(tmp_path):
    desktop, app, srv, port = _server(tmp_path)
    app.last_seen = time.monotonic() - 10
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    w = threading.Thread(target=desktop.watch_idle, args=(app, srv, 1.0, 600.0, 0.05), daemon=True)
    w.start()
    th.join(timeout=10)
    srv.server_close()
    assert not th.is_alive(), '閒置後伺服器應自動結束'


@pytest.mark.parametrize('bundled', [False, True])
def test_main_starts_idle_watchdog_only_for_system_browser(tmp_path, monkeypatch, bundled):
    import socket
    import desktop
    with socket.socket() as so:
        so.bind(('127.0.0.1', 0))
        port = so.getsockname()[1]
    calls = []

    def fake_watch(app, srv, idle_s, *a):
        calls.append(idle_s)
        threading.Timer(0.2, srv.shutdown).start()

    def fake_bundled(chrome, url, data_dir, srv):
        threading.Timer(0.2, srv.shutdown).start()

    monkeypatch.setattr(desktop, 'watch_idle', fake_watch)
    monkeypatch.setattr(desktop, 'open_browser', lambda url: None)
    monkeypatch.setattr(desktop, 'launch_bundled_browser', fake_bundled)
    monkeypatch.setattr(desktop, 'find_bundled_browser', lambda: (tmp_path / 'chrome.exe') if bundled else None)
    monkeypatch.setattr(desktop, '_ensure_stdio', lambda p: None)
    th = threading.Thread(target=desktop.main,
                          args=(['--port', str(port), '--data-dir', str(tmp_path), '--idle-exit', '42'],), daemon=True)
    th.start()
    th.join(timeout=20)
    assert not th.is_alive()
    assert calls == ([] if bundled else [42.0])


def test_page_sends_heartbeat():
    import desktop
    assert "fetch('/api/ping?token=' + EF_TOKEN" in desktop.ADAPTER
