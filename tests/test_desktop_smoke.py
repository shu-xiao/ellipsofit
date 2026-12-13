"""webapp/desktop.py 輕量端對端煙霧測試（CI test.yml 用）

啟動本機 ThreadingHTTPServer（隨機埠、只聽 127.0.0.1），驗證：
- 首頁 HTML 與靜態資產（/core.js、/jsmat.json）
- Host 與 X-EF-Token 安全檢查（無效請求一律 403）
- /api/db 讀寫持久化
- /api/start → /api/events (SSE) → /api/msg (materials / 非法指令拒絕) → /api/stop 完整生命週期與子程序清理
"""
from __future__ import annotations

import http.client
import json
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / 'webapp'
if str(WEB) not in sys.path:
    sys.path.insert(0, str(WEB))


def _req(port: int, method: str, path: str, headers=None, body=None):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=15)
    try:
        hdrs = dict(headers or {})
        payload = None
        if body is not None:
            payload = json.dumps(body).encode('utf-8')
            hdrs.setdefault('Content-Type', 'application/json')
        conn.request(method, path, body=payload, headers=hdrs)
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, data, resp.getheader('Content-Type', '')
    finally:
        conn.close()


def _read_sse_until(resp, predicate, timeout: float = 15.0):
    """從已連線的 SSE response 逐行讀取事件，直到 predicate(event_name, payload) 成立"""
    deadline = time.monotonic() + timeout
    ev_name = 'message'
    events = []
    while time.monotonic() < deadline:
        line = resp.fp.readline()
        if not line:
            break
        s = line.decode('utf-8', errors='replace').rstrip('\r\n')
        if not s:
            ev_name = 'message'
            continue
        if s.startswith(':'):
            continue
        if s.startswith('event:'):
            ev_name = s.split(':', 1)[1].strip()
        elif s.startswith('data:'):
            payload = json.loads(s.split(':', 1)[1].strip())
            events.append((ev_name, payload))
            if predicate(ev_name, payload):
                return events
    raise TimeoutError(f'SSE 逾時未收到預期事件，已收到：{events}')


def test_desktop_http_and_worker_smoke(tmp_path):
    import desktop

    app = desktop.App(tmp_path)

    class _PlaceholderHandler(desktop.BaseHTTPRequestHandler):
        pass

    srv = ThreadingHTTPServer(('127.0.0.1', 0), _PlaceholderHandler)
    port = srv.server_address[1]
    srv.RequestHandlerClass = desktop.make_handler(app, port)
    srv.daemon_threads = True
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    auth = {'X-EF-Token': app.token}
    try:
        # 1. 首頁與靜態檔
        code, body, ctype = _req(port, 'GET', '/')
        assert code == 200 and 'text/html' in ctype
        html = body.decode('utf-8')
        assert 'window.EF_LOCAL = true' in html
        assert app.token in html

        code, body, _ = _req(port, 'GET', '/core.js')
        assert code == 200 and b'EFCore' in body

        code, body, _ = _req(port, 'GET', '/jsmat.json')
        assert code == 200
        jsmat = json.loads(body)
        assert 'Si' in jsmat and 'Al2O3' in jsmat

        # 2. 安全防護：無 token、錯 token、偽造 Host 一律 403
        assert _req(port, 'GET', '/api/db')[0] == 403
        assert _req(port, 'POST', '/api/start', headers={'X-EF-Token': 'wrong'}, body={})[0] == 403
        assert _req(port, 'GET', '/', headers={'Host': 'evil.example'})[0] == 403

        # 3. /api/db 讀寫與落盤
        code, body, _ = _req(port, 'GET', f'/api/db?token={app.token}')
        assert code == 200
        assert json.loads(body)['db'] == {'fits': {}, 'presets': {}}

        sample_db = {'fits': {'f1': {'mse': 1.2}}, 'presets': {'p1': {'layers': []}}}
        code, body, _ = _req(port, 'POST', '/api/db', headers=auth, body=sample_db)
        assert code == 200 and json.loads(body)['ok'] is True
        code, body, _ = _req(port, 'GET', f'/api/db?token={app.token}')
        assert json.loads(body)['db'] == sample_db
        assert (tmp_path / 'records.json').exists()

        # 4. 子程序生命週期：/api/start → SSE ready → /api/msg → /api/stop
        code, body, _ = _req(port, 'POST', '/api/start', headers=auth, body={})
        assert code == 200
        gen = json.loads(body)['gen']
        backend = app.backends[gen]

        sse_conn = http.client.HTTPConnection('127.0.0.1', port, timeout=15)
        try:
            sse_conn.request('GET', f'/api/events?gen={gen}&token={app.token}')
            sse_resp = sse_conn.getresponse()
            assert sse_resp.status == 200

            evs = _read_sse_until(sse_resp, lambda ev, m: m.get('type') == 'ready')
            ready_msg = evs[-1][1]
            assert 'Si' in ready_msg['materials']

            # 允許的指令
            code, _, _ = _req(port, 'POST', '/api/msg', headers=auth,
                              body={'gen': gen, 'msg': {'id': 1, 'cmd': 'materials', 'args': []}})
            assert code == 200
            evs = _read_sse_until(sse_resp, lambda ev, m: m.get('id') == 1)
            assert evs[-1][1]['type'] == 'result'
            assert 'Al2O3' in evs[-1][1]['data']

            # 不允許的指令必須回報 error
            code, _, _ = _req(port, 'POST', '/api/msg', headers=auth,
                              body={'gen': gen, 'msg': {'id': 2, 'cmd': 'not_allowed', 'args': []}})
            assert code == 200
            evs = _read_sse_until(sse_resp, lambda ev, m: m.get('id') == 2)
            assert evs[-1][1]['type'] == 'error'

            # 停止子程序並確認 SSE 結束與行程退出
            code, body, _ = _req(port, 'POST', '/api/stop', headers=auth, body={'gen': gen})
            assert code == 200 and json.loads(body)['ok'] is True
            _read_sse_until(sse_resp, lambda ev, m: ev == 'end')
            assert not backend.proc.is_alive()
        finally:
            sse_conn.close()
    finally:
        for b in list(app.backends.values()):
            b.stop()
        srv.shutdown()
        srv.server_close()
