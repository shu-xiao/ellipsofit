"""webapp/desktop.py 真正啟動的煙霧測試（CI test.yml 用）

test_desktop_smoke.py 在同一個行程裡組 HTTP 伺服器；這裡改成照使用者的方式跑
`python webapp/desktop.py --no-browser`，確認：
- 指令列啟動成功、印出網址；
- 沒有 token（或 token 錯）的 API 請求一律 403；
- /jsmat.json 材料表可讀；
- 開一個計算子程序，算一次材料 n,k（material_nk，Si @ 600 nm）；
- 收到 Ctrl+C（SIGINT）後主程式結束，計算子程序也一起結束，不留殘餘行程。

只在 Linux/macOS 跑（Windows 的 SIGINT 行為不同；CI 是 ubuntu）。
"""
from __future__ import annotations

import http.client
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(sys.platform.startswith('win'), reason='SIGINT 關閉流程只在 POSIX 測')


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def _req(port, method, path, headers=None, body=None):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=20)
    try:
        hdrs = dict(headers or {})
        payload = None
        if body is not None:
            payload = json.dumps(body).encode('utf-8')
            hdrs['Content-Type'] = 'application/json'
        conn.request(method, path, body=payload, headers=hdrs)
        r = conn.getresponse()
        return r.status, r.read()
    finally:
        conn.close()


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # 已結束但還沒被收屍的 zombie 不算活著
    try:
        stat = Path(f'/proc/{pid}/stat').read_text(encoding='utf-8')
        return stat.rsplit(')', 1)[1].split()[0] != 'Z'
    except OSError:
        return True


def _sse_until(resp, pred, timeout=60.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        line = resp.fp.readline()
        if not line:
            break
        s = line.decode('utf-8', 'replace').strip()
        if s.startswith('data:'):
            m = json.loads(s[5:].strip())
            if pred(m):
                return m
    raise TimeoutError('SSE 逾時')


def test_desktop_cli_launch_compute_and_clean_shutdown(tmp_path):
    port = _free_port()
    env = dict(os.environ, PYTHONUNBUFFERED='1')
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / 'webapp' / 'desktop.py'), '--no-browser',
         '--port', str(port), '--data-dir', str(tmp_path / 'data')],
        cwd=str(tmp_path), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    backend_pid = None
    try:
        # 1. 等它印出網址（desktop.py 被占用時會往後找 port，以印出的為準）
        url_line = ''
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            line = proc.stdout.readline()
            if not line:
                break
            if 'http://127.0.0.1:' in line:
                url_line = line
                break
        assert url_line, f'desktop.py 沒有印出網址，結束碼 {proc.poll()}'
        port = int(re.search(r'127\.0\.0\.1:(\d+)', url_line).group(1))

        code, page = _req(port, 'GET', '/')
        assert code == 200
        token = re.search(r"const EF_TOKEN = '([^']+)'", page.decode('utf-8')).group(1)
        auth = {'X-EF-Token': token}

        # 2. 沒 token / 錯 token 一律 403
        assert _req(port, 'GET', '/api/db')[0] == 403
        assert _req(port, 'GET', '/api/db?token=wrong')[0] == 403
        assert _req(port, 'POST', '/api/start', body={})[0] == 403
        assert _req(port, 'POST', '/api/start', headers={'X-EF-Token': 'wrong'}, body={})[0] == 403

        # 3. 材料表
        code, body = _req(port, 'GET', '/jsmat.json')
        assert code == 200 and 'Si' in json.loads(body)

        # 4. 計算子程序：算 Si 在 600 nm 的 n,k
        code, body = _req(port, 'POST', '/api/start', headers=auth, body={})
        assert code == 200
        gen = json.loads(body)['gen']
        sse = http.client.HTTPConnection('127.0.0.1', port, timeout=60)
        sse.request('GET', f'/api/events?gen={gen}&token={token}')
        resp = sse.getresponse()
        assert resp.status == 200
        _sse_until(resp, lambda m: m.get('type') == 'ready')
        kids = subprocess.run(['pgrep', '-P', str(proc.pid)], capture_output=True, text=True).stdout.split()
        worker_kids = [
            int(k) for k in kids
            if 'resource_tracker' not in subprocess.run(
                ['ps', '-o', 'args=', '-p', k], capture_output=True, text=True
            ).stdout
        ]
        assert worker_kids, f'找不到計算子程序（kids={kids}）'
        backend_pid = worker_kids[0]

        code, _ = _req(port, 'POST', '/api/msg', headers=auth,
                       body={'gen': gen, 'msg': {'id': 7, 'cmd': 'material_nk', 'args': ['"Si"', '[600]']}})
        assert code == 200
        m = _sse_until(resp, lambda m: m.get('id') == 7)
        assert m['type'] == 'result', m
        nk = m['data'] if isinstance(m['data'], dict) else json.loads(m['data'])
        assert 3.8 < nk['n'][0] < 4.1 and 0 <= nk['k'][0] < 0.1, nk
        sse.close()

        # 5. Ctrl+C：主程式與計算子程序都要結束
        proc.send_signal(signal.SIGINT)
        proc.wait(timeout=20)
        deadline = time.monotonic() + 10
        while _alive(backend_pid) and time.monotonic() < deadline:
            time.sleep(0.2)
        assert not _alive(backend_pid), f'計算子程序 {backend_pid} 沒有結束'
        with socket.socket() as s:          # port 已釋放
            assert s.connect_ex(('127.0.0.1', port)) != 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(5)
        if backend_pid and _alive(backend_pid):
            os.kill(backend_pid, signal.SIGKILL)
