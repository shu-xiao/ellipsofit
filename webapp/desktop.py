"""
ellipsofit 電腦版：同一份網頁介面，計算改用本機 Python（不需要 Pyodide、不需要網路下載 Python）。

    python webapp/desktop.py            # 開瀏覽器到 http://127.0.0.1:8765
    python webapp/desktop.py --port 9000 --no-browser

Windows 原生 Python、WSL、Linux、macOS 都可以跑。只聽 127.0.0.1，別台電腦連不到。

- 計算核心：ellipsometry.core + webapp/webapi.py，和網頁版（Pyodide）是同一份程式
- 介面：webapp/index.html 經 make_standalone.transform()，和 GitHub Pages 版相同
- 擬合紀錄、材料預設：存在 ~/.ellipsofit/records.json（可用 --data-dir 改位置）
- 「停止」會結束計算用的子程序並重新啟動，和網頁版一樣
"""
from __future__ import annotations

import argparse
import base64
import json
import multiprocessing as mp
import os
import queue
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# 頁面可以呼叫的 webapi 函式（其他名稱一律拒絕）
ALLOWED = {'materials', 'register_material', 'load_reflection', 'load_transmission',
           'clear_transmission', 'simulate', 'fit', 'material_nk', 'material_eps', 'staged',
           'load_sample', 'remove_sample', 'multi_fit', 'generate', 'quick', 'quick_extra', 'advanced',
           'load_reflection_split'}
MAX_BODY_BYTES = 64 * 1024 * 1024


def _ensure_stdio(log_path: Path | None = None):
    """pythonw.exe 無主控台時 sys.stdout / sys.stderr 為 None，補導向避免 print() 報錯"""
    if sys.stdout is not None and sys.stderr is not None:
        return
    stream = None
    if log_path is not None:
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            stream = open(log_path, 'a', encoding='utf-8', buffering=1)
        except OSError:
            stream = None
    if stream is None:
        stream = open(os.devnull, 'w', encoding='utf-8')
    if sys.stdout is None:
        sys.stdout = stream
    if sys.stderr is None:
        sys.stderr = stream


# ---------------------------------------------------------------------------
# 計算子程序：對應網頁版的 worker.js
# ---------------------------------------------------------------------------
def _assert_in_upload_dir(path_str: str, upload_dir: str) -> str:
    """確保讀檔 RPC 的目標路徑位於該次工作階段的 upload_dir 內，阻擋任意本機讀檔。"""
    base = os.path.realpath(upload_dir)
    target = os.path.realpath(str(path_str))
    try:
        inside = os.path.commonpath([base, target]) == base
    except ValueError:
        inside = False
    if not inside or target == base:
        raise PermissionError('不允許讀取上傳目錄以外的檔案')
    return target


def backend_main(conn, upload_dir: str | None = None):
    _ensure_stdio()
    sys.path[:0] = [str(ROOT), str(HERE)]
    send = conn.send
    if upload_dir is None:
        upload_dir = tempfile.mkdtemp(prefix='ellipsofit_')
    try:
        send({'type': 'status', 'text': '載入 ellipsofit', 'step': 3})
        import webapi
        send({'type': 'ready', 'materials': json.loads(webapi.materials())})
    except Exception as e:  # noqa: BLE001
        send({'type': 'fatal', 'error': f'{type(e).__name__}: {e}'})
        shutil.rmtree(upload_dir, ignore_errors=True)
        return
    upload_seq = 0
    try:
        while True:
            try:
                m = conn.recv()
            except EOFError:
                return
            mid, cmd, args = m.get('id'), m.get('cmd'), m.get('args')
            try:
                progress = lambda s, mid=mid: send({'type': 'progress', 'id': mid, 'data': json.loads(s)})
                if cmd == 'upload':
                    upload_seq += 1
                    sub = os.path.join(upload_dir, f'u{upload_seq}')
                    os.makedirs(sub, exist_ok=True)
                    name = re.sub(r'[^\w.\-]', '_', str(args['name'])).lstrip('.')[:120] or 'file'
                    path = os.path.join(sub, name)
                    with open(path, 'wb') as f:
                        f.write(base64.b64decode(args['b64']))
                    send({'type': 'result', 'id': mid, 'data': path})
                    continue
                if cmd not in ALLOWED:
                    raise ValueError(f'不支援的指令：{cmd}')
                # 強制檢查所有會讀取本機檔案路徑的 RPC 參數
                if cmd in ('load_reflection', 'load_transmission') and args:
                    _assert_in_upload_dir(args[0], upload_dir)
                elif cmd in ('register_material', 'load_sample') and args and len(args) >= 2:
                    _assert_in_upload_dir(args[1], upload_dir)
                elif cmd == 'load_reflection_split' and args:
                    for item in json.loads(args[0]):
                        if isinstance(item, dict) and 'path' in item:
                            _assert_in_upload_dir(item['path'], upload_dir)
                fn = getattr(webapi, cmd)
                if cmd in ('fit', 'multi_fit'):
                    out = fn(args['cfg'], progress)
                elif cmd in ('staged', 'quick', 'quick_extra'):
                    out = fn(args['cfg'], args['opts'], progress)
                elif cmd == 'advanced':
                    out = fn(args['kind'], args['cfg'], args['opts'], progress)
                else:
                    out = fn(*(args or []))
                send({'type': 'result', 'id': mid, 'data': json.loads(out) if isinstance(out, str) else out})
            except Exception as e:  # noqa: BLE001
                send({'type': 'error', 'id': mid, 'error': f'{type(e).__name__}: {e}',
                      'detail': traceback.format_exc()[-2000:]})
    finally:
        shutil.rmtree(upload_dir, ignore_errors=True)


class Backend:
    """一個計算子程序 + 它送出的訊息佇列"""

    def __init__(self, gen: int):
        self.gen = gen
        self.events: queue.Queue = queue.Queue()
        self.upload_dir = tempfile.mkdtemp(prefix='ellipsofit_')
        ctx = mp.get_context('spawn')
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=backend_main, args=(child, self.upload_dir), daemon=True)
        self.proc.start()
        child.close()
        self.lock = threading.Lock()
        self.closed = False
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        try:
            while True:
                self.events.put(self.conn.recv())
        except (EOFError, OSError):
            self.events.put(None)

    def send(self, msg) -> bool:
        with self.lock:
            if self.closed or not self.proc.is_alive():
                return False
            try:
                self.conn.send(msg)
                return True
            except (BrokenPipeError, EOFError, OSError, ValueError):
                return False

    def stop(self):
        with self.lock:
            self.closed = True
            if self.proc.is_alive():
                self.proc.terminate()
                self.proc.join(3)
                if self.proc.is_alive():
                    self.proc.kill()
                    self.proc.join(1)
            try:
                self.conn.close()
            except OSError:
                pass
            shutil.rmtree(self.upload_dir, ignore_errors=True)
        self.events.put(None)


# ---------------------------------------------------------------------------
# 頁面：index.html → 獨立版，再注入電腦版的轉接層
# ---------------------------------------------------------------------------
ADAPTER = r"""<script>
// 電腦版轉接層：EFLocalWorker 介面和 Web Worker 一樣（postMessage / onmessage / terminate），
// 計算交給本機 Python；EF_STORE 讓擬合紀錄存到本機檔案
window.EF_LOCAL = true;
// 包在 IIFE 裡：token 不放全域，頁面上其他腳本（含萬一被注入的）拿不到
(() => {
const EF_TOKEN = '__TOKEN__';
const efPost = (url, body) => fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json', 'X-EF-Token': EF_TOKEN}, body: JSON.stringify(body)});
function efB64(buf) { const u = new Uint8Array(buf); let s = ''; for (let i = 0; i < u.length; i += 0x8000) s += String.fromCharCode.apply(null, u.subarray(i, i + 0x8000)); return btoa(s); }
window.EFLocalWorker = class {
  constructor() {
    this.onmessage = null; this.onerror = null; this.alive = true;
    this.ready = efPost('/api/start', {}).then(r => {
      if (!r.ok) throw new Error('HTTP ' + r.status);
      return r.json();
    }).then(({gen}) => {
      this.gen = gen;
      if (!this.alive) { efPost('/api/stop', {gen}).catch(() => {}); return; }
      this.es = new EventSource(`/api/events?gen=${gen}&token=${EF_TOKEN}`);
      this.es.onmessage = (ev) => { if (this.alive && this.onmessage) this.onmessage({data: JSON.parse(ev.data)}); };
      this.es.onerror = () => { if (this.alive && this.onerror) this.onerror({message: '與本機計算程序連線中斷'}); };
      this.es.addEventListener('end', () => this.es.close());
    }).catch((e) => {
      if (this.alive && this.onerror) this.onerror({message: String(e && e.message || e)});
    });
    this._tx = this.ready;
  }
  postMessage(m) {
    if (!this.alive) return;
    if (m.cmd === 'upload') m = {id: m.id, cmd: 'upload', args: {name: m.args.name, b64: efB64(m.args.bytes)}};
    this._tx = this._tx.then(() => {
      if (!this.alive || this.gen == null) return;
      return efPost('/api/msg', {gen: this.gen, msg: m}).then((r) => {
        if (!r.ok && this.alive && this.onerror) {
          this.onerror({message: '傳送指令至本機計算程序失敗（HTTP ' + r.status + '）'});
        }
      });
    }).catch((e) => {
      if (this.alive && this.onerror) this.onerror({message: String(e && e.message || e)});
    });
  }
  terminate() {
    this.alive = false;
    if (this.es) this.es.close();
    this.ready.then(() => { if (this.gen != null) return efPost('/api/stop', {gen: this.gen}); }).catch(() => {});
  }
};
// 心跳：頁面開著就每 20 秒報到一次；伺服器在沒有頁面報到一段時間後自己結束（沒有內建 Chromium、無主控台時才不會殘留）
setInterval(() => { fetch('/api/ping?token=' + EF_TOKEN, {cache: 'no-store'}).catch(() => {}); }, 20000);
window.EF_STORE = (() => {
  let r = {db: {fits: {}, presets: {}}, path: ''};
  try {
    const x = new XMLHttpRequest(); x.open('GET', '/api/db?token=' + EF_TOKEN, false); x.send();
    if (x.status === 200) r = JSON.parse(x.responseText);
  } catch (e) { console.error('讀取本機資料庫失敗', e); }
  let cache = r.db || {fits: {}, presets: {}}; let writeQ = Promise.resolve();
  const reportErr = (msg) => {
    console.error(msg);
    const el = document.getElementById('dbNote');
    if (el) el.textContent = msg;
  };
  return {path: r.path || '', read: () => JSON.parse(JSON.stringify(cache)),
          write: (o) => {
            const snap = JSON.parse(JSON.stringify(o));
            cache = snap;
            writeQ = writeQ.then(() => efPost('/api/db', snap).then((res) => {
              if (!res.ok) reportErr('儲存本機紀錄失敗（HTTP ' + res.status + '）');
            })).catch((e) => reportErr('儲存本機紀錄失敗：' + (e && e.message || e)));
          }};
})();
})();
</script>
"""


def build_page(token: str) -> str:
    sys.path.insert(0, str(HERE))
    from make_standalone import transform
    html = (HERE / 'index.html').read_text(encoding='utf-8')
    demo = (HERE / 'demo_R.dat').read_text(encoding='utf-8').strip()
    demo_t = (HERE / 'demo_T.dat').read_text(encoding='utf-8').strip()
    html = transform(html.replace('__DEMO_T__', demo_t).replace('__DEMO__', demo))
    i = html.index('<script>', html.index('plotly'))
    return html[:i] + ADAPTER.replace('__TOKEN__', token) + html[i:]


# ---------------------------------------------------------------------------
# HTTP 伺服器（只聽 127.0.0.1）
# ---------------------------------------------------------------------------
class App:
    def __init__(self, data_dir: Path):
        self.token = secrets.token_urlsafe(24)
        self.page = build_page(self.token).encode('utf-8')
        self.db_path = data_dir / 'records.json'
        self.backends: dict[int, Backend] = {}
        self.gen = 0
        self.lock = threading.Lock()
        self._db_lock = threading.Lock()
        self._jsmat, self._jsmat_lock = None, threading.Lock()
        # 閒置偵測：最後一次收到頁面請求的時間、開著的事件串流數
        self.t_start = time.monotonic()
        self.last_seen = None
        self.active_streams = 0
        data_dir.mkdir(parents=True, exist_ok=True)

    def touch(self):
        self.last_seen = time.monotonic()

    def stream_opened(self):
        with self.lock:
            self.active_streams += 1
        self.touch()

    def stream_closed(self):
        with self.lock:
            self.active_streams = max(0, self.active_streams - 1)
        self.touch()

    def idle_expired(self, idle_s: float, startup_grace_s: float, now: float | None = None) -> bool:
        """頁面都關了（沒有事件串流、超過 idle_s 秒沒收到請求）→ True；
        從沒有頁面連上時，等 startup_grace_s 秒（瀏覽器可能開得慢）"""
        now = time.monotonic() if now is None else now
        if self.active_streams > 0:
            return False
        if self.last_seen is None:
            return now - self.t_start > startup_grace_s
        return now - self.last_seen > idle_s

    def jsmat(self) -> bytes:
        """JS 核心的材料表：用本機材料庫現算一次（含 data/ 下的 .mat）"""
        with self._jsmat_lock:
            if self._jsmat is None:
                sys.path[:0] = [str(ROOT), str(HERE)]
                from build_jsmat import table
                self._jsmat = json.dumps(table(), separators=(',', ':')).encode('utf-8')
            return self._jsmat

    def start(self) -> int:
        with self.lock:
            for b in self.backends.values():
                b.stop()
            self.backends.clear()
            self.gen += 1
            self.backends[self.gen] = Backend(self.gen)
            return self.gen

    def get_backend(self, gen):
        with self.lock:
            return self.backends.get(gen)

    def pop_backend(self, gen):
        with self.lock:
            return self.backends.pop(gen, None)

    def read_db(self):
        with self._db_lock:
            try:
                o = json.loads(self.db_path.read_text(encoding='utf-8'))
                if isinstance(o, dict) and isinstance(o.get('fits'), dict) and isinstance(o.get('presets'), dict):
                    return o
            except (OSError, ValueError):
                pass
            return {'fits': {}, 'presets': {}}

    def write_db(self, o):
        if not (isinstance(o, dict) and isinstance(o.get('fits'), dict) and isinstance(o.get('presets'), dict)):
            raise ValueError('格式不對')
        with self._db_lock:
            fd, tmp_name = tempfile.mkstemp(dir=str(self.db_path.parent), prefix='records_', suffix='.tmp')
            tmp = Path(tmp_name)
            try:
                with os.fdopen(fd, 'w', encoding='utf-8') as f:
                    f.write(json.dumps(o, ensure_ascii=False, indent=1))
                os.replace(tmp, self.db_path)
            except BaseException:
                try:
                    tmp.unlink()
                except OSError:
                    pass
                raise


def make_handler(app: App, port: int):
    hosts = {f'127.0.0.1:{port}', f'localhost:{port}'}
    origins = {f'http://127.0.0.1:{port}', f'http://localhost:{port}'}

    class H(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *a):
            pass

        def _ok_host(self):
            if self.headers.get('Host') not in hosts:
                self.send_error(403)
                return False
            return True

        def _ok_origin(self):
            origin = self.headers.get('Origin')
            if origin is not None and origin not in origins:
                self.send_error(403)
                return False
            return True

        def _ok_token(self, q=None):
            t = self.headers.get('X-EF-Token') or (q or {}).get('token')
            # compare_digest 對含非 ASCII 的 str 會丟 TypeError：一律轉成 bytes 再比
            if not t or not secrets.compare_digest(t.encode('utf-8', 'replace'), app.token.encode('ascii')):
                self.send_error(403)
                return False
            return True

        def _send(self, code, body: bytes, ctype='application/json; charset=utf-8'):
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Frame-Options', 'DENY')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode('utf-8'))

        def _query(self):
            from urllib.parse import parse_qs, urlsplit
            u = urlsplit(self.path)
            return u.path, {k: v[0] for k, v in parse_qs(u.query).items()}

        def do_GET(self):
            if not self._ok_host():
                return
            path, q = self._query()
            if path in ('/', '/index.html'):
                return self._send(200, app.page, 'text/html; charset=utf-8')
            # 頁面用的靜態檔：JS 核心、材料表（plotly 不附，頁面會改從 CDN 載）
            if path == '/core.js':
                return self._send(200, (HERE / 'core.js').read_bytes(), 'text/javascript; charset=utf-8')
            if path == '/digitize.js':
                return self._send(200, (HERE / 'digitize.js').read_bytes(), 'text/javascript; charset=utf-8')
            if path == '/llms.txt':
                return self._send(200, (HERE / 'llms.txt').read_bytes(), 'text/plain; charset=utf-8')
            if path == '/jsmat.json':
                return self._send(200, app.jsmat(), 'application/json')
            if path == '/plotly-basic.min.js':
                p = HERE / 'plotly-basic.min.js'
                if p.is_file():
                    return self._send(200, p.read_bytes(), 'text/javascript; charset=utf-8')
                return self.send_error(404)
            if not self._ok_token(q):
                return
            app.touch()
            if path == '/api/ping':
                return self._json({'ok': True})
            if path == '/api/db':
                return self._json({'db': app.read_db(), 'path': str(app.db_path)})
            if path == '/api/events':
                try:
                    gen = int(q.get('gen', -1))
                except ValueError:
                    return self.send_error(400)
                b = app.get_backend(gen)
                if not b:
                    return self.send_error(404)
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Connection', 'close')
                self.end_headers()
                self.close_connection = True
                app.stream_opened()
                try:
                    while True:
                        try:
                            m = b.events.get(timeout=15)
                        except queue.Empty:
                            self.wfile.write(b': keep-alive\n\n')
                            self.wfile.flush()
                            continue
                        if m is None:
                            self.wfile.write(b'event: end\ndata: {}\n\n')
                            self.wfile.flush()
                            return
                        self.wfile.write(b'data: ' + json.dumps(m, ensure_ascii=False).encode('utf-8') + b'\n\n')
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    return
                finally:
                    app.stream_closed()
            self.send_error(404)

        def do_POST(self):
            if not (self._ok_host() and self._ok_origin() and self._ok_token()):
                return
            app.touch()
            path, _ = self._query()
            raw_len = self.headers.get('Content-Length')
            try:
                n = int(raw_len) if raw_len is not None and raw_len.strip() != '' else 0
            except ValueError:
                return self._json({'error': 'bad content-length'}, 400)
            if n < 0:
                return self._json({'error': 'bad content-length'}, 400)
            if n > MAX_BODY_BYTES:
                return self._json({'error': 'payload too large'}, 413)
            try:
                body = json.loads(self.rfile.read(n) or b'{}')
            except ValueError:
                return self._json({'error': 'bad json'}, 400)
            if path == '/api/start':
                return self._json({'gen': app.start()})
            if path == '/api/msg':
                if not isinstance(body, dict) or 'msg' not in body:
                    return self._json({'error': 'bad body'}, 400)
                b = app.get_backend(body.get('gen'))
                if not b or not b.send(body['msg']):
                    return self._json({'error': '計算程序已停止'}, 409)
                return self._json({'ok': True})
            if path == '/api/stop':
                if not isinstance(body, dict):
                    return self._json({'error': 'bad body'}, 400)
                b = app.pop_backend(body.get('gen'))
                if b:
                    b.stop()
                return self._json({'ok': True})
            if path == '/api/db':
                try:
                    app.write_db(body)
                except (OSError, ValueError) as e:
                    return self._json({'error': str(e)}, 400)
                return self._json({'ok': True})
            self.send_error(404)

    return H


def find_bundled_browser() -> Path | None:
    """偵測離線獨立包內附的可攜式 Chromium（browser/chrome.exe）"""
    cand = ROOT / 'browser' / 'chrome.exe'
    return cand if cand.is_file() else None


def launch_bundled_browser(chrome: Path, url: str, data_dir: Path, srv: ThreadingHTTPServer):
    """以 --app 模式啟動內附 Chromium，關窗後自動結束本機伺服器"""
    profile = data_dir / 'profile'
    profile.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(chrome),
        f'--app={url}',
        f'--user-data-dir={profile}',
        '--no-first-run',
        '--no-default-browser-check',
        '--disable-extensions',
        '--disable-background-mode',
    ]
    t0 = time.monotonic()
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        proc.wait()
    except OSError:
        webbrowser.open(url)
        return
    # 若秒退（< 1.5s），通常是轉交給既有 Chromium 視窗，避免誤關本機伺服器
    if time.monotonic() - t0 >= 1.5:
        srv.shutdown()


def watch_idle(app: App, srv: ThreadingHTTPServer, idle_s: float, startup_grace_s: float = 600.0,
               poll_s: float = 5.0):
    """用系統瀏覽器開頁時（沒有內建 Chromium）沒辦法知道視窗何時關掉；pythonw 又沒有主控台可以按 Ctrl+C。
    所以頁面心跳停了一段時間就自己結束，不會每次啟動都多留一個伺服器在背景。"""
    while True:
        time.sleep(poll_s)
        if app.idle_expired(idle_s, startup_grace_s):
            print('沒有頁面連線，自動結束本機伺服器')
            srv.shutdown()
            return


def open_browser(url: str):
    """Windows / macOS / Linux 用 webbrowser；WSL 交給 Windows 開預設瀏覽器"""
    try:
        is_wsl = 'microsoft' in Path('/proc/version').read_text(encoding='utf-8').lower()
    except OSError:
        is_wsl = False
    if is_wsl:
        for cmd in (['wslview', url], ['cmd.exe', '/c', 'start', '', url], ['explorer.exe', url]):
            if shutil.which(cmd[0]):
                try:
                    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    return
                except OSError:
                    continue
    webbrowser.open(url)


def main(argv=None):
    ap = argparse.ArgumentParser(description='ellipsofit 電腦版')
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--no-browser', action='store_true')
    ap.add_argument('--data-dir', default=str(Path.home() / '.ellipsofit'))
    ap.add_argument('--idle-exit', type=float, default=180.0,
                    help='用系統瀏覽器開頁時，頁面全關後幾秒自動結束（0 = 不自動結束；--no-browser 時不啟用）')
    a = ap.parse_args(argv)
    data_dir = Path(a.data_dir)
    _ensure_stdio(data_dir / 'desktop.log')
    app = App(data_dir)
    srv = None
    for port in range(a.port, a.port + 20):
        try:
            srv = ThreadingHTTPServer(('127.0.0.1', port), make_handler(app, port))
            break
        except OSError:
            continue
    if srv is None:
        sys.exit(f'找不到可用的 port（{a.port}–{a.port + 19}）')
    srv.daemon_threads = True
    url = f'http://127.0.0.1:{port}/'
    print(f'ellipsofit 電腦版：{url}\n擬合紀錄存在 {app.db_path}\n按 Ctrl+C 結束')
    if not a.no_browser:
        bundled = find_bundled_browser()
        if bundled is not None:
            threading.Thread(
                target=launch_bundled_browser,
                args=(bundled, url, data_dir, srv),
                daemon=True,
            ).start()
        else:
            threading.Timer(0.5, open_browser, args=(url,)).start()
            if a.idle_exit > 0:
                threading.Thread(target=watch_idle, args=(app, srv, a.idle_exit), daemon=True).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for b in list(app.backends.values()):
            b.stop()
        srv.server_close()


if __name__ == '__main__':
    mp.freeze_support()
    main()
