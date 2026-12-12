// Pyodide 背景執行緒：載入 Python 環境與 ellipsofit，執行擬合（不卡畫面）
// Pyodide 0.29.5 放在 Artifact 自己的 pyodide/ 資料夾：Artifact 的 CSP connect-src 只允許同網域，
// 從 cdn.jsdelivr.net fetch .wasm / stdlib / wheel 會被擋（pyodide.js 本身能載，但之後會無聲卡住）
const PYO = new URL('pyodide/', self.location.href).href;
const post = (m) => self.postMessage(m);
// 第二次以後開頁不用重新下載：pyodide/ 底下的檔案（wasm、stdlib、wheel，共約 25 MB）存進瀏覽器 Cache Storage。
// 換了 Pyodide 或 wheel 內容時改 PYO_CACHE 的版本號，舊快取會刪掉。瀏覽器不給用 Cache Storage 時（例如沙箱 iframe）照常下載。
const PYO_CACHE = 'ef-pyodide-0.29.5-slim1';
let pyoCache = null;
try {
  if (self.caches) pyoCache = caches.keys()
    .then((ks) => Promise.all(ks.filter((k) => k.startsWith('ef-pyodide-') && k !== PYO_CACHE).map((k) => caches.delete(k))))
    .then(() => caches.open(PYO_CACHE)).catch(() => null);
} catch (e) { pyoCache = null; }
const netFetch = self.fetch.bind(self);
let cacheHits = 0;
self.fetch = async (input, init) => {
  const url = typeof input === 'string' ? input : (input && input.url) || String(input);
  const c = url.startsWith(PYO) && pyoCache ? await pyoCache : null;
  if (!c) return netFetch(input, init);
  try { const hit = await c.match(url); if (hit) { cacheHits++; return hit; } } catch (e) {}
  const r = await netFetch(input, init);
  if (r.ok) c.put(url, r.clone()).catch(() => {});
  return r;
};
// Pyodide 內部 fetch 失敗時是 unhandled rejection，不會讓 loadPyodide reject：在這裡接住，讓畫面顯示失敗而不是卡住
self.addEventListener('unhandledrejection', (ev) => post({type: 'fatal', error: 'Pyodide 載入錯誤：' + String(ev.reason && ev.reason.message || ev.reason)}));
self.addEventListener('securitypolicyviolation', (ev) => post({type: 'fatal', error: '瀏覽器安全政策擋住 ' + ev.blockedURI + '（' + ev.violatedDirective + '）'}));
let py = null;
try {
  post({type: 'status', text: '載入 pyodide.js', step: 0.5});
  importScripts(PYO + 'pyodide.js');
} catch (e) {
  post({type: 'fatal', error: '無法下載 pyodide.js（' + e + '）。'});
  throw e;
}

async function init() {
  post({type: 'status', text: '載入 Python 執行環境', step: 1});
  // .zip / .whl 不在 Artifact 可發佈的檔案類型裡，所以存成 *.wasm（內容不變，只是檔名），自己 fetch 後寫進 Pyodide 檔案系統再安裝
  py = await loadPyodide({indexURL: PYO, stdLibURL: PYO + 'python_stdlib.zip.wasm'});
  // pandas 不載（約省 1/3 下載量）：ellipsofit 沒有 pandas 時改用 numpy 讀檔
  const pkgs = ['numpy', 'scipy', 'pyyaml', 'uncertainties'];
  post({type: 'status', text: '下載 ' + pkgs.join(' / '), step: 2});
  const wheels = [
    'numpy-2.2.5-cp313-cp313-pyemscripten_2025_0_wasm32.whl',
    'scipy-1.14.1-cp313-cp313-pyemscripten_2025_0_wasm32.whl',
    'pyyaml-6.0.2-cp313-cp313-pyemscripten_2025_0_wasm32.whl',
    'future-1.0.0-py3-none-any.whl',
    'uncertainties-3.2.2-py3-none-any.whl',
  ];
  py.FS.mkdirTree('/wheels');
  await Promise.all(wheels.map(async (w) => {
    const r = await fetch(PYO + w + '.wasm');
    if (!r.ok) throw new Error('下載 ' + w + ' 失敗：HTTP ' + r.status);
    py.FS.writeFile('/wheels/' + w, new Uint8Array(await r.arrayBuffer()));
    post({type: 'status', text: '已下載 ' + w.split('-')[0], step: 2});
  }));
  // 用 Pyodide 內部的 install（解壓 wheel + 載入 .so 動態函式庫），這是 loadPackage 本身用的同一個函式
  const site = py._api.package_loader.get_install_dir('site');
  for (const w of wheels) {
    post({type: 'status', text: '安裝 ' + w.split('-')[0], step: 2.5});
    await py._api.install(py.FS.readFile('/wheels/' + w), w, site, new Map([['INSTALLER', 'ellipsofit-web']]));
  }
  py.runPython('import importlib; importlib.invalidate_caches()');
  post({type: 'status', text: '載入 ellipsofit', step: 3});
  const files = await (await fetch(new URL('pylib.json', self.location.href))).json();
  for (const [p, txt] of Object.entries(files)) {
    const full = '/app/' + p;
    py.FS.mkdirTree(full.slice(0, full.lastIndexOf('/')));
    py.FS.writeFile(full, txt);
  }
  py.FS.mkdirTree('/upload');
  await py.runPythonAsync(`
import sys
sys.path.insert(0, '/app')
import webapi
`);
  const mats = py.runPython('webapi.materials()');
  post({type: 'ready', materials: JSON.parse(mats), cacheHits});
}

const ready = init().catch(e => post({type: 'fatal', error: String(e && e.message || e)}));

self.onmessage = async (ev) => {
  const {id, cmd, args} = ev.data;
  await ready;
  try {
    const api = py.globals.get('webapi');
    let out;
    if (cmd === 'upload') {
      const path = '/upload/' + args.name.replace(/[^\w.\-]/g, '_');
      py.FS.writeFile(path, new Uint8Array(args.bytes));
      out = path;
    } else if (cmd === 'fit') {
      const progress = (s) => post({type: 'progress', id, data: JSON.parse(s)});
      out = api.fit(args.cfg, progress);
    } else if (cmd === 'multi_fit') {
      const progress = (s) => post({type: 'progress', id, data: JSON.parse(s)});
      out = api.multi_fit(args.cfg, progress);
    } else if (cmd === 'quick') {
      const progress = (s) => post({type: 'progress', id, data: JSON.parse(s)});
      out = api.quick(args.cfg, args.opts, progress);
    } else if (cmd === 'advanced') {
      const progress = (s) => post({type: 'progress', id, data: JSON.parse(s)});
      out = api.advanced(args.kind, args.cfg, args.opts, progress);
    } else if (cmd === 'staged') {
      const progress = (s) => post({type: 'progress', id, data: JSON.parse(s)});
      out = api.staged(args.cfg, args.opts, progress);
    } else {
      out = api[cmd](...(args || []));
    }
    post({type: 'result', id, data: typeof out === 'string' && cmd !== 'upload' ? JSON.parse(out) : out});
  } catch (e) {
    let msg = String(e && e.message || e);
    const m = msg.match(/(\w+(Error|Exception)[^\n]*)\s*$/);
    post({type: 'error', id, error: m ? m[1] : msg.slice(-600), detail: msg});
  }
};
