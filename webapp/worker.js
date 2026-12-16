// Pyodide 背景執行緒：載入 Python 環境與 ellipsofit，執行擬合（不卡畫面）
// Pyodide 0.29.5 放在 Artifact 自己的 pyodide/ 資料夾：Artifact 的 CSP connect-src 只允許同網域，
// 從 cdn.jsdelivr.net fetch .wasm / stdlib / wheel 會被擋（pyodide.js 本身能載，但之後會無聲卡住）
const PYO = new URL('pyodide/', self.location.href).href;
const post = (m) => self.postMessage(m);
// 第二次以後開頁不用重新下載：pyodide/ 底下的檔案（wasm、stdlib、wheel，共約 25 MB）存進瀏覽器 Cache Storage。
// 換了 Pyodide 或 wheel 內容時改 PYO_CACHE 的版本號，舊快取會刪掉。瀏覽器不給用 Cache Storage 時（例如沙箱 iframe）照常下載。
const PYO_CACHE = 'ef-pyodide-0.29.5-slim3';   // slim3：開啟完整性檢查，舊快取一律重抓
let pyoCache = null;
try {
  if (self.caches) pyoCache = caches.keys()
    .then((ks) => Promise.all(ks.filter((k) => k.startsWith('ef-pyodide-') && k !== PYO_CACHE).map((k) => caches.delete(k))))
    .then(() => caches.open(PYO_CACHE)).catch(() => null);
} catch (e) { pyoCache = null; }
const netFetch = self.fetch.bind(self);
let cacheHits = 0;
// pyodide.asm.wasm 改下載 gzip 版（8.6 → 2.8 MB）再自己解開；瀏覽器沒有 DecompressionStream 或 .gz 不存在時退回原檔
const WASM = PYO + 'pyodide.asm.wasm';
async function fetchWasmGz(input, init) {
  if (typeof DecompressionStream === 'undefined') return netFetch(input, init);
  try {
    const r = await netFetch(PYO + 'pyodide.asm.gz.wasm');
    if (!r.ok || !r.body) return netFetch(input, init);
    const buf = await new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
    if (!buf.byteLength) return netFetch(input, init);
    return new Response(buf, {status: 200, headers: {'Content-Type': 'application/wasm'}});
  } catch (e) { return netFetch(input, init); }
}
// pyodide/ 底下的檔案：先查 Cache Storage，沒有才下載（pyodide.asm.wasm 走 gzip 版）
async function pyoFetch(url, input, init) {
  const get = () => url.split('?')[0] === WASM ? fetchWasmGz(input, init) : netFetch(input, init);
  const c = pyoCache ? await pyoCache : null;
  if (!c) return get();
  try { const hit = await c.match(url); if (hit) { cacheHits++; return hit; } } catch (e) {}
  const r = await get();
  if (r.ok) c.put(url, r.clone()).catch(() => {});
  return r;
}
// 開頁就先開始下載的 wheel（url → Promise<Uint8Array>）：loadPackage 來要同一個檔時直接用，不重複下載
const prefetched = new Map();
// loadPackage 會把 pyodide-lock.json 的 sha256 以 init.integrity（"sha256-<base64>"）傳進 fetch。
// 這裡改寫了網址、也可能從預下載或 Cache Storage 取檔，瀏覽器不會替我們檢查，所以自己比對。
// scipy wheel 在 build_bundle.py 瘦身後，lock 檔裡的 sha256 也一起改成瘦身後的值。
async function checkSri(buf, integrity, name) {
  const m = /^sha256-([A-Za-z0-9+/=]+)$/.exec(String(integrity || '').trim());
  if (!m) return;
  const dig = new Uint8Array(await crypto.subtle.digest('SHA-256', buf));
  let bin = ''; for (const b of dig) bin += String.fromCharCode(b);
  if (btoa(bin) !== m[1]) throw new Error(name + ' 的 SHA-256 和 pyodide-lock.json 不符，檔案可能損毀或被竄改');
}
self.fetch = async (input, init) => {
  let url = typeof input === 'string' ? input : (input && input.url) || String(input);
  if (!url.startsWith(PYO)) return netFetch(input, init);
  const integrity = init && init.integrity;
  // .whl 在主機上存成 .whl.wasm（見 build_bundle.py）：pyodide.loadPackage 照 pyodide-lock.json 要 .whl，這裡改寫網址
  if (url.split('?')[0].endsWith('.whl')) { url = url.split('?')[0] + '.wasm'; input = url; init = undefined; }
  if (integrity && init) init = Object.assign({}, init, {integrity: undefined});
  const pre = prefetched.get(url);
  let r = pre ? new Response(await pre, {status: 200, headers: {'Content-Type': 'application/octet-stream'}})
              : await pyoFetch(url, input, init);
  if (integrity && r.ok) {
    const buf = await r.arrayBuffer();
    await checkSri(buf, integrity, url.split('/').pop().replace(/\.wasm$/, ''));
    r = new Response(buf, {status: 200, headers: {'Content-Type': 'application/octet-stream'}});
  }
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

// 套件和 ellipsofit 原始碼一開始就和 Python 執行環境同時下載（不用等執行環境好了才開始）
const WHEELS = [
  'numpy-2.2.5-cp313-cp313-pyemscripten_2025_0_wasm32.whl',
  'scipy-1.14.1-cp313-cp313-pyemscripten_2025_0_wasm32.whl',
  'pyyaml-6.0.2-cp313-cp313-pyemscripten_2025_0_wasm32.whl',
  'uncertainties-3.2.2-py3-none-any.whl',
];
for (const w of WHEELS) {
  const url = PYO + w + '.wasm';
  const p = pyoFetch(url, url).then(async (r) => {
    if (!r.ok) throw new Error('下載 ' + w + ' 失敗：HTTP ' + r.status);
    const b = new Uint8Array(await r.arrayBuffer());
    post({type: 'status', text: '已下載 ' + w.split('-')[0], step: 2});
    return b;
  });
  p.catch(() => {});   // 錯誤在 init 裡 await 時再報
  prefetched.set(url, p);
}
const pylibJson = fetch(new URL('pylib.json', self.location.href)).then((r) => {
  if (!r.ok) throw new Error('下載 pylib.json 失敗：HTTP ' + r.status);
  return r.json();
});
pylibJson.catch(() => {});
let api = null;

async function init() {
  post({type: 'status', text: '載入 Python 執行環境', step: 1});
  // .zip / .whl 不在 Artifact 可發佈的檔案類型裡，所以存成 *.wasm（內容不變，只是檔名），自己 fetch 後寫進 Pyodide 檔案系統再安裝
  py = await loadPyodide({indexURL: PYO, stdLibURL: PYO + 'python_stdlib.zip.wasm'});
  // pandas 不載（約省 1/3 下載量）：ellipsofit 沒有 pandas 時改用 numpy 讀檔
  // 只用 Pyodide 公開 API（不碰 py._api，升級 Pyodide 時才不會無聲壞掉）：
  //  - numpy / scipy / pyyaml（含 .so）走 loadPackage：照 pyodide-lock.json 解依賴、解壓並載入動態函式庫；
  //    檔案由上面的 self.fetch 提供（.whl → .whl.wasm、用預先下載好的內容）。
  //    完整性檢查保持開啟：build_bundle.py 瘦身 scipy 後已把 lock 檔的 sha256 換成瘦身後的值，上面的 self.fetch 會比對。
  //  - uncertainties 是純 Python（沒有 .so）：lock 檔仍列著舊的 future 依賴，改用 unpackArchive 解到 site-packages。
  const pkgs = ['numpy', 'scipy', 'pyyaml'];
  post({type: 'status', text: '安裝 ' + pkgs.join(' / '), step: 2.5});
  const errs = [];
  await py.loadPackage(pkgs, {checkIntegrity: true, messageCallback: () => {}, errorCallback: (m) => errs.push(m)});
  const missing = pkgs.filter((p) => !(p in py.loadedPackages));
  if (missing.length) throw new Error('安裝 ' + missing.join(', ') + ' 失敗' + (errs.length ? '：' + errs.join('；') : ''));
  const pure = WHEELS.filter((w) => w.endsWith('-none-any.whl'));
  const site = py.runPython("import sysconfig; sysconfig.get_paths()['purelib']");
  for (const w of pure) {
    post({type: 'status', text: '安裝 ' + w.split('-')[0], step: 2.5});
    py.unpackArchive(await prefetched.get(PYO + w + '.wasm'), 'wheel', {extractDir: site});
  }
  prefetched.clear();   // 釋放預下載緩衝區（~15 MB）
  py.runPython('import importlib; importlib.invalidate_caches()');
  post({type: 'status', text: '載入 ellipsofit', step: 3});
  const files = await pylibJson;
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
  api = py.globals.get('webapi');
  const mats = py.runPython('webapi.materials()');
  post({type: 'ready', materials: JSON.parse(mats), cacheHits});
}

const ALLOWED = new Set([
  'materials', 'register_material', 'load_reflection', 'load_transmission',
  'clear_transmission', 'simulate', 'fit', 'material_nk', 'material_eps', 'staged',
  'load_sample', 'remove_sample', 'multi_fit', 'generate', 'quick', 'quick_extra', 'advanced',
  'load_reflection_split',
]);
const ready = init().catch(e => post({type: 'fatal', error: String(e && e.message || e)}));
let uploadSeq = 0;
const uploadHistory = [];

self.onmessage = async (ev) => {
  const {id, cmd, args} = ev.data;
  await ready;
  try {
    if (!api) throw new Error('Python 尚未就緒');
    let out;
    if (cmd === 'upload') {
      // 每次上傳放進獨立序號子目錄：避免非 ASCII 檔名（例如 NbTiN_Ψ.txt / NbTiN_Δ.txt 或中文檔名）
      // 替換成底線後撞名覆蓋，同時保留原本的檔名 basename 供角度／ΨΔ 判斷使用。
      const dir = '/upload/u' + (++uploadSeq);
      py.FS.mkdirTree(dir);
      const safe = String(args.name || 'file').replace(/[^\w.\-]/g, '_').replace(/^\.+/, '') || 'file';
      const path = dir + '/' + safe;
      py.FS.writeFile(path, new Uint8Array(args.bytes));
      uploadHistory.push({dir, path});
      while (uploadHistory.length > 24) {
        const old = uploadHistory.shift();
        try { py.FS.unlink(old.path); py.FS.rmdir(old.dir); } catch (_) {}
      }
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
    } else if (cmd === 'quick_extra') {
      const progress = (s) => post({type: 'progress', id, data: JSON.parse(s)});
      out = api.quick_extra(args.cfg, args.opts, progress);
    } else if (cmd === 'advanced') {
      const progress = (s) => post({type: 'progress', id, data: JSON.parse(s)});
      out = api.advanced(args.kind, args.cfg, args.opts, progress);
    } else if (cmd === 'staged') {
      const progress = (s) => post({type: 'progress', id, data: JSON.parse(s)});
      out = api.staged(args.cfg, args.opts, progress);
    } else {
      if (!ALLOWED.has(cmd)) throw new Error('不支援的指令：' + cmd);
      out = api[cmd](...(args || []));
    }
    post({type: 'result', id, data: typeof out === 'string' && cmd !== 'upload' ? JSON.parse(out) : out});
  } catch (e) {
    let msg = String(e && e.message || e);
    const m = msg.match(/(\w+(Error|Exception)[^\n]*)\s*$/);
    post({type: 'error', id, error: m ? m[1] : msg.slice(-600), detail: msg});
  }
};
