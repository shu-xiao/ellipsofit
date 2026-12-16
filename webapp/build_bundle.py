"""
組出 Artifact 要用的 dist/：index.html、core.js（JS 計算核心）、jsmat.json（JS 材料表）、worker.js、
pylib.json（所有 Python 原始碼與材料檔）、pyodide/

    python webapp/build_bundle.py [--site-packages DIR] [--mat-dir DIR]

pylib.json = {相對路徑: 文字內容}，worker 載入後寫進 Pyodide 檔案系統 /app/。
lmfit、asteval、dill、tmm 是純 Python，Pyodide 沒內建，從本機 site-packages 一起打包。
"""
import argparse
import json
import shutil
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PURE = ['lmfit', 'asteval', 'dill', 'tmm']
# Artifact 的 CSP connect-src 只允許同網域，所以 Pyodide 執行檔與 wheel 必須跟著 Artifact 一起發佈（dist/pyodide/）。
# .zip / .whl 不是 Artifact 可發佈的檔案類型，存成 *.wasm（內容不變），worker.js 自己 fetch 再安裝。
PYODIDE_CDN = 'https://cdn.jsdelivr.net/pyodide/v0.29.5/full/'
PYODIDE_FILES = ['pyodide.js', 'pyodide.asm.js', 'pyodide.asm.wasm', 'pyodide-lock.json']
PYODIDE_RENAMED = ['python_stdlib.zip',
                   'numpy-2.2.5-cp313-cp313-pyemscripten_2025_0_wasm32.whl',
                   'scipy-1.14.1-cp313-cp313-pyemscripten_2025_0_wasm32.whl',
                   'pyyaml-6.0.2-cp313-cp313-pyemscripten_2025_0_wasm32.whl',
                   'uncertainties-3.2.2-py3-none-any.whl']


def fetch_pyodide(dist: Path):
    out = dist / 'pyodide'
    out.mkdir(exist_ok=True)
    for name, target in [(f, f) for f in PYODIDE_FILES] + [(f, f + '.wasm') for f in PYODIDE_RENAMED]:
        dst = out / target
        if not dst.exists():
            with urllib.request.urlopen(PYODIDE_CDN + name, timeout=60) as r:
                dst.write_bytes(r.read())
    scipy_whl = next(n for n in PYODIDE_RENAMED if n.startswith('scipy-'))
    slim_scipy(out / (scipy_whl + '.wasm'))
    update_lock_sha256(out / 'pyodide-lock.json', scipy_whl, out / (scipy_whl + '.wasm'))
    # 最大的檔案 pyodide.asm.wasm（8.6 MB）多存一份 gzip（約 2.8 MB）：主機不一定會壓縮 .wasm，
    # worker.js 用瀏覽器內建的 DecompressionStream 自己解開；不支援時才下載原檔
    import gzip
    gz = out / 'pyodide.asm.gz.wasm'
    if not gz.exists():
        gz.write_bytes(gzip.compress((out / 'pyodide.asm.wasm').read_bytes(), 9, mtime=0))
    for old in ('future-1.0.0-py3-none-any.whl.wasm',):        # uncertainties 3.2 已不需要 future
        (out / old).unlink(missing_ok=True)
    total = sum(p.stat().st_size for p in out.iterdir())
    print(f'pyodide/: {len(list(out.iterdir()))} files, {total/1e6:.1f} MB')


# scipy 瘦身：第一次載入最大的檔案（約 16 MB）。拿掉所有 tests/，以及 ellipsofit、lmfit、uncertainties
# 都不會 import 的子套件（含 scipy.stats 的相依：stats 會用到 signal、spatial、ndimage、fft，所以保留）。
SCIPY_DROP = {'io', 'misc', 'cluster', 'odr', 'fftpack', 'datasets'}


def slim_scipy(path: Path):
    import zipfile
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if not any(n.startswith('scipy/io/') for n in names) and not any('/tests/' in n for n in names):
            return                                                    # 已經瘦過
        def drop(n):
            parts = n.split('/')
            return parts[0] == 'scipy' and (len(parts) > 2 and parts[1] in SCIPY_DROP or 'tests' in parts[1:-1])
        tmp = path.with_suffix('.tmp')
        with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as o:
            for info in z.infolist():
                if drop(info.filename):
                    continue
                data = z.read(info)
                if info.filename.endswith('.dist-info/RECORD'):
                    data = b''.join(l for l in data.splitlines(True) if not drop(l.split(b',')[0].decode()))
                o.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    before = path.stat().st_size
    tmp.replace(path)
    print(f'scipy wheel: {before/1e6:.1f} MB → {path.stat().st_size/1e6:.1f} MB')


def update_lock_sha256(lock_path: Path, file_name: str, whl_path: Path):
    """瘦身後的 wheel 內容變了：把 pyodide-lock.json 裡該檔的 sha256 換成新值，worker.js 才能開著完整性檢查載入。"""
    import hashlib
    lock = json.loads(lock_path.read_text(encoding='utf-8'))
    digest = hashlib.sha256(whl_path.read_bytes()).hexdigest()
    hits = [p for p in lock.get('packages', {}).values() if p.get('file_name') == file_name]
    if not hits:
        raise SystemExit(f'pyodide-lock.json 裡找不到 {file_name}')
    changed = False
    for p in hits:
        if p.get('sha256') != digest:
            p['sha256'] = digest
            changed = True
    if changed:
        lock_path.write_text(json.dumps(lock, separators=(',', ':')), encoding='utf-8')
        print(f'pyodide-lock.json: {file_name} sha256 → {digest[:12]}…')


def add_tree(out, base: Path, sub: str, exts):
    for p in sorted((base / sub).rglob('*')):
        if p.is_file() and p.suffix.lower() in exts and '__pycache__' not in p.parts \
                and 'tests' not in p.parts:
            out[p.relative_to(base).as_posix()] = p.read_text(encoding='utf-8', errors='replace')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--site-packages', required=True)
    ap.add_argument('--mat-dir', default=str(ROOT / 'private' / 'data' / 'substrate'))  # 公開 repo 沒有，就不放 .mat
    ap.add_argument('--exclude-mat', nargs='*', default=[])
    a = ap.parse_args()
    files = {}
    add_tree(files, ROOT, 'ellipsometry', {'.py'})
    add_tree(files, ROOT, 'materials', {'.csv'})
    mat_dir = Path(a.mat_dir)
    if mat_dir.exists():
        for p in sorted(mat_dir.glob('*.mat')):
            if p.stem not in a.exclude_mat:
                files[f'data/substrate/{p.name}'] = p.read_text(encoding='utf-8', errors='replace')
    sp = Path(a.site_packages)
    for pkg in PURE:
        add_tree(files, sp, pkg, {'.py', '.typed'})
    files['webapi.py'] = (HERE / 'webapi.py').read_text(encoding='utf-8')
    dist = HERE / 'dist'
    dist.mkdir(exist_ok=True)
    (dist / 'pylib.json').write_text(json.dumps(files, ensure_ascii=False), encoding='utf-8')
    shutil.copy(HERE / 'worker.js', dist / 'worker.js')
    shutil.copy(HERE / 'core.js', dist / 'core.js')
    shutil.copy(HERE / 'digitize.js', dist / 'digitize.js')
    shutil.copy(HERE / 'llms.txt', dist / 'llms.txt')
    # JS 計算核心用的材料表（開頁就能預覽，不用等 Pyodide）
    import subprocess, sys
    subprocess.run([sys.executable, str(HERE / 'build_jsmat.py'), str(dist / 'pylib.json'), str(dist / 'jsmat.json')], check=True)
    fetch_pyodide(dist)
    demo = (HERE / 'demo_R.dat').read_text(encoding='utf-8')
    demo_t = (HERE / 'demo_T.dat').read_text(encoding='utf-8')
    assert all('`' not in t and '${' not in t for t in (demo, demo_t))
    html = (HERE / 'index.html').read_text(encoding='utf-8')
    html = html.replace('__DEMO_T__', demo_t.strip()).replace('__DEMO__', demo.strip())
    (dist / 'index.html').write_text(html, encoding='utf-8')
    size = (dist / 'pylib.json').stat().st_size
    print(f'{len(files)} files, pylib.json {size/1e6:.2f} MB')
    print('mats:', sorted(k for k in files if k.endswith('.mat')))


if __name__ == '__main__':
    main()
