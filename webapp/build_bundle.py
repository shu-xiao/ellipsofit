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
                   'future-1.0.0-py3-none-any.whl',
                   'uncertainties-3.2.2-py3-none-any.whl']


def fetch_pyodide(dist: Path):
    out = dist / 'pyodide'
    out.mkdir(exist_ok=True)
    for name, target in [(f, f) for f in PYODIDE_FILES] + [(f, f + '.wasm') for f in PYODIDE_RENAMED]:
        dst = out / target
        if not dst.exists():
            with urllib.request.urlopen(PYODIDE_CDN + name) as r:
                dst.write_bytes(r.read())
    total = sum(p.stat().st_size for p in out.iterdir())
    print(f'pyodide/: {len(list(out.iterdir()))} files, {total/1e6:.1f} MB')


PLOTLY_URL = 'https://cdn.plot.ly/plotly-basic-2.35.2.min.js'


def fetch_plotly(dist: Path):
    dst = dist / 'plotly-basic.min.js'
    if not dst.exists():
        with urllib.request.urlopen(PLOTLY_URL) as r:
            dst.write_bytes(r.read())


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
    ap.add_argument('--out', default=str(HERE / 'dist'),
                    help='輸出資料夾（GitHub Pages 部署用 CI 指定）')
    ap.add_argument('--no-mat', action='store_true',
                    help='不打包 WVASE .mat（公開網站用：只放 repo 內 materials/ 的公開材料）')
    a = ap.parse_args()
    files = {}
    add_tree(files, ROOT, 'ellipsometry', {'.py'})
    add_tree(files, ROOT, 'materials', {'.csv'})
    mat_dir = Path(a.mat_dir)
    if mat_dir.exists() and not a.no_mat:
        for p in sorted(mat_dir.glob('*.mat')):
            if p.stem not in a.exclude_mat:
                files[f'data/substrate/{p.name}'] = p.read_text(encoding='utf-8', errors='replace')
    sp = Path(a.site_packages)
    for pkg in PURE:
        add_tree(files, sp, pkg, {'.py', '.typed'})
    files['webapi.py'] = (HERE / 'webapi.py').read_text(encoding='utf-8')
    dist = Path(a.out)
    dist.mkdir(parents=True, exist_ok=True)
    (dist / 'pylib.json').write_text(json.dumps(files, ensure_ascii=False), encoding='utf-8')
    shutil.copy(HERE / 'worker.js', dist / 'worker.js')
    shutil.copy(HERE / 'core.js', dist / 'core.js')
    # JS 計算核心用的材料表（開頁就能預覽，不用等 Pyodide）
    import subprocess, sys
    subprocess.run([sys.executable, str(HERE / 'build_jsmat.py'), str(dist / 'pylib.json'), str(dist / 'jsmat.json')], check=True)
    fetch_pyodide(dist)
    fetch_plotly(dist)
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
