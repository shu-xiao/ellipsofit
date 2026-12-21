#!/usr/bin/env bash
# 一鍵建出 Claude Artifact 版網頁（webapp/dist/），任何人 / 任何 Claude session 都能重現同一份成品。
#
#   bash scripts/build_claude_artifact.sh                 # 公開版：不含 .mat 基板檔
#   EF_MAT_DIR=/path/to/mats bash scripts/build_claude_artifact.sh   # 另外放進自己的 .mat 基板檔
#
# 做的事：
#   1. 把 Pyodide 沒內建的純 Python 套件（tests/ci/pyodide-pure.txt 釘版本）裝到暫存資料夾
#   2. webapp/build_bundle.py：pylib.json、jsmat.json、worker.js、core.js、digitize.js、index.html，
#      以及自帶的 Pyodide 0.29.5（dist/pyodide/，約 30 MB；Artifact 的 CSP 不准從 CDN fetch）
#   3. 下載 Plotly（版本與 sha384 取自 index.html 的 integrity，下載後核對）
#   4. 寫 dist/MANIFEST.json：每個檔案的路徑、大小、sha256（發佈時用來比對哪些檔案變了）
# 詳細說明：docs/CLAUDE_ARTIFACT.md
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}

SP=$(mktemp -d)
trap 'rm -rf "$SP"' EXIT
echo '::group::Pure-Python packages for Pyodide'
$PY -m pip install --quiet --target "$SP" -r tests/ci/pyodide-pure.txt
# build_jsmat.py 用 ellipsometry.core 算 JS 材料表，需要一般 Python 的 numpy / scipy / pandas / PyYAML
$PY -c "import numpy, scipy, pandas, yaml" 2>/dev/null || $PY -m pip install --quiet numpy scipy pandas PyYAML
echo '::endgroup::'

echo '::group::build_bundle.py'
if [ -n "${EF_MAT_DIR:-}" ]; then
  $PY webapp/build_bundle.py --site-packages "$SP" --mat-dir "$EF_MAT_DIR"
else
  # 預設的 private/data/substrate/ 只有私人 repo 有；公開 repo 打包出來不含 .mat
  $PY webapp/build_bundle.py --site-packages "$SP"
fi
echo '::endgroup::'

echo '::group::Plotly'
URL=$(grep -o 'https://cdn.jsdelivr.net/npm/plotly.js-basic-dist-min@[0-9.]*/plotly-basic.min.js' webapp/index.html | head -1)
SRI=$(grep -o 'integrity="sha384-[^"]*"' webapp/index.html | head -1 | sed 's/integrity="sha384-//; s/"$//')
[ -n "$URL" ] && [ -n "$SRI" ] || { echo "index.html 找不到 Plotly 的網址或 integrity" >&2; exit 1; }
curl -fsSL -o webapp/dist/plotly-basic.min.js "$URL"
GOT=$(openssl dgst -sha384 -binary webapp/dist/plotly-basic.min.js | openssl base64 -A)
[ "$GOT" = "$SRI" ] || { echo "Plotly sha384 不符：$GOT != $SRI" >&2; exit 1; }
echo "plotly-basic.min.js OK ($URL)"
echo '::endgroup::'

$PY - <<'PY'
import hashlib, json, pathlib
dist = pathlib.Path('webapp/dist')
files = sorted(p for p in dist.rglob('*') if p.is_file() and p.name != 'MANIFEST.json')
man = [{'path': p.relative_to(dist).as_posix(), 'size': p.stat().st_size,
        'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]
mats = [k for k in json.loads((dist / 'pylib.json').read_text(encoding='utf-8')) if k.endswith('.mat')]
(dist / 'MANIFEST.json').write_text(json.dumps({'files': man, 'mat_files': mats}, indent=1), encoding='utf-8')
print(f"{len(man)} files, {sum(m['size'] for m in man) / 1e6:.1f} MB; .mat in pylib.json: {len(mats)}")
for m in man:
    print(f"  {m['size']:>10}  {m['sha256'][:12]}  {m['path']}")
PY
