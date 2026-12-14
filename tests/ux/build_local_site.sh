#!/usr/bin/env bash
# 照 .github/workflows/pages.yml 在本機打包 GitHub Pages 版，輸出到 $1（預設 tests/ux/.site）。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SITE="${1:-$ROOT/tests/ux/.site}"
SP="${SP:-/tmp/ef-ux-sp}"
cd "$ROOT"
# 純 Python 套件版本固定在 tests/ci/pyodide-pure.txt（和 pages.yml 共用）；$SP 裡版本不同就重裝
PINS="$ROOT/tests/ci/pyodide-pure.txt"
if ! cmp -s "$PINS" "$SP/.ef-pins" 2>/dev/null; then
  pip install -q --upgrade --target "$SP" -r "$PINS"
  cp "$PINS" "$SP/.ef-pins"
fi
python webapp/build_bundle.py --site-packages "$SP"
mkdir -p "$SITE"
python webapp/make_standalone.py webapp/dist/index.html "$SITE/index.html"
cp -r webapp/dist/worker.js webapp/dist/pylib.json webapp/dist/core.js webapp/dist/digitize.js webapp/dist/llms.txt webapp/dist/jsmat.json webapp/dist/pyodide "$SITE/"
cp webapp/demo_R.dat webapp/demo_T.dat "$SITE/" 2>/dev/null || true
# Plotly：頁面先找本機 plotly-basic.min.js，找不到才走 cdn.plot.ly（沙箱常被擋）
[ -f "$SITE/plotly-basic.min.js" ] || curl -fsSL -o "$SITE/plotly-basic.min.js" \
  https://cdn.jsdelivr.net/npm/plotly.js-basic-dist-min@2.35.2/plotly-basic.min.js || echo '（Plotly 下載失敗，會改用 CDN）'
touch "$SITE/.nojekyll"
echo "site: $SITE"
