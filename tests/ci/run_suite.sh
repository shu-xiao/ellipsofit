#!/usr/bin/env bash
# CI 測試流程（.github/workflows/test.yml 每個 job 都跑這支）：用目前 PATH 上的 python。
# 本機也能跑：bash tests/ci/run_suite.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
python --version

echo '::group::Verify imports'
python -c "from ellipsometry.core.io import read_reflection"
python -c "from ellipsometry.core.dispersion import MaterialLibrary; print('Materials:', MaterialLibrary.list_available())"
python -c "from ellipsometry.core.tmm_calc import calculate, Layer"
python -c "from ellipsometry.core.fitter import Fitter"
echo '::endgroup::'

echo '::group::Module self-tests'
python -m ellipsometry.core.dispersion
python -m ellipsometry.core.tmm_calc
echo '::endgroup::'

echo '::group::Fake data'
# make_fake_data.py 用 pandas 寫檔；網頁版環境沒有 pandas，就用 repo 裡已有的 data/
if python -c "import pandas" 2>/dev/null; then
  python tests/make_fake_data.py
else
  echo '沒有 pandas（網頁版環境），使用 repo 內的 data/'
fi
echo '::endgroup::'

echo '::group::End-to-end fit tests'
python tests/test_fit_e2e.py
echo '::endgroup::'

echo '::group::Fast advanced tests (sin_cos, wrap, huber)'
# 兩段式 DE 測試要 >5 分鐘，CI 只跑快的
python - <<'PY'
import sys; sys.path.insert(0, '.')
from tests.test_fit_advanced import run_one, make_config
for label, cfg in [('sin_cos', make_config(200, delta_mode='sin_cos')),
                   ('wrap', make_config(200, delta_mode='wrap')),
                   ('huber', make_config(200, loss='huber'))]:
    _, err = run_one('CI: ' + label, cfg, 285)
    assert err < 1.0, f'{label} fail: {err} nm'
print('All advanced fast tests passed')
PY
echo '::endgroup::'

echo '::group::pytest'
# private/tests 只在私人 repo（WVASE 對照資料、.mat）
python -m pytest -q -p no:cacheprovider tests $( [ -d private/tests ] && echo private/tests )
echo '::endgroup::'
