"""讀檔 P1 回歸測試：多行檔頭、寬格式資料欄數多於 header（Python 與 JS 兩端一致）"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ellipsometry.core.io import read_reflection, read_transmission  # noqa: E402

WIDE_EXTRA = 'nm\tPsi_65\tDel_65\n400\t20\t100\t0.02\t0.1\n500\t21\t101\t0.02\t0.1\n'
T_TWO_LINE = 'Sample X\nnm T\n400 0.5\n500 0.6\n'
T_TWO_LINE_SIGMA = 'Sample X\nnm T sigma\n400 0.5 0.01\n500 0.6 0.01\n'


def test_transmission_two_line_header(tmp_path):
    p = tmp_path / 't.dat'
    p.write_text(T_TWO_LINE, encoding='utf-8')
    t = read_transmission(p)
    np.testing.assert_allclose(t.wavelength, [400, 500])
    np.testing.assert_allclose(t.T, [0.5, 0.6])


def test_transmission_two_line_header_with_sigma(tmp_path):
    p = tmp_path / 't.dat'
    p.write_text(T_TWO_LINE_SIGMA, encoding='utf-8')
    t = read_transmission(p)
    np.testing.assert_allclose(t.T, [0.5, 0.6])
    np.testing.assert_allclose(t.sigma_T, [0.01, 0.01])


def test_wide_two_line_header(tmp_path):
    p = tmp_path / 'r.dat'
    p.write_text('Sample X\n' + WIDE_EXTRA, encoding='utf-8')
    d = read_reflection(p, format='wvase_wide')
    np.testing.assert_allclose(d.psi.ravel(), [20, 21])


def test_single_header_still_works(tmp_path):
    p = tmp_path / 't.dat'
    p.write_text('nm T\n400 0.5\n500 0.6\n', encoding='utf-8')
    np.testing.assert_allclose(read_transmission(p).T, [0.5, 0.6])


def test_wide_extra_data_columns_python(tmp_path):
    p = tmp_path / 'r.dat'
    p.write_text(WIDE_EXTRA, encoding='utf-8')
    d = read_reflection(p, format='wvase_wide')
    np.testing.assert_allclose(d.wavelength, [400, 500])
    # 寬格式是 WVASE 慣例，內部存 Δ_tmm = 180° − Δ_WVASE
    np.testing.assert_allclose(d.delta.ravel(), [80, 79])


JS = r"""
const fs = require('fs'); global.self = global;
// 載入本 repo 自己的 webapp/core.js（瀏覽器 classic script，掛在 self 上），同 test_js_core.py
eval(fs.readFileSync(process.argv[2], 'utf8'));
const inp = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const out = {};
const R = EFCore.parseReflection(inp.wide); out.wl = R.wavelength; out.psi = R.psi;
try { EFCore.parseReflection(inp.bad); out.bad = 'no error'; } catch (e) { out.bad = String(e.message); }
const T = EFCore.parseTransmission(inp.t2); out.T = T.T;
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which('node') is None, reason='需要 node')
def test_wide_extra_data_columns_js(tmp_path):
    inp = tmp_path / 'in.json'
    inp.write_text(json.dumps({'wide': WIDE_EXTRA, 't2': T_TWO_LINE,
                               'bad': 'nm\tPsi_65\tDel_65\n400\t20\n'}), encoding='utf-8')
    runner = tmp_path / 'run.js'
    runner.write_text(JS, encoding='utf-8')
    out = json.loads(subprocess.check_output(
        [shutil.which('node'), str(runner), str(ROOT / 'webapp' / 'core.js'), str(inp)], text=True, encoding='utf-8'))
    assert out['wl'] == [400, 500]
    assert [r[0] for r in out['psi']] == [20, 21]
    # 欄數不足時要明確報錯，不能靜默讀到 0 個波長
    assert '沒有可用的數據行' in out['bad']
    assert out['T'] == [0.5, 0.6]
