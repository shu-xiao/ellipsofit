"""Regression tests for webapp async races, CSV formula injection, resource cleanup, and JS bounds."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_index_html_webapp_races_csv_and_cleanup():
    html = (ROOT / 'webapp' / 'index.html').read_text(encoding='utf-8')
    # pyFail clears pending promises and resets busy
    pyfail = html[html.index('const pyFail ='):html.index('w.onerror =')]
    assert 'for (const k in pending)' in pyfail
    assert 'if (busy) { busy = false; setButtons(); }' in pyfail

    # afterReady snapshots and re-checks uploaded files
    ar = html[html.index('async function afterReady('):html.index('async function initJs(')]
    assert 'const sentMats = new Set();' in ar
    assert 'uploaded.R !== sentR' in ar

    # arrMin/arrMax replace Math.min/max(...arr) spreads on potentially large arrays
    assert 'const arrMin =' in html and 'const arrMax =' in html
    assert 'Math.min(...wl)' not in html
    assert 'Math.max(...wl)' not in html

    # ImageBitmap closed in shrink() and digLoadImage()
    sh = html[html.index('async function shrink('):html.index('function interp(')]
    assert 'img.close()' in sh
    dl = html[html.index('async function digLoadImage('):html.index("$('btnDigitize').onclick")]
    assert 'dig.img.close()' in dl

    # autoA, btnMulti, btnGen have generation guards and finally blocks
    aa = html[html.index('async function autoA('):html.index('function fillAutoLayers(')]
    assert 'const myGen = ++autoGen;' in aa
    assert 'if (myGen !== autoGen) return;' in aa
    assert 'finally {' in aa

    bm = html[html.index("$('btnMulti').onclick"):html.index("$('btnGen').onclick")]
    assert 'const myRun = ++runGen;' in bm
    assert 'if (myRun !== runGen) return;' in bm
    assert 'finally { if (myRun === runGen) { busy = false; setButtons(); } }' in bm

    bg = html[html.index("$('btnGen').onclick"):html.index('let genN = 0;')]
    assert 'const myRun = ++runGen;' in bg
    assert 'if (myRun !== runGen) return;' in bg
    assert 'finally { if (myRun === runGen) { busy = false; setButtons(); } }' in bg


def test_worker_js_upload_sanitization_and_cleanup():
    wjs = (ROOT / 'webapp' / 'worker.js').read_text(encoding='utf-8')
    assert "replace(/^\\.+/, '')" in wjs
    assert 'uploadHistory' in wjs
    assert 'py.FS.unlink' in wjs


def test_js_csv_cell_core_and_digitize_guards():
    node = shutil.which('node')
    if not node:
        pytest.skip('node not installed')
    script = r"""
const fs = require('fs');
const vm = require('vm');

// 1. Test csvCell extracted from index.html
const html = fs.readFileSync('webapp/index.html', 'utf8');
const m = html.match(/function csvCell\(v\)\s*\{[\s\S]*?\n\}/);
if (!m) throw new Error('csvCell not found');
const csvCtx = {};
vm.runInNewContext(m[0], csvCtx);
const c = csvCtx.csvCell;
const csvRes = {
  formulaEq: c('=CMD|"/C calc"!A0'),
  formulaPlus: c('+1+1'),
  formulaAt: c('@SUM(A1)'),
  negNumStr: c('-1.25'),
  negNum: c(-1.25),
  crQuote: c('a\rb'),
};

// 2. Test core.js bounds
const coreCtx = {self: {}};
vm.runInNewContext(fs.readFileSync('webapp/core.js', 'utf8'), coreCtx);
const EFCore = coreCtx.self.EFCore;
let emptyCsvErr = false;
try { EFCore.parseCsvTable(''); } catch (e) { emptyCsvErr = true; }
let shortCsvErr = false;
try { EFCore.parseCsvTable('wavelength_nm,n,k\n500,,0.1\n'); } catch (e) { shortCsvErr = true; }
const pchip1 = EFCore._internal.makePchip([500], [1.5]);
const pchipDup = EFCore._internal.makePchip([400, 400, 500], [1.5, 1.5, 1.6]);
let wideMissDelErr = false;
try { EFCore.parseReflection('nm Psi_70\n400 20\n500 21\n'); } catch (e) { wideMissDelErr = true; }

// 3. Test digitize.js singular quad in rectifyImage
const dig = require('./webapp/digitize.js');
const src = new Uint8ClampedArray(10 * 10 * 4).fill(200);
const rect = dig.rectifyImage(src, 10, 10, [[1, 1], [1, 1], [1, 1], [1, 1]], 8, 8);
const rectFinite = Array.from(rect).every((v) => Number.isFinite(v));

console.log(JSON.stringify({
  csvRes,
  emptyCsvErr,
  shortCsvErr,
  pchip1Val: pchip1(500),
  pchipDupVal: pchipDup(450),
  wideMissDelErr,
  rectFinite,
}));
"""
    p = subprocess.run([node, '-e', script], cwd=str(ROOT), capture_output=True, text=True, check=True)
    res = json.loads(p.stdout)
    assert res['csvRes']['formulaEq'].startswith('"\'=')
    assert res['csvRes']['formulaPlus'] == "'+1+1"
    assert res['csvRes']['formulaAt'] == "'@SUM(A1)"
    assert res['csvRes']['negNumStr'] == '-1.25'
    assert res['csvRes']['negNum'] == '-1.25'
    assert res['csvRes']['crQuote'] == '"a\rb"'
    assert res['emptyCsvErr'] is True
    assert res['shortCsvErr'] is True
    assert res['pchip1Val'] == pytest.approx(1.5)
    assert res['pchipDupVal'] is not None and 1.5 <= res['pchipDupVal'] <= 1.6
    assert res['wideMissDelErr'] is True
    assert res['rectFinite'] is True
