"""Tests for fixed parameter display, loaded filename banner, and SOI substrate."""

from pathlib import Path
import shutil
import subprocess
import tempfile

import pytest

ROOT = Path(__file__).resolve().parent.parent
CORE_JS = ROOT / "webapp" / "core.js"
INDEX_HTML = ROOT / "webapp" / "index.html"


def test_html_contains_fixed_params_filename_and_soi():
    html = INDEX_HTML.read_text(encoding="utf-8")
    for token in (
        'id="loadedFiles"',
        "function renderLoadedFiles(",
        'id="autoSoiBox"',
        'id="autoSoiThk"',
        'id="autoSoiFit"',
        "__SOI__",
        "SOI（SiO₂ / Si）",
        "function findSoiOxIndex(",
        "fixedRow",
        "fixedTag",
        "pRows(r, pMode, true)",
    ):
        assert token in html, f"missing {token}"


def test_core_js_param_rows_include_fixed():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    script = f"""
const assert = require('assert');
const fs = require('fs');
const vm = require('vm');
const sandbox = {{}};
vm.runInNewContext(fs.readFileSync({str(CORE_JS)!r}, 'utf8'), sandbox);
const EFCore = sandbox.EFCore;

const layers = [
  {{name: 'air', material: 'air', thickness: 'infinite'}},
  {{
    name: 'film',
    thickness: 40,
    fit_thickness: true,
    material: {{
      model: 'gen_osc',
      layer: {{e1_offset: 1.5, poles: {{}}}},
      oscillators: [{{type: 'lorentz', amp: 5, en: 2.5, br: 0.4}}],
      fit: ['oscillators[0].amp'],
    }},
  }},
  {{name: 'SiO2 (SOI)', material: 'SiO2', thickness: 300, fit_thickness: false}},
  {{name: 'substrate', material: 'Si', thickness: 'infinite'}},
];
const res = {{
  params: {{
    L1__thickness: 40.2,
    L1__e1_offset: 1.5,
    L1__oscillators_0__amp: 5.1,
    L1__oscillators_0__en: 2.5,
    L1__oscillators_0__br: 0.4,
    L2__thickness: 300,
    MO__angle_offset: 0,
  }},
  vary: ['L1__thickness', 'L1__oscillators_0__amp'],
  start: {{L1__thickness: 30, L1__oscillators_0__amp: 4}},
}};
const errs = {{fom90: {{L1__thickness: 0.3, L1__oscillators_0__amp: 0.2}}}};

// Default: only varied params
const variedOnly = EFCore.paramRows(layers, res, 'wvase', errs);
assert.strictEqual(variedOnly.length, 2);
assert(variedOnly.every(r => !r.fixed));

// includeFixed: includes varied + fixed layer params, skips 0-valued MO__angle_offset
const withFixed = EFCore.paramRows(layers, res, 'wvase', errs, {{includeFixed: true}});
const keys = withFixed.map(r => r.key);
assert(keys.includes('L1__thickness'));
assert(keys.includes('L1__oscillators_0__amp'));
assert(keys.includes('L1__e1_offset'));
assert(keys.includes('L1__oscillators_0__en'));
assert(keys.includes('L2__thickness'));
assert(!keys.includes('MO__angle_offset'), '0-valued fixed MO__angle_offset should be omitted');
const soiRow = withFixed.find(r => r.key === 'L2__thickness');
assert.strictEqual(soiRow.fixed, true);
assert.strictEqual(soiRow.value, 300);
assert.strictEqual(soiRow.err.fom90, null);
console.log('OK');
"""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "check_fixed.js"
        p.write_text(script, encoding="utf-8")
        proc = subprocess.run([node, str(p)], capture_output=True, text=True, encoding='utf-8')
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == "OK"
