"""Tests for candidate numbering (#1/#2), Full fit traffic lights, water-fill progress, and cached full-fit apply."""

from html.parser import HTMLParser
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import pytest

ROOT = Path(__file__).resolve().parent.parent
INDEX_HTML = ROOT / "webapp" / "index.html"


class _InlineScriptExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self._in_script = False
        self._buf = []
        self.scripts = []

    def handle_starttag(self, tag, attrs):
        if tag.lower() == "script":
            self._in_script = True
            self._buf = []

    def handle_data(self, data):
        if self._in_script:
            self._buf.append(data)

    def handle_endtag(self, tag):
        if tag.lower() == "script" and self._in_script:
            code = "".join(self._buf)
            if code.strip():
                self.scripts.append(code)
            self._in_script = False


def _extract_inline_scripts(html):
    parser = _InlineScriptExtractor()
    parser.feed(html)
    return parser.scripts


def test_cand_numbering_lights_and_waterfill_tokens():
    html = INDEX_HTML.read_text(encoding="utf-8")
    for token in (
        ".cand.full-done",
        ".cand.filling::before",
        "@keyframes waterWave",
        ".mId",
        ".tag.fullDone",
        ".tag.fullRun",
        "#autoInfo tr.filling",
        "function candIdTag(",
        "function computeCandLight(",
        "function startCandFill(",
        "function stopCandFill(",
        "function renderFullCands(",
        "function renderAutoCands(",
        'id="fullCands"',
        "✓ 已完整擬合",
        "c.fullState === 'done' && c.refinedModel",
    ):
        assert token in html, f"missing {token}"


def test_compute_cand_light_and_js_syntax():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    html = INDEX_HTML.read_text(encoding="utf-8")
    scripts = _extract_inline_scripts(html)
    assert scripts
    with tempfile.TemporaryDirectory() as td:
        for i, code in enumerate(scripts):
            p = Path(td) / f"s{i}.js"
            p.write_text(code, encoding="utf-8")
            proc = subprocess.run([node, "--check", str(p)], capture_output=True, text=True, encoding='utf-8')
            assert proc.returncode == 0, f"JS syntax error in inline script #{i}:\n{proc.stderr}"

        main_js = max(scripts, key=len)
        m_eff = re.search(r"function candEffMse[\s\S]*?\}", main_js)
        m_light = re.search(r"function computeCandLight[\s\S]*?\n\}", main_js)
        assert m_eff and m_light
        harness = Path(td) / "test_light.js"
        harness.write_text(
            m_eff.group(0)
            + "\n"
            + m_light.group(0)
            + """
const assert = require('assert');
// Full fit candidates (no pre-set c.light)
assert.strictEqual(computeCandLight({mse: 1.2, max_corr: 0.85}, 1.2), 'green');
assert.strictEqual(computeCandLight({mse: 6.5, max_corr: 0.85}, 1.2), 'yellow');
assert.strictEqual(computeCandLight({mse: 1.5, max_corr: 0.998}, 1.2), 'yellow');
assert.strictEqual(computeCandLight({mse: 2.5, max_corr: 0.85}, 1.2), 'yellow'); // > 1.5 * bestMse
assert.strictEqual(computeCandLight({mse: 12.0, max_corr: 0.85}, 1.2), 'red');
assert.strictEqual(computeCandLight({mse: 1.1, rejected: true}, 1.1), 'red');
// Quick fit candidate with refinedMse downgrading green -> yellow when MSE > 5
assert.strictEqual(computeCandLight({light: 'green', mse: 2.0, refinedMse: 5.5, max_corr: 0.8}, 2.0), 'yellow');
console.log('OK');
""",
            encoding="utf-8",
        )
        proc = subprocess.run([node, str(harness)], capture_output=True, text=True, encoding='utf-8')
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == "OK"
