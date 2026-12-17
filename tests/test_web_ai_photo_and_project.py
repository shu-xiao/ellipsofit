"""Tests for web BYOK AI photo reading and .efproj.json project save/load."""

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


def test_byok_ai_photo_ui_and_providers():
    html = INDEX_HTML.read_text(encoding="utf-8")
    for token in (
        'id="btnAiPhoto"',
        'id="aiKeyDlg"',
        'id="aiProv"',
        'value="gemini"',
        'value="openai"',
        'value="anthropic"',
        'id="aiKeyInput"',
        'id="aiKeySave"',
        'id="aiKeyClear"',
        'id="btnAiKey"',
        "generativelanguage.googleapis.com",
        "api.openai.com/v1/chat/completions",
        "api.anthropic.com/v1/messages",
        "function callByokJson(",
        "function hasAiPhoto(",
    ):
        assert token in html, f"missing {token}"
    # digAiAxis should use hasAiPhoto() instead of sample-only check
    assert "if (!hasAiPhoto() || !dig.file) return;" in html


def test_project_save_load_ui_and_schema():
    html = INDEX_HTML.read_text(encoding="utf-8")
    for token in (
        'id="btnSaveProj"',
        'id="btnLoadProj"',
        'id="fProj"',
        "ellipsofit_project",
        ".efproj.json",
        "function buildProjectPayload(",
        "async function loadProjectPayload(",
        "function abToB64(",
        "function b64ToAb(",
        "async function downloadBrowserFile(",
    ):
        assert token in html, f"missing {token}"


def test_index_inline_scripts_valid_js_and_helpers():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    html = INDEX_HTML.read_text(encoding="utf-8")
    inline = _extract_inline_scripts(html)
    assert inline, "expected inline scripts in webapp/index.html"
    with tempfile.TemporaryDirectory() as td:
        for i, code in enumerate(inline):
            p = Path(td) / f"s{i}.js"
            p.write_text(code, encoding="utf-8")
            proc = subprocess.run([node, "--check", str(p)], capture_output=True, text=True, encoding='utf-8')
            assert proc.returncode == 0, f"JS syntax error in inline script #{i}:\n{proc.stderr}"

        # Unit-test parseAiJsonText and abToB64/b64ToAb directly in Node
        main_js = max(inline, key=len)
        m_b64 = re.search(r"function abToB64[\s\S]*?function b64ToAb[\s\S]*?\n\}", main_js)
        m_json = re.search(r"function parseAiJsonText[\s\S]*?\n\}", main_js)
        assert m_b64 and m_json
        harness = Path(td) / "test_helpers.js"
        harness.write_text(
            m_b64.group(0)
            + "\n"
            + m_json.group(0)
            + """
const assert = require('assert');
// Binary + non-ASCII round-trip
const raw = new Uint8Array([0, 1, 2, 127, 128, 254, 255, ...Buffer.from('藍寶石 40 nm\\n', 'utf8')]);
const b64 = abToB64(raw.buffer);
const back = new Uint8Array(b64ToAb(b64));
assert.deepStrictEqual([...back], [...raw]);

// parseAiJsonText variants
assert.deepStrictEqual(parseAiJsonText('{"rows":[[500,70,20,90]]}'), {rows: [[500, 70, 20, 90]]});
assert.deepStrictEqual(parseAiJsonText('```json\\n{"ok":true}\\n```'), {ok: true});
assert.deepStrictEqual(parseAiJsonText('Here is the result: {"a": 1, "b": 2} done.'), {a: 1, b: 2});
console.log('OK');
""",
            encoding="utf-8",
        )
        proc = subprocess.run([node, str(harness)], capture_output=True, text=True, encoding='utf-8')
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == "OK"
