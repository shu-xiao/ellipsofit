"""Tests for UI dark/light theme toggle and persistence."""

from html.parser import HTMLParser
from pathlib import Path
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


def test_theme_toggle_tokens_and_js_syntax():
    html = INDEX_HTML.read_text(encoding="utf-8")
    for token in (
        'id="btnTheme"',
        ":root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}",
        "ef_theme",
        "function activeTheme(",
        "function setTheme(",
        "function syncThemeBtn(",
        "stroke:var(--bg)",
    ):
        assert token in html, f"missing {token}"

    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    scripts = _extract_inline_scripts(html)
    with tempfile.TemporaryDirectory() as td:
        for i, code in enumerate(scripts):
            p = Path(td) / f"s{i}.js"
            p.write_text(code, encoding="utf-8")
            proc = subprocess.run([node, "--check", str(p)], capture_output=True, text=True, encoding='utf-8')
            assert proc.returncode == 0, f"JS syntax error in inline script #{i}:\n{proc.stderr}"
