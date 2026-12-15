"""Tests for UI dark/light theme toggle and persistence."""

from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import pytest

ROOT = Path(__file__).resolve().parent.parent
INDEX_HTML = ROOT / "webapp" / "index.html"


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
    scripts = [s for s in re.findall(r"<script(?:\s+[^>]*)?>([\s\S]*?)</script>", html) if s.strip()]
    with tempfile.TemporaryDirectory() as td:
        for i, code in enumerate(scripts):
            p = Path(td) / f"s{i}.js"
            p.write_text(code, encoding="utf-8")
            proc = subprocess.run([node, "--check", str(p)], capture_output=True, text=True)
            assert proc.returncode == 0, f"JS syntax error in inline script #{i}:\n{proc.stderr}"
