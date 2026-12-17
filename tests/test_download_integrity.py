"""下載的第三方檔案都要有完整性檢查（review P1-11）。

- 網頁：從外部 CDN 載入的 <script> 必須帶 integrity（SRI）與 crossorigin。
- Win7 打包腳本：每個下載都經 Get-VerifiedFile 比對雜湊；pip 套件全部釘版本加 --hash。
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PS1 = (ROOT / 'build_win7_portable.ps1').read_text(encoding='utf-8')


def _external_script_tags(html: str) -> list[str]:
    # 包含 document.write 裡跳脫成 <\/script> 的動態標籤
    return re.findall(r'<script\b[^>]*\bsrc="https?://[^"]+"[^>]*>', html)


def test_external_scripts_in_index_html_have_sri():
    html = (ROOT / 'webapp' / 'index.html').read_text(encoding='utf-8')
    tags = _external_script_tags(html)
    assert tags, 'expected the Plotly CDN fallback tag'
    for tag in tags:
        assert re.search(r'integrity="sha(384|512)-[A-Za-z0-9+/]{40,}={0,2}"', tag), tag
        assert 'crossorigin="anonymous"' in tag, tag
    assert 'cdn.plot.ly' not in html


def test_win7_downloads_all_go_through_hash_check():
    body = PS1.split('function Get-VerifiedFile', 1)
    assert len(body) == 2, 'Get-VerifiedFile helper missing'
    helper, rest = body[1].split('\n}\n', 1)
    assert 'Get-FileHash' in helper and 'throw' in helper and 'Remove-Item' in helper
    # 只有 helper 裡可以下載
    assert 'Invoke-WebRequest' not in body[0] + rest
    assert 'Get-CachedFile' not in PS1 and 'get-pip' not in PS1.replace('get-pip.py, whose', '')
    calls = re.findall(r'Get-VerifiedFile\s+(\$\w+)\s+"[^"]+"\s+(\$\w+)', rest)
    assert len(calls) == 3, calls  # Python zip, pip wheel, Plotly
    for _, hash_var in calls:
        m = re.search(re.escape(hash_var) + r'\s*=\s*"([0-9a-f]+)"', PS1)
        assert m and len(m.group(1)) in (32, 64), hash_var
    assert 'Get-AuthenticodeSignature' in PS1 and 'Python Software Foundation' in PS1


def test_win7_pip_install_requires_hashes_for_every_package():
    assert '--require-hashes' in PS1 and '--only-binary=:all:' in PS1
    for name in ('requirements-win7.txt', 'requirements-win7-pandas.txt'):
        assert name in PS1
        text = (ROOT / name).read_text(encoding='utf-8')
        # 每個套件至少一行 --hash；多個雜湊（pip 允許，每行結尾接 \）也接受，但最後一行不能再接 \
        reqs = re.findall(r'^([A-Za-z0-9_.-]+)==(\S+)\s*\\\n'
                          r'(?:[ \t]+--hash=sha256:[0-9a-f]{64}[ \t]*\\\n)*'
                          r'[ \t]+--hash=sha256:([0-9a-f]{64})[ \t]*$', text, re.M)
        lines = [ln for ln in text.splitlines() if ln and not ln.lstrip().startswith(('#', '--hash'))]
        assert len(reqs) == len(lines) and reqs, name
    core = (ROOT / 'requirements-win7.txt').read_text(encoding='utf-8').lower()
    for pkg in ('numpy==', 'scipy==', 'pyyaml==', 'lmfit==', 'tmm==', 'uncertainties==', 'asteval==', 'dill=='):
        assert pkg in core, pkg
