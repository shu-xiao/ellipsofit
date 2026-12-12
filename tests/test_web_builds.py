"""網頁的獨立版（github.io）與電腦版：頁面用到的東西在那兩個版本裡都還在"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / 'webapp'
sys.path.insert(0, str(WEB))


def _page():
    return (WEB / 'index.html').read_text(encoding='utf-8')


def test_standalone_defines_downloads():
    from make_standalone import transform
    h = transform(_page().replace('__DEMO_T__', '').replace('__DEMO__', ''))
    if re.search(r'\bdownloads\b', h.split('// 獨立版')[0]):
        assert re.search(r'\b(const|let|var) downloads\b', h), '獨立版用到 downloads 但沒有宣告'


def test_desktop_allows_every_page_command():
    import desktop
    used = set(re.findall(r"""\b(?:call|rawCall|c)\(\s*'(\w+)'""", _page()))
    used -= {'upload'}
    missing = used - desktop.ALLOWED
    assert not missing, f'desktop.py ALLOWED 少了：{sorted(missing)}'
