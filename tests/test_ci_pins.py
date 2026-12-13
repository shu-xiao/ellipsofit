"""CI 版本固定的一致性檢查（tests/ci/pyodide_requirements.py、tests/ci/pyodide-pure.txt）

- 一般 job：打包清單 build_bundle.PURE 和 pyodide-pure.txt 的套件一致、版本都用 == 固定。
- Pyodide 版本 job（環境變數 EF_PYODIDE_ENV=1）：實際裝的版本就是網頁用的版本，而且沒有 pandas，
  確保這個 job 真的在測「網頁版的環境」，不是不小心裝到別的版本。
"""
from __future__ import annotations

import ast
import importlib.util
import os
import sys
from importlib.metadata import version
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tests' / 'ci'))
import pyodide_requirements as pr  # noqa: E402


def _norm(name: str) -> str:
    return name.lower().replace('_', '-')


def test_pure_pins_match_bundle_list():
    tree = ast.parse((ROOT / 'webapp' / 'build_bundle.py').read_text(encoding='utf-8'))
    pure = next(ast.literal_eval(n.value) for n in tree.body
                if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'PURE')
    pins = pr.pure_pins()
    assert all('==' in p for p in pins), pins
    assert sorted(_norm(p.split('==')[0]) for p in pins) == sorted(_norm(p) for p in pure)


def test_pyodide_wheels_parsed():
    names = {_norm(p) for p, _, _ in pr.wheels()}
    assert {'numpy', 'scipy'} <= names
    assert pr.python_version().startswith('3.')
    assert pr.pyodide_version().count('.') == 2


@pytest.mark.skipif(os.environ.get('EF_PYODIDE_ENV') != '1', reason='只在 CI 的 Pyodide 版本 job 檢查')
def test_installed_versions_are_the_web_versions():
    assert '.'.join(map(str, sys.version_info[:2])) == pr.python_version()
    wrong = []
    for req in pr.requirements():
        pkg, want = req.split('==')
        got = version(pkg)
        if got != want:
            wrong.append(f'{pkg}: 裝了 {got}，網頁用 {want}')
    assert not wrong, wrong
    assert importlib.util.find_spec('pandas') is None, '網頁版不載 pandas，這個 job 也不該有'
